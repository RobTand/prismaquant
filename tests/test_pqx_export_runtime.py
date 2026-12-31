"""Exported DeepSeek-V4.1 releases against the pinned ``vllm-pqx`` reader: manifest, config, wire, tokens, file-backed tables and bytes for each topology.

The reader is the pinned source. A missing dependency is an error here, never a skip. Two parts need vLLM, so they are not here: the registered model class and its
rank ledger. CPU only, under 1 GiB."""
import argparse
from importlib.machinery import ModuleSpec
import json
import sys
from types import ModuleType, SimpleNamespace as NS

import pytest
import torch
from vllm_pqx import dsv41, row_tables, tiering  # noqa: F401  dsv41 registers the plain tensor groups of the model.
from vllm_pqx.dsv41_tables import table_specs
from vllm_pqx.release import Release
from vllm_pqx.spec import load_and_validate_checkpoint

from prismaquant import pqx_export, pqx_runtime
from prismaquant.fp8_block_decode import dequant_fp8_block_weight
from prismaquant.urtq_spec import parse_urtq_format_name
from tests.pqx_dsv41_fixtures import assignment_of, campaign, solve, text_config
from tests.dag_fixtures.pqx_export import export, tensors_of

KINDS = dict(tp1="tp1", tp2="tp", ep2="ep", pp2="pp")


@pytest.fixture(scope="module", autouse=True)
def _host_pqx_export_runtime_runner():
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("prismaquant.pact_campaign_io.CONTAINER_MARKERS", ())
        mp.delenv("PACT_IMAGE_DIGEST", raising=False)
        yield


@pytest.fixture(scope="module", params=KINDS)
def exported(request, tmp_path_factory):
    """``(topology, root, solved arm, release, record)``, priced with the pinned runtime contract."""
    root, topology = tmp_path_factory.mktemp(request.param), request.param
    _, docs = campaign(root, topology)
    arm = "tier-368" if topology == "tp1" else "tier-640"
    solved = solve(root, docs)["arms"][arm]
    return topology, root, solved, *export(root, arm, shard_size_mb=1)


def test_the_reader_accepts_the_pinned_release(exported):
    topology, root, solved, path, record = exported
    release = Release(path, record["serve"]["env"]["PQX_RELEASE_SHA256"])
    spec = load_and_validate_checkpoint(path, release=release)  # Parses verified bytes and hashes each shard against SHA256SUMS.
    served = pqx_runtime.contract().URTQ1_RUNTIME_CONTRACT["models"]["DeepseekV41ForCausalLM"]["topologies"]
    (token,) = spec.must_understand & served.keys()
    assert KINDS[topology] in served[token] and spec.tie_word_embeddings is False and spec.compat_profile == "pqx-1.0"
    chosen = assignment_of(root, solved)
    urtq = {n: leaf for n, leaf in spec.leaves.items() if leaf.quant_format == "urtq1"}
    assert {n: leaf.bits_per_weight for n, leaf in urtq.items()} == {n: parse_urtq_format_name(f) for n, f in chosen.items()}
    assert all(not leaf.activation_precision_explicit for leaf in urtq.values())  # Each leaf runs at A16.
    group = [urtq[f"layers.1.attn.wo_a.g{g}"].logical_shape for g in range(8)]
    assert group == [(64, 16)] * 8 and "layers.1.attn.wo_a" not in spec.leaves
    assert spec.leaves["layers.0.ffn.gate"].stored_tensors.keys() == {"layers.0.ffn.gate.weight", "layers.0.ffn.gate.e_score_correction_bias"}
    # The bytes of the reader's own formula, for every leaf on disk.
    rc = pqx_runtime.contract()
    for name, leaf in urtq.items():
        assert sum(t["n_bytes"] for t in leaf.stored_tensors.values()) == rc.urtq1_leaf_bytes(leaf.plan.in_features, leaf.plan.out_features, leaf.plan.k2, wire=True), name
    assert record["runtime"] == pqx_runtime.PIN and record["resident_by_rank"] == solved["resident_by_rank"] and not any(record["delta_bytes"])


def test_the_reader_opens_the_tables_at_their_declared_tier(exported, monkeypatch):
    """The Engram files and the shard of ``embed`` open through the digests of the release, and give the rows of the source."""
    topology, root, _, path, record = exported
    env, seen = record["serve"]["env"], []
    release = Release(path, env["PQX_RELEASE_SHA256"])
    # The file system of a test has no proof of its storage. The tier that the record declares must reach the reader.
    monkeypatch.setattr(row_tables, "require_tier", lambda fd, tier, label: seen.append((label, tier)))
    text, source = json.loads((path / "config.json").read_bytes())["text_config"], tensors_of(root / "source")
    specs, tensors = table_specs(text, engram_k=None), lambda k: torch.frombuffer(bytearray(source[k][2]), dtype=torch.uint8)
    index = json.loads((path / "model.safetensors.index.json").read_bytes())["weight_map"]
    ids = torch.tensor([0, 5, 255, 5, 17])
    names = {"L0": "engram/L0.safetensors", "L1": "engram/L1.safetensors", "embed": index["embed.weight"]}
    assert specs.keys() == names.keys()
    for name, file in names.items():
        opened = row_tables.OpenTable(path / file, specs[name], release.digest(file), env["PQX_EMBED_MODE" if name == "embed" else "PQX_ENGRAM_MODE"])
        table = row_tables.RowTable(opened, device="cpu", ext=None)
        rows = table.decode(table.finish(table.start(ids)), torch.bfloat16)
        if name == "embed":
            want = tensors("embed.weight").view(torch.bfloat16).view(256, 128)[ids]
        else:
            w, s = (tensors(f"layers.{name[1]}.engram.embed.{p}").view(-1, n) for p, n in (("weight", 32), ("scale", 1)))
            want = dequant_fp8_block_weight(w[ids].view(torch.float8_e4m3fn), s[ids], (1, 32))
        assert torch.equal(rows.view(want.shape), want), name
        table.close()
    assert [tier for _, tier in seen] == ["nvme", "nvme", "nvme" if topology == "tp1" else "resident"]


@pytest.mark.parametrize("name", ["model-00002-of-", "engram/L1.safetensors", "config.json", "quantization_config.json.zst", "SHA256SUMS"])
def test_the_reader_refuses_a_changed_file(exported, tmp_path, name):
    """A copy with one changed bit. The digest of ``SHA256SUMS`` in the export record covers every file."""
    import shutil

    *_, path, record = exported
    copy = tmp_path / "copy"
    shutil.copytree(path, copy)
    target = next(p for p in copy.rglob("*") if str(p.relative_to(copy)).startswith(name))
    target.chmod(0o644)
    blob = bytearray(target.read_bytes())
    blob[-1 if name != "SHA256SUMS" else 0] ^= 1
    target.write_bytes(blob)
    with pytest.raises(ValueError, match="differs from|invalid"):
        release = Release(copy, record["serve"]["env"]["PQX_RELEASE_SHA256"])
        load_and_validate_checkpoint(copy, release=release)
        release.verify([name])


def test_the_reader_refuses_two_boundary_tokens_and_a_tied_head(exported, tmp_path):
    import shutil

    *_, path, record = exported
    for change, match in ((lambda c: c["quantization_config"]["must_understand"].extend({"moe_reference_boundaries", "moe_tp_fp32_partial"} - set(c["quantization_config"]["must_understand"])),
                           "two functions"), (lambda c: c["text_config"].update(tie_word_embeddings=True), "explicitly false"), (lambda c: c.pop("tie_word_embeddings"), "explicitly false")):
        copy = tmp_path / str(len(list(tmp_path.iterdir())))
        shutil.copytree(path, copy)
        config = json.loads((copy / "config.json").read_bytes())
        change(config)
        (copy / "config.json").chmod(0o644)
        (copy / "config.json").write_text(json.dumps(config))
        with pytest.raises(ValueError, match=match):
            load_and_validate_checkpoint(copy)


def test_the_text_geometry_is_that_of_the_reader():
    """The primes of the small Engram tables are those that the reader derives from the config."""
    specs = table_specs(text_config(), engram_k=None)
    assert [specs[k].rows for k in ("L0", "L1")] == text_config()["engram_num_embeddings"]


def test_every_table_setting_of_an_export_is_one_that_the_reader_parses():
    """Neon R1, P1-3. ``remote_rdma`` and ``host_pinned`` are tiers of a plan, and no settings of the runtime."""
    for tier, mode in pqx_export.EMBED_MODES.items():
        assert tiering.parse_embed_mode(mode) == mode, tier
    for tier, mode in pqx_export.ENGRAM_MODES.items():
        assert tiering.parse_engram_mode(mode) == mode, tier
    assert set(pqx_export.EMBED_MODES.values()) == set(tiering.EMBED_MODES) - {"auto"} and set(pqx_export.ENGRAM_MODES.values()) == set(tiering.ENGRAM_MODES)
    for tier in ("remote_rdma", "host_pinned"):
        with pytest.raises(ValueError, match="must be one of"):
            tiering.parse_embed_mode(tier)


class _Stub(ModuleType):
    """A module of vLLM whose names are empty classes. The engine check reads attributes of the config, and no class of vLLM."""
    __path__ = []

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        setattr(self, name, value := type(name, (), {}))
        return value


class _Finder:
    find_spec = staticmethod(lambda name, path=None, target=None: ModuleSpec(name, _Finder, is_package=True) if name.partition(".")[0] == "vllm" else None)
    create_module = staticmethod(lambda spec: _Stub(spec.name))
    exec_module = staticmethod(lambda module: None)


@pytest.fixture
def check_engine(monkeypatch):
    """The real ``check_engine`` and ``host_steps_can_run`` of the pinned reader. Their modules leave with the stand-in for vLLM."""
    before = dict(sys.modules)
    monkeypatch.setattr(sys, "meta_path", [_Finder, *sys.meta_path])
    from vllm_pqx.dsv41_model import check_engine

    yield check_engine
    package = sys.modules["vllm_pqx"]
    for name in sys.modules.keys() - before.keys():
        if name.partition(".")[0] in ("vllm", "vllm_pqx"):
            del sys.modules[name]
            vars(package).pop(name.rpartition(".")[2], None)


def _engine(serve, architectures):
    """The config that vLLM makes from the arguments: full CUDA graphs without ``--enforce-eager``, and the whole device without a share. An unknown argument is an error."""
    p = argparse.ArgumentParser(exit_on_error=False)
    for flag, kind in {"--load-format": str, "--max-model-len": int, "--max-num-seqs": int, "--max-num-batched-tokens": int, "--kv-cache-memory-bytes": int, "--gpu-memory-utilization": float,
                       "--tensor-parallel-size": int, "--pipeline-parallel-size": int}.items():
        p.add_argument(flag, type=kind, default=1 if "parallel" in flag else None)
    for flag in ("--language-model-only", "--enforce-eager", "--enable-expert-parallel", "--no-enable-prefix-caching"):
        p.add_argument(flag, action="store_true")
    a = p.parse_args(serve["args"])
    graphs = NS(cudagraph_mode=NS(name="FULL_AND_PIECEWISE", has_full_cudagraphs=lambda: True), use_breakable_cudagraph=False)
    return a, NS(model_config=NS(architectures=architectures, enforce_eager=a.enforce_eager, multimodal_config=None if a.language_model_only else NS(get_limit_per_prompt=lambda kind: 999)),
                 compilation_config=graphs, quant_config=NS(release=serve["env"].get("PQX_RELEASE_SHA256")), load_config=NS(load_format=a.load_format), cache_config=NS(gpu_memory_utilization=a.gpu_memory_utilization),
                 engram_config=None, parallel_config=NS(data_parallel_size=1, prefill_context_parallel_size=1, use_ubatching=False, enable_eplb=False), lora_config=None, speculative_config=None)


def test_the_serve_settings_pass_the_engine_check_of_the_reader(exported, check_engine):
    """On unified memory, with the graphs that vLLM makes by default. Each argument that the check needs is there because the check fails without it."""
    topology, _, _, path, record = exported
    serve, told = record["serve"], record["conditions"]
    architectures, uma = json.loads((path / "config.json").read_bytes())["architectures"], tiering.HostTopology(True, 1 << 36, 1 << 36)
    a, config = _engine(serve, architectures)
    assert a.no_enable_prefix_caching
    check_engine(config, uma)
    assert (a.tensor_parallel_size, a.pipeline_parallel_size, a.enable_expert_parallel) == dict(tp1=(1, 1, False), tp2=(2, 1, False), ep2=(2, 1, True), pp2=(1, 2, False))[topology]
    assert (a.max_model_len, a.max_num_seqs, a.kv_cache_memory_bytes) == (told["context_tokens"], told["sequences"], told["kv_cache_bytes"]) and 0 < a.gpu_memory_utilization < 1
    tiering.parse_embed_mode(serve["env"]["PQX_EMBED_MODE"]), tiering.parse_engram_mode(serve["env"]["PQX_ENGRAM_MODE"])
    for gone, match in (("--enforce-eager", "full CUDA graph cannot do"), ("--language-model-only", "language-model-only"), ("--load-format", "load-format pqx"), ("--gpu-memory-utilization", "below 1.0")):
        at = serve["args"].index(gone)
        rest = serve["args"][:at] + serve["args"][at + (2 if serve["args"][at + 1:at + 2] and not serve["args"][at + 1].startswith("--") else 1):]
        with pytest.raises(ValueError, match=match):
            check_engine(_engine(dict(serve, args=rest), architectures)[1], uma)
