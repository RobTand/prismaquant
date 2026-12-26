"""Extracted fixtures from tests/test_pact_campaign.py (auto-split to avoid test-to-test imports)."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
import torch
from safetensors.torch import save_file
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, file_sha256hex
from prismaquant.pact_campaign_io import read_pin, write
from tests.pact_campaign_checkout import put
from tests.pact_v2_fixtures import QWEN4_ARCH, QWEN4_IMAGE
from tests.pact_v2_fixtures import BF, FP4, FP8


def _on_policy_stage_fixture(tmp_path):
    """Build a self-contained disjoint on-policy trace pair using only pure verification leaves."""
    from safetensors.torch import save as save_tensors
    from prismaquant.digests import bytes_sha256hex
    from prismaquant.on_policy_prompts import NGRAM_N, PACK_VERSION, prompt_bank, prompt_pack_sha256
    from prismaquant.on_policy_verify import SCHEMA as TRACE_SCHEMA, _spans
    from prismaquant.tensor_digests import token_ids_int32_sha256
    from prismaquant.tokenizer_files import build_tokenizer_identity

    model = tmp_path / "model"
    model.mkdir(exist_ok=True)
    cfg = b'{"model_type": "qwen3"}'
    tok = b'{"model": {"vocab": {"a": 0}}}'
    weights = b"weights"
    (model / "config.json").write_bytes(cfg)
    (model / "tokenizer.json").write_bytes(tok)
    (model / "model.safetensors").write_bytes(weights)
    files = {"config.json": bytes_sha256hex(cfg), "model.safetensors": bytes_sha256hex(weights)}
    checkpoint = {"files": files, "sha256": codec.sha256(files)}
    tok_sha = build_tokenizer_identity(model)["content_sha256"]
    out = tmp_path / "pair"
    out.mkdir(exist_ok=True)
    pins = {}
    for split, rows_data in (("calibration", [[1, 2, 3, 4], [5, 6, 7, 8]]),
                             ("held_out_eval", [[11, 12, 13, 14], [15, 16, 17, 18]])):
        split_dir = out / split
        split_dir.mkdir(exist_ok=True)
        ids = torch.tensor(rows_data, dtype=torch.int64)
        bank = prompt_bank(split)
        pack = {"id": f"on_policy_v{PACK_VERSION}/{split}", "prompts": bank,
                "sha256": prompt_pack_sha256(bank), "ngram_n": NGRAM_N}
        manifest_stub = {"split_role": split, "rows": int(ids.shape[0]), "seq_len": int(ids.shape[1]), "prompt_pack": pack}
        raw_ids = save_tensors({"input_ids": ids}, metadata={"source_token_spans": codec.text(_spans(manifest_stub))})
        ids_pin = write(split_dir, "ids.safetensors", raw_ids)
        packed = token_ids_int32_sha256(ids)
        text_sha = bytes_sha256hex(f"trace-{split}".encode())
        manifest = {
            "schema": TRACE_SCHEMA, "split_role": split, "model_id": "model",
            "tokenizer_sha256": tok_sha, "checkpoint": checkpoint, "serving": {"backend": "hf"}, "backend": "hf",
            "prompt_pack": pack, "used_prompt_ids": [bank[0]["prompt_id"]],
            "rows": int(ids.shape[0]), "seq_len": int(ids.shape[1]),
            "row_sha256": [token_ids_int32_sha256([row]) for row in ids],
            "packed_ids_sha256": packed, "ids_file_sha256": ids_pin["sha256"], "text_sha256": text_sha,
        }
        man_pin = write(split_dir, "manifest.json", codec.encoded(manifest))
        cal_pin = write(split_dir, "calibration.json", codec.encoded({
            "dataset": pack["id"], "text_sha256": text_sha, "fit_ids_sha256": packed,
            "fit_tokens": int(ids.numel()), "tokenizer_sha256": tok_sha,
            "seq_len": int(ids.shape[1]), "n_seqs": int(ids.shape[0]),
        }))
        pins[split] = {"ids": ids_pin, "manifest": man_pin, "calibration": cal_pin}
    src_pin = write(out, "source_files.json", codec.encoded({"model.safetensors": files["model.safetensors"]}))
    rel = lambda rec, s: {"path": f"pair/{s}/{rec['path']}", "sha256": rec["sha256"]}
    spec = dict(
        fit_ids=rel(pins["calibration"]["ids"], "calibration"),
        gate_ids=rel(pins["held_out_eval"]["ids"], "held_out_eval"),
        calibration=rel(pins["calibration"]["calibration"], "calibration"),
        fit_trace=rel(pins["calibration"]["manifest"], "calibration"),
        gate_trace=rel(pins["held_out_eval"]["manifest"], "held_out_eval"),
        source_files={"path": f"pair/{src_pin['path']}", "sha256": src_pin["sha256"]},
    )
    plan = dict(config_sha256=files["config.json"], index_sha256=None, stacks={}, model=str(model))
    return spec, plan


GLM_IMAGE = ("localhost/prismaquant/spark-vllm-nccl230@sha256:"
             "5be13705acaecc7b4aaf342a84f80d67844c9970ff8375bf9fbeecc9c98ce84a")


EMB, EMB_RT, MTP = "model.language_model.embed_tokens", "language_model.model.embed_tokens", "mtp.layers.0.self_attn.o_proj"


QWEN4_PLAN_IMAGE = QWEN4_IMAGE.rpartition("@")[0] + "@sha256:8bcb14650818f5daccea56b97d8d25193f1d7ecd2d4acbd3b79fb9be39ae5799"


def file_pin(path, *, base=None):
    return dict(path=str(path if base is None else path.relative_to(base)), sha256=file_sha256hex(path))


_STAGE1_BLOBS = {}  # Tessera blobs by (format, unit, packed, shape, weight bytes); encoding is deterministic


@pytest.fixture
def stage1_bundle(tmp_path, monkeypatch, put, request):
    from functools import partial
    from tessera.export import encode_linear_planes, served_recipe
    from tessera.fixture_build import fixture_build
    from tessera.tensor_digest import tensor_identity
    from prismaquant import memory_management as memory, pact_campaign_probe as probe
    from prismaquant.pact_campaign_wire import shard_roster
    from prismaquant.tensor_digests import token_ids_int32_sha256
    from prismaquant.tessera_formats import get_tessera_family

    class Experts(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up = torch.nn.Parameter(torch.randn(2, 64, 32, dtype=torch.bfloat16) / 8)

        def forward(self, x, ids, weights):
            out = torch.zeros_like(x)
            for expert in range(2):
                mask = ids[:, 0] == expert
                if mask.any():
                    gate, up = torch.nn.functional.linear(x[mask], self.gate_up[expert]).chunk(2, -1)
                    out[mask] = gate + up
            return x + out * weights

    ids, forwards = torch.tensor([[0, 1, 0], [2, 4, 6]]), []
    pair, model_plan = {}, {}
    if getattr(request, "param", None) == "on_policy":
        pair, model_plan = _on_policy_stage_fixture(tmp_path)
        ids = probe.read_tensors(tmp_path, pair["fit_ids"])["input_ids"].long()
    class Layer(torch.nn.Module):
        def __init__(self, index, **modules):
            super().__init__()
            self.index = index
            for name, module in modules.items():
                self.add_module(name, module)

        def forward(self, x, input_ids):
            forwards.append((self.index, tuple(input_ids.flatten().tolist())))
            x = self.dense(x[0]) if self.index == 0 else x[0]
            route = input_ids[0, :, None] % 2 if self.index == 0 else torch.ones_like(input_ids[0, :, None])
            return self.experts(x, route, torch.full_like(route, 0.5, dtype=x.dtype)).unsqueeze(0)

    class Teacher(torch.nn.Module):
        config = SimpleNamespace(vocab_size=4096, hidden_size=32, num_hidden_layers=2)
        def __init__(self):
            super().__init__()
            linear = partial(torch.nn.Linear, 32, 32, bias=False, dtype=torch.bfloat16)
            self.model = torch.nn.Module()
            self.model.emb = torch.nn.Embedding(max(8, int(ids.max()) + 1), 32, dtype=torch.bfloat16)
            self.model.layers = torch.nn.ModuleList([Layer(0, dense=linear(), experts=Experts()),
                                                     Layer(1, experts=Experts())])
            self.model.head = linear()

        def get_input_embeddings(self):
            return self.model.emb

        def forward(self, input_ids, use_cache):
            x = self.model.emb(input_ids)
            for layer in self.model.layers:
                x = layer(x, input_ids=input_ids)
            logits = self.model.head(x)
            return SimpleNamespace(logits=logits.repeat(1, 1, self.config.vocab_size // logits.shape[-1]))

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5774)
        model = Teacher().requires_grad_(False)
    profile = SimpleNamespace(live_to_recipe_name=lambda name: name.removeprefix("model."), hidden_streams=lambda _: 1,
                              packed_expert_parent_for_projection=lambda role: "gate_up",
                              packed_expert_projection_names=lambda parent: ("gate", "up"))
    menus = [BF + "_R2560", FP8 + "_R2048@e4m3_per_row_unfloored_t2",
             FP4 + "_R1024@e2m1_group16_ue4m3_dynamic_t2", FP4 + "_R384@e2m1_group16_ue4m3_dynamic_t2"]
    static = getattr(request, "param", None) == "static"
    if static:
        menus[2] = FP4 + "_R1024"
    dense, fixed = "layers.0.dense", "head"
    blocks = [dict(module=dense, layer_index=0, members=[dense], candidate_formats=[[f, f] for f in menus])]
    if getattr(request, "param", None) == "fp8_alias":
        base = menus[1].partition("@")[0]
        blocks[0]["candidate_formats"].append([base, base])
    stacks, units, bounds = {}, {}, [(dense, 0, 1)]
    for i, name in enumerate(("layers.0.experts", "layers.1.experts")):
        members = [f"{name}.{e}.{r}" for e in range(2) for r in ("gate", "up")]
        units.update({member: dict(expert=j // 2) for j, member in enumerate(members)})
        stacks[name] = dict(layer=i)
        blocks.append(dict(module=name, layer_index=i, members=members, candidate_formats=[[f, f] for f in menus[:3]]))
        if getattr(request, "param", None) == "whole":
            blocks[-1]["candidate_formats"] = [[menus[0], menus[0]]]
            bounds.append((name, 0, 4))
        else:
            bounds.extend([(name, 0, 2), (name, 2, 4)])
    topo = dict(blocks=blocks, fixed_wire_manifest={fixed: menus[0]})
    topo_ref = put("topology.json", topo)
    if static:
        for n, unit in units.items():
            unit.update(tensor=n+".weight", group="w13" if n.endswith(".gate") else "w2")
        save_file({n+".input_global_scale": torch.tensor(v) for n, v in
                   zip(units, (8., 4., 2., 16., 1., 32., 16., 8.), strict=True)}, tmp_path / "scales")
    plan = model_plan | dict(topology_sha256=topo_ref["sha256"], fixed_members={fixed: [fixed]}, stacks=stacks,
                expert_units=units, source_keys={n: n + ".weight" for n in (dense, fixed)})
    save_file(dict(input_ids=ids), tmp_path / "ids")
    save_file(probe.capture_routes(model, dict(enumerate(layer.experts for layer in model.model.layers)),
                                   {"fit": ids}), tmp_path / "routes")
    spec = dict(plan_inputs=put("plan.json", plan), topology=topo_ref, fit_ids=file_pin(tmp_path / "ids"),
                source_files=put("source.json", {"teacher": "a" * 64}), image=QWEN4_IMAGE, capture_image=QWEN4_IMAGE,
                hessian_reference=put("hessian.json", {}), k_probes=2, seed_base=5774,
                routing_traces=file_pin(tmp_path / "routes"), calibration=put("calibration.json",
                    dict(fit_ids_sha256=token_ids_int32_sha256(ids), fit_tokens=ids.numel())))
    spec["gate_ids"] = spec["fit_ids"]
    if static:
        spec["input_scales"] = file_pin(tmp_path / "scales")
    spec.update(pair)
    spec["route_capture"] = put("route_capture.json", dict(inputs=spec, routing_traces=spec["routing_traces"]))
    parts = []
    with fixture_build():
        if getattr(request, "param", None) in ("lookup", "lookup_host"):
            from prismaquant.pact_campaign_plan import _plan_embedding
            fmt, key = BF + "_R1024", EMB + ".weight"
            cfg = dict(architectures=[QWEN4_ARCH], tie_word_embeddings=False)
            weight = model.get_input_embeddings().weight
            header = {key: dict(shape=list(weight.shape), dtype="BF16")}
            plan["environment"] = dict(capture=dict(image=QWEN4_IMAGE), serving=dict(image=None))
            spec["environment"] = dict(plan["environment"], serving=dict(image=QWEN4_PLAN_IMAGE))
            monkeypatch.setenv("PACT_IMAGE_DIGEST", QWEN4_IMAGE.split("@")[1])
            plan.update(model=str(tmp_path), config_sha256=codec.sha256(cfg), index_sha256=None, shared_files={},
                        architectures=cfg["architectures"], profile="qwen4", model_type="qwen4_moe",
                        embedding=_plan_embedding(dict(embedding_format=fmt), cfg, header, [], 1),
                        quantizable_params=1000, total_unique_params=1300, unquantizable_unique_params=300)
            previous = put("v88.json", plan)
            spec["route_capture"] = put("reuse", dict(inputs=spec | dict(plan_inputs=previous), routing_traces=spec["routing_traces"]))
            host = dict(unified_memory=False) if request.param == "lookup_host" else {}
            menu = dict(candidate_formats=dict(embedding=[fmt, "BF16"] + ["BF16_HOST"] * bool(host)), **host)
            plan.update(embedding=_plan_embedding(menu, cfg, header, [], 1),
                        quantizable_params=1256, unquantizable_unique_params=44, **host)
            spec["plan_inputs"] = put("v89.json", plan)
            grid = get_tessera_family(BF).payload_grid()
            recipe = served_recipe(grid, 1024, "dense")
            blob = encode_linear_planes(weight.float(), name=key, grid=grid, q256=1024, **vars(recipe))[0].blob
            ref = write(tmp_path, "lookup.tessera", blob)
            record = dict(file=ref["path"], rel_path=ref["path"], blob_bytes=len(blob), blob_sha256=ref["sha256"],
                          source_wire_sha256=ref["sha256"], identity=dict(unit=EMB, source=tensor_identity(weight),
                          calibration=None, recipe=dict(grid="BF16", q256=1024)))
            spec["embedding_wire"] = put("lookup.json", dict(inputs=dict(spec, image=QWEN4_PLAN_IMAGE),
                                                             catalog={fmt: {EMB: record}}))
        for j, (name, start, end) in enumerate([*bounds, (fixed, 0, 1)]):
            item = dict(block=name, start=start, end=end)
            block, members, formats = shard_roster(plan, topo, spec | item)
            modules = {profile.live_to_recipe_name(k): v for k, v in model.named_modules()}
            weights, _, packed = probe.block_projections(plan, block, members, modules, profile)
            catalog = {}
            for fmt in formats:
                family, rung = fmt.split("@")[0].split("_R")
                grid, q256 = get_tessera_family(family).payload_grid(), int(rung)
                recipe = served_recipe(grid, q256, "routed_moe" if packed else "dense")
                catalog[fmt] = {}
                for k, (unit, w) in enumerate(weights.items()):
                    filename = f"wire-{j}/{k}-{fmt}"
                    key = fmt, unit, bool(packed), tuple(w.shape), w.float().numpy().tobytes()
                    if key not in _STAGE1_BLOBS:
                        _STAGE1_BLOBS[key] = encode_linear_planes(w.float(), grid=grid, q256=q256, name=unit,
                            body=recipe.body, span=recipe.span, scale_plane=recipe.scale_plane,
                            window_bits=recipe.window_bits, window_seed=recipe.window_seed,
                            window_sigma=recipe.window_sigma, channel_sigma=recipe.channel_sigma)[0].blob
                    blob = _STAGE1_BLOBS[key]
                    ref = write(tmp_path, filename, blob)
                    catalog[fmt][unit] = dict(file=Path(filename).name, blob_sha256=ref["sha256"],
                        source_wire_sha256=ref["sha256"], blob_bytes=ref["byte_count"], identity=dict(source=tensor_identity(w), recipe=dict(q256=q256, **recipe.to_config())))
            parts.append(item | dict(wire_shard=put(f"wire-{j}/manifest.json", dict(inputs=spec | item, catalog=catalog))))
    for name, value in {"memory.max": str(16 << 30), "memory.current": "0",
                        "memory.stat": "anon 0\nfile 0\nshmem 0\nfile_dirty 0\nfile_writeback 0\n",
                        "membership": "0::/\n"}.items():
        (tmp_path / name).write_text(value)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
    monkeypatch.setattr(memory, "_host_memory_info", lambda: (32 << 30, 32 << 30))
    def guard(budget):
        return memory.CaptureMemoryGuard("cpu", cgroup_root=tmp_path, membership=tmp_path / "membership", device_bytes=budget)
    # The fixture teacher stays resident: install and release keep every layer.
    teacher = Mock(return_value=(model, profile, read_pin(tmp_path, spec["source_files"]), lambda *_: None,
                                 lambda _: None, lambda: dict(status="completed"), (0, 0), lambda: (0, 0)))
    snapshot = Mock(wraps=probe.pinned_snapshot)
    monkeypatch.setattr(probe, "streamed_teacher", teacher)
    monkeypatch.setattr(probe, "campaign_capture_guard", lambda device: guard((64 if pair else 2) << 20))
    monkeypatch.setattr(probe, "pinned_snapshot", snapshot)
    return SimpleNamespace(spec=spec, parts=parts, guard=guard, teacher=teacher, snapshot=snapshot,
                           forwards=forwards, stage=probe.stage1, model=model)
