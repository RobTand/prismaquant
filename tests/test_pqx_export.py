"""The export of a solved DeepSeek-V4.1 arm, from real pool bytes to a release: contract, authentication, streaming and byte accounting. CPU only, under 1 GiB.
Each solve is priced with the pinned vllm-pqx, so its source must be importable."""
import copy
import json
import os
from pathlib import Path
import re
import shutil
import stat
import threading

import pytest
import torch

from prismaquant import io_engine, pact_campaign, pqx_export, pqx_release_compiler as pqx_compile, pqx_runtime
from prismaquant.fp8_block_decode import dequant_fp8_block_weight
from prismaquant.pact_v2_cli import replay_proposal_bytes
from prismaquant.pqx_release_compiler import build_physical_owner_map, read_checkpoint_headers
from prismaquant.pqx_spec import read_pqx_sidecar
from prismaquant.urtq_spec import validate_pqx_1_0
from tests.pqx_dsv41_fixtures import KV, MENU, RESERVE, assignment_of, campaign, pool_unit, sha, solve, solve_spec, text_config

SUFFIXES, STRIP = ("ext.trellis", "urtq1", "su", "sv"), dict(strip_suffixes=(".ffn.gate.bias_vl",))


@pytest.fixture(scope="module", autouse=True)
def _host_pqx_export_runner():
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("prismaquant.pact_campaign_io.CONTAINER_MARKERS", ())
        mp.delenv("PACT_IMAGE_DIGEST", raising=False)
        yield


def export(root, arm="tier-384", name="out", **change):
    pinned = lambda name: dict(path=name, sha256=sha((root / name).read_bytes()))
    solve_ref = pinned("solved/tiered_frontier.json")
    spec = dict(lane="pqx", solved=solve_ref, approved_solve_sha256=solve_ref["sha256"], arm=arm, pool="pool", source_sha256=pinned("source_sha256.json"), workers=2) | change
    (root / "export.json").write_text(json.dumps(spec))
    pact_campaign.main(["export-arm", str(root / "export.json"), str(root / name)])
    return root / name / "release", json.loads((root / name / "export.json").read_bytes())


def tensors_of_file(path):
    blob = path.read_bytes()
    return json.loads(blob[8:8 + int.from_bytes(blob[:8], "little")]).keys()


def tensors_of(folder):
    """``{name: (type, shape, bytes)}`` of every tensor file below a folder, read with no code under test."""
    out = {}
    for path in sorted(folder.rglob("*.safetensors")):
        blob = path.read_bytes()
        at = 8 + int.from_bytes(blob[:8], "little")
        for name, h in json.loads(blob[8:at]).items():
            if name != "__metadata__":
                assert name not in out, name
                out[name] = h["dtype"], h["shape"], blob[at + h["data_offsets"][0]:at + h["data_offsets"][1]]
    return out


def leftovers(root):
    return [p.name for p in root.iterdir() if p.name.startswith(".") or p.name == "out"]


@pytest.mark.parametrize("topology,arm", [("tp1", "tier-368"), ("tp2", "tier-384"), ("ep2", "tier-640"), ("pp2", "tier-384")])
def test_an_export_holds_the_selected_pool_bytes_and_the_release_contract(tmp_path, topology, arm):
    plan, docs = campaign(tmp_path, topology)
    solved = solve(tmp_path, docs)["arms"][arm]
    release, record = export(tmp_path, arm, shard_size_mb=1)
    got, source, chosen = tensors_of(release), tensors_of(tmp_path / "source"), assignment_of(tmp_path, solved)
    want = {}
    for unit, fmt in chosen.items():  # Each leaf has the exact pool bytes of its selected cell, under the name of the runtime.
        part, local = pool_unit(unit)
        cell = tensors_of((tmp_path / "pool" / part / local).parent)
        want |= {f"{unit}.{s}": cell[f"{'head' if unit == 'lm_head' else unit}|{fmt}.{s}"] for s in SUFFIXES}
    assert {f"layers.1.attn.wo_a.g{g}.su" for g in range(8)} | {"lm_head.ext.trellis"} <= want.keys() and not any(k.startswith("head.") for k in got)
    for name, (dtype, shape, data) in source.items():
        if name.removesuffix(".weight").removesuffix(".scale") in {k.removesuffix(".weight") for k in (*plan["source_keys"].values(), *(r["tensor"] for r in plan["expert_units"].values()))}:
            continue
        if re.match(r"vision|aligner|image_|mtp", name) or name.endswith("bias_vl") or re.search(r"(engram[.]wkv|indexer[.]wq_b)[.]scale", name):
            continue
        if re.search(r"(engram[.]wkv|indexer[.]wq_b)[.]weight", name):  # Widened to BF16 with the decoder of the source, on the whole matrix.
            scale = source[name.removesuffix("weight") + "scale"]
            codes, grid = (torch.frombuffer(bytearray(d), dtype=torch.uint8).view(s) for d, s in ((data, shape), (scale[2], scale[1])))
            full = dequant_fp8_block_weight(codes.view(torch.float8_e4m3fn), grid, (32, 32))
            exact = codes.view(torch.float8_e4m3fn).double() * (2.0 ** (grid.double() - 127)).repeat_interleave(32, 0)[:shape[0]].repeat_interleave(32, 1)[:, :shape[1]]
            assert torch.equal(full.double(), exact)
            dtype, data = "BF16", full.view(torch.uint8).numpy().tobytes()
        want[re.sub(r"[.]gate[.]bias$", ".gate.e_score_correction_bias", name)] = dtype, shape, data
    assert got == want
    # The two tables are files of their own, and embed.weight has a shard of its own.
    assert tensors_of(release / "engram").keys() == {f"layers.{i}.engram.embed.{p}" for i in (0, 1) for p in ("weight", "scale")}
    shards, markers, _, _ = read_checkpoint_headers(release)
    index = json.loads((release / "model.safetensors.index.json").read_bytes())
    assert index["weight_map"] == {k: f for f, s in shards.items() for k in s["tensors"]} and not any("engram.embed" in k for k in index["weight_map"])
    assert [f for f, s in shards.items() if "embed.weight" in s["tensors"]] == ["model-00001-of-%05d.safetensors" % len(shards)] and len(shards["model-00001-of-%05d.safetensors" % len(shards)]["tensors"]) == 1
    assert all(len({re.match(r"(layers[.]\d+[.])?", k)[0] for k in s["tensors"]}) == 1 for s in shards.values())  # No shard has two layers.
    config, sidecar = json.loads((release / "config.json").read_bytes()), read_pqx_sidecar(release)
    text = json.loads((tmp_path / "source/config.json").read_bytes())["text_config"]
    assert config["architectures"] == ["DeepseekV41ForCausalLM"] and config["tie_word_embeddings"] is config["text_config"]["tie_word_embeddings"] is False
    assert config["text_config"] == text and config["vision_config"] == dict(hidden_size=16)
    summary, boundary = config["quantization_config"], "moe_tp_fp32_partial" if topology == "tp2" else "moe_reference_boundaries"
    assert summary["must_understand"] == sorted(["custom_rotation", "per_expert_mixed_k", "urtq1", boundary]) == record["must_understand"]
    assert validate_pqx_1_0(config, sidecar, shards, markers) == sorted(["custom_rotation", "per_expert_mixed_k", "urtq1"])
    # Every byte of the solved arm is on disk, and the ranks hold what the solver placed.
    assert record["delta_bytes"] == [0] * (1 + len(solved["resident_by_rank"])) and record["resident_by_rank"] == solved["resident_by_rank"]
    assert record["stored_bytes"] == solved["wire_bytes"] == sum(len(d) for _, _, d in got.values()) and record["topology"] == topology
    sums = (release / "SHA256SUMS").read_text()
    assert sums == "".join(f"{sha((release / n).read_bytes())}  {n}\n" for n in sorted(str(p.relative_to(release)) for p in release.rglob("*") if p.is_file() and p.name != "SHA256SUMS"))
    assert record["serve"]["env"] == dict(PQX_RELEASE_SHA256=sha(sums.encode()), PQX_EMBED_MODE="nvme" if topology == "tp1" else "resident", PQX_ENGRAM_MODE="nvme",
                                          PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    assert record["runtime"] == pqx_runtime.identity() and record["use"] == "release" and record["decision_sha256"] == sha((tmp_path / "decision.json").read_bytes())
    told = record["conditions"]
    assert "flip_mu" not in told
    assert (told["admission_limit_bytes"], told["max_model_len"]) == (108 << 30, 8192)
    assert (told["context_tokens"], told["sequences"], told["kv_cache_bytes"]) == (8192, 1, KV) and told["required_mem_available_bytes"] == solved["required_mem_available_bytes"]
    assert (record["dense_mix"], told["memory_basis"], bool(told["envelope"]) and "dense_bits" in told["envelope"]) == (
        ("pact", "MEASURED", False) if topology == "tp1" else ("pact", "UNMEASURED", False))
    assert told["free_floor_bytes"] == 6 << 30 and told["embed_mode"] == record["serve"]["env"]["PQX_EMBED_MODE"]
    if topology == "tp2":
        assert told["reserve_bytes"] == told["reserve_floor_bytes"] == 18 << 30
        assert told["reserve_basis"] == "tp2_projected_non_kv" and told["mem_available_basis"] == "minimum_across_hosts"
    elif topology != "tp1":
        assert told["reserve_bytes"] == told["reserve_floor_bytes"] == RESERVE
        assert told["reserve_basis"] == "tp1_reserve_plus_runtime_buffers"
        assert told["mem_available_basis"] == "minimum_across_hosts"
    assert "engram/L0.safetensors" in sums and "tokenizer.json" in sums and (release / "encoding/encoding.py").read_bytes() == (tmp_path / "source/encoding/encoding.py").read_bytes()


@pytest.mark.parametrize("mu", [0, .97])
def test_export_records_explicit_flip_weight(tmp_path, mu):
    _, docs = campaign(tmp_path)
    solve(tmp_path, docs, flip_mu=mu, target_rungs=[336], uniform_rungs=[])
    _, record = export(tmp_path, "tier-336", experiment=True)
    assert record["conditions"]["flip_mu"] == mu


def _flip(path, name):
    """Change one bit of one tensor. The size and the header stay."""
    blob = bytearray(path.read_bytes())
    at = 8 + int.from_bytes(blob[:8], "little")
    blob[at + json.loads(bytes(blob[8:at]))[name]["data_offsets"][0]] ^= 1
    path.write_bytes(blob)


@pytest.fixture(scope="module")
def solved(tmp_path_factory):
    root = tmp_path_factory.mktemp("campaign")
    _, docs = campaign(root, "tp2")
    return root, solve(root, docs)


def test_changed_pool_bytes_never_reach_a_release(solved, capsys):
    root, out = solved
    chosen = assignment_of(root, out["arms"]["tier-384"])
    unit = "layers.0.ffn.experts.1.w2"
    other = next(f for f in MENU if f != chosen[unit])
    part, local = pool_unit(unit)
    path = root / "pool" / part / f"{local}.safetensors"
    good = path.read_bytes()
    body = 8 + int.from_bytes(good[:8], "little")
    records = json.loads(good[8:body])
    a, b = (f"{unit}|{chosen[unit]}.{s}" for s in ("su", "sv"))
    swapped = json.dumps(records | {a: records[a] | dict(shape=records[b]["shape"][::-1])}).encode()
    faults = [
        (lambda: _flip(path, f"{unit}|{chosen[unit]}.su"), "the bytes differ from the digest of the marker"),
        (lambda: _flip(path, f"{unit}|{other}.su"), "the bytes differ from the digest of the marker"),  # An unselected cell of the same file.
        (lambda: path.write_bytes(good[:-4]), "ffn_experts_w2.safetensors"), (path.unlink, "missing or extra files"),
        (lambda: path.write_bytes(good[:body] + good[body:][::-1]), "the bytes differ from the digest of the marker"),
        (lambda: path.write_bytes(len(swapped).to_bytes(8, "little") + swapped + good[body:]), "ffn_experts_w2|scale header|logical shape"),
    ]
    for fault, pattern in faults:
        fault()
        with pytest.raises(SystemExit):
            export(root)
        assert re.search(pattern, capsys.readouterr().err), pattern
        assert leftovers(root) == []
        path.write_bytes(good)
    export(root, name="good")


def test_a_pool_that_changes_after_its_check_is_caught_on_disk(solved, monkeypatch, capsys):
    """The copy opens the file again. Bytes that change between the check and the copy differ from the pin in the written shard."""
    root, out = solved
    unit, fmt = next((u, f) for u, f in assignment_of(root, out["arms"]["tier-384"]).items() if ".experts." in u)
    part, local = pool_unit(unit)
    path = root / "pool" / part / f"{local}.safetensors"
    good, checked = path.read_bytes(), pqx_export.pool_tensor_digests

    def then_change(name, *args):
        digests = checked(name, *args)
        if name == str(path):
            _flip(path, f"{unit}|{fmt}.sv")
        return digests

    monkeypatch.setattr(pqx_export, "pool_tensor_digests", then_change)
    with pytest.raises(SystemExit):
        export(root)
    assert f"{unit}.sv: written span differs from its selected pin" in capsys.readouterr().err and leftovers(root) == []
    path.write_bytes(good)


def test_changed_source_bytes_never_reach_a_release(solved, capsys):
    root, _ = solved
    export(root, name="before")
    for name in ("layers.1.attn_norm.weight", "layers.0.engram.embed.scale", "layers.0.engram.wkv.scale"):  # Copied, in a table file, and widened.
        path = next(p for p in (root / "source").glob("*.safetensors") if name in tensors_of_file(p))
        good = path.read_bytes()
        _flip(path, name)
        with pytest.raises(SystemExit):
            export(root)
        assert f"{path.name}: sha256 mismatch" in capsys.readouterr().err and leftovers(root) == []
        path.write_bytes(good)


def test_an_interrupted_export_leaves_no_release(solved, monkeypatch, capsys):
    root, _ = solved
    real, seen = pqx_compile._publish_bytes, []

    def fail(path, data):
        seen.append(path.name)
        if path.name == "SHA256SUMS":
            seen.append(sorted(p.name for p in path.parent.iterdir()))
            raise OSError("the disk is full")
        return real(path, data)

    monkeypatch.setattr(pqx_compile, "_publish_bytes", fail)
    with pytest.raises(SystemExit):
        export(root)
    # The manifest is the last file, and only a rename gives the release its name.
    assert "the disk is full" in capsys.readouterr().err and leftovers(root) == [] and "model.safetensors.index.json" in seen[-1] and "engram" in seen[-1]


def test_an_export_is_a_bounded_stream_with_equal_bytes_for_any_worker_count(solved, monkeypatch):
    """Each shard is on disk before the last one starts, at most ``workers`` shards are open, two are open at the same time, and no tensor is loaded."""
    root, out = solved
    write, lock, open_now, peak, finished, both = pqx_compile._write_planes, threading.Lock(), set(), [], [], threading.Barrier(2)
    met = []

    def watched(destination, planes, pins):
        assert all(isinstance(p, pqx_compile.Plane) for p in planes.values())
        with lock:
            open_now.add(destination.name)
            peak.append(len(open_now))
            first = len(peak) <= 2
        if first:
            met.append(both.wait(60))  # Both threads get here before either writes.
        done = write(destination, planes, pins)
        with lock:
            open_now.remove(destination.name)
            finished.append((destination.name, len(peak)))
        return done

    def no_load(*args, **kwargs):
        raise AssertionError("an export loads no tensor file")

    monkeypatch.setattr(pqx_compile, "_write_planes", watched)
    monkeypatch.setattr("safetensors.safe_open", no_load)
    release, _ = export(root, name="stream", shard_size_mb=1)
    assert sorted(met) == [0, 1] and max(peak) == 2 and finished[0][1] < len(peak) == len(finished) > 5
    monkeypatch.setattr(pqx_compile, "_write_planes", write)
    alone, _ = export(root, name="alone", shard_size_mb=1, workers=1)
    files = lambda d: {p.relative_to(d): p.read_bytes() for p in d.rglob("*") if p.is_file()}
    assert files(release) == files(alone)


def test_a_control_and_an_unsolved_arm_need_a_word(tmp_path, capsys):
    escaped = {("layers.1.ffn.experts.2.w2", MENU[1])}
    _, docs = campaign(tmp_path, "tp2", escaped=escaped)
    solve(tmp_path, docs, uniform_repair_next_rung=True)
    for arm, change, pattern in (("uniform-384-repaired", {}, "has the use control"), ("uniform-384", dict(control=True), "refused_escaped_cells"), ("tier-1", {}, "unknown arm"),
                                 ("tier-384", dict(extra=1), "PQX export fields")):
        with pytest.raises(SystemExit):
            export(tmp_path, arm, **change)
        assert pattern in capsys.readouterr().err
    release, record = export(tmp_path, "uniform-384-repaired", control=True)
    assert record["use"] == "control" and record["delta_bytes"] == [0, 0, 0]
    leaf = read_pqx_sidecar(release)
    rate = lambda u: (leaf["leaf_defaults"] | leaf["leaf_overrides"].get(u, {}))["bits_per_weight"]
    assert [rate(f"layers.1.ffn.experts.{e}.w2") for e in range(4)] == [1.5, 1.5, 2, 1.5]


def test_an_export_needs_the_priced_checkpoint_and_pool(solved, capsys):
    root, _ = solved
    config = root / "source/config.json"
    good = config.read_bytes()
    config.write_bytes(good + b" ")
    with pytest.raises(SystemExit):
        export(root)
    assert "SHA-256 mismatch" in capsys.readouterr().err
    config.write_bytes(good)
    with pytest.raises(SystemExit):
        export(root, solved=dict(path="solved/tiered_frontier.json", sha256="0" * 64), approved_solve_sha256="0" * 64)
    assert "SHA-256 mismatch" in capsys.readouterr().err and leftovers(root) == []


def test_accounting_sees_a_missing_byte(solved):
    root, out = solved
    release, record = export(root, name="count")
    plan = json.loads((root / "plan/plan_inputs.json").read_bytes())
    split = ("embed.weight", ".attn.attn_sink", ".engram.wkv.weight")
    assert pqx_export.release_bytes(release, plan, split, "vllm-pqx") == (record["stored_bytes"], record["resident_by_rank"])
    # The attention sink is 8 F32 values, half on each rank. Without the split each rank would hold 16 B more in each of 2 layers.
    whole = pqx_export.release_bytes(release, plan, ("embed.weight", ".engram.wkv.weight"), "vllm-pqx")[1]
    assert [a - b for a, b in zip(whole, record["resident_by_rank"])] == [32, 32]


@pytest.mark.parametrize("code,scale,ok", [(1, 10, True), (126, 245, True), (127, 120, False), (255, 120, False), (1, 9, False), (1, 246, False), (1, 255, False)])
def test_widening_is_exact_or_refused(tmp_path, code, scale, ok):
    w, s = torch.full((70, 40), code, dtype=torch.uint8), torch.full((3, 2), scale, dtype=torch.uint8)
    (tmp_path / "w").write_bytes(b"xx" + w.numpy().tobytes())
    (tmp_path / "s").write_bytes(s.numpy().tobytes())
    planes = pqx_compile.Plane("F8_E4M3", (70, 40), str(tmp_path / "w"), 2, 2802), pqx_compile.Plane("F8_E8M0", (3, 2), str(tmp_path / "s"), 0, 6)
    pins = [sha(t.numpy().tobytes()) for t in (w, s)]
    if not ok:
        with pytest.raises(ValueError, match="cannot be widened exactly"):
            pqx_export.widen_plane(*planes, (32, 32), tmp_path / "out", pins, rows=32)
        return
    plane, digest = pqx_export.widen_plane(*planes, (32, 32), tmp_path / "out", pins, rows=32)  # Three passes: 32, 32 and 6 rows.
    assert digest == sha((tmp_path / "out").read_bytes())
    for i in (0, 1):
        with pytest.raises(ValueError, match="differ from the checked source"):
            pqx_export.widen_plane(*planes, (32, 32), tmp_path / f"bad{i}", [p if i != j else "0" * 64 for j, p in enumerate(pins)], rows=32)
    got = torch.frombuffer(bytearray((tmp_path / "out").read_bytes()), dtype=torch.bfloat16)
    assert plane.shape == (70, 40) and plane.end == 5600 and torch.equal(got.double(), w.view(torch.float8_e4m3fn).double().view(-1) * 2.0 ** (scale - 127))


# ---- the R2 audits: every byte, every claim and every setting of a release has a proof ----
def _refused(capsys, root, pattern, arm="tier-384", **change):
    with pytest.raises(SystemExit):
        export(root, arm, **change)
    err = capsys.readouterr().err
    assert re.search(pattern, err), (pattern, err)
    assert leftovers(root) == []


@pytest.mark.parametrize("change,pattern", [
    ("weight", "the bytes that were widened differ from the checked source"), ("scale", "the bytes that were widened differ from the checked source"),
    ("scratch", "written span differs from its selected pin"), ("link", "symbolic links")])
def test_a_widened_tensor_that_changes_after_its_check_is_refused(solved, monkeypatch, capsys, change, pattern):
    """The shard passes its digest, and then one bit of the weight, the scale or the scratch file changes, or the shard becomes a link to equal bytes."""
    root, _ = solved
    real, name, shards = pqx_export.widen_plane, "layers.0.attn.indexer.wq_b.weight", sorted((root / "source").glob("*.safetensors"))
    good, hit = {p: p.read_bytes() for p in shards}, []

    def then_change(weight, scale, block, path, *args, **kwargs):
        first = not hit
        hit.append(path)
        source = Path((scale if change == "scale" else weight).path)
        if first and change in ("weight", "scale"):
            _flip(source, name if change == "weight" else name.removesuffix("weight") + "scale")
        if first and change == "link":
            source.rename(root / "elsewhere")
            source.symlink_to(root / "elsewhere")
        done = real(weight, scale, block, path, *args, **kwargs)
        if first and change == "scratch":
            blob = bytearray(path.read_bytes())
            blob[5] ^= 1
            path.write_bytes(blob)
        return done

    monkeypatch.setattr(pqx_export, "widen_plane", then_change)  # The first widened tensor by name is ``name``.
    try:
        _refused(capsys, root, pattern, workers=1)
        assert hit
    finally:
        for path, data in good.items():
            path.unlink()
            path.write_bytes(data)
        (root / "elsewhere").unlink(missing_ok=True)


def test_each_source_file_needs_an_approved_digest(solved, capsys):
    """A null, malformed, missing or extra digest is refused, and so is a map that the approved solve does not have."""
    root, _ = solved
    path, source = root / "source_sha256.json", root / "source"
    good, headers = path.read_bytes(), read_checkpoint_headers(root / "source")[0]
    sums, needed = json.loads(good), {"tokenizer.json", "encoding/encoding.py"}
    shard = next(iter(headers))
    assert pqx_export.check_source_files(source, sums, headers, needed).keys() == needed
    for name in (shard, "tokenizer.json", "encoding/encoding.py"):
        for bad in (None, "", "0" * 63, "A" * 64, 5, ["0" * 64]):
            with pytest.raises(ValueError, match="needs the SHA-256 of each source shard and each copied file"):
                pqx_export.check_source_files(source, sums | {name: bad}, headers, needed)
        with pytest.raises(ValueError, match="needs the SHA-256 of each"):
            pqx_export.check_source_files(source, {k: v for k, v in sums.items() if k != name}, headers, needed)
        path.write_text(json.dumps(sums | {name: None}))  # The pin of the export follows the edit. The solve has the approved map.
        _refused(capsys, root, "the approved solve is for another source_sha256")
        path.write_bytes(good)
    with pytest.raises(ValueError, match="and of nothing else"):
        pqx_export.check_source_files(source, sums | {"notes.txt": "0" * 64}, headers, needed)


def test_a_changed_tokenizer_and_a_missing_prompt_encoder_are_refused(solved, monkeypatch, capsys):
    root, _ = solved
    source = root / "source"
    token, encoder = source / "tokenizer.json", source / "encoding/encoding.py"
    good = {p: p.read_bytes() for p in (token, encoder)}
    for path in good:
        path.write_bytes(good[path] + b" ")
        _refused(capsys, root, f"{path.name}: the source file differs from its approved digest")
        path.unlink()
        _refused(capsys, root, "needs the SHA-256 of each source shard and each copied file|a release needs this file of the source")
        path.write_bytes(good[path])
    (source / "added.json").write_text("{}")  # A file that nobody approved.
    _refused(capsys, root, "and of nothing else: .'added.json'")
    (source / "added.json").unlink()
    encoder.parent.rename(root / "outside")  # The folder of the encoder is a link to the same bytes.
    encoder.parent.symlink_to(root / "outside", target_is_directory=True)
    _refused(capsys, root, "encoding/encoding.py: a release needs this file of the source, not behind a link")
    encoder.parent.unlink()
    (root / "outside").rename(encoder.parent)
    checked = pqx_export.check_source_files

    def then_change(*args):
        assets = checked(*args)
        token.write_text('{"changed": 1}')
        return assets

    monkeypatch.setattr(pqx_export, "check_source_files", then_change)
    _refused(capsys, root, "asset tokenizer.json differs from its pin")
    token.write_bytes(good[token])


def _forge(root, change):
    """Change the summary as its owner can. The spec then pins and approves the changed file, so only the content can refuse it."""
    path = root / "solved/tiered_frontier.json"
    doc = json.loads(path.read_bytes())
    change(doc)
    path.write_text(json.dumps(doc))


def _forge_file(root, doc, arm, field, change):
    """Change one file of an arm, and pin it again in the summary."""
    row = doc["arms"][arm]
    ref = row[field] if field in row else next(iter(row["points"].values()))[field]
    path = root / "solved" / ref["path"]
    content = json.loads(path.read_bytes())
    change(content)
    path.write_text(json.dumps(content, sort_keys=True, separators=(",", ":")))
    ref["sha256"] = sha(path.read_bytes())


def _swap(assignment, stack="layers.0.ffn.experts"):
    """Exchange the rates of two experts of one stack. The mean, the bytes and the rank totals stay."""
    rate = lambda e: assignment[f"{stack}.{e}.w1"]
    a, b = next((a, b) for a in range(4) for b in range(a) if rate(a) != rate(b))
    for w in ("w1", "w2", "w3"):
        assignment[f"{stack}.{a}.{w}"], assignment[f"{stack}.{b}.{w}"] = assignment[f"{stack}.{b}.{w}"], assignment[f"{stack}.{a}.{w}"]


def test_a_forged_summary_or_file_of_a_solve_is_refused(solved, capsys):
    root, out = solved
    tree = {p: p.read_bytes() for p in (root / "solved").rglob("*.json")}
    tier = "tier-384"

    def whole(doc):  # The frontier, the assignment and the proposal agree with each other. Only a fresh solve can tell.
        _forge_file(root, doc, tier, "assignment", _swap)
        _forge_file(root, doc, tier, "frontier", lambda f: _swap(f["points"][0]["assignment"]))
        row = doc["arms"][tier]
        frontier, ref = json.loads((root / "solved" / row["frontier"]["path"]).read_bytes()), next(iter(row["points"].values()))["proposal"]
        raw = replay_proposal_bytes(frontier, frontier["points"][0], row["frontier"]["sha256"])
        (root / "solved" / ref["path"]).write_bytes(raw)
        ref["sha256"] = sha(raw)

    cases = [
        (lambda d: _forge_file(root, d, tier, "assignment", _swap), tier, "the assignment is not that of the solved point"),
        (whole, tier, "replay"),
        (lambda d: _forge_file(root, d, tier, "schedule", lambda s: s["blocks"].reverse()), tier, "another schedule than the planned one"),
        (lambda d: _forge_file(root, d, tier, "proposal", lambda p: p.update(extra=1)), tier, "the replay proposal is not that"),
        (lambda d: d["arms"]["uniform-384"].update(use="release"), "uniform-384", "the summary row differs from its solve"),
        (lambda d: d["arms"].update({tier: d["arms"]["tier-640"]}), tier, "another schedule than the planned one"),
        (lambda d: d["arms"].update({"tier-999": d["arms"][tier]}), "tier-999", "another schedule than the planned one"),
        (lambda d: d["arms"][tier].update(routed_mean_bpw="1"), tier, "the summary row differs from its solve"),
        (lambda d: d["arms"][tier].update(required_mem_available_bytes=[1, 1]), tier, "the summary row differs from its solve"),
        (lambda d: d["arms"][tier].update(dense_mix="other"), tier, "the summary row differs from its solve"),
        (lambda d: d.update(resident_caps=[1 << 40] * 2), tier, "the summary differs from the arms that its inputs plan"),
        (lambda d: d["deployment"]["args"].remove("--enforce-eager"), tier, "the summary differs from the arms that its inputs plan"),
        (lambda d: d["inputs"].update(kv_cache_bytes=2 * KV), tier, "the summary differs from the arms that its inputs plan"),
        (lambda d: d["inputs"].update(routing_prior_beta=0.5), tier, "summary inputs\\['routing_prior_beta'\\] differs from priced inputs"),
        (lambda d: d["runtime"].update(commit="0" * 40), tier, "priced with the pinned runtime"),
        (lambda d: d["inputs"].pop("runtime"), tier, "priced with the pinned runtime"),
        (lambda d: d["decision"].update(sha256=sha(b"other")), tier, "the decision record does not approve these prices"),
        (lambda d: d["decision"].update(unknown=True), tier, "decision needs a SHA-256 pin"),
        (lambda d: d["inputs"]["b2_pool"]["source_sha256"].update(sha256=sha(b"other")), tier, "the approved solve is for another source_sha256"),
    ]
    for change, arm, pattern in cases:
        _forge(root, change)
        _refused(capsys, root, pattern, arm)
        for path, data in tree.items():
            path.write_bytes(data)
    _refused(capsys, root, "the solve is not the approved one", approved_solve_sha256="0" * 64)
    _refused(capsys, root, "PQX export fields", **{"approve": 1})
    _refused(capsys, root, "has the use control, so its export must say control: true", "uniform-384")
    _refused(capsys, root, "has the use control, so its export must say control: true", "uniform-384", experiment=True)
    _, record = export(root, "uniform-384", name="control", control=True)
    assert record["use"] == "control"


def test_an_estimate_never_exports_and_joint_pact_exports_as_release(tmp_path, capsys):
    """Without the slab slots of the runtime the byte difference is a false zero; a joint PACT arm exports as a release with 0 B delta."""
    _, docs = campaign(tmp_path)
    spec = solve_spec(tmp_path, docs)
    del spec["runtime"]
    (tmp_path / "solve.json").write_text(json.dumps(spec))
    pact_campaign.main(["solve", str(tmp_path / "solve.json"), str(tmp_path / "solved")])
    rough = json.loads((tmp_path / "solved/tiered_frontier.json").read_bytes())["arms"]["tier-368"]
    for word in ({}, dict(control=True), dict(experiment=True)):
        _refused(capsys, tmp_path, "priced with the pinned runtime", "tier-368", **word)
    # Re-pinning an estimate summary to claim runtime="vllm-pqx" must fail closed against prices.json.
    _forge(tmp_path, lambda d: (d["inputs"].update(runtime="vllm-pqx"), d.update(runtime=pqx_runtime.identity())))
    _refused(capsys, tmp_path, "summary inputs\\['runtime'\\] differs from priced inputs", "tier-368")
    (tmp_path / "solved").rename(tmp_path / "estimate")
    exact = solve(tmp_path, docs, target_resident_bytes=["cap"])
    assert exact["arms"]["tier-368"]["wire_bytes"] == rough["wire_bytes"] and exact["arms"]["tier-368"]["resident_by_rank"][0] > rough["resident_by_rank"][0]
    _, record = export(tmp_path, "pact-cap")
    assert (record["use"], record["dense_mix"], record["delta_bytes"]) == ("release", "pact", [0, 0])


TABLES = lambda embed=None, *engram: [dict(tensor=f"layers.{i}.engram.embed.weight", tier=t) for i, t in enumerate(engram)] + ([dict(tensor="embed.weight", tier=embed)] if embed else [])


def test_the_table_settings_are_names_of_the_runtime():
    """The runtime reads ``rdma`` and ``host_ram``. A cut of ``local_`` gave ``remote_rdma`` and ``host_pinned``, which it refuses."""
    modes = lambda *a: pqx_export.serve_modes(TABLES(*a), "embed.")
    assert modes("local_nvme", "local_nvme", "local_nvme") == dict(PQX_EMBED_MODE="nvme", PQX_ENGRAM_MODE="nvme")
    assert modes("host_pinned", "remote_rdma", "remote_rdma") == dict(PQX_EMBED_MODE="host_ram", PQX_ENGRAM_MODE="rdma")
    assert modes("remote_rdma", "local_nvme") == dict(PQX_EMBED_MODE="rdma", PQX_ENGRAM_MODE="nvme")
    assert modes(None, "local_nvme") == dict(PQX_EMBED_MODE="resident", PQX_ENGRAM_MODE="nvme") and modes("resident") == dict(PQX_EMBED_MODE="resident")
    for bad in (("local_nvme", "local_nvme", "remote_rdma"), (None, "resident"), (None, "host_pinned"), ("disk",)):  # Two Engram tiers never collapse to the first one.
        with pytest.raises(ValueError, match="no table settings"):
            modes(*bad)


@pytest.mark.parametrize("gated", [True, False])
def test_release_bytes_are_those_of_the_price_for_every_placement(monkeypatch, gated):
    """Resident tables on their owners, replicated and split units, and two or three roles, against the bytes that the solver charges."""
    from prismaquant.pqx_schedule import pqx_cohorts, validate_pqx_assignment
    from prismaquant.pqx_spec import pqx_fixed_bytes
    from prismaquant.urtq_spec import urtq_linear_bytes

    roles = ("gate_proj", "up_proj", "down_proj") if gated else ("up_proj", "down_proj")
    unit = lambda k, n, **extra: dict(in_features=k, out_features=n, **extra)
    units = {f"layers.0.mlp.experts.{e}.{p}": unit(*((64, 128) if p == "down_proj" else (128, 64)), structure="routed_moe", tp_axis="row" if p == "down_proj" else "column") for e in range(4) for p in roles}
    units |= {"layers.0.attn.a": unit(128, 64, structure="dense", tp_axis="replicated"), "layers.0.attn.b": unit(128, 64, structure="dense"),
              "layers.0.attn.c": unit(128, 64, structure="dense", tp_axis="column"), "layers.0.attn.d": unit(128, 64, structure="dense", tp_axis="row"), "layers.0.attn.g": unit(128, 64, structure="dense", rank=1)}
    tables = [dict(tensor="t.weight", kind="raw", tier="resident", ranks=[0, 1], disk_bytes=1000), dict(tensor="u.weight", kind="raw", tier="resident", rank=1, disk_bytes=300),
              dict(tensor="v.weight", kind="raw", tier="local_nvme", disk_bytes=70000)]
    spans = {"t.weight": 900, "t.scale": 100, "u.weight": 300, "v.weight": 70000, "norm.weight": 48}
    for name, u in units.items():
        size = urtq_linear_bytes(u["in_features"], u["out_features"], 2)
        spans |= {f"{name}.ext.trellis": size.trellis_bytes, f"{name}.su": 2 * u["in_features"], f"{name}.sv": 2 * u["out_features"], f"{name}.urtq1": 4}
    monkeypatch.setattr(pqx_export, "_file_bytes", lambda release: dict(spans))
    got = pqx_export.release_bytes(None, dict(release_topology="tp2", units=units, tables=tables, gated=gated), (), "vllm-pqx")
    tokens = dict(compat_profile="extended", must_understand=["per_expert_mixed_k"])
    wire, held = validate_pqx_assignment(dict.fromkeys(units, "URTQ1_KA2_M0000"), units, pqx_cohorts(units, gated, **tokens)[1], gated, 2, runtime="vllm-pqx", include_moe_tables=True, **tokens)
    fixed, base = pqx_fixed_bytes(dict(fixed_wire=48, fixed_resident=[48, 48], tables=tables, unified_memory=True))
    assert got == (wire + fixed, [a + b for a, b in zip(held, base)])


def test_the_provenance_scan_reads_the_table_files_in_folders(solved):
    root, _ = solved
    release, _ = export(root, name="scan")
    copy_ = root / "scan_copy"
    shutil.copytree(release, copy_)
    pqx_compile.scan_provenance(copy_, dict(host=["secret-host"]))
    path = copy_ / "engram/L1.safetensors"
    blob = path.read_bytes()
    size = 8 + int.from_bytes(blob[:8], "little")
    path.chmod(0o644)
    for change, pattern in ((dict(__metadata__=dict(calibration="x")), "provenance field 'calibration' in engram/L1.safetensors __metadata__"),
                            (dict(__metadata__=dict(note="made on secret-host")), "provenance value")):
        head = json.dumps(json.loads(blob[8:size]) | change).encode()
        path.write_bytes(len(head).to_bytes(8, "little") + head + blob[size:])
        with pytest.raises(ValueError, match=pattern):
            pqx_compile.scan_provenance(copy_, dict(host=["secret-host"]))


# ---- the owner map of a served release ----
def test_the_owner_map_names_groups_head_and_fixed_tensors(solved):
    root, _ = solved
    plan, (headers, *_) = json.loads((root / "plan/plan_inputs.json").read_bytes()), read_checkpoint_headers(root / "source")
    owners = build_physical_owner_map(plan, headers, **STRIP)
    groups = [f"layers.0.attn.wo_a.g{g}" for g in range(8)]
    assert all(owners["recipe_to_leaf"][u] == u for u in plan["units"]) and owners["has_separate_lm_head"]
    assert [owners["paired_source_scales"][g] for g in groups] == ["layers.0.attn.wo_a.scale"] * 8 and owners["direct_source_keys"].count("layers.0.attn.wo_a.weight") == 1
    entry = owners["expected_leaves"][groups[3]]
    assert (entry["in_f"], entry["out_f"], entry["allow_half_bits"], entry["native_half_bits"]) == (64, 16, False, True)
    routed = owners["expected_leaves"]["layers.0.ffn.experts.1.w2"]
    assert routed["allow_half_bits"] is True and "native_half_bits" not in routed and routed["moe_role"] == ("layers.0.ffn.experts", 1, "w2")
    with pytest.raises(ValueError, match="partial component exclusion"):  # Only a declared suffix can leave a module.
        build_physical_owner_map(plan, headers)
    fixed = owners["fixed_tensors"]
    assert fixed["layers.0.ffn.gate.e_score_correction_bias"] == dict(source="layers.0.ffn.gate.bias") and "layers.0.ffn.gate.bias" not in fixed
    assert fixed["layers.0.engram.wkv.weight"] == dict(source="layers.0.engram.wkv.weight", scale="layers.0.engram.wkv.scale") and "layers.0.engram.wkv.scale" not in fixed
    assert owners["expected_leaves"]["layers.0.engram.wkv.weight"]["dtype"] == "BF16"
    assert build_physical_owner_map(plan | dict(units={u: v | dict(q_half_bits=False, allow_half_bits=False) if u == groups[3] else v for u, v in plan["units"].items()}), headers, **STRIP)[
        "expected_leaves"][groups[3]].get("native_half_bits") is None


@pytest.mark.parametrize("change,pattern", [
    (lambda p: p["source_rows"].update({"layers.0.attn.wo_a.g3": [32, 48]}), "do not have each row once"),
    (lambda p: p["source_rows"].update({"layers.0.attn.wo_a.g0": [16, 0]}), "do not have each row once"),
    (lambda p: p["source_rows"].update({"layers.0.attn.wo_a.g7": [112, 120]}), "wo_a.g7 does not have the rows of its group number"),
    (lambda p: p["source_rows"].update({"layers.0.attn.wo_a.g0": [16, 32], "layers.0.attn.wo_a.g1": [0, 16]}), "does not have the rows of its group number"),
    (lambda p: p["source_rows"].update({f"layers.0.attn.wo_a.g{g}": [112 - 16 * g, 128 - 16 * g] for g in range(8)}), "does not have the rows of its group number"),
    (lambda p: p["source_rows"].pop("layers.0.attn.wo_a.g7"), "do not have each row once"),
    (lambda p: [p[k].pop("layers.0.attn.wo_a.g7") for k in ("source_rows", "source_keys", "units", "source_scales")], "invalid direct source"),
    (lambda p: p["source_rows"].update({"layers.0.ffn.experts.0.w1": [0, 64]}), "source_rows"),
    (lambda p: p["source_scales"].update({"layers.0.attn.wo_a.g0": "layers.0.attn.wo_b.scale"}), "source_scales"),
    (lambda p: p["source_keys"].update({"layers.0.attn.wq_a": "layers.0.attn.wo_a.weight"}), "source_scales|each row once"),
    (lambda p: p["artifact"]["fixed_tensors"].update({"layers.0.attn.wo_a.weight": dict(name="x")}), "does not copy"),
    (lambda p: p["artifact"]["fixed_tensors"].update({"norm.weight": dict(name="embed.weight")}), "conflicts with leaf"),
    (lambda p: p["artifact"]["fixed_tensors"].update({"norm.weight": dict(name="norm.weight", dtype="BF16")}), "does not copy"),
    (lambda p: p["units"]["layers.0.attn.wq_a"].update(native_half_bits=1), "half-bit flag"),
])
def test_the_owner_map_refuses_a_broken_release_plan(solved, change, pattern):
    root, _ = solved
    plan, (headers, *_) = json.loads((root / "plan/plan_inputs.json").read_bytes()), read_checkpoint_headers(root / "source")
    broken = copy.deepcopy(plan)
    change(broken)
    with pytest.raises(ValueError, match=pattern):
        build_physical_owner_map(broken, headers, **STRIP)


def test_ordered_thread_map_keeps_the_order_and_the_first_error():
    started, gate = [], threading.Event()

    def work(n):
        started.append(n)
        if n == 1:
            gate.wait(60)  # Item 2 fails first in time.
        if n == 2:
            gate.set()
        if n in (1, 2):
            raise ValueError(f"item {n}")
        return n

    seen, results = [], io_engine.ordered_thread_map(work, range(50), max_workers=3)
    with pytest.raises(ValueError, match="item 1"):
        for n in results:
            seen.append(n)
    assert seen == [0] and max(started) < 7  # Six items were in the window when item 0 left it.
    for workers in (1, 4, None):
        assert list(io_engine.ordered_thread_map(str, range(20), max_workers=workers)) == [str(n) for n in range(20)] == list(io_engine.ordered_process_map(str, range(20), max_workers=workers))


def test_the_ordered_maps_have_the_shared_signature():
    for ordered in (io_engine.ordered_thread_map, io_engine.ordered_process_map):
        with pytest.raises(TypeError):
            ordered(str, range(3), 2)
        for bad in (0, -1, True, 2.0, "2"):
            with pytest.raises(ValueError, match="max_workers must be a positive integer"):
                ordered(str, range(3), max_workers=bad)


@pytest.mark.parametrize("ordered", [io_engine.ordered_thread_map, io_engine.ordered_process_map])
def test_the_ordered_maps_read_a_bounded_window_and_put_an_earlier_failure_first(ordered):
    """An unbounded map takes every item before the first result, and raises the error of the items before the error of an earlier item."""
    taken = []

    def items(*values, stop=None):
        for n in values:
            taken.append(n)
            yield n
        if stop:
            raise stop

    before = {t for t in threading.enumerate() if t.name.startswith("ThreadPool")}
    results = ordered(int, items(*map(str, range(80))), max_workers=2)
    assert not taken and next(results) == 0 and len(taken) <= 5
    results.close()  # An early close cancels the queue and joins the workers.
    assert len(taken) <= 5 and {t for t in threading.enumerate() if t.name.startswith("ThreadPool")} == before
    seen = []
    with pytest.raises(ValueError, match="invalid literal"):  # Item 1 fails, and later the items do.
        for n in ordered(int, items("0", "x", stop=OSError("the producer")), max_workers=2):
            seen.append(n)
    assert seen == [0]
    seen = []
    with pytest.raises(OSError, match="the producer"):
        for n in ordered(int, items("0", "1", "2", stop=OSError("the producer")), max_workers=2):
            seen.append(n)
    assert seen == [0, 1, 2]


def test_a_failure_stops_the_queued_items_and_context_variables_reach_the_threads(monkeypatch):
    from contextvars import ContextVar

    ran, queued, futures, name = [], threading.Event(), [], ContextVar("name")
    name.set("caller")

    class Pool(io_engine.ThreadPoolExecutor):
        def submit(self, *args):
            futures.append(super().submit(*args))
            return futures[-1]

    monkeypatch.setattr(io_engine, "ThreadPoolExecutor", Pool)

    def items():
        for n in range(50):
            if n == 3:
                queued.set()  # Item 2 is in the queue, and both threads have an item.
            yield n

    def work(n):
        ran.append(n)
        if n in (0, 1):
            assert queued.wait(60)
        if n == 0:
            with pytest.raises(io_engine.CancelledError):
                futures[2].result(timeout=60)
        if n == 1:
            raise ValueError("item 1")
        return name.get()

    seen = []
    with pytest.raises(ValueError, match="item 1"):
        for value in io_engine.ordered_thread_map(work, items(), max_workers=2):
            seen.append(value)
    assert seen == ["caller"] and 2 not in ran and set(ran) <= {0, 1, 3}


def _native_threads(_):
    return [os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS", "TORCH_NUM_THREADS", "NUMEXPR_NUM_THREADS")], torch.get_num_threads()


def test_a_worker_process_has_one_native_thread_and_the_parent_keeps_its_environment(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    before = dict(os.environ)
    assert list(io_engine.ordered_process_map(_native_threads, range(4), max_workers=2)) == [(["1"] * 6, 1)] * 4 and dict(os.environ) == before


def _die(n):
    if n == 1:
        os._exit(9)
    return n


def test_a_dead_worker_process_is_an_error():
    with pytest.raises(RuntimeError, match="terminated abruptly"):
        list(io_engine.ordered_process_map(_die, range(8), max_workers=2))


def test_text_config_has_the_published_geometry():
    text = text_config()
    assert sum(text["engram_num_embeddings"]) == sum((101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157))


@pytest.mark.parametrize("suffix", ["attn_norm.weight", "engram.wkv.weight", "engram.wkv.scale"])
def test_approved_shard_cannot_reuse_offsets_from_another_layout(tmp_path, monkeypatch, capsys, suffix):
    from tests import pqx_dsv41_fixtures as fx

    a, b = (f"layers.{i}.{suffix}" for i in (0, 1))
    original = fx.source_tensors

    def same_shard(text):
        tensors = original(text)
        others = [k for k in tensors if k not in (a, b)]
        return {k: tensors[k] for k in [others[0], a, *others[1:3], b, *others[3:]]}

    monkeypatch.setattr(fx, "source_tensors", same_shard)
    _, docs = campaign(tmp_path, "tp2")
    solve(tmp_path, docs)
    src = tmp_path / "source"
    path = src / "model-00002-of-00003.safetensors"
    original_bytes = path.read_bytes()
    keys = list(json.loads(original_bytes[8:8 + int.from_bytes(original_bytes[:8], "little")]))
    assert keys[:2] == [a, b]
    tensors = tensors_of(src)
    approved = path.rename(tmp_path / "approved")
    fx.write_shard(path, tensors, [b, a, *keys[2:]])
    assert path.stat().st_size == len(original_bytes) and tensors_of(src) == tensors

    def restore_after_planning(directory):
        planned = read_checkpoint_headers(directory)
        approved.replace(path)
        return planned

    monkeypatch.setattr(pqx_export, "read_checkpoint_headers", restore_after_planning)
    _refused(capsys, tmp_path, "shard header changed since planning", workers=1)
    assert path.read_bytes() == original_bytes


# ---- Option B: rotational gating, parallel hashing, contiguous pool reads, fused tables, and multi-arm export-arms ----
def test_io_engine_rotational_detection_disk_gate_clone_and_hash_group(tmp_path, monkeypatch):
    import errno as _errno
    import hashlib
    from types import SimpleNamespace

    # 1) Block device & ZFS rotational detection via synthetic sysfs and mountinfo (ignoring cache/logs/spares).
    sys_block = tmp_path / "sys_block"
    (sys_block / "8:0" / "queue").mkdir(parents=True)
    (sys_block / "8:0" / "queue" / "rotational").write_text("1\n")
    (sys_block / "259:0" / "queue").mkdir(parents=True)
    (sys_block / "259:0" / "queue" / "rotational").write_text("0\n")
    # Partition symlink whose parent disk holds queue/rotational.
    part_target = tmp_path / "devices" / "block" / "sdb" / "sdb1"
    part_target.mkdir(parents=True)
    (part_target.parent / "queue").mkdir(parents=True)
    (part_target.parent / "queue" / "rotational").write_text("1\n")
    (sys_block / "8:17").symlink_to(part_target)
    assert io_engine._block_device_rotational(8, 0, sys_block) is True
    assert io_engine._block_device_rotational(259, 0, sys_block) is False
    assert io_engine._block_device_rotational(8, 17, sys_block) is True
    assert io_engine._block_device_rotational(99, 99, sys_block) is None

    # ZFS data vdev rotational vs NVMe cache vdev (cache/logs/spares must be ignored).
    real_stat = os.stat
    fake_blk = {
        "/dev/sdb1": SimpleNamespace(st_mode=0o060660, st_rdev=os.makedev(8, 17)),
        "/dev/nvme0n1p1": SimpleNamespace(st_mode=0o060660, st_rdev=os.makedev(259, 0)),
    }
    monkeypatch.setattr(os, "stat", lambda p, *a, **k: fake_blk[p] if p in fake_blk else real_stat(p, *a, **k))
    zfs_hdd_out = (
        "storage_pool\t58T\t-\n"
        "\traidz1-0\t58T\t-\n"
        "\t/dev/sdb1\t14T\t-\n"
        "cache\t-\t-\n"
        "\t/dev/nvme0n1p1\t400G\t-\n"
    )
    zfs_nvme_with_hdd_cache = (
        "fast_pool\t4T\t-\n"
        "\t/dev/nvme0n1p1\t4T\t-\n"
        "cache\t-\t-\n"
        "\t/dev/sdb1\t14T\t-\n"
    )
    assert io_engine._zfs_pool_rotational("storage_pool", sys_block, zpool_runner=lambda _: zfs_hdd_out) is True
    assert io_engine._zfs_pool_rotational("fast_pool", sys_block, zpool_runner=lambda _: zfs_nvme_with_hdd_cache) is False
    # Failed/empty zpool probe returns None and MUST NOT cache as non-rotational.
    assert io_engine._zfs_pool_rotational("storage_pool", sys_block, zpool_runner=lambda _: (_ for _ in ()).throw(OSError("timeout"))) is None
    assert io_engine._zfs_pool_rotational("storage_pool", sys_block, zpool_runner=lambda _: "") is None
    monkeypatch.setattr(os, "stat", real_stat)

    # ZFS pool-keyed DiskStreamGate unifies distinct datasets (different st_dev) on the same pool into ONE gate,
    # and a failed probe leaves the cache unpopulated so a later working probe still classifies rotational storage.
    mountinfo = tmp_path / "mountinfo"
    ds_a, ds_b = tmp_path / "mnt_shared", tmp_path / "pool_campaigns"
    ds_a.mkdir()
    ds_b.mkdir()
    mountinfo.write_text(
        f"101 1 0:72 / {ds_a} rw - zfs storage_pool/shared rw\n"
        f"102 1 0:73 / {ds_b} rw - zfs storage_pool/pq-campaigns rw\n"
    )
    fake_ds_stat = {
        str(ds_a): SimpleNamespace(st_dev=os.makedev(0, 72)),
        str(ds_b): SimpleNamespace(st_dev=os.makedev(0, 73)),
    }
    monkeypatch.setattr(os, "stat", lambda p, *a, **k: fake_ds_stat[str(p)] if str(p) in fake_ds_stat else real_stat(p, *a, **k))
    assert io_engine.storage_device_key(ds_a, _mountinfo_path=mountinfo) == ("zfs", "storage_pool")
    assert io_engine.storage_device_key(ds_b, _mountinfo_path=mountinfo) == ("zfs", "storage_pool")
    pool_gate = io_engine.DiskStreamGate(
        rotational_limit=2,
        is_rotational=lambda _: True,
        device_key=lambda p: io_engine.storage_device_key(p, _mountinfo_path=mountinfo),
    )
    assert pool_gate.for_path(ds_a) is pool_gate.for_path(ds_b)
    # Failed probe does not cache False:
    key_fail, rot_fail, def_fail = io_engine._classify_storage(
        ds_a, sys_block_root=sys_block, mountinfo_path=mountinfo,
        zpool_runner=lambda _: (_ for _ in ()).throw(OSError("zpool timeout")),
    )
    assert (key_fail, rot_fail, def_fail) == (("zfs", "storage_pool"), False, False)
    monkeypatch.setattr(os, "stat", real_stat)

    # 2) DiskStreamGate caps rotational concurrency at rotational_limit=2 under REAL concurrent threads with Events.
    gate = io_engine.DiskStreamGate(rotational_limit=2, is_rotational=lambda _: True)
    two_in, third_trying, both_checked, allow_exit, third_entered = (
        threading.Event(), threading.Event(), threading.Event(), threading.Event(), threading.Event(),
    )
    lock = threading.Lock()
    active, peak, inside, checked = 0, 0, 0, 0

    def worker(idx):
        nonlocal active, peak, inside, checked
        if idx == 2:
            assert two_in.wait(10)
            third_trying.set()
        with gate.for_paths(tmp_path, tmp_path / "child_same_dev"):
            with lock:
                active += 1
                peak = max(peak, active)
                inside += 1
                if inside == 2:
                    two_in.set()
            if idx < 2:
                assert third_trying.wait(10)
                assert not third_entered.is_set()
                with lock:
                    checked += 1
                    if checked == 2:
                        both_checked.set()
                assert allow_exit.wait(10)
            else:
                third_entered.set()
            with lock:
                active -= 1
        return idx

    def driver(idx):
        if idx == 3:
            assert both_checked.wait(10)
            # Confirm third thread cannot enter while first two hold both permits.
            sem = gate.for_path(tmp_path)
            assert not sem.acquire(blocking=False)
            assert not third_entered.is_set()
            allow_exit.set()
            assert third_entered.wait(10)
            return idx
        return worker(idx)

    assert list(io_engine.ordered_thread_map(driver, [0, 1, 2, 3], max_workers=4)) == [0, 1, 2, 3]
    assert peak == 2 and active == 0 and third_entered.is_set()
    # Non-rotational path returns an uncapped nullcontext.
    nvme_gate = io_engine.DiskStreamGate(rotational_limit=1, is_rotational=lambda _: False)
    with nvme_gate.for_path(tmp_path), nvme_gate.for_path(tmp_path):
        pass

    # 3) clone_or_copy_file returns "clone" ONLY after explicit FICLONE success and classifies all other paths as "copy".
    import random
    payload = random.Random(42).randbytes(3 * (1 << 20) + 17)
    src = tmp_path / "src.bin"
    src.write_bytes(payload)

    for mode in ("ficlone_confirmed", "ficlone_eagain_fallback", "cfr_copy", "exdev_sendfile", "pread_pwrite"):
        dst = tmp_path / f"dst_{mode}.bin"
        with pytest.MonkeyPatch.context() as mp:
            if mode == "ficlone_confirmed":
                def fake_ioctl(dst_fd, req, src_fd):
                    assert req == io_engine._FICLONE
                    os.pwrite(dst_fd, os.pread(src_fd, len(payload), 0), 0)
                    return 0
                mp.setattr(io_engine.fcntl, "ioctl", fake_ioctl)
            elif mode == "ficlone_eagain_fallback":
                mp.setattr(io_engine.fcntl, "ioctl", lambda *_a, **_k: (_ for _ in ()).throw(OSError(_errno.EAGAIN, "dirty")))
            else:
                mp.setattr(io_engine.fcntl, "ioctl", lambda *_a, **_k: (_ for _ in ()).throw(OSError(_errno.EOPNOTSUPP, "no ficlone")))
            if mode in ("ficlone_eagain_fallback", "cfr_copy"):
                def fake_cfr(sfd, dfd, count, soff, doff):
                    data = os.pread(sfd, count, soff)
                    os.pwrite(dfd, data, doff)
                    return len(data)
                mp.setattr(os, "copy_file_range", fake_cfr, raising=False)
            elif mode == "exdev_sendfile":
                mp.setattr(os, "copy_file_range", lambda *_a, **_k: (_ for _ in ()).throw(OSError(_errno.EXDEV, "xdev")), raising=False)
            elif mode == "pread_pwrite":
                mp.setattr(os, "copy_file_range", lambda *_a, **_k: (_ for _ in ()).throw(OSError(_errno.ENOSYS, "nosys")), raising=False)
                mp.setattr(os, "sendfile", lambda *_a, **_k: (_ for _ in ()).throw(OSError(_errno.ENOSYS, "nosys")), raising=False)
            with open(src, "rb") as sf, open(dst, "xb") as df:
                transfer = io_engine.clone_or_copy_file(sf.fileno(), df.fileno(), len(payload), chunk_bytes=1 << 20)
        assert dst.read_bytes() == payload
        assert dst.stat().st_ino != src.stat().st_ino and dst.stat().st_nlink == 1
        assert transfer == ("clone" if mode == "ficlone_confirmed" else "copy")

    # 4) HashGroup produces bit-identical digests for 1/2/3 hashers, joins all threads, and joins already-submitted
    # tasks even when a later submission fails mid-loop.
    before_threads = {t.name for t in threading.enumerate() if t.name.startswith("pq-hash")}
    for workers in (0, 2):
        with io_engine.HashGroup(max_workers=workers, parallel_threshold=1 << 16) as hg:
            h1, h2, h3 = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
            for part in (payload[:4096], payload[4096:200000], payload[200000:]):
                hg.update((h1, h2, h3), part)
            expected = hashlib.sha256(payload).hexdigest()
            assert h1.hexdigest() == h2.hexdigest() == h3.hexdigest() == expected

    # Partial submission failure: first submitted task blocks on Event; second submit raises; update MUST wait for first task to finish before raising.
    first_started, first_finished, allow_first = threading.Event(), threading.Event(), threading.Event()
    real_submit_tracked = io_engine.submit_tracked
    submit_count = 0

    class SlowHasher:
        def update(self, _buf):
            first_started.set()
            assert allow_first.wait(10)
            first_finished.set()

    def failing_submit(pool, fn, *args):
        nonlocal submit_count
        submit_count += 1
        if submit_count == 2:
            assert first_started.wait(10)
            allow_first.set()
            raise RuntimeError("simulated thread start failure")
        return real_submit_tracked(pool, fn, *args)

    with io_engine.HashGroup(max_workers=2, parallel_threshold=1) as hg:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(io_engine, "submit_tracked", failing_submit)
            with pytest.raises(RuntimeError, match="simulated thread start failure"):
                hg.update((hashlib.sha256(), SlowHasher(), hashlib.sha256()), b"0123456789")
        assert first_finished.is_set()
    assert {t.name for t in threading.enumerate() if t.name.startswith("pq-hash")} == before_threads


def test_nested_table_invalid_geometry_is_refused_even_with_valid_pin(tmp_path):
    """_build_aligned_header must validate full safetensors span geometry on nested tables (Astra P0-1)."""
    from tests import pqx_dsv41_fixtures as fx

    src = tmp_path / "short_table.bin"
    raw = b"\x01\x02\x03\x04"
    src.write_bytes(raw)
    bad_parts = {"bad.weight": (dict(dtype="BF16", shape=[2, 2]), (str(src), 0, 4))}
    with pytest.raises(ValueError, match=r"span is 4B but BF16\(2, 2\) requires 64 bits"):
        pqx_compile.write_aligned_shard(tmp_path / "bad.safetensors", bad_parts, verify_pins={"bad.weight": sha(raw)})
    assert not (tmp_path / "bad.safetensors").exists()
    with pytest.raises(ValueError, match=r"span is 4B but BF16\(2, 2\) requires 64 bits"):
        pqx_compile._write_planes(
            tmp_path / "engram/bad.safetensors",
            {"bad.weight": pqx_compile.Plane("BF16", (2, 2), str(src), 0, 4)},
            {"bad.weight": sha(raw)},
        )
    assert not (tmp_path / "engram/bad.safetensors").exists()


def test_pool_tensor_digests_contiguous_and_non_contiguous_parity(tmp_path):
    from tests import pqx_dsv41_fixtures as fx

    g = torch.Generator().manual_seed(17)
    tensors = {
        "a.ext.trellis": ("I16", [4, 4, 16], torch.randint(-100, 100, (4, 4, 16), dtype=torch.int16, generator=g).numpy().tobytes()),
        "b.su": ("F16", [64], torch.randn(64, dtype=torch.float16, generator=g).view(torch.uint8).numpy().tobytes()),
        "c.sv": ("F16", [64], torch.randn(64, dtype=torch.float16, generator=g).view(torch.uint8).numpy().tobytes()),
        "d.urtq1": ("I32", [1], torch.tensor([12345], dtype=torch.int32).view(torch.uint8).numpy().tobytes()),
    }
    marker = fx.tensors_sha256(tensors)
    contig = tmp_path / "contig.safetensors"
    non_contig = tmp_path / "non_contig.safetensors"
    fx.write_shard(contig, tensors, order=["a.ext.trellis", "b.su", "c.sv", "d.urtq1"])
    fx.write_shard(non_contig, tensors, order=["c.sv", "a.ext.trellis", "d.urtq1", "b.su"])
    wanted = {"a.ext.trellis", "c.sv"}
    expected = {k: sha(tensors[k][2]) for k in wanted}
    assert pqx_export.pool_tensor_digests(str(contig), marker, wanted) == expected
    assert pqx_export.pool_tensor_digests(str(non_contig), marker, wanted) == expected
    _flip(non_contig, "b.su")
    with pytest.raises(ValueError, match="differ from the digest of the marker"):
        pqx_export.pool_tensor_digests(str(non_contig), marker, wanted)


def _write_same_shard_engram_source(root, text, tensors):
    """Put each layer's engram.embed.{weight,scale} + engram.wkv.{weight,scale} in one dedicated shard (matching DS4.1)."""
    root.mkdir(parents=True)
    shard_tensors = {0: [], 1: [], 2: []}
    for name in tensors:
        if name.startswith("layers.0.engram."):
            shard_tensors[1].append(name)
        elif name.startswith("layers.1.engram."):
            shard_tensors[2].append(name)
        else:
            shard_tensors[0].append(name)
    # Order weight before scale inside each engram shard to match tiered_tensor_order and DS4.1 model-00047/00048.
    for idx in (1, 2):
        shard_tensors[idx].sort(key=lambda n: (0 if n.endswith(".embed.weight") else 1 if n.endswith(".embed.scale") else 2, n))
    weight_map = {}
    for s in range(3):
        file = f"model-{s + 1:05}-of-00003.safetensors"
        from tests import pqx_dsv41_fixtures as fx
        fx.write_shard(root / file, {n: tensors[n] for n in shard_tensors[s]}, order=shard_tensors[s])
        weight_map |= dict.fromkeys(shard_tensors[s], file)
    (root / "model.safetensors.index.json").write_text(json.dumps(dict(metadata={}, weight_map=weight_map)))
    (root / "config.json").write_text(json.dumps(dict(
        model_type="deepseek_v41", architectures=["DeepseekV41ForCausalLM"], dtype="bfloat16", text_config=text,
        vision_config=dict(hidden_size=16),
        quantization_config=dict(quant_method="fp8", weight_block_size=[32, 32], scale_fmt="ue8m0", expert_dtype="fp4"),
    )))
    (root / "tokenizer.json").write_text("{}")
    (root / "encoding").mkdir()
    (root / "encoding/encoding.py").write_text("def encode_messages(messages):\n    return messages\n")


def test_fused_single_shard_table_extraction_is_single_read_bit_exact_and_tamper_evident(tmp_path, monkeypatch, capsys):
    import errno as _errno
    import threading
    from tests import pqx_dsv41_fixtures as fx

    monkeypatch.setattr(fx, "write_source", lambda root, text, tensors, shards=3: _write_same_shard_engram_source(root, text, tensors))
    _, docs = campaign(tmp_path, "tp2")
    solve(tmp_path, docs)

    # Instrument source shard readers AND rotational DiskStreamGate to prove:
    # (1) each Engram shard is read ONCE via fused pass and 0 times via plain hash,
    # (2) worker threads inherit _ACTIVE_DISK_GATE and peak concurrent rotational streams <= 2.
    fused_calls, plain_calls = [], []
    real_fused, real_plain = pqx_export._extract_fused_table_and_hash_shard, pqx_export._source_shard_digests
    gate_lock, gate_active, gate_peak, gate_entries = threading.Lock(), 0, 0, 0

    class TrackingGate(io_engine.DiskStreamGate):
        def for_path(self, path):
            ctx = super().for_path(path)
            return _wrap_ctx(ctx)

        def for_paths(self, *paths):
            ctx = super().for_paths(*paths)
            return _wrap_ctx(ctx)

    from contextlib import contextmanager

    @contextmanager
    def _wrap_ctx(inner):
        nonlocal gate_active, gate_peak, gate_entries
        with inner:
            with gate_lock:
                gate_active += 1
                gate_entries += 1
                gate_peak = max(gate_peak, gate_active)
            try:
                yield
            finally:
                with gate_lock:
                    gate_active -= 1

    monkeypatch.setattr(pqx_compile, "DiskStreamGate", lambda *, rotational_limit=2: TrackingGate(rotational_limit=rotational_limit, is_rotational=lambda _: True))
    monkeypatch.setattr(pqx_export, "_extract_fused_table_and_hash_shard", lambda p, *a, **k: (fused_calls.append(Path(p).name), real_fused(p, *a, **k))[1])
    monkeypatch.setattr(pqx_export, "_source_shard_digests", lambda p, *a, **k: (plain_calls.append(Path(p).name), real_plain(p, *a, **k))[1])

    release_fused, rec_fused = export(tmp_path, "tier-384", name="fused", shard_size_mb=1, workers=4)
    assert sorted(fused_calls) == ["model-00002-of-00003.safetensors", "model-00003-of-00003.safetensors"]
    assert plain_calls == ["model-00001-of-00003.safetensors"]
    assert gate_entries > 0 and gate_peak <= 2 and gate_active == 0

    # Disable fusion and prove bit-for-bit identical release tree and export.json.
    monkeypatch.setattr(pqx_export, "_table_fusion_spec", lambda *a, **k: None)
    release_plain, rec_plain = export(tmp_path, "tier-384", name="unfused", shard_size_mb=1, workers=2)
    files = lambda d: {p.relative_to(d): p.read_bytes() for p in d.rglob("*") if p.is_file()}
    assert files(release_fused) == files(release_plain)
    assert rec_fused == rec_plain
    monkeypatch.undo()

    # Re-apply host fixture monkeypatch context and test tamper paths + ENOSPC classification on fused extraction.
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("prismaquant.pact_campaign_io.CONTAINER_MARKERS", ())
        mp.delenv("PACT_IMAGE_DIGEST", raising=False)
        # 1) Flipping a table tensor or a co-located widened tensor in the fused shard fails closed.
        shard2 = tmp_path / "source/model-00002-of-00003.safetensors"
        good = shard2.read_bytes()
        for key in ("layers.0.engram.embed.scale", "layers.0.engram.wkv.weight"):
            _flip(shard2, key)
            _refused(capsys, tmp_path, f"{shard2.name}: sha256 mismatch", arm="tier-384")
            shard2.write_bytes(good)
        # 2) Tampering the staged table file on disk right after fused extraction is caught by _verify_written_file.
        def tamper_table(source_path, *args, **kwargs):
            digests, written = real_fused(source_path, *args, **kwargs)
            dst = Path(args[5])
            if dst.name == "L0.safetensors":
                dst.chmod(0o644)
                data = bytearray(dst.read_bytes())
                data[-1] ^= 1
                dst.write_bytes(data)
                dst.chmod(0o444)
            return digests, written

        mp.setattr(pqx_export, "_extract_fused_table_and_hash_shard", tamper_table)
        _refused(capsys, tmp_path, "L0.safetensors: sha256 mismatch", arm="tier-384")

        # 3) ENOSPC inside BoundedAsyncWriter during fused table extraction surfaces as RESOURCE_EXIT (3), NOT 2 (Claude P1-1).
        mp.setattr(pqx_export, "_extract_fused_table_and_hash_shard", real_fused)
        mp.setattr(pqx_export, "_write_all_fd", lambda *_a, **_k: (_ for _ in ()).throw(OSError(_errno.ENOSPC, "No space left on device")))
        spec = dict(
            lane="pqx", solved=dict(path="solved/tiered_frontier.json", sha256=sha((tmp_path / "solved/tiered_frontier.json").read_bytes())),
            approved_solve_sha256=sha((tmp_path / "solved/tiered_frontier.json").read_bytes()),
            arm="tier-384", pool="pool",
            source_sha256=dict(path="source_sha256.json", sha256=sha((tmp_path / "source_sha256.json").read_bytes())),
            workers=2,
        )
        (tmp_path / "enospc.json").write_text(json.dumps(spec))
        with pytest.raises(SystemExit) as caught:
            pact_campaign.main(["export-arm", str(tmp_path / "enospc.json"), str(tmp_path / "enospc_out")])
        assert caught.value.code == pact_campaign.RESOURCE_EXIT
        assert pact_campaign.resource_refusal(io_engine.AsyncWriteError("plain")) is False
        wrapped = io_engine.AsyncWriteError("background write failed")
        wrapped.__cause__ = OSError(_errno.ENOSPC, "No space left on device")
        assert pact_campaign.resource_refusal(wrapped) is True
        assert leftovers(tmp_path) == []


def _build_multi_topology_campaign(tmp_path):
    """Build one source + one sealed pool with four independently solved topologies (tp1, tp2, ep2, pp2)."""
    from prismaquant import pact_campaign_plan as planner
    from tests import pqx_dsv41_fixtures as fx

    text = fx.text_config()
    _write_same_shard_engram_source(tmp_path / "source", text, fx.source_tensors(text))
    (tmp_path / "CAPTURE_MANIFEST.json").write_text(json.dumps(dict(
        schema="dsv41.capture_manifest.v1", generation_id="g" * 32, identity_sha256=sha(b"identity"),
    )))
    mask = torch.zeros((len(fx.ACTIVE), 16), dtype=torch.bool)
    for row, n in enumerate(fx.ACTIVE):
        mask[row, 1:1 + n] = True
    mask[0, 0] = True
    fx.write_shard(tmp_path / "draw.safetensors", dict(input_ids=fx.raw(torch.arange(mask.numel()).view(mask.shape)), completion_mask=fx.raw(mask)))
    files = [*sorted((tmp_path / "source").glob("*.safetensors")), tmp_path / "source/tokenizer.json", tmp_path / "source/encoding/encoding.py"]
    sums = {p.relative_to(tmp_path / "source").as_posix(): sha(p.read_bytes()) for p in files}
    (tmp_path / "source_sha256.json").write_text(json.dumps(sums))
    (tmp_path / "source_tensors.json").write_text(json.dumps(dict(schema="dsv41.source_tensors.v1", shards=dict(list(sums.items())[1:3]), tensors={})))

    topos = ("tp1", "tp2", "ep2", "pp2")
    plans, plan_shas = {}, {}
    for topo in topos:
        tables = [f"layers.{i}.engram.embed.weight" for i in text["engram_layer_ids"]] + ["embed.weight"] * (topo == "tp1")
        pspec = dict(
            model="../source", lane="pqx", tensor_parallel=2 if topo in ("tp2", "ep2") else 1, release_topology=topo,
            unified_memory=True, excluded_components=["vision", "mtp"],
            table_placements=[dict(tensor=t, kind="raw", tier="local_nvme") for t in tables],
            compat_profile="extended", must_understand=["per_expert_mixed_k"],
            candidate_formats=dict(dense=[*MENU[-2:], fx.FOUR], routed_moe=MENU, lm_head=[fx.HEAD]),
        )
        pdir = tmp_path / f"plan_{topo}"
        (tmp_path / f"plan_{topo}_base").mkdir()
        planner.build_campaign_plan(pspec, tmp_path / f"plan_{topo}_base", pdir)
        plans[topo] = json.loads((pdir / "plan_inputs.json").read_bytes())
        plan_shas[topo] = sha((pdir / "plan_inputs.json").read_bytes())

    topo0 = json.loads((tmp_path / "plan_tp1/topology.json").read_bytes())
    bound, manifest, cells = fx.write_pool(tmp_path, plans["tp1"], topo0)
    plan0 = plans["tp1"]
    evidence = dict(
        {k: plan0[k] for k in ("config_sha256", "index_sha256", "roster_sha256")},
        source_tensors_sha256=sha((tmp_path / "source_tensors.json").read_bytes()),
        pool_manifest_sha256=manifest, identity_sha256=sha(b"identity"), bound=bound, guard=fx.GUARD,
        b2=dict(contract="fp32_render_and_delta", writer_sha256=sha(b"writer"),
                draw_sha256=sha((tmp_path / "draw.safetensors").read_bytes()), mask_sha256=sha(fx.raw(mask)[2]),
                draw_role="b2_fit", seed=7, probes=2, seq_len=16, probe_distribution="rademacher", temperature=1.0),
    )
    (tmp_path / "decision.json").write_bytes(fx.codec.encoded(dict(
        schema="prismaquant.pqx_release_decision.v1", evidence=evidence, plans=plan_shas,
    )))
    from prismaquant.pqx_b2_pool import pool_leaves
    from prismaquant.urtq_spec import parse_urtq_format_name
    import random
    names, rng = {u: leaf for leaf, u in pool_leaves(plan0).items()}, random.Random(5)
    weights = {u: 10 ** rng.uniform(-1, 1) for u in sorted(plan0["units"])}
    docs = [dict(schema="prismaquant.pqx_b2_pool.v2", evidence=evidence, rows=list(span),
                 active_targets=sum(fx.ACTIVE[slice(*span)]), renders={}, contributing={}, b2={}) for span in fx.SPANS]
    for (unit, fmt), (file, digest) in cells.items():
        for j, doc in enumerate(docs):
            doc["contributing"][names[unit]] = 3
            menu = doc["b2"].setdefault(names[unit], {})
            doc["renders"][file], menu[fmt] = digest, weights[unit] * 4.0 ** -parse_urtq_format_name(fmt) * (1 + j)
    receipts = [dict(path=f"b2_{i}.json", sha256=fx.write(tmp_path, f"b2_{i}.json", fx.codec.encoded(doc))["sha256"]) for i, doc in enumerate(docs)]

    pins = lambda name: dict(path=name, sha256=sha((tmp_path / name).read_bytes()))
    for topo in topos:
        one = topo == "tp1"
        spec = dict(
            lane="pqx", plan_inputs=pins(f"plan_{topo}/plan_inputs.json"), topology=pins(f"plan_{topo}/topology.json"),
            tier_rungs=list(fx.RUNGS), min_rung_q256=256, target_rungs=[336, 368] if one else [384, 640],
            b2_pool=dict(root="pool", receipts=receipts, decision=pins("decision.json"), draw=pins("draw.safetensors"),
                         capture_manifest=pins("CAPTURE_MANIFEST.json"), source_tensors=pins("source_tensors.json"),
                         source_sha256=pins("source_sha256.json")),
            uniform_rungs=[384] if one else [384, 640], mem_available_bytes=fx.IDLE, admission_limit_bytes=108 << 30, context_tokens=8192,
            sequences=1, kv_cache_bytes=KV, runtime="vllm-pqx", workers=1, **({} if one else dict(reserve_bytes=18 << 30 if topo == "tp2" else RESERVE)),
        )
        (tmp_path / f"solve_{topo}.json").write_text(json.dumps(spec))
        pact_campaign.main(["solve", str(tmp_path / f"solve_{topo}.json"), str(tmp_path / f"solved_{topo}")])
    return pins


def test_export_arms_is_bit_identical_and_single_pass_across_topologies(tmp_path, monkeypatch):
    from collections import defaultdict
    import threading
    pins = _build_multi_topology_campaign(tmp_path)
    # Note tp2_384 and pp2_384 intentionally share the arm name "tier-384" across two DIFFERENT solves.
    targets = [
        ("tp1_368", "solved_tp1/tiered_frontier.json", "tier-368"),
        ("tp2_384", "solved_tp2/tiered_frontier.json", "tier-384"),
        ("ep2_640", "solved_ep2/tiered_frontier.json", "tier-640"),
        ("pp2_384", "solved_pp2/tiered_frontier.json", "tier-384"),
    ]
    batch_spec = dict(
        schema=pqx_export.BATCH_SCHEMA,
        lane="pqx",
        pool="pool",
        source_sha256=pins("source_sha256.json"),
        shard_size_mb=1,
        workers=2,
        arms=[dict(output=out_name, solved=(ref := pins(solved_rel)), approved_solve_sha256=ref["sha256"], arm=arm_name)
              for out_name, solved_rel, arm_name in targets],
    )
    (tmp_path / "batch.json").write_text(json.dumps(batch_spec))

    # Descriptor-level positive byte-coverage oracle (Astra P2-8): track exact os.pread byte spans on
    # the fused Engram source shards (read once end-to-end) and track copy->verify prompt ordering.
    engram_shards = {
        (tmp_path / "source" / name).stat().st_ino: (name, (tmp_path / "source" / name).stat().st_size)
        for name in ("model-00002-of-00003.safetensors", "model-00003-of-00003.safetensors")
    }
    pread_lock = threading.Lock()
    engram_spans = defaultdict(list)
    real_pread = os.pread

    def tracked_pread(fd, count, offset):
        data = real_pread(fd, count, offset)
        ino = os.fstat(fd).st_ino
        if ino in engram_shards and data:
            with pread_lock:
                engram_spans[engram_shards[ino][0]].append((offset, offset + len(data)))
        return data

    pool_reads, fused_reads, plain_reads, widen_calls, table_events = [], [], [], [], []
    real_pool, real_fused = pqx_export.pool_tensor_digests, pqx_export._extract_fused_table_and_hash_shard
    real_plain, real_widen = pqx_export._source_shard_digests, pqx_export.widen_plane
    real_copy, real_verify = pqx_export._place_table_copy, pqx_export._verify_written_file

    monkeypatch.setattr(os, "pread", tracked_pread)
    monkeypatch.setattr(pqx_export, "pool_tensor_digests", lambda p, *a, **k: (pool_reads.append(p), real_pool(p, *a, **k))[1])
    monkeypatch.setattr(pqx_export, "_extract_fused_table_and_hash_shard", lambda p, *a, **k: (fused_reads.append(Path(p).name), real_fused(p, *a, **k))[1])
    monkeypatch.setattr(pqx_export, "_source_shard_digests", lambda p, *a, **k: (plain_calls_add := plain_reads.append(Path(p).name), real_plain(p, *a, **k))[1])
    monkeypatch.setattr(pqx_export, "widen_plane", lambda *a, **k: (widen_calls.append(a[0].begin), real_widen(*a, **k))[1])
    monkeypatch.setattr(pqx_export, "_place_table_copy", lambda src, dst, size: (mode := real_copy(src, dst, size), table_events.append(("copy", Path(dst).name, mode)), mode)[2])
    monkeypatch.setattr(pqx_export, "_verify_written_file", lambda dst, *a, **k: (table_events.append(("verify", Path(dst).name)) if Path(dst).name in ("L0.safetensors", "L1.safetensors") else None, real_verify(dst, *a, **k))[1])

    pact_campaign.main(["export-arms", str(tmp_path / "batch.json"), str(tmp_path / "batch_out")])

    # 1) Every pool file authenticated EXACTLY ONCE across all 4 topologies.
    assert pool_reads and len(pool_reads) == len(set(pool_reads))
    # 2) Every source shard authenticated EXACTLY ONCE across all 4 topologies (2 fused engram shards + 1 body shard).
    assert sorted(fused_reads) == ["model-00002-of-00003.safetensors", "model-00003-of-00003.safetensors"]
    assert plain_reads == ["model-00001-of-00003.safetensors"]
    # 3) Descriptor-level exact byte coverage on fused Engram shards:
    #    - The full shard payload [hdr_end, total_size) is read in ONE contiguous pass during Phase 1A.
    #    - The large dedicated table bytes (engram.embed.{weight,scale}) are read STRICTLY ONCE across all 4 arms
    #      (never re-read in Phase 2; only small co-located non-table fixed tensors are read for body shards).
    src_headers, _, src_starts, _ = pqx_compile.read_checkpoint_headers(tmp_path / "source")
    for name, total_size in engram_shards.values():
        spans = engram_spans[name]
        hdr_end = src_starts[name]
        # Verify the fused single-pass read covered every payload byte once without overlap before Phase 2.
        table_ranges = [
            (hdr_end + row["data_offsets"][0], hdr_end + row["data_offsets"][1])
            for k, row in src_headers[name]["tensors"].items()
            if k.endswith((".engram.embed.weight", ".engram.embed.scale"))
        ]
        assert table_ranges
        for tb, te in table_ranges:
            # Count exact bytes read overlapping each table tensor span across the entire 4-arm export.
            overlap = sum(max(0, min(b, te) - max(a, tb)) for a, b in spans)
            assert overlap == te - tb, (name, (tb, te), overlap, spans)
        # Verify every payload byte [hdr_end, total_size) was covered at least once by os.pread.
        covered = sorted((max(a, hdr_end), b) for a, b in spans if b > hdr_end)
        reach = hdr_end
        for a, b in covered:
            assert a <= reach, (name, covered)
            reach = max(reach, b)
        assert reach == total_size
    # 4) Widened tensors decoded ONCE across all 4 topologies (2 engram.wkv + 2 indexer.wq_b = 4 unique tensors, not 16).
    assert len(widen_calls) == 4
    # 5) On copy mode, each copy is verified BEFORE the next copy of the same table starts (preserving ARC locality).
    for table_name in ("L0.safetensors", "L1.safetensors"):
        ev = [e for e in table_events if e[1] == table_name]
        if any(e[0] == "copy" and e[2] == "copy" for e in ev):
            assert ev[0] == ("verify", table_name)
            for idx in range(1, len(ev) - 1, 2):
                assert ev[idx][0] == "copy" and ev[idx + 1] == ("verify", table_name), ev

    monkeypatch.undo()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("prismaquant.pact_campaign_io.CONTAINER_MARKERS", ())
        mp.delenv("PACT_IMAGE_DIGEST", raising=False)
        # 6) Independent inode check for cloned/copied engram tables across all 4 arms.
        for table_rel in ("engram/L0.safetensors", "engram/L1.safetensors"):
            inodes = [os.stat(tmp_path / "batch_out" / out_name / "release" / table_rel) for out_name, _, _ in targets]
            assert len({st.st_ino for st in inodes}) == len(targets) and all(st.st_nlink == 1 for st in inodes)

        # 7) Bit-for-bit equality against independent single-arm export-arm runs + transfer telemetry in batch_export.json.
        batch_doc = json.loads((tmp_path / "batch_out/batch_export.json").read_bytes())
        assert batch_doc["schema"] == pqx_export.BATCH_SCHEMA and set(batch_doc["arms"]) == {t[0] for t in targets}
        assert {row["file"] for row in batch_doc["table_transfers"]} >= {"engram/L0.safetensors", "engram/L1.safetensors"}
        assert all(m in ("clone", "copy") for row in batch_doc["table_transfers"] for m in row["transfer_modes"])
        files = lambda d: {p.relative_to(d): p.read_bytes() for p in d.rglob("*") if p.is_file()}
        for out_name, solved_rel, arm_name in targets:
            ref = pins(solved_rel)
            single_spec = dict(
                lane="pqx", solved=ref, approved_solve_sha256=ref["sha256"], arm=arm_name, pool="pool",
                source_sha256=pins("source_sha256.json"), shard_size_mb=1, workers=2,
            )
            (tmp_path / f"single_{out_name}.json").write_text(json.dumps(single_spec))
            pact_campaign.main(["export-arm", str(tmp_path / f"single_{out_name}.json"), str(tmp_path / f"single_{out_name}")])
            assert stat.S_IMODE((tmp_path / "batch_out").stat().st_mode) == stat.S_IMODE((tmp_path / f"single_{out_name}").stat().st_mode)
            assert files(tmp_path / "batch_out" / out_name) == files(tmp_path / f"single_{out_name}")
            exp_bytes = (tmp_path / "batch_out" / out_name / "export.json").read_bytes()
            exp_doc = json.loads(exp_bytes)
            row = batch_doc["arms"][out_name]
            assert row["export_json"] == dict(path=f"{out_name}/export.json", sha256=sha(exp_bytes))
            assert row["release_sha256sums_sha256"] == exp_doc["serve"]["env"]["PQX_RELEASE_SHA256"]
            assert row["stored_bytes"] == exp_doc["stored_bytes"] and row["resident_by_rank"] == exp_doc["resident_by_rank"]


def test_export_arms_refuses_bad_specs_symlinks_partial_publish_and_tampering(tmp_path, monkeypatch, capsys):
    pins = _build_multi_topology_campaign(tmp_path)
    ref_tp2, ref_ep2 = pins("solved_tp2/tiered_frontier.json"), pins("solved_ep2/tiered_frontier.json")
    base_spec = dict(
        schema=pqx_export.BATCH_SCHEMA, lane="pqx", pool="pool", source_sha256=pins("source_sha256.json"), workers=2,
        arms=[
            dict(output="a", solved=ref_tp2, approved_solve_sha256=ref_tp2["sha256"], arm="tier-384"),
            dict(output="b", solved=ref_ep2, approved_solve_sha256=ref_ep2["sha256"], arm="tier-640"),
        ],
    )

    def expect_batch_fail(spec_doc, pattern):
        (tmp_path / "bad_batch.json").write_text(json.dumps(spec_doc))
        with pytest.raises(SystemExit):
            pact_campaign.main(["export-arms", str(tmp_path / "bad_batch.json"), str(tmp_path / "out")])
        err = capsys.readouterr().err
        assert re.search(pattern, err), (pattern, err)
        assert leftovers(tmp_path) == []

    # 1) Reject malformed batch specs, reserved summary-path collisions, duplicate solved arms, and overlapping outputs.
    expect_batch_fail(base_spec | dict(arms=[]), "non-empty arms")
    expect_batch_fail(base_spec | dict(schema="bad"), "unsupported PQX batch export schema")
    expect_batch_fail(base_spec | dict(extra=1), "PQX batch export fields")
    for bad_out in ("/abs", "../escape", ".hidden", "batch_export.json", "batch_export.json/arm-a", "a//b", "a/"):
        expect_batch_fail(base_spec | dict(arms=[base_spec["arms"][0] | dict(output=bad_out)]), "invalid batch arm output")
    expect_batch_fail(
        base_spec | dict(arms=[base_spec["arms"][0] | dict(output="dup"), base_spec["arms"][1] | dict(output="dup")]),
        "overlapping batch arm outputs",
    )
    expect_batch_fail(
        base_spec | dict(arms=[base_spec["arms"][0] | dict(output="nested"), base_spec["arms"][1] | dict(output="nested/child")]),
        "overlapping batch arm outputs",
    )
    expect_batch_fail(
        base_spec | dict(arms=[base_spec["arms"][0] | dict(output="x"), base_spec["arms"][0] | dict(output="y")]),
        "duplicate solved arm in batch",
    )

    # 2) Direct Python API: reject symlink ancestors, symlink target, '..' traversal, and pre-existing non-empty dirs (Astra P0-2).
    outside = tmp_path / "outside"
    outside.mkdir()
    link_ancestor = tmp_path / "link_ancestor"
    link_ancestor.symlink_to(outside)
    with pytest.raises(ValueError, match="contains a symlink"):
        pqx_export.export_pqx_arms(base_spec, tmp_path, link_ancestor / "batch")
    assert list(outside.iterdir()) == []
    with pytest.raises(ValueError, match="contains a symlink"):
        pqx_export.export_pqx_arms(base_spec, tmp_path, link_ancestor)
    assert list(outside.iterdir()) == []
    with pytest.raises(ValueError, match="must not contain"):
        pqx_export.export_pqx_arms(base_spec, tmp_path, link_ancestor / ".." / "escaped")

    linked_root = tmp_path / "linked_root"
    linked_root.mkdir()
    (linked_root / "a").symlink_to(outside)
    with pytest.raises(ValueError, match="must be empty"):
        pqx_export.export_pqx_arms(base_spec, tmp_path, linked_root)
    assert list(outside.iterdir()) == []

    # 2a) Descriptor-pinned publication resists mid-export ancestor swaps, concurrent absent-target creation, and empty-dir inode swaps (Astra R2 P0).
    real_finalize = pqx_export._finalize_arm_export
    swap_parent = tmp_path / "swap_parent"
    moved_parent = tmp_path / "moved_parent"
    swap_parent.mkdir()
    swapped = False

    def swap_parent_mid_export(*args, **kwargs):
        nonlocal swapped
        out = real_finalize(*args, **kwargs)
        if not swapped:
            swapped = True
            swap_parent.rename(moved_parent)
            swap_parent.symlink_to(outside)
        return out

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pqx_export, "_finalize_arm_export", swap_parent_mid_export)
        pqx_export.export_pqx_arms(base_spec, tmp_path, swap_parent / "published")
    assert list(outside.iterdir()) == []
    assert (moved_parent / "published" / "batch_export.json").is_file()
    assert stat.S_IMODE((moved_parent / "published").stat().st_mode) == stat.S_IMODE((moved_parent / "published" / "a").stat().st_mode)
    assert leftovers(moved_parent) == []

    # Concurrent empty directory created at absent destination BEFORE publish -> rename_new_at refuses with FileExistsError.
    race_absent = tmp_path / "race_absent"
    raced = False

    def create_absent_target_mid_export(*args, **kwargs):
        nonlocal raced
        out = real_finalize(*args, **kwargs)
        if not raced:
            raced = True
            race_absent.mkdir()
        return out

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pqx_export, "_finalize_arm_export", create_absent_target_mid_export)
        with pytest.raises(FileExistsError):
            pqx_export.export_pqx_arms(base_spec, tmp_path, race_absent)
    assert race_absent.is_dir() and list(race_absent.iterdir()) == []
    assert leftovers(tmp_path) == []

    # Concurrent replacement of pre-existing empty destination with a fresh directory -> identity check refuses.
    race_existing = tmp_path / "race_existing"
    race_existing.mkdir()
    replaced = False

    def replace_existing_target_mid_export(*args, **kwargs):
        nonlocal replaced
        out = real_finalize(*args, **kwargs)
        if not replaced:
            replaced = True
            race_existing.rmdir()
            race_existing.mkdir()
        return out

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pqx_export, "_finalize_arm_export", replace_existing_target_mid_export)
        with pytest.raises(ValueError, match="identity changed during export"):
            pqx_export.export_pqx_arms(base_spec, tmp_path, race_existing)
    assert race_existing.is_dir() and list(race_existing.iterdir()) == []
    assert leftovers(tmp_path) == []

    # 2b) Upfront Phase 0 wire_bytes mismatch fails BEFORE reading any source or pool payload (Claude P2-3).
    real_prep = pqx_export._prepare_arm
    with pytest.MonkeyPatch.context() as mp:
        def wrong_wire_bytes(*args, **kwargs):
            prep = real_prep(*args, **kwargs)
            prep.arm = dict(prep.arm, wire_bytes=prep.arm["wire_bytes"] + 16)
            return prep
        mp.setattr(pqx_export, "_prepare_arm", wrong_wire_bytes)
        mp.setattr(pqx_export, "_extract_fused_table_and_hash_shard", lambda *_a, **_k: pytest.fail("must fail in Phase 0"))
        mp.setattr(pqx_export, "pool_tensor_digests", lambda *_a, **_k: pytest.fail("must fail in Phase 0"))
        with pytest.raises(ValueError, match="planned stored bytes .* differ from solved wire_bytes"):
            pqx_export.export_pqx_arms(base_spec, tmp_path, tmp_path / "bad_wire_bytes")
        assert not (tmp_path / "bad_wire_bytes").exists()

    # 3) Direct Python API: failure while finalizing the 2nd arm MUST leave ZERO published arms (both new and pre-created empty output).
    real_finalize = pqx_export._finalize_arm_export
    for precreate in (False, True):
        direct_out = tmp_path / f"atomic_direct_{precreate}"
        if precreate:
            direct_out.mkdir()
        calls = 0

        def fail_second_arm(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise ValueError("simulated second-arm finalization failure")
            return real_finalize(*args, **kwargs)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(pqx_export, "_finalize_arm_export", fail_second_arm)
            with pytest.raises(ValueError, match="simulated second-arm finalization failure"):
                pqx_export.export_pqx_arms(base_spec, tmp_path, direct_out)
        if precreate:
            assert list(direct_out.iterdir()) == []
        else:
            assert not direct_out.exists()
        assert leftovers(tmp_path) == []

    # 4) Corrupted copied/cloned table on arm 2 is caught by arm 2's independent _verify_written_file.
    real_copy = pqx_export._place_table_copy

    def corrupt_copy(src, dst, size):
        mode = real_copy(src, dst, size)
        if Path(dst).name == "L0.safetensors":
            Path(dst).chmod(0o644)
            data = bytearray(Path(dst).read_bytes())
            data[-1] ^= 1
            Path(dst).write_bytes(data)
            Path(dst).chmod(0o444)
        return mode

    monkeypatch.setattr(pqx_export, "_place_table_copy", corrupt_copy)
    expect_batch_fail(base_spec, "L0.safetensors: sha256 mismatch")
    monkeypatch.setattr(pqx_export, "_place_table_copy", real_copy)

    # 5) Pool file mutated after Phase 2 pool_tensor_digests is caught during write_aligned_shard pin verification.
    arm_tp2 = json.loads((tmp_path / "solved_tp2/tiered_frontier.json").read_bytes())["arms"]["tier-384"]
    tp2_assign = json.loads((tmp_path / "solved_tp2" / next(iter(arm_tp2["points"].values()))["assignment"]["path"]).read_bytes())
    unit, fmt = next((u, f) for u, f in tp2_assign.items() if ".experts." in u)
    part, local = pool_unit(unit)
    path = tmp_path / "pool" / part / f"{local}.safetensors"
    good, real_pool = path.read_bytes(), pqx_export.pool_tensor_digests

    def flip_after_hash(name, *args):
        out = real_pool(name, *args)
        if name == str(path):
            _flip(path, f"{unit}|{fmt}.sv")
        return out

    monkeypatch.setattr(pqx_export, "pool_tensor_digests", flip_after_hash)
    try:
        expect_batch_fail(base_spec, f"{unit}.sv: written span differs from its selected pin")
    finally:
        path.write_bytes(good)
