"""The export of a solved DeepSeek-V4.1 arm, from real pool bytes to a release: contract, authentication, streaming and byte accounting. CPU only, under 1 GiB.
Each solve is priced with the pinned vllm-pqx, so its source must be importable."""
import copy
import json
import os
from pathlib import Path
import re
import shutil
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
    assert (told["context_tokens"], told["sequences"], told["kv_cache_bytes"]) == (8192, 1, KV) and told["required_mem_available_bytes"] == solved["required_mem_available_bytes"]
    assert (record["dense_mix"], told["memory_basis"], told["envelope"] and told["envelope"]["dense_bits"]) == (
        ("envelope", "MEASURED", {".shared_experts.": 3.5, ".attn.": 4, "lm_head": 6}) if topology == "tp1" else ("other", "UNMEASURED", None))
    if topology != "tp1":
        assert told["reserve_bytes"] == told["reserve_floor_bytes"] == RESERVE
        assert told["reserve_basis"] == "tp1_reserve_plus_runtime_buffers"
        assert told["mem_available_basis"] == "minimum_across_hosts"
    assert "engram/L0.safetensors" in sums and "tokenizer.json" in sums and (release / "encoding/encoding.py").read_bytes() == (tmp_path / "source/encoding/encoding.py").read_bytes()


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
        (lambda d: d["arms"][tier].update(dense_mix="envelope"), tier, "the summary row differs from its solve"),
        (lambda d: d.update(resident_caps=[1 << 40] * 2), tier, "the summary differs from the arms that its inputs plan"),
        (lambda d: d["deployment"]["args"].remove("--enforce-eager"), tier, "the summary differs from the arms that its inputs plan"),
        (lambda d: d["inputs"].update(kv_cache_bytes=2 * KV), tier, "the summary differs from the arms that its inputs plan"),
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


def test_an_estimate_never_exports_and_an_experiment_needs_its_own_word(tmp_path, capsys):
    """Astra R2, P1-B and P1-C: without the slab slots of the runtime the byte difference is a false zero, and an open dense mix is no release of one Spark."""
    _, docs = campaign(tmp_path)
    spec = solve_spec(tmp_path, docs)
    del spec["runtime"]
    (tmp_path / "solve.json").write_text(json.dumps(spec))
    pact_campaign.main(["solve", str(tmp_path / "solve.json"), str(tmp_path / "solved")])
    rough = json.loads((tmp_path / "solved/tiered_frontier.json").read_bytes())["arms"]["tier-368"]
    for word in ({}, dict(control=True), dict(experiment=True)):
        _refused(capsys, tmp_path, "priced with the pinned runtime", "tier-368", **word)
    (tmp_path / "solved").rename(tmp_path / "estimate")
    exact = solve(tmp_path, docs)["arms"]["tier-368"]
    assert exact["wire_bytes"] == rough["wire_bytes"] and exact["resident_by_rank"][0] > rough["resident_by_rank"][0]  # What the estimate hides.
    (tmp_path / "solved").rename(tmp_path / "locked")
    solve(tmp_path, docs, experimental_dense_mix=True)
    _refused(capsys, tmp_path, "has the use experiment, so its export must say experiment: true", "tier-368", control=True)
    _forge(tmp_path, lambda d: d["inputs"].update(experimental_dense_mix=False))
    _refused(capsys, tmp_path, "the summary differs|another schedule", "tier-368")
    _forge(tmp_path, lambda d: d["inputs"].update(experimental_dense_mix=True))
    _, record = export(tmp_path, "tier-368", experiment=True)
    assert (record["use"], record["dense_mix"]) == ("experiment", "other")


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
