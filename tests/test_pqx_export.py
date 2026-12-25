"""The export of a solved DeepSeek-V4.1 arm, from real pool bytes to a release: contract, authentication, streaming and byte accounting. CPU only, under 1 GiB."""
import copy
import json
import re
import threading

import pytest
import torch

from prismaquant import io_engine, pact_campaign, pqx_compile, pqx_export
from prismaquant.fp8_block_decode import dequant_fp8_block_weight
from prismaquant.pqx_compile import build_physical_owner_map, read_checkpoint_headers
from prismaquant.pqx_spec import read_pqx_sidecar
from prismaquant.urtq_spec import validate_pqx_1_0
from tests.pqx_dsv41_fixtures import MENU, assignment_of, campaign, pool_unit, sha, solve, text_config

SUFFIXES, STRIP = ("ext.trellis", "urtq1", "su", "sv"), dict(strip_suffixes=(".ffn.gate.bias_vl",))


def export(root, arm="tier-384", name="out", **change):
    sums = root / "source_sha256.json"
    if not sums.exists():
        sums.write_text(json.dumps({p.name: sha(p.read_bytes()) for p in (root / "source").glob("*.safetensors")}))
    pinned = lambda name: dict(path=name, sha256=sha((root / name).read_bytes()))
    spec = dict(lane="pqx", solved=pinned("solved/tiered_frontier.json"), arm=arm, pool="pool", source_sha256=pinned("source_sha256.json"), workers=2) | change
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
    assert record["serve"]["env"] == dict(PQX_RELEASE_SHA256=sha(sums.encode()), PQX_EMBED_MODE="nvme" if topology == "tp1" else "resident", PQX_ENGRAM_MODE="nvme")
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
    (root / "less.json").write_text(json.dumps({path.name: "0" * 64}))
    for change, pattern in ((dict(source_sha256=dict(path="less.json", sha256=sha((root / "less.json").read_bytes()))), "the digest of each source shard"),
                            (dict(source_sha256=None), "")):
        with pytest.raises(SystemExit):
            export(root, **change)
        assert pattern in capsys.readouterr().err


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
    for arm, change, pattern in (("uniform-384-repaired", {}, "is a control"), ("uniform-384", dict(control=True), "refused_escaped_cells"), ("tier-1", {}, "unknown arm"),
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
        export(root, solved=dict(path="solved/tiered_frontier.json", sha256="0" * 64))
    assert "SHA-256 mismatch" in capsys.readouterr().err and leftovers(root) == []


def test_accounting_sees_a_missing_byte(solved):
    root, out = solved
    release, record = export(root, name="count")
    plan = json.loads((root / "plan/plan_inputs.json").read_bytes())
    split = ("embed.weight", ".attn.attn_sink", ".engram.wkv.weight")
    assert pqx_export.release_bytes(release, plan, split) == (record["stored_bytes"], record["resident_by_rank"])
    # The attention sink is 8 F32 values, half on each rank. Without the split each rank would hold 16 B more in each of 2 layers.
    whole = pqx_export.release_bytes(release, plan, ("embed.weight", ".engram.wkv.weight"))[1]
    assert [a - b for a, b in zip(whole, record["resident_by_rank"])] == [32, 32]


@pytest.mark.parametrize("code,scale,ok", [(1, 10, True), (126, 245, True), (127, 120, False), (255, 120, False), (1, 9, False), (1, 246, False), (1, 255, False)])
def test_widening_is_exact_or_refused(tmp_path, code, scale, ok):
    w, s = torch.full((70, 40), code, dtype=torch.uint8), torch.full((3, 2), scale, dtype=torch.uint8)
    (tmp_path / "w").write_bytes(b"xx" + w.numpy().tobytes())
    (tmp_path / "s").write_bytes(s.numpy().tobytes())
    planes = pqx_compile.Plane("F8_E4M3", (70, 40), str(tmp_path / "w"), 2, 2802), pqx_compile.Plane("F8_E8M0", (3, 2), str(tmp_path / "s"), 0, 6)
    if not ok:
        with pytest.raises(ValueError, match="cannot be widened exactly"):
            pqx_export.widen_plane(*planes, (32, 32), tmp_path / "out", rows=32)
        return
    plane = pqx_export.widen_plane(*planes, (32, 32), tmp_path / "out", rows=32)  # Three passes: 32, 32 and 6 rows.
    got = torch.frombuffer(bytearray((tmp_path / "out").read_bytes()), dtype=torch.bfloat16)
    assert plane.shape == (70, 40) and plane.end == 5600 and torch.equal(got.double(), w.view(torch.float8_e4m3fn).double().view(-1) * 2.0 ** (scale - 127))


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
    (lambda p: p["source_rows"].update({"layers.0.attn.wo_a.g7": [112, 120]}), "invalid direct source"),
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

    seen, results = [], io_engine.ordered_thread_map(work, range(50), 3)
    with pytest.raises(ValueError, match="item 1"):
        for n in results:
            seen.append(n)
    assert seen == [0] and list(io_engine.ordered_thread_map(str, range(20), 4)) == [str(n) for n in range(20)] == list(io_engine.ordered_thread_map(str, range(20), 1))


def test_text_config_has_the_published_geometry():
    text = text_config()
    assert sum(text["engram_num_embeddings"]) == sum((101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157))
