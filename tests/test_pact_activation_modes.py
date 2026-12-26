"""CPU tests of PACT activation formats. One worker uses at most four cores and 8 GiB."""
import errno
import itertools
import json
import math
import os
import random
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import load_file, save_file

from prismaquant import pqx_checkpoint, pqx_qad, pqx_spec, pqx_svhqad_v2 as stage, urtq_spec
from prismaquant.pact_activation_modes import A16, allocate, allocate_joint, declare, fit_leaf_costs, group_options, main, write_checkpoint
from tests.test_pqx_svhqad_v2 import (
    A16_LEAVES, SMALL, _calibration, _check_hashes, _checkpoint, _nested_assets, check_production_stage_and_cli,
)

FORMATS = (A16, "fp8_e4m3", "int8", "nvfp4")
SPEED = {A16: 100, "int8": 75, "fp8_e4m3": 60, "nvfp4": 40}


def model(seed, layers=2, split=30):
    """qkv + down per layer. A mixed tuple costs ``split`` ns per extra format, as extra passes and launches do."""
    rng = random.Random(seed)
    groups = {f"{i}.{g}": tuple(f"{i}.{n}" for n in names) for i in range(layers) for g, names in (("qkv", "qkv"), ("down", "d"))}
    costs = {leaf: {"int8": (c := rng.random()), "fp8_e4m3": 2 * c, "nvfp4": 20 * c * rng.random()} for ls in groups.values() for leaf in ls}
    lat = {g: {t: sum(SPEED[f] for f in t) + split * (len(set(t)) - 1) for t in itertools.product(FORMATS, repeat=len(ls))} for g, ls in groups.items()}
    return groups, costs, lat


def brute(options, budget):
    names = list(options)
    fits = [c for c in itertools.product(*(options[g].items() for g in names)) if sum(o[1][1] for o in c) <= budget]
    return min((math.fsum(o[1][0] for o in c) for c in fits), default=None)


def price(groups, options, modes):
    rows = [options[g][tuple(modes[leaf] for leaf in leaves)] for g, leaves in groups.items()]
    return math.fsum(r[0] for r in rows), sum(r[1] for r in rows)


@pytest.mark.parametrize("seed", range(6))
def test_allocation_is_the_brute_force_optimum_and_mixes_formats(seed):
    groups, costs, lat = model(seed)
    options = group_options(groups, costs, lat, FORMATS)
    seen = set()
    for budget in range(300, 820, 40):
        modes, want = allocate(groups, costs, lat, FORMATS, max_prefill_ns=budget), brute(options, budget)
        if want is None:
            assert modes is None
            continue
        loss, ns = price(groups, options, modes)
        assert loss == pytest.approx(want, rel=1e-12) and ns <= budget
        seen |= set(modes.values())
    assert {A16, "nvfp4"} < seen
    assert set(allocate(groups, costs, lat, FORMATS, max_prefill_ns=10**6).values()) == {A16}


def test_a_larger_menu_never_predicts_a_larger_loss():
    groups, costs, lat = model(1)
    for budget in range(500, 820, 40):
        losses = [price(groups, group_options(groups, costs, lat, menu), modes)[0] for menu in ((A16, "int8"), FORMATS)
                  if (modes := allocate(groups, costs, lat, menu, max_prefill_ns=budget))]
        assert losses == sorted(losses, reverse=True)


def test_the_split_cost_changes_the_choice():
    """At one budget a free switch gives a mixed qkv; the measured price of the split makes the same tuple too slow."""
    groups, costs = {"qkv": ("q", "k", "v")}, {"q": {"nvfp4": 9.0}, "k": {"nvfp4": 0.1}, "v": {"nvfp4": 0.1}}
    lat = lambda split: {"qkv": {t: sum(SPEED[f] for f in t) + split * (len(set(t)) - 1) for t in itertools.product((A16, "nvfp4"), repeat=3)}}
    pick = lambda split: allocate(groups, costs, lat(split), (A16, "nvfp4"), max_prefill_ns=180)
    assert pick(0) == {"q": A16, "k": "nvfp4", "v": "nvfp4"}
    assert pick(30) == dict.fromkeys("qkv", "nvfp4")


def test_a_tuple_without_a_measurement_is_never_chosen():
    groups, costs, lat = model(2)
    for table in lat.values():
        for t in [t for t in table if len(set(t)) > 1]:
            del table[t]
    modes = allocate(groups, costs, lat, FORMATS, max_prefill_ns=600)
    assert all(len({modes[leaf] for leaf in leaves}) == 1 for leaves in groups.values())


def test_joint_weight_rate_and_format_is_the_brute_force_optimum():
    groups, costs, lat = model(3, layers=1)
    rates = {g: {"k3": (3.0 * len(ls), 30 * len(ls)), "k4": (1.0 * len(ls), 40 * len(ls))} for g, ls in groups.items()}
    options = group_options(groups, costs, lat, FORMATS)
    names, both = list(groups), {"k3": costs, "k4": costs}
    for size, ns in itertools.product((120, 140, 160), (200, 280, 360, 460)):
        fits = [sum(rates[g][r][0] + options[g][t][0] for g, (r, t) in zip(names, c))
                for c in itertools.product(*(itertools.product(rates[g], options[g]) for g in names))
                if sum(rates[g][r][1] for g, (r, _) in zip(names, c)) <= size and sum(options[g][t][1] for g, (_, t) in zip(names, c)) <= ns]
        got = allocate_joint(groups, rates, both, {"k3": lat, "k4": lat}, FORMATS, max_memory_bytes=size, max_prefill_ns=ns)
        if not fits:
            assert got is None
            continue
        rate, modes = got
        loss, used = price(groups, options, modes)
        assert loss + sum(rates[g][rate[g]][0] for g in groups) == pytest.approx(min(fits), rel=1e-9)
        assert used <= ns and sum(rates[g][rate[g]][1] for g in groups) <= size


@pytest.mark.parametrize("change,match", [
    (lambda g, c, l: ((A16, "mxfp8_e4m3"), g, c, l), "formats must contain"),
    (lambda g, c, l: (("int8",), g, c, l), "formats must contain"),
    (lambda g, c, l: (FORMATS, {**g, "x": g["0.qkv"]}, c, {**l, "x": l["0.qkv"]}), "one group"),
    (lambda g, c, l: (FORMATS, g, c, {**l, "0.down": {("int8",): 5}}), "no measured latency"),
    (lambda g, c, l: (FORMATS, g, c, {**l, "0.down": {(A16,): 0}}), "positive integer"),
    (lambda g, c, l: (FORMATS, g, c, {**l, "0.down": {(A16, A16): 5}}), "one known format per leaf"),
    (lambda g, c, l: (FORMATS, g, {**c, "0.d": {**c["0.d"], "int8": float("nan")}}, l), "not finite"),
])
def test_bad_inputs_are_refused(change, match):
    formats, groups, costs, lat = change(*model(0))
    with pytest.raises(ValueError, match=match):
        allocate(groups, costs, lat, formats, max_prefill_ns=10**6)


def test_a_missing_cost_is_refused():
    groups, costs, lat = model(0)
    del costs["0.q"]["int8"]
    with pytest.raises(KeyError):
        allocate(groups, costs, lat, FORMATS, max_prefill_ns=10**6)


def test_joint_budgets_are_exact_to_one_ns():
    groups, rates = {"a": ("x",), "b": ("y",)}, {"a": {"p|q": (0.0, 1)}, "b": {"p|q": (0.0, 1)}}
    lat = {"p|q": {"a": {(A16,): 100_000}, "b": {(A16,): 200_000}}}
    joint = lambda ns: allocate_joint(groups, rates, {"p|q": {}}, lat, (A16,), max_memory_bytes=2, max_prefill_ns=ns)
    assert joint(300_000) == ({"a": "p|q", "b": "p|q"}, {"x": A16, "y": A16}) and joint(299_999) is None
    assert allocate(groups, {}, lat["p|q"], (A16,), max_prefill_ns=300_000) and allocate(groups, {}, lat["p|q"], (A16,), max_prefill_ns=299_999) is None


def test_joint_refuses_a_leaf_with_two_owners_at_different_rates():
    lat = {"k4": {"a": {(A16,): 400, ("int8",): 100}}, "k3": {"b": {(A16,): 200}}}
    with pytest.raises(ValueError, match="one group"):
        allocate_joint({"a": ("x",), "b": ("x",)}, {"a": {"k4": (0.0, 1)}, "b": {"k3": (0.0, 1)}}, {"k4": {"x": {"int8": 1.0}}, "k3": {}}, lat,
                       (A16, "int8"), max_memory_bytes=9, max_prefill_ns=310)


def test_declare_sets_each_leaf_to_the_assignment_and_removes_old_declarations():
    leaf = {"quant_format": "urtq1", "bits_per_weight": 4.0, "stored_tensors": {"q.su": {"n_bytes": 32}}}
    storage = {"q": {**leaf, "activation_bits": 8, "activation_format": "fp8_e4m3"}, "k": {**leaf, "activation_format": "int8"}, "norm": {"stored_tensors": {}}}
    assert declare(storage, ["urtq1", "custom_rotation"], {"q": "nvfp4", "k": A16}) == ["custom_rotation", "per_leaf_activation_precision_v2", "urtq1"]
    assert storage["q"] == {**leaf, "activation_format": "nvfp4"} and storage["k"] == leaf
    assert declare(storage, ["urtq1", "per_leaf_activation_precision", "per_leaf_activation_precision_v2"], {"q": A16, "k": A16}) == ["urtq1"] and storage["q"] == leaf
    for modes, match in (({"q": "int8"}, "missing"), ({"q": A16, "k": A16, "ghost": A16}, "ghost"), ({"q": A16, "k": A16, "norm": "int8"}, "norm"),
                         ({"q": A16, "k": "mxfp8_e4m3"}, "unknown activation format")):
        with pytest.raises(ValueError, match=match):
            declare(storage, ["urtq1"], modes)
    assert storage["q"] == storage["k"] == leaf


def test_a16_only_leaves_refuse_low_bit_activation_modes():
    leaf = {"quant_format": "urtq1", "bits_per_weight": 4.0, "stored_tensors": {"w.su": {"n_bytes": 32}}}
    dense = "model.layers.0.mlp.shared_expert.gate_proj"
    for a16_leaf in ("lm_head", "model.lm_head", "model.layers.0.mlp.experts.0.gate_proj", "experts.0.w2",
                     *(f"layers.0.attn.wo_a.g{i}" for i in range(8))):
        storage = {dense: dict(leaf), a16_leaf: dict(leaf)}
        for bad_fmt in ("int8", "fp8_e4m3", "nvfp4", "iu4"):
            with pytest.raises(ValueError, match="A16 activations"):
                declare(storage, ["urtq1"], {dense: "int8", a16_leaf: bad_fmt})
            # Failure must not partially mutate storage.
            assert storage[dense] == leaf and storage[a16_leaf] == leaf
            groups, costs = {"g": (a16_leaf,)}, {a16_leaf: {bad_fmt: 0.1}}
            prices, formats = {"g": {(A16,): 100, (bad_fmt,): 50}}, (A16, bad_fmt)
            with pytest.raises(ValueError, match="A16 activations"):
                group_options(groups, costs, prices, formats)
            with pytest.raises(ValueError, match="A16 activations"):
                allocate(groups, costs, prices, formats, max_prefill_ns=50)
            with pytest.raises(ValueError, match="A16 activations"):
                allocate_joint(groups, {"g": {"k2": (0., 1)}}, {"k2": costs}, {"k2": prices}, formats,
                               max_memory_bytes=1, max_prefill_ns=50)
        # A16 on the restricted leaf with low-bit on dense shared_expert succeeds cleanly.
        assert declare(storage, ["urtq1"], {dense: "int8", a16_leaf: A16}) == ["per_leaf_activation_precision_v2", "urtq1"]
        assert storage[dense]["activation_format"] == "int8" and "activation_format" not in storage[a16_leaf]
        opts = group_options({"g": (a16_leaf,)}, {a16_leaf: {}}, {"g": {(A16,): 100}}, (A16,))
        assert opts == {"g": {(A16,): (0.0, 100)}}


@pytest.mark.parametrize("leaf", ["wo_a", "wo_a.g01", "wo_a.gate_proj"])
def test_similar_dense_names_can_use_int8(leaf):
    prices = {"g": {(A16,): 100, ("int8",): 50}}
    modes = allocate({"g": [leaf]}, {leaf: {"int8": .1}}, prices, FORMATS, max_prefill_ns=50)
    assert modes == {leaf: "int8"}
    storage = {leaf: dict(quant_format="urtq1")}
    declare(storage, [], modes)
    assert storage[leaf]["activation_format"] == "int8"


@pytest.fixture
def compiled_release(tmp_path, monkeypatch):
    from prismaquant.pqx_compile import Plane, compile_pqx_release
    from tests import pqx_release_fixtures as release

    src = tmp_path / "source"
    dense = (release.Q, release.K, release.V)
    norm = "model.layers.0.input_layernorm.weight"
    monkeypatch.setattr(release, "GEN", torch.Generator().manual_seed(6531))
    leaves = {name: release.urtq(2) for name in (*dense, *A16_LEAVES)}
    asset, data = tmp_path / "encoding.py", tmp_path / "blocks"
    asset.write_text("version = 1\n")
    data.write_bytes(bytes(range(32)))
    files = {f"engram/L{i}.safetensors": {f"block{i}": Plane("U8", (16,), str(data), start, start + 16)}
             for i, start in ((1, 0), (14, 16))}
    compile_pqx_release(src, leaves, config=release.CONFIG, private=release.PRIVATE, sidecar_compression="zstd",
                        files=files, assets={"encoding/encoding.py": asset}, workers=2,
                        passthrough={norm: torch.ones(32, dtype=torch.bfloat16)})
    return src, dense, norm


def test_compiled_release_through_production_stage_and_cli(compiled_release):
    check_production_stage_and_cli(*compiled_release)


@pytest.mark.parametrize("fault", ["trellis", "config.json", "sidecar", "unlisted", "missing"])
def test_stage_refuses_changed_compiler_output_before_fit(tmp_path, monkeypatch, compiled_release, fault):
    src, (leaf, *_), _ = compiled_release
    shard, sums = src / "model.safetensors", src / "SHA256SUMS"
    tokens = torch.arange(2048).reshape(8, 256)
    x = torch.randn(2048, 32, generator=torch.Generator().manual_seed(6531))
    calibration = tmp_path / "calibration"
    save_file(dict(inputs=x[:1024], eval_inputs=x[1024:], teacher_logits=x[:1024, :16].contiguous(),
                   eval_teacher_logits=x[1024:, :16].contiguous(), token_ids=tokens[:4], eval_token_ids=tokens[4:]), calibration)

    def substitute(path, raw):
        replacement = tmp_path / "changed"
        replacement.write_bytes(raw)
        replacement.replace(path)

    if fault == "trellis":
        header = pqx_qad.read_safetensors_header(shard)
        raw = bytearray(shard.read_bytes())
        raw[len(header.prefix) + header.tensors[leaf + ".ext.trellis"]["data_offsets"][0]] ^= 1
        substitute(shard, raw)
    elif fault == "unlisted":
        substitute(sums, b"".join(line for line in sums.read_bytes().splitlines(True) if not line.endswith(b"  model.safetensors\n")))
    elif fault == "missing":
        sums.unlink()
    else:
        path = src / ("quantization_config.json.zst" if fault == "sidecar" else fault)
        if fault == "sidecar":
            side = pqx_spec.read_pqx_metadata(path)
            substitute(path, pqx_spec.compress_pqx_sidecar(json.dumps(side, indent=2).encode() + b" ", "zstd"))
        else:
            substitute(path, path.read_bytes() + b" ")
    optimize = Mock(side_effect=AssertionError("fit started"))
    monkeypatch.setattr(stage, "optimize_svhqad_v2", optimize)
    spec = dict(schema=stage.SCHEMA, src_dir=str(src), calibration={leaf: dict(path=str(calibration))})
    out = tmp_path / "out"
    match = {"missing": "requires source SHA256SUMS", "unlisted": "missing SHA256SUMS entry"}.get(fault, "SHA256SUMS mismatch")
    with pytest.raises(ValueError, match=match):
        stage.run_svhqad_v2_stage(spec, out)
    optimize.assert_not_called()
    if fault != "missing":
        with pytest.raises(ValueError, match=match):
            stage.write_svhqad_checkpoint_atomic(src, out, {leaf: (None, torch.ones(16))})
    assert not out.exists()


@pytest.mark.parametrize("copy", [False, True])
def test_nested_deepseek_checkpoint_feeds_stage_four(tmp_path, monkeypatch, copy):
    base, pact, out = tmp_path / "base", tmp_path / "pact", tmp_path / "out"
    groups = [f"layers.0.attn.wo_a.g{i}" for i in range(8)]
    expert = [f"layers.0.ffn.experts.0.w{i}" for i in (1, 2, 3)]
    sidecar = _checkpoint(base, form="compact", suffix=".zst", extra=groups + expert)
    _nested_assets(base)
    modes = dict.fromkeys([*groups, *expert, "lm_head"], A16) | {"q_proj": "int8"}
    for fmt in ("int8", "fp8_e4m3", "nvfp4", "iu4"):
        with pytest.raises(ValueError, match="A16 activations"):
            write_checkpoint(base, pact, modes | {groups[0]: fmt}, verify_runtime=False)
        assert not pact.exists()
    fsync, synced = os.fsync, []

    def record_sync(fd):
        fsync(fd)
        synced.append(os.fstat(fd).st_ino)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", record_sync)
        if copy:
            patch.setattr(os, "link", Mock(side_effect=OSError(errno.EXDEV, "cross-device link")))
        write_checkpoint(base, pact, modes, verify_runtime=False)
    assert synced[-2:] == [pact.stat().st_ino, tmp_path.stat().st_ino]
    for path in base.rglob("*"):
        target = pact / path.relative_to(base)
        assert not target.is_symlink()
        if not path.samefile(target):
            assert synced.index(target.stat().st_ino) < synced.index(target.parent.stat().st_ino)
        if path.is_dir():
            assert target.is_dir() and target.stat().st_mode & 0o777 == 0o755
        elif path.name not in {sidecar, "config.json", "SHA256SUMS"}:
            assert target.samefile(path) == (not copy)
            assert target.read_bytes() == path.read_bytes()
            if copy:
                assert target.stat().st_mode & 0o777 == 0o644
    tensors = load_file(base / "model.safetensors")
    calibration = {}
    x = torch.eye(16)
    for leaf in (groups[0], expert[1], "q_proj", "lm_head"):
        c = urtq_spec.urtq_decode(tensors[leaf + ".ext.trellis"], 2).float()
        y = 1.25 * tensors[leaf + ".su"].float()[:, None] * c * tensors[leaf + ".sv"]
        path = tmp_path / f"{leaf}.safetensors"
        save_file(dict(inputs=x, teacher_logits=y, eval_inputs=-x, eval_teacher_logits=-y), path)
        calibration[leaf] = dict(path=str(path))
    spec = dict(schema=stage.SCHEMA, src_dir=str(pact), calibration=calibration,
                config=dict(**SMALL, preserve_existing_modes=True, steps=3, warmup_steps=1))
    receipt = stage.run_svhqad_v2_stage(spec, out, production=False)
    assert receipt["activation_format_counts"] == {"a16": 12, "int8": 1}
    assert receipt["resident_delta_bytes"] == receipt["symlink_count"] == 0
    assert receipt["fresh_reload"] == dict.fromkeys(calibration, dict(max_abs_diff=0., mse=0., kl=0.))
    for root in (base, pact, out / "checkpoint"):
        _check_hashes(root)
        assert not any(path.is_symlink() for path in root.rglob("*"))
        if root != base:
            side = pqx_spec.read_pqx_sidecar(root)
            storage = pqx_spec.expand_leaf_storage(side["leaf_defaults"], side["leaf_overrides"], [*modes, "input_norm"])
            assert {name: storage[name].get("activation_format", A16) for name in modes} == modes


@pytest.mark.parametrize("code", [errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP])
def test_checkpoint_writers_publish_without_rename_flags(tmp_path, monkeypatch, code):
    base, pact, out = tmp_path / "base", tmp_path / "pact", tmp_path / "out"
    _checkpoint(base)
    _nested_assets(base)
    monkeypatch.setattr(pqx_checkpoint, "rename_new_at", Mock(side_effect=OSError(code, os.strerror(code))))
    write_checkpoint(base, pact, {"q_proj": A16, "lm_head": A16})
    assert stage.write_svhqad_checkpoint_atomic(pact, out)["resident_delta_bytes"] == 0
    for root in (pact, out):
        _check_hashes(root)
        assert not any(p.is_symlink() for p in root.rglob("*"))
        assert (root / "engram/L14.safetensors").samefile(base / "engram/L14.safetensors")
    assert set(tmp_path.iterdir()) == {base, pact, out}


@pytest.mark.parametrize("code", [errno.EINVAL, errno.EACCES, errno.EEXIST, errno.EXDEV])
def test_failed_rename_preserves_destination_and_cleans_stage(tmp_path, monkeypatch, code):
    dst = tmp_path / "dst"
    error = OSError(code, os.strerror(code))
    monkeypatch.setattr(pqx_checkpoint, "rename_new_at", Mock(side_effect=error))
    with pytest.raises(OSError) as caught:
        with pqx_checkpoint.staged_checkpoint(dst) as stage_dir:
            (stage_dir / "new").touch()
            if code == errno.EINVAL:
                dst.mkdir()
                (dst / "winner").write_bytes(b"original")
    if code == errno.EINVAL:
        assert isinstance(caught.value, FileExistsError) and caught.value.__cause__ is error
        assert (dst / "winner").read_bytes() == b"original" and list(tmp_path.iterdir()) == [dst]
    else:
        assert caught.value is error and not list(tmp_path.iterdir())


@pytest.mark.parametrize("fault", ["binary", "comment", "duplicate", "separator"])
def test_bad_sums_stop_pact_before_staging_and_stage_four_before_fitting(tmp_path, monkeypatch, fault):
    src, out = tmp_path / "src", tmp_path / "out"
    _checkpoint(src)
    sums = src / "SHA256SUMS"
    text = sums.read_text()
    line = text.splitlines()[0]
    bad = {"binary": line.replace("  ", " *"), "comment": "#  files", "duplicate": line, "separator": line.replace("  ", "\t")}
    sums.write_text(text + bad[fault] + "\n")
    _calibration(tmp_path / "fit")
    data = {"q_proj": dict(path=str(tmp_path / "fit"))}
    monkeypatch.setattr("prismaquant.pact_activation_modes.staged_checkpoint", lambda *args: pytest.fail("staging started"))
    monkeypatch.setattr(stage, "_fit_leaf", lambda *args: pytest.fail("fit started"))
    with pytest.raises(ValueError, match="SHA256SUMS"):
        write_checkpoint(src, out, {"q_proj": A16, "lm_head": A16})
    with pytest.raises(ValueError, match="SHA256SUMS"):
        stage.run_svhqad_v2_stage(dict(schema=stage.SCHEMA, src_dir=str(src), calibration=data, config=SMALL),
                                   out, production=False)
    assert set(tmp_path.iterdir()) == {src, tmp_path / "fit"}


@pytest.mark.parametrize("fault", ["file link", "dir link", "fifo", "existing", "dangling", "copy error"])
def test_checkpoint_failures_leave_no_partial_output(tmp_path, monkeypatch, fault):
    base, out = tmp_path / "base", tmp_path / "out"
    _checkpoint(base)
    _nested_assets(base)
    path = base / "encoding/bad"
    error = ValueError
    if fault == "fifo":
        os.mkfifo(path)
    elif fault.endswith("link"):
        path.symlink_to(base / ("engram" if fault == "dir link" else "config.json"))
    elif fault == "existing":
        out.mkdir()
        error = FileExistsError
    elif fault == "dangling":
        out.symlink_to(tmp_path / "missing")
        error = FileExistsError
    else:
        monkeypatch.setattr(os, "link", Mock(side_effect=OSError(errno.EXDEV, "cross-device link")))
        monkeypatch.setattr("shutil.copyfile", Mock(side_effect=OSError(errno.ENOSPC, "no space")))
        error = OSError
    before = set(tmp_path.rglob("*"))
    with pytest.raises(error):
        write_checkpoint(base, out, {"q_proj": A16, "lm_head": A16})
    assert set(tmp_path.rglob("*")) == before


def measured_rows(costs, noise, runs=3, each=60, seed=5):
    rng = random.Random(seed)
    rows = []
    for run, _ in itertools.product(range(runs), range(each)):
        modes = {leaf: rng.choice(FORMATS) for leaf in costs}
        rows.append((f"run{run}", modes, sum(costs[leaf][f] for leaf, f in modes.items() if f != A16) + rng.gauss(0, noise), noise))
    return rows


def test_the_fit_recovers_the_costs_and_removes_the_selection_bias():
    """Probe values with 60 % noise and a wrong scale: an allocation chosen on them looks better than it is; one chosen on the fit does not."""
    groups, true, lat = model(4, layers=8)
    rng = random.Random(9)
    probes = {leaf: {f: 0.5 * c * math.exp(rng.gauss(0, 0.6)) for f, c in row.items()} for leaf, row in true.items()}
    fitted, report = fit_leaf_costs(probes, measured_rows(true, 0.05))
    assert report["held_out_error"] < 10 < 1000 < report["held_out_error_of_scaled_probes"]
    loss = lambda costs, modes: sum(costs[leaf][f] for leaf, f in modes.items() if f != A16)
    budget = sum(min(t.values()) for t in lat.values()) * 3 // 2
    on_probe, on_fit = (allocate(groups, c, lat, FORMATS, max_prefill_ns=budget) for c in (probes, fitted))
    assert loss(true, on_probe) > 2 * loss(probes, on_probe)
    assert loss(fitted, on_fit) == pytest.approx(loss(true, on_fit), rel=0.01)
    best = allocate(groups, true, lat, FORMATS, max_prefill_ns=budget)
    assert loss(true, on_fit) <= 1.01 * loss(true, best) < loss(true, on_probe)


@pytest.mark.parametrize("joint_loss", [1e-8, 37.8, 324.0, 1e8])
def test_bank_residuals_protect_sensitive_leaves_in_the_exact_allocation(joint_loss):
    """At 37.8 the old fit gave all three outliers zero cost and chose NVFP4 for each one."""
    probes = {str(i): {"nvfp4": v} for i, v in enumerate([20, 16, 12] + [1] * 60)}
    small = dict.fromkeys(list(probes)[3:], "nvfp4")
    rows = [(run, modes, loss, 0.5) for run in "ABC" for modes, loss in [(small, 60), (dict.fromkeys(probes, "nvfp4"), joint_loss)]]
    costs, report = fit_leaf_costs(probes, rows)
    a, b, c, *rest = [costs[k]["nvfp4"] for k in probes]
    assert math.isfinite(a) and a > b > c > max(rest) and min(rest) > 0
    assert (a / c, b / c) == pytest.approx((20 / 12, 16 / 12))
    assert report["held_out_error"] <= report["held_out_error_of_scaled_probes"]
    latency = {k: {(A16,): 2, ("nvfp4",): 1} for k in probes}
    modes = allocate({k: [k] for k in probes}, costs, latency, (A16, "nvfp4"), max_prefill_ns=66)
    assert modes == {**small, "0": A16, "1": A16, "2": A16}


def test_fit_learns_individual_costs_only_when_they_predict_another_run():
    probes = {k: {"int8": 1.0} for k in "ab"}
    rows = [(run, {k: "int8"}, y, 0.01) for run, pair in [("A", (1, 3)), ("B", (1.2, 2.8))] for k, y in zip("ab", pair)]
    costs, report = fit_leaf_costs(probes, rows)
    assert [costs[k]["int8"] for k in "ab"] == pytest.approx([1.1, 2.9], abs=0.001)
    assert set(report) == {"spread", "floor", "held_out_error", "held_out_error_of_scaled_probes"}
    assert report["spread"] > 0 and 0 < report["floor"] < 1
    assert report["held_out_error_of_scaled_probes"] == pytest.approx(8200)
    assert report["held_out_error"] == pytest.approx(400, rel=0.01)
    # Reverse the signal on run B. Each training fold now predicts the wrong direction.
    _, report = fit_leaf_costs(probes, rows[:2] + [("B", {"b": "int8"}, 1.2, 0.01), ("B", {"a": "int8"}, 2.8, 0.01)])
    assert report["spread"] == report["floor"] == 0
    assert report["held_out_error"] == pytest.approx(8200)


@pytest.mark.parametrize("loss", [0.0, -10.0, 6.0, 6.0 + 1e-12])
def test_rank_deficient_bank_preserves_zero_and_positive_probes(loss):
    probes = {k: {"nvfp4": v, "int8": 0.0} for k, v in zip("abc", (2, 1, 0))}
    rows = [(run, {"a": "nvfp4", "b": "nvfp4", "c": f}, loss, 1e-10) for run in "AB" for f in ("int8", "nvfp4")]
    costs, report = fit_leaf_costs(probes, rows)
    assert all(row[A16] == row["int8"] == 0 for row in costs.values())
    assert costs["a"]["nvfp4"] > costs["b"]["nvfp4"] > costs["c"]["nvfp4"] == 0
    assert all(math.isfinite(v) for v in report.values())
    if loss > 0:
        assert [costs[k]["nvfp4"] for k in "ab"] == pytest.approx([4, 2])
    assert fit_leaf_costs(probes, rows) == (costs, report)


def test_all_zero_probes_give_no_support_for_measured_loss():
    rows = [(run, {"a": "int8"}, 3, 0.5) for run in "AB"]
    costs, report = fit_leaf_costs({"a": {"int8": 0}}, rows)
    assert costs == {"a": {A16: 0, "int8": 0}}
    assert report["held_out_error"] == report["held_out_error_of_scaled_probes"] == 36


def test_positive_probe_survives_scale_underflow():
    rows = [(run, {"a": "int8", "b": "int8"}, -1, 1) for run in "AB"]
    costs, _ = fit_leaf_costs({"a": {"int8": 1.0}, "b": {"int8": 1e-310}}, rows)
    assert costs["a"]["int8"] > costs["b"]["int8"] > 0


def test_the_fit_refuses_what_it_cannot_validate():
    _, true, _ = model(0)
    rows = measured_rows(true, 0.05)
    with pytest.raises(ValueError, match="two runs"):
        fit_leaf_costs(true, [("one", *row[1:]) for row in rows])
    with pytest.raises(ValueError, match="standard errors"):
        fit_leaf_costs(true, [(*row[:3], 0.0) for row in rows])
    for modes in ({"0.q": "alien"}, {"ghost": "int8"}, {"0.q": A16, "ghost": A16}, {}):
        with pytest.raises(ValueError, match="probed leaves"):
            fit_leaf_costs(true, [("a", modes, 1.0, 1.0), ("b", modes, 1.0, 1.0)])
    only_int8 = [(run, {k: "int8" for k, f in modes.items() if f == "int8"}, y, e) for run, modes, y, e in rows]
    assert {f for row in fit_leaf_costs(true, only_int8)[0].values() for f in row} == {A16, "int8"}


def test_fit_without_scipy_requires_unique_nonnegative_scales(monkeypatch):
    monkeypatch.setattr("prismaquant.pact_activation_modes.nnls", None)

    def fit(probe, loss):
        rows = [(run, {"q": "int8"}, loss, 1.) for run in ("a", "b")]
        return fit_leaf_costs({"q": {"int8": probe}}, rows)[0]["q"]["int8"]

    assert fit(2., 6.) == pytest.approx(6.)
    for probe, loss in ((2., -1.), (0., 1.)):
        with pytest.raises(ImportError, match="SciPy"):
            fit(probe, loss)


def test_the_command_writes_a_checkpoint_with_the_optimal_formats_and_the_same_weights(tmp_path):
    import hashlib
    groups, costs, lat = model(6)
    base, out = tmp_path / "base", tmp_path / "out"
    base.mkdir()
    storage = {leaf: {"quant_format": "urtq1", "activation_format": "int8"} for leaf in [*costs, "expert"]}       # an older allocation
    q_bytes = json.dumps({"must_understand": ["per_leaf_activation_precision", "urtq1"], "tensor_storage": storage}).encode()
    c_bytes = json.dumps({"model_type": "m", "quantization_config": {"must_understand": ["urtq1"]}}).encode()
    w_bytes = b"weights"
    (base / "quantization_config.json").write_bytes(q_bytes)
    (base / "config.json").write_bytes(c_bytes)
    (base / "model.safetensors").write_bytes(w_bytes)
    orig_sums = (
        f"{hashlib.sha256(c_bytes).hexdigest()}  config.json\n"
        f"{hashlib.sha256(w_bytes).hexdigest()}  model.safetensors\n"
        f"{hashlib.sha256(q_bytes).hexdigest()}  quantization_config.json\n"
    )
    (base / "SHA256SUMS").write_text(orig_sums)
    prices = tmp_path / "prices.json"
    prices.write_text(json.dumps({"a16_only": ["expert"], "groups": groups, "costs": costs, "latency_ns": {g: {"/".join(t): ns for t, ns in v.items()} for g, v in lat.items()}}))
    command = lambda ms, where: main(["--checkpoint", str(base), "--out", str(where), "--prices", str(prices), "--max-prefill-ms", str(ms)])
    assert command(500 / 1e6, out) == 0
    side = json.loads((out / "quantization_config.json").read_text())
    want = allocate(groups, costs, lat, FORMATS, max_prefill_ns=500)
    assert {leaf: s.get("activation_format", A16) for leaf, s in side["tensor_storage"].items()} == {**want, "expert": A16} and len(set(want.values())) > 1
    token = ["per_leaf_activation_precision_v2", "urtq1"]
    assert side["must_understand"] == json.loads((out / "config.json").read_text())["quantization_config"]["must_understand"] == token
    assert (out / "model.safetensors").samefile(base / "model.safetensors")
    # P2-7: SHA256SUMS refreshed in out without mutating base/SHA256SUMS
    assert (base / "SHA256SUMS").read_text() == orig_sums
    for line in (out / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
    fastest = sum(min(t.values()) for t in lat.values())
    assert command(f"0.{fastest:06d}", tmp_path / "fastest") == 0          # the decimal cap is exact: one ns less does not fit
    with pytest.raises(SystemExit):
        command(f"0.{fastest - 1:06d}", tmp_path / "none")
    with pytest.raises(ValueError, match="inside the input"):
        command(1, base / "new")
    assert not (tmp_path / "none").exists() and not (base / "new").exists()
