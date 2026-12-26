"""Stage 4 release, PACT activation-mode handoff, and atomic checkpoint publication tests."""
import errno
import json
import os
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import load_file, save_file

from prismaquant import pqx_checkpoint_stage, pqx_qad, pqx_spec, pqx_svhqad_v2 as stage, urtq_spec
from prismaquant.pact_activation_modes import A16, write_checkpoint
from prismaquant.pqx_compile import Plane, compile_pqx_release
from tests import pqx_release_fixtures as release
from tests.pqx_svhqad_fixtures import (
    A16_LEAVES,
    SMALL,
    _calibration,
    _check_hashes,
    _checkpoint,
    _nested_assets,
    check_production_stage_and_cli,
)


@pytest.fixture
def compiled_release(tmp_path, monkeypatch):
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
    monkeypatch.setattr(pqx_checkpoint_stage, "rename_new_at", Mock(side_effect=OSError(code, os.strerror(code))))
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
    monkeypatch.setattr(pqx_checkpoint_stage, "rename_new_at", Mock(side_effect=error))
    with pytest.raises(OSError) as caught:
        with pqx_checkpoint_stage.staged_checkpoint(dst) as stage_dir:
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
