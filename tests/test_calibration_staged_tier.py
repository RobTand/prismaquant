"""Real calibration tensors, hashes and decoder parity through immutable inputs."""
import hashlib
import io
import json
import os
from pathlib import Path
from types import MappingProxyType

import pytest
import safetensors
import torch
from safetensors.torch import save

from prismaquant.calibration_data import load_calibration_input
from prismaquant.residency_map import StagedReadRefused, residency_resolver
from prismaquant.staged_tier_policy import (
    TierPolicyRefused, activate_staged_tier_policy, deactivate_staged_tier_policy_for_tests,
)
from staged_native_fixtures import bind, native_staged_state, publish_inputs


pytestmark = pytest.mark.usefixtures("native_staged_state")


def test_native_staged_launch_refuses_missing_bindings_before_activation(tmp_path, monkeypatch):
    from prismaquant import staged_tier_policy as policy

    monkeypatch.setenv('PRISMAQUANT_STAGED_ALLOWED_TIERS', 'ssd')
    monkeypatch.setenv(policy.PATH_ENV, str(tmp_path / 'manifest.json'))
    monkeypatch.delenv(policy.SHA_ENV, raising=False)
    monkeypatch.delenv(policy.READ_ENV, raising=False)
    before = policy.active_policy()
    with pytest.raises(ValueError) as exc:
        policy._activate_native_launch()
    assert str(exc.value) == 'incomplete explicit native staged-reader configuration'
    assert policy.active_policy() == before
    assert list(tmp_path.iterdir()) == []


def _calibration_ids():
    return torch.arange(32).reshape(4, 8)


@pytest.fixture(scope="module")
def calibration_blob():
    ids = _calibration_ids()
    provenance = {"source": "fixture", "fit_tokens": ids.numel(),
                  "nsamples": ids.shape[0], "seqlen": ids.shape[1],
                  "fit_ids_sha256": hashlib.sha256(
                      ids.to(torch.int32).numpy().tobytes()).hexdigest()}
    raw = save({"calibration_ids": ids},
               metadata={"calibration_provenance": json.dumps(provenance)})
    return raw, hashlib.sha256(raw).hexdigest()


def _artifact(tmp_path, calibration_blob):
    raw, sha = calibration_blob
    path = tmp_path / "pool" / "tokens.safetensors"
    path.parent.mkdir()
    path.write_bytes(raw)
    return path, sha


@pytest.fixture(scope="module")
def published_calibration(tmp_path_factory, calibration_blob):
    root = tmp_path_factory.mktemp("published-calibration")
    path, sha = _artifact(root, calibration_blob)
    path.chmod(0o444)
    return path, sha, MappingProxyType(publish_inputs(root, [path]))


def _legacy_load(path, sha):
    return load_calibration_input(path, expected_sha256=sha, n_samples=4, seqlen=8)


def _guard_pool(monkeypatch, pool_path):
    """Record any pool open on the Python, native, or decoder route.

    ``os.open`` alone does not intercept ``Path.read_bytes``/``io.open``,
    so all three routes are logged; the staged path must need none of them
    for the pool file.
    """
    opened_os, opened_io = [], []
    target = os.fspath(pool_path)

    def count_opens(opener, opened):
        def counted(file, *args, **kwargs):
            try:
                name = os.fspath(file)
            except TypeError:
                name = None
            if name == target:
                opened.append(name)
            return opener(file, *args, **kwargs)
        return counted

    monkeypatch.setattr(os, "open", count_opens(os.open, opened_os))
    monkeypatch.setattr(io, "open", count_opens(io.open, opened_io))
    real_safe_open = safetensors.safe_open
    calls = []

    def guarded(*args, **kwargs):
        calls.append(args[0] if args else None)
        return real_safe_open(*args, **kwargs)

    monkeypatch.setattr(safetensors, "safe_open", guarded)
    return opened_os, opened_io, calls


def test_pool_guard_detects_deliberate_pool_reads(tmp_path, monkeypatch, calibration_blob):
    """The guard itself is proven: a deliberate pool read is logged."""
    path, _sha = _artifact(tmp_path, calibration_blob)
    opened_os, opened_io, _calls = _guard_pool(monkeypatch, path)
    assert path.read_bytes()
    fd = os.open(path, os.O_RDONLY)
    try:
        assert os.pread(fd, 8, 0)
    finally:
        os.close(fd)
    assert opened_io == [os.fspath(path)]
    assert opened_os == [os.fspath(path)]


def _stage_calibration(monkeypatch, binding):
    resolver = bind(monkeypatch, binding)
    activate_staged_tier_policy('ssd')
    return Path(resolver.manifest.extents[0].object_path), resolver


def _close_reader(resolver):
    assert resolver._windows == 0
    witnesses = [fd for fd, _signature in resolver._fds.values()]
    resolver.close()
    assert resolver._fds == {}
    for fd in witnesses:
        with pytest.raises(OSError):
            os.fstat(fd)


def test_strict_unmapped_calibration_refuses_without_pool_bytes(tmp_path, monkeypatch, calibration_blob):
    path, sha = _artifact(tmp_path, calibration_blob)
    other = tmp_path / "pool" / "unrelated.safetensors"
    other.write_bytes(b"unrelated")
    _stage_calibration(monkeypatch, publish_inputs(tmp_path, [other]))
    opened_os, opened_io, safe_opens = _guard_pool(monkeypatch, path)
    with pytest.raises(TierPolicyRefused):
        load_calibration_input(path, expected_sha256=sha, n_samples=4, seqlen=8)
    assert opened_os == [] and opened_io == [] and safe_opens == []
    assert residency_resolver().report()['bytes_from_pool'] == 0


def test_strict_calibration_stage_serves_pinned_with_exact_release(monkeypatch, published_calibration):
    path, sha, binding = published_calibration
    ids = _calibration_ids()
    want_ids, want_receipt = _legacy_load(path, sha)
    assert torch.equal(want_ids, ids)
    _staged, resolver = _stage_calibration(monkeypatch, binding)
    opened_os, opened_io, safe_opens = _guard_pool(monkeypatch, path)
    got_ids, receipt = load_calibration_input(
        path, expected_sha256=sha, n_samples=4, seqlen=8)
    assert opened_os == [] and opened_io == [] and safe_opens == []
    assert torch.equal(got_ids, ids)
    assert receipt == want_receipt
    assert receipt["artifact_sha256"] == sha
    assert receipt["calibration_sha256"] == hashlib.sha256(ids.numpy().tobytes()).hexdigest()
    assert receipt["provenance"]["fit_ids_sha256"] != receipt["calibration_sha256"]
    assert got_ids.is_contiguous()
    report = resolver.report()
    assert report['bytes_from_pool'] == 0
    assert report['bytes_from_stage'] == path.stat().st_size
    assert any(row.get('pin_id') for row in report['serving_tiers'])
    _close_reader(resolver)
    assert torch.equal(got_ids, ids), 'decoded tokens must survive owner closure'


def test_strict_calibration_uses_only_the_declared_object(tmp_path, monkeypatch, calibration_blob):
    """An undeclared copy cannot choose the calibration tensor or its identity."""
    path, sha = _artifact(tmp_path, calibration_blob)
    ids = _calibration_ids()
    raw = path.read_bytes()
    alternative = tmp_path / 'undeclared-copy'
    alternative.write_bytes(b'X' + raw[1:])
    _staged, resolver = _stage_calibration(monkeypatch, publish_inputs(tmp_path, [path]))
    opened_os, opened_io, safe_opens = _guard_pool(monkeypatch, path)
    got_ids, receipt = load_calibration_input(
        path, expected_sha256=sha, n_samples=4, seqlen=8)
    assert opened_os == [] and opened_io == [] and safe_opens == []
    assert torch.equal(got_ids, ids)
    assert receipt["artifact_sha256"] == sha
    report = resolver.report()
    assert report['bytes_from_ram'] == 0
    assert report['bytes_from_stage'] == len(raw)
    assert report['bytes_from_pool'] == 0
    row = report['serving_tiers'][-1]
    assert row['tier'] == 'stage' and row['pin_id'] and row['range_ref']
    _close_reader(resolver)
    assert alternative.read_bytes() == b'X' + raw[1:]


def test_strict_calibration_never_falls_back_from_a_changed_declared_object(
    tmp_path, monkeypatch, calibration_blob,
):
    path, sha = _artifact(tmp_path, calibration_blob)
    ids = _calibration_ids()
    raw = path.read_bytes()
    alternative = tmp_path / 'valid-undeclared-copy'
    alternative.write_bytes(raw)
    staged, resolver = _stage_calibration(monkeypatch, publish_inputs(tmp_path, [path]))
    staged.chmod(0o600)
    staged.write_bytes(b'X' + raw[1:])
    opened_os, opened_io, safe_opens = _guard_pool(monkeypatch, path)
    with pytest.raises(TierPolicyRefused):
        load_calibration_input(path, expected_sha256=sha, n_samples=4, seqlen=8)
    assert opened_os == [] and opened_io == [] and safe_opens == []
    report = resolver.report()
    assert report['bytes_from_pool'] == 0
    _close_reader(resolver)
    assert alternative.read_bytes() == raw
    # The ordinary decoder independently proves that the ignored copy is valid.
    deactivate_staged_tier_policy_for_tests()
    got, receipt = _legacy_load(alternative, sha)
    assert torch.equal(got, ids) and receipt['artifact_sha256'] == sha


def test_strict_calibration_corrupt_stage_fails_clear(tmp_path, monkeypatch, calibration_blob):
    path, sha = _artifact(tmp_path, calibration_blob)
    staged, resolver = _stage_calibration(monkeypatch, publish_inputs(tmp_path, [path]))
    blob = staged.read_bytes()
    staged.chmod(0o600)
    staged.write_bytes(blob[:-1] + bytes([blob[-1] ^ 0xFF]))
    opened_os, opened_io, safe_opens = _guard_pool(monkeypatch, path)
    with pytest.raises(TierPolicyRefused):
        load_calibration_input(path, expected_sha256=sha, n_samples=4, seqlen=8)
    assert opened_os == [] and opened_io == [] and safe_opens == []
    assert resolver.report()['bytes_from_pool'] == 0
    _close_reader(resolver)


def test_strict_calibration_wrong_pin_refuses_without_pool_bytes(monkeypatch, published_calibration):
    path, _sha, binding = published_calibration
    _staged, resolver = _stage_calibration(monkeypatch, binding)
    opened_os, opened_io, safe_opens = _guard_pool(monkeypatch, path)
    with pytest.raises(StagedReadRefused, match='source digest differs from requested identity'):
        load_calibration_input(path, expected_sha256="0" * 64, n_samples=4, seqlen=8)
    assert opened_os == [] and opened_io == [] and safe_opens == []
    assert resolver.report()['bytes_from_pool'] == 0


def _replace_once(blob: bytes, old: bytes, new: bytes) -> bytes:
    assert len(old) == len(new)
    assert blob.count(old) == 1, blob.count(old)
    return blob.replace(old, new)


def _gap_artifact(raw):
    """Add eight unclaimed bytes before a tensor with the correct span size."""
    size = int.from_bytes(raw[:8], "little")
    head, payload = raw[:8 + size], raw[8 + size:]
    assert b'"data_offsets":[0,256]' in head
    head = _replace_once(head, b'"data_offsets":[0,256]', b'"data_offsets":[8,264]')
    return "gap.safetensors", head + b"\x00" * 8 + payload


def _trailing_artifact(raw):
    """Valid tensor framing with bytes past the payload end."""
    return "trailing.safetensors", raw + b"\x00" * 16


def _bad_row_artifact(raw):
    """A tensor row the format's dtype table cannot name."""
    size = int.from_bytes(raw[:8], "little")
    header = raw[8:8 + size]
    assert b'"dtype":"I64"' in header
    header = _replace_once(header, b'"dtype":"I64"', b'"dtype":"XXX"')
    return "badrow.safetensors", raw[:8] + header + raw[8 + size:]


@pytest.mark.parametrize("make", [_gap_artifact, _trailing_artifact, _bad_row_artifact])
def test_strict_malformed_calibration_refuses_parity(tmp_path, monkeypatch, make, calibration_blob):
    raw, _ = calibration_blob
    name, bad = make(raw)
    assert bad != raw
    path = tmp_path / "pool" / name
    path.parent.mkdir()
    path.write_bytes(bad)
    sha = hashlib.sha256(bad).hexdigest()
    with pytest.raises(Exception):
        _legacy_load(path, sha)
    _staged, resolver = _stage_calibration(monkeypatch, publish_inputs(tmp_path, [path]))
    opened_os, opened_io, safe_opens = _guard_pool(monkeypatch, path)
    with pytest.raises(Exception):
        load_calibration_input(path, expected_sha256=sha, n_samples=4, seqlen=8)
    assert opened_os == [] and opened_io == [] and safe_opens == []
    assert resolver.report()['bytes_from_pool'] == 0
    _close_reader(resolver)
