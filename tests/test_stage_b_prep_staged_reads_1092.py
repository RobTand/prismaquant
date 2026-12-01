"""The real preparation reads immutable staged inputs, with no canonical opens.

The scientific submission still declares its original ranges and digests.
Execution uses an exact native v1 read contract over those ranges, published by
the existing fixture materializer. This does not qualify the submission's v2
scientific wire format as a native launch contract. Digest, missing-input,
unbound-launch and retained output-root controls use the real resolver.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import struct
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for _entry in (ROOT, ROOT / "tools"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

from prismaquant import stage_b_prep_io as io  # noqa: E402
from prismaquant.joint_adjoint_checkpoints import (  # noqa: E402
    exact_entry_record, write_adjoint_checkpoint,
)
from prismaquant.joint_layer_quanta import ADJOINT_CAPTURE_SCHEMA  # noqa: E402
from prismaquant.perturbed_x_cache import write_exact_activation_cache_entry  # noqa: E402
from prismaquant.residency_map import ENV_VAR, residency_report  # noqa: E402
from prismaquant.staged_manifest import READ_ENV  # noqa: E402
from prepared_input_fixtures import FMT, LAYERS, _execution, _production_pkl, _qnames, _render_files  # noqa: E402
from staged_native_fixtures import bind, native_staged_state, publish_inputs  # noqa: E402

PREFIX = "model.layers."
SCOPE = {"fixture": "exec-cli"}
SESSION = {"generation": "fixture-gen-862", "run_identity_sha256": "cd" * 32}
_RECORDED_READS = None


@pytest.fixture(autouse=True)
def _unbind_staged_reads(native_staged_state):
    yield


def _stage_manifest(tmp_path, monkeypatch, manifest, *, skip=(), corrupt=()):
    """Publish exact ranges through the native materializer and bind its owner."""
    ranges = {}
    for entry in manifest['entries']:
        if entry['path'] not in skip:
            ranges.setdefault(Path(entry['path']), []).append(
                (entry['offset'], entry['offset'] + entry['bytes']))
    binding = publish_inputs(tmp_path, list(ranges), ranges=ranges)
    resolver = bind(monkeypatch, binding)
    staged = {extent.source_path: extent.object_path for extent in resolver.manifest.extents}
    for path in corrupt:
        copy = Path(staged[path])
        raw = bytearray(copy.read_bytes())
        raw[-1] ^= 0xFF
        copy.chmod(0o600)
        copy.write_bytes(bytes(raw))
    return staged


def _write_json(path, data):
    raw = json.dumps(data).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _checkpoint(model):
    model.mkdir()
    weight_map = {}
    prefix = "model.language_model."
    for layer in LAYERS:
        counts = {f"{prefix}layers.{layer}.norm.weight": 32,
                  f"{prefix}layers.{layer}.mlp.weight": 8192}
        if layer == 0:
            counts = {f"{prefix}embed_tokens.weight": 4096, **counts}
        if layer == 3:
            counts = {f"{prefix}layers.2.extra.weight": 16, **counts,
                      f"{prefix}norm.weight": 64, "lm_head.weight": 4096}
        shard = f"layer-{layer}.safetensors"
        header, offset = {}, 0
        for name, size in counts.items():
            header[name] = {"dtype": "U8", "shape": [size],
                            "data_offsets": [offset, offset + size]}
            offset += size
        raw = json.dumps(header).encode()
        (model / shard).write_bytes(struct.pack("<Q", len(raw)) + raw + bytes(offset))
        weight_map.update(dict.fromkeys(counts, shard))
    _write_json(model / "model.safetensors.index.json", {"weight_map": weight_map})


@pytest.fixture(scope="module")
def campaign_inputs(tmp_path_factory):
    pool = tmp_path_factory.mktemp("stage-b-pool")
    model = pool / "model"
    _checkpoint(model)
    head = model / "head.bin"
    head.write_bytes(bytes([1]) * 100)
    calibration = pool / "calib.pt"
    calibration.write_bytes(bytes(512))
    production = _production_pkl(pool, _render_files(pool))
    campaign = dict(plan_path=pool / "plan.json", prepared_path=pool / "prepared.json",
                    parent_path=pool / "parent.json", derivation=pool / "derivation.json",
                    partition=pool / "partition.json")
    campaign["plan_sha"] = _write_json(campaign["plan_path"], {
        "output_root": str(pool / "campaign"), "model": str(model),
        "distributed_campaign": {}, "execution": _execution(),
        "calibration_input": {"path": str(calibration), "sha256": "a" * 64}})
    campaign["prepared_sha"] = _write_json(campaign["prepared_path"], {
        "formats_by_qname": {name: [FMT] for layer in LAYERS for name in _qnames(layer)},
        "production_cache": {"path": str(production),
                             "sha256": hashlib.sha256(production.read_bytes()).hexdigest()}})
    entries = [{"path": str(head), "offset": 0, "bytes": 100, "sha256": None}]
    entries.extend({"path": str(model / f"layer-{layer}.safetensors"),
                    "offset": 0, "bytes": 200, "sha256": None} for layer in LAYERS)
    campaign["parent_sha"] = _write_json(campaign["parent_path"], {
        "schema": "prismaquant.prismabuild.data_manifest.v1",
        "produced_by": {"plan": str(campaign["plan_path"])}, "mount_prefix": "/mnt/shared",
        "entries": entries, "entry_count": len(entries), "total_bytes": 900,
        "annotations": {"campaign_scope": SCOPE, "layers": LAYERS,
                        "argv": ["python3", "-m", "prismaquant.joint_adjoint_capture",
                                 "--prepared", str(campaign["prepared_path"]),
                                 "--prepared-sha256", campaign["prepared_sha"]],
                        "phases": [{"name": "head", "bytes": 100, "cumulative_bytes": 100},
                                   *({"name": f"layer-{layer}", "bytes": 200,
                                      "cumulative_bytes": 300 + 200 * layer} for layer in LAYERS)]}})
    _write_json(campaign["derivation"], {"chunk_target_bytes": 200, "stride": 2,
        "ram_window_gib": 160, "max_resident_consumers": 2})
    _write_json(campaign["partition"], {"windows_by_layer": dict.fromkeys(LAYERS, 2)})
    space = pool / "adjoint-space"
    (space / "entries").mkdir(parents=True)
    tensor = torch.zeros(2, 4)
    boundary_entries = {}
    for boundary in LAYERS:
        rows = []
        for batch in range(3):
            slot = f"boundary-{batch}-{boundary}"
            ref = write_exact_activation_cache_entry(space / "entries", f"{slot}-at-{boundary}",
                tensor, identity={"session": SESSION, "slot": slot, "kind": "boundary",
                    "coordinates": {"batch": batch, "boundary": boundary, "probe": None}},
                max_tensor_bytes=1 << 20, max_file_bytes=1 << 20)
            rows.append(exact_entry_record(ref))
        boundary_entries[str(boundary)] = rows
    coordinates = [(probe, batch) for probe in range(2) for batch in range(3)]
    checkpoints = [write_adjoint_checkpoint(space, boundary=boundary,
        session={**SESSION, "kind": "adjoint_checkpoint"},
        cotangents=dict.fromkeys(coordinates, tensor),
        shared_adjoint={key: {"scale": 1.0} for key in coordinates},
        shared_pass={batch: {"mask": [0, 1]} for batch in range(3)})
        for boundary in (2, 4)]
    receipt_path = space / "adjoint-capture.json"
    _write_json(receipt_path, {"schema": ADJOINT_CAPTURE_SCHEMA,
        "run_identity": {"plan_sha256": campaign["plan_sha"],
                         "prepared_sha256": campaign["prepared_sha"], "campaign_scope": SCOPE},
        "stride": {"value": 2, "source": None, "boundaries": [4, 2], "max_chain_layers": 1},
        "boundary_storage": {"session": SESSION, "policy": {"prefetch_batches": 2},
                             "directory": str(space / "entries")},
        "boundary_entries": boundary_entries, "checkpoints": checkpoints, "status": "complete"})
    return pool, campaign, receipt_path


def _generator_args(campaign, receipt_path, metadata):
    return ["--plan", str(campaign["plan_path"]), "--plan-sha256", campaign["plan_sha"],
            "--prepared", str(campaign["prepared_path"]), "--prepared-sha256", campaign["prepared_sha"],
            "--parent-manifest", str(campaign["parent_path"]),
            "--parent-manifest-sha256", campaign["parent_sha"],
            "--derivation", str(campaign["derivation"]), "--partition", str(campaign["partition"]),
            "--adjoint-receipt", str(receipt_path), "--metadata-root", str(metadata),
            "--executable-readsets", "--source-layers-prefix", PREFIX]


@pytest.fixture
def staged_campaign(tmp_path, campaign_inputs):
    import stage_b_preparation_submission as sub

    pool, campaign, receipt_path = campaign_inputs
    metadata = pool / tmp_path.name / "metadata-generation"
    out = tmp_path / "submission"
    assert sub.main(["regenerate", *_generator_args(campaign, receipt_path, metadata),
                     "--out", str(out), "--mount-prefix", str(pool)]) == 0
    submission = json.loads((out / "submission.json").read_text())
    manifest = json.loads(gzip.decompress((out / "read-manifest.json.gz").read_bytes()))
    return pool, campaign, receipt_path, metadata, submission, manifest


def _audit(event, args):
    if _RECORDED_READS is None or event != "open":
        return
    path, mode, flags = args
    if isinstance(path, (str, bytes, os.PathLike)):
        reads = ("r" in mode or "+" in mode) if isinstance(mode, str) else (
            flags & os.O_ACCMODE in (os.O_RDONLY, os.O_RDWR))
        if reads:
            _RECORDED_READS.append(os.fsdecode(path))


sys.addaudithook(_audit)


def _recorded_reads(call):
    global _RECORDED_READS
    reads = _RECORDED_READS = []
    real_open = os.open

    def observed_open(path, flags, mode=0o777, *, dir_fd=None):
        fd = real_open(path, flags, mode, dir_fd=dir_fd)
        try:
            if flags & os.O_ACCMODE in (os.O_RDONLY, os.O_RDWR):
                reads.append(os.readlink(f"/proc/self/fd/{fd}"))
        except BaseException:
            os.close(fd)
            raise
        return fd

    try:
        with patch.object(os, "open", observed_open):
            return call(), reads
    finally:
        _RECORDED_READS = None


def _strict_argv(campaign, receipt_path, metadata):
    return _generator_args(campaign, receipt_path, metadata) + [
        "--data-manifest-sha256", os.environ.get(READ_ENV, 'a' * 64)]


def _pool_inputs(opened, pool, metadata):
    inputs = set()
    for raw in opened:
        path = Path(os.path.normpath(os.path.abspath(raw)))
        if path.is_relative_to(pool) and not path.is_relative_to(metadata) \
                and not path.is_dir():
            inputs.add(str(path))
    return inputs


def test_every_input_the_generator_opens_is_a_staged_copy(tmp_path, monkeypatch, staged_campaign):
    import regenerate_joint_quanta as regen

    pool, campaign, receipt_path, metadata, _submission, manifest = staged_campaign
    staged = _stage_manifest(tmp_path, monkeypatch, manifest)

    code, opened = _recorded_reads(lambda: regen.main(
        _strict_argv(campaign, receipt_path, metadata)))
    assert code == 0
    assert (metadata / "records" / "records.json").is_file()
    pool_reads = _pool_inputs(opened, pool, metadata)
    assert not pool_reads, f"opened at the pool path, not the stage: {sorted(pool_reads)}"
    opened_normal = {os.path.normpath(os.path.abspath(raw)) for raw in opened}
    served = {path for path, copy in staged.items() if copy in opened_normal}
    # What the unstrict run opens at the pool (test_stage_b_prep_io_1070),
    # every one of them now at its stage copy.
    expected = {str(campaign[key]) for key in (
        "plan_path", "prepared_path", "parent_path", "derivation", "partition")}
    expected |= {str(receipt_path)}
    plan = json.loads(campaign["plan_path"].read_text())
    model = Path(plan["model"])
    expected |= {str(model / "model.safetensors.index.json")}
    expected |= {str(path) for path in model.glob("*.safetensors")}
    assert expected <= served, sorted(expected - served)
    report = residency_report()
    assert report is not None and report["fallbacks"] == []


def test_an_unstaged_input_refuses_and_never_reads_the_pool(tmp_path, monkeypatch, capsys, staged_campaign):
    import regenerate_joint_quanta as regen

    pool, campaign, receipt_path, metadata, _submission, manifest = staged_campaign
    prepared = json.loads(campaign["prepared_path"].read_text())
    pickle_path = os.path.normpath(prepared["production_cache"]["path"])
    _stage_manifest(tmp_path, monkeypatch, manifest, skip={pickle_path})

    code, opened = _recorded_reads(lambda: regen.main(
        _strict_argv(campaign, receipt_path, metadata)))
    assert code == regen.EXIT_REFUSED
    err = capsys.readouterr().err
    assert "production cache" in err and "not staged" in err
    assert pickle_path not in {os.path.normpath(os.path.abspath(p)) for p in opened}
    assert not _pool_inputs(opened, pool, metadata)


def test_a_staged_copy_rewritten_in_place_refuses(tmp_path, monkeypatch, capsys, staged_campaign):
    """The immutable reader refuses an object changed after publication."""
    import regenerate_joint_quanta as regen

    pool, campaign, receipt_path, metadata, _submission, manifest = staged_campaign
    _stage_manifest(tmp_path, monkeypatch, manifest,
                    corrupt={os.path.normpath(str(receipt_path))})

    code, opened = _recorded_reads(lambda: regen.main(
        _strict_argv(campaign, receipt_path, metadata)))
    assert code != 0
    assert "Stage A proof" in capsys.readouterr().err
    assert not _pool_inputs(opened, pool, metadata)


def test_bytes_that_miss_the_entry_digest_refuse(tmp_path, monkeypatch, capsys, staged_campaign):
    """The reader hashes what it read, whatever the lease handed it."""
    import regenerate_joint_quanta as regen
    from prismaquant import staged_whole_file

    pool, campaign, receipt_path, metadata, _submission, manifest = staged_campaign
    _stage_manifest(tmp_path, monkeypatch, manifest)
    real = staged_whole_file.read_staged_entry
    receipt = os.path.normpath(str(receipt_path))

    def altered(resolver, path, staged, *, label, max_bytes=None):
        raw = real(resolver, path, staged, label=label, max_bytes=max_bytes)
        return raw + b" " if os.path.normpath(str(path)) == receipt else raw

    monkeypatch.setattr(staged_whole_file, "read_staged_entry", altered)
    code, _opened = _recorded_reads(lambda: regen.main(
        _strict_argv(campaign, receipt_path, metadata)))
    assert code == regen.EXIT_REFUSED
    err = capsys.readouterr().err
    assert "Stage A proof" in err and "staged bytes hash to" in err


def test_the_flag_refuses_without_a_residency_map(monkeypatch, capsys, staged_campaign):
    import regenerate_joint_quanta as regen

    pool, campaign, receipt_path, metadata, _submission, _manifest = staged_campaign
    monkeypatch.delenv(ENV_VAR, raising=False)
    code = regen.main(_strict_argv(campaign, receipt_path, metadata))
    assert code == regen.EXIT_REFUSED
    assert "--residency stage" in capsys.readouterr().err
    assert not metadata.exists()


def test_the_submission_declares_every_digest_and_the_strict_flags(staged_campaign):
    _pool, campaign, _receipt, _metadata, submission, manifest = staged_campaign
    head = io.head_phase_entries(json.loads(campaign["parent_path"].read_text()))
    head_keys = {(row["path"], row["offset"]) for row in head}
    for entry in manifest["entries"]:
        if (entry["path"], entry["offset"]) in head_keys:
            continue
        with open(entry["path"], "rb") as handle:
            handle.seek(entry["offset"])
            blob = handle.read(entry["bytes"])
        assert entry["sha256"] == hashlib.sha256(blob).hexdigest(), entry["path"]
    raw = Path(submission["data_manifest"]["path"]).read_bytes()
    assert gzip.decompress(raw)
    assert submission["strict_read_flags"] == [
        "--data-manifest-sha256", hashlib.sha256(raw).hexdigest(),
        "--allowed-tiers", "ssd"]


def test_bind_refuses_a_second_digest_and_a_malformed_one(tmp_path, monkeypatch):
    source = tmp_path / 'control.json'
    source.write_bytes(b'{}')
    binding = publish_inputs(tmp_path, [source])
    bind(monkeypatch, binding)
    digest = binding['read_contract_sha256']
    with pytest.raises(io.PreparationReadRefused, match="64-character"):
        io.bind_staged_reads(manifest_sha256="abc", allowed_tiers="ssd")
    io.bind_staged_reads(manifest_sha256=digest, allowed_tiers="ssd",
                         own_outputs=[tmp_path / "a"])
    again = io.bind_staged_reads(manifest_sha256=digest, allowed_tiers="ssd",
                                 own_outputs=[tmp_path / "b"])
    assert again.owns(tmp_path / "a" / "x") and again.owns(tmp_path / "b" / "y")
    with pytest.raises(io.PreparationReadRefused, match="already bound"):
        io.bind_staged_reads(manifest_sha256="d" * 64, allowed_tiers="ssd")


def test_the_bound_reader_serves_read_bound_while_bound(tmp_path, monkeypatch):
    from prismaquant import stage_inputs

    target = tmp_path / "control.json"
    target.write_bytes(b"{}")
    binding = publish_inputs(tmp_path, [target])
    bind(monkeypatch, binding)
    reads = io.bind_staged_reads(manifest_sha256=binding['read_contract_sha256'],
                                 allowed_tiers="ssd")
    calls = []
    real = reads.whole
    def observed(path, *, sha256, where, max_bytes=None):
        calls.append((str(path), sha256, where))
        return real(path, sha256=sha256, where=where, max_bytes=max_bytes)
    monkeypatch.setattr(reads, "whole", observed)
    record = {"path": str(target), "sha256": hashlib.sha256(b"{}").hexdigest()}
    stage_inputs._BOUND_BYTES.clear()
    assert stage_inputs.read_bound(record, "control") == b"{}"
    assert calls == [(str(target), record["sha256"], "control")]
    io.reset_staged_reads_for_tests()
    assert stage_inputs.BOUND_READER is None
