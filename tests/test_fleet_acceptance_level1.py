"""CPU checks for quantum production, staged reads, and cost joins."""
from __future__ import annotations

import builtins
import gzip
import hashlib
import io
import json
import os
import pickle
from pathlib import Path
import shutil

import pytest
import torch
from safetensors.torch import save

from staged_native_fixtures import bind, native_staged_state, publish_inputs
from prismaquant.cost_stage_checkpoint import canonical_json_sha256
from prismaquant.staged_tier_policy import staged_tier_policy_test_context

FORMATS = ("TESSERA_BF16_K1_R1792", "TESSERA_E4M3_K1_R896")


@pytest.fixture(autouse=True)
def _native_policy(native_staged_state):
    with staged_tier_policy_test_context('ssd'):
        yield


@pytest.fixture
def staged(campaign, tmp_path):
    files = list(dict.fromkeys(Path(e['path']) for e in campaign['parent']['entries']))
    return publish_inputs(tmp_path, files)


def _tensors():
    return {
        "w0": torch.linspace(-2, 2, 64, dtype=torch.float32).reshape(8, 8),
        "w1": torch.arange(64, dtype=torch.float32).reshape(8, 8),
    }


def _receipt(plan_sha, prepared_sha, scope):
    space = Path("/mnt/shared/fixture/out/layer-quanta/adjoint")
    directory = space / "exact-boundaries"
    session = {"generation": "fixture-generation", "run_identity_sha256": "ab" * 32}

    def entry(path):
        return {"name": path.stem, "path": str(path), "file_bytes": 4096,
                "sha256": hashlib.sha256(str(path).encode()).hexdigest()}

    checkpoints = []
    for boundary in (2, 1):
        entries = space / "checkpoints" / f"boundary-{boundary:03d}" / "entries"
        record = {
            "schema": "prismaquant.joint_adjoint_checkpoint.v1", "boundary": boundary,
            "session": {**session, "kind": "adjoint_checkpoint"},
            "activation_entries": [entry(entries / f"cotangent-{probe}-{batch}.pt")
                                   for probe in range(2) for batch in range(2)],
            "shared_state_entries": [entry(entries / f"shared-{batch}.pt") for batch in range(2)],
        }
        record["cotangent_sha256"] = canonical_json_sha256(record, where="adjoint checkpoint")
        checkpoints.append(record)
    return {
        "schema": "prismaquant.joint_adjoint_capture.v1", "status": "complete",
        "run_identity": {"plan_sha256": plan_sha, "prepared_sha256": prepared_sha,
                         "read_manifest_sha256": "2" * 64, "implementation_sha256": "9" * 64,
                         "unit_roster_sha256": "8" * 64, "campaign_scope": scope,
                         "n_probes": 2, "seed_base": 7, "calibration_shape": [2, 8],
                         "calibration_sha256": "7" * 64},
        "stride": {"value": 1, "source": None, "boundaries": [2, 1], "max_chain_layers": 0},
        "boundary_storage": {"session": session, "policy": {"prefetch_batches": 1},
                             "directory": str(directory)},
        "boundary_entries": {
            str(k): [entry(directory / session["generation"] / "entries" / f"boundary-{b}-{k}-at-{k}.pt")
                     for b in range(2)] for k in range(2)},
        "checkpoints": checkpoints, "retention": {"retained": True}, "telemetry": {"wall_s": 1.0},
    }


@pytest.fixture(scope="module")
def campaign(tmp_path_factory):
    """Harness fixture: two shards, one nonzero-offset range, real digests."""
    tmp = tmp_path_factory.mktemp("accept")
    files = tmp / "pool" / "model"
    files.mkdir(parents=True)
    head_raw = hashlib.sha256(b"fleet-acceptance-head").digest() * 8
    shard = save(_tensors())
    head, layer0, layer1 = (files / name for name in ("head.bin", "shard-0.safetensors", "shard-1.safetensors"))
    for path, raw in ((head, head_raw), (layer0, shard), (layer1, shard)):
        path.write_bytes(raw)
    half = len(shard) // 2
    entries = [
        {"path": str(path), "offset": offset, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        for path, offset, raw in ((head, 0, head_raw), (layer0, 0, shard),
                                  (layer1, 0, shard[:half]), (layer1, half, shard[half:]))
    ]
    total = sum(e["bytes"] for e in entries)
    running, phases = 0, []
    for name, size in (("head", entries[0]["bytes"]),
                       ("layer-0", entries[1]["bytes"]),
                       ("layer-1", entries[2]["bytes"] + entries[3]["bytes"])):
        running += size
        phases.append({"name": name, "bytes": size,
                       "cumulative_bytes": running})
    assert running == total
    parent = {
        "schema": "prismaquant.prismabuild.data_manifest.v1",
        "produced_by": {"tool": "fleet-acceptance-harness"},
        "mount_prefix": str(files),
        "entries": entries, "entry_count": 4, "total_bytes": total,
        "annotations": {
            "campaign_scope": {"campaign": "fleet-acceptance", "layers": [0, 1]},
            "layers": [0, 1], "phases": phases,
        },
    }
    units = [f"model.layers.{layer}.mlp.gate_proj" for layer in (0, 1)]
    prepared = {"formats_by_qname": {name: list(FORMATS) for name in units}}
    plan = {"output_root": str(tmp / "campaign"),
            "model": str(tmp / "pool" / "model"), "distributed_campaign": {}}
    sealed = {}
    for name, payload in (("plan.json", plan), ("prepared.json", prepared),
                          ("parent.json", parent)):
        raw = json.dumps(payload, sort_keys=True).encode()
        (tmp / name).write_bytes(raw)
        sealed[name] = hashlib.sha256(raw).hexdigest()
    receipt = _receipt(sealed["plan.json"], sealed["prepared.json"],
                       parent["annotations"]["campaign_scope"])
    return {"tmp": tmp, "plan": plan, "prepared": prepared, "parent": parent,
            "plan_sha": sealed["plan.json"],
            "prepared_sha": sealed["prepared.json"],
            "parent_sha": sealed["parent.json"], "receipt": receipt}


@pytest.fixture(scope="module")
def produced(campaign):
    """The real PQ producer on the harness fixture, persisted by digest."""
    from prismaquant.joint_layer_quanta import (  # noqa: E402
        layer_quanta,
        seal_manifest_bytes,
        verify_quanta_coverage,
    )
    built = layer_quanta(
        campaign["plan"], campaign["prepared"], campaign["parent"],
        chunk_target_bytes=1 << 20, stride=1,
        output_root=str(campaign["tmp"] / "campaign"),
        plan_path=str(campaign["tmp"] / "plan.json"),
        plan_sha256=campaign["plan_sha"],
        prepared_path=str(campaign["tmp"] / "prepared.json"),
        prepared_sha256=campaign["prepared_sha"],
        parent_manifest_sha256=campaign["parent_sha"],
        window_partition={"windows_by_layer": {"0": 1, "1": 1}},
        adjoint_receipt=campaign["receipt"])
    proof = verify_quanta_coverage(built["records"], campaign["parent"])
    assert proof["layers"] == [0, 1]
    assert len(built["records"]) == 2
    root = campaign["tmp"] / "campaign" / "layer-quanta"
    (root / "records").mkdir(parents=True)
    for record in built["records"]:
        quantum_id = record["quantum_id"]
        (root / "records" / f"{quantum_id}.json").write_text(
            json.dumps(record))
        manifest_path = root / record["read_set"]["manifest_path"]
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_bytes(seal_manifest_bytes(
            built["slice_manifests"][quantum_id]))
        assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == \
            record["read_set"]["manifest_sha256"]
    return built


def test_slice_wire_digests_cover_sealed_bytes(produced, campaign):
    """ID-03: every slice digest is SHA-256 over the sealed wire bytes."""
    for record in produced["records"]:
        raw = (campaign["tmp"] / "campaign" / "layer-quanta"
               / record["read_set"]["manifest_path"]).read_bytes()
        assert record["read_set"]["manifest_sha256"] == \
            hashlib.sha256(raw).hexdigest()
        assert len(raw) > 0


@pytest.fixture
def cost_row():
    from prismaquant.joint_aura import arithmetic_identity
    from prismaquant.joint_aura_rows import joint_identity_sha256, make_joint_aura_entry
    from prismaquant.production_weight_cache import _cb_cache_tensor_identity

    source = {
        "config": {"fixture": True}, "weight_map": {"fixture.weight": "fixture.weight"},
        "shards": [{"path": "/fixture/join-fixture.safetensors", "size": 1,
                    "sha256": hashlib.sha256(b"join-fixture").hexdigest()}],
    }
    probe = {
        "schema": "prismaquant.joint_aura.probes.v2",
        "source_model": {"schema": "prismaquant.streamed_model.identity.v1",
                         "source": "join-fixture", "resolved_commit": None, **source,
                         "content_sha256": canonical_json_sha256(source, where="fixture streamed model identity")},
        "calibration_sha256": "1" * 64, "calibration_shape": [1, 4],
        "calibration_dtype": "torch.int64", "producer_source_sha256": "2" * 64,
        "n_probes": 3, "seed_base": 7000, "token_scope": "causal", "distribution": "rademacher",
        "normalization": "global_kl_fisher", "temperature": 1.0,
        "arithmetic": arithmetic_identity(torch.bfloat16),
    }
    probe_sha = joint_identity_sha256(probe)
    weight = _cb_cache_tensor_identity(torch.arange(16, dtype=torch.bfloat16).reshape(4, 4))

    def row(qname, fmt):
        activation = {"schema": "prismaquant.joint_aura.activation.v1", "quantizes_input": False,
                      "activation_max_abs": None, "input_global_scale": None, "clip_enabled": False}
        operator = {"schema": "prismaquant.joint_aura.operator.v2", "qname": qname, "format": fmt,
                    "source_weight": weight, "rendered_weight": weight, "activation": activation,
                    "arithmetic": probe["arithmetic"], "probe_identity_sha256": probe_sha}
        return make_joint_aura_entry(
            operator_identity=operator, probe_identity=probe,
            signed_components=[{"weight": v, "activation": 0., "mixed": 0., "total": v}
                               for v in (0.1, -0.2, 0.1 * 3)])

    return row


def test_canonical_record_digest_is_stable_and_rejects_nonfinite(cost_row):
    """ID-04: canonical digest is deterministic; non-finite floats refuse."""
    row = cost_row("model.layers.0.mlp.gate_proj", FORMATS[0])
    first = canonical_json_sha256(row, where="acceptance row")
    assert canonical_json_sha256(row, where="acceptance row") == first
    assert len(first) == 64
    broken = json.loads(json.dumps(row))
    broken["x2_per_probe"] = [float("nan")]
    with pytest.raises(Exception):
        canonical_json_sha256(broken, where="nonfinite row")


def test_gzip_member_parses_and_tamper_refuses(produced, campaign):
    """ACC-01: valid gzip wire parses; flipped bytes refuse."""
    for record in produced["records"]:
        raw = (campaign["tmp"] / "campaign" / "layer-quanta"
               / record["read_set"]["manifest_path"]).read_bytes()
        body = json.loads(gzip.decompress(raw).decode())
        assert body["entry_count"] == len(body["entries"])
        tampered = bytearray(raw)
        tampered[len(tampered) // 2] ^= 0xFF
        assert hashlib.sha256(bytes(tampered)).hexdigest() != \
            record["read_set"]["manifest_sha256"]
        with pytest.raises(Exception):
            json.loads(gzip.decompress(bytes(tampered)).decode())


def test_produced_records_carry_boundary_derivation_inputs(produced):
    """Check the sealed inputs that build_quantum_boundary_readset reads."""
    for record in produced["records"]:
        assert isinstance(record["layer"], int)
        adjoint = record["adjoint"]
        # Single-layer chains seal an empty list.
        assert isinstance(adjoint["chain_layers"], list)
        assert isinstance(adjoint["checkpoint_boundary"], int)
        # PQ #993: each record binds its own stage-A slice, never a receipt.
        assert isinstance(adjoint["slice_sha256"], str)
        assert "receipt_sha256" not in adjoint
        assert isinstance(record["windows"], list), record["quantum_id"]
        campaign = record["campaign"]
        for key in ("plan_sha256", "prepared_sha256",
                    "read_manifest_sha256", "campaign_scope"):
            assert campaign.get(key), (record["quantum_id"], key)


def test_staged_reads_are_bit_identical_with_stage_bytes_counted(
        staged, campaign, monkeypatch):
    """Actual immutable staged tensors equal independently known fixture values."""
    from prismaquant import layer_streaming

    resolver = bind(monkeypatch, staged)
    sources = {Path(e['path']) for e in campaign['parent']['entries']}
    pool_paths = {str(source) for source in sources}

    def guard(original):
        def opened(path, *args, **kwargs):
            if isinstance(path, (str, bytes, os.PathLike)):
                value = os.fsdecode(path)
                if not os.path.isabs(value) and kwargs.get("dir_fd") is not None:
                    value = os.path.join(os.readlink(f"/proc/self/fd/{kwargs['dir_fd']}"), value)
                if os.path.abspath(value) in pool_paths:
                    raise AssertionError(f"undeclared pool metadata open: {value}")
            return original(path, *args, **kwargs)
        return opened

    for module in (builtins, io, os):
        monkeypatch.setattr(module, "open", guard(module.open))
    expected = _tensors()
    for source in sorted(sources):
        if source.suffix != '.safetensors':
            continue
        with layer_streaming._source_safe_open(str(source), framework='pt') as reader:
            assert set(reader.keys()) == set(expected)
            for name, want in expected.items():
                got = reader.get_tensor(name)
                assert got.dtype == want.dtype and got.shape == want.shape
                assert torch.equal(got.view(torch.uint8), want.view(torch.uint8)), name
    report = resolver.report()
    assert report['fallbacks'] == [] and report['bytes_from_pool'] == 0
    assert report['bytes_from_stage'] > 0 and resolver._windows == 0


def test_join_accepts_and_gapped_refuses_downstream(produced, campaign, cost_row, tmp_path):
    """INV-10: coverage accepted + allocation accepts; gapped refused."""
    from prismaquant.joint_quanta_join import (  # noqa: E402
        GappedPayloadRefused,
        load_joint_cost_for_allocation,
        main as join_main,
    )
    root = tmp_path / "join-in"
    base = campaign["tmp"]
    records = root / "layer-quanta" / "records"
    shutil.copytree(base / "campaign" / "layer-quanta" / "records", records)
    scope = campaign["parent"]["annotations"]["campaign_scope"]
    formats = campaign["prepared"]["formats_by_qname"]
    roster = sorted(formats)
    (root / "scope.json").write_text(json.dumps(scope))
    (root / "roster.txt").write_text("\n".join(roster) + "\n")
    (root / "formats.json").write_text(json.dumps(formats))
    receipt = json.dumps(campaign["receipt"]).encode()
    receipt_path = root / "adjoint-capture.json"
    receipt_path.write_bytes(receipt)
    argv = [
        "--input-root", str(root),
        "--plan", str(base / "plan.json"), "--plan-sha256", campaign["plan_sha"],
        "--prepared", str(base / "prepared.json"), "--prepared-sha256", campaign["prepared_sha"],
        "--manifest", str(base / "parent.json"), "--manifest-sha256", campaign["parent_sha"],
        "--scope", str(root / "scope.json"), "--roster", str(root / "roster.txt"),
        "--formats-by-qname", str(root / "formats.json"),
        "--adjoint-receipt", str(receipt_path),
        "--adjoint-receipt-sha256", hashlib.sha256(receipt).hexdigest(),
    ]
    binding = {"plan_sha256": campaign["plan_sha"], "prepared_sha256": campaign["prepared_sha"],
               "read_manifest_sha256": campaign["parent_sha"], "campaign_scope": scope,
               "unit_roster_sha256": hashlib.sha256("\n".join(roster).encode()).hexdigest()}
    spaces = []
    try:
        for record in produced["records"]:
            layer = record["layer"]
            quantum_id = record["quantum_id"]
            costs = {qname: {fmt: cost_row(qname, fmt) for fmt in FORMATS}
                     for qname in roster if f".layers.{layer}." in qname}
            space = Path(record["output_space"]["root"])
            space.mkdir(parents=True)
            spaces.append(space)
            adjoint = record["adjoint"]
            quantum = {
                "quantum_id": quantum_id, "identity_sha256": record["identity_sha256"],
                "adjoint_slice_sha256": adjoint["slice_sha256"],
                "checkpoint_boundary": adjoint["checkpoint_boundary"],
                "chain_layers": list(adjoint["chain_layers"]),
                "windows": len(record["windows"]), "chunks": [chunk["name"] for chunk in record["chunks"]],
            }
            payload = {"costs": costs, "provenance": {"campaign_binding": binding,
                       "distributed_quantum": quantum, "adjoint_slice_sha256": adjoint["slice_sha256"]}}
            (space / "cost.pkl").write_bytes(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
            (space / "status.json").write_text(json.dumps({
                "schema": "prismaquant.joint_layer_quantum.status.v1",
                "quantum_id": quantum_id,
                "identity_sha256": record["identity_sha256"],
                "status": "complete", "units": [len(costs), len(costs)],
                "unix": 1750000000}))
            (space / "results.json").write_text(
                json.dumps({"quantum_id": quantum_id}))

        out = tmp_path / "join-out"
        assert join_main([*argv, "--output-dir", str(out)]) == 0
        allocated = load_joint_cost_for_allocation(out / "joint-cost.pkl")
        assert sorted(allocated["costs"]) == roster
        (records / "layer-001.json").unlink()
        out2 = tmp_path / "join-out-2"
        assert join_main([*argv, "--output-dir", str(out2)]) == 0
        results = json.loads((out2 / "results.json").read_text())
        assert results["status"] == "gapped"
        with pytest.raises(GappedPayloadRefused):
            load_joint_cost_for_allocation(out2 / "joint-cost.pkl")
    finally:
        for space in spaces:
            shutil.rmtree(space)
