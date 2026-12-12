"""Actual streamed rows cross a pickle/checkpoint/candidate boundary on CPU."""

from __future__ import annotations
from prismaquant import aura_provenance
import copy
import pickle

import pytest

from experiments.pq237_joint_aura_streamed import compare_assignments, load_candidate_payload
from prismaquant.joint_aura_rows import joint_identity_sha256, make_joint_aura_entry
from test_joint_aura_streamed import _fixture, _run
import hashlib
import json
from pathlib import Path
import torch
from experiments.pq237_joint_aura_streamed import retain_production_wire


def _write(path, payload):
    path.write_bytes(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))


def test_streamed_checkpoint_pickle_candidates_and_identity_refusal(tmp_path, monkeypatch):
    import prismaquant.aura_cost as aura

    monkeypatch.setenv("PRISMAQUANT_COST_UCB_Z", "0")
    monkeypatch.setattr(aura_provenance, "checkpoint_git_commit", lambda: "1" * 40)
    _, _, runner, cache = _fixture()
    first = _run(runner, cache, checkpoint_dir=tmp_path / "checkpoints")
    _, context, runner, cache = _fixture()
    restored = _run(runner, cache, checkpoint_dir=tmp_path / "checkpoints", resume=True)
    assert context.install_calls == 0
    assert restored["costs"] == first["costs"]
    plan = {name: tuple(rows) for name, rows in first["costs"].items()}
    bindings = {name: {fmt: row["joint_operator_identity_sha256"] for fmt, row in rows.items()}
                for name, rows in first["costs"].items()}
    probe = first["provenance"]["probe_identity_sha256"]
    path = tmp_path / "joint.pkl"
    _write(path, restored)
    payload, candidates, receipt = load_candidate_payload(path, plan, bindings, probe)
    assert receipt["currency"]["joint_aura_rows"] == sum(map(len, plan.values()))
    for name, rows in candidates.items():
        assert {row.fmt for row in rows} == set(plan[name])
        for candidate in rows:
            assert candidate.predicted_dloss == payload["costs"][name][candidate.fmt]["predicted_dloss"]

    changed = copy.deepcopy(restored)
    name = next(iter(plan))
    changed["costs"][name].pop("BF16")
    _write(path, changed)
    with pytest.raises(ValueError, match="coordinate scope"):
        load_candidate_payload(path, plan, bindings, probe)

    changed = copy.deepcopy(restored)
    changed["stats"][name]["n_params"] += 1
    _write(path, changed)
    with pytest.raises(ValueError, match="bound dense source shape"):
        load_candidate_payload(path, plan, bindings, probe)

    _write(path, restored)
    wrong = copy.deepcopy(bindings)
    wrong[name]["BF16"] = "f" * 64
    with pytest.raises(ValueError, match="operator binding"):
        load_candidate_payload(path, plan, wrong, probe)
    with pytest.raises(ValueError, match="probe identity"):
        load_candidate_payload(path, plan, bindings, "e" * 64)

    # A internally consistent producer payload is still wrong if it changes
    # the predeclared common probes. Rehash every affected row and envelope.
    changed = copy.deepcopy(restored)
    wrong_probe = copy.deepcopy(changed["provenance"]["probe_identity"])
    wrong_probe["seed_base"] += 100
    wrong_digest = joint_identity_sha256(wrong_probe)
    for rows in changed["costs"].values():
        for fmt, row in list(rows.items()):
            operator = copy.deepcopy(row["joint_operator_identity"])
            operator["probe_identity_sha256"] = wrong_digest
            rows[fmt] = make_joint_aura_entry(operator_identity=operator, probe_identity=wrong_probe,
                                            signed_components=row["signed_components_per_probe"])
    provenance = changed["provenance"]
    provenance["probe_identity"] = wrong_probe
    provenance["probe_identity_sha256"] = wrong_digest
    provenance["joint_aura_identity"]["probe_identity"] = wrong_probe
    provenance["joint_aura_identity_sha256"] = joint_identity_sha256(provenance["joint_aura_identity"])
    _write(path, changed)
    with pytest.raises(ValueError, match="probe identity"):
        load_candidate_payload(path, plan, bindings, probe)

    changed = copy.deepcopy(restored)
    changed["provenance"]["joint_aura_identity"] = copy.deepcopy(
        changed["provenance"]["joint_aura_identity"])
    changed["provenance"]["joint_aura_identity"]["probe_identity"]["temperature"] = 2.0
    _write(path, changed)
    with pytest.raises(ValueError, match="provenance"):
        load_candidate_payload(path, plan, bindings, probe)


def test_four_assignment_diagnostics_keep_background_and_currency_labels(tmp_path, monkeypatch):
    monkeypatch.setenv("PRISMAQUANT_COST_UCB_Z", "0")
    _, _, runner, cache = _fixture()
    payload = _run(runner, cache)
    plan = {name: tuple(rows) for name, rows in payload["costs"].items()}
    bindings = {name: {fmt: row["joint_operator_identity_sha256"] for fmt, row in rows.items()}
                for name, rows in payload["costs"].items()}
    path = tmp_path / "joint.pkl"
    _write(path, payload)
    payload, candidates, _ = load_candidate_payload(path, plan, bindings,
                                                    payload["provenance"]["probe_identity_sha256"])
    background, swapped = list(plan)
    assignments = {
        f"L0{left}_L21{right}": {background: fmt_left, swapped: fmt_right}
        for left, fmt_left in (("A8", "FP8_E4M3"), ("A16", "BF16"))
        for right, fmt_right in (("A4", "NVFP4A16"), ("A16", "BF16"))
    }
    scores, pairs = compare_assignments(payload, candidates, assignments)
    for score in scores.values():
        assert score["allocator_mean_cost"] == pytest.approx(score["joint_additive"]["mean"])
        assert score["joint_quadratic_diagnostic"]["objective"] == "joint_quadratic"
        assert "not a joint allocator row" in score["weight_component_additive_diagnostic"]["role"]
    assert pairs["A8"]["joint_additive"]["difference_per_probe"] == pytest.approx(
        pairs["A16"]["joint_additive"]["difference_per_probe"])
    assert pairs["A8"]["joint_quadratic_diagnostic"]["difference_per_probe"] != pytest.approx(
        pairs["A16"]["joint_quadratic_diagnostic"]["difference_per_probe"], abs=1e-12)
    assert set(pairs["A8"]["joint_quadratic_diagnostic"]["assignment_a"]
               ["operator_identity_sha256_by_unit"]) == set(plan)


@pytest.mark.parametrize("changed_selector", [None, "root_attention", "layer_experts"])
def test_predeclared_harness_bindings_match_current_producer_and_refuse_dispatch_drift(
        tmp_path, monkeypatch, changed_selector):
    """Expected bindings come from inputs, never from returned producer rows."""
    from types import SimpleNamespace
    import torch

    from experiments.pq237_joint_aura_streamed import expected_currency_bindings
    from prismaquant.production_weight_cache import _cb_cache_tensor_identity
    from test_streamed_cost_checkpoints import _model_identity

    monkeypatch.setenv("PRISMAQUANT_COST_UCB_Z", "0")
    model, _, runner, cache = _fixture()
    model.config = SimpleNamespace(_attn_implementation="eager")
    model.model.layers[1].config = SimpleNamespace(_experts_implementation="eager")
    plan = {name: ("FP8_E4M3", "NVFP4A16", "BF16")
            for name, module in model.named_modules() if name.endswith(".proj")}
    renders = {}
    for name, formats in plan.items():
        source = model.get_submodule(name).weight.detach()
        renders[name] = {fmt: {
            "source_weight": _cb_cache_tensor_identity(source),
            "rendered_weight": _cb_cache_tensor_identity(
                source if fmt == "BF16" else cache.get(name, fmt)),
        } for fmt in formats}
    protocol = {"plan": plan, "n_probes": 3, "seed_base": 7000}
    probe, digest, operators = expected_currency_bindings(
        runner, torch.tensor([[1, 2, 3, 4]]), protocol,
        _model_identity("joint-source"), cache, renders)

    # A changed real module-local selector is independently observed by the
    # producer. Even a self-consistent returned envelope must then refuse.
    if changed_selector == "root_attention":
        model.config._attn_implementation = "sdpa"
    elif changed_selector == "layer_experts":
        model.model.layers[1].config._experts_implementation = "grouped_mm"
    payload = _run(runner, cache, token_scope="causal")
    path = tmp_path / "joint.pkl"
    _write(path, payload)
    if changed_selector:
        with pytest.raises(ValueError, match="persisted joint probe identity differs"):
            load_candidate_payload(path, plan, operators, digest)
    else:
        restored, candidates, _ = load_candidate_payload(path, plan, operators, digest)
        assert restored["provenance"]["probe_identity"] == probe
        assert probe["schema"] == "prismaquant.joint_aura.probes.v2"
        assert probe["source_execution"]["modules"][""]["attention"] == "eager"
        assert probe["source_execution"]["modules"]["model.layers.1"]["experts"] == "eager"
        assert set(candidates) == set(plan)
        for name, rows in restored["costs"].items():
            for fmt, row in rows.items():
                assert row["joint_operator_identity"]["schema"] == "prismaquant.joint_aura.operator.v2"
                assert row["joint_operator_identity_sha256"] == operators[name][fmt]


# --- Moved from tests/test_pq237_streamed_wire.py (#6031). ---
# Retain and refuse real tiny CPU wire artifacts; no model or serving claim.
#
# The 32x32 E4M3 fixture follows Tessera's test_cached_producer.py. Its encoder,
# receipt validator, and bytes-only decoder are real; only disk corruption is
# injected. The fixture deliberately encodes without a calibration Hessian.

QNAME = "model.layers.0.mlp.down_proj"
FORMAT = "TESSERA_E4M3_K1_R1024"


@pytest.fixture(scope="module")
def encoded_wire():
    from tessera.alphabet import E4M3_GRID
    from tessera.export import encode_linear
    from tessera.unit_artifact import read_unit_artifact

    weight = torch.randn(32, 32, generator=torch.Generator().manual_seed(183)).bfloat16()
    unit = encode_linear(weight, grid=E4M3_GRID, q256=1024,
                         name=QNAME + ".weight", verify=False)
    rendered = read_unit_artifact(unit.blob, device="cpu").to(weight.dtype)
    return weight, rendered, unit.blob


@pytest.fixture
def wire_dir(tmp_path):
    directory = tmp_path / "wire"
    directory.mkdir()
    return directory


def test_retained_wire_keeps_original_bytes_and_reusable_producer_record(encoded_wire, wire_dir):
    from tessera import cached_unit
    from tessera.alphabet import E4M3_GRID
    from tessera.unit_artifact import read_unit_artifact

    weight, rendered, blob = encoded_wire
    receipt = retain_production_wire(
        weight, rendered, blob, qname=QNAME, fmt=FORMAT,
        activation_source=None, wire_dir=wire_dir)
    # JSON is the downstream receipt boundary; the original input objects are
    # independently available to verify the record read from that boundary.
    receipt = json.loads(json.dumps(receipt))
    path = wire_dir.parent / receipt["wire_path"]
    assert path.parent == wire_dir
    assert path.read_bytes() == blob
    assert receipt["blob_bytes"] == len(blob)
    assert receipt["blob_sha256"] == hashlib.sha256(blob).hexdigest()
    assert receipt["wire_record"]["file"] == path.name
    assert set(wire_dir.iterdir()) == {path}

    expected = cached_unit.encoding_input_identity(
        weight, QNAME, E4M3_GRID, 1024, activation=None)
    accepted = cached_unit.verify_cached_unit(path.read_bytes(), receipt["wire_record"], expected)
    assert accepted.blob == blob
    assert receipt["wire_record"]["identity"]["calibration"] is None
    decoded = read_unit_artifact(accepted.blob, device="cpu").to(rendered.dtype)
    assert torch.equal(decoded, rendered)
    assert receipt["wire_decoded_weight"]["shape"] == list(rendered.shape)
    assert receipt["wire_decoded_weight"]["dtype"] == str(rendered.dtype)
    assert receipt["wire_decoded_weight"]["content_sha256"] == hashlib.sha256(
        decoded.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def test_retention_refuses_corruption_of_persisted_bytes(encoded_wire, wire_dir, monkeypatch):
    weight, rendered, blob = encoded_wire
    write_bytes = Path.write_bytes
    corrupted = []

    def corrupt_write(path, data):
        if path.parent == wire_dir:
            changed = bytearray(data)
            changed[-1] ^= 1
            data = bytes(changed)
            corrupted.append(data)
        return write_bytes(path, data)

    monkeypatch.setattr(Path, "write_bytes", corrupt_write)
    with pytest.raises(ValueError, match="blob size/sha256 mismatch"):
        retain_production_wire(weight, rendered, blob, qname=QNAME, fmt=FORMAT,
                               activation_source=None, wire_dir=wire_dir)
    assert corrupted == [blob[:-1] + bytes([blob[-1] ^ 1])]
    persisted = list(wire_dir.glob("*.tessera"))
    assert len(persisted) == 1
    assert persisted[0].read_bytes() == corrupted[0]


@pytest.mark.parametrize("mismatch", ["values", "shape"])
def test_retention_refuses_wire_decode_that_differs_from_cached_render(
        encoded_wire, wire_dir, mismatch):
    weight, rendered, blob = encoded_wire
    if mismatch == "values":
        wrong = rendered.clone()
        wrong[0, 0] += 1
    else:
        wrong = rendered.reshape(16, 64)
    with pytest.raises(ValueError, match="does not decode to the production cache tensor"):
        retain_production_wire(weight, wrong, blob, qname=QNAME, fmt=FORMAT,
                               activation_source=None, wire_dir=wire_dir)
