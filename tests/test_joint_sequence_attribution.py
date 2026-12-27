"""Per-sequence/per-block signed attribution sidecar for joint AURA (#1962).

The authoritative whole-draw fields stay bitwise authoritative: the sidecar is
a separate descriptive arithmetic scope whose reconstruction residual is
reported, gated and never forced onto the price. These tests cover the
publisher/validator contract, the dense lease collector, the streamed
production collector and the checkpoint resume boundary. No model-quality,
estimator or serving claim is made; probe-sampling scope is unchanged.
"""
from __future__ import annotations
import copy
import math
import struct

import pytest
import torch

from prismaquant import joint_aura_rows
from prismaquant import aura_provenance
import prismaquant.aura_cost as aura
from prismaquant import joint_aura as joint

from joint_aura_diagnostics_fixtures import _row
from test_joint_aura_projection import _linear, _spec
from joint_aura_streamed_fixtures import _fixture as _streamed_fixture
from streamed_cost_checkpoints_fixtures import _model_identity


UNIT_A = "model.layers.0.mlp.down_proj"
LEAVEOUT_SCOPE = "descriptive_conditional_fixed_probes"


def _blocks(*specs):
    return [{"block_index": index, "first_sequence": first, "sequences": count}
            for index, (first, count) in enumerate(specs)]


def _comps(weight, activation, mixed):
    total = weight + activation + mixed
    return {"weight": weight, "activation": activation, "mixed": mixed,
            "total": total}


def _sidecar(blocks, components_per_probe, totals, *, gate_relative=1e-3,
             arithmetic_scope="test_per_invocation_contractions",
             sequence_length=4, selected_tokens_per_row=4, n_sequences=None,
             calibration_sha256="c" * 64, with_leaveout=None):
    return joint_aura_rows.sequence_attribution_sidecar(
        blocks=blocks, components_per_probe=components_per_probe,
        authoritative_totals=totals, gate_relative=gate_relative,
        arithmetic_scope=arithmetic_scope, sequence_length=sequence_length,
        selected_tokens_per_row=selected_tokens_per_row,
        n_sequences=n_sequences, calibration_sha256=calibration_sha256,
        with_leaveout=with_leaveout)


def _row_with_sidecar(sidecar, *, signed=(3.0, -1.0), authority_components=None):
    row = _row(UNIT_A, list(signed))
    if authority_components is None:
        authority_components = []
        for total, blocks in zip(signed, sidecar["components_per_probe"]):
            parts = {key: math.fsum(block[key] for block in blocks)
                     for key in ("weight", "activation", "mixed")}
            parts["weight"] += total - math.fsum(parts.values())
            authority_components.append({**parts, "total": total})
    row = joint_aura_rows.make_joint_aura_entry(
        operator_identity=row["joint_operator_identity"],
        probe_identity=row["probe_identity"],
        signed_components=copy.deepcopy(authority_components),
        sequence_attribution=sidecar,
    )
    return row


# ---- uncertainty_scope causal checks ---------------------------------------

def test_row_without_uncertainty_scope_stays_legacy_conditional():
    row = _row(UNIT_A, [2.0, -3.0])
    del row["uncertainty_scope"]
    assert joint_aura_rows.validate_joint_aura_entry(row)


@pytest.mark.parametrize("scope", [
    "calibration_draw_level", "sequence_sampling_generalization",
    "population", "draw_level_stderr", "probe_sampling_conditional_on_fixed_calibration ",
])
def test_foreign_uncertainty_scope_is_refused(scope):
    row = _row(UNIT_A, [2.0, -3.0])
    row["uncertainty_scope"] = scope
    with pytest.raises(ValueError, match="uncertainty_scope"):
        joint_aura_rows.validate_joint_aura_entry(row)


# ---- publisher oracle ------------------------------------------------------

def test_sidecar_exact_reconstruction_concentrates_and_reconciles():
    # Two probes, two single-sequence blocks. Reconstruction sums exactly to
    # the authoritative totals, so the residual is exactly zero and the
    # attribution identity closes on the published price.
    blocks = _blocks((0, 1), (1, 1))
    components = [
        [_comps(2.0, 0.5, 0.0), _comps(-1.0, 0.25, 0.0)],
        [_comps(1.0, -0.5, 0.0), _comps(0.5, 0.25, 0.0)],
    ]
    totals = [components[0][0]["total"] + components[0][1]["total"],
              components[1][0]["total"] + components[1][1]["total"]]
    sidecar = _sidecar(blocks, components, totals)
    row = _row_with_sidecar(sidecar, signed=tuple(totals))
    assert joint_aura_rows.validate_joint_aura_entry(row)
    published = row["sequence_attribution"]
    assert published["scope"] == "per_sequence"
    assert published["reconciliation"]["residual_per_probe"] == [0.0, 0.0]
    price = row["predicted_dloss"]
    total_attribution = math.fsum(published["attribution_per_block"])
    assert total_attribution == pytest.approx(price, rel=1e-12)
    # Same authoritative totals, opposite concentration: the attribution must
    # move the price onto the carrying block without moving the price itself.
    components_b = [
        [_comps(-1.0, 0.25, 0.0), _comps(2.0, 0.5, 0.0)],
        [_comps(0.5, 0.25, 0.0), _comps(1.0, -0.5, 0.0)],
    ]
    sidecar_b = _sidecar(blocks, components_b, totals)
    row_b = _row_with_sidecar(sidecar_b, signed=tuple(totals))
    assert row_b["predicted_dloss"] == price
    assert (row_b["sequence_attribution"]["attribution_per_block"]
            != published["attribution_per_block"])


def test_sidecar_residual_stays_separate_from_the_price():
    blocks = _blocks((0, 1), (1, 1))
    components = [
        [_comps(1.0, 0.0, 0.0), _comps(1.0, 0.0, 0.0)],
        [_comps(1.0, 0.0, 0.0), _comps(1.0, 0.0, 0.0)],
    ]
    totals = [3.0, 3.0]  # authority differs from the reconstructed 2.0
    sidecar = _sidecar(blocks, components, totals, gate_relative=0.5)
    row = _row_with_sidecar(sidecar, signed=tuple(totals))
    assert joint_aura_rows.validate_joint_aura_entry(row)
    published = row["sequence_attribution"]
    # residual = reconstruction minus authoritative total
    assert published["reconciliation"]["residual_per_probe"] == [-1.0, -1.0]
    assert published["reconciliation"]["norm_per_probe"] == [2.0, 2.0]
    # Attribution is computed against the authoritative totals, and the row
    # never claims the attribution sum equals the price when residual != 0.
    expected_c0 = 0.5 * ((1.0 * 3.0) + (1.0 * 3.0)) / 2
    assert published["attribution_per_block"][0] == pytest.approx(expected_c0)
    assert "equals_predicted_dloss" not in published
    assert "attribution_price" not in published


def test_sidecar_leaveout_prices_and_jackknife_standard_error():
    blocks = _blocks((0, 1), (1, 1), (2, 1))
    components = [
        [_comps(1.0, 0.0, 0.0), _comps(2.0, 0.0, 0.0), _comps(3.0, 0.0, 0.0)],
        [_comps(1.0, 0.0, 0.0), _comps(2.0, 0.0, 0.0), _comps(3.0, 0.0, 0.0)],
    ]
    totals = [6.0, 6.0]
    sidecar = _sidecar(blocks, components, totals)
    row = _row_with_sidecar(sidecar, signed=tuple(totals))
    published = row["sequence_attribution"]["leaveout"]
    assert published["uncertainty_scope"] == LEAVEOUT_SCOPE
    raw = [0.5 * (5.0 ** 2), 0.5 * (4.0 ** 2), 0.5 * (3.0 ** 2)]
    expected_prices = [1.5 * value for value in raw]  # N/(N-1) at k=1
    assert published["price_per_block"] == pytest.approx(expected_prices)
    assert published["delete_one_scale"] == pytest.approx(1.5)
    mean = sum(expected_prices) / 3
    expected_se = math.sqrt((2 / 3) * sum(
        (value - mean) ** 2 for value in expected_prices))
    assert published["jackknife_standard_error"] == pytest.approx(expected_se)
    assert published["assumption"].startswith("exchangeable")


def test_sidecar_equal_whole_block_leaveout_is_descriptive():
    blocks = _blocks((0, 2), (2, 2))
    components = [
        [_comps(1.0, 0.0, 0.0), _comps(3.0, 0.0, 0.0)],
        [_comps(1.0, 0.0, 0.0), _comps(3.0, 0.0, 0.0)],
    ]
    totals = [4.0, 4.0]
    sidecar = _sidecar(blocks, components, totals, n_sequences=4)
    row = _row_with_sidecar(sidecar, signed=tuple(totals))
    assert row["sequence_attribution"]["scope"] == "capture_batch_block"
    leaveout = row["sequence_attribution"]["leaveout"]
    assert leaveout["sequences_per_block"] == 2
    assert leaveout["delete_one_scale"] == pytest.approx(2.0)  # 4/(4-2)
    assert leaveout["price_per_block"] == pytest.approx([9.0, 1.0])
    assert leaveout["uncertainty_scope"] == LEAVEOUT_SCOPE


def test_sidecar_identical_blocks_allow_recomputed_zero_standard_error():
    blocks = _blocks((0, 1), (1, 1))
    components = [
        [_comps(1.0, 0.0, 0.0), _comps(1.0, 0.0, 0.0)],
        [_comps(1.0, 0.0, 0.0), _comps(1.0, 0.0, 0.0)],
    ]
    totals = [2.0, 2.0]
    sidecar = _sidecar(blocks, components, totals)
    row = _row_with_sidecar(sidecar, signed=tuple(totals))
    leaveout = row["sequence_attribution"]["leaveout"]
    assert leaveout["jackknife_standard_error"] == 0.0


def test_sidecar_single_coarse_block_publishes_no_leaveout():
    blocks = _blocks((0, 2))
    components = [[_comps(2.0, 0.0, 0.0)], [_comps(2.0, 0.0, 0.0)]]
    sidecar = _sidecar(blocks, components, [2.0, 2.0], n_sequences=2)
    row = _row_with_sidecar(sidecar, signed=(2.0, 2.0))
    assert row["sequence_attribution"]["scope"] == "capture_batch_block"
    assert "leaveout" not in row["sequence_attribution"]


def test_sidecar_cohort_summary_binds_whole_blocks_and_selected_tokens():
    blocks = _blocks((0, 1), (1, 1), (2, 1), (3, 1))
    components = [
        [_comps(float(i + 1), 0.0, 0.0) for i in range(4)],
        [_comps(float(i + 1), 0.0, 0.0) for i in range(4)],
    ]
    totals = [10.0, 10.0]
    sidecar = _sidecar(blocks, components, totals, sequence_length=4,
                       selected_tokens_per_row=4)
    cohort = joint_aura_rows.sequence_cohort_summary(
        sidecar, first_block_index=0, block_count=1)
    assert cohort["restricted_price"] == pytest.approx(0.5 * 1.0 ** 2)
    assert cohort["renormalized_scale"] == pytest.approx(4.0)
    assert cohort["renormalized_full_draw_estimate"] == pytest.approx(2.0)
    assert cohort["selected_tokens_per_row"] == 4
    with pytest.raises(ValueError):
        joint_aura_rows.sequence_cohort_summary(sidecar, first_block_index=3,
                                      block_count=2)


# ---- validator refusals ----------------------------------------------------

def _valid_components():
    return [
        [_comps(2.0, 0.5, 0.0), _comps(-1.0, 0.25, 0.0)],
        [_comps(1.0, -0.5, 0.0), _comps(0.5, 0.25, 0.0)],
    ]


@pytest.mark.parametrize("mutation", [
    pytest.param(lambda s: s.update(schema="prismaquant.joint_aura.sequence_attribution.v2"),
                 id="schema"),
    pytest.param(lambda s: s["block_geometry"]["blocks"].pop(), id="missing-block"),
    pytest.param(lambda s: s["block_geometry"]["blocks"].__setitem__(
        1, {"block_index": 1, "first_sequence": 0, "sequences": 1}), id="overlapping"),
    pytest.param(lambda s: s["block_geometry"]["blocks"].__setitem__(
        0, {"block_index": 0, "first_sequence": 5, "sequences": 1}), id="unordered"),
    pytest.param(lambda s: s["block_geometry"]["blocks"][0].update(sequences=0),
                 id="empty-block"),
    pytest.param(lambda s: s["components_per_probe"][0].pop(), id="probe-mismatch"),
    pytest.param(lambda s: s["components_per_probe"][0][0].update(total=99.0),
                 id="component-sum"),
    pytest.param(lambda s: s.update(scope="per_sequence") or s["block_geometry"]["blocks"][0].update(sequences=2),
                 id="unproven-per-sequence"),
    pytest.param(lambda s: s["reconciliation"].update(residual_per_probe=[9.0, 0.0]),
                 id="wrong-residual"),
    pytest.param(lambda s: s["reconciliation"].update(norm_per_probe=[0.0, 0.0]),
                 id="wrong-norm"),
    pytest.param(lambda s: s["attribution_per_block"].__setitem__(0, [7.0, 7.0]),
                 id="wrong-attribution"),
    pytest.param(lambda s: s["block_geometry"].update(calibration_sha256="f" * 64),
                 id="cohort-sha"),
    pytest.param(lambda s: s.update(
        leaveout={"price_per_block": [0.0], "jackknife_standard_error": 0.0,
                  "uncertainty_scope": LEAVEOUT_SCOPE}), id="forged-leaveout"),
    pytest.param(lambda s: s["reconciliation"].update(gate_method="hidden"),
                 id="hidden-method"),
])
def test_malformed_sidecar_is_refused(mutation):
    sidecar = _sidecar(_blocks((0, 1), (1, 1)), _valid_components(),
                       [1.75, 1.25])
    mutation(sidecar)
    with pytest.raises(ValueError):
        joint_aura_rows.make_joint_aura_entry(
            operator_identity=_row(UNIT_A, [1.75, 1.25])["joint_operator_identity"],
            probe_identity=_row(UNIT_A, [1.75, 1.25])["probe_identity"],
            signed_components=[{"weight": 1.75, "activation": 0.0, "mixed": 0.0,
                                "total": 1.75},
                               {"weight": 1.25, "activation": 0.0, "mixed": 0.0,
                                "total": 1.25}],
            sequence_attribution=sidecar,
        )


def test_gate_beyond_reported_relative_bound_is_refused():
    blocks = _blocks((0, 1), (1, 1))
    components = [[_comps(1.0, 0.0, 0.0), _comps(1.0, 0.0, 0.0)],
                  [_comps(1.0, 0.0, 0.0), _comps(1.0, 0.0, 0.0)]]
    # Residual 1.0 against norm 2.0 exceeds the default 1e-3 relative gate.
    with pytest.raises(ValueError, match="gate"):
        _sidecar(blocks, components, [3.0, 1.0])


# ---- dense lease collector -------------------------------------------------

def test_dense_lease_block_sidecar_matches_per_invocation_oracle(monkeypatch):
    # This oracle explicitly clamps, so pin the matching emulation policy
    # rather than inheriting a campaign or worker process setting.
    monkeypatch.setenv("PRISMAQUANT_PROD_ACT_SCALES", "1")
    torch.manual_seed(23)
    weight = torch.randn(4, 8)
    delta = torch.randn_like(weight) * 0.1
    spec = _spec("f8", lambda x: torch.round(x * 2) / 2)
    module = _linear(weight)
    maximum = {"u": 1.0}
    invocations = []
    for _ in range(2):
        x = torch.randn(1, 3, 8)
        gradient = torch.randn(1, 3, 4)
        invocations.append((x, gradient))

    def oracle(x, gradient):
        x2 = x.reshape(-1, 8).float()
        g2 = gradient.reshape(-1, 4).float()
        # The shared emulation hook clips to the calibrated max_abs
        # before the spec's own dynamic quantizer.
        quantized = spec.activation_quantize_dequantize(x.clamp(-1.0, 1.0))
        dx = quantized.reshape_as(x2).float() - x2
        gw = g2.T @ x2
        ga = g2.T @ dx
        return {"weight": float((gw * delta).sum()),
                "activation": float((ga * weight.float()).sum()),
                "mixed": float((ga * delta).sum())}

    def run(attribution):
        with joint.SignedJointProjectionLease(
                {"u": module}, {"u": {"f8": spec}}, {("u", "f8"): delta},
                activation_max_abs=maximum, attribution=attribution) as lease:
            lease.begin_probe()
            per_block = []
            for index, (x, gradient) in enumerate(invocations):
                if attribution:
                    lease.note_block(index, first_sequence=index, sequences=1)
                module(x).backward(gradient)
                module.zero_grad(set_to_none=True)
                per_block.append(oracle(x, gradient))
            result = lease.finish_probe()
            sidecar = lease.finish_attribution() if attribution else None
        return result, sidecar, per_block

    off, _, oracle_blocks = run(False)
    on, sidecar, _ = run(True)
    # Authoritative totals are bitwise unchanged by the instrument flag.
    assert on == off
    assert sidecar["blocks"] == _blocks((0, 1), (1, 1))
    for index, expected in enumerate(oracle_blocks):
        published = sidecar["components"][("u", "f8")][index]
        for field, value in expected.items():
            assert published[field] == pytest.approx(value, rel=1e-5, abs=1e-7)


# ---- streamed production collector ----------------------------------------

_TWO_SEQ = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
_ATTR = {"candidates": "all"}


def test_streamed_production_rows_carry_sidecar_and_authoritative_bitwise():
    _model, _context, runner, cache = _streamed_fixture()
    off = aura.compute_aura_cost_streamed(
        runner, _TWO_SEQ, ["FP8_DYNAMIC", "NVFP4A16", "BF16"], n_probes=3,
        min_free_gib=0, production_cache=cache, joint_activation=True,
        model_identity=_model_identity("joint-source"))
    _model, _context, runner, cache = _streamed_fixture()
    on = aura.compute_aura_cost_streamed(
        runner, _TWO_SEQ, ["FP8_DYNAMIC", "NVFP4A16", "BF16"], n_probes=3,
        min_free_gib=0, production_cache=cache, joint_activation=True,
        model_identity=_model_identity("joint-source"),
        sequence_attribution=dict(_ATTR))
    for name, rows in on["costs"].items():
        for fmt, row in rows.items():
            assert joint_aura_rows.validate_joint_aura_entry(row)
            if fmt in aura._ZERO_COST_FORMATS:
                # A passthrough row's price is exact by rule; it publishes no
                # sidecar and claims none.
                assert "sequence_attribution" not in row
            else:
                sidecar = row["sequence_attribution"]
                assert sidecar["scope"] == "capture_batch_block"
                assert sidecar["block_geometry"]["n_sequences"] == 2
                assert len(sidecar["components_per_probe"]) == 3
            off_row = off["costs"][name][fmt]
            for field in ("signed_per_probe", "x2_per_probe",
                          "predicted_dloss", "predicted_dloss_stderr",
                          "signed_components_per_probe"):
                assert row[field] == off_row[field], (name, fmt, field)
            assert "sequence_attribution" not in off_row


def test_streamed_single_sequence_blocks_publish_per_sequence_scope():
    _model, _context, runner, cache = _streamed_fixture()
    payload = aura.compute_aura_cost_streamed(
        runner, _TWO_SEQ, ["FP8_DYNAMIC", "NVFP4A16", "BF16"], n_probes=3,
        probe_microbatch=1, min_free_gib=0, production_cache=cache,
        joint_activation=True, model_identity=_model_identity("joint-source"),
        sequence_attribution=dict(_ATTR))
    for name, rows in payload["costs"].items():
        for fmt, row in rows.items():
            assert joint_aura_rows.validate_joint_aura_entry(row)
            if fmt in aura._ZERO_COST_FORMATS:
                assert "sequence_attribution" not in row
                continue
            sidecar = row["sequence_attribution"]
            assert sidecar["scope"] == "per_sequence"
            assert sidecar["block_geometry"]["n_sequences"] == 2
            assert all(block["sequences"] == 1
                       for block in sidecar["block_geometry"]["blocks"])
            assert sidecar["leaveout"]["jackknife_standard_error"] >= 0.0


def test_streamed_attribution_config_must_be_well_formed():
    _model, _context, runner, cache = _streamed_fixture()
    with pytest.raises((ValueError, TypeError, KeyError)):
        aura.compute_aura_cost_streamed(
            runner, _TWO_SEQ, ["FP8_DYNAMIC", "NVFP4A16", "BF16"], n_probes=3,
            min_free_gib=0, production_cache=cache, joint_activation=True,
            model_identity=_model_identity("joint-source"),
            sequence_attribution={"candidates": ["model.layers.0.missing@FP8_DYNAMIC"]})


# ---- requested-attribution publication/restore completeness (#2793) --------


def _requested_price_fixture(*, selection="all", zero_cost=False):
    # Reuse the measured-unit fixture: restore must reach the attribution
    # boundary, not fail on identity or legacy/joint sample alignment first.
    from prismaquant.joint_price_step import (
        JointResumeContract, ProbeResumePolicy, RequiredAttribution,
    )
    from test_joint_price_step import FORMAT, _completed, _step

    if zero_cost:
        completed, _ = _step()
        for probe in range(completed.measurements.n_probes):
            completed.consume_probe(
                probe, {(UNIT_A, FORMAT): _comps(0.0, 0.0, 0.0)},
                {UNIT_A: {"g_trace": 0.0}})
        state = completed.complete_unit(UNIT_A)
    else:
        completed, state = _completed()
    restored, _ = _step()
    keys = None if selection == "all" else (
        {(UNIT_A, FORMAT)} if selection == "selected" else set())
    requirement = None if selection == "disabled" else RequiredAttribution(
        keys=keys, refusal=lambda name, fmt: ValueError(
            f"sequence_attribution required for {name}@{fmt}"))
    for price in (completed, restored):
        price.resume_contract = JointResumeContract(
            ProbeResumePolicy.EXACT, attribution=requirement)
        if zero_cost:
            price.zero_cost_formats = (FORMAT,)
    return completed, restored, state, FORMAT


def _price_sidecar(row, sizes):
    first = 0
    specs = []
    for size in sizes:
        specs.append((first, size))
        first += size
    # The first block carries the authority; other whole blocks carry zero.
    # The existing builder remains the oracle for prices and descriptive SE.
    components = [[dict(authority)] + [_comps(0.0, 0.0, 0.0)
                                       for _ in sizes[1:]]
                  for authority in row["signed_components_per_probe"]]
    return _sidecar(_blocks(*specs), components, row["signed_per_probe"],
                    n_sequences=first)


def _exercise_price_boundary(boundary, completed, restored, state, fmt, sidecar):
    if boundary == "restore":
        row = state["joint_aura_rows"][fmt]
        if sidecar == "absent":
            row.pop("sequence_attribution", None)
        else:
            row["sequence_attribution"] = copy.deepcopy(sidecar)
        restored.restore_unit(UNIT_A, state)
        return restored.rows[UNIT_A][fmt]
    completed.prepare_rows(
        [UNIT_A], sidecar=lambda name, candidate, components: (
            None if sidecar == "absent" else copy.deepcopy(sidecar)))
    return completed.rows[UNIT_A][fmt]


@pytest.mark.parametrize("boundary", ["publish", "restore"])
@pytest.mark.parametrize("selection", ["all", "selected"])
@pytest.mark.parametrize("sidecar", [None, "absent", {}],
                         ids=["null", "absent", "invalid-mapping"])
def test_requested_attribution_rejects_missing_or_null_sidecar(
        boundary, selection, sidecar):
    completed, restored, state, fmt = _requested_price_fixture(selection=selection)
    with pytest.raises((ValueError, RuntimeError), match="attribution"):
        _exercise_price_boundary(
            boundary, completed, restored, state, fmt, sidecar)


@pytest.mark.parametrize("boundary", ["publish", "restore"])
@pytest.mark.parametrize("selection,zero_cost", [
    ("disabled", False), ("unselected", False), ("all", True),
])
def test_requested_attribution_preserves_legacy_exemptions(
        boundary, selection, zero_cost):
    completed, restored, state, fmt = _requested_price_fixture(
        selection=selection, zero_cost=zero_cost)
    row = _exercise_price_boundary(
        boundary, completed, restored, state, fmt, "absent")
    assert "sequence_attribution" not in row
    assert joint_aura_rows.validate_joint_aura_entry(row)


@pytest.mark.parametrize("boundary", ["publish", "restore"])
@pytest.mark.parametrize("sizes", [(1, 1), (2, 2)],
                         ids=["per-sequence", "equal-coarse-blocks"])
@pytest.mark.parametrize("damage", ["section", "prices", "standard-error"])
def test_requested_attribution_rejects_deleted_eligible_leaveout(
        boundary, sizes, damage):
    completed, restored, state, fmt = _requested_price_fixture()
    sidecar = _price_sidecar(state["joint_aura_rows"][fmt], sizes)
    assert sidecar["leaveout"]["jackknife_standard_error"] > 0.0
    if damage == "section":
        del sidecar["leaveout"]
    elif damage == "prices":
        del sidecar["leaveout"]["price_per_block"]
    else:
        del sidecar["leaveout"]["jackknife_standard_error"]
    with pytest.raises((ValueError, RuntimeError), match="attribution|leaveout"):
        _exercise_price_boundary(
            boundary, completed, restored, state, fmt, sidecar)


@pytest.mark.parametrize("boundary", ["publish", "restore"])
@pytest.mark.parametrize("sizes", [(1, 1), (2, 2), (2,), (1, 2)],
                         ids=["per-sequence", "equal-coarse-blocks",
                              "one-block", "unequal-blocks"])
def test_requested_attribution_accepts_complete_geometry_without_repricing(
        boundary, sizes):
    completed, restored, state, fmt = _requested_price_fixture()
    original = copy.deepcopy(state["joint_aura_rows"][fmt])
    sidecar = _price_sidecar(original, sizes)
    eligible = len(sizes) >= 2 and len(set(sizes)) == 1
    assert ("leaveout" in sidecar) == eligible
    row = _exercise_price_boundary(
        boundary, completed, restored, state, fmt, sidecar)
    assert joint_aura_rows.validate_joint_aura_entry(row)
    assert row["sequence_attribution"] == sidecar
    if eligible:
        leaveout = row["sequence_attribution"]["leaveout"]
        assert leaveout["uncertainty_scope"] == LEAVEOUT_SCOPE
        assert "no generalization claim" in leaveout["assumption"]
    # Sidecar validation may never reprice or relabel the authoritative row.
    assert {key: value for key, value in row.items()
            if key != "sequence_attribution"} == original


# ---- checkpoint resume boundary -------------------------------------------

def test_checkpoint_resume_across_attribution_boundary_refuses(tmp_path, monkeypatch):
    monkeypatch.setattr(aura_provenance, "checkpoint_git_commit", lambda: "1" * 40)
    _, _context, runner, cache = _streamed_fixture()
    aura.compute_aura_cost_streamed(
        runner, _TWO_SEQ, ["FP8_DYNAMIC", "NVFP4A16", "BF16"], n_probes=3,
        min_free_gib=0, production_cache=cache, joint_activation=True,
        model_identity=_model_identity("joint-source"),
        sequence_attribution=dict(_ATTR), checkpoint_dir=tmp_path)
    _, context, runner, cache = _streamed_fixture()
    with pytest.raises((RuntimeError, ValueError), match="sequence_attribution"):
        aura.compute_aura_cost_streamed(
            runner, _TWO_SEQ, ["FP8_DYNAMIC", "NVFP4A16", "BF16"], n_probes=3,
            min_free_gib=0, production_cache=cache, joint_activation=True,
            model_identity=_model_identity("joint-source"),
            checkpoint_dir=tmp_path, resume=True)
    assert context.install_calls == 0
    _, _context, runner, cache = _streamed_fixture()
    again = aura.compute_aura_cost_streamed(
        runner, _TWO_SEQ, ["FP8_DYNAMIC", "NVFP4A16", "BF16"], n_probes=3,
        min_free_gib=0, production_cache=cache, joint_activation=True,
        model_identity=_model_identity("joint-source"),
        sequence_attribution=dict(_ATTR), checkpoint_dir=tmp_path, resume=True)
    for rows in again["costs"].values():
        for row in rows.values():
            assert joint_aura_rows.validate_joint_aura_entry(row)


def test_checkpoint_resume_attribution_on_plain_rows_refuses(tmp_path, monkeypatch):
    monkeypatch.setattr(aura_provenance, "checkpoint_git_commit", lambda: "1" * 40)
    _, _context, runner, cache = _streamed_fixture()
    aura.compute_aura_cost_streamed(
        runner, _TWO_SEQ, ["FP8_DYNAMIC", "NVFP4A16", "BF16"], n_probes=3,
        min_free_gib=0, production_cache=cache, joint_activation=True,
        model_identity=_model_identity("joint-source"), checkpoint_dir=tmp_path)
    _, _context, runner, cache = _streamed_fixture()
    with pytest.raises((RuntimeError, ValueError), match="sequence_attribution"):
        aura.compute_aura_cost_streamed(
            runner, _TWO_SEQ, ["FP8_DYNAMIC", "NVFP4A16", "BF16"], n_probes=3,
            min_free_gib=0, production_cache=cache, joint_activation=True,
            model_identity=_model_identity("joint-source"),
            sequence_attribution=dict(_ATTR), checkpoint_dir=tmp_path,
            resume=True)

def test_projection_redistribution_cannot_hide_behind_matching_total():
    components = [[_comps(0.5, 0.5, 0.0), _comps(0.5, 0.5, 0.0)]] * 2
    sidecar = _sidecar(_blocks((0, 1), (1, 1)), components, [2.0, 2.0])
    with pytest.raises(ValueError, match="component"):
        _row_with_sidecar(sidecar, signed=(2.0, 2.0),
                          authority_components=[_comps(2.0, 0.0, 0.0)] * 2)


def test_out_of_draw_blocks_cannot_forge_complete_leaveout():
    components = [[_comps(1.0, 0.0, 0.0), _comps(1.0, 0.0, 0.0)]] * 2
    with pytest.raises(ValueError, match="block|draw"):
        _sidecar(_blocks((0, 1), (3, 1)), components, [2.0, 2.0],
                 n_sequences=2)


def test_float_block_index_is_not_a_sequence_coordinate():
    blocks = _blocks((0, 1), (1, 1))
    blocks[0]["block_index"] = 0.0
    components = [[_comps(1.0, 0.0, 0.0), _comps(1.0, 0.0, 0.0)]] * 2
    with pytest.raises(ValueError, match="block"):
        _sidecar(blocks, components, [2.0, 2.0])


def test_sidecar_geometry_must_match_priced_calibration_shape():
    components = [[_comps(1.0, 0.0, 0.0), _comps(1.0, 0.0, 0.0)]] * 2
    sidecar = _sidecar(_blocks((0, 1), (1, 1)), components, [2.0, 2.0])
    row = _row(UNIT_A, [2.0, 2.0])
    probe = {**row["probe_identity"], "calibration_shape": [3, 4],
             "token_scope": "all"}
    operator = {**row["joint_operator_identity"],
                "probe_identity_sha256": joint_aura_rows.joint_identity_sha256(probe)}
    with pytest.raises(ValueError, match="calibration|geometry"):
        joint_aura_rows.make_joint_aura_entry(
            operator_identity=operator, probe_identity=probe,
            signed_components=row["signed_components_per_probe"],
            sequence_attribution=sidecar)

def test_spill_attribution_releases_candidate_lease_after_callback(monkeypatch):
    import gc
    import weakref
    from types import SimpleNamespace
    from prismaquant.joint_cost_quantum import SpillSequenceAttribution

    source = _linear(torch.ones(2, 2))
    spec = _spec("candidate", lambda x: x)
    references = []
    original = joint.JointBlockAttributionLease.__init__

    def capture_lease(self, *args, **kwargs):
        original(self, *args, **kwargs)
        references.append(weakref.ref(self))

    monkeypatch.setattr(joint.JointBlockAttributionLease, "__init__", capture_lease)

    def replay_records(window_index, probe_index, feed, charge):
        for block in range(2):
            feed("u", torch.ones(1, 2), torch.ones(1, 2), block)

    collector = SpillSequenceAttribution(
        config=joint.normalize_sequence_attribution({"candidates": "all"}),
        linears={"u": source}, formats_by_qname={"u": {"candidate": spec}},
        activation_maxima={}, projection_backend=None,
        spill=SimpleNamespace(replay_records=replay_records), guard=None,
        n_probes=2, n_samples=2, seqlen=1, probe_microbatch=1,
        capture_batch=1, token_scope="all", calibration_sha256="c" * 64)
    delta = torch.ones(2, 2)
    collector(key=("u", "candidate"), delta=delta, window_index=0, probe_index=0)
    gc.collect()
    assert references and references[-1]() is None, "resident candidate lease escaped callback"


@pytest.fixture(scope="module")
def spill_rows(tmp_path_factory):
    from prismaquant import perturbed_x_cache
    from prismaquant.joint_cost_quantum import SpillSequenceAttribution
    from prismaquant.joint_replay_spill import StageBReplaySpill, spill_geometry
    from prismaquant.routed_experts import PackedExpertProjection

    dtype = torch.bfloat16
    weight = torch.full((1, 1), 2.0, dtype=dtype)
    dense = _linear(weight).to(dtype)
    experts = torch.nn.Module()
    experts.weight = torch.nn.Parameter(weight.repeat(2, 1, 1))
    experts.forward = lambda x, expert: torch.nn.functional.linear(x, experts.weight[expert])
    routed = PackedExpertProjection("routed", "experts.weight", "experts", experts,
                                    "weight", 0, "down_proj", experts.weight[0])
    modules = {"dense": dense, "routed": routed}
    fmt = "FP8_E4M3"
    spec = _spec(fmt, torch.round)
    specs = {name: {fmt: spec} for name in modules}
    delta = torch.full((1, 1), 0.5)
    keys = [(name, fmt) for name in modules]
    windows = [tuple(modules)]
    geometry = spill_geometry(modules, windows, pending=modules, batch_tokens=[4] * 3,
                              n_probes=2, element_size=2, experts_per_token=1)
    inputs = [torch.full((2, 2, 1), value, dtype=dtype) for value in (1.75, -1.75, 2.25)]
    root = tmp_path_factory.mktemp("attribution-spill")
    with pytest.MonkeyPatch.context() as patch:
        # Use the test directory and a fixed I/O grid. Keep the spill file and replay.
        patch.setattr(perturbed_x_cache.StageBSpillScratch, "require_local_root",
                      staticmethod(lambda path: (path, 1)))
        patch.setattr(perturbed_x_cache, "descriptor_mount_id", lambda fd: 1)
        patch.setattr(perturbed_x_cache, "_direct_io_block", lambda fd: 4096)
        with StageBReplaySpill(root=root, max_bytes=1 << 20, geometry=geometry,
                               window_names=windows, n_probes=2, dtype=dtype,
                               device="cpu", threads=False) as spill:
            for probe, scales in enumerate(((1, 1, -1), (-1, 3, -2))):
                with spill.capture(probe, modules, specs, activation_max_abs={},
                                   projection_backend=None) as capture:
                    for x, count, scale in zip(inputs, (2, 0, 1), scales):
                        flat = x.flatten(0, 1)
                        outputs = [dense(x), experts(flat[count:], 1)]
                        if count:
                            outputs.append(experts(flat[:count], 0))
                        for output in outputs:
                            output.backward(torch.full_like(output, scale))
                        capture.end_batch()

            rows = {}
            for enabled in (False, True):
                collector = SpillSequenceAttribution(
                    config=joint.normalize_sequence_attribution(
                        {"candidates": "all", "gate_relative": 0.002}),
                    linears=modules, formats_by_qname=specs, activation_maxima={},
                    projection_backend=None, spill=spill, guard=None,
                    n_probes=2, n_samples=6, seqlen=2, probe_microbatch=1,
                    capture_batch=2, token_scope="all", calibration_sha256="c" * 64,
                ) if enabled else None
                terms = []
                for probe in range(2):
                    with joint.JointOperatorStatisticsLease(
                            modules, specs, max_statistics_bytes=16, max_candidate_bytes=4) as lease:
                        lease.begin_probe()
                        spill.replay(0, probe, lease)
                        lease.finish_observations()
                        for key in keys:
                            lease.project({key: delta})
                            if collector is not None:
                                collector(key=key, delta=delta, window_index=0, probe_index=probe)
                        terms.append(lease.finish_projections())
                spill.close_replay_stream()
                for key in keys:
                    name, _ = key
                    components = [probe[key] for probe in terms]
                    totals = [part["total"] for part in components]
                    fixture = _row(name, totals, fmt=fmt)
                    probe = dict(fixture["probe_identity"], calibration_shape=[6, 2], token_scope="all")
                    operator = dict(fixture["joint_operator_identity"],
                                    probe_identity_sha256=joint_aura_rows.joint_identity_sha256(probe))
                    rows[enabled, name] = joint_aura_rows.make_joint_aura_entry(
                        operator_identity=operator, probe_identity=probe, signed_components=components,
                        sequence_attribution=collector.row_sidecar(key, totals) if enabled else None)
    return rows


def test_routed_spill_sidecar_signed_block_parts_and_gate(spill_rows):
    row = spill_rows[True, "routed"]
    sidecar = row["sequence_attribution"]
    assert sidecar["scope"] == "capture_batch_block"
    assert sidecar["block_geometry"]["blocks"] == _blocks((0, 2), (2, 2), (4, 2))
    # Probe 0 routes two rows, no rows, and one row to expert 0.
    # Probe 1 multiplies the first and last routed gradients by -1 and 2.
    assert sidecar["components_per_probe"] == [
        [_comps(1.75, 1.0, 0.25), _comps(0, 0, 0), _comps(-1.125, 0.5, 0.125)],
        [_comps(-1.75, -1.0, -0.25), _comps(0, 0, 0), _comps(-2.25, 1.0, 0.25)],
    ]
    assert row["signed_per_probe"] == [2.5, -4.0]
    assert sidecar["reconciliation"] == {
        "residual_per_probe": [0.0, 0.0], "norm_per_probe": [4.75, 6.5],
        "gate_relative": 0.002, "gate_method": joint_aura_rows.SEQUENCE_ATTRIBUTION_GATE_METHOD,
    }


def test_routed_spill_leaveout_prices_and_fresh_jackknife_se(spill_rows):
    leaveout = spill_rows[True, "routed"]["sequence_attribution"]["leaveout"]
    assert leaveout["uncertainty_scope"] == LEAVEOUT_SCOPE
    # The retained signed totals are (-0.5, -1), (2.5, -4), and (3, -3).
    prices = leaveout["price_per_block"]
    assert prices == [0.46875, 8.34375, 6.75]
    mean = sum(prices) / 3
    assert leaveout["jackknife_standard_error"] == pytest.approx(
        math.sqrt((2 / 3) * sum((price - mean) ** 2 for price in prices)))


@pytest.mark.parametrize("name", ["dense", "routed"])
def test_spill_sidecar_keeps_price_and_probe_se_bits(spill_rows, name):
    on, off = spill_rows[True, name], spill_rows[False, name]
    assert joint_aura_rows.validate_joint_aura_entry(on)
    assert joint_aura_rows.validate_joint_aura_entry(off)
    assert "sequence_attribution" in on
    assert "sequence_attribution" not in off
    for field in ("predicted_dloss", "predicted_dloss_stderr"):
        assert struct.pack("!d", on[field]) == struct.pack("!d", off[field]), field


def test_streamed_candidate_selector_does_not_instrument_other_rows():
    _model, _context, runner, cache = _streamed_fixture()
    target = next(name for name, fmt in cache.weights if fmt == "FP8_E4M3")
    payload = aura.compute_aura_cost_streamed(
        runner, _TWO_SEQ, ["FP8_DYNAMIC", "NVFP4A16", "BF16"], n_probes=3,
        min_free_gib=0, production_cache=cache, joint_activation=True,
        model_identity=_model_identity("joint-source"),
        sequence_attribution={"candidates": [[target, "FP8_E4M3"]]})
    observed = [(name, fmt) for name, rows in payload["costs"].items()
                for fmt, row in rows.items() if "sequence_attribution" in row]
    assert observed == [(target, "FP8_E4M3")], "candidate selector widened the measured scope"


def test_streamed_candidate_selector_refuses_unknown_candidate():
    _model, context, runner, cache = _streamed_fixture()
    with pytest.raises(ValueError, match="candidate"):
        aura.compute_aura_cost_streamed(
            runner, _TWO_SEQ, ["FP8_DYNAMIC", "NVFP4A16", "BF16"], n_probes=3,
            min_free_gib=0, production_cache=cache, joint_activation=True,
            model_identity=_model_identity("joint-source"),
            sequence_attribution={"candidates": [["absent", "FP8_E4M3"]]})
    assert context.install_calls == 0


def test_sequence_attribution_refuses_an_invalid_relative_gate_without_changes():
    for gate in (0, 1, True, float("inf")):
        config = {"candidates": [[UNIT_A, "FP8_E4M3"]], "gate_relative": gate}
        before = copy.deepcopy(config)
        with pytest.raises(ValueError) as exc:
            joint.normalize_sequence_attribution(config)
        assert str(exc.value) == "sequence_attribution gate_relative must be a fraction in (0, 1)"
        assert config == before


def _sequence_row(draws=((2, -2), (0, 2)), *, unit=UNIT_A, fmt="NVFP4A16"):
    totals = [sum(draw) for draw in draws]
    row = _row(unit, totals, fmt=fmt)
    probe, operator = row["probe_identity"], row["joint_operator_identity"]
    probe["arithmetic"]["aggregation"] = joint_aura_rows.PER_SEQUENCE
    probe.update(calibration_shape=[2, 4], token_scope="all", noise_layout={
        "schema": "prismaquant.kl_fisher.global_row.v1", "global_rows": 2, "sequence_length": 4,
        "selected_tokens_per_row": 4, "token_scope": "all", "global_token_count": 8, "vocab_size": 23})
    operator["probe_identity_sha256"] = joint_aura_rows.joint_identity_sha256(probe)
    sidecar = _sidecar(_blocks((0, 1), (1, 1)),
                       [[_comps(x, 0, 0) for x in draw] for draw in draws], totals)
    return joint_aura_rows.make_joint_aura_entry(operator_identity=operator, probe_identity=probe,
        signed_components=row["signed_components_per_probe"], sequence_attribution=sidecar)


def test_two_sequence_prices_and_both_standard_errors():
    other = "model.layers.1.proj"
    a = _sequence_row()
    b = _sequence_row(((1, -1), (0, 1)), fmt="INT8_W8A16")
    c = _sequence_row(((1, 2), (-1, -1)), unit=other)
    left, right = {UNIT_A: a, other: c}, {UNIT_A: b, other: c}
    assert (a["predicted_dloss"], a["predicted_dloss_stderr"], a["row_standard_error"]) == pytest.approx((3, 1, 1))
    assert a["row_uncertainty_scope"] == "across_independent_calibration_texts_excludes_contiguous_slices_of_one_document"
    for objective, price, diff in [("additive", (4.75, 1.75, 1.75), (2.25, 0.75, 0.75)),
                                   ("joint_quadratic", (2.75, 1.75, 2.25), (1.25, 0.75, 1.25))]:
        summary = joint_aura_rows.assignment_probe_summary(left, objective=objective)
        assert tuple(summary[k] for k in ("mean", "standard_error", "row_standard_error")) == pytest.approx(price)
        paired = joint_aura_rows.paired_assignment_difference(left, right, objective=objective)
        assert tuple(paired[k] for k in ("mean_difference", "paired_standard_error", "row_standard_error")) == pytest.approx(diff)
    candidate = joint_aura_rows.paired_candidate_difference(a, b)
    assert candidate["difference_per_probe"] == [3, 1.5]
    assert candidate["row_standard_error"] == pytest.approx(0.75)
    assert candidate["paired_standard_error"] == pytest.approx(0.75)
    grouped = joint_aura_rows.paired_assignment_difference(left, right, attribution_groups={"changed": [UNIT_A]})
    assert grouped["group_differences"]["changed"]["row_standard_error"] == candidate["row_standard_error"]


@pytest.mark.parametrize("mutation", [
    "no_layout", "wrong_layout", "token_normalization", "no_shape", "one_probe", "coarse", "gap",
    "loose_gate", "no_sidecar", "signed_component", "row_standard_error", "row_uncertainty_scope",
    "uncertainty_scope", "x2_per_probe", "predicted_dloss", "predicted_dloss_stderr",
])
def test_per_sequence_reader_rejects_unproven_draws_and_changed_prices(mutation):
    row = _sequence_row()
    probe, op = row["probe_identity"], row["joint_operator_identity"]
    if mutation == "no_layout":
        del probe["noise_layout"]
    elif mutation == "wrong_layout":
        probe["noise_layout"]["schema"] = "copied_draw"
    elif mutation == "token_normalization":
        probe["noise_layout"]["global_token_count"] = 4
    elif mutation == "no_shape":
        del probe["calibration_shape"]
    elif mutation == "one_probe":
        probe["n_probes"] = 1
    elif mutation in ("coarse", "gap"):
        blocks = _blocks((0, 2)) if mutation == "coarse" else _blocks((1, 1))
        row["sequence_attribution"] = _sidecar(
            blocks, [[_comps(x, 0, 0)] for x in row["signed_per_probe"]], row["signed_per_probe"], n_sequences=2)
    elif mutation == "loose_gate":
        sidecar = row["sequence_attribution"]
        row["sequence_attribution"] = _sidecar(
            sidecar["block_geometry"]["blocks"], sidecar["components_per_probe"],
            row["signed_per_probe"], n_sequences=2, gate_relative=0.99)
    elif mutation == "no_sidecar":
        del row["sequence_attribution"]
    elif mutation == "signed_component":
        row["sequence_attribution"]["components_per_probe"][0][0]["weight"] += 1
    elif mutation.endswith("scope"):
        del row[mutation]
    elif mutation == "x2_per_probe":
        row[mutation][0] = math.nextafter(row[mutation][0], math.inf)
    else:
        row[mutation] = math.nextafter(row[mutation], math.inf)
    row["probe_identity_sha256"] = op["probe_identity_sha256"] = joint_aura_rows.joint_identity_sha256(probe)
    row["joint_operator_identity_sha256"] = joint_aura_rows.joint_identity_sha256(op)
    with pytest.raises(ValueError):
        joint_aura_rows.validate_joint_aura_entry(row)


def test_streamed_sequence_resume_and_default_bytes(tmp_path, monkeypatch):
    monkeypatch.setattr(aura_provenance, "checkpoint_git_commit", lambda: "1" * 40)
    def run(ids=_TWO_SEQ, microbatch=1, **kwargs):
        _, _, runner, cache = _streamed_fixture()
        return aura.compute_aura_cost_streamed(runner, ids, ["FP8_DYNAMIC", "BF16"], n_probes=3,
            min_free_gib=0, production_cache=cache, joint_activation=True, probe_microbatch=microbatch,
            model_identity=_model_identity("joint-source"), **kwargs)["costs"]
    whole = run()
    assert joint_aura_rows.DIRECT_ASCII_STRICT.encoded(whole) == joint_aura_rows.DIRECT_ASCII_STRICT.encoded(
        run(aggregation="sum_signed_invocations_then_square"))
    mode = {"aggregation": "square_per_sequence_then_sum"}
    for size in (0, 2):
        with pytest.raises(ValueError, match="independent global-row probes"):
            run(microbatch=size, **mode)
    single = run(_TWO_SEQ[:1], microbatch=0, **mode)
    assert all(r["row_standard_error"] is None for rows in single.values() for r in rows.values())
    bad = copy.deepcopy(next(iter(single.values()))["BF16"])
    del bad["row_standard_error"]
    with pytest.raises(ValueError, match="uncertainty"):
        joint_aura_rows.validate_joint_aura_entry(bad)
    first = run(checkpoint_dir=tmp_path, **mode)
    assert run(checkpoint_dir=tmp_path, resume=True, **mode) == first
    with pytest.raises(RuntimeError, match="identity mismatch"):
        run(checkpoint_dir=tmp_path, resume=True)
    unit = next(iter(first))
    monkeypatch.setenv("PRISMAQUANT_DEV_MODE", "1")
    with pytest.raises(ValueError, match="probe alignment"):
        joint_aura_rows.paired_candidate_difference(whole[unit]["FP8_E4M3"], first[unit]["FP8_E4M3"])
