"""Independent signed-loss and scope oracles for the PACT quality resolver."""

from copy import deepcopy
from dataclasses import fields, replace
from math import fsum, nextafter, sqrt

import pytest

from prismaquant.digests import canonical_json_sha256
from prismaquant.joint_aura_rows import (
    JOINT_CURRENCY, joint_identity_sha256, make_joint_aura_entry, sequence_attribution_sidecar,
    validate_joint_aura_entry,
)
from prismaquant.joint_projection_contract import REFERENCE_IDENTITY
from prismaquant.pact_quality_resolver import (
    QualityGap, QualityPrice, QualityScopeKey, ScopedSecondMomentResolver, is_measured_witness,
)

UNIT = "model.layers.0.self_attn.q_proj"
CONTEXT = dict(family="TESSERA_E2M1_K2", layout="tight", served_structure="dense",
               served_recipe={"body": "WINDOW", "span": 2}, activation_contract="w4a4-nvfp4-e2m1-group16-ue4m3")
B2 = "square_per_sequence_then_sum"
RATES = (384, 512, 640)


def fmt(q, family=CONTEXT["family"]):
    return f"{family}_R{q}"


def signed_row(q, activation, residual, *, sequences=1, seed=42, arithmetic_scope="source fp32",
               family=CONTEXT["family"]):
    """Build a Joint AURA row with a nonzero mixed term in each projection."""
    count = len(activation) // sequences
    weights = {"shape": [2, 2], "dtype": "torch.float32", "logical_bytes": 16}
    teacher = {"config": {}, "weight_map": {}, "shards": [{"sha256": "b" * 64}]}
    arithmetic = {"aggregation": B2 if sequences > 1 else "sum_signed_invocations_then_square",
                  "projection_backend": REFERENCE_IDENTITY, "projection_dtype": "torch.float32",
                  "delta_dtype": "torch.float32"}
    probe = {"schema": "prismaquant.joint_aura.probes.v2", "seed_base": seed, "n_probes": count,
             "source_model": {**teacher, "schema": "prismaquant.streamed_model.identity.v1",
                              "content_sha256": canonical_json_sha256(teacher, where="test teacher")},
             "temperature": 1.0, "calibration_sha256": "c" * 64, "producer_source_sha256": "d" * 64,
             "calibration_shape": [sequences, 4], "token_scope": "all", "distribution": "rademacher",
             "normalization": "global_kl_fisher", "arithmetic": arithmetic}
    if sequences > 1:
        probe["noise_layout"] = dict(schema="prismaquant.kl_fisher.global_row.v1", global_rows=sequences,
                                     sequence_length=4, selected_tokens_per_row=4, global_token_count=4 * sequences,
                                     token_scope="all", vocab_size=16)
    operator = {"schema": "prismaquant.joint_aura.operator.v2", "qname": UNIT, "format": fmt(q, family),
                "source_weight": {**weights, "content_sha256": "a" * 64},
                "rendered_weight": {**weights, "content_sha256": f"{q:064x}"},
                "activation": {"schema": "prismaquant.joint_aura.activation.v1",
                               "quantizes_input": family != "TESSERA_BF16_K1",
                               "activation_max_abs": 2.0, "input_global_scale": 1.0},
                "arithmetic": arithmetic, "probe_identity_sha256": joint_identity_sha256(probe)}
    components = [dict(activation=float(a), weight=float(w) - 0.5, mixed=0.5, total=float(a + w))
                  for a, w in zip(activation, residual, strict=True)]
    if sequences == 1:
        return make_joint_aura_entry(operator_identity=operator, probe_identity=probe, signed_components=components)

    draws = [components[i:i + sequences] for i in range(0, len(components), sequences)]
    totals = [{key: fsum(c[key] for c in draw) for key in draw[0]} for draw in draws]
    signed = [c["total"] for c in totals]
    sidecar = sequence_attribution_sidecar(
        blocks=[dict(block_index=i, first_sequence=i, sequences=1) for i in range(sequences)],
        components_per_probe=draws, authoritative_totals=signed, arithmetic_scope=arithmetic_scope,
        sequence_length=4, selected_tokens_per_row=4, n_sequences=sequences, calibration_sha256="c" * 64)
    return make_joint_aura_entry(operator_identity=operator, probe_identity=probe,
                                 signed_components=totals, sequence_attribution=sidecar)


def resolver_for(rows, *, interior=(448, 576), context=CONTEXT, contexts=None, **kwargs):
    scope = QualityScopeKey.from_validated_row(rows[min(rows)], **context)
    contexts = {q: context for q in rows} if contexts is None else contexts
    resolver = ScopedSecondMomentResolver(scope, rows, anchor_contexts=contexts, admitted_rungs=(*rows, *interior), **kwargs)
    return scope, resolver, lambda q: resolver.resolve(UNIT, fmt(q, scope.family), scope)


def aligned_rows(activation=(1, 0)):
    return {q: signed_row(q, activation, (w, 0)) for q, w in zip(RATES, (4, 2, 1))}


def test_anchor_truth_mixed_term_and_interior_price_never_enter_raw_costs():
    rows = aligned_rows()
    original = deepcopy(rows)
    scope, resolver, get = resolver_for(rows)
    assert resolver.names(UNIT, scope) == tuple(map(fmt, (384, 448, 512, 576, 640)))
    assert resolver.names("other", scope) == ()
    anchor = get(384)
    assert anchor.row is rows[384] and is_measured_witness(anchor)
    # The first signed total is 5, from activation 1, weight 3.5 and mixed 0.5.
    assert anchor.row["predicted_dloss"] == 25 / 4
    assert (anchor.moments["weight_energy"], anchor.moments["cross_moment"]) == (16, 4)
    assert anchor.moments["predicted_dloss"] == anchor.row["predicted_dloss"]
    interior = get(448)
    assert interior.source == "second_moment" and not is_measured_witness(interior)
    assert interior.row["predicted_dloss"] == pytest.approx((1 + sqrt(8)) ** 2 / 4)
    assert interior.moments["cross_cosine"] == 1
    assert interior.anchor_refs == (anchor.anchor_refs[0], get(512).anchor_refs[0])
    assert anchor.max_abs_log2_error is None and interior.max_abs_log2_error == 0
    assert interior.loo_ref and "predicted_dloss_stderr" not in interior.row
    with pytest.raises(TypeError):
        anchor.moments["weight_energy"] = 1
    assert rows == original
    from prismaquant.cost_currency import CostCurrencyError, require_run_currency
    costs = {fmt(q): row for q, row in rows.items()}
    raw = dict(costs={UNIT: costs}, provenance=dict(
        joint_activation=True, cost_mode="aura", cost_currency=JOINT_CURRENCY))
    assert require_run_currency(raw)["joint_aura_rows"] == len(rows)
    costs[fmt(448)] = interior.row
    with pytest.raises(CostCurrencyError) as exc:
        require_run_currency(raw)
    assert str(exc.value) == (f"joint AURA cost row {UNIT}/{fmt(448)}: joint AURA requires "
                              "at least two probes for sampling uncertainty")


def test_zero_activation_and_varying_cross_cosine():
    _, _, get = resolver_for(aligned_rows((0, 0)))
    pure = get(448).moments
    assert (pure["activation_energy"], pure["cross_moment"], pure["cross_cosine"]) == (0, 0, 0)
    assert pure["predicted_dloss"] == pytest.approx(2)
    rows = aligned_rows()
    rows[512] = signed_row(512, (1, 0), (0, 2))
    mixed = resolver_for(rows)[2](448).moments
    assert mixed["cross_cosine"] == 0.5
    assert mixed["predicted_dloss"] == pytest.approx((9 + sqrt(8)) / 4)


def test_b2_prices_sequences_with_one_denominator_per_draw():
    activation = (1, -1, 0, 0)
    rows = {q: signed_row(q, activation, (w, 0, w, 0), sequences=2)
            for q, w in zip(RATES, (4, 2, 1))}
    assert all(validate_joint_aura_entry(row) for row in rows.values())
    _, _, get = resolver_for(rows)
    # At R512, sequence squares are ((9, 1), (4, 0)). Draw losses are 5 and 2.
    # Sequence means of half the squares are 3.25 and 0.25.
    anchor = get(512)
    assert anchor.row is rows[512]
    assert anchor.moments["predicted_dloss"] == 3.5
    assert anchor.moments["probe_count"] == 2
    assert anchor.diagnostics == pytest.approx({"probe_se": 1.5, "row_se": 3.0})
    prediction = get(448)
    assert prediction.row["predicted_dloss"] == pytest.approx((18 + 2 * sqrt(8)) / 4)
    assert prediction.diagnostics["anchor_uncertainty"][1] == anchor.diagnostics
    rows[512] = signed_row(512, activation, (2, 0, 2, 0), sequences=2, arithmetic_scope="distinct accumulation")
    _, _, get = resolver_for(rows)
    assert get(448).reason == get(512).reason == "sequence_attribution_mismatch"


def test_scope_digest_binds_every_coordinate_and_excludes_rung_specific_samples():
    rows = aligned_rows()
    scope = QualityScopeKey.from_validated_row(rows[384], **CONTEXT)
    assert QualityScopeKey.from_validated_row(rows[512], **CONTEXT) == scope
    recipe = dict(reversed(CONTEXT["served_recipe"].items()))
    assert QualityScopeKey.from_validated_row(rows[384], **{**CONTEXT, "served_recipe": recipe}) == scope
    for field in fields(scope):
        changed = (12, 13) if field.name == "probe_ids" else "different"
        assert replace(scope, **{field.name: changed}).digest != scope.digest
    _, resolver, get = resolver_for(rows, interior=(328, 678))
    assert get(328).reason == get(678).reason == "outside_measured_envelope"
    assert get(448).reason == "rung_not_admitted"
    assert resolver.resolve(UNIT, fmt(512), replace(scope, layout="other")).reason == "scope_mismatch"


def test_activation_and_probe_alignment_refusals_preserve_valid_measured_rows():
    rows = aligned_rows()
    rows[512] = signed_row(512, (0, 1), (2, 0))
    get = resolver_for(rows)[2]
    assert get(448).reason == "activation_vectors_mismatch"
    assert get(512).row is rows[512]
    rows[512] = signed_row(512, (1, 0), (2, 0), seed=43)
    get = resolver_for(rows)[2]
    assert get(448).reason == get(512).reason == "probe_coordinates_mismatch"
    assert is_measured_witness(get(384))


@pytest.mark.parametrize("axis", ["family", "served_structure", "served_recipe", "layout", "activation_contract"])
def test_each_anchor_must_bind_its_own_admitted_lane_context(axis):
    rows = aligned_rows()
    contexts = {q: CONTEXT for q in rows}
    contexts[512] = {**CONTEXT, axis: {"body": "WINDOW", "span": 4} if axis == "served_recipe" else "different"}
    get = resolver_for(rows, contexts=contexts)[2]
    reason = "activation_contract_mismatch" if axis == "activation_contract" else "anchor_scope_mismatch"
    assert get(448).reason == get(512).reason == reason
    assert get(384).row is rows[384]


def test_two_anchors_and_nonfinite_holdout_refuse_selection():
    rows = aligned_rows()
    del rows[512]
    get = resolver_for(rows)[2]
    assert get(448).reason == "loo_requires_interior_anchor"
    assert not is_measured_witness(get(448))
    for middle, last in [(-1, 0.5), (1, -0.5)]:
        # The first holdout truth is zero. In the second case, its prediction is zero.
        rows = {q: signed_row(q, (1, 0), (w, 0)) for q, w in zip(RATES, (-2, middle, last))}
        get = resolver_for(rows)[2]
        assert get(448).reason == "nonfinite_loo_band"
        assert is_measured_witness(get(512))


def test_holdout_preserves_measured_loss_without_moment_cancellation():
    rows = {q: signed_row(q, (1, 0), (w, 0)) for q, w in zip(RATES, (-2.0, -1.0 + 2**-30, -0.5))}
    get = resolver_for(rows)[2]
    assert get(512).row["predicted_dloss"] == 2**-62
    assert get(512).moments["predicted_dloss"] == 2**-62
    assert get(448).reason == "nonfinite_loo_band"


def test_loo_refits_each_holdout_and_binds_all_anchor_evidence():
    rows = {q: signed_row(q, (0, 0), (w, 0)) for q, w in zip((256, 384, 512, 640), (8, 4, 1, 0.5))}
    _, _, get = resolver_for(rows)
    interior = get(576)
    # Hold out R384 between weights 8 and 1, then R512 between weights 4 and 0.5.
    for actual, expected in zip(interior.diagnostics["loo"]["per_anchor"],
                                [(384, 4, 2, -1), (512, 0.25, 0.5, 1)], strict=True):
        assert actual == pytest.approx(expected)
    bound = interior.max_abs_log2_error
    assert bound == pytest.approx(1)
    assert resolver_for(rows, max_loo_abs_log2_error=bound)[2](576).source == "second_moment"
    limited = resolver_for(rows, max_loo_abs_log2_error=nextafter(bound, 0))[2]
    assert limited(576).reason == "loo_error_exceeds_limit"
    assert limited(576).diagnostics["loo"]["max_abs_log2_error"] == bound
    assert is_measured_witness(limited(512))
    rows[256] = signed_row(256, (0, 0), (16, 0))
    updated = resolver_for(rows)[2](576)
    assert updated.anchor_refs == interior.anchor_refs and updated.loo_ref != interior.loo_ref


def test_unmeasured_cancellation_dip_keeps_prediction_and_requests_anchor():
    rows = {q: signed_row(q, (2, 0), (-w, 0)) for q, w in zip((256, 384, 640), (8, 4, 1))}
    get = resolver_for(rows, interior=(512,))[2]
    assert [get(q).row["predicted_dloss"] for q in (384, 640)] == [1, 0.25]
    dip = get(512)
    assert isinstance(dip, QualityGap) and not is_measured_witness(dip)
    assert (dip.reason, dip.proposed_anchor) == ("unmeasured_interior_minimum", fmt(512))
    moments = dip.diagnostics["moments"]
    assert tuple(moments[k] for k in ("activation_energy", "weight_energy", "cross_moment",
                                      "cross_cosine", "predicted_dloss")) == (4, 4, -4, -1, 0)
    assert dip.diagnostics["loo_ref"]
    del rows[256]
    dip = resolver_for(rows, interior=(512,))[2](512)
    assert dip.reason == "unmeasured_interior_minimum"
    assert dip.diagnostics["moments"]["predicted_dloss"] == 0
    assert dip.diagnostics["loo_error"] == "loo_requires_interior_anchor"


def test_finite_measured_row_remains_a_witness_when_its_residual_energy_overflows():
    rows = aligned_rows()
    prior = rows[384]
    rows[384] = make_joint_aura_entry(
        operator_identity=prior["joint_operator_identity"], probe_identity=prior["probe_identity"],
        signed_components=[dict(weight=-1e160, activation=1e160, mixed=1.0, total=1.0),
                           dict(weight=0.0, activation=0.0, mixed=0.0, total=0.0)])
    _, _, get = resolver_for(rows)
    assert is_measured_witness(get(384)) and get(384).row is rows[384]
    assert get(448).reason == "nonfinite_anchor_moments"


def test_ucb_hedge_requires_target_probes_and_witness_requires_measurement():
    _, _, get = resolver_for(aligned_rows(), ucb_z=1.96)
    measured = get(512)
    assert isinstance(measured, QualityPrice) and is_measured_witness(measured)
    forged = QualityPrice("measured", measured.row, measured.scope, measured.anchor_refs, None)
    assert not is_measured_witness(forged)
    assert not is_measured_witness(replace(measured, row={"predicted_dloss": 0}))
    gap = get(448)
    assert gap.reason == "ucb_requires_paired_signed_probes" and not is_measured_witness(gap)


@pytest.mark.parametrize("energy", [0, 4, 8])
def test_weight_energy_must_be_positive_and_strictly_decrease(energy):
    rows = aligned_rows()
    rows[640] = signed_row(640, (1, 0), (energy, 0))
    assert resolver_for(rows)[2](576).reason == "anchor weight energy must be positive and strictly decreasing"


def test_identical_nonzero_draws_keep_the_measured_price_and_published_probe_error():
    amplitude = 1.25 + 2**-52
    rows = {q: signed_row(q, (0, 0, 0), (w * amplitude,) * 3) for q, w in zip(RATES, (4, 2, 1))}
    get = resolver_for(rows)[2]
    for q, row in rows.items():
        assert len(set(row["signed_per_probe"])) == 1 and row["predicted_dloss"] > 0
        assert is_measured_witness(get(q)) and get(q).row is row
        assert get(q).diagnostics["probe_se"] == row["predicted_dloss_stderr"]
    assert get(448).source == "second_moment"


def test_route_owns_the_contract_and_unquantized_routes_refuse_positive_activation_energy():
    family = "TESSERA_BF16_K1"
    context = {k: v for k, v in CONTEXT.items() if k != "activation_contract"} | {"family": family}
    for activation in (0, 1):
        rows = {q: signed_row(q, (activation, 0), (w, 0), family=family) for q, w in zip(RATES, (4, 2, 1))}
        scope, _, get = resolver_for(rows, context=context)
        assert scope.activation_contract == "w16a16-bf16-channel"
        assert is_measured_witness(get(512))
        if activation:
            assert "cannot carry positive activation_energy" in get(448).reason
        else:
            assert get(448).row["predicted_dloss"] == pytest.approx(2)
        with pytest.raises(ValueError, match="activation_contract_mismatch"):
            QualityScopeKey.from_validated_row(rows[384], **context, activation_contract="invented")


def test_rounded_subnormal_activation_energy_refuses_an_out_of_range_cosine():
    # A rounds to 2**-1074. The cross moment retains the factor 1.125.
    rows = aligned_rows((1.125 * 2**-537, 0))
    get = resolver_for(rows)[2]
    assert is_measured_witness(get(384))
    assert get(448).reason == "anchor cross moment exceeds the Cauchy-Schwarz bound"


def test_bad_measured_error_never_receives_a_witness():
    rows = aligned_rows()
    rows[512]["predicted_dloss_stderr"] = -1.0
    get = resolver_for(rows)[2]
    assert get(512).reason == get(448).reason == "joint AURA invalid probe standard error"
    assert not is_measured_witness(get(512)) and is_measured_witness(get(384))


@pytest.mark.parametrize("axis", ["family", "layout", "served_recipe", "served_structure"])
def test_missing_context_names_the_absent_field(axis):
    context = {name: value for name, value in CONTEXT.items() if name != axis}
    with pytest.raises(ValueError, match=f"^missing_{axis}$"):
        QualityScopeKey.from_validated_row(aligned_rows()[384], **context)


@pytest.mark.parametrize("options", [dict(ucb_z=True), dict(max_loo_abs_log2_error=False),
                                    dict(max_loo_abs_log2_error=-1), dict(max_loo_abs_log2_error=float("nan"))])
def test_invalid_uncertainty_controls_refuse(options):
    with pytest.raises(ValueError, match=next(iter(options))):
        resolver_for(aligned_rows(), **options)


def test_scoped_resolver_preserves_stable_interior_minimum_under_cancellation():
    from decimal import Decimal, localcontext

    amplitude = Decimal(10) ** 8
    with localcontext() as ctx:
        ctx.prec = 70
        residual = ((amplitude + 1) ** 3 * (amplitude - 1)).sqrt().sqrt()
        expected = float((amplitude - residual) ** 2 / 2)
    a = float(amplitude)
    rows = {
        512: signed_row(512, (a, a), (-a - 1.0, -a - 1.0)),
        768: signed_row(768, (a, a), (-a + 1.0, -a + 1.0)),
        896: signed_row(896, (a, a), (-a + 4.0, -a + 4.0)),
    }
    _, _, get = resolver_for(rows, interior=(576,))
    gap = get(576)
    assert isinstance(gap, QualityGap)
    assert gap.reason == "unmeasured_interior_minimum"
    assert gap.diagnostics["moments"]["predicted_dloss"] == pytest.approx(expected, rel=5e-8)
