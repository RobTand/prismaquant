"""The legal Tessera rate domain, its bytes, and the five support facts.

Every test here checks a *derivation*, not a constant.  The audited counts
1,793 and 3,841, the table-width transitions at R3585 and R3841, and the
native qualification set are compared against what the pinned producer and reader
actually say; none of them is read back out of the module that would have to
be wrong for the check to matter.

The one place a literal is legitimate is the independent byte recomputation:
that test rebuilds a candidate's total from the grammar's own three
quantities -- the body rate, the grid's code width and the table width -- and
refuses to look at the stored total until it has its own.
"""
from __future__ import annotations

import dataclasses
import functools
import json
import os
from copy import deepcopy
from fractions import Fraction
from pathlib import Path

import pytest

from prismaquant import quality_prefill_population as population
from prismaquant import tessera_legal_domain as domain
from prismaquant.lane_eligibility import LaneEligibilityError
from prismaquant.tessera_formats import (
    TesseraFormatError,
    family_q256_bounds,
    get_tessera_family,
    tessera_wire_recipe,
)


E4 = "TESSERA_E4M3_K1"
BF = "TESSERA_BF16_K1"
E2 = "TESSERA_E2M1_K2"


@pytest.fixture(scope="module")
def domain_walks():
    """Reuse the immutable per-rate geometry in the unpatched GLM walks."""
    cached = {name: functools.cache(getattr(domain, name))
              for name in ("_shape_refusals", "schedule_signature")}

    def run(derive, *args):
        with pytest.MonkeyPatch.context() as patch:
            for name, walk in cached.items():
                patch.setattr(domain, name, walk)
            return derive(*args)

    return run


@pytest.fixture(scope="module")
def rate_walks(domain_walks):
    return {
        family: domain_walks(domain.legal_rates, family, domain.GLM53_LINEAR_SHAPES)
        for family in domain.PRIMARY_FAMILIES
    }


@pytest.fixture
def rates(rate_walks):
    return deepcopy(rate_walks)


@pytest.mark.parametrize(
    "family, expected", [(E4, 1793), (BF, 3841)])
def test_legal_rate_count_is_the_audited_count(rates, family, expected):
    """The derived count equals the frozen audit's, and the audit agrees.

    Both directions matter.  The first assertion is the acceptance oracle.  The
    second is the guard against a module that reached the number by reading it:
    ``AUDITED_RATE_COUNTS`` must carry the same value the walk produced, and
    the walk must not consult it.
    """
    legal, holes = rates[family]
    assert len(legal) == expected
    assert domain.AUDITED_RATE_COUNTS[family] == expected
    assert holes == {}, (
        f"{family}: the shape walk refuses {len(holes)} rate(s) inside its own "
        f"bounds; that is a finding to report, not a rounding to smooth: "
        f"{sorted(holes)[:5]}"
    )


@pytest.mark.parametrize(
    "family, lo, hi", [(E4, 256, 2048), (BF, 256, 4096)])
def test_domain_is_contiguous_between_the_producer_bounds(rates, family, lo, hi):
    """No holes: the domain is every integer q256 the producer's bounds name."""
    legal, _holes = rates[family]
    assert family_q256_bounds(family) == (lo, hi)
    assert legal == tuple(range(lo, hi + 1))


def test_glm_shapes_are_derived_from_the_real_config():
    """The five frozen shapes are what the real GLM-5.3-Flash config generates.

    Skipped rather than faked when the model is not mounted; a skip certifies
    nothing and says so.
    """
    if not os.path.exists(domain.GLM53_CONFIG_PATH):
        pytest.skip(f"{domain.GLM53_CONFIG_PATH} is not mounted")
    with open(domain.GLM53_CONFIG_PATH, encoding="utf-8") as handle:
        config = json.load(handle)
    assert domain.glm_linear_shapes(config) == domain.GLM53_LINEAR_SHAPES


def test_every_glm_column_count_is_a_whole_number_of_superblocks():
    """Why the domain has no holes: the exact-quota grammar closes everywhere.

    This is the *reason* the previous test passes, stated as a property rather
    than left implicit, so a future shape whose columns are not divisible by
    256 fails here with the cause instead of failing the count with a symptom.
    """
    from prismaquant.tessera_formats import SUPERBLOCK_WEIGHTS

    for _rows, columns in domain.GLM53_LINEAR_SHAPES:
        assert columns % SUPERBLOCK_WEIGHTS == 0, columns


# ---------------------------------------------------------------------------
# Criterion 2: the table-width boundary witnesses
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "below, above, width_below, width_above",
    [(3584, 3585, 14, 15), (3840, 3841, 15, 16)],
)
def test_bf16_table_width_transitions_at_the_exact_boundary(
    below, above, width_below, width_above,
):
    """Both sides of each transition, read off the producer's own recipe.

    The widths come from ``tessera.export.wire_recipe`` per rung, so this
    witnesses the producer's ``max(default, ceil(q256/256))`` rule rather than
    restating three numbers: 3584/256 is exactly 14 so R3584 keeps the default,
    and ceil(3585/256) is 15.
    """
    assert domain.table_width_bits(BF, below) == width_below
    assert domain.table_width_bits(BF, above) == width_above
    # The arithmetic the producer performs, recomputed here from the rate.
    assert max(14, -(-below // 256)) == width_below
    assert max(14, -(-above // 256)) == width_above


def test_bf16_table_width_transitions_are_exactly_two():
    """The whole BF16 domain has these transitions and no others."""
    assert domain.table_width_transitions(BF) == ((256, 14), (3585, 15), (3841, 16))
    assert domain.table_width_transitions(BF) == domain.AUDITED_BF16_TABLE_TRANSITIONS


def test_e4m3_table_width_never_widens():
    """E4M3's schedule rate tops out at 8, so its L=14 recipe covers its domain."""
    assert domain.table_width_transitions(E4) == ((256, 14),)
    lo, hi = family_q256_bounds(E4)
    assert max(-(-rate // 256) for rate in (lo, hi)) <= 14


def test_boundary_witnesses_cover_both_sides_of_every_transition():
    witnesses = domain.boundary_witnesses(BF)
    for required in (256, 3584, 3585, 3840, 3841, 4096):
        assert required in witnesses, required


def test_every_candidate_carries_its_own_table_width(inventory):
    """The inventory row's width is the recipe's width, per rate."""
    for entry in inventory["families"].values():
        for rows in entry.candidates_by_structure.values():
            for candidate in rows:
                recipe = tessera_wire_recipe(candidate.family, candidate.rate_q256)
                assert candidate.table_width_bits == int(recipe.window_bits)


# ---------------------------------------------------------------------------
# Criterion 3: R4096 is flagged, not admitted
# ---------------------------------------------------------------------------

def test_r4096_is_a_window_channel_artifact_and_not_source_bf16_passthrough(inventory):
    """The domain endpoint decodes to BF16 and is not a copy of the source.

    Three separate assertions because they are three separate claims, and
    conflating the first with the third is the exact error the flag exists to
    prevent: ``terminal_format == "BF16"`` says the decoded tile is BF16, and
    it does NOT say the wire carried the source bytes.
    """
    candidate = _candidate(inventory, BF, 4096, "dense")
    assert candidate.representation == "WINDOW body over a CHANNEL scale plane"
    assert candidate.terminal_format == "BF16"
    assert candidate.source_bf16_passthrough is False
    assert domain.FLAG_NOT_SOURCE_BF16_PASSTHROUGH in candidate.flags
    assert domain.FLAG_DOMAIN_ENDPOINT in candidate.flags
    assert "not a copy of the source bytes" in candidate.passthrough_note


def test_no_bf16_candidate_anywhere_claims_source_passthrough(inventory):
    """Not only the endpoint: every BF16 rung carries the flag."""
    entry = inventory["families"][BF]
    seen = 0
    for rows in entry.candidates_by_structure.values():
        for candidate in rows:
            assert candidate.source_bf16_passthrough is False
            assert domain.FLAG_NOT_SOURCE_BF16_PASSTHROUGH in candidate.flags
            seen += 1
    assert seen > 0


def test_r4096_weighs_more_than_sixteen_bits_per_weight():
    """The endpoint is not free: its 64K-entry table is real bytes.

    R/256 would say 16.0 bpp.  The wire says more, because a 2-byte-per-entry
    table over 2**16 entries is 128 KiB the unit carries whatever its shape.
    """
    account = domain.byte_account(BF, 4096, (2048, 4096))
    assert account.table_bytes == 2 * (1 << 16)
    assert account.exact_bits_per_weight > Fraction(16)


# ---------------------------------------------------------------------------
# Criterion 4: five separate fields, and they disagree
# ---------------------------------------------------------------------------

def test_support_facts_has_exactly_the_five_named_fields():
    """Five fields, the five names, and no collapsing helper."""
    names = tuple(f.name for f in dataclasses.fields(domain.SupportFacts))
    assert names == domain.SUPPORT_FACT_NAMES
    assert len(names) == 5
    for forbidden in ("supported", "ok", "eligible", "admitted"):
        assert not hasattr(domain.SupportFacts, forbidden), forbidden


def test_the_five_facts_disagree_on_a_natively_qualified_candidate(inventory):
    """E4M3 R896 routed: producer/reader/route/native yes, served-validation no.

    A candidate whose five facts all agreed would prove nothing.  This one is
    qualified natively by a cell and still has no complete assignment through
    export plus served validation in this artifact scope, which is the shape of
    disagreement the ledger exists to be able to record.  (Dense until the
    v31 withdrawals; routed R1024 until contract v38 moved the routed pair's
    claim to R896 under the same cell ids.)
    """
    facts = _candidate(inventory, E4, 896, "routed_moe").support
    assert facts.disagree()
    assert facts.producer_legal.value is True
    assert facts.reader_supported.value is True
    assert facts.implemented_route.value is True
    assert facts.native_qualification.value is True
    assert facts.export_and_served_validation.value is False
    assert {f.name for f in facts.facts()} == set(domain.SUPPORT_FACT_NAMES)


def test_producer_legal_and_reader_supported_genuinely_diverge_on_the_control(
        monkeypatch):
    """The ledger can still say "the writer writes what no reader reads".

    Until the 2026-09-19 pin the E2M1 control witnessed this divergence for
    real: the producer wrote R128-R896 while the pinned reader declared
    R896-R896 only, so R256 was producer-legal and reader-unsupported --
    exactly the gap #560's full-domain widen existed to close, and its red
    receipts were this test's fixture.  The witness below is
    constructed: the reader range is narrowed for the duration of the test,
    and the two facts are asserted to move APART under it -- a ledger that
    collapsed them into one read would report the candidate as simply
    absent, which is the failure this test refuses.
    """
    real = domain._reader_range

    def narrowed(family):
        span = real(family)
        if span is None or family != E2:
            return span
        return (family_q256_bounds(E2)[1],) * 2  # R896 only

    monkeypatch.setattr(domain, "_reader_range", narrowed)
    lo, hi = family_q256_bounds(E2)
    assert (lo, hi) == (128, 896)
    facts = domain.support_facts(E2, 256, "dense", shapes=domain.GLM53_LINEAR_SHAPES)
    assert facts.producer_legal.value is True
    assert facts.reader_supported.value is False
    assert facts.disagree()
    # And the reverse direction still holds at the one readable rung.
    attested = domain.support_facts(
        E2, 896, "dense", shapes=domain.GLM53_LINEAR_SHAPES)
    assert attested.producer_legal.value is True
    assert attested.reader_supported.value is True


def test_every_fact_names_the_table_that_answered_it(inventory):
    """Principle 14: a fact is derived from a table, and says which one."""
    for family, rate in ((E4, 1024), (BF, 4096)):
        for fact in _candidate(inventory, family, rate, "dense").support.facts():
            assert fact.source, fact.name
            assert "tessera" in fact.source.lower(), (fact.name, fact.source)
            assert fact.detail, fact.name


# ---------------------------------------------------------------------------
# Native qualification is exact membership, and does not shrink the domain
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def native_qualification():
    return domain.native_qualification_set()


def test_attested_cells_rejects_a_malformed_v72_cell_id():
    fixture = Path(__file__).parent / "fixtures" / "tessera_runtime_contract_v72.json"
    payload = json.loads(fixture.read_bytes())
    cell = payload["lane_eligibility"]["cells"][0]
    assert cell["id"] in {row.cell_id for row in domain.attested_cells(payload)}
    cell["id"] = "wrong-cell-id"
    with pytest.raises(LaneEligibilityError, match="wrong-cell-id.*id must derive"):
        domain.attested_cells(payload)


def test_native_qualification_is_exactly_the_reviewed_primary_cells(native_qualification):
    """Project the reviewed pin's cells, not a second hand-maintained roster.

    The independently reviewed v56 answer carries finite census rungs AND
    rule-derived coverage. Inventory must project both, without assuming
    every legal neighbour is unqualified.
    """
    from prismaquant.tessera_runtime_contract import TESSERA_DEV_PIN_ANSWER

    cells = [cell for cell in TESSERA_DEV_PIN_ANSWER['cells']
             if cell[2] in domain.PRIMARY_FAMILIES]
    assert cells and all(cell[8] == 'device_qualified' for cell in cells)
    expected = {(cell[2], rate, cell[3]) for cell in cells
                for field in cell if isinstance(field, dict) and "covered_rungs_q256" in field
                for rate in set(cell[5]) | set(field["covered_rungs_q256"])}
    primary = {t for t in native_qualification if t[0] in domain.PRIMARY_FAMILIES}
    assert primary == expected
    assert (E2, 896, "routed_moe") in native_qualification
    assert (BF, 3585, "dense") not in primary


def test_the_native_set_does_not_shrink_the_legal_domain(rates, native_qualification):
    """The count is computed without the attestation and is unaffected by it.

    Natively qualified rates form a proper subset of the 5,634-element legal
    domain, whose walk never reads attestation. Widening the v39 cell roster
    does not change the wire grammar or collapse it to an attested-only menu.
    """
    qualified_rates = {
        (family, rate) for (family, rate, _s) in native_qualification
        if family in domain.PRIMARY_FAMILIES
    }
    total = sum(len(legal) for legal, _holes in rates.values())
    assert total == 1793 + 3841
    assert 0 < len(qualified_rates) < total
    for family, rate in qualified_rates:
        assert rate in rates[family][0]


def test_an_unattested_neighbour_of_an_attested_rung_is_still_producer_legal():
    """BF16 R3585 is just beyond the native rule but still producer-legal."""
    facts = domain.support_facts(BF, 3585, "dense")
    assert facts.producer_legal.value is True
    assert facts.reader_supported.value is True
    assert facts.native_qualification.value is False
    assert 3585 in domain.legal_rates(BF)[0]


def test_routed_moe_attestation_uses_its_own_runtime_image():
    """The routed cells serve on a different image than the dense ones.

    Asking with the contract's ``default_serve_image`` reports the routed E4
    cell unattested, which would read as an absence.  The ledger derives each
    cell's serving context from the cell, so the image difference is recorded
    rather than lost.
    """
    cells = domain.attested_cells()
    default = domain.packaged_contract_payload()["versions"]["default_serve_image"]
    routed = {c.runtime_image for c in cells if c.structure == "routed_moe"}
    dense = {c.runtime_image for c in cells if c.structure == "dense"}
    assert routed and dense
    assert default not in routed
    # Since contract v38 the dense scopes span the default image and the GLM
    # image, and the GLM image also carries routed cells: each cell keeps its
    # own image, so neither structure collapses onto the default.
    assert default in dense and len(dense) > 1
    e4_routed = {c.runtime_image for c in cells
                 if c.family == E4 and c.structure == "routed_moe"}
    assert e4_routed and default not in e4_routed


# ---------------------------------------------------------------------------
# Criterion 5: bytes, recomputed independently from components
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "family, rate, shape",
    [
        (BF, 1792, (2048, 4096)),
        (BF, 4096, (2048, 4096)),
        (BF, 3585, (4096, 12288)),
        (E4, 1024, (12288, 4096)),
        (E4, 2048, (4096, 2048)),
    ],
)
def test_byte_total_is_reproduced_from_first_principles(family, rate, shape):
    """Rebuild the total from the grammar, then compare -- never the reverse.

    Three quantities, each from its own source and none from the accountant
    under test: the body rate ``rate/256`` bits per weight (exact because every
    GLM column count is a whole number of 256-weight superblocks), the grid's
    ``code_bytes`` per table entry, and the table width ``L`` from the rung's
    own recipe.  A CHANNEL plane adds one fp16 per output row.
    """
    from prismaquant.tessera_formats import SUPERBLOCK_WEIGHTS

    spec = get_tessera_family(family)
    rows, columns = shape
    assert columns % SUPERBLOCK_WEIGHTS == 0
    width = int(tessera_wire_recipe(spec, rate).window_bits)

    body = rows * columns * rate // (256 * 8)
    table = spec.code_bytes * (1 << width)
    scale = 2 * rows                       # one fp16 per output channel
    expected = body + table + scale

    account = domain.byte_account(family, rate, shape)
    assert account.scale_plane == "channel"
    assert account.body_bytes == body
    assert account.table_bytes == table
    assert account.scale_bytes == scale
    assert account.descendant_bytes == 0   # a WINDOW body has no forest
    # The plane region is the three terms above.  Since #1609 the unit is
    # priced with its container side bytes too (the frame, the manifest,
    # priced at its widest ratio varint); those are the one term this rebuild
    # does not derive, and ``test_tessera_side_bytes`` measures them against
    # Tessera's own writer.  Here they are only required to be what the
    # accountant reports, priced once, and a few hundred bytes, not planes.
    side = account.alignment_and_header_bytes
    assert 0 < side < 2048
    assert account.total_bytes == expected + side


def test_components_sum_to_the_total_for_every_boundary_witness():
    """No component is silently dropped or double counted, at any witness."""
    for family in domain.PRIMARY_FAMILIES:
        for rate in domain.boundary_witnesses(family):
            for shape in domain.GLM53_LINEAR_SHAPES:
                account = domain.byte_account(family, rate, shape)
                assert sum(account.components().values()) == account.total_bytes


def test_rate_over_256_is_not_the_bits_per_parameter():
    """The headline trap, made a test.

    R1792/256 is 7.0.  The artifact is not 7.0 bits per weight, because the
    window table and the channel plane are real bytes the unit carries.
    """
    account = domain.byte_account(BF, 1792, (2048, 4096))
    assert account.exact_bits_per_weight > Fraction(1792, 256)
    assert account.table_bytes > 0 and account.scale_bytes > 0


def test_byte_account_agrees_with_the_shape_free_accountant():
    """Two PrismaQuant accountants, one answer.

    ``tessera_exact_bits_for_shape`` is the other consumer of the same
    breakdown; if this module's re-labelling of the planes had lost or
    duplicated a term, the two totals would part.
    """
    from prismaquant.tessera_footprint import tessera_exact_bits_for_shape

    for family, rate in ((BF, 1792), (BF, 4096), (E4, 1024)):
        for shape in domain.GLM53_LINEAR_SHAPES:
            account = domain.byte_account(family, rate, shape)
            other = tessera_exact_bits_for_shape(family, rate, shape)
            assert Fraction(account.total_bytes * 8) == other


@pytest.mark.parametrize("shape", [(2304, 5120), (5120, 2304)])
def test_dsv41_lut_byte_account(shape):
    baseline = domain.byte_account(E2, 896, shape)
    assert baseline.scale_plane == "lut16"
    for k, expected in ((16, 368640), (32, 184320), (64, 92160), (128, 46080), (256, 23040)):
        account = domain.byte_account(E2, 896, shape, scale_group_k=k)
        assert account.scale_bytes == expected
        assert account.body_bytes == baseline.body_bytes
        assert account.total_bytes == baseline.total_bytes - 368640 + expected
        assert account.total_bytes == sum(account.components().values())
        assert account.exact_bits_per_weight == Fraction(account.total_bytes * 8, 11_796_480)


@pytest.mark.parametrize("k,refusal", [
    (256, "does not divide columns"), (512, "unsupported LUT"), (True, "unsupported LUT"),
])
def test_lut_byte_account_refuses_invalid_rank_scale(k, refusal):
    with pytest.raises(TesseraFormatError, match=refusal):
        domain.byte_account(E2, 896, (5120, 1152), scale_group_k=k)


# ---------------------------------------------------------------------------
# Criterion 6: pin drift
# ---------------------------------------------------------------------------

def test_live_pins_match_the_frozen_pins_today():
    report = domain.pin_drift()
    assert report["matches"] is True, report["differences"]
    assert report["differences"] == {}
    # The contract the producer actually packages is the reviewed one.
    live = domain.live_pins()
    assert (live.producer_installed_contract_sha256
            == live.serving_runtime_pinned_contract_sha256)


def test_the_spec_named_study_producer_is_documentary_only():
    """It is reported, and it is not one of the comparable fields.

    ``d403cc5a`` appears nowhere in PrismaQuant's source and is 25 commits
    after the reader pin, so putting it in the comparable block would make the
    drift report fire on every run against a value no code reads.
    """
    assert domain.SPEC_NAMED_STUDY_PRODUCER not in domain.FROZEN_PINS.as_dict().values()
    assert domain.pin_drift()["spec_named_study_producer"] == (
        domain.SPEC_NAMED_STUDY_PRODUCER)


def test_a_moved_reader_pin_produces_a_diff_report_not_a_silent_answer(monkeypatch):
    """Move the pin the code reads; the report names the field and both values."""
    moved = "0" * 40
    monkeypatch.setattr(
        "prismaquant.tessera_runtime_contract.TESSERA_DEV_PIN_COMMIT", moved)
    report = domain.pin_drift()
    assert report["matches"] is False
    assert "reader_dev_pin_commit" in report["differences"]
    assert report["differences"]["reader_dev_pin_commit"] == {
        "frozen": domain.FROZEN_PINS.reader_dev_pin_commit, "live": moved,
    }
    assert "PIN DRIFT" in report["verdict"]
    assert "reader_dev_pin_commit" in report["verdict"]


def test_a_moved_producer_digest_produces_a_diff_report(monkeypatch):
    """The producer leg drifts independently of the two tracked literals."""
    moved = "f" * 64
    monkeypatch.setattr(
        "prismaquant.tessera_serving_runtime_pin.installed_tessera_contract_sha256",
        lambda: moved)
    report = domain.pin_drift()
    assert report["matches"] is False
    assert set(report["differences"]) == {"producer_installed_contract_sha256"}
    assert report["differences"]["producer_installed_contract_sha256"]["live"] == moved


def test_the_inventory_carries_its_drift_report(monkeypatch):
    """A drifted build reports the drift inside the inventory it returns."""
    moved = "1" * 40
    monkeypatch.setattr(
        "prismaquant.tessera_runtime_contract.TESSERA_DEV_PIN_COMMIT", moved)
    inventory = domain.build_inventory(
        (E4,), shapes=domain.GLM53_LINEAR_SHAPES[:1], structures=("dense",))
    assert inventory["pin_drift"]["matches"] is False
    assert inventory["pins"]["reader_dev_pin_commit"] == moved
    # And the report puts the drift before the counts, where it cannot be missed.
    text = domain.format_report(inventory)
    assert text.index("PIN DRIFT") < text.index("Legal rate domain")


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------

def test_main_prints_the_counts_and_the_audit_verdict(capsys, monkeypatch, inventory):
    monkeypatch.setattr(domain, "build_inventory", lambda: inventory)
    assert domain.main() == 0
    text = capsys.readouterr().out
    assert "count 1793" in text
    assert "count 3841" in text
    assert "derived 1793 vs audited 1793 -- agrees" in text
    assert "derived 3841 vs audited 3841 -- agrees" in text
    assert text.index("Pin drift") < text.index("Legal rate domain")


@pytest.fixture(scope="module")
def build_inventory(domain_walks):
    return functools.cache(lambda: domain_walks(domain.build_inventory))


def _clone_inventory(source: dict[str, object]) -> dict[str, object]:
    """Return an owned copy of mutable inventory containers without rewalking frozen rows."""
    cloned: dict[str, object] = {}
    for key, value in source.items():
        if key == "families":
            cloned[key] = {
                name: dataclasses.replace(
                    entry,
                    holes=dict(entry.holes),
                    candidates_by_structure=dict(entry.candidates_by_structure),
                )
                for name, entry in value.items()
            }
        elif key == "attested_cells":
            cloned[key] = [
                {**row, "requires_serve_flags": list(row["requires_serve_flags"])}
                for row in value
            ]
        else:
            cloned[key] = deepcopy(value)
    return cloned


@pytest.fixture
def inventory(build_inventory):
    return _clone_inventory(build_inventory())


def _candidate(inventory, family, rate, structure):
    for candidate in inventory["families"][family].candidates_by_structure[structure]:
        if candidate.rate_q256 == rate:
            return candidate
    raise AssertionError(f"{family}_R{rate} on {structure} is not in the ledger")


# ---------------------------------------------------------------------------
# The provider work package C consumes
# ---------------------------------------------------------------------------

def test_rate_domain_has_the_pinned_three_fields_in_order():
    """The interface package C declares: family, rates, transition_rates."""
    names = tuple(f.name for f in dataclasses.fields(domain.RateDomain))
    assert names == ("family", "rates", "transition_rates")


def test_the_provider_type_is_package_c_s_own_class():
    """One definition, not two that happen to agree.

    The field-order test above passed while there were two classes; this is
    what makes it impossible for them to drift apart again.
    """
    assert domain.RateDomain is population.RateDomain


@pytest.fixture(scope="module")
def public_domains(domain_walks):
    """Derive each public result once; consumers own mutable payload dicts."""
    results = {}

    def get(family):
        if family not in results:
            # Both public entry points run independently, not from each other's
            # stored answer. RateDomain and its tuple members are immutable.
            results[family] = (domain_walks(domain.legal_rate_domain, family),
                               domain_walks(domain.rate_domain_payload, family))
        provided, payload = results[family]
        return provided, dict(payload)

    return get


@pytest.mark.parametrize("family, count", [(E4, 1793), (BF, 3841)])
def test_provider_returns_the_full_sorted_unique_domain(family, count, public_domains):
    provided, _payload = public_domains(family)
    assert provided.family == family
    assert len(provided.rates) == count
    assert tuple(sorted(set(provided.rates))) == provided.rates
    assert set(provided.transition_rates) <= set(provided.rates)


@pytest.mark.parametrize(
    "bad",
    [
        {"family": E4, "rates": (), "transition_rates": ()},
        {"family": E4, "rates": (512, 256), "transition_rates": ()},
        {"family": E4, "rates": (256, 256), "transition_rates": ()},
        {"family": E4, "rates": (256, 512), "transition_rates": (257,)},
    ],
)
def test_rate_domain_refuses_the_same_inputs_package_c_refuses(bad):
    """Empty, unsorted, duplicated, and a transition outside the domain.

    The concrete type is named rather than ``Exception``: these refusals moved
    from ``TesseraFormatError`` to package C's error when the two classes were
    merged, and a bare ``Exception`` would have let that pass unremarked.
    """
    with pytest.raises(population.PopulationSelectionError):
        domain.RateDomain(**bad)


def test_rate_domain_refuses_a_payload_whose_arrays_arrived_as_lists(public_domains):
    """A JSON round trip hands back lists; an unequal domain is not a domain.

    ``rate_domain_payload`` produces tuples, so this only fires on a domain
    rebuilt from a document -- which is exactly where a silent inequality
    would be hardest to see.
    """
    _provided, payload = public_domains(E4)
    payload["rates"] = list(payload["rates"])
    with pytest.raises(population.PopulationSelectionError):
        domain.RateDomain(**payload)

@pytest.fixture(scope="module")
def resolved_transitions(domain_walks):
    """Share immutable results of the real resolver's default-rate path."""
    return functools.cache(lambda family: domain_walks(domain.resolver_transitions, family))


def test_a_transition_names_the_first_rate_of_the_new_regime(resolved_transitions):
    """Pinned convention 1, checked against the resolver on both sides.

    R3585 is a transition and R3584 is not one *for the table width*: 3584/256
    is exactly 14 so it still belongs to the 14-bit regime.  R3584 is
    nonetheless a transition here, for the independent reason that the
    schedule becomes uniform at every 256-multiple -- two different regime
    changes that happen to be adjacent, and the ledger records both causes.
    """
    transitions = set(resolved_transitions(BF))
    assert {3585, 3841} <= transitions
    assert domain.table_width_bits(BF, 3584) == 14
    assert domain.table_width_bits(BF, 3585) == 15
    width_steps = {rate for rate, _w in domain.table_width_transitions(BF)}
    assert 3584 not in width_steps and 3840 not in width_steps
    assert {3585, 3841} <= width_steps


@pytest.mark.parametrize("family", [E4, BF])
def test_every_256_multiple_above_the_endpoint_is_a_resolver_transition(
        family, resolved_transitions):
    """Pinned convention 2: the resolver DOES change at every 256-multiple.

    At ``R = 256k`` over a column count divisible by 256 the Bresenham
    schedule is uniform at per-column rate ``k``; at ``256k + 1`` it is the
    mixed ``{k, k+1}`` walk.  Those are different schedules, so both rates
    open a new regime and both are reported -- otherwise package C would draw
    them as ordinary interior rates and their neighbours would never become
    mandatory.
    """
    lo, hi = family_q256_bounds(family)
    transitions = set(resolved_transitions(family))
    expected = {r for r in range(lo, hi + 1) if r % 256 == 0 and r != lo}
    expected |= {r for r in range(lo, hi + 1) if r % 256 == 1 and r != lo}
    assert transitions == expected
    assert lo not in transitions, "the domain's first rate has no predecessor"


@pytest.mark.parametrize(
    "rate, uniform", [(1792, True), (1793, False), (1024, True), (1025, False)])
def test_the_schedule_signature_is_what_makes_a_256_multiple_a_transition(
    rate, uniform,
):
    """The cause, not the symptom: one distinct column rate versus two."""
    signature = domain.schedule_signature(E4, rate)
    per_shape = signature[-1]
    for _columns, distinct in per_shape:
        assert (len(distinct) == 1) is uniform, (rate, distinct)


def test_boundary_witnesses_take_the_previous_legal_neighbour(public_domains):
    """Not ``rate - 1``: the previous rate in the sorted legal domain."""
    provided, _payload = public_domains(BF)
    witnesses = set(domain.boundary_witnesses(BF, provided.rates))
    assert {provided.rates[0], provided.rates[-1]} <= witnesses
    assert {3584, 3585, 3840, 3841} <= witnesses


def test_rate_domain_payload_constructs_the_dataclass(public_domains):
    provided, payload = public_domains(E4)
    assert set(payload) == {"family", "rates", "transition_rates"}
    rebuilt = domain.RateDomain(**payload)
    assert rebuilt == provided


def test_payload_satisfies_package_c(public_domains):
    """The real compatibility check: both packages are on one branch.

    The ``importorskip`` this used to open with dated from when work package C
    lived on its own branch.  C is here, so the guard could only hide a real
    break, and it is now a plain import at the top of the file.
    """
    for family in domain.PRIMARY_FAMILIES:
        provided, payload = public_domains(family)
        theirs = population.RateDomain(**payload)
        assert theirs.rates == provided.rates
        mandatory = population.mandatory_rates(theirs)
        assert {3584, 3585} <= set(mandatory) or family == E4


@pytest.mark.parametrize(
    "family, rate, body, plane",
    [(BF, 4096, "window", "channel"), (E4, 1024, "window", "channel"),
     (E2, 896, "tcq", "lut16")],
)
def test_recipe_labels_come_through_the_canonicalisers(family, rate, body, plane):
    """Regression: the wire's body and plane are enums, not printable strings.

    ``WireRecipe.body`` and ``.scale_plane`` are not guaranteed to arrive as
    enum members, so formatting them with ``str()`` read ``2`` for the CHANNEL
    plane and labelled a WINDOW rung "TCQ body over a 2 scale plane" -- a
    caught-by-PB failure of the R4096 flag test.  Both go through Tessera's
    ``BodyKind`` and the tree's ``scale_plane_name`` now, and a TCQ family is
    in the table so the WINDOW branch cannot be right by accident.
    """
    facts = domain.support_facts(family, rate, "dense")
    candidate = domain._candidate(
        get_tessera_family(family), rate, "dense", facts)
    assert candidate.body_kind == body
    assert candidate.scale_plane == plane
    assert candidate.representation == (
        f"{body.upper()} body over a {plane.upper()} scale plane")
    # The byte accountant resolves the same wire from the same recipe.
    account = domain.byte_account(family, rate, (2048, 4096))
    assert account.body_kind == body
    assert account.scale_plane == plane


# ---------------------------------------------------------------------------
# Which Tessera source state the numbers came from
# ---------------------------------------------------------------------------

def test_the_importable_tessera_is_a_pin_and_not_the_working_checkout():
    """The installed exporter must match a source state with a completed domain audit."""
    state = domain.tessera_source_state()
    assert state["state"] is not None, state["verdict"]
    assert state["is_a_pin"], state["verdict"]
    assert state["state"] in domain.TESSERA_EQUIVALENT_SOURCE_STATES
    assert state["commit"] in {
        domain.TESSERA_SOURCE_STATES[name]["commit"]
        for name in domain.TESSERA_EQUIVALENT_SOURCE_STATES
    }
    # The unpinned working checkout is a state this module knows about and
    # rejects, not one it fails to recognise.
    assert (state["export_sha256"]
            != domain.TESSERA_SOURCE_STATES
            ["unpinned-working-checkout-a9eb572e"]["export.py"])
    assert state["wire_recipes_sha256"] == domain.TESSERA_SOURCE_STATES[state["state"]].get("wire_recipes.py")


def test_wire_recipes_change_unrecognises_source_state(monkeypatch):
    real_digest = domain._file_digest
    monkeypatch.setattr(
        domain,
        "_file_digest",
        lambda path: ("0" * 64 if str(path).endswith("wire_recipes.py") else real_digest(path)),
    )
    state = domain.tessera_source_state()
    assert state["state"] is None and not state["is_a_pin"]


def test_the_rate_grammar_is_the_same_bytes_at_every_state():
    """The domain endpoints do not depend on which Tessera state is imported.

    ``grammar.py`` carries the rate-range refusal and the whole-unit-quota
    refusal -- the two rules that decide where the legal roster starts and
    stops.  Its bytes are one of the audited states in
    ``TESSERA_GRAMMAR_DIGESTS`` (the v31 pin's delta is memoization plus a
    verdict-identical membership fast-path, carried unchanged through the
    2026-09-19 v32 re-pin), so the roster is not a function of the state.
    The behavioural half of that claim is carried one test up -- the audit
    walk re-derives the frozen counts through the importable grammar, and
    its pass is what makes the digest move a re-transcription.  This test
    pins the other half: asserted against the bytes actually imported, so
    a box with any third grammar answers UNRECOGNISED here rather than
    quietly re-deriving, and this stays a derived fact rather than a claim
    carried in a comment.
    """
    state = domain.tessera_source_state()
    assert state["grammar_sha256"] in domain.TESSERA_GRAMMAR_DIGESTS
    assert state["grammar_matches_every_state"]


def test_the_two_pins_produce_the_same_wire_for_the_primary_families(rates):
    """Reader pin and frozen study producer are one answer for E4/BF16.

    The brief names ``d403cc5a`` as the frozen producer and ``387eda36`` as the
    reader, and warns that a producer fix exists in the former and not the
    latter.  For *this* inventory the two are the same source: the wire the two
    primary families resolve is decided by ``_window_bits_for``, ``wire_recipe``,
    the WINDOW raw-rate cap and the ``*_WINDOW_BITS`` constants, all of which
    are byte-identical between the pins, over a byte-identical ``grammar.py``
    and a byte-identical packaged contract.  What separates the two files is
    the additive ``ScalePlaneKind.MX`` plane, which is a third plane kind no
    ``WINDOW``-over-``CHANNEL`` rung reaches.

    The test pins the claim to the plane kind actually resolved, so that a
    future family routed onto MX cannot inherit this equivalence silently.
    (The equivalence is an ``export.py`` fact: at the 2026-09-19 pin the
    pin's ``grammar.py`` is the memoised ``9ae1f824…``, not the frozen
    states' ``f2545274…`` -- one acceptance predicate, re-derived equal by
    the audit walk -- so it is ``export.py`` that carries this identity.
    The union-head state ``reader-pin-cc739a55`` joins the equivalence as
    of the same re-pin: its ``export.py`` moved by docstrings only, so the
    wire bytes are the same and the equivalence claim survives verbatim.)
    """
    for family, (legal, _) in rates.items():
        for rate in (legal[0], legal[len(legal) // 2], legal[-1]):
            account = domain.byte_account(family, rate, (2048, 4096))
            assert account.body_kind == "window"
            assert account.scale_plane == "channel"


def test_the_report_names_the_source_state_the_numbers_came_from(inventory):
    """A reader of the report can tell which Tessera bytes produced the counts."""
    state = inventory["tessera_source_state"]
    assert state["state"] in domain.TESSERA_EQUIVALENT_SOURCE_STATES
    report = domain.format_report(inventory)
    assert "Tessera source state:" in report
    assert state["export_sha256"] in report
    # It is printed with the pins, before the counts it qualifies.
    assert report.index("Tessera source state:") < report.index(
        "Legal rate domain:")


def test_native_walk_captures_once_and_refreshes_on_the_next_walk(monkeypatch, tmp_path):
    from prismaquant import tessera_runtime_contract as runtime

    cells = domain.attested_cells()
    witnesses = tuple(
        next(cell for cell in cells
             if (cell.family, cell.rate_q256, cell.structure) == triple)
        for triple in ((E4, 896, "routed_moe"), (BF, 1024, "dense"))
    )
    monkeypatch.setattr(domain, "attested_cells", lambda payload=None: witnesses)
    capture = runtime.installed_runtime_snapshot
    reads = []

    def counted():
        reads.append(1)
        return capture()

    monkeypatch.setattr(runtime, "installed_runtime_snapshot", counted)
    assert domain.native_qualification_set() == frozenset({
        (E4, 896, "routed_moe"), (BF, 1024, "dense"),
    })
    assert len(reads) == 1

    changed = json.loads(runtime.contract_path().read_bytes())
    changed["contract_version"] += 1
    path = tmp_path / "runtime_contract.json"
    path.write_text(json.dumps(changed))
    monkeypatch.setattr(runtime, "contract_path", lambda: path)
    assert domain.native_qualification_set() == frozenset()
    assert len(reads) == 2


def test_native_walk_keeps_capture_failure_closed(monkeypatch):
    from prismaquant import tessera_runtime_contract as runtime

    witness = next(cell for cell in domain.attested_cells()
                   if cell.family == E4 and cell.rate_q256 == 896)
    monkeypatch.setattr(domain, "attested_cells", lambda payload=None: (witness,))

    def unreadable():
        raise OSError("contract unavailable")

    monkeypatch.setattr(runtime, "installed_runtime_snapshot", unreadable)
    assert domain.native_qualification_set() == frozenset()


def test_clone_inventory_matches_source_and_isolates_mutable_containers(build_inventory):
    source = build_inventory()
    cloned = _clone_inventory(source)
    assert cloned == source
    assert cloned is not source
    assert cloned["attested_cells"] is not source["attested_cells"]
    if cloned["attested_cells"]:
        cloned["attested_cells"][0]["requires_serve_flags"].append("MUTATED")
        assert "MUTATED" not in source["attested_cells"][0]["requires_serve_flags"]
