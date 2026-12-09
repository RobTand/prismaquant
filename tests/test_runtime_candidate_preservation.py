"""Runtime search must receive alternatives before byte/loss pruning."""

from __future__ import annotations
import hashlib
import itertools

import pytest

from prismaquant import allocator_candidates as ac
from prismaquant import tessera_runtime_contract as trc
from prismaquant.allocator_solver import Candidate
from prismaquant.allocator_solver import (
    FormatRankUnknown,
    promote_serving_units,
    promote_fused,
)
from prismaquant.model_profiles import DefaultProfile
from prismaquant.tessera_formats import format_promotion_class


def _candidate(index, size, loss):
    return Candidate(f"TESSERA_E4M3_K1_R{256 + index}", size / 100,
                     size, loss)


@pytest.mark.parametrize("precision", [None, 0.1])
def test_runtime_mode_retains_byte_loss_dominated_routes(precision):
    rows = [_candidate(0, 100, 1.0), _candidate(1, 100, 2.0),
            _candidate(2, 110, 3.0)]
    stats = {"linear": {"n_params": 800}}
    original = {"linear": rows}
    assert len(ac.reduce_continuous_menu(original, stats)["linear"]) == 1
    report = {}
    result = ac.reduce_continuous_menu(
        original, stats, bit_precision=precision, report=report,
        preserve_runtime_frontier=True)
    # Any of these recipes can be the fastest measured route. No latency
    # measurement has reached the reducer, so it cannot discard one.
    assert result["linear"] == rows
    assert report["runtime_frontier_preserved"] is True


def _licence():
    path = trc.contract_path()
    return trc.read_tessera_contract(str(path), hashlib.sha256(path.read_bytes()).hexdigest(),
                        "runtime-preservation-test").fused_module


def test_runtime_group_fold_preserves_every_coherent_combination():
    members = ["q", "k"]
    rows = {name: [_candidate(0, 100, 1.0), _candidate(1, 100, 2.0)]
            for name in members}
    ordinary = ac.tessera_group_composites(
        members, rows, 1600, licence=_licence())
    assert len(ordinary) == 1
    report = {}
    options = ac.tessera_group_composites(
        members, rows, 1600, licence=_licence(), report=report,
        preserve_runtime_frontier=True)
    expected = {tuple(c.fmt for c in pair)
                for pair in itertools.product(*(rows[m] for m in members))}
    assert {tuple(c.member_formats[m] for m in members) for c in options} == expected
    assert len(options) == 4


def test_runtime_group_fold_refuses_cap_instead_of_dropping_alternatives(monkeypatch):
    monkeypatch.setattr(ac, "_GROUP_FOLD_MAX_PAIRS", 3)
    rows = {name: [_candidate(0, 100, 1.0), _candidate(1, 100, 2.0)]
            for name in ("q", "k")}
    with pytest.raises(AssertionError, match="guard"):
        ac.tessera_group_composites(
            list(rows), rows, 1600, licence=_licence(),
            preserve_runtime_frontier=True)


def test_runtime_aggregation_has_one_option_per_expanded_operator(monkeypatch):
    from types import SimpleNamespace
    from prismaquant import format_registry as fr, tessera_menu

    monkeypatch.setattr(tessera_menu, "fused_module_licence", _licence)
    members = ["layer.q_proj", "layer.k_proj"]
    rows = {name: [_candidate(0, 100, 1.0), _candidate(1, 100, 2.0)]
            for name in members}
    stats = {name: {"n_params": 800, "in_features": 20,
                    "out_features": 40, "h_trace": 1.0} for name in members}
    costs = {name: {c.fmt: {"predicted_dloss": c.predicted_dloss}
                   for c in options} for name, options in rows.items()}
    specs = [fr.get_format(c.fmt) for c in rows[members[0]]]
    profile = SimpleNamespace(fused_sibling_group=lambda name: "layer.qkv")
    grouped_stats, _, grouped = ac.aggregate_fused_siblings(
        stats, costs, specs, rows, profile, preserve_runtime_frontier=True)
    unit, options = next(iter(grouped.items()))
    recipes = [tuple(sorted(ac.expand_fused_sibling_assignment(
        {unit: candidate.fmt}, grouped_stats).items())) for candidate in options]
    # A uniform per-name choice and its composite twin execute the same
    # operator. Retaining both makes final runtime re-binding ambiguous.
    assert len(recipes) == len(set(recipes)) == 4


def test_the_uncalled_flashinfer_wrapper_stays_deleted():
    assert not hasattr(ac, "_flashinfer_kernel_accepts")


# --- Moved from tests/test_promotion_rank_refusal.py (#6031). ---
# Promotion refuses a format it cannot rank, and says what is missing.
#
# ``format_rank`` is a dense ordinal over *this run's* menu, and promotion's only
# question is which member of a serving unit carries the most expensive format.
# Handed a format outside that menu, the ``max(..., key=format_rank[fmt])`` in
# ``_promote_group_components`` raised a bare ``KeyError: '<fmt>'`` -- which reads
# as a corrupt DP assignment when what it means is that the rank table does not
# cover the assignment (#129).
#
# It is a latent gap rather than a live crash: on the production path every
# assignable format is drawn from the same menu that built the rank, so the
# question always has an answer today. The reason to fix it anyway is that the
# diagnostic is what a future candidate source -- one pricing a format from its
# candidate bytes rather than from a ``FormatSpec`` -- would land on, and a bare
# KeyError sends the reader to the wrong system.

RANK = {"NVFP4": 0, "FP8_DYNAMIC": 1, "BF16": 2}
PROFILE = DefaultProfile()

#: q/k/v are one fused module under the default profile, so these two names are
#: one serving unit and promotion must choose between their formats.
FUSED = ("model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.k_proj")


def test_an_unranked_format_refuses_and_names_what_is_missing():
    assignment = {FUSED[0]: "NVFP4", FUSED[1]: "FUTURE_FMT_X"}

    with pytest.raises(FormatRankUnknown) as exc:
        promote_serving_units(assignment, RANK, profile=PROFILE)

    msg = str(exc.value)
    # The four things a reader needs to act.
    assert "'FUTURE_FMT_X'" in msg, msg                       # which format
    assert "self_attn.q_proj" in msg, msg                     # which unit
    assert "2 members" in msg, msg
    assert "_promote_group_components max-choice" in msg, msg  # where it fired
    assert "['NVFP4', 'FP8_DYNAMIC', 'BF16']" in msg, msg      # the menu, in order
    assert "exact serialized rate" in msg, msg                 # what would fix it
    # And it must not offer to guess.
    assert "will not invent" in msg, msg
    # Subclassing matters: callers already write ``except KeyError``.
    assert isinstance(exc.value, KeyError)
    # ``KeyError.__str__`` reprs its argument, so a multi-line diagnostic
    # would otherwise arrive as one backslash-escaped blob.
    assert "\n" in msg, "the diagnostic must survive as multiple lines"
    assert not msg.startswith("'"), msg
    assert "\\n" not in msg, msg


def test_the_legacy_repass_refuses_too_when_reached_directly():
    """``promote_fused``'s own rank list was a bare lookup.

    It is shadowed on the normal path -- ``promote_serving_units`` raises at
    the max-choice first -- so this pins the site rather than a live bug. The
    point is that no bare ``format_rank[...]`` is left on a name that came out
    of an assignment, because the next caller to arrive by another path is
    exactly how the original defect would come back.
    """
    import prismaquant.allocator_solver as solver

    assignment = {FUSED[0]: "NVFP4", FUSED[1]: "FUTURE_FMT_X"}
    # Neutralise the component pass so the legacy repass is the first to look.
    original = solver._promote_group_components
    solver._promote_group_components = lambda a, *args, **kw: dict(a)
    try:
        with pytest.raises(FormatRankUnknown) as exc:
            promote_fused(assignment, RANK, profile=PROFILE)
    finally:
        solver._promote_group_components = original
    assert "promote_fused legacy repass" in str(exc.value)


def test_a_single_member_unit_with_an_unranked_format_still_passes_through():
    """Not an over-correction: a component of one asks no ranking question.

    ``_promote_group_components`` skips components below two members, so a lone
    Linear carrying an unranked format has nothing to be promoted against. That
    was true before and stays true -- the fix names a missing answer, it does
    not invent a requirement.
    """
    assignment = {"model.layers.0.mlp.down_proj": "FUTURE_FMT_X"}

    out = promote_serving_units(assignment, RANK, profile=PROFILE)

    assert out == assignment


def test_a_fully_ranked_assignment_promotes_exactly_as_before():
    """The regression guard: the refusal must not change any real decision."""
    assignment = {FUSED[0]: "NVFP4", FUSED[1]: "BF16"}

    out = promote_serving_units(assignment, RANK, profile=PROFILE)

    assert out == {FUSED[0]: "BF16", FUSED[1]: "BF16"}, out


# --- Moved from tests/test_promote_fused_licence.py (#6031). ---
# ``promote_fused`` threads the rung licence instead of collapsing it.
#
# Issue #169. ``allocator_solver.promote_fused`` forwarded to
# ``promote_serving_units`` without ``fused_licence``, and its legacy per-group
# repass then asserted it "cannot write" -- reasoning that was true before #140
# (a connected component is a superset of each group it contains, so every
# group is already uniform) and is false after it (a licensed fused group is
# legitimately NOT uniform). On a licensed assignment the repass either
# collapsed every member to ``max(ranks)`` -- silently discarding exactly the
# per-member rungs #140 exists to preserve -- or tripped the post-check with
# "siblings have mixed formats after promotion", blaming a LEGAL licensed
# assignment for being unservable.
#
# So, with the pinned contract licensing ``q256: per_member``, a fused group
# of Tessera rungs driven through ``promote_fused`` keeps its per-member rates;
# with ``q256: shared`` -- or no licence at all -- it lands on one rung. The
# licences below are constructed, not read off the installed contract: what is
# pinned is the rule (the ``q256`` word decides), not today's field roster.

_LO, _HI = "TESSERA_E2M1_K2_R512", "TESSERA_E2M1_K2_R896"


def _rank():
    return {_LO: 0, _HI: 1}


def _constructed_licence(q256):
    """The pinned contract's ``fused_module`` block, as the solver reads it."""
    from prismaquant.tessera_runtime_contract import (
        FUSED_MODULE_SCHEMA,
        FusedModuleLicence,
    )

    return FusedModuleLicence(
        schema=FUSED_MODULE_SCHEMA,
        fields={"q256": q256},
        sidecar_q256="int_or_per_role_list",
        mixed_rung_receipt=False,
    )


class _FusedProfile:
    """q/k/v form one fused serving unit; nothing is a packed expert."""

    def fused_sibling_group(self, name: str) -> str | None:
        if name.rsplit(".", 1)[-1] in ("q_proj", "k_proj", "v_proj"):
            return "blk.qkv"
        return None

    def packed_expert_format_group(self, name: str) -> str | None:
        return None


_FUSED_MEMBERS = ("blk.q_proj", "blk.k_proj", "blk.v_proj")


def _mixed_assignment():
    return {_FUSED_MEMBERS[0]: _LO, _FUSED_MEMBERS[1]: _HI,
            _FUSED_MEMBERS[2]: _LO}


def test_promote_fused_keeps_per_member_rates_under_a_per_member_licence():
    """The #169 arm: the licensed path preserves what the repass collapsed."""
    assignment = _mixed_assignment()
    legal = {m: set(_rank()) for m in _FUSED_MEMBERS}
    out = promote_fused(
        dict(assignment), _rank(), profile=_FusedProfile(),
        legal_formats=legal, fused_licence=_constructed_licence("per_member"))
    assert out == assignment
    assert {format_promotion_class(f) for f in out.values()} == {
        "TESSERA_E2M1_K2"}
    assert len(set(out.values())) == 2, out


def test_promote_fused_collapses_without_a_per_member_licence():
    """A re-tightened contract -- or none at all -- is one rung per group."""
    for licence in (_constructed_licence("shared"), None):
        assignment = _mixed_assignment()
        legal = {m: set(_rank()) for m in _FUSED_MEMBERS}
        out = promote_fused(
            dict(assignment), _rank(), profile=_FusedProfile(),
            legal_formats=legal, fused_licence=licence)
        assert set(out.values()) == {_HI}, (licence, out)
