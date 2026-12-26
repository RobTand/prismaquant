"""A format name does not identify the serving route of every model unit."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, replace
import prismaquant.allocator_candidates as ac
from prismaquant.allocator_solver import Candidate
from prismaquant.lane_eligibility import ServingContext
from prismaquant.serving_profiles import ResolvedServingLane


_FORMAT = "NVFP4"
_PROFILE = "fixture_sm121"


@dataclass(frozen=True)
class _Context:
    """The public context protocol, without requiring the new class to import."""

    platform: str = "sm_121"
    structure: str = "dense"
    residency: str = "resident"
    runtime_image: str = "example/vllm@sha256:" + "a" * 64
    execution_mode: str = "eager"

    def key(self) -> tuple[str, ...]:
        return (
            self.platform,
            self.structure,
            self.residency,
            self.runtime_image,
            self.execution_mode,
        )

    def as_dict(self) -> dict[str, str]:
        return asdict(self)


def _contexts():
    # Equal contexts are separate objects; caching by object identity would
    # make a full model repeat its contract lookup for every Linear.
    return {
        "unit.a": _Context(),
        "unit.b": _Context(),
        "unit.c": _Context(structure="routed_moe"),
    }


def _lane(structure: str) -> ResolvedServingLane:
    return ResolvedServingLane(
        lane_id=f"fixture-{structure}",
        format=_FORMAT,
        activation_contract="W4A4",
        fallback_route=f"native-{structure}",
        fused_mid_m_backed=False,
        fused_mid_m_rungs=(),
        fused_mid_m_range=None,
        runtime_version="test-runtime",
        rungs_source="test-contract",
        route_status="backed",
        route_status_source=f"test-contract:{structure}",
    )


def _record_resolver(monkeypatch):
    calls = []
    lanes = {structure: _lane(structure) for structure in ("dense", "routed_moe")}

    def resolve(profile, fmt, *, serving_context=None, **kwargs):
        assert profile == _PROFILE
        assert fmt == _FORMAT
        assert serving_context is not None, "unit serving context was discarded"
        calls.append(serving_context.key())
        return lanes[serving_context.structure]

    monkeypatch.setattr(ac, "serving_lane_route", resolve)
    return calls, lanes


def test_expanded_selection_resolves_and_caches_routes_by_explicit_unit_context(monkeypatch):
    contexts = _contexts()
    calls, lanes = _record_resolver(monkeypatch)
    assignment = dict.fromkeys(contexts, _FORMAT)

    report = ac.selection_serving_lane_provenance(
        assignment, candidates=None, target_profile=_PROFILE,
        context_by_unit=contexts,
    )

    assert set(report["by_unit"]) == set(assignment)
    for name, context in contexts.items():
        row = report["by_unit"][name]
        assert row["format"] == _FORMAT
        assert row["route"] == lanes[context.structure].as_dict()
    assert Counter(calls) == Counter({context.key(): 1 for context in contexts.values()})
    assert report["by_format"][_FORMAT]["units"] == len(assignment)
    assert report["by_format"][_FORMAT]["route"] is None
    assert report["route_status_counts"] == {"backed": len(assignment)}


def test_allocator_keeps_activation_and_graph_contexts_in_distinct_cache_entries(monkeypatch):
    target = asdict(_Context())
    contexts = {
        "unit.a": ServingContext(**target, activation_contract="full_replay"),
        "unit.b": ServingContext(**target, graph_mode="full_replay"),
    }

    def resolve(profile, fmt, *, serving_context, **kwargs):
        return replace(_lane("dense"), serving_context=serving_context)

    monkeypatch.setattr(ac, "serving_lane_route", resolve)
    report = ac.selection_serving_lane_provenance(
        dict.fromkeys(contexts, _FORMAT), candidates=None, target_profile=_PROFILE,
        context_by_unit=contexts)
    assert {name: row["route"]["serving_context"] for name, row in report["by_unit"].items()} == {
        name: context.as_dict() for name, context in contexts.items()}


def test_selected_candidate_routes_survive_conflicting_same_format_provenance(monkeypatch):
    contexts = _contexts()
    assignment = dict.fromkeys(contexts, _FORMAT)
    lanes = {name: _lane(context.structure) for name, context in contexts.items()}
    candidates = {
        name: [Candidate(
            fmt=_FORMAT,
            bits_per_param=4.0,
            memory_bytes=32768,
            predicted_dloss=2e-4,
            activation_pricing="measured_output_mse",
            serving_lane=lanes[name],
        )]
        for name in assignment
    }

    def reject_reresolution(*args, **kwargs):
        raise AssertionError("the selected candidate already carries its priced route")

    monkeypatch.setattr(ac, "serving_lane_route", reject_reresolution)
    report = ac.selection_serving_lane_provenance(
        assignment, candidates=candidates, target_profile=_PROFILE,
        context_by_unit=contexts,
    )

    assert set(report["by_unit"]) == set(assignment)
    for name in assignment:
        assert report["by_unit"][name]["format"] == _FORMAT
        assert report["by_unit"][name]["route"] == lanes[name].as_dict()
    # A single summary route would falsely attest every selected unit against
    # whichever context sorted first. The individual routes remain available.
    assert report["by_format"][_FORMAT]["route"] is None
    assert report["by_format"][_FORMAT]["units"] == len(assignment)
    assert report["activation_pricing_branches"] == {"measured_output_mse": len(assignment)}
