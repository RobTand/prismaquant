import hashlib
import itertools
import json
import pickle
import sys

import torch
from safetensors.torch import save_file

from prismaquant import allocator, format_registry, rate_surface as surface
from prismaquant.allocator_candidates import (
    aggregate_packed_serving_groups,
    build_candidates,
    expand_packed_group_assignment,
    packed_serving_group_members,
    reduce_continuous_menu,
)
from prismaquant.allocator_solver import legal_formats_from_candidates, solve_with_promotion
from prismaquant.assignment_space import AggregationPolicy, AssignmentSpace
from prismaquant.model_profiles import DefaultProfile


_FIXTURE = json.loads('''{"cost_row_fields":["predicted_dloss"],"formats":["NVFP4","FP8_E4M3"],"packed":{"dense":"model.layers.0.self_attn.o_proj","dense_losses":[20.0,1.0],"group_key":"model.layers.0.mlp.experts::packed","h_trace":1.0,"member_losses":[5.0,4.0],"members":["model.layers.0.mlp.experts.0.down_proj","model.layers.0.mlp.experts.1.down_proj"],"shape":[128,128]},"solve":{"allow_default_profile":true,"bit_precision":0.0001,"byte_budget":43016,"overshoot_tolerance":0.0,"profile":"default","tight_byte_budget":43015},"source":{"dtype":"bfloat16","immutable_shapes":{"lm_head.weight":[16,16],"model.embed_tokens.weight":[16,16]},"value":0.0},"transfer":{"budget_sensitivity":[0.5,0.75,1.0,1.25],"byte_budget":2100,"currency":"fixture_output_mse","draws":50,"experts":[0,1,2],"max_regret_pct":0.1,"projections":["down_proj"],"reference_q256":960,"sampled_experts":[0,1,2],"sampled_multipliers":{"1088":0.25,"832":4.0},"seed":7,"stacks":{"a":[1.0,2.0,4.0],"b":[2.0,4.0,8.0]},"unit_bytes":{"1088":1100,"832":700,"960":1000},"weights":null},"truths":{"base":[[7.0,1.0],[11.0,1.0]],"changed":[[20.0,1.0],[2.0,1.0]],"frontier_flip":[[1.0,7.0],[11.0,1.0]]},"units":{"model.layers.0.self_attn.o_proj":{"h_trace":1.0,"losses":{"FP8_E4M3":1.0,"NVFP4":7.0},"shape":[128,128]},"model.layers.1.self_attn.o_proj":{"h_trace":1.0,"losses":{"FP8_E4M3":1.0,"NVFP4":11.0},"shape":[256,128]}}}''')
_FORMATS = _FIXTURE["formats"]
_SPECS = [format_registry.get_format(fmt) for fmt in _FORMATS]
_RANK = {fmt: i for i, fmt in enumerate(_FORMATS)}
_NAMES = tuple(_FIXTURE["units"])


def _digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256((data + "\n").encode("utf-8")).hexdigest()


def _stats(shape, h_trace):
    out_features, in_features = shape
    return dict(out_features=out_features, in_features=in_features,
                n_params=out_features * in_features, h_trace=h_trace)


def _costs(names, losses):
    return {name: {fmt: {"predicted_dloss": loss} for fmt, loss in zip(_FORMATS, row)}
            for name, row in zip(names, losses)}


def _scalar_inputs(case="base"):
    return ({n: _stats(row["shape"], row["h_trace"]) for n, row in _FIXTURE["units"].items()},
            _costs(_NAMES, _FIXTURE["truths"][case]))


def test_cli_scalar_projection(monkeypatch, tmp_path):
    assert _digest(_FIXTURE) == "28360f4cee218d2ab0850d3015050729c130ec20df3db4f8827ea8960ba040b2"
    monkeypatch.chdir(tmp_path)
    source = _FIXTURE["source"]
    shapes = {f"{n}.weight": row["shape"] for n, row in _FIXTURE["units"].items()}
    shapes.update(source["immutable_shapes"])
    (tmp_path / "model").mkdir()
    save_file({n: torch.full(shape, source["value"], dtype=getattr(torch, source["dtype"]))
               for n, shape in shapes.items()}, "model/model.safetensors")
    stats, _ = _scalar_inputs()
    (tmp_path / "probe.pkl").write_bytes(pickle.dumps({"stats": stats, "meta": {"model": "model"}}))
    projection = {}
    for case, formats, payload, cap, bpp in (
        ("base", _FORMATS, 43016, 43016, 7.001302083333333),
        ("changed", _FORMATS[::-1], 35336, 43016, 5.751302083333333),
        ("frontier_flip", _FORMATS, 43016, 43016, 7.001302083333333),
        ("tight", _FORMATS[::-1], 35336, 43015, 5.751302083333333),
    ):
        _, costs = _scalar_inputs("base" if case == "tight" else case)
        (tmp_path / "cost.pkl").write_bytes(pickle.dumps({"costs": costs, "meta": {"formats": _FORMATS}}))
        monkeypatch.setattr(sys, "argv", [
            "allocator", "--probe", "probe.pkl", "--costs", "cost.pkl",
            "--formats", ",".join(_FORMATS), "--bit-precision", "0.0001",
            "--overshoot-tolerance", "0.0", "--allow-default-profile",
            "--target-bits", repr(cap * 8 / 49152), "--layer-config", f"{case}.json",
            "--pareto-csv", f"{case}.csv",
        ])
        result = allocator.main()
        layer = json.loads((tmp_path / f"{case}.json").read_text())
        meta = layer["__prismaquant__"]
        projection[case] = {
            "return": result,
            "assignment": {n: "FP8_E4M3" if layer[n]["bits"] == 8 else "NVFP4" for n in _NAMES},
            "body_payload_bytes": int(meta["body_assignment_payload_bits_total"] / 8),
            "body_params": meta["body_assignment_quantizable_params"],
            "achieved_bits": meta["achieved_bits"], "byte_budget": cap,
            "solver_contract": meta["solver_contract"],
            "global_optimality_claimed": meta["global_optimality_claimed"],
        }
        assert projection[case] == {
            "return": None, "assignment": dict(zip(_NAMES, formats)),
            "body_payload_bytes": payload, "body_params": 49152,
            "achieved_bits": bpp, "byte_budget": cap,
            "solver_contract": "additive_candidate_proposal_then_exact_assignment_filter",
            "global_optimality_claimed": False,
        }
    assert _digest(projection) == "31fae347479b214329deaf5009473eef232ee1c2d8ac0358526b4a7339b7e5ee"


def test_scalar_prices_and_greedy_oracle():
    stats, costs = _scalar_inputs()
    candidates = build_candidates(stats, costs, _SPECS).candidates
    space = AssignmentSpace(
        stats=stats, accounting_stats=stats, fixed_stats={}, fixed_formats={},
        aggregation=AggregationPolicy(False, False), profile=DefaultProfile(),
        format_rank=_RANK, legal_formats=legal_formats_from_candidates(candidates),
    )
    a = _NAMES[0]
    assert next(c.memory_bytes for c in candidates[a] if c.fmt == "NVFP4") == 9216
    assert space.bits_total({a: "NVFP4"}) / 8 == 9224
    scores = {n: {i: costs[n][fmt]["predicted_dloss"] for i, fmt in enumerate(_FORMATS)}
              for n in _NAMES}
    prices = {n: {i: int(space.bits_total({n: fmt}) / 8) for i, fmt in enumerate(_FORMATS)}
              for n in _NAMES}
    pairs = [(sum(prices[n][i] for n, i in zip(_NAMES, indices)),
              sum(scores[n][i] for n, i in zip(_NAMES, indices)))
             for indices in itertools.product(range(2), repeat=2)]
    assert pairs == [(27664, 18.0), (43016, 8.0), (35336, 12.0), (50688, 2.0)]
    cap = _FIXTURE["solve"]["byte_budget"]
    assert min(loss for size, loss in pairs if size <= cap) == 8.0
    greedy = surface._greedy_allocate(scores, prices, cap)
    assert greedy == dict(zip(_NAMES, (1, 0)))
    assert sum(scores[n][i] for n, i in greedy.items()) == 12.0


def test_packed_additive_compatibility():
    fixture = _FIXTURE["packed"]
    members, dense = fixture["members"], fixture["dense"]

    class PackedProfile(DefaultProfile):
        def packed_expert_format_group(self, name):
            return fixture["group_key"] if name in members else None

    profile = PackedProfile()
    names = [*members, dense]
    stats = {n: _stats(fixture["shape"], fixture["h_trace"]) for n in names}
    costs = _costs(names, [fixture["member_losses"]] * len(members) + [fixture["dense_losses"]])
    candidates = build_candidates(
        stats, costs, _SPECS, bit_precision=0.0001,
        defer_menu_reduction=packed_serving_group_members(stats, profile),
    ).candidates
    stats, _, candidates = aggregate_packed_serving_groups(stats, costs, _SPECS, candidates, profile)
    candidates = reduce_continuous_menu(candidates, stats, bit_precision=0.0001)
    for cap, bits, member_format in ((35328, 5.75, "NVFP4"), (50688, 8.25, "FP8_E4M3")):
        assignment, achieved = solve_with_promotion(
            stats, candidates, cap * 8 / 49152, dict(zip(_FORMATS, _SPECS)), _RANK, 0.0001,
            profile=profile, overshoot_tolerance=0.0,
        )
        assert expand_packed_group_assignment(assignment, stats) == {
            **dict.fromkeys(members, member_format), dense: "FP8_E4M3",
        }
        assert achieved == bits


def test_packed_cli_matches_exhaustive_oracle(monkeypatch, tmp_path):
    packed = _FIXTURE["packed"]
    members, dense = packed["members"], packed["dense"]

    class PackedProfile(DefaultProfile):
        def packed_expert_format_group(self, name):
            return packed["group_key"] if name in members else None

    from prismaquant import model_profiles

    profile = PackedProfile()
    monkeypatch.setattr(model_profiles, "detect_profile", lambda path: profile)
    monkeypatch.chdir(tmp_path)
    names = [*members, dense]
    stats = {n: _stats(packed["shape"], 1.0) for n in names}
    costs = _costs(names, [(5, 1), (5, 1), (20, 1)])
    shapes = {f"{n}.weight": packed["shape"] for n in names}
    shapes.update(_FIXTURE["source"]["immutable_shapes"])
    (tmp_path / "model").mkdir()
    save_file({n: torch.zeros(shape, dtype=torch.bfloat16) for n, shape in shapes.items()},
              "model/model.safetensors")
    (tmp_path / "probe.pkl").write_bytes(pickle.dumps({"stats": stats, "meta": {"model": "model"}}))
    (tmp_path / "cost.pkl").write_bytes(pickle.dumps({"costs": costs, "meta": {"formats": _FORMATS}}))
    oracle = [(3 * 9224, 30, (0, 0)), (2 * 9224 + 16896, 11, (0, 1)),
              (2 * 16896 + 9224, 22, (1, 0)), (3 * 16896, 3, (1, 1))]
    for cap in (35343, 35344, 43016):
        size, _, (group_fmt, dense_fmt) = min((row for row in oracle if row[0] <= cap),
                                              key=lambda row: row[1])
        monkeypatch.setattr(sys, "argv", [
            "allocator", "--probe", "probe.pkl", "--costs", "cost.pkl",
            "--formats", ",".join(_FORMATS), "--allow-default-profile",
            "--bit-precision", "0.0001", "--overshoot-tolerance", "0.0",
            "--target-bits", repr(cap * 8 / 49152), "--layer-config", "choice.json",
            "--pareto-csv", "choice.csv",
        ])
        allocator.main()
        layer = json.loads((tmp_path / "choice.json").read_text())
        cli = {n: "FP8_E4M3" if layer[n]["bits"] == 8 else "NVFP4" for n in names}
        assert cli == {**dict.fromkeys(members, _FORMATS[group_fmt]), dense: _FORMATS[dense_fmt]}
        assert layer["__prismaquant__"]["body_assignment_payload_bits_total"] / 8 == size
