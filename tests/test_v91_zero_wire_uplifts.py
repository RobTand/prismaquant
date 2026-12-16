"""v91 zero-wire uplifts (#6457): tiered routed DP, BF16_K1 R640/R896, LDLQ sigma, routed Hessian eps, unpacked 4K.

One CPU, under 512 MiB. Expected values are hand-derived in each test, not recomputed by the module under test.
"""
from contextlib import contextmanager
from fractions import Fraction
from functools import partial
from itertools import product
import math
import zlib

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from prismaquant.digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from prismaquant.pact_campaign_io import DEFAULT_MOE_HESSIAN_EPS, campaign_json, routed_hessian_policy, write
from prismaquant.pact_routed_tiered_dp import (
    TieredDPConfig, default_target_rungs, solve_tiered_frontier, solve_tiered_per_expert_dp)
from tests.pact_campaign_checkout import put  # noqa: F401
from tests.pact_mixed_fixtures import routed_case, routed_catalog_and_times
from tests.pact_v2_fixtures import BF

TIERS = (512, 640, 768)


# Deliverable 1: tiered per-expert DP.

def test_dp_is_the_exact_brute_force_optimum_and_conserves_bits():
    rng = np.random.default_rng(6457)
    mass = rng.integers(1, 50, 5)
    b2 = np.sort(rng.random((5, 3)) * 10, axis=1)[:, ::-1]
    # beta = 0 and "full" make each planned loss the raw B2 at that rung: pf * (b2 / pf).
    config = TieredDPConfig(prior_beta=0.0)
    for target in default_target_rungs(TIERS, 5):
        result = solve_tiered_per_expert_dp(mass, b2, target, config)
        feasible = [ks for ks in product(range(3), repeat=5) if sum(TIERS[k] for k in ks) == 5 * target]
        best = min(sum(b2[e, k] for e, k in enumerate(ks)) for ks in feasible)
        chosen = sum(b2[e, TIERS.index(q)] for e, q in enumerate(result.expert_rungs))
        assert chosen == pytest.approx(best, rel=1e-12) and result.expected_loss == pytest.approx(best, rel=1e-12)
        assert sum(result.expert_rungs) == 5 * target and result.effective_avg_q256 == target


def test_256_experts_conserve_every_default_target():
    rng = np.random.default_rng(1)
    mass = rng.integers(0, 1000, 256)
    mass[:7] = 0
    b2 = np.sort(rng.random((256, 3)), axis=1)[:, ::-1]
    targets = default_target_rungs(TIERS, 256)
    assert targets == (544, 576, 608, 640, 672, 704, 736)
    results = solve_tiered_frontier(mass, b2, config=TieredDPConfig())
    assert tuple(r.target_q256 for r in results) == targets
    for r in results:
        assert sum(r.expert_rungs) == 256 * r.target_q256 and r.effective_avg_q256 == Fraction(r.target_q256)
        assert set(r.expert_rungs) <= set(TIERS) and sum(r.tier_counts.values()) == 256
        assert list(r.tier_counts) == sorted(r.tier_counts) and all(n > 0 for n in r.tier_counts.values())
    assert [r.expected_loss for r in results] == sorted((r.expected_loss for r in results), reverse=True)


def test_routing_only_ignores_per_expert_sensitivity():
    mass = [1, 2, 3, 4]
    b2 = [[8, 1, 0], [2, 1.9, 1.8], [2, 1.9, 1.8], [2, 1.9, 1.8]]
    full = solve_tiered_per_expert_dp(mass, b2, 576)
    routing = solve_tiered_per_expert_dp(mass, b2, 576, TieredDPConfig(tier_mode="routing_only"))
    # Full spends both slots on expert 0's 7-unit drop; routing-only spends them on the hottest expert.
    assert full.expert_rungs == (768, 512, 512, 512)
    assert routing.expert_rungs == (512, 512, 512, 768)
    # Rotating which expert owns which conditional sensitivity keeps the layer medians.
    pf = np.array(mass) / sum(mass)
    rotated = [list(pf[e] * np.array(b2[(e + 1) % 4]) / pf[(e + 1) % 4]) for e in range(4)]
    assert solve_tiered_per_expert_dp(mass, rotated, 576, TieredDPConfig(tier_mode="routing_only")).expert_rungs == routing.expert_rungs
    assert solve_tiered_per_expert_dp(mass, rotated, 576).expert_rungs != full.expert_rungs


def test_unrouted_expert_keeps_the_layer_median_sensitivity():
    # pf = (1/2, 1/2, 0); s = (2, 6, median 4); p_plan = 0.7 pf + 0.1. At R512: 0.45*2 + 0.45*6 + 0.1*4 = 4.0.
    config = TieredDPConfig(prior_beta=0.3)
    for cold in (100.0, 0.0):
        result = solve_tiered_per_expert_dp([1, 1, 0], [[1, 0, 0], [3, 0, 0], [cold, 0, 0]], 512, config)
        assert result.expected_loss == pytest.approx(4.0)


def test_cold_tail_guardrail_and_config_refusals():
    # Hot experts take R768, the cold half drops to R512: their error is s(512)/s(640) = 4/2 = 2.
    mass, b2 = [100, 100, 1, 1], [[4 * p, 2 * p, p] for p in (0.495, 0.495, 0.005, 0.005)]
    result = solve_tiered_per_expert_dp(mass, b2, 640, TieredDPConfig(max_cold_p95_mult=2.5))
    assert result.expert_rungs == (768, 768, 512, 512) and result.cold_p95_mult == pytest.approx(2.0)
    assert result.passed_cold_guardrail
    assert not solve_tiered_per_expert_dp(mass, b2, 640, TieredDPConfig(max_cold_p95_mult=1.5)).passed_cold_guardrail
    with pytest.raises(ValueError, match="min_rung_q256"):
        TieredDPConfig((384, 640, 896))
    assert TieredDPConfig((384, 640, 896), min_rung_q256=384).tier_rungs == (384, 640, 896)
    for bad in (dict(tier_rungs=(512,)), dict(tier_rungs=(640, 512)), dict(tier_rungs=(512, True)),
                dict(tier_rungs=[512, 640]), dict(tier_mode="hot"), dict(prior_beta=True), dict(prior_beta=1.5),
                dict(prior_beta=math.nan), dict(min_rung_q256=True), dict(max_cold_p95_mult=0.5),
                dict(max_cold_p95_mult=math.inf), dict(eps_mass=-1.0)):
        with pytest.raises(ValueError):
            TieredDPConfig(**bad)


def test_uneven_tiers_skip_unreachable_targets():
    # Slot costs (0, 2, 3) over two experts reach every total but 1, so R576 passes the modulus and is infeasible.
    assert default_target_rungs((512, 768, 896), 2) == (640, 704, 768, 832)
    with pytest.raises(ValueError, match="not reachable"):
        solve_tiered_per_expert_dp([1, 1], [[1, 0, 0], [1, 0, 0]], 576, TieredDPConfig((512, 768, 896)))
    with pytest.raises(ValueError, match="exact slot total"):
        solve_tiered_per_expert_dp([1, 1], [[1, 0, 0], [1, 0, 0]], 600, TieredDPConfig((512, 768, 896)))
    for targets in ((704, 640), (), (True,)):
        with pytest.raises(ValueError, match="target_rungs"):
            solve_tiered_frontier([1, 1], [[1, 0, 0], [1, 0, 0]], targets, TieredDPConfig((512, 768, 896)))
    for mass, b2 in (([1], [[1, 0, 0]]), ([0, 0], [[1, 0, 0]] * 2), ([1, -1], [[1, 0, 0]] * 2),
                     ([1, 1], [[1, 0]] * 2), ([1, 1], [[1, math.nan, 0]] * 2), ([True, True], [[1, 0, 0]] * 2)):
        with pytest.raises(ValueError):
            solve_tiered_per_expert_dp(mass, b2, 640, TieredDPConfig((512, 768, 896)))


def _tiered(**fields):
    from prismaquant.pact_v2_mixed_domain import mixed_spec_from_json
    return mixed_spec_from_json(dict(kind="routed_mixed", granularity="tiered_dp", **fields))


def test_tiered_spec_json_is_fail_closed():
    from prismaquant.pact_v2_mixed_domain import RoutedMixedSpec, mixed_spec_from_json

    spec = _tiered(tier_rungs=[768, 1024], target_rungs=[896], tier_mode="routing_only")
    assert (spec.tier_rungs, spec.target_rungs, spec.tier_config().tier_mode) == ((768, 1024), (896,), "routing_only")
    assert _tiered().tier_config() == TieredDPConfig()
    for bad in (dict(tier_rungs=[384, 640]), dict(tier_rungs=[512, True]), dict(tier_rungs="512"),
                dict(target_rungs=[640.0]), dict(prior_beta=2)):
        with pytest.raises(ValueError):
            _tiered(**bad)
    with pytest.raises(ValueError, match="granularity tiered_dp"):
        mixed_spec_from_json(dict(kind="routed_mixed", granularity="per_expert", tier_mode="full"))
    with pytest.raises(ValueError, match="granularity tiered_dp"):
        RoutedMixedSpec("expert_strata", tier_rungs=(512, 640))
    assert RoutedMixedSpec("per_expert") == mixed_spec_from_json(dict(kind="routed_mixed", granularity="per_expert"))


def test_tiered_spec_prices_binds_and_frames(tmp_path):
    from prismaquant.pact_campaign_mixed import modeled_frame, wire_cells
    from prismaquant.pact_v2_block import BlockOption
    from prismaquant.pact_v2_mixed_domain import compose_routed_moe_mixed_options, compose_spec_menus
    from prismaquant.pact_v2_schedule_builder import BlockTopology, ModelTopology, build_physical_schedule

    # Two BF16 experts, routed 1:2. B2 at R768 is 1+2+3 = 6 and 4+5+6 = 15; R1024 is free. The one R896 target
    # moves one expert up; the hotter, more sensitive expert 1 wins.
    receipt, _, (use,), losses, blobs, resident = routed_case(tmp_path, BF, 2, True)
    module, members = use.module, use.members
    op = receipt.scope.operators[use.operator]
    low, high = op.candidate(768), op.candidate(1024)
    wire, times = routed_catalog_and_times(receipt, [use], blobs)
    spec = _tiered(tier_rungs=[768, 1024])
    menu, = compose_spec_menus(spec, receipt, module, members, "input", losses, wire, blobs, times)
    option, = menu.options
    assert option.assignment == dict.fromkeys(members[:3], low) | dict.fromkeys(members[3:], high)
    assert Fraction(option.loss) == 6 and option.time_source == "routed_class_additive_v1"
    assert option.resident_bytes == (resident([(768, 768), (1024, 1024)]),)
    assert menu.admitted_formats == dict.fromkeys(members, frozenset((low, high)))
    compose = partial(compose_routed_moe_mixed_options, receipt, [use], losses, blobs, granularity="tiered_dp",
                      wire_bytes=wire, isolated_phase_ms=times)
    # The cold expert keeps R768 where its interpolated R896 reference is half as sensitive: 18 / 9 = 2.
    assert compose(tier_config=TieredDPConfig((768, 1024), max_cold_p95_mult=2.0)).options == (option,)
    assert compose(tier_config=TieredDPConfig((768, 1024), max_cold_p95_mult=1.5)).options == ()
    assert compose(tier_config=TieredDPConfig((768, 1024), tier_mode="routing_only")).options == (option,)
    with pytest.raises(ValueError, match="covers every tier rung"):
        compose(tier_config=TieredDPConfig((768, 1280)))
    with pytest.raises(ValueError, match="granularity tiered_dp"):
        compose_routed_moe_mixed_options(receipt, [use], losses, blobs, granularity="per_expert", wire_bytes=wire,
                                         isolated_phase_ms=times, tier_config=TieredDPConfig((768, 1024)))

    fmts = (low, high)
    block = BlockTopology(0, module, module, members, "input", module, candidate_formats=tuple(zip(("768", "1024"), fmts)))
    roles, catalog, costs = [], {}, {}
    for m in members:
        _, expert, projection = m.rsplit(".", 2)
        roles.append(dict(role=projection, expert=int(expert), group="w2" if projection == "down_proj" else "w13",
                          tensor=m + ".weight", rows=256, cols=256))
        for fmt in fmts:
            blob = bytes(blobs[m, fmt])
            sha = bytes_sha256hex(blob)
            catalog.setdefault(fmt, {})[m] = dict(blob_bytes=len(blob), blob_sha256=sha, source_wire_sha256=sha,
                                                  rel_path=write(tmp_path, f"{m}-{fmt}.wire", blob)["path"])
            costs.setdefault(m, {})[fmt] = dict(wire_sha256=sha, shape=[256, 256])
    parts = {}
    anchors, cells, headers = wire_cells(module, dict(roles=roles, source_layout="unpacked_per_expert"), block, [spec],
                                         catalog, costs, wire, parts, directory=tmp_path)
    priced = build_physical_schedule(ModelTopology((anchors,), ()), receipt, losses, wire, times,
                                     mixed_specs={0: spec}, role_blob_bytes=parts, byte_scope="frames")
    bound = next(BlockOption.from_json(o) for o in priced.schedule["blocks"][0]
                 if o["time_source"] == "routed_class_additive_v1")
    assert bound.assignment == option.assignment and bound.wire_bytes == option.wire_bytes
    frame, local = modeled_frame(bound, members, cells, headers, module, 1)
    assert local == [bound.wire_bytes] and sum(frame["projections"].values()) == bound.wire_bytes


# Deliverable 2: fractional BF16_K1 routed rungs.

def test_bf16_k1_routed_r640_r896_have_attested_served_wires():
    from prismaquant.activation_operators import resolve_activation_contract
    from prismaquant.pact_continuous_surface import continuous_domain, sparse_pact_anchors
    from prismaquant.tessera_formats import tessera_served_route_refusal, tessera_served_wire_recipe

    family = "TESSERA_BF16_K1"
    domain = continuous_domain(family, "routed_moe", resolve_activation_contract(family))
    assert {640, 896} <= set(domain.rates) and {640, 896} <= set(sparse_pact_anchors(domain))
    for q in (640, 896):
        assert tessera_served_route_refusal(family, q, structure="routed_moe") is None
        assert tessera_served_wire_recipe(family, q, structure="routed_moe") is not None
    dense = continuous_domain("TESSERA_E4M3_K1", "dense", resolve_activation_contract("TESSERA_E4M3_K1"))
    assert 896 in sparse_pact_anchors(dense)


# Deliverable 3: topology-aware LDLQ sigma.

def test_wire_damping_policy_is_planned_and_echoed_only():
    from prismaquant.pact_campaign_plan import RECOMMENDED_LDLQ_SIGMA, wire_damping_policy

    assert RECOMMENDED_LDLQ_SIGMA == {"dense": 0.05, "routed_moe": 1.0}
    assert wire_damping_policy({}) == {} and wire_damping_policy({}, {}) == {}
    with pytest.raises(ValueError, match="differs from plan_inputs"):
        wire_damping_policy({}, dict(ldlq_sigma="role_aware"))
    planned = dict(ldlq_sigma="role_aware")
    assert wire_damping_policy(planned, dict(ldlq_sigma={"dense": 0.05, "routed_moe": 1})) == {"dense": 0.05, "routed_moe": 1.0}
    assert wire_damping_policy(dict(ldlq_sigma={"dense": 1}), dict(ldlq_sigma={"dense": 1.0})) == {"dense": 1.0}
    with pytest.raises(ValueError, match="differs from plan_inputs"):
        wire_damping_policy(planned, dict(ldlq_sigma={"dense": 0.05}))
    for bad in ({}, {"dense": True}, {"dense": 0}, {"dense": -1.0}, {"dense": math.nan}, {"dense": math.inf},
                {"attention": 1.0}, "default", [0.05], None):
        with pytest.raises(ValueError, match="ldlq_sigma"):
            wire_damping_policy(dict(ldlq_sigma=bad))


def test_export_passes_one_planned_sigma_or_refuses():
    from prismaquant.pact_campaign_plan import export_ldlq_sigma

    moe = dict(stacks={"moe": {}})
    assert export_ldlq_sigma(dict(stacks={})) is None and export_ldlq_sigma(moe) is None
    assert export_ldlq_sigma(dict(stacks={}, ldlq_sigma="role_aware")) == 0.05
    assert export_ldlq_sigma(moe | dict(ldlq_sigma={"dense": 0.5, "routed_moe": 0.5})) == 0.5
    # An unnamed topology keeps Tessera's default 1.0, so naming 1.0 for dense is one sigma.
    assert export_ldlq_sigma(moe | dict(ldlq_sigma={"dense": 1.0})) == 1.0
    for plan in (moe | dict(ldlq_sigma="role_aware"), moe | dict(ldlq_sigma={"dense": 0.05}),
                 dict(stacks={}, mtp_plan=moe, ldlq_sigma="role_aware")):
        with pytest.raises(ValueError, match="one --ldlq-sigma"):
            export_ldlq_sigma(plan)


def test_plan_records_sigma_only_when_configured(tmp_path):
    from prismaquant.pact_campaign_plan import campaign_plan_documents

    model = tmp_path / "model"
    write(model, "config.json", codec.encoded(dict(model_type="qwen3", architectures=["Qwen3ForCausalLM"],
        num_hidden_layers=1, hidden_size=256, vocab_size=64, tie_word_embeddings=False)))
    save_file({n: torch.zeros(64, 256, dtype=torch.bfloat16) for n in
               ("model.layers.0.self_attn.o_proj.weight", "model.embed_tokens.weight", "lm_head.weight")},
              model / "model.safetensors")
    spec = dict(model=str(model), lane="tessera", tensor_parallel=1, candidate_formats={"dense": ["TESSERA_E4M3_K1_R1024"]})

    def build(options):
        plan, topology = campaign_plan_documents(spec | options, tmp_path)
        return codec.encoded(plan), codec.encoded(topology)

    original, topology = build({})
    assert "ldlq_sigma" not in campaign_json(original)
    damped = codec.encoded(campaign_json(original) | dict(ldlq_sigma={"dense": 0.05, "routed_moe": 1.0}))
    assert build(dict(ldlq_sigma="role_aware")) == (damped, topology)
    assert campaign_json(build(dict(ldlq_sigma={"dense": 0.05}))[0])["ldlq_sigma"] == {"dense": 0.05}
    with pytest.raises(ValueError, match="ldlq_sigma"):
        build(dict(ldlq_sigma={"routed_moe": 0}))


def test_wire_opens_one_activation_per_topology_sigma(tmp_path, monkeypatch):
    from prismaquant import pact_campaign_wire as wire

    calls = []

    @contextmanager
    def activation(plan, spec, base, units, **options):
        calls.append((list(units), options))
        yield options.get("ldlq_sigma", "tessera-default")

    monkeypatch.setattr(wire, "_wire_activation", activation)
    plan = dict(stacks={"moe": {}}, expert_units={"moe.0.w1": dict(tensor="moe.0.w1.weight")},
                source_keys={"attn": "attn.weight"})
    members = {"attn": ["attn"], "moe": ["moe.0.w1"]}
    with wire._wire_activations(plan, {}, tmp_path, plan, members) as source:
        assert (source("attn"), source("moe")) == ("tessera-default",) * 2
    assert calls == [(["attn", "moe.0.w1"], {})]
    calls.clear()
    damped = plan | dict(ldlq_sigma={"dense": 0.05, "routed_moe": 1.0})
    with wire._wire_activations(damped, dict(ldlq_sigma="role_aware"), tmp_path, damped, members, mtp=True) as source:
        assert (source("attn"), source("moe")) == (0.05, 1.0)
    assert calls == [(["attn"], dict(mtp=True, ldlq_sigma=0.05)), (["moe.0.w1"], dict(mtp=True, ldlq_sigma=1.0))]
    calls.clear()
    with wire._wire_activations(plan | dict(ldlq_sigma={"dense": 0.05}), {}, tmp_path, plan, members) as source:
        assert (source("attn"), source("moe")) == (0.05, "tessera-default")
    with pytest.raises(ValueError, match="ldlq_sigma differs"):
        with wire._wire_activations(damped, dict(ldlq_sigma={"dense": 0.05}), tmp_path, damped, members):
            pass


# Deliverable 4: routed MoE Hessian eps default.

def test_routed_hessian_policy_default_and_legacy():
    assert DEFAULT_MOE_HESSIAN_EPS == 0.10
    mode = "routing_weighted_gate_up"
    assert routed_hessian_policy({}) == {}
    default = dict(moe_hessian_mode=mode, moe_hessian_eps=0.10)
    for spec in (dict(moe_hessian_eps="default"), dict(moe_hessian_mode=mode),
                 dict(moe_hessian_mode=mode, moe_hessian_eps="default"), dict(moe_hessian_eps=0.1)):
        assert routed_hessian_policy(spec) == default
    assert routed_hessian_policy(dict(moe_hessian_eps=0.01)) == dict(moe_hessian_mode=mode, moe_hessian_eps=0.01)
    assert routed_hessian_policy(dict(moe_hessian_eps=0)) == dict(moe_hessian_mode=mode, moe_hessian_eps=0)
    for bad, reason in ((dict(moe_hessian_budget_bytes=1 << 30), "requires moe_hessian_eps"),
                        (dict(moe_hessian_mode="shared"), "moe_hessian_mode"),
                        (dict(moe_hessian_mode=None, moe_hessian_eps=0.1), "moe_hessian_mode"),
                        *((dict(moe_hessian_eps=v), "blend fraction") for v in (True, math.nan, math.inf, 1.5, -0.1, "0.1", None))):
        with pytest.raises(ValueError, match=reason):
            routed_hessian_policy(bad)


def test_stage1_and_join_compare_the_resolved_hessian_policy(tmp_path, put):
    from prismaquant.pact_campaign_jobs import draw_field, names_field
    from prismaquant.pact_campaign_wire import stage1_wire_catalog

    def consume(label, b2, wire, plan=dict(stacks={})):
        ref = put(label, dict(inputs=wire, catalog={}))
        return stage1_wire_catalog(dict(wire_shard=ref) | b2, tmp_path, plan)

    for i, (b2, producer) in enumerate((({}, {}), (dict(moe_hessian_eps="default"), dict(moe_hessian_eps=0.1)),
                                       (dict(moe_hessian_mode="routing_weighted_gate_up"), dict(moe_hessian_eps="default")),
                                       (dict(moe_hessian_eps=0.01), dict(moe_hessian_eps=0.01)))):
        assert consume(f"same-{i}", b2, producer) == (tmp_path, {})
    for i, (b2, producer) in enumerate(((dict(moe_hessian_eps=0.01), dict(moe_hessian_eps="default")),
                                        ({}, dict(moe_hessian_eps=0.1)))):
        with pytest.raises(ValueError, match="routed Hessian policy"):
            consume(f"differ-{i}", b2, producer)
    with pytest.raises(ValueError, match="moe_hessian_mode"):
        consume("mode", dict(moe_hessian_mode="shared"), {})
    damped = dict(stacks={}, ldlq_sigma={"dense": 0.05, "routed_moe": 1.0})
    assert consume("sigma", {}, dict(ldlq_sigma="role_aware"), damped) == (tmp_path, {})
    with pytest.raises(ValueError, match="ldlq_sigma differs"):
        consume("sigma-differs", {}, dict(ldlq_sigma={"dense": 0.05}), damped)
    # A join compares the blend by its resolved value: a legacy draw keeps its null field.
    pin = dict(path="x", sha256="a" * 64)
    assert draw_field(dict(fit_ids=pin), "fit_ids") == "a" * 64 and draw_field({}, "moe_hessian_eps") is None
    assert draw_field(dict(moe_hessian_eps="default"), "moe_hessian_eps") == 0.1
    assert draw_field(dict(moe_hessian_mode="routing_weighted_gate_up"), "moe_hessian_eps") == 0.1
    assert names_field(dict(moe_hessian_mode="routing_weighted_gate_up"), "moe_hessian_eps")
    assert not names_field({}, "moe_hessian_eps")


# Deliverable 5: unpacked 4K calibration.

def _model_dir(tmp_path):
    root = tmp_path / "model"
    root.mkdir(exist_ok=True)
    (root / "config.json").write_bytes(b'{"architectures": ["Fake"]}')
    (root / "tokenizer.json").write_bytes(b'{"model": {}}')
    (root / "model.safetensors").write_bytes(b"weights")
    return root


class ShortPromptModel:
    """Three-token prompts that open with BOS (1); the prompt text picks the middle token."""
    bos_token_id = 1

    def __init__(self, directory):
        from prismaquant.tokenizer_identity import build_tokenizer_identity

        names = ["config.json", "model.safetensors"]
        files = {name: bytes_sha256hex((directory / name).read_bytes()) for name in names}
        self.model_id, self.checkpoint = directory.name, dict(files=files, sha256=codec.sha256(files))
        self.tokenizer_sha256 = build_tokenizer_identity(directory)["content_sha256"]

    def render(self, messages, tools, template_kwargs):
        return [1, zlib.crc32("".join(m["content"] for m in messages).encode()) % 100_000 + 3, 2]

    def decode(self, ids):
        return " ".join(map(str, ids))


class CycleSampler:
    """Seed % 4: 1 = too short, 2 = repeats BOS inside the window, 0 and 3 = 30 kept completion tokens."""
    serving = {"backend": "hf", "device": "cpu"}

    def __init__(self):
        self.calls = 0

    def complete(self, request, sampling, seed):
        self.calls += 1
        tokens = [(seed * 7 + k) % 300 + 3 for k in range(30)]
        return {1: tokens[:4], 2: tokens[:4] + [1] + tokens[5:]}.get(seed % 4, tokens)


def _unpacked(tmp_path, seq_len=16, target=64, **options):
    from prismaquant.on_policy_sampling import Sampling
    from prismaquant.on_policy_traces import TraceConfig, generate_trace

    model, sampler = ShortPromptModel(_model_dir(tmp_path)), CycleSampler()
    config = TraceConfig(seq_len, target, Sampling(0.7, 0.95, 32, 5), packing="unpacked", **options)
    return model, sampler, generate_trace(model, sampler, "calibration", config, backend="hf")


def test_unpacked_rows_hold_one_sequence_and_one_bos(tmp_path):
    from prismaquant.on_policy_traces import load_trace, write_trace

    model, sampler, trace = _unpacked(tmp_path)
    # Seeds 5..12: 5, 9 are short and 6, 10 repeat BOS, so 7, 8, 11 and 12 fill the four rows.
    assert sampler.calls == 8
    m = trace.manifest
    assert (m["packing"], m["max_sequences_per_row"], m["sequences"], m["rows"]) == ("unpacked", 1, 4, 4)
    assert (m["skipped_short_sequences"], m["bos_token_id"], m["max_bos_per_row"]) == (4, 1, 1)
    assert m["dropped_tokens"] == 4 * (33 - 16)
    assert int((trace.ids[:, 0] == 1).sum()) == 4 and int((trace.ids[:, 1:] == 1).sum()) == 0
    assert trace.completion_mask[:, :3].logical_not().all() and trace.completion_mask[:, 3:].all()
    roots = tmp_path / "trace"
    write_trace(trace, roots)
    manifest, ids = load_trace(roots)
    assert torch.equal(ids, trace.ids) and manifest["packing"] == "unpacked"


def test_packed_trace_keeps_its_schema(tmp_path):
    from prismaquant.on_policy_sampling import Sampling
    from prismaquant.on_policy_traces import TraceConfig, generate_trace

    trace = generate_trace(ShortPromptModel(_model_dir(tmp_path)), CycleSampler(), "calibration",
                           TraceConfig(16, 64, Sampling(0.7, 0.95, 32, 5)), backend="hf")
    assert not {"packing", "max_sequences_per_row", "skipped_short_sequences", "bos_token_id", "max_bos_per_row"} & trace.manifest.keys()
    for bad in (dict(packing="loose"), dict(max_short_sequence_factor=0), dict(max_short_sequence_factor=True)):
        with pytest.raises(ValueError):
            TraceConfig(**bad)


def test_unpacked_draw_refuses_after_its_attempt_cap(tmp_path):
    # No completion reaches seq_len=64, so rows=4 stops after max(4 * 2, 4 + 32) = 36 samples.
    with pytest.raises(ValueError, match="36 of 36"):
        _unpacked(tmp_path, seq_len=64, target=256, max_short_sequence_factor=2)


def test_bind_ids_refuses_redigested_unpacked_tampering(tmp_path):
    from prismaquant.on_policy_verify import TraceDisjointnessError, _row_shas, bind_ids, completion_mask_sha256
    from prismaquant.tensor_digests import token_ids_int32_sha256

    _, _, trace = _unpacked(tmp_path)
    bind_ids(trace.manifest, trace.ids, completion_mask=trace.completion_mask)
    ids = trace.ids.clone()
    ids[2, 7] = 1
    with pytest.raises(TraceDisjointnessError, match="row_sha256"):
        bind_ids(trace.manifest, ids)
    # Even with every digest recomputed, a second BOS or a restarted completion is not one coherent sequence.
    forged = dict(trace.manifest, row_sha256=_row_shas(ids), packed_ids_sha256=token_ids_int32_sha256(ids))
    with pytest.raises(TraceDisjointnessError, match="bos_token_id"):
        bind_ids(forged, ids)
    mask = trace.completion_mask.clone()
    mask[1, 9] = False
    resealed = dict(trace.manifest, completion_mask_sha256=completion_mask_sha256(mask),
                    completion_tokens=int(mask.sum()), prompt_tokens=int((~mask).sum()))
    with pytest.raises(TraceDisjointnessError, match="completion_mask"):
        bind_ids(resealed, trace.ids, completion_mask=mask)
    with pytest.raises(TraceDisjointnessError, match="completion_mask"):
        bind_ids(trace.manifest, trace.ids, completion_mask=None)


def test_unpacked_manifest_fields_and_4k_floor(tmp_path):
    from prismaquant.on_policy_traces import generate_pair, verify_disjoint, verify_published_traces
    from prismaquant.on_policy_sampling import Sampling
    from prismaquant.on_policy_traces import TraceConfig
    from prismaquant.on_policy_verify import TraceDisjointnessError, require_unpacked_4k_trace

    out = tmp_path / "pair"
    generate_pair(ShortPromptModel(_model_dir(tmp_path)), CycleSampler(), TraceConfig(16, 64, Sampling(0.7, 0.95, 32, 5),
                  packing="unpacked"), out, backend="hf", eval_target_tokens=32)
    cal, held = verify_published_traces(out)
    assert cal["packing"] == held["packing"] == "unpacked" and held["rows"] == 2
    for edit in (dict(packing="loose"), dict(max_sequences_per_row=2), dict(max_sequences_per_row=True),
                 dict(sequences=5), dict(skipped_short_sequences=-1), dict(max_bos_per_row=2),
                 dict(bos_token_id=None)):
        with pytest.raises(TraceDisjointnessError, match="calibration.packing"):
            verify_disjoint(cal | edit, held)
    with pytest.raises(TraceDisjointnessError, match="calibration.packing"):
        verify_disjoint({k: v for k, v in cal.items() if k != "skipped_short_sequences"}, held)
    floor = dict(packing="unpacked", max_sequences_per_row=1, seq_len=4096, rows=128)
    assert require_unpacked_4k_trace(floor | dict(max_bos_per_row=1)) == floor | dict(max_bos_per_row=1)
    for edit in (dict(rows=127), dict(seq_len=2048, rows=256), dict(packing="packed"), dict(max_bos_per_row=2),
                 dict(max_sequences_per_row=2), dict(seq_len=True)):
        with pytest.raises(TraceDisjointnessError, match="unpacked rows"):
            require_unpacked_4k_trace(floor | edit)
    with pytest.raises(TraceDisjointnessError, match="unpacked rows"):
        require_unpacked_4k_trace(cal)


def test_cli_unpacked_4k_preset_is_a_floor(tmp_path, monkeypatch):
    from prismaquant import on_policy_sampling, on_policy_traces as traces

    seen = []
    monkeypatch.setattr(on_policy_sampling, "HfModel", lambda *args, **kwargs: ShortPromptModel(_model_dir(tmp_path)))
    monkeypatch.setattr(traces, "generate_pair", lambda model, sampler, config, out, **kwargs: seen.append(config) or {})
    base = ["generate", "--model", str(_model_dir(tmp_path)), "--out", str(tmp_path / "out")]
    assert traces.main(base) == 0
    assert (seen[-1].packing, seen[-1].seq_len, seen[-1].target_tokens, seen[-1].sampling.max_new_tokens) == ("packed", 1024, 131072, 1024)
    assert traces.main([*base, "--preset", "unpacked-4k"]) == 0
    assert (seen[-1].packing, seen[-1].seq_len, seen[-1].target_tokens, seen[-1].sampling.max_new_tokens) == ("unpacked", 4096, 524288, 4096)
    assert traces.main([*base, "--preset", "unpacked-4k", "--seq-len", "8192", "--max-new-tokens", "9000"]) == 0
    assert (seen[-1].seq_len, seen[-1].target_tokens, seen[-1].sampling.max_new_tokens) == (8192, 524288, 9000)
    for flags in (["--seq-len", "2048"], ["--target-tokens", "262144"], ["--packing", "packed"]):
        with pytest.raises(ValueError, match="--preset unpacked-4k"):
            traces.main([*base, "--preset", "unpacked-4k", *flags])
    assert traces.main([*base, "--packing", "unpacked", "--seq-len", "64"]) == 0
    assert (seen[-1].packing, seen[-1].seq_len) == ("unpacked", 64)
