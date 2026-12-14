"""One CPU worker, one native thread, 4 GiB including the campaign replay fixture."""
import pytest
import torch

from prismaquant.digests import DIRECT_ASCII_STRICT as codec
from prismaquant.pact_mtp import SCHEMA, capture_pair, select_mtp_tiers, time_steps_ns


SMALL, LARGE = "a" * 64, "b" * 64
LOW, HIGH = "TESSERA_BF16_K1_R384", "TESSERA_BF16_K1_R512"
BINDING = dict(prices_sha256="1" * 64, solved_sha256="2" * 64, gate_trace_sha256="3" * 64)


def _pair(assignment=SMALL, fmt=LOW, enabled=(80, 80), **changes):
    return dict(assignment_sha256=assignment, wire_sha256=codec.sha256(fmt), formats={"mtp.proj": fmt},
                body_resident_by_rank=[60, 65] if assignment == SMALL else [80, 80],
                resident_by_rank=list(enabled), positions=4, overlap_sum=2,
                target_ns=[99, 101], draft_ns=[15, 25], verify_ns=[100, 100]) | changes


def _menu():
    def case(point, resident, loss, cap, allowance=None):
        return dict(complete=True, loss_scale=10, objective="decode_ms",
                    caps=dict(resident=cap, wire=None, latency_ms=None, placement=None, max_loss_rel=allowance),
                    pareto_curve=[dict(point_id=point, resident_by_rank=resident, loss_ticks=loss)])

    cases = dict(small=case("p", [60, 65], 11, [70, 70]),
                 medium=case("q", [80, 80], 10, [80, 80], "1/10"),
                 large=case("q", [80, 80], 10, [100, 100]))
    bodies = {SMALL: dict(resident_by_rank=[60, 65], target_ns=[99, 101],
                          pairs=[_pair(), _pair(fmt=HIGH, enabled=(80, 81), overlap_sum=4)]),
              LARGE: dict(resident_by_rank=[80, 80], target_ns=[99, 101],
                          pairs=[_pair(LARGE, enabled=(95, 95), overlap_sum=1)])}
    measured = dict(schema=SCHEMA, tiers=list(cases), bodies=bodies, **BINDING)
    return dict(measured=measured, cases=cases, assignments={"p": SMALL, "q": LARGE},
                mtp_plan=dict(formats={"mtp.proj": HIGH}), tier="a16", **BINDING)


def test_paired_logits_weight_positions_and_time_synchronized_steps():
    actions = []
    times = time_steps_ns(lambda: actions.append("step"), synchronize=lambda: actions.append("sync"),
                          repeats=2, clock=iter([3, 102, 115, 216]).__next__)
    assert actions == ["sync", "step", "sync", "step", "sync"] and times == [99, 101]
    x = torch.tensor([[0., -torch.inf]])
    y = x.flip(1)
    batches = [(x, y), (x.expand(3, 2), torch.cat((x, torch.zeros(2, 2))))]
    args = _pair(target_ns=times)
    pair = capture_pair(iter(batches), **{k: v for k, v in args.items() if k not in ("positions", "overlap_sum")})
    assert pair["positions"] == 4 and pair["overlap_sum"] == 2
    data = _menu()
    data["measured"]["bodies"][SMALL]["pairs"] = [pair]
    assert select_mtp_tiers(**data)["medium"]["effective_ns"] == "80"


@pytest.mark.parametrize("bad", [[], [([[1., 2.]], [[1.]])], [([[float("nan")]], [[0.]])],
                                  [([[-torch.inf]], [[0.]])], [([[0]], [[1]])]])
def test_invalid_logit_pairs(bad):
    with pytest.raises(ValueError):
        capture_pair(((torch.tensor(p), torch.tensor(q)) for p, q in bad),
                     **{k: v for k, v in _pair().items() if k not in ("positions", "overlap_sum")})


def test_joint_optimum_charges_the_body_and_every_rank():
    data = _menu()
    picks = select_mtp_tiers(**data)
    assert list(picks) == ["small", "medium", "large"]
    assert picks["small"]["mtp"] is None and picks["small"]["effective_ns"] == "100"
    winning = picks["medium"]
    assert winning["assignment_sha256"] == SMALL and winning["body_loss"] == "11/10"
    assert winning["mtp"] == dict(formats={"mtp.proj": LOW}, wire_sha256=codec.sha256(LOW),
                                  alpha="1/2", resident_by_rank=[20, 15])
    assert winning["resident_by_rank"] == [80, 80] and winning["speedup"] == "5/4"
    assert picks["large"]["assignment_sha256"] == LARGE and picks["large"]["effective_ns"] == "96"
    data["cases"]["medium"]["caps"]["max_loss_rel"] = "0.099999999999999999"
    assert select_mtp_tiers(**data)["medium"]["mtp"] is None


def test_speed_ties_and_slow_drafts_keep_the_target():
    data = _menu()
    pair = data["measured"]["bodies"][SMALL]["pairs"][0]
    for ns in (50, 51):
        pair["draft_ns"] = [ns, ns]
        assert select_mtp_tiers(**data)["medium"]["mtp"] is None
    pair["draft_ns"] = [49, 49]
    assert select_mtp_tiers(**data)["medium"]["effective_ns"] == "298/3"


@pytest.mark.parametrize("change", [
    dict(assignment_sha256=LARGE), dict(wire_sha256=""), dict(formats={}),
    dict(formats={"mtp.proj": "TESSERA_E4M3_K1_R512"}), dict(positions=0), dict(positions=5),
    dict(overlap_sum=-1), dict(overlap_sum=5), dict(overlap_sum=True), dict(overlap_sum=float("nan")),
    dict(target_ns=[99, 100]), dict(verify_ns=[0, 90]), dict(draft_ns=[True, 5]), dict(verify_ns=[4]),
    dict(body_resident_by_rank=[60, 64]), dict(body_resident_by_rank=[60.0, 65]),
    dict(resident_by_rank=[80]), dict(resident_by_rank=[60, 80]), dict(resident_by_rank=[80., 80]),
])
def test_refuse_inconsistent_pairs(change):
    data = _menu()
    data["measured"]["bodies"][SMALL]["pairs"][0].update(change)
    with pytest.raises(ValueError):
        select_mtp_tiers(**data)


@pytest.mark.parametrize("key", ["schema", *BINDING])
def test_refuse_other_campaign_or_trace(key):
    data = _menu()
    data["measured"][key] = "f" * 64
    with pytest.raises(ValueError, match="scope"):
        select_mtp_tiers(**data)


def test_require_one_control_and_distinct_measurements():
    data = _menu()
    bodies = data["measured"]["bodies"]
    del bodies[LARGE]
    with pytest.raises(ValueError, match="control"):
        select_mtp_tiers(**data)
    bodies[SMALL]["pairs"].append(_pair())
    with pytest.raises(ValueError, match="duplicate"):
        select_mtp_tiers(**data)
    bodies[SMALL]["resident_by_rank"][0] += 1
    with pytest.raises(ValueError, match="census"):
        select_mtp_tiers(**data)
    data["assignments"]["p"] = "c" * 64
    with pytest.raises(ValueError, match="unreplayed"):
        select_mtp_tiers(**data)


def test_same_loss_on_another_body_cannot_replace_the_tier_control():
    data = _menu()
    data["cases"]["small"]["pareto_curve"][0]["loss_ticks"] = 10
    del data["measured"]["bodies"][LARGE]
    with pytest.raises(ValueError, match="medium lacks"):
        select_mtp_tiers(**data)


def test_refuse_inconsistent_or_incomplete_replay_and_prefill_tiers():
    data = _menu()
    data["cases"]["medium"]["pareto_curve"][0]["loss_ticks"] = 9
    with pytest.raises(ValueError, match="inconsistent replay"):
        select_mtp_tiers(**data)
    data = _menu()
    data["measured"]["tiers"] = ["medium"]
    data["cases"]["small"]["complete"] = False
    with pytest.raises(ValueError, match="unreplayed"):
        select_mtp_tiers(**data)
    data["cases"]["small"]["complete"] = True
    data["cases"]["medium"].update(objective="prefill_ms", workload={})
    with pytest.raises(ValueError, match="decode tiers"):
        select_mtp_tiers(**data)
