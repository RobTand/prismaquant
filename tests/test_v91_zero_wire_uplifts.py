"""v91 zero-wire uplifts (#6457): tiered routed DP, LDLQ sigma, routed Hessian eps, unpacked 4K.

One CPU, under 512 MiB. Expected values are hand-derived in each test, not recomputed by the module under test.
"""
from fractions import Fraction
from itertools import product
import math
import pickle
import zlib

import numpy as np
import pytest
import torch

from prismaquant.digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from prismaquant.pact_campaign_io import DEFAULT_MOE_HESSIAN_EPS, routed_hessian_policy, write
from prismaquant.pact_routed_tiered_dp import DEFAULT_MIN_RUNG_Q256, TieredDPConfig, solve_owner_tiers
from tests.pact_campaign_checkout import put  # noqa: F401

TIERS = (512, 640, 768)


# Deliverable 1: tiered per-expert DP.

def test_dp_is_the_exact_brute_force_optimum_and_conserves_bits():
    rng = np.random.default_rng(6457)
    b2 = np.sort(rng.random((4, 3)) * 10, axis=1)[:, ::-1]
    avail = np.ones_like(b2, dtype=bool)
    owners = [(0,)] * 4
    config = TieredDPConfig()
    targets = (576, 640, 704)
    for (picks, total), target in zip(solve_owner_tiers(b2, avail, owners, targets, config), targets, strict=True):
        feasible = [ks for ks in product(range(3), repeat=4) if sum(TIERS[k] for k in ks) == 4 * target]
        best = min(sum(Fraction(b2[e, k]) for e, k in enumerate(ks)) for ks in feasible)
        chosen = sum(Fraction(b2[e, TIERS.index(q)]) for e, q in enumerate(picks))
        assert chosen == best == total
        assert sum(picks) == 4 * target and Fraction(sum(picks), 4) == target


def test_256_experts_conserve_every_default_target():
    rng = np.random.default_rng(1)
    b2 = np.sort(rng.random((256, 3)), axis=1)[:, ::-1]
    avail = np.ones_like(b2, dtype=bool)
    owners = [(0,)] * 256
    targets = (544, 576, 608, 640, 672, 704, 736)
    results = solve_owner_tiers(b2, avail, owners, targets, TieredDPConfig())
    for (picks, _), target in zip(results, targets, strict=True):
        assert sum(picks) == 256 * target and Fraction(sum(picks), 256) == Fraction(target)
        assert set(picks) <= set(TIERS)
    assert [loss for _, loss in results] == sorted((loss for _, loss in results), reverse=True)


def test_large_finite_b2_keeps_the_true_optimum():
    b2 = np.array([[1e308, 8e307], [8e307, 0.0]], dtype=float)
    avail = np.ones((2, 2), dtype=bool)
    ((picks, total),) = solve_owner_tiers(b2, avail, [(0,), (0,)], (640,), TieredDPConfig((512, 768)))
    assert picks == (512, 768) and total == Fraction(1e308)


def test_config_refusals():
    with pytest.raises(ValueError, match="min_rung_q256"):
        TieredDPConfig((384, 640, 896))
    assert TieredDPConfig((384, 640, 896), min_rung_q256=384).tier_rungs == (384, 640, 896)
    for bad in (dict(tier_rungs=(512,)), dict(tier_rungs=(640, 512)), dict(tier_rungs=(512, True)),
                dict(tier_rungs=[512, 640]), dict(min_rung_q256=True), dict(min_rung_q256=0)):
        with pytest.raises(ValueError):
            TieredDPConfig(**bad)


def test_uneven_tiers_refuse_unreachable_targets():
    # Slot costs (0, 2, 3) over two experts reach every total but 1, so R576 passes the modulus and is infeasible.
    losses = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=float)
    avail = np.ones((2, 3), dtype=bool)
    owners = [(0,), (0,)]
    cfg = TieredDPConfig((512, 768, 896))
    with pytest.raises(ValueError, match="not reachable"):
        solve_owner_tiers(losses, avail, owners, (576,), cfg)
    with pytest.raises(ValueError, match="exact slot total"):
        solve_owner_tiers(losses, avail, owners, (600,), cfg)
    mask = np.array([[True, False, True], [False, False, True]])
    ((picks, _),) = solve_owner_tiers(losses, mask, owners, (704,), cfg)
    assert picks == (512, 896)
    with pytest.raises(ValueError, match="not reachable"):
        solve_owner_tiers(losses, mask, owners, (640,), cfg)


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


DENSE = dict(source_keys={"model.layers.0.o_proj": "model.layers.0.o_proj.weight"}, expert_units={}, stacks={})
MOE = DENSE | dict(stacks={"moe": {}}, expert_units={"moe.0.w1": dict(tensor="moe.0.w1.weight")})


def _sigma_role(root, name, sigma=1.0, *, calibrated=True):
    blob = write(root, name, b"physical wire " + name.encode())
    settings = {} if sigma is None else dict(ldlq_sigma=sigma)
    return dict(file=name, rel_path=name, blob_sha256=blob["sha256"], source_wire_sha256=blob["sha256"],
                blob_bytes=blob["byte_count"], weight_wire_key=codec.sha256(name),
                identity=dict(calibration=dict(settings=settings) if calibrated else None))


def test_wire_damping_reads_each_calibrated_wire_identity(tmp_path):
    from prismaquant.pact_campaign_plan import require_wire_damping

    names = iter(range(1000))

    def check(plan, dense, expert=1.0, **options):
        n = next(names)
        catalog = {"f": {"model.layers.0.o_proj": _sigma_role(tmp_path, f"{n}-d", dense, **options),
                         "moe.0.w1": _sigma_role(tmp_path, f"{n}-e", expert)}}
        require_wire_damping(plan, catalog)

    check(MOE | dict(ldlq_sigma={"dense": 0.05}), 0.05)
    check(MOE | dict(ldlq_sigma="role_aware"), 0.05)
    check(MOE, 1.0)
    check(MOE, None)  # a wire that records no sigma used the default
    check(MOE, 1.0, calibrated=False)  # legacy unconfigured plans allow weights-only records
    # Only the verified embedding owner may omit calibration on a configured ldlq_sigma plan.
    emb_plan = MOE | dict(ldlq_sigma={"dense": 0.05}, embedding=dict(owner="model.embed_tokens"))
    require_wire_damping(emb_plan, {"f": {
        "model.layers.0.o_proj": _sigma_role(tmp_path, "emb-d", 0.05),
        "moe.0.w1": _sigma_role(tmp_path, "emb-e", 1.0),
        "model.embed_tokens": _sigma_role(tmp_path, "emb-w", 1.0, calibrated=False),
    }})
    with pytest.raises(ValueError, match="uncalibrated wire"):
        check(MOE | dict(ldlq_sigma={"dense": 0.05}), 1.0, calibrated=False)
    with pytest.raises(ValueError, match="uncalibrated wire"):
        require_wire_damping(emb_plan, {"f": {
            "model.layers.0.o_proj": _sigma_role(tmp_path, "uncal-d", 0.05),
            "moe.0.w1": _sigma_role(tmp_path, "uncal-e", 1.0, calibrated=False),
        }})
    for plan, dense, expert in ((MOE | dict(ldlq_sigma={"dense": 0.05}), 1.0, 1.0),
                                (MOE | dict(ldlq_sigma={"dense": 0.05}), None, 1.0),
                                (MOE | dict(ldlq_sigma="role_aware"), 0.05, 0.05),
                                (MOE, 0.05, 1.0)):
        with pytest.raises(ValueError, match="wire ldlq_sigma"):
            check(plan, dense, expert)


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

    def consume(label, b2, wire, plan=dict(stacks={}, lane="pqx")):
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
    # load_trace binds ids without the split checks: an unpacked manifest without its BOS declaration is refused there.
    unbound = {k: v for k, v in trace.manifest.items() if k not in ("bos_token_id", "max_bos_per_row")}
    with pytest.raises(TraceDisjointnessError, match="bos_token_id"):
        bind_ids(unbound, trace.ids, completion_mask=trace.completion_mask)


def test_unpacked_manifest_fields_and_4k_floor(tmp_path):
    from prismaquant.on_policy_traces import generate_pair, verify_disjoint, verify_published_traces
    from prismaquant.on_policy_sampling import Sampling
    from prismaquant.on_policy_traces import TraceConfig
    from prismaquant.on_policy_verify import TraceDisjointnessError, _manifest_fields, require_unpacked_4k_trace

    out = tmp_path / "pair"
    generate_pair(ShortPromptModel(_model_dir(tmp_path)), CycleSampler(), TraceConfig(16, 64, Sampling(0.7, 0.95, 32, 5),
                  packing="unpacked"), out, backend="hf", eval_target_tokens=32)
    cal, held = verify_published_traces(out)
    assert cal["packing"] == held["packing"] == "unpacked" and held["rows"] == 2
    for edit in (dict(packing="loose"), dict(max_sequences_per_row=2), dict(max_sequences_per_row=True),
                 dict(sequences=5), dict(skipped_short_sequences=-1), dict(max_bos_per_row=2),
                 dict(bos_token_id=None), dict(bos_token_id=True), dict(bos_token_id=-1), dict(max_bos_per_row=True)):
        with pytest.raises(TraceDisjointnessError, match="calibration.packing"):
            verify_disjoint(cal | edit, held)
    unbound = {k: v for k, v in cal.items() if k not in ("bos_token_id", "max_bos_per_row")}
    for missing in ("skipped_short_sequences", "bos_token_id", "max_bos_per_row"):
        with pytest.raises(TraceDisjointnessError, match="calibration.packing"):
            verify_disjoint({k: v for k, v in cal.items() if k != missing}, held)
    with pytest.raises(TraceDisjointnessError, match="calibration.packing"):
        _manifest_fields(unbound, "calibration", "calibration")
    # One tokenizer declares one BOS in both splits.
    with pytest.raises(TraceDisjointnessError, match="bos_token_id"):
        verify_disjoint(cal | dict(bos_token_id=7), held)
    floor = dict(packing="unpacked", max_sequences_per_row=1, seq_len=4096, rows=128, bos_token_id=1, max_bos_per_row=1)
    assert require_unpacked_4k_trace(floor) == floor
    bosless = floor | dict(bos_token_id=None, max_bos_per_row=0)
    assert require_unpacked_4k_trace(bosless) == bosless
    for edit in (dict(rows=127), dict(seq_len=2048, rows=256), dict(packing="packed"), dict(max_bos_per_row=2),
                 dict(max_sequences_per_row=2), dict(max_sequences_per_row=True), dict(seq_len=True),
                 dict(bos_token_id=None)):
        with pytest.raises(TraceDisjointnessError, match="unpacked rows"):
            require_unpacked_4k_trace(floor | edit)
    for missing in ("bos_token_id", "max_bos_per_row"):
        with pytest.raises(TraceDisjointnessError, match="unpacked rows"):
            require_unpacked_4k_trace({k: v for k, v in floor.items() if k != missing})
    with pytest.raises(TraceDisjointnessError, match="unpacked rows"):
        require_unpacked_4k_trace(cal)


class BoslessPromptModel(ShortPromptModel):
    """The same prompts from a tokenizer without BOS: token 1 is an ordinary token."""
    bos_token_id = None


def test_bosless_tokenizer_declares_null_and_zero(tmp_path):
    from prismaquant.on_policy_sampling import Sampling
    from prismaquant.on_policy_traces import TraceConfig, generate_pair, verify_published_traces

    out = tmp_path / "pair"
    generate_pair(BoslessPromptModel(_model_dir(tmp_path)), CycleSampler(), TraceConfig(16, 64, Sampling(0.7, 0.95, 32, 5),
                  packing="unpacked"), out, backend="hf", eval_target_tokens=32)
    for manifest in verify_published_traces(out):
        assert (manifest["bos_token_id"], manifest["max_bos_per_row"]) == (None, 0)


class ShortThenLongSampler(CycleSampler):
    """The first ``short`` draws are too short for a row; every later draw fills one."""

    def __init__(self, short):
        super().__init__()
        self.short = short

    def complete(self, request, sampling, seed):
        self.calls += 1
        return [(seed * 7 + k) % 300 + 3 for k in range(4 if self.calls <= self.short else 30)]


def test_unpacked_draw_never_samples_past_its_cap(tmp_path):
    # Two rows cap the draw at max(2 * 8, 2 + 32) = 34. Draw 34 fills one row; draw 35 is never requested.
    from prismaquant.on_policy_sampling import Sampling
    from prismaquant.on_policy_traces import TraceConfig, generate_trace

    sampler = ShortThenLongSampler(33)
    with pytest.raises(ValueError, match="33 of 34"):
        generate_trace(ShortPromptModel(_model_dir(tmp_path)), sampler, "calibration",
                       TraceConfig(16, 32, Sampling(0.7, 0.95, 32, 5), packing="unpacked"), backend="hf")
    assert sampler.calls == 34
    sampler = ShortThenLongSampler(32)
    trace = generate_trace(ShortPromptModel(_model_dir(tmp_path)), sampler, "calibration",
                           TraceConfig(16, 32, Sampling(0.7, 0.95, 32, 5), packing="unpacked"), backend="hf")
    assert (sampler.calls, trace.manifest["rows"], trace.manifest["skipped_short_sequences"]) == (34, 2, 32)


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
    calls = len(seen)
    # 524288 // 5000 = 104 whole rows retain 520,000 tokens; one new token cannot fill a 4096-token row.
    for flags in (["--seq-len", "2048"], ["--target-tokens", "262144"], ["--packing", "packed"],
                  ["--seq-len", "5000", "--max-new-tokens", "5000"], ["--max-new-tokens", "1"],
                  ["--seq-len", "8192", "--max-new-tokens", "4096"]):
        with pytest.raises(ValueError, match="--preset unpacked-4k"):
            traces.main([*base, "--preset", "unpacked-4k", *flags])
    assert len(seen) == calls
    assert traces.main([*base, "--packing", "unpacked", "--seq-len", "64"]) == 0
    assert (seen[-1].packing, seen[-1].seq_len) == ("unpacked", 64)


class LongPromptModel(ShortPromptModel):
    """The local HF backend: one object renders, decodes and samples 4096 completion tokens without BOS."""
    serving = CycleSampler.serving

    def complete(self, request, sampling, seed):
        return [(seed * 7 + k) % 300 + 3 for k in range(sampling.max_new_tokens)]


def test_cli_unpacked_4k_preset_publishes_a_checked_pair(tmp_path, monkeypatch):
    from prismaquant import on_policy_sampling, on_policy_traces as traces
    from prismaquant.on_policy_verify import TraceDisjointnessError, require_unpacked_4k_trace

    monkeypatch.setattr(on_policy_sampling, "HfModel", lambda *args, **kwargs: LongPromptModel(_model_dir(tmp_path)))
    out = tmp_path / "pair"
    assert traces.main(["generate", "--model", str(_model_dir(tmp_path)), "--out", str(out), "--preset", "unpacked-4k"]) == 0
    cal, held = traces.verify_published_traces(out)
    assert require_unpacked_4k_trace(cal) == cal and (cal["rows"], cal["seq_len"], cal["bos_token_id"]) == (128, 4096, 1)
    # The held-out split keeps its 32768-token default: 8 rows, below the calibration floor and exempt from it.
    assert (held["packing"], held["rows"], held["seq_len"]) == ("unpacked", 8, 4096)
    with pytest.raises(TraceDisjointnessError, match="unpacked rows"):
        require_unpacked_4k_trace(held)
    # Publication checks the calibration floor itself: a small unpacked draw is refused and nothing is published.
    from prismaquant.on_policy_sampling import Sampling
    small = tmp_path / "small"
    with pytest.raises(TraceDisjointnessError, match="unpacked rows"):
        traces.generate_pair(ShortPromptModel(_model_dir(tmp_path)), CycleSampler(), traces.TraceConfig(
            16, 64, Sampling(0.7, 0.95, 32, 5), packing="unpacked"), small, backend="hf", eval_target_tokens=32,
            require_calibration_4k=True)
    assert not small.exists()


AUTO = dict(window_source="auto_student_t5")
THRESHOLD = "window_source_kurtosis_threshold"
WINDOW = AUTO | {THRESHOLD: -2.5}


def test_window_source_canonicalization_and_partial_echoes():
    from prismaquant.pact_campaign_plan import wire_window_policy as policy

    for default in ({}, dict(window_source=None), dict(window_source="gaussian")):
        assert policy(default, {THRESHOLD: None}) == {}
    for raw, canonical in (("student_t:5", "student_t5"), ("student_t:3.0", "student_t:3"),
                           ("student_t:2.50", "student_t:2.5"), ("student_t:1e16", "student_t:1e+16"),
                           ("auto:gaussian,student_t:5E+0", "auto_student_t5"),
                           ("auto:student_t:5,gaussian,laplace", "auto:student_t5,gaussian,laplace")):
        assert policy(dict(window_source=raw), dict(window_source=canonical)) == dict(window_source=canonical)
    assert policy(AUTO, {THRESHOLD: 0.5}, {THRESHOLD: None}) == AUTO
    assert policy(WINDOW, {THRESHOLD: -2.5}, dict(window_source="auto:gaussian,student_t:5")) == WINDOW
    assert codec.encoded(policy(AUTO | {THRESHOLD: -0.0})) == codec.encoded(AUTO | {THRESHOLD: 0.0})
    for request in (dict(window_source=None), dict(window_source="student_t5"), {THRESHOLD: None}, {THRESHOLD: 0.5}):
        with pytest.raises(ValueError, match="window_source"):
            policy(WINDOW, request)
    for source in (None, "gaussian", "student_t5", "student_t:3", "laplace"):
        plan = dict(window_source=source)
        with pytest.raises(ValueError, match=THRESHOLD):
            policy(plan | {THRESHOLD: 0.5})
        with pytest.raises(ValueError, match=THRESHOLD):
            policy(plan, {THRESHOLD: 0.5})
    for value in (True, False, math.nan, math.inf, -math.inf, 10**400, "1"):
        with pytest.raises(ValueError, match=THRESHOLD):
            policy(AUTO, {THRESHOLD: value})
