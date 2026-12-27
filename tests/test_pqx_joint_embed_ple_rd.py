"""CPU lookup allocation. Each test needs one core and less than 1 GiB."""
from fractions import Fraction
from itertools import product
import json
import re

import pytest
import torch
from safetensors.torch import load_file, save_file
from vllm_pqx import ring, runtime_contract as rc
from vllm_pqx.spec import load_and_validate_checkpoint

from prismaquant import mul1_ring_encode as enc, pact_embedding, pqx_spec as spec, pqx_tiered_solve as tier
from prismaquant.digests import DIRECT_ASCII_STRICT as codec
from prismaquant.pact_campaign_io import read_pin, write
from prismaquant.pact_campaign_mixed import pqx_codec
from prismaquant.pact_campaign_prices import assemble_pqx_prices
from prismaquant.pact_v2_binder import WorkloadCaps, bind_pqx_problem, replay_pareto_v2, solve_and_publish_v2
from prismaquant.pqx_compile import compile_pqx_checkpoint
from prismaquant.pqx_embed_ple_pricing import (
    embed_tokens_candidate_menu, kl_surrogate_embed_tokens, kl_surrogate_ple, ple_candidate_menu,
    price_embed_tokens_unit, price_multi_ple_sidecar, price_ple_unit,
)
from prismaquant.pqx_native_encode import render_native_pqx_weight
from prismaquant.pqx_schedule import pqx_assignment_payload_bytes, pqx_cohorts, pqx_schedule_info, validate_pqx_assignment
from prismaquant.pqx_topology import pool_roster_sha256
from prismaquant.urtq_spec import format_urtq_name, render_urtq1
from tests.pqx_dsv41_fixtures import campaign, solve, text_config
from tests.pqx_release_fixtures import CONFIG, PRIVATE

EMBED, HOST = "model.embed_tokens", "BF16_HOST"
K4, K6, K8 = "MUL1_RING_K4", "MUL1_RING_K6", "MUL1_RING_K8"
UMA = ("BF16", K4, K6, K8)


def test_names_and_menus():
    for key in ("HOST_BF16_FORMAT", "UMA_HOST_REFUSAL", "UNDECLARED_HOST_REFUSAL"):
        assert getattr(spec, key) == getattr(pact_embedding, key)
    assert pqx_codec(K4) == pqx_codec(K6 + "_STREAMED") == "mul1_ring"
    assert pqx_codec(HOST) == "bf16_host"
    for memory in (True, None, False):
        extra = (HOST,) if memory is False else ()
        assert embed_tokens_candidate_menu(unified_memory=memory) == ple_candidate_menu(unified_memory=memory) == UMA + extra
        assert embed_tokens_candidate_menu(unified_memory=memory, tied=True) == ("BF16",) + extra
        assert ple_candidate_menu(unified_memory=memory, streamed=True) == tuple(f + "_STREAMED" for f in UMA[1:]) + extra
    for menu in (embed_tokens_candidate_menu, ple_candidate_menu):
        for formats in ([], [K6, K6], ["MUL1_RING_K9"], ["BF16_STREAMED"], ["FP8_E4M3"]):
            with pytest.raises(ValueError):
                menu(unified_memory=False, formats=formats)
        with pytest.raises(ValueError):
            menu(unified_memory=0)


@pytest.mark.parametrize("dim", (16, 48, 128, 256))
@pytest.mark.parametrize("k", range(1, 9))
def test_ple_ring(k, dim):
    w = torch.randn(3, dim, generator=torch.Generator().manual_seed(k))
    w[1] *= 2 ** -20
    w[2] *= 2 ** -60
    t = enc.encode_mul1_ring_ple(w, k, chunk_rows=2)
    assert t[0].any() and 0 < t[1, 0] < 1024 and not t[2].any()
    for streamed in (False, True):
        fmt = spec.format_mul1_ring_name(k, streamed=streamed)
        assert spec.parse_mul1_ring_ple_format_name(fmt) == (k, streamed)
        p = spec.pqx_ngram_bytes(3, dim, k, streamed=streamed)
        assert p.disk_bytes == t.nbytes and p.resident_bytes == (0 if streamed else t.nbytes)
    for dtype in (torch.half, torch.float32):
        ref = torch.empty_like(w, dtype=dtype)
        enc.dequant_mul1_ring_rows(t, k, None, None, ref, rotate=False)
        assert torch.equal(enc.decode_mul1_ring_ple(t, k, dim, dtype=dtype).view(torch.uint8), ref.view(torch.uint8))
        if dtype == torch.half:
            assert torch.equal(enc.decode_mul1_ring_ple(t, k, dim), ref.bfloat16())


def test_quadratic_errors_in_nats_per_token():
    g = torch.Generator().manual_seed(9)
    a, b = torch.randn(2, 3, 16, generator=g, dtype=torch.double)
    p = torch.tensor([0.5, 0.375, 0.125], dtype=torch.double)
    x = torch.randn(5, 16, generator=g, dtype=torch.double)
    f = torch.rand(3, 16, generator=g, dtype=torch.double)
    for fn, hits in ((kl_surrogate_embed_tokens, p), (kl_surrogate_ple, p * 2), (kl_surrogate_ple, p / 4)):
        assert fn(a, a, hits, hessian=x.T @ x) == fn(a, a, hits, diag_fisher=f) == 0.
        for args, mats in [(dict(hessian=x.T @ x), [x.T @ x] * 3), (dict(diag_fisher=f[0]), [f[0].diag()] * 3),
                           (dict(diag_fisher=f), [row.diag() for row in f])]:
            expected = sum(q * (d @ h @ d) for q, d, h in zip(hits, b - a, mats)) / 2
            assert abs(fn(a, b, hits, **args) - expected.item()) < 1e-12


def test_invalid_surrogate_and_prices():
    a, p, f = torch.zeros(2, 16), torch.ones(2) / 2, torch.ones(16)
    for args in ({}, dict(hessian=torch.eye(16), diag_fisher=f), dict(hessian=-torch.eye(16)),
                 dict(hessian=torch.eye(16).roll(1, 0)), dict(diag_fisher=-f), dict(diag_fisher=f * torch.inf),
                 dict(hessian=torch.eye(2)), dict(diag_fisher=f[1:])):
        with pytest.raises(ValueError):
            kl_surrogate_embed_tokens(a, a, p, **args)
    for probs in (p * 2, torch.tensor([-1, 2]), p * torch.nan, p[:1]):
        with pytest.raises(ValueError):
            kl_surrogate_embed_tokens(a, a, probs, diag_fisher=f)
    for b in (a * torch.nan, a[:1], a[0]):
        with pytest.raises(ValueError):
            kl_surrogate_ple(a, b, p, diag_fisher=f)
    for hits in (p * 0, p * 1.5, -p, p * torch.inf):
        with pytest.raises(ValueError, match="row_hits"):
            kl_surrogate_ple(a, a, hits, diag_fisher=f)
    for dim in (17, 272):
        with pytest.raises(ValueError, match="PLE"):
            price_ple_unit("t", torch.ones(1, dim), unified_memory=None, formats=["BF16"])
    with pytest.raises(ValueError, match="256"):
        price_embed_tokens_unit(EMBED, a, unified_memory=None)
    for prices in ({K4: 0}, {"BF16": 1, K4: 0}, {"BF16": 0, K4: -1}, {"BF16": 0, K4: float("inf")}):
        with pytest.raises(ValueError, match="measured_kl"):
            price_ple_unit("t", a, unified_memory=None, formats=["BF16", K4], measured_kl=prices)
    with pytest.raises(ValueError, match="measured_kl"):
        price_ple_unit("t", a, unified_memory=None, formats=[K4], measured_kl={K4: 1}, row_hits=p, diag_fisher=f)


def _assemble(root, units, prices, **fields):
    ref = write(root, "costs.json", codec.encoded(dict(per_unit=prices)))
    plan = dict(units=units, compat_profile="extended", sensitivity=[ref], **fields)
    result = assemble_pqx_prices(plan, root, root)
    return read_pin(root, read_pin(root, result)["schedule"])


def _solve(root, schedule, cap):
    ref = write(root, "arm.json", codec.encoded(schedule))
    inputs = tier._case(root, ref, dict(resident_caps=[cap]))
    doc = solve_and_publish_v2(**inputs)
    assert doc["status"] == "complete"
    raw = codec.encoded(doc)
    assert codec.encoded(solve_and_publish_v2(**inputs)) == raw
    check, = replay_pareto_v2(doc, raw, codec.sha256(doc), point_id=None, **inputs)
    point, = doc["points"]
    assert check.point_id == point["point_id"] and check.frontier_sha256 == codec.sha256(doc)
    info = pqx_schedule_info(schedule, verify_options=True)
    assert pqx_assignment_payload_bytes(point["assignment"], info) == point["wire_bytes"]
    return doc, point


@pytest.mark.parametrize("fixed", [dict(unified_memory=True), dict(unified_memory=None), {}])
@pytest.mark.parametrize("kind,name,menu", [("embed_tokens", EMBED, embed_tokens_candidate_menu), ("ple", "p", ple_candidate_menu)])
def test_host_needs_declared_discrete_memory(tmp_path, kind, name, menu, fixed):
    memory = fixed.get("unified_memory")
    msg = re.escape(spec.UMA_HOST_REFUSAL if memory else spec.UNDECLARED_HOST_REFUSAL)
    units = {name: dict(structure=kind, out_features=2, in_features=256)}
    prices = {name: {HOST: dict(b2=0., shape=[2, 256])}}
    with pytest.raises(ValueError, match=msg):
        menu(unified_memory=memory, formats=[HOST])
    with pytest.raises(ValueError, match=msg):
        validate_pqx_assignment({name: HOST}, units, {}, True, 1, unified_memory=memory)
    with pytest.raises(ValueError, match=msg):
        _assemble(tmp_path / "bad", units, prices, **fixed)
    doc = _assemble(tmp_path, units, prices, unified_memory=False)
    doc["fixed"] = fixed
    with pytest.raises(ValueError, match=msg):
        bind_pqx_problem(doc, WorkloadCaps(None, (1024,), None, None))


def test_tied_and_invalid_lookups(tmp_path):
    w = torch.zeros(4, 256)
    unit, prices = price_embed_tokens_unit(EMBED, w, unified_memory=True, tied=True)
    assert list(prices) == ["BF16"] and prices["BF16"]["b2"] == 0
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        embed_tokens_candidate_menu(unified_memory=False, tied=True, formats=[K4])
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        price_embed_tokens_unit(EMBED, w, unified_memory=True, tied=True, formats=[K4])
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        _assemble(tmp_path, {EMBED: unit}, {EMBED: {K4: dict(b2=0, shape=[4, 256])}})
    for name, fmt, change in [(EMBED, K4, {}), ("other", "BF16", {}), (EMBED, "BF16", dict(tp_axis="row")),
                              (EMBED, "BF16", dict(has_bias=True)), (EMBED, K6 + "_STREAMED", dict(tied=False)),
                              ("p", K4, dict(structure="ple", tp_axis="column")), ("p", "URTQ1_KA4_M0000", dict(structure="ple"))]:
        with pytest.raises(ValueError):
            validate_pqx_assignment({name: fmt}, {name: unit | change}, {}, True, 1)
    with pytest.raises(ValueError, match="fused"):
        pqx_cohorts({EMBED: unit, "p": dict(structure="ple")}, True, fused=[(EMBED, "p")])


def test_tied_bytes_charge_the_cap_but_stay_out_of_bpp(tmp_path):
    unit, prices = price_embed_tokens_unit(EMBED, torch.zeros(4, 256), unified_memory=None, tied=True)
    units = {EMBED: unit, "proj": dict(structure="dense", in_features=256, out_features=16)}
    schedule = _assemble(tmp_path, units, {EMBED: prices, "proj": {"BF16": dict(b2=0)}}, unified_memory=None)
    doc, point = _solve(tmp_path, schedule, 10240)
    assert point["wire_bytes"] == 10240 and point["resident_by_rank"] == [10240]
    result = tier.arm_result(doc, dict(units=units, quantizable_params=4096), dict(envelope=None, bytes_outside_weights=[0]))
    assert result["bpp"] == "16" and result["embed_tokens"] == {EMBED: "BF16"} and "ple" not in result


def test_streamed_rows_and_explicit_owners(tmp_path):
    w = torch.ones(4, 48)
    u, prices = price_ple_unit("t", w, unified_memory=True, formats=["BF16", K4, K4 + "_STREAMED"],
                               row_hits=torch.full((4,), 0.25), diag_fisher=torch.ones(48), ranks=[0, 2])
    assert prices[K4]["b2"] == prices[K4 + "_STREAMED"]["b2"] > 0
    assert validate_pqx_assignment({"t": K4}, {"t": u}, {}, True, 3) == (104, (104, 0, 104))
    for fmt, size in (("BF16", 384), (K4, 104)):
        assert validate_pqx_assignment({"t": fmt}, {"t": u | dict(streamed=True)}, {}, True, 3) == (size, (0, 0, 0))
    for i, change in enumerate((dict(shape=[4, 16]), dict(b2=-1), dict(b2=True), dict(disk_bytes=0))):
        with pytest.raises(ValueError, match="B2"):
            _assemble(tmp_path / str(i), {"t": u}, {"t": {K4: prices[K4] | change}}, fixed_resident=[0] * 3)
    for ranks in ([0, 0], [True], [-1], []):
        with pytest.raises(ValueError, match="owner"):
            price_ple_unit("t", w, unified_memory=True, formats=["BF16"], ranks=ranks)


def test_partition_streaming_and_double_counts(tmp_path):
    units = {EMBED: dict(structure="embed_tokens", rank=0, in_features=256, out_features=4),
             "layers.1.p": dict(structure="ple", rank=1, in_features=48, out_features=8)}
    part = dict(stages=[dict(layers=[0]), dict(layers=[1], lm_head=True)])
    prices = {EMBED: {"BF16": dict(b2=0, shape=[4, 256])},
              "layers.1.p": {K6 + "_STREAMED": dict(b2=0.1, shape=[8, 48]), K4: dict(wire_health="bad")}}
    doc = _assemble(tmp_path, units, prices, partition=part, fixed_resident=[0, 0])
    info = pqx_schedule_info(doc, verify_options=True)
    assert info.escaped_formats == {K4} and not info.roles
    assert validate_pqx_assignment({EMBED: "BF16", "layers.1.p": K6 + "_STREAMED"}, units, {}, True, 2) == (2352, (2048, 0))
    for name in units:
        with pytest.raises(ValueError, match="partition rank"):
            spec.pqx_check_partition(part, units | {name: units[name] | dict(rank=1 - units[name]["rank"])}, 2)
    for extra in [dict(embedding=dict(vocab_size=4, hidden_size=256)), dict(ngram=dict(rows=8, dim=48, bits=6)),
                  dict(tables=[dict(kind="embedding", tier="local_nvme", vocab_size=4, hidden_size=256)]),
                  *(dict(tables=[dict(kind="raw", tier="local_nvme", tensor=n, disk_bytes=2)])
                    for n in (EMBED + ".weight", "layers.1.p", "layers.1.p.weight"))]:
        with pytest.raises(ValueError, match="duplicate fixed"):
            pqx_schedule_info(doc | dict(fixed=doc["fixed"] | extra))


def test_vocabulary_shards_replicate_signs(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    w = torch.randn(6, 512, generator=torch.Generator().manual_seed(6))
    _, planes = enc.encode_mul1_ring_embedding(w, 6)
    t, s = planes["trellis"], planes["signs"]
    layout = ring.validate_embed_ring_spec(EMBED, t.shape, "I16", s.shape, "F16", 512)
    units = {EMBED: dict(structure="embed_tokens", tp_axis="column", in_features=512, out_features=6)}
    local = []
    for rank in range(2):
        layer = torch.nn.Module()
        layer.num_embeddings_per_partition, layer.vocab_start_index = 3, rank * 3
        method = ring.PqxRingEmbeddingMethod(layout)
        method.create_weights(layer, 512, [3], 512, 6, torch.bfloat16)
        for name, param in layer.named_parameters():
            param.weight_loader(param, planes[name])
        method.process_weights_after_loading(layer)
        assert torch.equal(layer.signs, s) and torch.equal(layer.trellis, t.chunk(2)[rank])
        local.append(sum(p.nbytes for p in layer.parameters()))
    assert validate_pqx_assignment({EMBED: K6}, units, {}, True, 2) == (t.nbytes + s.nbytes, tuple(local))
    assert validate_pqx_assignment({EMBED: "BF16"}, units, {}, True, 2) == (6144, (3072, 3072))
    with pytest.raises(ValueError, match="uneven"):
        validate_pqx_assignment({EMBED: K6}, units, {}, True, 4)

def _decoder(g):
    """Two layers. Gaussian outputs with unit variance give KL equal to half the squared change in the mean."""
    units, costs = {}, {}
    for layer in range(2):
        prefix = f"model.layers.{layer}"
        name = prefix + ".attn.q_proj"
        w = (torch.randn(16, 256, generator=g) / 16).bfloat16()
        x = torch.randn(64, 256, generator=g).double()
        delta = render_native_pqx_weight("FP8_E4M3", w).double() - w.double()
        units[name] = dict(structure="dense", in_features=256, out_features=16)
        costs[name] = {"FP8_E4M3": dict(b2=(x @ delta.T).square().sum().item() / 128), "BF16": dict(b2=0.)}
        for expert, role in product(range(2), ("gate", "up", "down")):
            name = f"{prefix}.mlp.experts.{expert}.{role}_proj"
            i, o = (16, 256) if role == "down" else (256, 16)
            units[name] = dict(structure="routed_moe", in_features=i, out_features=o)
            t = torch.randint(-32768, 32768, (i // 16, o // 16, 32), generator=g, dtype=torch.int16)
            y = render_urtq1(t, torch.full((i,), i ** -0.5).half(), torch.ones(o).half(), 2)
            # The BF16 source rounds the codebook values. Each expert sees half of the 64 tokens.
            x = torch.randn(32, i, generator=g).double()
            loss = (x @ (y.double() - y.bfloat16().double()).T).square().sum().item() / 128
            costs[name] = {format_urtq_name(2): dict(b2=loss, guard=dict(reasons=[]))}
    return units, costs


def test_joint_frontier(tmp_path):
    g = torch.Generator().manual_seed(6582)
    units, costs = _decoder(g)
    decoder = codec.encoded(costs)
    w = (torch.randn(15, 256, generator=g) / 16).bfloat16()
    units[EMBED], costs[EMBED] = price_embed_tokens_unit(
        EMBED, w, unified_memory=False, token_probs=torch.full((15,), 1 / 15, dtype=torch.double), diag_fisher=torch.ones(256))
    tables = {f"ple_{i}": dict(weight=(torch.randn(8, 64, generator=g) / 8).bfloat16(), row_hits=torch.full((8,), hits / 8))
              for i, hits in enumerate((1., 1 / 8))}
    side, prices = price_multi_ple_sidecar(tables, unified_memory=False, diag_fisher=torch.ones(64))
    assert decoder == codec.encoded({n: costs[n] for n in units if n != EMBED})
    units.update(side)
    costs.update(prices)
    for n in (EMBED, *side):
        row = costs[n]
        assert row[K4]["b2"] > row[K6]["b2"] > row[K8]["b2"] > row["BF16"]["b2"] == row[HOST]["b2"] == 0
        assert row[HOST]["resident_bytes"] == 0

    # Independent inventory of 12 routed planesets, 2 expert maps, 2 FP8 linears, BF16 input and two K4 tables.
    routed = 12 * sum(map(rc.aligned_slab_slot, (1024, 512, 32))) + 2 * rc.urtq1_moe_table_bytes(2, 3, 2)
    cap = routed + 2 * (4096 + 64) + 15 * 512 + 2 * 8 * 34
    losses, points = {}, {}
    for label in ("BF16", K8, "joint", "discrete"):
        root = tmp_path / label
        menus = {n: {f: v for f, v in row.items() if label == "discrete" or f != HOST} for n, row in costs.items()}
        if label in ("BF16", K8):
            menus[EMBED] = {label: menus[EMBED][label]}
        schedule = _assemble(root, units, menus, unified_memory=label != "discrete", runtime="vllm-pqx",
                             must_understand=["per_expert_mixed_k"])
        info = pqx_schedule_info(schedule)
        experts, _, grouped, _ = tier.routed_menus(schedule, info, (512,))
        arm = tier.pin_routed_rungs(schedule, experts, grouped, [512] * len(experts))
        doc, point = _solve(root, arm, cap)
        picks = point["assignment"]
        # Enumerate every feasible assignment directly from the measured rows and physical tensor sizes.
        def size(n, f):
            if n in side or n == EMBED:
                return costs[n][f]["resident_bytes"]
            return 0 if n in info.roles else 8192 if f == "BF16" else 4160

        feasible = [(sum(Fraction(menus[n][f]["b2"]) for n, f in zip(menus, choice)), resident)
                    for choice in product(*menus.values())
                    if (resident := routed + sum(size(n, f) for n, f in zip(menus, choice))) <= cap]
        loss = Fraction(point["loss"], doc["loss_scale"])
        assert (loss, point["resident_by_rank"][0]) == min(feasible)
        assert loss == sum(Fraction(costs[n][f]["b2"]) for n, f in picks.items())
        losses[label], points[label] = loss, point
        print(label, "nats/token", float(loss), loss, "cap", cap, "resident", point["resident_by_rank"][0],
              "wire", point["wire_bytes"], "choices", {n: f for n, f in picks.items() if n not in info.roles})
    assert losses["discrete"] < losses["joint"] < min(losses["BF16"], losses[K8])
    assert tier.extract_component_choices(points["joint"]["assignment"], units) == {
        "embed_tokens": {EMBED: K6}, "ple": {"ple_0": K6, "ple_1": K4}}
    assert all(points["discrete"]["assignment"][n] == HOST for n in (EMBED, *side))
    for base, better in (("BF16", "joint"), (K8, "joint"), ("joint", "discrete")):
        print(base, "to", better, "gain_percent", float(100 * (1 - losses[better] / losses[base])))


def test_solver_checkpoint_and_compiler_seed(tmp_path):
    g = torch.Generator().manual_seed(72)
    w = torch.randn(4, 256, generator=g).bfloat16()
    unit, prices = price_embed_tokens_unit(EMBED, w, unified_memory=True, seed=23,
                                           token_probs=torch.full((4,), 0.25), diag_fisher=torch.ones(256))
    units = {EMBED: unit, "lm_head": dict(structure="dense", in_features=256, out_features=4)}
    schedule = _assemble(tmp_path, units, {EMBED: prices, "lm_head": {"BF16": dict(b2=0)}},
                         runtime="vllm-pqx", unified_memory=True)
    _, point = _solve(tmp_path, schedule, 2048 + 4 * 194 + 512)
    source, out = tmp_path / "src", tmp_path / "out"
    source.mkdir()
    save_file({EMBED + ".weight": w, "lm_head.weight": torch.ones_like(w)}, source / "model.safetensors")
    (source / "config.json").write_text(json.dumps(dict(CONFIG, tie_word_embeddings=False, vocab_size=4, hidden_size=256)))
    allocation = tier.compile_allocation_for_components(point["assignment"], units, seed=23)
    assert allocation == {EMBED: dict(format=K6, seed=23)}
    with pytest.raises(ValueError, match="seed"):
        tier.compile_allocation_for_components(point["assignment"], units, seed=24)
    allocation["lm_head"] = dict(format="BF16")
    compile_pqx_checkpoint(source, tmp_path / "pool", allocation, out, private=PRIVATE)
    assert load_and_validate_checkpoint(out).leaves[EMBED].is_ring_embedding
    tensors = load_file(out / "model.safetensors")
    assert sum(t.nbytes for t in tensors.values()) == point["wire_bytes"] == point["resident_by_rank"][0]
    decoded = enc.decode_mul1_ring_embedding(tensors[EMBED + ".trellis"], tensors[EMBED + ".signs"], 6)
    assert prices[K6]["b2"] == (decoded.double() - w.double()).square().sum().item() / 8
    assert tier.compile_allocation_for_components({EMBED: HOST}, units) == {}
    assert tier.compile_allocation_for_components({EMBED: "BF16"}, units) == {EMBED: dict(format="BF16")}


def test_linear_only_baseline(tmp_path):
    """The canonical schedule, scope, point and summary of the parent commit efa710fb."""
    units = {"proj": dict(structure="dense", in_features=256, out_features=64)}
    schedule = _assemble(tmp_path, units, {"proj": {"BF16": dict(b2=0), "FP8_E4M3": dict(b2=0.125)}})
    assert codec.sha256(schedule) == "188fa88c50c9236ad5f673ff91e085db36dc5995cd5e6b365884aac96d4906a6"
    assert pqx_schedule_info(schedule).scope_digest == "fc20815124fd489877fbc73fc6f6602e98d826768e85a250b9877c9db8407fe6"
    doc, point = _solve(tmp_path, schedule, 20000)
    assert point["assignment"] == {"proj": "FP8_E4M3"}
    assert point["point_id"] == "029cb0050ef9d2aa18ef181fb7e00f6646349b832b5fa9039d793000b43751d9"
    result = tier.arm_result(doc, dict(units=units, quantizable_params=16384), dict(envelope=None, bytes_outside_weights=[0]))
    assert result == dict(status="complete", loss=1, loss_scale=8, wire_bytes=16640, resident_by_rank=[16640],
                          bpp="65/8", payload_bpp=8.125, dense_mix="other", required_mem_available_bytes=[16640])

def test_approved_pool_plus_lookup_prices_and_verified_arm(tmp_path, monkeypatch):
    monkeypatch.setattr("prismaquant.pact_campaign_io.CONTAINER_MARKERS", ())
    monkeypatch.delenv("PACT_IMAGE_DIGEST", raising=False)
    cfg = text_config(hidden_size=256)
    plan, docs = campaign(tmp_path, text=cfg)
    directory = tmp_path / "plan"
    topology = json.loads((directory / "topology.json").read_bytes())
    decision = json.loads((tmp_path / "decision.json").read_bytes())
    method = decision["evidence"]["b2"]
    prices = {}
    plan["lookup_prices"] = dict(per_unit=prices, fit_ids_sha256=method["draw_sha256"], completion_mask_sha256=method["mask_sha256"])
    name = "layers.0.engram.embed"
    for n, fn, shape in (("embed", price_embed_tokens_unit, (256, 256)), (name, price_ple_unit, (cfg["engram_num_embeddings"][0], 32))):
        plan["units"][n], prices[n] = fn(n, torch.zeros(shape), unified_memory=True, formats=[K4, K6], measured_kl={K4: 0.01, K6: 0.001})
        plan["tables"] = [t for t in plan["tables"] if t["tensor"] != n + ".weight"]
        plan["quantizable_params"] += shape[0] * shape[1]
        topology["blocks"].append(dict(module=n, members=[n], candidate_formats=[[K4, K4], [K6, K6]]))
    plan["topology_sha256"] = codec.sha256(topology)
    plan["roster_sha256"] = pool_roster_sha256(*(plan[k] for k in ("config_sha256", "index_sha256", "units", "source_keys", "source_rows", "expert_units")),
                                              {b["module"]: [f for _, f in b["candidate_formats"]] for b in topology["blocks"]})
    decision["plans"]["tp1"] = codec.sha256(plan)
    decision["evidence"]["roster_sha256"] = plan["roster_sha256"]
    for d in docs:
        d["evidence"] = decision["evidence"]
    for path, doc in ((directory / "plan_inputs.json", plan), (directory / "topology.json", topology), (tmp_path / "decision.json", decision)):
        path.write_bytes(codec.encoded(doc))
    summary = solve(tmp_path, docs, target_rungs=[336], uniform_rungs=[])
    arm, assignment = tier.verify_arm(summary, tmp_path / "solved", plan, "tier-336")
    assert arm["embed_tokens"] == {"embed": K6} and arm["ple"] == {name: K6}
    assert assignment[name] == assignment["embed"] == K6 and arm["dense_mix"] == "envelope"
    assert arm["use"] == "experiment"
    arm["ple"][name] = K4
    with pytest.raises(ValueError, match="summary row"):
        tier.verify_arm(summary, tmp_path / "solved", plan, "tier-336")
