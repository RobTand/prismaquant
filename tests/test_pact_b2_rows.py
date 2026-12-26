"""Stage 1 B2 precision and per-sequence rows (T-B2-1..3, T-TAIL-1, T-JOINT-1)."""
import itertools

import numpy as np
import pytest
import torch

from prismaquant.pact_b2_rows import B2Rows, joint_b2, sequence_tails
from prismaquant.pact_campaign_probe import measure_b2

A4, A2 = "URTQ1_KA4_M0000", "URTQ1_KA2_M0000"
U = 2.0 ** -24  # FP32 unit roundoff


def _sequential(values):
    total = 0.0
    for value in values:  # Python 3.12 sum() compensates; B2 accumulates left to right.
        total += value
    return total


def _b2(renders, windows, probes, fmts=(A4,), rows=None):
    fit = torch.zeros(len(windows), 1, dtype=torch.long)
    return measure_b2(fit, {}, renders, list(fmts), {}, probes, windows=windows, sequence_rows=rows)[0]


def test_all_sign_vectors_give_the_exact_quadratic_form():
    """T-B2-1: with all 16 sign vectors, B2 = 1/2 vec(dW)^T ((x x^T) kron J^T J) vec(dW) exactly."""
    j = torch.tensor([[2., -1, 0, 1], [1, 3, -2, 0], [0, 1, 1, -1], [-1, 0, 2, 2]])
    dw, x = torch.tensor([[1.], [-2.], [3.], [1.]]), torch.tensor([[3.]])
    signs = torch.tensor(list(itertools.product((-1., 1.), repeat=4)))
    g = (signs @ j).reshape(16, 1, 4)
    b2 = _b2({("p", A4): dw}, [[(("p",), x, (torch.zeros(4, 1),), g)]], 16)[("p", A4)]
    f = torch.kron(x.double() @ x.double().T, j.double().T @ j.double())
    assert b2 == 0.5 * float(dw.double().reshape(-1) @ f @ dw.double().reshape(-1))


def test_fp32_render_subtracts_in_fp32_and_a_source_dtype_render_keeps_its_contract():
    """258 - (1 + 2^-7) is exact in FP32. In BF16 it rounds to 256: the source-dtype contract of other lanes."""
    source, rendered = torch.tensor([[1 + 2 ** -7]], dtype=torch.bfloat16), torch.tensor([[258.]])
    b2 = _b2({("p", A4): rendered}, [[(("p",), torch.ones(1, 1, dtype=torch.bfloat16), (source,), torch.ones(1, 1, 1))]], 1)
    assert b2[("p", A4)] == (258 - (1 + 2 ** -7)) ** 2 / 2
    b2 = _b2({("p", A4): rendered.bfloat16()}, [[(("p",), torch.ones(1, 1), (source,), torch.ones(1, 1, 1))]], 1)
    assert b2[("p", A4)] == 256.0 ** 2 / 2


def test_weight_delta_contract_is_versioned_per_format_and_mixed_versions_are_different_draws():
    from prismaquant.pact_campaign_probe import FP32_DELTA, SOURCE_DTYPE_DELTA, weight_delta_fields
    from prismaquant.pact_continuous_surface import measurement_protocol, weight_delta_contracts

    assert weight_delta_fields(["BF16", "TESSERA_BF16_K1_R1024"]) == dict(weight_delta_contract=SOURCE_DTYPE_DELTA)
    fields = weight_delta_fields([A4, "EXL3_K3", "BF16"])
    assert fields == dict(weight_delta_contracts={A4: FP32_DELTA, "BF16": SOURCE_DTYPE_DELTA, "EXL3_K3": FP32_DELTA})
    doc = dict(total_seqs=2, k_probes=4, seed_base=7, seq_len=8, token_scope="all", gate_estimator="swiglu_finite_delta_v1", probe_distribution="rademacher",
               temperature=1.0, components=["W", "A", "WA"])
    old, new = (dict(doc, per_unit={"u": {"EXL3_K3": {}}}, **f) for f in (dict(weight_delta_contract=SOURCE_DTYPE_DELTA),
                                                                         fields))
    assert measurement_protocol(old) == measurement_protocol(new)  # One probe draw ...
    assert weight_delta_contracts(old) != weight_delta_contracts(new)  # ... priced under two precision contracts.


def test_exl3_decode_applies_scales_in_fp32_when_fp32_is_requested():
    from prismaquant.pqx_pool import decode_linear_tensors
    from prismaquant.pqx_spec import MUL1_MULTIPLIER

    class Ones:
        had_k = had_n = 128

        def reconstruct(self, w, wire, rate, first, second):
            w.fill_(1 + 2 ** -10)

        def preapply_had_l_(self, w, k):
            return w

        def preapply_had_r_(self, w, n):
            return w

    scale = torch.full((128,), 1 + 2 ** -10, dtype=torch.float16)
    tensors = {"trellis": torch.zeros(8, 8, 32, dtype=torch.int16), "suh": scale, "svh": scale,
               "mul1": torch.tensor(MUL1_MULTIPLIER - 2 ** 32, dtype=torch.int32)}
    fp32 = decode_linear_tensors(tensors, 128, 128, 2, dtype=torch.float32, backend=Ones(), device="cpu")
    exact = (torch.tensor(1 + 2 ** -10) * (1 + 2 ** -10)) * (1 + 2 ** -10)
    assert fp32.dtype == torch.float32 and torch.equal(fp32, torch.full((128, 128), float(exact)))
    half = decode_linear_tensors(tensors, 128, 128, 2, dtype=torch.float16, backend=Ones(), device="cpu")
    assert not torch.equal(half.float(), fp32)  # The FP16 request keeps the FP16 scale products.


def _case(seed, sequences=5, probes=3, tokens=4, k=8, n=6, skip=(2,)):
    gen = torch.Generator().manual_seed(seed)
    weight = torch.randn(n, k, generator=gen).bfloat16()
    renders = {("p", f): (weight.float() + 0.1 * torch.randn(n, k, generator=gen)) for f in (A4, A2)}
    xs = [torch.randn(tokens, k, generator=gen).bfloat16() for _ in range(sequences)]
    gs = [torch.randn(probes, tokens, n, generator=gen) for _ in range(sequences)]
    windows = [[] if s in skip else [(("p",), xs[s], (weight,), gs[s])] for s in range(sequences)]
    return weight, renders, xs, gs, windows


def _bound(k, t, n):
    """Relative FP32 bound fixed before the run: one K-term GEMM, one T*N-term reduction and one rounding of dW."""
    return 2 * (k + t * n + 1) * U


def test_per_sequence_rows_sum_to_b2_bit_for_bit():
    """T-B2-2, and the signed rows and the online gradient against an FP64 brute force."""
    weight, renders, xs, gs, windows = _case(11)
    rows = B2Rows(5, 3)
    b2 = _b2(renders, windows, 3, (A4, A2), rows)
    out, b, live = rows.result(), _bound(8, 4, 6), (0, 1, 3, 4)
    for fmt in (A4, A2):
        row = out["p", fmt]
        assert _sequential(row["b2_seq"].tolist()) == b2["p", fmt] and row["b2_seq"][2] == 0 and not row["z"][2].any()
        w_hat, dw = renders["p", fmt].double(), renders["p", fmt].double() - weight.double()
        grad, slack = torch.zeros(6, dtype=torch.float64), torch.zeros(6, dtype=torch.float64)
        for s in live:
            x, g = xs[s].double(), gs[s].double()
            z, z_abs = (torch.einsum("ptn,tn->p", a, c) for a, c in ((g, x @ dw.T), (g.abs(), x.abs() @ dw.abs().T)))
            v, v_abs = (torch.einsum("ptn,tn->pn", a, c) for a, c in ((g, x @ w_hat.T), (g.abs(), x.abs() @ w_hat.abs().T)))
            assert ((row["z"][s] - z).abs() <= b * z_abs).all()
            grad += z @ v / 3
            slack += (z.abs() @ (b * v_abs) + (b * z_abs) @ v.abs() + (b * z_abs) @ (b * v_abs)) / 3
        assert ((row["b2_grad_out"] - grad).abs() <= slack).all()


def test_out_fold_score_equals_the_explicitly_rendered_folded_weight():
    """T-B2-3. Both scores carry the ``_bound`` error of their own GEMMs, and the explicit render adds one FP32
    rounding of each folded weight: |z_fold - z_explicit| <= 2 b sum |g| |x| (|dW'| + |W_hat'|)."""
    weight, renders, xs, gs, windows = _case(23, skip=())
    alpha = 0.05 * torch.randn(6, generator=torch.Generator().manual_seed(5))
    rows = B2Rows(5, 3, folds={("p", A4): alpha})
    _b2({("p", A4): renders["p", A4]}, windows, 3, (A4,), rows)
    folded = (renders["p", A4].double() * (1 + alpha.double())[:, None]).float()
    explicit = B2Rows(5, 3)
    _b2({("p", A4): folded}, windows, 3, (A4,), explicit)
    got, want = rows.result()["p", A4], explicit.result()["p", A4]
    dw_abs = (folded.double() - weight.double()).abs() + folded.double().abs()
    delta = torch.stack([2 * _bound(8, 4, 6) * torch.einsum("ptn,tn->p", g.double().abs(), x.double().abs() @ dw_abs.T)
                         for g, x in zip(gs, xs)])
    z_fold = torch.stack([got["z"][s] + got_v for s, got_v in enumerate(
        torch.einsum("ptn,tn->pn", g.double(), x.double() @ renders["p", A4].double().T) @ alpha.double()
        for g, x in zip(gs, xs))])
    assert ((z_fold - want["z"]).abs() <= delta).all()
    bound = float(((2 * want["z"].abs() * delta + delta ** 2) / 6).sum())
    assert abs(got["b2_fold"] - _sequential(want["b2_seq"].tolist())) <= bound
    assert torch.allclose(got["b2_fold_seq"], want["b2_seq"], rtol=0, atol=bound)


def test_rows_refuse_an_early_stopped_or_incomplete_draw():
    weight, renders, xs, gs, windows = _case(3)
    with pytest.raises(ValueError, match="every window"):
        _b2(renders, windows, 3, (A4,), B2Rows(4, 3))
    with pytest.raises(ValueError, match="every window"):
        _b2(renders, windows, 3, (A4,), B2Rows(5, 2))


def test_predicted_tails_equal_a_per_sequence_brute_force():
    """T-TAIL-1 on the R9 basis: one value per sequence, scaled by T_total / T_n; empty sequences are excluded."""
    gen = torch.Generator().manual_seed(7)
    seq = {(u, f): torch.rand(9, generator=gen, dtype=torch.float64) for u in ("a", "b") for f in (A4, A2)}
    counts = torch.tensor([3, 0, 5, 2, 7, 1, 4, 4, 6])
    for cell in seq.values():
        cell[1] = 0
    assignment = {"a": A2, "b": A4}
    got = sequence_tails(seq, assignment, counts)
    brute = [(seq["a", A2][n].item() + seq["b", A4][n].item()) * 32 / int(counts[n]) for n in range(9) if counts[n]]
    assert got["kl_max_pred"] == max(brute) and got["kl_hat"].tolist() == brute
    assert got["kl_p95_pred"] == pytest.approx(float(np.quantile(brute, 0.95)), rel=4 * 2 ** -52)
    seq["a", A2][1] = 1.0
    with pytest.raises(ValueError, match="targets or costs"):
        sequence_tails(seq, assignment, counts)


def test_joint_b2_keeps_the_cross_terms_and_reduces_to_b2_for_one_unit():
    """T-JOINT-1: brute force over squared probe sums; one unit gives its own B2 exactly."""
    gen = torch.Generator().manual_seed(9)
    z = {(u, f): torch.randn(4, 3, generator=gen, dtype=torch.float64) for u in ("a", "b") for f in (A4, A2)}
    brute = sum(float((z["a", A4][n, p] + z["b", A2][n, p]) ** 2) for n in range(4) for p in range(3)) / 6
    assert joint_b2(z, {"a": A4, "b": A2}, 3) == pytest.approx(brute, rel=8 * 2 ** -52)
    one = _sequential((z["a", A4][n].square().sum() / 6).item() for n in range(4))
    assert joint_b2(z, {"a": A4}, 3) == one


def test_pqx_prices_refuse_shards_with_different_precision_contracts(tmp_path):
    """P1-08 negative: an old source-dtype PQX shard and a new FP32 shard cannot enter one decision."""
    from prismaquant.digests import DIRECT_ASCII_STRICT as codec
    from prismaquant.pact_campaign_io import write
    from prismaquant.pact_campaign_prices import assemble_pqx_prices
    from prismaquant.pact_campaign_probe import FP32_DELTA, SOURCE_DTYPE_DELTA

    protocol = dict(total_seqs=2, k_probes=4, seed_base=7, seq_len=8, token_scope="all", gate_estimator="swiglu_finite_delta_v1", probe_distribution="rademacher",
                    temperature=1.0, components=["W", "A", "WA"])
    units = {n: dict(structure="dense", in_features=128, out_features=128) for n in ("a", "b")}

    def run(root, second):
        pins = [write(root, f"{n}.json", codec.encoded(dict(protocol, per_unit={n: {"EXL3_K3": {"b2": 1.0}}}, **c)))
                for n, c in (("a", dict(weight_delta_contracts={"EXL3_K3": FP32_DELTA})), ("b", second))]
        return assemble_pqx_prices(dict(units=units, sensitivity=pins), root, root)

    (tmp_path / "ok").mkdir()
    (tmp_path / "mixed").mkdir()
    run(tmp_path / "ok", dict(weight_delta_contracts={"EXL3_K3": FP32_DELTA}))
    with pytest.raises(ValueError, match="different PQX B2 draw"):
        run(tmp_path / "mixed", dict(weight_delta_contract=SOURCE_DTYPE_DELTA))


def test_pqx_prices_accept_per_block_menus_that_share_each_contract(tmp_path):
    """R2 #7: a body shard with {K3, K4} and a head shard with {K3}, all FP32, are one valid decision; a common format
    with another contract is still refused."""
    from prismaquant.digests import DIRECT_ASCII_STRICT as codec
    from prismaquant.pact_campaign_io import write
    from prismaquant.pact_campaign_prices import assemble_pqx_prices
    from prismaquant.pact_campaign_probe import FP32_DELTA, SOURCE_DTYPE_DELTA

    protocol = dict(total_seqs=2, k_probes=4, seed_base=7, seq_len=8, token_scope="all", gate_estimator="swiglu_finite_delta_v1", probe_distribution="rademacher",
                    temperature=1.0, components=["W", "A", "WA"])
    units = {n: dict(structure="dense", in_features=128, out_features=128) for n in ("body", "head")}

    def run(root, head_contract):
        body = dict(protocol, per_unit={"body": {"EXL3_K3": {"b2": 2.0}, "EXL3_K4": {"b2": 1.0}}},
                    weight_delta_contracts={"EXL3_K3": FP32_DELTA, "EXL3_K4": FP32_DELTA})
        head = dict(protocol, per_unit={"head": {"EXL3_K3": {"b2": 1.0}}}, weight_delta_contracts={"EXL3_K3": head_contract})
        pins = [write(root, f"{n}.json", codec.encoded(d)) for n, d in (("body", body), ("head", head))]
        return assemble_pqx_prices(dict(units=units, sensitivity=pins), root, root)

    (tmp_path / "ok").mkdir()
    (tmp_path / "mixed").mkdir()
    run(tmp_path / "ok", FP32_DELTA)
    with pytest.raises(ValueError, match="different PQX B2 draw"):
        run(tmp_path / "mixed", SOURCE_DTYPE_DELTA)


def test_pqx_prices_drop_a_collapsed_urtq1_cell_and_refuse_an_unjudged_one(tmp_path):
    """WS-10b: a flagged cell leaves the menu of its unit with its evidence; the unit keeps its clean rate or its native format."""
    from prismaquant.digests import DIRECT_ASCII_STRICT as codec
    from prismaquant.pact_campaign_io import read_pin, write
    from prismaquant.pact_campaign_prices import assemble_pqx_prices
    from prismaquant.pact_campaign_probe import FP32_DELTA, SOURCE_DTYPE_DELTA

    clean, flagged = (dict(rel_frob=0.6, max_row_rel_frob=3.0, reasons=r) for r in ([], ["rel_frob"]))
    protocol = dict(total_seqs=2, k_probes=4, seed_base=7, seq_len=8, token_scope="all", gate_estimator="swiglu_finite_delta_v1", probe_distribution="rademacher",
                    temperature=1.0, components=["W", "A", "WA"])
    units = {"a": dict(structure="dense", in_features=128, out_features=128)}

    def run(name, menu):
        root = tmp_path / name
        root.mkdir()
        doc = dict(protocol, per_unit={"a": menu}, weight_delta_contracts={f: SOURCE_DTYPE_DELTA if f == "BF16" else FP32_DELTA for f in menu})
        prices = read_pin(root, assemble_pqx_prices(dict(units=units, sensitivity=[write(root, "s.json", codec.encoded(doc))],
                                                          compat_profile="extended"), root, root))
        schedule = read_pin(root, prices["schedule"])
        return {f for menu in schedule["blocks"] for o in menu for f in o["assignment"].values()}, schedule.get("row_collapse_escapes")

    menu = {A2: dict(b2=1.0, guard=flagged), A4: dict(b2=0.5, guard=clean), "BF16": dict(b2=0.0)}
    assert run("clean", menu | {A2: dict(b2=1.0, guard=clean)}) == ({A2, A4, "BF16"}, None)
    assert run("one", menu) == ({A4, "BF16"}, {"a": {A2: flagged}})
    both = menu | {A2: dict(menu[A2], wire_health="damaged"), "BF16": dict(wire_health="leak")}
    assert run("both", both) == ({A4}, {"a": {A2: dict(flagged, wire_health="damaged"), "BF16": dict(wire_health="leak")}})
    assert run("native", {A2: menu[A2], "BF16": menu["BF16"]}) == ({"BF16"}, {"a": {A2: flagged}})
    with pytest.raises(ValueError, match="without its row-collapse verdict"):
        run("unjudged", menu | {A2: dict(b2=1.0)})
    with pytest.raises(ValueError, match="every URTQ1 rate escapes"):
        run("none", {A2: menu[A2]})


def test_one_probe_keeps_its_probe_axis():
    """P1-07: a single probe is a [S, 1] row, not a scalar."""
    weight, renders, xs, gs, windows = _case(31, probes=1, skip=())
    rows = B2Rows(5, 1)
    b2 = _b2({("p", A4): renders["p", A4]}, windows, 1, (A4,), rows)
    row = rows.result()["p", A4]
    assert row["z"].shape == (5, 1) and _sequential(row["b2_seq"].tolist()) == b2["p", A4] and "b2_grad_out" in row


def test_a_truncated_window_iterator_fails_closed():
    weight, renders, xs, gs, windows = _case(32, skip=())
    fit = torch.zeros(5, 1, dtype=torch.long)
    with pytest.raises(ValueError, match="incomplete Stage 1 window schedule"):
        measure_b2(fit, {}, {("p", A4): renders["p", A4]}, [A4], {}, 3, windows=iter(windows[:4]),
                   sequence_rows=B2Rows(5, 3))


def test_sparse_routing_and_unrouted_owners_get_explicit_zero_rows():
    weight, renders, xs, gs, windows = _case(33, skip=(1, 3))
    rows = B2Rows(5, 3)
    fit = torch.zeros(5, 1, dtype=torch.long)
    result, seen = measure_b2(fit, {}, {("p", A4): renders["p", A4], ("idle", A4): renders["p", A4]},
                              {"p": [A4], "idle": [A4]}, {}, 3, frozenset({"idle"}), windows=windows, sequence_rows=rows)
    out = rows.result()
    assert not out["p", A4]["z"][[1, 3]].any() and out["p", A4]["z"][[0, 2, 4]].any()
    assert result["idle", A4] == 0.0 and not out["idle", A4]["z"].any() and out["idle", A4]["z"].shape == (5, 3)
    assert out["idle", A4]["z"].device == fit.device and "b2_grad_out" not in out["idle", A4]


def test_activation_changing_formats_keep_signed_rows_without_scale_rows():
    from prismaquant.format_registry import get_format

    fmt = "FP8_E4M3"
    assert get_format(fmt).act_quant_changes_input
    weight, renders, xs, gs, windows = _case(34, skip=())
    rows = B2Rows(5, 3)
    b2 = _b2({("p", fmt): renders["p", A4].bfloat16()}, windows, 3, (fmt,), rows)
    row = rows.result()["p", fmt]
    assert _sequential(row["b2_seq"].tolist()) == b2["p", fmt] and "b2_grad_out" not in row
    with pytest.raises(ValueError, match="scale rows on some visits only"):
        B2Rows(5, 3, folds={("p", fmt): torch.zeros(6)}).add(("p", fmt), 0, torch.zeros(3))


def test_two_bundles_reproduce_one_global_row_bit_for_bit():
    """T-JOINT-1 probe identity: a row's probes depend on its global index, not on the bundle that holds it."""
    from prismaquant.kl_fisher import fisher_probe_logit_gradients

    logits = torch.randn(3, 5, 11, generator=torch.Generator().manual_seed(35))
    kw = dict(seeds=range(7000, 7004), token_scope="all", distribution="rademacher", token_count_override=15)
    whole = list(fisher_probe_logit_gradients(logits, global_row_offset=0, **kw))
    alone = list(fisher_probe_logit_gradients(logits[1:2], global_row_offset=1, **kw))
    for a, b in zip(whole, alone, strict=True):
        assert torch.equal(a[1:2].view(torch.int32), b.view(torch.int32))


def test_stage1_space_reserves_retained_rows_and_projection_scratch():
    from prismaquant.pact_campaign_wire import STAGE1_TILE_ELEMENTS
    from prismaquant.pact_campaign_workspace import stage1_space

    weight = torch.zeros(48, 32, dtype=torch.bfloat16)
    record = {"cache_key": dict(rate=4, quant_format="urtq1")}
    rows = B2Rows(256, 16, keep_v=True)
    plain = stage1_space({"p": weight}, {"p": record}, cuda=True, sigma_bytes=0, graph_bytes=0)
    kept = stage1_space({"p": weight}, {"p": record}, cuda=True, sigma_bytes=0, graph_bytes=0, sequence_rows=rows)
    assert kept.renders - plain.renders == 8 * (256 * 16 + 256 + 48 + 256 * 16 * 48)
    assert kept.score - plain.score == 8 * STAGE1_TILE_ELEMENTS


def test_stage1_space_reserves_the_fold_projection_scratch():
    """R2 #6: K = 5120, N = 48. One FP64 K x K Gram alone is 209,715,200 B, far above the URTQ1 decode workspace; a
    fold group reserves every live projection temporary during decode."""
    from prismaquant.pact_campaign_workspace import FOLD_KK_TENSORS, fold_workspace_bytes, stage1_space

    w = torch.empty(48, 5120, dtype=torch.bfloat16, device="meta")
    record = dict(cache_key=dict(quant_format="urtq1", rate=4), size=1)
    plain = stage1_space({"p": w}, {"p": record}, cuda=True, sigma_bytes=0, graph_bytes=0)
    folded = stage1_space({"p": w}, {"p": record}, cuda=True, sigma_bytes=0, graph_bytes=0, fold=True)
    gram = 8 * 5120 * 5120
    assert gram == 209_715_200 and plain.decode < gram
    assert folded.decode == fold_workspace_bytes(48, 5120) >= FOLD_KK_TENSORS * gram


@pytest.mark.parametrize(("n", "k", "coupled"), [(544, 160, False), (544, 160, True), (48, 160, True)])
def test_full_fold_live_storage_stays_within_stage1_wave_request(n, k, coupled):
    """R3 #6: independently observe distinct live tensor storage across every step of ``project_scales(..., sigma='full')``
    plus the live FP32 encoder render, and prove the wave request bounds both the peak and the loss entry."""
    import sys

    from prismaquant.memory_management import SEPARATE_RESERVATIONS
    from prismaquant.pact_campaign_workspace import reserve_stage1_wave, stage1_space
    from prismaquant.pact_scale_projection import kronecker_loss, project_scales

    gen = torch.Generator().manual_seed(37 + n + k + int(coupled))
    weight = torch.randn(n, k, generator=gen, dtype=torch.bfloat16)
    render = weight.float() + torch.randn(n, k, generator=gen) * 0.01
    if coupled:
        x = torch.randn(2 * k, k, generator=gen, dtype=torch.float64)
        gram = x.T @ x / (2 * k) + 1e-2 * torch.eye(k, dtype=torch.float64)
    else:
        gram = torch.eye(k, dtype=torch.float64)
    fisher = torch.ones(n, dtype=torch.float64)
    rows = B2Rows(256, 16)
    record = dict(cache_key=dict(quant_format="urtq1", rate=4), size=k * n // 2 + 2 * (k + n) + 4 + 4096)
    space = stage1_space({"gate": weight}, {"gate": record}, cuda=True, sigma_bytes=0, graph_bytes=1 << 20,
                         sequence_rows=rows, fold=True)
    space = space._replace(renders=space.renders + 4 * weight.numel() + rows.retained_bytes(n))
    requested = []

    def admit(label, *, reserve_bytes, reserve_device_bytes):
        requested.append(reserve_device_bytes)
        return True

    setattr(admit, SEPARATE_RESERVATIONS, True)
    assert reserve_stage1_wave(admit, ["gate"], {"gate": space})
    wave_device = requested[0]

    peak = [0]
    loss_fp64 = []
    mod_file = project_scales.__code__.co_filename

    def observer(frame, event, arg):
        if event != "call" or frame.f_code.co_filename != mod_file:
            return
        storages = {}
        cur = frame
        while cur is not None and cur.f_code.co_filename == mod_file:
            for val in cur.f_locals.values():
                if torch.is_tensor(val) and val.ndim >= 2:
                    st = val.untyped_storage()
                    storages.setdefault(st.data_ptr(), (val.dtype, st.nbytes()))
            cur = cur.f_back
        peak[0] = max(peak[0], sum(nb for _, nb in storages.values()))
        if frame.f_code is kronecker_loss.__code__:
            loss_fp64.append(sum(nb for dt, nb in storages.values() if dt == torch.float64))

    sys.setprofile(observer)
    try:
        result = project_scales(weight.double(), render.double(), gram, fisher, sigma="full")
    finally:
        sys.setprofile(None)

    assert result.diagnostics["status"] == "solved" and len(loss_fp64) == 1
    assert peak[0] + render.nbytes <= wave_device
    # Dead solve/alternating matrices are released before kronecker_loss: only w, wh, res (3 N*K) and hs (1 K*K).
    assert loss_fp64[0] <= 8 * (3 * n * k + k * k)

    # Exact Qwen3.8-27B gate/up (17408 x 5120) admission boundary: admits at request, refuses below it.
    big_w = torch.empty(17408, 5120, dtype=torch.bfloat16, device="meta")
    big_rec = dict(cache_key=dict(quant_format="urtq1", rate=4), size=5120 * 17408 // 2 + 2 * (5120 + 17408) + 4100)
    big_space = stage1_space({"gate": big_w}, {"gate": big_rec}, cuda=True, sigma_bytes=0, graph_bytes=1 << 30,
                             sequence_rows=rows, fold=True)
    big_space = big_space._replace(renders=big_space.renders + 4 * big_w.numel() + rows.retained_bytes(17408))
    big_req = big_space.renders + big_space.decode

    def cap(limit):
        def _cb(label, *, reserve_bytes, reserve_device_bytes):
            return reserve_device_bytes <= limit
        setattr(_cb, SEPARATE_RESERVATIONS, True)
        return _cb

    assert reserve_stage1_wave(cap(big_req), ["gate"], {"gate": big_space}) is True
    assert reserve_stage1_wave(cap(big_req - 1), ["gate"], {"gate": big_space}) is False
