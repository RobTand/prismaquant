"""Sharded Stage 1 probes, the ordered B2 fold and the wire prefetch give the serial bytes.

CPU only, real worker threads, less than 64 MiB of tensors. The oracle is the one-replica path. Each parity test has a
control that shows a changed row, normalizer or addition order in the bits."""
from concurrent.futures import Future
from contextlib import closing, nullcontext
from copy import deepcopy
from dataclasses import replace
from threading import Event, get_ident
from types import SimpleNamespace
from weakref import ref

import pytest
import torch

from prismaquant import pact_campaign_probe as probe, pact_campaign_wire as wire
from prismaquant.layer_major import LayerMajor, probe_draws
from prismaquant.pact_b2_rows import B2Rows, host_rows, ordered_sum, scale_row_batch, scale_rows
from prismaquant.pact_campaign_probe import B2Part, measure_b2
from prismaquant.pact_wire_catalog import join_wire_catalogs
from prismaquant.sequence_group_sharding import plan_sequence_groups, batch_row_ranges
from tests.pact_campaign_checkout import put  # noqa: F401
from tests.priced_model_screen import priced_model_screen  # noqa: F401

W, A8, A4 = "TESSERA_BF16_K1_R1024", "TESSERA_E4M3_K1_R1024@e4m3_per_row_unfloored_t2", "URTQ1_KA4_M0000"
WAIT = 60  # A failure bound for a worker that never signals. No assertion reads a clock.


def last_first(run, items, replicas, devices):
    """The real pool, but each item of a window can only end after the item behind it."""
    from prismaquant.tessera_calibration_forward import replica_windows

    items = list(items)
    done, count = [Event() for _ in items], len(replicas)

    def gated(replica, pair):
        j, item = pair
        try:
            value = run(replica, item)
            if (j + 1) % count and j + 1 < len(items):
                assert done[j + 1].wait(WAIT)
            return value
        finally:
            done[j].set()
    return replica_windows(gated, enumerate(items), replicas, devices)


# --- the plan and the global draw

NUMERIC = dict(device_arch="cpu", dtype_contract="fp64", grouped_backend="eager", image_digest="sha256:" + "a" * 64)
DRAW = dict(seq_len=3, vocab_size=7, k_probes=2, probe_seed=101, trace_digest="b" * 64, numeric_class=NUMERIC)


def test_shard_rows_tile_the_draw_in_whole_batches():
    assert batch_row_ranges(5, 2, (1, 1)) == [range(0, 4), range(4, 5)]
    assert batch_row_ranges(9, 2, (3, 1, 1)) == [range(0, 6), range(6, 8), range(8, 9)]
    for total, batch, weights in ((5, 1, (1,)), (64, 8, (1, 2, 5)), (7, 3, (1, 1, 1))):
        rows = batch_row_ranges(total, batch, weights)
        assert [n for r in rows for n in r] == list(range(total)) and all(r.start % batch == 0 for r in rows)
    with pytest.raises(ValueError, match="at least one batch per host"):
        batch_row_ranges(4, 2, (1, 1, 1))


def test_masked_plan_keeps_the_global_target_count_and_refuses_another_mask():
    mask = torch.tensor([[1, 0, 1], [0, 0, 0], [1, 1, 1], [0, 1, 0]]).bool()
    targets = mask.sum(1).tolist()
    plan = plan_sequence_groups(4, 2, **DRAW, targets=targets)
    assert plan.token_count == 6 and [s.token_count for s in plan.shards] == [2, 4]
    everything = plan_sequence_groups(4, 2, **DRAW)
    assert everything.token_count == 12 and everything.shards[0].draw_seed_binding != plan.shards[0].draw_seed_binding
    logits = torch.randn(4, 3, 7, generator=torch.Generator().manual_seed(1))
    whole = list(probe_draws(logits, 2, 101, 0, 6, position_mask=mask))
    for shard in plan.shards:
        rows = list(shard.seq_indices)
        for got, expected in zip(plan.probe_draws(shard, logits[rows], position_mask=mask[rows]), whole, strict=True):
            assert torch.equal(got, expected[rows])
    left = plan.shards[0]
    for bad in (None, mask[2:4]):
        with pytest.raises(ValueError, match="differs from the planned targets"):
            plan.probe_draws(left, logits[:2], position_mask=bad)
    with pytest.raises(ValueError, match="differs from the planned targets"):
        everything.probe_draws(everything.shards[0], logits[:2], position_mask=mask[:2])
    for bad in ([0, 0, 0, 0], [1, 1, 1], [4, 0, 0, 0], [True, 0, 0, 0]):
        with pytest.raises(ValueError, match="targets must count"):
            plan_sequence_groups(4, 2, **DRAW, targets=bad)


@pytest.fixture(scope="module")
def draw():
    from tests.deepseek_v41_fixtures import boundary_draw

    model, fit, _, _ = boundary_draw(torch.bfloat16)
    return model, torch.cat((fit, fit[:1].flip(1)))


def windows_of(model, fit, batch, layers, **shard):
    """Every scoring window of some layers: the head, a hyper-connected decoder layer and its tapped projections."""
    out = {}
    with LayerMajor(model, fit, min(layers), 2, 6533, lambda *_: {}, batch=batch, **shard) as sweep:
        sweep.forward()
        for layer in sweep.reverse():
            dense = {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and ".indexer." not in n
                     and (n == "lm_head" if layer == sweep.count else n.startswith(f"model.layers.{layer}.") and ".ffn." not in n)}
            windows = sweep.windows(layer, lambda _, observe: probe.projection_taps(dense, [], observe),
                                    expected=dense.keys(), propagate=layer > min(layers))
            out[layer] = [[(names, x.clone(), g.clone()) for names, x, _, g in window] for window in windows]
    return out


def same_windows(a, b):
    return len(a) == len(b) and all(
        len(p) == len(q) and all(m[0] == n[0] and torch.equal(m[1], n[1]) and torch.equal(m[2], n[2]) for m, n in zip(p, q))
        for p, q in zip(a, b))


@pytest.mark.parametrize("masked", [False, True])
def test_sharded_sweeps_yield_the_serial_windows(draw, masked):
    model, fit = draw
    mask = None
    if masked:
        mask = torch.rand(fit.shape, generator=torch.Generator().manual_seed(3)) < 0.4
        mask[4] = False  # The last shard scores no position, and its cotangents are still the serial zeros.
        assert int(mask.sum())
    tokens, layers = fit.numel() if mask is None else int(mask.sum()), (4, 5, 6)
    serial = windows_of(model, fit, 2, layers, position_mask=mask)

    def shard(rows, **changes):
        part = slice(rows.start, rows.stop)
        options = dict(first_row=rows.start, tokens=tokens, position_mask=None if mask is None else mask[part]) | changes
        return windows_of(deepcopy(model), fit[part], 2, layers, **options)
    for weights in ((1, 1), (1, 1, 1)):
        shards = [shard(rows) for rows in batch_row_ranges(len(fit), 2, weights)]
        for layer in layers:
            assert same_windows([w for s in shards for w in s[layer]], serial[layer]), layer
    rows = range(2, 4)
    # Controls: a local row number restarts the probes, and a local token count changes the normalizer.
    assert not same_windows(shard(rows, first_row=0)[6], serial[6][2:4])
    local = 2 * fit.shape[1] if mask is None else int(mask[2:4].sum())
    assert not same_windows(shard(rows, tokens=local)[6], serial[6][2:4])


def test_sweep_refuses_a_shard_without_its_global_facts(draw):
    model, fit = draw
    for options in (dict(first_row=2), dict(first_row=-1, tokens=40), dict(tokens=3), dict(tokens=True)):
        with pytest.raises(ValueError, match="whole draw"):
            LayerMajor(model, fit[2:4], 5, 1, 1, lambda *_: {}, **options)
    with pytest.raises(ValueError, match="with a True position"):
        LayerMajor(model, fit[:2], 5, 1, 1, lambda *_: {}, position_mask=torch.zeros(2, fit.shape[1], dtype=torch.bool))


# --- the B2 fold

SEQUENCES, PROBES, TOKENS, COLS, ROWS = 11, 3, 6, 16, 8


def b2_case(seed=17, idle=(4,)):
    gen = torch.Generator().manual_seed(seed)
    fit = torch.zeros(SEQUENCES, TOKENS, dtype=torch.long)
    weights = {n: torch.randn(ROWS, COLS, generator=gen).bfloat16() for n in ("p", "q")}
    renders = {(n, f): (w.float() * 0.9 if f == A4 else (w.float() * 0.9).to(w.dtype)) for n, w in weights.items() for f in (W, A8, A4)}
    windows = []
    for s in range(SEQUENCES):
        scale = 10.0 ** (s % 5 - 2)  # Mixed magnitudes make the FP64 order observable.
        windows.append([((n,), torch.randn(TOKENS, COLS, generator=gen).bfloat16(), (w,),
                         scale * torch.randn(PROBES, TOKENS, ROWS, generator=gen))
                        for n, w in weights.items() if not (n == "q" and s in idle)])
    return fit, weights, renders, windows


def b2_shards(fit, renders, windows, weights, *, rows=False, mask=None, order=(2, 0, 1), menus=(W, A8, A4), **options):
    ranges = batch_row_ranges(SEQUENCES, 2, weights)
    parts = [measure_b2(fit[r.start:r.stop], {}, renders, list(menus), {}, PROBES, windows=windows[r.start:r.stop], batch=2, shard=r,
                        sequence_rows=B2Rows(SEQUENCES, PROBES, shard=True) if rows else None,
                        completion_mask=None if mask is None else mask[r.start:r.stop], **options) for r in ranges]
    return [parts[i] for i in order if i < len(parts)]


def join(fit, renders, parts, *, rows=None, menus=(W, A8, A4), **options):
    return measure_b2(fit, {}, renders, list(menus), {}, PROBES, parts=parts, sequence_rows=rows, **options)


def test_b2_shards_fold_to_the_serial_sum_and_rows():
    fit, _, renders, windows = b2_case()
    serial_rows = B2Rows(SEQUENCES, PROBES)
    menus = (W, A4)  # Weight-only cells keep their output-scale gradient.
    held = {key: r for key, r in renders.items() if key[1] in menus}
    serial = measure_b2(fit, {}, held, list(menus), {}, PROBES, windows=windows, batch=2, sequence_rows=serial_rows)
    expected = serial_rows.result()
    for weights in ((1,), (1, 1), (1, 1, 1), (5, 1, 1)):
        rows = B2Rows(SEQUENCES, PROBES)
        parts = b2_shards(fit, held, windows, weights, rows=True, menus=menus)
        assert join(fit, held, parts, rows=rows, menus=menus) == serial
        got = rows.result()
        assert got.keys() == expected.keys()
        for key, row in expected.items():
            assert got[key].keys() == row.keys() >= {"b2_seq", "z", "b2_grad_out"}
            assert all(torch.equal(got[key][f], row[f]) for f in row), key
            assert ordered_sum(got[key]["b2_seq"].tolist()) == serial[0][key]
    # Control: a sum of shard sums is another number.
    parts = b2_shards(fit, held, windows, (1, 1, 1), order=(0, 1, 2), menus=menus)
    tree = {key: sum(ordered_sum(v for _, v in part.terms["total"].get(key, ())) for part in parts) for key in held}
    assert tree != serial[0]


@pytest.mark.parametrize("kept", [False, True])
def test_b2_shards_choose_the_activation_envelope_on_the_whole_draw(kept):
    fit, _, renders, windows = b2_case()
    mask = torch.rand(fit.shape, generator=torch.Generator().manual_seed(5)) < 0.5
    mask[3], mask[7] = True, False
    options = dict(decode_always_a16=True, menus=(W, A8))
    held = {key: r for key, r in renders.items() if key[1] != A4}
    rows, joined = (B2Rows(SEQUENCES, PROBES) if kept else None for _ in range(2))
    serial = measure_b2(fit, {}, held, [W, A8], {}, PROBES, windows=windows, batch=2, sequence_rows=rows,
                        decode_always_a16=True, completion_mask=mask)
    parts = b2_shards(fit, held, windows, (1, 1, 1), rows=kept, mask=mask, **options)
    assert all(part.terms["a16"] for part in parts)
    assert join(fit, held, parts, rows=joined, completion_mask=mask, **options) == serial
    if kept:
        a, b = rows.result(), joined.result()
        assert a.keys() == b.keys() and all(torch.equal(a[k][f], b[k][f]) for k in a for f in a[k])


def test_b2_join_refuses_repeated_missing_foreign_and_corrupted_shards():
    fit, _, renders, windows = b2_case()
    parts = b2_shards(fit, renders, windows, (1, 1, 1), order=(0, 1, 2))
    serial = measure_b2(fit, {}, renders, [W, A8, A4], {}, PROBES, windows=windows, batch=2)
    assert join(fit, renders, parts[::-1]) == serial
    for bad in (parts[:2], [*parts, parts[1]], [parts[0], parts[1]._replace(rows=range(5, 9)), parts[2]], []):
        with pytest.raises(ValueError, match="missing, repeated or foreign"):
            join(fit, renders, bad)
    key = "p", W
    terms = parts[1].terms["total"][key]
    n, value = terms[0]

    def changed(new, table="total", at=key):
        part = parts[1]
        return [parts[0], part._replace(terms=part.terms | {table: part.terms[table] | {at: new}}), parts[2]]
    for new in ([(n, float("nan")), *terms[1:]], [(n, -value), *terms[1:]], [(0, value), *terms[1:]], terms[::-1], [(n, 1), *terms[1:]]):
        with pytest.raises(ValueError, match="invalid B2 shard terms"):
            join(fit, renders, changed(new))
    with pytest.raises(ValueError, match="invalid B2 shard terms"):
        join(fit, renders, changed(terms, at=("other", W)))
    for stale in (parts[1]._replace(probes=2), parts[1]._replace(roster=frozenset([key]))):
        with pytest.raises(ValueError, match="differ in probes or priced cells"):
            join(fit, renders, [parts[0], stale, parts[2]])
    with pytest.raises(ValueError, match="invalid gradient count"):
        join(fit, renders, [parts[0], parts[1]._replace(seen={"p": -1}), parts[2]])
    with pytest.raises(ValueError, match="take no windows"):
        measure_b2(fit, {}, renders, [W, A8, A4], {}, PROBES, windows=windows, parts=parts)
    with pytest.raises(ValueError, match="splits by unit, not by sequence"):
        measure_b2(fit[:2], {}, renders, [W, A8, A4], {}, PROBES, windows=windows[:2], shard=range(2), early_stop_bounds={("p", W): 1.0})
    with pytest.raises(ValueError, match="incomplete Stage 1 window schedule"):
        measure_b2(fit[:2], {}, renders, [W, A8, A4], {}, PROBES, windows=windows[:1], shard=range(2))


def test_b2_join_is_a_left_fold_and_not_a_compensated_sum():
    """1e16 + 1 rounds to 1e16, two times. An exact sum gives 1e16 + 2, and another shard order gives it too."""
    key = "p", W

    def part(rows, *values):
        return B2Part(rows, 1, frozenset([key]), dict(total={key: list(zip(rows, values))}, a16={}, a8={}), {"p": 1}, {}, None)
    parts = [part(range(2, 3), 1.0), part(range(0, 2), 1e16, 1.0)]
    totals, *_ = probe._join_b2(parts, 3, 1, frozenset([key]))
    assert totals == {key: 1e16} and 1.0 + 1.0 + 1e16 == 1e16 + 2


def test_whole_draw_rules_wait_for_the_join():
    """A shard that never visits an expert is normal. The whole draw decides on a missing or zero cotangent."""
    fit, _, renders, windows = b2_case(idle=tuple(range(8)))  # Only the last shard visits q.
    parts = b2_shards(fit, renders, windows, (1, 1, 1), order=(0, 1, 2))
    assert "q" not in parts[0].seen and parts[2].seen["q"] == 3
    scores, seen = join(fit, renders, parts)
    assert (scores, seen) == measure_b2(fit, {}, renders, [W, A8, A4], {}, PROBES, windows=windows, batch=2) and seen["q"] == 3
    _, _, renders, windows = b2_case(idle=range(SEQUENCES))
    with pytest.raises(ValueError, match="received no gradient"):
        join(fit, renders, b2_shards(fit, renders, windows, (1, 1)))
    zero = [[(names, x, w, g * 0 if names == ("p",) else g) for names, x, w, g in window] for window in b2_case()[3]]
    with pytest.raises(ValueError, match="no nonzero cotangent"):
        join(fit, renders, b2_shards(fit, renders, zero, (1, 1)))
    # An unrouted owner has the explicit zero price of the serial call.
    menus = {"p": [W], "idle": [W]}
    held = {("p", W): renders["p", W]}
    windows = [[row for row in window if row[0] == ("p",)] for window in b2_case()[3]]
    calls = [measure_b2(fit[r.start:r.stop], {}, held, menus, {}, PROBES, {"idle"}, windows=windows[r.start:r.stop], shard=r)
             for r in batch_row_ranges(SEQUENCES, 1, (1, 1))]
    assert measure_b2(fit, {}, held, menus, {}, PROBES, {"idle"}, parts=calls)[0]["idle", W] == 0.0


def test_b2_rows_merge_refuses_a_sequence_twice_and_another_draw():
    def shard(sequences, total=4):
        rows = B2Rows(total, 2, shard=True)
        rows.bind("cpu")
        for n in sequences:
            rows.add(("u", W), n, torch.ones(2) * n, torch.ones(2, 3))
        return rows

    def merged(*shards):
        rows = B2Rows(4, 2)
        rows.bind("cpu")
        rows.merge(shards)
        return rows
    assert merged(shard([2, 3]), shard([0]))._z["u", W].keys() == {0, 2, 3}
    with pytest.raises(ValueError, match="visits twice"):
        merged(shard([0, 1]), shard([1]))
    with pytest.raises(ValueError, match="differ in their draw"):
        merged(shard([0]), shard([1], total=5))
    whole = B2Rows(4, 2)
    with pytest.raises(ValueError, match="differ in their draw"):  # A running gradient has no order left.
        merged(whole)
    assert shard([0]).retained_bytes(3) - B2Rows(4, 2).retained_bytes(3) == 8 * 3 * 3


def test_batched_scale_rows_keep_every_tile_gemm_and_share_the_casts(monkeypatch):
    gen = torch.Generator().manual_seed(23)
    x, g = torch.randn(5, 16, generator=gen).bfloat16(), torch.randn(3, 5, 9, generator=gen).bfloat16()
    renders = [torch.randn(9, 16, generator=gen) for _ in range(4)]
    for budget in (1 << 20, 40, 1):  # One tile, tiles of two rows, and one row per tile.
        single = [scale_rows(g, x, r, 3, budget) for r in renders]
        assert all(map(torch.equal, scale_row_batch(g, x, renders, 3, budget), single))
        step = max(1, budget // 20)
        for v, r in zip(single, renders):
            tiles = [(g[..., i:i + step].float() * (x.float() @ r[i:i + step].T)).sum(1) for i in range(0, 9, step)]
            assert torch.equal(v, torch.cat(tiles, 1))


def test_host_rows_use_one_transfer_and_own_their_bytes(monkeypatch):
    rows = {("u", f): dict(z=torch.randn(4, 2).double(), b2_seq=torch.randn(4).double()) for f in "ab"}
    rows["u", "a"]["b2_grad_out"] = torch.randn(3).double()
    calls, cpu = [], torch.Tensor.cpu
    monkeypatch.setattr(torch.Tensor, "cpu", lambda t: calls.append(t.numel()) or cpu(t))
    out = host_rows(rows, ("b2_seq", "z", "b2_grad_out"))
    assert calls == [4 * 2 + 8 * 2 + 3]
    for key, row in rows.items():
        assert out[key].keys() == row.keys() and all(torch.equal(out[key][f], row[f]) for f in row)
        assert all(t.untyped_storage().nbytes() == t.nbytes for t in out[key].values())
    assert host_rows({"u": {}}, ("z",)) == {"u": {}}


def test_sharded_stage1b_rows_select_the_serial_render(tmp_path):
    from tests import test_pact_stage1b as fold

    fmt, alias = fold.FMT, fold.ALIAS
    key, tensors, weight, w_hat, folder, renders, scores, cells, serial = fold._chain(tmp_path)
    windows, menus = fold._windows(weight), {"p": [fmt, alias]}
    parts = []
    for rows in batch_row_ranges(fold.S, 2, (1, 1)):
        held = B2Rows(fold.S, fold.P, shard=True)
        fit = torch.zeros(len(rows), fold.T, dtype=torch.long)
        parts.append(measure_b2(fit, {}, renders, menus, {}, fold.P, windows=windows[rows.start:rows.stop], shard=rows, sequence_rows=held))
    rows = B2Rows(fold.S, fold.P)
    got, _ = measure_b2(torch.zeros(fold.S, fold.T, dtype=torch.long), {}, renders, menus, {}, fold.P, parts=parts[::-1], sequence_rows=rows)
    assert got == scores
    guard = cells[fmt]["guards"]
    fresh = {fmt: dict(cache_path=key.path, cache_size=cells[fmt]["cache_size"], guard=guard["encoder"]),
             alias: dict(cache_path="fold", cache_size=1, guard=guard["fold"])}
    chosen = folder.select("p", fresh, got, host_rows(rows.result(), ("b2_seq", "z", "b2_grad_out")))
    assert chosen.keys() == serial.keys() and all(torch.equal(chosen[k], serial[k]) for k in serial)
    for field in ("b2", "b2_raw", "b2_fold", "render", "cache_key", "b2_seq", "b2_z", "health"):
        assert fresh[fmt][field] == cells[fmt][field], field


# --- routes and Stage 1 end to end

@pytest.mark.parametrize("streamed", [False, True])
def test_replicated_routes_equal_the_serial_trace(draw, monkeypatch, streamed):
    model, fit = draw
    monkeypatch.setattr(probe, "replica_windows", last_first)
    stacks = lambda m: {i: layer.ffn.experts for i, layer in enumerate(m.model.layers)}
    stream = (lambda *_: nullcontext()) if streamed else None
    splits = {"fit": fit, "gate": fit[:1]}
    serial = probe.capture_routes(model, stacks(model), splits, batch=2, stream=stream)
    for count in (2, 3, 4):
        peers = [(m, stacks(m), stream, "cpu") for m in (deepcopy(model) for _ in range(count - 1))]
        got = probe.capture_routes(model, stacks(model), splits, batch=2, stream=stream, peers=peers)
        assert list(got) == list(serial) and all(torch.equal(got[k], serial[k]) for k in serial)
        assert not any(m._forward_pre_hooks for m in stacks(peers[0][0]).values())


def test_replica_guards_admit_only_what_every_device_and_the_one_host_hold():
    from prismaquant import memory_management

    def guard(device_limit, host_limit=100):
        def fits(label, reserve_bytes=0, reserve_device_bytes=0):
            return reserve_bytes <= host_limit and reserve_device_bytes <= device_limit
        setattr(fits, memory_management.SEPARATE_RESERVATIONS, True)

        def check(label, reserve_bytes=0, reserve_device_bytes=0):
            if not fits(label, reserve_bytes, reserve_device_bytes):
                raise memory_management.ResourceRefusal(label)
            return dict(device=device_limit)
        setattr(check, memory_management.SEPARATE_RESERVATIONS, True)
        return SimpleNamespace(check=check, reservation_probe=lambda: fits)
    both = probe._ReplicaGuards([guard(50), guard(20)])
    ask = lambda **charge: memory_management.reserve_allocation(both.reservation_probe(), "wave", **charge)
    assert ask(cpu_bytes=50, device_bytes=20)
    assert not ask(cpu_bytes=51) and not ask(device_bytes=21)  # Two host copies, and the smaller device.
    assert memory_management.reserve_allocation(both.check, "wave", device_bytes=20) == dict(device=50)
    with pytest.raises(memory_management.ResourceRefusal):
        memory_management.reserve_allocation(both.check, "wave", device_bytes=21)


@pytest.fixture
def stage1_case(tmp_path, monkeypatch, put, draw):  # noqa: F811
    """One dense or one grouped expert shard of the tiny DeepSeek-V4.1 teacher, with real Tessera wires."""
    from safetensors.torch import save
    from tessera.export import encode_linear_planes, served_recipe
    from tessera.fixture_build import fixture_build
    from tessera.tensor_digest import tensor_identity
    from prismaquant.pact_campaign_io import write
    from prismaquant.tensor_digests import token_ids_int32_sha256
    from prismaquant.tessera_formats import get_tessera_family
    from tests.native_source_contract_fixtures import producer_cpu_guard

    model, fit = draw
    model = deepcopy(model)
    model.model.layers[5].ffn.gate.bias[3] = -1000  # Expert 3 is never routed.
    experts = model.model.layers[5].ffn.experts
    routes = probe.capture_routes(model, {5: experts}, {"fit": fit}, batch=2)
    stack, dense = "model.layers.5.ffn.experts", "model.layers.4.attn.wo_b"
    parents = {"gate": "gate_up_proj", "up": "gate_up_proj", "down": "down_proj"}
    roles = {"gate_up_proj": ("gate", "up"), "down_proj": ("down",)}
    units = {f"{stack}.{e}.{role}": dict(expert=e, tensor=f"{stack}.{e}.{role}.weight") for e in range(4) for role in parents}
    blocks = [dict(module=stack, members=list(units), candidate_formats=[[f, f] for f in (W, A8)]),
              dict(module=dense, members=[dense], candidate_formats=[[f, f] for f in (W, A8)])]
    topology = put("topology", dict(blocks=blocks))
    plan = dict(topology_sha256=topology["sha256"], fixed_members={}, stacks={stack: dict(layer=5)}, source_keys={dense: dense + ".weight"},
                experts=dict(implementation="prismaquant_grouped", sequence_batch=2), expert_units=units)
    files, image = {"teacher": "a" * 64}, "capture@sha256:" + "a" * 64
    weights = {f"{stack}.{e}.{role}": getattr(experts, parent)[e].chunk(len(roles[parent]), 0)[roles[parent].index(role)]
               for e in range(4) for role, parent in parents.items()} | {dense: model.get_submodule(dense).weight}
    catalog = {}
    with fixture_build():
        for fmt in (W, A8):
            grid = get_tessera_family(fmt.split("_R")[0]).payload_grid()
            for name, weight in weights.items():
                recipe = served_recipe(grid, 1024, "dense" if name == dense else "routed_moe")
                blob = encode_linear_planes(weight.float(), name=name, grid=grid, q256=1024, **vars(recipe))[0].blob
                pin = write(tmp_path, f"{fmt[:14]}-{name}", blob)
                catalog.setdefault(fmt, {})[name] = dict(
                    file=pin["path"], blob_bytes=len(blob), blob_sha256=pin["sha256"], source_wire_sha256=pin["sha256"],
                    identity=dict(source=tensor_identity(weight), recipe=dict(q256=1024, **recipe.to_config())))
    guard = producer_cpu_guard(tmp_path, monkeypatch)
    profile = SimpleNamespace(live_to_recipe_name=str, hidden_streams=lambda c: c.hc_mult,
                              packed_expert_parent_for_projection=parents.__getitem__, packed_expert_projection_names=roles.__getitem__)
    loads = []

    def teacher(*_a, **options):
        loads.append(options.get("reload", False))
        return (deepcopy(model), profile, files, lambda *_: None, lambda _: None, lambda: dict(status="completed"), (0, 0), lambda: (0, 0))
    monkeypatch.setattr(probe, "campaign_capture_guard", lambda _: guard)
    monkeypatch.setattr(probe, "streamed_teacher", teacher)

    specs = {}

    def request(kind, mask):
        """The pinned inputs of one draw. Every replica count reads the same files."""
        tag = f"{kind}-{mask is not None}"
        if tag in specs:
            return specs[tag]
        ids = write(tmp_path, f"ids-{tag}", save(dict(input_ids=fit) | ({} if mask is None else dict(completion_mask=mask))))
        members = blocks[0]["members"] if kind == "experts" else [dense]
        spec = dict(plan_inputs=put(f"plan-{tag}", plan), topology=topology, fit_ids=ids, gate_ids=ids,
                    source_files=put(f"files-{tag}", files), block=stack if kind == "experts" else dense, start=0, end=len(members),
                    k_probes=2, seed_base=6533, image=image, capture_image=image,
                    routing_traces=write(tmp_path, f"routes-{tag}", save(routes)), hessian_reference=put(f"hessian-{tag}", {}),
                    calibration=put(f"cal-{tag}", dict(fit_ids_sha256=token_ids_int32_sha256(fit), fit_tokens=fit.numel())))
        spec["route_capture"] = put(f"capture-{tag}", dict(inputs=spec, routing_traces=spec["routing_traces"]))
        held = {fmt: {n: row for n, row in rows.items() if n in members} for fmt, rows in catalog.items()}
        specs[tag] = spec | dict(wire_shard=put(f"shard-{tag}", dict(inputs=spec, catalog=held)))
        return specs[tag]

    def run(kind, name, peers=0, mask=None, **changes):
        spec = request(kind, mask)
        out = tmp_path / name
        out.mkdir()
        loads.clear()
        probe.stage1(spec | changes, tmp_path, out, device="cpu", peers=["cpu"] * peers)
        assert loads == [False] + [True] * min(peers, 2)  # Three batches keep at most three replicas.
        return {p.name: p.read_bytes() for p in sorted(out.iterdir())}
    return SimpleNamespace(run=run, model=model, fit=fit)


@pytest.mark.parametrize("kind", ["experts", "dense"])
@pytest.mark.parametrize("masked", [False, True])
def test_stage1_with_peers_writes_the_serial_shard(stage1_case, monkeypatch, kind, masked):
    from prismaquant.pact_campaign_io import campaign_json

    mask = None
    if masked:
        mask = torch.rand(stage1_case.fit.shape, generator=torch.Generator().manual_seed(8)) < 0.5
        mask[:, -2:] = True
    serial = stage1_case.run(kind, "serial", mask=mask)
    monkeypatch.setattr(probe, "replica_windows", last_first)
    for peers in (1, 2, 5):
        assert stage1_case.run(kind, f"peers-{peers}", peers, mask) == serial
    cost = campaign_json(serial["sensitivity.json"])
    prices = {n: [row["b2"] for row in rows.values()] for n, rows in cost["per_unit"].items()}
    assert cost["token_scope"] == ("completion" if masked else "all") and any(b for row in prices.values() for b in row)
    if kind == "experts":
        assert all(prices[f"model.layers.5.ffn.experts.3.{r}"] == [0.0, 0.0] for r in ("gate", "up", "down"))


def test_stage1_peers_refuse_a_bounded_run_and_an_eager_stack(stage1_case):
    bounds = {"model.layers.4.attn.wo_b": {W: 1.0}}
    with pytest.raises(ValueError, match="splits by unit, not by sequence"):
        stage1_case.run("dense", "bounded", 1, early_stop_bounds=bounds)
    stage1_case.model.model.layers[5].ffn.experts.config._experts_implementation = "eager"
    with pytest.raises(ValueError, match="use one Stage 1 replica"):
        stage1_case.run("experts", "eager", 1)


# --- the wire prefetch

def submit_inline(items, submit, workers):
    """``ordered_io_windows`` whose pool runs each input when it is submitted. So the test sees every admission."""
    assert workers == 1

    def run(fn, *args):
        future = Future()
        future.set_result(fn(*args))
        return future
    for item in items:
        yield item, submit(SimpleNamespace(submit=run), item)()


def test_prefetch_admits_two_charged_inputs_in_order(monkeypatch):
    """Sizes 4 and 6 fit together in 10 bytes. The 9-byte input waits until the caller drops its own."""
    monkeypatch.setattr(wire, "ordered_io_windows", submit_inline)
    sizes, live, beside = [4, 6, 9, 1, 12, 3], [], {}

    class Input:
        def __init__(self, i):
            self.i = i

    def prepare(i):
        beside[i] = [held().i for held in live if held() is not None]
        value = Input(i)
        live.append(ref(value))
        return value

    order = []
    with closing(wire._prefetch_chunks(range(len(sizes)), prepare, "cpu", charge=sizes.__getitem__, limit=10)) as ready:
        for value in ready:
            order.append(value.i)
            del value
    assert order == list(range(len(sizes)))
    assert beside == {0: [], 1: [0], 2: [], 3: [2], 4: [], 5: []}  # 4 + 6 and 9 + 1 fit. 6 + 9, 1 + 12 and 12 + 3 do not.
    assert all(held() is None for held in live)
    assert list(wire._prefetch_chunks([], prepare, "cpu")) == []


def test_prefetch_runs_the_next_input_on_a_worker_beside_the_caller():
    started, threads = Event(), set()

    def prepare(i):
        threads.add(get_ident())
        if i == 1:
            started.set()
        return i
    with closing(wire._prefetch_chunks(range(3), prepare, "cpu")) as ready:
        assert next(ready) == 0 and started.wait(WAIT)
        assert list(ready) == [1, 2]
    assert get_ident() not in threads and len(threads) == 1


def test_prefetch_joins_a_failed_input_and_a_failed_caller():
    ended = []

    def prepare(i):
        if i == 1:
            raise OSError("read failed")
        ended.append(i)
        return i
    with pytest.raises(OSError, match="read failed"):
        list(wire._prefetch_chunks(range(4), prepare, "cpu"))
    assert ended == [0]
    with pytest.raises(RuntimeError, match="encode failed"):
        with closing(wire._prefetch_chunks(iter([5, 6, 7]), lambda i: ended.append(i) or i, "cpu")) as ready:
            next(ready)
            raise RuntimeError("encode failed")
    assert ended[1:] in ([5], [5, 6])  # The one input ahead ends or never starts. Nothing runs after the close.


@pytest.mark.parametrize("unified", [False, True])
def test_discrete_copies_use_their_own_stream_and_event(monkeypatch, unified):
    """The CUDA calls are doubles: this checks their order, not a device."""
    from prismaquant import memory_management

    log, active = [], [None]

    class Stream:
        def __init__(self, name):
            self.name = name

        def record_event(self):
            log.append(("record", self.name))
            return f"event-{len(log)}"

        def wait_event(self, event):
            log.append(("wait", self.name, event))

    class Leaf(torch.Tensor):
        is_cuda = True

        def record_stream(self, stream):
            log.append(("lifetime", stream.name))

    class use:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            active[0] = self.stream

        def __exit__(self, *_):
            active[0] = None
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: main)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: Stream("copies"))
    monkeypatch.setattr(torch.cuda, "stream", use)
    monkeypatch.setattr(memory_management, "capability", lambda device: SimpleNamespace(unified=unified))
    main = Stream("main")

    def prepare(i):
        log.append(("prepare", i, active[0].name))
        return [("fmt", torch.zeros(1).as_subclass(Leaf), {"ldl": torch.zeros(1).as_subclass(Leaf), "plain": i})]
    walk = wire._prefetch_chunks([0], prepare, "cuda")
    value, = walk
    if unified:
        assert log == [("prepare", 0, "main")]
    else:
        assert log == [("prepare", 0, "copies"), ("record", "copies"), ("wait", "main", "event-2"), ("lifetime", "main"), ("lifetime", "main")]


@pytest.mark.parametrize("packed", [False, True])
def test_cap_one_and_batched_experts_publish_the_same_files(tmp_path, monkeypatch, packed):
    """The cap-one path now prefetches. Its bytes equal an inline encode without any worker."""
    from tests.test_pact_campaign_wire_fp8 import expert_source

    run, units, _ = expert_source(tmp_path, packed)
    threads, prepare = set(), wire._prepare_chunk
    monkeypatch.setattr(wire, "_prepare_chunk", lambda *a, **k: threads.add(get_ident()) or prepare(*a, **k))
    ahead = run(1, tmp_path / "ahead")
    assert get_ident() not in threads
    threads.clear()
    monkeypatch.setattr(wire, "_prefetch_chunks", lambda chunks, prepare, device, **_: (prepare(c) for c in chunks))
    inline = run(1, tmp_path / "inline")
    assert threads == {get_ident()} and wire.codec.encoded(ahead) == wire.codec.encoded(inline)
    a, b = ({p.name: p.read_bytes() for p in (tmp_path / d).iterdir()} for d in ("ahead", "inline"))
    assert a == b and len([n for n in a if n.endswith(".tessera")]) == len(units)


def test_wire_catalogs_join_in_order_and_refuse_a_repeated_unit():
    parts = [{"f": {"b": 1}}, {"g": {"b": 2}}, {"f": {"a": 3}}]
    joined = join_wire_catalogs(iter(parts))
    assert joined == {"f": {"b": 1, "a": 3}, "g": {"b": 2}} and list(joined["f"]) == ["b", "a"]
    with pytest.raises(ValueError, match="repeated wire units \\['b'\\]"):
        join_wire_catalogs([*parts, {"g": {"b": 2}}])


def test_b2_part_is_a_host_record():
    fit, _, renders, windows = b2_case()
    part = b2_shards(fit, renders, windows, (1,), order=(0,))[0]
    assert isinstance(part, B2Part) and part.rows == range(SEQUENCES)
    assert all(type(v) is float for table in part.terms.values() for terms in table.values() for _, v in terms)
    assert replace(plan_sequence_groups(4, 2, **DRAW), weights=(1,)).shards[0].seq_indices == (0, 1, 2, 3)
