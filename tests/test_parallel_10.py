"""Sharded Stage 1 probes, the ordered B2 fold and the wire prefetch give the serial bytes.

CPU only, real worker threads, less than 64 MiB of tensors. The oracle is the one-replica path. Each parity test has a
control that shows a changed row, normalizer or addition order in the bits."""
from concurrent.futures import Future
from contextlib import closing, nullcontext
from copy import deepcopy
from dataclasses import asdict, replace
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
from prismaquant.sequence_group_sharding import batch_row_ranges, mask_targets, plan_sequence_groups
from tests.pact_campaign_checkout import put  # noqa: F401
from tests.priced_model_screen import priced_model_screen  # noqa: F401

W, A8, A4 = "TESSERA_BF16_K1_R1024", "TESSERA_E4M3_K1_R1024@e4m3_per_row_unfloored_t2", "URTQ1_KA4_M0000"
WAIT = 60  # A failure bound for a worker that never signals. No assertion reads a clock.


def last_first(run, items, replicas, devices, **options):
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
    return replica_windows(gated, enumerate(items), replicas, devices, **options)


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
    targets = mask_targets(mask)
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
    moved = mask[:2].roll(1, 1)  # Equal counts at other positions give other probes.
    assert moved.sum(1).tolist() == mask[:2].sum(1).tolist()
    assert plan_sequence_groups(4, 2, **DRAW, targets=mask_targets(mask.roll(1, 1))).shards[0].draw_seed_binding != left.draw_seed_binding
    for bad in (None, mask[2:4], moved):
        with pytest.raises(ValueError, match="differs from the planned targets"):
            plan.probe_draws(left, logits[:2], position_mask=bad)
    with pytest.raises(ValueError, match="differs from the planned targets"):
        everything.probe_draws(everything.shards[0], logits[:2], position_mask=mask[:2])
    for bad in ([()] * 4, [(0,)] * 3, [(3,), (), (), ()], [(True,), (), (), ()], [(1, 1), (), (), ()], [(2, 1), (), (), ()], [1, 1, 1, 1]):
        with pytest.raises(ValueError, match="targets must list"):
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


def b2_shards(fit, renders, windows, weights, *, rows=False, mask=None, order=(2, 0, 1), menus=(W, A8, A4), identity="draw", **options):
    ranges = batch_row_ranges(SEQUENCES, 2, weights)
    parts = [measure_b2(fit[r.start:r.stop], {}, renders, list(menus), {}, PROBES, windows=windows[r.start:r.stop], batch=2, shard=r,
                        identity=identity, sequence_rows=B2Rows(SEQUENCES, PROBES, shard=True) if rows else None,
                        completion_mask=None if mask is None else mask[r.start:r.stop], **options) for r in ranges]
    return [parts[i] for i in order if i < len(parts)]


def join(fit, renders, parts, *, rows=None, menus=(W, A8, A4), identity="draw", **options):
    return measure_b2(fit, {}, renders, list(menus), {}, PROBES, parts=parts, sequence_rows=rows, identity=identity, **options)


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
        measure_b2(fit, {}, renders, [W, A8, A4], {}, PROBES, windows=windows, parts=parts, identity="draw")
    with pytest.raises(ValueError, match="splits by unit, not by sequence"):
        measure_b2(fit[:2], {}, renders, [W, A8, A4], {}, PROBES, windows=windows[:2], shard=range(2), early_stop_bounds={("p", W): 1.0})
    with pytest.raises(ValueError, match="incomplete Stage 1 window schedule"):
        measure_b2(fit[:2], {}, renders, [W, A8, A4], {}, PROBES, windows=windows[:1], shard=range(2), identity="draw")


def test_b2_join_is_a_left_fold_and_not_a_compensated_sum():
    """1e16 + 1 rounds to 1e16, two times. An exact sum gives 1e16 + 2, and another shard order gives it too."""
    key = "p", W

    def part(rows, *values):
        return B2Part(rows, 1, frozenset([key]), dict(total={key: list(zip(rows, values))}, a16={}, a8={}), {"p": len(rows)}, {}, None)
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
    calls = [measure_b2(fit[r.start:r.stop], {}, held, menus, {}, PROBES, {"idle"}, windows=windows[r.start:r.stop], shard=r, identity="draw")
             for r in batch_row_ranges(SEQUENCES, 1, (1, 1))]
    assert measure_b2(fit, {}, held, menus, {}, PROBES, {"idle"}, parts=calls, identity="draw")[0]["idle", W] == 0.0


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
    gen = torch.Generator().manual_seed(29)
    rows = {("u", f): dict(z=torch.randn(4, 2, generator=gen).double(), b2_seq=torch.randn(4, generator=gen).double()) for f in "ab"}
    rows["u", "a"]["b2_grad_out"] = torch.randn(3, generator=gen).double()
    calls, cpu = [], torch.Tensor.cpu
    monkeypatch.setattr(torch.Tensor, "cpu", lambda t: calls.append(t.numel()) or cpu(t))
    out = host_rows(rows, ("b2_seq", "z", "b2_grad_out"))
    assert calls == [4 * 2 + 8 * 2 + 3]
    for key, row in rows.items():
        assert out[key].keys() == row.keys() and all(torch.equal(out[key][f], row[f]) for f in row)
        assert all(t.untyped_storage().nbytes() == t.nbytes for t in out[key].values())
    assert host_rows({"u": {}}, ("z",)) == {"u": {}}


def test_sharded_stage1b_rows_select_the_serial_render(tmp_path):
    from tests.dag_fixtures import pact_stage1b as fold

    fmt, alias = fold.FMT, fold.ALIAS
    key, tensors, weight, w_hat, folder, renders, scores, cells, serial = fold._chain(tmp_path)
    windows, menus = fold._windows(weight), {"p": [fmt, alias]}
    parts = []
    for rows in batch_row_ranges(fold.S, 2, (1, 1)):
        held = B2Rows(fold.S, fold.P, shard=True)
        fit = torch.zeros(len(rows), fold.T, dtype=torch.long)
        parts.append(measure_b2(fit, {}, renders, menus, {}, fold.P, windows=windows[rows.start:rows.stop], shard=rows, sequence_rows=held, identity="draw"))
    rows = B2Rows(fold.S, fold.P)
    got, _ = measure_b2(torch.zeros(fold.S, fold.T, dtype=torch.long), {}, renders, menus, {}, fold.P, parts=parts[::-1], sequence_rows=rows, identity="draw")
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
    assert ask(cpu_bytes=100, device_bytes=20)
    assert not ask(cpu_bytes=101) and not ask(device_bytes=21)  # The host total of the process, and the smaller device.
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

    def run(kind, name, peers=0, mask=None, folds=None, **changes):
        spec = request(kind, mask)
        out = tmp_path / name
        out.mkdir()
        loads.clear()
        probe.stage1(spec | changes, tmp_path, out, device="cpu", peers=["cpu"] * peers, folds=folds)
        assert loads == [False] + [True] * min(peers, 2)  # Three batches keep at most three replicas.
        return {p.name: p.read_bytes() for p in sorted(out.iterdir())}
    return SimpleNamespace(run=run, model=model, fit=fit, request=request, plan=plan, dense=dense, root=tmp_path, guard=guard)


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


def test_sparse_swiglu_shard_prices_only_the_gate(stage1_case):
    from prismaquant.pact_campaign_io import campaign_json

    full = campaign_json(stage1_case.run("experts", "full")["sensitivity.json"])
    gate = "model.layers.5.ffn.experts.0.gate"
    sparse = stage1_case.run("experts", "sparse", peers=1, unit_formats={gate: [W]})
    cost = campaign_json(sparse["sensitivity.json"])
    assert cost["per_unit"] == {gate: {W: full["per_unit"][gate][W]}}
    assert cost["sequences_with_gradient"] == {gate: full["sequences_with_gradient"][gate]}
    assert cost["sequences_with_gradient"][gate] > 0 and "unrouted_units" not in cost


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

        def synchronize(self):
            log.append(("synchronize", self.name))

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
        assert log == [("prepare", 0, "copies"), ("record", "copies"), ("wait", "main", "event-2"), ("lifetime", "main"),
                       ("lifetime", "main"), ("synchronize", "copies")]


@pytest.mark.parametrize("packed", [False, True])
def test_cap_one_and_batched_experts_publish_the_same_files(tmp_path, monkeypatch, packed):
    """The cap-one path now prefetches. Its bytes equal an inline encode without any worker."""
    from tests.dag_fixtures.pact_campaign_wire_fp8 import expert_source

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


def wire_role(digest, **fields):
    return dict(blob_bytes=1, blob_sha256=digest * 64, source_wire_sha256=digest * 64, weight_wire_key=digest, identity={}) | fields


def test_wire_catalogs_join_in_order_and_refuse_a_repeated_unit():
    one, two, three = map(wire_role, "123")
    parts = [{"f": {"b": one}}, {"g": {"b": two}}, {"f": {"a": three}}]
    joined = join_wire_catalogs(iter(parts), roster={"f": {"a", "b"}, "g": {"b"}})
    assert joined == {"f": {"b": one, "a": three}, "g": {"b": two}} and list(joined["f"]) == ["b", "a"]
    joined["f"]["b"]["identity"]["later"] = True
    assert one["identity"] == {}  # The join owns its nested records.
    with pytest.raises(ValueError, match="repeated wire units \\['b'\\]"):
        join_wire_catalogs([*parts, {"g": {"b": two}}])
    for roster in ({"f": {"a", "b"}}, {"f": {"a", "b", "c"}, "g": {"b"}}, {"f": {"b"}, "g": {"b"}}):
        with pytest.raises(ValueError, match="planned format and unit roster"):
            join_wire_catalogs(parts, roster=roster)
    with pytest.raises(ValueError, match="different weight wires"):  # Two activation aliases of one weight format.
        join_wire_catalogs([{W: {"b": one}}, {W + "@e4m3_per_row_unfloored_t2": {"b": two}}])
    join_wire_catalogs([{W: {"b": one}}, {W + "@e4m3_per_row_unfloored_t2": {"b": one}}])


def test_b2_part_is_a_host_record():
    fit, _, renders, windows = b2_case()
    part = b2_shards(fit, renders, windows, (1,), order=(0,))[0]
    assert isinstance(part, B2Part) and part.rows == range(SEQUENCES)
    assert all(type(v) is float for table in part.terms.values() for terms in table.values() for _, v in terms)
    assert replace(plan_sequence_groups(4, 2, **DRAW), weights=(1,)).shards[0].seq_indices == (0, 1, 2, 3)


# --- R2: the join takes each expected visit once, from one draw and one wave

def edited(parts, at, table, key, change):
    """``parts`` with one term list of part ``at`` changed."""
    part = parts[at]
    terms = part.terms | {table: part.terms[table] | {key: change(part.terms[table][key])}}
    return [*parts[:at], part._replace(terms=terms), *parts[at + 1:]]


def test_b2_join_refuses_a_repeated_dropped_or_moved_visit():
    fit, _, renders, windows = b2_case(idle=())
    parts = b2_shards(fit, renders, windows, (1, 1, 1), order=(0, 1, 2))
    key = "p", W
    double, drop = (lambda terms: terms[:1] + terms), (lambda terms: terms[1:])
    with pytest.raises(ValueError, match="invalid B2 shard terms"):
        join(fit, renders, edited(parts, 1, "total", key, double))
    with pytest.raises(ValueError, match="visits differ from the draw"):  # The other formats of the unit keep the row.
        join(fit, renders, edited(parts, 1, "total", key, drop))
    lost = parts
    for fmt in (W, A8, A4):  # Every format of the unit loses the row: only the draw or the trace can tell.
        lost = edited(lost, 1, "total", ("p", fmt), drop)
    lost[1] = lost[1]._replace(seen={"p": 3, "q": 4})
    owner = {"p": torch.nn.Linear(COLS, ROWS)}
    assert join(fit, renders, lost)[0] != join(fit, renders, parts)[0]
    for facts in (dict(visits={"p": range(SEQUENCES)}), dict(dense=owner)):
        assert joined(fit, renders, parts, **facts) == join(fit, renders, parts)
        with pytest.raises(ValueError, match="visits differ from the draw"):
            joined(fit, renders, lost, **facts)
    with pytest.raises(ValueError, match="visits differ from the draw"):  # The trace never routes row zero to q.
        joined(fit, renders, parts, visits={"q": range(1, SEQUENCES)})


def joined(fit, renders, parts, *, dense=None, menus=(W, A8, A4), identity="draw", **options):
    return measure_b2(fit, dense or {}, renders, list(menus), {}, PROBES, parts=parts, identity=identity, **options)


def test_b2_join_drops_no_dense_window_and_keeps_the_sparse_absence():
    fit, _, renders, windows = b2_case()
    windows[2] = [row for row in windows[2] if row[0] != ("p",)]
    parts = b2_shards(fit, renders, windows, (1, 1, 1), order=(0, 1, 2))
    trace = {"q": [n for n in range(SEQUENCES) if n != 4]}
    with pytest.raises(ValueError, match="visits differ from the draw"):
        joined(fit, renders, parts, dense={"p": torch.nn.Linear(COLS, ROWS)}, visits=trace)
    fit, _, renders, windows = b2_case()
    parts = b2_shards(fit, renders, windows, (1, 1, 1), order=(0, 1, 2))
    serial = measure_b2(fit, {}, renders, [W, A8, A4], {}, PROBES, windows=windows, batch=2)
    assert joined(fit, renders, parts, dense={"p": torch.nn.Linear(COLS, ROWS)}, visits=trace) == serial


def test_b2_join_checks_counts_against_the_visits():
    fit, _, renders, windows = b2_case()
    parts = b2_shards(fit, renders, windows, (1, 1, 1), order=(0, 1, 2))
    good = dict(parts[1].seen)
    assert good == {"p": 4, "q": 3}  # Row four never visits q.
    for seen in ({}, good | {"p": 0}, good | {"p": 3}, good | {"p": 1000}, good | {"q": 4}, good | {"p": True}, good | {"foreign": 1}):
        with pytest.raises(ValueError, match="invalid gradient count"):
            join(fit, renders, [parts[0], parts[1]._replace(seen=seen), parts[2]])
    empty = parts[0]._replace(rows=range(0, 0), terms=dict(total={}, a16={}, a8={}), seen={"foreign": 7})
    with pytest.raises(ValueError, match="missing, repeated or foreign"):
        join(fit, renders, [empty, *parts])


def envelope_case(rows=True):
    """A real A4 contract: it needs its A16 and A8 tables on every visit."""
    fit, weights, _, windows = b2_case(seed=61, idle=())
    menus = ("NVFP4", W)
    renders = {(n, f): (w.float() * 0.9).to(w.dtype) for n, w in weights.items() for f in menus}
    mask = torch.rand(fit.shape, generator=torch.Generator().manual_seed(6)) < 0.5
    mask[:, 0], mask[:, 1] = True, False
    maxima = {n: 4.0 for n in weights}

    def call(where, **options):
        part = slice(where.start, where.stop)
        return measure_b2(fit[part], {}, renders, list(menus), maxima, PROBES, decode_always_a16=True,
                          completion_mask=mask[part], batch=2, **options)
    ranges = batch_row_ranges(SEQUENCES, 2, (1, 1, 1))
    parts = [call(r, windows=windows[r.start:r.stop], shard=r, identity="draw", sequence_rows=B2Rows(SEQUENCES, PROBES, shard=True) if rows else None)
             for r in ranges]

    def fold(parts, held=None, mask_of=None):
        held = held or (B2Rows(SEQUENCES, PROBES) if rows else None)
        return measure_b2(fit, {}, renders, list(menus), maxima, PROBES, decode_always_a16=True, parts=parts, identity="draw",
                          completion_mask=mask if mask_of is None else mask_of, sequence_rows=held)
    return parts, fold, lambda held: call(range(SEQUENCES), windows=windows, sequence_rows=held), mask


def test_b2_envelope_needs_both_upgrades_of_every_visit():
    parts, fold, serial, mask = envelope_case(rows=False)
    key = "p", "NVFP4"
    assert fold(parts) == serial(None) and parts[0].terms["a16"].keys() == parts[0].terms["a8"].keys() == {key, ("q", "NVFP4")}
    for table in ("a16", "a8"):
        bare = [part._replace(terms=part.terms | {table: {}}) for part in parts]
        for bad in (bare, [bare[0], *parts[1:]], edited(parts, 1, table, key, lambda terms: terms[1:])):
            with pytest.raises(ValueError, match="misses paired activation terms"):
                fold(bad)
    with pytest.raises(ValueError, match="invalid B2 shard terms"):  # A weight-only cell has no upgrade.
        fold([parts[0]._replace(terms=parts[0].terms | dict(a16=parts[0].terms["a16"] | {("p", W): []})), *parts[1:]])
    for other in (~mask, mask.roll(1, 1)):  # Another mask, and equal counts at other positions.
        with pytest.raises(ValueError, match="draw, renders or activation policy"):
            fold(parts, mask_of=other)


def test_b2_signed_rows_are_checked_before_they_join():
    """The squared replay cannot see a sign. So no shard may write another shard's row."""
    parts, fold, serial, _ = envelope_case()
    key, (whole, got) = ("p", "NVFP4"), (B2Rows(SEQUENCES, PROBES) for _ in range(2))
    assert fold(parts, got) == serial(whole)
    a, b = whole.result(), got.result()
    assert a.keys() == b.keys() and all(torch.equal(a[k][f], b[k][f]) for k in a for f in a[k])

    def signed(at, change):
        held = {k: {bit: dict(rows) for bit, rows in bits.items()} for k, bits in parts[at].by_bits.items()}
        change(held)
        return [*parts[:at], parts[at]._replace(by_bits=held), *parts[at + 1:]]
    first = parts[0].by_bits[key]
    assert first.keys() == {4, 8, 16}

    def flip(held):  # The last shard rewrites row zero with the other sign at each precision.
        for bit, rows in held[key].items():
            rows[0] = -first[bit][0]
    for bad in (signed(2, flip), signed(1, lambda held: held.pop(key)), signed(1, lambda held: held[key].pop(8)),
                signed(1, lambda held: held[key][4].popitem()), signed(1, lambda held: held[key][16].update({4: torch.ones(1).double()})),
                signed(1, lambda held: held[key][4].update({4: 2 * held[key][4][4]}))):
        with pytest.raises(ValueError, match="signed B2 rows differ from their terms"):
            fold(bad)
    with pytest.raises(ValueError, match="foreign signed B2 rows"):
        fold(signed(1, lambda held: held.update({("p", W): held[key]})))
    with pytest.raises(ValueError, match="no per-sequence rows"):
        fold([parts[0]._replace(sequence_rows=None), *parts[1:]])
    with pytest.raises(ValueError, match="signed B2 rows differ from their terms"):  # The weight-only cells too.
        fold([parts[0]._replace(sequence_rows=B2Rows(SEQUENCES, PROBES, shard=True)), *parts[1:]])


def test_b2_shards_bind_one_draw_and_one_wave():
    fit, _, renders, windows = b2_case(idle=())
    stale = b2_case(seed=99, idle=())[3]
    mine = b2_shards(fit, renders, windows, (1, 1, 1), order=(0, 1, 2), identity="draw-17")
    theirs = b2_shards(fit, renders, stale, (1, 1, 1), order=(0, 1, 2), identity="draw-99")
    assert joined(fit, renders, mine, identity="draw-17") == measure_b2(fit, {}, renders, [W, A8, A4], {}, PROBES, windows=windows, batch=2)
    for parts, identity in (([mine[0], theirs[1], mine[2]], "draw-17"), (mine, "draw-99")):
        with pytest.raises(ValueError, match="draw, renders or activation policy"):
            joined(fit, renders, parts, identity=identity)
    for call in (lambda: joined(fit, renders, mine, identity=None), lambda: b2_shards(fit, renders, windows, (1, 1), identity="")):
        with pytest.raises(ValueError, match="need the identity of their draw and wave"):  # No shard can leave it out.
            call()
    other = b2_shards(fit, renders, windows, (1, 1, 1), order=(0, 1, 2), identity="draw-17", a16_only=frozenset({"p"}))
    with pytest.raises(ValueError, match="draw, renders or activation policy"):  # Another activation policy for p.
        joined(fit, renders, other, identity="draw-17")


def test_weight_only_rows_replay_their_own_scalar_before_merge():
    parts, fold, _, _ = envelope_case()
    rows = parts[0].sequence_rows._z["p", W]
    assert not torch.equal(rows[0].square().sum(), rows[1].square().sum())
    rows[0], rows[1] = rows[1], rows[0]
    target = B2Rows(SEQUENCES, PROBES)
    with pytest.raises(ValueError, match="signed B2 rows differ from their terms"):
        fold(parts, target)
    assert target.result() == {}


def test_raw_embedding_has_no_terms_or_vectors_and_shards_have_unit_stride():
    key = ("embed", "raw")
    cells = frozenset([key])
    rows = B2Rows(1, 1, shard=True)
    part = B2Part(range(1), 1, cells, dict(total={key: []}, a16={}, a8={}), {"embed": 1}, {}, rows)
    def join(p):
        return probe._join_b2([p], 1, 1, cells, raw=cells, keep_rows=True)
    assert join(part)[0] == {key: 0.0}
    with pytest.raises(ValueError, match="sequence shard"):
        join(part._replace(rows=range(0, 1, 2)))
    with pytest.raises(ValueError, match="invalid B2 shard terms"):
        join(part._replace(terms=part.terms | dict(total={key: [(0, 1.0)]})))
    rows.add(key, 0, torch.ones(1))
    with pytest.raises(ValueError, match="foreign signed B2 rows"):
        join(part)


def test_b2_rows_merge_checks_folds_reads_an_iterator_once_and_keeps_zero_keys():
    key = "u", W

    def shard(n, fold=(0.5,), **state):
        rows = B2Rows(2, 1, shard=True, folds={key: torch.tensor(fold)})
        rows.bind("cpu")
        rows.add(key, n, torch.ones(1), torch.ones(1, 1))
        for name, value in state.items():
            setattr(rows, name, value)
        return rows

    def merged(shards):
        rows = B2Rows(2, 1, folds={key: torch.tensor((0.5,))})
        rows.bind("cpu")
        rows.merge(shards)
        return rows
    from_list, from_iterator = (merged(s).result()[key] for s in ([shard(1), shard(0)], iter([shard(1), shard(0)])))
    assert from_list.keys() == from_iterator.keys() >= {"b2_grad_out", "b2_fold"}
    assert torch.equal(from_iterator["b2_grad_out"], torch.tensor([2.0]).double())
    for bad in (shard(1, (3.0,)), shard(1, folds={key: torch.tensor((0.5,)).double()}), shard(1, folds={key: torch.tensor((0.5, 0.5))})):
        with pytest.raises(ValueError, match="differ in their fold vectors"):
            merged([shard(0), bad])
    with pytest.raises(ValueError, match="scale gradient without its rows"):
        merged([shard(0), shard(1, _grad={("ghost", W): [(1, torch.ones(1))]})])
    with pytest.raises(ValueError, match="marks a visited key as zero"):
        merged([shard(0), shard(1, zero_keys={key})])
    kept = merged([shard(0, zero_keys={("idle", W), ("late", W)}), shard(1, zero_keys={("idle", W)})])
    assert kept.zero_keys == {("idle", W), ("late", W)} and not kept.result()["idle", W]["z"].any()


# --- R2: Stage 1b with peers, and what each device is charged for

def _urtq_case(stage1_case, put, *, fold):
    """One dense URTQ1 shard with a fold or a native alternative."""
    from prismaquant import pact_stage1b, urtq_spec
    from prismaquant.pqx_cache import PqxCache
    from prismaquant.pqx_pool import CacheKey

    case = stage1_case
    gen = torch.Generator().manual_seed(71)
    weight = case.model.get_submodule(case.dense).weight
    rows, cols = weight.shape
    layout = urtq_spec.urtq_linear_bytes(cols, rows, 4)
    key = CacheKey(case.dense, 4, "urtq1_cubic", "src", "cal", "enc", 0.025, 19021, "refit_p2", "ieee_fp32", quant_format="urtq1")
    cache = PqxCache(case.root / "pool")
    data = {"ext.trellis": torch.randint(-2**15, 2**15, tuple(layout.trellis_shape), dtype=torch.int16, generator=gen),
            "urtq1": torch.tensor(urtq_spec.URTQ1_MARKER, dtype=torch.int32),
            "su": (0.1 * (1 + torch.rand(layout.in_pad, generator=gen))).half(),
            "sv": (1 + torch.rand(layout.out_pad, generator=gen)).half()}
    cache.put_tensors(key, data)
    # Give the random trellis a related source with a nonzero scale correction.
    weight.copy_(urtq_spec.render_urtq1(data["ext.trellis"], data["su"], data["sv"], 4)[:rows, :cols] * 1.1)
    x = torch.randn(4 * cols, cols, generator=gen).double()

    class Metric:
        cal_id, digests = "cal", {}

        def __call__(self, name):
            return x.T @ x / len(x), torch.ones(rows).double()
    menu = [A4] if fold else [A4, "FP8_E4M3"]
    topology = put("fold-topology", dict(blocks=[dict(module=case.dense, members=[case.dense], candidate_formats=[[f, f] for f in menu])]))
    plan = put("fold-plan", case.plan | dict(lane="pqx", topology_sha256=topology["sha256"]))
    spec = case.request("dense", None) | dict(topology=topology, plan_inputs=plan)
    if fold:
        spec["encoder_capture"] = {}
    spec.pop("wire_shard")
    record = dict(cache_key=asdict(key), file=key.path, size=cache.get(key)["size"], sha256=cache.entry_digests(key)[0])
    shard = dict(inputs=spec, pools=[str(case.root / "pool")], catalog={A4: {case.dense: record}})
    changes = spec | dict(wire_shard=put("fold-shard", shard))

    def run(name, peers=0, **more):
        folds = lambda plan, fit, wires, scope: {0: pact_stage1b.Folder(cache, Metric(), "full")}
        return case.run("dense", name, peers, folds=folds if fold else None, **changes | more)
    return SimpleNamespace(run=run, rows=rows, weight=weight, case=case)


@pytest.fixture
def folded_case(stage1_case, put):  # noqa: F811
    return _urtq_case(stage1_case, put, fold=True)


def test_stage1_pqx_escapes_only_the_flipped_row_candidate(stage1_case, put):  # noqa: F811
    from prismaquant.pact_campaign_io import campaign_json, read_pin
    from tests.test_pqx_stage1_pricing import prices

    case = _urtq_case(stage1_case, put, fold=False)
    case.weight[1].mul_(-.3 / 1.1)
    result = case.run("damaged")
    root, name = stage1_case.root / "damaged", stage1_case.dense
    ref = campaign_json(result["shard.json"])["sensitivity"]
    cells = read_pin(root, ref)["per_unit"][name]
    assert not cells[A4]["guard"]["reasons"] and "row=1 sign-flip" in cells[A4]["wire_health"]
    assert "wire_health" not in cells["FP8_E4M3"]
    rows, cols = case.weight.shape
    units = {name: dict(structure="dense", in_features=cols, out_features=rows)}
    schedule = prices(root, units, pin=ref, compat_profile="extended")
    assert schedule["row_collapse_escapes"] == {name: {A4: dict(wire_health=cells[A4]["wire_health"])}}
    assert [option["assignment"] for block in schedule["blocks"] for option in block] == [{name: "FP8_E4M3"}]


def storage(tensors):
    """The bytes of the distinct buffers behind some tensors."""
    return sum({t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in tensors}.values())


def held_rows(rows):
    return [*(z for held in rows._z.values() for z in held.values()),
            *(t for g in rows._grad.values() for t in ([v for _, v in g] if isinstance(g, list) else [g]))]


def test_stage1b_with_peers_writes_the_serial_shard_within_its_row_charge(folded_case, monkeypatch):
    """The first device holds one gradient per visit of its own shard beside the merged rows and the flat copy."""
    from prismaquant import pact_campaign_workspace as workspace

    serial = folded_case.run("serial")
    assert "b2_rows.safetensors" in serial
    charged, measured, whole = [], [], []
    waves, merge, host = workspace.stage1_waves, B2Rows.merge, probe.host_rows

    def merged(self, shards):
        shards = list(shards)
        merge(self, shards)
        measured.append(storage(held_rows(self) + held_rows(shards[0])))
        whole.append(2 * self.retained_bytes(folded_case.rows))

    def transfer(rows, fields):
        out = host(rows, fields)
        measured.append(storage([t for row in rows.values() for t in row.values()]) + storage([t for r in out.values() for t in r.values()]))
        return out
    monkeypatch.setattr(workspace, "stage1_waves", lambda spaces, guard: charged.append(sum(s.renders for s in spaces.values())) or waves(spaces, guard))
    monkeypatch.setattr(B2Rows, "merge", merged)
    monkeypatch.setattr(probe, "host_rows", transfer)
    monkeypatch.setattr(probe, "replica_windows", last_first)
    for peers in (1, 2):
        for log in (charged, measured, whole):
            log.clear()
        assert folded_case.run(f"peers-{peers}", peers) == serial
        rows = charged[0] - 2 * 4 * folded_case.weight.numel()  # Two FP32 renders: the encoder's and the fold's.
        assert max(measured) <= rows and max(measured) > whole[0]  # Control: one vector per key is not enough.


def test_stage1b_rows_must_sum_to_their_price(folded_case, monkeypatch):
    host = probe.host_rows

    def changed(rows, fields):
        out = host(rows, fields)
        next(iter(out.values()))["b2_seq"][0] += 1
        return out
    monkeypatch.setattr(probe, "host_rows", changed)
    with pytest.raises(ValueError, match="per-sequence B2 rows differ from their prices"):
        folded_case.run("changed")


def test_stage1_binds_its_shards_to_the_routes_and_the_draw(stage1_case, monkeypatch):
    """A routed unit that loses one visit in every format looks consistent. Only the route trace can show it."""
    measure, unit, lose, named = probe.measure_b2, "model.layers.5.ffn.experts.0.down", [], []

    def edited(*args, shard=None, **options):
        part = measure(*args, shard=shard, **options)
        if options.get("identity"):
            named.append(options["identity"])
        if shard is None or not lose or not part.seen.get(unit):
            return part
        lose.clear()
        total = part.terms["total"]
        n = min(len(total[unit, f]) for f in (W, A8))
        cut = {(unit, f): total[unit, f][1:] for f in (W, A8)}
        return part._replace(terms=part.terms | dict(total=total | cut), seen=part.seen | {unit: n - 1})
    monkeypatch.setattr(probe, "measure_b2", edited)
    first = stage1_case.run("experts", "whole", 1)
    draws = set(named)
    named.clear()
    assert stage1_case.run("experts", "again", 1) == first and set(named) == draws and all(draws)
    named.clear()
    stage1_case.run("experts", "reseeded", 1, seed_base=7)
    assert named and draws.isdisjoint(named)  # The same renders under another seed are another draw.
    lose.append(unit)
    with pytest.raises(ValueError, match="B2 shard visits differ from the draw"):
        stage1_case.run("experts", "lossy", 1)
    assert not lose


def test_only_the_first_device_is_charged_for_the_wire_decode(stage1_case, monkeypatch):
    """A peer's guard refuses the decode bytes, and one host pool holds one decode, not one for each replica."""
    from prismaquant import memory_management, pact_campaign_workspace as workspace

    decode, host, space = 1 << 40, 1 << 38, workspace.stage1_space
    monkeypatch.setattr(workspace, "stage1_space", lambda *a, **k: space(*a, **k)._replace(decode=decode, host=host))
    guards = []

    def guard(_):
        limit, asked = (decode if guards else 2 * decode), []

        def fits(label, reserve_bytes=0, reserve_device_bytes=0):
            asked.append((label, reserve_bytes, reserve_device_bytes))
            return reserve_bytes < 2 * host and reserve_device_bytes < limit

        def check(label, reserve_bytes=0, reserve_device_bytes=0):
            if not fits(label, reserve_bytes, reserve_device_bytes):
                raise memory_management.ResourceRefusal(f"{label}: {reserve_bytes} {reserve_device_bytes}")
            return {}
        for call in (fits, check):
            setattr(call, memory_management.SEPARATE_RESERVATIONS, True)
        guards.append(SimpleNamespace(check=check, reservation_probe=lambda: fits, asked=asked, device=torch.device("cpu")))
        return guards[-1]
    monkeypatch.setattr(probe, "campaign_capture_guard", guard)
    serial = stage1_case.run("experts", "serial")
    guards.clear()
    assert stage1_case.run("experts", "peered", 1) == serial
    home, peer = (max(device for _, _, device in g.asked) for g in guards)
    assert home >= decode > peer > 0


def test_stage1_observes_every_replica_on_its_own_device(monkeypatch):
    from prismaquant.wire_producer_contract import WIRE_GPU_ARCH

    monkeypatch.setenv("PACT_IMAGE_DIGEST", "sha256:" + "0" * 64)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: {0: (8, 6), 1: (12, 1)}[torch.device(device).index])
    device = torch.device("cuda", 1)
    head = SimpleNamespace(weight=SimpleNamespace(device=device, dtype=torch.bfloat16))
    model = SimpleNamespace(get_output_embeddings=lambda: head)
    seen = probe._stage1_observation(dict(stacks={}), {}, model, {}, device)["numeric_class"]
    assert seen["device_arch"] == WIRE_GPU_ARCH["aarch64-cuda"] == "sm_121" and seen["dtype_contract"] == "bf16"


def test_stage1_refuses_a_replica_of_another_numeric_class(stage1_case, monkeypatch):
    seen = []
    monkeypatch.setattr(probe, "_stage1_observation", lambda *a: seen.append(a[-1]) or {"numeric_class": dict(n=len(seen))})
    with pytest.raises(ValueError, match="differ in their numeric class"):
        stage1_case.run("dense", "classes", 1)
    assert seen == [torch.empty(1).device] * 2


# --- R2: the wire inputs, the pooled check and the catalog

def test_one_weighted_input_stays_within_its_charge(tmp_path, monkeypatch):
    """Three output-weighted slices of one tensor share its metric. Real prepared tensors, distinct live storage."""
    from safetensors.torch import save_file
    from tessera.export import ActivationSource
    from tests.dag_fixtures.pact_campaign_wire_fp8 import FMT, partition_members
    from torch.utils._pytree import tree_iter

    rows, cols, gen = 96, 256, torch.Generator().manual_seed(73)
    keys = {f"model.layers.{i}.qkv_proj": f"model.layers.{i}.qkv_proj.weight" for i in range(2)}
    save_file({k: torch.randn(rows, cols, generator=gen).bfloat16() for k in keys.values()}, tmp_path / "w.safetensors")
    plan = dict(model=str(tmp_path), tensor_parallel=1, format_entries={}, source_keys=keys, producer_modules=dict(m="m"),
                runtime_modules=dict(m="m"), stacks={}, expert_units={})
    parts = {v: partition_members(k, [v], {v: rows}, [32, 32, 32]) for k, v in keys.items()}
    diags = {k: torch.rand(rows, generator=gen) + 0.5 for k in keys}
    activation = ActivationSource({k: torch.eye(cols) for k in keys}, dict(text_sha256="a" * 64, fit_tokens=2, fit_ids_sha256="b" * 64),
                                  hout_diags=diags, refit_objective="hessian")
    prefetch, seen = wire._prefetch_chunks, []

    def measured(chunks, prepare, device, *, charge, limit, admit):
        def one(chunk):
            data = prepare(chunk)
            weights = [row[3]["row_weight"] for row in data]
            name = keys_of[chunk[0][1]]
            assert all(torch.equal(w, diags[name][32 * j:32 * (j + 1)]) for j, w in enumerate(weights)) and len(weights) == 3
            seen.append((charge(chunk), storage([t for t in tree_iter(data) if isinstance(t, torch.Tensor)]), limit))
            return data
        yield from prefetch(chunks, one, device, charge=charge, limit=limit, admit=admit)
    keys_of = {v: k for k, v in keys.items()}
    monkeypatch.setattr(wire, "_dense_roles", lambda *a: (parts, {}))
    monkeypatch.setattr(wire, "_wire_chunk_budget", lambda _: 8 * cols * (rows + cols))
    monkeypatch.setattr(wire, "_prefetch_chunks", measured)
    encoded = []
    monkeypatch.setattr(wire, "_encode_chunk", lambda inputs, recipes, slots, *a, **k: encoded.extend(row[-1][0] for row in inputs))
    with pytest.raises(ValueError, match="incomplete wire roles for m"):  # The encoder double publishes nothing.
        wire._encode_module(plan, {}, tmp_path, tmp_path, "cpu", "m", list(keys), [FMT], activation, ({}, dict.fromkeys(keys.values(), "w.safetensors")))
    assert encoded == [(i, 0, j) for i in range(2) for j in range(3)] and len(seen) == 2
    assert all(live <= charge for charge, live, _ in seen) and sum(live for _, live, _ in seen) <= seen[0][2]


def test_prefetch_reads_the_memory_of_the_moment(monkeypatch):
    monkeypatch.setattr(wire, "ordered_io_windows", submit_inline)
    live, beside = [], {}

    class Input:
        pass

    def prepare(i):
        beside[i] = [j for j, held in live if held() is not None]
        value = Input()
        live.append((i, ref(value)))
        return value
    for value in wire._prefetch_chunks(range(4), prepare, "cpu", limit=1, admit=lambda i: i != 2):
        del value
    assert beside == {0: [], 1: [0], 2: [], 3: [2]}  # The refused input waits until the caller drops its own.


def test_wire_room_counts_the_spare_blocks_and_keeps_an_eighth_free(monkeypatch):
    from prismaquant import memory_management

    assert wire._wire_room("cpu", 1 << 60)
    monkeypatch.setattr(memory_management, "cuda_memory_info", lambda device: (300, 800))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 90)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 40)
    assert wire._wire_room("cuda", 250) and not wire._wire_room("cuda", 251)


def test_every_producer_path_asks_for_the_second_input(tmp_path, monkeypatch):
    from tests.dag_fixtures.pact_campaign_wire_fp8 import expert_source

    run, *_ = expert_source(tmp_path, False)
    asked = []
    monkeypatch.setattr(wire, "_wire_room", lambda device, nbytes: asked.append(nbytes) or False)
    refused = run(1, tmp_path / "refused")
    assert len(asked) == 8 and min(asked) >= 8 * 32 * 64 + (8 + 16) * 32**2  # Nine units: each one after the first asks.
    monkeypatch.setattr(wire, "_wire_room", lambda device, nbytes: True)
    assert wire.codec.encoded(refused) == wire.codec.encoded(run(1, tmp_path / "admitted"))


def copy_streams(monkeypatch, log):
    """Discrete CUDA streams as doubles."""
    class Stream:
        def __init__(self, name):
            self.name = name

        def record_event(self):
            return object()

        def wait_event(self, event):
            pass

        def synchronize(self):
            log.append(self.name)
    monkeypatch.setattr(wire, "_copy_stream", lambda device: (Stream("main"), Stream("copies")))
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())


@pytest.mark.parametrize("end", ["error", "close", "load", "complete"])
def test_an_ended_prefetch_leaves_no_copy_in_flight(monkeypatch, end):
    """The unconsumed input has queued copies. The walk waits for them after its worker ended, before the caller goes on."""
    log, ahead = [], Event()
    copy_streams(monkeypatch, log)

    def prepare(i):
        if i == 1:
            ahead.set()
            if end == "load":
                raise OSError("read failed")
        log.append(i)
        return i
    walk = wire._prefetch_chunks([0, 1], prepare, "cuda")
    if end == "complete":
        assert list(walk) == [0, 1]
    elif end == "load":
        with pytest.raises(OSError, match="read failed"):
            list(walk)
    else:
        with pytest.raises(RuntimeError, match="encode failed") if end == "error" else nullcontext():
            with closing(walk):
                assert next(walk) == 0 and ahead.wait(WAIT)
                if end == "error":
                    raise RuntimeError("encode failed")
    assert log == ([0, "copies"] if end == "load" else [0, 1, "copies"])


def test_the_last_leaf_of_an_input_dies_before_the_next_load(monkeypatch):
    class Leaf(torch.Tensor):
        is_cuda = True

        def record_stream(self, stream):
            pass
    copy_streams(monkeypatch, [])
    monkeypatch.setattr(wire, "ordered_io_windows", submit_inline)
    held, alive = [], []

    def prepare(i):
        alive.append([r() is not None for r in held])
        value = torch.ones(8).as_subclass(Leaf)
        held.append(ref(value))
        return {"last": value}
    for value in wire._prefetch_chunks(range(3), prepare, "cpu", charge=lambda _: 32, limit=32):
        del value
    assert alive == [[], [False], [False, False]]


@pytest.fixture
def pqx_catalog(tmp_path):
    from prismaquant.digests import file_sha256hex
    from tests.dag_fixtures import pqx_stage1_pricing as pq

    pool, records = pq.cache.PqxCache(tmp_path), {}
    for name in "abcd":
        key = replace(pq.key(), unit=name)
        size = pool.put_tensors(key, pq.tensors(2))["size"]
        records[name] = dict(cache_key=asdict(key), size=size, file=key.path, sha256=file_sha256hex(tmp_path / key.path))

    def read(records):
        ref = wire.write(tmp_path, f"wire-{len(list(tmp_path.iterdir()))}.json", wire.codec.encoded(dict(inputs={}, catalog={pq.K2: records})))
        return wire.stage1_wire_catalog(dict(wire_shard=ref), tmp_path, dict(lane="pqx", stacks={}))[1][pq.K2]
    return SimpleNamespace(read=read, records=records, root=tmp_path, fmt=pq.K2)


def test_a_failed_pool_check_joins_the_checks_that_started(pqx_catalog, monkeypatch):
    """The first error reaches the caller only after the started check ends. ``joining`` opens in the join alone."""
    started, joining, ended, join, get = Event(), Event(), [], wire.wait, wire.PqxReader.get

    def slow(self, key, **options):
        if key.unit == "a":
            assert started.wait(WAIT)
            raise ValueError("first failed")
        started.set()
        assert joining.wait(WAIT)
        ended.append(key.unit)
        return get(self, key, **options)
    monkeypatch.setattr(wire.PqxReader, "get", slow)
    monkeypatch.setattr(wire, "wait", lambda checks, **k: joining.set() or join(checks, **k))
    with pytest.raises(ValueError, match="first failed"):
        pqx_catalog.read(pqx_catalog.records)
    assert "b" in ended
    count = len(ended)
    wire.ENGINE.submit(int).result()  # A later pool task runs, and no abandoned check is left behind it.
    assert len(ended) == count


def test_partial_submission_drains_the_reader_and_rejects_the_queued_call(pqx_catalog, monkeypatch):
    import threading
    from prismaquant.io_engine import IOEngine

    engine = IOEngine()
    engine.width = 2
    started, joining, reads = Event(), Event(), []
    start, wait, get = threading.Thread.start, wire.wait, wire.PqxReader.get

    def fail_second(thread):
        if thread.name == "pq-io_1":
            assert started.wait(WAIT)
            raise RuntimeError("second read refused")
        return start(thread)

    def read(self, key, **options):
        started.set()
        assert joining.wait(WAIT)
        result = get(self, key, **options)
        reads.append(key.unit)
        return result

    monkeypatch.setattr(wire, "ENGINE", engine)
    monkeypatch.setattr(wire, "wait", lambda checks: joining.set() or wait(checks))
    monkeypatch.setattr(wire.PqxReader, "get", read)
    monkeypatch.setattr(threading.Thread, "start", fail_second)
    try:
        with pytest.raises(RuntimeError, match="second read refused"):
            pqx_catalog.read(pqx_catalog.records)
        assert reads == ["a"]
    finally:
        joining.set()
        engine._pool.shutdown()
    assert reads == ["a"]


def test_scratch_write_to_another_slot_does_not_mutate_a_decoder_boundary():
    from prismaquant.layer_major import _Bundles, decoder_output

    plane = torch.zeros(2, 1, 3)
    io = SimpleNamespace(put=lambda *_: None, get=lambda p, key: p[key[1]])
    bundle = _Bundles(lambda *_: plane, io, range(2))
    primary = torch.ones(1, 3)
    bundle.save(0, range(1), 1, primary, (primary, plane[0]))
    boundary = bundle.load(0, range(1), primary)
    def decoder(h):
        plane[1].fill_(2)
        return h
    assert torch.equal(decoder_output(decoder, boundary, (), {}, 1)[1], torch.zeros_like(primary))
    with pytest.raises(ValueError, match="mutated its input"):
        decoder_output(lambda h: h[1].add_(1), boundary, (), {}, 1)


def test_an_unpinned_entry_states_no_byte_digest(pqx_catalog):
    """A size check is not a byte check. The receipt of an entry without a trusted pin says so with a null digest."""
    records, root = pqx_catalog.records, pqx_catalog.root
    assert pqx_catalog.read(records) == records
    path = root / records["b"]["file"]
    data = path.read_bytes()
    path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(ValueError):
        pqx_catalog.read(records)
    bare = pqx_catalog.read({"b": {k: v for k, v in records["b"].items() if k != "sha256"}})
    weights = {n: torch.ones(257, 129, dtype=torch.bfloat16) for n in "ab"}
    held = {pqx_catalog.fmt: dict(a=records["a"], b=bare["b"])}
    cells = wire.pqx_wires(weights, [pqx_catalog.fmt], root, held, header_only=True)[1]
    assert cells["a"][pqx_catalog.fmt]["wire_sha256"] == records["a"]["sha256"]
    assert cells["b"][pqx_catalog.fmt]["wire_sha256"] is None


@pytest.mark.parametrize("fault", [None, "unit", "missing file", "changed file"])
def test_mtp_publishes_no_pin_for_an_incomplete_catalog(tmp_path, monkeypatch, fault):
    from prismaquant import tessera_serving_runtime_pin
    from prismaquant.digests import bytes_sha256hex

    plan = dict(mtp_plan=dict(members=dict(m=["q", "k"]), formats=dict(m="f")), topology_sha256="T")
    spec = dict(plan_inputs="P", topology=dict(sha256="T"))
    members = ["q"] if fault == "unit" else ["q", "k"]

    def encode(*_a, **_k):
        out = {}
        for name in members:
            digest = bytes_sha256hex(name.encode())
            if (fault, name) != ("missing file", "k"):
                (tmp_path / name).write_bytes(b"x" if (fault, name) == ("changed file", "k") else name.encode())
            out[name] = dict(blob_bytes=1, blob_sha256=digest, source_wire_sha256=digest, rel_path=name, identity={})
        return dict(f=out)
    for name, double in dict(require_spark_host=lambda: None, measured_environment=lambda *a: None, read_pin=lambda *a: plan,
                             _wire_activations=lambda *a, **k: nullcontext(lambda module: None), _wire_checkpoint=lambda *a: None,
                             _encode_module=encode).items():
        monkeypatch.setattr(wire, name, double)
    monkeypatch.setattr(tessera_serving_runtime_pin, "require_pinned_tessera_runtime", lambda: None)
    pinned = tmp_path / "wire-shard.pin.json"
    if fault:
        with pytest.raises((ValueError, FileNotFoundError)):
            wire.wire_mtp(spec, tmp_path, tmp_path, device="cpu")
        assert not pinned.exists() and not (tmp_path / "wire-shard.json").exists()
    else:
        wire.wire_mtp(spec, tmp_path, tmp_path, device="cpu")
        assert pinned.exists()


def test_an_added_producer_platform_is_refused_without_a_key_error(monkeypatch):
    """A supported platform still needs a qualified producer."""
    from prismaquant import pact_campaign_io

    image = "repo/wire@sha256:" + "a" * 64
    environment = dict(producers=dict.fromkeys(("aarch64-cuda", "x86_64-cuda"), image), serving=dict(image=image))
    asked = []
    def refuse(placement, *, operation, platform):
        asked.append((operation, platform, placement))
        raise ValueError(placement["placement_reason"])
    monkeypatch.setattr(pact_campaign_io, "require_worker_host", refuse)
    plan, spec = dict(environment=environment), dict(environment=environment)
    with pytest.raises(ValueError, match="requires a qualified x86_64-cuda producer"):
        wire._wire_provenance(plan, spec | dict(producer_platform="x86_64-cuda"))
    with pytest.raises(ValueError):
        wire._wire_provenance(plan, spec | dict(producer_platform="aarch64-cuda"))
    assert asked[0][:2] == ("wire-shard", "x86_64-cuda") and asked[0][2]["allowed_hosts"] == []
    assert asked[1][2] is pact_campaign_io.WIRE_PLACEMENT["aarch64-cuda"]
    with pytest.raises(ValueError, match="missing wire producer platform"):
        wire._wire_provenance(plan, spec | dict(producer_platform="riscv-cuda"))
