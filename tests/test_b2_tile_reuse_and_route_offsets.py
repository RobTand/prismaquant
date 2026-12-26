"""B2 CPU checks. One math thread, one I/O worker and less than 64 MiB of tensors."""
from contextlib import closing, nullcontext
from functools import partial
from math import inf, nextafter
import sys
from types import SimpleNamespace
from weakref import ref

import pytest
import torch

from prismaquant import pact_campaign_probe as probe
from prismaquant.format_registry import get_format
from prismaquant.layer_major import LayerMajor
from prismaquant.pact_campaign_workspace import Stage1Space, stage1_waves
from tests.deepseek_v41_fixtures import boundary_draw
from tests.priced_model_screen import priced_model_screen  # noqa: F401
from tests.pact_campaign_checkout import put  # noqa: F401

W = "TESSERA_BF16_K1_R1024"
A = "TESSERA_E4M3_K1_R1024@e4m3_per_row_unfloored_t2"


@pytest.mark.parametrize("base,changed", [(-40.35, 44.93), (-120., 45.), (0., 1e-5)])
def test_sparse_swiglu_gate_matches_forward_and_smooth_limit(base, changed):
    from torch import nn

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(6363)
        block = nn.Module()
        for role, value in (("gate_proj", base), ("up_proj", 2.), ("down_proj", 3.)):
            layer = nn.Linear(1, 1, bias=False).requires_grad_(False)
            layer.weight.fill_(value)
            setattr(block, role, layer)
    block.act_fn = nn.SiLU()
    name = "shared_expert.gate_proj"
    dense = {name: block.gate_proj}
    modules = dict(block.named_modules(prefix="shared_expert"))
    gates = probe._swiglu_taps(dense, [], modules, {name})
    assert set(dense) == {name, "shared_expert.up_proj", "shared_expert.down_proj"}
    x = torch.ones(1, 1, requires_grad=True)
    captured = []
    with probe.projection_taps(dense, [], lambda *tap: captured.append(tap)):
        out = block.down_proj(block.act_fn(block.gate_proj(x)) * block.up_proj(x))
    grads = torch.autograd.grad(out.sum(), [t[-1] for t in captured])
    window = [(*tap[:-1], g[None]) for tap, g in zip(captured, grads)]
    rendered = torch.tensor([[changed]])
    after = block.down_proj(block.act_fn(x @ rendered.T) * block.up_proj(x))
    expected = float((after - out).detach().double().square() / 2)
    linear = float((grads[0] * (changed - base)).double().square() / 2)
    args = x.detach(), dense, {(name, W): rendered}, {name: [W]}, {}, 1
    prices, seen = probe.measure_b2(*args, windows=[window], swiglu=gates)
    assert seen == {name: 1} and prices == pytest.approx({(name, W): expected}, rel=2e-6, abs=0)
    if base == 0:
        assert expected == pytest.approx(linear, rel=2e-5, abs=0)
    else:
        assert linear < 1e-20 and expected > 30_000
    if base == -120:
        assert grads[0].item() == 0
        part = probe.measure_b2(*args, windows=[window], swiglu=gates, shard=range(1), identity="gate")
        assert probe.measure_b2(*args, parts=[part], identity="gate") == (prices, seen)
    block.act_fn = nn.GELU()
    assert not probe._swiglu_taps({name: block.gate_proj}, [], modules, {name})


@pytest.mark.parametrize("grouped", [False, True])
def test_packed_swiglu_uses_live_slot_order_clamps_and_pre_down_weight(grouped):
    model, _, _, _ = boundary_draw(grouped=grouped)
    module = model.model.layers[5].ffn.experts
    module.gate_up_proj.zero_()
    module.down_proj.zero_()
    module.gate_up_proj[0, 0, 0] = -120
    module.gate_up_proj[0, 32, 0] = 30
    module.down_proj[0, 0, 0] = 2
    ids = torch.tensor([[1, 0], [0, 1]])
    weights = torch.tensor([[0.75, 0.25], [0.5, 0.5]])
    x = torch.ones(2, 32, requires_grad=True)
    gate = "experts.0.w1"
    groups = {"gate_up_proj": {0: (gate, "experts.0.w3")}}
    pairs = probe._swiglu_taps({}, [(module, groups, 0)], {}, {gate})
    captured = []
    def observe(names, inputs, matrices, output, **kw):
        captured.append((names, inputs.detach(), matrices, output, kw.get("rows")))
    with probe.projection_taps({}, [(module, groups, lambda: (ids, weights))], observe):
        before = module(x, ids, weights)
    probe_rows = torch.tensor([[1., -3.], [2., 1.]])
    window = []
    for names, inputs, matrices, output, rows in captured:
        grad = torch.stack([torch.autograd.grad(before[:, 0] @ p, output, retain_graph=True)[0] for p in probe_rows])
        window.append((names, inputs, matrices, grad if rows is None else grad[:, slice(*rows)]))
    rendered = module.gate_up_proj[0, :32].clone()
    rendered[0, 0] = 45
    trace = dict(topk_ids=ids[None], topk_weights=weights[None])
    prices, seen = probe.measure_b2(torch.zeros(1, 2), {}, {(gate, W): rendered}, {gate: [W]}, {}, 2,
                                    windows=[window], swiglu=pairs, route_trace=trace)
    module.gate_up_proj[0, :32].copy_(rendered)
    after = module(x.detach(), ids, weights)
    expected = (probe_rows @ (after - before.detach())[:, 0]).double().square().mean() / 2
    assert expected > 1_000 and seen == {gate: 1}
    assert prices == pytest.approx({(gate, W): expected.item()}, rel=2e-6)


def test_swiglu_activation_and_weight_deltas_are_separate(monkeypatch):
    monkeypatch.setattr(probe, "STAGE1_TILE_ELEMENTS", 2)
    # Two nonmaximal inputs leave distinct residuals for the second FP8 term.
    x = torch.tensor([[1., .19, .6234], [.25, 1., .4321]])
    qx = x.clone()
    qx[:1] = get_format(A).activation_quantize_dequantize(x[:1])
    assert not torch.equal(x, qx)
    w = torch.tensor([[1., -4., .75], [.5, .25, -.5]])
    rendered = w + .125
    gate, up, down = "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"
    window = [((n,), x, (matrix,), torch.ones(1, 2, 2)) for n, matrix in
              ((gate, w), (up, torch.eye(2, 3)), (down, torch.eye(2)))]
    key = gate, A
    part = probe.measure_b2(torch.zeros(1, 2), {}, {key: rendered}, {gate: [A]}, {}, 1, windows=[window],
                            swiglu={gate: probe._SwiGLU(up, down, None)}, decode_always_a16=True,
                            completion_mask=torch.tensor([[False, True]]), shard=range(1), identity="joint")
    def score(rows):
        silu = torch.nn.functional.silu
        return float(((silu(rows @ rendered.T) - silu(x @ w.T)) * x[:, :2]).sum().double().square() / 2)
    assert score(x) != score(qx)
    for table, rows in (("total", qx), ("a16", x)):
        assert part.terms[table][key][0][1] == pytest.approx(score(rows), rel=2e-6)


def test_swiglu_delta_rounds_in_the_render_dtype_and_ignores_masked_rows():
    x = torch.ones(1, 1, dtype=torch.bfloat16)
    source = x * -1
    gate = "mlp.w1"
    pair = {gate: probe._SwiGLU("mlp.w3", "mlp.w2", None)}
    native, fp32 = x / 256, x.float() / 256
    renders = {(gate, W): native, (gate, "EXL3_K2"): fp32}
    def score(grad):
        window = [((name,), x, (matrix,), torch.full((1, 1, 1), grad)) for name, matrix in
                  ((gate, source), ("mlp.w3", x), ("mlp.w2", x))]
        return probe.measure_b2(x, {}, renders, {gate: [W, "EXL3_K2"]}, {}, 1, windows=[window], swiglu=pair,
                                unscored={gate} if not grad else set())
    prices, seen = score(1.)
    # 1 + 1/256 is a BF16 midpoint. The rounded delta takes the gate to zero.
    silu = torch.nn.functional.silu
    base = silu(source.float())
    assert seen == {gate: 1}
    assert prices[gate, W] == float(base.double().square() / 2)
    assert prices[gate, "EXL3_K2"] == float((silu(fp32) - base).double().square() / 2)
    assert score(0.) == (dict.fromkeys(renders, 0.), {gate: 0})


def test_stage1_charges_gate_siblings_cotangents_and_metric():
    from prismaquant.pact_campaign_workspace import stage1_space

    config = SimpleNamespace(num_hidden_layers=1, hidden_size=64, vocab_size=32)
    gate = "mlp.gate_proj"
    dense = {gate: SimpleNamespace(out_features=128)}
    def charge(pairs=None):
        return probe._stage1_layer_bytes(config, 0, 32, 64, dense, [], {}, 3, 0, streams=1, swiglu=pairs)
    single = charge()
    dense.update({"mlp.up_proj": dense[gate], "mlp.down_proj": SimpleNamespace(out_features=64)})
    assert charge() - single == 4 * 32 * 4 * (128 + 64)
    assert charge({gate: probe._SwiGLU("mlp.up_proj", "mlp.down_proj", None)}) - charge() >= 4 * 3 * 32 * 64
    weight = torch.empty((8, 1024), device="meta")
    space = stage1_space({gate: weight}, {}, graph_bytes=single, sigma_bytes=0, cuda=True,
                         entry_bytes={gate: 5 << 20})
    assert space.decode >= 4 * 1024**2 + 4 * weight.numel() and space.host >= 2 * (5 << 20)


def reference(x, g, source, rendered, groups, joint):
    """The original one-sequence reductions for seven outputs, tiled 3 + 3 + 1."""
    rows = x.reshape(-1, 16).float()
    if joint:
        dx = get_format(A).activation_quantize_dequantize(x).reshape_as(rows).float() - rows
    signed = 0
    for i in range(groups):
        weights, acts = [], []
        for start, end in ((0, 3), (3, 6), (6, 7)):
            tile = slice(7 * i + start, 7 * i + end)
            r = rendered[tile].float()
            dw = (r - source[tile].float()).to(source.dtype).float()
            grad = g[:, i::groups, start:end].float()

            def dot(inputs, matrix):
                if len(g) == 1:
                    return ((grad[0].T @ inputs) * matrix).sum()
                return grad.flatten(1) @ (inputs @ matrix.T).flatten()

            weights.append(dot(rows[i::groups], dw))
            if joint:
                acts.append(dot(dx[i::groups], r))
        w = weights[0] + weights[1] + weights[2]
        signed = signed + (w + (acts[0] + acts[1] + acts[2]) if joint else w)
    return (signed.double().square().sum() / (2 * len(g))).item()


@pytest.mark.parametrize("probes", [1, 3])
@pytest.mark.parametrize("groups", [1, 2])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_tile_reuse_and_exact_stop_prefix(monkeypatch, probes, groups, dtype):
    rng = torch.Generator().manual_seed(6412)
    def draw(*shape):
        return torch.randn(*shape, generator=rng).to(dtype)

    fit = torch.zeros(5, 4)
    source = draw(7 * groups, 16)
    renders = {("p", f): draw(16, 7 * groups).T for f in (W, A)}
    module = torch.nn.Linear(16, 7 * groups, device="meta")
    module.n_groups = groups
    profile = SimpleNamespace(probe_grouped_module_class_names=lambda: ("Linear",)) if groups > 1 else None
    windows, expected, prefix = [], {}, {}
    for s in range(len(fit)):
        x = draw(1, 4, groups, 16) if groups > 1 else draw(1, 4, 16)
        g = draw(probes, 4 * groups, 7)
        windows.append([(("p",), x, (source,), g)])
        for key, rendered in renders.items():
            expected[key] = expected.get(key, 0) + reference(x, g, source, rendered, groups, key[1] == A)
        prefix[s + 1] = expected.copy()

    monkeypatch.setattr(probe, "STAGE1_TILE_ELEMENTS", 48)
    sub, sizes, live = torch.sub, [], []
    def subtract(*args, out, **kwargs):
        assert not live or live[-1]() is None
        live.append(ref(out))
        sizes.append(out.numel())
        assert out.dtype == torch.float32
        return sub(*args, out=out, **kwargs)
    monkeypatch.setattr(torch, "sub", subtract)

    def score(batch, bounds=None):
        sizes.clear()
        return probe.measure_b2(fit, {"p": module}, renders, [W, A], {}, probes, profile=profile,
                                windows=windows, batch=batch, early_stop_bounds=bounds)

    assert score(1) == (expected, {"p": 5})
    assert len(sizes) == 5 * groups * 2 * 3
    assert score(2) == (expected, {"p": 5})
    assert len(sizes) == 3 * groups * 2 * 3 and max(sizes) == 48
    assert score(5) == (expected, {"p": 5})
    assert len(sizes) == (3 if probes == 1 else 1) * groups * 2 * 3
    bounds = {("p", A): prefix[2]["p", A], ("p", W): expected["p", W]}
    stopped = dict(status="early_stopped_lower_bound", cost_source="early_stopped_lower_bound",
                   b2_lower_bound=nextafter(prefix[3]["p", A], -inf), completed_windows=3, total_windows=5)
    assert score(5, bounds) == score(1, bounds) == (expected | {("p", A): stopped}, {"p": 5})


@pytest.mark.parametrize("probes", [1, 3])
def test_traced_grouped_sweep_matches_live_splits_without_host_reads(monkeypatch, probes):
    model, fit, _, stacks = boundary_draw()
    fit = fit[:3]
    module, groups = stacks[5]
    # Expert 0 has both slots in the first sequence. Expert 2 misses the second sequence entirely.
    def route(x, *args, **kwargs):
        first = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1] + [0] * 8)[:len(x)]
        ids = torch.stack((first, (first + 1) % 3), 1)
        return torch.tensor([0.75, 0.25]).expand_as(ids), ids
    monkeypatch.setattr(model.model.layers[5].ffn.gate, "forward", route)
    captured = probe.capture_routes(model, {5: module}, {"fit": fit}, batch=2)
    trace = {k: captured["fit.layers.5." + k] for k in ("topk_ids", "topk_weights")}
    stack = module, groups, 5
    absent = probe._trace_unrouted({"stack": stack}, {5: trace})
    assert absent == {"5.3.gate", "5.3.up", "5.3.down"}
    renders = {}
    for parent, experts in groups.items():
        for e, names in experts.items():
            for name, w in zip(names, getattr(module, parent)[e].chunk(len(names)), strict=True):
                if name not in absent:
                    renders.update({(name, f): w * 0.875 for f in (W, A)})
    menus = dict.fromkeys([*(name for name, _ in renders), *absent], [W, A])
    reads = []
    def track(method, caller):
        def checked(t, *args, **kwargs):
            code = sys._getframe(1).f_code
            if code.co_name == caller and code.co_filename in (probe.__file__, sys.modules[LayerMajor.__module__].__file__):
                reads.append(method.__name__)
            return method(t, *args, **kwargs)
        return checked
    monkeypatch.setattr(torch.Tensor, "tolist", track(torch.Tensor.tolist, "forward"))
    monkeypatch.setattr(torch.Tensor, "any", track(torch.Tensor.any, "_split"))

    with LayerMajor(model, fit, 5, probes, 6412, lambda *_: {}, batch=2) as sweep:
        sweep.forward()
        walk = sweep.reverse()
        list(sweep.windows(next(walk), lambda *_: nullcontext(), propagate=True))
        layer = next(walk)
        def fallback(group, observe):
            return probe.projection_taps({}, [(module, groups, partial(probe._stage1_route_at, trace, group))], observe)

        def score(taps, batch):
            windows = list(sweep.windows(layer, taps, propagate=False))
            rows = {(s, names): (x, g) for s, window in enumerate(windows) for names, x, _, g in window}
            return rows, probe.measure_b2(fit, {}, renders, menus, {}, probes, absent, windows=windows, batch=batch)

        rows, expected = score(fallback, 1)
        assert set(reads) == {"any", "tolist"}
        reads.clear()
        taps = probe._stage1_taps({}, [stack], {5: trace}, sweep.groups(layer), fit.device)
        for _ in range(2):
            actual, result = score(taps, 2)
            assert not reads and result == expected
            assert rows.keys() == actual.keys()
            for key, pair in rows.items():
                assert all(torch.equal(a, b) for a, b in zip(pair, actual[key], strict=True))
        assert all(result[1][n] == 0 and result[0][n, A] == result[0][n, W] == 0.0 for n in absent)
        assert result[1]["5.2.gate"] == 2 and result[0]["5.0.down", A] > 0


def test_route_plan_refuses_sentinels_and_live_mismatch():
    ids = torch.tensor([[[0, 1], [1, 0]]])
    weights = torch.tensor([[[0.25, 0.75], [0.5, 0.5]]])
    trace = dict(topk_ids=ids, topk_weights=weights)
    plan = probe._GroupRoutes(trace, range(1), 2, "cpu")
    for bad in (-1, 2):
        with pytest.raises(ValueError, match="a tapped stack received sentinel expert ids"):
            probe._GroupRoutes(dict(trace, topk_ids=ids.masked_fill(ids == 0, bad)), range(1), 2, "cpu")
    with pytest.raises(ValueError, match="routes differ"):
        probe.require_fit_routes(ids.view(-1, 2).flip(1), weights.view(-1, 2), plan)
    with pytest.raises(ValueError, match="weights differ"):
        probe.require_fit_routes(ids.view(-1, 2), weights.view(-1, 2).flip(1), plan)


def test_unrouted_owner_needs_no_contract_or_render():
    fit, x = torch.ones(2, 1), torch.ones(1, 1)
    def measure(dense, window):
        return probe.measure_b2(fit, dense, {}, {"idle": ["no-contract"]}, {}, 1, {"idle"},
                                windows=[window, []], early_stop_bounds={("idle", "no-contract"): 0.})
    assert measure({}, []) == ({("idle", "no-contract"): 0.}, {"idle": 0})
    with pytest.raises(ValueError, match="dense owner marked unrouted"):
        measure({"idle": None}, [])
    with pytest.raises(ValueError, match="trace-unrouted owner received a gradient"):
        measure({}, [(("idle",), x, (x,), x[None])])


@pytest.mark.parametrize(("idle_limit", "wave_count"), [(19, 2), (18, 3)])
def test_unrouted_groups_in_exact_wave_search(idle_limit, wave_count):
    budget = 21
    def fits(label, *, reserve_bytes):
        return reserve_bytes <= budget

    # First fit leaves 18, 18 and 3 bytes. Two waves need loads of 20 and 19.
    spaces = dict(enumerate(Stage1Space(size, score=1) for size in (12, 10, 6, 4, 4, 3)))
    spaces.update(dict.fromkeys((6, 7), Stage1Space(decode=1, score=budget - idle_limit)))
    guard = SimpleNamespace(reservation_probe=lambda: fits, check=fits)
    waves = stage1_waves(spaces, guard)
    assert len(waves) == wave_count
    assert sorted(key for wave in waves for key in wave) == list(spaces)
    for wave in waves:
        resident = 0
        for key in wave:
            space = spaces[key]
            resident += space.renders
            assert resident + space.decode <= budget
        assert resident + max(spaces[key].score for key in wave) <= budget


@pytest.mark.parametrize("score", [0, 1])
def test_wave_with_only_unrouted_groups(score):
    def fits(label, *, reserve_bytes):
        return reserve_bytes <= 1

    guard = SimpleNamespace(reservation_probe=lambda: fits, check=fits)
    spaces = dict.fromkeys(("up", "down"), Stage1Space(decode=1, score=score))
    assert stage1_waves(spaces, guard) == [["up", "down"]]


def test_streamed_gate_integer_ids_and_cast_lifetime(monkeypatch):
    model, fit, _, _ = boundary_draw(torch.bfloat16, grouped=False)
    profile = SimpleNamespace(live_to_recipe_name=str, live_output_head_name=lambda: "lm_head")
    monkeypatch.setattr(probe, "capture_teacher", lambda *_a, **_k: nullcontext((model, profile, lambda *_: nullcontext())))
    charges = []
    def reserve(label, *, reserve_bytes):
        charges.append(reserve_bytes)
        return True
    monkeypatch.setattr(probe, "campaign_capture_guard", lambda _: SimpleNamespace(reservation_probe=lambda: reserve))
    head = model.lm_head
    def run(ids, limit=3):
        values = []
        with closing(probe.streamed_gate({}, {}, None, None, ids, device="cpu")) as stream:
            for x, project, last in stream:
                assert head._cached_fp32_weight is not None
                values.append(torch.cat([project(z) for z in x.split(2)] + [last[None]]))
                if len(values) == limit:
                    break
        assert head._cached_fp32_weight is None
        return torch.stack(values)
    def check_ids(module, args, kwargs):
        assert kwargs["input_ids"].dtype == torch.long
    with model.register_forward_pre_hook(check_ids, with_kwargs=True):
        expected = run(fit[:2])
        assert torch.equal(run(fit[:2].int()), expected)
        assert torch.equal(run(fit[:2].int(), 1), expected[:1])
    assert charges == [4 * head.weight.numel()] * 3


def test_zero_visit_shard_preserves_pins_without_rendering(tmp_path, monkeypatch, put):
    from copy import deepcopy
    from safetensors.torch import save
    from tessera.export import encode_linear_planes, served_recipe
    from tessera.fixture_build import fixture_build
    from tessera.tensor_digest import tensor_identity
    from prismaquant import pact_campaign_wire as wire
    from prismaquant.pact_campaign_io import campaign_json, read_pin, write
    from prismaquant.tensor_digests import token_ids_int32_sha256
    from prismaquant.tessera_formats import get_tessera_family
    from tests.native_source_contract_fixtures import producer_cpu_guard

    model, fit, _, stacks = boundary_draw(torch.bfloat16)
    module = stacks[5][0]
    model.model.layers[5].ffn.gate.bias[3] = -1000
    fit = fit[:3]
    routes = probe.capture_routes(model, {5: module}, {"fit": fit}, batch=2)
    assert not (routes["fit.layers.5.topk_ids"] == 3).any()
    block = "model.layers.5.ffn.experts"
    owner = block + ".3.down"
    topo = put("topology", dict(blocks=[dict(module=block, members=[owner], candidate_formats=[[W, W]])]))
    plan = dict(topology_sha256=topo["sha256"], fixed_members={}, stacks={block: {}}, source_keys={},
                experts=dict(implementation="prismaquant_grouped", sequence_batch=2), expert_units={owner: dict(expert=3)})
    files = {"teacher": "a" * 64}
    image = "capture@sha256:" + "a" * 64
    ids = write(tmp_path, "ids", save(dict(input_ids=fit)))
    spec = dict(plan_inputs=put("plan", plan), topology=topo, fit_ids=ids, gate_ids=ids, source_files=put("files", files),
                block=block, start=0, end=1, k_probes=1, seed_base=6412, image=image, capture_image=image,
                routing_traces=write(tmp_path, "routes", save(routes)), hessian_reference=put("hessian", {}),
                calibration=put("cal", dict(fit_ids_sha256=token_ids_int32_sha256(fit), fit_tokens=fit.numel())))
    spec["route_capture"] = put("capture", dict(inputs=spec, routing_traces=spec["routing_traces"]))
    weight = module.down_proj[3]
    with fixture_build():
        grid = get_tessera_family(W.split("_R")[0]).payload_grid()
        recipe = served_recipe(grid, 1024, "routed_moe")
        blob = encode_linear_planes(weight.float(), name=owner, grid=grid, q256=1024, **vars(recipe))[0].blob
    pin = write(tmp_path, "wire", blob)
    role = dict(file="wire", blob_bytes=len(blob), blob_sha256=pin["sha256"], source_wire_sha256=pin["sha256"],
                identity=dict(source=tensor_identity(weight), recipe=dict(q256=1024, **recipe.to_config())))
    catalog = {W: {owner: role}}
    spec["wire_shard"] = put("shard", dict(inputs=spec, catalog=catalog))
    reference = deepcopy(catalog)
    _, cells = wire.scored_wires({owner: weight}, [W], tmp_path, reference, {}, {})
    guard = producer_cpu_guard(tmp_path, monkeypatch)
    profile = SimpleNamespace(live_to_recipe_name=str, hidden_streams=lambda c: c.hc_mult,
                              packed_expert_parent_for_projection=lambda _: "down_proj",
                              packed_expert_projection_names=lambda _: ("down",))
    monkeypatch.setattr(probe, "campaign_capture_guard", lambda _: guard)
    monkeypatch.setattr(probe, "streamed_teacher", lambda *a, **kw: (model, profile, files, lambda *_: None,
                        lambda _: None, lambda: dict(status="completed"), (0, 0), lambda: (0, 0)))
    monkeypatch.setattr(wire, "scored_wires", lambda *_: pytest.fail("rendered an absent expert"))
    out = tmp_path / "out"
    out.mkdir()
    probe.stage1(spec, tmp_path, out, device="cpu")
    manifest = read_pin(out, campaign_json((out / "shard.pin.json").read_bytes()))
    shard = read_pin(out, manifest["sensitivity"])
    assert shard["per_unit"] == {owner: {W: cells[owner][W] | dict(b2=0.)}}
    assert shard["sequences_with_gradient"] == {owner: 0}
    assert (out / "cache.json").read_bytes() == probe.codec.encoded(dict(catalog=reference))
    (tmp_path / "wire").write_bytes(bytes(len(blob)))
    with pytest.raises(ValueError, match="wire differs from native source"):
        probe.stage1(spec, tmp_path, out, device="cpu")
