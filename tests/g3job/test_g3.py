"""Check G3 substitution, activation arithmetic, EXL3 integrity and read scheduling on CPU."""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import pytest
import torch


HERE = Path(__file__).resolve().parents[2] / "tools" / "g3job"
sys.path.insert(0, str(HERE))
PQ = HERE.parents[1]

import g3_lib as L  # noqa: E402

torch.set_num_threads(int(os.environ.get("NTHREADS", os.environ.get("OMP_NUM_THREADS", "1"))))


def _reference_fp8(x):
    scale = (x.float().abs().amax(dim=1, keepdim=True) / 448).clamp_min(1 / (448 * 512))
    return (x.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn), scale


def test_qdq_preserves_codes_scales_and_bf16_values():
    assert L.FP8_MAX == 448 and L.MIN_SCALE == torch.tensor(1 / (448 * 512)).item()
    x = torch.randn((8, 256), generator=torch.Generator().manual_seed(73)).bfloat16()
    x[0].zero_()
    x[1] *= 1e-6
    x[2, 0] = 65536
    x[3, :5] = torch.tensor([448, 1.0625, -1.1875, 0, 2])
    codes, scale = _reference_fp8(x)
    q, s = L.fp8_per_token_dynamic(x)
    assert torch.equal(q.view(torch.uint8), codes.view(torch.uint8))
    assert torch.equal(s, scale)
    assert torch.equal(L.qdq_rows(x), (codes.float() * scale).bfloat16())


def _deq_kernel(x2d):
    q, s = _reference_fp8(x2d)
    return (q.float() * s).to(x2d.dtype)


def test_tp_slices_quantize_each_contiguous_half_with_its_own_scale():
    g = torch.Generator().manual_seed(5)
    x = torch.randn(9, 4096, generator=g).to(torch.bfloat16)
    x[:, :2048] *= 1000.0       # halves of very different magnitude: one scale would crush the small half
    ref = torch.cat([_deq_kernel(x[:, :2048]), _deq_kernel(x[:, 2048:])], dim=1)
    got = L.qdq_rows(x, 2)
    assert torch.equal(got.view(torch.int16), ref.view(torch.int16))
    assert not torch.equal(L.qdq_rows(x, 1), got)
    x3 = x.reshape(3, 3, 4096)
    assert torch.equal(L.qdq_rows(x3, 2).reshape(9, 4096).view(torch.int16), ref.view(torch.int16))
    with pytest.raises(ValueError):
        L.qdq_rows(torch.zeros(2, 7, dtype=torch.bfloat16), 2)


# ============================================================== tiny GLM-5.3 MLP modules
def _cfg():
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig
    cfg = Glm5NextTextConfig(hidden_size=64, moe_intermediate_size=32, intermediate_size=96,
                             n_routed_experts=4, num_experts_per_tok=2, n_shared_experts=1,
                             n_group=1, topk_group=1)
    cfg._experts_implementation = "eager"
    return cfg


class _Layer(torch.nn.Module):
    def __init__(self, mlp):
        super().__init__()
        self.mlp = mlp


def _randomize(module, seed):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _n, p in [*module.named_parameters(), *module.named_buffers()]:
            p.copy_((torch.randn(p.shape, generator=g) * 0.05).to(p.dtype))
    return module


def _moe_layer(seed=1):
    from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextMoE
    return _Layer(_randomize(Glm5NextTextMoE(_cfg()).to(torch.bfloat16), seed)).eval()


def _dense_layer(seed=2):
    from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextMLP
    return _Layer(_randomize(Glm5NextTextMLP(_cfg()).to(torch.bfloat16), seed)).eval()


def _spec_order():
    spec = json.loads((PQ / "prismaquant" / "model_profiles" / "specs" / "glm5_next.json").read_text())
    return tuple(spec["packed_experts"]["projection_splits"]["gate_up_proj"])


def _per_expert_source(layer, L_idx, seed=3):
    """Checkpoint-style per-expert tensors, packed into the live layer by the streamed loader's
    own bridge (prismaquant.layer_streaming._pack_per_expert_into_packed, PQ 7882eda3), with
    the projection order the GLM spec declares."""
    sys.path.insert(0, str(PQ))
    from prismaquant.layer_streaming import _pack_per_expert_into_packed
    ex = layer.mlp.experts
    E, twoI, H = ex.gate_up_proj.shape
    I = twoI // 2
    g = torch.Generator().manual_seed(seed)
    prefix = f"model.language_model.layers.{L_idx}.mlp.experts"
    src = {}
    for e in range(E):
        for role, shape in (("gate_proj", (I, H)), ("up_proj", (I, H)), ("down_proj", (H, I))):
            src[f"{prefix}.{e}.{role}.weight"] = torch.randn(shape, generator=g).to(torch.bfloat16)
    out = dict(src)
    order = _spec_order()
    pat = re.compile(r"^model\.language_model\.layers\.\d+\.mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)$")
    n = _pack_per_expert_into_packed(
        out, is_per_expert=lambda name: bool(pat.match(name)),
        parent_for_projection=lambda p: "gate_up_proj" if p in order else ("down_proj" if p == "down_proj" else None),
        projection_names_for=lambda param: order if param == "gate_up_proj" else (param,),
        live_param_shape={f"{prefix}.gate_up_proj": (E, twoI, H), f"{prefix}.down_proj": (E, H, I)}.get)
    assert n == 2 and set(out) == {f"{prefix}.gate_up_proj", f"{prefix}.down_proj"}
    with torch.no_grad():
        ex.gate_up_proj.copy_(out[f"{prefix}.gate_up_proj"])
        ex.down_proj.copy_(out[f"{prefix}.down_proj"])
    return src


def _rows(layer, L_idx, src=None):
    """Manifest-shaped rows for every EXL3 unit of one layer, with source identities taken
    from the checkpoint-style tensors (routed) or the live Linear (shared/dense)."""
    rows = []
    mlp = layer.mlp
    base = f"model.language_model.layers.{L_idx}.mlp"
    if hasattr(mlp, "experts"):
        E = mlp.experts.gate_up_proj.shape[0]
        for e in range(E):
            for role in ("gate_proj", "up_proj", "down_proj"):
                q = f"{base}.experts.{e}.{role}"
                rows.append({"qname": q, "kind": "routed", "role": role, "expert": e,
                             "source_sha256": L.tensor_sha256(src[q + ".weight"])})
        for role in ("gate_proj", "up_proj", "down_proj"):
            rows.append({"qname": f"{base}.shared_experts.{role}", "kind": "shared", "role": role, "expert": None,
                         "source_sha256": L.tensor_sha256(getattr(mlp.shared_experts, role).weight)})
    else:
        for role in ("gate_proj", "up_proj", "down_proj"):
            rows.append({"qname": f"{base}.{role}", "kind": "dense", "role": role, "expert": None,
                         "source_sha256": L.tensor_sha256(getattr(mlp, role).weight)})
    return rows


def _snapshot(layer):
    return {n: t.detach().clone() for n, t in [*layer.named_parameters(), *layer.named_buffers()]}


def _replacements(layer, rows, seed):
    g = torch.Generator().manual_seed(seed)
    reps = {}
    for r in rows:
        v = L.unit_view(layer, r)
        reps[r["qname"]] = (torch.randn(v.shape, generator=g) * 0.01).to(v.dtype)
        r["rendered_sha256"] = L.tensor_sha256(reps[r["qname"]])
    return reps


MLP_PARAMS = {"mlp.experts.gate_up_proj", "mlp.experts.down_proj",
                  "mlp.shared_experts.gate_proj.weight", "mlp.shared_experts.up_proj.weight",
                  "mlp.shared_experts.down_proj.weight",
                  "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"}


def test_unit_view_is_the_streamed_loaders_packing():
    layer = _moe_layer()
    src = _per_expert_source(layer, 5)
    assert _spec_order() == ("gate_proj", "up_proj")
    for r in _rows(layer, 5, src):
        if r["kind"] == "routed":
            assert torch.equal(L.unit_view(layer, r), src[r["qname"] + ".weight"]), r["qname"]
            assert L.tensor_sha256(L.unit_view(layer, r)) == r["source_sha256"]


@pytest.mark.parametrize("kind", ["moe", "dense"])
@pytest.mark.parametrize("subset", ["all", "every_third"])
def test_substitution_swaps_exactly_the_rows(kind, subset):
    layer = _moe_layer() if kind == "moe" else _dense_layer()
    src = _per_expert_source(layer, 7) if kind == "moe" else None
    rows = _rows(layer, 7, src)
    before = _snapshot(layer)
    reps = _replacements(layer, rows, seed=11)
    chosen = rows if subset == "all" else rows[::3]
    tensors = {r["qname"]: reps[r["qname"]] for r in chosen}
    # coverage: every element of every EXL3 tensor belongs to exactly one row
    params = dict(layer.named_parameters())
    marks = {n: torch.zeros(p.shape, dtype=torch.int32) for n, p in params.items() if n in MLP_PARAMS}
    for r in rows:
        v = L.unit_view(layer, r)
        for n, p in params.items():
            if n in marks and v.untyped_storage().data_ptr() == p.untyped_storage().data_ptr():
                off = v.storage_offset() - p.storage_offset()
                flat = marks[n].view(-1)
                idx = torch.arange(v.numel()).reshape(v.shape)
                # strided view -> flat indices inside the parameter
                strides = torch.tensor(v.stride())
                coords = torch.stack(torch.unravel_index(idx.reshape(-1), v.shape), dim=1)
                flat.index_add_(0, off + (coords * strides).sum(dim=1), torch.ones(v.numel(), dtype=torch.int32))
    for n, m in marks.items():
        assert int(m.min()) == 1 and int(m.max()) == 1, f"{n}: rows do not partition the tensor"
    assert set(marks) == (MLP_PARAMS & set(params))
    res = L.substitute(layer, rows, tensors)
    assert res["copied"] == len(chosen)
    after = _snapshot(layer)
    changed = {n for n in before if not torch.equal(before[n], after[n])}
    assert changed <= MLP_PARAMS
    for r in rows:
        v = L.unit_view(layer, r)
        if r["qname"] in tensors:
            assert torch.equal(v, tensors[r["qname"]])
        else:
            want = src[r["qname"] + ".weight"] if r["kind"] == "routed" else None
            if want is not None:
                assert torch.equal(v, want)
    for n in before:
        if n not in MLP_PARAMS:
            assert torch.equal(before[n], after[n]), n
    print(f"SUBSTITUTE {kind}/{subset}: rows={len(rows)} copied={res['copied']} checked={res['checked']} "
          f"changed_params={sorted(changed)}")


def test_source_gate_refuses_a_wrong_map_and_copies_nothing():
    layer = _moe_layer()
    src = _per_expert_source(layer, 9)
    rows = _rows(layer, 9, src)
    reps = _replacements(layer, rows, seed=12)
    swapped = []
    for r in rows:
        r2 = dict(r)
        if r["kind"] == "routed" and r["role"] in ("gate_proj", "up_proj"):
            r2["role"] = "up_proj" if r["role"] == "gate_proj" else "gate_proj"
        swapped.append(r2)
    before = _snapshot(layer)
    with pytest.raises(L.HashGateError):
        L.substitute(layer, swapped, reps)
    after = _snapshot(layer)
    assert all(torch.equal(before[n], after[n]) for n in before)


# ============================================================== the W+A hooks
def test_wa_hooks_quantize_exactly_the_mlp_gemm_inputs_and_remove_cleanly():
    layer = _moe_layer(seed=21)
    _per_expert_source(layer, 4, seed=22)
    mlp = layer.mlp
    x = (torch.randn(1, 6, 64, generator=torch.Generator().manual_seed(23))).to(torch.bfloat16)
    with torch.no_grad():
        plain = mlp(x)
    seen = {}

    def rec_pre(name):
        def f(_m, args):
            seen.setdefault(name + ":in", []).append(args[0].detach().clone())
        return f

    def rec_post(name):
        def f(_m, args, _out):
            seen.setdefault(name + ":executed", []).append(args[0].detach().clone())
        return f

    remove = L.install_wa_hooks(layer, tp=2)
    handles = []
    for name, mod in (("experts", mlp.experts), ("shared.gate", mlp.shared_experts.gate_proj),
                      ("shared.up", mlp.shared_experts.up_proj), ("shared.down", mlp.shared_experts.down_proj)):
        handles.append(mod.register_forward_pre_hook(rec_pre(name), prepend=True))
        handles.append(mod.register_forward_hook(rec_post(name)))
    gate_calls = []
    wrapped = mlp.experts._apply_gate

    def spy(gate_up):
        out = wrapped(gate_up)
        gate_calls.append((gate_up.detach().clone(), out.detach().clone()))
        return out

    mlp.experts._apply_gate = spy
    with torch.no_grad():
        hooked = mlp(x)
    mlp.experts._apply_gate = wrapped
    for h in handles:
        h.remove()
    # column-parallel inputs: whole-row per-token QDQ
    for name in ("experts", "shared.gate", "shared.up"):
        for raw, ex in zip(seen[name + ":in"], seen[name + ":executed"]):
            assert torch.equal(ex, L.qdq_rows(raw, 1)), name
            assert not torch.equal(ex, raw)
    # row-parallel inputs: per contiguous half
    for raw, ex in zip(seen["shared.down:in"], seen["shared.down:executed"]):
        assert torch.equal(ex, L.qdq_rows(raw, 2))
    # routed down input: the gate output, QDQ per half, against the class's own _apply_gate
    assert gate_calls
    cls_gate = type(mlp.experts)._apply_gate
    for gu, out in gate_calls:
        assert torch.equal(out, L.qdq_rows(cls_gate(mlp.experts, gu), 2))
    # only EXL3 GEMMs carry hooks: router and everything else untouched
    hooked_mods = {n for n, m in layer.named_modules() if m._forward_pre_hooks}
    assert hooked_mods == {"mlp.experts", "mlp.shared_experts.gate_proj", "mlp.shared_experts.up_proj",
                           "mlp.shared_experts.down_proj"}, hooked_mods
    assert "_apply_gate" in vars(mlp.experts)
    remove()
    assert not any(m._forward_pre_hooks for m in layer.modules())
    assert "_apply_gate" not in vars(mlp.experts)
    with torch.no_grad():
        again = mlp(x)
    assert torch.equal(again, plain)
    assert not torch.equal(hooked, plain)


def test_wa_hooks_on_a_dense_layer():
    layer = _dense_layer(seed=31)
    mlp = layer.mlp
    x = torch.randn(1, 5, 64, generator=torch.Generator().manual_seed(32)).to(torch.bfloat16)
    with torch.no_grad():
        plain = mlp(x)
    seen = {}
    remove = L.install_wa_hooks(layer, tp=2)
    hs = []
    for name in ("gate_proj", "up_proj", "down_proj"):
        mod = getattr(mlp, name)
        hs.append(mod.register_forward_pre_hook(lambda _m, a, n=name: seen.__setitem__(n + ":in", a[0].clone()),
                                                prepend=True))
        hs.append(mod.register_forward_hook(lambda _m, a, _o, n=name: seen.__setitem__(n + ":ex", a[0].clone())))
    with torch.no_grad():
        mlp(x)
    for h in hs:
        h.remove()
    assert torch.equal(seen["gate_proj:ex"], L.qdq_rows(seen["gate_proj:in"], 1))
    assert torch.equal(seen["up_proj:ex"], L.qdq_rows(seen["up_proj:in"], 1))
    assert torch.equal(seen["down_proj:ex"], L.qdq_rows(seen["down_proj:in"], 2))
    remove()
    with torch.no_grad():
        assert torch.equal(mlp(x), plain)


# ============================================================== (e) the multi-arm single pass
PASS_ARMS = ["null", "a8_w", "a8_wa", "lawfit_w", "lawfit_wa", "t8r_w", "t8r_wa"]


def test_multi_installer_puts_each_arms_weights_on_every_row_and_gates_every_decode(monkeypatch):
    import g3_offline_decoded_kl as R
    layer = _moe_layer()
    src = _per_expert_source(layer, 4)
    rows = _rows(layer, 4, src)
    g = torch.Generator().manual_seed(21)
    table = {}
    for i, r in enumerate(rows):
        v = L.unit_view(layer, r)
        a8 = (torch.randn(v.shape, generator=g) * 0.01).to(v.dtype)
        t8 = (torch.randn(v.shape, generator=g) * 0.01).to(v.dtype)
        own = (torch.randn(v.shape, generator=g) * 0.01).to(v.dtype)
        lf = (a8, t8, own)[i % 3]            # law-fit shares with A8, with T8R, or is its own
        for key, t in (("a8", a8), ("t8r", t8), ("lawfit", lf)):
            blob = f"{key}|{r['qname']}".encode()
            table[blob] = t
            r[key + "_rendered_sha256"] = L.tensor_sha256(t)
            r[key + "_format"] = "EXL3"
            r[key + "_rendered_shape"] = list(t.shape)
    monkeypatch.setattr(R.WireReader, "_read", lambda self, row: f"{self.arm}|{row['qname']}".encode())
    monkeypatch.setattr(R.g3_exl3, "decode_wire", lambda blob, cols, rows, device: table[blob].clone())
    by_layer = {4: rows}
    plan, totals = R.plan_arms(PASS_ARMS, by_layer)
    inst = R.MultiInstaller(None, PASS_ARMS, by_layer, plan, {"exl3": "/"}, 2)
    views = [L.unit_view(layer, r) for r in rows]
    inst.source_gate(4, views)
    for k, arm in enumerate(PASS_ARMS):
        rec = inst.install(4, k, views)
        key = R.ARMS[arm][0]
        for r, v in zip(rows, views):
            want = src[r["qname"] + ".weight"] if key is None and r["kind"] == "routed" else (
                None if key is None else table[f"{key}|{r['qname']}".encode()])
            if want is not None:
                assert torch.equal(v, want), (arm, r["qname"])
            if key is not None:
                assert L.tensor_sha256(v) == r[key + "_rendered_sha256"], (arm, r["qname"])
        assert rec["decoded"] == len(plan[4][k]["decode"])
    c = inst.counts
    assert c["a8_w"]["rendered_verified"] == len(rows) and c["a8_wa"]["rendered_carried"] == len(rows)
    assert c["lawfit_w"]["rendered_verified"] == sum(1 for i in range(len(rows)) if i % 3 != 0)
    # after the law-fit arm, T8R re-decodes the rows where the law-fit pick is not T8R's (A8's or its own)
    assert c["t8r_w"]["rendered_verified"] == sum(1 for i in range(len(rows)) if i % 3 != 1)
    assert all(c[a]["source_verified"] == len(rows) for a in PASS_ARMS)
    print("MULTI-INSTALL", json.dumps(c))
    # a decode that does not hash to its arm's rendered identity aborts the install
    table[f"a8|{rows[5]['qname']}".encode()] = table[f"t8r|{rows[5]['qname']}".encode()]
    inst2 = R.MultiInstaller(None, PASS_ARMS, by_layer, plan, {"exl3": "/"}, 2)
    layer2 = _moe_layer()
    _per_expert_source(layer2, 4)
    views2 = [L.unit_view(layer2, r) for r in rows]
    inst2.source_gate(4, views2)
    inst2.install(4, 0, views2)
    with pytest.raises(L.HashGateError):
        inst2.install(4, 1, views2)


@pytest.mark.parametrize("layer", [5, 6])
def test_multi_layer_visit_runs_every_arm_once_profiles_only_the_first_quantized_install(tmp_path, layer):
    """The per-layer body of the multi-arm pass (visit_layer_arms), on CPU, with the run's seven arms.

    Regression: on the profile layer the first quantized arm's install is profiled and the arms after
    it must still install, forward and unhook (mp1 150a7959 crashed there with
    AttributeError("'bool' object has no attribute '__exit__'")).
    """
    import g3_offline_decoded_kl as R
    arms = ["null", "a8_w", "a8_wa", "lawfit_w", "lawfit_wa", "t8r_w", "t8r_wa"]
    events = []

    class Inst:
        def install(self, layer_, k, views):
            events.append(("install", arms[k]))
            torch.ones(64, 64) @ torch.ones(64, 64)      # some CPU work inside the profiled region
            return {"arm": arms[k], "decoded": 0, "install_s": 0.0}

    hooked = []

    def wa_hooks(mod):
        hooked.append(True)
        events.append(("hook", len(hooked)))

        def remove():
            hooked.pop()
            events.append(("unhook", len(hooked)))
        return remove

    inputs = [torch.zeros(3), torch.zeros(3)]

    def forward_batch(tokens):
        events.append(("fwd", len(hooked)))

    done = []
    recs = R.visit_layer_arms(layer, torch.nn.Linear(2, 2), arms, Inst(), [], inputs, forward_batch,
                              profile_layer=5, out=tmp_path, wa_hooks=wa_hooks, sync=lambda: events.append(("sync",)),
                              after_arm=done.append)
    assert [r["arm"] for r in recs] == arms and done == list(range(len(arms)))
    assert [e[1] for e in events if e[0] == "install"] == arms
    assert all(isinstance(r["forward_s"], float) for r in recs)
    # each arm: install, [hook], fwd x len(inputs), sync, [unhook]; hooks exactly on the W+A arms
    per_arm, cur = [], None
    for e in events:
        if e[0] == "install":
            cur = [e]
            per_arm.append(cur)
        else:
            cur.append(e)
    for arm, seq in zip(arms, per_arm):
        wa = R.ARMS[arm][1]
        want = ([("install", arm)] + ([("hook", 1)] if wa else []) + [("fwd", 1 if wa else 0)] * len(inputs)
                + [("sync",)] + ([("unhook", 0)] if wa else []))
        assert seq == want, (arm, seq)
    assert not hooked
    traces = sorted(p.name for p in tmp_path.iterdir())
    profiled = [r["arm"] for r in recs if "profile_trace" in r]
    if layer == 5:
        assert profiled == ["a8_w"] and traces == ["install-L5-a8_w.trace.json"]
        assert "profile_top" in recs[1] and all("profile_top" not in r for r in recs[2:])
    else:
        assert profiled == [] and traces == []


class _FakeCtx:
    """The runner-context surface SourcePrefetchKeeper touches, with a scripted memory-refusal count."""

    def __init__(self, refuse=0, decline=0):
        import threading
        self._inflight, self._inflight_lock = {}, threading.Lock()
        self.cached = set()
        self.layer_cache = type("C", (), {"peek": lambda _s, L: L in self.cached})()
        self.prefetch_memory_skips = 0
        self.refuse, self.decline = refuse, decline      # scheduler refusals; worker declines after submit
        self.scheduled, self.released = [], []

    def schedule_prefetch(self, L):
        if self.refuse > 0:
            self.refuse -= 1
            self.prefetch_memory_skips += 1
            return None
        from concurrent.futures import Future
        f = Future()
        self._inflight[L] = f
        self.scheduled.append(L)
        return f

    def settle(self):
        """What the runner's worker does at its start: decline (drop its own in-flight entry) or read."""
        if self.decline > 0 and self._inflight:
            self.decline -= 1
            self.prefetch_memory_skips += 1
            self._inflight.clear()

    def release_completed_layer(self, L):
        self.released.append(L)


def _keeper(ctx, **kw):
    import g3_offline_decoded_kl as R
    calls = {"empty": 0, "sleep": 0}

    def empty():
        calls["empty"] += 1

    def sleep(s):
        calls["sleep"] += 1
        ctx.settle()
    return R.SourcePrefetchKeeper(ctx, 45, empty_cache=empty, mem_available=lambda: 12.5, sleep=sleep, **kw), calls


def test_source_keeper_records_the_runners_schedule_and_does_nothing_else():
    ctx = _FakeCtx()
    ctx.schedule_prefetch(8)                     # the runner scheduled 8 when it installed 7
    k, calls = _keeper(ctx)
    rec = {}
    assert k.ensure(7, "runner", rec, schedule=False)
    for where in ("visit_start", "after_null", "visit_end"):
        assert k.ensure(7, where, rec, wait=(where == "visit_end"))
    sp = rec["src_prefetch"]
    assert sp["by"] == "runner" and sp["attempts"] == 0 and calls == {"empty": 0, "sleep": 0}
    assert ctx.scheduled == [8]


def test_source_keeper_retries_a_refused_schedule_at_each_arm_boundary():
    ctx = _FakeCtx(refuse=3)                     # the runner's own attempt and the next two are refused
    ctx.refuse -= 1                               # (the runner's attempt at install consumed one)
    k, calls = _keeper(ctx)
    rec = {}
    assert not k.ensure(20, "runner", rec, schedule=False)
    assert not k.ensure(20, "visit_start", rec)
    assert not k.ensure(20, "after_null", rec)
    assert k.ensure(20, "after_a8_w", rec)
    sp = rec["src_prefetch"]
    assert sp["by"] == "after_a8_w" and sp["attempts"] == 3 and ctx.scheduled == [21]
    assert calls["empty"] == 3 and set(sp["mem_available_at"]) == {"visit_start", "after_null", "after_a8_w"}
    assert sp["skips_after"] - sp["skips_before"] == 2
    assert k.ensure(20, "visit_end", rec, wait=True) and sp["by"] == "after_a8_w"


def test_source_keeper_reschedules_after_the_worker_declines():
    ctx = _FakeCtx(decline=1)                    # scheduled, then the worker's own memory check declines
    k, _calls = _keeper(ctx)
    rec = {}
    assert not k.ensure(3, "visit_start", rec)
    assert rec["src_prefetch"]["by"] is None and ctx.scheduled == [4]
    assert k.ensure(3, "after_null", rec)
    assert rec["src_prefetch"]["by"] == "after_null" and ctx.scheduled == [4, 4]


def test_source_keeper_waits_then_fails_closed_and_needs_nothing_after_the_last_layer():
    ctx = _FakeCtx(refuse=10 ** 6)
    k, calls = _keeper(ctx, wait_s=0.05, poll_s=0.0)
    rec = {}
    assert not k.ensure(30, "visit_end", rec, wait=True)
    assert rec["src_prefetch"]["by"] is None and rec["src_prefetch"]["attempts"] >= 1 and not ctx.scheduled
    rec = {}
    assert k.ensure(44, "visit_start", rec) and rec["src_prefetch"]["by"] == "none-needed"
    assert k.release(-1) is None
    ctx.cached.add(3)
    assert k.release(3) is True and k.release(4) is False
    assert ctx.released == [3, 4]


def test_multi_installer_holds_at_most_one_layer_of_wires_per_arm(monkeypatch):
    import g3_offline_decoded_kl as R
    layers = {3: _moe_layer(seed=1), 4: _moe_layer(seed=2), 6: _moe_layer(seed=3)}
    by_layer, table = {}, {}
    g = torch.Generator().manual_seed(5)
    for Li, layer in layers.items():
        src = _per_expert_source(layer, Li)
        rows = _rows(layer, Li, src)
        for i, r in enumerate(rows):
            v = L.unit_view(layer, r)
            a8 = (torch.randn(v.shape, generator=g) * 0.01).to(v.dtype)
            t8 = (torch.randn(v.shape, generator=g) * 0.01).to(v.dtype)
            lf = t8 if (Li == 4 or i % 2) else a8       # layer 4: law-fit = T8R everywhere, so T8R decodes nothing there
            for key, t in (("a8", a8), ("t8r", t8), ("lawfit", lf)):
                blob = f"{key}|{r['qname']}".encode()
                table[blob] = t
                r[key + "_rendered_sha256"] = L.tensor_sha256(t)
                r[key + "_format"] = "EXL3"
                r[key + "_rendered_shape"] = list(t.shape)
        by_layer[Li] = rows
    reads = []

    def _read(self, row):
        reads.append((self.arm, row["qname"].split(".layers.")[1].split(".")[0]))
        return f"{self.arm}|{row['qname']}".encode()
    monkeypatch.setattr(R.WireReader, "_read", _read)
    monkeypatch.setattr(R.g3_exl3, "decode_wire", lambda blob, cols, rows, device: table[blob].clone())
    plan, _totals = R.plan_arms(PASS_ARMS, by_layer)
    inst = R.MultiInstaller(None, PASS_ARMS, by_layer, plan, {"exl3": "/"}, 2)
    assert not any(inst.pending_layers().values())
    inst.prefetch_first()
    first = inst.pending_layers()
    assert first["a8_w"] == [3] and first["lawfit_w"] == [3] and first["t8r_w"] == [3]
    for Li in (3, 4, 6):
        views = [L.unit_view(layers[Li], r) for r in by_layer[Li]]
        inst.source_gate(Li, views)
        for k, arm in enumerate(PASS_ARMS):
            inst.install(Li, k, views)
            pend = inst.pending_layers()
            for a, ls in pend.items():
                assert len(ls) <= 1, (Li, arm, pend)          # one layer of wire bytes per arm, at most
                if ls:
                    assert ls[0] >= Li, (Li, arm, pend)
            if R.ARMS[arm][0] is not None and arm in inst.readers:
                r = inst.readers[arm]
                nxt = r.next_layer(Li)
                assert pend[arm] == ([nxt] if nxt is not None else []), (Li, arm, pend)
            key = R.ARMS[arm][0]
            if key is not None:
                assert all(L.tensor_sha256(v) == r_[key + "_rendered_sha256"] for v, r_ in zip(views, by_layer[Li]))
    assert not any(inst.pending_layers().values())
    assert ("t8r", "4") not in reads                          # T8R had nothing to decode on layer 4
    assert inst.counts["t8r_w"]["rendered_carried"] >= len(by_layer[4])


def test_multi_visit_layer_wires_keeper_installer_and_arms(tmp_path):
    """The multi-arm visitor end to end on CPU with fakes: release L-1, keep L+1 in flight,
    gate the source once, run all arms, record and log the layer."""
    import g3_offline_decoded_kl as R
    events = []

    class Inst:
        def source_gate(self, layer, views):
            events.append(("gate", layer, len(views)))
            return {"source_gate_s": 0.0, "source_hashes": len(views)}

        def install(self, layer, k, views):
            events.append(("install", PASS_ARMS[k]))
            return {"arm": PASS_ARMS[k], "decoded": 0, "install_s": 0.0}

        def pending_layers(self):
            return {"a8_w": []}

    class Teachers:
        started = []

        def start(self, i):
            self.started.append(i)

    ctx = _FakeCtx(refuse=1)
    keeper, _calls = _keeper(ctx)
    runner = type("Rn", (), {"layers": [torch.nn.Linear(2, 2) for _ in range(45)]})()
    layer_records = []
    fwd = []
    rec = R.multi_visit_layer(
        9, lambda t: fwd.append(1), None, runner=runner, inst=Inst(), keeper=keeper,
        by_layer={9: [{"qname": "a"}, {"qname": "b"}]}, arms=PASS_ARMS, inputs=[torch.zeros(2)] * 3,
        teachers=Teachers(), last=44, profile_layer=5, out=tmp_path, layer_records=layer_records,
        unit_view=lambda mod, r: r["qname"], wa_hooks=lambda m: (lambda: None), sync=lambda: None,
        max_allocated=lambda: 123)
    assert layer_records == [rec] and rec["layer"] == 9 and rec["units"] == 2 and rec["cuda_max_allocated"] == 123
    assert ctx.released == [8] and ctx.scheduled == [10] and rec["released_prev_was_cached"] is False
    assert rec["src_prefetch"]["by"] == "after_null" and rec["src_prefetch"]["attempts"] == 2
    assert {"runner", "visit_start", "after_null"} <= set(rec["src_prefetch"]["mem_available_at"])
    assert rec["cuda_memory_reserved"] is None
    assert [e for e in events if e[0] == "gate"] == [("gate", 9, 2)]
    assert [e[1] for e in events if e[0] == "install"] == PASS_ARMS
    assert len(fwd) == 3 * len(PASS_ARMS) and not Teachers.started
    rec = R.multi_visit_layer(
        44, lambda t: None, None, runner=runner, inst=Inst(), keeper=keeper,
        by_layer={44: [{"qname": "a"}]}, arms=PASS_ARMS, inputs=[torch.zeros(2)],
        teachers=Teachers(), last=44, profile_layer=5, out=tmp_path, layer_records=layer_records,
        unit_view=lambda mod, r: r["qname"], wa_hooks=lambda m: (lambda: None), sync=lambda: None,
        max_allocated=lambda: 1)
    assert Teachers.started == [0] and rec["src_prefetch"]["by"] == "none-needed" and ctx.released == [8, 43]


# ============================================================== (f) placement arms (codec-decomp 2026-09-30)
PLACEMENT_ARMS = ["a8_routed_only_w", "a8_routed_only_wa", "a8_shared_src_w", "a8_shared_src_wa", "a8_w", "a8_wa"]


def test_wa_hooks_skip_passthrough_units_and_nothing_else():
    layer = _moe_layer(seed=41)
    _per_expert_source(layer, 4, seed=42)
    mlp = layer.mlp
    x = torch.randn(1, 6, 64, generator=torch.Generator().manual_seed(43)).to(torch.bfloat16)
    with torch.no_grad():
        plain_shared = mlp.shared_experts(x)
    remove = L.install_wa_hooks(layer, tp=2, skip={"shared"})
    hooked = {n for n, m in layer.named_modules() if m._forward_pre_hooks}
    assert hooked == {"mlp.experts"}, hooked                 # routed input still quantized
    assert "_apply_gate" in vars(mlp.experts)                 # routed down input still quantized
    with torch.no_grad():
        assert torch.equal(mlp.shared_experts(x), plain_shared)   # passthrough: BF16 in, no QDQ
    remove()
    assert not any(m._forward_pre_hooks for m in layer.modules()) and "_apply_gate" not in vars(mlp.experts)
    # a dense layer kept as passthrough gets no hooks at all
    dense = _dense_layer(seed=44)
    with torch.no_grad():
        plain = dense.mlp(x)
    remove = L.install_wa_hooks(dense, tp=2, skip={"shared", "dense"})
    assert not any(m._forward_pre_hooks for m in dense.modules())
    with torch.no_grad():
        assert torch.equal(dense.mlp(x), plain)
    remove()
    # without skip the dense layer is hooked (the kinds are independent)
    remove = L.install_wa_hooks(dense, tp=2, skip={"shared"})
    assert {n for n, m in dense.named_modules() if m._forward_pre_hooks} == {"mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"}
    remove()
    with pytest.raises(ValueError):
        L.install_wa_hooks(layer, tp=2, skip={"attention"})
    with pytest.raises(ValueError):
        L.install_wa_hooks(layer, tp=2, skip={("routed", "down_proj")})


def test_placement_installer_keeps_source_rows_bitwise_and_counts_them(monkeypatch):
    import g3_offline_decoded_kl as R
    layer = _moe_layer(seed=51)
    src = _per_expert_source(layer, 4, seed=52)
    rows = _rows(layer, 4, src)
    g = torch.Generator().manual_seed(53)
    table = {}
    for r in rows:
        v = L.unit_view(layer, r)
        t = (torch.randn(v.shape, generator=g) * 0.01).to(v.dtype)
        blob = f"a8|{r['qname']}".encode()
        table[blob] = t
        r["a8_rendered_sha256"] = L.tensor_sha256(t)
        r.update(a8_format="EXL3", a8_rendered_shape=list(t.shape))
    monkeypatch.setattr(R.WireReader, "_read", lambda self, row: f"{self.arm}|{row['qname']}".encode())
    monkeypatch.setattr(R.g3_exl3, "decode_wire", lambda blob, cols, rows, device: table[blob].clone())
    by_layer = {4: rows}
    arms = ["a8_routed_only_w", "a8_routed_only_wa", "a8_shared_src_w", "a8_w"]
    plan, _ = R.plan_arms(arms, by_layer)
    inst = R.MultiInstaller(None, arms, by_layer, plan, {"exl3": "/"}, 2)
    views = [L.unit_view(layer, r) for r in rows]
    shared_src = {r["qname"]: L.unit_view(layer, r).clone() for r in rows if r["kind"] == "shared"}
    inst.source_gate(4, views)
    for k, arm in enumerate(arms):
        rec = inst.install(4, k, views)
        for r, v in zip(rows, views):
            if r["kind"] in R.SRC_KINDS.get(arm, ()):
                assert torch.equal(v, shared_src[r["qname"]]), (arm, r["qname"])   # untouched source
            else:
                assert L.tensor_sha256(v) == r["a8_rendered_sha256"], (arm, r["qname"])
        n_sh = sum(1 for r in rows if r["kind"] == "shared")
        assert rec.get("source_kept", 0) == (n_sh if R.SRC_KINDS.get(arm) else 0)
    c = inst.counts
    assert c["a8_routed_only_w"]["source_kept"] == 3 and c["a8_routed_only_w"]["copied"] == len(rows) - 3
    assert c["a8_shared_src_w"]["copied"] == 0 and c["a8_w"]["copied"] == 3 and "source_kept" not in c["a8_w"]


def test_visit_layer_arms_passes_the_passthrough_kinds_to_the_wa_hooks():
    import g3_offline_decoded_kl as R
    arms = ["a8_routed_only_w", "a8_routed_only_wa", "a8_shared_src_wa", "a8_wa"]
    calls = []

    class Inst:
        def install(self, layer_, k, views):
            return {"arm": arms[k], "decoded": 0, "install_s": 0.0}

    def wa_hooks(mod, skip=None):
        calls.append(skip)
        return lambda: None

    R.visit_layer_arms(7, object(), arms, Inst(), [], [None], lambda t: None, profile_layer=-1,
                       out=Path("."), wa_hooks=wa_hooks, sync=lambda: None)
    assert calls == [frozenset({"shared", "dense"}), frozenset({"shared"}), None]


# ============================================================== (g) manifest v3 picks and the EXL3 reference (2026-09-30)
def test_wa_hooks_skip_the_routed_stack_and_single_roles():
    layer = _moe_layer(seed=61)
    _per_expert_source(layer, 4, seed=62)
    mlp = layer.mlp
    remove = L.install_wa_hooks(layer, tp=2, skip={"routed"})
    hooked = {n for n, m in layer.named_modules() if m._forward_pre_hooks}
    assert hooked == {"mlp.shared_experts.gate_proj", "mlp.shared_experts.up_proj", "mlp.shared_experts.down_proj"}
    assert "_apply_gate" not in vars(mlp.experts)                # T16 routed: no A-side QDQ at all
    remove()
    assert not any(m._forward_pre_hooks for m in layer.modules())
    remove = L.install_wa_hooks(layer, tp=2, skip={("shared", "down_proj")})
    hooked = {n for n, m in layer.named_modules() if m._forward_pre_hooks}
    assert hooked == {"mlp.experts", "mlp.shared_experts.gate_proj", "mlp.shared_experts.up_proj"}
    assert "_apply_gate" in vars(mlp.experts)
    remove()
    dense = _dense_layer(seed=64)
    remove = L.install_wa_hooks(dense, tp=2, skip={("dense", "gate_proj"), ("dense", "up_proj")})
    assert {n for n, m in dense.named_modules() if m._forward_pre_hooks} == {"mlp.down_proj"}
    remove()
    remove = L.install_wa_hooks(layer, tp=2, skip={"routed", "shared"})
    assert not any(m._forward_pre_hooks for m in layer.modules()) and "_apply_gate" not in vars(mlp.experts)
    remove()


def test_exl3_wire_is_read_from_its_ranges_and_gated_on_the_prepass_framing(monkeypatch):
    import hashlib
    import g3_offline_decoded_kl as R
    store = {("/e/a", 10, 3): b"abc", ("/e/b", 0, 2): b"de", ("/e/a", 99, 4): b"fghi"}
    monkeypatch.setattr(R.L, "read_range", lambda path, off, n: store[(path, off, n)])
    loc = {"root": "exl3", "ranges": [["a", 10, 3], ["b", 0, 2], ["a", 99, 4]], "member_bytes": 9,
           "wire_sha256": hashlib.sha256(b"abcdefghi").hexdigest()}
    row = {"qname": "q", "pick_x_wire": loc}
    rd = R.WireReader("pick_x", {}, {"exl3": "/e"})
    assert rd._read(row) == b"abcdefghi"
    row["pick_x_wire"] = dict(loc, wire_sha256="0" * 64)
    with pytest.raises(L.HashGateError):
        rd._read(row)
    row["pick_x_wire"] = dict(loc, member_bytes=8)
    with pytest.raises(L.HashGateError):
        rd._read(row)
    with pytest.raises(SystemExit):
        R.WireReader("pick_x", {}, {"exl3": None})._read({"qname": "q", "pick_x_wire": loc})


def test_installer_decodes_exl3_rows_with_exl3_torch_and_refuses_other_formats():
    import g3_offline_decoded_kl as R
    from g3_pq_policy import g3_exl3 as X
    g = torch.Generator().manual_seed(71)
    in_f, out_f = 256, 128
    suh = (torch.randn(in_f, generator=g) * 0.1).half()
    svh = (torch.randn(out_f, generator=g) * 0.1).half()
    tr = torch.randint(-32768, 32767, (in_f // 16, out_f // 16, 64), generator=g, dtype=torch.int32).to(torch.int16)
    mcg = torch.tensor([0x4BAC23ED], dtype=torch.int32)
    blob = X.pack_wire(suh.numpy().tobytes(), svh.numpy().tobytes(), tr.numpy().tobytes(), mcg.numpy().tobytes())
    inst = R.MultiInstaller.__new__(R.MultiInstaller)
    row = {"pick_x_format": "EXL3", "pick_x_rendered_shape": [out_f, in_f]}
    got = inst.decode_unit("pick_x", row, blob, "cpu")
    want = X.effective_weight(tr, suh, svh)
    assert got.shape == (out_f, in_f) and torch.equal(got, want)
    for invalid in ("RETIRED", "SOURCE", None):
        with pytest.raises(ValueError, match="unsupported G3 wire format"):
            inst.decode_unit("pick_x", {"pick_x_format": invalid}, b"w", "cpu")
    with pytest.raises(ValueError):
        inst.decode_unit("pick_x", row, blob[:-1], "cpu")        # a wire of the wrong length is refused
