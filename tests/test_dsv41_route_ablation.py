"""One CPU, 2 GiB including Torch. The toy model has seven experts and two mHC streams."""

import ast
import inspect
import math
from pathlib import Path
import struct
import weakref
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from torch import nn

from prismaquant import dsv41_route_ablation as ab


class Gate(nn.Module):
    gate_temp = 1
    route_scale = 1.5

    def __init__(self):
        super().__init__()
        self.weight = torch.eye(7)

    def forward(self, x):
        scores = torch.nn.functional.softplus(x).sqrt()
        ids = scores.topk(6).indices
        return torch.nn.functional.normalize(scores.gather(1, ids), p=1) * self.route_scale, ids


def block(i=0):
    return NS(layer_id=i, ffn=NS(gate=Gate()), attn=NS(indexer=nn.Identity() if i == 6 else None),
              hc_pre=lambda h, mix: h.mean(2))


@pytest.mark.parametrize("mode,flip,index", [("fixed", False, 7), ("live_router", True, 7), ("live_both", True, 8)])
def test_discrete_controls_preserve_live_mass_and_restore_hooks(mode, flip, index):
    b = block(6)
    shared = NS(candidates=torch.tensor([True, False]))
    x = torch.tensor([[6., 5., 4., 3., 2., 1., 0.]])
    with ab.decisions(b, shared) as teacher:
        b.ffn.gate(x)
        b.attn.indexer(torch.tensor([[7, -1]]))
    shared.candidates = torch.tensor([False, True])
    x[0, 0], x[0, 6] = 10, 8
    with ab.decisions(b, shared, teacher=teacher, mode=mode) as obs:
        w, ids = b.ffn.gate(x)
        selected = b.attn.indexer(torch.tensor([[8, -1]]))
    assert set(ids[0].tolist()) == {0, 1, 2, 3, 4, 6 if flip else 5}
    assert (w.sum().item(), selected[0, 0].item()) == pytest.approx((1.5, index))
    assert torch.equal(obs.indices, selected)
    assert bool(shared.candidates[0]) == (index == 7)
    assert w[0, 0] > teacher.routes[0][0, 0]
    assert 6 in b.ffn.gate(x)[1]
    assert b.attn.indexer(torch.tensor([[9]])).item() == 9


def test_except_does_not_leave_a_frozen_gate_or_index():
    b = block(6)
    with pytest.raises(RuntimeError, match="stop"):
        with ab.decisions(b, NS(), teacher=ab.Choices(), mode="fixed"):
            raise RuntimeError("stop")
    assert b.ffn.gate(torch.arange(7.).reshape(1, 7))[1].tolist() == [[6, 5, 4, 3, 2, 1]]
    assert b.attn.indexer(torch.tensor([[42]])).item() == 42
    with pytest.raises(ValueError, match="missing route"):
        with ab.decisions(b, NS()):
            pass


def test_set_metrics_ignore_order_padding_and_unscored_tokens():
    weights = torch.full((3, 6), 0.25)
    a = torch.arange(6).repeat(3, 1)
    b = a.flip(1)
    b[1:, 0] = 6
    teacher = ab.Choices((weights, a), torch.tensor([[[4, 5, -1], [2, -1, -1], [0, 1, 2]]]))
    actual = ab.Choices((weights, b), torch.tensor([[[5, 8, -1], [2, -1, -1], [3, 4, 5]]]))
    clean = torch.zeros(1, 3, 2, 1)
    live = torch.tensor([[[[3.], [0.]], [[0.], [4.]], [[999.], [999.]]]])
    x = ab.measure(clean, live, teacher, actual, torch.tensor([[True, True, False]]))
    first, second = ab.summarize({0: x, 1: torch.cat((x[:5], x[5:] * 4))})
    assert first["route_set_flip_rate"] == 0.5
    assert first["normalized_weight_l1"] == pytest.approx(1 / 6)
    assert first["sparse_index_overlap"] == 2 / 3
    assert first["mhc_stream_l2"] == [3, 4]
    assert second["mhc_amplification"] == 2


class Toy:
    batch, device = 3, "cpu"
    cfg = NS(index_source_layers=[6], n_layers=8)

    def start(self, tokens):
        return [ab.qm.State(torch.zeros(len(t), 2, 2, 1), None, NS(candidates=None), None)
                for t in torch.as_tensor(tokens).split(self.batch)]

    def output(self):
        return nn.Identity(), torch.tensor([[1.], [0.]])

    def blocks(self, states):
        for i in range(8):
            current = block(i)
            gate = weakref.ref(current.ffn.gate)
            yield current
            del current
            assert gate() is None, f"L{i} still owns its gate at the layer handoff"

    def step(self, layer, state):
        assert getattr(state.shared, "next_layer", 0) == layer.layer_id
        state.shared.next_layer = layer.layer_id + 1
        x = torch.arange(6., -1., -1).repeat(state.h.size(0) * 2, 1)
        x[:, -1] = state.h[:, :, 0, 0].flatten() * 10
        _, ids = layer.ffn.gate(x)
        h = state.h
        if layer.layer_id == 0:
            h = h + getattr(layer, "perturbation", 0) * torch.tensor([1., 7.]).reshape(1, 2, 1, 1)
        if layer.layer_id == 1:
            h = h + (ids == 6).any(-1).reshape(-1, 2, 1, 1)
        if layer.layer_id == 6:
            index = layer.attn.indexer((h[:, :, 0] > 1).long())
            h = h + 2 * index.unsqueeze(-1)
        state.h = h * 2 if layer.layer_id == 7 else h

    def match_source(self, layer):
        layer.perturbation = 0

    def install(self, layer):
        layer.perturbation = 1


def test_causal_paths_are_independent_and_continue_through_last_layer():
    toy = Toy()
    pack = NS(tokens=np.zeros((10, 2)), mask=np.ones((10, 1)),
              rows=[dict(row_id=str(i), domain=str(i), slice="toy", scored_tokens=1) for i in range(10)])

    def bootstrap(triples, n_boot, seed):
        # Each domain contains exactly one row. Every possible draw has the same mean.
        d = np.mean([b - a for a, b, _ in triples.values()])
        return dict(ci95_abs=[d, d])

    result = ab.run_modes(toy, pack, 0, toy, NS(_stratified_macro_bootstrap=bootstrap))
    # KL(uniform || softmax([x, 0])) = log(cosh(x / 2)).
    for mode, x in zip(ab.MODES, (1, 2, 4, 1), strict=True):
        assert result["modes_1_to_3"][mode]["macro_kl"] == pytest.approx(math.log(math.cosh(x / 2)), abs=1e-14)
        assert result["mode_4"][mode]["macro_kl"] == pytest.approx(math.log(math.cosh(x)), abs=1e-14)
        if mode != "routes_only":
            assert result["layers"][mode][-1]["mhc_amplification"] == pytest.approx(2 * x)
    delta = math.log(math.cosh(2) / math.cosh(1))
    assert result["router_delta_kl"] == pytest.approx(delta)
    assert result["router_delta_ci95"] == pytest.approx([delta, delta])
    assert result["index_delta_kl"] == pytest.approx(math.log(math.cosh(4) / math.cosh(2)))
    assert result["layers"]["routes_only"][0]["mhc_stream_l2"] == [0, 0]
    assert result["layers"]["routes_only"][1]["route_set_flip_rate"] == 1
    assert result["layers"]["routes_only"][-1]["mhc_reference_layer"] == 1
    assert result["layers"]["routes_only"][-1]["mhc_amplification"] == 2
    assert result["layers"]["fixed"][1]["route_set_flip_rate"] == 0
    assert result["layers"]["live_router"][1]["route_set_flip_rate"] == 1
    assert result["layers"]["live_router"][6]["sparse_index_overlap"] == 1
    assert result["layers"]["live_both"][6]["sparse_index_overlap"] == 0
    assert result["layers"]["live_both"][5]["sparse_index_overlap"] is None
    # With the intervention after L00 the prefix must also release its block.
    later = ab.run_modes(toy, pack, 3, toy, NS(_stratified_macro_bootstrap=bootstrap))
    assert all(row["macro_kl"] == 0 for row in later["mode_4"].values())


def test_clean_experts_take_the_changed_ids_with_the_exact_teacher_mass_by_rank():
    b = block(6)
    shared = NS(candidates=torch.tensor([True]))
    with ab.decisions(b, shared) as teacher:
        weights, _ = b.ffn.gate(torch.arange(7.).reshape(1, 7))
        b.attn.indexer(torch.tensor([[4, -1]]))
    ids = torch.tensor([[0, 3, 4, 6, 5, 2]])
    with ab.decisions(b, shared, mode="routes_only", teacher=teacher, flipped=ids):
        w, picked = b.ffn.gate(torch.zeros(1, 7))
        selected = b.attn.indexer(torch.tensor([[5, -1]]))
    assert torch.equal(picked, ids) and torch.equal(w, weights)
    assert selected.tolist() == [[4, -1]]


def test_pool_seal_covers_the_rendered_bytes_including_scalar_markers(tmp_path, monkeypatch):
    from safetensors.torch import save_file
    from prismaquant.digests import bytes_sha256hex

    f = tmp_path / "unit.safetensors"
    drops = []
    monkeypatch.setattr(ab, "_drop_page_cache", drops.append)
    tensors = dict(z=torch.tensor(4, dtype=torch.int32), a=torch.tensor([1, 3], dtype=torch.int16))
    save_file(tensors, f)
    sha = bytes_sha256hex(b"a|torch.int16|(2,)|" + struct.pack("<hh", 1, 3) + b"z|torch.int32|()|" + struct.pack("<i", 4))
    materialized = ab.read_pool_tensors(f, sha)
    assert materialized["a"].tolist() == [1, 3] and materialized["z"].item() == 4
    tensors["a"][0] = -1
    save_file(tensors, f)
    with pytest.raises(ValueError, match="digest"):
        ab.read_pool_tensors(f, sha)
    assert drops == [f, f]


@pytest.mark.parametrize("module", [ab, ab.qm])
def test_workers_read_only_names_that_the_shared_modules_define(module):
    """The GPU constructors do not run here. A name that moved to another module must still fail."""
    for n in ast.walk(ast.parse(Path(module.__file__).read_text())):
        owner = vars(module).get(n.value.id) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) else None
        if inspect.ismodule(owner) and owner.__name__.startswith("prismaquant."):
            assert hasattr(owner, n.attr), f"{module.__name__}:{n.lineno} {owner.__name__}.{n.attr}"


def test_intervention_requires_an_admitted_urtq1_cell(monkeypatch):
    leaf, fmt = "layers.1.ffn.experts.0.w1", "URTQ1_KA1_M0000"
    cell = dict(admitted=True)
    pool = NS(layer=lambda layer: ({leaf: {fmt: cell}}, {(leaf, fmt): "block"}, {}))
    monkeypatch.setattr(ab.dag, "load_dsv41_json", lambda *args: ({}, ""))
    monkeypatch.setattr(ab.dag, "open_pool", lambda spec: ({}, pool))
    args = NS(pool_input="input", pins={}, rate=1, layer=1)
    assert ab.PoolIntervention(args).files == {"block": [leaf]}
    cell["admitted"] = False
    with pytest.raises(ValueError, match="unadmitted"):
        ab.PoolIntervention(args)
