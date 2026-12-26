"""Small CPU captures, routed experts and source records for calibration tests."""
import importlib.metadata
import json
import pickle
from types import SimpleNamespace

import pytest
import torch

from prismaquant import calibration_capture_cache as cc
from prismaquant.digests import file_sha256hex
from prismaquant.hessian_capture import LOAD_SCHEMA

UNIT = "model.layers.0.proj"
TRIPLE = {"text_sha256": "a" * 64, "fit_ids_sha256": "b" * 64, "fit_tokens": 4096}
POLICY = dict(schema=LOAD_SCHEMA, max_metadata_bytes=1 << 20,
              max_file_bytes=1 << 20, max_hessian_bytes=1 << 20)


def canonical_fields():
    return dict(model_load_contract=dict(schema='prismaquant.pretrained_initialization.v1',
        scope='checkpoint_missing_state',status='completed',
        transformers_version=importlib.metadata.version('transformers')),
        attention_implementation='eager',capture_runtime=dict(torch=torch.__version__,
        cuda=torch.version.cuda,transformers=importlib.metadata.version('transformers')))


def identity(path,calibration,max_act_rows):
    fields = canonical_fields()
    return cc.capture_identity(path,calibration=calibration,max_act_rows=max_act_rows,
        model_load_contract=fields['model_load_contract'],attention_implementation='eager')


def _small_capture(tmp_path, calibration, *, handoff=False):
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text("{}")
    (source / "model.safetensors").write_bytes(b"fixture" if handoff else b"bounded source fixture")
    census = dict(model=str(source), counts={"a": 5, "b": 7}, max_abs={"a": 4., "b": 8.},
                  unit_shapes={"a": [3, 2], "b": [3, 2]}, layer_stride=1,
                  anchor_groups={"u:a": ["a"], "u:b": ["b"]}, **canonical_fields())
    path = tmp_path / "census.json"
    path.write_text(json.dumps(census))
    capture_id = identity(path, calibration, 2)
    acts = {"a": torch.ones(2, 2) if handoff else torch.tensor([[1., 2.], [3., 4.]]),
            "b": torch.ones(2, 2)}
    hessians = {"a": torch.eye(2) * 13, "b": torch.eye(2) * 25}
    root = tmp_path / "capture"
    record = cc.publish_capture(root, census_path=path, identity=capture_id, acts=acts,
                                hessians=hessians, counts=census["counts"], maxima=census["max_abs"])
    return root, path, census, capture_id, acts, hessians, record


@pytest.fixture
def capture(tmp_path):
    return _small_capture(tmp_path, {"fit_ids_sha256": "draw"})


@pytest.fixture
def handoff(tmp_path):
    calibration = dict(TRIPLE, model=str(tmp_path / "source"), seqlen=8, source="fixture")
    _, path, census, _, _, hessians, record = _small_capture(tmp_path, calibration, handoff=True)
    return dict(H=hessians, census=census, census_path=path, calibration=calibration,
                record=record, tmp=tmp_path)


def write_row(f, name):
    root = f["tmp"] / name
    root.mkdir()
    path = root / "hessian_capture.references.json"
    descriptor = cc.canonical_hessian_reference_descriptor(
        hessians={name: f["H"][name]}, counts=f["census"]["counts"],
        provenance=dict(f["calibration"], hessian_role="fit"), canonical_capture=f["record"],
        census_path=f["census_path"], load_policy=POLICY)
    return path, None, cc.write_hessian_reference(path, descriptor)


def _assignment(tmp_path, *, formats, capture_sha256):
    """Bind a flat assignment to the supplied Hessian capture."""
    meta = {"hessian": dict(TRIPLE, supplied=True, capture_sha256=capture_sha256)}
    path = tmp_path / "layer_config.json"
    path.write_text(json.dumps({**formats, "__prismaquant__": meta}))
    return path


def _payloads():
    from prismaquant.calibration_census import CAPTURE_UNITS_SCHEMA

    return {
        f"row-{i:04d}": {"provenance": {
            "anchor_groups": {f"u:{name}": [name]},
            "unit_selection": {"schema": CAPTURE_UNITS_SCHEMA,
                               "groups": [{"key": f"u:{name}", "members": [name]}]},
            "calibration_census": {"counts": {"a": 16384, "b": 16384},
                                   "token_count": 16384, "token_count_min": 16384},
        }} for i, name in enumerate(("a", "b"))
    }


def _main_fixture(monkeypatch, tmp_path, *, unit=UNIT, profile=None, in_features=256, out_features=8):
    from transformers import AutoModelForCausalLM

    from prismaquant import calibration_capture, calibration_forward, model_profiles
    from prismaquant.model_profiles import DefaultProfile
    from prismaquant.source_load_contract import record_pretrained_initialization

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model = torch.nn.Module()
    model.config = SimpleNamespace(_attn_implementation="eager", vocab_size=32)
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList([torch.nn.Module()])
    owner = model.model.layers[0]
    path = unit.removeprefix("model.layers.0.").split(".")
    for component in path[:-1]:
        setattr(owner, component, torch.nn.Module())
        owner = getattr(owner, component)
    linear = torch.nn.Linear(in_features, out_features, bias=False, device="meta")
    weight = torch.randn(linear.weight.shape, generator=torch.Generator().manual_seed(186))
    linear.weight = torch.nn.Parameter(weight.bfloat16(), requires_grad=False)
    setattr(owner, path[-1], linear)
    record_pretrained_initialization(model, transformers_version=importlib.metadata.version("transformers"))
    inputs = {
        "tokens": [torch.ones(1, 256, dtype=torch.long)],
        "text": "one draw",
        "rows": torch.randn(4, in_features, generator=torch.Generator().manual_seed(183)),
        "hessian": torch.eye(in_features),
        "max_abs": 3.0,
    }
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", lambda *_a, **_k: model)
    monkeypatch.setattr(model_profiles, "detect_profile",
                        lambda _path, **_kw: profile if profile is not None else DefaultProfile())
    monkeypatch.setattr(calibration_capture, "_calibration_tokens",
                        lambda *_a, **_k: (inputs["tokens"], inputs["text"]))
    monkeypatch.setattr(calibration_forward, "capture_activation_statistics", lambda *_a, **kw: (
        {unit: inputs["rows"]} if kw["want_hessian"] else {},
        {unit: inputs["hessian"]} if kw["want_hessian"] else {},
        {unit: len(inputs["rows"])}, {unit: float(inputs["max_abs"])},
    ))
    census = tmp_path / "census.json"
    argv = ["--model", "synthetic-current-model", "--out", str(tmp_path / "capture.json"),
            "--cache-dir", str(tmp_path / "cache")]
    return calibration_capture, census, argv, model, inputs


class Lfm2MoeExperts(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj = torch.nn.Parameter(torch.arange(64.).reshape(2, 8, 4) / 64)
        self.down_proj = torch.nn.Parameter(torch.arange(32.).reshape(2, 4, 4) / 32)
        self.num_experts = 2
        self.act_fn = torch.nn.functional.silu
        self.observed = {0: {"gate_up": [], "down": []},
                         1: {"gate_up": [], "down": []}}

    def forward(self, hidden, indices, weights):
        output = torch.zeros_like(hidden)
        for expert in range(self.num_experts):
            tokens, positions = torch.where(indices == expert)
            x = hidden[tokens]
            gate, up = torch.nn.functional.linear(
                x, self.gate_up_proj[expert]).chunk(2, dim=-1)
            down = self.act_fn(gate) * up
            self.observed[expert]["gate_up"].append(x.detach().clone())
            self.observed[expert]["down"].append(down.detach().clone())
            output.index_add_(0, tokens, torch.nn.functional.linear(
                down, self.down_proj[expert]) * weights[tokens, positions, None])
        return output


class _Router(torch.nn.Module):
    def forward(self, hidden):
        return torch.stack((hidden[:, 0], -hidden[:, 0]), dim=-1)


class _RoutedBlock(torch.nn.Module):
    def __init__(self, experts=None):
        super().__init__()
        self.gate = _Router()
        self.experts = Lfm2MoeExperts() if experts is None else experts

    def route_tokens_to_experts(self, logits):
        values, indices = torch.softmax(logits, dim=-1).topk(1, dim=-1)
        return indices, values / values.sum(dim=-1, keepdim=True)

    def forward(self, hidden):
        indices, weights = self.route_tokens_to_experts(self.gate(hidden))
        return self.experts(hidden, indices, weights)


class _RoutedModel(torch.nn.Module):
    def __init__(self, width=4, experts=None):
        super().__init__()
        self.config = SimpleNamespace(model_type="lfm2_moe", architectures=[])
        self.model = _mixed_model(width, _RoutedBlock(experts)).model

    def forward(self, hidden):
        hidden = hidden.reshape(-1, hidden.shape[-1])
        self.model.layers[0].attention(hidden)
        return self.model.layers[2].feed_forward(hidden)


EXPERT_PREFIX = "model.layers.2.feed_forward.experts"


def _routed_tokens():
    return [torch.tensor([[[1., 2., 0., 1.], [-1., 3., 1., 0.],
                           [2., 1., 1., 0.], [-2., 1., 0., 2.]]]),
            torch.tensor([[[3., 2., 0., 1.], [-3., 3., 1., 0.],
                           [4., 1., 1., 0.], [-4., 1., 0., 2.]]])]


def _mixed_model(width=4, feed_forward=None):
    net = torch.nn.Module()
    net.model = torch.nn.Module()
    net.model.layers = torch.nn.ModuleList([torch.nn.Module() for _ in range(3)])
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(183)
        net.model.layers[0].attention = torch.nn.Linear(width, width, bias=False)
    if feed_forward is None:
        feed_forward = torch.nn.Module()
        feed_forward.experts = Lfm2MoeExperts()
    net.model.layers[2].feed_forward = feed_forward
    return net


def bind(path):
    return {"path": str(path), "sha256": file_sha256hex(path)}


def fixture(tmp_path):
    """Create the two-unit source roster and independent Hessian cost rows."""
    names = ["model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.k_proj"]
    fmt = "PQ_FP8_R1024"
    campaign = tmp_path / "campaign"
    campaign.mkdir()
    census = campaign / "census.json"
    census.write_text(json.dumps({
        "model": "/fixture/model", "unit_shapes": {name: [4, 4] for name in names},
        "anchor_groups": {"g:qk": names}, "max_abs": dict(zip(names, (1., 2.))),
    }))
    states = {name: {"weight": {"shape": [4, 4], "dtype": "bfloat16", "sha256": "a" * 64}}
              for name in names}
    payload = {"costs": {name: {fmt: {"output_mse": 0.25, "output_mse_measured": True,
                                      "hessian_identity": dict(applied=False, supplied=False)}}
                         for name in names},
               "provenance": {"model": "/fixture/model", "hessian": {"supplied": False}}}
    cost = tmp_path / "merged" / "cost.pkl"
    cost.parent.mkdir()
    cost.write_bytes(pickle.dumps(payload))
    config = {"census": bind(census), "merged_cost": bind(cost), "required_source_units": 2,
              "required_campaign_groups": 1}
    return config, names, fmt, payload, states
