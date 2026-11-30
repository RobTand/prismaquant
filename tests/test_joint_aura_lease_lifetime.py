"""The reverse loop releases a completed lease before loading another layer."""
from contextlib import nullcontext
import hashlib
from types import SimpleNamespace
import weakref

import torch
from torch import nn

import prismaquant.aura_cost as aura
import prismaquant.joint_aura as joint
from prismaquant.cost_stage_checkpoint import canonical_json_sha256
from prismaquant.cost_streaming import StreamedCausalLM
from prismaquant.model_profiles.default import DefaultProfile
from prismaquant.production_weight_cache import ProductionWeightCache
from prismaquant.streamed_model_identity import STREAMED_MODEL_IDENTITY_SCHEMA
from prismaquant.streaming_model import StreamingContext


class Layer(nn.Module):
    resident = False

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(16, 16, bias=False)

    def forward(self, hidden_states, **kwargs):
        assert self.resident
        return self.proj(hidden_states).tanh()


class Context(SimpleNamespace):
    walk_layers = StreamingContext.walk_layers

    def install(self, layer, **kwargs):
        self.layers[layer].resident = True
        return "fixture"

    def unload(self, layer):
        self.layers[layer].resident = False
        return 0

    def schedule_prefetch(self, layer):
        return None

    def observe_source_waits(self, sink):
        assert callable(sink)
        return nullcontext()


def _fixture():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(85)
        model = nn.Module()
        model.model = body = nn.Module()
        body.config = SimpleNamespace(layer_types=())
        body.embed_tokens = nn.Embedding(23, 16)
        body.layers = nn.ModuleList(Layer() for _ in range(2))
        body.norm = nn.Identity()
        model.lm_head = nn.Linear(16, 23, bias=False)
    model.eval()
    context = Context(model=model, base_model=body, layers=body.layers,
                      layers_prefix="model.layers.", num_layers=len(body.layers),
                      device=torch.device("cpu"), dtype=torch.float32)
    weights = {(name, fmt): module.weight.detach().clone() + 0.03125
               for name, module in model.named_modules() if name.endswith(".proj")
               for fmt in ("FP8_E4M3", "NVFP4A16")}
    cache = ProductionWeightCache(weights=weights, levers={},
                                  activation_max_abs={name: 1.0 for name, _ in weights})
    source = {"config": {"fixture": True}, "weight_map": {"fixture.weight": "fixture.weight"},
              "shards": [{"path": "/fixture/joint-lifetime.safetensors", "size": 1,
                          "sha256": hashlib.sha256(b"joint-lifetime").hexdigest()}]}
    identity = {**source, "schema": STREAMED_MODEL_IDENTITY_SCHEMA, "source": "joint-lifetime",
                "resolved_commit": None, "content_sha256": canonical_json_sha256(
                    source, where="fixture streamed model identity")}
    return context, StreamedCausalLM(context, DefaultProfile()), cache, identity


def test_completed_joint_lease_does_not_retain_previous_layer_deltas(monkeypatch):
    context, runner, cache, identity = _fixture()
    previous_deltas = []
    released_layers = []
    original_lease = joint.SignedJointProjectionLease
    class ObservedLease(original_lease):
        def __exit__(self, *args):
            previous_deltas[:] = [weakref.ref(tensor) for tensor in self.deltas.values()]
            return super().__exit__(*args)
    monkeypatch.setattr(joint, 'SignedJointProjectionLease', ObservedLease)
    original_install = context.install
    def install(layer, **kwargs):
        if previous_deltas:
            assert all(reference() is None for reference in previous_deltas), \
                'completed joint lease retained deltas into the next layer install'
            released_layers.append(layer)
        return original_install(layer, **kwargs)
    monkeypatch.setattr(context, 'install', install)
    aura.compute_aura_cost_streamed(runner, torch.tensor([[1, 2, 3, 4]]),
        ['FP8_DYNAMIC', 'BF16'], n_probes=2, min_free_gib=0,
        production_cache=cache, joint_activation=True,
        model_identity=identity)
    assert released_layers == [0]
