from contextlib import nullcontext
from types import SimpleNamespace

import torch
import torch.nn as nn

from prismaquant.cost_stage_checkpoint import canonical_json_sha256
from prismaquant.cost_streaming import StreamedCausalLM
from prismaquant.digests import text_sha256hex
from prismaquant.model_profiles.default import DefaultProfile
from prismaquant.streamed_model_identity import STREAMED_MODEL_IDENTITY_SCHEMA
from prismaquant.streaming_model import StreamingContext


class _FakeStreamingContext:
    """Logical one-layer residency context for exact CPU contract tests."""

    walk_layers = StreamingContext.walk_layers

    def __init__(self, model):
        self.model = model
        self.base_model = model.model
        self.layers = model.model.layers
        self.layers_prefix = "model.layers."
        self.num_layers = len(self.layers)
        self.device = torch.device("cpu")
        self.dtype = next(model.parameters()).dtype
        self.active: set[int] = set()
        self.max_active = 0
        self.install_calls = 0
        self.install_require_prefetched: list[bool] = []
        self.events: list[tuple[str, int]] = []

    def install(self, layer, *, require_prefetched=False, prefetch_following=True):
        self.install_calls += 1
        self.install_require_prefetched.append(bool(require_prefetched))
        self.events.append(("install", int(layer)))
        self.active.add(int(layer))
        self.layers[int(layer)]._fixture_stream_resident = True
        self.max_active = max(self.max_active, len(self.active))
        return "fixture"

    def unload(self, layer):
        self.events.append(("unload", int(layer)))
        self.active.discard(int(layer))
        self.layers[int(layer)]._fixture_stream_resident = False
        return 0

    def schedule_prefetch(self, layer):
        self.events.append(("prefetch", int(layer)))
        return None

    def observe_source_waits(self, sink):
        # This logical CPU fixture schedules no Futures and blocks on none.
        assert callable(sink)
        return nullcontext()

    def shutdown(self):
        self.active.clear()


class _DenseLayer(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.proj = nn.Linear(width, width, bias=False)

    def forward(self, hidden_states, **_kwargs):
        if getattr(self, "_fixture_requires_stream_residency", False):
            assert getattr(self, "_fixture_stream_resident", False)
        return torch.tanh(self.proj(hidden_states))


class _DenseTinyLM(nn.Module):
    def __init__(self, state=None, vocab=23, width=16, layers=None):
        super().__init__()
        if layers is None:
            # Two layers unless a state says otherwise, so a state from a
            # deeper fixture (the band-serial tests) rebuilds its own depth.
            layers = 2 if state is None else 1 + max(
                int(key.split(".")[2]) for key in state
                if key.startswith("model.layers."))
        self.model = nn.Module()
        self.model.config = SimpleNamespace(layer_types=())
        self.model.embed_tokens = nn.Embedding(vocab, width)
        self.model.layers = nn.ModuleList([_DenseLayer(width) for _ in range(layers)])
        self.model.norm = nn.Identity()
        self.lm_head = nn.Linear(width, vocab, bias=False)
        if state is not None:
            self.load_state_dict(state)

    def forward(self, input_ids):
        hidden = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            hidden = layer(hidden)
        return SimpleNamespace(logits=self.lm_head(self.model.norm(hidden)))


def _model_identity(label: str):
    shard_digest = text_sha256hex(label)
    value = {
        "config": {"fixture": True},
        "weight_map": {"fixture.weight": "fixture.weight"},
        "shards": [{
            "path": f"/fixture/{label}.safetensors",
            "size": 1,
            "sha256": shard_digest,
        }],
    }
    return {
        "schema": STREAMED_MODEL_IDENTITY_SCHEMA,
        "source": label,
        "resolved_commit": None,
        "content_sha256": canonical_json_sha256(
            value, where="fixture streamed model identity"
        ),
        **value,
    }


def _dense_runner(state):
    model = _DenseTinyLM(state).eval()
    for layer in model.model.layers:
        layer._fixture_requires_stream_residency = True
    context = _FakeStreamingContext(model)
    return model, context, StreamedCausalLM(context, DefaultProfile())
