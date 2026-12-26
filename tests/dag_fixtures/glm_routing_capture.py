"""Extracted fixtures from tests/test_glm_routing_capture.py (auto-split to avoid test-to-test imports)."""

from types import SimpleNamespace
import torch
from safetensors import safe_open
from torch import nn
from prismaquant.model_profiles.default import DefaultProfile
from prismaquant.streaming_model import _StreamingInitializationAudit


class TinyGlmProfile(DefaultProfile):
    @property
    def name(self):
        return 'glm5_next'


class Glm5NextTextExperts(nn.Module):
    # Tiny arithmetic at the native panel's real input/route geometry. There
    # are no expert matrices: this test measures traversal, never expert cost.
    num_experts = 288
    hidden_dim = 4096
    intermediate_dim = 2048
    swiglu_limit = 10.0

    def forward(self, hidden_states, top_k_index, top_k_weights):
        return hidden_states + 0.125


class Glm5NextTextTopkRouter(nn.Module):
    top_k = 8
    num_group = topk_group = 1
    norm_topk_prob = True
    routed_scaling_factor = 2.5

    def __init__(self):
        super().__init__()
        self.e_score_correction_bias = nn.Parameter(torch.zeros(288), requires_grad=False)

    def forward(self, hidden):
        weights = torch.ones(hidden.shape[0], 8, dtype=torch.float32)
        denominator = weights.sum(-1, keepdim=True) + 1e-20
        ids = torch.arange(8).expand(hidden.shape[0], 8)
        return ids, weights / denominator * self.routed_scaling_factor


class TinyMlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = Glm5NextTextTopkRouter()
        self.experts = Glm5NextTextExperts()


class Layer(nn.Module):
    def __init__(self, routed):
        super().__init__()
        self.weight = nn.Parameter(torch.ones((), dtype=torch.bfloat16), requires_grad=False)
        if routed:
            self.mlp = TinyMlp()

    def forward(self, hidden_states, **kwargs):
        hidden = hidden_states * self.weight
        if hasattr(self, 'mlp'):
            flat = hidden.reshape(-1, hidden.shape[-1])
            ids, weights = self.mlp.gate(flat)
            hidden = self.mlp.experts(flat, ids, weights).reshape_as(hidden)
        return hidden


class TinyBase(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(layer_types=())
        self.embed_tokens = nn.Embedding(2, 4096, dtype=torch.bfloat16)
        self.norm = nn.LayerNorm(4096, dtype=torch.bfloat16)
        self.layers = nn.ModuleList([Layer(i >= 3) for i in range(45)])


class TinyWrapper(nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = TinyBase()


class Glm5NextForConditionalGeneration(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(_attn_implementation='eager',
            to_dict=lambda: {'fixture': True},
            text_config=SimpleNamespace(n_shared_experts=1, scoring_func='sigmoid',
                topk_method='noaux_tc', hidden_act='silu'))
        self.model = TinyWrapper()
        self.lm_head = nn.Linear(4096, 2, dtype=torch.bfloat16)
        self.eval()

    def get_input_embeddings(self):
        return self.model.language_model.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head


class Context:
    """A two-slot source fixture using the real first-use authentication owner."""
    def __init__(self, model, owner, paths):
        self.model, self.owner, self.paths = model, owner, paths
        self.base_model = model.model.language_model
        self.layers = self.base_model.layers
        self.layers_prefix = 'model.language_model.layers.'
        self.num_layers = len(self.layers)
        self.device, self.dtype = torch.device('cpu'), torch.bfloat16
        self.weight_ckpt = {name: name for name, _ in model.named_parameters()}
        self.weight_shard = {name: str(paths[0]) for name in self.weight_ckpt}
        self.install_resolvers = [{name: None for name in self.weight_ckpt
                                  if name.startswith(f'{self.layers_prefix}{i}.')}
                                 for i in range(45)]
        self.ready, self.events = {}, []
        self.max_ready = 0

    def begin_source_initialization_audit(self):
        self.audit = _StreamingInitializationAudit(self)

    def source_prefix_initialization_contract(self, layer):
        return self.audit.complete_prefix(layer)

    def source_initialization_contract(self):
        return self.audit.complete()

    def schedule_prefetch(self, layer):
        if layer >= self.num_layers or layer in self.ready:
            return
        with self.owner.safe_open(safe_open, self.paths[layer], framework='pt', device='cpu') as reader:
            self.ready[layer] = reader.get_tensor('weight')
        self.events.append(('verified', layer))
        self.max_ready = max(self.max_ready, len(self.ready))
        assert self.max_ready <= 2

    def install(self, layer, *, require_prefetched=False, **kwargs):
        assert require_prefetched and layer in self.ready
        self.layers[layer].weight.data.copy_(self.ready.pop(layer))
        self.audit.observe_layer(layer, self.install_resolvers[layer])
        self.events.append(('install', layer))

    def unload(self, layer):
        self.events.append(('unload', layer))
