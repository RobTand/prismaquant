"""GLM draft-layer construction and checkpoint names."""
from __future__ import annotations

import copy

import torch
import torch.nn as nn

from .model_runtime import initialize_model_runtime
from .source_load_contract import MTP_LAYER_INITIALIZATION_SCHEMA


def _glm5_modeling():
    initialize_model_runtime()
    from transformers.models.glm5_next import modeling_glm5_next

    return modeling_glm5_next


def mtp_layer_index(text_config) -> int:
    """The MTP layer's index in the checkpoint: the backbone depth.

    Refuses a config that declares anything but one MTP layer. vLLM cycles
    ``spec_step_idx % num_mtp_layers`` over several; nothing here prices more
    than one, and a silent first-layer-only answer would misprice the rest.
    """
    count = int(getattr(text_config, "num_nextn_predict_layers", 0) or 0)
    if count != 1:
        raise ValueError(
            f"GLM MTP pricing covers exactly one MTP layer; the config declares {count}")
    return int(text_config.num_hidden_layers)


def mtp_text_config(text_config):
    """A copy of ``text_config`` whose per-layer lists reach the MTP index.

    Transformers' GLM layers read ``layer_types``, ``indexer_types`` and
    ``mlp_layer_types`` at their own index, and those lists stop at the
    backbone. The values appended are the served drafter's:

    * attention: MLA with a DSA indexer (vLLM builds MLA for every MTP layer,
      ``is_kda_layer`` is false there);
    * indexer: ``"full"``, since the MTP layer carries its own indexer weights;
    * MLP: the last backbone layer's type, which is vLLM's rule for an index
      past ``mlp_layer_types``.

    The input config is not modified.
    """
    index = mtp_layer_index(text_config)
    config = copy.deepcopy(text_config)
    for field in ("layer_types", "indexer_types", "mlp_layer_types"):
        values = list(getattr(config, field))
        if len(values) != index:
            raise ValueError(
                f"{field} has {len(values)} entries for a {index}-layer backbone")
    config.layer_types = list(config.layer_types) + ["deepseek_sparse_attention"]
    config.indexer_types = list(config.indexer_types) + ["full"]
    config.mlp_layer_types = list(config.mlp_layer_types) + [config.mlp_layer_types[-1]]
    if config.mlp_layer_types[index] != "sparse":
        raise ValueError("GLM MTP pricing expects a routed-MoE MTP layer")
    return config


def require_dense_indexer_regime(config, sequence_length: int) -> None:
    """Refuse a sequence long enough for the DSA indexer to drop keys."""
    kpool = max(int(config.index_kpool or 1), 1)
    if kpool > 1 and not getattr(config, "index_kpool_always_select_tail", False):
        raise ValueError(
            "the MTP forward is checked only with index_kpool_always_select_tail; "
            "without it a query's own incomplete pool is not selected")
    pools = -(-int(sequence_length) // kpool)
    selectable = int(config.index_topk) // kpool
    if pools > selectable:
        raise ValueError(
            f"MTP sequence of {sequence_length} tokens forms {pools} key pools; the "
            f"indexer selects {selectable}, so attention would be sparse. The MTP "
            "forward is checked only where the indexer keeps every key")


def _fused_eh_norm(positions, inputs_embeds, previous_hidden, enorm_weight,
                   hnorm_weight, eps):
    """vLLM's ``fused_eh_norm`` in torch: fp32 RMS times fp32 weight, one cast."""
    def rms(x, weight):
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
        return x * weight.float()

    embeds = inputs_embeds.float().masked_fill((positions == 0)[..., None], 0.0)
    out = torch.cat([rms(embeds, enorm_weight), rms(previous_hidden, hnorm_weight)], dim=-1)
    return out.to(inputs_embeds.dtype)


class _SharedHead(nn.Module):
    """``shared_head``: only its norm is a weight; the head is the target's."""

    def __init__(self, config):
        super().__init__()
        self.norm = _glm5_modeling().Glm5NextTextRMSNorm(config.hidden_size, config.rms_norm_eps)


class Glm5NextMtpLayer(nn.Module):
    """The served GLM MTP layer, built from Transformers' GLM modules.

    Parameter names are the checkpoint's, relative to
    ``model.language_model.layers.<N>.``. The only difference is the routed
    experts: they are packed (``mlp.experts.gate_up_proj``,
    ``mlp.experts.down_proj``) exactly as in the backbone's MoE layers, where
    the checkpoint stores one tensor per expert and projection.
    """

    # Capture receipts and Python pickles use this public type name.
    __module__ = "prismaquant.glm_mtp"

    def __init__(self, text_config):
        super().__init__()
        modeling = _glm5_modeling()
        config = mtp_text_config(text_config)
        self.config = config
        self.layer_idx = mtp_layer_index(text_config)
        hidden = config.hidden_size
        eps = config.rms_norm_eps
        self.enorm = modeling.Glm5NextTextRMSNorm(hidden, eps)
        self.hnorm = modeling.Glm5NextTextRMSNorm(hidden, eps)
        self.eh_proj = nn.Linear(2 * hidden, hidden, bias=False)
        self.input_layernorm = modeling.Glm5NextTextRMSNorm(hidden, eps)
        self.self_attn = modeling.Glm5NextTextAttention(config, self.layer_idx)
        self.post_attention_layernorm = modeling.Glm5NextTextRMSNorm(hidden, eps)
        self.mlp = modeling.Glm5NextTextMoE(config)
        self.shared_head = _SharedHead(config)
        if self.self_attn.indexer is None or self.self_attn.next_skip_topk:
            raise ValueError("the MTP layer must run its own indexer and share nothing onward")

    def forward(self, inputs_embeds, previous_hidden, positions):
        """The drafter's post-norm hidden state, ``[batch, rows, hidden]``.

        ``inputs_embeds[:, t]`` is ``embed(token_{t+1})``, ``previous_hidden[:, t]``
        is the target's post-final-norm hidden state at ``t``, and
        ``positions[:, t]`` is ``t``. The rows attend causally to one another,
        which is the drafter's prefill over a prompt.
        """
        if inputs_embeds.shape != previous_hidden.shape or inputs_embeds.ndim != 3:
            raise ValueError("MTP embeddings and hidden states must be matching [B, S, H]")
        if tuple(positions.shape) != tuple(inputs_embeds.shape[:2]):
            raise ValueError("MTP positions must be [B, S]")
        batch, rows = inputs_embeds.shape[:2]
        require_dense_indexer_regime(self.config, rows)
        eh_input = _fused_eh_norm(positions, inputs_embeds, previous_hidden,
                                  self.enorm.weight, self.hnorm.weight,
                                  self.enorm.variance_epsilon)
        hidden = self.eh_proj(eh_input)
        padding = torch.ones(batch, rows, dtype=torch.bool, device=hidden.device)
        attention, _, _ = self.self_attn(self.input_layernorm(hidden), attention_mask=padding)
        residual = attention + hidden
        mlp_out = self.mlp(self.post_attention_layernorm(residual))
        return self.shared_head.norm(mlp_out + residual)


def mtp_layer_skeleton(text_config, *, experts_implementation=None) -> Glm5NextMtpLayer:
    """The MTP layer on the meta device: its modules and shapes, no tensors.

    ``experts_implementation``, when given, is set on a copy of the config
    before construction, so the routed experts are built for that dispatch.
    The input config is not modified.
    """
    initialize_model_runtime()
    config = copy.deepcopy(text_config)
    if experts_implementation is not None:
        config._experts_implementation = experts_implementation
    with torch.device("meta"):
        return Glm5NextMtpLayer(config)


def mtp_checkpoint_prefix(layer_index: int) -> str:
    """Where layer ``layer_index`` lives in the checkpoint and the census."""
    return f"model.language_model.layers.{int(layer_index)}."


class MtpCheckpointModel(nn.Module):
    """The MTP layer under its checkpoint name, for the body's collectors.

    ``named_modules()`` yields ``model.language_model.layers.<N>.*``, the
    names the census, the capture and the export use for this layer. So the
    profile declares its packed experts (``profile_declared_packed_expert_projections``)
    exactly as it declares a body MoE layer's, and the campaign's collector
    runs on it unchanged. The call is the layer's own forward.
    """

    __module__ = "prismaquant.glm_mtp"

    def __init__(self, layer: Glm5NextMtpLayer):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleDict({str(layer.layer_idx): layer})
        self.config = layer.config
        self._layer_key = str(layer.layer_idx)

    @property
    def layer(self) -> Glm5NextMtpLayer:
        return self.model.language_model.layers[self._layer_key]

    def forward(self, inputs_embeds, previous_hidden, positions):
        return self.layer(inputs_embeds, previous_hidden, positions)


def mtp_source_scope(name, model_path):
    """Build the source scope for the GLM checkpoint's draft layer."""

    initialize_model_runtime()
    if name != "mtp":
        return None
    from transformers import AutoConfig

    from .model_profiles.source_scope import SourceScope

    text_config = AutoConfig.from_pretrained(str(model_path), trust_remote_code=False).text_config
    index = mtp_layer_index(text_config)
    prefix = mtp_checkpoint_prefix(index)

    def live_name(key: str):
        return key if key.startswith(prefix) else None

    def build_skeleton(attn_implementation):
        config = copy.deepcopy(text_config)
        config._attn_implementation = attn_implementation
        return MtpCheckpointModel(mtp_layer_skeleton(config))

    return SourceScope(
        name="mtp", layers=(index,), num_layers=index + 1,
        layers_prefix=prefix[:-len(f"{index}.")],
        load_contract_schema=MTP_LAYER_INITIALIZATION_SCHEMA,
        live_name=live_name, build_skeleton=build_skeleton)
