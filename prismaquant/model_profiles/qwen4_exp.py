"""Qwen4 Exp and Qwen4 MoE share the text decoder and checkpoint layout."""
from __future__ import annotations

from copy import deepcopy
import inspect
import re

import torch
from torch import nn

from .base import ModelProfile, _read_config_value
from .qwen3_5 import Qwen3_5Profile


LOOP_PARAMETERS = ("hidden_states", "q", "raw_keys", "full_cos", "full_sin", "attention_mask")


def _is_key_selection_loop(loop):
    """Whether ``loop`` takes exactly the six loop arguments by position or by keyword, with no default."""
    try:
        parameters = [p for p in inspect.signature(loop).parameters.values() if p.kind is not p.VAR_KEYWORD]
    except (TypeError, ValueError):
        return False
    return (tuple(p.name for p in parameters) == LOOP_PARAMETERS
            and all(p.kind is p.POSITIONAL_OR_KEYWORD and p.default is p.empty for p in parameters))


def select_visible_keys(model):
    """Give each QSA indexer its key selection without the per-query loop where the loop changes nothing, bit for bit.

    The loop keeps ``token_budget // compress_ratio`` blocks of visible keys and the tail of each query. A query that
    sees at most ``token_budget`` keys keeps all of them: the selection is the visible mask, and no score has an effect.
    All other calls run the model's own loop: a longer key axis, a mask that is not the 4D mask of this batch, and a
    16-bit default float dtype (the loop joins its key indices through that dtype, which rounds them).
    Only an indexer with the loop in ``_select_tokens``, with these parameters and a consistent budget, is changed.
    Each parameter must be positional-or-keyword with no default, because the replacement passes all six by position.
    """
    def without_loop(loop, budget):
        def select(hidden_states, q, raw_keys, full_cos, full_sin, attention_mask, **kwargs):
            mask = attention_mask
            if (torch.get_default_dtype() in (torch.float32, torch.float64) and isinstance(mask, torch.Tensor)
                    and mask.ndim == 4 and mask.shape[1] >= 1 and mask.shape[-1] <= budget
                    and (mask.shape[0], mask.shape[2]) == tuple(hidden_states.shape[:2])):
                first = mask[:, :1]
                return first.clone() if first.dtype == torch.bool else first == 0
            return loop(hidden_states, q, raw_keys, full_cos, full_sin, attention_mask, **kwargs)
        select.loop = loop
        return select

    for indexer in model.modules():
        loop = getattr(indexer, "_select_tokens", None)
        budget, ratio = getattr(indexer, "token_budget", None), getattr(indexer, "compress_ratio", None)
        if (type(indexer).__name__.endswith("TextQSAIndexer") and callable(loop) and not hasattr(loop, "loop")
                and type(budget) is int and type(ratio) is int and ratio > 0
                and getattr(indexer, "block_topk", None) == budget // ratio and _is_key_selection_loop(loop)):
            indexer._select_tokens = without_loop(loop, budget)


class Qwen4ExpProfile(ModelProfile):
    priority = 200
    trust_remote_code = False
    file_backed_embedding = ".ple.ple_embedding.ngram_embedding"

    @property
    def name(self) -> str:
        return "qwen4_exp"

    @classmethod
    def matches(cls, model_type: str, architectures: list[str]) -> bool:
        return cls.claims_by_name(
            (model_type or "").lower(), architectures,
            frozenset(("qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text")),
            ("Qwen4Exp", "Qwen4Moe"),
        )

    rotary_position_ids = Qwen3_5Profile.rotary_position_ids

    def prepare_teacher_model(self, model):
        select_visible_keys(model)

    def expand_hidden_for_layers(self, hidden, base_model):
        return hidden.repeat(1, 1, base_model.config.hc_count)

    def collapse_hidden_after_layers(self, hidden, base_model):
        return base_model.hyper_connection_mixer(hidden)

    def head_resident_extra_prefixes(self, root):
        return [name + "." for name, _ in root.named_modules()
                if name.rsplit(".", 1)[-1] == "hyper_connection_mixer"]

    def extra_layer_kwargs(self, *, input_ids=None):
        return {"ple_input_ids": input_ids}

    def embedding_shards(self):
        count = _read_config_value(self._declared_config, "split_ngram_parts")
        return tuple(f"shard_{i}.weight" for i in range(count or 0))

    def to_vllm_internal_name(self, checkpoint_name):
        name = super().to_vllm_internal_name(checkpoint_name)
        return re.sub(r"((?:attn|mlp)_hyper_connection)\.(?:input_mix_weight_down|block_inject_weight)$",
                      r"\1.input_mix_weight_down_block_inject", name)

    def vllm_architecture_class(self) -> str | None:
        """The Qwen4 family has no qualified serving class in this profile."""
        return None

    # ------------------------------------------------------------
    # MTP
    # ------------------------------------------------------------
    def has_mtp(self):
        return self._declared_model_type in {"qwen4_moe", "qwen4_moe_text"}

    def mtp_body_hidden(self, residual, head_input):
        return residual

    def build_mtp_module(self, text_config):
        if self.has_mtp():
            return Qwen4MoeMtp(text_config.get_text_config())
        return None

    def walk_claim_rules(self, *, include_visual: bool = False):
        from ..walk_claims import ClaimRule

        rules = [
            ClaimRule("pin", "Keep the MoE router at source precision.",
                      module_class=family + "TextTopKRouter")
            for family in ("Qwen4Exp", "Qwen4Moe")
        ]
        rules.extend(
            ClaimRule("decide", "Price the packed expert projections.", module_class=name)
            for name in self.packed_expert_module_class_names()
        )
        rules.append(ClaimRule("pin", "Keep depthwise convolution kernels at source precision.",
                               name_regex=r"(?:^|\.)conv1d\.weight$"))
        return rules + super().walk_claim_rules(include_visual=include_visual)

class Qwen4MoeMtp(nn.Module):
    """One teacher-forced draft step, using the checkpoint's shared hidden projection."""

    def __init__(self, config):
        super().__init__()
        from transformers.models.qwen4_moe import modeling_qwen4_moe as qwen

        config = deepcopy(config)
        draft = config.mtp
        if (draft["num_hidden_layers"] != 1 or draft["layer_types"] != ["full_attention"]
                or draft.get("mtp_use_hidden_state_from_layer") is not None):
            raise ValueError("Qwen4 MTP requires one indexed layer and the final body residual")
        config.num_hidden_layers = 1
        config.layer_types = ["indexed_attention"]
        config.ple_layer_ids = []
        config.rope_parameters["rope_theta"] = draft["rope_theta"]
        self.config = config
        h = config.hidden_size
        self.pre_fc_norm_embedding = qwen.Qwen4MoeTextRMSNorm(h, eps=config.rms_norm_eps)
        self.pre_fc_norm_hidden = qwen.Qwen4MoeTextRMSNorm(h * config.hc_count, eps=config.rms_norm_eps)
        self.fc_embedding = nn.Linear(h, h, bias=False)
        self.fc_hidden = nn.Linear(h, h, bias=False)
        self.layers = nn.ModuleList([qwen.Qwen4MoeTextDecoderLayer(config, 0)])
        self.rotary_emb = qwen.Qwen4MoeTextRotaryEmbedding(config)
        self.hyper_connection_mixer = qwen.Qwen4MoeTextGatedResidual(config, use_combine=False)

    def forward(self, inputs_embeds, body_hidden_states, position_ids, **kwargs):
        import inspect
        from transformers.masking_utils import create_causal_mask

        embed = self.fc_embedding(self.pre_fc_norm_embedding(inputs_embeds))
        branches = self.pre_fc_norm_hidden(body_hidden_states).unflatten(-1, (self.config.hc_count, -1))
        hidden = (self.fc_hidden(branches) + embed.unsqueeze(-2)).flatten(-2)
        positions = position_ids.unsqueeze(0).expand(3, -1, -1)
        cache_key = "cache" if "cache" in inspect.signature(create_causal_mask).parameters else "past_key_values"
        mask = create_causal_mask(
            config=self.config,
            inputs_embeds=embed,
            attention_mask=None,
            position_ids=position_ids,
            allow_is_causal_skip=False,
            **{cache_key: None},
        )
        hidden = self.layers[0](hidden, position_embeddings=self.rotary_emb(embed, positions),
                                attention_mask=mask)
        return self.hyper_connection_mixer(hidden)
