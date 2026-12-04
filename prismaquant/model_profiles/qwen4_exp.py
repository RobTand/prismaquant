"""Qwen4 Exp and Qwen4 MoE share the text decoder and checkpoint layout."""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import re

from torch import nn

from .base import ModelProfile, _read_config_value
from .qwen3_5 import Qwen3_5Profile


class Qwen4ExpProfile(ModelProfile):
    priority = 200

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

    def expand_hidden_for_layers(self, hidden, base_model):
        return hidden.repeat(1, 1, base_model.config.hc_count)

    def collapse_hidden_after_layers(self, hidden, base_model):
        return base_model.hyper_connection_mixer(hidden)

    def head_resident_extra_prefixes(self, root):
        return [name + "." for name, _ in root.named_modules()
                if name.rsplit(".", 1)[-1] == "hyper_connection_mixer"]

    def extra_layer_kwargs(self, *, input_ids=None):
        return {"ple_input_ids": input_ids}

    def bind_row_embeddings(self, model, weight_shard, weight_ckpt, device, dtype, *, source_authentication):
        from ..row_embedding import RowEmbedding
        from ..staged_tier_policy import policy_is_active

        tables = [(name, module) for name, module in model.named_modules()
                  if name.endswith(".ple.ple_embedding.ngram_embedding") and isinstance(module, nn.Embedding)]
        if not tables:
            return frozenset()
        if source_authentication is not None or policy_is_active():
            raise ValueError("Qwen4 embedding row reads require a file-backed checkpoint outside a sealed source window")
        directory = os.environ.get("PRISMAQUANT_NGRAM_DIR")
        external = json.loads((Path(directory) / "ngram.index.json").read_text())["weight_map"] if directory else {}
        count = _read_config_value(self._declared_config, "split_ngram_parts")
        excluded = set()
        for table, embedding in tables:
            names = [table + ".weight"] if table + ".weight" in weight_shard else [
                f"{table}.shard_{i}.weight" for i in range(count)]
            if set(names) != {key for key in weight_shard if key.startswith(table + ".")}:
                raise ValueError(f"incomplete or extra embedding shards for {table}")
            parts = []
            for key in names:
                name = weight_ckpt.pop(key)
                path = weight_shard.pop(key)
                excluded.add(path)
                if directory:
                    filename = external[name]
                    if Path(filename).name != filename or not filename.endswith(".safetensors"):
                        raise ValueError(f"invalid embedding filename for {name}")
                    path = Path(directory) / filename
                parts.append((path, name))
            model.set_submodule(table, RowEmbedding(embedding.weight.shape, parts, device=device, dtype=dtype))
        return frozenset(excluded)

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
        from transformers.masking_utils import create_compression_mask

        embed = self.fc_embedding(self.pre_fc_norm_embedding(inputs_embeds))
        branches = self.pre_fc_norm_hidden(body_hidden_states).unflatten(-1, (self.config.hc_count, -1))
        hidden = (self.fc_hidden(branches) + embed.unsqueeze(-2)).flatten(-2)
        positions = position_ids.unsqueeze(0).expand(3, -1, -1)
        hidden = self.layers[0](hidden, position_embeddings=self.rotary_emb(embed, positions),
                                attention_mask=create_compression_mask(self.config, embed, None))
        return self.hyper_connection_mixer(hidden)
