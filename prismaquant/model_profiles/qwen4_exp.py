"""Qwen4 Exp and Qwen4 MoE share the text decoder and checkpoint layout."""
from __future__ import annotations

import re

from .base import ModelProfile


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
    def has_mtp(self) -> bool:
        """Both checkpoints carry separate MTP weights. The native HF causal
        models load the text decoder. A probe must construct the draft block separately."""
        return False

    def mtp_source_prefix(self) -> str | None:
        """``"mtp."`` — the sidecar's source-key namespace.

        Index keys: ``mtp.fc_embedding.weight``, ``mtp.fc_hidden.weight``,
        ``mtp.pre_fc_norm_embedding.weight``, ``mtp.pre_fc_norm_hidden.weight``,
        ``mtp.hyper_connection_mixer.*``, ``mtp.layers.0.*``.

        Note the divergence from Qwen3.5/3.6, which store a single ``mtp.fc``:
        this family has **two** projection Linears (``fc_embedding`` and
        ``fc_hidden``), declared in the spec's `mtp_extra_linear_names`.

        Declared even though `has_mtp()` is False, so the walk's MTP exclusion
        rule and the source-passthrough prefix both resolve correctly and the
        sidecar's bytes are never silently folded into the quantizable body.
        """
        return "mtp."

    # ------------------------------------------------------------
    # Discovery-walk claims
    # ------------------------------------------------------------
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
