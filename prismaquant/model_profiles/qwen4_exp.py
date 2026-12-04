"""Qwen4 Exp and Qwen4 MoE share the text decoder and checkpoint layout."""
from __future__ import annotations

from .base import ModelProfile


class Qwen4ExpProfile(ModelProfile):
    priority = 200

    @property
    def name(self) -> str:
        return "qwen4_exp"

    @classmethod
    def matches(cls, model_type: str, architectures: list[str]) -> bool:
        return cls.claims_by_name(
            model_type, architectures,
            frozenset(("qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text")),
            ("Qwen4Exp", "Qwen4Moe"),
        )

    def vllm_architecture_class(self) -> str | None:
        """None — no vLLM class exists for ``Qwen4Exp*``.

        Returning a name here would make `base.py`'s auto-derivation import a
        class that does not exist and, worse, would encode an unattested claim
        about vLLM's fused/packed mapping. The fused-sibling groups and packed
        expert layout are declared manually in the spec instead, read from HF
        modelling code.
        """
        return None

    # ------------------------------------------------------------
    # MTP
    # ------------------------------------------------------------
    def has_mtp(self) -> bool:
        """False for now — transformers ships no MTP module for this arch.

        The checkpoint *does* carry a full sidecar under ``mtp.`` (see
        `mtp_source_prefix`), but `Qwen4ExpForCausalLM` drops it on load
        (``_keys_to_ignore_on_load_unexpected = [r"^mtp.*", r"^model.visual.*"]``,
        modeling_qwen4_exp.py:1535) and no reference forward exists in HF or
        vLLM. Qwen3.5's `build_mtp_module()` could be written because its MTP
        block is an ordinary decoder layer assembled from HF primitives; a
        qwen4_exp replica would have to re-implement the hyper-connection
        decoder, the QSA indexer and the fused-expert MoE block from scratch —
        that is a reimplementation, not scaffolding, and it would be unattested.

        TODO(qwen4_exp-mtp): flip to True and implement `build_mtp_module()`
        once a reference MTP forward exists (HF module or vLLM class). The
        sidecar's inventory is recorded in the recon memo; the generic,
        index-driven `read_mtp_source_state_dict()` inherited from base already
        works against the ``mtp.`` prefix.
        """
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
