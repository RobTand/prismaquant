"""Distill the MTP sidecar of a Tessera checkpoint against its own frozen body on on-policy token rows."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from pkgutil import resolve_name
from typing import NamedTuple

import torch
from torch import Tensor, nn

from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from .mtp_draft import mtp_draft_hidden
from .pact_campaign_io import loader_inventory, read_tensors
from .pact_checkpoint_files import loader_json
from .pact_qad import (CONFIG, QadConfig, QadResult, QadSample, TopKTail, TrainableFilter, _measure_qad,
                       publish_qad, run_qad, stable_log_softmax)
from .pact_qad_diag_sv import CHECK, load_diag_sv_codec, require

SCHEMA = "prismaquant.pact_qad_mtp.receipt.v1"


@dataclass(frozen=True)
class MtpQadConfig(QadConfig):
    """teacher_top_k=None keeps the full body distribution. A count keeps that many tokens and one tail category."""
    teacher_top_k: int | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.teacher_top_k is not None:
            CHECK.integer(self.teacher_top_k, where="teacher_top_k", minimum=1)


@dataclass(frozen=True)
class MtpQadResult(QadResult):
    """Agreement is the greedy top-1 match rate. Acceptance is the mean of sum_v min(p_body(v), p_draft(v)).

    Both use metrics_temperature. With a top-k target, the tail category makes acceptance an upper bound."""
    train_agree_before: float | None = None
    eval_agree_before: float | None = None
    train_accept_before: float | None = None
    eval_accept_before: float | None = None
    train_agree_after: float | None = None
    eval_agree_after: float | None = None
    train_accept_after: float | None = None
    eval_accept_after: float | None = None
    accept_is_topk_upper_bound: bool | None = None
    metrics_temperature: float | None = None


@dataclass(frozen=True)
class MtpWindow:
    """Token rows x_0..x_{L-1}. valid_mask[:, s] scores body logit s, which predicts x_{s+1}.

    completion_mask[:, s] marks a sampled token x_s. Draft position t predicts x_{t+2}."""
    sample_id: str
    input_ids: Tensor
    valid_mask: Tensor | None = None
    completion_mask: Tensor | None = None

    def __post_init__(self):
        ids = self.input_ids
        require(ids.ndim == 2 and ids.size(1) > 2 and ids.dtype in (torch.int32, torch.int64),
                "MTP windows need [batch, length > 2] integer token IDs")
        for name, width in (("valid_mask", ids.size(1) - 1), ("completion_mask", ids.size(1))):
            mask = getattr(self, name)
            require(mask is None or mask.dtype == torch.bool and mask.shape == (ids.size(0), width), f"invalid {name}")
        require(self.draft_mask is None or self.draft_mask.any(dim=1).all(), "empty MTP token mask")

    @property
    def draft_mask(self):
        mask = None if self.valid_mask is None else self.valid_mask[:, 1:]
        if self.completion_mask is not None:
            mask = self.completion_mask[:, 2:] if mask is None else mask & self.completion_mask[:, 2:]
        return mask


class DraftInputs(NamedTuple):
    """Body states for positions 0..L-3 and the tokens x_1..x_{L-2} that follow them."""
    body_hidden: Tensor
    next_ids: Tensor

    def to(self, device):
        return DraftInputs(self.body_hidden.to(device), self.next_ids.to(device))


class MtpDraft(nn.Module):
    """Hold the student's MTP under its checkpoint name, with the frozen embedding and head it shares."""

    def __init__(self, model, prefix):
        from .layer_streaming import _get_layer_list

        super().__init__()
        body, _ = _get_layer_list(model)
        self.path = prefix.removesuffix(".")
        owner = self
        *parents, leaf = self.path.split(".")
        for name in parents:
            owner.add_module(name, nn.Module())
            owner = getattr(owner, name)
        owner.add_module(leaf, model.get_submodule(self.path))
        self.embed_tokens, self.lm_head, self.config = body.embed_tokens, model.lm_head, getattr(model, "config", None)
        if (rotary := getattr(body, "rotary_emb", None)) is not None:
            self.rotary_emb = rotary
        enable = getattr(self.get_submodule(self.path), "gradient_checkpointing_enable", None)
        if callable(enable):
            self.gradient_checkpointing_enable = enable

    def forward(self, inputs):
        batch, length = inputs.next_ids.shape
        embeds = self.embed_tokens(inputs.next_ids)
        positions = torch.arange(length, device=embeds.device).expand(batch, -1)
        mtp = self.get_submodule(self.path)
        return self.lm_head(mtp_draft_hidden(mtp, self, self, embeds, inputs.body_hidden, positions))


def mtp_prefix(profile):
    require(profile.has_mtp(), f"profile {profile.name} has no MTP sidecar")
    prefix = profile.mtp_source_prefix()
    require(isinstance(prefix, str) and len(prefix) > 1 and prefix.endswith("."),
            f"profile {profile.name} has no MTP source prefix")
    return prefix


def attach_mtp(model, profile, prefix):
    """Register the profile's MTP module at its checkpoint prefix before the student loads."""
    config = getattr(model, "config", None)
    mtp = profile.build_mtp_module(getattr(config, "text_config", config))
    require(isinstance(mtp, nn.Module), f"profile {profile.name} builds no MTP module")
    parent, _, leaf = prefix.removesuffix(".").rpartition(".")
    owner = model.get_submodule(parent)
    require(not hasattr(owner, leaf), f"the body already has {prefix}")
    owner.add_module(leaf, mtp)


@torch.no_grad()
def draft_sample(model, profile, window, config):
    """Run the frozen body once on x_0..x_{L-2}. Keep the MTP inputs and body logits 1..L-2 on the CPU."""
    from .layer_streaming import _get_layer_list

    _, layers = _get_layer_list(model)
    seen = defaultdict(list)
    model.eval()
    with (layers[-1].register_forward_hook(
              lambda _m, _a, out: seen["residual"].append(out[0] if isinstance(out, tuple) else out)),
          model.lm_head.register_forward_pre_hook(
              lambda _m, args, kwargs: seen["head"].append(args[0] if args else next(iter(kwargs.values()))),
              with_kwargs=True)):
        out = model(input_ids=window.input_ids[:, :-1].to(next(model.parameters()).device), use_cache=False)
    require(len(seen["residual"]) == len(seen["head"]) == 1, "the body must call its last layer and head once")
    logits = getattr(out, "logits", out)
    hidden = profile.mtp_body_hidden(seen["residual"][0], seen["head"][0])
    rows, length = window.input_ids.shape
    require(hidden.shape[:2] == logits.shape[:2] == (rows, length - 1), "body states must cover every input position")
    logits = logits[:, 1:]
    if config.teacher_top_k is None:
        target = logits.float().cpu()
    else:
        require(config.teacher_top_k < logits.size(-1), "teacher_top_k must be smaller than the vocabulary")
        # On the body's device, each float64 chunk takes at most the bytes of the resident logits.
        # Compute log-softmax in float64 and sum omitted mass directly with masked logsumexp to avoid
        # FP32 1 - sum(p) tail cancellation, and record the lowest-index greedy token before topk.
        width = max(1, logits.size(1) * logits.element_size() // 8)
        parts = []
        for part in logits.split(width, 1):
            best = part.argmax(-1)
            log_p = stable_log_softmax(part.to(torch.float64, copy=True).div_(config.temperature))
            top, idx = log_p.topk(config.teacher_top_k, dim=-1)
            tail = log_p.scatter_(-1, idx, -torch.inf).logsumexp(-1).exp()
            parts.append((top.float(), idx, tail.float(), best))
        top, indices, tail, greedy = (torch.cat(column, 1).cpu() for column in zip(*parts))
        target = TopKTail(indices, top, tail, config.temperature, greedy_ids=greedy)
    inputs = DraftInputs(hidden[:, :-1].cpu(), window.input_ids[:, 1:-1].long())
    return QadSample(window.sample_id, inputs, target, window.draft_mask)


def draft_agreement(logits, target, *, temperature=1., mask=None):
    """Per-position greedy top-1 agreement and sum_v min(p_target(v), p_draft(v)) at one temperature."""
    device = logits.device

    def valid(value):
        value = value.to(device)
        return value if mask is None else value[mask.to(device)]

    draft_logits = valid(logits)
    draft_best = draft_logits.argmax(-1)
    log_draft = (draft_logits.float() / temperature).log_softmax(-1)
    if isinstance(target, TopKTail):
        indices, log_top = valid(target.indices), valid(target.log_probs).float()
        if target.greedy_ids is not None:
            best = valid(target.greedy_ids)
        else:
            peak = log_top.amax(-1, keepdim=True)
            best = torch.where(log_top == peak, indices, log_draft.size(-1)).amin(-1)
        log_kept = log_draft.gather(-1, indices)
        draft_tail = log_draft.scatter_(-1, indices, -torch.inf).logsumexp(-1).exp()
        accept = torch.minimum(log_top, log_kept).exp().sum(-1) + torch.minimum(
            valid(target.tail_mass).float(), draft_tail)
    else:
        target_logits = valid(target)
        best = target_logits.argmax(-1)
        log_target = (target_logits.float() / temperature).log_softmax(-1)
        accept = torch.minimum(log_target, log_draft).exp().sum(-1)
    return draft_best == best, accept


class _Agreement:
    """Sum agreement and acceptance per split and per measurement of each window."""

    def __init__(self, held_out, temperature):
        self.held_out, self.temperature = {w.sample_id for w in held_out}, temperature
        self.passes, self.sums = Counter(), defaultdict(lambda: torch.zeros(3, dtype=torch.float64))

    def __call__(self, sample, logits, target):
        key = sample.sample_id in self.held_out, self.passes[sample.sample_id]
        self.passes[sample.sample_id] += 1
        agree, accept = draft_agreement(logits, target, temperature=self.temperature, mask=sample.mask)
        self.sums[key] += torch.tensor([float(agree.sum()), float(accept.double().sum()), agree.numel()])

    def rates(self, measurement, suffix):
        out = {}
        for held, split in ((False, "train"), (True, "eval")):
            agree, accept, tokens = self.sums[held, measurement].tolist()
            require(tokens > 0, f"no scored {split} positions in measurement {measurement}")
            out |= {f"{split}_agree_{suffix}": agree / tokens, f"{split}_accept_{suffix}": accept / tokens}
        return out


def _require_disjoint(train, held_out):
    ids = [CHECK.string(w.sample_id, where="sample ID") for split in (train, held_out) for w in split]
    require(train and held_out and len(set(ids)) == len(ids), "empty split or overlapping sample IDs")


def _fit_mtp(model, profile, train, held_out, config, **options):
    prefix = mtp_prefix(profile)
    controller = options.get("diag_sv_controller")
    if controller is not None and controller.slots:
        require(config.tune_diag_sv, "diag_sv_controller requires tune_diag_sv=True")
        for slot in controller.slots:
            require(
                slot.owner.startswith(prefix)
                and slot.wire_key.startswith(prefix)
                and slot.param_key.startswith(prefix),
                f"DIAG_SV slot {slot.param_key!r} is outside {prefix}",
            )
    _require_disjoint(train, held_out)
    draft = MtpDraft(model, prefix)
    splits = [[draft_sample(model, profile, window, config) for window in split] for split in (train, held_out)]
    agreement = _Agreement(held_out, config.temperature)
    result = run_qad(draft, *splits, config, parameter_prefixes=(prefix,), observe=agreement, **options)
    result = MtpQadResult(**asdict(result), **agreement.rates(0, "before"), **agreement.rates(1, "after"),
                          accept_is_topk_upper_bound=config.teacher_top_k is not None,
                          metrics_temperature=config.temperature)
    device = next(draft.parameters()).device

    def measure_again():
        train_kl, eval_kl = (_measure_qad(draft, split, config, device, {result.kl_mode}, agreement) for split in splits)
        return dict(train_kl_after=train_kl, eval_kl_after=eval_kl, **agreement.rates(2, "after"))

    return result, measure_again


def run_mtp_qad(model, profile, train, held_out, config=MtpQadConfig(), *, retained=None, diag_sv_controller=None,
                trainable_filter: TrainableFilter | None = None) -> MtpQadResult:
    """Fit the MTP module at the profile prefix in place. Only parameters under the prefix can train."""
    return _fit_mtp(model, profile, train, held_out, config, retained=retained,
                    diag_sv_controller=diag_sv_controller, trainable_filter=trainable_filter)[0]


def read_split(root):
    """Bind one on-policy split (write_trace layout) to its manifest. Each token row becomes one window.

    ids.safetensors holds input_ids and the optional boolean completion_mask and valid_mask."""
    from .on_policy_verify import bind_ids

    root = Path(root)
    raw = (root / "manifest.json").read_bytes()
    doc = loader_json(raw)
    pin = dict(path="ids.safetensors", sha256=CHECK.sha256(doc.get("ids_file_sha256"), where="ids_file_sha256"))
    ids, valid, completion = map(read_tensors(root, pin).get, ("input_ids", "valid_mask", "completion_mask"))
    require(ids is not None, "ids.safetensors has no input_ids")
    require(ids.ndim == 2 and ids.size(1) > 2, "MTP windows need [batch, length > 2] integer token IDs")
    require(valid is None or valid.dtype == torch.bool and valid.shape == (ids.size(0), ids.size(1) - 1),
            "invalid valid_mask")
    require(completion is None or completion.dtype == torch.bool and completion.shape == ids.shape,
            "invalid completion_mask")
    bind_ids(doc, ids, completion_mask=completion)

    def rows(mask, i):
        return None if mask is None else mask[i:i+1]

    return [MtpWindow(key, ids[i:i+1], rows(valid, i), rows(completion, i))
            for i, key in enumerate(doc["row_sha256"])], bytes_sha256hex(raw)


def distill_mtp_checkpoint(checkpoint, output, train, held_out, config=MtpQadConfig(), *, profile=None,
                           model_factory=None, device="cpu", diag_sv_codec=None,
                           trainable_filter: TrainableFilter | None = None):
    """Publish a new checkpoint only after the held-out draft KL decreases and every body tensor stays identical."""
    codec_fns = (diag_sv_codec or load_diag_sv_codec()) if config.tune_diag_sv else None
    source = Path(checkpoint).resolve(strict=True)
    if profile is None:
        from .model_profiles.registry import detect_profile
        profile = detect_profile(str(source), config=loader_json((source / CONFIG).read_bytes()))
    prefix = mtp_prefix(profile)
    require(any(key.startswith(prefix) for key in loader_inventory(source)), f"checkpoint has no {prefix} tensors")
    (train_rows, train_sha), (eval_rows, eval_sha) = map(read_split, (train, held_out))
    _require_disjoint(train_rows, eval_rows)

    def fit(model, retained, controller):
        return _fit_mtp(model, profile, train_rows, eval_rows, config, retained=retained,
                        diag_sv_controller=controller, trainable_filter=trainable_filter)

    def map_name(key):
        return key if key.startswith(prefix) else profile.checkpoint_to_live_name(key, multimodal=False)

    return publish_qad(source, output, config, fit, schema=SCHEMA, codec_fns=codec_fns, model_factory=model_factory,
                       device=device, extend=partial(attach_mtp, profile=profile, prefix=prefix), scope=prefix,
                       map_name=map_name if model_factory is None else None, mtp_source_prefix=prefix,
                       train_index_sha256=train_sha, eval_index_sha256=eval_sha)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--train", required=True, type=Path, help="On-policy split: manifest.json and ids.safetensors")
    parser.add_argument("--held-out", required=True, type=Path, help="Disjoint on-policy split")
    parser.add_argument("--model-factory", type=resolve_name, help="Trusted module:callable(config) for the body")
    parser.add_argument("--device", default="cpu")
    for key, value in asdict(MtpQadConfig()).items():
        kind = int if key == "teacher_top_k" else float if value is None else type(value)
        options = dict(action=argparse.BooleanOptionalAction) if kind is bool else dict(type=kind)
        parser.add_argument("--" + key.replace("_", "-"), default=value, **options)
    args = vars(parser.parse_args(argv))
    config = MtpQadConfig(**{key: args.pop(key) for key in asdict(MtpQadConfig())})
    print(codec.text(distill_mtp_checkpoint(**args, config=config)))


if __name__ == "__main__":
    main()
