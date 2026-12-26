"""Stage 4 scale fitting and atomic URTQ1 checkpoint publication.

A stage spec names src_dir and optional config, modes and calibration maps.
Each calibration file supplies inputs, teacher_logits, eval_inputs and
eval_teacher_logits. Production files also supply token_ids and eval_token_ids.
Each split can supply a prompt mask and prompt logits.
The stage selects each hidden leaf by held-out relative output error.
Only the output head and prompt-masked fits use logit KL by default.
A norm_key and eps specify an RMSNorm before that leaf. Without calibration
the stage only changes activation declarations.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
import shutil
import stat
from tempfile import TemporaryDirectory

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import load, load_file
from torch import nn

from . import pqx_qad as qad, pqx_spec, urtq_spec
from .contract_checks import Contract
from .cost_stage_checkpoint import atomic_write_json
from .digests import DIRECT_ASCII_STRICT, bytes_sha256digest, bytes_sha256hex, file_sha256hex, indent2_json_file_bytes
from .pact_scale_projection import TRUST_REGION
from .pqx_a8_fake_quant import ACT_MODES, A8UrtqLinear, is_a16_only_leaf
from .pqx_checkpoint import (
    checkpoint_entries, fsync_dir, fsync_file, read_checkpoint_headers, read_checkpoint_sums, refresh_checkpoint_sums,
)
from .pqx_checkpoint_stage import staged_checkpoint
from .trace_disjointness import require_disjoint_rows

SCHEMA = "prismaquant.pqx_svhqad_v2.v1"
RECEIPT = "prismaquant.pqx_svhqad_v2_receipt.v1"
WIRE_ACT_MODES = (*ACT_MODES, "nvfp4", "iu4")
LOSS_MODES = ("auto", "kl", "rel_mse")
PRODUCTION_MIN_FIT_ROWS = 1024
PRODUCTION_MIN_EVAL_ROWS = 1024
_FLOAT_DTYPES = {"F16", "BF16", "F32", "F64"}
_check = Contract(prefix="SVH-QAD: ")
_need = _check.require


@dataclass(frozen=True)
class SvhQadV2Config:
    lr: float = 1e-3
    weight_decay: float = 1e-3
    steps: int = 100
    warmup_steps: int = 10
    grad_clip: float = 1.
    a8_aware: bool = True
    a8_mode: str = "fp8_e4m3"
    preserve_existing_modes: bool = False
    fp16_ste: bool = True
    norm_mode: str = "freeze"
    lr_norms: float = 2e-4
    loss_mode: str = "auto"
    min_eval_rel_improvement: float = 1e-4
    min_fit_rows: int = PRODUCTION_MIN_FIT_ROWS
    min_eval_rows: int = PRODUCTION_MIN_EVAL_ROWS
    max_prompt_kl_drift: float = .01
    max_loss_ratio: float = 2.
    divergence_patience: int = 3
    seed: int = 0

    def __post_init__(self):
        for field in ("steps", "warmup_steps", "divergence_patience", "seed", "min_fit_rows", "min_eval_rows"):
            _check.integer(getattr(self, field), where=field, minimum=int(field not in ("warmup_steps", "seed")))
        for field in ("lr", "weight_decay", "grad_clip", "lr_norms", "max_prompt_kl_drift", "max_loss_ratio",
                      "min_eval_rel_improvement"):
            x = getattr(self, field)
            _need(type(x) in (int, float) and math.isfinite(x) and x >= 0, f"invalid {field}")
        _need(min(self.lr, self.grad_clip, self.lr_norms) > 0 and self.max_loss_ratio > 1, "invalid optimizer limits")
        _need(type(self.a8_aware) is type(self.fp16_ste) is bool and self.a8_mode in ACT_MODES[1:], "invalid A8 settings")
        _need(type(self.preserve_existing_modes) is bool, "invalid preserve_existing_modes")
        _need(self.loss_mode in LOSS_MODES and self.min_eval_rel_improvement < 1, "invalid loss settings")
        _need(self.norm_mode in ("freeze", "slow"), "invalid norm_mode")

    def check_row_floors(self, production):
        _need(type(production) is bool, "invalid production flag")
        if production:
            _need(self.min_fit_rows >= PRODUCTION_MIN_FIT_ROWS and self.min_eval_rows >= PRODUCTION_MIN_EVAL_ROWS,
                  f"production requires at least {PRODUCTION_MIN_FIT_ROWS} fit and {PRODUCTION_MIN_EVAL_ROWS} eval rows")

    @property
    def default_mode(self):
        return self.a8_mode if self.a8_aware else "a16"


def _modes(names, overrides, default):
    _need(default in WIRE_ACT_MODES, f"unknown activation mode {default}")
    _check.mapping(overrides, where="modes")
    modes = {name: "a16" if is_a16_only_leaf(name) else default for name in names}
    for name, mode in overrides.items():
        _need(name in modes, f"unknown URTQ1 leaf {name}")
        _need(mode in WIRE_ACT_MODES, f"unknown activation mode {mode}")
        _need(mode == "a16" or not is_a16_only_leaf(name), f"{name} requires A16 activations")
        modes[name] = mode
    return modes


def _kl(student, teacher):
    logp = teacher.float().log_softmax(-1)
    return nn.functional.kl_div(student.float().log_softmax(-1), logp, reduction="none",
                                log_target=True).sum(-1).mean().clamp_min(0)


def _rel_mse(student, target):
    return (student.float() - target.float()).square().sum() / target.float().square().sum().clamp_min(1e-12)


def _batch(model, objective, inputs, teacher, prompt, mask, minimum, split):
    _need(isinstance(teacher, torch.Tensor) and teacher.ndim >= 2 and teacher.numel()
          and teacher.is_floating_point(), f"invalid {split} teacher logits")
    _need(isinstance(inputs, torch.Tensor) and inputs.numel() and inputs.device == teacher.device, f"invalid {split} inputs")
    rows_shape = inputs.shape[:-1] if inputs.is_floating_point() else inputs.shape
    _need(rows_shape == teacher.shape[:-1] and (inputs.is_floating_point() or inputs.dtype in (torch.int32, torch.int64)),
          f"invalid {split} input dimensions or dtype")
    inputs = inputs.detach()
    target = teacher.detach()
    _need(prompt is None or mask is not None, "prompt logits require a mask")
    if mask is not None:
        _need(isinstance(mask, torch.Tensor) and mask.dtype == torch.bool and mask.device == target.device
              and mask.shape == target.shape[:-1] and mask.any() and (~mask).any(), f"invalid {split} prompt mask")
        prompt = target if prompt is None else prompt
        _need(isinstance(prompt, torch.Tensor) and prompt.is_floating_point() and prompt.device == target.device
              and prompt.shape == target.shape, f"invalid {split} prompt logits")
        prompt, target = prompt.detach()[mask], target[~mask]
    rows = target.numel() // target.shape[-1]
    _need(rows >= minimum, f"too few {split} rows")

    def evaluate():
        result = model(inputs)
        logits = getattr(result, "logits", result)
        _need(logits.shape == teacher.shape, f"{split} teacher and student shapes differ")
        if mask is None:
            return objective(logits, target), None
        return objective(logits[~mask], target), float(_kl(logits.detach()[mask], prompt))

    return rows, evaluate


def _lr_factor(step, config):
    if step <= config.warmup_steps:
        return step / config.warmup_steps
    peak = max(1, config.warmup_steps)
    progress = (step - peak) / max(1, config.steps - peak)
    return .05 + .475 * (1 + math.cos(math.pi * progress))


def _row_hashes(rows):
    """Keep row order and multiplicity. Ignore the sign of zero."""
    rows = rows.reshape(-1, rows.shape[-1])
    raw = rows.masked_fill(rows == 0, 0).contiguous().cpu().view(torch.uint8).numpy()
    return [bytes_sha256digest(memoryview(row)) for row in raw]


def _check_token_layout(ids, shape):
    _need(len(ids) == 2 and min(ids) > 0, "invalid token_ids shape")
    _need(ids == shape[:2] if len(shape) == 3 else math.prod(ids) == math.prod(shape[:-1]),
          "token_ids do not match activation shape")


@torch.no_grad()
def _validate_calibration(inputs, teacher_logits, *, eval_inputs, eval_teacher_logits, config, production,
                          token_ids=None, eval_token_ids=None, prompt_mask=None, eval_prompt_mask=None,
                          prompt_logits=None, eval_prompt_logits=None):
    """Check both splits before any fit and again for direct optimizer calls."""
    for tensor in (inputs, eval_inputs, teacher_logits, eval_teacher_logits, prompt_logits, eval_prompt_logits):
        if tensor is not None and tensor.is_floating_point():
            _need(tensor.isfinite().all(), "non-finite calibration tensor")
    _need(inputs.device == eval_inputs.device and inputs.is_floating_point() == eval_inputs.is_floating_point(),
          "expected distinct held-out inputs of the same kind on the same device")
    floating = inputs.is_floating_point()
    _need((token_ids is None) == (eval_token_ids is None), "pair token_ids with eval_token_ids")
    if not floating:
        _need(token_ids is None, "integer inputs already supply token_ids")
        token_ids, eval_token_ids = (x.reshape(-1, x.shape[-1]) for x in (inputs, eval_inputs))
    _need(not production or token_ids is not None, "production requires token_ids and eval_token_ids")
    splits = ((inputs, token_ids, prompt_mask, config.min_fit_rows),
              (eval_inputs, eval_token_ids, eval_prompt_mask, config.min_eval_rows))
    if token_ids is not None:
        for x, ids, _, _ in splits:
            _need(isinstance(ids, torch.Tensor) and ids.dtype in (torch.int32, torch.int64), "invalid token_ids dtype")
            if floating:
                _check_token_layout(ids.shape, x.shape)
            _need((ids >= 0).all(), "invalid token_ids")
            _need(len(set(map(tuple, ids.tolist()))) == len(ids), "duplicate token sequences")
        require_disjoint_rows(token_ids, eval_token_ids)

    dtype = inputs.dtype if inputs.dtype == eval_inputs.dtype else torch.result_type(inputs, eval_inputs)
    full, scored = [], []
    for x, ids, mask, minimum in splits:
        keep = None if mask is None else ~mask.reshape(-1)
        distinct = min(2, minimum)
        if ids is not None:
            tokens = ids.reshape(-1)
            count = len(torch.unique(tokens if keep is None else tokens[keep.to(ids.device)]))
            if not floating:
                _need(count >= distinct, "collapsed scored tokens")
                continue
            distinct = max(distinct, count // 2)
        rows = _row_hashes(x.to(dtype))
        full.append(Counter(rows))
        scored.append(full[-1] if keep is None else Counter(r for r, k in zip(rows, keep.tolist(), strict=True) if k))
        _need(len(scored[-1]) >= distinct, "collapsed scored activation rows")
    if token_ids is None:
        _need(full[0].keys().isdisjoint(full[1]), "expected distinct held-out inputs with no overlapping rows")
    elif floating:
        _need(full[0] != full[1] and scored[0] != scored[1], "expected distinct held-out activation rows")


def optimize_svhqad_v2(model, inputs, teacher_logits, *, eval_inputs, eval_teacher_logits,
                        config=SvhQadV2Config(), modes=None, prompt_logits=None, prompt_mask=None,
                        eval_prompt_logits=None, eval_prompt_mask=None, token_ids=None, eval_token_ids=None,
                        production: bool = True):
    """Fit a resident student. Select the step on separate rows, including the source at step zero."""
    config.check_row_floors(production)
    layers = {}
    for path, module in model.named_modules():
        if isinstance(module, A8UrtqLinear):
            name = module.leaf_name or path
            _need(name not in layers, f"duplicate leaf {name}")
            _need(not is_a16_only_leaf(path) or is_a16_only_leaf(name), f"misnamed A16 leaf {path}")
            layers[name] = module
    _need(layers, "no URTQ1 layers")
    overrides = {} if modes is None else _check.mapping(modes, where="modes")
    if config.preserve_existing_modes:
        overrides = {**{name: layer.act_mode for name, layer in layers.items()}, **overrides}
    chosen = _modes(layers, overrides, config.default_mode)
    _need(all(mode in ACT_MODES for mode in chosen.values()), "unsupported training activation mode")
    _need(config.a8_aware or set(chosen.values()) == {"a16"}, "A8 override with A8 disabled")
    masked = prompt_mask is not None or eval_prompt_mask is not None
    loss_mode = config.loss_mode
    if loss_mode == "auto":
        hidden = len(layers) == 1 and next(iter(layers)).rsplit(".", 1)[-1] != "lm_head"
        loss_mode = "rel_mse" if hidden and not masked else "kl"
    _need(not masked or loss_mode == "kl", "prompt masks require KL")
    objective = _kl if loss_mode == "kl" else _rel_mse
    fit_rows, fit = _batch(model, objective, inputs, teacher_logits, prompt_logits, prompt_mask,
                           config.min_fit_rows, "fit")
    eval_rows, evaluate = _batch(model, objective, eval_inputs, eval_teacher_logits, eval_prompt_logits,
                                 eval_prompt_mask, config.min_eval_rows, "eval")
    _validate_calibration(inputs, teacher_logits, eval_inputs=eval_inputs, eval_teacher_logits=eval_teacher_logits,
                          config=config, production=production, token_ids=token_ids, eval_token_ids=eval_token_ids,
                          prompt_mask=prompt_mask, eval_prompt_mask=eval_prompt_mask,
                          prompt_logits=prompt_logits, eval_prompt_logits=eval_prompt_logits)
    model.eval().requires_grad_(False)
    scales, norms = [], []
    for name, layer in layers.items():
        # Step zero uses the source words. Rebalancing even unit ratios can change them.
        layer.act_mode, layer.fp16_ste = chosen[name], False
        scales.extend(layer.requires_grad_(True).parameters())
    if config.norm_mode == "slow":
        for name, mod in model.named_modules():
            if isinstance(mod, (nn.LayerNorm, nn.RMSNorm)) or name.lower().endswith("norm"):
                norms.extend(p.requires_grad_(True) for p in mod.parameters(recurse=False))
    groups = [dict(params=scales, lr=config.lr, weight_decay=config.weight_decay)]
    if norms:
        groups.append(dict(params=norms, lr=config.lr_norms, weight_decay=0.))
    optimizer = torch.optim.AdamW(groups)
    params = scales + norms

    def snapshot():
        return [p.detach().clone() for p in params]

    best, best_step, bad = snapshot(), 0, 0
    initial = initial_eval = best_eval = best_fit = None
    status = "ok"
    lo, hi = map(math.log, TRUST_REGION)
    for step in range(config.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        if step == 1:
            for layer in layers.values():
                layer.fp16_ste = config.fp16_ste
        loss, prompt_end = fit()
        with torch.no_grad():
            eval_loss, eval_prompt_end = evaluate()
        value = float(loss.detach())
        eval_val = float(eval_loss)
        if not step:
            prompt_start, eval_prompt_start = prompt_end, eval_prompt_end
        if any(end is not None and (not math.isfinite(end) or end - start > config.max_prompt_kl_drift)
               for start, end in ((prompt_start, prompt_end), (eval_prompt_start, eval_prompt_end))):
            status = "prompt_kl_drift"
            break
        if not math.isfinite(value) or not math.isfinite(eval_val):
            status = "nonfinite_loss"
            break
        if not step:
            initial = best_fit = value
            initial_eval = best_eval = eval_val
        best_fit = min(best_fit, value)
        bad = bad + 1 if value > initial * config.max_loss_ratio else 0
        if bad >= config.divergence_patience:
            status = "loss_explosion"
            break
        if eval_val < best_eval and (best_step or eval_val < initial_eval * (1 - config.min_eval_rel_improvement)):
            best, best_eval, best_step = snapshot(), eval_val, step
        if step == config.steps:
            break
        loss.backward()
        if not torch.nn.utils.clip_grad_norm_(params, config.grad_clip).isfinite():
            status = "nonfinite_gradient"
            break
        factor = _lr_factor(step + 1, config)
        for group, lr in zip(optimizer.param_groups, (config.lr, config.lr_norms)):
            group["lr"] = lr * factor
        optimizer.step()
        with torch.no_grad():
            for p in scales:
                p.clamp_(lo, hi)
    with torch.no_grad():
        for p, saved in zip(params, best):
            p.copy_(saved)
    optimizer.zero_grad(set_to_none=True)
    if not best_step:
        for layer in layers.values():
            layer.fp16_ste = False
        if status == "ok":
            status = "no_heldout_improvement"

    def finite(x):
        return x if x is not None and math.isfinite(x) else None

    return dict(production=production, guardrail_status=status, kept_source=best_step == 0,
                rolled_back=status != "ok" or best_step != step,
                loss_mode=loss_mode, steps=step, best_step=best_step, initial_loss=initial, best_fit_loss=best_fit,
                initial_eval_loss=initial_eval, best_eval_loss=best_eval, fit_rows=fit_rows, eval_rows=eval_rows,
                rows_per_param=fit_rows / sum(p.numel() for p in params),
                initial_prompt_kl=finite(prompt_start), last_prompt_kl=finite(prompt_end),
                initial_eval_prompt_kl=finite(eval_prompt_start), last_eval_prompt_kl=finite(eval_prompt_end),
                norm_parameters=sum(p.numel() for p in norms), activation_modes=chosen)


def declare_a8_activation_modes(tensor_storage, must_understand, modes):
    """Replace the complete URTQ1 assignment in place. A16 has no wire annotation."""
    names = {name for name, meta in tensor_storage.items() if meta.get("quant_format") == "urtq1"}
    _need(names and names == modes.keys(), "assignment must cover exactly the URTQ1 leaves")
    _need(isinstance(must_understand, (list, tuple)) and all(type(t) is str for t in must_understand),
          "invalid must_understand")
    for name, mode in _modes(names, modes, "a16").items():
        meta = tensor_storage[name]
        meta.pop("activation_bits", None)
        meta.pop("activation_format", None)
        if mode != "a16":
            meta["activation_format"] = mode
    token = urtq_spec.URTQ1_ACTIVATION_TOKEN
    tokens = set(must_understand) - {token, "per_leaf_activation_precision"}
    if any(m.get("activation_bits", 16) < 16 or m.get("activation_format") not in (None, "bf16", "fp16")
           for m in tensor_storage.values()):
        tokens.add(token)
    return sorted(tokens)


def _headers(root):
    entries = checkpoint_entries(root)
    return *read_checkpoint_headers(root)[:2], entries


def verify_zero_resident_delta(src_dir, dst_dir):
    """Check tensor payload geometry. This check has no access to a live serving allocator."""
    def inventory(root):
        shards, _, entries = _headers(Path(root))
        nested = {name: info.st_size for name, info in entries.items()
                  if "/" in name and name.endswith(".safetensors") and stat.S_ISREG(info.st_mode)}
        tensors = {key: (d["shape"], d["dtype"]) for shard in shards.values() for key, d in shard["tensors"].items()}
        return tensors, sum(shard["data_size"] for shard in shards.values()), nested

    old, before, nested = inventory(src_dir)
    new, after, current = inventory(dst_dir)
    _need(nested == current, "nested safetensors inventory or size changed")
    _need(old.keys() == new.keys(), f"tensor keys differ: {sorted(old.keys() ^ new.keys())[:3]}")
    for key in old:
        _need(old[key] == new[key], f"tensor shape or dtype changed at {key}")
    _need(before == after, f"resident byte delta {after - before}")
    return dict(resident_delta_bytes=after - before, payload_bytes=after, tensor_count=len(new), symlink_count=0)


class _WireRMSNorm(nn.RMSNorm):
    """Fit a float master weight and measure the stored precision on every step."""

    def __init__(self, weight, eps):
        super().__init__(len(weight), eps=eps, dtype=torch.float32)
        self.wire_dtype = weight.dtype
        self.load_state_dict({"weight": weight})

    def forward(self, x):
        rounded = self.weight.to(self.wire_dtype).float()
        scale = self.weight + (rounded - self.weight).detach()
        return nn.functional.rms_norm(x.float(), self.normalized_shape, scale, self.eps).to(x.dtype)


class _Checkpoint:
    def __init__(self, root):
        self.root = Path(root)
        self.shards, self.markers, self.entries = _headers(self.root)
        self.paths = {key: self.root / path for path, shard in self.shards.items() for key in shard["tensors"]}
        names = [name for base in pqx_spec.SIDECAR_CONFIG_NAMES
                 for name in (base, base.replace("_config", "_manifest")) if (self.root / name).is_file()]
        _need(len(names) == 1, "missing or ambiguous quantization sidecar")
        self.name = names[0]
        self.side = pqx_spec.read_pqx_metadata(self.root / self.name)
        self.config = pqx_spec.read_pqx_metadata(self.root / "config.json")
        _check.mapping(self.config.get("quantization_config"), where="quantization_config")
        forms = self.side.keys() & {"leaves", "tensor_storage", "leaf_defaults"}
        _need(len(forms) == 1, "ambiguous leaf storage")
        self.form, = forms
        if self.form == "leaf_defaults":
            owners = sorted({urtq_spec.tensor_owner(key)[0] for key in self.paths})
            self.storage = pqx_spec.expand_leaf_storage(self.side[self.form], self.side.get("leaf_overrides", {}), owners)
        else:
            _need("leaf_overrides" not in self.side, "mixed leaf storage")
            self.storage = _check.mapping(self.side[self.form], where=self.form)
        _need(all(isinstance(meta, dict) for meta in self.storage.values()), "invalid leaf descriptor")
        self.leaves = {name for name, meta in self.storage.items() if meta.get("quant_format") == "urtq1"}

    def mode(self, name):
        meta = self.storage[name]
        fmt = meta.get("activation_format", "bf16")
        bits = urtq_spec.URTQ1_ACTIVATION_FORMAT_BITS.get(fmt)
        _need(bits is not None and meta.get("activation_bits", bits) == bits, f"invalid activation format at {name}")
        return "a16" if bits == 16 else fmt

    def modes(self, overrides, default, preserve):
        _need(type(preserve) is bool, "invalid preserve_existing_modes")
        overrides = {} if overrides is None else _check.mapping(overrides, where="modes")
        if preserve:
            overrides = {**{n: self.mode(n) for n in self.leaves if n not in overrides}, **overrides}
        return _modes(self.leaves, overrides, default)

    def overlay(self, modes):
        """Validate the proposed declarations without changing the source descriptors."""
        storage = {name: meta.copy() for name, meta in self.storage.items()}
        tokens = declare_a8_activation_modes(storage, self.side.get("must_understand", ()), modes)
        summary = dict(self.config["quantization_config"], must_understand=tokens)
        config = dict(self.config, quantization_config=summary)
        side = dict(self.side, must_understand=tokens)
        side.update(pqx_spec.compact_leaf_storage(storage) if self.form == "leaf_defaults" else {self.form: storage})
        wire = side.copy()
        if self.form == "leaves":
            wire["tensor_storage"] = wire.pop("leaves")
        urtq_spec.validate_pqx_1_0(config, wire, self.shards, self.markers)
        return side, config

    def metadata(self, modes):
        side, config = self.overlay(modes)
        raw = DIRECT_ASCII_STRICT.encoded(side)
        compression = {".gz": "gzip", ".zst": "zstd"}.get(Path(self.name).suffix)
        return {self.name: pqx_spec.compress_pqx_sidecar(raw, compression) if compression else raw + b"\n",
                "config.json": indent2_json_file_bytes(config)}

    def check_norm(self, name, key, eps):
        _need(isinstance(key, str) and key.endswith("norm.weight")
              and type(eps) in (int, float) and 0 < eps < math.inf, f"invalid RMSNorm key or eps at {name}")
        _need(key in self.paths, f"missing norm weight {key}")
        weight = self.shards[self.paths[key].name]["tensors"][key]
        su = name + ".su"
        shape = self.shards[self.paths[su].name]["tensors"][su]["shape"]
        _need(weight["dtype"] in ("F16", "BF16", "F32") and len(shape) == 1 and weight["shape"] == shape,
              f"invalid norm weight {key} at {name}")

    def tensor(self, key):
        _need(key in self.paths, f"missing tensor {key}")
        with safe_open(self.paths[key], framework="pt") as shard:
            return shard.get_tensor(key)

    def layer(self, name, norm_key=None, eps=None, *, device="cpu", mode=None):
        _need(name in self.leaves, f"unknown URTQ1 leaf {name}")
        meta = self.storage[name]
        trellis = self.tensor(name + ".ext.trellis").to(device)
        c = urtq_spec.urtq_decode(trellis, meta["bits_per_weight"])
        bias = self.tensor(name + ".bias") if name + ".bias" in self.paths else None
        if mode is None:
            mode = self.mode(name)
        linear = A8UrtqLinear(c, self.tensor(name + ".su"), self.tensor(name + ".sv"), mode, bias,
                              fp16_ste=False, leaf_name=name).to(device)
        if norm_key is None:
            return linear
        self.check_norm(name, norm_key, eps)
        return nn.Sequential(_WireRMSNorm(self.tensor(norm_key), eps).to(device), linear)


@torch.no_grad()
def verify_fresh_reload_parity(checkpoint_dir, leaf_name, inputs, expected, *, norm_key=None, eps=None,
                               atol=1e-6, rtol=1e-6):
    """Decode the on-disk trellis, scales, optional bias and norm with no training state."""
    _need(0 <= atol < math.inf and 0 <= rtol < math.inf, "invalid parity tolerance")
    source = checkpoint_dir if isinstance(checkpoint_dir, _Checkpoint) else _Checkpoint(checkpoint_dir)
    model = source.layer(leaf_name, norm_key, eps, device=inputs.device).eval()
    actual = model(inputs)
    _need(actual.shape == expected.shape and actual.numel() and actual.isfinite().all() and expected.isfinite().all(),
          "invalid reload outputs")
    diff = actual.double() - expected.double()
    metrics = dict(max_abs_diff=float(diff.abs().max()), mse=float(diff.square().mean()), kl=float(_kl(actual, expected)))
    _need(torch.allclose(actual.double(), expected.double(), atol=atol, rtol=rtol)
          and metrics["mse"] <= (atol + rtol * float(expected.abs().max())) ** 2 and metrics["kl"] <= atol + rtol,
          f"fresh reload mismatch for {leaf_name}: {metrics}")
    return metrics


def _rewrite_shard(source, path, target, ratios, norms, expected_sums):
    updates, balances, shapes = {}, {}, {}
    joint = any(ru is not None for ru, _ in ratios.values())
    for name, (ru, rv) in ratios.items():
        v = source.tensor(name + ".sv")
        u = source.tensor(name + ".su")
        shapes[name] = (len(u), len(v))
        if ru is None:
            v = qad.materialize_output_scales(v, rv)
            if joint:
                balances[name] = qad.PeakBalanceResult(1., None, None, False)
        else:
            u, v, balances[name] = qad.materialize_scales(u, v, ru, rv)
        if joint:
            updates[name + ".su"] = u
        updates[name + ".sv"] = v
    for key, norm in norms.items():
        updates[key] = norm.detach().cpu().to(source.tensor(key).dtype)
    receipt = qad.rewrite_trellis_scales_safetensors(path, target, updates, balances=balances,
                                                    logical_shapes=shapes, norm_keys=norms)
    if expected_sums is not None:
        _need(receipt.before_sha256 == expected_sums[path.name].lower(), f"SHA256SUMS mismatch for {path.name}")
    return receipt.after_sha256


def _link_shard(path, target):
    try:
        os.link(path, target)
    except OSError as exc:
        raise ValueError(f"cannot hardlink {path} to {target}: {exc}") from exc
    _need(not target.is_symlink() and path.samefile(target), f"expected hardlink at {path}")


def _preflight_publish(source, dst, *, joint_leaves=(), sv_only_leaves=(), norm_keys=(), may_keep_source=False):
    """Check the validated source tree, wire scales and hardlink targets before any fit."""
    dst = Path(dst)
    _need(not dst.exists() and not dst.is_symlink() and not dst.resolve().is_relative_to(source.root.resolve()),
          "unsafe checkpoint destination")
    parent = next(p for p in dst.absolute().parents if p.exists() or p.is_symlink())
    _need(parent.is_dir(), "invalid checkpoint destination parent")
    _need(os.access(parent, os.R_OK | os.W_OK | os.X_OK), f"checkpoint destination parent is not readable or writable: {parent}")
    device = parent.stat().st_dev
    joint = set(joint_leaves)
    updates = joint | set(sv_only_leaves)
    _need(updates <= source.leaves and set(norm_keys) <= source.paths.keys(), "unknown update")
    rewrite = {source.paths[key].name for key in norm_keys}
    for name in updates:
        path = source.paths.get(name + ".sv")
        _need(path is not None and path == source.paths.get(name + ".su"), f"missing or split scales at {name}")
        tensors = source.shards[path.name]["tensors"]
        allowed = ("F16",) if name in joint else ("F16", "BF16")
        for suffix in ((".su", ".sv") if name in joint else (".sv",)):
            dtype = tensors[name + suffix]["dtype"]
            _need(dtype in allowed, f"{name}{suffix} needs {' or '.join(allowed)} wire scales, got {dtype}")
        rewrite.add(path.name)
    sums = None
    if "SHA256SUMS" in source.entries:
        sums = read_checkpoint_sums(source.root / "SHA256SUMS")
        for name in sorted({"config.json", source.name} | rewrite):
            _need(name in sums, f"missing SHA256SUMS entry for {name}")
            _need(file_sha256hex(source.root / name) == sums[name].lower(), f"SHA256SUMS mismatch for {name}")
    shards = []
    for name, info in source.entries.items():
        if name.endswith(".safetensors") and (may_keep_source or name not in rewrite) and stat.S_ISREG(info.st_mode):
            _need(info.st_dev == device, "destination must be on the same filesystem as source for zero-copy shard hardlinks")
            shards.append(source.root / name)
    # A single file can have its own bind mount on the same device.
    with TemporaryDirectory(dir=parent, prefix=f".{dst.name}.preflight.") as tmp:
        for i, path in enumerate(shards):
            _link_shard(path, Path(tmp) / f"{i}.safetensors")
    return rewrite, sums


def write_svhqad_checkpoint_atomic(src_dir, dst_dir, scale_ratios=None, *, norm_updates=None,
                                    modes=None, default_mode="fp8_e4m3", probes=None, preserve_existing_modes: bool = False):
    """Write {leaf: (input_ratio_or_None, output_ratio)} and declared norm weights. Never replace a checkpoint."""
    source = _Checkpoint(src_dir)
    dst = Path(dst_dir)
    ratios, norms = scale_ratios or {}, norm_updates or {}
    joint = {name for name, (ru, _) in ratios.items() if ru is not None}
    plan = _preflight_publish(source, dst, joint_leaves=joint, sv_only_leaves=ratios.keys() - joint, norm_keys=norms)
    chosen = source.modes(modes, default_mode, preserve_existing_modes)
    return _publish_svhqad_checkpoint(source, dst, ratios, norms, chosen, probes, *plan)


def _publish_svhqad_checkpoint(source, dst, ratios, norms, chosen, probes, rewrite, expected_sums):
    """Keep the source manifest from preflight through the last rename."""
    src = source.root
    metadata = source.metadata(chosen)
    changed = {name: bytes_sha256hex(raw) for name, raw in metadata.items()}
    dst.parent.mkdir(parents=True, exist_ok=True)
    with staged_checkpoint(dst) as stage:
        directories = []
        for name, info in source.entries.items():
            path, target = src / name, stage / name
            if stat.S_ISDIR(info.st_mode):
                target.mkdir(mode=0o755)
                directories.append(target)
                continue
            if name in metadata:
                if expected_sums is not None:
                    _need(file_sha256hex(path) == expected_sums[name].lower(), f"SHA256SUMS mismatch for {name}")
                target.write_bytes(metadata[name])
            elif name == "SHA256SUMS":
                continue
            elif name in rewrite:
                keys = source.shards[name]["tensors"]
                active = {leaf: ratios[leaf] for leaf in ratios if leaf + ".sv" in keys}
                local = {key: norms[key] for key in norms.keys() & keys.keys()}
                if not active and not local:
                    _link_shard(path, target)
                    if expected_sums is not None:
                        _need(file_sha256hex(target) == expected_sums[name].lower(), f"SHA256SUMS mismatch for {name}")
                    continue
                changed[name] = _rewrite_shard(source, path, target, active, local, expected_sums)
            elif name.endswith(".safetensors"):
                _link_shard(path, target)
                continue
            else:
                shutil.copyfile(path, target)
            target.chmod(0o644)
            fsync_file(target)
        if expected_sums is not None:
            refresh_checkpoint_sums(src / "SHA256SUMS", stage / "SHA256SUMS", changed, expected=expected_sums)
        receipt = verify_zero_resident_delta(src, stage)
        fresh = _Checkpoint(stage)
        _need({n: fresh.mode(n) for n in fresh.leaves} == chosen, "activation modes changed on reload")
        parity = {name: verify_fresh_reload_parity(fresh, name, **probe) for name, probe in (probes or {}).items()}
        for directory in reversed(directories):
            directory.chmod(0o755)
            fsync_dir(directory)
    return dict(receipt, activation_format_counts=dict(Counter(chosen.values())), fresh_reload=parity,
                changed_sha256=changed)


def emit_a8_overlay_checkpoint(src_dir, dst_dir, modes=None, *, default_mode="fp8_e4m3", preserve_existing_modes=False):
    return write_svhqad_checkpoint_atomic(src_dir, dst_dir, modes=modes, default_mode=default_mode,
                                          preserve_existing_modes=preserve_existing_modes)


def _check_calibration_keys(keys, production):
    required = {"inputs", "teacher_logits", "eval_inputs", "eval_teacher_logits"}
    optional = {"prompt_logits", "prompt_mask", "eval_prompt_logits", "eval_prompt_mask", "token_ids", "eval_token_ids"}
    _need(required <= keys <= required | optional, "invalid calibration tensors, need fit and held-out rows")
    _need(("token_ids" in keys) == ("eval_token_ids" in keys) and (not production or "token_ids" in keys),
          "expected paired token_ids and eval_token_ids")


def _preflight_calibration(source, name, entry, config, production):
    path = Path(_check.string(entry["path"], where="calibration path"))
    _need(not path.is_symlink() and path.is_file(), f"missing or non-regular calibration file at {name}: {path}")
    try:
        with safe_open(path, framework="pt") as header:
            keys = header.keys()
            _check_calibration_keys(set(keys), production)
            meta, prompts = {}, {}
            for key in keys:
                tensor = header.get_slice(key)
                meta[key] = tensor.get_shape(), tensor.get_dtype()
                if key.endswith("prompt_mask") and tensor.get_dtype() == "BOOL":
                    prompts[key] = int(header.get_tensor(key).count_nonzero())
    except SafetensorError as exc:
        raise ValueError(f"invalid calibration header at {name}: {exc}") from exc
    tensors = source.shards[source.paths[name + ".su"].name]["tensors"]
    su, sv = tensors[name + ".su"]["shape"], tensors[name + ".sv"]["shape"]
    for split, minimum in (("", config.min_fit_rows), ("eval_", config.min_eval_rows)):
        (x, xt), (y, yt) = meta[split + "inputs"], meta[split + "teacher_logits"]
        rows = math.prod(x[:-1])
        _need(len(x) >= 2 and x[:-1] == y[:-1] and x[-1:] == su and y[-1:] == sv
              and {xt, yt} <= _FLOAT_DTYPES and rows >= minimum,
              f"invalid {split}calibration shape, dtype or row count at {name}")
        if split + "token_ids" in meta:
            ids, dtype = meta[split + "token_ids"]
            _need(dtype in ("I32", "I64"), "invalid token_ids dtype")
            _check_token_layout(ids, x)
        mask, prompt = meta.get(split + "prompt_mask"), meta.get(split + "prompt_logits")
        if mask is not None or prompt is not None:
            _need(mask == (x[:-1], "BOOL") and config.loss_mode != "rel_mse"
                  and 0 < prompts[split + "prompt_mask"] <= rows - minimum
                  and (prompt is None or prompt[0] == y and prompt[1] in _FLOAT_DTYPES),
                  f"invalid {split}prompt mask or logits at {name}")
    if "norm_key" in entry:
        source.check_norm(name, entry["norm_key"], entry["eps"])
    if "sha256" in entry:
        _need(file_sha256hex(path) == entry["sha256"], f"calibration digest mismatch at {name}")
    _validate_calibration(**load_file(path), config=config, production=production)


def _fit_leaf(source, name, entry, device, config, mode, production):
    raw = Path(entry["path"]).read_bytes()
    digest = bytes_sha256hex(raw)
    _need(entry.get("sha256", digest) == digest, f"calibration digest mismatch at {name}")
    batch = {key: tensor.to(device) for key, tensor in load(raw).items()}
    _check_calibration_keys(batch.keys(), production)
    norm_key, eps = entry.get("norm_key"), entry.get("eps")
    model = source.layer(name, norm_key, eps, device=device, mode=mode)
    fit = optimize_svhqad_v2(model, **batch, modes={name: mode}, config=config, production=production)
    fit["calibration_sha256"] = digest
    if fit["kept_source"]:
        return None, {}, None, fit
    linear = model if norm_key is None else model[1]
    norms = {}
    with torch.no_grad():
        if norm_key and config.norm_mode == "slow":
            norms[norm_key] = model[0].weight.cpu().to(model[0].wire_dtype)
        ratios = linear.log_u.exp().cpu(), linear.log_v.exp().cpu()
        linear.fp16_ste = True
        x = batch["eval_inputs"].reshape(-1, len(linear.su))[:16].clone()
        probe = dict(inputs=x, expected=model(x), norm_key=norm_key, eps=eps)
    return ratios, norms, probe, fit


def run_svhqad_v2_stage(spec, output_dir, *, production: bool = True):
    """Fit each leaf separately. Auto selects held-out relative MSE for hidden outputs and KL for lm_head.

    Prompt masks select KL. A leaf score does not measure the KL of the full model.
    """
    _check.mapping(spec, where="stage spec")
    _need(spec.get("schema") == SCHEMA and spec.get("op", "svhqad_v2") == "svhqad_v2"
          and spec.keys() <= {"schema", "op", "src_dir", "config", "modes", "calibration", "device"},
          "invalid stage spec")
    src = Path(_check.string(spec.get("src_dir"), where="src_dir"))
    settings = _check.mapping(spec.get("config", {}), where="config")
    _need(settings.keys() <= SvhQadV2Config.__dataclass_fields__.keys(), "unknown configuration field")
    config = SvhQadV2Config(**settings)
    config.check_row_floors(production)
    data = _check.mapping(spec.get("calibration", {}), where="calibration")
    device = spec.get("device", "cpu")
    _need(device in ("cpu", "cuda"), "invalid device")
    source = _Checkpoint(src)
    _need(not production or "SHA256SUMS" in source.entries, "production requires source SHA256SUMS")
    modes = source.modes(spec.get("modes", {}), config.default_mode, config.preserve_existing_modes)
    _need(config.a8_aware or set(modes.values()) == {"a16"}, "A8 override with A8 disabled")
    _need(data.keys() <= modes.keys(), "unknown calibration leaf")
    output = Path(output_dir)
    receipt_path = output / "svhqad_v2_receipt.json"
    _need(not receipt_path.is_symlink() and not receipt_path.is_dir(), "unsafe receipt destination")
    norm_keys = set()
    for name, entry in data.items():
        _need(modes[name] in ACT_MODES, f"unsupported training activation mode at {name}")
        _check.mapping(entry, where=name)
        _need({"path"} <= entry.keys() <= {"path", "sha256", "norm_key", "eps"}
              and ("eps" in entry) == ("norm_key" in entry), f"invalid calibration spec for {name}")
        if "norm_key" in entry and config.norm_mode == "slow":
            key = _check.string(entry["norm_key"], where="norm_key")
            _need(key not in norm_keys, "a norm cannot have two independent fits")
            norm_keys.add(key)
    plan = _preflight_publish(source, output / "checkpoint", joint_leaves=data, norm_keys=norm_keys, may_keep_source=True)
    source.overlay(modes)
    for name, entry in data.items():
        _preflight_calibration(source, name, entry, config, production)
    ratios, norms, probes, fits = {}, {}, {}, {}
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device == "cuda" else []):
        torch.manual_seed(config.seed)
        for name in sorted(data):
            ratio, updates, probe, fits[name] = _fit_leaf(source, name, data[name], device, config, modes[name], production)
            if not fits[name]["kept_source"]:
                ratios[name], probes[name] = ratio, probe
                norms.update(updates)
    record = _publish_svhqad_checkpoint(source, output / "checkpoint", ratios, norms, modes, probes, *plan)
    statuses = {f["guardrail_status"] for f in fits.values()} - {"ok"}
    status = "rollback" if statuses - {"no_heldout_improvement"} else "no_heldout_improvement" if statuses else "ok"
    receipt = dict(record, schema=RECEIPT, config=asdict(config), fits=fits, spec_sha256=DIRECT_ASCII_STRICT.sha256(spec),
                   guardrail_status=status, production=production)
    atomic_write_json(receipt_path, receipt)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--allow-small-calibration", action="store_true",
                        help="Allow explicit row limits below the production minimum for test data.")
    parser.add_argument("--a8-aware", action=argparse.BooleanOptionalAction)
    parser.add_argument("--preserve-existing-modes", action=argparse.BooleanOptionalAction)
    parser.add_argument("--fp16-ste", action=argparse.BooleanOptionalAction)
    parser.add_argument("--a8-mode", choices=ACT_MODES[1:])
    parser.add_argument("--norm-mode", choices=("freeze", "slow"))
    parser.add_argument("--loss-mode", choices=LOSS_MODES)
    for arg in ("lr", "lr-norms", "weight-decay", "grad-clip", "max-prompt-kl-drift", "max-loss-ratio",
                "min-eval-rel-improvement"):
        parser.add_argument("--" + arg, type=float)
    for arg in ("steps", "warmup-steps", "divergence-patience", "seed", "min-fit-rows", "min-eval-rows"):
        parser.add_argument("--" + arg, type=int)
    args = vars(parser.parse_args(argv))
    spec = pqx_spec.read_pqx_metadata(args.pop("spec"))
    output = args.pop("output_dir")
    production = not args.pop("allow_small_calibration")
    spec.setdefault("config", {}).update({k: v for k, v in args.items() if v is not None})
    run_svhqad_v2_stage(spec, output, production=production)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
