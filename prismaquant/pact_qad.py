"""Distill retained parameters and optional Tessera row scales against cached teacher windows."""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from inspect import signature
from itertools import islice
from math import isfinite, prod
import os
from pathlib import Path
from pkgutil import resolve_name
import random
import re
import shutil
from tempfile import TemporaryDirectory

import torch
from torch import Tensor, nn

from . import pact_campaign_gold as gold, shipcard
from .activation_operators import TESSERA_QUANT_METHODS
from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex, chunks_sha256hex
from .io_buffers import rename_new_at
from .io_engine import ordered_io_windows
from .kl_fisher import forward_kl_per_token
from .pact_campaign_io import INDEX as WEIGHT_INDEX, loader_inventory, read_tensors
from .pact_campaign_roles import validate_serving_targets
from .pact_checkpoint_files import TableUse, authenticated_tables, loader_json, tensor_parts, verified_module_tensors
from .pact_qad_diag_sv import (
    CHECK, DiagSvController, collect_diag_sv_slots, load_diag_sv_codec, require, rewrite_diag_sv_wires,
    row_view, source_position, wire_members, write_tensor_span,
)
from .shipcard import SHIPCARD_FILENAME as SHIPCARD, TESSERA_SERVING_MANIFEST_FILENAME as MANIFEST
from .shipcard import WEIGHT_CONTENT_MANIFEST_FILENAME as WEIGHT_CONTENT
from .tensor_digests import tensor_payload_buffer, tensor_sha256

CONFIG = "config.json"
RECEIPT = "qad_receipt.json"
TOPK_SCHEMA = "prismaquant.pact_qad.topk_tail.v1"
TrainableFilter = Callable[[str, nn.Module], bool]


@dataclass(frozen=True)
class QadConfig:
    steps: int = 100
    grad_accum_steps: int = 1
    learning_rate: float = 1e-3
    temperature: float = 1.
    seed: int = 0
    tune_diag_sv: bool = False
    diag_sv_lr: float | None = None

    def __post_init__(self):
        for key in ("steps", "grad_accum_steps", "seed"):
            CHECK.integer(getattr(self, key), where=key, minimum=int(key != "seed"))
        require(type(self.tune_diag_sv) is bool, "tune_diag_sv must be boolean")
        for key in ("learning_rate", "temperature", "diag_sv_lr"):
            value = getattr(self, key)
            if key != "diag_sv_lr" or value is not None:
                require(type(value) in (float, int) and isfinite(value) and value > 0, f"invalid {key}")


@dataclass(frozen=True)
class TopKTail:
    """Log probabilities and residual probability mass at the stated temperature."""
    indices: Tensor
    log_probs: Tensor
    tail_mass: Tensor
    temperature: float = 1.
    greedy_ids: Tensor | None = None


@dataclass(frozen=True)
class QadSample:
    """One batch of token IDs and aligned distributions. Omit the final token of a causal trace."""
    sample_id: str
    input_ids: Tensor
    teacher: Tensor | TopKTail | Callable[[], Tensor | TopKTail]
    mask: Tensor | None = None


@dataclass(frozen=True)
class QadResult:
    trainable_tensor_names: list[str]
    trainable_param_count: int
    train_kl_before: float
    train_kl_after: float
    eval_kl_before: float
    eval_kl_after: float
    eval_kl_delta: float
    kl_mode: str
    diag_sv_tuned: int = 0
    diag_sv_changed: int = 0
    diag_sv_skipped_unsupported: int = 0


def stable_log_softmax(logits: Tensor, *, dim: int = -1) -> Tensor:
    """Log-softmax via log1p(sum_{j != argmax} exp(z_j - max)) to avoid 1 + eps cancellation."""
    if logits.size(dim) == 1:
        return torch.zeros_like(logits)
    top = logits.argmax(dim=dim, keepdim=True)
    peak = logits.gather(dim, top)
    shifted = logits - peak
    rest = shifted.scatter(dim, top, -torch.inf).logsumexp(dim=dim, keepdim=True)
    return shifted - torch.nn.functional.softplus(rest, threshold=40.0 if logits.dtype == torch.float64 else 20.0)


def forward_kl_loss(student_logits: Tensor, teacher: Tensor | TopKTail, *, temperature=1., mask=None):
    """Mean float32 T² KL over valid tokens. Full logits and normalized log probabilities use the same path."""
    require(isfinite(temperature) and temperature > 0, "invalid temperature")
    shape = student_logits.shape[:-1]
    device = student_logits.device
    if mask is not None:
        require(mask.dtype == torch.bool and mask.shape == shape and mask.any(), "invalid or empty token mask")
        mask = mask.to(device)

    def valid(value):
        result = value.to(device)
        return result if mask is None else result[mask]

    raw_s = valid(student_logits)
    require(raw_s.numel() > 0, "empty student logits")
    if isinstance(teacher, TopKTail):
        k = teacher.indices.size(-1)
        vocab = raw_s.size(-1)
        require(teacher.temperature == temperature and 0 < k <= vocab
                and teacher.indices.dtype == torch.long and teacher.indices.shape == teacher.log_probs.shape == (*shape, k)
                and teacher.tail_mass.shape == shape, "invalid top-k shape, dtype or temperature")
        idx = valid(teacher.indices)
        ref, tail = valid(teacher.log_probs).double(), valid(teacher.tail_mass).double()
        require((idx >= 0).all() and (idx < vocab).all() and idx.sort().values.diff().ne(0).all(),
                "duplicate or invalid top-k index")
        require(torch.isfinite(ref).all() and ((tail >= 0) & (tail <= 1)).all()
                and torch.allclose(ref.exp().sum(-1) + tail, torch.ones_like(tail), rtol=1e-5),
                "non-finite or unnormalized top-k teacher")
        if k == vocab:
            require((tail == 0).all(), "nonzero tail with full vocabulary")
        if not (torch.is_grad_enabled() and raw_s.requires_grad):
            # Eval/gate path: chunked FP64 log1p normalization avoids 1 + eps cancellation within the logit byte budget.
            flat_s = raw_s.reshape(-1, vocab)
            flat_idx, flat_ref, flat_tail = idx.reshape(-1, k), ref.reshape(-1, k), tail.reshape(-1)
            width = max(1, flat_s.size(0) * flat_s.element_size() // 8)
            chunks = []
            for s_part, i_part, r_part, t_part in zip(
                flat_s.split(width), flat_idx.split(width), flat_ref.split(width), flat_tail.split(width), strict=True
            ):
                log_s = stable_log_softmax(s_part.to(torch.float64, copy=True).div_(temperature))
                part_kl = forward_kl_per_token(log_s.gather(-1, i_part), r_part)
                if k < vocab:
                    log_tail = log_s.scatter_(-1, i_part, -torch.inf).logsumexp(-1)
                    part_kl = part_kl + torch.special.xlogy(t_part, t_part) - t_part * log_tail
                chunks.append(part_kl)
            kl = torch.cat(chunks)
        else:
            log_s = stable_log_softmax(raw_s.float() / temperature)
            kl = forward_kl_per_token(log_s.gather(-1, idx).double(), ref)
            if k < vocab:
                log_tail = log_s.scatter(-1, idx, -torch.inf).logsumexp(-1).double()
                kl = kl + torch.special.xlogy(tail, tail) - tail * log_tail
        loss = (kl.mean() * temperature**2).float()
    else:
        require(teacher.shape == student_logits.shape, "teacher and student shapes differ")
        log_s = (raw_s.float() / temperature).log_softmax(-1)
        kl = forward_kl_per_token(log_s, (valid(teacher).float() / temperature).log_softmax(-1))
        loss = kl.mean() * temperature**2
    require(torch.isfinite(loss), "non-finite KL")
    return loss


def select_trainable_parameters(model, *, frozen=(), retained=None, allow_empty=False,
                                parameter_prefixes: tuple[str, ...] | None = None,
                                trainable_filter: TrainableFilter | None = None):
    """Allow only unshared continuous weights and biases. A wire owner also freezes its decoded projection."""
    named = list(model.named_parameters(remove_duplicate=False))
    counts = Counter(id(p) for _, p in named)
    blocked = set(frozen)
    for key in model.state_dict():
        if key.endswith((".wire", ".wire_bytes")):
            blocked.update(key.rsplit(".", 1)[0] + "." + field for field in ("weight", "bias"))
    selected = {}
    for name, p in named:
        owner, _, field = name.rpartition(".")
        leaf = owner.rsplit(".", 1)[-1].lower()
        module = model.get_submodule(owner)
        allowed = (isinstance(module, (nn.Linear, nn.LayerNorm, nn.RMSNorm))
                   or "norm" in leaf or "router" in leaf or leaf == "gate")
        p.requires_grad_(allowed and p.requires_grad and p.is_floating_point() and counts[id(p)] == 1
                         and field in ("weight", "bias") and name not in blocked
                         and (retained is None or name in retained)
                         and (parameter_prefixes is None or name.startswith(parameter_prefixes))
                         and (trainable_filter is None or trainable_filter(name, module)))
        p.grad = None
        if p.requires_grad:
            selected[name] = p
    require(selected or allow_empty, "no trainable continuous parameters")
    return selected


def verify_frozen_wires(before, after):
    """Compare complete maps from tensor name to raw SHA-256 digest."""
    require(before and before == after, "frozen wire digests differ")


def _ordered_samples(windows):
    def submit(pool, sample):
        if callable(sample.teacher):
            return pool.submit(sample.teacher).result
        return lambda: sample.teacher

    return ordered_io_windows(windows, submit, workers=2)


def run_qad(model, train, held_out, config=QadConfig(), *, frozen=(), retained=None,
            diag_sv_controller: DiagSvController | None = None, parameter_prefixes: tuple[str, ...] | None = None,
            trainable_filter: TrainableFilter | None = None, observe=None) -> QadResult:
    """Fit the model in place. Only publish_qad writes an artifact. observe(sample, logits, teacher) sees each score."""
    splits = [list(train), list(held_out)]
    ids = [CHECK.string(row.sample_id, where="sample ID") for split in splits for row in split]
    require(all(splits) and len(set(ids)) == len(ids), "empty split or overlapping sample IDs")
    torch.manual_seed(config.seed)
    controller = diag_sv_controller or DiagSvController(())
    selected = select_trainable_parameters(
        model, frozen=set(frozen) | {s.param_key for s in controller.slots}, retained=retained,
        allow_empty=bool(controller.slots), parameter_prefixes=parameter_prefixes, trainable_filter=trainable_filter)
    with controller.attached(model):
        return _fit_qad(model, splits, config, selected, controller, observe)


def _objective(model, sample, teacher, config, device, modes, observe=None):
    modes.add("topk_tail" if isinstance(teacher, TopKTail) else "full")
    require(len(modes) == 1, "mixed teacher modes")
    result = model(sample.input_ids.to(device))
    logits = getattr(result, "logits", result)
    count = prod(logits.shape[:-1]) if sample.mask is None else int(sample.mask.sum())
    loss = forward_kl_loss(logits, teacher, temperature=config.temperature, mask=sample.mask)
    if observe is not None:
        observe(sample, logits.detach(), teacher)
    return loss * count, count


@torch.no_grad()
def _measure_qad(model, split, config, device, modes, observe=None):
    model.eval()
    tokens, sums = 0, []
    for sample, teacher in _ordered_samples(split):
        summed, n = _objective(model, sample, teacher, config, device, modes, observe)
        sums.append(summed)
        tokens += n
    total = 0  # Add the FP64 values in sample order: sum() compensates and gives other bits.
    for value in torch.stack(sums).tolist() if sums else ():
        total += value
    require(tokens and isfinite(total), "empty or non-finite KL")
    return total / tokens


def _fit_qad(model, splits, config, selected, controller, observe):
    rng = random.Random(config.seed)
    params = [*selected.values(), *controller.active]
    device = params[0].device
    mutable = {id(p) for p in params}

    def check_finite(values):
        require(torch.stack([torch.isfinite(p).all() for p in values]).all(), "non-finite parameter")

    def frozen_state():
        frozen = {}
        for key, value in model.state_dict(keep_vars=True).items():
            if id(value) not in mutable:
                chunks = value.detach().contiguous().view(-1).view(torch.uint8).split(64 << 20)
                frozen[key] = chunks_sha256hex(tensor_payload_buffer(chunk.cpu()) for chunk in chunks)
        return frozen

    check_finite(model.parameters())
    initial = frozen_state()
    modes = set()

    def measure(split):
        return _measure_qad(model, split, config, device, modes, observe)

    train_before, eval_before = map(measure, splits)
    model.train()
    enable = getattr(model, "gradient_checkpointing_enable", None)
    if callable(enable):
        # Frozen embeddings produce inputs without gradients. Reentrant checkpointing would drop the first block.
        options = {"gradient_checkpointing_kwargs": {"use_reentrant": False}}
        enable(**(options if "gradient_checkpointing_kwargs" in signature(enable).parameters else {}))
    retained = [p if p.dtype == torch.float32 else nn.Parameter(p.detach().float()) for p in selected.values()]
    masters = retained + controller.masters
    groups = [{"params": retained}] if retained else []
    if controller.masters:
        groups.append({"params": controller.masters, "lr": config.diag_sv_lr or config.learning_rate})
    optimizer = torch.optim.AdamW(groups, lr=config.learning_rate, weight_decay=0.)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config.steps)

    def draws():
        while True:
            yield from rng.sample(splits[0], len(splits[0]))

    stream = _ordered_samples(islice(draws(), config.steps * config.grad_accum_steps))
    for _ in range(config.steps):
        model.zero_grad(set_to_none=True)
        tokens = 0
        for sample, teacher in islice(stream, config.grad_accum_steps):
            summed, n = _objective(model, sample, teacher, config, device, modes)
            summed.backward()
            tokens += n
        for p, master in zip(params, masters, strict=True):
            master.grad = None if p.grad is None else p.grad.float().div_(tokens)
        nn.utils.clip_grad_norm_(masters, 1., error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        with torch.no_grad():
            for p, master in zip(selected.values(), retained, strict=True):
                if master is not p:
                    p.copy_(master)
            controller.sync_from_masters()
        check_finite(params)
    train_after, eval_after = map(measure, splits)
    if initial:
        verify_frozen_wires(initial, frozen_state())
    require(eval_after < eval_before, f"held-out KL did not improve ({eval_before} -> {eval_after})")
    changed = int(torch.stack([p.ne(1).any() for p in controller.active]).sum()) if controller.active else 0
    return QadResult(sorted(selected), sum(p.numel() for p in params), train_before, train_after,
                     eval_before, eval_after, eval_after - eval_before, modes.pop(), len(controller.slots), changed)


def _teacher_split(root):
    """Bind a Gold index to its ID file. Keep at most two teacher reads in flight."""
    root = Path(root)
    index = (root / "teacher_logits.json").read_bytes()
    doc = loader_json(index)
    gate = CHECK.sha256(doc["gate_ids_sha256"], where="gate_ids_sha256")
    inputs = read_tensors(root, dict(path="ids.safetensors", sha256=gate))
    ids = inputs["input_ids"]
    require(ids.ndim == 2 and ids.size(1) > 1 and ids.dtype in (torch.int32, torch.int64), "invalid token IDs")
    mask = inputs.get("valid_mask")
    require(mask is None or mask.dtype == torch.bool and mask.shape == ids[:, :-1].shape, "invalid valid_mask")
    completion = inputs.get("completion_mask")
    if completion is not None:
        require(completion.dtype == torch.bool and completion.shape == ids.shape, "invalid completion_mask")
        mask = completion[:, 1:] if mask is None else mask & completion[:, 1:]
    topk = doc.get("schema") == TOPK_SCHEMA
    if not topk:
        gold.teacher_windows(doc, gate, ids)

    def load_window(record):
        if topk:
            return TopKTail(**read_tensors(root, record), temperature=doc["temperature"])
        with gold._open_window(root / record["path"], "rb") as handle:
            header = gold._check_window(handle, record, record["shape"])
            data = torch.empty(record["shape"], dtype=getattr(torch, record["dtype"]))
            payload = tensor_payload_buffer(data)
            require(handle.readinto(payload) == payload.nbytes and not handle.read(1), "short teacher window")
            require(chunks_sha256hex((header, payload)) == record["sha256"], "teacher window digest differs")
        return data.unsqueeze(0)

    samples = []
    for i, (tokens, record) in enumerate(zip(ids, doc["windows"], strict=True)):
        require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.@+-]*", record["path"]), "invalid teacher window name")
        key = record.get("sample_id", tensor_sha256(tokens.long()))
        samples.append(QadSample(key, tokens[None, :-1], lambda r=record: load_window(r),
                                 None if mask is None else mask[i:i+1]))
    return samples, CHECK.sha256(doc["model_sha256"], where="teacher model"), bytes_sha256hex(index)


def _stage_checkpoint(source, root):
    """Pin and copy each container in one pass. Do not inherit measurements of the original weights."""
    from .pact_checkpoint_files import checked_tensor_header, pinned_shard_identities
    from .pact_campaign_offload import each_on_io_pool

    from tessera.shared_alphabet import SIDECAR_NAME

    tables = authenticated_tables(source)
    content = shipcard.read_weight_content_manifest(source) or shipcard.build_weight_content_manifest(source)
    require((SIDECAR_NAME in content["files"]) == bool(tables), "shared alphabet file inventory differs")
    identities = {}

    def copy_shard(name):
        path = source / name
        header, _, _ = checked_tensor_header(path)
        header.pop("__metadata__", None)
        identities[name] = pinned_shard_identities(path, content["files"][name]["sha256"], header, root / name)

    each_on_io_pool(copy_shard, content["files"])
    excluded = {*content["files"], SHIPCARD, WEIGHT_CONTENT, RECEIPT, shipcard.SERVE_MANIFEST_FILENAME}
    for file in source.iterdir():
        if file.name in excluded:
            continue
        require(not file.is_symlink(), f"linked checkpoint asset {file.name}")
        if file.is_dir():
            shutil.copytree(file, root / file.name, copy_function=shutil.copyfile)
        else:
            shutil.copyfile(file, root / file.name)
    (root / WEIGHT_CONTENT).write_bytes(codec.encoded(content))
    identities.pop(SIDECAR_NAME, None)
    require(authenticated_tables(root) == tables, "staged shared alphabets differ")
    mapping = loader_inventory(root)
    require(sum(map(len, identities.values())) == len(mapping) and
            mapping == {key: file for file, rows in identities.items() for key in rows}, "shard inventory differs")
    return mapping, {key: row[2] for rows in identities.values() for key, row in rows.items()}, content, tables


def _checkpoint_digest(root, content):
    # The receipt cannot hash itself. Bind the three loader files and every weight file.
    identity = shipcard.snapshot_checkpoint_identity(root, observed_weight_content=content, require_serving_manifest=True)
    index = root / WEIGHT_INDEX
    return codec.sha256(dict(config=bytes_sha256hex(identity["config_bytes"]), manifest=identity["manifest_sha256"],
                             index=bytes_sha256hex(index.read_bytes()) if index.exists() else None,
                             weights=identity["weight_content_sha256"]))


def _wire_parts(root, mapping, config, modules, digests, tables=None):
    use = TableUse(authenticated_tables(root) if tables is None else tables)
    quant = config["quantization_config"]
    require(quant["quant_method"] in TESSERA_QUANT_METHODS, "expected a Tessera checkpoint")
    validate_serving_targets(quant, modules, architectures=config.get("architectures"))
    remaining, parts, headers = set(mapping), {}, {}
    for group in quant["config_groups"].values():
        name, = group["targets"]
        module = modules[name]
        found = verified_module_tensors(name, module, group, root, mapping, remaining, headers,
                                        head=name.rsplit(".", 1)[-1] == "lm_head", pinned_wires=digests, tables=use)
        parts.update(found)
        remaining.difference_update(found)
    require(parts and not any(k.endswith((".wire", ".wire_bytes", ".input_global_scale", ".trellis_input_global_scale"))
                              for k in remaining), "missing or unowned wire or scale")
    require(use.keys() == use.used, "unreferenced shared alphabet table")
    return parts


def _decode_wires(root, modules, mapping, device, tables, state, slots, *, only=None, map_name=None):
    from tessera.unit_artifact import read_unit_artifact

    for *_, role, member in wire_members(root, modules, mapping, only=only):
        src_key, rows, offset, spec = source_position(role)
        key = src_key if map_name is None else map_name(src_key)
        if key is None:
            continue
        require(key in slots and src_key not in mapping, f"invalid wire owner {src_key}")
        if key not in state:
            state[key] = torch.full_like(slots[key], torch.nan, dtype=torch.bfloat16, device=device)
        dest = row_view(state[key], rows, offset, spec)
        if member.blob.startswith(b"MCW1"):
            from tessera.mcw1 import decode_mcw1
            decoded = decode_mcw1(member.blob).to(device)
        else:
            decoded = read_unit_artifact(member.blob, device=device, shared_tables=tables)
        require(decoded.shape == (role["rows"], role["cols"]) and dest.shape == decoded[:rows].shape
                and (only is not None or dest.isnan().all()), f"invalid or overlapping role {src_key}")
        dest.copy_(decoded[:rows])


def _student_model(root, config, modules, mapping, wires, factory, device, tables=None, extend=None, map_name=None):
    """Load the stock skeleton or a caller's matching module, then let extend add modules. Decode frozen roles."""
    from safetensors import safe_open

    config = config.copy()
    config.pop("quantization_config")
    if factory is None:
        from .streaming_skeleton import build_streaming_skeleton, load_streaming_config_from_bytes
        cfg = load_streaming_config_from_bytes(str(root), codec.encoded(config))
        cfg.use_cache = False
        model = build_streaming_skeleton(cfg, multimodal=False)
    else:
        model = factory(config)
    if extend is not None:
        extend(model)
    state = {}
    for file in sorted(set(mapping.values())):
        with safe_open(root / file, framework="pt") as shard:
            for name in shard.keys():
                if name not in wires:
                    live = name if map_name is None else map_name(name)
                    if live is None:
                        continue
                    require(live not in state, f"duplicate live tensor {live}")
                    state[live] = shard.get_tensor(name).to(device, copy=True)
    _decode_wires(root, modules, mapping, device, tables, state, model.state_dict(), map_name=map_name)
    text_cfg = config.get("text_config")
    tied = config.get("tie_word_embeddings") or (isinstance(text_cfg, dict) and text_cfg.get("tie_word_embeddings"))
    if tied and "lm_head.weight" not in state:
        state["lm_head.weight"] = state["model.embed_tokens.weight"]
    model.load_state_dict(state, strict=True, assign=True)
    return model.to(device)


def _write_updates(root, model, names, mapping, digests, live_to_source=None):
    from safetensors.torch import _TYPES

    params = dict(model.named_parameters())
    source_to_live = {} if live_to_source is None else {live_to_source[name]: name for name in names}
    source_names = names if live_to_source is None else list(source_to_live)
    updated = {}
    for name, (info, span) in tensor_parts(root, mapping, source_names, {}).items():
        data = params[source_to_live.get(name, name)].detach().cpu().contiguous()
        require(data.dtype == _TYPES[info["dtype"]] and list(data.shape) == info["shape"], f"layout changed for {name}")
        raw = tensor_payload_buffer(data)
        digest = bytes_sha256hex(raw)
        if digest != digests[name]:
            write_tensor_span(span, raw, name)
            updated[name] = digest
    return updated


def distill_checkpoint(checkpoint, output, train, held_out, config=QadConfig(), *, model_factory=None, device="cpu",
                       diag_sv_codec=None, parameter_prefixes: tuple[str, ...] | None = None,
                       trainable_filter: TrainableFilter | None = None):
    """Publish a new directory only after the held-out check and independent tensor verification."""
    codec_fns = (diag_sv_codec or load_diag_sv_codec()) if config.tune_diag_sv else None
    train_rows, teacher, train_sha = _teacher_split(train)
    eval_rows, other, eval_sha = _teacher_split(held_out)
    require(teacher == other, "teacher checkpoints differ")

    def fit(model, retained, controller):
        result = run_qad(model, train_rows, eval_rows, config, retained=retained, parameter_prefixes=parameter_prefixes,
                         trainable_filter=trainable_filter, diag_sv_controller=controller)
        return result, lambda: dict(zip(("train_kl_after", "eval_kl_after"), (
            _measure_qad(model, split, config, device, {result.kl_mode}) for split in (train_rows, eval_rows))))

    return publish_qad(checkpoint, output, config, fit, schema="prismaquant.pact_qad.receipt.v1", codec_fns=codec_fns,
                       model_factory=model_factory, device=device, teacher_sha256=teacher,
                       train_index_sha256=train_sha, eval_index_sha256=eval_sha)


def publish_qad(checkpoint, output, config, fit, *, schema, codec_fns=None, model_factory=None, device="cpu",
                extend=None, scope=None, map_name=None, **fields):
    """Fit a staged copy. fit(model, retained, controller) returns the result and a function that measures again.

    With a scope prefix, only retained tensors and DIAG_SV wires under it may change. Other tensors keep their digests.
    When map_name is set, it maps checkpoint keys to live skeleton names (or None to skip loading) while preserving
    source keys for verification and writes.
    """
    source, output = Path(checkpoint).resolve(strict=True), Path(output).absolute()
    require(not output.exists() and not output.resolve().is_relative_to(source), "output must be new and outside the source")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".qad-") as tmp:
        root = Path(tmp)
        mapping, digests, content, tables = _stage_checkpoint(source, root)
        base = _checkpoint_digest(root, content)
        cfg = loader_json((root / CONFIG).read_bytes())
        manifest = loader_json((root / MANIFEST).read_bytes())
        modules = manifest["modules"]
        wires = _wire_parts(root, mapping, cfg, modules, digests, tables)
        tuned = {owner: module for owner, module in modules.items() if owner.startswith(scope or "")}
        slots, skipped = collect_diag_sv_slots(root, tuned, mapping, codec_fns=codec_fns) if codec_fns else ([], 0)
        controller = DiagSvController(slots, device)
        torch.manual_seed(config.seed)
        model = _student_model(root, cfg, modules, mapping, wires, model_factory, device, tables, extend, map_name)
        live_to_source = None
        retained = mapping.keys() - wires.keys()
        if map_name is not None:
            live_to_source = {}
            for src_key in retained:
                live = map_name(src_key)
                if live is not None:
                    require(live not in live_to_source, f"duplicate live tensor {live}")
                    live_to_source[live] = src_key
            retained = live_to_source.keys()
        result, measure_again = fit(model, retained, controller)
        updates = _write_updates(root, model, result.trainable_tensor_names, mapping, digests, live_to_source)
        wire_updates = {}
        if slots:
            wire_updates, changed, dirty = rewrite_diag_sv_wires(
                root, manifest, mapping, digests, tables, slots, map(controller.new_sv, slots),
                codec_fns=codec_fns, retained_updates=updates)
            require(changed == result.diag_sv_changed, "DIAG_SV role count differs")
            if dirty:
                (root / MANIFEST).write_bytes(codec.encoded(manifest))
        require(updates or wire_updates, "no checkpoint bytes changed")
        require(all(key.startswith(scope or "") for key in updates.keys() | wire_updates.keys()),
                f"QAD changed a tensor outside {scope}")
        expected = digests | updates | wire_updates
        from tessera.shared_alphabet import SIDECAR_NAME
        require(authenticated_tables(root) == tables, "shared alphabets changed during QAD")
        observed = shipcard.verify_safetensors_content_once(
            root, expected_weight_manifest=None, expected_tensor_sha256=expected | {k: k for k in tables},
            expected_tensor_to_file=mapping | dict.fromkeys(tables, SIDECAR_NAME), expected_files=content["files"])
        before = {k: digests[k] for k in wires if k not in wire_updates}
        frozen_bytes = sum(end - start for k, (_, (_, start, end)) in wires.items() if k in before)
        if before:
            verify_frozen_wires(before, {k: observed["files"][mapping[k]]["tensor_sha256"][k] for k in before})
        if scope is not None:
            body = {k: digests[k] for k in digests if not k.startswith(scope)}
            identical = body == {k: observed["files"][mapping[k]]["tensor_sha256"][k] for k in body}
            require(identical, f"a tensor outside {scope} changed")
            fields["body_tensors_identical"] = identical
        if config.tune_diag_sv:
            modules = loader_json((root / MANIFEST).read_bytes())["modules"]
            _wire_parts(root, mapping, cfg, modules, expected, tables)
            result = replace(result, diag_sv_skipped_unsupported=skipped)
        if wire_updates:
            # Scaling an already rounded BF16 row can differ from rounding the decoded replacement.
            state = model.state_dict()
            _decode_wires(root, modules, mapping, device, tables, state, state, only=wire_updates, map_name=map_name)
            after = measure_again()
            require(after["eval_kl_after"] < result.eval_kl_before, "held-out KL did not improve after reload")
            result = replace(result, **after, eval_kl_delta=after["eval_kl_after"] - result.eval_kl_before)
        content = shipcard.safetensors_content_receipt_manifest(observed)
        (root / WEIGHT_CONTENT).write_bytes(codec.encoded(content))
        quant_path = root / "quant_config.json"
        if quant_path.is_file():
            quant = loader_json(quant_path.read_bytes())
            if "weight_content_manifest" in (quant.get("provenance") or {}):
                quant["provenance"]["weight_content_manifest"] = content
                quant_path.write_bytes(codec.encoded(quant))
        receipt = dict(schema=schema, base_checkpoint_sha256=base,
                       output_checkpoint_sha256=_checkpoint_digest(root, content), **fields,
                       frozen_wire_count=len(before), frozen_wire_bytes=frozen_bytes,
                       frozen_wire_digest_sha256=codec.sha256(before), frozen_wires_identical=True,
                       updated_tensor_digests=updates, diag_sv_updated_wire_digests=wire_updates, **asdict(result), **asdict(config))
        (root / RECEIPT).write_bytes(codec.encoded(receipt))
        parent = os.open(output.parent, os.O_DIRECTORY)
        try:
            rename_new_at(parent, root.name, output.name)
        finally:
            os.close(parent)
        return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--train", required=True, type=Path, help="Directory with ids.safetensors and teacher_logits.json")
    parser.add_argument("--held-out", required=True, type=Path, help="Disjoint teacher directory")
    parser.add_argument("--model-factory", type=resolve_name, help="Trusted module:callable(config) for a custom skeleton")
    parser.add_argument("--device", default="cpu")
    for key, value in asdict(QadConfig()).items():
        options = (dict(action=argparse.BooleanOptionalAction) if type(value) is bool
                   else dict(type=float if value is None else type(value)))
        parser.add_argument("--" + key.replace("_", "-"), default=value, **options)
    args = vars(parser.parse_args(argv))
    config = QadConfig(**{key: args.pop(key) for key in asdict(QadConfig())})
    print(codec.text(distill_checkpoint(**args, config=config)))


if __name__ == "__main__":
    main()
