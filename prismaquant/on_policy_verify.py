"""Pure verification leaf for on-policy calibration and held-out evaluation traces."""
from __future__ import annotations

import json
from pathlib import Path
import re

from . import on_policy_prompts
from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex, is_sha256hex
from .on_policy_prompts import (NGRAM_N, PACK_VERSION, SPLITS, prompt_ngrams,
                                prompt_pack_sha256, prompt_text)

SCHEMA = "prismaquant.on_policy_trace.v1"
#: PACT spec key per split role: the trace that is ``fit_ids`` and the one that is ``gate_ids``.
SPEC_KEYS = {"calibration": "fit_trace", "held_out_eval": "gate_trace"}
SPAN_SPLITS = {"calibration": "fit", "held_out_eval": "gate"}
#: The files ``write_trace`` publishes per split, by pin name.
PUBLISHED_FILES = {"ids": "ids.safetensors", "calibration": "calibration.json", "manifest": "manifest.json"}
IMAGE_REFERENCE = re.compile(r"[^\s@]+@sha256:[0-9a-f]{64}")
#: The ``serving.backend`` that each ``generate --backend`` records. A manifest carries both names.
SERVING_BACKENDS = {"hf": "hf", "completions": "/v1/completions", "chat": "/v1/chat/completions"}
#: The manifest fields of a trace whose ids file carries ``completion_mask``: all three or none.
COMPLETION_FIELDS = ("completion_mask_sha256", "completion_tokens", "prompt_tokens")
#: The metrics of a Stage 4 record scored on a completion-masked gate; a record on an unmasked gate has none of them.
COMPLETION_METRICS = frozenset(("eval_mask_scope", "completion_tokens_per_sample", "scored_window_count",
                                "completion_token_count", "prompt_token_count", "prompt_token_fraction", "all_token_ppl",
                                "prompt_nll_mean", "all_token_kl_mean", "prompt_kl_mean", "prompt_share_of_kl"))
#: A ``completion_mask`` argument for ids whose file was not read for one: the ids are bound alone.
UNREAD = object()
#: ``packed`` concatenates sequences across rows; ``unpacked`` holds one coherent sequence per row (no padding).
PACKING_MODES = ("packed", "unpacked")
#: Coherent unpacked calibration (exl3-vs-tessera part 4): 4K rows, at most one BOS each, 512K tokens or more.
UNPACKED_4K_MIN_SEQ_LEN = 4096
UNPACKED_4K_MIN_TOKENS = 524_288
UNPACKED_4K_TOKEN_FLOORS = {
    "unpacked-4k": UNPACKED_4K_MIN_TOKENS,
    "unpacked-4k-1m": 1_048_576,
    "unpacked-4k-2m": 2_097_152,
    "unpacked-4k-4m": 4_194_304,
}


class TraceDisjointnessError(ValueError):
    """A calibration and an evaluation trace may not meet; ``field`` names the first offending field."""

    def __init__(self, field, detail):
        super().__init__(f"on-policy trace disjointness: {field}: {detail}")
        self.field = field


def _row_shas(ids):
    from .tensor_digests import token_ids_int32_sha256

    return [token_ids_int32_sha256([row]) for row in ids]


def completion_mask_sha256(mask):
    """SHA-256 of a completion mask as row-major uint8 bytes; the manifest's ``rows`` and ``seq_len`` bind its shape."""
    import torch

    return bytes_sha256hex(mask.contiguous().cpu().to(torch.uint8).numpy().tobytes())


def bind_ids(manifest, ids, *, completion_mask=UNREAD):
    """Refuse token ids that are not the ones the manifest was written for: integer dtype and token range
    first, then shape, every row digest and the packed digest. ``completion_mask`` is what the same ids file holds
    under that name (``True`` where ``ids`` holds a sampled completion token), or None when it holds none: the file
    and the manifest record a mask or neither does, and a recorded mask is the manifest's. ``UNREAD`` binds the ids alone."""
    import torch

    from .tensor_digests import token_ids_int32_sha256

    ids = ids.cpu()
    if ids.ndim != 2 or ids.dtype not in (torch.int32, torch.int64):
        raise TraceDisjointnessError("dtype", f"token ids must be a 2-D int32/int64 tensor, not {ids.dtype} {list(ids.shape)}")
    if list(ids.shape) != [manifest["rows"], manifest["seq_len"]]:
        raise TraceDisjointnessError("shape", f"ids {list(ids.shape)} differ from manifest "
                                              f"[{manifest['rows']}, {manifest['seq_len']}]")
    if ids.numel() and (int(ids.min()) < 0 or int(ids.max()) >= 2 ** 31):
        raise TraceDisjointnessError("token_range", "token ids outside the nonnegative int32 domain")
    if _row_shas(ids) != manifest["row_sha256"]:
        raise TraceDisjointnessError("row_sha256", "token rows differ from the manifest's rows")
    if token_ids_int32_sha256(ids) != manifest["packed_ids_sha256"]:
        raise TraceDisjointnessError("packed_ids_sha256", "differs from the digest of the token ids")
    unpacked = manifest.get("packing") == "unpacked"
    if unpacked and not _unpacked_fields(manifest):
        raise TraceDisjointnessError("bos_token_id", "an unpacked manifest declares one sequence per row and its BOS")
    if unpacked and manifest["bos_token_id"] is not None:
        bos = manifest["bos_token_id"]
        if (int((ids[:, 1:] == bos).sum()) or not _bounded_count(manifest.get("max_bos_per_row"), 1)
                or int((ids == bos).sum(dim=1).max()) != manifest["max_bos_per_row"]):
            raise TraceDisjointnessError("bos_token_id", "an unpacked row holds BOS only at its first position, as counted")
    if completion_mask is UNREAD:
        return
    if (completion_mask is None) != ("completion_mask_sha256" not in manifest) or unpacked and completion_mask is None:
        raise TraceDisjointnessError("completion_mask", "the ids file and the manifest must both record it or neither")
    if completion_mask is None:
        return
    mask = completion_mask.cpu()
    if mask.ndim != 2 or mask.dtype != torch.bool or mask.shape != ids.shape or not bool(mask[:, 1:].any()):
        raise TraceDisjointnessError("completion_mask", "must be a 2-D bool tensor shaped like the ids with a completion target")
    completion = int(mask.sum())
    if (completion_mask_sha256(mask) != manifest.get("completion_mask_sha256")
            or [completion, mask.numel() - completion] != [manifest.get("completion_tokens"), manifest.get("prompt_tokens")]):
        raise TraceDisjointnessError("completion_mask_sha256", "the mask or its counts differ from the manifest")
    if unpacked and (bool(mask[:, 0].any()) or bool((mask[:, :-1] & ~mask[:, 1:]).any())
                     or not bool(mask[:, 1:].any(dim=1).all())):
        raise TraceDisjointnessError("completion_mask", "an unpacked row is one prompt followed by one completion")


def _bounded_count(value, most=None):
    return type(value) is int and value >= 0 and (most is None or value <= most)


def _unpacked_fields(manifest):
    """An unpacked trace declares one sequence per row and its BOS: a token id with at most one per row, or None
    (a tokenizer without BOS) with zero."""
    bos, most = manifest.get("bos_token_id"), manifest.get("max_bos_per_row")
    return (manifest.get("packing") == "unpacked" and type(manifest.get("max_sequences_per_row")) is int
            and manifest["max_sequences_per_row"] == 1 and {"bos_token_id", "max_bos_per_row"} <= manifest.keys()
            and _bounded_count(most, 0 if bos is None else 1) and (bos is None or _bounded_count(bos)))


def _manifest_fields(manifest, role, split):
    """One manifest checked against what its split must be: the versioned bank, the pinned n-gram policy, its
    own counts and digests, and the model, checkpoint and serving identities it records."""
    if manifest.get("split_role") != split:
        raise TraceDisjointnessError(f"{role}.split_role", f"{manifest.get('split_role')!r} is not {split!r}")
    need = ("schema", "model_id", "tokenizer_sha256", "checkpoint", "serving", "backend", "prompt_pack",
            "used_prompt_ids", "rows", "seq_len", "row_sha256", "packed_ids_sha256")
    missing = [k for k in need if k not in manifest]
    if missing or manifest["schema"] != SCHEMA:
        raise TraceDisjointnessError(f"{role}.schema", f"missing {missing} or schema is not {SCHEMA}")
    rows, shas = manifest["rows"], manifest["row_sha256"]
    if (type(rows) is not int or rows < 1 or type(manifest["seq_len"]) is not int or manifest["seq_len"] < 1
            or not isinstance(shas, list) or len(shas) != rows or not all(map(is_sha256hex, shas))
            or not is_sha256hex(manifest["packed_ids_sha256"]) or not is_sha256hex(manifest["tokenizer_sha256"])):
        raise TraceDisjointnessError(f"{role}.rows", "rows, seq_len and digests are malformed")
    if any(k in manifest for k in COMPLETION_FIELDS):
        digest, completion, prompt = (manifest.get(k) for k in COMPLETION_FIELDS)
        if (not is_sha256hex(digest) or type(completion) is not int or type(prompt) is not int or completion < 1
                or prompt < 0 or completion + prompt != rows * manifest["seq_len"]):
            raise TraceDisjointnessError(f"{role}.completion_mask", f"needs all of {COMPLETION_FIELDS}, counting every position")
    packing = manifest.get("packing", "packed")
    if packing not in PACKING_MODES:
        raise TraceDisjointnessError(f"{role}.packing", f"{packing!r} is not one of {PACKING_MODES}")
    if packing == "unpacked" and (
            not _unpacked_fields(manifest) or manifest.get("sequences") != rows or not _bounded_count(manifest.get("sequences"))
            or not _bounded_count(manifest.get("skipped_short_sequences")) or not all(k in manifest for k in COMPLETION_FIELDS)):
        raise TraceDisjointnessError(f"{role}.packing", "an unpacked trace records one sequence per row, its completion "
                                     "mask, its skipped sequences, its bos_token_id and at most one BOS per row")
    checkpoint = manifest["checkpoint"]
    if (not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("files"), dict)
            or "config.json" not in checkpoint["files"] or checkpoint.get("sha256") != codec.sha256(checkpoint["files"])):
        raise TraceDisjointnessError(f"{role}.checkpoint", "needs config.json and a files digest it matches")
    serving, backend = manifest["serving"], manifest["backend"]
    # The server rules below follow serving.backend, so the two names must be one row of the table.
    if (not isinstance(serving, dict) or not isinstance(backend, str) or backend not in SERVING_BACKENDS
            or serving.get("backend") != SERVING_BACKENDS[backend]):
        raise TraceDisjointnessError(f"{role}.serving", f"backend and serving.backend must be one pair of {SERVING_BACKENDS}")
    if serving["backend"] != "hf":  # the rules the server samplers enforce: an immutable image, one served model
        name, answered = serving.get("served_model_name"), serving.get("response_models")
        if (not IMAGE_REFERENCE.fullmatch(str(serving.get("image"))) or not isinstance(name, str) or not name
                or not isinstance(answered, list) or set(answered) != {name}):
            raise TraceDisjointnessError(f"{role}.serving", "needs an image@sha256 digest and responses from only the served model")
    pack, bank = manifest["prompt_pack"], on_policy_prompts.prompt_bank(split)
    if not isinstance(pack, dict):
        raise TraceDisjointnessError(f"{role}.prompt_pack", "must be an object")
    if pack.get("id") != f"on_policy_v{PACK_VERSION}/{split}":
        raise TraceDisjointnessError(f"{role}.prompt_pack.id", f"{pack.get('id')!r} is not this split's versioned bank")
    if pack.get("prompts") != bank or not bank:
        raise TraceDisjointnessError(f"{role}.prompt_pack.prompts", "differs from the split's versioned prompt bank")
    if pack.get("sha256") != prompt_pack_sha256(bank):
        raise TraceDisjointnessError(f"{role}.prompt_pack.sha256", "differs from the bank it names")
    if pack.get("ngram_n") != NGRAM_N:
        raise TraceDisjointnessError(f"{role}.prompt_pack.ngram_n", f"{pack.get('ngram_n')!r} is not the pinned {NGRAM_N}")
    used = manifest["used_prompt_ids"]
    if not isinstance(used, list) or not used or not set(used) <= {p["prompt_id"] for p in bank}:
        raise TraceDisjointnessError(f"{role}.used_prompt_ids", "must be a nonempty subset of the split's bank")
    return pack


def verify_disjoint(calibration, held_out, *, calibration_ids=None, held_out_ids=None, calibration_mask=UNREAD,
                    held_out_mask=UNREAD):
    """Zero overlap between a calibration manifest and a held-out evaluation manifest, or a named refusal.

    Tokens are checked when supplied: the ids must be the manifest's own rows, and a mask read from their file
    (``bind_ids``) the manifest's own mask. Completion tokens are not
    n-gram checked, because the chat template, ``<think>`` and tool-call tokens repeat in every sample;
    prompts are, at the pinned ``NGRAM_N`` words, and packed rows are compared exactly. Each manifest must also equal
    its split's versioned prompt bank, so a manifest cannot weaken the comparison it is checked by.
    """
    packs = {}
    for role, manifest, split in (("calibration", calibration, "calibration"), ("held_out", held_out, "held_out_eval")):
        packs[role] = _manifest_fields(manifest, role, split)
    for field in ("model_id", "tokenizer_sha256", "serving", "checkpoint"):
        if calibration[field] != held_out[field]:
            raise TraceDisjointnessError(field, f"{calibration[field]!r} != {held_out[field]!r}")
    if (calibration.get("packing") == held_out.get("packing") == "unpacked"
            and calibration["bos_token_id"] != held_out["bos_token_id"]):
        raise TraceDisjointnessError("bos_token_id", "one tokenizer declares one BOS in both splits")
    cal, held = packs["calibration"], packs["held_out"]
    if cal["id"] == held["id"] or cal["sha256"] == held["sha256"]:
        raise TraceDisjointnessError("prompt_pack", "calibration and held-out use one prompt pack")
    n = NGRAM_N
    shared = {p["prompt_id"] for p in cal["prompts"]} & {p["prompt_id"] for p in held["prompts"]}
    if shared:
        raise TraceDisjointnessError("prompt_id", f"overlap {sorted(shared)[:3]}")
    texts = {k: {prompt_text(p) for p in pack["prompts"]} for k, pack in (("calibration", cal), ("held_out", held))}
    if texts["calibration"] & texts["held_out"]:
        raise TraceDisjointnessError("prompt_text", f"overlap {sorted(texts['calibration'] & texts['held_out'])[:1]}")
    grams = set().union(*(prompt_ngrams(t, n) for t in texts["calibration"]))
    for text in sorted(texts["held_out"]):
        hit = grams & prompt_ngrams(text, n)
        if hit:
            raise TraceDisjointnessError("prompt_ngram", f"{n}-word overlap {' '.join(sorted(hit)[0])!r}")
    for manifest, ids, mask in ((calibration, calibration_ids, calibration_mask), (held_out, held_out_ids, held_out_mask)):
        if ids is not None:
            bind_ids(manifest, ids, completion_mask=mask)
    if set(calibration["row_sha256"]) & set(held_out["row_sha256"]):
        raise TraceDisjointnessError("row_sha256", "an identical packed token row appears in both traces")


def require_unpacked_4k_trace(manifest, *, min_seq_len=UNPACKED_4K_MIN_SEQ_LEN, min_tokens=UNPACKED_4K_MIN_TOKENS):
    """Refuse calibration that is not coherent unpacked rows of ``min_seq_len`` or more, ``min_tokens`` in all."""
    seq_len, rows = manifest.get("seq_len"), manifest.get("rows")
    if (not _unpacked_fields(manifest) or not _bounded_count(seq_len) or not _bounded_count(rows) or seq_len < min_seq_len
            or rows * seq_len < min_tokens):
        raise TraceDisjointnessError("packing", f"needs unpacked rows of at least {min_seq_len} tokens, at least "
                                                f"{min_tokens} tokens in all and at most one BOS per row")
    return manifest


def _spans(manifest):
    width, corpus = manifest["seq_len"], manifest["prompt_pack"]["id"]
    return [dict(corpus=corpus, document=manifest["split_role"], start=i * width, end=(i + 1) * width)
            for i in range(manifest["rows"])]


def load_trace(root: Path):
    """``(manifest, ids)`` read back from ``write_trace`` output, each bound to its pinned bytes, to its
    ``calibration.json`` identity record and to the ``source_token_spans`` it carries."""
    from safetensors import safe_open
    from safetensors.torch import load

    manifest = json.loads((root / "manifest.json").read_bytes())
    raw = (root / "ids.safetensors").read_bytes()
    if bytes_sha256hex(raw) != manifest["ids_file_sha256"]:
        raise TraceDisjointnessError("ids_file_sha256", f"{root}/ids.safetensors is not the file the manifest names")
    tensors = load(raw)
    ids = tensors["input_ids"]
    bind_ids(manifest, ids, completion_mask=tensors.get("completion_mask"))
    expected = dict(text_sha256=manifest["text_sha256"], fit_tokens=ids.numel(), fit_ids_sha256=manifest["packed_ids_sha256"])
    if json.loads((root / "calibration.json").read_bytes()) != expected:
        raise TraceDisjointnessError("calibration.json", "differs from the identity of the manifest's tokens")
    with safe_open(str(root / "ids.safetensors"), framework="pt") as reader:
        if json.loads(reader.metadata()["source_token_spans"]) != _spans(manifest):
            raise TraceDisjointnessError("source_token_spans", "file metadata differs from the manifest's windows")
    return manifest, ids


def verify_published_traces(root: Path):
    """Everything ``generate`` published under ``root``: each file against ``pins.json``, each split against its own
    manifest and calibration record, the joint spans file, and the pair against the disjointness contract."""
    pins = json.loads((root / "pins.json").read_bytes())

    def check(label, pin, path):
        """One pin must name exactly the file this function loads, with that file's bytes and digest."""
        if (not isinstance(pin, dict) or set(pin) != {"path", "sha256", "byte_count"} or pin["path"] != path.name
                or bytes_sha256hex(path.read_bytes()) != pin["sha256"] or path.stat().st_size != pin["byte_count"]):
            raise TraceDisjointnessError(f"pins.{label}", f"{path.relative_to(root)} is not the file its pin names")

    if set(pins) != {*SPLITS, "source_token_spans"} or any(set(pins[s]) != set(PUBLISHED_FILES) for s in SPLITS):
        raise TraceDisjointnessError("pins", "pins.json must pin exactly each split's ids, calibration and manifest and the joint spans")
    for split in SPLITS:
        for name, filename in PUBLISHED_FILES.items():
            check(f"{split}.{name}", pins[split][name], root / split / filename)
    loaded = {s: load_trace(root / s) for s in SPLITS}
    check("source_token_spans", pins["source_token_spans"], root / "source_token_spans.json")
    contract = {SPAN_SPLITS[s]: dict(ids_sha256=loaded[s][0]["ids_file_sha256"], rows=_spans(loaded[s][0])) for s in SPLITS}
    if json.loads((root / "source_token_spans.json").read_bytes()) != contract:
        raise TraceDisjointnessError("source_token_spans.json", "differs from the manifests' windows")
    (cal, cal_ids), (held, held_ids) = (loaded[s] for s in SPLITS)
    verify_disjoint(cal, held, calibration_ids=cal_ids, held_out_ids=held_ids)
    return cal, held


def completion_scope(gate_ids, mask):
    """The scope fields of every Stage 4 record scored on the gate windows ``gate_ids`` with ``completion_mask``
    ``mask``, or None for an unmasked gate. The mask needs one bool per gate token and completion targets in two
    windows, so that the per-window KL has a standard error."""
    import torch

    if mask is None:
        return None
    if (not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or mask.ndim != 2 or mask.shape != gate_ids.shape
            or mask.shape[1] < 2 or int(mask[:, 1:].any(1).sum()) < 2):
        raise ValueError("gate completion_mask needs one bool per gate token and completion targets in two windows")
    counts = [int(row[1:].sum()) for row in mask]
    targets = mask.shape[0] * (mask.shape[1] - 1)
    return dict(eval_mask_scope="completion", completion_tokens_per_sample=counts, completion_token_count=sum(counts),
                scored_window_count=sum(map(bool, counts)), prompt_token_count=targets - sum(counts),
                prompt_token_fraction=(targets - sum(counts)) / targets)


def window_weights(metrics, scope, name):
    """Each scored window's weight in a record's held-out means: its completion targets on a masked gate, else 1.
    The record carries exactly the gate's ``scope`` (``completion_scope``) with the same JSON types, or, on an
    unmasked gate, no completion metric."""
    if scope is None:
        if COMPLETION_METRICS & metrics.keys():
            raise ValueError(f"{name}: completion-scoped metrics on an unmasked gate")
        return [1] * metrics["eval_window_count"]
    if codec.text({k: metrics.get(k) for k in scope}) != codec.text(scope):  # JSON text: True is not 1
        raise ValueError(f"{name}: completion scope differs from the gate's completion_mask")
    return [c for c in scope["completion_tokens_per_sample"] if c]


def source_checkpoint_sha256(checkpoint) -> str:
    """The value a PACT scope calls ``checkpoint_sha256``: the one weight shard's digest, or the digest of the shard map."""
    shards = {name: sha for name, sha in checkpoint["files"].items() if name.endswith(".safetensors")}
    if not shards or not all(map(is_sha256hex, shards.values())):
        raise TraceDisjointnessError("checkpoint", "needs a weight shard, and 64 lowercase hex digits for each shard")
    return next(iter(shards.values())) if len(shards) == 1 else codec.sha256(shards)
