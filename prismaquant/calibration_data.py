"""Shared calibration-data helpers for production measurement paths."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import islice
import json
from math import prod
import os
from pathlib import Path
import random
import stat

import torch

from .digests import bytes_sha256hex, is_sha256hex, text_sha256hex
from .source_read_plan import safetensors_prefix_length


def text_sha256(text: str) -> str:
    return text_sha256hex(str(text))


def token_ids_sha256(batches: Sequence) -> str:
    from .tensor_digests import token_ids_int32_sha256

    return token_ids_int32_sha256(batches)


def calibration_identity(text: str, batches: Sequence, *, fit_tokens: int, **extra) -> dict:
    """Bind both the corpus and the token IDs that the model received."""
    from .hessian_capture import HESSIAN_IDENTITY_FIELDS

    identity = {"text_sha256": text_sha256(text), "fit_tokens": int(fit_tokens),
                "fit_ids_sha256": token_ids_sha256(batches)}
    if identity.keys() != set(HESSIAN_IDENTITY_FIELDS):
        raise ValueError("calibration fields differ from the Hessian identity contract")
    return {**extra, **identity}


def _read_calibration_payload(path: Path, expected_sha256: str) -> bytes:
    """One calibration artifact, staged-pinned under the active tier policy.

    The generic reader (``staged_whole_file.read_staged_whole_file``) under
    the ``calibration`` label, so every refusal keeps its historical name.
    """
    from .staged_whole_file import read_staged_whole_file

    return read_staged_whole_file(path, expected_sha256, label="calibration")


def load_vision_calibration(path, *, expected_sha256):
    """Read the pinned, preprocessed image batch for resident GLM calibration."""
    from safetensors.torch import load

    from .staged_tier_policy import policy_is_active

    if not is_sha256hex(expected_sha256):
        raise ValueError("vision calibration requires its independent SHA256")
    path = Path(path)
    if policy_is_active():
        raw = _read_calibration_payload(path, expected_sha256)
    else:
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK), "rb") as artifact:
            if not stat.S_ISREG(os.fstat(artifact.fileno()).st_mode):
                raise ValueError("vision calibration requires a regular file")
            raw = artifact.read()
    if bytes_sha256hex(raw) != expected_sha256:
        raise ValueError("vision calibration SHA256 mismatch")
    tensors = load(raw)
    if set(tensors) != {"pixel_values", "image_grid_thw"}:
        raise ValueError("vision calibration requires pixel_values and image_grid_thw")
    pixels, grid = tensors["pixel_values"], tensors["image_grid_thw"]
    if (pixels.ndim != 2 or not pixels.numel()
            or pixels.dtype not in (torch.float32, torch.bfloat16, torch.float16)
            or not bool(pixels.isfinite().all())
            or grid.ndim != 2 or grid.shape[1] != 3 or not grid.shape[0]
            or grid.dtype != torch.int64 or not bool((grid > 0).all())
            or sum(map(prod, grid.tolist())) != pixels.shape[0]):
        raise ValueError("vision calibration requires finite patch rows and matching positive image grids")
    return pixels, grid


def _decode_calibration_buffer(raw: bytes) -> tuple[torch.Tensor, dict]:
    """The pinned ``(calibration_ids, provenance)`` out of staged bytes.

    Tensor decoding is the installed public bytes decoder
    (``safetensors.torch.load``) — the canonical parser, which rejects
    noncontiguous and trailing framing a span reader would accept — never
    a private reimplementation. Only the ``calibration_provenance``
    metadata still comes from a bounded header extraction. The decoded
    tensors retain decoder-owned storage and stay valid after the lease
    releases. The reader freezes its bytearray once; the public decoder
    manages its own allocations, so this is not a zero-copy guarantee.
    Structural problems are the offline contract's
    ValueErrors, exactly as the ``safe_open`` path reports them (the
    decoders' own exception types are wrapped, never compared).
    """
    from .residency_shard_reader import MAX_HEADER_BYTES

    from safetensors.torch import load

    header_bytes = safetensors_prefix_length(
        raw[:8], len(raw), max_bytes=MAX_HEADER_BYTES,
        short_error="exact calibration input has no safetensors header length",
        range_error="exact calibration input header length is out of range")
    try:
        header = json.loads(raw[8:8 + header_bytes])
    except ValueError as exc:
        raise ValueError("exact calibration input header is not an object") from exc
    if type(header) is not dict:
        raise ValueError("exact calibration input header is not an object")
    try:
        provenance = json.loads(header["__metadata__"]["calibration_provenance"])
    except (TypeError, KeyError, ValueError) as exc:
        raise ValueError("exact calibration input requires calibration_provenance JSON") from exc
    try:
        tensors = load(bytes(raw))
    except Exception as exc:
        raise ValueError(
            "exact calibration input is not a decodable safetensors artifact") from exc
    if set(tensors) != {"calibration_ids"}:
        raise ValueError("exact calibration input requires only calibration_ids")
    return tensors["calibration_ids"], provenance


def _validate_calibration_draw(ids, provenance, *, artifact_sha256, n_samples, seqlen):
    """The offline draw contract, shared by both read paths.

    dtype/shape/domain/provenance/draw-hash checks and both identity hash
    conventions, exactly as the legacy reader reports them.
    """
    if ids.dtype != torch.int64 or list(ids.shape) != [n_samples, seqlen] or ids.numel() == 0:
        raise ValueError("exact calibration input dtype/shape differs from requested draw")
    if bool((ids < 0).any()) or bool((ids > torch.iinfo(torch.int32).max).any()):
        raise ValueError("exact calibration token IDs exceed the nonnegative int32 identity domain")
    if not isinstance(provenance, dict):
        raise ValueError("exact calibration provenance must be an object")
    draw_sha256 = bytes_sha256hex(ids.to(torch.int32).numpy().tobytes())
    if (any(type(provenance.get(field)) is not int
            for field in ("fit_tokens", "nsamples", "seqlen"))
            or provenance.get("fit_ids_sha256") != draw_sha256
            or provenance.get("fit_tokens") != ids.numel()
            or provenance.get("nsamples") != n_samples
            or provenance.get("seqlen") != seqlen):
        raise ValueError("exact calibration input differs from declared draw provenance")
    return ids, {
        "schema": "prismaquant.calibration_input.v1", "artifact_sha256": artifact_sha256,
        "calibration_sha256": bytes_sha256hex(ids.contiguous().numpy().tobytes()),
        "shape": list(ids.shape), "dtype": str(ids.dtype), "provenance": provenance,
    }


def load_calibration_input(path, *, expected_sha256, n_samples, seqlen):
    """Load an independently pinned token draw without invoking a sampler.

    The campaign's ``fit_ids_sha256`` hashes int32 token bytes; joint AURA
    hashes the actual int64 tensor. Preserve and check both conventions.
    This is explicit artifact preparation, outside the measurement hot path.

    Under the active staged-tier policy the artifact comes off the stage
    through a lifetime-pinned SSD window (never the pool) and decodes from the same owned bytes the
    digest verifies; inactive policy keeps the legacy pool read exactly.
    """
    from safetensors import safe_open

    from .staged_tier_policy import policy_is_active

    if not is_sha256hex(expected_sha256):
        raise ValueError("exact calibration input requires its independent SHA256")
    path = Path(path)
    if policy_is_active():
        from .staged_lease import LeaseRefused

        raw = _read_calibration_payload(path, expected_sha256)
        artifact_sha256 = bytes_sha256hex(raw)
        if artifact_sha256 != expected_sha256:
            raise LeaseRefused("calibration-staged-digest-divergent",
                               kind="integrity")
        ids, provenance = _decode_calibration_buffer(raw)
        return _validate_calibration_draw(
            ids, provenance, artifact_sha256=artifact_sha256,
            n_samples=n_samples, seqlen=seqlen)
    artifact_sha256 = bytes_sha256hex(path.read_bytes())
    if artifact_sha256 != expected_sha256:
        raise ValueError("exact calibration input artifact SHA256 mismatch")
    with safe_open(str(path), framework="pt", device="cpu") as stream:
        if set(stream.keys()) != {"calibration_ids"}:
            raise ValueError("exact calibration input requires only calibration_ids")
        try:
            provenance = json.loads(stream.metadata()["calibration_provenance"])
        except (TypeError, KeyError, ValueError) as exc:
            raise ValueError("exact calibration input requires calibration_provenance JSON") from exc
        ids = stream.get_tensor("calibration_ids")
    ids, receipt = _validate_calibration_draw(
        ids, provenance, artifact_sha256=artifact_sha256,
        n_samples=n_samples, seqlen=seqlen)
    # Refuse a file replacement between its digest check and tensor loading.
    if bytes_sha256hex(path.read_bytes()) != artifact_sha256:
        raise ValueError("exact calibration input changed while loading")
    return ids, receipt


def load_calibration_corpus(path, *, expected_sha256: str) -> str:
    """Decode actual UTF-8 corpus bytes bound by the pinned draw's provenance."""
    from .staged_tier_policy import policy_is_active
    from .staged_whole_file import read_staged_whole_file

    if not is_sha256hex(expected_sha256):
        raise ValueError("exact calibration corpus requires its provenance SHA256")
    path = Path(path)
    raw = (read_staged_whole_file(path, expected_sha256, label="calibration-corpus")
           if policy_is_active() else path.read_bytes())
    if bytes_sha256hex(raw) != expected_sha256:
        raise ValueError("exact calibration corpus SHA256 mismatch")
    text = raw.decode("utf-8")
    if not text.strip():
        raise ValueError("exact calibration corpus must contain real text")
    return text


#: Documents one tokenizer call encodes: the most an early exit encodes in vain.
TOKENIZER_BATCH = 64


def _document_token_ids(tokenizer, texts, **options):
    """Yield each text's token ids, in the order of ``texts``.

    A fast tokenizer encodes a batch on its own Rust threads and returns the
    rows in input order, without padding, so each row is the single call's. The
    next batch waits for the consumer. Another tokenizer gets one text at a time and
    only the options that every caller always passed; it may return lists or tensors,
    as an attribute or as a mapping's item.
    """
    fast = getattr(tokenizer, "is_fast", False) is True
    texts = iter(texts)
    while batch := list(islice(texts, TOKENIZER_BATCH if fast else 1)):
        if fast:
            yield from tokenizer(batch, truncation=False, **options).input_ids
            continue
        encoded = tokenizer(batch[0], truncation=False, **options)
        ids = encoded["input_ids"] if isinstance(encoded, Mapping) else encoded.input_ids
        ids = ids.tolist() if hasattr(ids, "tolist") else ids
        yield ids[0] if ids and isinstance(ids[0], list) else ids


def _sample_token_windows_from_texts(
    texts: Sequence[str],
    tokenizer,
    n_samples: int,
    seqlen: int,
    *,
    seed: int,
) -> torch.Tensor:
    import random

    rng = random.Random(int(seed))
    order = list(range(len(texts)))
    rng.shuffle(order)
    windows: list[torch.Tensor] = []
    buffer: list[int] = []
    eos = tokenizer.eos_token_id
    documents = (text for idx in order if (text := str(texts[idx]).strip()))
    for ids in _document_token_ids(tokenizer, documents, add_special_tokens=False):
        if not ids:
            continue
        buffer.extend(int(v) for v in ids)
        if eos is not None:
            buffer.append(int(eos))
        while len(buffer) >= int(seqlen) and len(windows) < int(n_samples):
            max_start = len(buffer) - int(seqlen)
            start = rng.randint(0, max_start) if max_start > 0 else 0
            window = buffer[start:start + int(seqlen)]
            windows.append(torch.tensor(window, dtype=torch.long))
            del buffer[:start + int(seqlen)]
        if len(windows) >= int(n_samples):
            break
    if len(windows) < int(n_samples):
        raise RuntimeError(
            f"only built {len(windows)} calibration windows; "
            f"needed {int(n_samples)}"
        )
    return torch.stack(windows, dim=0)


def load_wikitext2_raw(split: str = "train"):
    """Load wikitext-2-raw, tolerant of dataset-id deprecation.

    Newer ``huggingface_hub`` rejects the bare ``"wikitext"`` repo id
    (requires ``namespace/name``), so try the canonical mirror first and
    fall back to the legacy id for older stacks."""
    from datasets import load_dataset

    last = None
    for ds_id in ("Salesforce/wikitext", "wikitext", "mindchain/wikitext-2"):
        try:
            return load_dataset(ds_id, "wikitext-2-raw-v1", split=split)
        except Exception as e:  # try the next id
            last = e
    raise RuntimeError(f"could not load wikitext-2-raw-v1: {last}")


def load_wikitext_calibration_windowed(
    tokenizer,
    n_samples: int,
    seqlen: int,
    *,
    split: str = "train",
    seed: int = 42,
) -> torch.Tensor:
    """Load small WikiText calibration windows without tokenizing the full corpus."""
    ds = load_wikitext2_raw(split=split)
    texts = [row["text"] for row in ds if str(row.get("text", "")).strip()]
    del ds
    return _sample_token_windows_from_texts(
        texts,
        tokenizer,
        n_samples,
        seqlen,
        seed=seed,
    )


def _dtype_from_name(name: str) -> torch.dtype:
    if name in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if name in {"fp16", "float16"}:
        return torch.float16
    if name in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"unsupported dtype {name!r}")


def load_calibration_tokenizer(staged, profile):
    from transformers import AutoTokenizer

    if not profile.trust_remote_code:
        compat = Path(staged) / "tokenizer-compat"
        return AutoTokenizer.from_pretrained(
            compat if compat.is_dir() else staged, trust_remote_code=False, local_files_only=True)
    return AutoTokenizer.from_pretrained(
        staged, trust_remote_code=True, local_files_only=Path(staged).exists())


def load_calibration(tokenizer, source: str, n_samples: int,
                     seqlen: int, *, calib_seed: int = 42,
                     source_documents: list[frozenset[int]] | None = None) -> torch.Tensor:
    """Load calibration from a HuggingFace dataset id, a local .jsonl, or
    a local .txt file. Extensionless regular files are content-sniffed so a
    bind-mounted JSONL at a canonical container path such as ``/dataset``
    remains local. JSONL rows can have either {"text": ...} or
    {"messages": [...]} for chat-style data.
    If source_documents is supplied, append the original local line indices
    for each returned window. Include packed tokens and EOS separators.
    """
    import os

    # A local-file source that does not exist must NOT fall through to the
    # HuggingFace loader. It used to: the `.jsonl`/`.txt` branches were guarded
    # by os.path.exists, so a missing file skipped to the generic `else` and
    # HF reported `Dataset '/home/.../diverse-v1.jsonl' doesn't exist on the
    # Hub` -- an error that names a filesystem path as a dataset id and sends
    # the reader looking for something to download. Nothing is downloadable;
    # the file is simply absent.
    if (source.endswith((".jsonl", ".txt")) or os.path.isabs(source)
            or source.startswith(("./", "../"))) \
            and not os.path.exists(source):
        raise FileNotFoundError(
            f"calibration file not found: {source}\n"
            "This is a local path, not a HuggingFace dataset id, so there is "
            "nothing to download. Either:\n"
            "  * build the default corpus:  python tools/"
            "build_diverse_calibration.py --output <path> --tokenizer <model>\n"
            "  * point DATASET at your own .jsonl ({\"text\": ...} or "
            "{\"messages\": [...]} rows) or .txt (one sample per line)\n"
            "  * point DATASET at a HuggingFace dataset id "
            "(e.g. ultrachat_200k)"
        )

    local_kind: str | None = None
    if source.endswith(".jsonl") and os.path.isfile(source):
        local_kind = "jsonl"
    elif source.endswith(".txt") and os.path.isfile(source):
        local_kind = "txt"
    elif (
        os.path.isfile(source)
        and not os.path.splitext(os.path.basename(source))[1]
    ):
        # Docker commonly mounts one host file at a path-neutral canonical
        # name.  Do not reinterpret that existing regular file as a Hub
        # dataset merely because the container target has no suffix.  Sniff
        # only extensionless files; known alternate local formats retain the
        # generic datasets-loader behavior they had before this contract.
        first_nonempty = ""
        with open(source) as handle:
            for line in handle:
                if line.strip():
                    first_nonempty = line
                    break
        try:
            first_value = json.loads(first_nonempty)
        except (json.JSONDecodeError, TypeError):
            first_value = None
        local_kind = (
            "jsonl"
            if isinstance(first_value, dict)
            and ("text" in first_value or "messages" in first_value)
            else "txt"
        )

    if source_documents is not None and local_kind is None:
        raise ValueError("held-out positions require a local JSONL or text corpus")
    texts: list[str] = []
    text_positions: list[int] = []
    if local_kind == "jsonl":
        with open(source) as f:
            for position, line in enumerate(f):
                if not line.strip():
                    continue
                obj = json.loads(line)
                if "messages" in obj:
                    try:
                        texts.append(tokenizer.apply_chat_template(
                            obj["messages"], tokenize=False))
                        text_positions.append(position)
                    except Exception:
                        # Tokenizer has no chat template (base / pt models
                        # like DSv4-Flash-Base). Fall back to concatenating
                        # the message contents — good enough as calibration
                        # text, mirrors the ultrachat fallback below.
                        parts = []
                        for m in obj["messages"]:
                            if isinstance(m, dict):
                                c = m.get("content")
                                if isinstance(c, str) and c:
                                    parts.append(c)
                        if parts:
                            texts.append("\n\n".join(parts))
                            text_positions.append(position)
                elif "text" in obj:
                    texts.append(obj["text"])
                    text_positions.append(position)
    elif local_kind == "txt":
        with open(source) as f:
            for position, line in enumerate(f):
                if line.strip():
                    texts.append(line.strip())
                    text_positions.append(position)
    elif source == "ultrachat_200k":
        from datasets import load_dataset

        ds = load_dataset("HuggingFaceH4/ultrachat_200k",
                          split="train_sft", streaming=True)
        for row in ds:
            msgs = row.get("messages", [])
            if not msgs:
                continue
            try:
                texts.append(tokenizer.apply_chat_template(msgs, tokenize=False))
            except Exception:
                # Tokenizer has no chat template (base / pt models).
                # Join plain message contents — good enough as calibration.
                parts = []
                for m in msgs:
                    if isinstance(m, dict):
                        c = m.get("content")
                        if isinstance(c, str) and c:
                            parts.append(c)
                if parts:
                    texts.append("\n\n".join(parts))
            if len(texts) >= n_samples * 8:
                break
    else:
        try:
            from datasets import load_dataset
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "Loading HuggingFace calibration datasets requires the "
                "'datasets' package. Local .jsonl and .txt calibration files "
                "do not require it."
            ) from exc
        # Generic HF dataset loader. Handles three common schemas:
        #   1. {"text": "..."} — raw text corpora (pile, wikitext, etc.)
        #   2. {"messages": [...]} — chat-format SFT (ultrachat, tulu-3, etc.)
        #   3. anything else — falls back to first string column
        # Streaming when possible so we don't download the full dataset for
        # just 32 samples.
        try:
            ds = load_dataset(source, split="train", streaming=True)
            stream = True
        except Exception:
            ds = load_dataset(source, split="train")
            stream = False

        # Probe one row to detect schema
        iterator = iter(ds) if stream else ds
        first = next(iterator) if stream else (ds[0] if len(ds) else {})
        schema = None
        if "messages" in first:
            schema = "messages"
        elif "text" in first:
            schema = "text"
        else:
            # pick first string-valued column
            for k, v in first.items():
                if isinstance(v, str):
                    schema = k
                    break
        if schema is None:
            raise ValueError(f"Could not find text or messages field in {source}")
        print(f"[probe] {source} schema: {schema}", flush=True)

        # Re-iterate (we consumed the first row)
        if stream:
            ds = load_dataset(source, split="train", streaming=True)
            iterator = iter(ds)
        else:
            iterator = iter(ds)

        for row in iterator:
            if schema == "messages":
                msgs = row.get("messages") or row.get("conversations") or []
                if not msgs:
                    continue
                try:
                    texts.append(tokenizer.apply_chat_template(msgs, tokenize=False))
                except Exception:
                    # Tokenizer has no chat template (base / pt models)
                    # or the template rejects this message shape.
                    # Fall back to concatenating the message contents —
                    # good enough as calibration text, decouples the
                    # probe from the tokenizer's chat-template state.
                    parts = []
                    for m in msgs:
                        if isinstance(m, dict):
                            c = m.get("content")
                            if isinstance(c, str) and c:
                                parts.append(c)
                    if parts:
                        texts.append("\n\n".join(parts))
            else:
                v = row.get(schema)
                if isinstance(v, str) and v.strip():
                    texts.append(v)
            if len(texts) >= n_samples * 8:
                break

    # Two-pass sampling:
    #   1) first pass picks any sample already >= seqlen tokens
    #   2) fallback packs multiple short samples together (separated by
    #      EOS) to reach seqlen. This makes SFT/chat datasets with short
    #      turns (tulu-3, glaive) usable without lowering seqlen.
    # calib_seed controls (a) which subset of dataset texts is tried (shuffle)
    # and (b) where within each text the seqlen window starts. Default 42
    # preserves historical long-document selection and window offsets.
    # Packing excludes those documents, so a mixed-corpus draw can differ.
    document_order = list(range(len(texts)))
    if calib_seed != 42:
        random.Random(calib_seed).shuffle(document_order)
    rng = random.Random(calib_seed)
    samples = []
    window_documents = []
    used_documents = set()
    for document, ids in zip(document_order, _document_token_ids(
            tokenizer, (texts[document] for document in document_order))):
        if len(ids) < seqlen:
            continue
        start = rng.randint(0, len(ids) - seqlen)
        samples.append(torch.tensor(ids[start:start + seqlen], dtype=torch.long))
        if source_documents is not None:
            window_documents.append(frozenset({text_positions[document]}))
        used_documents.add(document)
        if len(samples) >= n_samples:
            break

    if len(samples) < n_samples:
        eos = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
        # Pack short samples by concatenating with EOS separator
        buf: list[int] = []
        buf_documents: list[int] = []
        short = [document for document in document_order if document not in used_documents]
        for document, ids in zip(short, _document_token_ids(
                tokenizer, (texts[document] for document in short))):
            buf.extend(ids)
            buf.append(eos)
            if source_documents is not None:
                buf_documents.extend([text_positions[document]] * (len(ids) + 1))
            while len(buf) >= seqlen and len(samples) < n_samples:
                samples.append(torch.tensor(buf[:seqlen], dtype=torch.long))
                if source_documents is not None:
                    window_documents.append(frozenset(buf_documents[:seqlen]))
                    buf_documents = buf_documents[seqlen:]
                buf = buf[seqlen:]
            if len(samples) >= n_samples:
                break

    if len(samples) < n_samples:
        print(f"[probe] warning: only got {len(samples)}/{n_samples} samples "
              f"(even with packing). Consider wider corpus.",
              flush=True)
    if source_documents is not None:
        source_documents.extend(window_documents[:n_samples])
    return torch.stack(samples[:n_samples], dim=0)


@dataclass(frozen=True)
class CalibrationRequest:
    source: str | None
    n_samples: int
    seqlen: int
    repeats: int
    seed: int
    skip_first: int
    split: str
    repeat_seed_stride: int

    def __post_init__(self):
        if min(self.n_samples, self.seqlen, self.repeats) <= 0 or self.skip_first < 0:
            raise ValueError("calibration counts must be positive and skip-first nonnegative")

    @classmethod
    def from_namespace(cls, args) -> CalibrationRequest:
        return cls(
            source=args.dataset, n_samples=int(args.n_calib_samples),
            seqlen=int(args.calib_seqlen), repeats=max(int(args.calib_repeats), 1),
            seed=int(getattr(args, "calib_seed", 42)),
            skip_first=max(int(getattr(args, "calib_skip_first", 0) or 0), 0),
            split=args.calib_split, repeat_seed_stride=int(args.calib_repeat_seed_stride),
        )


@dataclass(frozen=True)
class CalibrationDraw:
    selection_repeats: tuple[torch.Tensor, ...]
    fit_ids: torch.Tensor | None = None


def validation_calibration_provenance(repeat_hashes: Sequence[str]) -> dict[str, object]:
    combined = text_sha256hex("\n".join(repeat_hashes)) if len(repeat_hashes) > 1 else next(iter(repeat_hashes), None)
    return {"calib_hash": combined, "calib_repeat_hashes": list(repeat_hashes)}


def load_validation_calibration(tokenizer, request: CalibrationRequest) -> CalibrationDraw:
    repeats = request.repeats
    n_samples = request.n_samples
    skip = request.skip_first
    if skip and not request.source:
        # R14(iii): --calib-skip-first is the held-out mechanism, and it is
        # only implemented on the --dataset branch below. The wikitext branch
        # used to compute `skip` and then never apply it, so a manual
        # `--calib-skip-first 32` on wikitext silently measured selection KL on
        # the SAME windows the cost stage consumed. In-sample "validation" has
        # already regressed once here; refuse rather than pretend.
        raise ValueError(
            "--calib-skip-first is only implemented for --dataset calibration; "
            f"got --calib-skip-first {skip} with no --dataset (wikitext "
            f"split={request.split!r}). The wikitext loader is seeded per "
            "repeat, not window-sliced, so the skip cannot be honored and the "
            "selection split would silently overlap the cost split. Pass a "
            "--dataset, or use a distinct --calib-seed / --calib-split for the "
            "held-out draw. From run-pipeline.sh: set a jsonl DATASET (the "
            "default), or VALIDATED_FRONTIER_SKIP_CALIB=0 with a distinct "
            "VALIDATED_FRONTIER_DATASET."
        )

    if request.source:
        n = n_samples * repeats
        complete = load_calibration(
            tokenizer, request.source, n + skip, request.seqlen,
            calib_seed=request.seed,
        )
        if complete.size(0) < n + skip:
            raise RuntimeError(
                f"calibration source yielded {complete.size(0)} windows; "
                f"need {n + skip} (n={n} + skip-first={skip}). Use a larger "
                "corpus or reduce --calib-skip-first."
            )
        fit_ids = None
        if skip:
            independently_requested_fit = load_calibration(
                tokenizer, request.source, skip, request.seqlen,
                calib_seed=request.seed,
            )
            if not torch.equal(independently_requested_fit, complete[:skip]):
                raise ValueError(
                    "calibration source does not preserve the requested fit prefix; "
                    "skip-first cannot establish a held-out split for this source, "
                    "seed and sample count. Use a distinct selection corpus."
                )
            fit_ids = complete[:skip].contiguous()
        return CalibrationDraw(tuple(
            complete[skip + idx * n_samples:skip + (idx + 1) * n_samples].contiguous()
            for idx in range(repeats)
        ), fit_ids=fit_ids)
    if repeats == 1:
        return CalibrationDraw((load_wikitext_calibration_windowed(
            tokenizer, n_samples, request.seqlen,
            split=request.split, seed=request.seed,
        ),))
    stride = request.repeat_seed_stride
    return CalibrationDraw(tuple(
        load_wikitext_calibration_windowed(
            tokenizer,
            n_samples,
            request.seqlen,
            split=request.split,
            seed=request.seed + idx * stride,
        )
        for idx in range(repeats)
    ))
