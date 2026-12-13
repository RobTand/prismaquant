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


class TraceDisjointnessError(ValueError):
    """A calibration and an evaluation trace may not meet; ``field`` names the first offending field."""

    def __init__(self, field, detail):
        super().__init__(f"on-policy trace disjointness: {field}: {detail}")
        self.field = field


def _row_shas(ids):
    from .tensor_digests import token_ids_int32_sha256

    return [token_ids_int32_sha256([row]) for row in ids]


def bind_ids(manifest, ids):
    """Refuse token ids that are not the ones the manifest was written for: integer dtype and token range
    first, then shape, every row digest and the packed digest."""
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


def verify_disjoint(calibration, held_out, *, calibration_ids=None, held_out_ids=None):
    """Zero overlap between a calibration manifest and a held-out evaluation manifest, or a named refusal.

    Tokens are checked when supplied: the ids must be the manifest's own rows. Completion tokens are not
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
    for manifest, ids in ((calibration, calibration_ids), (held_out, held_out_ids)):
        if ids is not None:
            bind_ids(manifest, ids)
    if set(calibration["row_sha256"]) & set(held_out["row_sha256"]):
        raise TraceDisjointnessError("row_sha256", "an identical packed token row appears in both traces")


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
    ids = load(raw)["input_ids"]
    bind_ids(manifest, ids)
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


def source_checkpoint_sha256(checkpoint) -> str:
    """The value a PACT scope calls ``checkpoint_sha256``: the one weight shard's digest, or the digest of the shard map."""
    shards = {name: sha for name, sha in checkpoint["files"].items() if name.endswith(".safetensors")}
    if not shards or not all(map(is_sha256hex, shards.values())):
        raise TraceDisjointnessError("checkpoint", "needs a weight shard, and 64 lowercase hex digits for each shard")
    return next(iter(shards.values())) if len(shards) == 1 else codec.sha256(shards)
