"""On-policy calibration and held-out evaluation traces in PACT's token format.

A trace is the unquantized target model's own sampled completions (chat, code,
math, tool use, reasoning), each after its prompt, packed end to end into
``input_ids [rows, seq_len]``. That tensor, its ``calibration`` identity and
its ``source_token_spans`` are exactly what a PACT spec pins as ``fit_ids``
(split ``calibration``) or ``gate_ids`` (split ``held_out_eval``); the extra
``manifest.json`` carries the provenance and the prompt bank the disjointness
verifier needs.

``verify_disjoint`` is the one authority on whether a calibration trace and an
evaluation trace may meet. It runs when a pair is generated and again at every
stage that reads either (``pact_campaign_io.require_trace_pair``): Stage 0 Hessian capture
(``campaign_fit_draw``), Stage 1 B2 scoring (``measure_stage1``) and Stage 4
gold scoring. A spec without ``fit_trace``/``gate_trace`` is untouched.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path

from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex, is_sha256hex, text_sha256hex
from .on_policy_prompts import (DOMAINS, NGRAM_N, PACK_VERSION, SPLITS, prompt_bank, prompt_ngrams,
                                prompt_pack_sha256, prompt_text)
from .on_policy_sampling import IMAGE_REFERENCE, ChatSampler, CompletionsSampler, Request, Sampling

SCHEMA = "prismaquant.on_policy_trace.v1"
DUAL_SCHEMA = "prismaquant.on_policy_dual_eval.v1"
#: PACT spec key per split role: the trace that is ``fit_ids`` and the one that is ``gate_ids``.
SPEC_KEYS = {"calibration": "fit_trace", "held_out_eval": "gate_trace"}
SPAN_SPLITS = {"calibration": "fit", "held_out_eval": "gate"}
#: The files ``write_trace`` publishes per split, by pin name.
PUBLISHED_FILES = {"ids": "ids.safetensors", "calibration": "calibration.json", "manifest": "manifest.json"}
SERVING_BACKENDS = ("hf", CompletionsSampler.path, ChatSampler.path)


class TraceDisjointnessError(ValueError):
    """A calibration and an evaluation trace may not meet; ``field`` names the first offending field."""

    def __init__(self, field, detail):
        super().__init__(f"on-policy trace disjointness: {field}: {detail}")
        self.field = field


@dataclass(frozen=True)
class TraceConfig:
    seq_len: int = 1024
    target_tokens: int = 131072
    sampling: Sampling = Sampling()


@dataclass
class Trace:
    ids: "torch.Tensor"
    manifest: dict
    calibration: dict


def _row_shas(ids):
    from .tensor_digests import token_ids_int32_sha256

    return [token_ids_int32_sha256([row]) for row in ids]


def generate_trace(model, sampler, split, config: TraceConfig, *, backend: str) -> Trace:
    """Sample until ``target_tokens // seq_len`` full rows exist; the unfilled remainder is dropped and counted."""
    import torch

    from .tensor_digests import token_ids_int32_sha256

    rows = config.target_tokens // config.seq_len
    if rows < 1:
        raise ValueError("on-policy trace target_tokens is below one seq_len row")
    bank = prompt_bank(split)
    by_domain = {d: [p for p in bank if p["domain"] == d] for d in DOMAINS}
    stream, segments, texts, used = [], [], [], set()
    i = 0
    while len(stream) < rows * config.seq_len:
        domain = DOMAINS[i % len(DOMAINS)]
        prompt = by_domain[domain][(i // len(DOMAINS)) % len(by_domain[domain])]
        request = Request(prompt_ids=tuple(model.render(prompt["messages"], prompt["tools"], prompt["template_kwargs"])),
                          messages=tuple(prompt["messages"]), tools=tuple(prompt["tools"]),
                          template_kwargs=prompt["template_kwargs"])
        sequence = list(request.prompt_ids) + list(sampler.complete(request, config.sampling, config.sampling.seed + i))
        stream += sequence
        segments.append((domain, len(sequence)))
        texts.append(model.decode(sequence))
        used.add(prompt["prompt_id"])
        i += 1
    kept = rows * config.seq_len
    ids = torch.tensor(stream[:kept], dtype=torch.int64).reshape(rows, config.seq_len)
    counts, left = dict.fromkeys(DOMAINS, 0), kept
    for domain, length in segments:
        counts[domain] += min(length, left)
        left -= min(length, left)
    packed = token_ids_int32_sha256(ids)
    manifest = dict(
        schema=SCHEMA, split_role=split, model_id=model.model_id, tokenizer_sha256=model.tokenizer_sha256,
        checkpoint=model.checkpoint, serving=sampler.serving, backend=backend, sampling=dict(temperature=config.sampling.temperature, top_p=config.sampling.top_p,
                                       max_new_tokens=config.sampling.max_new_tokens, seed=config.sampling.seed,
                                       generation_config=getattr(model, "generation_config", None)),
        seq_len=config.seq_len, rows=rows, target_tokens=config.target_tokens, dropped_tokens=len(stream) - kept,
        sequences=len(segments),
        prompt_pack=dict(id=f"on_policy_v{PACK_VERSION}/{split}", sha256=prompt_pack_sha256(bank),
                         ngram_n=NGRAM_N, prompts=bank),
        used_prompt_ids=sorted(used), domain_tokens=counts, text_sha256=text_sha256hex("\n\n".join(texts)),
        packed_ids_sha256=packed, row_sha256=_row_shas(ids))
    calibration = dict(text_sha256=manifest["text_sha256"], fit_tokens=ids.numel(), fit_ids_sha256=packed)
    return Trace(ids, manifest, calibration)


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
    need = ("schema", "model_id", "tokenizer_sha256", "checkpoint", "serving", "prompt_pack", "used_prompt_ids",
            "rows", "seq_len", "row_sha256", "packed_ids_sha256")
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
    serving = manifest["serving"]
    if not isinstance(serving, dict) or serving.get("backend") not in SERVING_BACKENDS:
        raise TraceDisjointnessError(f"{role}.serving", f"backend must be one of {SERVING_BACKENDS}")
    if serving["backend"] != "hf":  # the rules the server samplers enforce: an immutable image, one served model
        name, answered = serving.get("served_model_name"), serving.get("response_models")
        if (not IMAGE_REFERENCE.fullmatch(str(serving.get("image"))) or not isinstance(name, str) or not name
                or not isinstance(answered, list) or set(answered) != {name}):
            raise TraceDisjointnessError(f"{role}.serving", "needs an image@sha256 digest and responses from only the served model")
    pack, bank = manifest["prompt_pack"], prompt_bank(split)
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


def _publish(root: Path, name, raw):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(raw)
    return {"path": name, "sha256": bytes_sha256hex(raw), "byte_count": len(raw)}


def _spans(manifest):
    width, corpus = manifest["seq_len"], manifest["prompt_pack"]["id"]
    return [dict(corpus=corpus, document=manifest["split_role"], start=i * width, end=(i + 1) * width)
            for i in range(manifest["rows"])]


def write_trace(trace: Trace, root: Path):
    """``ids.safetensors`` + ``calibration.json`` + ``manifest.json`` under ``root``; returns their pins."""
    from safetensors.torch import save

    spans = _spans(trace.manifest)
    raw = save({"input_ids": trace.ids}, metadata={"source_token_spans": codec.text(spans)})
    ids = _publish(root, "ids.safetensors", raw)
    manifest = dict(trace.manifest, ids_file_sha256=ids["sha256"])
    return dict(ids=ids, calibration=_publish(root, "calibration.json", codec.encoded(trace.calibration)),
                manifest=_publish(root, "manifest.json", codec.encoded(manifest)),
                spans=dict(ids_sha256=ids["sha256"], rows=spans))


def generate_pair(model, sampler, config, out: Path, *, backend, eval_target_tokens=32768):
    """Sample both splits, refuse unless they are disjoint, then write them and the joint ``source_token_spans``."""
    traces = {
        "calibration": generate_trace(model, sampler, "calibration", config, backend=backend),
        "held_out_eval": generate_trace(model, sampler, "held_out_eval",
                                        TraceConfig(config.seq_len, eval_target_tokens, config.sampling),
                                        backend=backend)}
    verify_disjoint(traces["calibration"].manifest, traces["held_out_eval"].manifest,
                    calibration_ids=traces["calibration"].ids, held_out_ids=traces["held_out_eval"].ids)
    out.mkdir(parents=True, exist_ok=True)
    pins = {split: write_trace(trace, out / split) for split, trace in traces.items()}
    contract = {SPAN_SPLITS[s]: pins[s].pop("spans") for s in SPLITS}
    pins["source_token_spans"] = _publish(out, "source_token_spans.json", codec.encoded(contract))
    _publish(out, "pins.json", codec.encoded(pins))
    verify_published(out)
    return pins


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


def verify_published(root: Path):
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
    return next(iter(shards.values())) if len(shards) == 1 else codec.sha256(shards)


def _gate_set(label, gate, *, expected_gate_sha256, expected_windows, source_model_sha256):
    """One gate's teacher and quantized arms, each a passing served record on that gate, joined per arm name."""
    teacher, arms = gate["teacher"], gate["arms"]
    if not arms:
        raise ValueError(f"dual eval {label}: no arms")
    if (teacher.get("kind") != "teacher" or teacher.get("verdict") != "pass"
            or teacher["metrics"]["gate_ids_sha256"] != expected_gate_sha256):
        raise ValueError(f"dual eval {label}: teacher is not a passing teacher for gate {expected_gate_sha256}")
    if teacher.get("model_sha256") != source_model_sha256:
        raise ValueError(f"dual eval {label}: teacher is not the pair's source checkpoint")
    logits = teacher["metrics"]["teacher_logits_sha256"]
    out = {}
    for name, arm in sorted(arms.items()):
        metrics = arm["metrics"]
        values = metrics["kl_per_sample"]
        artifact = arm.get("artifact") or {}
        if not all(is_sha256hex(artifact.get(key)) for key in ("weight_content_sha256", "assignment_sha256")):
            raise ValueError(f"dual eval {label}: {name} lacks a served-weight and assignment digest")
        if (arm.get("arm_name") != name or arm.get("kind") == "teacher" or arm.get("verdict") != "pass"
                or not arm.get("native_dispatches", 0) > 0 or arm.get("fallback_dispatches") != 0):
            raise ValueError(f"dual eval {label}: {name} is not a passing served arm of that name")
        if (metrics["gate_ids_sha256"] != expected_gate_sha256 or metrics["teacher_logits_sha256"] != logits
                or arm["teacher_logits"]["sha256"] != logits or arm["model_sha256"] != teacher["model_sha256"]):
            raise ValueError(f"dual eval {label}: {name} was not scored on this gate against this teacher")
        if (not isinstance(values, list) or len(values) != metrics["eval_window_count"]
                or metrics["eval_window_count"] != teacher["metrics"]["eval_window_count"]
                or (expected_windows is not None and len(values) != expected_windows) or not values
                or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in values)):
            raise ValueError(f"dual eval {label}: {name} has empty, miscounted or non-finite per-window KL")
        out[name] = arm
    return dict(gate_ids_sha256=expected_gate_sha256, teacher_logits_sha256=logits), out


def dual_kl_report(text, on_policy, *, pair, text_gate_ids_sha256):
    """Join the same served arms scored on the standard text gate and on the held-out on-policy gate.

    Each of ``text`` and ``on_policy`` is ``{"teacher": <teacher arm.json>, "arms": {name: <arm.json>}}``.
    The on-policy gate must be the held-out ids file of ``pair``, a directory ``generate`` published and
    ``verify_published`` accepts, with that trace's row count; the text gate is the one the caller names, and an arm name must denote one checkpoint (source model, assignment and
    served-weight digests) on both. Selection keeps its one text ``gate_ids_sha256``; this report shows the
    on-policy KL beside it, so overfitting to the calibration traces is measured.
    """
    from .kl_measurement import summarize_per_sequence_kl

    _, held_out_manifest = verify_published(Path(pair))
    policy_sha = held_out_manifest["ids_file_sha256"]
    if text_gate_ids_sha256 == policy_sha:
        raise ValueError("dual eval needs two different gates")
    gates = {}
    source = source_checkpoint_sha256(held_out_manifest["checkpoint"])
    gates["text"], text_arms = _gate_set("text", text, expected_gate_sha256=text_gate_ids_sha256, expected_windows=None,
                                         source_model_sha256=source)
    gates["on_policy"], policy_arms = _gate_set("on_policy", on_policy, expected_gate_sha256=policy_sha,
                                                expected_windows=held_out_manifest["rows"], source_model_sha256=source)
    if text_arms.keys() != policy_arms.keys():
        raise ValueError("dual eval needs the same arm names on both gates")
    keep = ("kl_p95", "kl_p99", "kl_max")
    arms = {}
    for name in sorted(text_arms):
        a, b = text_arms[name], policy_arms[name]
        if (a["kind"] != b["kind"] or a["model_sha256"] != b["model_sha256"]
                or a["artifact"]["weight_content_sha256"] != b["artifact"]["weight_content_sha256"]
                or a["artifact"]["assignment_sha256"] != b["artifact"]["assignment_sha256"]):
            raise ValueError(f"dual eval: arm {name} is a different checkpoint on the two gates")
        row = {}
        for label, arm in (("text", a), ("on_policy", b)):
            values = arm["metrics"]["kl_per_sample"]
            summary = summarize_per_sequence_kl(values)
            row[label] = dict(windows=len(values), kl_mean=sum(values) / len(values), **{k: summary[k] for k in keep})
        row["on_policy_minus_text_kl_mean"] = row["on_policy"]["kl_mean"] - row["text"]["kl_mean"]
        arms[name] = row
    return dict(schema=DUAL_SCHEMA, gates=gates, arms=arms)


def _http_post(base_url):
    import urllib.request

    def post(path, payload):
        request = urllib.request.Request(base_url.rstrip("/") + path, data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=3600) as response:
            return json.loads(response.read())
    return post


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate", help="sample a disjoint calibration/held-out pair")
    gen.add_argument("--out", type=Path, required=True)
    gen.add_argument("--model", type=Path, required=True, help="target model directory (tokenizer + HF weights)")
    gen.add_argument("--backend", choices=("hf", "completions", "chat"), default="hf")
    gen.add_argument("--base-url")
    gen.add_argument("--served-model-name")
    gen.add_argument("--serving-image", help="name@sha256:<digest> of the serving container (server backends)")
    gen.add_argument("--device", default="cpu")
    gen.add_argument("--dtype", default="bfloat16")
    gen.add_argument("--seq-len", type=int, default=1024)
    gen.add_argument("--target-tokens", type=int, default=131072)
    gen.add_argument("--eval-target-tokens", type=int, default=32768)
    gen.add_argument("--max-new-tokens", type=int, default=1024)
    gen.add_argument("--temperature", type=float, default=0.7)
    gen.add_argument("--top-p", type=float, default=0.95)
    gen.add_argument("--seed", type=int, default=0)
    ver = sub.add_parser("verify", help="verify a generated pair directory is disjoint")
    ver.add_argument("directory", type=Path)
    dual = sub.add_parser("dual-report", help="join text-gate and on-policy-gate arm.json files")
    dual.add_argument("--text-teacher", type=Path, required=True)
    dual.add_argument("--text", nargs="+", required=True, metavar="NAME=ARM_JSON")
    dual.add_argument("--text-gate-ids-sha256", required=True)
    dual.add_argument("--on-policy-teacher", type=Path, required=True)
    dual.add_argument("--on-policy", nargs="+", required=True, metavar="NAME=ARM_JSON")
    dual.add_argument("--pair", type=Path, required=True, help="the directory `generate` published")
    args = parser.parse_args(argv)
    if args.command == "verify":
        cal, held = verify_published(args.directory)
        print(json.dumps(dict(disjoint=True, calibration=cal["packed_ids_sha256"], held_out=held["packed_ids_sha256"])))
        return 0
    if args.command == "dual-report":
        def gate(teacher, items):
            return dict(teacher=json.loads(teacher.read_bytes()),
                        arms={name: json.loads(Path(path).read_bytes()) for name, _, path in (i.partition("=") for i in items)})
        report = dual_kl_report(gate(args.text_teacher, args.text), gate(args.on_policy_teacher, args.on_policy),
                                pair=args.pair,
                                text_gate_ids_sha256=args.text_gate_ids_sha256)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    from .on_policy_sampling import ChatSampler, CompletionsSampler, HfModel, HfTokenizer

    if args.backend == "hf":
        model = sampler = HfModel(args.model, device=args.device, dtype=args.dtype)
    else:  # the server owns the weights: load only the tokenizer side here
        model = HfTokenizer(args.model)
        sampler = (CompletionsSampler if args.backend == "completions" else ChatSampler)(
            _http_post(args.base_url), args.served_model_name or model.model_id, args.serving_image)
    config = TraceConfig(args.seq_len, args.target_tokens,
                         Sampling(args.temperature, args.top_p, args.max_new_tokens, args.seed))
    pins = generate_pair(model, sampler, config, args.out, backend=args.backend,
                         eval_target_tokens=args.eval_target_tokens)
    print(json.dumps(pins, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
