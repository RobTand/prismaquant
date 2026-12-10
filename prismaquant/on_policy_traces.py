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
from pathlib import Path

from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex, is_sha256hex, text_sha256hex
from .on_policy_prompts import (DOMAINS, NGRAM_N, PACK_VERSION, SPLITS, prompt_bank, prompt_ngrams,
                                prompt_pack_sha256, prompt_text)
from .on_policy_sampling import Request, Sampling

SCHEMA = "prismaquant.on_policy_trace.v1"
DUAL_SCHEMA = "prismaquant.on_policy_dual_eval.v1"
#: PACT spec key per split role: the trace that is ``fit_ids`` and the one that is ``gate_ids``.
SPEC_KEYS = {"calibration": "fit_trace", "held_out_eval": "gate_trace"}
SPAN_SPLITS = {"calibration": "fit", "held_out_eval": "gate"}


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
    ngram_n: int = NGRAM_N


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
        backend=backend, sampling=dict(temperature=config.sampling.temperature, top_p=config.sampling.top_p,
                                       max_new_tokens=config.sampling.max_new_tokens, seed=config.sampling.seed,
                                       generation_config=getattr(model, "generation_config", None)),
        seq_len=config.seq_len, rows=rows, target_tokens=config.target_tokens, dropped_tokens=len(stream) - kept,
        sequences=len(segments),
        prompt_pack=dict(id=f"on_policy_v{PACK_VERSION}/{split}", sha256=prompt_pack_sha256(bank),
                         ngram_n=config.ngram_n, prompts=bank),
        used_prompt_ids=sorted(used), domain_tokens=counts, text_sha256=text_sha256hex("\n\n".join(texts)),
        packed_ids_sha256=packed, row_sha256=_row_shas(ids))
    calibration = dict(text_sha256=manifest["text_sha256"], fit_tokens=ids.numel(), fit_ids_sha256=packed)
    return Trace(ids, manifest, calibration)


def bind_ids(manifest, ids):
    """Refuse token ids that are not the ones the manifest was written for."""
    if list(ids.shape) != [manifest["rows"], manifest["seq_len"]]:
        raise TraceDisjointnessError("shape", f"ids {list(ids.shape)} differ from manifest "
                                              f"[{manifest['rows']}, {manifest['seq_len']}]")
    shas = _row_shas(ids.cpu())
    if shas != manifest["row_sha256"]:
        raise TraceDisjointnessError("row_sha256", "token rows differ from the manifest's rows")


def _manifest_fields(manifest, role, split):
    if manifest.get("split_role") != split:
        raise TraceDisjointnessError(f"{role}.split_role", f"{manifest.get('split_role')!r} is not {split!r}")
    need = ("schema", "split_role", "model_id", "tokenizer_sha256", "prompt_pack", "row_sha256", "packed_ids_sha256")
    missing = [k for k in need if k not in manifest]
    if missing or manifest["schema"] != SCHEMA:
        raise TraceDisjointnessError(f"{role}.schema", f"missing {missing} or schema is not {SCHEMA}")
    pack = manifest["prompt_pack"]
    if not isinstance(pack, dict) or not isinstance(pack.get("prompts"), list) or not is_sha256hex(pack.get("sha256")):
        raise TraceDisjointnessError(f"{role}.prompt_pack", "needs prompts and a sha256")
    if prompt_pack_sha256(pack["prompts"]) != pack["sha256"]:
        raise TraceDisjointnessError(f"{role}.prompt_pack.sha256", "differs from the prompts it names")
    return pack


def verify_disjoint(calibration, held_out, *, calibration_ids=None, held_out_ids=None):
    """Zero overlap between a calibration manifest and a held-out evaluation manifest, or a named refusal.

    Tokens are checked when supplied: the ids must be the manifest's own rows. Completion tokens are not
    n-gram checked, because the chat template, ``<think>`` and tool-call tokens repeat in every sample;
    prompts are, at the pack's declared ``ngram_n`` words, and packed rows are compared exactly.
    """
    packs = {}
    for role, manifest, split in (("calibration", calibration, "calibration"), ("held_out", held_out, "held_out_eval")):
        packs[role] = _manifest_fields(manifest, role, split)
    for field in ("model_id", "tokenizer_sha256"):
        if calibration[field] != held_out[field]:
            raise TraceDisjointnessError(field, f"{calibration[field]!r} != {held_out[field]!r}")
    cal, held = packs["calibration"], packs["held_out"]
    if cal["id"] == held["id"] or cal["sha256"] == held["sha256"]:
        raise TraceDisjointnessError("prompt_pack", "calibration and held-out use one prompt pack")
    n = cal.get("ngram_n")
    if type(n) is not int or n < 1 or held.get("ngram_n") != n:
        raise TraceDisjointnessError("prompt_pack.ngram_n", "must be one positive integer on both traces")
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
                                        TraceConfig(config.seq_len, eval_target_tokens, config.sampling, config.ngram_n),
                                        backend=backend)}
    verify_disjoint(traces["calibration"].manifest, traces["held_out_eval"].manifest,
                    calibration_ids=traces["calibration"].ids, held_out_ids=traces["held_out_eval"].ids)
    out.mkdir(parents=True, exist_ok=True)
    pins = {split: write_trace(trace, out / split) for split, trace in traces.items()}
    contract = {SPAN_SPLITS[s]: pins[s].pop("spans") for s in SPLITS}
    pins["source_token_spans"] = _publish(out, "source_token_spans.json", codec.encoded(contract))
    _publish(out, "pins.json", codec.encoded(pins))
    return pins


def load_trace(root: Path):
    """``(manifest, ids)`` read back from ``write_trace`` output, each bound to its pinned bytes."""
    from safetensors.torch import load

    manifest = json.loads((root / "manifest.json").read_bytes())
    raw = (root / "ids.safetensors").read_bytes()
    if bytes_sha256hex(raw) != manifest["ids_file_sha256"]:
        raise TraceDisjointnessError("ids_file_sha256", f"{root}/ids.safetensors is not the file the manifest names")
    ids = load(raw)["input_ids"]
    bind_ids(manifest, ids)
    return manifest, ids


def dual_kl_report(text_arms, on_policy_arms):
    """Join one set of Stage 4 arms scored on the standard text gate with the same arms scored on the on-policy gate.

    Each argument maps arm name to its ``arm.json``. Selection keeps its one text ``gate_ids_sha256``; this
    report shows the held-out on-policy KL beside it, so overfitting to the calibration traces is measured.
    """
    from .kl_measurement import summarize_per_sequence_kl

    if text_arms.keys() != on_policy_arms.keys() or not text_arms:
        raise ValueError("dual eval needs the same nonempty arm names on both gates")
    gates = {}
    for label, arms in (("text", text_arms), ("on_policy", on_policy_arms)):
        shas = {a["metrics"]["gate_ids_sha256"] for a in arms.values()}
        teachers = {a["metrics"]["teacher_logits_sha256"] for a in arms.values()}
        if len(shas) != 1 or len(teachers) != 1:
            raise ValueError(f"dual eval {label} arms differ on gate_ids or teacher logits")
        gates[label] = dict(gate_ids_sha256=shas.pop(), teacher_logits_sha256=teachers.pop())
    if gates["text"]["gate_ids_sha256"] == gates["on_policy"]["gate_ids_sha256"]:
        raise ValueError("dual eval needs two different gates")
    keep = ("kl_mean", "kl_p95", "kl_p99", "kl_max")
    arms = {}
    for name in sorted(text_arms):
        row = {}
        for label, source in (("text", text_arms), ("on_policy", on_policy_arms)):
            summary = summarize_per_sequence_kl(source[name]["metrics"]["kl_per_sample"])
            row[label] = dict(windows=len(summary["kl_per_sample"]),
                              kl_mean=sum(summary["kl_per_sample"]) / len(summary["kl_per_sample"]),
                              **{k: summary[k] for k in keep if k in summary})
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
    dual.add_argument("--text", nargs="+", required=True, metavar="NAME=ARM_JSON")
    dual.add_argument("--on-policy", nargs="+", required=True, metavar="NAME=ARM_JSON")
    args = parser.parse_args(argv)
    if args.command == "verify":
        (cal, cal_ids), (held, held_ids) = (load_trace(args.directory / s) for s in SPLITS)
        verify_disjoint(cal, held, calibration_ids=cal_ids, held_out_ids=held_ids)
        print(json.dumps(dict(disjoint=True, calibration=cal["packed_ids_sha256"], held_out=held["packed_ids_sha256"])))
        return 0
    if args.command == "dual-report":
        def arms(items):
            return {name: json.loads(Path(path).read_bytes()) for name, _, path in (i.partition("=") for i in items)}
        print(json.dumps(dual_kl_report(arms(args.text), arms(args.on_policy)), indent=2, sort_keys=True))
        return 0
    from .on_policy_sampling import ChatSampler, CompletionsSampler, HfModel, HfTokenizer

    if args.backend == "hf":
        model = sampler = HfModel(args.model, device=args.device, dtype=args.dtype)
    else:  # the server owns the weights: load only the tokenizer side here
        model = HfTokenizer(args.model)
        sampler = (CompletionsSampler if args.backend == "completions" else ChatSampler)(
            _http_post(args.base_url), args.served_model_name or model.model_id)
    config = TraceConfig(args.seq_len, args.target_tokens,
                         Sampling(args.temperature, args.top_p, args.max_new_tokens, args.seed))
    pins = generate_pair(model, sampler, config, args.out, backend=args.backend,
                         eval_target_tokens=args.eval_target_tokens)
    print(json.dumps(pins, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
