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
from contextlib import ExitStack, closing, contextmanager, suppress
from dataclasses import dataclass, replace
from itertools import count, islice
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from . import on_policy_prompts
from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex, is_sha256hex, text_sha256hex
from .on_policy_prompts import DOMAINS, NGRAM_N, PACK_VERSION, SPLITS, prompt_pack_sha256
from .on_policy_sampling import (ChatSampler, CompletionsSampler, Request, RequestCancelled, Sampling,
                                 require_concurrent_sampler, submit_completion)
from .on_policy_verify import (IMAGE_REFERENCE, PACKING_MODES, PUBLISHED_FILES, SCHEMA, SERVING_BACKENDS, SPAN_SPLITS,
                               SPEC_KEYS, UNPACKED_4K_MIN_SEQ_LEN, UNPACKED_4K_MIN_TOKENS, UNPACKED_4K_TOKEN_FLOORS,
                               TraceDisjointnessError,
                               _manifest_fields, _row_shas, _spans, bind_ids, completion_mask_sha256, completion_scope,
                               load_trace, require_unpacked_4k_trace, source_checkpoint_sha256, verify_disjoint,
                               verify_published_traces, window_weights)

DUAL_SCHEMA = "prismaquant.on_policy_dual_eval.v1"
UNPACKED_4K_SEQ_LEN = UNPACKED_4K_MIN_SEQ_LEN
UNPACKED_4K_TARGET_TOKENS = UNPACKED_4K_MIN_TOKENS
PRESETS = {name: dict(packing="unpacked", seq_len=UNPACKED_4K_SEQ_LEN, target_tokens=tokens,
                      max_new_tokens=UNPACKED_4K_SEQ_LEN) for name, tokens in UNPACKED_4K_TOKEN_FLOORS.items()}


@dataclass(frozen=True)
class TraceConfig:
    seq_len: int = 1024
    target_tokens: int = 131072
    sampling: Sampling = Sampling()
    concurrency: int = 1
    packing: str = "packed"
    #: An unpacked draw samples at most this many sequences per row (at least rows + 32) before it refuses.
    max_short_sequence_factor: int = 8

    def __post_init__(self):
        if type(self.concurrency) is not int or self.concurrency < 1 or self.concurrency > sys.maxsize:
            raise ValueError(f"on-policy concurrency must be an integer in [1, {sys.maxsize}]")
        if self.packing not in PACKING_MODES:
            raise ValueError(f"on-policy packing must be one of {PACKING_MODES}")
        if type(self.max_short_sequence_factor) is not int or self.max_short_sequence_factor < 1:
            raise ValueError("max_short_sequence_factor must be a positive integer")

    def check_backend(self, backend, model=None, sampler=None):
        if getattr(model, "require_completions_backend", False) and (backend == "chat" or isinstance(sampler, ChatSampler)):
            raise ValueError("This checkpoint's local prompt encoder requires --backend completions "
                             "to send prompt IDs without the server chat template")
        if backend == "hf" and self.concurrency > 1:
            raise ValueError("the hf backend requires concurrency=1")


@dataclass
class Trace:
    ids: "torch.Tensor"
    manifest: dict
    calibration: dict
    #: ``True`` where ``ids`` holds a sampled completion token; ``None`` for a trace written before the mask.
    completion_mask: "torch.Tensor | None" = None


def _trace_requests(model, bank, seed):
    by_domain = {d: [p for p in bank if p["domain"] == d] for d in DOMAINS}
    for i in count():
        domain = DOMAINS[i % len(DOMAINS)]
        prompt = by_domain[domain][(i // len(DOMAINS)) % len(by_domain[domain])]
        request = Request(prompt_ids=tuple(model.render(prompt["messages"], prompt["tools"], prompt["template_kwargs"])),
                          messages=tuple(prompt["messages"]), tools=tuple(prompt["tools"]),
                          template_kwargs=prompt["template_kwargs"])
        yield prompt, request, seed + i


def generate_trace(model, sampler, split, config: TraceConfig, *, backend: str) -> Trace:
    """Sample until ``target_tokens // seq_len`` full rows exist; the unfilled remainder is dropped and counted.

    ``completion_mask[w, t]`` is ``True`` iff ``ids[w, t]`` is a sampled completion token, so logit ``t`` predicts a
    completion target iff ``completion_mask[w, t + 1]``. Each request's ``prompt_ids`` (system, user and tool text and
    the template's assistant header) are ``False``, whatever the model and its template.

    ``packing="unpacked"`` keeps the first ``seq_len`` tokens of one sequence per row and skips a sequence that is
    shorter, has no prompt or completion target in that window, or repeats the model's BOS token after position 0.
    """
    config.check_backend(backend, model, sampler)
    import torch

    from .tensor_digests import token_ids_int32_sha256

    if config.concurrency > 1:
        require_concurrent_sampler(sampler)
    rows = config.target_tokens // config.seq_len
    if rows < 1:
        raise ValueError("on-policy trace target_tokens is below one seq_len row")
    bank = on_policy_prompts.prompt_bank(split)
    requests = _trace_requests(model, bank, config.sampling.seed)
    unpacked = config.packing == "unpacked"
    attempts = max(rows * config.max_short_sequence_factor, rows + 32)
    if unpacked:  # neither sampler draws past the cap, sequential or concurrent
        requests = islice(requests, attempts)
    if config.concurrency == 1:
        samples = ((item, sampler.complete(item[1], config.sampling, item[2])) for item in requests)
    else:
        from .io_engine import ordered_io_windows

        def submit(pool, item):
            _, request, seed = item
            return submit_completion(pool, sampler, request, config.sampling, seed)

        samples = ordered_io_windows(requests, submit, config.concurrency)
    stream, mask_stream, segments, texts, used = [], [], [], [], set()
    kept = rows * config.seq_len
    bos = getattr(model, "bos_token_id", None)
    bos = bos if type(bos) is int and bos >= 0 else None
    skipped, truncated = 0, 0
    with closing(samples):
        for (prompt, request, _), completion in samples:
            sequence = list(request.prompt_ids) + list(completion)
            mask = [False] * len(request.prompt_ids) + [True] * (len(sequence) - len(request.prompt_ids))
            if unpacked:
                row = sequence[:config.seq_len]
                if (len(sequence) < config.seq_len or not request.prompt_ids or not any(mask[1:config.seq_len])
                        or bos is not None and bos in row[1:]):
                    skipped += 1
                    continue
                truncated += len(sequence) - config.seq_len
                sequence, mask = row, mask[:config.seq_len]
            stream += sequence
            mask_stream += mask
            segments.append((prompt["domain"], len(sequence)))
            texts.append(model.decode(sequence))
            used.add(prompt["prompt_id"])
            if len(stream) >= kept:
                break
    if len(stream) < kept:
        raise ValueError(f"on-policy unpacked trace: {skipped} of {attempts} sampled sequences are "
                         f"shorter than seq_len={config.seq_len} or not one coherent sequence")
    ids = torch.tensor(stream[:kept], dtype=torch.int64).reshape(rows, config.seq_len)
    completion_mask = torch.tensor(mask_stream[:kept], dtype=torch.bool).reshape(rows, config.seq_len)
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
        seq_len=config.seq_len, rows=rows, target_tokens=config.target_tokens, dropped_tokens=len(stream) - kept + truncated,
        sequences=len(segments),
        prompt_pack=dict(id=f"on_policy_v{PACK_VERSION}/{split}", sha256=prompt_pack_sha256(bank),
                         ngram_n=NGRAM_N, prompts=bank),
        used_prompt_ids=sorted(used), domain_tokens=counts, text_sha256=text_sha256hex("\n\n".join(texts)),
        packed_ids_sha256=packed, row_sha256=_row_shas(ids), completion_mask_sha256=completion_mask_sha256(completion_mask),
        completion_tokens=int(completion_mask.sum()), prompt_tokens=int((~completion_mask).sum()))
    if unpacked:  # a tokenizer without BOS declares bos_token_id None and zero per row
        manifest.update(packing="unpacked", max_sequences_per_row=1, skipped_short_sequences=skipped, bos_token_id=bos,
                        max_bos_per_row=0 if bos is None else int((ids == bos).sum(dim=1).max()))
    calibration = dict(text_sha256=manifest["text_sha256"], fit_tokens=ids.numel(), fit_ids_sha256=packed)
    return Trace(ids, manifest, calibration, completion_mask)


def _publish(root: Path, name, raw):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(raw)
    return {"path": name, "sha256": bytes_sha256hex(raw), "byte_count": len(raw)}


def write_trace(trace: Trace, root: Path):
    """``ids.safetensors`` + ``calibration.json`` + ``manifest.json`` under ``root``; returns their pins."""
    from safetensors.torch import save

    spans = _spans(trace.manifest)
    if trace.completion_mask is not None and not bool(trace.completion_mask[:, 1:].any()):
        raise ValueError("on-policy trace has no completion target to score")
    tensors = {"input_ids": trace.ids} | ({} if trace.completion_mask is None else {"completion_mask": trace.completion_mask})
    raw = save(tensors, metadata={"source_token_spans": codec.text(spans)})
    ids = _publish(root, "ids.safetensors", raw)
    manifest = dict(trace.manifest, ids_file_sha256=ids["sha256"])
    return dict(ids=ids, calibration=_publish(root, "calibration.json", codec.encoded(trace.calibration)),
                manifest=_publish(root, "manifest.json", codec.encoded(manifest)),
                spans=dict(ids_sha256=ids["sha256"], rows=spans))


def generate_pair(model, sampler, config, out: Path, *, backend, eval_target_tokens=32768, require_calibration_4k=False,
                  min_calibration_tokens: int | None = None):
    """Publish both verified splits with one directory rename. Only calibration must meet the preset floor."""
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as tmp:
        stage = Path(tmp) / "pair"
        pins, contract = {}, {}
        for split in SPLITS:
            draw = config if split == "calibration" else replace(config, target_tokens=eval_target_tokens)
            trace = generate_trace(model, sampler, split, draw, backend=backend)
            if split == "calibration" and (require_calibration_4k or min_calibration_tokens is not None):
                require_unpacked_4k_trace(trace.manifest, min_seq_len=UNPACKED_4K_SEQ_LEN,
                                          min_tokens=max(UNPACKED_4K_TARGET_TOKENS, min_calibration_tokens or 0))
                if config.sampling.max_new_tokens < config.seq_len:
                    raise TraceDisjointnessError("packing", "unpacked rows need max_new_tokens >= seq_len")
            pins[split] = write_trace(trace, stage / split)
            contract[SPAN_SPLITS[split]] = pins[split].pop("spans")
        pins["source_token_spans"] = _publish(stage, "source_token_spans.json", codec.encoded(contract))
        _publish(stage, "pins.json", codec.encoded(pins))
        verify_published_traces(stage)
        stage.rename(out)
        return pins


def _gate_set(label, gate, *, expected_gate_sha256, expected_windows, source_model_sha256, scope=None):
    """One gate's teacher and quantized arms, each a passing served record on that gate, joined per arm name. Each
    record carries exactly the gate's completion ``scope`` (``completion_scope``), or none on an unmasked gate."""
    teacher, arms = gate["teacher"], gate["arms"]
    if not arms:
        raise ValueError(f"dual eval {label}: no arms")
    if (teacher.get("kind") != "teacher" or teacher.get("verdict") != "pass"
            or teacher["metrics"]["gate_ids_sha256"] != expected_gate_sha256):
        raise ValueError(f"dual eval {label}: teacher is not a passing teacher for gate {expected_gate_sha256}")
    if teacher.get("model_sha256") != source_model_sha256:
        raise ValueError(f"dual eval {label}: teacher is not the pair's source checkpoint")
    window_weights(teacher["metrics"], scope, f"dual eval {label}: teacher")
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
        if (not isinstance(values, list) or len(values) != len(window_weights(metrics, scope, f"dual eval {label}: {name}"))
                or metrics["eval_window_count"] != teacher["metrics"]["eval_window_count"]
                or (expected_windows is not None and metrics["eval_window_count"] != expected_windows) or not values
                or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in values)):
            raise ValueError(f"dual eval {label}: {name} has empty, miscounted or non-finite per-window KL")
        out[name] = arm
    return dict(gate_ids_sha256=expected_gate_sha256, teacher_logits_sha256=logits), out


def dual_kl_report(text, on_policy, *, pair, text_gate_ids_sha256):
    """Join the same served arms scored on the standard text gate and on the held-out on-policy gate.

    Each of ``text`` and ``on_policy`` is ``{"teacher": <teacher arm.json>, "arms": {name: <arm.json>}}``.
    The on-policy gate must be the held-out ids file of ``pair``, a directory ``generate`` published and
    ``verify_published_traces`` accepts, with that trace's row count; the text gate is the one the caller names, and an arm name must denote one checkpoint (source model, assignment and
    served-weight digests) on both. Selection keeps its one text ``gate_ids_sha256``; this report shows the
    on-policy KL beside it, so overfitting to the calibration traces is measured.
    """
    from .kl_measurement import summarize_per_sequence_kl

    from safetensors.torch import load

    _, held_out_manifest = verify_published_traces(Path(pair))
    policy_sha = held_out_manifest["ids_file_sha256"]
    raw = (Path(pair) / "held_out_eval" / "ids.safetensors").read_bytes()
    if bytes_sha256hex(raw) != policy_sha:
        raise ValueError("dual eval: held_out_eval/ids.safetensors SHA-256 mismatch")
    held_out = load(raw)
    scopes = dict(text=None, on_policy=completion_scope(held_out["input_ids"], held_out.get("completion_mask")))
    if text_gate_ids_sha256 == policy_sha:
        raise ValueError("dual eval needs two different gates")
    gates = {}
    source = source_checkpoint_sha256(held_out_manifest["checkpoint"])
    gates["text"], text_arms = _gate_set("text", text, expected_gate_sha256=text_gate_ids_sha256, expected_windows=None,
                                         source_model_sha256=source)
    gates["on_policy"], policy_arms = _gate_set("on_policy", on_policy, expected_gate_sha256=policy_sha,
                                                expected_windows=held_out_manifest["rows"], source_model_sha256=source,
                                                scope=scopes["on_policy"])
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
            # A completion-scored arm weights each scored window by the gate's completion targets.
            weights = window_weights(arm["metrics"], scopes[label], f"dual eval {label}: {name}")
            row[label] = dict(windows=len(values), kl_mean=sum(v * c for v, c in zip(values, weights, strict=True)) / sum(weights),
                              **{k: summary[k] for k in keep})
        row["on_policy_minus_text_kl_mean"] = row["on_policy"]["kl_mean"] - row["text"]["kl_mean"]
        arms[name] = row
    return dict(schema=DUAL_SCHEMA, gates=gates, arms=arms)


def _http_post(base_url):
    import http.client
    import socket
    import urllib.error
    import urllib.parse

    if not base_url:
        raise ValueError("on-policy server backend requires --base-url")
    parsed = urllib.parse.urlsplit(str(base_url))
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"on-policy server --base-url must be an http(s) URL, got {base_url!r}")
    base_path = parsed.path.rstrip("/")
    host = parsed.hostname
    port = parsed.port
    use_https = parsed.scheme == "https"

    conn_cls = http.client.HTTPSConnection if use_https else http.client.HTTPConnection

    @contextmanager
    def connected(cancel):
        from time import monotonic

        deadline = monotonic() + 30
        def remaining():
            if deadline <= (now := monotonic()):
                raise TimeoutError("on-policy connection deadline expired")
            return deadline - now

        failure = OSError("no addresses for on-policy server")
        with closing(conn_cls(host, port)) as conn:
            for family, kind, proto, _, address in socket.getaddrinfo(host, conn.port, type=socket.SOCK_STREAM):
                with ExitStack() as scope:
                    sock = scope.enter_context(socket.socket(family, kind, proto))
                    if use_https:
                        sock = scope.enter_context(conn._context.wrap_socket(
                            sock, server_hostname=host, do_handshake_on_connect=False))

                    def abort(sock=sock):
                        with suppress(OSError, ValueError):
                            sock.shutdown(socket.SHUT_RDWR)
                        sock.close()

                    if cancel is not None:
                        cancel.register(abort)
                        scope.callback(cancel.unregister, abort)
                        if cancel.cancelled:
                            raise RequestCancelled("on-policy HTTP request cancelled")
                    sock.settimeout(remaining())
                    try:
                        sock.connect(address)
                    except OSError as exc:
                        failure = exc
                        continue
                    if use_https:
                        sock.settimeout(remaining())
                        sock.do_handshake()
                    sock.settimeout(3600)
                    conn.sock = sock
                    yield conn
                    return
        raise failure

    class _HttpPost:
        def __call__(self, path, payload):
            return self.post_cancellable(path, payload, None)

        def post_cancellable(self, path, payload, cancel):
            if cancel is not None and cancel.cancelled:
                raise RequestCancelled("on-policy HTTP request cancelled")
            full_path = base_path + path
            body = json.dumps(payload).encode()
            with connected(cancel) as conn:
                conn.request("POST", full_path, body=body, headers={"Content-Type": "application/json"})
                with conn.getresponse() as response:
                    if not 200 <= response.status < 300:
                        url = f"{parsed.scheme}://{parsed.netloc}{full_path}"
                        raise urllib.error.HTTPError(url, response.status, response.reason, response.headers, None)
                    return json.loads(response.read())

    return _HttpPost()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate", help="sample a disjoint calibration/held-out pair")
    gen.add_argument("--out", type=Path, required=True)
    gen.add_argument("--model", type=Path, required=True, help="target model directory (tokenizer + HF weights)")
    gen.add_argument("--backend", choices=("hf", "completions", "chat"), default="hf")
    gen.add_argument("--concurrency", type=int, default=1, help="maximum concurrent HTTP requests (default: 1)")
    gen.add_argument("--base-url")
    gen.add_argument("--served-model-name")
    gen.add_argument("--serving-image", help="name@sha256:<digest> of the serving container (server backends)")
    gen.add_argument("--device", default="cpu")
    gen.add_argument("--dtype", default="bfloat16")
    gen.add_argument("--packing", choices=PACKING_MODES, help="packed (default) or one sequence per row")
    gen.add_argument("--preset", choices=tuple(PRESETS),
                     help="Unpacked 4096-token rows. Keep at least 512 Ki, 1 Mi, 2 Mi or 4 Mi calibration tokens.")
    gen.add_argument("--seq-len", type=int, help="default: 1024")
    gen.add_argument("--target-tokens", type=int, help="default: 131072")
    gen.add_argument("--eval-target-tokens", type=int, default=32768)
    gen.add_argument("--max-new-tokens", type=int, help="default: 1024")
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
        cal, held = verify_published_traces(args.directory)
        print(codec.text(dict(disjoint=True, calibration=cal["packed_ids_sha256"], held_out=held["packed_ids_sha256"])))
        return 0
    if args.command == "dual-report":
        def gate(teacher, items):
            return dict(teacher=json.loads(teacher.read_bytes()),
                        arms={name: json.loads(Path(path).read_bytes()) for name, _, path in (i.partition("=") for i in items)})
        report = dual_kl_report(gate(args.text_teacher, args.text), gate(args.on_policy_teacher, args.on_policy),
                                pair=args.pair,
                                text_gate_ids_sha256=args.text_gate_ids_sha256)
        print(codec.text(report))
        return 0
    from .on_policy_sampling import ChatSampler, CompletionsSampler, HfModel, HfTokenizer

    preset = PRESETS.get(args.preset, dict(packing="packed", seq_len=1024, target_tokens=131072, max_new_tokens=1024))
    draw = {k: v if (v := getattr(args, k)) is not None else default for k, default in preset.items()}
    # Rows are whole: a preset counts the tokens its rows retain, and each sequence must be able to fill its row.
    if args.preset is not None and (draw["packing"] != preset["packing"] or draw["seq_len"] < preset["seq_len"]
                                    or draw["target_tokens"] // draw["seq_len"] * draw["seq_len"] < preset["target_tokens"]
                                    or draw["max_new_tokens"] < draw["seq_len"]):
        raise ValueError(f"--preset {args.preset} needs {preset['packing']} packing, --seq-len >= {preset['seq_len']}, "
                         f"--max-new-tokens >= --seq-len and whole rows of >= {preset['target_tokens']} tokens")
    config = TraceConfig(draw["seq_len"], draw["target_tokens"],
                         Sampling(args.temperature, args.top_p, draw["max_new_tokens"], args.seed), args.concurrency,
                         draw["packing"])
    if args.backend == "hf":
        config.check_backend(args.backend)
        model = sampler = HfModel(args.model, device=args.device, dtype=args.dtype)
    else:  # the server owns the weights: load only the tokenizer side here
        model = HfTokenizer(args.model)
        config.check_backend(args.backend, model)
        sampler = (CompletionsSampler if args.backend == "completions" else ChatSampler)(
            _http_post(args.base_url), args.served_model_name or model.model_id, args.serving_image)
    pins = generate_pair(model, sampler, config, args.out, backend=args.backend,
                         eval_target_tokens=args.eval_target_tokens, min_calibration_tokens=UNPACKED_4K_TOKEN_FLOORS.get(args.preset))
    print(codec.text(pins))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
