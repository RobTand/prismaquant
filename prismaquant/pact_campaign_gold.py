"""Measure full-vocabulary teacher KL and admit only reconciled vLLM rank censuses."""
from collections.abc import Mapping
from contextlib import ExitStack, closing
from io import BytesIO
import os
import stat
from math import exp, fsum, isclose, isfinite, sqrt
from pathlib import Path
from statistics import mean, stdev

from .digests import DIRECT_ASCII_STRICT as codec, IncrementalSha256, is_sha256hex
from .pact_checkpoint_files import (
    audit_wires, authenticated_tables, catalog_stored_blobs, checkpoint_capabilities, require_priced_alphabets, require_sidecar_frames,
)
from .pact_campaign_io import (
    cell_attests_launch, campaign_experts, campaign_json, campaign_label, pin, read_pin, require, require_campaign_runtime,
    receipt_trace_digests, recorded_trace_digests, require_plan_serving_image, verify_served_native_extensions, write,
    TEACHER_REFERENCE_MODES,
)


def _mapping(value, name):
    require(isinstance(value, Mapping), f"{name} must be a mapping")
    return value


def kl_head_module(modules, plan):
    from .pact_campaign_plan import is_output_head, local_geometry

    heads = [(name, info) for name, info in modules.items() if is_output_head(info, plan)]
    if heads:
        (name, info), = heads
        return name, dict(info, local_shape=local_geometry(info, plan)[1])
    return None


def kl_chunk_rows(token_count):
    return [*(min(16, token_count - 1 - i) for i in range(0, token_count - 1, 16)), 1]


def serving_ranks(scope, plan):
    """Return the physical ``(tp, ep)`` of the plan.

    A Stage 2 scope records its storage owner count, ``tp * ep``, as ``tensor_parallel``. Only the plan splits
    that count, so a scope alone cannot tell TP2/EP1 from TP1/EP2. ``scope`` is None for a plan-bound teacher.
    """
    _mapping(plan, "plan")
    tp, ep = plan.get("tensor_parallel"), plan.get("expert_parallel", 1)
    require(type(tp) is int and tp > 0 and type(ep) is int and ep > 0, "invalid tensor or expert parallel degree")
    if scope is not None:
        require(scope.tensor_parallel == tp * ep == len(scope.rank_ownership),
                "Gold plan tensor and expert parallel degrees differ from the Stage 2 world")
        require(ep == 1 or {op.rank for op in scope.operators.values()} == set(range(tp * ep)),
                "incomplete expert parallel operators")
    return tp, ep


def _check_rank(row, rank, tp):
    _mapping(row, "rank record")
    ep_rank, tp_rank = divmod(rank, tp)
    for key, expected in (("rank", rank), ("tp_rank", tp_rank), ("ep_rank", ep_rank)):
        if key == "rank" or key in row:
            require(type(row.get(key)) is int and row[key] == expected, f"wrong {key} at world rank {rank}")


def _check_ranks(rows, scope, label, plan):
    tp, ep = serving_ranks(scope, plan)
    require(len(rows) == tp * ep, f"incomplete {label} ranks")
    for rank, row in enumerate(rows):
        _check_rank(row, rank, tp)


def kl_dispatch_counts(ranks, head, token_count, scope, launches, *, plan, image, table):
    from .pact_campaign_plan import require_launch_geometry

    expected = {head[0]} if head else set()
    sizes = kl_chunk_rows(token_count)
    _check_ranks(ranks, scope, "KL head", plan)
    if head:
        labels = dispatch_labels({head[0]: head[1]["format"]}, scope.tensor_parallel)
    native = fallback = 0
    for rank, row in enumerate(ranks):
        for chunk, m in zip(row["dispatch"], sizes, strict=True):
            records = chunk["records"]
            fallback += chunk["fallback_dispatches"]
            require(chunk["fallback_dispatches"] == 0 and records.keys() == expected,
                    "incomplete or substituted KL head dispatch")
            native += len(records)
            for name, record in records.items():
                info = head[1]
                require_launch_geometry(name, info, record, m)
                operator = labels[rank][name]
                op = scope.operators[operator]
                require(op.rank == rank and tuple(op.modules) == (name,) and op.structure == "dense"
                        and (*op.role_rows, op.columns) == info["local_shape"]
                        and op.candidate(op.reference_rungs[0]) == info["format"]
                        and record.get("kind") == "dense"
                        and record["state"] == "served" and record["reason"] is None, "unexpected KL head launch")
                measured = [p for p, shape in scope.phases.items() if shape.batch_size == m]
                if measured:
                    require(all(launches[operator, p] == launch_identity(record)
                                for p in measured), "KL head launch differs from qualified phase")
                else:
                    require(record["platform"] in {launches[operator, p][-1] for p in scope.phases},
                            "KL head runtime differs from Stage 2")
                    require(scope.execution_mode in ("eager", "compiled") and cell_attests_launch(
                        table, scope, op, (record["symbol"], record["decoder"]), record["platform"], m, image),
                            "unqualified KL head launch")
    return native, fallback


LOGIT_SCHEMA = "prismaquant.pact_teacher_logits.v2"
TEACHER_REFERENCE_RESIDENT, TEACHER_REFERENCE_STREAMED = TEACHER_REFERENCE_MODES
# NumPy has no native BF16. Store its bits without a numerical conversion.
LOGIT_DTYPES = {"bfloat16": "uint16", "float16": "float16", "float32": "float32"}


def _window_layout(shape, dtype):
    import numpy as np

    require(dtype in LOGIT_DTYPES or dtype == "float64", "invalid teacher window dtype")
    storage = np.dtype(LOGIT_DTYPES.get(dtype, dtype))
    header = BytesIO()
    np.lib.format.write_array_header_1_0(header, dict(descr=storage.str, fortran_order=False, shape=tuple(shape)))
    return header.getvalue(), header.tell() + shape[0] * shape[1] * storage.itemsize


def _open_window(path, mode):
    """Open a new teacher window to write, or read it through ``open_regular`` after folding each ``..``.

    A window is evidence for its students, so a write never replaces one and never follows a symlink.
    The kernel resolves ``x/..`` through ``x``, so a ``..`` folds only a real directory ``x``, never a symlink.
    """
    from .staged_manifest import open_regular

    if mode != "rb":
        return open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o666), mode)
    parts = []
    for part in Path(path).absolute().parts:
        if part != "..":
            parts.append(part)
        elif len(parts) > 1:
            require(stat.S_ISDIR(os.lstat(Path(*parts)).st_mode), "teacher window path crosses a symlink")
            parts.pop()
    return open(open_regular(Path(*parts)), mode)


def _check_window(stream, record, shape):
    # A legacy file pin without metadata refers only to FP64 log probabilities.
    header, size = _window_layout(shape, record.get("dtype", "float64"))
    raw = stream.read(len(header))
    require(raw == header, "teacher window shape or teacher window dtype differs from the NumPy header")
    require(record.get("shape", shape) == shape and record.get("byte_count", size) == size
            and os.fstat(stream.fileno()).st_size == size, "invalid teacher window shape or byte count")
    return raw


def _reference_chunks(stream, teacher, sizes, digest):
    from .pact_campaign_probe import prefetch_teacher_chunks

    shape = teacher.get("shape")
    if shape is None:
        import numpy as np
        require(np.lib.format.read_magic(stream) == (1, 0), "invalid teacher window header")
        shape = list(np.lib.format.read_array_header_1_0(stream)[0])
        stream.seek(0)
    require(len(shape) == 2 and shape[0] == sum(sizes) - 1 and type(shape[1]) is int and shape[1] > 0,
            "invalid teacher window shape")
    header = _check_window(stream, teacher, shape)
    return prefetch_teacher_chunks(stream, teacher, shape, sizes, header, digest)


_FLIPS = ("flip_p90", "flip_margin_0p25", "flip_margin_2p0")


def _flip_hits(ref, logp):
    top, indices = ref.topk(min(2, ref.shape[-1]), dim=-1)
    flipped = logp.argmax(dim=-1) != indices[:, 0]
    # Normalization cancels. With one token the margin is zero and the predictions agree.
    margin = top[:, 0] - top[:, -1]
    return flipped & (top[:, 0].exp() >= 0.90), flipped & (margin > 0.25), flipped & (margin > 2.0)


def _flip_metrics(windows, *, completion=None):
    prefix = "" if completion is None else "completion_"
    targets = sum(w["target_count"] for w in windows) if completion is None else completion
    p90, m025, m200 = (sum(w[f"{prefix}{key}_count"] for w in windows) for key in _FLIPS)
    return dict(flip_p90=p90 / targets, flip_margin_0p25=m025 / targets, flip_margin_2p0_count=m200)


def _greedy(logits):
    # Distinct logits can round to equal FP32 log probabilities. Pick the first maximum after normalization.
    sample = logits.float().log_softmax(-1)
    token = int(sample.argmax())
    return dict(token=token, logp=float(sample[token]))


def score_window(probe, tokens, destination, teacher, *, completion_mask=None):
    """Score one gate window. Rank 0 writes (``teacher`` None) or reads the teacher window of all ``len(tokens) - 1``
    targets. ``completion_mask[t]`` is True iff ``tokens[t]`` is a sampled completion token. With it, ``nll`` and
    ``kl`` are means over the completion targets (None without one) and the result also carries the exact completion
    and prompt sums and counts. Without it the result is the all-target score."""
    import torch
    from .async_prefetcher import AsyncDoubleBufferedPrefetcher
    from .io_engine import ordered_io_windows
    from .kl_fisher import forward_kl_per_token

    if completion_mask is not None:
        require(len(completion_mask) == len(tokens) and (
            completion_mask.ndim == 1 and completion_mask.dtype == torch.bool if isinstance(completion_mask, torch.Tensor)
            else isinstance(completion_mask, (list, tuple)) and all(type(x) is bool for x in completion_mask)),
            "completion_mask must be one bool per gate token")
        is_completion = [bool(x) for x in completion_mask[1:]]  # one per target, as losses
    hidden, probe.hidden = probe.hidden, None
    require(hidden.ndim == 2 and len(hidden) == len(tokens) > 1, "invalid served hidden states")

    def put(raw):
        stream.write(raw)
        digest.update(raw)

    losses, divergence, dispatch, finite = [], [], [], []
    flips = {key: [] for key in _FLIPS} if teacher is not None else {}
    sizes = kl_chunk_rows(len(tokens))
    chunks = None
    with ExitStack() as scope, torch.inference_mode():
        if not probe.rank:
            digest = IncrementalSha256()
            stream = scope.enter_context(_open_window(destination, "wb") if teacher is None
                                         else _open_window(teacher["path"], "rb"))
            if teacher is not None:
                chunks = scope.enter_context(closing(_reference_chunks(stream, teacher, sizes, digest)))
            else:
                # One write runs behind the head. The join before the next write keeps the byte order. The pool lives
                # for this window only: an engine can fork its ranks, and a fork does not copy the shared pool's threads.
                owner = scope.enter_context(closing(ordered_io_windows([None], lambda pool, _: lambda: pool, workers=1)))
                writes = scope.enter_context(closing(AsyncDoubleBufferedPrefetcher(next(owner)[1].submit, slots=1)))
        first = 0
        for size in sizes:
            start, first = first, first + size
            if chunks is not None:
                ref = next(chunks, None)
            logits, record = probe.score_logits(hidden[start:first])
            dispatch.append(record)
            if first == len(tokens):
                if not probe.rank:
                    require(logits.shape == (1, vocab_size) and (teacher or logits.dtype == storage)
                            and logits.isfinite().all() and torch.stack(finite).all(), "invalid logits")
                break
            if probe.rank:
                del logits
                continue
            if start == 0:
                vocab_size = logits.shape[-1]
                require(all(0 <= t < vocab_size for t in tokens), "gate_ids token outside vocabulary")
                shape = [len(tokens) - 1, vocab_size]
                if teacher is None:
                    dtype = str(logits.dtype).removeprefix("torch.")
                    header, byte_count = _window_layout(shape, dtype)
                    writes.ahead("window", put, header)
                else:
                    dtype = teacher.get("dtype", "float64")
                    require(ref.shape[1] == vocab_size, "teacher and served vocabulary differ")
                storage = getattr(torch, dtype)
            require(logits.shape == (size, vocab_size), "teacher and served vocabulary differ")
            logp = logits.double().log_softmax(-1)
            finite.append(logp.isfinite().all())
            if teacher is None:
                require(logits.dtype == storage, "teacher window dtype changed")
                # Only legacy FP64 windows contain log probabilities.
                # The copy also covers a CPU engine that uses its output buffer again before the write ends.
                raw = (logp if dtype == "float64" else logits).contiguous().to("cpu", copy=True).view(torch.uint8).numpy().data
                writes.take("window")
                writes.ahead("window", put, raw)
                del raw
            else:
                if "shape" not in teacher:
                    stream.seek(ref.nbytes, os.SEEK_CUR)
                ref = ref.to(logp.device)
                if dtype != "float64":
                    ref = ref.double().log_softmax(-1)
                # Transfer the flags with KL in the existing chunk read.
                kl, *hits = torch.stack((forward_kl_per_token(logp, ref), *_flip_hits(ref, logp))).tolist()
                divergence.extend(kl)
                for values, chunk in zip(flips.values(), hits, strict=True):
                    values.extend(map(bool, chunk))
                del ref
            del logits
            targets = torch.tensor(tokens[start+1:first+1], device=logp.device)[:, None]
            losses.extend((-logp.gather(-1, targets)).flatten().tolist())
            del logp
        if not probe.rank and teacher is None:
            writes.take("window")
        if not probe.rank and teacher is not None:
            require(not stream.read(1) and digest.hexdigest() == teacher["sha256"], "teacher window digest differs")
    evidence = dict(rank=probe.rank, dispatch=dispatch)
    if probe.rank:
        return evidence
    if teacher is None:
        evidence["window"] = dict(shape=shape, dtype=dtype, byte_count=byte_count, sha256=digest.hexdigest())
    elif teacher.get("reference_mode") == TEACHER_REFERENCE_STREAMED:
        evidence["teacher_window_sha256"] = digest.hexdigest()
    require(all(isfinite(x) for x in losses) and all(isfinite(x) and x >= -1e-12 for x in divergence), "invalid logits")
    sample = _greedy(logits[0]) | dict(vocab_size=vocab_size)
    if completion_mask is None:
        if flips:
            evidence.update(target_count=len(losses), **{f"{key}_count": sum(row) for key, row in flips.items()})
        return dict(**evidence, nll=mean(losses), kl=max(0.,mean(divergence)) if teacher else None, **sample)
    count, sums = sum(is_completion), {}
    # Roundoff is clamped once per target, so every KL sum and the prompt share below are in range.
    for name, values in (("nll", losses), ("kl", [max(0., x) for x in divergence] if teacher else None), *flips.items()):
        if values is not None:
            key = f"{name}_count" if name in flips else f"{name}_sum"
            reduce = sum if name in flips else fsum
            completion = reduce(v for v, m in zip(values, is_completion, strict=True) if m)
            prompt = reduce(v for v, m in zip(values, is_completion, strict=True) if not m)
            sums.update({f"completion_{key}": completion, f"prompt_{key}": prompt, f"all_token_{key}": completion + prompt})
    return dict(**evidence, **sample, **sums, completion_count=count, prompt_count=len(is_completion) - count,
                nll=sums["completion_nll_sum"] / count if count else None,
                kl=sums["completion_kl_sum"] / count if teacher and count else None)


def weighted_kl_stderr(samples, weights, mean_value):
    """Standard error of the weighted window mean ``mean_value == sum(w * y) / sum(w)``: the window-cluster
    (Taylor-linearized ratio) estimator. With equal weights it is ``stdev(samples) / sqrt(n)``."""
    n = len(samples)
    return sqrt(n / (n - 1) * fsum((w * (y - mean_value)) ** 2 for y, w in zip(samples, weights, strict=True))) / sum(weights)


def completion_metrics(windows, *, student):
    """Stage 4 metrics of one arm on a completion-masked gate, from each window's ``score_window`` sums.

    The primary metrics count completion targets only: token-weighted ``ppl`` and ``kl_mean``, and one
    per-window value for each scored window (a window with a completion target). The prompt targets are reported
    beside them, and ``all_token_kl_mean * T == kl_mean * C + prompt_kl_mean * P`` for ``C + P == T`` targets.
    """
    from .kl_measurement import summarize_per_sequence_kl

    counts = [w["completion_count"] for w in windows]
    scored = [w for w in windows if w["completion_count"]]
    completion, prompt = sum(counts), sum(w["prompt_count"] for w in windows)
    total = completion + prompt
    nll = {k: fsum(w[f"{k}_nll_sum"] for w in windows) for k in ("completion", "prompt")}
    metrics = dict(eval_mask_scope="completion", scored_window_count=len(scored), completion_token_count=completion,
                   completion_tokens_per_sample=counts, prompt_token_count=prompt, prompt_token_fraction=prompt / total,
                   nll_per_sample=[w["nll"] for w in scored], ppl=exp(nll["completion"] / completion),
                   all_token_ppl=exp((nll["completion"] + nll["prompt"]) / total),
                   prompt_nll_mean=nll["prompt"] / prompt if prompt else None)
    if student:
        kl = {k: fsum(w[f"{k}_kl_sum"] for w in windows) for k in ("completion", "prompt")}
        every = kl["completion"] + kl["prompt"]
        samples, kl_mean = [w["kl"] for w in scored], kl["completion"] / completion
        metrics.update(_flip_metrics(windows, completion=completion), kl_per_sample=samples, kl_tail_domain="sequence", kl_mean=kl_mean,
                       kl_stderr=weighted_kl_stderr(samples, [c for c in counts if c], kl_mean), all_token_kl_mean=every / total,
                       prompt_kl_mean=kl["prompt"] / prompt if prompt else None,
                       prompt_share_of_kl=kl["prompt"] / every if every > 0 else 0.,
                       **{k: v for k, v in summarize_per_sequence_kl(samples).items() if k in ("kl_p95", "kl_p99", "kl_max")})
    return metrics


def _reference_mode(plan, spec):
    _mapping(plan, "plan")
    _mapping(spec, "spec")
    mode = spec.get("teacher_reference_mode", plan.get("teacher_reference_mode", TEACHER_REFERENCE_RESIDENT))
    require(mode in (TEACHER_REFERENCE_RESIDENT, TEACHER_REFERENCE_STREAMED)
            and plan.get("teacher_reference_mode", mode) == mode, "invalid or conflicting teacher reference mode")
    return mode


def _streamed_identity(plan, receipt_sha256):
    """``receipt_sha256`` is ``None`` for a plan-bound teacher, which names no Stage 2 receipt."""
    _mapping(plan, "plan")
    for key in ("experts", "text_config"):
        _mapping(plan.get(key, {}), key)
    require(isinstance(plan.get("model"), str) and plan["model"] and is_sha256hex(plan.get("config_sha256"))
            and "index_sha256" in plan and (plan["index_sha256"] is None or is_sha256hex(plan["index_sha256"]))
            and (receipt_sha256 is None or is_sha256hex(receipt_sha256)), "missing streamed teacher identity")
    implementation, batch = campaign_experts(plan)
    identity = dict(reference_mode=TEACHER_REFERENCE_STREAMED, model=plan["model"], model_dtype="bfloat16",
                    config_sha256=plan["config_sha256"], index_sha256=plan["index_sha256"],
                    experts_implementation=implementation, sequence_batch=batch)
    if receipt_sha256 is not None:
        identity["stage2_receipt_sha256"] = receipt_sha256
    files = plan.get("reference_impl_files", {})
    declared = checkpoint_capabilities(plan).reference_impl_files
    require(isinstance(files, dict) and (not declared or set(declared) == files.keys()) and all(
        isinstance(name, str) and name and not Path(name).is_absolute() and ".." not in Path(name).parts
        and is_sha256hex(digest) for name, digest in files.items()), "invalid reference_impl_files")
    if files:
        identity["reference_impl_sha256"] = codec.sha256(files)
    if shared := _mapping(plan.get("shared_files", {}), "shared_files"):
        binding = shared.get("row_binding")
        require(isinstance(binding, dict) and binding, "missing streamed teacher row_binding")
        identity["row_binding_sha256"] = codec.sha256(binding)
    return identity


def plan_bound_teacher(doc, scope_key):
    """True for a teacher that ran before Stage 2. Refuse a record that names both or neither binding."""
    plan_bound = doc.get("plan_inputs_sha256") is not None
    require(plan_bound != (doc.get(scope_key) is not None) and not (plan_bound and "stage2_receipt_sha256" in doc),
            "teacher names neither or both of a Stage 2 scope and a plan")
    return plan_bound


def teacher_index(gold, scope, gate, ids, *, plan=None, spec=None, teacher_reference_mode=None, window_ids=None):
    """Refuse a ``teacher_logits.json`` index of another gate or with malformed window metadata.

    ``window_ids`` names the gate windows of ``ids`` when a gate shard reads its teacher records only.

    A coupled teacher names the Stage 2 scope digest. A plan-bound teacher ran before Stage 2. It names
    the plan, the source, the traces and its serving runtime, and this check binds each one to ``scope``.
    """
    from .pact_campaign_io import trace_digests

    teacher_windows(gold, gate, ids)
    bound = plan_bound_teacher(gold, "scope_digest")
    require(gold.get("model_sha256") == scope.checkpoint_sha256 and (gold["plan_inputs_sha256"] == scope.profile_sha256
            if bound else gold["scope_digest"] == scope.digest()), "wrong held-out teacher")
    plan = {} if plan is None else plan
    spec = {} if spec is None else spec
    mode = _reference_mode(plan, spec)
    receipt_pin = _mapping(spec.get("receipt", {}), "receipt")
    runtime = gold.get("runtime", {})
    require(isinstance(runtime, Mapping), "teacher runtime differs from Stage 2")
    require(not bound or recorded_trace_digests(gold) == trace_digests(spec), "plan-bound teacher traces differ")
    if teacher_reference_mode is not None:
        require("teacher_reference_mode" not in spec or mode == teacher_reference_mode, "conflicting teacher reference mode")
        mode = _reference_mode(plan, {"teacher_reference_mode": teacher_reference_mode})
    require(gold.get("reference_mode", TEACHER_REFERENCE_RESIDENT) == mode, "different teacher reference mode")
    if mode == TEACHER_REFERENCE_RESIDENT:
        _mapping(plan.get("shared_files", {}), "shared_files")
        require(not {"stage2_receipt_sha256", "reference_impl_sha256", "row_binding_sha256",
                     "experts_implementation"} & gold.keys(), "missing streamed teacher reference mode")
        require(not bound or matches_serving_scope(runtime, scope, plan or None)
                and runtime.get("flags") == scope.runtime_flags, "plan-bound teacher runtime differs from Stage 2")
        return
    receipt = None if bound else receipt_pin.get("sha256")
    require(bound or is_sha256hex(receipt), "missing streamed teacher identity")
    expected = _streamed_identity(plan, receipt)
    for field in expected.keys() | {"reference_impl_sha256", "row_binding_sha256", "stage2_receipt_sha256"}:
        require((field in gold) == (field in expected) and type(gold.get(field)) is type(expected.get(field))
                and gold.get(field) == expected.get(field),
                f"streamed teacher {field} differs")
    require(recorded_trace_digests(gold) == trace_digests(spec), "streamed teacher traces differ")
    vocab = gold["vocab_size"]
    require(gold.get("schema") == LOGIT_SCHEMA and all(len(row) == len(ids[0]) and all(
        type(t) is int and 0 <= t < vocab for t in row) for row in ids), "invalid streamed teacher vocabulary")
    _, size = _window_layout([len(ids[0]) - 1, vocab], gold["stored_dtype"])
    require(all(type(d) is int for d in gold["shape"]) and all(
                w["path"] == f"window-{i}.npy" and is_sha256hex(w["sha256"])
                and all(type(d) is int for d in w["shape"]) and type(w["byte_count"]) is int and w["byte_count"] == size
                for i, w in zip(window_ids or range(len(ids)), gold["windows"], strict=True)),
            "invalid streamed teacher window metadata")


def verify_teacher(arm, gold, scope, gate, ids, *, plan, spec, protocol=None):
    """Bind a teacher ``arm.json`` and its ``teacher_logits.json`` index to a consumer's Stage 2 scope.

    ``spec`` names the Stage 2 receipt and the trace pins. ``protocol`` is the Stage 2 protocol, or None for a
    recorded replay. The arm and the index must name the same binding, model, reference mode and runtime.
    """
    mode = arm.get("teacher_reference_mode", TEACHER_REFERENCE_RESIDENT)
    teacher_index(gold, scope, gate, ids, plan=plan, spec=spec, teacher_reference_mode=mode)
    bound = plan_bound_teacher(arm, "stage2_scope_digest")
    metrics = arm["metrics"]
    require(arm["kind"] == "teacher" and arm["verdict"] == "pass" and metrics["gate_ids_sha256"] == gate
            and arm["teacher_logits"]["sha256"] == metrics["teacher_logits_sha256"]
            and metrics["eval_window_count"] == len(ids) and arm["model_sha256"] == gold["model_sha256"]
            and arm.get("plan_inputs_sha256") == gold.get("plan_inputs_sha256")
            and arm.get("stage2_scope_digest") == gold.get("scope_digest"), "teacher or Stage 2 scope differs")
    runtime = _mapping(arm.get("runtime"), "teacher runtime")
    if mode == TEACHER_REFERENCE_STREAMED:  # Every streamed identity field, as the index check reads them.
        expected = _streamed_identity(plan, None if bound else spec["receipt"]["sha256"])
        require(runtime.keys() - {"device"} == expected.keys() and all(runtime[k] == v for k, v in expected.items()),
                "teacher runtime differs")
        return
    require(matches_serving_scope(runtime, scope, plan or None) and (not bound or runtime["flags"] == scope.runtime_flags
                                                       and runtime == gold["runtime"])
            and (protocol is None or runtime.get("built_extensions_sha256") == protocol.get("built_extensions_sha256")),
            "teacher runtime differs")


def teacher_windows(gold, gate, ids):
    """Check the token binding and file layout independently of a serving campaign."""
    windows = gold.get("windows") if isinstance(gold, dict) else None
    require(isinstance(windows, list) and all(isinstance(w, dict) for w in windows), "invalid teacher window metadata")
    require(gold.get("gate_ids_sha256") == gate and len(windows) == len(ids), "wrong held-out teacher")
    dtype = gold.get("stored_dtype")
    require((gold.get("schema") == LOGIT_SCHEMA and isinstance(dtype, str) and dtype in LOGIT_DTYPES)
            or ("schema" not in gold and dtype == "float64"), "invalid teacher window schema or dtype")
    shape = [len(ids[0])-1, gold.get("vocab_size")]
    require(type(shape[1]) is int and shape[1] > 0 and gold.get("shape") == [len(ids), *shape] and all(
        w.get("dtype") == dtype and w.get("shape") == shape and {"path", "sha256", "byte_count"} <= w.keys()
        and isinstance(w["path"], str) and os.path.basename(w["path"]) == w["path"] not in ("", ".", "..")
        for w in windows), "invalid teacher window metadata")


def payload_accounting(plan, priced, containers):
    """Count all selectable weights and pinned frames on the same basis as Stage 3."""
    from .pact_campaign_plan import dispatched_modules
    from .pact_embedding import lookup_wire_bytes

    wire = sum(dispatched_modules(plan, containers).values())
    if "formats" in (emb := plan.get("embedding", {})):
        wire += containers.get(emb["owner"], lookup_wire_bytes("BF16", emb["shape"], None))
    return wire, 8 * (wire - sum(priced["fixed_frames"].values())) / priced["quantizable_params"]


def stage4_scope(spec, base):
    return _receipt_scope(spec, base)[0]


def _receipt_scope(spec, base):
    from .commingling_receipt import ComminglingScope

    half = "Stage 4 needs both or neither of scope and receipt"
    require("scope" in spec, half)
    scope = ComminglingScope.parse(read_pin(base, spec["scope"]))
    require(scope.tessera_serve_mode == "resident", "Stage 4 requires a resident Stage 2 scope")
    require(scope.profile_sha256 == spec["plan_inputs"]["sha256"], "Stage 4 plan differs from Stage 2 scope")
    require("receipt" in spec, half)
    stage2 = read_pin(base, spec["receipt"])
    require(ComminglingScope.parse(stage2["scope"]).digest() == scope.digest()
            and spec["gate_ids"]["sha256"] == stage2["evidence"]["gate_ids"]["sha256"],
            "gate windows or receipt differ from Stage 2")
    return scope, stage2


def plan_bound_spec(spec):
    """A teacher request that names no Stage 2 scope or receipt runs before Stage 2."""
    return spec["kind"] == "teacher" and not {"scope", "receipt"} & spec.keys()


def _source_sha256(spec, base):
    source = read_pin(base, spec["source_files"])
    require(isinstance(source, dict) and source and all(map(is_sha256hex, source.values())), "invalid served source")
    return next(iter(source.values())) if len(source) == 1 else codec.sha256(source)


def _stage4_gate(spec, base, plan, scope=None):
    """Return the gate ids and their completion mask (None for an unmasked gate), trace binding, Stage 2 receipt,
    protocol, receipt directory, scope and source digest.

    A plan-bound teacher has no receipt, protocol or scope. It verifies its traces against the plan here.
    Each consumer then binds its plan, source, traces and runtime to that consumer's Stage 2 scope.
    """
    import torch
    from .on_policy_verify import completion_scope
    from .pact_campaign_io import read_tensors, require_trace_pair, trace_digests

    gate = read_tensors(base, spec["gate_ids"])
    gate_ids, mask = gate["input_ids"], gate.get("completion_mask")
    require(gate_ids.ndim == 2 and gate_ids.shape[0] >= 2 and gate_ids.shape[1] > 1, "need at least two gate windows")
    require(gate_ids.dtype in (torch.int32, torch.int64) and int(gate_ids.min()) >= 0,
            "invalid teacher gate_ids dtype or negative token")
    completion_scope(gate_ids, mask)
    if plan_bound_spec(spec):
        binding = trace_digests(spec)
        require(not binding or "fit_ids" in spec, "on-policy traces need fit_ids")
        fit = read_tensors(base, spec["fit_ids"]) if binding else {}
        require_trace_pair(spec, base, plan=plan, gate=gate_ids, gate_mask=mask, fit=fit.get("input_ids"),
                           fit_mask=fit.get("completion_mask"))
        require(read_pin(base, spec["plan_inputs"]) == plan, "teacher plan differs")
        return (gate_ids, mask), binding, None, None, None, None, _source_sha256(spec, base)
    if _reference_mode(plan, spec) == TEACHER_REFERENCE_STREAMED:
        pinned, stage2 = _receipt_scope(spec, base)
        require((scope is None or scope.digest() == pinned.digest()) and read_pin(base, spec["plan_inputs"]) == plan,
                "streamed teacher plan or scope differs")
        scope = pinned
    else:
        stage2 = read_pin(base, spec["receipt"])
    receipt_dir = pin(base, spec["receipt"]).path.parent
    binding = receipt_trace_digests(spec, base, stage2["evidence"], receipt_dir, plan, gate=gate_ids, gate_mask=mask)
    protocol_ref = stage2["evidence"]["protocol"]
    require(protocol_ref["sha256"] == scope.protocol_sha256, "different Stage 2 protocol")
    protocol = read_pin(receipt_dir, protocol_ref)
    require(_source_sha256(spec, base) == scope.checkpoint_sha256, "served source differs from Stage 2")
    return (gate_ids, mask), binding, stage2, protocol, receipt_dir, scope, scope.checkpoint_sha256


def _record_window(path, tokens, value):
    window = value["window"]
    with _open_window(path, "rb") as stream:
        _check_window(stream, window, [len(tokens) - 1, value["vocab_size"]])
    return dict(window, path=path.name)


def _teacher_binding(spec, scope, model):
    """A coupled teacher names its Stage 2 scope. A plan-bound teacher names its plan."""
    if scope is None:
        return dict(plan_inputs_sha256=spec["plan_inputs"]["sha256"], model_sha256=model)
    return dict(scope_digest=scope.digest(), model_sha256=scope.checkpoint_sha256)


def _teacher_document(state, gate, windows):
    """The ``teacher_logits.json`` index of ``windows``. A gate shard uses it for its own windows."""
    (positions, vocab), dtype = windows[0]["shape"], windows[0]["dtype"]
    require(all((w["shape"], w["dtype"]) == ([positions, vocab], dtype) for w in windows),
            "invalid teacher window shape or dtype")
    return dict(windows=windows, gate_ids_sha256=gate, **state["bound"], shape=[len(windows), positions, vocab],
                vocab_size=vocab, stored_dtype=dtype, **({"schema": LOGIT_SCHEMA} if dtype in LOGIT_DTYPES else {}),
                **state["identity"])


def _finish_teacher(spec, output, gate_ids, mask, state, rows, graph_replay_ms=None):
    """Publish the index and the arm from the rows of all gate windows."""
    index = _teacher_document(state, spec["gate_ids"]["sha256"], [row["window"] for row in rows])
    require(int(gate_ids.max()) < index["vocab_size"], "teacher gate_ids token outside vocabulary")
    ref = write(output, "teacher_logits.json", codec.encoded(index))
    values = [row["value"] for row in rows]
    arm = _gold_arm(spec, state["bound"], state["runtime"], state["binding"], ref, [v["nll"] for v in values],
                    state["mode"], None if mask is None else completion_metrics(values, student=False))
    if graph_replay_ms is not None:
        arm["graph_replay_ms"] = graph_replay_ms
    if "greedy" in rows[0]:
        arm["metrics"]["greedy"] = [row["greedy"] for row in rows]
    write(output, "arm.json", codec.encoded(arm))


# A gate shard. ``shard`` = {index, count, replica} selects whole sequence batches of the gate for one complete
# replica. The shards of one arm share the rest of the request. The join compares what these keys leave out.
SHARD_KEYS = {"shard", "teacher_windows", "teacher_logits", "checkpoint"}


def _shard_windows(spec, count, group=1):
    """The gate windows that this replica scores: all of them without a ``shard``."""
    if "shard" not in spec:
        return list(range(count))
    from .replica_shards import take_shard

    shard = spec["shard"]
    require(isinstance(shard, dict) and shard.keys() == {"index", "count", "replica"}
            and all(type(shard[k]) is int for k in ("index", "count")) and 0 <= shard["index"] < shard["count"],
            "invalid gate shard")
    return take_shard(range(count), (shard["index"], shard["count"]), group=group)


def _gold_shard_binding(spec, state):
    return dict(request_sha256=codec.sha256({k: v for k, v in spec.items() if k not in SHARD_KEYS}), state=state)


def _publish_shard(output, name, spec, state, owner, units):
    from .replica_shards import shard_record, write_shard

    return write_shard(output / name, shard_record(_gold_shard_binding(spec, state), owner, units))


def _teacher_records(spec, base, ids):
    """Join the checked per-window teacher records of one gate shard. Return its index and its window files."""
    from .pact_campaign_io import pinned_bytes
    from .replica_shards import join_shards, read_shard

    pins = spec["teacher_windows"]
    require(isinstance(pins, list) and pins, "a gate shard needs its teacher window records")
    records = [read_shard(pinned_bytes(base, ref)) for ref in pins]
    rows = join_shards(ids, records[0]["binding"], records)
    require(records[0]["binding"]["state"].get("gate_ids_sha256") == spec["gate_ids"]["sha256"],
            "the teacher window records belong to another gate")
    paths = {row[0]: pin(base, ref).path.parent for ref, record in zip(pins, records, strict=True) for row in record["units"]}
    gold = _teacher_document(records[0]["binding"]["state"], spec["gate_ids"]["sha256"], [row["window"] for row in rows])
    return gold, [paths[i] for i in ids]


def join_arm(spec, base, output, shards):
    """Publish one arm from the gate shards of independent replicas. This is the whole-population gate.

    ``shards`` pins the shard files: one for each window of a teacher, one for each replica of a student. Each
    window must occur exactly once. Each shard must come from a complete TP/EP replica, and all of them must
    record the same request, runtime, weights, dispatch and resident census. No shard publishes a verdict.
    """
    from tempfile import TemporaryDirectory
    from .io_engine import ordered_io_windows
    from .pact_campaign_io import pinned_bytes
    from .replica_shards import join_shards, ordered_shards, read_shard
    from .staged_manifest import open_directory

    require("shard" not in spec and shards, "the join needs the request of the complete gate and its shards")
    plan = read_pin(base, spec["plan_inputs"])
    mode, teacher = _reference_mode(plan, spec), spec["kind"] == "teacher"
    scope = None if plan_bound_spec(spec) else stage4_scope(spec, base)
    (gate_ids, mask), binding, _, protocol, _, scope, source = _stage4_gate(spec, base, plan, scope)
    records = [read_shard(pinned_bytes(base, ref)) for ref in shards]
    state = records[0]["binding"]["state"]
    rows = join_shards(range(len(gate_ids)), _gold_shard_binding(spec, state), records)
    tp, ep = serving_ranks(scope, plan)
    world = 1 if teacher and mode == TEACHER_REFERENCE_STREAMED else tp * ep
    require(all(r["replica"]["world_size"] == world for r in records), "a gate shard needs one complete TP/EP replica")
    require(state["mode"] == mode and state["binding"] == binding and state["bound"] == _teacher_binding(spec, scope, source),
            "gate shards belong to another campaign")
    owners = [r["replica"] for r in ordered_shards(range(len(gate_ids)), records)]
    graph_mode = state["runtime"].get("graph_mode", "none") if scope is None else scope.graph_mode
    full_replay = graph_mode == "full_replay" and not (teacher and mode == TEACHER_REFERENCE_STREAMED)
    replays = [o.get("graph_replay_ms") for o in owners]
    require(all(type(ms) in (int, float) and isfinite(ms) and ms > 0 if full_replay else ms is None for ms in replays),
            "each replica of a full_replay arm needs its own CUDA graph replay, and no other replica has one")
    replay = max(replays) if full_replay else None
    if not teacher:
        gold = read_pin(base, spec["teacher_logits"])
        teacher_index(gold, scope, spec["gate_ids"]["sha256"], gate_ids.tolist(), plan=plan, spec=spec)
        require("runtime" not in gold or gold["runtime"].get("built_extensions_sha256")
                == protocol.get("built_extensions_sha256"), "teacher built extension bank differs from Stage 2")
        require([row["teacher_window"] for row in rows] == gold["windows"], "a gate shard used another teacher window")
        backings = owners[0].get("backings")
        require(isinstance(backings, list) and backings and all(
            codec.encoded(o.get("backings")) == codec.encoded(backings) for o in owners[1:]),
                "the replicas have empty or different resident backings")
        ref = state["artifact"]["manifest"]
        require(Path(ref["path"]).name == ref["path"], "the serving manifest must be beside its gate shard")
        manifest, = {pinned_bytes(pin(base, shard).path.parent, ref) for shard in shards}
        return _finish_student(spec, base, output, scope, mask, state, rows, backings, replay, manifest=manifest)
    require(state.get("gate_ids_sha256") == spec["gate_ids"]["sha256"], "the teacher windows belong to another gate")
    sources = {u[0]: pin(base, ref).path.parent for ref, r in zip(shards, records, strict=True) for u in r["units"]}

    def adopt(stage, i):
        """Copy a window to a new private file and hash the copied bytes. A later write to the shard cannot reach it."""
        name, digest = f"window-{i}.npy", IncrementalSha256()
        require(rows[i]["window"]["path"] == name, "invalid teacher window path")
        with _open_window(sources[i] / name, "rb") as src, _open_window(stage / name, "wb") as dst:
            while chunk := src.read(1 << 24):
                dst.write(chunk)
                digest.update(chunk)
            dst.flush()
            os.fsync(dst.fileno())
        require(digest.hexdigest() == rows[i]["window"]["sha256"], f"teacher window digest differs for window {i}")
        _record_window(stage / name, gate_ids[i].tolist(), dict(rows[i]["value"], window=rows[i]["window"]))

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as stage:
        for _ in ordered_io_windows(range(len(rows)), lambda pool, i: pool.submit(adopt, Path(stage), i).result, workers=4):
            pass
        # Every window is verified. Publish each one once, below a directory path without symlinks.
        os.close(open_directory(os.path.abspath(output), create=True))
        for i in range(len(rows)):
            os.link(Path(stage, f"window-{i}.npy"), output / f"window-{i}.npy", follow_symlinks=False)
    return _finish_teacher(spec, output, gate_ids, mask, state, rows, replay)


def _gold_arm(spec, bound, runtime, binding, teacher_ref, losses, mode, masked=None):
    """``masked`` is the ``completion_metrics`` of a completion-masked gate; ``losses`` then only counts windows."""
    reference = {"teacher_reference_mode": mode} if mode == TEACHER_REFERENCE_STREAMED else {}
    metrics = dict(**binding, **reference, eval_window_count=len(losses), teacher_logits_sha256=teacher_ref["sha256"],
                   gate_ids_sha256=spec["gate_ids"]["sha256"],
                   **(dict(ppl=exp(mean(losses)), nll_per_sample=losses) if masked is None else masked))
    names = {"scope_digest": "stage2_scope_digest"}
    return dict(arm_name=campaign_label(spec["arm"]), kind=spec["kind"], runtime=runtime, teacher_logits=teacher_ref,
                metrics=metrics, verdict="pass", **{names.get(k, k): v for k, v in bound.items()}, **reference)


def streamed_teacher_arm(spec, base, output, *, device="cuda"):
    """Produce a native reference. Only the student runs in the Stage 2 serving runtime."""
    from types import SimpleNamespace
    from .pact_campaign_io import source_model_config, pinned_bytes, readonly_files
    from .pact_campaign_probe import streamed_gate

    plan = read_pin(base, spec["plan_inputs"])
    mode = _reference_mode(plan, spec)
    require(spec["kind"] == "teacher" and mode == TEACHER_REFERENCE_STREAMED, "expected streamed teacher reference mode")
    (gate_ids, mask), binding, _, _, _, scope, model = _stage4_gate(spec, base, plan)
    serving_ranks(scope, plan)
    identity = _streamed_identity(plan, None if scope is None else spec["receipt"]["sha256"])
    config = source_model_config(plan)
    vocab = config.get("text_config", config)["vocab_size"]
    require(type(vocab) is int and int(gate_ids.max()) < vocab, "teacher gate_ids token outside vocabulary")
    files = plan.get("reference_impl_files", {})
    declared = checkpoint_capabilities(config).reference_impl_files
    require(not declared or set(declared) == files.keys(), "checkpoint reference_impl_files differ from plan")
    root = Path(plan["model"]).resolve(strict=True)
    for name, digest in files.items():
        require((root / name).resolve(strict=True).is_relative_to(root), "reference file outside model")
        readonly_files([root / name])
        pinned_bytes(root, dict(path=name, sha256=digest))
    bound = _teacher_binding(spec, scope, model)
    from .replica_shards import runtime_identity

    state = dict(bound=bound, identity=identity | binding, binding=binding, mode=mode,
                 runtime=dict(device=str(device), **identity), gate_ids_sha256=spec["gate_ids"]["sha256"],
                 **({"producer": runtime_identity(device)} if "shard" in spec else {}))
    # The decoder runs whole sequence batches, and each batch size rounds differently. A shard keeps the batches.
    ids, rows = _shard_windows(spec, len(gate_ids), identity["sequence_batch"]), []
    if "shard" in spec:
        from .replica_shards import replica
        owner = replica(spec["shard"]["replica"])
    with closing(streamed_gate(plan, spec, base, output, gate_ids[ids], device=device)) as draws:
        for i, (hidden, project, last) in zip(ids, draws, strict=True):
            tokens, path = gate_ids[i].tolist(), output / f"window-{i}.npy"
            probe = SimpleNamespace(rank=0, hidden=hidden, score_logits=lambda x: (project(x), {}))
            value = score_window(probe, tokens, path, None,
                                 **({} if mask is None else {"completion_mask": mask[i].tolist()}))
            sample = _greedy(last)
            require(value["window"]["dtype"] in LOGIT_DTYPES and value["vocab_size"] == vocab
                    and value["token"] == sample["token"] and isclose(sample["logp"], value["logp"], abs_tol=2e-4),
                    "native sampler differs from full-vocabulary head")
            rows.append(dict(window=_record_window(path, tokens, value), value=_score_row(value), greedy=sample))
            if "shard" in spec:  # A student can score this window now.
                _publish_shard(output, f"window-{i}.json", spec, state, owner, [(i, rows[-1])])
    if "shard" not in spec:
        _finish_teacher(spec, output, gate_ids, mask, state, rows)


def _score_row(value):
    return {k: v for k, v in value.items() if k not in ("window", "dispatch")}


def workload_phases(frontier, scope):
    phases = frontier["phase_labels"]
    require(frontier["scope_digest"] == scope.digest() and phases and len(set(phases)) == len(phases)
            and [scope.phases[p].M for p in phases] == [m for m,n in frontier["workload"]["phases"] if n],
            "frontier workload phases differ from scope")
    return phases


def dispatch_labels(formats, degree, *, expert_parallel=1):
    require(type(expert_parallel) is int and expert_parallel > 0, "invalid expert parallel degree")
    return [{name: (f"rank{r}/" if r else "") + f"{fmt}/{name}" for name, fmt in formats.items()}
            for r in range(degree * expert_parallel)]


def launch_identity(record):
    return [record[k] for k in ("symbol", "decoder", "contract", "platform")]


def workload_launches(scope, checks, table, image, *, head):
    launches = {}
    for key, op in scope.operators.items():
        if op.family == "stock":
            continue
        for phase, shape in scope.phases.items():
            check = checks.get(key, {}).get(phase, {})
            platform = check.get("platform")
            pair = op.launches[phase]
            m = shape.batch_size if op.modules == (head,) else shape.M
            require(check.get("agreement", {}).get("agrees") is True and check.get("problems") == []
                    and platform and all(cell_attests_launch(table, scope, op, pair, platform, m, image, rung=q)
                                         for q in set(op.reference_rungs)),
                    f"unqualified workload launch for {key}/{phase}")
            launches[key, phase] = [*pair, op.activation_contract, platform]
    return launches


def priced_workload(scope, priced, modules, labels, table, image, head):
    """Check the scheduled lane at each deployed rate against the pinned cells."""
    from dataclasses import replace

    require(len(labels) == scope.tensor_parallel, "incomplete workload ranks")
    launches = workload_launches(scope, priced["cell_launch_agreement"], table, image, head=head)
    operators = dict(scope.operators)
    for name, info in modules.items():
        frame = priced["frames"][f"{info['format']}/{name}"]
        if "reference_operators" not in frame:
            continue
        rungs = tuple(r["q256"] for r in info["source_roles"])
        require(len(frame["reference_operators"]) == len(labels), "incomplete modeled dispatch ranks")
        for rank, key in enumerate(frame["reference_operators"]):
            op = scope.operators[key]
            require(op.modules == (name,) and op.rank == rank and tuple(info["member_order"]) == op.role_order,
                    "modeled dispatch owner differs")
            label = labels[rank][name]
            from .activation_operators import candidate_scale_group_k
            groups = tuple(candidate_scale_group_k(info["role_formats"][m]) for m in info.get("member_order", ())
                           if "role_formats" in info)
            selected = replace(op, reference_rungs=rungs, reference_scale_group_k=groups if any(groups) else (),
                               launches=frame["launches"][key])
            operators[label] = selected
            for phase, shape in scope.phases.items():
                platform = launches[key, phase][-1]
                pair = tuple(selected.launches[phase])
                m = shape.batch_size if name == head else shape.M
                require(all(cell_attests_launch(table, scope, selected, pair, platform, m, image, rung=q)
                            for q in set(rungs)), f"unqualified modeled workload launch for {label}/{phase}")
                launches[label, phase] = [*pair, selected.activation_contract, platform]
    return replace(scope, operators=operators), launches


def workload_evidence(phases, gate_coords, scope, modules, labels, launches, *, head=None):
    from .pact_campaign_plan import assignment_tag

    require(len(labels) == scope.tensor_parallel and all(labels), "incomplete workload ranks")
    structures = {name: manifest_structure(info) for name, info in modules.items()}
    for rank, owners in enumerate(labels):
        require(owners.keys() == structures.keys(), "incomplete workload modules")
        for name, operator in owners.items():
            require(operator in scope.operators, f"unqualified workload operator {operator}")
            op = scope.operators[operator]
            info = modules[name]
            rungs = set(op.reference_rungs)
            require(op.rank == rank and op.modules == (name,), f"unqualified workload operator {operator}")
            require(op.structure == structures[name], f"workload structure differs for {operator}")
            require(assignment_tag(op.formats) == info["format"]
                    and op.activation_contract == info["contract"]
                    and ("source_roles" not in info or tuple(r["q256"] for r in info["source_roles"]) == op.reference_rungs)
                    and bool(info["roles"]) and all(role["q256"] in rungs for role in info["roles"]),
                    f"workload candidate differs for {operator}")
    evidence = {}
    for phase in phases:
        shape = scope.phases[phase]
        coords = gate_coords[phase]
        windows, length = coords["windows"], coords["context_length"]
        require(len(windows) == shape.batch_size and length == shape.context_length
                and len(windows)*length == shape.M and windows and length > 0
                and len(set(windows)) == len(windows) and all(type(i) is int and i >= 0 for i in windows),
                f"held-out workload coordinates differ at {phase}")
        ranks = []
        for owners in labels:
            ranks.append({operator: (["dense"] if name == head else []) + launches[operator, phase]
                          for name, operator in owners.items()})
        evidence[phase] = dict(coordinates=coords, ranks=ranks)
    return evidence


def run_workload(phases, gate_coords, ids, scope, modules, labels, launches, forward, *, plan, head=None):
    expected = workload_evidence(phases, gate_coords, scope, modules, labels, launches, head=head)
    coverage, platforms = {}, set()
    for phase, proof in expected.items():
        coords = proof["coordinates"]
        windows, length = coords["windows"], coords["context_length"]
        require(all(i < len(ids) and length <= len(ids[i]) for i in windows), "workload exceeds gate windows")
        rows, _ = forward([ids[i][:length] for i in windows], mode="whole", routes={})
        _check_ranks(rows, scope, "workload", plan)
        ranks = []
        for row, owners in zip(rows, labels, strict=True):
            require(row["records"].keys() == owners.keys(), "incomplete workload dispatch")
            records = {owners[n]: ([r.get("kind")] if n == head else []) + launch_identity(r)
                       for n, r in row["records"].items()}
            ranks.append(records)
            platforms.update(r[-1] for r in records.values())
        coverage[phase] = dict(coordinates=coords, ranks=ranks)
        require(coverage[phase] == proof, f"served workload launch differs at {phase}")
    return coverage, platforms


def manifest_structure(info):
    return "routed_moe" if "source_layout" in info else "dense"


def campaign_export_metadata(scope, *, plan, image, platform, modules, assignment, manifest):
    from .tessera_serving_scope import ServingTarget, scope_provenance

    require(scope.tessera_serve_mode == "resident", "export metadata requires a resident Stage 2 scope")
    target = ServingTarget(platform, image, scope.execution_mode, scope.tessera_serve_mode,
                           graph_mode=getattr(scope, "graph_mode", "none"))
    contexts = {unit: target.context(manifest_structure(info))
                for info in modules.values() for unit in info["member_order"] if unit in assignment}
    tp, ep = serving_ranks(scope, plan)
    serving = scope_provenance(target, contexts, tp_degree=tp)
    if ep > 1:
        serving.update(ep_degree=ep, world_size=tp * ep)
    return {"tessera_serving_scope": serving,
            **({"tessera_hessian": manifest["tessera_hessian"]} if manifest.get("tessera_hessian") else {})}


def matches_serving_scope(runtime, scope, plan=None):
    """The runtime names its physical ``tp`` and ``ep``. Their product is the Stage 2 world. A plan names the same split."""
    tp, ep = runtime.get("tp"), runtime.get("ep", 1)
    return (type(tp) is int and type(ep) is int and tp > 0 and ep > 0
            and tp * ep == scope.tensor_parallel == len(scope.rank_ownership)
            and (plan is None or (plan.get("tensor_parallel"), plan.get("expert_parallel", 1)) == (tp, ep))
            and runtime["contract_sha256"] == scope.contract_sha256
            and runtime["image_digest"] == scope.runtime_image_digest and runtime["tessera_commit"] == scope.tessera_commit
            and runtime.get("serving_source_sha256") == scope.serving_source_sha256
            and runtime["execution_mode"] == scope.execution_mode
            and runtime.get("graph_mode", "none") == scope.graph_mode
            and bool(runtime.get("forward_compiled", False)) == scope.forward_compiled
            and runtime["decode_once"] == scope.tessera_e4m3_decode_once)


def _gold_inventory(rows, scope, labels, plan, assignment, unified_memory=None, modules=None):
    from .activation_operators import is_mcw1_format
    from .pact_embedding import module_carry_bytes, verify_lookup_storage

    tp, ep = serving_ranks(scope, plan)
    require(isinstance(rows, (list, tuple)) and isinstance(labels, (list, tuple))
            and len(rows) == len(labels) == tp * ep, "incomplete inventory ranks")
    embedding = _mapping(plan.get("embedding", {}), "embedding")
    owner = embedding.get("owner")
    needs_lookup = "formats" in embedding or is_mcw1_format(embedding.get("format"))
    require(isinstance(owner, str) or owner is None and not needs_lookup, "invalid embedding owner")
    lookup = {} if modules is None else _mapping(modules, "modules").get(owner, {})
    _mapping(lookup, "embedding module")
    _mapping(assignment, "assignment")
    resident, backings = [], []
    for rank, row in enumerate(rows):
        require(isinstance(row, Mapping) and isinstance(row.get("backings"), (list, tuple)), "invalid inventory row")
        operators = _mapping(labels[rank], "resident labels")
        # Old TP inventories give the rank on each backing only.
        if ep > 1 or {"rank", "tp_rank", "ep_rank"} & row.keys():
            _check_rank(row, rank, tp)
        sizes, observed = {}, set()
        stock = f"rank{rank}/stock" if rank else "stock"
        for item in row["backings"]:
            _check_rank(item, rank, tp)
            name, size = item.get("backing"), item.get("byte_count")
            require(isinstance(name, str) and name and name not in sizes and type(size) is int and size > 0,
                    "invalid resident backing")
            sizes[name] = size
            owners = item.get("owners")
            if ep > 1 or needs_lookup or "owners" in item:
                require(isinstance(owners, (list, tuple)) and owners, "missing resident owners")
                for entry in owners:
                    module = _mapping(entry, "resident owner").get("module")
                    require(isinstance(module, str) and isinstance(entry.get("operator"), str), "invalid resident owner")
                    if ep > 1:
                        require(entry["operator"] == operators.get(module, stock), "wrong resident operator")
                        observed.add(entry["operator"])
            backings.append(item)
        require(ep == 1 or set(operators.values()) <= observed, "incomplete resident operators")
        total = row.get("resident_cuda_bytes")
        require(type(total) is int and total == sum(sizes.values()) > 0, "resident bytes differ from backings")
        resident.append(total)
    verify_lookup_storage(plan, assignment, backings, unified_memory,  # TP-sharded, one copy in each EP group
                          carry_blob_bytes_by_rank=module_carry_bytes(lookup))
    return resident, backings


def served_arm(spec, base, output, plan, modules, assignment, runtime, call, forward, labels, manifest_ref, scope, scales,
               *, contract_raw, publish=True):
    """Score one teacher or one served arm on the gate of one Stage 2 receipt.

    The receipt fixes the gate and the trace pair. ``stage4_scope`` requires ``spec["gate_ids"]`` to be the
    receipt's ``gate_ids`` evidence and the plan to be the plan of the receipt's scope. ``receipt_trace_digests``
    requires the spec's ``fit_trace``/``gate_trace`` digests to equal the receipt's. A receipt that names the
    traces gates on the held-out on-policy file. A receipt without them gates on standard text. Thus one pass
    scores one gate, and scores on both gates need two Stage 2 receipts:

    1. Text gate. A receipt whose request names no trace key and pins the standard-text ``gate_ids``. Run the
       teacher pass and each arm pass with ``receipt`` set to this receipt, the same ``gate_ids`` and no
       trace key.
    2. On-policy gate. A receipt whose request names ``fit_trace`` and ``gate_trace`` and pins the held-out
       ``ids.safetensors`` as ``gate_ids``. Run a second teacher pass and each arm pass with ``receipt``
       set to this receipt and the same three pins. These passes read the tokenizer identity
       (``require_trace_pair``) from the plan's model directory, which the Stage 4 jobs mount read-only. Only
       a caller that omits that mount needs a plan that carries ``tokenizer_sha256``.
    3. Join. ``python -m prismaquant.on_policy_traces dual-report --pair DIR`` takes the two teacher records
       and the arm records of each gate. It refuses an arm name that is not one source checkpoint, one
       assignment and one served-weight digest on both gates.

    Each receipt has its own Stage 2 arms: the Stage 2 join requires each measured arm to record the trace
    digests of its request, and the protocol digest in the scope binds those arms. The teacher logits and the
    prices of an arm must have the scope digest of the receipt of that pass. No run has shown that a ``pact``
    arm gets the same assignment under the two receipts. A uniform arm does not use a frontier. Selection reads
    one receipt, so it continues to join arms on one ``gate_ids_sha256``.
    """
    # A plan-bound teacher has no scope here. Each student checks its runtime against the student's scope.
    require((scope is None) == plan_bound_spec(spec), "only a plan-bound teacher runs without a Stage 2 scope")
    require(scope is None or scope.tessera_serve_mode == "resident", "Gold requires a resident Stage 2 scope")
    tp, ep = serving_ranks(scope, plan)
    require(scope is None or matches_serving_scope(runtime, scope, plan) and runtime["flags"] == scope.runtime_flags,
            "different Stage 2 runtime")
    teacher = spec["kind"] == "teacher"
    mode = _reference_mode(plan, spec)
    require(not teacher or mode == TEACHER_REFERENCE_RESIDENT, "use streamed_teacher_arm for a streamed teacher")
    (gate_ids, mask), binding, stage2, protocol, receipt_dir, scope, source_sha = _stage4_gate(spec, base, plan, scope)
    ids, gate = gate_ids.tolist(), spec["gate_ids"]["sha256"]
    chosen = _shard_windows(spec, len(ids))
    require(protocol is None or runtime.get("built_extensions_sha256") == protocol.get("built_extensions_sha256"),
            "served built extension bank differs from Stage 2")
    if teacher:
        model = plan.get("model")
        require(isinstance(model, str) and model, "invalid teacher model")
        options = campaign_json(runtime["flags"].get("engine_options", "{}"))
        model_dtype = options.get("dtype") if isinstance(options, dict) else None
        require(model_dtype in ("bfloat16", "bf16"), "expected BF16 teacher dtype")
    else:
        from .pact_campaign_plan import dispatched_modules, sidecar_formats
        from .pact_campaign_prices import frame_identity, priced_frame_identities

        priced = read_pin(base,spec["prices"])
        require(priced["scope_digest"] == scope.digest(), "different price scope")
        require("teacher_windows" not in spec or "shard" in spec, "only a gate shard reads teacher window records")
        if "teacher_windows" in spec:
            gold, gold_dirs = _teacher_records(spec, base, chosen)
            teacher_index(gold, scope, gate, [ids[i] for i in chosen], plan=plan, spec=spec, window_ids=chosen)
        else:
            gold = read_pin(base,spec["teacher_logits"])
            teacher_index(gold, scope, gate, ids, plan=plan, spec=spec)
            gold = gold | dict(windows=[gold["windows"][i] for i in chosen])
            gold_dirs = [pin(base,spec["teacher_logits"]).path.parent] * len(chosen)
        require("runtime" not in gold or gold["runtime"].get("built_extensions_sha256")
                == protocol.get("built_extensions_sha256"), "teacher built extension bank differs from Stage 2")
    rows = []
    if not teacher:
        phases = tuple(scope.phases)
        if spec["kind"] == "pact":
            frontier = read_pin(base,spec["frontier"])
            phases = workload_phases(frontier, scope)
        head = kl_head_module(modules, plan)
        head_name = head[0] if head else None
        image = spec["image"]
        require(priced["inputs"]["image"] == image, "serving image differs from prices")
        table, _, contract, image = require_campaign_runtime(
            scope.tessera_commit, scope.contract_sha256, scope.serving_source_sha256,
            scope.runtime_image_digest, image=image, contract_raw=contract_raw)
        require_plan_serving_image(plan, image, contract=contract)
        dispatch_scope, launches = priced_workload(scope, priced, modules, labels, table, image, head_name)
        frames = priced_frame_identities(priced, modules)
        dispatched = dispatched_modules(plan, modules)
        for name, info in dispatched.items():
            require(frames[name] == frame_identity(info, scales.get(name),
                    modeled="reference_operators" in priced["frames"][f"{info['format']}/{name}"]),
                    f"served roles or activation scales differ from priced wires at {name}")
        if sidecars := {name: modules[name] for name in sidecar_formats(plan, modules)}:
            # No measured forward dispatches a sidecar through an operator. Compare its bytes before the workload.
            require_sidecar_frames(priced, sidecars, audit_wires(Path(spec["checkpoint"]), sidecars, complete=False))
        coverage, platforms = run_workload(phases, protocol["gate_phases"], ids, dispatch_scope,
                                           dispatched, labels, launches, forward, plan=plan, head=head_name)
        workload_dispatches = sum(len(ops) for phase in coverage.values() for ops in phase["ranks"])

    def teacher_state():
        identity = dict(model=model, model_dtype=model_dtype)
        if scope is None:  # The students check these against their Stage 2 scope.
            identity.update(binding, runtime=runtime)
        return dict(bound=_teacher_binding(spec, scope, source_sha), identity=identity, binding=binding, mode=mode,
                    runtime=runtime, gate_ids_sha256=gate)

    graph_replay_ms = None
    if (runtime.get("graph_mode", "none") if scope is None else scope.graph_mode) == "full_replay":
        graph_rows, _ = forward([ids[0][:1]], mode="graph_whole", routes={})
        _check_ranks(graph_rows, scope, "graph replay", plan)
        require(all(type(row.get("graph_replays")) is int and row["graph_replays"] == 1
                        and type(row.get("whole")) in (int, float) and isfinite(row["whole"]) and row["whole"] > 0
                        for row in graph_rows),
                "Stage 4 full_replay arm did not replay a FULL CUDA graph")
        graph_replay_ms = max(row["whole"] for row in graph_rows)
    for slot, i in enumerate(chosen):
        tokens, native, fallback, ranks = ids[i], 0, 0, None
        live,generations = forward([tokens], mode="logits", routes={})
        if not teacher:
            _check_ranks(live, scope, "KL dispatch", plan)
            matches = [p for p,c in scope.phases.items() if (c.batch_size,c.context_length) == (1,len(tokens))]
            require(matches, "no Stage 2 phase for KL window")
            for row, owners in zip(live, labels, strict=True):
                require(row["records"].keys() == owners.keys(), "incomplete KL dispatch")
                for name, rec in row["records"].items():
                    key = owners[name]
                    require((name != head_name or rec.get("kind") == "dense")
                            and all(launches[key, p] == launch_identity(rec) for p in matches),
                            "KL dispatch differs from qualified phase")
            native += sum(len(row["records"]) for row in live)
        path = output / f"window-{i}.npy"
        ref = None if teacher else dict(gold["windows"][slot],path=str(pin(gold_dirs[slot],gold["windows"][slot]).path))
        if mode == TEACHER_REFERENCE_STREAMED:
            ref["reference_mode"] = mode
        scores = call("logits",tokens=tokens,destination=str(path),teacher=ref,
                      **({} if mask is None else {"completion_mask": mask[i].tolist()}))
        if not teacher:
            ranks = [{k: v[k] for k in ("rank", "dispatch", "tp_rank", "ep_rank") if k in v} for v in scores]
            observed, fallback = kl_dispatch_counts(ranks, head, len(tokens), dispatch_scope, launches, plan=plan,
                                                    image=image, table=table)
            native += observed
        value = scores[0]
        if mode == TEACHER_REFERENCE_STREAMED:
            require(value.get("teacher_window_sha256") == ref["sha256"] and value.get("vocab_size") == gold["vocab_size"],
                    "missing or different streamed teacher window evidence")
        generated, = generations[0].outputs
        token, = generated.token_ids
        require(value["token"] == token and isclose(generated.logprobs[0][token].logprob,value["logp"],abs_tol=2e-4),
                "served sampler differs from full-vocabulary head")
        if teacher and not publish:  # Only rank zero wrote the logits in its private directory.
            continue
        rows.append(dict(value=_score_row(value), **(dict(window=_record_window(path, tokens, value)) if teacher else dict(
            native=native, fallback=fallback, head=ranks if head else None, teacher_window=gold["windows"][slot]))))
        if "shard" in spec:
            from .replica_shards import replica
            owner = replica(spec["shard"]["replica"], world_size=tp * ep, ranks=[v["rank"] for v in scores],
                            graph_replay_ms=graph_replay_ms)
            if teacher:  # A student can score this window now.
                _publish_shard(output, f"window-{i}.json", spec, teacher_state(), owner, [(i, rows[-1])])
    bound = _teacher_binding(spec, scope, source_sha)
    if teacher:
        if publish and "shard" not in spec:
            _finish_teacher(spec, output, gate_ids, mask, teacher_state(), rows, graph_replay_ms)
        return
    binaries = protocol["native_extensions"]
    require(codec.sha256(dict(packages=runtime["packages"], native_extensions=binaries)) == scope.kernel_build_sha256,
            "serving toolchain differs from Stage 2")
    extensions = call("extensions")
    require(len(extensions) == tp * ep, "incomplete extension ranks")
    verify_served_native_extensions(extensions, binaries, runtime, scope, contract=contract,
                                    expected_bank_sha256=protocol.get("built_extensions_sha256"))
    resident, backings = _gold_inventory(call("inventory",labels=labels), scope, labels, plan, assignment,
                                         priced.get("unified_memory"), modules)
    if not publish:
        return
    containers = {n:v["container_bytes"] for n,v in modules.items()}
    checkpoint = Path(spec["checkpoint"])
    manifest = read_pin(output, manifest_ref)
    tables = authenticated_tables(checkpoint, manifest)
    stored_blobs = None
    if tables and "producer_catalog" in stage2["evidence"]:
        producer = read_pin(receipt_dir, stage2["evidence"]["producer_catalog"])
        stored_blobs = catalog_stored_blobs(producer["catalog"])
    refs = {}
    digests = audit_wires(checkpoint, modules, tables=tables, refs=refs, stored_blobs=stored_blobs)
    shared = require_priced_alphabets(priced, modules, manifest, refs=refs, digests=digests)
    wire, bpp = payload_accounting(plan, priced, containers)
    from .pact_campaign_control import served_weight_digest
    artifact = dict(weight_content_sha256=served_weight_digest(checkpoint),quantizable_params=priced["quantizable_params"],wire_bytes=wire,container_bytes=containers,
        payload_bpp=bpp,
        wire_digests=digests, exported_wire_sha256=codec.sha256(digests), assignment_sha256=codec.sha256(assignment),
        manifest=manifest_ref, **shared)
    export = None
    if spec["kind"] == "pact":
        point, = [p for p in frontier["points"] if p["point_id"] == spec["point_id"]]
        require(frontier["schedule_sha256"] == priced["schedule"]["sha256"] and point["assignment"] == assignment
                and point["resident_by_rank"] == resident and point["wire_bytes"] == wire, "PACT point differs from live arm")
        proposal = read_pin(base,spec["proposal"])
        require(proposal["__prismaquant__"]["prefill_frontier_replay"]["point_id"] == point["point_id"], "different replay")
        platform, = platforms
        export = campaign_export_metadata(scope, plan=plan, image=spec["image"], platform=platform,
            modules=modules, assignment=assignment, manifest=manifest)
    else:
        endpoint = priced["uniform_endpoints"][spec["uniform_endpoint"]]
        require(spec["kind"] == "uniform" and endpoint["resident_by_rank"] == resident and endpoint["wire_bytes"] == wire
                and all(modules.get(n, {}).get("format", assignment.get(n)) == f for n,f in endpoint["format_by_block"].items()), "uniform census differs")
    require(all(resident), "empty live measurement")
    state = dict(bound=bound, binding=binding, mode=mode, runtime=runtime, assignment=assignment, artifact=artifact,
                 resident=resident, export=export, workload_dispatches=workload_dispatches,
                 dispatch=dict(gate_ids_sha256=gate, manifest_sha256=manifest_ref["sha256"],
                               frames_sha256=codec.sha256(frames), phases=coverage))
    if "shard" in spec:
        _publish_shard(output, "shard.json", spec, state, dict(owner, backings=backings), zip(chosen, rows))
        return
    _finish_student(spec, base, output, scope, mask, state, rows, backings, graph_replay_ms)


def _finish_student(spec, base, output, scope, mask, state, rows, backings, graph_replay_ms=None, *, manifest=None):
    """Publish the arm and its promotion receipt from the live state and the rows of all gate windows.

    ``manifest`` has the serving manifest bytes of a joined arm. The selection reads them beside the arm.
    """
    from .kl_measurement import summarize_per_sequence_kl
    from .layer_config import PACT_V2_SERVED_VALIDATION_SCHEMA

    values, resident, artifact, dispatch = [r["value"] for r in rows], state["resident"], state["artifact"], state["dispatch"]
    kl, teacher_ref = [v["kl"] for v in values], spec["teacher_logits"]
    arm = _gold_arm(spec, state["bound"], state["runtime"], state["binding"], teacher_ref, [v["nll"] for v in values],
                    state["mode"], None if mask is None else completion_metrics(values, student=True))
    metrics = arm["metrics"]
    if graph_replay_ms is not None:
        arm["graph_replay_ms"] = graph_replay_ms
    if mask is None:
        metrics.update(_flip_metrics(values), kl_per_sample=kl,kl_tail_domain="sequence",kl_mean=mean(kl),kl_stderr=stdev(kl)/sqrt(len(kl)),
                       **{k:v for k,v in summarize_per_sequence_kl(kl).items() if k in ("kl_p95","kl_p99","kl_max")})
    require(all(type(r[k]) is int and r[k] >= 0 for r in rows for k in ("native", "fallback")), "invalid dispatch count")
    native = state["workload_dispatches"] + sum(r["native"] for r in rows)
    fallback = sum(r["fallback"] for r in rows)
    require(native > 0, "empty live measurement")
    require(fallback == 0, "a passed arm cannot have fallback dispatches")
    if manifest is not None:
        write(output, artifact["manifest"]["path"], manifest)
    if rows[0]["head"]:
        dispatch["kl_head"] = [r["head"] for r in rows]
    artifact["workload_dispatch"] = dispatch
    if arm["kind"] == "pact":
        frontier = read_pin(base,spec["frontier"])
        point, = [p for p in frontier["points"] if p["point_id"] == spec["point_id"]]
        receipt = dict(schema=PACT_V2_SERVED_VALIDATION_SCHEMA,frontier_sha256=spec["frontier"]["sha256"],
            point_id=point["point_id"],assignment_sha256=artifact["assignment_sha256"],scope_digest=scope.digest(),
            proposal_config_sha256=spec["proposal"]["sha256"],exported_wire_sha256=artifact["exported_wire_sha256"],
            runtime_contract_sha256=scope.contract_sha256,serve_mode=scope.tessera_serve_mode,
            tessera_e4m3_decode_once=state["runtime"]["decode_once"],
            teacher_logits_sha256=teacher_ref["sha256"],eval_window_count=len(rows),payload_bpp=artifact["payload_bpp"],
            quantizable_params=artifact["quantizable_params"],
            full_vocab_kl_mean=metrics["kl_mean"],full_vocab_kl_stderr=metrics["kl_stderr"],ppl=metrics["ppl"],
            kl_tail={k:metrics[k] for k in ("kl_p95","kl_p99","kl_max")},live_resident_bytes=resident,
            solver_resident_by_rank=point["resident_by_rank"],resident_cap_bytes=frontier["caps"]["resident"],
            workload_dispatch_sha256=codec.sha256(dispatch),native_dispatches=native,fallback_dispatches=fallback,verdict="pass")
        if state["mode"] == TEACHER_REFERENCE_STREAMED:
            receipt["teacher_reference_mode"] = state["mode"]
        arm["tessera_serving_scope"] = state["export"]["tessera_serving_scope"]
        if hessian := state["export"].get("tessera_hessian"):
            arm["hessian"] = hessian
        receipt["export_metadata_sha256"] = codec.sha256(state["export"])
        arm.update(replay=dict(case=spec["case"],point_id=point["point_id"]),
                   promotion_receipt=write(output,"served_validation.json",codec.encoded(receipt)))
    else:
        arm["workload_dispatch_sha256"] = codec.sha256(dispatch)
    assignment = state["assignment"]
    arm.update(artifact=artifact,assignment=write(output,"assignment.json",codec.encoded(assignment)),native_dispatches=native,
        fallback_dispatches=fallback,unmatched_or_missing_native_dispatches=0,resident_bytes=sum(resident),resident_delta_bytes=0,
        resident=write(output,"resident.json",codec.encoded(dict(backings=backings,resident_bytes=sum(resident),resident_delta_bytes=0))))
    write(output,"arm.json",codec.encoded(arm))
