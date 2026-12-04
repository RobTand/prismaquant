"""One make, preflight and replay contract for each ship-record slot."""
from __future__ import annotations
import base64
import binascii
from dataclasses import dataclass
import fnmatch
from fractions import Fraction
import gzip
import io
import json
import math
import os
from pathlib import Path
import re
import stat
import time
from typing import Any, Callable, Mapping, Sequence
import zlib

BOUNDARY_ENDPOINT = "/v1/chat/completions"
BOUNDARY_REQUEST_SCHEMA = "prismaquant.boundary_chat_request/1"
BOUNDARY_RESPONSE_SCHEMA = "prismaquant.boundary_chat_response/1"
DEFAULT_MAX_PPL = 25.0
DEFAULT_MAX_P99_NLL = 6.0
DEFAULT_MAX_MEAN_NLL = 3.0
DEFAULT_MIN_GEN_LEN = 30               # chars in each generated completion
DEFAULT_MIN_MTP_ACCEPT_P0 = 0.60       # position-0 accept fraction
# These boundary values remain historical fail-closed defaults pending the
# paired-control decision in issue #87. They are not universal calibration claims.
DEFAULT_MAX_BOUNDARY_DEFECTS = 0
DEFAULT_BOUNDARY_TEMPERATURE = 1.0
DEFAULT_BOUNDARY_MAX_TOKENS = 64
DEFAULT_BOUNDARY_REPS = 6

#: Every slot all serving lanes must close before an artifact is shippable.
#: Keep this base tuple stable: no container inherits a plugin-only gate
#: merely because one lane adds one.
REQUIRED_SLOTS = ("native_export.eager", "native_export.graph", "ship_gate", "gold.kl", "gold.ppl")
GOLD_SLOTS = frozenset({"gold.kl", "gold.ppl"})
#: The byte-matched uniform control's verdict (RobTand/prismaquant#121).
UNIFORM_CONTROL_SLOT = "uniform_control"
OPTIONAL_SLOTS = (UNIFORM_CONTROL_SLOT,)
#: Principle 14's serve-side leg on the COMPRESSED-TENSORS lane (#631).  Stock
#: vLLM emits no route telemetry, so this lane's served side is read off the
#: running engine through vLLM's own ``LLM.apply_model`` by
#: ``validate_native_export --route-sweep-out``: the resolved quantization
#: method, scheme, scheme attributes and forward-dispatch count per module.
#: A separate slot from `route.trace` because it is a different observation
#: from a different producer -- a resolved-state sweep, not the serve's own
#: counters -- and reading the two through one verifier would hide which one
#: an artifact actually closed.  The record carries the sweeps and the config
#: text, and `verify` replays the comparison (`compressed_route_sweep_gate`).
ROUTE_SWEEP_SLOT = "route.sweep"
PRIMARY_METRIC_KEYS = ("kl_confident_mean", "kl_mean", "ppl", "mean_nll", "last_token_kl")
CARRIED_METRIC_KEYS = PRIMARY_METRIC_KEYS + (
    "kl_p99", "kl_max", "n_positions", "n_confident", "n_samples", "seqlen",
    "n_tokens_scored", "per_chunk_mean_nll", "max_chunk_mean_nll", "quantization",
    "score_positions", "serve_manifest", "teacher_evidence", "teacher_payload_sha256",
    "teacher_model", "mode", "prompt_top_k", "vocab_size", "split",
    "n_tokens_requested", "calibration_contract", "calibration_contract_sha256",
    "measurement_fidelity", "corpus_sha256", "weight_content_sha256",
    "tessera_serving_manifest_sha256", "performance_stack_fingerprint")
GOLD_PRIMARY_METRICS = {"gold.kl": ("kl_confident_mean", "kl_mean"),
                        "gold.ppl": ("ppl", "mean_nll")}

def verify_gold_record(
    slot: str,
    record: Mapping[str, Any],
) -> list[str]:
    """Require a slot-specific finite gold metric plus measurement identity."""
    problems: list[str] = []
    metrics = record.get("metrics")
    if not isinstance(metrics, Mapping):
        return [f"{slot}: missing structured gold metrics"]
    allowed = GOLD_PRIMARY_METRICS[slot]
    finite = [
        key for key in allowed
        if key in metrics
        and (val := _finite_float(metrics[key])) is not None
        and val >= 0
    ]
    bad_primary = [
        key for key in allowed
        if key in metrics
        and metrics[key] is not None
        and ((val := _finite_float(metrics[key])) is None or val < 0)
    ]
    if not finite:
        problems.append(
            f"{slot}: carries no finite non-negative slot-specific metric "
            f"from {allowed}"
        )
    elif bad_primary:
        problems.append(
            f"{slot}: primary metric(s) {bad_primary} must be finite non-negative numbers"
        )
    fingerprint = record.get("serve_fingerprint")
    if not isinstance(fingerprint, str) or re.fullmatch(
        r"[0-9a-f]{64}", fingerprint
    ) is None:
        problems.append(f"{slot}: missing exact serve fingerprint")
    commit = record.get("git_commit")
    if not isinstance(commit, str) or re.fullmatch(
        r"(?:[0-9a-f]{40}|[0-9a-f]{64})", commit
    ) is None:
        problems.append(f"{slot}: missing full producer git commit")
    tool = record.get("tool")
    if not isinstance(tool, str) or not tool:
        problems.append(f"{slot}: missing measurement tool identity")
    if slot == "gold.kl":
        if not any(
            isinstance(metrics.get(key), int)
            and not isinstance(metrics.get(key), bool)
            and metrics.get(key, 0) > 0
            for key in ("n_positions", "n_samples")
        ):
            problems.append(f"{slot}: missing positive KL sample/position count")
        # A positive count was never enough. `--score-positions final` scores
        # ONE position per sequence -- the window-final context -- which is the
        # cheap last-token "hook KL" screen that is triage-only and must never
        # be a promotion number (§5). It reports n_samples=8 and sails through
        # the count check above, so the card could not tell an 8-position screen
        # from a 4088-position gold measurement. Caught 2026-08-14 on the
        # Qwen3.8-27B lane, where the driver simply omitted the flag and the
        # tool's default is `final`.
        if metrics.get("score_positions") != "all":
            problems.append(
                f"{slot}: score_positions={metrics.get('score_positions')!r} — "
                "the gold KL contract is every prompt position "
                "(--score-positions all, n_positions = n_samples*(seqlen-1)). "
                "'final' is the last-token hook screen: triage only, never a "
                "promotion metric."
            )
    elif not isinstance(metrics.get("n_tokens_scored"), int) or isinstance(
        metrics.get("n_tokens_scored"), bool
    ) or metrics.get("n_tokens_scored", 0) <= 0:
        problems.append(f"{slot}: missing positive scored-token count")
    return problems


def _no_spec_decode_problems(slot, record):
    """Gold evidence must carry the explicit JSON boolean false."""
    spec = record.get("spec_decode_detected")
    if spec is False:
        return []
    if spec is None:
        state = "is unknown"
    elif spec is True:
        state = "is TRUE"
    else:
        state = f"={spec!r} is not the boolean false"
    return [
        f"{slot}: spec_decode_detected {state}. A gold number must be measured "
        "on a no-spec serve; spec decoding can report the DRAFT model's NLL "
        "instead of the measured artifact's (§7.5). Re-measure on a no-spec serve."
    ]


def _verify_native_export_record(
    slot: str,
    record: Mapping[str, Any],
    *,
    model_dir: str | os.PathLike | None = None,
    checkpoint_snapshot: Mapping[str, Any] | None = None,
) -> list[str]:
    """Replay the smoke arm's own stamped metrics against the slot it closes.

    `validate_native_export._record_arm` stamps the arm it actually ran
    (`metrics.arm`), its execution mode (`enforce_eager`), and how
    much it generated (`generated_chars`) — but `verify` compared only the
    slot key against `record["slot"]`, so an eager receipt closed the graph
    slot and a pass that generated nothing verified clean. The only site
    that knows the truth already writes it; this reads it.
    """
    problems: list[str] = []
    arm = slot.split(".", 1)[1] if "." in slot else slot
    metrics = record.get("metrics")
    if not isinstance(metrics, Mapping):
        return [f"{slot}: missing structured arm metrics"]
    if metrics.get("arm") != arm:
        problems.append(
            f"{slot}: metrics.arm={metrics.get('arm')!r} does not match the "
            f"slot arm {arm!r} — a mislabeled receipt, not a result"
        )
    # `validate_native_export._run_arm`: `arm = "eager" if enforce_eager else
    # "graph"`. The two execution modes have separate Tessera smoke gates.
    expected_eager = {"eager": True, "graph": False}.get(arm)
    if (
        expected_eager is not None
        and metrics.get("enforce_eager") is not expected_eager
    ):
        problems.append(
            f"{slot}: enforce_eager={metrics.get('enforce_eager')!r} "
            f"disagrees with the {arm} arm — this receipt ran under the "
            "other execution mode"
        )
    produced = metrics.get("generated_chars")
    if record.get("passed") is True:
        if (
            isinstance(produced, bool)
            or not isinstance(produced, int)
            or produced <= 0
        ):
            problems.append(
                f"{slot}: passed but generated_chars={produced!r} — a smoke "
                "pass that generated nothing is not evidence"
            )
    elif (
        not isinstance(produced, bool)
        and isinstance(produced, int)
        and produced > 0
    ):
        problems.append(
            f"{slot}: failed yet claims generated_chars={produced!r}"
        )
    max_new_tokens = metrics.get("max_new_tokens")
    if max_new_tokens is not None and (
        isinstance(max_new_tokens, bool)
        or not isinstance(max_new_tokens, int)
        or max_new_tokens <= 0
    ):
        problems.append(
            f"{slot}: max_new_tokens={max_new_tokens!r} is not a positive "
            "integer"
        )
    if arm == "graph":
        problems.extend(
            _verify_graph_receipt(
                record,
                model_dir=model_dir,
                checkpoint_snapshot=checkpoint_snapshot,
            )
        )
    return problems


GRAPH_SCOPE_FIELDS = (
    "image", "model_config_sha256", "tessera_src_sha256", "compilation_config",
    "speculative_tokens", "max_model_len", "max_num_seqs", "tensor_parallel_size",
    "fabric",
)
GRAPH_OBSERVATION_SCHEMA = "prismaquant.native_graph_observation/1"


def _verify_graph_receipt(
    record: Mapping[str, Any],
    *,
    model_dir,
    checkpoint_snapshot: Mapping[str, Any] | None = None,
) -> list[str]:
    """Bind the producer's observations before replaying the lane's equality rule."""
    from .digests import bytes_sha256hex, canonical_json, canonical_json_bytes, file_sha256hex
    from .schemas import strict_json_loads

    slot = "native_export.graph"
    metrics = record["metrics"]
    path = metrics.get("graph_receipt_path")
    digest = metrics.get("graph_receipt_sha256")
    if not isinstance(path, str) or not path:
        return [f"{slot}: missing graph_receipt_path"]
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        return [f"{slot}: missing or malformed graph_receipt_sha256"]
    try:
        with Path(path).open("rb") as handle:
            raw = handle.read(128 * 1024 * 1024 + 1)
        if len(raw) > 128 * 1024 * 1024:
            raise ValueError("graph receipt exceeds 128 MiB")
        if bytes_sha256hex(raw) != digest:
            return [f"{slot}: graph_receipt_sha256 differs from the current receipt bytes"]
        receipt = strict_json_loads(
            raw.decode("utf-8"),
            duplicate=lambda key: ValueError(f"graph receipt: duplicate JSON key {key!r}"),
            constant=lambda value: ValueError(f"graph receipt: nonfinite JSON constant {value!r}"),
        )
        if not isinstance(receipt, Mapping):
            raise ValueError("graph receipt must be an object")
    except (OSError, ValueError, TypeError) as exc:
        return [f"{slot}: malformed or unreadable graph receipt: {exc}"]
    scope = metrics.get("serve_scope")
    if not isinstance(scope, Mapping):
        return [f"{slot}: missing structured serve_scope"]
    missing = [field for field in GRAPH_SCOPE_FIELDS if field not in scope]
    if missing:
        return [f"{slot}: serve_scope does not name {missing}"]
    problems = []
    for name in ("model_config_sha256", "tessera_src_sha256"):
        if not isinstance(scope[name], str) or re.fullmatch(r"[0-9a-f]{64}", scope[name]) is None:
            problems.append(f"{slot}: malformed serve_scope.{name}")
    image = scope["image"]
    if not isinstance(image, str) or re.fullmatch(r".+@sha256:[0-9a-f]{64}", image) is None:
        problems.append(f"{slot}: serve_scope.image is not a content-addressed image")
    if not isinstance(scope["compilation_config"], Mapping):
        problems.append(f"{slot}: serve_scope.compilation_config is not an object")
    for name in ("speculative_tokens", "max_model_len", "max_num_seqs", "tensor_parallel_size"):
        if type(scope[name]) is not int or scope[name] < (0 if name == "speculative_tokens" else 1):
            problems.append(f"{slot}: malformed serve_scope.{name}")
    if problems:
        return problems
    if not isinstance(scope["fabric"], str) or scope["fabric"] not in ({"none"} if scope["tensor_parallel_size"] == 1 else {"socket", "roce"}):
        problems.append(f"{slot}: serve_scope.fabric disagrees with tensor_parallel_size")
    if type(record.get("spec_decode_detected")) is not bool or record["spec_decode_detected"] != (scope["speculative_tokens"] > 0):
        problems.append(f"{slot}: missing or inconsistent speculation observation")
    commit = record.get("git_commit")
    if not isinstance(commit, str) or re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", commit) is None:
        problems.append(f"{slot}: missing full producer git commit")
    if not isinstance(record.get("tool"), str) or not record["tool"]:
        problems.append(f"{slot}: missing producer tool identity")
    if checkpoint_snapshot is not None:
        cfg_bytes = checkpoint_snapshot.get("config_bytes")
        if not isinstance(cfg_bytes, (bytes, bytearray)):
            problems.append(f"{slot}: cannot read artifact config.json from checkpoint snapshot")
        elif bytes_sha256hex(bytes(cfg_bytes)) != scope["model_config_sha256"]:
            problems.append(
                f"{slot}: serve_scope.model_config_sha256 differs from the artifact config.json bytes"
            )
    elif model_dir is None:
        problems.append(f"{slot}: model_dir is required to verify the measured artifact config")
    else:
        try:
            config_sha256 = file_sha256hex(Path(model_dir) / "config.json")
            if config_sha256 != scope["model_config_sha256"]:
                problems.append(f"{slot}: serve_scope.model_config_sha256 differs from the artifact config.json bytes")
        except OSError as exc:
            problems.append(f"{slot}: cannot read artifact config.json: {exc}")
    observed = metrics.get("graph_observation")
    if not isinstance(observed, Mapping) or observed.get("schema") != GRAPH_OBSERVATION_SCHEMA:
        return problems + [f"{slot}: missing producer graph_observation linkage"]
    for name in ("model_sha_before", "model_sha_after"):
        if observed.get(name) != record.get("model_sha") or not record.get("model_sha"):
            problems.append(f"{slot}: producer {name} differs from the measured artifact model_sha")
    if observed.get("graph_receipt_sha256") != digest:
        problems.append(f"{slot}: producer linkage names another graph_receipt_sha256")
    resolved = observed.get("resolved")
    try:
        if canonical_json_bytes(observed.get("compilation_config"), where=slot) != canonical_json_bytes(scope["compilation_config"], where=slot):
            problems.append(f"{slot}: producer compilation_config differs from serve_scope")
        if not isinstance(resolved, Mapping) or set(resolved) != {"compilation_config", "ir_op_priority"}:
            problems.append(f"{slot}: missing observed resolved compilation/operator settings")
        elif not isinstance(resolved["compilation_config"], Mapping):
            problems.append(f"{slot}: observed resolved compilation_config is not an object")
        elif not isinstance(resolved["compilation_config"].get("custom_ops"), list) or not all(isinstance(name, str) for name in resolved["compilation_config"]["custom_ops"]) or not isinstance(resolved["ir_op_priority"], (Mapping, list, str)):
            problems.append(f"{slot}: malformed observed operator settings")
        else:
            canonical_json(resolved, where=slot)
            if any(name not in resolved["compilation_config"] or
                   canonical_json_bytes(resolved["compilation_config"][name], where=slot) !=
                   canonical_json_bytes(value, where=slot)
                   for name, value in scope["compilation_config"].items()):
                problems.append(f"{slot}: observed resolved compilation_config differs from supplied compilation_config")
    except ValueError as exc:
        problems.append(f"{slot}: invalid observed compilation/operator settings: {exc}")
    ranks = observed.get("ranks")
    if not isinstance(ranks, list) or len(ranks) != scope["tensor_parallel_size"]:
        problems.append(f"{slot}: missing every-rank image/transport observations")
    else:
        seen = set()
        for row in ranks:
            if not isinstance(row, Mapping) or type(row.get("rank")) is not int or row["rank"] in seen:
                problems.append(f"{slot}: malformed or duplicate rank observation")
                continue
            seen.add(row["rank"])
            for name in ("image", "fabric"):
                if row.get(name) != scope[name]:
                    problems.append(f"{slot}: rank {row['rank']} observed {name} disagrees with serve_scope")
        if len(seen) != scope["tensor_parallel_size"] or any(
            rank < 0 or rank >= scope["tensor_parallel_size"] for rank in seen
        ):
            problems.append(f"{slot}: rank observations do not cover the tensor-parallel population")
    generation = observed.get("generation")
    if not isinstance(generation, Mapping) or not isinstance(generation.get("prompt"), str) or not isinstance(generation.get("outputs"), list) or not generation["outputs"] or not all(isinstance(value, str) for value in generation["outputs"]):
        problems.append(f"{slot}: missing raw generation evidence from the producer")
    elif sum(map(len, generation["outputs"])) != metrics.get("generated_chars"):
        problems.append(f"{slot}: raw generation evidence differs from generated_chars")
    if problems:
        return problems
    arm_name, action = observed.get("equality_arm"), observed.get("equality_action")
    arms = receipt.get("arms")
    matched = [arm for arm in arms if isinstance(arm, Mapping) and arm.get("name") == arm_name] if isinstance(arms, list) else []
    # Native arms carry the saved job_id. Only recorded receipts use the legacy field.
    producer_id = None
    if len(matched) == 1:
        producer_id = matched[0].get("job_id")
        if "job_id" not in matched[0]:
            producer_id = matched[0].get("pb_action")
    if not isinstance(arm_name, str) or not arm_name or not isinstance(action, str) or not action or len(matched) != 1 or producer_id != action:
        problems.append(f"{slot}: missing or inconsistent producer equality arm/action linkage")
    elif isinstance(resolved, Mapping):
        recorded = matched[0].get("resolved")
        operators = {"custom_ops": resolved["compilation_config"]["custom_ops"],
                     "ir_op_priority": resolved["ir_op_priority"]}
        if not isinstance(recorded, Mapping) or any(
            canonical_json_bytes(recorded.get(name), where=slot) !=
            canonical_json_bytes(value, where=slot)
            for name, value in operators.items()
        ):
            problems.append(f"{slot}: observed operator settings differ from the equality arm")
    if problems:
        return problems
    from .dev_mode import seal_check
    from .lane_spec import single_lane_hook

    try:
        recorded_source = receipt["tessera"]["src_sha256"]
        if not isinstance(recorded_source, str) or re.fullmatch(r"[0-9a-f]{64}", recorded_source) is None:
            return [f"{slot}: malformed graph receipt source identity"]
        seal_check("tessera_src_sha256", recorded_source, scope["tessera_src_sha256"], where=slot)
        scope = {**scope, "tessera_src_sha256": recorded_source, "arm": arm_name}
        hook = single_lane_hook("graph_equality_verify")
        if hook is None:
            return [f"{slot}: no lane provides graph equality verification"]
        reason = hook(receipt, scope)
    except Exception as exc:
        return [f"{slot}: graph receipt refused: {type(exc).__name__}: {exc}"]
    return [] if reason is None else [f"{slot}: {reason}"]


def _verify_ship_gate_record(
    slot: str,
    record: Mapping[str, Any],
) -> list[str]:
    """Replay the fixed catastrophic-quality thresholds, the check ledger
    with its token evidence, and the endpoint binding.

    The binding half is presence-and-shape, stated honestly: an offline
    `verify` has no live session to compare against, so it refuses a record
    that names no server, no served model and no artifact path -- but a
    well-formed binding to the WRONG server still passes here. Catching that
    needs the nonce-bound live-session check (the retired CB eager driver
    did exactly that before teardown); see the `ship_gate` paragraph in
    §7.2 of docs/ARCHITECTURE.md.
    """
    problems: list[str] = []
    if record.get("tool") != "validate_quantized_model.py":
        problems.append(f"{slot}: not filled by validate_quantized_model.py")
    commit = record.get("git_commit")
    if not isinstance(commit, str) or re.fullmatch(
        r"(?:[0-9a-f]{40}|[0-9a-f]{64})", commit
    ) is None:
        problems.append(f"{slot}: missing full producer git commit")
    endpoint = record.get("base_url")
    if (
        not isinstance(endpoint, str)
        or not endpoint.startswith(("http://", "https://"))
    ):
        problems.append(f"{slot}: missing endpoint binding (base_url)")
    served = record.get("served_model_name")
    if not isinstance(served, str) or not served.strip():
        problems.append(
            f"{slot}: missing served-model binding (served_model_name)")
    source = record.get("model_sha_source")
    if not isinstance(source, str) or not source.strip():
        problems.append(
            f"{slot}: missing artifact-path binding (model_sha_source)")
    metrics = record.get("metrics")
    thresholds = record.get("thresholds")
    expected_checks = {
        "serve_ready", "generation_sanity", "perplexity", "mtp_acceptance",
        "boundary_behavior",
    }
    if not isinstance(metrics, Mapping) or set(metrics) != expected_checks:
        return problems + [f"{slot}: validation check ledger is incomplete"]
    for name, row in metrics.items():
        if not isinstance(row, Mapping) or row.get("passed") is not True:
            problems.append(f"{slot}: check {name} is not a structured pass")
    expected_thresholds = {
        "max_ppl": DEFAULT_MAX_PPL,
        "max_mean_nll": DEFAULT_MAX_MEAN_NLL,
        "max_p99_nll": DEFAULT_MAX_P99_NLL,
        "min_gen_len": DEFAULT_MIN_GEN_LEN,
        "min_mtp_accept_p0": DEFAULT_MIN_MTP_ACCEPT_P0,
        "max_boundary_defects": DEFAULT_MAX_BOUNDARY_DEFECTS,
        "boundary_temperature": DEFAULT_BOUNDARY_TEMPERATURE,
        "boundary_max_tokens": DEFAULT_BOUNDARY_MAX_TOKENS,
        "boundary_reps": DEFAULT_BOUNDARY_REPS,
    }
    if not isinstance(thresholds, Mapping):
        problems.append(f"{slot}: missing threshold contract")
    else:
        for key, expected in expected_thresholds.items():
            value = thresholds.get(key)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) != float(expected)
            ):
                problems.append(
                    f"{slot}: threshold {key}={value!r}, expected {expected!r}"
                )
    perplexity = metrics.get("perplexity")
    if isinstance(perplexity, Mapping):
        numeric = {
            "perplexity": ("max_ppl", DEFAULT_MAX_PPL),
            "mean_nll_per_tok": ("max_mean_nll", DEFAULT_MAX_MEAN_NLL),
            "max_nll_per_tok": ("max_p99_nll", DEFAULT_MAX_P99_NLL),
        }
        for key, (_threshold_key, limit) in numeric.items():
            value = perplexity.get(key)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) < 0
                or float(value) > limit
            ):
                problems.append(
                    f"{slot}: perplexity metric {key} does not clear {limit}"
                )
        tokens = perplexity.get("n_tokens")
        if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens <= 0:
            problems.append(f"{slot}: perplexity check scored no tokens")
        if perplexity.get("spec_decode_detected") is True:
            problems.append(f"{slot}: perplexity ran under speculative decode")
        elif perplexity.get("spec_decode_detected") is not False:
            problems.append(
                f"{slot}: perplexity speculative-decode state is unknown"
            )
    else:
        problems.append(f"{slot}: missing structured perplexity evidence")
    boundary = metrics.get("boundary_behavior")
    if isinstance(boundary, Mapping):
        # The behavioral replay: raw `/v1/completions` never applies the chat
        # template, so a clean-looking count from that endpoint is not
        # boundary evidence.  Pin the producer's request and extraction
        # schemas independently here, alongside the numerical replay below.
        endpoint = boundary.get("endpoint")
        if endpoint != BOUNDARY_ENDPOINT:
            problems.append(
                f"{slot}: boundary endpoint={endpoint!r}, expected "
                "'/v1/chat/completions'"
            )
        request_schema = boundary.get("request_schema")
        if request_schema != BOUNDARY_REQUEST_SCHEMA:
            problems.append(
                f"{slot}: boundary request schema={request_schema!r}, "
                "expected 'prismaquant.boundary_chat_request/1'"
            )
        response_schema = boundary.get("response_schema")
        if response_schema != BOUNDARY_RESPONSE_SCHEMA:
            problems.append(
                f"{slot}: boundary response schema={response_schema!r}, "
                "expected 'prismaquant.boundary_chat_response/1'"
            )

        # A sampled check with no generations, run at temp 0, or with defects
        # over the zero-tolerance bound is not evidence — it is the old
        # argmax-blind gate wearing the new name.  The zero/64 values remain
        # fail-closed historical defaults pending #87's paired-control policy;
        # replaying them here does not claim they are calibrated universally.
        generations = boundary.get("n_generations")
        if (
            isinstance(generations, bool)
            or not isinstance(generations, int)
            or generations <= 0
        ):
            problems.append(
                f"{slot}: boundary check sampled no generations")
        defects = boundary.get("n_defects")
        if (
            isinstance(defects, bool)
            or not isinstance(defects, int)
            or defects < 0
            or defects > 0
        ):
            problems.append(
                f"{slot}: boundary check reports {defects!r} defective "
                "generations — the historical bound is zero; "
                "its control-relative replacement remains pending #87"
            )
        temperature = boundary.get("temperature")
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(float(temperature))
            or float(temperature) <= 0
        ):
            problems.append(
                f"{slot}: boundary check temperature={temperature!r} is not "
                "sampling — the defect is invisible at temp 0"
            )
    else:
        problems.append(f"{slot}: missing structured boundary evidence")
    return problems


# ---------------------------------------------------------------------------
# The byte-matched uniform control (#121, closing prismaquant#117 / tessera#1)
# ---------------------------------------------------------------------------
# An allocation over a rate *axis* is a claim: that choosing a rung per Linear
# beats spending the same bytes everywhere.  On 2026-09-02 that claim was
# measured and it was false -- a PrismaQuant-allocated Tessera checkpoint
# served 2.00x worse KL than a byte-matched uniform arm at 4.0 bpp (0.3485 vs
# 0.1746; 2.33x at 3.0, 2.88x at 5.0) while every other check the pipeline
# owns passed: 196/196 units matched the plan's bytes, a layer-0 re-encode was
# byte-identical, census read 112/112.  The pipeline computed one artifact
# correctly.  It was the wrong artifact.
#
# On 2026-09-03 an ORACLE handed the measured per-unit KL table reached only
# 0.941x the uniform control at 4.0 bpp, P(worse) = 0.075 -- not significant.
# So the closure is a REFUSAL, not a better cost model: there is no prize at
# that rung to fund one with.  Below the knee the axis is real (3.0 bpp:
# oracle 0.748x, AURA 0.780x, both P = 0.000), which is why this is a gate on
# the claim and not a verdict on allocation.
#
# Principle 3 applied to allocation itself: an allocation that cannot beat its
# byte-matched uniform control has not earned its allocation, and does not
# ship.  The lesson this is written against is that provenance nothing
# consumes is a confession log -- 73.7% of a 92 GB body once rode an
# `arch::Sm80` fallback on Blackwell, recorded in its own selection.json,
# refused by nothing.  So this REFUSES, in `verify`, at publication.
#
# How the record gets here:
#   1. Tessera builds and prices the control:
#        python -m tessera.uniform_control plan <candidate plan> --model <source>
#      then serves it, and `verify` re-asserts the byte match on the two
#      exported manifests.
#   2. The SAME KL tool that filled `gold.kl` is run on the control checkpoint
#      -- the control arm's record is gold-record shaped and is replayed
#      through `verify_gold_record` above, so a last-token or weight-space
#      number cannot close this slot.
#   3. `python -m prismaquant.shipcard_cli fill-control` writes both, plus the
def uniform_control_schemas() -> tuple[str, ...]:
    """The uniform-control block schemas a ship record accepts.

    A rate-axis format family names the block its producer emits
    (``uniform_control_schema`` in its lane spec; the Tessera lane's is
    ``tessera.control.control_block()``'s).  The block is carried verbatim.
    The shipcard never imports the producer, so the schema string is the whole
    of what is taken on trust: every number in the block is replayed here from
    integers.
    """
    from prismaquant.lane_declarations import rate_axis_lanes

    return tuple(dict.fromkeys(
        family.uniform_control_schema
        for spec in rate_axis_lanes()
        for family in spec.format_families
        if family.rate_axis and family.uniform_control_schema))


def _schema_names(schemas: Sequence[str]) -> str:
    return " or ".join(repr(schema) for schema in schemas) or "(no rate-axis lane)"


#: The override that lets a measured loss ship anyway.
UNIFORM_CONTROL_OVERRIDE_SCHEMA = "prismaquant.uniform_control_override/1"
#: Manifest binding carried alongside ``tessera.uniform_control verify --report``
#: blocks so ``fill-control`` and ``verify`` authenticate exact checkpoint wire
#: bits, single-rung uniformity, and non-dominance across directory renames.
UNIFORM_CONTROL_MANIFEST_BINDING_SCHEMA = "prismaquant.uniform_control_manifest_binding/1"
TESSERA_SERVING_MANIFEST_FILENAME = "tessera_serving_manifest.json"
UNIFORM_CONTROL_MANIFEST_SIDECAR = "uniform_control_manifest.json.gz"
INLINE_CONTROL_MANIFEST_B64_MAX_BYTES = 32 * 1024
_MANIFEST_MAX_BYTES = 128 * 1024 * 1024
_SERVE_MANIFEST_SCHEMA = "prismaquant.serve_manifest/1"
_SERVE_MANIFEST_FINGERPRINT_EXCLUDED = frozenset({
    "created", "launch_argv", "processes", "model", "container", "hostname",
    "serve_fingerprint", "schema", "served_model_name", "written_by",
    "attestation_phase", "measurement_parent_pid", "engine_descendant_pids",
    "native_extension_status", "models_endpoint_session", "checkpoint_identity",
})
_TEACHER_EVIDENCE_PRIMARY_DIGEST_KEYS = ("dump_sha256", "teacher_sha256", "payload_sha256")
_TEACHER_EVIDENCE_ALL_DIGEST_KEYS = _TEACHER_EVIDENCE_PRIMARY_DIGEST_KEYS + (
    "payload_semantic_sha256",
    "source_model_identity_sha256",
    "calibration_contract_sha256",
    "serve_fingerprint",
)
#: The widest a control's bytes may miss the candidate's and still be a
#: control, as a :class:`~fractions.Fraction` of the candidate's own bits.
#: This is ``tessera.control.DEFAULT_MAX_RELATIVE_SLACK``, restated here
#: because a block that widened its own tolerance would otherwise certify
#: itself: the carried ``max_relative_slack`` is checked against this ceiling
#: before it is used.  Zero slack is unreachable -- the rate axis is discrete,
#: one rung quantum is ~0.0039 bpp (~0.1% at 4 bpp) -- so "exact" here means
#: exact integer arithmetic against an explicit ceiling, not zero slack.
MAX_CONTROL_RELATIVE_SLACK = Fraction(1, 1000)
#: Measurement-contract keys the two arms must agree on when the candidate's
#: own ``gold.kl`` record carries them.  Driven by the candidate rather than
#: by a fixed list so the control cannot dodge a key by omitting it: the
#: candidate side is the card's published gold number and is gated separately.
UNIFORM_CONTROL_EXACT_CONTRACT_KEYS = (
    "measurement_fidelity",
    "calibration_contract_sha256",
    "teacher_evidence",
    "teacher_payload_sha256",
)
UNIFORM_CONTROL_SYMMETRIC_CONTRACT_KEYS = (
    "measurement_fidelity",
    "calibration_contract_sha256",
    "teacher_evidence",
    "teacher_payload_sha256",
    "corpus_sha256",
    "teacher_model",
)
UNIFORM_CONTROL_SHA256_CONTRACT_KEYS = (
    "calibration_contract_sha256",
    "teacher_payload_sha256",
    "corpus_sha256",
)
UNIFORM_CONTROL_CONTRACT_KEYS = (
    "n_samples",
    "seqlen",
    "n_positions",
    "score_positions",
    "corpus_sha256",
    "teacher_model",
) + UNIFORM_CONTROL_EXACT_CONTRACT_KEYS
#: Which gold metric the two arms are compared on.  Both must quote the same
#: one, and it must be a KL: the gate's whole point is the serving metric.
UNIFORM_CONTROL_METRIC_KEYS = ("kl_mean", "kl_confident_mean")


def compute_kl_ratio(
    candidate: float,
    control: float,
) -> tuple[float | None, str, bool]:
    """Mirror ``tessera.control.kl_verdict`` for finite non-negative KLs."""
    beat = candidate < control
    if control == 0:
        if candidate == 0:
            return None, "undefined", beat
        return None, "unbounded", beat
    try:
        ratio = candidate / control
    except OverflowError:
        return None, "overflow", beat
    if math.isfinite(ratio):
        return ratio, "finite", beat
    return None, "overflow", beat


def _is_sha256_hex(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _nonempty_contract_value(value: Any) -> bool:
    if value is None or isinstance(value, bool):
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (Mapping, list, tuple)):
        return bool(value)
    return False


def _valid_teacher_evidence(value: Any) -> bool:
    """Require a structured teacher_evidence mapping with a valid 64-hex identifying digest."""
    if not isinstance(value, Mapping) or not value:
        return False
    if "schema" in value:
        schema = value.get("schema")
        if not isinstance(schema, str) or not schema.strip():
            return False
    for key in _TEACHER_EVIDENCE_ALL_DIGEST_KEYS:
        if key in value and not _is_sha256_hex(value.get(key)):
            return False
    return any(
        _is_sha256_hex(value.get(key))
        for key in _TEACHER_EVIDENCE_PRIMARY_DIGEST_KEYS
    )


_CACHED_TESSERA_NATIVE_EXTENSIONS: tuple[dict[str, Any], ...] | None = None


def _tessera_native_extension_rows() -> tuple[dict[str, Any], ...]:
    """Load pinned native-extension rows from the tracked pin JSON without importing tools/."""
    global _CACHED_TESSERA_NATIVE_EXTENSIONS
    if _CACHED_TESSERA_NATIVE_EXTENSIONS is not None:
        return _CACHED_TESSERA_NATIVE_EXTENSIONS
    from .schemas import strict_json_loads

    pin_path = (
        Path(__file__).resolve().parent
        / "tessera_runtime"
        / "tessera_serving_runtime_pin.json"
    )
    payload = strict_json_loads(
        pin_path.read_text(encoding="utf-8"),
        duplicate=lambda key: ValueError(f"serving pin repeats JSON key {key!r}"),
        constant=lambda val: ValueError(f"serving pin has nonfinite constant {val!r}"),
    )
    rows = payload.get("serving_native_extensions") if isinstance(payload, Mapping) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError("serving pin carries no serving_native_extensions rows")
    _CACHED_TESSERA_NATIVE_EXTENSIONS = tuple(dict(row) for row in rows)
    return _CACHED_TESSERA_NATIVE_EXTENSIONS


def _serve_manifest_fingerprint(manifest: Mapping[str, Any]) -> str:
    """Canonical serve_fingerprint matching ``tools.serve_fingerprint.fingerprint``."""
    from .digests import DIRECT_ASCII_LAX_DEFAULT_STR

    payload = {
        key: value
        for key, value in manifest.items()
        if key not in _SERVE_MANIFEST_FINGERPRINT_EXCLUDED
    }
    return DIRECT_ASCII_LAX_DEFAULT_STR.sha256(payload)


_PERFORMANCE_STACK_DIRECT_KEYS = (
    ("image", "image"),
    ("gpu_name", "gpu_name"),
    ("gpu_uuid", "gpu_uuid"),
    ("gpu_count", "gpu_count"),
    ("driver_version", "driver_version"),
    ("compute_capability", "compute_capability"),
    ("gpu_compute_capabilities", "gpu_compute_capabilities"),
    ("package_versions", "package_versions"),
    ("vllm_compilation_provenance", "vllm_compilation_provenance"),
    ("resident_extensions", "resident_extensions"),
    ("residency_readable", "residency_readable"),
    ("normalized_serve_argv", "normalized_performance_argv"),
)
_PERFORMANCE_STACK_LISTENER_KEYS = ("base_url", "launch_host", "launch_port")


def _performance_stack_fingerprint(manifest: Mapping[str, Any]) -> str:
    """Canonical performance_stack_fingerprint matching ``tools.serve_fingerprint``."""
    from .digests import DIRECT_ASCII_STRICT

    listener = manifest.get("listener_binding")
    env = manifest.get("server_process_environment")
    payload = {dst: manifest.get(src) for dst, src in _PERFORMANCE_STACK_DIRECT_KEYS}
    payload["server_environment"] = env.get("values") if isinstance(env, Mapping) else None
    payload["listener"] = (
        {k: listener.get(k) for k in _PERFORMANCE_STACK_LISTENER_KEYS}
        if isinstance(listener, Mapping)
        else None
    )
    return DIRECT_ASCII_STRICT.sha256(payload)


def _replay_native_extension_status(manifest: Mapping[str, Any]) -> str | None:
    """Replay ``native_extension_status`` against ``resident_extensions`` and the runtime pin."""
    carried = manifest.get("native_extension_status")
    if carried is None:
        return None
    if not isinstance(carried, list):
        return "native_extension_status is not a list"
    raw_exts = manifest.get("resident_extensions")
    if raw_exts is not None and not isinstance(raw_exts, list):
        return "resident_extensions is not a list"
    found = [str(name) for name in (raw_exts or ())]
    try:
        rows = _tessera_native_extension_rows()
    except Exception as exc:
        return f"native_extension_status cannot be replayed: {exc}"
    expected: dict[str, dict[str, Any]] = {}
    for entry in rows:
        match_mode = entry.get("match")
        glob_pattern = str(entry.get("filename_glob") or "")
        if match_mode == "basename_fnmatch":
            resident = any(fnmatch.fnmatch(Path(name).name, glob_pattern) for name in found)
        else:
            resident = any(fnmatch.fnmatch(name, glob_pattern) for name in found)
        expected[str(entry["module_name_prefix"])] = {
            "module_name_prefix": entry["module_name_prefix"],
            "filename_glob": entry["filename_glob"],
            "match": entry["match"],
            "resident": bool(resident),
            "when_unavailable": {
                mode: {
                    "status": behaviour["status"],
                    "decoder": behaviour["decoder"],
                }
                for mode, behaviour in sorted(entry["when_unavailable"].items())
            },
        }
    for row in carried:
        if not isinstance(row, Mapping):
            return "native_extension_status carries a non-object row"
        prefix = row.get("module_name_prefix")
        if prefix not in expected:
            return (
                f"native_extension_status carries {prefix!r}, which the "
                "pinned runtime rows do not publish"
            )
        if dict(row) != expected[prefix]:
            return (
                f"native_extension_status for {prefix!r} disagrees with "
                "resident_extensions"
            )
    return None


def _validate_arm_serve_manifest(
    label: str,
    record: Mapping[str, Any],
) -> tuple[str | None, str | None, list[str]]:
    """Validate an arm's embedded ``serve_manifest`` and return ``(perf_fp, image, problems)``."""
    from .digests import DIRECT_ASCII_STRICT

    metrics = record.get("metrics") if isinstance(record.get("metrics"), Mapping) else {}
    top_manifest = record.get("serve_manifest")
    metric_manifest = metrics.get("serve_manifest")
    manifest: Mapping[str, Any] | None = None
    if top_manifest is not None and metric_manifest is not None:
        try:
            same = DIRECT_ASCII_STRICT.text(top_manifest) == DIRECT_ASCII_STRICT.text(metric_manifest)
        except (TypeError, ValueError):
            same = False
        if not same:
            return None, None, [f"{label}: top-level and metrics serve_manifest conflict"]
        manifest = top_manifest if isinstance(top_manifest, Mapping) else None
    elif top_manifest is not None:
        manifest = top_manifest if isinstance(top_manifest, Mapping) else None
    elif metric_manifest is not None:
        manifest = metric_manifest if isinstance(metric_manifest, Mapping) else None
    if not isinstance(manifest, Mapping):
        return None, None, [
            f"{label}: missing embedded serve_manifest required for serving-stack parity"
        ]

    problems: list[str] = []
    if manifest.get("schema") != _SERVE_MANIFEST_SCHEMA:
        problems.append(
            f"{label}: serve_manifest schema {manifest.get('schema')!r} != {_SERVE_MANIFEST_SCHEMA!r}"
        )
    recorded_serve = manifest.get("serve_fingerprint")
    if not _is_sha256_hex(recorded_serve):
        problems.append(f"{label}: serve_manifest has no valid serve_fingerprint")
    else:
        try:
            expected_serve = _serve_manifest_fingerprint(manifest)
        except (TypeError, ValueError) as exc:
            problems.append(f"{label}: serve_manifest cannot be canonicalized: {exc}")
        else:
            if recorded_serve != expected_serve:
                problems.append(f"{label}: serve_manifest serve_fingerprint is stale or tampered")
        if record.get("serve_fingerprint") != recorded_serve:
            problems.append(
                f"{label}: record serve_fingerprint differs from its embedded serve_manifest"
            )

    recorded_perf = manifest.get("performance_stack_fingerprint")
    valid_perf: str | None = None
    if not _is_sha256_hex(recorded_perf):
        problems.append(f"{label}: serve_manifest has no valid performance_stack_fingerprint")
    else:
        try:
            expected_perf = _performance_stack_fingerprint(manifest)
        except (TypeError, ValueError) as exc:
            problems.append(
                f"{label}: serve_manifest performance_stack_payload cannot be canonicalized: {exc}"
            )
        else:
            if recorded_perf != expected_perf:
                problems.append(
                    f"{label}: serve_manifest performance_stack_fingerprint is stale or tampered"
                )
            else:
                valid_perf = str(recorded_perf)
        for src_name, src_val in (
            ("performance_stack_fingerprint", record.get("performance_stack_fingerprint")),
            ("metrics.performance_stack_fingerprint", metrics.get("performance_stack_fingerprint")),
        ):
            if src_val is not None and src_val != recorded_perf:
                problems.append(
                    f"{label}: {src_name} differs from embedded serve_manifest"
                )

    ext_problem = _replay_native_extension_status(manifest)
    if ext_problem is not None:
        problems.append(f"{label}: {ext_problem}")

    raw_image = manifest.get("image")
    image: str | None = None
    if not isinstance(raw_image, str) or not raw_image.strip():
        problems.append(f"{label}: serve_manifest carries no serving container image")
    else:
        image = raw_image.strip()
    return valid_perf, image, problems


def _replay_candidate_gold_kl(
    slot: str,
    card: Mapping[str, Any],
    *,
    model_dir: str | os.PathLike | None = None,
    checkpoint_snapshot: Mapping[str, Any] | None = None,
) -> list[str]:
    """Replay the card's candidate ``gold.kl`` slot in full before trusting it as arm A."""
    gold = (card.get("slots") or {}).get("gold.kl")
    if not isinstance(gold, Mapping):
        return [
            f"{slot}: the card carries no gold.kl record, so the candidate "
            "arm has nothing to be. The candidate leg of this comparison is "
            "the artifact's own gold KL, not a number handed to the card."
        ]
    problems: list[str] = []
    if gold.get("slot") not in (None, "gold.kl"):
        problems.append(
            f"{slot}: candidate gold.kl declares slot {gold.get('slot')!r}"
        )
    if gold.get("passed") is not True:
        problems.append(
            f"{slot}: candidate gold.kl did not pass (passed={gold.get('passed')!r}); "
            "a failed gold.kl record cannot serve as the candidate arm"
        )
    expected_sha = (
        checkpoint_snapshot.get("model_sha")
        if isinstance(checkpoint_snapshot, Mapping) and checkpoint_snapshot.get("model_sha")
        else card.get("model_sha")
    )
    gold_sha = gold.get("model_sha")
    if not _is_sha256_hex(gold_sha):
        problems.append(f"{slot}: candidate gold.kl carries no valid model_sha")
    elif _is_sha256_hex(expected_sha) and gold_sha != expected_sha:
        problems.append(
            f"{slot}: candidate gold.kl model_sha {str(gold_sha)[:12]} != "
            f"artifact {str(expected_sha)[:12]}"
        )
    for item in _gold_replay(
        "gold.kl",
        gold,
        card=card,
        model_dir=model_dir,
        checkpoint_snapshot=checkpoint_snapshot,
    ):
        problems.append(f"{slot}: candidate gold.kl: {item.split(': ', 1)[-1]}")
    return problems


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def _whole_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        out = float(value)
    except OverflowError:
        return None
    return out if math.isfinite(out) else None


def _format_fraction_fixed(value: Fraction, decimals: int) -> str:
    """Format a non-negative Fraction to fixed decimal places without float overflow."""
    scale = 10 ** decimals
    scaled = abs(value) * scale
    num, den = scaled.numerator, scaled.denominator
    whole, rem = divmod(num, den)
    twice = rem * 2
    if twice > den or (twice == den and whole % 2 == 1):
        whole += 1
    if decimals == 0:
        return str(whole)
    integer_part, frac_part = divmod(whole, scale)
    return f"{integer_part}.{frac_part:0{decimals}d}"


def _fraction_to_finite_float(value: Fraction) -> float | None:
    try:
        out = float(value)
    except OverflowError:
        return None
    return out if math.isfinite(out) else None


def _close(a: float, b: float, *, rel: float = 1e-9) -> bool:
    return math.isclose(a, b, rel_tol=rel, abs_tol=0.0)


def _byte_match_integers(match: Any) -> tuple[int, int, int, Fraction, str] | None:
    if not isinstance(match, Mapping):
        return None
    candidate = _positive_int(match.get("candidate_bits"))
    control = _positive_int(match.get("control_bits"))
    if candidate is None or control is None:
        return None
    slack_bits = control - candidate
    relative = Fraction(abs(slack_bits), candidate)
    if slack_bits > 0:
        fatter = "control"
    elif slack_bits < 0:
        fatter = "candidate"
    else:
        fatter = "neither"
    return candidate, control, slack_bits, relative, fatter


def _replay_byte_match(
    slot: str,
    match: Any,
) -> tuple[list[str], bool]:
    """Recompute the byte match from the integers the block carries.

    "Byte-matched" is checked here, never read: a boolean the producer wrote
    is exactly the kind of claim principle 14 refuses to consume.  Everything
    below is exact :class:`~fractions.Fraction` arithmetic on integer bit
    totals, and the carried ``byte_matched`` flag has to agree with it.
    """
    problems: list[str] = []
    if not isinstance(match, Mapping):
        return [f"{slot}: the control block carries no byte match"], False
    candidate = _positive_int(match.get("candidate_bits"))
    control = _positive_int(match.get("control_bits"))
    params = _positive_int(match.get("varying_params"))
    if candidate is None or control is None or params is None:
        return [
            f"{slot}: byte match needs positive integer candidate_bits, "
            f"control_bits and varying_params; got "
            f"{match.get('candidate_bits')!r}, {match.get('control_bits')!r}, "
            f"{match.get('varying_params')!r}"
        ], False

    tolerance = match.get("max_relative_slack")
    if (
        not isinstance(tolerance, (list, tuple))
        or len(tolerance) != 2
        or _whole_int(tolerance[0]) is None
        or _positive_int(tolerance[1]) is None
    ):
        return [
            f"{slot}: byte match declares no [numerator, denominator] "
            f"max_relative_slack; got {tolerance!r}"
        ], False
    tolerance = Fraction(int(tolerance[0]), int(tolerance[1]))
    if tolerance > MAX_CONTROL_RELATIVE_SLACK:
        problems.append(
            f"{slot}: the control widened its own tolerance to "
            f"{_format_fraction_fixed(tolerance * 100, 4)}%, over the "
            f"{_format_fraction_fixed(MAX_CONTROL_RELATIVE_SLACK * 100, 4)}% a control may be. "
            "Two arms that differ by more than that are two products, not an "
            "arm and its control."
        )
        tolerance = MAX_CONTROL_RELATIVE_SLACK

    slack_bits = control - candidate
    relative = Fraction(abs(slack_bits), candidate)
    matched = relative <= tolerance
    expected_fatter = (
        "control" if slack_bits > 0 else ("candidate" if slack_bits < 0 else "neither")
    )
    carried = match.get("byte_matched")
    if carried is not None and (type(carried) is not bool or carried is not matched):
        problems.append(
            f"{slot}: the block claims byte_matched={carried!r} but its own "
            f"integers replay to {matched} "
            f"({int(slack_bits)} bits apart, {_format_fraction_fixed(relative * 1_000_000, 1)} ppm)"
        )
    carried_slack = match.get("slack_bits")
    if carried_slack is not None and (
        isinstance(carried_slack, bool)
        or not isinstance(carried_slack, int)
        or carried_slack != slack_bits
    ):
        problems.append(
            f"{slot}: slack_bits={carried_slack!r} but control_bits - "
            f"candidate_bits = {int(slack_bits)}"
        )
    carried_fatter = match.get("fatter_arm")
    if carried_fatter is not None and carried_fatter != expected_fatter:
        problems.append(
            f"{slot}: fatter_arm={carried_fatter!r} but integer bit counts "
            f"say {expected_fatter!r}"
        )
    carried_ppm = match.get("relative_slack_ppm")
    if carried_ppm is not None:
        reported_ppm = _finite_float(carried_ppm)
        expected_ppm = _fraction_to_finite_float(relative * 1_000_000)
        if reported_ppm is None or expected_ppm is None or not _close(reported_ppm, expected_ppm):
            expected_text = (
                repr(expected_ppm)
                if expected_ppm is not None
                else repr(_format_fraction_fixed(relative * 1_000_000, 1))
            )
            problems.append(
                f"{slot}: relative_slack_ppm={carried_ppm!r} but "
                f"{abs(int(slack_bits))} / {candidate} * 1e6 = {expected_text}"
            )
    for key, bits in (("candidate_bpp", candidate), ("control_bpp", control)):
        raw_bpp = match.get(key)
        if raw_bpp is not None:
            reported = _finite_float(raw_bpp)
            expected_bpp = _fraction_to_finite_float(Fraction(bits, params))
            if reported is None or expected_bpp is None or not _close(reported, expected_bpp):
                problems.append(
                    f"{slot}: {key}={raw_bpp!r} but {bits} bits over {params} "
                    f"parameters is {expected_bpp!r}"
                )
    if not matched:
        problems.append(
            f"{slot}: the arms are NOT byte-matched — the control weighs "
            f"{control} bits against the candidate's {candidate}, "
            f"{_format_fraction_fixed(relative * 100, 4)}% apart, over the "
            f"{_format_fraction_fixed(tolerance * 100, 4)}% a control may be. The "
            f"{'control' if slack_bits > 0 else 'candidate'} arm is the fatter "
            "one, so the comparison would price those bytes as quality."
        )
    return problems, matched


def _replay_control_arms(
    slot: str,
    record: Mapping[str, Any],
    verdict: Mapping[str, Any],
    *,
    card: Mapping[str, Any],
) -> list[str]:
    """Bind both arms to the serving metric, structurally.

    The candidate arm is not accepted as a number at all: it must BE the
    card's own ``gold.kl``, which is already gated to served KL
    with ``score_positions=all`` on a no-spec-decode serve. So a
    last-token hook screen or a weight-space error cannot reach this slot
    through the candidate leg, and a block measured on some other allocation
    cannot be pasted onto this artifact -- its candidate KL would not be this
    card's gold number.

    The control arm carries its own gold-shaped record and is replayed through
    the same :func:`verify_gold_record`, then held to the candidate's
    measurement contract key by key.
    """
    problems: list[str] = []
    metrics = record.get("metrics")
    key = (metrics or {}).get("gold_metric_key") if isinstance(
        metrics, Mapping) else None
    if key not in UNIFORM_CONTROL_METRIC_KEYS:
        return [
            f"{slot}: metrics.gold_metric_key={key!r} — the record must name "
            f"which of {list(UNIFORM_CONTROL_METRIC_KEYS)} both arms are "
            "compared on, so the comparison is not a choice made after the "
            "fact"
        ]

    gold = ((card.get("slots") or {}).get("gold.kl"))
    if not isinstance(gold, Mapping):
        return [
            f"{slot}: the card carries no gold.kl record, so the candidate "
            "arm has nothing to be. The candidate leg of this comparison is "
            "the artifact's own gold KL, not a number handed to the card."
        ]
    gold_metrics = gold.get("metrics")
    if not isinstance(gold_metrics, Mapping):
        return [f"{slot}: the card's gold.kl record carries no metrics"]
    gold_value = _finite_float(gold_metrics.get(key))
    candidate = _finite_float(verdict.get("candidate"))
    if gold_value is None:
        problems.append(
            f"{slot}: the card's gold.kl carries no finite {key}, so the "
            "candidate arm cannot be bound to it"
        )
    elif candidate is None or not _close(candidate, gold_value):
        problems.append(
            f"{slot}: the verdict's candidate {verdict.get('candidate')!r} is "
            f"not the card's own gold.kl {key}={gold_value!r}. The candidate "
            "arm must be the artifact's served gold KL — a comparison against "
            "some other measurement of some other artifact is not this "
            "artifact's control."
        )

    arm = record.get("control_arm")
    if not isinstance(arm, Mapping):
        return problems + [
            f"{slot}: carries no control_arm record. The control's KL needs "
            "the same evidence the candidate's does: it is a second served "
            "checkpoint, not a number."
        ]
    problems.extend(
        f"{slot}: control arm: {item.split(': ', 1)[-1]}"
        for item in verify_gold_record("gold.kl", arm)
    )
    problems.extend(_no_spec_decode_problems(f"{slot}: control arm", arm))

    arm_metrics = arm.get("metrics")
    arm_metrics = arm_metrics if isinstance(arm_metrics, Mapping) else {}
    arm_value = _finite_float(arm_metrics.get(key))
    control_kl = _finite_float(verdict.get("control"))
    if arm_value is None:
        problems.append(
            f"{slot}: control arm: carries no finite {key}, the metric this "
            "verdict is stated on"
        )
    elif control_kl is None or not _close(arm_value, control_kl):
        problems.append(
            f"{slot}: the verdict's control {verdict.get('control')!r} is not "
            f"the control arm's own {key}={arm_value!r}"
        )

    arm_sha = arm.get("model_sha")
    if not isinstance(arm_sha, str) or re.fullmatch(
        r"[0-9a-f]{64}", arm_sha
    ) is None:
        problems.append(
            f"{slot}: control arm: model_sha is not one lowercase SHA-256 — "
            "the control is a checkpoint that was built and served, and it is "
            "identified like one"
        )
    elif arm_sha == card.get("model_sha"):
        problems.append(
            f"{slot}: control arm: model_sha equals the candidate's — an arm "
            "compared against itself is not a control"
        )

    gold_tool = gold.get("tool")
    if arm.get("tool") != gold_tool:
        problems.append(
            f"{slot}: control arm: measured by {arm.get('tool')!r} but the "
            f"candidate by {gold_tool!r} — two evaluators are two metrics"
        )
    from .digests import DIRECT_ASCII_STRICT

    gold_perf_fp, gold_image, gold_sm_problems = _validate_arm_serve_manifest(
        f"{slot}: candidate gold.kl", gold
    )
    arm_perf_fp, arm_image, arm_sm_problems = _validate_arm_serve_manifest(
        f"{slot}: control arm", arm
    )
    problems.extend(gold_sm_problems)
    problems.extend(arm_sm_problems)
    if (
        gold_perf_fp is not None
        and arm_perf_fp is not None
        and gold_perf_fp != arm_perf_fp
    ):
        problems.append(
            f"{slot}: serving stack mismatch: candidate performance_stack_fingerprint "
            f"{gold_perf_fp[:12]} != control {arm_perf_fp[:12]} — both arms must "
            "run on the same numeric serving stack"
        )
    if gold_image is not None and arm_image is not None and gold_image != arm_image:
        problems.append(
            f"{slot}: serving image mismatch: candidate image {gold_image!r} != "
            f"control image {arm_image!r}"
        )

    for contract_key in UNIFORM_CONTROL_CONTRACT_KEYS:
        symmetric = contract_key in UNIFORM_CONTROL_SYMMETRIC_CONTRACT_KEYS
        in_gold = contract_key in gold_metrics
        in_arm = contract_key in arm_metrics
        if symmetric:
            if not in_gold and not in_arm:
                continue
        elif not in_gold:
            continue
        want = gold_metrics.get(contract_key)
        got = arm_metrics.get(contract_key)
        if contract_key in UNIFORM_CONTROL_SHA256_CONTRACT_KEYS:
            if not (in_gold and in_arm and _is_sha256_hex(want) and _is_sha256_hex(got) and got == want):
                problems.append(
                    f"{slot}: control arm: missing, malformed, or different {contract_key}; "
                    "the arms did not run the same measurement contract"
                )
            continue
        if contract_key == "teacher_evidence":
            try:
                same = (
                    in_gold
                    and in_arm
                    and _valid_teacher_evidence(want)
                    and _valid_teacher_evidence(got)
                    and DIRECT_ASCII_STRICT.text(got) == DIRECT_ASCII_STRICT.text(want)
                )
            except (TypeError, ValueError):
                same = False
            if not same:
                problems.append(
                    f"{slot}: control arm: missing, malformed, digestless, or different {contract_key}; "
                    "the arms did not run the same measurement contract"
                )
            continue
        if contract_key == "teacher_model":
            if not (
                in_gold
                and in_arm
                and isinstance(want, str)
                and bool(want.strip())
                and isinstance(got, str)
                and got == want
            ):
                problems.append(
                    f"{slot}: control arm: missing or different {contract_key}; "
                    "the arms did not run the same measurement contract"
                )
            continue
        same = in_gold and in_arm and got == want
        if contract_key in UNIFORM_CONTROL_EXACT_CONTRACT_KEYS:
            try:
                same = (
                    in_gold
                    and in_arm
                    and DIRECT_ASCII_STRICT.text(got) == DIRECT_ASCII_STRICT.text(want)
                )
            except (TypeError, ValueError):
                same = False
        if not same:
            if contract_key in UNIFORM_CONTROL_EXACT_CONTRACT_KEYS:
                problems.append(
                    f"{slot}: control arm: missing or different {contract_key}; "
                    "the arms did not run the same measurement contract")
                continue
            problems.append(
                f"{slot}: control arm: {contract_key}={got!r} but the "
                f"candidate's gold.kl says {want!r} — the arms did not run "
                "the same measurement contract"
            )

    has_teacher = (
        (
            "teacher_evidence" in gold_metrics
            and "teacher_evidence" in arm_metrics
            and _valid_teacher_evidence(gold_metrics.get("teacher_evidence"))
            and _valid_teacher_evidence(arm_metrics.get("teacher_evidence"))
        )
        or (
            _is_sha256_hex(gold_metrics.get("teacher_payload_sha256"))
            and _is_sha256_hex(arm_metrics.get("teacher_payload_sha256"))
            and gold_metrics.get("teacher_payload_sha256") == arm_metrics.get("teacher_payload_sha256")
        )
    )
    if not has_teacher:
        problems.append(
            f"{slot}: both arms must carry matching digest-bearing teacher identity "
            "(teacher_evidence with valid 64-hex digest or teacher_payload_sha256)"
        )
    has_calibration = (
        (
            _is_sha256_hex(gold_metrics.get("calibration_contract_sha256"))
            and _is_sha256_hex(arm_metrics.get("calibration_contract_sha256"))
            and gold_metrics.get("calibration_contract_sha256") == arm_metrics.get("calibration_contract_sha256")
        )
        or (
            _is_sha256_hex(gold_metrics.get("corpus_sha256"))
            and _is_sha256_hex(arm_metrics.get("corpus_sha256"))
            and gold_metrics.get("corpus_sha256") == arm_metrics.get("corpus_sha256")
        )
    )
    if not has_calibration:
        problems.append(
            f"{slot}: both arms must carry matching non-null calibration identity "
            "(calibration_contract_sha256 or corpus_sha256)"
        )
    return problems


def _verify_uniform_control_override(
    slot: str,
    override: Any,
    *,
    card: Mapping[str, Any],
    model_dir: str | os.PathLike | None,
    ratio: float | None,
    ratio_status: str = "finite",
) -> tuple[bool, list[str]]:
    """Is this override a deliberate act, bound to this artifact and verdict?

    Same bar as ``publish_artifact.py --force-unverified``: the artifact
    directory's basename has to have been re-typed, and the act is stamped
    into the bytes that get uploaded.  Two bindings on top of it, because this
    override outlives the command that made it: it names the artifact's
    ``model_sha`` and the exact ratio it forgives, so a re-export or a
    re-measurement voids it rather than inheriting it.
    """
    if not isinstance(override, Mapping):
        return False, [
            f"{slot}: override is not an object ({type(override).__name__})"
        ]
    problems: list[str] = []
    if override.get("schema") != UNIFORM_CONTROL_OVERRIDE_SCHEMA:
        return False, [
            f"{slot}: override schema {override.get('schema')!r} != "
            f"{UNIFORM_CONTROL_OVERRIDE_SCHEMA!r}"
        ]
    for key in ("reason", "authorized_by", "stamped_at"):
        value = override.get(key)
        if not isinstance(value, str) or not value.strip():
            problems.append(f"{slot}: override {key} is empty")
    sha = override.get("model_sha")
    if sha != card.get("model_sha"):
        problems.append(
            f"{slot}: override names model_sha {str(sha)[:12]} but this card "
            f"is {str(card.get('model_sha'))[:12]} — an override does not "
            "survive a re-export"
        )
    typed = override.get("confirmed_artifact_name")
    if not isinstance(typed, str) or not typed.strip():
        problems.append(
            f"{slot}: override records no re-typed artifact directory name"
        )
    # The re-typed name is checked against the directory ONCE, when it is
    # typed (``shipcard_cli override-control``), exactly as ``--force-unverified``
    # checks its re-type at publish time.  It is not re-checked here: ``verify``
    # runs on the publisher's snapshot copy under a randomised basename and on
    # downloaded artifacts wherever they land, and a stamp that stops verifying
    # when the directory moves is a stamp bound to a path, not to the card.
    # What binds the override to THIS card is below: model_sha and the ratio.
    if ratio_status == "finite":
        forgiven = _finite_float(override.get("candidate_over_control"))
        if forgiven is None or ratio is None or not _close(forgiven, ratio):
            problems.append(
                f"{slot}: override forgives a "
                f"{override.get('candidate_over_control')!r}x loss but the record "
                f"states {ratio!r}x — an override does not survive a "
                "re-measurement"
            )
    else:
        if (
            override.get("candidate_over_control") is not None
            or override.get("candidate_over_control_status") != ratio_status
        ):
            problems.append(
                f"{slot}: override ratio/status "
                f"({override.get('candidate_over_control')!r}, "
                f"{override.get('candidate_over_control_status')!r}) disagrees "
                f"with {ratio_status!r} loss — an override does not survive a "
                "re-measurement"
            )
    return (not problems), problems


def extract_receipt_checkpoint_binding(
    payload: Any,
) -> tuple[str | None, str | None, str | None, str | None]:
    """Return ``(model_sha, weight_content_sha256, tessera_serving_manifest_sha256, error)``."""
    if not isinstance(payload, Mapping):
        return None, None, None, "measurement record is not an object"
    model_shas: list[str] = []
    weight_shas: list[str] = []
    manifest_shas: list[str] = []
    metrics = payload.get("metrics") if isinstance(payload.get("metrics"), Mapping) else {}
    serve_manifest = payload.get("serve_manifest")
    if not isinstance(serve_manifest, Mapping) and isinstance(metrics.get("serve_manifest"), Mapping):
        serve_manifest = metrics.get("serve_manifest")
    serve_manifest = serve_manifest if isinstance(serve_manifest, Mapping) else {}
    extra = serve_manifest.get("extra") if isinstance(serve_manifest.get("extra"), Mapping) else {}
    ckpt_id = (
        serve_manifest.get("checkpoint_identity")
        if isinstance(serve_manifest.get("checkpoint_identity"), Mapping) else {}
    )
    served_artifact = (
        serve_manifest.get("served_artifact")
        if isinstance(serve_manifest.get("served_artifact"), Mapping) else {}
    )
    artifact_binding = (
        serve_manifest.get("artifact_binding")
        if isinstance(serve_manifest.get("artifact_binding"), Mapping) else {}
    )
    for src_name, raw_val in (
        ("model_sha", payload.get("model_sha")),
        ("serve_manifest.checkpoint_identity.model_sha", ckpt_id.get("model_sha")),
        ("serve_manifest.served_artifact.model_sha", served_artifact.get("model_sha")),
        ("serve_manifest.artifact_binding.model_sha", artifact_binding.get("model_sha")),
    ):
        if raw_val is not None:
            if not _is_sha256_hex(raw_val):
                return None, None, None, f"malformed {src_name} ({raw_val!r})"
            model_shas.append(str(raw_val))
    for src_name, raw_val in (
        ("weight_content_sha256", payload.get("weight_content_sha256")),
        ("metrics.weight_content_sha256", metrics.get("weight_content_sha256")),
        ("serve_manifest.weight_content_sha256", serve_manifest.get("weight_content_sha256")),
        ("serve_manifest.checkpoint_identity.weight_content_sha256", ckpt_id.get("weight_content_sha256")),
        ("serve_manifest.extra.weight_content_sha256", extra.get("weight_content_sha256")),
    ):
        if raw_val is not None:
            if not _is_sha256_hex(raw_val):
                return None, None, None, f"malformed {src_name} ({raw_val!r})"
            weight_shas.append(str(raw_val))
    for src_name, raw_val in (
        ("tessera_serving_manifest_sha256", payload.get("tessera_serving_manifest_sha256")),
        ("metrics.tessera_serving_manifest_sha256", metrics.get("tessera_serving_manifest_sha256")),
        ("serve_manifest.tessera_serving_manifest_sha256", serve_manifest.get("tessera_serving_manifest_sha256")),
        ("serve_manifest.checkpoint_identity.tessera_serving_manifest_sha256", ckpt_id.get("tessera_serving_manifest_sha256")),
        ("serve_manifest.extra.tessera_serving_manifest_sha256", extra.get("tessera_serving_manifest_sha256")),
    ):
        if raw_val is not None:
            if not _is_sha256_hex(raw_val):
                return None, None, None, f"malformed {src_name} ({raw_val!r})"
            manifest_shas.append(str(raw_val))
    if len(set(model_shas)) > 1:
        return None, None, None, "conflicting model_sha values inside measurement receipt"
    if len(set(weight_shas)) > 1:
        return None, None, None, "conflicting weight_content_sha256 values inside measurement receipt"
    if len(set(manifest_shas)) > 1:
        return None, None, None, "conflicting tessera_serving_manifest_sha256 values inside measurement receipt"
    return (
        model_shas[0] if model_shas else None,
        weight_shas[0] if weight_shas else None,
        manifest_shas[0] if manifest_shas else None,
        None,
    )


def gold_arm_kls(
    record: Mapping[str, Any],
    card: Mapping[str, Any],
) -> tuple[float | None, float | None]:
    """Return authoritative ``(candidate_gold_kl, control_arm_kl)`` for the declared metric key."""
    metrics = record.get("metrics")
    key = metrics.get("gold_metric_key") if isinstance(metrics, Mapping) else None
    if key not in UNIFORM_CONTROL_METRIC_KEYS:
        return None, None
    gold = (card.get("slots") or {}).get("gold.kl")
    gold_metrics = gold.get("metrics") if isinstance(gold, Mapping) else None
    gold_value = _finite_float(gold_metrics.get(key)) if isinstance(gold_metrics, Mapping) else None
    arm = record.get("control_arm")
    arm_metrics = arm.get("metrics") if isinstance(arm, Mapping) else None
    arm_value = _finite_float(arm_metrics.get(key)) if isinstance(arm_metrics, Mapping) else None
    return gold_value, arm_value


def parse_uniform_control_block(
    block: Any,
) -> tuple[Mapping[str, Any], Any, str | None]:
    """Extract ``(control, match, layout_error)`` from a uniform-control block.

    Supports both ``tessera.uniform_control.v1`` producer layouts:
    - ``tessera.control.control_block()``: ``control`` mapping with nested
      ``match`` object and no top-level ``match`` or verify-report checkpoint keys.
    - ``python -m tessera.uniform_control verify --report``: top-level
      ``match`` object and no ``control`` wrapper.

    Hybrid or conflicting blocks and non-object ``control``/``match`` fields
    fail closed with a non-empty ``layout_error``.
    """
    if not isinstance(block, Mapping):
        return {}, None, None
    has_control = "control" in block
    has_match = "match" in block
    if has_control and has_match:
        return (
            {},
            None,
            "the control block carries both 'control' and top-level 'match' "
            "(ambiguous uniform_control block layout)",
        )
    if has_control and ("candidate_checkpoint" in block or "control_checkpoint" in block):
        return (
            {},
            None,
            "the control block carries both 'control' and verify --report "
            "checkpoint fields (ambiguous uniform_control block layout)",
        )
    if has_control:
        control = block.get("control")
        if not isinstance(control, Mapping):
            return (
                {},
                None,
                f"the control block 'control' field is not an object "
                f"({type(control).__name__})",
            )
        nested_match = control.get("match")
        if not isinstance(nested_match, Mapping):
            return (
                {},
                None,
                f"the control block 'control.match' field is not an object "
                f"({type(nested_match).__name__})",
            )
        return control, nested_match, None
    if has_match:
        match = block.get("match")
        if not isinstance(match, Mapping):
            return (
                {},
                None,
                f"the control block top-level 'match' field is not an object "
                f"({type(match).__name__})",
            )
        return {}, match, None
    return {}, None, None


def is_verify_report_block(block: Any) -> bool:
    """True when ``block`` uses ``tessera.uniform_control verify --report`` layout."""
    return (
        isinstance(block, Mapping)
        and "match" in block
        and "control" not in block
    )


def stat_signature(st: os.stat_result) -> tuple[int, int, int, int, int]:
    return (
        int(st.st_dev),
        int(st.st_ino),
        int(st.st_size),
        int(st.st_mtime_ns),
        int(st.st_ctime_ns),
    )


def _open_dir_nofollow(root: Path, *, where: str) -> tuple[int, tuple[int, int]]:
    try:
        before = os.lstat(root)
    except OSError as exc:
        raise ValueError(f"{where}: cannot open directory {root}: {exc}") from exc
    if not stat.S_ISDIR(before.st_mode):
        raise ValueError(f"{where}: checkpoint root must be a real directory: {root}")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    try:
        dir_fd = os.open(root, flags)
    except OSError as exc:
        raise ValueError(f"{where}: cannot open directory {root}: {exc}") from exc
    opened = os.fstat(dir_fd)
    if not stat.S_ISDIR(opened.st_mode) or (
        (int(opened.st_dev), int(opened.st_ino)) != (int(before.st_dev), int(before.st_ino))
    ):
        os.close(dir_fd)
        raise ValueError(f"{where}: directory changed while opening: {root}")
    return dir_fd, (int(opened.st_dev), int(opened.st_ino))


def _read_regular_in_dir(
    dir_fd: int,
    filename: str,
    *,
    max_bytes: int,
    where: str,
    allow_symlinks: bool = False,
    frozen_file: Mapping[str, Any] | None = None,
) -> tuple[bytes, tuple[int, int, int, int, int] | None]:
    if frozen_file is not None:
        raw = frozen_file["read_bytes"](max_bytes=max_bytes)
        return bytes(raw), frozen_file.get("stat")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | (0 if allow_symlinks else getattr(os, "O_NOFOLLOW", 0))
    )
    try:
        fd = os.open(filename, flags, dir_fd=dir_fd)
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise ValueError(f"{where}: cannot open {filename}: {exc}") from exc
    try:
        st1 = os.fstat(fd)
        if not stat.S_ISREG(st1.st_mode):
            raise ValueError(f"{where}: {filename} is not a regular file")
        chunks: list[bytes] = []
        total = 0
        while total <= max_bytes:
            chunk = os.read(fd, min(1 << 20, max_bytes + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
        st2 = os.fstat(fd)
    finally:
        os.close(fd)
    if total > max_bytes:
        raise ValueError(f"{where}: {filename} exceeds {max_bytes // (1024 * 1024)} MiB")
    sig = stat_signature(st1)
    if stat_signature(st2) != sig or total != int(st1.st_size):
        raise ValueError(f"{where}: {filename} changed while reading")
    try:
        cur = os.stat(filename, dir_fd=dir_fd, follow_symlinks=allow_symlinks)
    except OSError as exc:
        raise ValueError(f"{where}: {filename} disappeared during read: {exc}") from exc
    if not stat.S_ISREG(cur.st_mode) or stat_signature(cur) != sig:
        raise ValueError(f"{where}: {filename} replaced during read")
    return b"".join(chunks), sig


def _compress_manifest_gzip(raw: bytes) -> bytes:
    return gzip.compress(raw, compresslevel=9, mtime=0)


def _encode_manifest_gzip_b64(raw: bytes) -> str:
    return base64.b64encode(_compress_manifest_gzip(raw)).decode("ascii")


def _gunzip_manifest_bytes(compressed: bytes, *, where: str) -> bytes:
    if not isinstance(compressed, (bytes, bytearray)) or not compressed:
        raise ValueError(f"{where}: compressed control manifest bytes must be non-empty")
    chunks: list[bytes] = []
    total = 0
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(bytes(compressed)), mode="rb") as stream:
            while total <= _MANIFEST_MAX_BYTES:
                chunk = stream.read(min(1 << 20, _MANIFEST_MAX_BYTES + 1 - total))
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
    except (zlib.error, gzip.BadGzipFile, EOFError, OSError, ValueError) as exc:
        raise ValueError(f"{where}: cannot gunzip control manifest bytes: {exc}") from exc
    if total > _MANIFEST_MAX_BYTES:
        raise ValueError(
            f"{where}: decompressed control manifest exceeds {_MANIFEST_MAX_BYTES // (1024 * 1024)} MiB"
        )
    return b"".join(chunks)


def _decode_manifest_gzip_b64(encoded: Any, *, where: str) -> bytes:
    if not isinstance(encoded, str) or not encoded or not encoded.isascii():
        raise ValueError(f"{where}: control_manifest_gzip_b64 must be a non-empty ASCII string")
    max_b64 = (_MANIFEST_MAX_BYTES * 4) // 3 + 1024
    if len(encoded) > max_b64:
        raise ValueError(f"{where}: control_manifest_gzip_b64 exceeds maximum encoded size")
    try:
        compressed = base64.b64decode(encoded.encode("ascii"), validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError(f"{where}: malformed control_manifest_gzip_b64: {exc}") from exc
    return _gunzip_manifest_bytes(compressed, where=where)


def _parse_serving_manifest_bytes(
    raw: bytes,
    *,
    where: str,
) -> dict[str, Any]:
    """Parse and replay wire bits, params, logical data shapes, slices, and rungs from raw bytes."""
    from .digests import bytes_sha256hex
    from .schemas import strict_json_loads

    manifest_sha256 = bytes_sha256hex(raw)
    try:
        manifest = strict_json_loads(
            raw.decode("utf-8"),
            duplicate=lambda key: ValueError(
                f"{where}: duplicate JSON key {key!r} in {TESSERA_SERVING_MANIFEST_FILENAME}"
            ),
            constant=lambda value: ValueError(
                f"{where}: nonfinite JSON constant {value!r} in {TESSERA_SERVING_MANIFEST_FILENAME}"
            ),
        )
    except (UnicodeError, ValueError, TypeError) as exc:
        raise ValueError(
            f"{where}: malformed {TESSERA_SERVING_MANIFEST_FILENAME}: {exc}"
        ) from exc
    if not isinstance(manifest, Mapping):
        raise ValueError(
            f"{where}: {TESSERA_SERVING_MANIFEST_FILENAME} must be a JSON object"
        )
    modules = manifest.get("modules")
    if not isinstance(modules, Mapping) or not modules:
        raise ValueError(
            f"{where}: {TESSERA_SERVING_MANIFEST_FILENAME} carries no modules"
        )

    tensor_bits: dict[str, int] = {}
    tensor_cols: dict[str, int] = {}
    tensor_covered_rows: dict[str, int] = {}
    tensor_source_rows: dict[str, int] = {}
    tensor_missing_source_rows: dict[str, bool] = {}
    tensor_slices: dict[str, list[tuple[int, int]]] = {}
    tensor_role_counts: dict[str, int] = {}
    shape_counts: dict[tuple[int, int], int] = {}
    encoded_params = 0
    grid_rungs: set[tuple[str | None, int | None]] = set()
    for mod_name, mod in modules.items():
        if not isinstance(mod, Mapping):
            raise ValueError(f"{where}: module {mod_name!r} is not an object")
        roles = mod.get("roles")
        if not isinstance(roles, list) or not roles:
            raise ValueError(f"{where}: module {mod_name!r} carries no roles")
        for role in roles:
            if not isinstance(role, Mapping):
                raise ValueError(f"{where}: module {mod_name!r} has a non-object role")
            tensor = role.get("tensor")
            if not isinstance(tensor, str) or not tensor.strip():
                raise ValueError(
                    f"{where}: module {mod_name!r} has a role without a tensor name"
                )
            wire_bytes = _positive_int(role.get("wire_bytes"))
            if wire_bytes is None:
                raise ValueError(
                    f"{where}: role {tensor!r} has invalid wire_bytes "
                    f"{role.get('wire_bytes')!r}"
                )
            rows = _positive_int(role.get("rows"))
            cols = _positive_int(role.get("cols"))
            if rows is None or cols is None:
                raise ValueError(
                    f"{where}: role {tensor!r} has invalid encoded shape "
                    f"({role.get('rows')!r}, {role.get('cols')!r})"
                )
            if tensor in tensor_cols and tensor_cols[tensor] != cols:
                raise ValueError(
                    f"{where}: tensor {tensor!r} has inconsistent cols "
                    f"{tensor_cols[tensor]} vs {cols}"
                )
            has_slice_meta = any(
                key in role and role.get(key) is not None
                for key in ("row_offset", "source_rows", "padding_rows")
            )
            row_offset = _whole_int(
                role.get("row_offset") if role.get("row_offset") is not None else 0
            )
            padding_rows = _whole_int(
                role.get("padding_rows") if role.get("padding_rows") is not None else 0
            )
            if row_offset is None or padding_rows is None:
                raise ValueError(
                    f"{where}: role {tensor!r} has invalid slice metadata "
                    f"(row_offset={role.get('row_offset')!r}, "
                    f"padding_rows={role.get('padding_rows')!r})"
                )
            if rows <= padding_rows:
                raise ValueError(
                    f"{where}: role {tensor!r} has rows={rows} <= padding_rows={padding_rows}"
                )
            actual_rows = rows - padding_rows
            raw_source_rows = role.get("source_rows")
            if raw_source_rows is None:
                if padding_rows > 0 or row_offset > 0:
                    raise ValueError(
                        f"{where}: padded/offset role {tensor!r} "
                        f"(row_offset={row_offset}, padding_rows={padding_rows}) "
                        "requires explicit positive source_rows"
                    )
                tensor_missing_source_rows[tensor] = True
            else:
                src_rows = _positive_int(raw_source_rows)
                if src_rows is None:
                    raise ValueError(
                        f"{where}: role {tensor!r} has invalid source_rows {raw_source_rows!r}"
                    )
                if tensor in tensor_source_rows and tensor_source_rows[tensor] != src_rows:
                    raise ValueError(
                        f"{where}: tensor {tensor!r} has inconsistent source_rows "
                        f"{tensor_source_rows[tensor]} vs {src_rows}"
                    )
                tensor_source_rows[tensor] = src_rows
            if has_slice_meta:
                if tensor in tensor_role_counts and tensor not in tensor_slices:
                    raise ValueError(
                        f"{where}: tensor {tensor!r} mixes sliced and unsliced roles"
                    )
                tensor_slices.setdefault(tensor, []).append((row_offset, row_offset + actual_rows))
            elif tensor in tensor_slices:
                raise ValueError(
                    f"{where}: tensor {tensor!r} mixes sliced and unsliced roles"
                )
            tensor_role_counts[tensor] = tensor_role_counts.get(tensor, 0) + 1
            tensor_bits[tensor] = tensor_bits.get(tensor, 0) + wire_bytes * 8
            tensor_covered_rows[tensor] = tensor_covered_rows.get(tensor, 0) + actual_rows
            tensor_cols[tensor] = cols
            encoded_params += rows * cols
            shape_counts[(rows, cols)] = shape_counts.get((rows, cols), 0) + 1
            raw_grid = role.get("grid") if "grid" in role else mod.get("grid")
            raw_q256 = role.get("q256") if "q256" in role else mod.get("q256")
            norm_grid: str | None
            if raw_grid is None:
                norm_grid = None
            elif isinstance(raw_grid, str) and raw_grid.strip():
                norm_grid = raw_grid.strip()
            else:
                raise ValueError(
                    f"{where}: role {tensor!r} has invalid grid {raw_grid!r}"
                )
            norm_q256: int | None
            if raw_q256 is None:
                norm_q256 = None
            else:
                norm_q256 = _positive_int(raw_q256)
                if norm_q256 is None:
                    raise ValueError(
                        f"{where}: role {tensor!r} has invalid q256 {raw_q256!r}"
                    )
            grid_rungs.add((norm_grid, norm_q256))

    if not tensor_bits:
        raise ValueError(
            f"{where}: {TESSERA_SERVING_MANIFEST_FILENAME} carries no tensors"
        )
    for tensor, count in tensor_role_counts.items():
        if count > 1:
            if tensor not in tensor_slices:
                raise ValueError(
                    f"{where}: tensor {tensor!r} has {count} duplicate roles without slice metadata"
                )
            if tensor not in tensor_source_rows or tensor_missing_source_rows.get(tensor):
                raise ValueError(
                    f"{where}: sliced tensor {tensor!r} requires explicit positive source_rows on every role"
                )
    for tensor, spans in tensor_slices.items():
        cursor = 0
        for start, end in sorted(spans):
            if start != cursor:
                raise ValueError(
                    f"{where}: tensor {tensor!r} slice coverage gap/overlap at row {cursor} "
                    f"(got [{start}, {end}))"
                )
            cursor = end
        expected_src = tensor_source_rows.get(tensor)
        if expected_src is not None and cursor != expected_src:
            raise ValueError(
                f"{where}: tensor {tensor!r} slices cover {cursor} rows != "
                f"source_rows {expected_src}"
            )
        tensor_covered_rows[tensor] = cursor

    tensor_shapes = {
        t: (tensor_covered_rows[t], tensor_cols[t])
        for t in tensor_bits
    }
    covered_source_params = sum(r * c for r, c in tensor_shapes.values())
    total_bits = sum(tensor_bits.values())
    totals = manifest.get("totals")
    if isinstance(totals, Mapping):
        if totals.get("quantized_params") is not None:
            declared_params = _positive_int(totals.get("quantized_params"))
            if declared_params != encoded_params:
                raise ValueError(
                    f"{where}: totals.quantized_params={totals.get('quantized_params')!r} "
                    f"disagrees with summed encoded role params {encoded_params}"
                )
        if totals.get("wire_bytes") is not None:
            declared_wire_bytes = _positive_int(totals.get("wire_bytes"))
            if declared_wire_bytes is None or declared_wire_bytes * 8 != total_bits:
                raise ValueError(
                    f"{where}: totals.wire_bytes={totals.get('wire_bytes')!r} "
                    f"disagrees with summed role wire bits {total_bits}"
                )
    shape_multiset = [[r, c, cnt] for (r, c), cnt in sorted(shape_counts.items())]
    return {
        "manifest_sha256": manifest_sha256,
        "manifest_bytes": len(raw),
        "manifest_raw": raw,
        "tensor_bits": tensor_bits,
        "tensor_shapes": tensor_shapes,
        "total_bits": total_bits,
        "encoded_params": encoded_params,
        "covered_source_params": covered_source_params,
        "total_params": covered_source_params,
        "shape_multiset": shape_multiset,
        "grid_rungs": grid_rungs,
    }


def read_serving_manifest_from_dir_fd(
    dir_fd: int,
    *,
    where: str,
    missing_ok: bool = False,
    allow_unparsed: bool = False,
    allow_symlinks: bool = False,
    frozen_file: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Read and replay wire bits, params, shapes, slice coverage, and rungs from an open dir_fd."""
    try:
        raw, manifest_stat = _read_regular_in_dir(
            dir_fd,
            TESSERA_SERVING_MANIFEST_FILENAME,
            max_bytes=_MANIFEST_MAX_BYTES,
            where=where,
            allow_symlinks=allow_symlinks,
            frozen_file=frozen_file,
        )
    except FileNotFoundError as exc:
        if missing_ok:
            return None
        raise ValueError(
            f"{where}: cannot open {TESSERA_SERVING_MANIFEST_FILENAME}: {exc}"
        ) from exc
    try:
        summary = _parse_serving_manifest_bytes(raw, where=where)
    except ValueError as exc:
        if allow_unparsed:
            from .digests import bytes_sha256hex

            return {
                "manifest_sha256": bytes_sha256hex(raw),
                "manifest_bytes": len(raw),
                "manifest_raw": raw,
                "manifest_stat": manifest_stat,
                "parsed": False,
                "parse_error": str(exc),
            }
        raise
    summary["manifest_stat"] = manifest_stat
    summary["parsed"] = True
    return summary


def read_control_manifest_sidecar_from_dir_fd(
    dir_fd: int,
    *,
    where: str,
    missing_ok: bool = True,
    allow_symlinks: bool = False,
    frozen_file: Mapping[str, Any] | None = None,
) -> tuple[bytes, tuple[int, int, int, int, int] | None] | None:
    """Read compressed ``uniform_control_manifest.json.gz`` sidecar bytes via dir_fd or frozen_file."""
    try:
        return _read_regular_in_dir(
            dir_fd,
            UNIFORM_CONTROL_MANIFEST_SIDECAR,
            max_bytes=_MANIFEST_MAX_BYTES,
            where=where,
            allow_symlinks=allow_symlinks,
            frozen_file=frozen_file,
        )
    except FileNotFoundError as exc:
        if missing_ok:
            return None
        raise ValueError(
            f"{where}: cannot open {UNIFORM_CONTROL_MANIFEST_SIDECAR}: {exc}"
        ) from exc


def _read_serving_manifest_summary(
    model_dir: str | os.PathLike,
    *,
    where: str,
) -> dict[str, Any]:
    """Read and replay wire bits, params, shapes, and rungs from a serving manifest."""
    root = Path(model_dir)
    dir_fd, root_id = _open_dir_nofollow(root, where=where)
    try:
        summary = read_serving_manifest_from_dir_fd(dir_fd, where=where, missing_ok=False)
        try:
            after = os.lstat(root)
        except OSError as exc:
            raise ValueError(f"{where}: directory disappeared during read: {exc}") from exc
        if not stat.S_ISDIR(after.st_mode) or (int(after.st_dev), int(after.st_ino)) != root_id:
            raise ValueError(f"{where}: directory changed while reading manifest: {root}")
        assert summary is not None
        return summary
    finally:
        os.close(dir_fd)


def _check_uniform_control_dominance(
    grid: str,
    q256: int,
    shape_multiset: Sequence[Sequence[int]],
    *,
    expected_control_bits: int | None = None,
    require_available: bool,
) -> tuple[int | None, str | None]:
    """Query the lane hook for higher-rung dominance (tessera#43)."""
    from .lane_spec import single_lane_hook

    hook = single_lane_hook("uniform_control_dominance")
    if hook is None:
        if require_available:
            return None, "no lane provides uniform_control_dominance to verify control rung dominance"
        return None, None
    try:
        dominated = hook(
            grid, q256, shape_multiset, expected_control_bits=expected_control_bits,
        )
    except ModuleNotFoundError as exc:
        if getattr(exc, "name", None) == "tessera" or "No module named 'tessera" in str(exc):
            if require_available:
                return None, f"cannot verify control rung dominance without installed tessera: {exc}"
            return None, None
        return None, f"control rung dominance check failed: {exc}"
    except Exception as exc:
        return None, f"control rung dominance check failed: {exc}"
    if dominated is not None and _positive_int(dominated) is None:
        return None, f"uniform_control_dominance returned invalid rung {dominated!r}"
    return dominated, None


def _validate_manifest_binding(
    slot: str,
    binding: Any,
    match: Any,
    *,
    checkpoint_snapshot: Mapping[str, Any] | None = None,
    model_dir: str | os.PathLike | None = None,
    sidecar_bytes: bytes | None = None,
) -> tuple[list[str], dict[str, Any] | None]:
    """Validate structural integrity and replay authenticated control manifest bytes."""
    from .digests import bytes_sha256hex

    if not isinstance(binding, Mapping):
        return [
            f"{slot}: measured uniform_control record carries no manifest_binding "
            f"(schema {UNIFORM_CONTROL_MANIFEST_BINDING_SCHEMA!r}); fill via "
            "shipcard_cli fill-control against the real checkpoints"
        ], None
    problems: list[str] = []
    if binding.get("schema") != UNIFORM_CONTROL_MANIFEST_BINDING_SCHEMA:
        problems.append(
            f"{slot}: manifest_binding schema {binding.get('schema')!r} != "
            f"{UNIFORM_CONTROL_MANIFEST_BINDING_SCHEMA!r}"
        )
    cand_sha = binding.get("candidate_manifest_sha256")
    ctrl_sha = binding.get("control_manifest_sha256")
    cand_wsha = binding.get("candidate_weight_content_sha256")
    ctrl_wsha = binding.get("control_weight_content_sha256")
    for key, val in (
        ("candidate_manifest_sha256", cand_sha),
        ("control_manifest_sha256", ctrl_sha),
        ("candidate_weight_content_sha256", cand_wsha),
        ("control_weight_content_sha256", ctrl_wsha),
    ):
        if not _is_sha256_hex(val):
            problems.append(f"{slot}: manifest_binding.{key} is not a 64-hex SHA-256")
    if _is_sha256_hex(cand_sha) and cand_sha == ctrl_sha:
        problems.append(
            f"{slot}: manifest_binding candidate and control manifests share the "
            "same SHA-256"
        )
    if _is_sha256_hex(cand_wsha) and cand_wsha == ctrl_wsha:
        problems.append(
            f"{slot}: manifest_binding candidate and control weights share the "
            "same weight_content_sha256"
        )
    grid = binding.get("control_grid")
    if not isinstance(grid, str) or not grid.strip():
        problems.append(f"{slot}: manifest_binding.control_grid is missing or empty")
    q256 = _positive_int(binding.get("control_q256"))
    if q256 is None:
        problems.append(
            f"{slot}: manifest_binding.control_q256 must be a positive integer, "
            f"got {binding.get('control_q256')!r}"
        )
    multiset = binding.get("control_shape_multiset")
    multiset_encoded_params: int | None = None
    if not isinstance(multiset, list) or not multiset:
        problems.append(
            f"{slot}: manifest_binding.control_shape_multiset must be a non-empty list"
        )
    else:
        total_encoded = 0
        prev_shape: tuple[int, int] | None = None
        valid_rows = True
        for row in multiset:
            if not isinstance(row, list) or len(row) != 3:
                valid_rows = False
                break
            rows, cols, count = (_positive_int(v) for v in row)
            if rows is None or cols is None or count is None:
                valid_rows = False
                break
            shape = (rows, cols)
            if prev_shape is not None and shape <= prev_shape:
                valid_rows = False
                break
            prev_shape = shape
            total_encoded += rows * cols * count
        if not valid_rows:
            problems.append(
                f"{slot}: manifest_binding.control_shape_multiset must be sorted "
                "unique [rows, cols, count] positive-integer triples"
            )
        else:
            multiset_encoded_params = total_encoded
    if "control_dominated_by" not in binding:
        problems.append(
            f"{slot}: manifest_binding is missing required 'control_dominated_by' field"
        )
    elif binding["control_dominated_by"] is not None:
        problems.append(
            f"{slot}: the control sits on {grid} R{q256} while R{binding['control_dominated_by']} "
            "weighs no more on this plan's shapes — a handicapped uniform arm. "
            "Beating a rung the allocator should not have been offered either "
            "is not beating the control (tessera#43)."
        )
    has_inline = "control_manifest_gzip_b64" in binding and binding.get("control_manifest_gzip_b64") is not None
    has_sidecar = (
        ("control_manifest_sidecar" in binding and binding.get("control_manifest_sidecar") is not None)
        or ("control_manifest_gzip_sha256" in binding and binding.get("control_manifest_gzip_sha256") is not None)
    )
    ctrl_replayed: dict[str, Any] | None = None
    if has_inline and has_sidecar:
        problems.append(
            f"{slot}: manifest_binding carries both inline control_manifest_gzip_b64 "
            "and sidecar control_manifest_sidecar fields"
        )
    elif has_sidecar:
        sidecar_name = binding.get("control_manifest_sidecar")
        sidecar_gz_sha = binding.get("control_manifest_gzip_sha256")
        if sidecar_name != UNIFORM_CONTROL_MANIFEST_SIDECAR:
            problems.append(
                f"{slot}: manifest_binding.control_manifest_sidecar={sidecar_name!r} "
                f"!= {UNIFORM_CONTROL_MANIFEST_SIDECAR!r}"
            )
        if not _is_sha256_hex(sidecar_gz_sha):
            problems.append(
                f"{slot}: manifest_binding.control_manifest_gzip_sha256 is not a 64-hex SHA-256"
            )
        if sidecar_name == UNIFORM_CONTROL_MANIFEST_SIDECAR and _is_sha256_hex(sidecar_gz_sha):
            gz_raw: bytes | None = None
            if sidecar_bytes is not None:
                gz_raw = bytes(sidecar_bytes)
            elif isinstance(checkpoint_snapshot, Mapping):
                snap_sc = checkpoint_snapshot.get("control_manifest_sidecar_bytes")
                if isinstance(snap_sc, (bytes, bytearray)):
                    gz_raw = bytes(snap_sc)
            elif model_dir is not None:
                try:
                    dir_fd, _root_id = _open_dir_nofollow(
                        Path(model_dir), where=f"{slot}: manifest_binding"
                    )
                    try:
                        sc = read_control_manifest_sidecar_from_dir_fd(
                            dir_fd, where=f"{slot}: manifest_binding", missing_ok=False
                        )
                        assert sc is not None
                        gz_raw = sc[0]
                    finally:
                        os.close(dir_fd)
                except ValueError as exc:
                    problems.append(str(exc))
            if gz_raw is None:
                if not problems:
                    problems.append(
                        f"{slot}: missing sidecar {UNIFORM_CONTROL_MANIFEST_SIDECAR} "
                        "required to replay bound control manifest"
                    )
            else:
                if bytes_sha256hex(gz_raw) != sidecar_gz_sha:
                    problems.append(
                        f"{slot}: sidecar {UNIFORM_CONTROL_MANIFEST_SIDECAR} SHA-256 "
                        f"{bytes_sha256hex(gz_raw)[:12]} != control_manifest_gzip_sha256 "
                        f"{str(sidecar_gz_sha)[:12]}"
                    )
                else:
                    try:
                        ctrl_raw = _gunzip_manifest_bytes(
                            gz_raw, where=f"{slot}: manifest_binding sidecar"
                        )
                        ctrl_replayed = _parse_serving_manifest_bytes(
                            ctrl_raw, where=f"{slot}: bound control manifest"
                        )
                    except ValueError as exc:
                        problems.append(str(exc))
    else:
        try:
            ctrl_raw = _decode_manifest_gzip_b64(
                binding.get("control_manifest_gzip_b64"),
                where=f"{slot}: manifest_binding",
            )
            ctrl_replayed = _parse_serving_manifest_bytes(
                ctrl_raw, where=f"{slot}: bound control manifest"
            )
        except ValueError as exc:
            problems.append(str(exc))

    if ctrl_replayed is not None:
        if _is_sha256_hex(ctrl_sha) and ctrl_replayed["manifest_sha256"] != ctrl_sha:
            problems.append(
                f"{slot}: bound control manifest SHA-256 "
                f"{ctrl_replayed['manifest_sha256'][:12]} != control_manifest_sha256 "
                f"{str(ctrl_sha)[:12]}"
            )
        rungs = ctrl_replayed["grid_rungs"]
        if len(rungs) != 1:
            formatted = sorted((str(g), str(q)) for g, q in rungs)
            problems.append(
                f"{slot}: bound control manifest is NOT uniform: contains "
                f"{len(rungs)} distinct (grid, q256) pairs ({formatted})"
            )
        else:
            replayed_grid, replayed_q256 = next(iter(rungs))
            if not isinstance(replayed_grid, str) or not replayed_grid.strip() or _positive_int(replayed_q256) is None:
                problems.append(
                    f"{slot}: bound control manifest has invalid rung ({replayed_grid!r}, {replayed_q256!r})"
                )
            else:
                replayed_grid = replayed_grid.strip()
                replayed_q256 = int(replayed_q256)
                ctrl_replayed["control_grid"] = replayed_grid
                ctrl_replayed["control_q256"] = replayed_q256
                if grid != replayed_grid:
                    problems.append(
                        f"{slot}: manifest_binding.control_grid={grid!r} disagrees with "
                        f"authenticated control manifest grid {replayed_grid!r}"
                    )
                if q256 != replayed_q256:
                    problems.append(
                        f"{slot}: manifest_binding.control_q256={q256!r} disagrees with "
                        f"authenticated control manifest q256 {replayed_q256!r}"
                    )
        if multiset != ctrl_replayed["shape_multiset"]:
            problems.append(
                f"{slot}: manifest_binding.control_shape_multiset disagrees with "
                "authenticated control manifest roles"
            )
        elif (
            multiset_encoded_params is not None
            and multiset_encoded_params != ctrl_replayed["encoded_params"]
        ):
            problems.append(
                f"{slot}: manifest_binding.control_shape_multiset sums to "
                f"{multiset_encoded_params} encoded params != "
                f"{ctrl_replayed['encoded_params']}"
            )
        if isinstance(match, Mapping):
            ctrl_bits = _positive_int(match.get("control_bits"))
            varying = _positive_int(match.get("varying_params"))
            if ctrl_bits is not None and ctrl_replayed["total_bits"] != ctrl_bits:
                problems.append(
                    f"{slot}: authenticated control manifest wire bits "
                    f"{ctrl_replayed['total_bits']} != match.control_bits {ctrl_bits}"
                )
            if varying is not None and ctrl_replayed["covered_source_params"] != varying:
                problems.append(
                    f"{slot}: authenticated control manifest covered source params "
                    f"{ctrl_replayed['covered_source_params']} != match.varying_params {varying}"
                )
    return problems, ctrl_replayed


def build_uniform_control_manifest_binding(
    block: Mapping[str, Any],
    *,
    model_dir: str | os.PathLike,
    control_model_dir: str | os.PathLike,
    candidate_summary: Mapping[str, Any] | None = None,
    control_summary: Mapping[str, Any] | None = None,
    candidate_weight_content_sha256: str | None = None,
    control_weight_content_sha256: str | None = None,
    sidecar_out: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Authenticate a uniform-control block (either layout) against both serving manifests."""
    from .digests import bytes_sha256hex

    control, match, layout_error = parse_uniform_control_block(block)
    if layout_error is not None:
        raise ValueError(layout_error)
    if not isinstance(match, Mapping):
        raise ValueError("control block carries no byte match")
    if is_verify_report_block(block):
        cand_ckpt = block.get("candidate_checkpoint")
        ctrl_ckpt = block.get("control_checkpoint")
        if not isinstance(cand_ckpt, str) or not cand_ckpt.strip():
            raise ValueError("verify --report block is missing candidate_checkpoint")
        if not isinstance(ctrl_ckpt, str) or not ctrl_ckpt.strip():
            raise ValueError("verify --report block is missing control_checkpoint")
        if Path(cand_ckpt).resolve() != Path(model_dir).resolve():
            raise ValueError(
                f"control block candidate_checkpoint {cand_ckpt!r} does not match "
                f"target model_dir {str(model_dir)!r}"
            )
        if Path(ctrl_ckpt).resolve() != Path(control_model_dir).resolve():
            raise ValueError(
                f"control block control_checkpoint {ctrl_ckpt!r} does not match "
                f"control_model_dir {str(control_model_dir)!r}"
            )
    cand_bits = _positive_int(match.get("candidate_bits"))
    ctrl_bits = _positive_int(match.get("control_bits"))
    varying_params = _positive_int(match.get("varying_params"))
    if cand_bits is None or ctrl_bits is None or varying_params is None:
        raise ValueError(
            "control block match needs positive integer candidate_bits, "
            "control_bits and varying_params"
        )
    if not _is_sha256_hex(candidate_weight_content_sha256):
        raise ValueError(
            "candidate checkpoint requires verified weight_content_sha256 "
            "for uniform_control manifest binding"
        )
    if not _is_sha256_hex(control_weight_content_sha256):
        raise ValueError(
            "control checkpoint requires verified weight_content_sha256 "
            "for uniform_control manifest binding"
        )
    if candidate_weight_content_sha256 == control_weight_content_sha256:
        raise ValueError(
            "candidate and control checkpoints have identical weight_content_sha256"
        )

    cand = (
        candidate_summary
        if candidate_summary is not None
        else _read_serving_manifest_summary(model_dir, where="candidate checkpoint")
    )
    ctrl = (
        control_summary
        if control_summary is not None
        else _read_serving_manifest_summary(control_model_dir, where="control checkpoint")
    )
    if cand["manifest_sha256"] == ctrl["manifest_sha256"]:
        raise ValueError(
            "candidate and control checkpoints have identical serving manifests"
        )
    if set(cand["tensor_bits"]) != set(ctrl["tensor_bits"]):
        raise ValueError(
            "candidate and control serving manifests cover different tensor sets"
        )
    if cand["tensor_shapes"] != ctrl["tensor_shapes"]:
        raise ValueError(
            "candidate and control serving manifests disagree on tensor data shapes"
        )
    if cand["shape_multiset"] != ctrl["shape_multiset"]:
        raise ValueError(
            "candidate and control serving manifests disagree on encoded role shape multiset"
        )
    if cand["total_bits"] != cand_bits:
        raise ValueError(
            f"candidate manifest wire bits {cand['total_bits']} != "
            f"block match.candidate_bits {cand_bits}"
        )
    if ctrl["total_bits"] != ctrl_bits:
        raise ValueError(
            f"control manifest wire bits {ctrl['total_bits']} != "
            f"block match.control_bits {ctrl_bits}"
        )
    cand_covered = cand.get("covered_source_params", cand["total_params"])
    ctrl_covered = ctrl.get("covered_source_params", ctrl["total_params"])
    if cand_covered != varying_params or ctrl_covered != varying_params:
        raise ValueError(
            f"manifest covered source params ({cand_covered} / {ctrl_covered}) "
            f"!= block match.varying_params {varying_params}"
        )

    rungs = ctrl["grid_rungs"]
    if len(rungs) != 1:
        formatted = sorted((str(g), str(q)) for g, q in rungs)
        raise ValueError(
            f"control checkpoint is NOT uniform: serving manifest contains "
            f"{len(rungs)} distinct (grid, q256) pairs ({formatted})"
        )
    control_grid, control_q256 = next(iter(rungs))
    if not isinstance(control_grid, str) or not control_grid.strip():
        raise ValueError(f"control checkpoint manifest has invalid grid {control_grid!r}")
    if _positive_int(control_q256) is None:
        raise ValueError(f"control checkpoint manifest has invalid q256 {control_q256!r}")
    control_grid = control_grid.strip()
    control_q256 = int(control_q256)

    if "control" in block:
        if control.get("grid") != control_grid:
            raise ValueError(
                f"control block grid {control.get('grid')!r} disagrees with "
                f"control manifest grid {control_grid!r}"
            )
        if _positive_int(control.get("q256")) != control_q256:
            raise ValueError(
                f"control block q256 {control.get('q256')!r} disagrees with "
                f"control manifest q256 {control_q256!r}"
            )
        if control.get("dominated_by") is not None:
            raise ValueError(
                f"the control sits on {control_grid} R{control_q256} while "
                f"R{control.get('dominated_by')} weighs no more on this plan's shapes — "
                "a handicapped uniform arm (tessera#43)"
            )

    dominated_by, dom_err = _check_uniform_control_dominance(
        control_grid,
        control_q256,
        ctrl["shape_multiset"],
        expected_control_bits=ctrl["total_bits"],
        require_available=True,
    )
    if dom_err is not None:
        raise ValueError(dom_err)
    if dominated_by is not None:
        raise ValueError(
            f"the control sits on {control_grid} R{control_q256} while "
            f"R{dominated_by} weighs no more on this plan's shapes — a "
            "handicapped uniform arm (tessera#43)"
        )
    ctrl_raw = ctrl.get("manifest_raw")
    if not isinstance(ctrl_raw, (bytes, bytearray)):
        raise ValueError("control manifest summary is missing raw bytes for binding")
    gz_bytes = _compress_manifest_gzip(bytes(ctrl_raw))
    gz_b64 = base64.b64encode(gz_bytes).decode("ascii")
    binding: dict[str, Any] = {
        "schema": UNIFORM_CONTROL_MANIFEST_BINDING_SCHEMA,
        "candidate_manifest_sha256": cand["manifest_sha256"],
        "control_manifest_sha256": ctrl["manifest_sha256"],
        "candidate_weight_content_sha256": str(candidate_weight_content_sha256),
        "control_weight_content_sha256": str(control_weight_content_sha256),
        "control_grid": control_grid,
        "control_q256": control_q256,
        "control_shape_multiset": ctrl["shape_multiset"],
        "control_dominated_by": dominated_by,
    }
    if len(gz_b64) <= INLINE_CONTROL_MANIFEST_B64_MAX_BYTES:
        binding["control_manifest_gzip_b64"] = gz_b64
        if sidecar_out is not None:
            sidecar_out.clear()
    else:
        if sidecar_out is None:
            raise ValueError(
                f"compressed control manifest ({len(gz_b64)} b64 bytes) exceeds "
                f"inline shipcard limit ({INLINE_CONTROL_MANIFEST_B64_MAX_BYTES} bytes); "
                f"pass sidecar_out to emit {UNIFORM_CONTROL_MANIFEST_SIDECAR}"
            )
        binding["control_manifest_sidecar"] = UNIFORM_CONTROL_MANIFEST_SIDECAR
        binding["control_manifest_gzip_sha256"] = bytes_sha256hex(gz_bytes)
        sidecar_out["filename"] = UNIFORM_CONTROL_MANIFEST_SIDECAR
        sidecar_out["bytes"] = gz_bytes
    return binding


def _uniform_control_grid_rung(control: Mapping[str, Any]) -> str | None:
    grid = control.get("grid")
    q256 = control.get("q256")
    if (
        isinstance(grid, str)
        and grid.strip()
        and isinstance(q256, int)
        and not isinstance(q256, bool)
    ):
        return f"{grid.strip()} R{q256}"
    return None


def _uniform_control_checkpoint(block: Mapping[str, Any]) -> str | None:
    checkpoint = block.get("control_checkpoint")
    if isinstance(checkpoint, str) and checkpoint.strip():
        return checkpoint.strip()
    return None


def uniform_control_detail(
    block: Any,
    *,
    candidate_kl: float | None = None,
    control_kl: float | None = None,
) -> str:
    """Synthesize authoritative detail for measured blocks from KLs and integer bits."""
    if not isinstance(block, Mapping):
        return "the control was built and priced; neither arm was served"
    verdict = block.get("verdict")
    verdict = verdict if isinstance(verdict, Mapping) else {}
    if verdict.get("measured") is not True:
        existing = verdict.get("detail")
        if isinstance(existing, str) and existing.strip():
            return existing
        return "the control was built and priced; neither arm was served"

    control, match, layout_error = parse_uniform_control_block(block)
    if layout_error is not None:
        return f"INVALID: {layout_error}"

    label = str(block.get("candidate_label") or "allocated").strip() or "allocated"
    grid_rung = _uniform_control_grid_rung(control)
    checkpoint = _uniform_control_checkpoint(block)
    if grid_rung is not None:
        target = f"the byte-matched uniform {grid_rung}"
    elif checkpoint is not None:
        target = f"the byte-matched uniform control ({checkpoint})"
    else:
        target = "the byte-matched uniform control"

    candidate = candidate_kl if candidate_kl is not None else _finite_float(verdict.get("candidate"))
    ctrl_kl = control_kl if control_kl is not None else _finite_float(verdict.get("control"))
    if candidate is None or candidate < 0 or ctrl_kl is None or ctrl_kl < 0:
        return f"{label}: measured verdict against {target}"

    ratio, ratio_status, beat = compute_kl_ratio(candidate, ctrl_kl)
    if ratio is not None:
        ratio_text = f"{ratio:.4g}x"
    else:
        ratio_text = ratio_status

    outcome = "BEAT" if beat else "DID NOT BEAT"

    slack_suffix = ""
    derived = _byte_match_integers(match)
    if derived is not None:
        _cand_bits, _ctrl_bits, _slack_bits, relative, fatter = derived
        slack_ppm_text = _format_fraction_fixed(relative * 1_000_000, 1)
        if fatter in ("control", "candidate"):
            slack_suffix = f"; {slack_ppm_text} ppm ({fatter} arm fatter)"
        else:
            slack_suffix = f"; {slack_ppm_text} ppm (exact byte match)"

    return (
        f"{label} {candidate:.6g} against {target} {ctrl_kl:.6g} "
        f"({ratio_text}) — {outcome} control{slack_suffix}"
    )


def _check_verdict_ratio_fields(
    slot: str,
    verdict: Mapping[str, Any],
    *,
    eval_cand: float,
    eval_ctrl: float,
    ratio: float | None,
    ratio_status: str,
    rep_ratio: float | None,
    rep_status: str,
) -> list[str]:
    problems: list[str] = []
    carried_status = verdict.get("candidate_over_control_status")
    if ratio_status == "finite":
        if carried_status is not None and carried_status != "finite":
            problems.append(
                f"{slot}: candidate_over_control_status={carried_status!r} but "
                f"{eval_cand!r} / {eval_ctrl!r} = {ratio!r} is finite"
            )
        reported_ratio = _finite_float(verdict.get("candidate_over_control"))
        if (
            reported_ratio is None
            or ratio is None
            or not _close(reported_ratio, ratio)
            or (rep_ratio is not None and not _close(reported_ratio, rep_ratio))
        ):
            problems.append(
                f"{slot}: candidate_over_control="
                f"{verdict.get('candidate_over_control')!r} but "
                f"{eval_cand!r} / {eval_ctrl!r} = {ratio!r}"
            )
    else:
        if carried_status != ratio_status or rep_status != ratio_status:
            problems.append(
                f"{slot}: candidate_over_control_status={carried_status!r} "
                f"(reported status {rep_status!r}) != {ratio_status!r} for "
                f"{eval_cand!r} / {eval_ctrl!r}"
            )
        if verdict.get("candidate_over_control") is not None:
            problems.append(
                f"{slot}: candidate_over_control={verdict.get('candidate_over_control')!r} "
                f"must be null for {ratio_status!r} quotient ({eval_cand!r} / {eval_ctrl!r})"
            )
    return problems


def _replay_uniform_control_core(
    slot: str,
    record: Mapping[str, Any],
    *,
    card: Mapping[str, Any],
    model_dir: str | os.PathLike | None = None,
    checkpoint_snapshot: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Replay every non-loss validity invariant of ``uniform_control``."""
    problems: list[str] = []
    block = record.get("uniform_control")
    schemas = uniform_control_schemas()
    if not isinstance(block, Mapping):
        return {
            "problems": [
                f"{slot}: carries no uniform_control block "
                f"(the rate-axis producer's control block, schema "
                f"{_schema_names(schemas)}), so there is nothing to replay"
            ],
            "measured": False,
            "fatal": True,
        }
    if block.get("schema") not in schemas:
        return {
            "problems": [
                f"{slot}: block schema {block.get('schema')!r} != "
                f"{_schema_names(schemas)}"
            ],
            "measured": False,
            "fatal": True,
        }

    control, match, layout_error = parse_uniform_control_block(block)
    if layout_error is not None:
        problems.append(f"{slot}: {layout_error}")
        byte_matched = False
    else:
        byte_problems, byte_matched = _replay_byte_match(slot, match)
        problems.extend(byte_problems)

    dominated = control.get("dominated_by")
    if dominated is not None:
        problems.append(
            f"{slot}: the control sits on R{control.get('q256')} while "
            f"R{dominated} weighs no more on this plan's shapes — a "
            "handicapped uniform arm. Beating a rung the allocator should not "
            "have been offered either is not beating the control "
            "(tessera#43)."
        )

    verdict = block.get("verdict")
    if not isinstance(verdict, Mapping):
        return {
            "problems": problems + [f"{slot}: the block carries no verdict"],
            "measured": False,
            "fatal": True,
        }
    if verdict.get("metric") != "kl_vs_bf16":
        problems.append(
            f"{slot}: verdict metric {verdict.get('metric')!r} — this gate is "
            "on the serving metric, exact full-vocab vLLM KL-vs-BF16 "
            "('kl_vs_bf16'), and on nothing else"
        )
    raw_measured = verdict.get("measured")
    if type(raw_measured) is not bool:
        return {
            "problems": problems + [
                f"{slot}: verdict.measured must be a JSON boolean, got {raw_measured!r}"
            ],
            "measured": False,
            "fatal": True,
        }
    if raw_measured is not True:
        return {
            "problems": problems + [
                f"{slot}: the uniform control was built and priced but never "
                f"SERVED ({verdict.get('detail') or 'no detail'}). Missing is not "
                "passing: serve the control checkpoint on the same corpus that "
                "produced this card's gold.kl and fill the verdict, or the "
                "allocation's claim to be worth allocating is untested."
            ],
            "measured": False,
            "fatal": True,
        }

    report_layout = layout_error is None and is_verify_report_block(block)
    if report_layout:
        for ckpt_key in ("candidate_checkpoint", "control_checkpoint"):
            val = block.get(ckpt_key)
            if not isinstance(val, str) or not val.strip():
                problems.append(
                    f"{slot}: verify --report block is missing {ckpt_key}"
                )

    if layout_error is None:
        raw_binding = record.get("manifest_binding")
        binding_problems, ctrl_replayed = _validate_manifest_binding(
            slot,
            raw_binding,
            match,
            checkpoint_snapshot=checkpoint_snapshot,
            model_dir=model_dir,
        )
        problems.extend(binding_problems)
        if not binding_problems and isinstance(raw_binding, Mapping) and ctrl_replayed is not None:
            binding = raw_binding
            replayed_grid = ctrl_replayed["control_grid"]
            replayed_q256 = ctrl_replayed["control_q256"]
            if "control" in block:
                if control.get("grid") != replayed_grid:
                    problems.append(
                        f"{slot}: control.grid={control.get('grid')!r} disagrees with "
                        f"authenticated control manifest grid {replayed_grid!r}"
                    )
                if _positive_int(control.get("q256")) != replayed_q256:
                    problems.append(
                        f"{slot}: control.q256={control.get('q256')!r} disagrees with "
                        f"authenticated control manifest q256 {replayed_q256!r}"
                    )
            arm = record.get("control_arm")
            if isinstance(arm, Mapping):
                _arm_sha, arm_weight_sha, arm_manifest_sha, arm_bind_err = extract_receipt_checkpoint_binding(arm)
                if arm_bind_err is not None:
                    problems.append(f"{slot}: control arm: {arm_bind_err}")
                else:
                    if arm_manifest_sha is None:
                        problems.append(
                            f"{slot}: control arm carries no tessera_serving_manifest_sha256 "
                            "to authenticate manifest_binding.control_manifest_sha256"
                        )
                    elif arm_manifest_sha != binding["control_manifest_sha256"]:
                        problems.append(
                            f"{slot}: control arm tessera_serving_manifest_sha256 "
                            f"{arm_manifest_sha[:12]} != bound "
                            f"{binding['control_manifest_sha256'][:12]}"
                        )
                    if arm_weight_sha is None:
                        problems.append(
                            f"{slot}: control arm carries no weight_content_sha256 "
                            "to authenticate manifest_binding.control_weight_content_sha256"
                        )
                    elif arm_weight_sha != binding["control_weight_content_sha256"]:
                        problems.append(
                            f"{slot}: control arm weight_content_sha256 "
                            f"{arm_weight_sha[:12]} != bound "
                            f"{binding['control_weight_content_sha256'][:12]}"
                        )
            gold = (card.get("slots") or {}).get("gold.kl")
            if isinstance(gold, Mapping):
                _gold_sha, gold_weight_sha, gold_manifest_sha, gold_bind_err = extract_receipt_checkpoint_binding(gold)
                if gold_bind_err is not None:
                    problems.append(f"{slot}: gold.kl: {gold_bind_err}")
                else:
                    if gold_manifest_sha is None:
                        problems.append(
                            f"{slot}: gold.kl carries no tessera_serving_manifest_sha256 "
                            "to authenticate manifest_binding.candidate_manifest_sha256"
                        )
                    elif gold_manifest_sha != binding["candidate_manifest_sha256"]:
                        problems.append(
                            f"{slot}: gold.kl tessera_serving_manifest_sha256 "
                            f"{gold_manifest_sha[:12]} != bound "
                            f"{binding['candidate_manifest_sha256'][:12]}"
                        )
                    if gold_weight_sha is None:
                        problems.append(
                            f"{slot}: gold.kl carries no weight_content_sha256 "
                            "to authenticate manifest_binding.candidate_weight_content_sha256"
                        )
                    elif gold_weight_sha != binding["candidate_weight_content_sha256"]:
                        problems.append(
                            f"{slot}: gold.kl weight_content_sha256 "
                            f"{gold_weight_sha[:12]} != bound "
                            f"{binding['candidate_weight_content_sha256'][:12]}"
                        )
            dom, dom_err = _check_uniform_control_dominance(
                replayed_grid,
                replayed_q256,
                ctrl_replayed["shape_multiset"],
                expected_control_bits=ctrl_replayed["total_bits"],
                require_available=True,
            )
            if dom_err is not None:
                problems.append(f"{slot}: {dom_err}")
            elif dom is not None:
                problems.append(
                    f"{slot}: the control sits on {replayed_grid} "
                    f"R{replayed_q256} while R{dom} weighs no more "
                    "on this plan's shapes — a handicapped uniform arm. "
                    "Beating a rung the allocator should not have been offered "
                    "either is not beating the control (tessera#43)."
                )
            if checkpoint_snapshot is not None or model_dir is not None:
                cand = None
                cand_wsha = None
                if checkpoint_snapshot is not None:
                    cand = checkpoint_snapshot.get("manifest_summary")
                    cand_wsha = checkpoint_snapshot.get("weight_content_sha256")
                    if cand is None:
                        parse_err = checkpoint_snapshot.get("manifest_parse_error")
                        problems.append(
                            f"{slot}: {parse_err}"
                            if parse_err
                            else (
                                f"{slot}: candidate checkpoint carries no "
                                f"{TESSERA_SERVING_MANIFEST_FILENAME}"
                            )
                        )
                elif model_dir is not None:
                    try:
                        cand = _read_serving_manifest_summary(
                            model_dir, where="candidate checkpoint"
                        )
                    except ValueError as exc:
                        problems.append(f"{slot}: {exc}")
                if cand_wsha is not None and cand_wsha != binding["candidate_weight_content_sha256"]:
                    problems.append(
                        f"{slot}: candidate weight_content_sha256 "
                        f"{str(cand_wsha)[:12]} != bound "
                        f"{binding['candidate_weight_content_sha256'][:12]}"
                    )
                elif checkpoint_snapshot is not None and cand_wsha is None:
                    problems.append(
                        f"{slot}: candidate checkpoint carries no verified weight files"
                    )
                if isinstance(cand, Mapping):
                    if cand["manifest_sha256"] != binding["candidate_manifest_sha256"]:
                        problems.append(
                            f"{slot}: candidate serving manifest SHA-256 "
                            f"{cand['manifest_sha256'][:12]} != bound "
                            f"{binding['candidate_manifest_sha256'][:12]}"
                        )
                    cand_bits = (
                        _positive_int(match.get("candidate_bits"))
                        if isinstance(match, Mapping)
                        else None
                    )
                    varying = (
                        _positive_int(match.get("varying_params"))
                        if isinstance(match, Mapping)
                        else None
                    )
                    if cand_bits is not None and cand["total_bits"] != cand_bits:
                        problems.append(
                            f"{slot}: candidate manifest wire bits "
                            f"{cand['total_bits']} != match.candidate_bits {cand_bits}"
                        )
                    cand_covered = cand.get("covered_source_params", cand["total_params"])
                    if varying is not None and cand_covered != varying:
                        problems.append(
                            f"{slot}: candidate manifest covered source params "
                            f"{cand_covered} != match.varying_params {varying}"
                        )
                    if set(cand["tensor_bits"]) != set(ctrl_replayed["tensor_bits"]):
                        problems.append(
                            f"{slot}: candidate manifest tensor set disagrees with "
                            "authenticated control manifest"
                        )
                    if cand["tensor_shapes"] != ctrl_replayed["tensor_shapes"]:
                        problems.append(
                            f"{slot}: candidate manifest data shapes disagree with "
                            "authenticated control manifest"
                        )
                    if cand["shape_multiset"] != ctrl_replayed["shape_multiset"]:
                        problems.append(
                            f"{slot}: candidate manifest shape multiset disagrees "
                            "with authenticated control manifest"
                        )

    candidate = _finite_float(verdict.get("candidate"))
    control_kl = _finite_float(verdict.get("control"))
    if candidate is None or candidate < 0 or control_kl is None or control_kl < 0:
        return {
            "problems": problems + [
                f"{slot}: verdict needs finite non-negative candidate and control KLs; "
                f"got {verdict.get('candidate')!r} and {verdict.get('control')!r}"
            ],
            "measured": True,
            "fatal": True,
        }
    rep_ratio, rep_status, rep_beat = compute_kl_ratio(candidate, control_kl)

    problems.extend(
        _replay_candidate_gold_kl(
            slot, card, model_dir=model_dir, checkpoint_snapshot=checkpoint_snapshot
        )
    )
    problems.extend(_replay_control_arms(slot, record, verdict, card=card))

    gold_value, arm_value = gold_arm_kls(record, card)
    authoritative = (
        gold_value is not None
        and gold_value >= 0
        and arm_value is not None
        and arm_value >= 0
    )
    if authoritative:
        assert gold_value is not None and arm_value is not None
        ratio, ratio_status, beat = compute_kl_ratio(gold_value, arm_value)
        if rep_beat is not beat:
            problems.append(
                f"{slot}: verdict KLs ({candidate!r} vs {control_kl!r}) disagree "
                f"with authoritative gold KL outcome ({gold_value!r} vs {arm_value!r})"
            )
        eval_cand, eval_ctrl = gold_value, arm_value
    else:
        ratio, ratio_status, beat = rep_ratio, rep_status, rep_beat
        eval_cand, eval_ctrl = candidate, control_kl

    problems.extend(
        _check_verdict_ratio_fields(
            slot,
            verdict,
            eval_cand=eval_cand,
            eval_ctrl=eval_ctrl,
            ratio=ratio,
            ratio_status=ratio_status,
            rep_ratio=rep_ratio,
            rep_status=rep_status,
        )
    )
    raw_beat = verdict.get("beat_control")
    if raw_beat is not None and (type(raw_beat) is not bool or raw_beat is not beat):
        problems.append(
            f"{slot}: the block claims beat_control="
            f"{raw_beat!r} but its own two KLs replay to "
            f"{beat}"
        )
    if record.get("passed") is not beat:
        problems.append(
            f"{slot}: record says passed={record.get('passed')!r} while its "
            f"own KLs say the candidate {'beat' if beat else 'did NOT beat'} "
            "the control"
        )
    return {
        "problems": problems,
        "measured": True,
        "fatal": False,
        "beat": beat,
        "ratio": ratio,
        "ratio_status": ratio_status,
        "byte_matched": byte_matched,
        "authoritative": authoritative,
        "eval_cand": eval_cand,
        "eval_ctrl": eval_ctrl,
        "control": control,
        "block": block,
    }


def replay_uniform_control_for_override(
    record: Mapping[str, Any],
    *,
    card: Mapping[str, Any],
    model_dir: str | os.PathLike | None = None,
    checkpoint_snapshot: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Public non-loss replay gate used by ``record_uniform_control_override``."""
    return _replay_uniform_control_core(
        UNIFORM_CONTROL_SLOT,
        record,
        card=card,
        model_dir=model_dir,
        checkpoint_snapshot=checkpoint_snapshot,
    )


def _verify_uniform_control_record(
    slot: str,
    record: Mapping[str, Any],
    *,
    card: Mapping[str, Any],
    model_dir: str | os.PathLike | None = None,
    checkpoint_snapshot: Mapping[str, Any] | None = None,
) -> list[str]:
    """Refuse an allocation that lost to spending the same bytes uniformly."""
    state = _replay_uniform_control_core(
        slot,
        record,
        card=card,
        model_dir=model_dir,
        checkpoint_snapshot=checkpoint_snapshot,
    )
    problems = list(state["problems"])
    if state["fatal"]:
        return problems
    if state["beat"]:
        return problems

    control = state["control"]
    block = state["block"]
    eval_cand = state["eval_cand"]
    eval_ctrl = state["eval_ctrl"]
    ratio = state["ratio"]
    ratio_status = state["ratio_status"]
    grid_rung = _uniform_control_grid_rung(control)
    checkpoint = _uniform_control_checkpoint(block)
    if grid_rung is not None:
        where = f" on {grid_rung}"
    elif checkpoint is not None:
        where = f" against {checkpoint}"
    else:
        where = ""
    ratio_phrase = f"{ratio:.4g}x worse" if ratio is not None else ratio_status
    losing = (
        f"{slot}: the allocation LOST to its byte-matched uniform control — "
        f"{eval_cand:.6g} against {eval_ctrl:.6g} KL-vs-BF16 at matched "
        f"bytes ({ratio_phrase}){where}. An allocation that cannot beat "
        "spending the same bytes at one rung has not earned its allocation "
        "and does not ship (prismaquant#117, tessera#1)."
    )
    override = record.get("override")
    if override is None:
        return problems + [losing]
    if problems or not state["byte_matched"] or not state["authoritative"]:
        return problems + [
            losing + " The override on this record does not apply: an "
            "override forgives a measured loss on a byte-matched control, and "
            "this record has unresolved problems above."
        ]
    ok, override_problems = _verify_uniform_control_override(
        slot,
        override,
        card=card,
        model_dir=model_dir,
        ratio=ratio,
        ratio_status=ratio_status,
    )
    if not ok:
        return problems + override_problems + [losing]
    return problems


def make_uniform_control_record(
    *,
    tool: str,
    model_sha: str | None,
    control_block: Mapping[str, Any],
    control_arm: Mapping[str, Any],
    gold_metric_key: str,
    git_commit: str | None = None,
    detail: str | None = None,
    manifest_binding: Mapping[str, Any] | None = None,
    gold_record: Mapping[str, Any] | None = None,
    sidecar_bytes: bytes | None = None,
    model_dir: str | os.PathLike | None = None,
    checkpoint_snapshot: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """One byte-matched-uniform-control verdict block.

    ``control_block`` is stored verbatim -- it is Tessera's accountant's
    output and this module does not import Tessera -- and every number in it
    is replayed by :func:`verify`.  ``control_arm`` is the gold-shaped record
    of the CONTROL checkpoint's own served KL, produced by the same tool that
    filled ``gold.kl`` on this artifact.
    """
    if gold_metric_key not in UNIFORM_CONTROL_METRIC_KEYS:
        raise ValueError(
            f"gold_metric_key must be one of {list(UNIFORM_CONTROL_METRIC_KEYS)}"
        )
    block = json.loads(json.dumps(dict(control_block)))
    schemas = uniform_control_schemas()
    if block.get("schema") not in schemas:
        raise ValueError(
            f"control block schema {block.get('schema')!r} != "
            f"{_schema_names(schemas)}"
        )
    control, match, layout_error = parse_uniform_control_block(block)
    if layout_error is not None:
        raise ValueError(layout_error)
    arm_copy = json.loads(json.dumps(dict(control_arm)))
    extra: dict[str, Any] = {
        "uniform_control": block,
        "control_arm": arm_copy,
    }

    raw_verdict = block.get("verdict")
    if not isinstance(raw_verdict, Mapping):
        raise ValueError("control block verdict must be an object")
    verdict = raw_verdict
    raw_measured = verdict.get("measured")
    if type(raw_measured) is not bool:
        raise ValueError(f"control block verdict.measured must be a JSON boolean, got {raw_measured!r}")
    eval_cand: float | None = None
    eval_ctrl: float | None = None
    if raw_measured is True:
        if verdict.get("metric") != "kl_vs_bf16":
            raise ValueError(
                f"measured uniform_control verdict metric {verdict.get('metric')!r} "
                "must be 'kl_vs_bf16'"
            )
        byte_problems, byte_matched = _replay_byte_match(UNIFORM_CONTROL_SLOT, match)
        if byte_problems or not byte_matched:
            raise ValueError(byte_problems[0] if byte_problems else "control block is not byte-matched")
        if is_verify_report_block(block):
            for ckpt_key in ("candidate_checkpoint", "control_checkpoint"):
                val = block.get(ckpt_key)
                if not isinstance(val, str) or not val.strip():
                    raise ValueError(f"verify --report block is missing {ckpt_key}")
        binding_problems, ctrl_replayed = _validate_manifest_binding(
            UNIFORM_CONTROL_SLOT,
            manifest_binding,
            match,
            checkpoint_snapshot=checkpoint_snapshot,
            model_dir=model_dir,
            sidecar_bytes=sidecar_bytes,
        )
        if binding_problems or ctrl_replayed is None:
            raise ValueError(binding_problems[0] if binding_problems else "invalid manifest_binding")
        assert isinstance(manifest_binding, Mapping)
        replayed_grid = ctrl_replayed["control_grid"]
        replayed_q256 = ctrl_replayed["control_q256"]
        if "control" in block:
            if control.get("grid") != replayed_grid:
                raise ValueError(
                    f"control block grid {control.get('grid')!r} != "
                    f"authenticated control manifest grid {replayed_grid!r}"
                )
            if _positive_int(control.get("q256")) != replayed_q256:
                raise ValueError(
                    f"control block q256 {control.get('q256')!r} != "
                    f"authenticated control manifest q256 {replayed_q256!r}"
                )
            if control.get("dominated_by") is not None:
                raise ValueError(
                    f"control sits on R{control.get('q256')} while "
                    f"R{control.get('dominated_by')} weighs no more — a handicapped uniform arm"
                )
        _arm_sha, arm_weight_sha, arm_manifest_sha, arm_bind_err = extract_receipt_checkpoint_binding(arm_copy)
        if arm_bind_err is not None:
            raise ValueError(f"control arm: {arm_bind_err}")
        if arm_manifest_sha is None:
            raise ValueError(
                "control arm carries no tessera_serving_manifest_sha256 "
                "to authenticate manifest_binding.control_manifest_sha256"
            )
        if arm_manifest_sha != manifest_binding["control_manifest_sha256"]:
            raise ValueError(
                f"control arm tessera_serving_manifest_sha256 {arm_manifest_sha[:12]} != "
                f"bound {manifest_binding['control_manifest_sha256'][:12]}"
            )
        if arm_weight_sha is None:
            raise ValueError(
                "control arm carries no weight_content_sha256 "
                "to authenticate manifest_binding.control_weight_content_sha256"
            )
        if arm_weight_sha != manifest_binding["control_weight_content_sha256"]:
            raise ValueError(
                f"control arm weight_content_sha256 {arm_weight_sha[:12]} != "
                f"bound {manifest_binding['control_weight_content_sha256'][:12]}"
            )
        extra["manifest_binding"] = json.loads(json.dumps(dict(manifest_binding)))

        candidate = _finite_float(verdict.get("candidate"))
        control_kl = _finite_float(verdict.get("control"))
        if candidate is None or candidate < 0 or control_kl is None or control_kl < 0:
            raise ValueError(
                "measured uniform_control verdict needs finite non-negative "
                f"candidate and control KLs; got {verdict.get('candidate')!r} "
                f"and {verdict.get('control')!r}"
            )
        rep_ratio, rep_status, rep_beat = compute_kl_ratio(candidate, control_kl)
        arm_metrics = arm_copy.get("metrics") if isinstance(arm_copy.get("metrics"), Mapping) else {}
        arm_kl = _finite_float(arm_metrics.get(gold_metric_key))
        if arm_kl is None or arm_kl < 0:
            raise ValueError(
                f"control arm carries no finite non-negative {gold_metric_key}"
            )
        if not _close(arm_kl, control_kl):
            raise ValueError(
                f"measured uniform_control verdict control {control_kl!r} != "
                f"control arm {gold_metric_key}={arm_kl!r}"
            )
        if gold_record is not None:
            if not isinstance(gold_record, Mapping):
                raise ValueError("card gold.kl record is malformed")
            gold_card_view = {"model_sha": model_sha, "slots": {"gold.kl": gold_record}}
            cand_gold_problems = _replay_candidate_gold_kl(
                UNIFORM_CONTROL_SLOT,
                gold_card_view,
                model_dir=model_dir,
                checkpoint_snapshot=checkpoint_snapshot,
            )
            if cand_gold_problems:
                raise ValueError(cand_gold_problems[0])
            _g_sha, g_wsha, g_msha, g_err = extract_receipt_checkpoint_binding(gold_record)
            if g_err is not None:
                raise ValueError(f"gold.kl: {g_err}")
            if g_msha is None or g_msha != manifest_binding["candidate_manifest_sha256"]:
                raise ValueError(
                    "gold.kl carries no matching tessera_serving_manifest_sha256 "
                    "for manifest_binding.candidate_manifest_sha256"
                )
            if g_wsha is None or g_wsha != manifest_binding["candidate_weight_content_sha256"]:
                raise ValueError(
                    "gold.kl carries no matching weight_content_sha256 "
                    "for manifest_binding.candidate_weight_content_sha256"
                )
            gold_metrics = gold_record.get("metrics") if isinstance(gold_record.get("metrics"), Mapping) else {}
            gold_kl = _finite_float(gold_metrics.get(gold_metric_key))
            if gold_kl is None or gold_kl < 0:
                raise ValueError(
                    f"card gold.kl carries no finite non-negative {gold_metric_key}"
                )
            if not _close(gold_kl, candidate):
                raise ValueError(
                    f"measured uniform_control verdict candidate {candidate!r} != "
                    f"card gold.kl {gold_metric_key}={gold_kl!r}"
                )
            ratio, ratio_status, beat = compute_kl_ratio(gold_kl, arm_kl)
            if rep_beat is not beat:
                raise ValueError(
                    f"measured uniform_control verdict KLs ({candidate!r} vs {control_kl!r}) "
                    f"contradict authoritative gold KL outcome ({gold_kl!r} vs {arm_kl!r})"
                )
            arm_problems = _replay_control_arms(
                UNIFORM_CONTROL_SLOT,
                {"metrics": {"gold_metric_key": gold_metric_key}, "control_arm": arm_copy},
                verdict,
                card=gold_card_view,
            )
            if arm_problems:
                raise ValueError(arm_problems[0])
            eval_cand, eval_ctrl = gold_kl, arm_kl
        else:
            ratio, ratio_status, beat = rep_ratio, rep_status, rep_beat
            eval_cand, eval_ctrl = candidate, control_kl

        ratio_problems = _check_verdict_ratio_fields(
            UNIFORM_CONTROL_SLOT,
            verdict,
            eval_cand=eval_cand,
            eval_ctrl=eval_ctrl,
            ratio=ratio,
            ratio_status=ratio_status,
            rep_ratio=rep_ratio,
            rep_status=rep_status,
        )
        if ratio_problems:
            raise ValueError(ratio_problems[0])
        raw_beat = verdict.get("beat_control")
        if raw_beat is not None and (type(raw_beat) is not bool or raw_beat is not beat):
            raise ValueError(
                f"measured uniform_control verdict beat_control={raw_beat!r} "
                f"disagrees with authoritative KLs ({eval_cand!r} vs {eval_ctrl!r})"
            )
    else:
        if manifest_binding is not None:
            extra["manifest_binding"] = json.loads(json.dumps(dict(manifest_binding)))
        beat = False
    if detail is None:
        detail = uniform_control_detail(
            block, candidate_kl=eval_cand, control_kl=eval_ctrl
        )
    return make_record(
        slot=UNIFORM_CONTROL_SLOT,
        tool=tool,
        passed=beat,
        model_sha=model_sha,
        metrics={"gold_metric_key": gold_metric_key},
        detail=detail,
        git_commit=git_commit,
        extra=extra,
    )


def make_route_sweep_record(
    *,
    tool: str,
    model_sha: str | None,
    sweeps: Sequence[tuple[str, Any]],
    expected_ranks: int,
    config_json: str,
    serve_fingerprint: str | None = None,
    git_commit: str | None = None,
) -> dict[str, Any]:
    """Close `route.sweep` from every rank's served route sweep (#631).

    Raises ``RouteSweepNotVerified`` when no usable observation exists and
    ``CompressedRouteSweepError`` when the observation disagrees with the
    price.  Neither produces a record, so the slot stays unfilled and
    publication refuses; only an agreeing verdict is written, and `verify`
    replays it from the carried bytes.
    """
    from copy import deepcopy

    from prismaquant import compressed_route_sweep_gate as gate

    try:
        config = json.loads(config_json)
    except ValueError as exc:
        raise gate.CompressedRouteSweepError(
            f"config.json is not JSON: {exc}") from exc
    verdict = gate.compare_route_sweeps(
        list(sweeps), expected_ranks=expected_ranks, config=config)
    if verdict["status"] == gate.NOT_VERIFIED:
        raise gate.RouteSweepNotVerified(verdict["detail"])
    if verdict["status"] != gate.AGREE:
        raise gate.CompressedRouteSweepError(verdict["detail"])
    carried = []
    for label, payload in sweeps:
        if isinstance(payload, (str, bytes)):
            payload = json.loads(payload)
        carried.append({"rank": label, "sweep": deepcopy(payload)})
    return make_record(
        slot=ROUTE_SWEEP_SLOT,
        tool=tool,
        passed=True,
        model_sha=model_sha,
        metrics={
            "n_sweeps": len(carried),
            "n_priced_modules": sum(verdict["histogram"].values()),
            "activation_contracts": verdict["histogram"],
        },
        detail=verdict["detail"],
        serve_fingerprint=serve_fingerprint,
        git_commit=git_commit,
        extra={
            "route_sweeps": carried,
            "expected_ranks": expected_ranks,
            "config_json": config_json,
            "sweep_verdict": verdict,
        },
    )


def _verify_route_sweep_record(
    slot: str,
    record: Mapping[str, Any],
    *,
    card: Mapping[str, Any] | None = None,
    model_dir: str | os.PathLike | None = None,
    checkpoint_snapshot: Mapping[str, Any] | None = None,
) -> list[str]:
    """Replay the served-vs-priced module comparison from the carried sweeps."""
    from prismaquant import compressed_route_sweep_gate as gate

    sweeps = record.get("route_sweeps")
    config_json = record.get("config_json")
    expected = record.get("expected_ranks")
    problems: list[str] = []
    if not isinstance(sweeps, list) or not sweeps or not all(
            isinstance(row, Mapping) and isinstance(row.get("rank"), str)
            for row in sweeps):
        problems.append(
            f"{slot}: record carries no route_sweeps; an absent observation is "
            "not a clean bill")
    if not isinstance(config_json, str) or not config_json:
        problems.append(f"{slot}: record carries no config_json to price against")
    if type(expected) is not int:
        problems.append(f"{slot}: record carries no expected_ranks")
    if problems:
        return problems
    if checkpoint_snapshot is not None:
        cfg_bytes = checkpoint_snapshot.get("config_bytes")
        if not isinstance(cfg_bytes, (bytes, bytearray)):
            return [f"{slot}: cannot read the artifact's config.json from checkpoint snapshot"]
        try:
            on_disk = bytes(cfg_bytes).decode("utf-8")
        except ValueError as exc:
            return [f"{slot}: cannot decode the artifact's config.json: {exc}"]
        if on_disk != config_json:
            problems.append(
                f"{slot}: carried config_json differs from the artifact's "
                "config.json; the sweeps were compared against another price")
    elif model_dir is not None:
        try:
            on_disk = (Path(model_dir) / "config.json").read_bytes().decode("utf-8")
        except (OSError, ValueError) as exc:
            return [f"{slot}: cannot read the artifact's config.json: {exc}"]
        if on_disk != config_json:
            problems.append(
                f"{slot}: carried config_json differs from the artifact's "
                "config.json; the sweeps were compared against another price")
    try:
        verdict = gate.compare_route_sweeps(
            [(row["rank"], json.dumps(row.get("sweep"))) for row in sweeps],
            expected_ranks=expected, config=json.loads(config_json))
    except (gate.CompressedRouteSweepError, ValueError) as exc:
        return problems + [f"{slot}: REFUSED on replay: {exc}"]
    if verdict["status"] != gate.AGREE:
        problems.append(f"{slot}: {verdict['detail']}")
    if record.get("passed") is not True:
        problems.append(f"{slot}: record carries passed={record.get('passed')!r}")
    if record.get("sweep_verdict") != verdict:
        problems.append(
            f"{slot}: carried sweep_verdict differs from the replay against "
            "the carried sweeps and the artifact's own config.json")
    return problems


def _checkpoint_digests_from_dir(
    model_dir: str | os.PathLike,
) -> tuple[str | None, str | None]:
    """Compute ``(weight_content_sha256, tessera_serving_manifest_sha256)`` via one open dir_fd."""
    from .digests import IncrementalSha256, bytes_sha256hex, canonical_json_sha256
    from .schemas import strict_json_loads

    root = Path(model_dir)
    dir_fd, _root_id = _open_dir_nofollow(root, where=str(root))
    try:
        manifest_sha: str | None = None
        try:
            raw_m, _m_sig = _read_regular_in_dir(
                dir_fd,
                TESSERA_SERVING_MANIFEST_FILENAME,
                max_bytes=_MANIFEST_MAX_BYTES,
                where=str(root),
            )
            manifest_sha = bytes_sha256hex(raw_m)
        except FileNotFoundError:
            manifest_sha = None

        entries = sorted(name for name in os.listdir(dir_fd) if isinstance(name, str))
        safetensors = [name for name in entries if name.endswith(".safetensors")]
        gguf = [] if safetensors else [name for name in entries if name.endswith(".gguf")]
        weight_names = safetensors or gguf
        if not weight_names:
            return None, manifest_sha

        verified_files: dict[str, dict[str, Any]] | None = None
        if safetensors:
            wmanifest: Mapping[str, Any] | None = None
            try:
                raw_wm, _sig = _read_regular_in_dir(
                    dir_fd,
                    "weight_content_manifest.json",
                    max_bytes=16 * 1024 * 1024,
                    where=str(root),
                )
                parsed_wm = strict_json_loads(
                    raw_wm.decode("utf-8"),
                    duplicate=lambda key: ValueError(f"{root}: duplicate JSON key {key!r}"),
                    constant=lambda val: ValueError(f"{root}: nonfinite JSON constant {val!r}"),
                )
                if isinstance(parsed_wm, Mapping):
                    wmanifest = parsed_wm
            except FileNotFoundError:
                try:
                    raw_qc, _sig = _read_regular_in_dir(
                        dir_fd,
                        "quant_config.json",
                        max_bytes=64 * 1024 * 1024,
                        where=str(root),
                    )
                    parsed_qc = strict_json_loads(
                        raw_qc.decode("utf-8"),
                        duplicate=lambda key: ValueError(f"{root}: duplicate JSON key {key!r}"),
                        constant=lambda val: ValueError(f"{root}: nonfinite JSON constant {val!r}"),
                    )
                    prov = parsed_qc.get("provenance") if isinstance(parsed_qc, Mapping) else None
                    if isinstance(prov, Mapping) and isinstance(prov.get("weight_content_manifest"), Mapping):
                        wmanifest = prov["weight_content_manifest"]
                except FileNotFoundError:
                    wmanifest = None
            if (
                isinstance(wmanifest, Mapping)
                and wmanifest.get("schema") == "prismaquant.weight_content_manifest/1"
                and wmanifest.get("algorithm") == "sha256"
                and isinstance(wmanifest.get("files"), Mapping)
                and sorted(wmanifest["files"]) == safetensors
            ):
                verified_files = {
                    name: {
                        "bytes": int(row["bytes"]),
                        "sha256": str(row["sha256"]),
                    }
                    for name, row in sorted(wmanifest["files"].items())
                    if isinstance(row, Mapping)
                    and _whole_int(row.get("bytes")) is not None
                    and _is_sha256_hex(row.get("sha256"))
                }
                if len(verified_files) != len(safetensors):
                    verified_files = None

        if verified_files is None:
            flags = (
                os.O_RDONLY
                | getattr(os, "O_CLOEXEC", 0)
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_NONBLOCK", 0)
            )
            hashed_files: dict[str, dict[str, Any]] = {}
            for name in weight_names:
                fd = os.open(name, flags, dir_fd=dir_fd)
                try:
                    st = os.fstat(fd)
                    if not stat.S_ISREG(st.st_mode):
                        raise ValueError(f"{root}: weight container {name!r} is not a regular file")
                    h = IncrementalSha256()
                    total = 0
                    while True:
                        chunk = os.read(fd, 1 << 20)
                        if not chunk:
                            break
                        h.update(chunk)
                        total += len(chunk)
                finally:
                    os.close(fd)
                hashed_files[name] = {"bytes": total, "sha256": h.hexdigest()}
            verified_files = hashed_files

        canonical = {
            "schema": "prismaquant.weight_content_manifest/1",
            "algorithm": "sha256",
            "files": verified_files,
        }
        return canonical_json_sha256(canonical, where=str(root)), manifest_sha
    finally:
        os.close(dir_fd)


def _gold_replay(slot, record, *, card=None, model_dir=None, checkpoint_snapshot=None):
    problems = verify_gold_record(slot, record)
    problems.extend(_no_spec_decode_problems(slot, record))
    rec_sha, rec_weight_sha, rec_manifest_sha, bind_err = extract_receipt_checkpoint_binding(record)
    if bind_err is not None:
        problems.append(f"{slot}: {bind_err}")
    elif isinstance(checkpoint_snapshot, Mapping):
        snap_weight_sha = checkpoint_snapshot.get("weight_content_sha256")
        snap_manifest_sha = checkpoint_snapshot.get("manifest_sha256")
        if snap_manifest_sha is None and isinstance(checkpoint_snapshot.get("manifest_summary"), Mapping):
            snap_manifest_sha = checkpoint_snapshot["manifest_summary"].get("manifest_sha256")
        producer_sourced = "record_path" in record or "measurement_schema" in record
        if rec_weight_sha is not None:
            if snap_weight_sha is None or rec_weight_sha != snap_weight_sha:
                problems.append(
                    f"{slot}: weight_content_sha256 {rec_weight_sha[:12]} != "
                    f"artifact {str(snap_weight_sha)[:12]}"
                )
        elif producer_sourced and snap_weight_sha is not None:
            problems.append(
                f"{slot}: missing producer-bound weight_content_sha256 for weighted checkpoint"
            )
        if rec_manifest_sha is not None:
            if snap_manifest_sha is None or rec_manifest_sha != snap_manifest_sha:
                problems.append(
                    f"{slot}: tessera_serving_manifest_sha256 {rec_manifest_sha[:12]} != "
                    f"artifact {str(snap_manifest_sha)[:12]}"
                )
        elif producer_sourced and snap_manifest_sha is not None:
            problems.append(
                f"{slot}: missing producer-bound tessera_serving_manifest_sha256 for Tessera checkpoint"
            )
    return problems


def _native_replay(slot, record, **context):
    return _verify_native_export_record(
        slot,
        record,
        model_dir=context.get("model_dir"),
        checkpoint_snapshot=context.get("checkpoint_snapshot"),
    )


def _ship_gate_replay(slot, record, **context):
    return _verify_ship_gate_record(slot, record)


@dataclass(frozen=True)
class ShipSlot:
    name: str
    policy: Callable
    owns_pass: bool = False
    accepts_snapshot: bool = False

    def make(self, *, tool, passed, model_sha, metrics=None, detail="",
             spec_decode_detected=None, serve_fingerprint=None, git_commit=None, extra=None):
        record = {"slot": self.name, "tool": tool,
                  "filled_at": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime()),
                  "passed": bool(passed), "model_sha": model_sha,
                  "spec_decode_detected": spec_decode_detected,
                  "serve_fingerprint": serve_fingerprint, "git_commit": git_commit,
                  "detail": detail, "metrics": dict(metrics or {})}
        if extra:
            record.update(dict(extra))
        return record

    def replay(self, record, *, card=None, model_dir=None, checkpoint_snapshot=None):
        problems = []
        if not self.owns_pass and record.get("passed") is not True:
            problems.append(f"{self.name}: FAILED — {record.get('detail') or 'no detail'}")
        if self.accepts_snapshot:
            return problems + self.policy(
                self.name, record, card=card, model_dir=model_dir,
                checkpoint_snapshot=checkpoint_snapshot,
            )
        return problems + self.policy(self.name, record, card=card, model_dir=model_dir)

    def preflight(self, record, *, card=None, model_dir=None, checkpoint_snapshot=None):
        return self.replay(
            record, card=card, model_dir=model_dir, checkpoint_snapshot=checkpoint_snapshot
        )


_BASE_SLOTS = {
    **{name: ShipSlot(name, _native_replay, accepts_snapshot=True) for name in REQUIRED_SLOTS if name.startswith("native_export.")},
    **{name: ShipSlot(name, _gold_replay, accepts_snapshot=True) for name in GOLD_SLOTS},
    "ship_gate": ShipSlot("ship_gate", _ship_gate_replay),
    UNIFORM_CONTROL_SLOT: ShipSlot(UNIFORM_CONTROL_SLOT, _verify_uniform_control_record,
                                   owns_pass=True, accepts_snapshot=True),
}

#: The replays core itself owns for lane-declared slots, keyed by slot name.
#: ``route.sweep`` is here because the compressed-tensors lane is data only
#: and its sweep gate is a core module.  A lane with a plugin registers its
#: slots' replays there instead (``shipcard_slot_verifiers``, decoupling step
#: 6, PQ #1553), and :func:`lane_slot_verifiers` is the merged view every
#: check reads.  The slot's vocabulary membership is derived from the lane's
#: own spec (:func:`lane_scoped_slots`); a derived slot with no replay in the
#: merged view is REFUSED wherever it is declared, filled, or verified
#: (RobTand/prismaquant#162).
#:
#: Core entries replay after the generic ``passed`` check. A plugin's replays
#: own the slot's whole verdict (``owns_pass``), so :meth:`ShipSlot.replay`
#: skips that check for them.
CORE_LANE_SLOTS = {
    ROUTE_SWEEP_SLOT: ShipSlot(
        ROUTE_SWEEP_SLOT, _verify_route_sweep_record, accepts_snapshot=True
    )
}


def ship_slot_registry():
    from .lane_spec import lane_hooks
    found = {**_BASE_SLOTS, **CORE_LANE_SLOTS}
    owners = {name: "shipcard" for name in found}
    for lane, hook in lane_hooks("shipcard_slot_verifiers"):
        for name, replay in dict(hook()).items():
            if name in owners:
                raise KeyError(f"shipcard slot {name!r} has two replays, from "
                               f"{owners[name]!r} and lane {lane!r}; one slot has one verifier")
            owners[name] = lane
            found[name] = ShipSlot(name, replay, owns_pass=True)
    return found


def ship_slot(slot):
    registry = ship_slot_registry()
    try:
        return registry[slot]
    except KeyError:
        raise KeyError(f"unknown shipcard slot {slot!r}; known: {sorted(registry)}") from None


def make_record(*, slot, **fields):
    return ship_slot(slot).make(**fields)


class GoldSpecDecodeRefusal(ValueError):
    """A gold number whose serve did not report ``spec_decode_detected: false``."""


@dataclass(frozen=True)
class GoldRecordDraft:
    record: dict
    primary: object
    structurally_valid: bool
    problems: tuple[str, ...]


def infer_gold_tool(
    payload: Mapping[str, Any],
    *,
    tool: str | None,
    record_path: str | os.PathLike,
) -> str:
    """Resolve measurement tool identity without coupling to the JSON filename."""
    if isinstance(tool, str) and tool.strip():
        return tool
    serve_manifest = payload.get("serve_manifest")
    extra = serve_manifest.get("extra") if isinstance(serve_manifest, Mapping) else None
    producer = extra.get("producer_identity") if isinstance(extra, Mapping) else None
    gold_producer = payload.get("gold_producer_identity")
    for candidate in (
        producer.get("measurement_tool") if isinstance(producer, Mapping) else None,
        extra.get("measurement_tool") if isinstance(extra, Mapping) else None,
        gold_producer.get("measurement_tool") if isinstance(gold_producer, Mapping) else None,
        payload.get("measurement_tool"),
    ):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return f"record:{Path(record_path).name}"


def make_gold_record(payload, *, slot, model_sha, record_path, model_dir=None,
                     checkpoint_snapshot=None, tool=None, detail=None,
                     passed=None, allow_spec_decode=False):
    """Prepare a gold payload for CLI or configured-gate attachment.

    Under ``--speculative-config`` vLLM routes echo+logprobs through the draft
    model, so a gold number is the artifact's only when its serve reported
    ``spec_decode_detected: false`` (§7.5). True, unknown or malformed is
    refused here unless the caller explicitly records it anyway
    (``allow_spec_decode``); publication replay still refuses such a record.
    """
    spec_problems = _no_spec_decode_problems(f"{slot}: {record_path}", payload)
    if spec_problems and not allow_spec_decode:
        raise GoldSpecDecodeRefusal(spec_problems[0])

    rec_sha, rec_weight_sha, rec_manifest_sha, rec_bind_err = extract_receipt_checkpoint_binding(payload)
    if rec_bind_err is not None:
        raise ValueError(f"{slot}: {rec_bind_err}")
    if (rec_weight_sha is not None or rec_manifest_sha is not None) and rec_sha is None:
        raise ValueError(
            f"{slot}: record carries partial checkpoint digest(s) without model_sha"
        )
    target_sha = (
        checkpoint_snapshot.get("model_sha")
        if isinstance(checkpoint_snapshot, Mapping) and checkpoint_snapshot.get("model_sha")
        else model_sha
    )
    snap_weight_sha: str | None = None
    snap_manifest_sha: str | None = None
    if isinstance(checkpoint_snapshot, Mapping):
        snap_weight_sha = checkpoint_snapshot.get("weight_content_sha256")
        snap_manifest = checkpoint_snapshot.get("manifest_summary")
        snap_manifest_sha = checkpoint_snapshot.get("manifest_sha256") or (
            snap_manifest.get("manifest_sha256")
            if isinstance(snap_manifest, Mapping)
            else None
        )
    elif model_dir is not None:
        snap_weight_sha, snap_manifest_sha = _checkpoint_digests_from_dir(model_dir)

    if rec_sha is not None:
        if target_sha is not None and rec_sha != target_sha:
            raise ValueError(
                f"{slot}: record model_sha {rec_sha[:12]} != target artifact {str(target_sha)[:12]}"
            )
    elif model_dir is not None:
        measured = payload.get("model")
        if (
            not isinstance(measured, str)
            or not measured.strip()
            or Path(measured).resolve() != Path(model_dir).resolve()
        ):
            raise ValueError(
                f"{slot}: record 'model' {measured!r} does not match target artifact "
                f"{str(model_dir)!r} and carries no matching cryptographic model_sha"
            )
    if rec_weight_sha is not None:
        if snap_weight_sha is None or rec_weight_sha != snap_weight_sha:
            raise ValueError(
                f"{slot}: record weight_content_sha256 {rec_weight_sha[:12]} != "
                f"target artifact {str(snap_weight_sha)[:12]}"
            )
    if rec_manifest_sha is not None:
        if snap_manifest_sha is None or rec_manifest_sha != snap_manifest_sha:
            raise ValueError(
                f"{slot}: record tessera_serving_manifest_sha256 {rec_manifest_sha[:12]} != "
                f"target manifest {str(snap_manifest_sha)[:12]}"
            )

    primary = next(
        (
            val
            for key in GOLD_PRIMARY_METRICS[slot]
            if key in payload and (val := _finite_float(payload[key])) is not None
        ),
        None,
    )
    if slot == "gold.kl":
        count_ok = any(isinstance(payload.get(key), int)
                       and not isinstance(payload.get(key), bool)
                       and payload.get(key, 0) > 0 for key in ("n_positions", "n_samples"))
    else:
        count_ok = (isinstance(payload.get("n_tokens_scored"), int)
                    and not isinstance(payload.get("n_tokens_scored"), bool)
                    and payload.get("n_tokens_scored", 0) > 0)
    fingerprint = payload.get("serve_fingerprint")
    commit = payload.get("git_commit") or (payload.get("git") or {}).get("commit")
    valid = (primary is not None and primary >= 0 and count_ok
             and isinstance(fingerprint, str) and len(fingerprint) == 64
             and all(c in "0123456789abcdef" for c in fingerprint)
             and isinstance(commit, str) and len(commit) in {40, 64}
             and all(c in "0123456789abcdef" for c in commit))

    needs_crypto = model_dir is not None or isinstance(checkpoint_snapshot, Mapping)
    missing_crypto: list[str] = []
    if needs_crypto:
        if rec_sha is None:
            missing_crypto.append("model_sha")
        if snap_weight_sha is not None and rec_weight_sha is None:
            missing_crypto.append("weight_content_sha256")
        if snap_manifest_sha is not None and rec_manifest_sha is None:
            missing_crypto.append("tessera_serving_manifest_sha256")
    if missing_crypto:
        if passed is True or (passed is None and valid and not spec_problems):
            raise ValueError(
                f"{slot}: refusing path-only gold receipt without producer-bound "
                f"cryptographic checkpoint identity (missing {', '.join(missing_crypto)}); "
                "re-measure with a producer that stamps checkpoint digests"
            )
        valid = False

    carried = {key: payload[key] for key in CARRIED_METRIC_KEYS if key in payload}
    if rec_weight_sha is not None:
        carried.setdefault("weight_content_sha256", rec_weight_sha)
    if rec_manifest_sha is not None:
        carried.setdefault("tessera_serving_manifest_sha256", rec_manifest_sha)
    if "calibration_contract_sha256" not in carried:
        te = payload.get("teacher_evidence")
        if isinstance(te, Mapping) and _is_sha256_hex(te.get("calibration_contract_sha256")):
            carried["calibration_contract_sha256"] = te["calibration_contract_sha256"]
    if "corpus_sha256" not in carried:
        for container in (payload.get("corpus"), payload.get("calibration_contract")):
            if isinstance(container, Mapping) and _is_sha256_hex(container.get("corpus_sha256")):
                carried["corpus_sha256"] = container["corpus_sha256"]
                break
    effective_passed = False if missing_crypto else (valid if passed is None else passed)
    record = ship_slot(slot).make(
        tool=infer_gold_tool(payload, tool=tool, record_path=record_path),
        passed=effective_passed, model_sha=model_sha,
        metrics=carried,
        detail=detail or f"from {record_path}",
        spec_decode_detected=payload.get("spec_decode_detected"),
        serve_fingerprint=fingerprint, git_commit=commit,
        extra={"record_path": str(Path(record_path).resolve()),
               "measured_model": payload.get("model")})
    effective_snapshot = checkpoint_snapshot
    if effective_snapshot is None and model_dir is not None:
        effective_snapshot = {
            "model_sha": target_sha,
            "weight_content_sha256": snap_weight_sha,
            "manifest_sha256": snap_manifest_sha,
        }
    problems = (
        _gold_replay(slot, record, model_dir=model_dir, checkpoint_snapshot=effective_snapshot)
        if valid
        else []
    )
    return GoldRecordDraft(record, primary, valid, tuple(problems))


def lane_slot_verifiers():
    return {name: adapter.policy for name, adapter in ship_slot_registry().items()
            if name not in _BASE_SLOTS}
