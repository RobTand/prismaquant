#!/usr/bin/env python3
"""Gold-lane KL and direct PPL against a **served** artifact, over HTTP.

`tools/measure_vllm_full_kl.py` and `tools/measure_vllm_wikitext_ppl.py` are
the DSv4-Flash lane's gold tools: they construct an in-process `LLM`.  They
were written under a closed per-lane runtime contract (the Gridbook lane's,
retired 2026-09-02 -- archive/gridbook_lane_2026-09-02/), which no other model
could satisfy, so every other lane measured its gold numbers with ad-hoc
run-local scripts that emitted a bare metric and none of the identity a ship
record binds -- no serve fingerprint, no producer commit, no spec-decode
state, no workload contract.  That is the gap this fills: the same discipline
for artifacts served the ordinary way, through
`vllm serve` + `/v1/completions`.

Three subcommands, because KL needs two serves and PPL needs one:

    dump  --base-url ... --artifact-dir ... --out arm.json
    kl    --teacher bf16.json --student quant.json --out gold_kl.json
    ppl   --base-url ... --artifact-dir ... --out gold_ppl.json

`kl` and `ppl` write records `python -m prismaquant.shipcard_cli fill` accepts
directly.

**Why the numbers are trustworthy, and where they are not.**

*Serve identity.*  The 64-hex `serve_fingerprint` is not computed here: it is
read from the `serve_manifest.json` that `tools/serve_fingerprint.py write`
produced from INSIDE the serving container (`scripts/lib/serve_manifest.sh`).
The measuring client cannot see the server's address space, which is exactly
why loading a CUDA extension could move the same artifact's conf-KL by +-17%
invisibly (ARCHITECTURE.md 7.4).  This tool checks the manifest describes the
server it is about to talk to -- same served model name, same artifact, no
speculative config -- and refuses otherwise.

*Producer identity.*  `serve_fingerprint.gold_producer_identity` binds the
number to a clean PrismaQuant tree and hashes this file's own bytes.  A gold
measurement from a dirty checkout is refused, not warned about.

*Spec decode.*  Refused from `/metrics` before any request, because with
`--speculative-config` serving, `/v1/completions` logprobs are the DRAFT
model's NLL and the number would silently describe a different network.

*Truncation.*  A served endpoint returns top-K prompt logprobs, never the full
vocabulary, so the KL here is a top-K KL with a declared tail -- NOT the exact
full-vocab KL of metric authority #1.  It is reported honestly as such: every
record carries `prompt_top_k`, the recomputed teacher coverage
(`topk_coverage_mean` / `topk_coverage_min`), and the tail model used for
student probabilities the endpoint did not tabulate.  Two consequences worth
stating plainly:

  * `kl_mean` over ALL positions is floor-inflated wherever the teacher's mass
    is spread past K.  `kl_confident_mean`, restricted to positions where the
    teacher's top-1 probability exceeds 0.5, is the clean number -- there the
    top-K genuinely covers the distribution.  Both ship; the confident one is
    the one to quote.
  * Serving with a larger `--max-logprobs` narrows the gap.  K is recorded so
    two numbers taken at different K are never silently compared.

PPL has no such caveat: `prompt_logprobs=0` returns the logprob of the ACTUAL
token at each position, which is exactly the teacher-forced NLL.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlsplit

import requests

_TOOLS_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_TOOLS_ROOT))
from prismaquant_source_bootstrap import activate_prismaquant_source

activate_prismaquant_source()

from prismaquant.digests import DIRECT_ASCII_STRICT, bytes_sha256hex, file_sha256hex, text_sha256hex

try:  # package mode (`python -m tools.measure_served_gold`)
    from .serve_fingerprint import (
        checkpoint_guard,
        checkpoint_identity,
        gold_producer_identity,
        listener_origin_matches,
        models_endpoint_binding_identity,
        stable_served_model_projection,
        verify_live_listener_session,
    )
    from .spec_decode_guard import spec_decode_from_metrics
except ImportError:  # script mode
    from serve_fingerprint import (  # type: ignore
        checkpoint_guard,
        checkpoint_identity,
        gold_producer_identity,
        listener_origin_matches,
        models_endpoint_binding_identity,
        stable_served_model_projection,
        verify_live_listener_session,
    )
    from spec_decode_guard import spec_decode_from_metrics  # type: ignore

MEASUREMENT_TOOL = "measure_served_gold"
SERVED_KL_SCHEMA = "prismaquant.served_topk_kl/1"
SERVED_PPL_SCHEMA = "prismaquant.served_wikitext_ppl/1"
SERVED_DUMP_SCHEMA = "prismaquant.served_prompt_logprob_dump/1"
TEACHER_ARM_SCHEMA = "prismaquant.served_kl_teacher_arm/1"
CALIBRATION_SCHEMA = "prismaquant.served_gold_calibration/1"
SERVE_MANIFEST_SCHEMA = "prismaquant.serve_manifest/1"

#: Teacher top-1 probability above which a position's top-K covers the
#: distribution well enough that the untabulated tail cannot matter.
CONFIDENT_TOP1_PROBABILITY = 0.5
DEFAULT_SEQLEN = 512
DEFAULT_MAX_TOKENS = 8192


# ---------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------
_canonical_sha256 = DIRECT_ASCII_STRICT.sha256


def _load_serve_manifest_bytes(artifact_dir: Path) -> tuple[dict[str, Any], bytes]:
    """Read `serve_manifest.json` ONCE and parse from those exact bytes."""
    path = artifact_dir / "serve_manifest.json"
    if not path.is_file():
        raise SystemExit(
            f"REFUSING: no {path}. A gold number with no serve fingerprint "
            "cannot be compared to any other number (ARCHITECTURE.md 7.4); "
            "run the serve through scripts/lib/serve_manifest.sh."
        )
    raw = path.read_bytes()
    try:
        manifest = json.loads(raw.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise SystemExit(f"REFUSING: {path} is not valid JSON: {exc}") from exc
    if not isinstance(manifest, Mapping):
        raise SystemExit(f"REFUSING: {path} is not a JSON object")
    if manifest.get("schema") != SERVE_MANIFEST_SCHEMA:
        raise SystemExit(f"REFUSING: {path} has schema {manifest.get('schema')!r}")
    fingerprint = manifest.get("serve_fingerprint")
    if not isinstance(fingerprint, str) or len(fingerprint) != 64:
        raise SystemExit(f"REFUSING: {path} carries no serve fingerprint")
    return dict(manifest), raw


def _load_serve_manifest(artifact_dir: Path) -> dict[str, Any]:
    """The in-container fingerprint of the serve we are about to measure."""
    return _load_serve_manifest_bytes(artifact_dir)[0]


def _fetch_served_model_row(base_url: str, served_model_name: str) -> dict[str, Any]:
    try:
        served = requests.get(f"{base_url}/v1/models", timeout=30).json()
    except Exception as exc:                    # noqa: BLE001 - reported as-is
        raise SystemExit(f"REFUSING: cannot reach {base_url}/v1/models: {exc}")
    rows = [
        row for row in (served.get("data") or [])
        if isinstance(row, Mapping)
    ]
    matches = [dict(row) for row in rows if row.get("id") == served_model_name]
    if len(matches) != 1:
        names = sorted(str(row.get("id")) for row in rows if row.get("id"))
        raise SystemExit(
            f"REFUSING: {base_url} serves {names}, not unique {served_model_name!r}"
        )
    return matches[0]


def _check_manifest_describes_this_serve(
    manifest: Mapping[str, Any],
    *,
    base_url: str,
    served_model_name: str,
    artifact_dir: Path | None = None,
    ckpt_identity: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Fail closed unless `serve_manifest.json` cryptographically binds this live server."""
    if manifest.get("served_model_name") != served_model_name:
        raise SystemExit(
            f"REFUSING: serve_manifest.json describes served model "
            f"{manifest.get('served_model_name')!r}, measuring "
            f"{served_model_name!r} -- the manifest is stale"
        )
    if manifest.get("speculative_config") is not None:
        raise SystemExit(
            "REFUSING: serve_manifest.json records a speculative config; "
            "/v1/completions logprobs would be the DRAFT model's"
        )
    listener = manifest.get("listener_binding")
    if not isinstance(listener, Mapping):
        raise SystemExit(
            "REFUSING: serve_manifest.json carries no listener_binding; "
            "write it with --base-url via scripts/lib/serve_manifest.sh"
        )
    if not listener_origin_matches(base_url, listener):
        raise SystemExit(
            f"REFUSING: {base_url} origin does not match "
            "serve_manifest.json listener_binding"
        )
    session_err = verify_live_listener_session(manifest, base_url=base_url)
    if session_err is not None:
        raise SystemExit(f"REFUSING: {session_err}")

    if artifact_dir is not None:
        observed = ckpt_identity if ckpt_identity is not None else checkpoint_identity(artifact_dir)
        ci = manifest.get("checkpoint_identity")
        ab = manifest.get("artifact_binding")
        if ci is None and ab is None:
            raise SystemExit(
                "REFUSING: serve_manifest.json carries neither checkpoint_identity "
                "nor artifact_binding; write it with --artifact-dir via scripts/lib/serve_manifest.sh"
            )
        if ci is not None:
            if not isinstance(ci, Mapping):
                raise SystemExit("REFUSING: serve_manifest.json has malformed checkpoint_identity")
            for key in ("model_sha", "weight_content_sha256", "tessera_serving_manifest_sha256"):
                if key in ci or key in observed:
                    if ci.get(key) != observed.get(key):
                        raise SystemExit(
                            f"REFUSING: serve_manifest.json checkpoint_identity.{key} "
                            "does not match artifact_dir"
                        )
        if ab is not None:
            if not isinstance(ab, Mapping):
                raise SystemExit("REFUSING: serve_manifest.json has malformed artifact_binding")
            if observed and ab.get("model_sha") != observed.get("model_sha"):
                raise SystemExit(
                    "REFUSING: serve_manifest.json artifact_binding.model_sha "
                    "does not match artifact_dir"
                )
    row = _fetch_served_model_row(base_url, served_model_name)
    stable_row = stable_served_model_projection(row)
    models_binding = manifest.get("models_endpoint_binding")
    if not isinstance(models_binding, Mapping):
        raise SystemExit(
            "REFUSING: serve_manifest.json carries no models_endpoint_binding; "
            "write it with --base-url via scripts/lib/serve_manifest.sh"
        )
    try:
        canonical_binding = models_endpoint_binding_identity(models_binding)
    except ValueError as exc:
        raise SystemExit(f"REFUSING: serve_manifest.json models_endpoint_binding: {exc}") from exc
    bound_model = canonical_binding["model"]
    for key in ("id", "object", "owned_by", "root", "max_model_len"):
        if stable_row.get(key) != bound_model.get(key):
            raise SystemExit(
                f"REFUSING: live /v1/models {key}={stable_row.get(key)!r} != "
                f"serve_manifest.json models_endpoint_binding {bound_model.get(key)!r}"
            )
    session_row = manifest.get("models_endpoint_session")
    if session_row is not None:
        if not isinstance(session_row, Mapping):
            raise SystemExit("REFUSING: serve_manifest.json has malformed models_endpoint_session")
        for key in ("id", "root", "owned_by"):
            if session_row.get(key) is None or stable_row.get(key) != session_row.get(key):
                raise SystemExit(
                    f"REFUSING: live /v1/models {key}={stable_row.get(key)!r} != "
                    f"serve_manifest.json models_endpoint_session {session_row.get(key)!r}"
                )
    return stable_row


def _refuse_spec_decode(base_url: str) -> bool:
    """Return the observed state; refuse anything that is not a clean False."""
    detected = spec_decode_from_metrics(base_url)
    if detected is not False:
        raise SystemExit(
            f"REFUSING: {base_url} reports spec_decode_detected={detected!r}. "
            "None means 'could not inspect', which is what the original trap "
            "looked like; True means the logprobs are the draft model's."
        )
    return False


def _producer_identity() -> dict[str, Any]:
    return gold_producer_identity(MEASUREMENT_TOOL)


# ---------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------
def _window_geometry(n_tokens: int, seqlen: int) -> tuple[range, int]:
    """Return window starts and scored count, excluding a trailing singleton."""
    if type(n_tokens) is not int or n_tokens < 0:
        raise ValueError("invalid calibration token count")
    if type(seqlen) is not int or seqlen < 2:
        raise ValueError("calibration seqlen must be at least two")
    starts = range(0, max(n_tokens - 1, 0), seqlen)
    scored = min(n_tokens, len(starts) * seqlen) - len(starts)
    return starts, scored


def _calibration_contract(
    corpus: Path,
    tokenizer_dir: Path,
    token_ids: list[int],
    *,
    seqlen: int,
    n_tokens_requested: int,
) -> dict[str, Any]:
    """Bind the exact text, tokenizer and window geometry that produced this."""
    starts, _ = _window_geometry(len(token_ids), seqlen)
    if (type(n_tokens_requested) is not int or n_tokens_requested <= 0
            or len(token_ids) > n_tokens_requested):
        raise ValueError("invalid calibration token request")
    tokenizer_files = {
        name: file_sha256hex(tokenizer_dir / name)
        for name in ("tokenizer.json", "tokenizer_config.json")
        if (tokenizer_dir / name).is_file()
    }
    return {
        "schema": CALIBRATION_SCHEMA,
        "corpus_path": str(corpus.resolve()),
        "corpus_sha256": file_sha256hex(corpus),
        "corpus_bytes": corpus.stat().st_size,
        "tokenizer_files_sha256": tokenizer_files,
        "add_special_tokens": False,
        "n_tokens_requested": n_tokens_requested,
        "n_tokens_selected": len(token_ids),
        "seqlen": seqlen,
        "n_windows": len(starts),
        "window_overlap": 0,
        "calib_ids_sha256": text_sha256hex(",".join(str(i) for i in token_ids)),
    }


def _tokenize(corpus: Path, tokenizer_dir: Path, max_tokens: int) -> list[int]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(tokenizer_dir), trust_remote_code=True
    )
    ids = tokenizer.encode(
        corpus.read_text(encoding="utf-8"), add_special_tokens=False
    )
    return list(ids[:max_tokens])


def recorded_calibration_contract(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Authenticate a carried calibration contract without reopening its inputs."""
    contract = payload.get("calibration_contract")
    if not isinstance(contract, dict) or not isinstance(contract.get("schema"), str):
        raise ValueError("missing calibration contract")
    if payload.get("calibration_contract_sha256") != _canonical_sha256(contract):
        raise ValueError("calibration contract digest is missing or stale")
    current = payload.get("schema") in (
        SERVED_KL_SCHEMA, SERVED_PPL_SCHEMA, SERVED_DUMP_SCHEMA)
    if current and contract["schema"] != CALIBRATION_SCHEMA:
        raise ValueError("unsupported served calibration schema")
    if contract["schema"] == CALIBRATION_SCHEMA:
        required = {
            "corpus_sha256", "corpus_bytes", "tokenizer_files_sha256",
            "add_special_tokens", "n_tokens_requested", "n_tokens_selected",
            "seqlen", "n_windows", "window_overlap", "calib_ids_sha256",
        }
        missing = required - contract.keys()
        if missing:
            raise ValueError(f"calibration contract missing {sorted(missing)}")
        for key in ("corpus_bytes", "n_tokens_requested", "n_tokens_selected",
                    "seqlen", "n_windows", "window_overlap"):
            if type(contract[key]) is not int or contract[key] < 0:
                raise ValueError(f"invalid calibration {key}")
        if type(contract["add_special_tokens"]) is not bool or not isinstance(
                contract["tokenizer_files_sha256"], dict):
            raise ValueError("invalid calibration tokenizer settings")
        digests = [contract["corpus_sha256"], contract["calib_ids_sha256"],
                   *contract["tokenizer_files_sha256"].values()]
        if any(not isinstance(value, str) or len(value) != 64
               or any(char not in "0123456789abcdef" for char in value)
               for value in digests):
            raise ValueError("invalid calibration content digest")
        starts, scored = _window_geometry(
            contract["n_tokens_selected"], contract["seqlen"])
        if (not starts or contract["n_windows"] != len(starts)
                or contract["window_overlap"] != 0
                or contract["n_tokens_selected"] > contract["n_tokens_requested"]):
            raise ValueError("inconsistent calibration window geometry")
        if current:
            expected = {"seqlen": contract["seqlen"], "n_samples": len(starts)}
            if payload["schema"] == SERVED_PPL_SCHEMA:
                expected.update(n_tokens_requested=contract["n_tokens_requested"],
                                n_tokens_scored=scored)
            else:
                expected["n_positions"] = scored
            for key, value in expected.items():
                if type(payload.get(key)) is not int or payload[key] != value:
                    raise ValueError(f"metric population {key} disagrees with calibration")
    # Local paths do not define a different text population when their bound
    # bytes and all recorded geometry agree.
    return {key: value for key, value in contract.items() if key != "corpus_path"}


def _windows(token_ids: list[int], seqlen: int) -> list[list[int]]:
    starts, _ = _window_geometry(len(token_ids), seqlen)
    return [token_ids[start:start + seqlen] for start in starts]


def _vocab_size(artifact_dir: Path) -> int:
    config = json.loads((artifact_dir / "config.json").read_text(encoding="utf-8"))
    for key in ("vocab_size",):
        value = config.get(key)
        if isinstance(value, int) and value > 0:
            return value
    text_config = config.get("text_config")
    if isinstance(text_config, Mapping):
        value = text_config.get("vocab_size")
        if isinstance(value, int) and value > 0:
            return value
    raise SystemExit(f"REFUSING: no vocab_size in {artifact_dir / 'config.json'}")


# ---------------------------------------------------------------------------
# dump
# ---------------------------------------------------------------------------
def _post_completion(base_url: str, payload: dict[str, Any]) -> dict[str, Any]:
    response = requests.post(
        f"{base_url}/v1/completions", json=payload, timeout=1800
    ).json()
    if "choices" not in response:
        raise SystemExit(f"server error: {json.dumps(response)[:400]}")
    return response


def _logprob_row(entry: Any, *, where: str) -> dict[str, float]:
    if not isinstance(entry, Mapping) or not entry:
        raise SystemExit(f"REFUSING: missing logprob row at {where}")
    row: dict[str, float] = {}
    for token, value in entry.items():
        logprob = value.get("logprob") if isinstance(value, Mapping) else value
        if (not isinstance(token, str) or type(logprob) not in (int, float)
                or not math.isfinite(logprob) or logprob > 0):
            raise SystemExit(f"REFUSING: invalid logprob at {where}")
        row[token] = float(logprob)
    return row


def _scored_prompt_rows(
    response: Mapping[str, Any], window: list[int],
) -> list[dict[str, float]]:
    choices = response.get("choices")
    if (not isinstance(choices, list) or len(choices) != 1
            or not isinstance(choices[0], Mapping)):
        raise SystemExit("REFUSING: incomplete prompt logprob response")
    entries = choices[0].get("prompt_logprobs")
    if not isinstance(entries, list) or len(entries) != len(window):
        raise SystemExit("REFUSING: prompt position count differs from requested window")
    # Only the window's first token has no predecessor and is unscored.
    return [_logprob_row(entry, where=f"window position {index}")
            for index, entry in enumerate(entries[1:], start=1)]


def _cmd_dump(args: argparse.Namespace) -> int:
    if args.top_k <= 0:
        raise SystemExit("REFUSING: prompt logprob top-K must be positive")
    artifact_dir = Path(args.artifact_dir).resolve()
    manifest_path = artifact_dir / "serve_manifest.json"
    manifest, manifest_raw_before = _load_serve_manifest_bytes(artifact_dir)
    ckpt_identity, ckpt_root_before = checkpoint_guard(artifact_dir)
    models_row_before = _check_manifest_describes_this_serve(
        manifest,
        base_url=args.base_url,
        served_model_name=args.model,
        artifact_dir=artifact_dir,
        ckpt_identity=ckpt_identity,
    )
    spec = _refuse_spec_decode(args.base_url)
    identity = _producer_identity()

    corpus = Path(args.corpus).resolve()
    tokenizer_dir = Path(args.tokenizer or artifact_dir).resolve()
    token_ids = _tokenize(corpus, tokenizer_dir, args.max_tokens)
    contract = _calibration_contract(
        corpus, tokenizer_dir, token_ids,
        seqlen=args.seqlen, n_tokens_requested=args.max_tokens,
    )

    windows = _windows(token_ids, args.seqlen)
    if not windows:
        raise SystemExit("REFUSING: no scorable calibration windows")
    positions: list[dict[str, float]] = []
    for window in windows:
        response = _post_completion(args.base_url, {
            "model": args.model, "prompt": window, "max_tokens": 1,
            "temperature": 0.0, "prompt_logprobs": args.top_k,
            "add_special_tokens": False,
        })
        positions.extend(_scored_prompt_rows(response, window))

    models_row_after = stable_served_model_projection(
        _fetch_served_model_row(args.base_url, args.model)
    )
    if models_row_after != models_row_before:
        raise SystemExit("REFUSING: live /v1/models session changed during scoring")
    session_err_after = verify_live_listener_session(manifest, base_url=args.base_url)
    if session_err_after is not None:
        raise SystemExit(f"REFUSING: {session_err_after}")
    if checkpoint_guard(artifact_dir) != (ckpt_identity, ckpt_root_before):
        raise SystemExit("REFUSING: artifact checkpoint changed during scoring")
    if not manifest_path.is_file() or manifest_path.read_bytes() != manifest_raw_before:
        raise SystemExit("REFUSING: serve_manifest.json changed during scoring")

    payload = {
        "schema": SERVED_DUMP_SCHEMA,
        "model": args.model,
        "artifact_dir": str(artifact_dir),
        **ckpt_identity,
        "prompt_top_k": args.top_k,
        "seqlen": args.seqlen,
        "n_samples": len(windows),
        "n_positions": len(positions),
        "vocab_size": _vocab_size(artifact_dir),
        "spec_decode_detected": spec,
        "serve_fingerprint": manifest["serve_fingerprint"],
        "serve_session_id": manifest.get("serve_session_id"),
        "models_endpoint_row": models_row_before,
        "performance_stack_fingerprint": manifest.get(
            "performance_stack_fingerprint"
        ),
        "serve_manifest": manifest,
        "git_commit": identity["git_commit"],
        "gold_producer_identity": identity,
        "calibration_contract": contract,
        "calibration_contract_sha256": _canonical_sha256(contract),
        "positions": positions,
    }
    Path(args.out).write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
    print(f"[gold] dumped {len(positions)} positions at top-{args.top_k} "
          f"-> {args.out}")
    return 0


# ---------------------------------------------------------------------------
# kl
# ---------------------------------------------------------------------------
def _tail_logprob(row: Mapping[str, float], vocab_size: int) -> float:
    """Max-entropy estimate for a token the endpoint did not tabulate.

    The endpoint returns K entries; anything outside them shares the residual
    mass `1 - sum(exp(q_j))`.  Spreading it uniformly over the untabulated
    vocabulary is the maximum-entropy choice given what was observed, and it
    is bounded above by the K-th value, so it can never invent a KL term
    larger than the truncation itself allows.  Falling back to `min(row)` --
    what the ad-hoc script did -- systematically UNDERSTATES the divergence,
    because the K-th logprob is an upper bound on every value below it.
    """
    if vocab_size <= len(row):
        # Every token is tabulated; there is no untabulated set to estimate.
        return min(row.values())
    tabulated = sum(math.exp(value) for value in row.values())
    residual = 1.0 - tabulated
    # exp() round-trips are libm-dependent: a row whose true mass is exactly
    # 1.0 can re-exponentiate to 1.0 minus a few ulps, and log() of that
    # phantom residual is ~-36, not "no residual".  The only defensible floor
    # is the dtype's own rounding: summing len(row) values each <= 1 accrues
    # at most one ulp(1.0) of error per addition.
    if residual <= math.ulp(1.0) * len(row):
        return min(row.values())
    return min(math.log(residual / (vocab_size - len(row))), min(row.values()))


def _stored_dump_population(
    payload: Any, *, label: str,
) -> tuple[dict[str, Any], list[dict[str, float]]]:
    """Admit and normalize the owned JSON position list in place."""
    if not isinstance(payload, Mapping) or payload.get("schema") != SERVED_DUMP_SCHEMA:
        raise SystemExit(f"REFUSING: {label} dump has unsupported schema")
    try:
        contract = recorded_calibration_contract(payload)
    except (ValueError, TypeError) as exc:
        raise SystemExit(f"REFUSING: {label} calibration population: {exc}") from exc
    positions = payload.get("positions")
    if not isinstance(positions, list) or len(positions) != payload["n_positions"]:
        raise SystemExit(f"REFUSING: {label} position count differs from calibration")
    for key in ("prompt_top_k", "vocab_size"):
        if type(payload.get(key)) is not int or payload[key] <= 0:
            raise SystemExit(f"REFUSING: {label} has invalid logprob {key}")
    if payload.get("spec_decode_detected") is not False:
        raise SystemExit(f"REFUSING: {label} has unverified speculative logprobs")
    for index, row in enumerate(positions):
        positions[index] = _logprob_row(row, where=f"{label} position {index}")
    return contract, positions


def _cmd_kl(args: argparse.Namespace) -> int:
    teacher_raw = Path(args.teacher).read_bytes()
    teacher_sha256 = bytes_sha256hex(teacher_raw)
    teacher_payload = json.loads(teacher_raw)
    del teacher_raw
    student_payload = json.loads(Path(args.student).read_text(encoding="utf-8"))
    teacher_contract, teacher = _stored_dump_population(teacher_payload, label="teacher")
    student_contract, student = _stored_dump_population(student_payload, label="student")
    if teacher_payload["prompt_top_k"] != student_payload["prompt_top_k"]:
        raise SystemExit(
            "REFUSING: the two arms were dumped at different top-K "
            f"({teacher_payload['prompt_top_k']} vs "
            f"{student_payload['prompt_top_k']}); their truncation floors "
            "differ and the difference would not be the quantization"
        )
    if teacher_contract != student_contract:
        raise SystemExit(
            "REFUSING: the two arms scored different text/geometry; "
            "KL requires both models to see identical inputs"
        )
    if teacher_payload["vocab_size"] != student_payload["vocab_size"]:
        raise SystemExit("REFUSING: the two logprob vocabularies differ")
    vocab_size = student_payload["vocab_size"]

    all_kl: list[float] = []
    confident_kl: list[float] = []
    coverage: list[float] = []
    agree_all = 0
    agree_confident = 0
    for p_row, q_row in zip(teacher, student, strict=True):
        q_tail = _tail_logprob(q_row, vocab_size)
        divergence = sum(
            math.exp(lp) * (lp - q_row.get(token, q_tail))
            for token, lp in p_row.items()
        )
        mass = sum(math.exp(lp) for lp in p_row.values())
        coverage.append(min(mass, 1.0))
        all_kl.append(divergence)
        p_top = max(p_row, key=p_row.get)
        matched = p_top == max(q_row, key=q_row.get)
        agree_all += int(matched)
        if math.exp(p_row[p_top]) > CONFIDENT_TOP1_PROBABILITY:
            confident_kl.append(divergence)
            agree_confident += int(matched)
    identity = _producer_identity()
    student_ckpt_fields: dict[str, Any] = {}
    student_manifest = student_payload.get("serve_manifest")
    student_ci = (
        student_manifest.get("checkpoint_identity")
        if isinstance(student_manifest, Mapping)
        and isinstance(student_manifest.get("checkpoint_identity"), Mapping)
        else {}
    )
    student_ab = (
        student_manifest.get("artifact_binding")
        if isinstance(student_manifest, Mapping)
        and isinstance(student_manifest.get("artifact_binding"), Mapping)
        else {}
    )
    student_sha = (
        student_payload.get("model_sha")
        or student_ci.get("model_sha")
        or student_ab.get("model_sha")
    )
    if isinstance(student_sha, str) and len(student_sha) == 64:
        student_ckpt_fields["model_sha"] = student_sha
    student_weight_sha = (
        student_payload.get("weight_content_sha256")
        or student_ci.get("weight_content_sha256")
    )
    if isinstance(student_weight_sha, str) and len(student_weight_sha) == 64:
        student_ckpt_fields["weight_content_sha256"] = student_weight_sha
    student_manifest_sha = (
        student_payload.get("tessera_serving_manifest_sha256")
        or student_ci.get("tessera_serving_manifest_sha256")
    )
    if isinstance(student_manifest_sha, str) and len(student_manifest_sha) == 64:
        student_ckpt_fields["tessera_serving_manifest_sha256"] = student_manifest_sha
    if "serve_session_id" in student_payload:
        student_ckpt_fields["serve_session_id"] = student_payload["serve_session_id"]
    if "models_endpoint_row" in student_payload:
        student_ckpt_fields["models_endpoint_row"] = student_payload["models_endpoint_row"]
    record = {
        "schema": SERVED_KL_SCHEMA,
        "model": student_payload["artifact_dir"],
        **student_ckpt_fields,
        "mode": "student",
        "score_positions": "all",
        # The served quantization is whatever the serve was launched with, as
        # recorded by serve_fingerprint from the server's own argv. It was a
        # hardcoded "gridbook" until that lane retired 2026-09-02; a hardcoded
        # lane name is not an attestation (see archive/gridbook_lane_2026-09-02/).
        "quantization": student_payload["serve_manifest"].get("quantization"),
        "prompt_top_k": student_payload["prompt_top_k"],
        "vocab_size": vocab_size,
        "n_samples": student_payload["n_samples"],
        "seqlen": student_payload["seqlen"],
        "n_positions": len(all_kl),
        "n_confident": len(confident_kl),
        "kl_mean": sum(all_kl) / len(all_kl),
        "kl_confident_mean": (
            sum(confident_kl) / len(confident_kl) if confident_kl else None
        ),
        "kl_max": max(all_kl),
        "top1_agreement_all": agree_all / len(all_kl),
        "top1_agreement_confident": (
            agree_confident / len(confident_kl) if confident_kl else None
        ),
        "topk_coverage_mean": sum(coverage) / len(coverage),
        "topk_coverage_min": min(coverage),
        "student_tail_model": "uniform_over_untabulated_vocabulary",
        "confident_top1_probability": CONFIDENT_TOP1_PROBABILITY,
        "spec_decode_detected": student_payload["spec_decode_detected"],
        "serve_fingerprint": student_payload["serve_fingerprint"],
        "performance_stack_fingerprint": (
            student_payload.get("performance_stack_fingerprint")
            or (
                student_manifest.get("performance_stack_fingerprint")
                if isinstance(student_manifest, Mapping)
                else None
            )
        ),
        "serve_manifest": student_payload["serve_manifest"],
        "git_commit": identity["git_commit"],
        "gold_producer_identity": identity,
        "calibration_contract": student_payload["calibration_contract"],
        "calibration_contract_sha256": student_payload[
            "calibration_contract_sha256"
        ],
        "teacher_evidence": {
            "schema": TEACHER_ARM_SCHEMA,
            "artifact_dir": teacher_payload["artifact_dir"],
            "serve_fingerprint": teacher_payload["serve_fingerprint"],
            "spec_decode_detected": teacher_payload["spec_decode_detected"],
            "git_commit": teacher_payload["git_commit"],
            "prompt_top_k": teacher_payload["prompt_top_k"],
            "n_positions": teacher_payload["n_positions"],
            "dump_sha256": teacher_sha256,
        },
    }
    Path(args.out).write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({
        key: record[key] for key in (
            "n_positions", "n_confident", "kl_mean", "kl_confident_mean",
            "top1_agreement_confident", "topk_coverage_mean",
            "topk_coverage_min",
        )
    }, indent=2, allow_nan=False))
    return 0


# ---------------------------------------------------------------------------
# ppl
# ---------------------------------------------------------------------------
def _cmd_ppl(args: argparse.Namespace) -> int:
    artifact_dir = Path(args.artifact_dir).resolve()
    manifest_path = artifact_dir / "serve_manifest.json"
    manifest, manifest_raw_before = _load_serve_manifest_bytes(artifact_dir)
    ckpt_identity, ckpt_root_before = checkpoint_guard(artifact_dir)
    models_row_before = _check_manifest_describes_this_serve(
        manifest,
        base_url=args.base_url,
        served_model_name=args.model,
        artifact_dir=artifact_dir,
        ckpt_identity=ckpt_identity,
    )
    spec = _refuse_spec_decode(args.base_url)
    identity = _producer_identity()

    corpus = Path(args.corpus).resolve()
    tokenizer_dir = Path(args.tokenizer or artifact_dir).resolve()
    token_ids = _tokenize(corpus, tokenizer_dir, args.max_tokens)
    contract = _calibration_contract(
        corpus, tokenizer_dir, token_ids,
        seqlen=args.seqlen, n_tokens_requested=args.max_tokens,
    )

    nlls: list[float] = []
    per_window: list[float] = []
    for window in _windows(token_ids, args.seqlen):
        response = _post_completion(args.base_url, {
            "model": args.model, "prompt": window, "max_tokens": 1,
            "temperature": 0.0, "prompt_logprobs": 0,
            "add_special_tokens": False,
        })
        window_nll: list[float] = []
        for row, token_id in zip(
            _scored_prompt_rows(response, window), window[1:], strict=True,
        ):
            if str(token_id) not in row:
                raise SystemExit("REFUSING: actual token missing from prompt logprob position")
            window_nll.append(-row[str(token_id)])
        nlls.extend(window_nll)
        per_window.append(sum(window_nll) / len(window_nll))
    if not nlls:
        raise SystemExit("REFUSING: no scored tokens")

    models_row_after = stable_served_model_projection(
        _fetch_served_model_row(args.base_url, args.model)
    )
    if models_row_after != models_row_before:
        raise SystemExit("REFUSING: live /v1/models session changed during scoring")
    session_err_after = verify_live_listener_session(manifest, base_url=args.base_url)
    if session_err_after is not None:
        raise SystemExit(f"REFUSING: {session_err_after}")
    if checkpoint_guard(artifact_dir) != (ckpt_identity, ckpt_root_before):
        raise SystemExit("REFUSING: artifact checkpoint changed during scoring")
    if not manifest_path.is_file() or manifest_path.read_bytes() != manifest_raw_before:
        raise SystemExit("REFUSING: serve_manifest.json changed during scoring")

    mean_nll = sum(nlls) / len(nlls)
    record = {
        "schema": SERVED_PPL_SCHEMA,
        "model": str(artifact_dir),
        **ckpt_identity,
        "split": args.split,
        "n_tokens_requested": args.max_tokens,
        "n_tokens_scored": len(nlls),
        "n_samples": len(per_window),
        "seqlen": args.seqlen,
        "mean_nll": mean_nll,
        "ppl": math.exp(mean_nll),
        "per_chunk_mean_nll": per_window,
        "max_chunk_mean_nll": max(per_window),
        # As above: read the served quantization from the server's own argv.
        "quantization": manifest.get("quantization"),
        "spec_decode_detected": spec,
        "serve_fingerprint": manifest["serve_fingerprint"],
        "performance_stack_fingerprint": manifest.get("performance_stack_fingerprint"),
        "serve_session_id": manifest.get("serve_session_id"),
        "models_endpoint_row": models_row_before,
        "serve_manifest": manifest,
        "git_commit": identity["git_commit"],
        "gold_producer_identity": identity,
        "calibration_contract": contract,
        "calibration_contract_sha256": _canonical_sha256(contract),
    }
    Path(args.out).write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({
        key: record[key]
        for key in ("n_tokens_scored", "n_samples", "mean_nll", "ppl",
                    "max_chunk_mean_nll")
    }, indent=2, allow_nan=False))
    return 0


# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_serve_arguments(target: argparse.ArgumentParser) -> None:
        target.add_argument("--base-url", default="http://localhost:8000")
        target.add_argument("--model", required=True,
                            help="the --served-model-name of the live server")
        target.add_argument("--artifact-dir", required=True,
                            help="local artifact dir holding serve_manifest.json")
        target.add_argument("--corpus", required=True)
        target.add_argument("--tokenizer", default=None,
                            help="defaults to the artifact dir")
        target.add_argument("--seqlen", type=int, default=DEFAULT_SEQLEN)
        target.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
        target.add_argument("--out", required=True)

    dump = sub.add_parser("dump", help="save per-position top-K prompt logprobs")
    add_serve_arguments(dump)
    dump.add_argument("--top-k", type=int, required=True,
                      help="must not exceed the server's --max-logprobs")
    dump.set_defaults(func=_cmd_dump)

    kl = sub.add_parser("kl", help="teacher/student dumps -> a gold.kl record")
    kl.add_argument("--teacher", required=True)
    kl.add_argument("--student", required=True)
    kl.add_argument("--out", required=True)
    kl.set_defaults(func=_cmd_kl)

    ppl = sub.add_parser("ppl", help="teacher-forced PPL -> a gold.ppl record")
    add_serve_arguments(ppl)
    ppl.add_argument("--split", default="wikitext-2-raw-v1/test")
    ppl.set_defaults(func=_cmd_ppl)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
