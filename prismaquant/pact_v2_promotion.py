"""Bind a served validation receipt to a PACT v2 proposal for selection."""
from __future__ import annotations

import argparse
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path

from .contract_checks import Contract, strict_json_loads
from .cost_stage_checkpoint import publish_new_bytes
from .digests import DIRECT_ASCII_STRICT, bytes_sha256hex
from .layer_config import (
    LAYER_CONFIG_META_KEY,
    PACT_V2_ASSIGNMENT_SCHEMA,
    PACT_V2_RECEIPT_PIN,
    PACT_V2_SERVED_VALIDATION_SCHEMA,
    SERVED_VALIDATION_KEY,
    canonicalize_format,
    layer_config_metadata,
)

_INPUTS_KEY = "pact_v2_served_validation_inputs"
_ADMITTED_META_KEYS = frozenset({
    "selection_status", "research_only", "certifies_placement", "certifies_p95", "proposal_provenance",
    SERVED_VALIDATION_KEY, _INPUTS_KEY,
})
_DIGEST_FIELDS = (
    "frontier_sha256", "point_id", "assignment_sha256", "scope_digest", "proposal_config_sha256",
    "exported_wire_sha256", "runtime_contract_sha256", "teacher_logits_sha256",
)
_TAIL_FIELDS = frozenset({"kl_p95", "kl_p99", "kl_max"})
_METRICS = {"bpp": "payload_bpp", "kl": "full_vocab_kl_mean", "kl_stderr": "full_vocab_kl_stderr", "ppl": "ppl"}
_check = Contract(prefix="PACT v2 served validation: ")


def _validation_json(raw: bytes):
    return strict_json_loads(raw, duplicate=lambda key: _check.exception(f"duplicate JSON key {key!r}"),
                             constant=lambda token: _check.exception(f"invalid JSON number {token}"))


def _receipt_count(value, where: str, *, minimum: int = 0) -> int:
    _check.require(type(value) is int and value >= minimum, f"{where} must be an integer >= {minimum}")
    return value


def _receipt_metric(value, where: str, *, positive: bool = False) -> float:
    _check.require(type(value) in (int, float), f"{where} must be a number")
    try:
        value = float(value)
    except OverflowError:
        _check.fail(f"{where} must be finite")
    _check.require(math.isfinite(value) and value >= 0 and (not positive or value > 0),
                   f"{where} must be finite and {'positive' if positive else 'nonnegative'}")
    return value


def _rank_bytes(value, where: str) -> tuple[int, ...]:
    _check.require(isinstance(value, list) and value, f"{where} must contain bytes for each rank")
    return tuple(_receipt_count(n, f"{where}[{rank}]") for rank, n in enumerate(value))


@dataclass(frozen=True)
class PactV2ServedValidation:
    schema: str
    frontier_sha256: str
    point_id: str
    assignment_sha256: str
    scope_digest: str
    proposal_config_sha256: str
    exported_wire_sha256: str
    runtime_contract_sha256: str
    serve_mode: str
    tessera_e4m3_decode_once: str
    teacher_logits_sha256: str
    eval_window_count: int
    payload_bpp: float
    full_vocab_kl_mean: float
    full_vocab_kl_stderr: float
    ppl: float
    kl_tail: Mapping[str, float]
    live_resident_bytes: tuple[int, ...]
    solver_resident_by_rank: tuple[int, ...]
    resident_cap_bytes: tuple[int, ...] | None
    native_dispatches: int
    fallback_dispatches: int
    verdict: str

    @classmethod
    def parse(cls, raw: bytes) -> PactV2ServedValidation:
        values = dict(_check.exact_mapping(_validation_json(raw), keys=_RECEIPT_FIELDS, where="receipt"))
        for name, allowed in (
            ("schema", (PACT_V2_SERVED_VALIDATION_SCHEMA,)), ("verdict", ("pass",)),
            ("serve_mode", ("resident", "streamed")), ("tessera_e4m3_decode_once", ("unset", "0", "1")),
        ):
            _check.require(values[name] in allowed, f"invalid {name}")
        for name in _DIGEST_FIELDS:
            _check.sha256(values[name], where=name)
        _receipt_count(values["eval_window_count"], "eval_window_count", minimum=2)
        _receipt_count(values["native_dispatches"], "native_dispatches", minimum=1)
        _check.require(type(values["fallback_dispatches"]) is int and values["fallback_dispatches"] == 0,
                       "fallback_dispatches must be zero")
        for field in _METRICS.values():
            values[field] = _receipt_metric(values[field], field, positive=field in ("payload_bpp", "ppl"))
        tail = _check.exact_mapping(values["kl_tail"], keys=_TAIL_FIELDS, where="kl_tail")
        tail = {name: _receipt_metric(tail[name], name) for name in tail}
        _check.require(tail["kl_p95"] <= tail["kl_p99"] <= tail["kl_max"], "kl_tail requires kl_p95 <= kl_p99 <= kl_max")
        values["kl_tail"] = tail
        for name in ("live_resident_bytes", "solver_resident_by_rank", "resident_cap_bytes"):
            if name != "resident_cap_bytes" or values[name] is not None:
                values[name] = _rank_bytes(values[name], name)
                _check.require(len(values[name]) == len(values["live_resident_bytes"]),
                               f"{name} has a different rank count")
        return cls(**values)

    def frontier_metrics(self) -> dict[str, float]:
        return {name: getattr(self, field) for name, field in _METRICS.items()} | dict(self.kl_tail)

    def _summary(self, receipt_sha256: str) -> dict:
        return {name: getattr(self, name) for name in _SUMMARY_FIELDS} | {"receipt_sha256": receipt_sha256}


_RECEIPT_FIELDS = frozenset(field.name for field in fields(PactV2ServedValidation))
_SUMMARY_FIELDS = _RECEIPT_FIELDS - {
    "proposal_config_sha256", "serve_mode", "tessera_e4m3_decode_once", "eval_window_count",
    "solver_resident_by_rank", "resident_cap_bytes", "verdict",
}


def _flat_assignment(payload: Mapping) -> dict:
    return {name: value for name, value in payload.items() if name != LAYER_CONFIG_META_KEY}


def _proposal_stamp(meta: Mapping) -> Mapping:
    _check.require(meta.get("selection_status") == "proposal" and meta.get("research_only") is True
                   and meta.get("certifies_placement") is False, "config must declare proposal standing")
    if meta.get("schema") == PACT_V2_ASSIGNMENT_SCHEMA:
        return meta
    replay = _check.mapping(meta.get("prefill_frontier_replay"), where="prefill_frontier_replay")
    _check.require(replay.get("schema") == "prismaquant.prefill_frontier.replay.v1"
                   and replay.get("selection_status") == "proposal", "config must be a PACT v2 replay")
    _check.sha256(replay.get("frontier_sha256"), where="replay frontier_sha256")
    return replay


def _validated_config(proposal: bytes, receipt: PactV2ServedValidation, receipt_raw: bytes, tolerance: int) -> dict:
    _check.require(bytes_sha256hex(proposal) == receipt.proposal_config_sha256, "proposal_config_sha256 mismatch")
    payload = _check.mapping(_validation_json(proposal), where="proposal config")
    meta = layer_config_metadata(payload)
    stamp = _proposal_stamp(meta)
    assignment = _flat_assignment(payload)
    _check.require(assignment, "proposal assignment must contain a layer")
    for layer, fmt in assignment.items():
        _check.string(layer, where="assignment layer name")
        canonicalize_format(_check.string(fmt, where=f"format for {layer}"))
    for field in ("point_id", "assignment_sha256", "scope_digest", "frontier_sha256"):
        if field != "frontier_sha256" or field in stamp:
            _check.require(stamp.get(field) == getattr(receipt, field), f"proposal {field} mismatch")
    _check.require(DIRECT_ASCII_STRICT.sha256(assignment) == receipt.assignment_sha256, "assignment_sha256 mismatch")

    _receipt_count(tolerance, "max_resident_delta_bytes")
    for rank, (live, solver) in enumerate(zip(receipt.live_resident_bytes, receipt.solver_resident_by_rank)):
        cap = receipt.resident_cap_bytes
        _check.require(cap is None or live <= cap[rank], f"rank {rank} exceeds resident_cap_bytes")
        _check.require(abs(live - solver) <= tolerance, f"rank {rank} resident byte delta exceeds the tolerance")
        _check.require(cap is not None or live == solver, f"rank {rank} resident byte delta requires a resident cap")

    return {**assignment, LAYER_CONFIG_META_KEY: {
        "selection_status": "validated", "research_only": False, "certifies_placement": False, "certifies_p95": False,
        "proposal_provenance": meta,
        SERVED_VALIDATION_KEY: receipt._summary(bytes_sha256hex(receipt_raw)),
        _INPUTS_KEY: {"proposal_json": proposal.decode("utf-8"), "receipt_json": receipt_raw.decode("utf-8"),
                      "max_resident_delta_bytes": tolerance},
    }}


def _pinned_validation_input(path: str | Path, sha256: str, where: str) -> bytes:
    _check.sha256(sha256, where=f"{where} SHA-256 pin")
    data = Path(path).read_bytes()
    _check.require(bytes_sha256hex(data) == sha256, f"{where} SHA-256 mismatch")
    return data


def _check_frontier(path: str | Path, sha256: str, receipt: PactV2ServedValidation) -> None:
    raw = _pinned_validation_input(path, sha256, "frontier")
    _check.require(receipt.frontier_sha256 == sha256, "receipt frontier_sha256 mismatch")
    doc = _check.mapping(_validation_json(raw), where="frontier")
    _check.require(doc.get("schema") == "prismaquant.pact_frontier.v2" and doc.get("status") == "complete"
                   and doc.get("scope_digest") == receipt.scope_digest, "frontier schema, status, or scope differs")
    points = doc.get("points")
    _check.require(isinstance(points, list), "frontier points must be an array")
    matches = [p for p in points if _check.mapping(p, where="frontier point").get("point_id") == receipt.point_id]
    _check.require(len(matches) == 1, "frontier must contain exactly one matching point_id")
    point, = matches
    _check.require(DIRECT_ASCII_STRICT.sha256({k: v for k, v in point.items() if k != "point_id"}) == receipt.point_id
                   and point.get("assignment_sha256") == receipt.assignment_sha256
                   and DIRECT_ASCII_STRICT.sha256(point.get("assignment")) == receipt.assignment_sha256,
                   "frontier point identity differs")
    solver = _rank_bytes(point.get("resident_by_rank"), "frontier resident_by_rank")
    caps = _check.mapping(doc.get("caps"), where="frontier caps")
    _check.require("resident" in caps, "frontier caps must declare resident")
    cap = caps["resident"]
    _check.require(solver == receipt.solver_resident_by_rank, "frontier solver_resident_by_rank mismatch")
    _check.require((None if cap is None else _rank_bytes(cap, "frontier resident cap")) == receipt.resident_cap_bytes,
                   "frontier resident_cap_bytes mismatch")


def admit_served_pact_v2_proposal(
    proposal_config: str | Path, served_validation_receipt: str | Path, output: str | Path, *,
    proposal_config_sha256: str, served_validation_receipt_sha256: str, frontier: str | Path,
    frontier_sha256: str, expected_teacher_sha256: str, expected_runtime_contract_sha256: str,
    expected_exported_wire_sha256: str, max_resident_delta_bytes: int = 0,
) -> Path:
    """Verify the pinned inputs and publish a new config with served standing."""
    proposal = _pinned_validation_input(proposal_config, proposal_config_sha256, "proposal config")
    receipt_raw = _pinned_validation_input(served_validation_receipt, served_validation_receipt_sha256, "receipt")
    receipt = PactV2ServedValidation.parse(receipt_raw)
    for expected, field in ((expected_teacher_sha256, "teacher_logits_sha256"),
                            (expected_runtime_contract_sha256, "runtime_contract_sha256"),
                            (expected_exported_wire_sha256, "exported_wire_sha256")):
        _check.require(_check.sha256(expected, where=f"expected {field}") == getattr(receipt, field),
                       f"{field} mismatch")
    validated = _validated_config(proposal, receipt, receipt_raw, max_resident_delta_bytes)
    _check_frontier(frontier, frontier_sha256, receipt)
    output = Path(output).absolute()
    _check.require(publish_new_bytes(output, DIRECT_ASCII_STRICT.encoded(validated), nofollow=True),
                   f"cannot overwrite {output}")
    return output


def validated_pact_v2_receipt(payload) -> PactV2ServedValidation | None:
    """Verify the standing and original input bytes in an admitted config."""
    meta = layer_config_metadata(payload)
    if not (meta.get("schema") == PACT_V2_SERVED_VALIDATION_SCHEMA or meta.get("selection_status") == "validated"
            or SERVED_VALIDATION_KEY in meta or _INPUTS_KEY in meta):
        return None
    _check.exact_mapping(meta, keys=_ADMITTED_META_KEYS, where="admitted metadata")
    inputs = _check.exact_mapping(meta.get(_INPUTS_KEY), where=_INPUTS_KEY,
                                 keys=frozenset({"proposal_json", "receipt_json", "max_resident_delta_bytes"}))
    proposal, receipt_raw = (inputs[key] for key in ("proposal_json", "receipt_json"))
    _check.require(type(proposal) is str and type(receipt_raw) is str, "admission inputs must contain JSON text")
    receipt_raw = receipt_raw.encode("utf-8")
    receipt = PactV2ServedValidation.parse(receipt_raw)
    expected = _validated_config(proposal.encode("utf-8"), receipt, receipt_raw, inputs["max_resident_delta_bytes"])
    expected_meta = expected[LAYER_CONFIG_META_KEY]
    _check.require(DIRECT_ASCII_STRICT.sha256(_flat_assignment(payload)) == receipt.assignment_sha256,
                   "admitted assignment_sha256 mismatch")
    _check.require(DIRECT_ASCII_STRICT.encoded(meta) == DIRECT_ASCII_STRICT.encoded(expected_meta),
                   "admitted metadata differs from the pinned inputs")
    return receipt


def build_validated_frontier_row(admitted_config_path: str | Path, *, label: str) -> dict:
    payload = _validation_json(Path(admitted_config_path).read_bytes())
    receipt = validated_pact_v2_receipt(payload)
    _check.require(receipt is not None, "layer config requires admitted PACT v2 standing")
    return {"label": label, "path": str(admitted_config_path), "assignment_sha256": receipt.assignment_sha256,
            PACT_V2_RECEIPT_PIN: payload[LAYER_CONFIG_META_KEY][SERVED_VALIDATION_KEY]["receipt_sha256"],
            **receipt.frontier_metrics()}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify a served PACT v2 proposal for frontier selection.")
    for flag in ("proposal-config", "served-validation-receipt", "frontier", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    for flag in ("proposal-config-sha256", "served-validation-receipt-sha256", "frontier-sha256",
                 "expected-teacher-sha256", "expected-runtime-contract-sha256", "expected-exported-wire-sha256"):
        parser.add_argument(f"--{flag}", required=True)
    parser.add_argument("--max-resident-delta-bytes", type=int, default=0,
                        help="Set the permitted byte difference per rank. A nonzero difference requires a resident cap.")
    try:
        admit_served_pact_v2_proposal(**vars(parser.parse_args(argv)))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
