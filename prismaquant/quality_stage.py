"""Quality measurements and explicit criteria share one receipt contract."""
from __future__ import annotations

import argparse
from contextlib import closing, contextmanager
from functools import cache
import os
import platform
from pathlib import Path
import sys
from .quality_replay import finite_number, verify_g3_result, verify_task_result
from .schemas import strict_json_loads
from .digests import DIRECT_ASCII_STRICT, DIRECT_UTF8_INDENT2_STRICT, bytes_sha256hex, is_sha256hex


SCHEMA = "prismaquant.quality_stage/1"
STAGES = {"g3_v2": ("prismaquant.g3_v2/1", "offline_decoded_kl"),
          "task_suite": ("prismaquant.task_suite/1", "task_metrics")}


from .replica_shards import (  # noqa: F401 -- shared leaf module
    SHARD_SCHEMA,
    _PinnedShard,
    _authentic,
    _complete_replica,
    _package_sha256,
    checked_shard,
    concurrent_map,
    installed_version,
    io_pool,
    join_shards,
    load_shard,
    map_replicas,
    ordered_shards,
    parse_shard,
    publish_new,
    read_shard,
    replica,
    runtime_identity,
    shard_ids,
    shard_provenance,
    shard_record,
    split_pin,
    take_shard,
    write_shard,
)
















































def evaluate_criteria(metrics, criteria):
    """Missing criteria permit measurement, but never give a gate pass."""
    if not isinstance(metrics, dict):
        raise ValueError("metrics must be an object")
    for name, value in metrics.items():
        finite_number(value, name)
    if criteria is None or criteria == []:
        return {"status": "not_evaluated", "criteria": [], "failures": []}
    if not isinstance(criteria, list):
        raise ValueError("criteria must be an array")
    failures, seen = [], set()
    for row in criteria:
        if not isinstance(row, dict) or set(row) != {"metric", "op", "threshold"}:
            raise ValueError("each criterion requires metric, op and threshold")
        name, op = row["metric"], row["op"]
        if not isinstance(name, str) or not name or op not in ("le", "ge"):
            raise ValueError("criterion metric or operator is invalid")
        if (name, op) in seen:
            raise ValueError("duplicate criterion")
        seen.add((name, op))
        threshold = finite_number(row["threshold"], "criterion threshold")
        if name not in metrics:
            raise ValueError(f"criterion metric is missing: {name}")
        value = finite_number(metrics[name], name)
        if not (value <= threshold if op == "le" else value >= threshold):
            failures.append({"metric": name, "value": value, "op": op, "threshold": threshold})
    return {"status": "failed" if failures else "passed", "criteria": criteria, "failures": failures}


def verify_result(result, config, *, config_sha256):
    """Replay the decision. Never trust a producer's pass flag alone."""
    from .dev_mode import NOT_COMPUTED, dev_mode_enabled, dev_stamp, seal_check
    if not isinstance(result, dict) or result.get("schema") != SCHEMA:
        raise ValueError("unsupported quality result schema")
    stage = result.get("stage")
    if stage not in STAGES:
        raise ValueError("unknown quality stage")
    schema, kind = STAGES[stage]
    binding = result.get("configuration", {})
    if config.get("schema") != schema or binding.get("schema") != schema:
        raise ValueError("quality configuration schema differs")
    seal_check("quality configuration provenance", binding.get("sha256"), config_sha256,
        where="quality replay", refusal=lambda: ValueError("quality configuration provenance differs"))
    measurement = result.get("measurement", {})
    if measurement.get("metric_kind") != kind:
        raise ValueError("quality metric kind differs")
    status = measurement.get("status")
    if status not in ("succeeded", "failed", "preflight"):
        raise ValueError("unknown measurement status")
    if status == "succeeded":
        if measurement.get("error") is not None or not measurement.get("metrics"):
            raise ValueError("successful measurement has an error or no metrics")
        expected = evaluate_criteria(measurement["metrics"], config.get("criteria"))
    else:
        expected = {"status": "not_evaluated", "criteria": [], "failures": []}
    if result.get("gate") != expected:
        raise ValueError("quality gate does not match the configured decision")
    for field, cls in (("identity", dict), ("population", dict), ("artifacts", list), ("limitations", list)):
        if not isinstance(result.get(field), cls):
            raise ValueError(f"quality result lacks {field}")
    if status == "succeeded":
        if stage == "g3_v2":
            current = NOT_COMPUTED if dev_mode_enabled() else g3_candidate_binding(config)
            seal_check("G3 candidate provenance", result["identity"].get("candidate_inputs"), current,
                where="quality replay", refusal=lambda: ValueError("G3 candidate provenance differs"))
            verify_g3_result(result, config)
        elif stage == "task_suite":
            verify_task_result(result, config)
    if dev_mode_enabled():
        result.update(dev_stamp(timestamped=False))
    return expected


def g3_candidate_binding(config):
    """Name current offline inputs. Do not call them a served artifact."""
    from .cost_stage_checkpoint import canonical_json_sha256
    candidate = config["candidate"]
    if candidate["backend"] == "retained_logits":
        return {"backend": "retained_logits", "receipt": candidate["receipt"]}
    if candidate["backend"] != "streamed":
        raise ValueError("unsupported G3 candidate backend")
    return {"backend": "streamed", "model": str(Path(candidate["model"]).resolve()),
            "production_cache": candidate.get("production_cache"),
            "assignments_sha256": canonical_json_sha256(candidate["assignments"], where="G3 current assignments"),
            "rendered_wires": [row["render"]["wire"] for row in candidate["assignments"] if row.get("render")]}

def artifact(path):
    from .digests import file_sha256hex
    return {"path": str(Path(path).resolve()), "sha256": file_sha256hex(path)}


def write_result(path, result):
    from .cost_stage_checkpoint import publish_new_bytes
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not publish_new_bytes(path, DIRECT_UTF8_INDENT2_STRICT.encoded(result) + b"\n"):
        raise ValueError(f"quality output already exists: {path}")


def cli(stage, measure, preflight, argv=None, *, join=None):
    """Run one stage. With ``join``, ``--shard`` measures one part and ``--join`` applies the gate to all parts."""
    parser = argparse.ArgumentParser(description=f"Run the {stage} quality stage.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    if join is not None:
        mode.add_argument("--shard", type=parse_shard, help="Measure windows of part INDEX/COUNT. Write no verdict.")
        mode.add_argument("--join", nargs="+", metavar="PATH[@SHA256]",
                          help="Join all shard files, then apply the gate. A pin authenticates a file against its producer's output.")
    args = parser.parse_args(argv)
    shard, parts = getattr(args, "shard", None), getattr(args, "join", None)
    schema, kind = STAGES[stage]
    result = {"schema": SCHEMA, "stage": stage,
        "configuration": {"schema": schema, "path": str(args.config.resolve()), "sha256": None},
        "measurement": {"status": "failed", "metric_kind": kind, "metrics": {}, "error": None},
        "gate": {"status": "not_evaluated", "criteria": [], "failures": []},
        "identity": {}, "population": {}, "artifacts": [], "limitations": []}
    try:
        raw = args.config.read_bytes()
        result["configuration"]["sha256"] = bytes_sha256hex(raw)
        config = strict_json_loads(raw, duplicate=lambda key: ValueError("duplicate configuration key: "+key),
                                  constant=lambda value: ValueError("nonfinite configuration value: "+value))
        if not isinstance(config, dict) or config.get("schema") != schema:
            raise ValueError(f"configuration requires schema {schema}")
        if shard is not None:
            print(write_shard(args.output, measure(config, args.output, shard=shard)))
            return 0
        records = [load_shard(path) for path in parts or ()]
        facts = (preflight(config) if args.preflight else measure(config, args.output) if parts is None
                 else join(config, args.output, records))
        result.update(facts)
        if parts is not None:
            result["identity"]["shards"] = shard_provenance(records)
        result["measurement"] = {"status": "preflight" if args.preflight else "succeeded",
                                 "metric_kind": kind, "metrics": facts.get("metrics", {}), "error": None}
        result.pop("metrics", None)
        if not args.preflight:
            result["gate"] = evaluate_criteria(result["measurement"]["metrics"], config.get("criteria"))
        verify_result(result, config, config_sha256=result["configuration"]["sha256"])
    except Exception as error:
        if shard is not None:  # A verdict at the shard path would block the retry.
            print(f"[{stage}] shard failed: {type(error).__name__}: {error}", file=sys.stderr)
            return 1
        result["measurement"] = {"status": "failed", "metric_kind": kind, "metrics": {},
                                 "error": f"{type(error).__name__}: {error}"}
        result["gate"] = {"status": "not_evaluated", "criteria": [], "failures": []}
    write_result(args.output, result)
    print(DIRECT_UTF8_INDENT2_STRICT.text(result))
    return int(result["measurement"]["status"] == "failed" or result["gate"]["status"] == "failed")
