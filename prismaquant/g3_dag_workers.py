"""Offline G3 worker execution for the fleet campaign controller."""
import inspect
from pathlib import Path
import socket
import sys

from . import g3_dag
from .digests import DIRECT_ASCII_STRICT as codec, file_sha256hex
from .pact_campaign_io import host_fleet, pinned_bytes, read_pin, require, write


def _g3_worker_read(ref):
    return read_pin(Path("/"), ref)


class _G3Measurement:
    """Supply the authenticated bytes to the G3 comparison reader."""

    def __init__(self, ref):
        self.ref = ref

    def read_bytes(self):
        return pinned_bytes(Path("/"), self.ref)


def _g3_measure(stage, spec, output, config, telemetry):
    from . import g3_v2 as runner, quality_stage as quality

    task = spec["task"]
    preflight = stage == "g3_preflight"
    count = task["shards"]
    if count > 1:
        require(callable(getattr(runner, "join_g3", None)) and "shard" in inspect.signature(runner.measure_g3).parameters,
                "sharded G3 requires Pkg 11 measure_g3(shard=...) and join_g3")
    path = output / g3_dag.RESULT
    if preflight:
        facts = runner.preflight_g3(config)
        require(count <= facts["population"]["windows"], "more shards than G3 windows")
    elif stage == "g3_shard":
        shard = runner.measure_g3(config, path, shard=(spec["index"], count))
        telemetry.work(tokens=sum(len(row["kl"]) for _, row in shard["units"]))
        return shard
    elif count > 1:
        facts = runner.join_g3(config, path, list(map(_g3_worker_read, spec["inputs"])))
    else:
        facts = runner.measure_g3(config, path)
    if not preflight:
        telemetry.work(tokens=facts["population"]["positions"])
    metrics = facts.pop("metrics", {})
    result = dict(facts, schema=quality.SCHEMA, stage="g3_v2", artifacts=facts.get("artifacts", []),
                  configuration=dict(task["config"], schema=config["schema"]),
                  measurement=dict(status="preflight" if preflight else "succeeded", error=None,
                                   metric_kind=quality.STAGES["g3_v2"][1], metrics=metrics),
                  gate=quality.evaluate_criteria(metrics, None if preflight else config.get("criteria")))
    return result


def execute_g3(stage, spec, output, telemetry):
    output.mkdir()
    if "qualified_host" in spec:
        host = socket.gethostname().split(".")[0]
        require(host == spec["qualified_host"] and host in host_fleet(Path("/"), spec["host_eligibility"]),
                "G3 worker host differs")
    inputs, task = spec["inputs"], spec.get("task")
    with telemetry.span("compute"):
        if "labels" in spec:
            for ref in inputs:
                record = _g3_worker_read(ref)
                for artifact in record.get("artifacts", []):
                    require(file_sha256hex(artifact["path"]) == artifact["sha256"], "G3 array digest differs")
            result = dict(schema="prismaquant.g3_manifest.v1", stage=stage,
                          results=dict(zip(spec["labels"], inputs, strict=True)))
        elif stage == "g3_compare":
            from .g3_v2 import _compare_g3
            arms = _g3_worker_read(inputs[0])["results"]
            refs = [arms[spec["pair"][k]] for k in ("pick", "baseline")]
            result = dict(pair=spec["pair"], measurements=refs, report=_compare_g3(map(_G3Measurement, refs)))
        else:
            config = _g3_worker_read(task["config"])
            result = _g3_measure(stage, spec, output, config, telemetry)
    if task and stage != "g3_shard":
        from .quality_stage import verify_result
        with telemetry.span("verify"):
            verify_result(result, config, config_sha256=task["config"]["sha256"])
    write(output, g3_dag.MANIFEST if "labels" in spec else g3_dag.RESULT, codec.encoded(result))
    if gate := result.get("gate"):
        require(gate["status"] != "failed", f"G3 criteria failed: {gate['failures']}")


if __name__ == "__main__":
    from . import pact_campaign_reconcile as controller
    raise SystemExit(controller.run_worker(execute_g3, *sys.argv[1:]))
