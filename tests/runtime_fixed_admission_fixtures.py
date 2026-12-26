"""Bind the shared synthetic allocation rows to the admission test's run."""
from functools import cache
import json

from prismaquant.digests import DIRECT_ASCII_SPACED_STRICT
from tests.full_engine_report_fixtures import (
    CLOSED_CANDIDATE_SCRATCH, CLOSED_FIXED_SCRATCH, CLOSED_UNITS, closed_report,
)

CAPTURE_SHA = "c" * 64
SOURCE_SHA = "c" * 64
CALIBRATION_SHA = "d" * 64
CONFIGURATION_SHA = "a" * 64
RUNTIME_MANIFEST_SHA = "e" * 64
GPU_IDENTITY = "synthetic-gpu"


@cache
def agreeing_report_bytes():
    report = closed_report()
    identity = report["identity"]["run"]
    identity.update(model_sha256=SOURCE_SHA, configuration_sha256=CONFIGURATION_SHA,
                    runtime_manifest_sha256=RUNTIME_MANIFEST_SHA, device_uuid=GPU_IDENTITY)
    report["partition"]["identity"] = dict(identity)
    report["workload"]["calibration"]["sha256"] = CALIBRATION_SHA
    report["reference"]["selected_rows"] = [{"unit": unit, "format": "NVFP4"} for unit in CLOSED_UNITS]
    assert report["identity"]["capture_sha256"] == CAPTURE_SHA
    assert report["observations"]["torch_observed_live_peak_bytes"] == 14044
    assert report["derived"]["terms"]["fixed_scratch"] == CLOSED_FIXED_SCRATCH
    assert report["derived"]["terms"]["candidate_scratch"] == CLOSED_CANDIDATE_SCRATCH
    return DIRECT_ASCII_SPACED_STRICT.encoded(report)


def agreeing_report():
    return json.loads(agreeing_report_bytes())
