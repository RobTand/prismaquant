"""Public driver memory-budget flow through the actual allocator.

The shipped preflight and allocator shell sections run unchanged. Tiny real
header/cost fixtures avoid model execution; no allocator or serving gate is
mocked. This covers knob admission, not a full GPU pipeline or served claim.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

import pytest

import test_allocator_serve_constraints as fixture


SCRIPT = Path.cwd() / "prismaquant" / "run-pipeline.sh"


@pytest.fixture(scope="module")
def driver_script():
    text = SCRIPT.read_text()
    preflight = text[text.index(': "${SERVE_DISPATCH_TABLE:=}"'):
                     text.index('PROBE_PATH="${WORK_DIR}/artifacts/probe.pkl"')]
    start = text.index("# 3. Allocator")
    allocator = text[start:text.index("# 4. Production cache", start)]
    arrays = sorted(set(re.findall(r"\$\{([A-Z][A-Z0-9_]*)\[@\]", allocator)))
    declarations = "\n".join(f"{name}=()" for name in arrays)
    script = rf"""set -euo pipefail
{declarations}
python3() {{
  printf '%s\0' "$@" > "$TEST_TRACE"
  command {shlex.quote(sys.executable)} "$@" --threads 1
}}
""" + preflight + allocator
    variables = set(re.findall(r"\$\{?([A-Z][A-Z0-9_]*)", script))
    return script, variables - {"HOME", "PATH", "CODEX_HOME", "PYTHONPATH", "TMPDIR"}


@pytest.fixture(scope="module")
def driver_inputs(tmp_path_factory):
    root = tmp_path_factory.mktemp("driver-inputs")
    model, probe, costs, stats = fixture._fixture(
        root, nvfp4_dloss=1e-4, fp8_dloss=1e-6,
    )
    (model / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    fp8_bytes, _ = fixture._artifact_bytes(model, "FP8_E4M3", stats)
    nvfp4_bytes, _ = fixture._artifact_bytes(model, "NVFP4", stats)
    table = fixture._dispatch_table(root, nvfp4_prefill=1.0, fp8_prefill=1.0)
    return model, probe, costs, table, fp8_bytes, nvfp4_bytes


@pytest.fixture
def run_driver(tmp_path, driver_script, driver_inputs):
    model, probe, costs, table, fp8_bytes, nvfp4_bytes = driver_inputs
    script, variables = driver_script
    work = tmp_path / "work"
    (work / "artifacts").mkdir(parents=True)
    (work / "logs").mkdir()
    trace = tmp_path / "allocator-argv"
    env = {
        **os.environ,
        **dict.fromkeys(variables, ""),
        "WORK_DIR": str(work), "MODEL_PATH": str(model),
        "PROBE_PATH": str(probe), "COST_PATH": str(costs),
        "SELECTION_MODE": "surrogate",
        "FORMATS": "NVFP4,FP8_E4M3", "TARGET_BITS": "16",
        "TARGET_PROFILE": "vllm_packed_moe", "TARGET_PROFILE_DEFAULT": "vllm_packed_moe",
        "TARGET_DISK_GB": repr((fp8_bytes + 10_000) / fixture.fp.GB),
        "ARTIFACT_OVERHEAD_RESERVE_BYTES": str(fixture._OVERHEAD_RESERVE),
        "PARETO_TARGETS": "4.6,8.2", "VISUAL_FORMAT": "BF16", "MTP_FORMAT": "BF16",
        "EXPORT_CONTAINER": "compressed-tensors", "TEST_TRACE": str(trace),
        "SERVE_KV_BYTES": "1000", "SERVE_PEAK_SCRATCH_BYTES": "2000",
        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": "",
    }

    def run(*, budget=None, context="none"):
        requested_budget = nvfp4_bytes + 3010 if budget == "fits_nvfp4" else budget
        result = subprocess.run(
            ["bash", "-c", script], cwd=SCRIPT.parents[1],
            env=dict(env,
                     SERVE_DISPATCH_TABLE=str(table) if context in {"table", "complete"} else "",
                     SERVE_WORKLOAD_MIX="prefill:dense=1.0" if context in {"mix", "complete"} else "",
                     SERVE_DEVICE_BUDGET_BYTES="" if requested_budget is None else str(requested_budget)),
            text=True, capture_output=True, timeout=180, check=False,
        )
        argv = list(map(os.fsdecode, trace.read_bytes().split(b"\0")[:-1])) if trace.exists() else None
        return result, argv, work, requested_budget

    return run


@pytest.mark.parametrize("context", ["none", "mix"])
def test_driver_refuses_explicit_budget_without_dispatch_table(run_driver, context):
    result, argv, work, _ = run_driver(budget=1, context=context)

    assert result.returncode != 0, (result.stdout, result.stderr, argv)
    assert "budget" in (result.stdout + result.stderr).lower()
    assert not (work / "artifacts" / "layer_config.json").exists()


def test_driver_without_budget_preserves_actual_unconstrained_selection(run_driver):
    result, argv, work, _ = run_driver()

    assert result.returncode == 0, (result.stdout, result.stderr, argv)
    assert "--serve-device-budget-bytes" not in argv
    selection = json.loads((work / "artifacts" / "selection.json").read_text())
    assignment = json.loads((work / "artifacts" / "layer_config.json").read_text())
    assert selection["serve_constraints"]["active"] is False
    assert {row["data_type"] for name, row in assignment.items()
            if name != "__prismaquant__"} == {"fp8_e4m3"}


def test_driver_keeps_existing_table_without_mix_budget_refusal(run_driver):
    result, argv, work, _ = run_driver(budget=1, context="table")

    assert result.returncode != 0, (result.stdout, result.stderr, argv)
    assert argv[argv.index("--serve-device-budget-bytes") + 1] == "1"
    assert "budget" in (result.stdout + result.stderr).lower()
    assert not (work / "artifacts" / "layer_config.json").exists()


def test_driver_complete_context_enforces_actual_memory_budget(run_driver):
    result, argv, work, budget = run_driver(budget="fits_nvfp4", context="complete")

    assert result.returncode == 0, (result.stdout, result.stderr, argv)
    assert argv[argv.index("--serve-device-budget-bytes") + 1] == str(budget)
    selection = json.loads((work / "artifacts" / "selection.json").read_text())
    assignment = json.loads((work / "artifacts" / "layer_config.json").read_text())
    verdict = selection["serve_constraints"]
    assert verdict["active"] is True and verdict["feasible"] is True
    assert verdict["predicted"]["device_memory_bytes"] <= budget
    assert verdict["coverage"]["memory"]["kv_bytes"] == 1000
    assert verdict["coverage"]["memory"]["peak_scratch_bytes"] == 2000
    assert {row["data_type"] for name, row in assignment.items()
            if name != "__prismaquant__"} == {"nv_fp"}
