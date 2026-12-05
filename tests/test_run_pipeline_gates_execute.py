"""Execute the shell gates in ``prismaquant/run-pipeline.sh``.

Every test here extracts a gate's shell block from the shipped script and
runs it in a subshell under ``set -euo pipefail`` with a controlled
environment, asserting the exact exit status (2 = the gate fired, 0 = it
did not). These checks exercise each block's predicate and status behavior.
They do not establish that the complete pipeline reaches that block.

The pattern generalizes ``test_run_pipeline_defaults.py::
test_cb_unlicensed_guard_actually_fires`` from a one-line predicate to a
whole ``if``/``case`` block.

``PQ_RUN_PIPELINE_PATH_FOR_TESTS`` overrides which script is read; it
exists so a mutation harness can point these tests at a deliberately
broken copy and confirm they go red.  A normal pytest run never sets it
and exercises the real, shipped script.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
DEFAULT_SCRIPT = REPO / "prismaquant" / "run-pipeline.sh"
# The gate blocks shell out to a bare `python3`, so the interpreter they find
# has to be the one running pytest.  Keep the lexical venv path: resolving its
# `python` symlink reaches `/usr/bin` and discards the adjacent `pyvenv.cfg`,
# making the heredoc depend on whichever packages happen to be in user-site.
# An import failure is especially dangerous here because the outer `if ! ...`
# turns it into the gate's own `exit 2`, making every FIRED control pass for the
# wrong reason while the PASSED controls fail.
VENV_BIN = str(Path(sys.executable).parent)


def _script_path() -> Path:
    return Path(os.environ.get("PQ_RUN_PIPELINE_PATH_FOR_TESTS", str(DEFAULT_SCRIPT)))


def _is_opener(stripped: str) -> bool:
    return (
        stripped == "if"
        or stripped.startswith("if ")
        or stripped == "case"
        or stripped.startswith("case ")
    )


def _is_closer(stripped: str) -> bool:
    return stripped in ("fi", "esac", "fi;", "esac;")


def extract_block(anchor: str, must_contain: str) -> str:
    """Return the whole ``if``/``case`` construct that starts at ``anchor``.

    Heredoc bodies are skipped so embedded Python (``if not ...:``) cannot
    unbalance the shell keyword scan.  The extraction is hardened three
    ways: the anchor must be unique, the block must contain the gate's own
    error text, and the block must parse under ``bash -n``.
    """
    lines = _script_path().read_text().splitlines()
    hits = [i for i, line in enumerate(lines) if anchor in line]
    assert len(hits) == 1, (
        f"anchor {anchor!r} matched {len(hits)} lines in {_script_path()}; "
        "the script drifted and this test must be re-pointed, not relaxed"
    )
    start = hits[0]
    assert _is_opener(lines[start].strip()), lines[start]

    depth = 0
    heredoc: str | None = None
    out: list[str] = []
    for line in lines[start:]:
        out.append(line)
        stripped = line.strip()
        if heredoc is not None:
            if stripped == heredoc:
                heredoc = None
            continue
        if _is_opener(stripped):
            depth += 1
        elif _is_closer(stripped):
            depth -= 1
            if depth == 0:
                break
        here = re.search(r"<<-?'?([A-Za-z_][A-Za-z_0-9]*)'?\s*$", line)
        if here is not None:
            heredoc = here.group(1)
    else:  # pragma: no cover - only on a malformed script
        raise AssertionError(f"unterminated block for anchor {anchor!r}")

    block = "\n".join(out)
    assert must_contain in block, (
        f"extracted block for {anchor!r} does not contain {must_contain!r}"
    )
    check = subprocess.run(
        ["bash", "-n"], input=block, text=True, capture_output=True, check=False
    )
    assert check.returncode == 0, f"extracted block does not parse: {check.stderr}"
    return block


def run_block(block: str, env: dict, preamble: str = "") -> int:
    """Run one extracted gate block and return its exit status."""
    body = "set -euo pipefail\n" + (preamble + "\n" if preamble else "") + block
    full_env = {
        "PATH": f"{VENV_BIN}:/usr/bin:/bin",
        "HOME": os.environ.get("HOME", str(REPO)),
        "PYTHONPATH": str(REPO),
        "CUDA_VISIBLE_DEVICES": "",
        "LC_ALL": "C",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "TORCHINDUCTOR_COMPILE_THREADS": "1",
        "MAX_JOBS": "1",
    }
    full_env.update(env)
    proc = subprocess.run(
        ["bash", "-c", body],
        env=full_env,
        cwd=str(REPO),
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    assert proc.returncode in (0, 2), (
        f"block exited {proc.returncode}\nstdout:{proc.stdout}\nstderr:{proc.stderr}"
    )
    return proc.returncode


FIRED = 2
PASSED = 0


# RETIRED 2026-09-02 with the Gridbook codebook lane
# (archive/gridbook_lane_2026-09-02/). Every gate these tests executed --
# the CB learned-bundle trainer-version enum and its four v2 preconditions,
# CB_ACTIVATION_SCOPE, the three `EXPORT_CONTAINER=nvfp4_cb` preconditions,
# and the three CB producer-policy resolutions -- lived behind that container,
# which now `exit 2`s before any of them is reached. They are deleted, not
# skipped: a gate test for a gate that cannot be reached asserts nothing.


def test_gate_python_path_preserves_pytest_virtual_environment():
    """The controlled PATH must not resolve the venv launcher to `/usr/bin`."""
    selected = shutil.which("python3", path=f"{VENV_BIN}:/usr/bin:/bin")

    assert selected is not None
    assert Path(selected).parent == Path(sys.executable).parent


@pytest.fixture(scope="module")
def scratch() -> Path:
    parent = REPO / "scratch"
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="run_pipeline_gate_tests-", dir=parent) as owned:
        yield Path(owned)


# --------------------------------------------------------------------------
# CB learned-codebook trainer / receipt / scope
# --------------------------------------------------------------------------


def _v2_scope_block() -> str:
    return extract_block(
        'if [[ "$CB_LEARNED_TRAINER_VERSION" == "v2" \\',
        "learned-v2 requires CB_IMATRIX_SOURCE=probe",
    )


def _v2_env(**overrides) -> dict:
    env = {
        "CB_LEARNED_TRAINER_VERSION": "v2",
        "CB_CODEBOOK_SOURCE_SCOPE": "fp8",
        "CB_IMATRIX_SOURCE": "probe",
        "CB_LEARNED_PROMOTION_RECEIPT": "",
        "CB_LEARNED_SOURCE_MODEL_IDENTITY_CACHE": "",
    }
    env.update(overrides)
    return env


# --------------------------------------------------------------------------
# CB activation scope
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# nvfp4_cb export lane / cache policy
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# lm_head policy resolver
# --------------------------------------------------------------------------


def test_format_policy_resolver_failure_fires(scratch):
    block = extract_block(
        "if ! FORMAT_POLICY_TEXT=",
        "failed to resolve the format menu.",
    )
    model_dir = scratch / "format-policy-model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        '{"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]}'
    )

    def status(formats, model_path=model_dir):
        return run_block(
            block,
            {"MODEL_PATH": str(model_path), "ALLOW_PINNED": "", "FORMATS": formats,
             "EXPORT_CONTAINER": "compressed-tensors", "TARGET_PROFILE_RESOLVED": "vllm_packed_moe",
             "PREPRICED_COST_REPORT": ""},
            preamble="TESSERA_SCOPE_ARGS=()",
        )

    assert status("NVFP4,FP8_DYNAMIC,BF16") == PASSED
    assert status("NOT_A_REAL_FORMAT") == FIRED
    assert status("BF16", model_path=scratch / "missing") == FIRED


def test_format_policy_incomplete_result_fires():
    block = extract_block(
        "if (( ${#FORMAT_POLICY_LINES[@]} < 3 )); then",
        "format resolver returned an incomplete result.",
    )
    assert run_block(block, {}, preamble="FORMAT_POLICY_LINES=(BF16 '')") == FIRED
    assert run_block(block, {}, preamble="FORMAT_POLICY_LINES=(BF16 '' '-')") == PASSED


# --------------------------------------------------------------------------
# Validated-frontier materialization
# --------------------------------------------------------------------------


def test_validated_frontier_materialization_enum_fires():
    block = extract_block(
        'case "$VALIDATED_FRONTIER_MATERIALIZATION" in',
        "VALIDATED_FRONTIER_MATERIALIZATION must be hooks or inplace",
    )

    def status(value: str) -> int:
        return run_block(block, {"VALIDATED_FRONTIER_MATERIALIZATION": value})

    assert status("in-place") == FIRED
    assert status("") == FIRED
    assert status("hooks") == PASSED
    assert status("inplace") == PASSED


# --------------------------------------------------------------------------
# AURA streaming / checkpoint dir
# --------------------------------------------------------------------------


def test_aura_checkpoint_dir_requires_absolute_path():
    block = extract_block(
        'if [[ "$AURA_COST_CHECKPOINT_DIR" != /* ]]; then',
        "streamed AURA requires an absolute AURA_COST_CHECKPOINT_DIR")
    assert run_block(block, {"AURA_COST_CHECKPOINT_DIR": "relative/ckpt"}) == FIRED
    assert run_block(block, {"AURA_COST_CHECKPOINT_DIR": "/home/rob/dq-runs/ckpt"}) == PASSED


# --------------------------------------------------------------------------
# CB producer policy / target platform / Gridbook contract pin
# --------------------------------------------------------------------------


def _producer_policy_block() -> str:
    return extract_block(
        'if [[ -n "$CB_PRODUCER_POLICY" ]]; then',
        "declares producer_policy=",
    )


def _producer_status(policy: str, platform: str, contract: str) -> int:
    return run_block(
        _producer_policy_block(),
        {
            "CB_PRODUCER_POLICY": policy,
            "CB_TARGET_PLATFORM": platform,
            "TARGET_PROFILE_RESOLVED": "qwen38_rtx4090_fp8_cb",
            "GRIDBOOK_PRODUCER_RUNTIME_CONTRACT": contract,
        },
        preamble="CB_EXPORT_ARGS=(placeholder)",
    )




def test_scratch_owners_cannot_delete_each_others_models():
    first = scratch.__wrapped__()
    second = scratch.__wrapped__()
    try:
        next(first)
        second_root = next(second)
        model = second_root / 'other-worker-model'
        model.mkdir(exist_ok=True)
        config = model / 'config.json'
        config.write_text('{}')
        assert next(first, None) is None
        assert config.is_file(), 'another worker removed the active model'
    finally:
        first.close()
        second.close()


def test_gate_subprocess_has_bounded_native_threads():
    condition = ' && '.join('${' + key + ':-} == 1' for key in (
        'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
        'NUMEXPR_NUM_THREADS', 'TORCHINDUCTOR_COMPILE_THREADS', 'MAX_JOBS'))
    assert run_block('if [[ ' + condition + ' ]]; then :; else exit 2; fi', {}) == PASSED


@pytest.mark.parametrize("tp_degree,expected", [(1, "--include-lm-head"), (4, "--no-include-lm-head")])
def test_probe_menu_uses_the_prepriced_tp_degree(tmp_path, tp_degree, expected):
    import json
    import torch
    from safetensors.torch import save_file

    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "glm5_next", "architectures": ["Glm5NextForConditionalGeneration"],
        "vocab_size": 64, "hidden_size": 256, "tie_word_embeddings": False,
    }))
    save_file({"lm_head.weight": torch.zeros((64, 256), dtype=torch.bfloat16)},
              tmp_path / "model.safetensors")
    report = tmp_path / "prepriced.json"
    report.write_text(json.dumps({"tp_degree": tp_degree}))
    script = _script_path().read_text()
    block = script[script.index("if ! FORMAT_POLICY_TEXT="):script.index("EXPORT_PIN_ARGS=(--ignore")]
    block += f'\n[[ "${{PROBE_HEAD_ARGS[0]}}" == "{expected}" ]]'
    image = "localhost/prismaquant/spark-vllm-nccl230@sha256:5be13705acaecc7b4aaf342a84f80d67844c9970ff8375bf9fbeecc9c98ce84a"
    assert run_block(block, {
        "MODEL_PATH": str(tmp_path), "ALLOW_PINNED": "", "EXPORT_CONTAINER": "tessera",
        "FORMATS": "TESSERA", "PREPRICED_COST_REPORT": str(report),
        "TESSERA_SERVE_MODE": "resident", "TARGET_PROFILE_RESOLVED": "research",
    }, preamble=f"TESSERA_SCOPE_ARGS=(--tessera-platform sm_121 --tessera-execution-mode eager "
                f"--tessera-residency resident --tessera-runtime-image {image})") == PASSED
