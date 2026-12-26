"""The dispatcher's dry run reads a re-declared plan in dev mode (PQ #1147).

``dispatch_joint_quanta.main`` checks, before it publishes, that every
executable row's readset declares the streaming loader's source reads
(``readset_coverage.quantum_rows_gaps``). That check read the campaign plan
against the digest the record sealed. A plan re-declared after the records
were cut (v7's measured resource plan) failed the comparison, became an
``unreadable`` gap, and the dry run refused in dev mode too. The earlier
tests called ``quantum_argv`` directly or passed an empty coverage function,
so none of them reached the check.

This test drives ``main`` itself with ``--dry-run`` and no injected coverage:
one layer-2 record with an executable readset over a real tiny safetensors
model, real plan and prepared digests, and its stage-A receipt. The plan is
then re-declared at the record's path: the same content in new bytes, so
only the digest differs. Dev mode stamps and publishes; certified mode
refuses with its message unchanged.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

from native_dispatch_fixture import PlanEvidence

ROOT = Path(__file__).resolve().parents[1]
for _entry in (ROOT, ROOT / "tools"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

from prismaquant import joint_layer_quanta as jl  # noqa: E402
from prismaquant.layer_streaming import streaming_source_plan  # noqa: E402
from test_quantum_executable_readset import (  # noqa: E402
    CALIB, N_PROBES, RENDER_PREREQ, STRIDED, _bind_slice, _layers,
    _tiny_parent, _tiny_receipt,
)
from test_readset_coverage_1095 import _head_source  # noqa: E402
from test_stageb_prepared_render_inputs import (  # noqa: E402
    _prepared_inputs, _rebound_record_receipt, _render_files,
)
from test_stageb_readset_source_coverage import (  # noqa: E402
    PREFIX, _source_model, _with_source_paths,
)

from prismaquant.joint_retained_window_plan import HOST_RESIDENT_BUDGET_FIELDS  # noqa: E402

#: The resource policy the plan binds, as ``verify_policy`` returns it. The
#: policy file itself is not under test; the spec below matches its limits.
POLICY = {"limits": {"physical_bytes": 100 << 30, "host_bytes": 28 << 30,
                     "gpu_bytes": 72 << 30},
          "budget": {name: 0 for name in (*HOST_RESIDENT_BUDGET_FIELDS,
                                  "retained_render_cap_bytes")}}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _campaign(tmp_path, *, resource_bound):
    """A dispatch layout whose record binds real plan and prepared files."""
    model, spans = _source_model(tmp_path)
    root = str(tmp_path / "run")
    plan = {"model": str(model), "output_root": root, "distributed_campaign": {},
            "source_prefetch": {"prefetch_lookahead": 1, "prefetch_workers": 1},
            "execution": {"operator_windows": {"prefetch_workers": 4}}}
    if resource_bound:
        plan["stage_b_resource_policy"] = {"path": "/resource", "sha256": "0" * 64}
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan, sort_keys=True))
    prepared_path = tmp_path / "prep.json"
    roster = {"formats_by_qname": {
        f"model.layers.{layer}.mlp.gate_proj": {} for layer in _layers()}}
    prepared_path.write_text(json.dumps(roster, sort_keys=True))
    parent = _tiny_parent()
    # The records are cut from the fixture parent, whose layer entries sit
    # under /fixture/model; the plan file names the real model the coverage
    # check reads. The record binds the plan file by digest, not its model.
    records = jl.layer_quanta(
        {**plan, "model": "/fixture/model"}, roster, parent,
        chunk_target_bytes=200, stride=2, output_root=root,
        plan_path=str(plan_path), plan_sha256=_sha(plan_path),
        prepared_path=str(prepared_path), prepared_sha256=_sha(prepared_path),
        parent_manifest_sha256="2" * 64,
        window_partition={"windows_by_layer": {str(n): 2 for n in _layers()}},
        ram_window_gib=160, max_resident_consumers=2)["records"]
    record = next(r for r in records if r["layer"] == 2)
    receipt = _tiny_receipt(tmp_path, record["campaign"])
    record, _ = _bind_slice(record, receipt, tmp_path / "adjoint-slices")
    record, receipt = _rebound_record_receipt(record, receipt)
    parent = _with_source_paths(parent, model)
    head = _head_source(streaming_source_plan(str(model), layers_prefix=PREFIX, layers=()))
    inputs = dict(strided_boundaries=STRIDED, n_probes=N_PROBES,
                  calib=dict(CALIB), render_prerequisite=dict(RENDER_PREREQ),
                  layer_source_spans=spans, head_source=head,
                  prepared_inputs=_prepared_inputs(record, _render_files(tmp_path)))
    manifest = jl.build_quantum_executable_manifest(record, receipt, parent, **inputs)
    wire = jl.seal_manifest_bytes(manifest)
    manifest_path = Path(root) / "layer-quanta/adjoint/bound-readsets/layer-002.executable.json.gz"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_bytes(wire)
    bound = jl.bind_quantum_executable(
        record, receipt, parent, manifest=manifest, manifest_path=str(manifest_path),
        manifest_sha256=hashlib.sha256(wire).hexdigest(), output_root=root, **inputs)
    records_dir = tmp_path / "records"
    records_dir.mkdir()
    (records_dir / "layer-002.json").write_text(json.dumps(bound))
    receipt_path = tmp_path / "adjoint-capture.json"
    receipt_path.write_text(json.dumps(receipt))
    out = tmp_path / "out"
    out.mkdir()
    return plan_path, prepared_path, [
        "--timeout-s", "3600", "--records", str(records_dir), "--output-root", str(out),
        "--adjoint-receipt", str(receipt_path), "--dry-run"]


@pytest.fixture
def dispatch(tmp_path, monkeypatch):
    import dispatch_joint_quanta as dispatch
    from prismaquant import joint_stageb_resources as resources
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"container": {"image": "sha256:" + "0" * 64},
                                "cpu_memory_gb": 28,
                                "env": {"PRISMAQUANT_MAX_GPU_MEM_GB": "72"}}))
    monkeypatch.setattr(dispatch, "SPEC_PATH", spec)
    monkeypatch.setattr(resources, "verify_policy", lambda _bound: POLICY)
    return dispatch


def _main(dispatch, argv, capsys):
    code = dispatch.main(argv, _gateway=PlanEvidence())
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@pytest.mark.parametrize("resource_bound", [True, False],
                         ids=["resource-plan", "plain-plan"])
def test_dev_mode_dry_run_reads_a_re_declared_plan(
        tmp_path, dispatch, monkeypatch, capsys, resource_bound):
    plan_path, prepared_path, argv = _campaign(tmp_path, resource_bound=resource_bound)
    # The fixture itself is covered and sealed: certified mode publishes it.
    code, _out, err = _main(dispatch, argv, capsys)
    assert code == 0, err
    sealed = _sha(plan_path)
    plan_path.write_text(json.dumps(json.loads(plan_path.read_text()), indent=2))
    assert _sha(plan_path) != sealed
    monkeypatch.delenv("PRISMAQUANT_DEV_MODE", raising=False)
    code, out, err = _main(dispatch, argv, capsys)
    assert code == 0, err
    # The [DEV-MODE] stamps are logs: a dry run's stdout is its plan alone,
    # one JSON document (PQ #1087).
    assert "[DEV-MODE]" not in out
    assert f"[DEV-MODE] seal campaign plan differs (readset coverage at {plan_path})" in err
    # quantum_argv stamps the plan once: the resource-bound seal, or the
    # record digest it replaces in a plain plan's argv.
    assert ("[DEV-MODE] seal resource-bound plan differs" in err) is resource_bound
    assert ("[DEV-MODE] seal record plan differs (quantum 'layer-002' argv)"
            in err) is not resource_bound
    rows = json.loads(out)["rows"]
    assert [row["quantum_id"] for row in rows] == ["layer-002"]
    # The row names the files on disk by their digests, which is what the
    # quantum's byte check (joint_cost_quantum.verify_quantum_identity)
    # compares them with.
    payload = rows[0]["row"]["argv"]
    assert payload[payload.index("--plan-sha256") + 1] == _sha(plan_path)
    assert payload[payload.index("--prepared-sha256") + 1] == _sha(prepared_path)


@pytest.mark.parametrize("resource_bound", [True, False],
                         ids=["resource-plan", "plain-plan"])
def test_certified_mode_refuses_a_re_declared_plan(
        tmp_path, dispatch, capsys, resource_bound):
    plan_path, _prepared_path, argv = _campaign(tmp_path, resource_bound=resource_bound)
    plan_path.write_text(json.dumps(json.loads(plan_path.read_text()), indent=2))
    code, out, err = _main(dispatch, argv, capsys)
    assert code == dispatch.EXIT_PRECONDITION_REFUSED
    assert "[DEV-MODE]" not in out + err
    if resource_bound:
        # The row's own seal refuses first, as before #1147.
        assert "resource-bound plan differs from its quantum seal" in err
    else:
        # quantum_argv names the record's digest in certified mode, as on
        # main, and leaves the file to the quantum's byte check; the coverage
        # gap is the one main's check reported before #1147.
        report, _ = json.JSONDecoder().raw_decode(err)
        assert report['gap_count'] == 1
        assert report['gaps'][0]['detail'] == (
            f"campaign inputs: plan at {plan_path} does not hash to its sealed digest")
        assert "1 source read(s) of 1 row(s) are not declared" in err


def test_the_unused_slice_layer_manifest_stays_deleted():
    assert not hasattr(jl, "slice_layer_manifest")


# --- moved from test_dispatch_execution_plan_1191.py ----------------------------------
# A re-declared Stage B plan rides its own path, never the sealed one (PQ #1191).
#
# In dev mode (PQ #1147) the dispatcher read a row's plan from the record's
# ``campaign.plan_path`` and dispatched under the digest of the bytes it read.
# The only way to hand a row a re-declared plan was to write it over the sealed
# plan path, and every later band prepare, which reads that path against the
# sealed digest, then refused ("extended plan digest mismatch").
#
# ``--execution-plan PATH`` names the re-declared plan instead. Every
# execution-time plan read of the dispatch takes that file, the row carries
# ``--plan PATH`` with that file's digest, and the sealed plan file is never
# written. Dev mode stamps a differing digest; certified mode refuses it, as it
# refuses a re-declared plan at the sealed path.

def _redeclare(plan_path: Path, target: Path, *, resource_bound: bool) -> Path:
    """An execution plan with another resource policy, at its own path."""
    plan = json.loads(plan_path.read_text())
    if resource_bound:
        plan["stage_b_resource_policy"] = {"path": "/resource-gpu68",
                                           "sha256": "1" * 64}
    else:
        plan["source_prefetch"]["prefetch_workers"] = 2
    target.write_text(json.dumps(plan, sort_keys=True))
    return target


def _rows(out: str) -> list[dict]:
    # A dry run's stdout is its plan alone, one JSON document (PQ #1087).
    return json.loads(out)


@pytest.mark.parametrize("resource_bound", [True, False],
                         ids=["resource-plan", "plain-plan"])
def test_dev_mode_row_runs_the_execution_plan_and_keeps_the_sealed_file(
        tmp_path, dispatch, monkeypatch, capsys, resource_bound):
    plan_path, _prepared, argv = _campaign(tmp_path, resource_bound=resource_bound)
    sealed_bytes = plan_path.read_bytes()
    execution = _redeclare(plan_path, tmp_path / "execution-plan.json",
                           resource_bound=resource_bound)
    assert _sha(execution) != _sha(plan_path)
    monkeypatch.delenv("PRISMAQUANT_DEV_MODE", raising=False)
    code, out, err = _main(dispatch, [*argv, "--execution-plan", str(execution)],
                           capsys)
    assert code == 0, err
    assert "[DEV-MODE] seal execution plan differs" in err
    document = _rows(out)
    assert document["execution_plan"] == {
        "path": str(execution), "sha256": _sha(execution),
        "sealed_plan_path": str(plan_path), "sealed_plan_sha256": _sha(plan_path)}
    rows = document["rows"]
    assert [row["quantum_id"] for row in rows] == ["layer-002"]
    payload = rows[0]["row"]["argv"]
    assert payload[payload.index("--plan") + 1] == str(execution)
    assert payload[payload.index("--plan-sha256") + 1] == _sha(execution)
    # The sealed plan is never rewritten, and the record still names it.
    assert plan_path.read_bytes() == sealed_bytes
    record = json.loads(next((tmp_path / "records").glob("layer-*.json")).read_text())
    assert record["campaign"]["plan_path"] == str(plan_path)


@pytest.mark.parametrize("resource_bound", [True, False],
                         ids=["resource-plan", "plain-plan"])
def test_certified_mode_refuses_an_execution_plan_that_differs(
        tmp_path, dispatch, monkeypatch, capsys, resource_bound):
    plan_path, _prepared, argv = _campaign(tmp_path, resource_bound=resource_bound)
    execution = _redeclare(plan_path, tmp_path / "execution-plan.json",
                           resource_bound=resource_bound)
    monkeypatch.setenv("PRISMAQUANT_DEV_MODE", "0")
    code, out, err = _main(dispatch, [*argv, "--execution-plan", str(execution)],
                           capsys)
    assert code == dispatch.EXIT_PRECONDITION_REFUSED
    assert "[DEV-MODE]" not in out + err
    assert "execution plan" in err and "differs from the records' sealed plan" in err


def test_certified_mode_runs_a_byte_identical_execution_plan(
        tmp_path, dispatch, monkeypatch, capsys):
    plan_path, _prepared, argv = _campaign(tmp_path, resource_bound=True)
    execution = tmp_path / "execution-plan.json"
    execution.write_bytes(plan_path.read_bytes())
    monkeypatch.setenv("PRISMAQUANT_DEV_MODE", "0")
    code, out, err = _main(dispatch, [*argv, "--execution-plan", str(execution)],
                           capsys)
    assert code == 0, err
    payload = _rows(out)["rows"][0]["row"]["argv"]
    assert payload[payload.index("--plan") + 1] == str(execution)
    assert payload[payload.index("--plan-sha256") + 1] == _sha(plan_path)


def test_an_unreadable_execution_plan_refuses(tmp_path, dispatch, capsys):
    _plan_path, _prepared, argv = _campaign(tmp_path, resource_bound=True)
    code, _out, err = _main(
        dispatch, [*argv, "--execution-plan", str(tmp_path / "missing.json")], capsys)
    assert code == dispatch.EXIT_PRECONDITION_REFUSED
    assert "--execution-plan" in err


def test_without_the_flag_the_dry_run_names_no_execution_plan(
        tmp_path, dispatch, capsys):
    _plan_path, _prepared, argv = _campaign(tmp_path, resource_bound=True)
    code, out, err = _main(dispatch, argv, capsys)
    assert code == 0, err
    assert _rows(out)["execution_plan"] is None
