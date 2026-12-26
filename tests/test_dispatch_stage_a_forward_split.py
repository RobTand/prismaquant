"""A fresh run's forward split as native rows (PQ #738).

The package builder derives the forward split's manifests from the fresh
run's own submitted manifest; the dispatcher seals a prep row, one quantum
row per calibration partition range and one CPU join row, and submits each
only once the rows it follows have finished. These tests hold:

* The prep stages the head only; each quantum stages the head and every
  forward layer, and reads no entry another row wrote.
* The manifests preserve exact declared phase bytes.
* Every Stage A row carries the gb10 tag alone, priority 0 and its own
  manifest and template; the join is a CPU row.
* The quanta wait for the prep's record and ending; the join waits for every
  quantum's ending and receipt. The rows the native transport fixture "runs" are the
  fixture's own core calls, so the gates read real records.
* A forward walk's read-ahead depth looks up the walk, not down.

The fixture is ``test_stage_a_chain_resume``'s five-layer dense model over
five calibration rows in windows of two; the forward quanta are ``0:2`` and
``2:5``.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from prismaquant.streamed_boundary_artifacts import StreamedBoundaryArtifacts
from prismaquant.joint_adjoint_checkpoints import adjoint_space
from prismaquant.stage_a_produced_output import build_boundary_template, DECLARATION_FLAG
from staged_native_fixtures import native_staged_state
from prismaquant.stage_a_chain_resume import chain_state_path
from prismaquant.joint_head_walk_quanta import HEAD_WALK_INPUT_KEYS

from stage_a_spool_spec import stage_a_plan
from test_stage_a_chain_resume import _offline_tier_policy, _run  # noqa: F401
from test_stage_a_chain_split import RANGES

import dispatch_stage_a_split as split_dispatch
from dispatch_stage_a_split import (
    SplitDispatchRefused,
    load_round,
    readahead_depth,
    seal_forward_round,
)

TIER = "prismabuild-stage:fixture"
BUDGET = 1 << 30
LAYERS = 5
N_BATCHES = 5
FORWARD = [f"forward-{layer:03d}" for layer in range(LAYERS)]


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json(path, value) -> Path:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, sort_keys=True))
    return Path(path)


def _fresh_manifest(tmp_path, plan_sha256) -> Path:
    """The fresh run's submitted manifest: its head, its forward walk, its chain."""
    names = ["head", *FORWARD, *(f"chain-{layer:03d}" for layer in range(LAYERS - 1, -1, -1))]
    entries = [{"path": f"{tmp_path}/source/{name}.safetensors", "offset": 0,
                "bytes": 1000 * (index + 1), "sha256": None}
               for index, name in enumerate(names)]
    phases, total = [], 0
    for index, name in enumerate(names):
        total += entries[index]["bytes"]
        phases.append({"name": name, "entry_indices": [index],
                       "bytes": entries[index]["bytes"], "cumulative_bytes": total})
    path = tmp_path / "source-manifest.json.gz"
    path.write_bytes(gzip.compress(json.dumps({
        "schema": "prismaquant.prismabuild.data_manifest.v2", "mount_prefix": "/mnt/shared",
        "produced_by": {"tool": "fixture"}, "entries": entries,
        "entry_count": len(entries), "total_bytes": total,
        "annotations": {"parent_manifest_sha256": "d" * 64, "plan_sha256": plan_sha256,
                        "prepared_sha256": "b" * 64},
        "read_plan": {"phases": phases, "read_bytes": total}}).encode(), mtime=0))
    return path


def _package(tmp_path, root, **overrides):
    from tools.build_stagea_split_package import build_forward

    plan = _json(tmp_path / "plan.json", {
        **stage_a_plan(tmp_path, output_root=str(root)),
        "inputs": {key: {"path": f"{tmp_path}/walk/{key}.json", "sha256": "0" * 64}
                   for key in HEAD_WALK_INPUT_KEYS}})
    source = _fresh_manifest(tmp_path, _sha(plan))
    kwargs = dict(original_manifest=source, original_manifest_sha256=_sha(source),
                  plan={"path": str(plan), "sha256": _sha(plan)}, ranges=RANGES,
                  n_batches=N_BATCHES, group_size=2, output=tmp_path / "package")
    kwargs.update(overrides)
    return plan, build_forward(**kwargs)


def _phases(path):
    manifest = json.loads(gzip.decompress(Path(path).read_bytes()))
    return manifest, [phase["name"] for phase in manifest["read_plan"]["phases"]]


# -- the package ------------------------------------------------------------------

def test_the_prep_stages_the_head_and_each_quantum_the_forward_walk(tmp_path):
    _plan, package = _package(tmp_path, tmp_path / "run")
    assert package["ranges"] == RANGES
    _manifest, names = _phases(package["prep"]["data_manifest"]["path"])
    assert names == ["head"]
    for described, samples in zip(package["quanta"], RANGES):
        manifest, names = _phases(described["data_manifest"]["path"])
        assert names == ["head", *FORWARD]
        assert manifest["annotations"]["forward_split"] == {
            "role": "quantum", "ranges": RANGES, "n_batches": N_BATCHES, "group_size": 2}
        assert described["samples"] == samples
        assert described["source_bytes"] == sum(1000 * (index + 2)
                                                for index in range(LAYERS))
    # Every quantum reads every layer's weights: the round reads them once each.
    assert package["round_source_bytes"] == len(RANGES) * package["quanta"][0][
        "source_bytes"]


def test_the_forward_manifests_preserve_exact_phase_bytes(tmp_path):
    _plan, package = _package(tmp_path, tmp_path / "run")
    for described, names in [(package["prep"], ["head"]),
                             *((quantum, ["head", *FORWARD]) for quantum in package["quanta"])]:
        manifest, _ = _phases(described["data_manifest"]["path"])
        ranges = manifest["read_plan"]["phases"]
        assert ranges[-1]["cumulative_bytes"] == manifest["read_plan"]["read_bytes"]
        assert all(p["bytes"] == sum(manifest["entries"][i]["bytes"]
                   for i in p["entry_indices"]) for p in ranges)
        assert [item["name"] for item in ranges] == names


@pytest.mark.parametrize("ranges, match", [
    ([[0, 2], [4, 5]], "do not tile"), ([[0, 3], [3, 5]], "whole read windows")])
def test_the_builder_refuses_ranges_that_do_not_tile_whole_windows(tmp_path, ranges, match):
    from tools.build_stagea_split_package import SplitPackageRefused

    with pytest.raises(SplitPackageRefused, match=match):
        _package(tmp_path, tmp_path / "run", ranges=ranges)
    assert not (tmp_path / "package").exists()


def test_a_forward_quantum_reads_no_entry_another_row_wrote(tmp_path, monkeypatch):
    """The manifests declare no entry because a forward quantum borrows none."""
    root = tmp_path / "run"
    read = []
    prefetch = StreamedBoundaryArtifacts.prefetch

    def spied(storage, references):
        references = tuple(references)
        read.extend(str(reference.path) for reference in references)
        return prefetch(storage, references)

    monkeypatch.setattr(StreamedBoundaryArtifacts, "prefetch", spied)
    _run(root, monkeypatch, forward_split={"role": "prep", "ranges": RANGES})
    assert read == []
    for samples in RANGES:
        existing = {str(path) for path in root.rglob("*") if path.is_file()}
        read.clear()
        _run(root, monkeypatch, forward_split={"role": "quantum", "samples": samples})
        assert read, "the quantum read its own boundaries back"
        assert not set(read) & existing, f"{samples} read another row's entries"


# -- the round -----------------------------------------------------------------------

@pytest.fixture
def sealed(tmp_path, monkeypatch):
    import dispatch_joint_quanta

    root = tmp_path / "run"
    plan, _package_record = _package(tmp_path, root)
    campaign = {"plan_path": str(plan), "plan_sha256": _sha(plan),
                "prepared_path": str(tmp_path / "prepared.json"),
                "prepared_sha256": "b" * 64, "read_manifest_sha256": "d" * 64}
    spec = _json(tmp_path / "spec.json",
        {"container": {"image": "sha256:" + "0" * 64}, "env": {}})
    prefetch = _json(tmp_path / "prefetch.json",
                     {"source_prefetch": {"prefetch_lookahead": 2}})
    space = adjoint_space(root)
    base = _json(tmp_path / "template.json", build_boundary_template(
        output_prefix=space, artifact_max_bytes=BUDGET, group_size=2,
        max_entry_tensor_bytes=1 << 20, concurrent_groups=24,
        spool={"root": str(tmp_path / "native-spool"), "max_bytes": BUDGET},
        template_id="fixture-base"))
    monkeypatch.setattr(split_dispatch, "checkout_commit", lambda checkout: "c" * 40)
    monkeypatch.setattr(split_dispatch, "implementation_sha256", lambda checkout: "1" * 64)
    document = seal_forward_round(timeout_s=3600,
        round_dir=tmp_path / "round", checkout=tmp_path / "checkout",
        forward_package=tmp_path / "package" / "forward-package.json", campaign=campaign,
        spec=spec, prefetch_override=prefetch, base_template=base, tier=TIER,
        template_prefix="fixture-forward", artifact_budget_bytes=BUDGET,
        chain_regime={"chain_batch_size": 1, "chain_probe_fusion": "off"},
        seconds_per_layer=100.0, n_probes=4, python="/venv/bin/python")
    return {"root": root, "round": tmp_path / "round", "document": document, "space": space}


def _payload(row):
    return row["row"]["argv"][row["row"]["argv"].index("prismaquant.joint_adjoint_capture") + 1:]


def _flag(argv, flag):
    return argv[argv.index(flag) + 1]


def _envelope(row):
    return row["row"]


def test_a_sealed_forward_round_names_every_row(sealed):
    document = sealed["document"]
    rows = {row["name"]: row for row in document["rows"]}
    labels = ["forward-samples-000000-000002", "forward-samples-000002-000005"]
    assert list(rows) == ["forward-prep", *labels, "forward-join"]
    assert document["labels"] == labels and document["ranges"] == RANGES
    assert load_round(sealed["round"]) == document
    prep = _payload(rows["forward-prep"])
    assert _flag(prep, "--forward-split-prep") == "0:2,2:5"
    assert "--resume-chain-state-sha256" not in prep and "--forward-recovery" not in prep
    for label, (start, stop) in zip(labels, RANGES):
        payload = _payload(rows[label])
        assert _flag(payload, "--forward-split-quantum") == f"{start}:{stop}"
        assert _flag(payload, "--chain-batch-size") == "1"
        assert "--forward-split-prep" not in payload
    templates = set()
    for name in ["forward-prep", *labels]:
        envelope = _envelope(rows[name])
        assert envelope["tags"] == ["gb10"]
        assert str(envelope["priority"]) == "0"
        assert envelope["timeout_s"] == 3600
        assert "--host-class" not in envelope and "--measurement" not in envelope
        templates.add(json.loads(Path(_flag(envelope["argv"], DECLARATION_FLAG)).read_text())["template_id"])
        # A forward walk reads up: two layers ahead of the one it reads.
        depth = rows[name]["reader"]["depth"]
        if name != "forward-prep":
            ahead = {row["reading"]: row["ahead"] for row in depth["rows"]}
            assert ahead["forward-001"] == ["forward-002", "forward-003"]
    assert len(templates) == 3
    join = rows["forward-join"]["row"]["argv"]
    assert rows["forward-join"]["row"]["demand"] == {"gpu": 0, "cpu": 2, "mem_gb": 8}
    assert join == [
        "/venv/bin/python", "-m", "prismaquant.stage_a_forward_split",
        "--output-root", str(sealed["root"]),
        "--receipt", str(sealed["round"] / "joins" / "forward-join.json")]


from native_dispatch_fixture import FakeNative


def test_each_forward_row_waits_for_the_rows_it_follows(sealed, tmp_path, monkeypatch):
    from prismaquant.joint_cost_stage_a import _write_split_receipt
    from prismaquant.stage_a_forward_split import join_forward_split

    round_dir, root, space = sealed["round"], sealed["root"], sealed["space"]
    labels = sealed["document"]["labels"]
    fake = FakeNative(monkeypatch)

    def go(*names):
        return fake.stage(round_dir, list(names), load_round=split_dispatch.load_round, require_ready=split_dispatch.require_ready)

    with pytest.raises(SplitDispatchRefused, match="native state unavailable"):
        go(labels[0])
    go("forward-prep")
    with pytest.raises(SplitDispatchRefused, match="running"):
        go(labels[0])
    fake.finish(fake.submitted[-1])
    with pytest.raises(SplitDispatchRefused, match="no forward split prep"):
        go(labels[0])
    _write_split_receipt(space, _run(root, monkeypatch, forward_split={
        "role": "prep", "ranges": RANGES}))
    go(*labels)
    with pytest.raises(SplitDispatchRefused, match="running"):
        go("forward-join")
    for key, samples in zip(fake.submitted[-2:], RANGES):
        fake.finish(key)
        with pytest.raises(SplitDispatchRefused, match="left no receipt"):
            go("forward-join")
        _write_split_receipt(space, _run(root, monkeypatch, forward_split={
            "role": "quantum", "samples": samples}))
    go("forward-join")
    join_forward_split(space)
    assert chain_state_path(space).is_file()


def test_a_failed_forward_prep_holds_the_quanta(sealed, tmp_path, monkeypatch):
    fake = FakeNative(monkeypatch)
    fake.stage(sealed["round"], ["forward-prep"], load_round=split_dispatch.load_round, require_ready=split_dispatch.require_ready)
    fake.finish(fake.submitted[-1], returncode=3)
    with pytest.raises(SplitDispatchRefused, match="failed"):
        fake.stage(sealed["round"], [sealed["document"]["labels"][0]], load_round=split_dispatch.load_round, require_ready=split_dispatch.require_ready)


def test_the_forward_readahead_depth_looks_up_the_walk():
    def entry(name, size):
        return {"path": f"/m/{name}", "offset": 0, "bytes": size}

    entries = [entry("head.safetensors", 5), entry("0.safetensors", 100),
               entry("1.safetensors", 100), entry("2.safetensors", 100)]
    phases = [{"name": "head", "entry_indices": [0]},
              {"name": "forward-000", "entry_indices": [1]},
              {"name": "forward-001", "entry_indices": [2]},
              {"name": "forward-002", "entry_indices": [3]}]
    depth = readahead_depth({"entries": entries, "read_plan": {"phases": phases}}, 2)
    reach = {row["reading"]: row["reach_bytes"] for row in depth["rows"]}
    assert reach == {"head": 200, "forward-000": 200, "forward-001": 100, "forward-002": 0}


def test_forward_prep_refuses_content_with_an_old_seal(tmp_path, monkeypatch):
    from prismaquant import stage_a_forward_split

    root = tmp_path / "run"
    space = adjoint_space(root)
    _run(root, monkeypatch, forward_split={"role": "prep", "ranges": RANGES})
    path = stage_a_forward_split.prep_record_path(space)
    record = stage_a_forward_split.read_prep_record(space)
    record["n_probes"] += 1
    _json(path, record)

    with pytest.raises(stage_a_forward_split.ForwardSplitRefused) as exc:
        stage_a_forward_split.read_prep_record(space)
    assert str(exc.value) == f"{path} does not seal its own content"


# Forward group samples stay in execution metadata, not shared read-set identity (#1171).
@pytest.mark.parametrize("ranges", [RANGES, list(reversed(RANGES))])
def test_forward_groups_have_one_complete_manifest_identity(tmp_path, ranges):
    _plan, package = _package(tmp_path, tmp_path / "run", ranges=ranges)
    records = package["quanta"]
    wires = [Path(row["data_manifest"]["path"]).read_bytes() for row in records]
    assert len(set(wires)) == 1, "group samples must not change shared read-set bytes"
    assert len({row["data_manifest"]["sha256"] for row in records}) == 1
    assert [row["samples"] for row in records] == RANGES
    for wire in wires:
        manifest = json.loads(gzip.decompress(wire))
        assert [phase["name"] for phase in manifest["read_plan"]["phases"]] == ["head", *FORWARD]
        assert manifest["annotations"]["forward_split"] == {
            "role": "quantum", "ranges": RANGES,
            "n_batches": N_BATCHES, "group_size": 2,
        }
    prep = json.loads(gzip.decompress(Path(package["prep"]["data_manifest"]["path"]).read_bytes()))
    assert [phase["name"] for phase in prep["read_plan"]["phases"]] == ["head"]
    assert prep["annotations"]["forward_split"]["ranges"] == RANGES


def test_group_manifest_metadata_is_independently_owned(tmp_path):
    from tools.build_stagea_split_package import forward_manifests

    _plan, package = _package(tmp_path, tmp_path / "run")
    wire = Path(package["quanta"][0]["data_manifest"]["path"]).read_bytes()
    original = json.loads(gzip.decompress(wire))
    _prep, groups = forward_manifests(original, ranges=RANGES,
                                      n_batches=N_BATCHES, group_size=2)
    first, second = groups.values()
    first["annotations"]["forward_split"]["ranges"][0][1] = 999
    assert second["annotations"]["forward_split"]["ranges"] == RANGES
