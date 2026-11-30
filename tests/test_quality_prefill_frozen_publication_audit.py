"""Actual freeze CLI, real valid plans and a coordinated filesystem winner."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from experiments import tessera_quality_prefill as cli
from prismaquant.cost_stage_checkpoint import publish_new_bytes
from prismaquant.quality_prefill_contract import COVERAGE_TYPES, MANIFEST_SCHEMA, PHASE_DAG, parse_manifest


def _manifest():
    a, b, c, commit = "a" * 64, "b" * 64, "c" * 64, "d" * 40

    def ref(name, digest=a):
        return {"path": f"/mnt/shared/qp/{name}.json", "sha256": digest}

    return {
        "schema": MANIFEST_SCHEMA,
        "experiment_id": "glm53-quality-prefill-01",
        "source": dict(model_content_sha256=a, config_sha256=b, tokenizer_sha256=c,
                       profile="glm53_flash", tensor_map_sha256=a, source_closure_sha256=b,
                       dependency_commits=[{"name": "prismaquant", "commit": commit}]),
        "producer_reader": dict(producer_commit=commit, producer_source_sha256=a,
                                reader_pin=ref("reader-pin"), packaged_contract_sha256=b,
                                recipe_resolver_version="v1.2"),
        "data": dict(calibration_id="glm-canonical-512x512", calibration_content_sha256=a,
                     capture_sha256=b, census_sha256=c, hessian_sha256=a,
                     source_execution_selectors=ref("selectors"),
                     development_dataset=ref("dev", b), confirmation_dataset=ref("confirm", c)),
        "population": dict(inventory=ref("inventory"), eligibility_ledger=ref("eligibility"),
                           pilot_roster=ref("pilot"), confirmation_roster=ref("confirmation-roster"),
                           prior_exposure_ledger=ref("exposure")),
        "menu": dict(legal_roster=ref("legal"), recipe_partitions=ref("recipes"),
                     activation_route_map=ref("routes"), immutable_region_roster=ref("immutable"),
                     control_assignments=ref("controls")),
        "screen": dict(aqua_settings=ref("aqua"), transfer_forms=ref("forms"), audit_draws=ref("draws"),
                       coverage_quotas=dict.fromkeys(COVERAGE_TYPES, 0),
                       uncertainty_rule=dict(name="bootstrap", version="v1"),
                       refinement_policy=dict(name="declared_rounds", version="v1", max_rounds=1)),
        "quality": dict(joint_probe_count=8, joint_probe_seed=0, probe_identity_sha256=a,
                        calibration_normalization="global_token_count", execution_microbatch=1,
                        arithmetic="fp32", cache_settings=ref("cache"), source_residency="resident"),
        "runtime": dict(
            gpu_identity=dict(name="NVIDIA GB10", uuid="GPU-0000", compute_capability=[12, 1]),
            image_digest="sha256:" + a, library_manifest_sha256=b,
            workload_manifests=[dict(workload_id="prefill-2048", prompt_tokens=2048, batch_size=1,
                                     concurrency=1, tensor_parallel=1, graph_mode="eager",
                                     chunked_prefill=False, manifest_sha256=a)],
            numerical_policy="fp32_reference",
            timing_policy=dict(warmup_iterations=3, measured_iterations=10, clock="cuda_event"),
            resource_policy=dict(partition_producer="pq420_producer",
                                 independent_recomputation="pq420_consumer",
                                 energy_attribution="netdata_plus_nvml")),
        "allocation": dict(byte_budgets=[100_000_000_000], prefill_budget_sweep=[2048, 32768],
                           device_constraints=ref("device"),
                           solver_limits=dict(max_seconds=600, max_states=1000000),
                           tie_policy="lowest_bytes"),
        "validation": dict(baselines=ref("baselines"),
                           development_selection_rule=dict(name="empirical_knee", version="v1"),
                           confirmation_protocol=dict(name="untouched_confirmation", version="v1"),
                           quality_thresholds=ref("quality-thresholds"),
                           performance_thresholds=ref("perf-thresholds")),
        "execution": dict(
            phases={spec.phase: dict(task_roster=dict(ref("roster-" + spec.phase), bytes=1),
                                     dependencies=list(spec.dependencies), work_limit=1, cost_limit=1)
                    for spec in PHASE_DAG},
            setup_cost_reference=ref("setup-cost"),
            native_policy=dict(dispatch="explicit-roster-v1", progress="local-log-v1"),
            retry_policy=dict(max_attempts=2), withdrawal_policy="release_after_cleanup"),
    }


def _freeze(tmp_path, name, draft_bytes):
    draft = tmp_path / f"{name}-draft.json"
    output = tmp_path / f"{name}-frozen.json"
    draft.write_bytes(draft_bytes)
    assert cli.main(["freeze", "--manifest", str(draft), "--out", str(output)]) == 0
    raw = output.read_bytes()
    assert parse_manifest(raw.decode(), mode="frozen")["identity_sha256"]
    return raw


@pytest.fixture(scope="module")
def plan_bytes(tmp_path_factory):
    directory = tmp_path_factory.mktemp("prefill-plans")
    manifest = _manifest()
    requested = json.dumps(manifest).encode()
    expected = _freeze(directory, "expected", requested)
    manifest["experiment_id"] = "quality-prefill-concurrent-winner"
    distinct = _freeze(directory, "distinct", json.dumps(manifest).encode())
    assert distinct != expected
    return requested, expected, distinct


@pytest.fixture
def plans(tmp_path, plan_bytes):
    requested, expected, distinct = plan_bytes
    draft = tmp_path / "requested.json"
    draft.write_bytes(requested)
    output = tmp_path / "contended-frozen.json"
    argv = ["freeze", "--manifest", str(draft), "--out", str(output)]
    return argv, output, expected, distinct


def _publish_at_real_publication(monkeypatch, output, winner):
    replace, link = os.replace, os.link
    observed = []

    def rendezvous(real, source, target, *args, **kwargs):
        target_path = Path(target)
        if kwargs.get("dst_dir_fd") is not None:
            target_path = Path(os.readlink(f"/proc/self/fd/{kwargs['dst_dir_fd']}")) / target_path
        if not observed and target_path == output:
            observed.append(True)
            assert publish_new_bytes(output, winner, nofollow=True)
            assert output.read_bytes() == winner
        return real(source, target, *args, **kwargs)

    monkeypatch.setattr(os, "replace", lambda *a, **kw: rendezvous(replace, *a, **kw))
    monkeypatch.setattr(os, "link", lambda *a, **kw: rendezvous(link, *a, **kw))
    return observed


@pytest.mark.parametrize("matching", [False, True])
def test_concurrent_frozen_plan_is_preserved_and_loser_refuses(plans, monkeypatch, capsys, matching):
    argv, output, expected, distinct = plans
    winner = expected if matching else distinct
    observed = _publish_at_real_publication(monkeypatch, output, winner)
    capsys.readouterr()
    code = cli.main(argv)
    captured = capsys.readouterr()
    assert observed, "fixture did not reach actual filesystem publication"
    assert output.read_bytes() == winner, "an acknowledged valid frozen plan was replaced"
    assert code == 2, "published-once freeze accepted an already published winner"
    assert "published once" in captured.err


def test_ordinary_freeze_publishes_the_actual_valid_plan(plans, capsys):
    argv, output, expected, _distinct = plans
    capsys.readouterr()
    assert cli.main(argv) == 0
    summary = json.loads(capsys.readouterr().out)
    assert output.read_bytes() == expected
    frozen = parse_manifest(expected.decode(), mode="frozen")
    assert summary["identity_sha256"] == frozen["identity_sha256"]


@pytest.mark.parametrize("matching", [False, True])
def test_existing_frozen_plan_is_refused_unchanged(plans, capsys, matching):
    argv, output, expected, distinct = plans
    winner = expected if matching else distinct
    assert publish_new_bytes(output, winner, nofollow=True)
    capsys.readouterr()
    assert cli.main(argv) == 2
    assert "published once" in capsys.readouterr().err
    assert output.read_bytes() == winner


@pytest.mark.parametrize("parent", ["relative", "alias"])
def test_freeze_output_parent_preserves_its_valid_plan(plans, tmp_path, monkeypatch, parent):
    argv, _output, expected, _distinct = plans
    if parent == "relative":
        monkeypatch.chdir(tmp_path)
        requested = Path("new-parent/frozen.json")
        actual = tmp_path / requested
    else:
        actual_parent = tmp_path / "actual-parent"
        actual_parent.mkdir()
        alias = tmp_path / "alias-parent"
        alias.symlink_to(actual_parent, target_is_directory=True)
        requested = alias / "frozen.json"
        actual = actual_parent / "frozen.json"
    argv[argv.index("--out") + 1] = str(requested)
    assert cli.main(argv) == 0
    assert actual.read_bytes() == expected
    assert parse_manifest(expected.decode(), mode="frozen")["identity_sha256"]


def test_dangling_output_leaf_is_occupied_and_refused_unchanged(plans, tmp_path, capsys):
    argv, output, _expected, _distinct = plans
    target = tmp_path / "absent-owned-target.json"
    output.symlink_to(target)
    capsys.readouterr()
    assert cli.main(argv) == 2
    assert "published once" in capsys.readouterr().err
    assert output.is_symlink()
    assert not target.exists()
