"""Check additive fields and required extensions in resource and runtime records."""
import copy

import pytest

from full_engine_resource_report_fixtures import _v2_with_admission, consume, supplied
from runtime_provenance_fixtures import relation_fixture
from serving_scope_fixtures import emitted, joined
from prismaquant.record_fields import admit_fields
from prismaquant.runtime_price_primitives import RuntimePriceError

MU = "must_understand"


def test_the_helper_accepts_an_additive_field_and_returns_the_record():
    record = {"a": 1, "b": 2, "added": {"x": 1}}
    assert admit_fields(record, "r", required=("a",), optional=("b",),
                        error=ValueError) is record


@pytest.mark.parametrize("record,message", [
    ({"b": 2}, "missing field"),
    ([1, 2], "JSON object"),
    ({"a": 1, "new": 1, MU: ["new"]}, "must-understand"),
    ({"a": 1, MU: "new"}, MU),
    ({"a": 1, MU: ["b", "b"]}, MU),
    ({"a": 1, MU: [""]}, MU),
])
def test_the_helper_refuses_on_what_the_reader_needs(record, message):
    class Refused(Exception):
        pass

    with pytest.raises(Refused, match=message):
        admit_fields(record, "r", required=("a",), optional=("b",), error=Refused)


def test_a_must_understand_field_the_reader_knows_is_read():
    admit_fields({"a": 1, "b": 2, MU: ["a", "b"]}, "r", required=("a",),
                 optional=("b",), error=ValueError)


def _v2():
    return _v2_with_admission(supplied())


def _additive_report():
    report = _v2()
    report["producer_note"] = "prose"
    report["identity"]["producer"] = {"commit": "abc"}
    report["identity"]["run"]["host_hint"] = "gb10"
    report["execution"]["cuda_graphs"] = "off"
    report["reference"]["catalog"] = "none"
    report["workload"]["seed"] = 7
    report["observations"]["next_observation"] = {"schema": "pqx.next.v1"}
    report["observations"]["torch_allocations"][0]["stream"] = 7
    report["derived"]["next_verdict"] = {}
    report["partition"]["scope"]["observer_note"] = "prose"
    report["partition"]["membership"][0]["site"] = {"frame": "f"}
    return report


def test_a_report_with_additive_fields_recomputes_the_same_verdict(tmp_path):
    assert _v2()["partition"]["membership"], "the fixture must carry a membership row"
    assert consume(tmp_path, _additive_report()) == consume(tmp_path, _v2())


def test_a_report_missing_a_consumed_field_is_still_refused(tmp_path):
    report = _v2()
    del report["partition"]["membership"][0]["bytes"]
    with pytest.raises(RuntimePriceError, match="bytes"):
        consume(tmp_path, report)


def test_a_report_with_a_retyped_consumed_field_is_still_refused(tmp_path):
    report = _v2()
    report["partition"]["membership"][0]["bytes"] = "12"
    with pytest.raises(RuntimePriceError, match="expected integer"):
        consume(tmp_path, report)


def test_a_rank_without_its_world_is_still_refused(tmp_path):
    report = _v2()
    report["identity"]["run"]["rank"] = 1
    with pytest.raises(RuntimePriceError, match="world_size"):
        consume(tmp_path, report)


@pytest.mark.parametrize("where", [
    "report", "observations", "derived", "membership", "allocation", "run",
])
def test_a_report_field_marked_must_understand_is_refused(tmp_path, where):
    report = _additive_report()
    target, name = {
        "report": (report, "producer_note"),
        "observations": (report["observations"], "next_observation"),
        "derived": (report["derived"], "next_verdict"),
        "membership": (report["partition"]["membership"][0], "site"),
        "allocation": (report["observations"]["torch_allocations"][0], "stream"),
        "run": (report["identity"]["run"], "host_hint"),
    }[where]
    target[MU] = [name]
    with pytest.raises(RuntimePriceError, match="must-understand"):
        consume(tmp_path, report)


def test_a_keyed_domain_table_stays_exact(tmp_path):
    """Domain names are values the consumer recomputes, not fields it may skip."""
    report = _v2()
    report["partition"]["domains"]["next_domain"] = copy.deepcopy(
        report["partition"]["domains"]["history_join"])
    with pytest.raises(RuntimePriceError, match="expected exactly fields"):
        consume(tmp_path, report)


@pytest.mark.parametrize("where,required", [
    ("runtime", ("image", "execution", "gpu")),
    ("execution", ("mode", "execution_mode", "tensor_parallel")),
    ("gpu", ("uuid", "capability")),
])
def test_observed_runtime_fields_are_required_and_extensions_are_explicit(emitted, where, required):
    runtime = emitted.panel["runtime"]
    record = runtime if where == "runtime" else runtime[where]
    added = {**record, "clock_policy": "locked"}
    admitted = admit_fields(added, where, required=required, error=RuntimePriceError)
    assert {k: admitted[k] for k in required} == {k: record[k] for k in required}
    for field in required:
        partial = added.copy()
        del partial[field]
        with pytest.raises(RuntimePriceError, match=field):
            admit_fields(partial, where, required=required, error=RuntimePriceError)
    with pytest.raises(RuntimePriceError, match="must-understand"):
        admit_fields({**added, MU: ["clock_policy"]}, where, required=required, error=RuntimePriceError)


def test_observed_execution_retains_the_declared_scope(joined, emitted):
    declared, observed = joined
    expected = declared["execution"]
    execution = {**observed["runtime"]["execution"], "capture_sizes": [1]}
    admitted = admit_fields(execution, "execution", required=tuple(expected), error=RuntimePriceError)
    assert {k: admitted[k] for k in expected} == expected
    runtime = emitted.panel["runtime"]
    target = emitted.context["serving_context"]
    assert runtime["image"] == target["runtime_image"]
    assert runtime["gpu"]["uuid"] == emitted.context["gpu_identity"]
    assert runtime["execution"]["mode"] == target["residency"] == expected["mode"]
    assert runtime["execution"]["execution_mode"] == target["execution_mode"] == expected["execution_mode"]
    assert runtime["execution"]["tensor_parallel"] == expected["tensor_parallel"] == 1
