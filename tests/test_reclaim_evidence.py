"""The reclaim evidence record and its qualification rule, on synthetic readings (PQ #3352).

No CUDA and no cgroup: ``test_reclaim_readings_gb10`` takes the real readings.
One CPU worker and less than 1 MiB of data.
"""
import json

import pytest

from reclaim_evidence import FIELDS, SCHEMA, evidence, evidence_dir, unqualified, write_evidence

GIB = 1 << 30
FREED = 768 << 20
DEVICE = dict(name="NVIDIA GB10", capability=[12, 1], total_memory=128 * GIB, uuid="GPU-0", integrated=True,
              torch="2.14.0+cu130", cuda="13.0", driver_version="NVRM version: NVIDIA UNIX Open Kernel Module 595.84")
CGROUP = dict(scope="/sys/fs/cgroup/probe.scope", pid=7, pids=[7])


def record(committed_drop=0, reserved_drop=0, host_rise=0):
    def reading(committed, reserved, available):
        return dict(committed=committed, anon_shmem=committed, shmem=committed, anon=0, reserved=reserved,
                    allocated=reserved, available=available, per_cpu_free=0)

    after = reading(2 * GIB - committed_drop, 2 * GIB - reserved_drop, 64 * GIB + host_rise)
    return evidence("render_stream", device=DEVICE, cgroup=CGROUP, before=reading(2 * GIB, 2 * GIB, 64 * GIB),
                    after=after, settled=dict(available=after["available"], per_cpu_free=0, seconds=2.0),
                    freed=FREED, declared={"committed", "available"}, grain=1 << 20)


@pytest.mark.parametrize("scoped", ["committed", "reserved"])
def test_a_host_rise_that_a_scoped_reading_accounts_for_qualifies_and_is_kept(tmp_path, scoped):
    clean = record(host_rise=FREED, **{f"{scoped}_drop": FREED})
    assert clean["unqualified"] == [] and clean.keys() == FIELDS and clean["schema"] == SCHEMA
    assert clean["drops"] == {"committed": 0, "reserved": 0, "available": FREED} | {scoped: FREED}
    assert (clean["freed_bytes"], clean["declared_lowers"]) == (FREED, ["available", "committed"])
    path = write_evidence(tmp_path / "not-made-yet", clean)
    assert path == tmp_path / "not-made-yet" / "reclaim_evidence_render_stream.json"
    assert json.loads(path.read_text(encoding="utf-8")) == clean


@pytest.mark.parametrize("readings", [
    dict(host_rise=FREED),                             # the host rose and nothing scoped was released
    dict(host_rise=2 * FREED, committed_drop=FREED),   # another process freed as much again
    dict(host_rise=0, reserved_drop=FREED),            # another process took what was released
    dict(host_rise=FREED // 2 + 1),                    # one byte past the midpoint
    dict(host_rise=-FREED),                            # the host fell and nothing scoped moved
])
def test_a_host_shift_from_another_process_is_not_evidence(tmp_path, readings):
    contaminated = record(**readings)
    assert len(contaminated["unqualified"]) == 1 and "another process" in contaminated["unqualified"][0]
    # The record is kept with its verdict: contaminated evidence is not dropped, and it is not qualified.
    assert json.loads(write_evidence(tmp_path, contaminated).read_text(encoding="utf-8"))["unqualified"]


def test_a_host_shift_of_at_most_the_midpoint_is_within_what_the_probe_resolves():
    assert record(host_rise=FREED, committed_drop=FREED // 2)["unqualified"] == []
    assert record(host_rise=FREED // 2, reserved_drop=FREED)["unqualified"] == []


@pytest.mark.parametrize("change", [
    dict(device=DEVICE | dict(name="")),
    dict(device=DEVICE | dict(driver_version=None)),
    dict(device=DEVICE | dict(capability=[8, 9])),               # another device
    dict(device=DEVICE | dict(capability=None)),
    dict(device=None),
    dict(cgroup=CGROUP | dict(scope="")),
    dict(cgroup=CGROUP | dict(pids=[8])),                        # the scope does not hold this process
    dict(cgroup=None),
    dict(freed_bytes=0),
    dict(freed_bytes=True),
    dict(before={"committed": 2 * GIB}),
    dict(after=None),
])
def test_a_record_without_its_device_cgroup_or_readings_does_not_qualify(change):
    clean = record(host_rise=FREED, committed_drop=FREED)
    assert unqualified(clean) == [] and unqualified(clean | change)


def test_a_reading_that_is_not_an_integer_does_not_qualify():
    clean = record(host_rise=FREED, reserved_drop=FREED)
    assert unqualified(clean | dict(after=clean["after"] | dict(available=float(clean["after"]["available"]))))


def test_evidence_goes_to_the_declared_directory_first(tmp_path, monkeypatch):
    monkeypatch.delenv("TEST_UNDECLARED_OUTPUTS_DIR", raising=False)
    monkeypatch.delenv("PQ_RECLAIM_EVIDENCE_DIR", raising=False)
    assert evidence_dir(tmp_path) == tmp_path
    monkeypatch.setenv("PQ_RECLAIM_EVIDENCE_DIR", str(tmp_path / "named"))
    assert evidence_dir(tmp_path) == tmp_path / "named"
    monkeypatch.setenv("TEST_UNDECLARED_OUTPUTS_DIR", str(tmp_path / "bazel"))
    assert evidence_dir(tmp_path) == tmp_path / "bazel"
