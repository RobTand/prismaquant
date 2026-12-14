"""The evidence record of one GB10 reclaim reading, and the rule that qualifies it (PQ #3352).

``test_reclaim_readings_gb10`` frees bytes through a reclaimer and reads the
cgroup, the device allocator and the host. A passing run proves nothing later
unless it keeps what it read, so each case writes one
``reclaim_evidence_<case>.json``.

Two of the three readings are scoped: the cgroup's committed bytes belong to
this test's own cgroup, and the device allocator's reservation belongs to this
process. The third, the host's available memory, is the whole host's, and
other processes move it. A host rise is evidence of the reclaimer's effect
only as far as the two scoped readings account for it. The part they do not
account for is another process's, in either direction. When that part is more
than half of what was freed (the midpoint the probe holds each reading to),
the host reading is contaminated and the record does not qualify. A record
without the device, the driver or the cgroup that it was read on does not
qualify either.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

SCHEMA = "prismaquant.reclaim_evidence/1"
#: The GB10's CUDA compute capability (Blackwell, the contract's ``sm_121``).
GB10_CAPABILITY = [12, 1]
#: What one reading holds: the cgroup's, the device allocator's and the host's.
READING = {"committed", "anon_shmem", "shmem", "anon", "reserved", "allocated", "available", "per_cpu_free"}
FIELDS = {"schema", "reclaimer", "freed_bytes", "declared_lowers", "device", "cgroup", "before", "after",
          "settled", "drops", "reading_grain_bytes", "unqualified"}


def evidence_dir(tmp_path) -> Path:
    """Bazel's undeclared outputs, else ``PQ_RECLAIM_EVIDENCE_DIR``, else the test's own directory."""
    return Path(os.environ.get("TEST_UNDECLARED_OUTPUTS_DIR") or os.environ.get("PQ_RECLAIM_EVIDENCE_DIR") or tmp_path)


def unqualified(record) -> list[str]:
    """Why ``record`` is not evidence of its reclaimer's effect. Empty when it qualifies."""
    reasons = []
    device, cgroup = record.get("device") or {}, record.get("cgroup") or {}
    if not (device.get("name") and device.get("driver_version")):
        reasons.append(f"no device name or driver version: {device}")
    if device.get("capability") != GB10_CAPABILITY:
        reasons.append(f"the device does not report the GB10 capability {GB10_CAPABILITY}: {device}")
    if not (cgroup.get("scope") and cgroup.get("pid") in (cgroup.get("pids") or ())):
        reasons.append(f"no cgroup scope that holds the measuring process: {cgroup}")
    readings = [record.get(name) or {} for name in ("before", "after")]
    if not all(reading.keys() == READING and all(type(v) is int for v in reading.values()) for reading in readings):
        reasons.append(f"a reading before or after the free is incomplete: {readings}")
        return reasons
    before, after = readings
    freed = record.get("freed_bytes")
    if type(freed) is not int or freed <= 0:
        reasons.append(f"no freed payload: {freed!r}")
        return reasons
    scoped = before["committed"] - after["committed"] + before["reserved"] - after["reserved"]
    unexplained = after["available"] - before["available"] - scoped
    if 2 * abs(unexplained) > freed:
        reasons.append(
            f"the host reading rose {after['available'] - before['available']} bytes and the cgroup and the device "
            f"allocator released {scoped}: {unexplained} bytes moved for another process, more than half of the "
            f"{freed} freed")
    return reasons


def evidence(case, *, device, cgroup, before, after, settled, freed, declared, grain) -> dict:
    """One case's record, with the verdict of :func:`unqualified` in it."""
    record = dict(
        schema=SCHEMA, reclaimer=case, freed_bytes=freed, declared_lowers=sorted(declared),
        device=device, cgroup=cgroup, before=before, after=after, settled=settled,
        drops={"committed": before["committed"] - after["committed"],
               "reserved": before["reserved"] - after["reserved"],
               "available": after["available"] - before["available"]},
        reading_grain_bytes=grain)
    return record | {"unqualified": unqualified(record)}


def write_evidence(directory, record) -> Path:
    """Write ``record`` as ``reclaim_evidence_<case>.json`` in ``directory``."""
    assert record.keys() == FIELDS, sorted(record.keys() ^ FIELDS)
    Path(directory).mkdir(parents=True, exist_ok=True)
    path = Path(directory) / f"reclaim_evidence_{record['reclaimer']}.json"
    path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return path
