"""Synthetic rank, storage and allocation records for the resource reader."""
import copy

from prismaquant.full_engine_resource_report import (
    DOMAINS, REPORT_SCHEMA_V2, consume_full_engine_resource_report,
)
from tests.full_engine_report_fixtures import (
    CLOSED_CANDIDATE_SCRATCH, CLOSED_FIXED_SCRATCH, CLOSED_LIVE_PEAK, CLOSED_STEPS, CLOSED_UNITS,
    NON_STEP_ROWS, SUPPLIED, UNOWNED_NON_STEP_ROWS, _simultaneous_peak_of, closed_report,
    stepped, supplied as supplied, written,
)


def consume(tmp_path, report, **kwargs):
    return consume_full_engine_resource_report(written(tmp_path, report), root=tmp_path, **kwargs)


STARTUP_ID = "0:1000:2"
ACTIVATION_ID = "0:1300:1"
STARTUP_BYTES = 1024
WORKSPACE_SLOTS_BYTES = 512
FIXED_ACTIVATION_BYTES = 512
KV_BYTES = 2048
FIXED_TERM_BUDGET = 16680
KV_STORAGE_SCOPE = "actual shared CUDA backing storage, deduplicated by device/address/size"
KV_SCOPE = ("actual stock resolved KV descriptors and policy; physical storage is "
            "independently deduplicated")
STARTUP_SCOPE = ("torch.cuda.memory_allocated() after process_weights_after_loading and "
                 "lock_workspace(), beside the receipt's resident figure")


def kv_record(**overrides):
    storages = [{"device_type": "cuda", "device_id": 0, "address": 4096,
                 "bytes": KV_BYTES, "owners": ["kv_cache.0"]}]
    record = {
        "num_blocks": 2,
        "tensors": [{"size": KV_BYTES, "layers": 1, "layer_stride": KV_BYTES,
                     "block_stride": KV_BYTES // 2, "offset": 0}],
        "group_page_size_bytes": [KV_BYTES // 2],
        "storage": {"views": [{"owner": "kv_cache.0", "device_type": "cuda", "device_id": 0,
                               "address": 4096, "bytes": KV_BYTES, "storage_offset_bytes": 0,
                               "view_extent_bytes": KV_BYTES, "shape": [KV_BYTES // 2, 1],
                               "stride": [1, 1], "dtype": "torch.uint8"}],
                    "storages": storages,
                    "unique_physical_storage_bytes": sum(row["bytes"] for row in storages),
                    "scope": KV_STORAGE_SCOPE},
        "resolved_limits": {"max_model_len": 4096, "max_num_seqs": 1,
                            "max_num_batched_tokens": 1, "tensor_parallel_size": 1},
        "runtime_admission": True,
        "scope": KV_SCOPE,
    }
    record.update(overrides)
    return record


def startup_record(*, rank=0, receipt_resident_bytes=None, workspace_resident_bytes=None,
                   locked=True, **overrides):
    receipt = 4096 + STARTUP_BYTES if receipt_resident_bytes is None else receipt_resident_bytes
    slots = WORKSPACE_SLOTS_BYTES if workspace_resident_bytes is None else workspace_resident_bytes
    record = {"rank": rank,
              "memory_allocated_bytes": receipt + slots,
              "receipt_resident_bytes": receipt,
              "workspace_resident_bytes": slots,
              "workspace_locked": locked,
              "scope": STARTUP_SCOPE}
    record.update(overrides)
    return record


def fixed_terms_report(*, rank=None, world_size=None, runtime_manifest_sha256="a" * 64,
                       model_sha256="a" * 64, workload_sha256="a" * 64, startup=True, kv=True,
                       kv_geometry=True, startup_bytes=STARTUP_BYTES):
    rows = [(STARTUP_ID, 0, None, startup_bytes, "outside_units", "fixed", "resident", None),
            (ACTIVATION_ID, 12, 40, FIXED_ACTIVATION_BYTES, "escapes_unit", "fixed",
             "activation", None)]
    report = closed_report(steps=CLOSED_STEPS, rows=rows)
    observations = report["observations"]
    observations["worker_startup_records"] = (
        [startup_record(rank=0 if rank is None else rank,
                        receipt_resident_bytes=4096 + startup_bytes)] if startup else None)
    record = kv_record()
    if not kv_geometry:
        record["storage"]["unique_physical_storage_bytes"] = KV_BYTES + 2
    observations["kv_observations"] = [record] if kv else None
    domains = report["partition"]["domains"]
    for name, evidence, present in (("worker_startup", "worker_startup_records", startup),
                                    ("cache_capacity", "kv_observations", kv)):
        domains[name] = ({"state": "closed", "evidence": [evidence], "reason": None} if present
                         else {"state": "open", "evidence": [],
                               "reason": f"this capture observes no {evidence}"})
    if startup and kv:
        terms = {"fixed_resident": 4096 + startup_bytes,
                 "candidate_resident": {"unit.a": 0, "unit.b": 1600},
                 "fixed_activation": FIXED_ACTIVATION_BYTES,
                 "candidate_activation": {"unit.a": 500, "unit.b": 900},
                 "fixed_scratch": CLOSED_FIXED_SCRATCH,
                 "candidate_scratch": dict(CLOSED_CANDIDATE_SCRATCH),
                 "fixed_kv": KV_BYTES}
        for block in (report["partition"], report["derived"]):
            block["terms"] = copy.deepcopy(terms)
        for scope in (report["partition"]["scope"], report["derived"]["scope"]):
            scope["unavailable_terms"] = []
            scope["expressible"] = True
        report["derived"]["scalar_budget_bytes"] = (
            FIXED_TERM_BUDGET + startup_bytes - STARTUP_BYTES)
    if rank is not None:
        report["identity"]["run"].update(rank=rank, world_size=world_size)
    report["identity"]["run"]["model_sha256"] = model_sha256
    report["identity"]["run"]["runtime_manifest_sha256"] = runtime_manifest_sha256
    report["identity"]["run"]["workload_sha256"] = workload_sha256
    report["partition"]["identity"] = copy.deepcopy(report["identity"]["run"])
    return report


def _v2ified(report):
    report = copy.deepcopy(report)
    report["schema"] = REPORT_SCHEMA_V2
    report["partition"]["observer_allocations"] = []
    report["partition"]["scope"]["observer_allocation_count"] = 0
    report["derived"]["scope"]["observer_allocation_count"] = 0
    return report


def _v2_with_admission(report):
    report = _v2ified(report)
    report["derived"].update(
        admission=dict(closed=["history_join"], open=[name for name in DOMAINS if name != "history_join"],
                       refused=[], domains={name: "closed" if name == "history_join" else "open" for name in DOMAINS},
                       expressible=False, unclassified_allocation_count=1, uncharged_allocation_count=0,
                       verdict="open", reason="synthetic", scope="partition.domains and partition.scope"),
        fixed_resources={"state": "inexpressible"}, timing_terms=None)
    return report
