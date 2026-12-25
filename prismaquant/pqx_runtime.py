"""The pinned vllm-pqx runtime contract and live census, read by PACT pricing and promotion (principle 14).

PrismaQuant derives every resident byte and dispatch rule of the PQX lane from ``vllm_pqx.runtime_contract``; it
restates none of them. ``contract()`` imports the pinned module lazily (only the PQX lane needs it) and refuses a
contract whose canonical digest, schema or dispatch scope differs from the pin.
"""

from .digests import DIRECT_ASCII_LAX

# The commit names the vllm-pqx tree of the contract (v0.3.0, depends on pqx-ext>=0.4.0). Set it again when that tree gets its GitHub commit; contract() checks the digest.
PIN = dict(package="vllm_pqx", commit="4efca75bff3166baf4d87bad0a676d10471ee848",
           schema="vllm_pqx.urtq1_runtime_contract.v1",
           contract_sha256="0ecb379ee19f5325d53413efac10307560f5ed9283762cd81b83ab26f8769de0")
GATE_SCOPE, ROUTE_CENSUS_API = "bind_time_static_route_census", "vllm_pqx.ops.urtq1_route_census"
ACTIVATION_CONTRACT = "per_leaf_prefill_activation_v2"
ACTIVATION_CAPABILITY_TOKEN = "per_leaf_activation_precision_v2"
ACTIVATION_CENSUS_API = "vllm_pqx.ops.urtq1_activation_census"
ALLOCATOR_CENSUS_SCOPE = "same_process_post_load_allocator_census"


def _check_contract(ok, where):
    if not ok:
        raise ValueError(f"PQX runtime contract: {where}")


def contract_digest(table):
    return DIRECT_ASCII_LAX.sha256(table)  # sorted keys, compact separators: the pinned recipe


def contract():
    """The pinned ``vllm_pqx.runtime_contract`` module, after the digest, schema and dispatch-scope checks."""
    from vllm_pqx import runtime_contract as rc

    table = rc.URTQ1_RUNTIME_CONTRACT
    _check_contract(contract_digest(table) == PIN["contract_sha256"] and table["schema"] == PIN["schema"]
             and table["abi_version"] == 1, "the installed contract differs from the pin")
    _check_contract(table["dispatch"]["gate_scope"] == GATE_SCOPE and table["dispatch"]["route_census_api"] == ROUTE_CENSUS_API,
             "the dispatch gate is not the bind-time static route census")
    ap = table.get("activation_precision")
    _check_contract(
        table.get("activation_contract") == ACTIVATION_CONTRACT
        and isinstance(ap, dict)
        and ap.get("capability_token") == ACTIVATION_CAPABILITY_TOKEN
        and ap.get("census_api") == ACTIVATION_CENSUS_API,
        "the installed contract lacks the pinned per-leaf prefill activation capability",
    )
    return rc


def require_activation_precision_contract():
    """Return the pinned per-leaf prefill activation capability table, failing closed on older readers."""
    return contract().URTQ1_RUNTIME_CONTRACT["activation_precision"]


def bias_itemsize(unit):
    """Bias bytes per output from the contract table; a unit without a bias has none."""
    if not unit.get("has_bias", False):
        return 0
    sizes = contract().URTQ1_RUNTIME_CONTRACT["leaf"]["bias_itemsize_by_dtype"]
    _check_contract(unit.get("bias_dtype") in sizes, f"bias_dtype {unit.get('bias_dtype')!r}")
    return sizes[unit["bias_dtype"]]


def urtq_leaf_resident(in_features, out_features, k2, bias):
    return contract().urtq1_leaf_bytes(in_features, out_features, k2, bias_itemsize=bias)


def moe_table_bytes(local_experts, roles, global_experts):
    return contract().urtq1_moe_table_bytes(local_experts, roles, global_experts)


def native_fp_moe_table_bytes(local_bucket_b_experts, global_experts):
    return contract().native_fp_moe_table_bytes(local_bucket_b_experts, global_experts)


def moe_slab_bytes(plane_sizes):
    """Exact single-slab backing of ordered plane lengths: 256 B slots, 0 B base slack, no chunk cap."""
    return contract().urtq1_moe_slab_bytes(plane_sizes)


def stacked_admitted(codecs):
    return contract().stacked_codec_set_admitted(tuple(codecs))


def census(root, *, device=None):
    """``(resident bytes, route counts)`` of one rank's live module tree, read through the pinned plugin APIs.

    ``resident_tensors(root, recurse=True, device=device)`` returns one owning tensor per live storage; bytes are the
    storages' lengths in this process. Pass ``device="cuda"`` (or ``"cuda:0"``) when reconciling GPU VRAM against
    solver ``resident_by_rank`` so CPU-offloaded ``embed_tokens`` or pinned-host PLE buffers are excluded. Workspace
    is a separate scope and is not included."""
    from vllm_pqx import ops

    contract()
    tensors = ops.resident_tensors(root, recurse=True, device=device)
    return sum(t.untyped_storage().nbytes() for t in tensors), ops.urtq1_route_census(root)


def resident_bytes_by_device(root):
    """Deduplicated live storage bytes partitioned by device string (e.g. ``cuda:0`` vs ``cpu``)."""
    from vllm_pqx import ops

    contract()
    return ops.resident_bytes_by_device(root, recurse=True)


def device_memory_census(device=None):
    """``(allocated_bytes, reserved_bytes)`` on the active CUDA/HIP allocator for ``device``."""
    import torch

    return int(torch.cuda.memory_allocated(device)), int(torch.cuda.memory_reserved(device))


def require_reserved_delta(reserved_bytes, allocated_bytes, *, max_reserved_delta_bytes, resident_bytes=None):
    """Bound allocator fragmentation: ``0 <= reserved_bytes - allocated_bytes <= max_reserved_delta_bytes``.
    When ``resident_bytes`` is supplied, also require ``allocated_bytes >= resident_bytes`` in the same accounting scope."""
    _check_contract(
        type(reserved_bytes) is int and type(allocated_bytes) is int and type(max_reserved_delta_bytes) is int
        and allocated_bytes >= 0 and reserved_bytes >= allocated_bytes and max_reserved_delta_bytes >= 0,
        "invalid reserved/allocated memory census bounds",
    )
    if resident_bytes is not None:
        _check_contract(type(resident_bytes) is int and resident_bytes >= 0 and allocated_bytes >= resident_bytes,
                        f"allocated_bytes {allocated_bytes} B is below live resident_bytes {resident_bytes} B")
    delta = reserved_bytes - allocated_bytes
    _check_contract(delta <= max_reserved_delta_bytes,
                    f"reserved delta {delta} B exceeds max {max_reserved_delta_bytes} B")


def require_census(resident, routes, expected_resident, *, urtq_selected,
                   reserved_bytes=None, allocated_bytes=None, max_reserved_delta_bytes=None):
    """The 0 B gate: exact resident equality, native URTQ1 routes for an URTQ1 assignment, no fallback route,
    and an optional allocator ``reserved_bytes - allocated_bytes`` fragmentation ceiling."""
    _check_contract(resident == expected_resident, f"resident delta {resident - expected_resident} B")
    fallback = sum(counts.get("fallback", 0) for counts in routes.values())
    native = routes.get("urtq1", {}).get("native", 0)
    _check_contract(fallback == 0, f"{fallback} fallback routes")
    _check_contract(not urtq_selected or native >= 1, "an URTQ1 assignment has no native URTQ1 route")
    if max_reserved_delta_bytes is not None:
        _check_contract(reserved_bytes is not None and allocated_bytes is not None,
                        "reserved_bytes and allocated_bytes are required when max_reserved_delta_bytes is set")
        require_reserved_delta(reserved_bytes, allocated_bytes, max_reserved_delta_bytes=max_reserved_delta_bytes,
                               resident_bytes=resident)
