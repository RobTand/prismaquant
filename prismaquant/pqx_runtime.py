"""The pinned vllm-pqx runtime contract and live census, read by PACT pricing and promotion (principle 14).

PrismaQuant derives every resident byte and dispatch rule of the PQX lane from ``vllm_pqx.runtime_contract``; it
restates none of them. ``contract()`` imports the pinned module lazily (only the PQX lane needs it) and refuses a
contract whose canonical digest, schema or dispatch scope differs from the pin. Two commits can publish one contract, so
it also hashes the Python files of the package that was imported, from a checkout or from a wheel.

``MODULE.bazel`` pins the same commit as an archive for Bazel. When the pin moves to a commit that GitHub does not serve yet,
its ``sha256`` stays a placeholder of zeros, which Bazel refuses. After the merge of that commit in vllm-pqx, one change sets the archive ``sha256``,
and, if the merged commit is another one, the commit in ``MODULE.bazel``, in ``PIN`` and in ``docs/ARCHITECTURE.md``. ``source_sha256`` changes only if a file does.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache
from pathlib import Path

from .digests import DIRECT_ASCII_LAX, provisioning_tree_sha256

# Pinned vllm-pqx v0.3.1 candidate (depends on pqx-ext>=0.4.1); contract() checks the digest.
PIN = dict(package="vllm_pqx", commit="fbbbdd073ee7f5353df4c720392d535047fa1e13",
           schema="vllm_pqx.urtq1_runtime_contract.v1",
           contract_sha256="7bae4c67a6b8c90acc6b129126f4dad70ac337b71c9913b058af6fbf3db639f5",
           source_sha256="3f0b959ba884505a172c6cfb3750b0149bbdbadc24d227a9b3b9bc84312feb0e")
PIN_V2 = dict(package="vllm_pqx", commit="39edcd79de9c6373bccb65e5df397e74da799c04",
              schema="vllm_pqx.urtq1_runtime_contract.v2",
              contract_sha256="0bf23998b4fc32adcb8609b4a31d81b01c2eba523241a9371b4a5d8b0aa9ae55",
              source_sha256="1b64214ba74be81b398e50a9db10bbd1850dbfb39bfce8ac9f52f585c601bd3c")
PIN_MXL1 = dict(package="vllm_pqx", commit="5aea786cc265ea9735048cdf7e884c33b7247593", schema="vllm_pqx.mxl1.v1",
                contract_sha256="96bcc12a6a0f3bff242d65bb9e3d5846f1fd7476673cd10f9d4b07923e2c2e35",
                source_sha256="a54cea4951d558ca3b329add2d056718b4d602c0ac229c76f23f8d2997fdb0fe")
# The pqx-ext wheels that can serve each reader, by reader commit and target. All are cp314, the Python of the serving images.
APPROVED_WHEELS = {
    PIN["commit"]: {  # the published pqx-ext v0.4.1
        "cuda-aarch64": "b6b7961eee6b83277290a3dc2da80ea03628b1654d781ea27d7f75f024f328b3",
        "cuda-x86_64": "543ce867d550d5cc02cce26897837a8b9b09efc05c61fb54cb8b31201c240e17",
        "rocm-x86_64": "fa2c6a6679513c0db3db8115c6725667fd154e851b958dda02ba70c508ec1087"},
    PIN_V2["commit"]: {  # pqx-ext 1e1fcfb. No other target has an approved wheel.
        "cuda-aarch64": "2b001aeec9057aff8044c3f1ae5506f87d1777861f1fdd59e35a91dbc3612779"},
    PIN_MXL1["commit"]: {  # pqx-ext#51, commit 15a83cb
        "cuda-aarch64": "bccee4a5c50013b7014a2b8db00f8a23cf983ddcff0752c21a007487eb7b8c23",
        "cuda-x86_64": "c10a0cdc31734289103435e1d64d5bda93b8c1cd38e559135211f4c10d5ae636",
        "rocm-x86_64": "97d57ba7a4f209fe14192463cce5bb42e6d168c5943eafb9863d5116ea786cc9"},
}
# Exact ServingTarget platforms whose compiled device kernels each wheel target carries (sm_121 is GB10 aarch64 only).
WHEEL_PLATFORMS = {
    "cuda-aarch64": frozenset(("sm_120", "sm_120a", "sm_121", "sm_121a")),
    "cuda-x86_64": frozenset(("sm_80", "sm_86", "sm_89", "sm_90", "sm_90a", "sm_100", "sm_100a", "sm_120", "sm_120a")),
    "rocm-x86_64": frozenset(("gfx1100", "gfx1151", "gfx1201")),
}
V2_WHEEL_SHA256, MXL1_WHEEL_SHA256 = (APPROVED_WHEELS[pin["commit"]]["cuda-aarch64"] for pin in (PIN_V2, PIN_MXL1))  # on a Spark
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


def _hash_package_sources(folder):
    """One digest for the names and the bytes of all Python files of a package folder."""
    return provisioning_tree_sha256(sorted((p.relative_to(folder).as_posix(), p.read_bytes()) for p in Path(folder).rglob("*.py")))


package_source_sha256 = cache(_hash_package_sources)
_v2_source = ContextVar("pqx_v2_source", default=_hash_package_sources)


@contextmanager
def pricing_scope():
    """Read the pinned package once for a complete menu. Recheck it at the next bind."""
    token = _v2_source.set(cache(_hash_package_sources))
    reader = _mxl1_reader.set(cache(_check_mxl1_reader))
    try:
        yield
    finally:
        _mxl1_reader.reset(reader)
        _v2_source.reset(token)


def identity():
    """What a priced solve and its release record about the runtime, after the checks of :func:`contract`."""
    contract()
    return dict(PIN)


def contract():
    """The pinned ``vllm_pqx.runtime_contract`` module, after the digest, schema, dispatch-scope and package source checks."""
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
    found = package_source_sha256(str(Path(rc.__file__).parent))
    _check_contract(found == PIN["source_sha256"], f"the installed package is not the source of commit {PIN['commit']}: {found}")
    return rc


def contract_v2():
    """Verify both tables in the opt-in reader. Its package has a separate source pin."""
    from vllm_pqx import runtime_contract as rc

    table = getattr(rc, "URTQ1_RUNTIME_CONTRACT_V2", {})
    _check_contract(contract_digest(rc.URTQ1_RUNTIME_CONTRACT) == PIN["contract_sha256"]
                    and contract_digest(table) == PIN_V2["contract_sha256"]
                    and table["schema"] == PIN_V2["schema"] and table["abi_version"] == 2
                    and table["capability_token"] == "urtq1_quarter_rates_v1"
                    and table["codebook_sha256"] == "d0d291f668ab6bcbb2cabbccd99f262229078c37f5248d646d843372b3b6d01a",
                    "the installed ABI 2 contract differs from the pin")
    found = _v2_source.get()(Path(rc.__file__).parent)
    _check_contract(found == PIN_V2["source_sha256"], f"the installed package differs from {PIN_V2['commit']}: {found}")
    return rc


def _check_mxl1_reader():
    """Verify the MXL1 capability, both URTQ1 tables and the entire reader package."""
    from vllm_pqx import runtime_contract as rc

    table = getattr(rc, "MXL1_RUNTIME_CONTRACT", {})
    _check_contract(contract_digest(table) == PIN_MXL1["contract_sha256"] and table.get("schema") == PIN_MXL1["schema"]
                    and table.get("rotation") == "none"
                    and contract_digest(rc.URTQ1_RUNTIME_CONTRACT) == PIN["contract_sha256"]
                    and contract_digest(rc.URTQ1_RUNTIME_CONTRACT_V2) == PIN_V2["contract_sha256"]
                    and _v2_source.get()(Path(rc.__file__).parent) == PIN_MXL1["source_sha256"],
                    "MXL1 reader differs from the pin")
    return rc


_mxl1_reader = ContextVar("pqx_mxl1_reader", default=_check_mxl1_reader)


def contract_mxl1():
    return _mxl1_reader.get()()


def identity_v2():
    contract_v2()
    return dict(PIN_V2)


def identity_mxl1():
    contract_mxl1()
    return dict(PIN_MXL1)


def wheel_target(runtime):
    """The target of the approved wheel that ``runtime`` names for its reader commit. Refuse each other digest."""
    target = next((t for t, digest in APPROVED_WHEELS[runtime["commit"]].items() if digest == runtime.get("wheel_sha256")), None)
    _check_contract(target is not None, f"no approved wheel digest for the reader {runtime['commit']}: {runtime.get('wheel_sha256')}")
    return target


def verify_extension_wheel(wheel_path):
    """Verify the loaded ``pqx_ext._urtq`` binary matches ``wheel_path`` byte-for-byte and return its wheel SHA-256."""
    from zipfile import ZipFile

    from pqx_ext import _urtq

    from .digests import file_sha256hex

    wheel = Path(wheel_path)
    binary = Path(_urtq.__file__)
    with ZipFile(wheel) as archive:
        _check_contract(binary.read_bytes() == archive.read("pqx_ext/" + binary.name),
                        "unexpected loaded URTQ extension")
    return file_sha256hex(wheel)


def urtq_leaf_resident_k4(in_features, out_features, k4, bias):
    return contract_v2().urtq1_leaf_bytes_k4(in_features, out_features, k4, bias_itemsize=bias)


def _census_contract(rc):
    """Use the verified reader that owns the live plugin, with PQX 1.0 as the default."""
    from vllm_pqx import runtime_contract

    _check_contract(rc is None or rc is runtime_contract, "census contract differs from the loaded reader")
    if hasattr(rc, "MXL1_RUNTIME_CONTRACT"):
        return contract_mxl1()
    return contract_v2() if hasattr(rc, "URTQ1_RUNTIME_CONTRACT_V2") else contract()


def require_activation_precision_contract(*, rc=None):
    """Return the pinned per-leaf prefill activation capability table, failing closed on older readers."""
    return _census_contract(rc).URTQ1_RUNTIME_CONTRACT["activation_precision"]


def bias_itemsize(unit, *, rc=None):
    """Bias bytes per output from the contract table; a unit without a bias has none."""
    if not unit.get("has_bias", False):
        return 0
    sizes = (rc or contract()).URTQ1_RUNTIME_CONTRACT["leaf"]["bias_itemsize_by_dtype"]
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


def census(root, *, device=None, rc=None):
    """``(resident bytes, route counts)`` of one rank's live module tree, read through the pinned plugin APIs.

    ``resident_tensors(root, recurse=True, device=device)`` returns one owning tensor per live storage; bytes are the
    storages' lengths in this process. Pass ``device="cuda"`` (or ``"cuda:0"``) when reconciling GPU VRAM against
    solver ``resident_by_rank`` so CPU-offloaded ``embed_tokens`` or pinned-host PLE buffers are excluded. Workspace
    is a separate scope and is not included."""
    from vllm_pqx import ops

    _census_contract(rc)
    tensors = ops.resident_tensors(root, recurse=True, device=device)
    return sum(t.untyped_storage().nbytes() for t in tensors), ops.urtq1_route_census(root)


def resident_bytes_by_device(root, *, rc=None):
    """Deduplicated live storage bytes partitioned by device string (e.g. ``cuda:0`` vs ``cpu``)."""
    from vllm_pqx import ops

    _census_contract(rc)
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
