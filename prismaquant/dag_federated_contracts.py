"""Contracts for public routed experts on the fleet DAG. The controller owns all durable state."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, fields
from enum import StrEnum
from fractions import Fraction
import re
from types import MappingProxyType

from .contract_checks import Contract, strict_json_loads
from .digests import DIRECT_UTF8_STRICT, bytes_sha256hex
from .trust_policy_env import required_offline_env
from .vendored_pin_contract import VendoredPromptEncoderPin, _repo_member

_check = Contract(prefix="federated: ")

_FED_TILE = 16
_FED_HALF_MASK = 0xAAAA
_FED_MARKER_BYTES = 4
FEDERATED_URTQ_RATES = (1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 8)
_FED_QUARTER_SPECS = {0.5: 0x5555, 0.75: 0x7777, 1.25: 0x1111, 1.75: 0x7777}
FEDERATED_URTQ_QUARTER_RATES = tuple(_FED_QUARTER_SPECS)
FEDERATED_URTQ_RATES_V11 = tuple(sorted(FEDERATED_URTQ_RATES + FEDERATED_URTQ_QUARTER_RATES))
_FED_RATE_WORDS = {r: int(_FED_TILE * r) for r in FEDERATED_URTQ_RATES_V11}
_FED_RATE_NAMES = {r: f"URTQ1_KA{int(r)}_M{_FED_QUARTER_SPECS.get(r, _FED_HALF_MASK if type(r) is float else 0):04X}"
                   for r in FEDERATED_URTQ_RATES_V11}
_FED_NAME_RATES = {name: r for r, name in _FED_RATE_NAMES.items()}


def fed_is_v11_quarter_rate(rate) -> bool:
    return type(rate) is float and rate in _FED_QUARTER_SPECS


def fed_urtq_rate(rate):
    if type(rate) not in (int, float) or rate not in _FED_RATE_WORDS or (type(rate) is float and rate.is_integer()):
        raise ValueError(f"invalid URTQ1 rate {rate!r}")
    return rate


def fed_format_urtq_name(rate) -> str:
    return _FED_RATE_NAMES[fed_urtq_rate(rate)]


def fed_parse_urtq_name(fmt):
    if not (isinstance(fmt, str) and fmt in _FED_NAME_RATES):
        raise ValueError(f"invalid URTQ1 format {fmt!r}")
    return _FED_NAME_RATES[fmt]


def fed_urtq_linear_disk_bytes(k: int, n: int, rate) -> int:
    if not all(type(d) is int and d > 0 and d % _FED_TILE == 0 for d in (k, n)):
        raise ValueError(f"urtq1_unaligned_shard: K={k} N={n}")
    words = _FED_RATE_WORDS[fed_urtq_rate(rate)]
    trellis = 2 * (k // _FED_TILE) * (n // _FED_TILE) * words
    if fed_is_v11_quarter_rate(rate) and max(k, n, trellis // 4) >= 2**31:
        raise ValueError("invalid URTQ1 plan dimensions or word count exceed int32")
    return trellis + 2 * (k + n) + _FED_MARKER_BYTES


class CampaignStatus(StrEnum):
    PENDING_APPROVAL = "PENDING_APPROVAL"
    APPROVED = "APPROVED"
    ALREADY_PUBLISHED = "ALREADY_PUBLISHED"


class AcceptanceMode(StrEnum):
    MODE_A_TRUSTED_REENCODE = "MODE_A_TRUSTED_REENCODE"
    MODE_B_QUORUM_DISABLED = "MODE_B_QUORUM_DISABLED"


@dataclass(frozen=True)
class HardwareParityReceipt:
    """Facts from a verified, single-class comparison on the trusted fleet."""

    receipt_sha256: str
    hardware_class_sha256: str
    compared_cells: int
    mismatched_cells: int


def validate_acceptance_mode(
    mode: AcceptanceMode = AcceptanceMode.MODE_A_TRUSTED_REENCODE, *,
    operator_signed_override: bool = False, hardware_class_sha256: str | None = None,
    parity_receipt: HardwareParityReceipt | None = None,
) -> AcceptanceMode:
    mode = AcceptanceMode(mode)
    if mode is AcceptanceMode.MODE_B_QUORUM_DISABLED:
        if operator_signed_override is not True or not isinstance(parity_receipt, HardwareParityReceipt):
            _check.fail("Mode B needs operator approval and a hardware parity receipt")
        _check.sha256(parity_receipt.receipt_sha256, where="parity receipt")
        _check.sha256(hardware_class_sha256, where="hardware class")
        _check.require(parity_receipt.hardware_class_sha256 == hardware_class_sha256, "wrong hardware class")
        _check.integer(parity_receipt.compared_cells, where="compared cells", minimum=1)
        _check.integer(parity_receipt.mismatched_cells, where="mismatched cells", minimum=0, maximum=0)
    return mode


class ModeACellState(StrEnum):
    BIND_EXISTING_B2 = "BIND_EXISTING_B2"
    REQUIRE_TRUSTED_B2_RESCORE = "REQUIRE_TRUSTED_B2_RESCORE"
    BIND_RESCORED_TRUSTED_B2 = "BIND_RESCORED_TRUSTED_B2"
    TRIGGER_BOUNDED_RESOLVE = "TRIGGER_BOUNDED_RESOLVE"
    ESCALATE_FULL_TRUSTED_ENCODE = "ESCALATE_FULL_TRUSTED_ENCODE"


@dataclass(frozen=True)
class ModeACellDecision:
    state: ModeACellState
    resolve_round: int
    bound_wire_sha256: str | None = None


@dataclass(frozen=True)
class Dsv41CellPlane:
    """One full leaf|format.plane key, safetensors header fields and original payload."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    data: bytes

    def __post_init__(self) -> None:
        _check.string(self.name, where="plane name")
        _check.string(self.dtype, where="plane dtype")
        _check.require(type(self.shape) is tuple and all(type(n) is int and n > 0 for n in self.shape),
                       "invalid plane shape")
        _check.require((self.shape == ()) == self.name.endswith(".urtq1"), "only urtq1 must be scalar")
        _check.require(type(self.data) is bytes and self.data, "missing plane bytes")


def compute_dsv41_cell_wire_sha256(planes: Sequence[Dsv41CellPlane]) -> str:
    """Hash the v1 prefix and compact UTF-8 JSON array of four records in full tensor name order."""
    _check.require(len(planes) == 4 and all(isinstance(p, Dsv41CellPlane) for p in planes), "expected four planes")
    leaf, _, tail = planes[0].name.partition("|")
    fmt = tail.partition(".")[0]
    _check.string(leaf, where="leaf")
    fed_parse_urtq_name(fmt)
    expected = {f"{leaf}|{fmt}.{suffix}" for suffix in ("ext.trellis", "urtq1", "su", "sv")}
    _check.require({p.name for p in planes} == expected, "expected four distinct planes of one DSV4.1 cell")
    records = [(p.name, p.dtype, p.shape, len(p.data), bytes_sha256hex(p.data))
               for p in sorted(planes, key=lambda p: p.name)]
    return bytes_sha256hex(b"pq.dsv41.cell.wire.v1\x00" + DIRECT_UTF8_STRICT.encoded(records))


def verify_b2_digest_pin(b2_row_wire_sha256: str, trusted_pool_wire_sha256: str) -> None:
    _check.sha256(b2_row_wire_sha256, where="B2 wire_sha256")
    _check.sha256(trusted_pool_wire_sha256, where="trusted wire_sha256")
    _check.require(b2_row_wire_sha256 == trusted_pool_wire_sha256, "B2 wire_sha256 differs from the trusted pool")


def verify_dsv41_stage8_render_rebind(
    file_cells: Mapping[str, str], decisions_by_cell: Mapping[str, ModeACellDecision], *,
    new_render_file: str, new_tensors_sha256: str,
) -> dict[str, str]:
    """Supply every cell ID and trusted wire digest from the new file. Publish only the returned render pin."""
    _check.string(new_render_file, where="render file")
    _check.sha256(new_tensors_sha256, where="tensors_sha256")
    _check.require(file_cells, "empty trusted render file")
    binding = (ModeACellState.BIND_EXISTING_B2, ModeACellState.BIND_RESCORED_TRUSTED_B2)
    for cell, digest in file_cells.items():
        decision = decisions_by_cell.get(cell)
        if (not isinstance(decision, ModeACellDecision) or decision.state not in binding
                or decision.bound_wire_sha256 is None):
            _check.fail(f"unbound Stage 8 cell {cell}")
        verify_b2_digest_pin(decision.bound_wire_sha256, digest)
    return dict(file=new_render_file, tensors_sha256=new_tensors_sha256)


def resolve_mode_a_cell(
    candidate_wire_sha256: str, trusted_wire_sha256: str, *, trusted_guard_passed: bool,
    resolve_round: int, max_resolve_rounds: int, b2_row_wire_sha256: str | None = None,
    assignment_within_tolerance: bool | None = None,
) -> ModeACellDecision:
    """Use the scored candidate pin. The trusted verdict covers wire, full Gram and the FP64 row guard.

    Supply the new RenderB2 row and the assignment verdict together after a divergent render.
    Only a binding decision exposes a wire digest for the final assignment.
    """
    _check.sha256(candidate_wire_sha256, where="candidate wire_sha256")
    _check.sha256(trusted_wire_sha256, where="trusted wire_sha256")
    _check.integer(resolve_round, where="resolve_round", minimum=0)
    _check.integer(max_resolve_rounds, where="max_resolve_rounds", minimum=0)
    _check.require(type(trusted_guard_passed) is bool, "missing trusted guard verdict")
    if b2_row_wire_sha256 is not None:
        verify_b2_digest_pin(b2_row_wire_sha256, trusted_wire_sha256)
    if trusted_guard_passed:
        if candidate_wire_sha256 == trusted_wire_sha256:
            return ModeACellDecision(ModeACellState.BIND_EXISTING_B2, resolve_round, trusted_wire_sha256)
        if b2_row_wire_sha256 is None:
            _check.require(assignment_within_tolerance is None, "tolerance requires a trusted B2 row")
            return ModeACellDecision(ModeACellState.REQUIRE_TRUSTED_B2_RESCORE, resolve_round)
        _check.require(type(assignment_within_tolerance) is bool, "missing assignment tolerance verdict")
        if assignment_within_tolerance:
            return ModeACellDecision(ModeACellState.BIND_RESCORED_TRUSTED_B2, resolve_round, trusted_wire_sha256)
    if resolve_round < max_resolve_rounds:
        return ModeACellDecision(ModeACellState.TRIGGER_BOUNDED_RESOLVE, resolve_round + 1)
    return ModeACellDecision(ModeACellState.ESCALATE_FULL_TRUSTED_ENCODE, resolve_round)


@dataclass(frozen=True, kw_only=True)
class TrustedPoolSealContract:
    """Use canonical pool IDs. Check the input to both Stage 4 export and the Stage 5 served gate."""

    candidate_pool_id: str
    candidate_manifest_sha256: str
    trusted_pool_id: str
    trusted_manifest_sha256: str
    trusted_pool_sealed: bool

    def __post_init__(self) -> None:
        _check.string(self.candidate_pool_id, where="candidate pool")
        _check.string(self.trusted_pool_id, where="trusted pool")
        _check.sha256(self.candidate_manifest_sha256, where="candidate manifest")
        _check.sha256(self.trusted_manifest_sha256, where="trusted manifest")
        _check.require(self.trusted_pool_sealed is True and self.candidate_pool_id != self.trusted_pool_id
                       and self.candidate_manifest_sha256 != self.trusted_manifest_sha256,
                       "a new sealed trusted pool and a new manifest are required")

    def verify_release_input(self, pool_id: str, manifest_sha256: str) -> None:
        _check.require((pool_id, manifest_sha256) == (self.trusted_pool_id, self.trusted_manifest_sha256),
                       "release input differs from the sealed trusted pool")


class FederatedDagStage(StrEnum):
    TRUSTED_CAPTURE_AND_QUALIFICATION = "TRUSTED_CAPTURE_AND_QUALIFICATION"
    TRUSTED_DEPTH_PILOTS_AND_PARITY = "TRUSTED_DEPTH_PILOTS_AND_PARITY"
    TRUSTED_EXPERT_INPUT_PREP = "TRUSTED_EXPERT_INPUT_PREP"
    FEDERATED_CANDIDATE_COLLECTION = "FEDERATED_CANDIDATE_COLLECTION"
    SCHEDULED_TRUSTED_VERIFICATION = "SCHEDULED_TRUSTED_VERIFICATION"
    CANDIDATE_POOL_SEAL = "CANDIDATE_POOL_SEAL"
    TRUSTED_RENDER_B2_AND_SOLVE = "TRUSTED_RENDER_B2_AND_SOLVE"
    MODE_A_TRUSTED_REENCODE_AND_SEAL = "MODE_A_TRUSTED_REENCODE_AND_SEAL"
    TRUSTED_EXPORT_SERVED_GATE_AND_PUBLISH = "TRUSTED_EXPORT_SERVED_GATE_AND_PUBLISH"


class DagModelFamily(StrEnum):
    """Qwen4 uses pact_campaign_wire and pact_campaign_reconcile.
    DeepSeek extends pqx_dsv41_dag unit.json through solve, export, served KL and shipcard.
    """

    QWEN4_WIRE_CATALOG = "QWEN4_WIRE_CATALOG"
    DSV41_UNIT_JSON = "DSV41_UNIT_JSON"


MODEL_FAMILY_BY_PROFILE = MappingProxyType({
    "qwen4_exp": DagModelFamily.QWEN4_WIRE_CATALOG,
    "deepseek_v41": DagModelFamily.DSV41_UNIT_JSON,
})


def validate_dag_stage_order(
    family: DagModelFamily, stages: Sequence[FederatedDagStage] | Mapping[FederatedDagStage, Iterable[FederatedDagStage]],
) -> None:
    """Check an ordered plan or its actual stage-to-parents map. Each stage needs its predecessor."""
    family = DagModelFamily(family)
    order = tuple(FederatedDagStage)
    if not isinstance(stages, Mapping):
        _check.require(tuple(stages) == order, f"invalid stage order for {family}")
        return
    _check.require(set(stages) == set(order), f"incomplete stage graph for {family}")
    for i, stage in enumerate(order):
        parents = set(stages[stage])
        _check.require(parents <= set(order[:i]) and (not i or order[i - 1] in parents),
                       f"invalid dependencies for {stage}")


@dataclass(frozen=True)
class CandidateCellRecord:
    """Persist a worker claim and object reference. Only the DAG verify_queue checks its contents."""

    leaf: str
    rate: int | float
    worker_key_id: str
    wire_sha256: str
    byte_size: int
    wire_path_or_ref: str
    guard_rejected: bool
    state: str = "CANDIDATE_COLLECTED"

    def __post_init__(self) -> None:
        _check.require(self.state == "CANDIDATE_COLLECTED", "a worker cannot assert acceptance")
        _check.string(self.leaf, where="leaf")
        fed_urtq_rate(self.rate)
        _check.string(self.worker_key_id, where="worker_key_id")
        _check.sha256(self.wire_sha256, where="wire_sha256")
        _check.integer(self.byte_size, where="byte_size", minimum=1)
        _check.string(self.wire_path_or_ref, where="wire_path_or_ref")
        _check.require(type(self.guard_rejected) is bool, "missing worker guard verdict")


def verify_rejection_payload_contract(
    cell: CandidateCellRecord, *, observed_wire_sha256: str, observed_byte_size: int, trusted_guard_rejected: bool,
) -> None:
    """Check independent observations for every upload. A confirmed rejection still belongs in the pool."""
    _check.integer(observed_byte_size, where="observed_byte_size", minimum=1)
    _check.require((observed_wire_sha256, observed_byte_size) == (cell.wire_sha256, cell.byte_size),
                   "uploaded wire differs from the worker claim")
    _check.require(trusted_guard_rejected is cell.guard_rejected, "trusted guard differs from the worker claim")


class VolunteerEventKind(StrEnum):
    POLL_FAILURE = "POLL_FAILURE"
    RELEASE_FAILURE = "RELEASE_FAILURE"
    EXPLICIT_FAILURE = "EXPLICIT_FAILURE"
    COMMIT_FAILURE = "COMMIT_FAILURE"
    HOST_YIELD = "HOST_YIELD"  # LeaseYield exit code 75.
    VERIFICATION_REJECTED = "VERIFICATION_REJECTED"


class VolunteerRoute(StrEnum):
    REQUEUE = "REQUEUE"
    ROUTE_TRUSTED_FLUX_FALLBACK = "ROUTE_TRUSTED_FLUX_FALLBACK"


@dataclass(frozen=True)
class VolunteerCellState:
    non_yield_failure_count: int = 0
    route: VolunteerRoute = VolunteerRoute.REQUEUE

    def __post_init__(self) -> None:
        _check.integer(self.non_yield_failure_count, where="non_yield_failure_count", minimum=0)
        object.__setattr__(self, "route", VolunteerRoute(self.route))


def handle_volunteer_event(
    state: VolunteerCellState, event: VolunteerEventKind, *, max_non_yield_failures: int,
) -> VolunteerCellState:
    """Apply each controller event once. A late yield cannot cancel fallback.

    G2. BOINC results are advisory only. Never pass them to this function.
    """
    _check.integer(max_non_yield_failures, where="max_non_yield_failures", minimum=1)
    count = state.non_yield_failure_count + (VolunteerEventKind(event) is not VolunteerEventKind.HOST_YIELD)
    if count >= max_non_yield_failures:
        return VolunteerCellState(count, VolunteerRoute.ROUTE_TRUSTED_FLUX_FALLBACK)
    return VolunteerCellState(count, state.route)


def _check_attempt(logical_cell_id: str, attempt_id: str) -> None:
    _check.string(logical_cell_id, where="logical_cell_id")
    _check.string(attempt_id, where="attempt_id")


def commit_logical_cell_winner(
    logical_cell_id: str, attempt_id: str, *, trusted_verification_passed: bool,
    claim_if_unset: Callable[[str, str], int],
) -> bool:
    """After Stage 5 verification, claim the cell in one atomic update WHERE winner IS NULL."""
    _check_attempt(logical_cell_id, attempt_id)
    _check.require(trusted_verification_passed is True, "winner requires trusted Stage 5 verification")
    changed = claim_if_unset(logical_cell_id, attempt_id)
    return _check.integer(changed, where="winner row count", minimum=0, maximum=1) == 1


def release_logical_cell_winner_on_failure(
    logical_cell_id: str, attempt_id: str, state: VolunteerCellState, event: VolunteerEventKind, *,
    max_non_yield_failures: int, release_if_owner: Callable[[str, str, VolunteerCellState], int],
) -> tuple[bool, VolunteerCellState]:
    """In one transaction, release_if_owner must set winner = NULL and save next_state
    only WHERE id = ? AND winner = ?. Discard next_state if the update matched no row.
    """
    _check_attempt(logical_cell_id, attempt_id)
    next_state = handle_volunteer_event(state, event, max_non_yield_failures=max_non_yield_failures)
    changed = release_if_owner(logical_cell_id, attempt_id, next_state)
    return _check.integer(changed, where="release row count", minimum=0, maximum=1) == 1, next_state


@dataclass(frozen=True, kw_only=True)
class PoolStorageSnapshot:
    """Use zfs get -Hp used,available on the pool root. Set pool_used_bytes to used and
    pool_total_bytes to used + available. This excludes RAIDZ parity. Avoid raw zpool SIZE/ALLOC.
    Exclude claims already on disk.
    """

    pool_name: str
    pool_total_bytes: int
    pool_used_bytes: int
    ops_reserve_bytes: int
    dataset_quota_bytes: int
    dataset_used_bytes: int
    fs_total_bytes: int
    fs_used_bytes: int
    outstanding_unmaterialized_claims_bytes: int
    ceiling_fraction: float | Fraction = 0.88

    def __post_init__(self) -> None:
        _check.string(self.pool_name, where="pool_name")
        for item in fields(self):
            if item.name.endswith("_bytes"):
                _check.integer(getattr(self, item.name), where=item.name, minimum=0)
        _check.require(self.dataset_quota_bytes > 0,
                       "dataset_quota_bytes must be > 0 (set an explicit ZFS quota instead of 0/unlimited)")
        _check.require(0 < Fraction(str(self.ceiling_fraction)) <= Fraction(88, 100), "invalid storage ceiling")


def compute_admissible_bytes(snapshot: PoolStorageSnapshot) -> int:
    ceiling = Fraction(str(snapshot.ceiling_fraction))
    headroom = min(
        int(snapshot.pool_total_bytes * ceiling) - snapshot.pool_used_bytes - snapshot.ops_reserve_bytes,
        snapshot.dataset_quota_bytes - snapshot.dataset_used_bytes,
        int(snapshot.fs_total_bytes * ceiling) - snapshot.fs_used_bytes,
    )
    return max(0, headroom - snapshot.outstanding_unmaterialized_claims_bytes)


def check_single_reservation_accounting(
    snapshot: PoolStorageSnapshot, *, ledger_unmaterialized_bytes: int, reconciler_subtraction_bytes: int,
) -> None:
    """Pass gross capacity to Reconciler._claims or use the governor's net result directly."""
    _check.integer(ledger_unmaterialized_bytes, where="ledger_unmaterialized_bytes", minimum=0)
    _check.integer(reconciler_subtraction_bytes, where="reconciler_subtraction_bytes", minimum=0)
    deductions = snapshot.outstanding_unmaterialized_claims_bytes, reconciler_subtraction_bytes
    _check.require(deductions in ((ledger_unmaterialized_bytes, 0), (0, ledger_unmaterialized_bytes)),
                   f"{snapshot.pool_name} must subtract outstanding claims exactly once")


@dataclass(frozen=True, kw_only=True)
class DatasetDurabilityCheck:
    """Check the writer's mount root, its parent and the reservation for a nonempty job."""

    zfs_sync_property: str
    expected_mount_target: str
    findmnt_target: str
    st_dev: int
    parent_st_dev: int
    output_bytes: int
    expected_source_dataset: str | None = None
    mounted_source_dataset: str | None = None

    def __post_init__(self) -> None:
        _check.require(self.zfs_sync_property == "standard", "campaign ZFS requires sync=standard")
        _check.absolute_posix_path(self.expected_mount_target, where="expected_mount_target")
        _check.integer(self.st_dev, where="st_dev", minimum=0)
        _check.integer(self.parent_st_dev, where="parent_st_dev", minimum=0)
        _check.require(self.findmnt_target == self.expected_mount_target and self.st_dev != self.parent_st_dev,
                       "campaign dataset mount is missing or incorrect")
        if self.expected_source_dataset is not None or self.mounted_source_dataset is not None:
            _check.string(self.expected_source_dataset, where="expected_source_dataset")
            _check.string(self.mounted_source_dataset, where="mounted_source_dataset")
            _check.require(self.mounted_source_dataset == self.expected_source_dataset, "wrong mounted dataset")
        _check.integer(self.output_bytes, where="output_bytes", minimum=1)


def estimate_campaign_peak_bytes(
    *, base_weight_bytes: int, rolling_gram_bytes: int, cold_expert_gram_bytes: int,
    candidate_pool_bytes: int, trusted_pool_bytes: int, export_bytes: int, scratch_bytes: int,
    retry_bytes: int, zfs_overhead_bytes: int, base_weight_refcount: int = 1,
) -> int:
    """Round each share up. The cold subset of the rolling Grams needs a second copy for priors."""
    _check.integer(base_weight_refcount, where="base_weight_refcount", minimum=1)
    _check.integer(base_weight_bytes, where="base_weight_bytes", minimum=0)
    allocations = (rolling_gram_bytes, cold_expert_gram_bytes, candidate_pool_bytes, trusted_pool_bytes,
                   export_bytes, scratch_bytes, retry_bytes, zfs_overhead_bytes)
    other = sum(_check.integer(size, where="campaign allocation", minimum=0) for size in allocations)
    _check.require(cold_expert_gram_bytes <= rolling_gram_bytes, "cold Grams exceed the rolling window")
    weights = (base_weight_bytes + base_weight_refcount - 1) // base_weight_refcount
    return weights + other


@dataclass(frozen=True, kw_only=True)
class CampaignTrustPolicy:
    """The audited profile can retain source bytes outside the runtime tree. It grants no execution rights."""

    allow_trust_remote_code: bool = False
    offline_only: bool = True
    allow_auto_map_json: bool = False
    allow_repo_py_files: bool = False
    allow_pickle_bin: bool = False
    require_vendored_prompt_encoder: bool = True
    allow_inert_source_py_bytes_only: bool = True
    operator_signed_override: bool = False
    profile_id: str | None = None

    def __post_init__(self) -> None:
        if self.profile_id is not None:
            _check.string(self.profile_id, where="profile_id")
            _check.require(self.profile_id in MODEL_FAMILY_BY_PROFILE, "unknown audited profile")
        _check.require(self.allow_trust_remote_code is False and self.offline_only is True
                       and self.allow_auto_map_json is False and self.allow_pickle_bin is False
                       and self.require_vendored_prompt_encoder is True and self.allow_inert_source_py_bytes_only is True
                       and type(self.operator_signed_override) is bool, "unsafe campaign trust policy")
        family = MODEL_FAMILY_BY_PROFILE[self.profile_id] if self.profile_id is not None else None
        _check.require(self.allow_repo_py_files is False or
                       (self.allow_repo_py_files is True and family is DagModelFamily.DSV41_UNIT_JSON),
                       "only an audited source profile can retain Python files")

    @classmethod
    def public_default(cls) -> CampaignTrustPolicy:
        return cls()

    @classmethod
    def audited_profile(cls, profile_id: str) -> CampaignTrustPolicy:
        _check.string(profile_id, where="profile_id")
        family = MODEL_FAMILY_BY_PROFILE.get(profile_id)
        return cls(profile_id=profile_id, allow_repo_py_files=family is DagModelFamily.DSV41_UNIT_JSON)


def verify_inert_source_py_bytes(
    policy: CampaignTrustPolicy, source: bytes, *, expected_sha256: str, source_on_import_path: bool,
) -> None:
    """Check the same bytes used for identity or export against the approved source manifest."""
    _check.require(policy.allow_repo_py_files and source_on_import_path is False and type(source) is bytes,
                   "checkpoint Python must remain inert and outside the import path")
    _check.sha256(expected_sha256, where="source pin")
    _check.require(bytes_sha256hex(source) == expected_sha256, "checkpoint source digest SHA-256 mismatch")


def validate_vendored_prompt_encoder_pin(
    pin: VendoredPromptEncoderPin, *, policy: CampaignTrustPolicy, upstream_relpath: str,
    upstream_source: bytes, vendored_source: bytes, source_on_import_path: bool,
) -> str:
    """Return only the reviewed module name. Never load or execute a checkpoint file."""
    _check.require(pin.profile_id == policy.profile_id and pin.upstream_relpath == upstream_relpath,
                   "prompt encoder profile or path differs")
    verify_inert_source_py_bytes(policy, upstream_source, expected_sha256=pin.upstream_sha256,
                                source_on_import_path=source_on_import_path)
    _check.require(type(vendored_source) is bytes and vendored_source == upstream_source,
                   "vendored prompt encoder differs from the reviewed source")
    return pin.vendored_module_path


_CROSS_REPO_CLASS = re.compile(r"(?:[\w.-]+/)?[\w.-]+--[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+")
_MAX_JSON_DEPTH = 128


def _check_repo_json(value: object, path: str) -> None:
    stack = [iter((value,))]
    while stack:
        try:
            item = next(stack[-1])
        except StopIteration:
            stack.pop()
            continue
        if isinstance(item, (dict, list)):
            _check.require(len(stack) <= _MAX_JSON_DEPTH, f"excessive JSON depth in {path}")
            if isinstance(item, dict):
                for key in ("auto_map", "custom_pipelines"):
                    _check.require(key not in item, f"{path} contains {key}")
                item = item.values()
            stack.append(iter(item))
        elif isinstance(item, str):
            _check.require(not _CROSS_REPO_CLASS.fullmatch(item), f"{path} contains a cross-repo class")
        else:
            _check.require(item is None or type(item) in (bool, int, float), f"invalid JSON in {path}")


def scan_repo_manifest_for_rce_risks(
    file_inventory: Iterable[str | Mapping[str, object]], json_contents_by_path: Mapping[str, object],
    policy: CampaignTrustPolicy,
) -> tuple[str, ...]:
    """Reject unsafe or incomplete input. Return audited Python paths for separate inert-byte verification.

    Supply all JSON files as source bytes, JSON text or strictly decoded documents.
    Audited staging must remove unused auto_map and custom_pipelines entries before this check.
    """
    paths: set[str] = set()
    inert = []
    for entry in file_inventory:
        path = _repo_member(entry.get("path") if isinstance(entry, Mapping) else entry)
        _check.require(path not in paths, f"duplicate repository path {path}")
        paths.add(path)
        if path.lower().endswith((".bin", ".pt", ".pth", ".pkl", ".ckpt")):
            _check.fail(f"pickle weights are forbidden in {path}")
        if path.lower().endswith(".py"):
            _check.require(policy.allow_repo_py_files, f"repository Python file {path} is forbidden")
            inert.append(path)
    documents = {path for path in paths if path.lower().endswith(".json")}
    _check.require(documents == json_contents_by_path.keys(), "JSON inventory and supplied contents differ")
    for path in sorted(documents):
        value = json_contents_by_path[path]
        if isinstance(value, (str, bytes)):
            try:
                value = strict_json_loads(value, duplicate=lambda key: ValueError(f"{path} repeats {key}"),
                                          constant=lambda name: ValueError(f"{path} contains {name}"))
            except RecursionError:
                _check.fail(f"excessive JSON depth in {path}")
        _check_repo_json(value, path)
    return tuple(sorted(inert))
