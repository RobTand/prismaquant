"""Joint AURA scalar rows, sample identity custody, coordinate validation and paired assignment summaries.

This owner validates recorded scientific data and computes paired candidate or
assignment summaries without importing a tensor runtime, loading a model or
allocating a cache.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import math
import re
from .digests import DIRECT_ASCII_STRICT, bytes_sha256hex, canonical_json_sha256_normalized
from .dev_mode import dev_mode_enabled, dev_stamp, seal_check


ASSIGNMENT_OBJECTIVES = ("additive", "joint_quadratic")
JOINT_CURRENCY = "joint_aura_predicted_dloss"


JOINT_AURA_COST_CURRENCY = JOINT_CURRENCY


PROBE_UNCERTAINTY_SCOPE = "probe_sampling_conditional_on_fixed_calibration"
ROW_UNCERTAINTY_SCOPE = "across_independent_calibration_texts_excludes_contiguous_slices_of_one_document"
WHOLE_DRAW = "sum_signed_invocations_then_square"
PER_SEQUENCE = "square_per_sequence_then_sum"


# The descriptive sidecar never changes the authoritative whole-draw fields.
# Its reconstruction residual is reported and gated, never added to the price.
SEQUENCE_ATTRIBUTION_SCHEMA = "prismaquant.joint_aura.sequence_attribution.v1"


SEQUENCE_ATTRIBUTION_GATE_METHOD = (
    "residual_per_probe_leq_gate_relative_times_norm_per_probe"
    "_norm_is_fsum_abs_weight_activation_mixed_over_blocks"
    "_zero_norm_requires_exact_zero_residual")


SEQUENCE_LEAVEOUT_SCOPE = "descriptive_conditional_fixed_probes"


def uses_sequence_aggregation(identity):
    arithmetic = identity.get("arithmetic")
    return isinstance(arithmetic, Mapping) and arithmetic.get("aggregation") == PER_SEQUENCE


@dataclass(frozen=True, slots=True, init=False)
class _ValidatedProbeIdentity(Mapping):
    """An owned probe with a checked source model and digest.

    Reads return fresh values. Pickle restores an ordinary dictionary.
    """

    _fields: tuple
    _sha256: str
    _lookup: dict

    def __init__(self, probe):
        encoded = DIRECT_ASCII_STRICT.encoded(probe)
        snapshot = json.loads(encoded)
        from prismaquant.streamed_model_identity import validate_streamed_model_identity
        validate_streamed_model_identity(probe["source_model"], where="joint AURA row")
        fields = tuple(
            (key, json.dumps(value, separators=(",", ":"), allow_nan=False))
            for key, value in snapshot.items())
        # Immutable JSON scalars need no copy on read; containers stay JSON-encoded
        # so every read returns a fresh detached object.
        lookup = {
            key: (True, raw) if isinstance(value, (dict, list)) else (False, value)
            for (key, raw), value in zip(fields, snapshot.values())
        }
        object.__setattr__(self, "_fields", fields)
        object.__setattr__(self, "_sha256", bytes_sha256hex(encoded))
        object.__setattr__(self, "_lookup", lookup)

    def __getitem__(self, key):
        is_container, payload = self._lookup[key]
        return json.loads(payload) if is_container else payload

    def __iter__(self):
        return (name for name, _ in self._fields)

    def __len__(self):
        return len(self._fields)

    def __reduce__(self):
        return dict, (dict(self),)


def _cost_row_probes(cost_data, row_type):
    for per_unit in cost_data.get("costs", {}).values():
        if isinstance(per_unit, Mapping):
            for row in per_unit.values():
                if isinstance(row, row_type):
                    yield row, row.get("probe_identity")


def prepare_joint_aura_identities(cost_data):
    """Replace shared v2 probes with owned snapshots. Each row still requires validation."""
    prepared = {}
    for row, probe in _cost_row_probes(cost_data, dict):
        if isinstance(probe, dict) and probe.get("schema") == "prismaquant.joint_aura.probes.v2":
            key = id(probe)
            if key not in prepared:
                prepared[key] = (probe, _ValidatedProbeIdentity(probe))
            row["probe_identity"] = prepared[key][1]


def validated_identity_memo(cost_data) -> dict:
    """Keep immutable probe snapshots during deepcopy until their owner releases them."""
    return {id(probe): probe for _, probe in _cost_row_probes(cost_data, Mapping)
            if type(probe) is _ValidatedProbeIdentity}


def release_joint_aura_identities(cost_data):
    """Restore one ordinary dict per shared snapshot before publication."""
    released = {}
    for row, probe in _cost_row_probes(cost_data, dict):
        if type(probe) is _ValidatedProbeIdentity:
            key = id(probe)
            if key not in released:
                released[key] = (probe, dict(probe))
            row["probe_identity"] = released[key][1]


def validated_probe_identity(probe) -> Mapping:
    """Validate and hash one owned snapshot. Publish the ordinary probe dictionary."""
    if type(probe) is _ValidatedProbeIdentity:
        return probe
    return _ValidatedProbeIdentity(probe)


def _assignment_probe_snapshot(probe, snapshots):
    try:
        digest = canonical_json_sha256_normalized(probe, where="joint AURA probe")
        if digest not in snapshots:
            snapshots[digest] = validated_probe_identity(probe)
        return snapshots[digest]
    except (KeyError, TypeError, ValueError, RuntimeError):
        # The row validator owns the original fields, types and refusal messages.
        return None


class _ProbeSnapshotScope:
    """Validate borrowed probe dicts once per scope and verify they did not mutate."""

    __slots__ = ("_observed", "_snapshots")

    def __init__(self):
        self._observed = {}
        self._snapshots = {}

    def wrap(self, row):
        probe = row.get("probe_identity") if isinstance(row, Mapping) else None
        if type(probe) is dict:
            key = id(probe)
            if key not in self._observed:
                self._observed[key] = (probe, _assignment_probe_snapshot(probe, self._snapshots))
            snapshot = self._observed[key][1]
            if snapshot is not None:
                return {**row, "probe_identity": snapshot}
        return row

    def verify_unchanged(self):
        for probe, snapshot in self._observed.values():
            if snapshot is not None and _assignment_probe_snapshot(probe, self._snapshots) is not snapshot:
                raise ValueError("joint AURA probe identity changed during assignment validation")


def validated_assignment_rows(rows):
    """Yield validated rows, then verify borrowed probe dicts did not mutate.

    Callers must exhaust this generator completely so the trailing mutation
    check executes.
    """
    scope = _ProbeSnapshotScope()
    for name, row in rows.items():
        if not isinstance(row, Mapping) or not validate_joint_aura_entry(scope.wrap(row)):
            raise ValueError("joint AURA assignment requires complete joint rows")
        yield name, row
    scope.verify_unchanged()


def joint_identity_sha256(value) -> str:
    if type(value) is _ValidatedProbeIdentity:
        return value._sha256
    return DIRECT_ASCII_STRICT.sha256(value)


def validate_joint_aura_entry(entry: Mapping) -> bool:
    """Recognize joint claims and fail closed before any scalar cost branch."""
    claims = (entry.get("cost_source") == "joint_aura" or
              entry.get("cost_currency") == JOINT_CURRENCY or
              "joint_operator_identity" in entry or "joint_operator_identity_sha256" in entry)
    if not claims:
        return False
    # A single draw provides no estimate of sampling variance. Refuse it
    # instead of publishing a zero standard error that looks like certainty.
    if (not isinstance(entry.get("probe_identity"), Mapping)
            or type(entry["probe_identity"].get("n_probes")) is not int
            or entry["probe_identity"]["n_probes"] < 2):
        raise ValueError("joint AURA requires at least two probes for sampling uncertainty")
    expected = {"cost_source": "joint_aura", "cost_currency": JOINT_CURRENCY,
                "fisher_application_count": 1, "activation_quantization_included": True,
                "output_mse_measured": False}
    for key, value in expected.items():
        if entry.get(key) != value or type(entry.get(key)) is not type(value):
            raise ValueError(f"joint AURA invalid {key}")
    scope = entry.get("uncertainty_scope")
    if scope is not None and scope != PROBE_UNCERTAINTY_SCOPE:
        # A row published under any other label claims an uncertainty the
        # probe stderr cannot support. Legacy rows without the field keep
        # their historical conditional reading; present foreign or
        # generalization claims refuse.
        raise ValueError(
            f"joint AURA refuses foreign uncertainty_scope {scope!r}: the published "
            "stderr is probe sampling conditional on fixed calibration, never a "
            "draw-level or generalization error")
    if any(key in entry for key in ("act_dloss", "act_dloss_applied", "aqua_activation_dloss", "activation_pricing_applied", "output_mse")):
        raise ValueError("joint AURA refuses a second activation/Fisher application")
    operator = entry.get("joint_operator_identity")
    if not isinstance(operator, Mapping) or operator.get("schema") != "prismaquant.joint_aura.operator.v2":
        raise ValueError("joint AURA requires v2 operator identity; legacy artifacts require fresh prepare and recompute")
    if joint_identity_sha256(operator) != entry.get("joint_operator_identity_sha256"):
        raise ValueError("joint AURA operator identity digest mismatch")
    probe = entry.get("probe_identity")
    digest = entry.get("probe_identity_sha256")
    if not isinstance(probe, Mapping) or probe.get("schema") != "prismaquant.joint_aura.probes.v2" or joint_identity_sha256(probe) != digest or operator.get("probe_identity_sha256") != digest:
        raise ValueError("joint AURA probe identity mismatch")
    from prismaquant.streamed_model_identity import validate_streamed_model_identity
    try:
        if type(probe) is not _ValidatedProbeIdentity:
            validate_streamed_model_identity(probe["source_model"], where="joint AURA row")
        for field in ("calibration_sha256", "producer_source_sha256"):
            if re.fullmatch(r"[a-f0-9]{64}", probe[field]) is None:
                raise ValueError(f"invalid {field}")
        if type(probe["n_probes"]) is not int or probe["n_probes"] < 1 or type(probe["seed_base"]) is not int:
            raise ValueError("invalid probe indices")
        if probe['distribution'] != 'rademacher' or probe['normalization'] != 'global_kl_fisher':
            raise ValueError('invalid probe distribution/normalization')
        if not math.isfinite(float(probe["temperature"])) or probe["temperature"] <= 0:
            raise ValueError("invalid probe temperature")
        if not isinstance(operator["qname"], str) or not operator["qname"] or not isinstance(operator["format"], str) or not operator["format"]:
            raise ValueError("invalid operator coordinate")
        for field in ("source_weight", "rendered_weight"):
            tensor = operator[field]
            if len(tensor["shape"]) != 2 or any(type(dim) is not int or dim <= 0 for dim in tensor["shape"]):
                raise ValueError("invalid tensor geometry")
            if re.fullmatch(r"[a-f0-9]{64}", tensor["content_sha256"]) is None:
                raise ValueError("invalid tensor content hash")
            if tensor["dtype"] not in ("torch.float32", "torch.bfloat16", "torch.float16", "torch.float64") or type(tensor["logical_bytes"]) is not int or tensor["logical_bytes"] <= 0:
                raise ValueError("invalid tensor storage identity")
        source_shape = operator["source_weight"]["shape"]
        rendered_shape = operator["rendered_weight"]["shape"]
        if source_shape != rendered_shape:
            raise ValueError("render/source geometry differs")
        activation = operator["activation"]
        if activation["schema"] != "prismaquant.joint_aura.activation.v1" or type(activation["quantizes_input"]) is not bool:
            raise ValueError("invalid activation identity")
        for field in ("activation_max_abs", "input_global_scale"):
            if activation[field] is not None and not math.isfinite(float(activation[field])):
                raise ValueError("nonfinite activation scale")
        arithmetic = operator["arithmetic"]
        from prismaquant.joint_projection_contract import validate_projection_backend_identity
        validate_projection_backend_identity(arithmetic["projection_backend"])
        aggregation = arithmetic["aggregation"]
        if (arithmetic != probe["arithmetic"] or arithmetic["projection_dtype"] != "torch.float32"
                or arithmetic["delta_dtype"] != "torch.float32" or aggregation not in (WHOLE_DRAW, PER_SEQUENCE)):
            raise ValueError("invalid projection arithmetic")
        if ("stage_b_replay_regime" in arithmetic
                or arithmetic.get("operator_accumulation") == "fp32_gemm_over_spilled_rows_in_capture_order_by_row_chunk"):
            raise ValueError("retired Stage B replay regime stamp is unsupported")
        from .matmul_arithmetic import bf16_reduction_of
        bf16_reduction_of(arithmetic)
    except (KeyError, TypeError, RuntimeError) as exc:
        raise ValueError(f"joint AURA incomplete identity: {exc}") from exc
    ids = entry.get("probe_ids")
    expected_ids = [int(probe["seed_base"]) + k for k in range(int(probe["n_probes"]))]
    signed, squared = entry.get("signed_per_probe"), entry.get("x2_per_probe")
    if not expected_ids or ids != expected_ids or not isinstance(signed, list) or not isinstance(squared, list) or len(signed) != len(ids) or len(squared) != len(ids):
        raise ValueError("joint AURA probe alignment mismatch")
    components = entry.get("signed_components_per_probe")
    if not isinstance(components, list) or len(components) != len(signed):
        raise ValueError("joint AURA incomplete signed components")
    for value, total in zip(components, signed):
        if not isinstance(value, Mapping) or set(value) != {"weight", "activation", "mixed", "total"}:
            raise ValueError("joint AURA invalid signed components")
        if not all(math.isfinite(float(x)) for x in value.values()) or value["total"] != total or not math.isclose(value["weight"] + value["activation"] + value["mixed"], total, rel_tol=1e-12, abs_tol=1e-30):
            raise ValueError("joint AURA component/signed sample mismatch")
    sidecar = entry.get("sequence_attribution")
    if sidecar is not None:
        try:
            _validate_sequence_attribution(sidecar, entry)
        except (KeyError, TypeError, IndexError) as exc:
            raise ValueError("joint AURA incomplete sequence attribution") from exc
    if aggregation == PER_SEQUENCE:
        samples, loss, stderr, uncertainty = _per_sequence_prices(probe, signed, sidecar)
        expected = {**uncertainty, "predicted_dloss": loss, "predicted_dloss_stderr": stderr,
                    "uncertainty_scope": PROBE_UNCERTAINTY_SCOPE}
        if (squared != samples or any(type(value) is not float for value in squared)
                or any(key not in entry or type(entry[key]) is not type(value) or entry[key] != value
                       for key, value in expected.items())):
            raise ValueError("joint AURA per-sequence price or uncertainty differs from its samples")
    else:
        if "row_standard_error" in entry or "row_uncertainty_scope" in entry:
            raise ValueError("joint AURA whole-draw price cannot publish sequence uncertainty")
        if any(not math.isfinite(float(a)) or not math.isfinite(float(b)) or not math.isclose(float(b), float(a)**2, rel_tol=1e-12, abs_tol=1e-30) for a, b in zip(signed, squared)):
            raise ValueError("joint AURA signed/squared sample mismatch")
        loss, expected_stderr = _loss_moments(squared)
        if not math.isclose(float(entry["predicted_dloss"]), loss, rel_tol=1e-12, abs_tol=1e-30):
            raise ValueError("joint AURA predicted loss differs from aligned samples")
        stderr = float(entry.get("predicted_dloss_stderr", float("nan")))
        if not math.isfinite(stderr) or stderr < 0 or not math.isclose(stderr, expected_stderr, rel_tol=1e-12, abs_tol=1e-30):
            raise ValueError("joint AURA invalid probe standard error")
    return True


def _validate_sequence_attribution(sidecar, entry):
    """Rebuild the sidecar from its own parts and refuse any divergence.

    The reader recomputes residual, norms, attribution, leaveout and scope
    through the builder's one code path; a hand-edited field — including a
    foreign uncertainty label, an unproven per-sequence scope, a zero
    standard error that was not recomputed, or a hidden gate denominator —
    stops matching its own recomputation and refuses.
    """
    if not isinstance(sidecar, Mapping):
        raise ValueError("joint AURA sequence attribution must be a mapping")
    if sidecar.get("schema") != SEQUENCE_ATTRIBUTION_SCHEMA:
        raise ValueError("joint AURA sequence attribution schema mismatch")
    geometry = sidecar.get("block_geometry")
    reconciliation = sidecar.get("reconciliation")
    if not isinstance(geometry, Mapping) or not isinstance(reconciliation, Mapping):
        raise ValueError("joint AURA sequence attribution needs geometry and reconciliation")
    gate_relative = reconciliation.get("gate_relative", 1e-3)
    recalculated = sequence_attribution_sidecar(
        blocks=geometry.get("blocks"),
        components_per_probe=sidecar.get("components_per_probe"),
        authoritative_totals=entry["signed_per_probe"],
        gate_relative=gate_relative,
        arithmetic_scope=sidecar.get("arithmetic_scope"),
        sequence_length=geometry.get("sequence_length"),
        selected_tokens_per_row=geometry.get("selected_tokens_per_row"),
        n_sequences=geometry.get("n_sequences"),
        calibration_sha256=geometry.get("calibration_sha256"),
        # Infer required leaveout from whole-draw geometry, not serialized
        # presence: deleting an eligible section must not disable validation.
        with_leaveout=None,
    )
    if recalculated != sidecar:
        raise ValueError(
            "joint AURA sequence attribution differs from its own recomputation")
    binding = geometry.get("calibration_sha256")
    if binding is not None and binding != entry["probe_identity"]["calibration_sha256"]:
        raise ValueError("joint AURA sequence attribution binds a foreign calibration")
    blocks = geometry["blocks"]
    next_sequence = 0
    for block in blocks:
        if block["first_sequence"] != next_sequence:
            raise ValueError("joint AURA sequence attribution must cover the complete calibration draw")
        next_sequence += block["sequences"]
    if next_sequence != geometry["n_sequences"]:
        raise ValueError("joint AURA sequence attribution must cover the complete calibration draw")
    probe = entry["probe_identity"]
    shape = probe.get("calibration_shape")
    if shape is not None:
        if (len(shape) != 2 or geometry["n_sequences"] != shape[0]
                or geometry["sequence_length"] != shape[1]):
            raise ValueError("joint AURA sequence attribution geometry differs from priced calibration")
        selected_tokens = {"all": shape[1], "last": 1, "causal": shape[1] - 1}.get(
            probe.get("token_scope"))
        if geometry["selected_tokens_per_row"] != selected_tokens:
            raise ValueError("joint AURA sequence attribution token scope differs from priced calibration")
    for blocks_per_probe, authority in zip(
            sidecar["components_per_probe"], entry["signed_components_per_probe"]):
        for component in ("weight", "activation", "mixed"):
            reconstructed = math.fsum(block[component] for block in blocks_per_probe)
            norm = math.fsum(abs(block[component]) for block in blocks_per_probe)
            residual = reconstructed - authority[component]
            if (residual != 0.0 if norm == 0.0
                    else abs(residual) > gate_relative * norm):
                raise ValueError(f"joint AURA sequence attribution {component} component does not reconcile")


def squared_signed(total) -> float:
    """The one squaring of a signed joint projection.

    ``x ** 2`` goes through C ``pow`` and ``x * x`` is a correctly rounded
    multiply; on glibc they differ by one ulp for some inputs. The streamed
    accumulator and this row must square identically, because checkpoint
    reload compares the two sample lists exactly (PQ #261, run-02: 9 of 128
    samples of ``model.layers.0.mlp.down_proj@PQ_FP8_R896`` differed).
    """
    total = float(total)
    return total * total


def _attribution_reconciliation_residuals(components, authoritative_totals):
    """One home for the sidecar's reconstruction residual, builder and reader."""
    return [math.fsum(value["total"] for value in probe) - float(total)
            for probe, total in zip(components, authoritative_totals)]


def _attribution_reconciliation_norms(components):
    """The cancellation-aware denominator: fsum of absolute component mass."""
    return [math.fsum(abs(value["weight"]) + abs(value["activation"]) + abs(value["mixed"])
                      for value in probe) for probe in components]


def _attribution_value(components_per_probe, block_index, authoritative_totals):
    """Attribute the whole-draw price using each block's product with the signed total."""
    n = len(authoritative_totals)
    return 0.5 * math.fsum(
        components_per_probe[p][block_index]["total"] * float(authoritative_totals[p])
        for p in range(n)) / n


def _leaveout_value(components_per_probe, block_index, authoritative_totals):
    """One delete-one price 0.5 mean_p (total_p - a_{p,i})**2; descriptive."""
    n = len(authoritative_totals)
    return 0.5 * math.fsum(
        squared_signed(float(authoritative_totals[p])
                       - components_per_probe[p][block_index]["total"])
        for p in range(n)) / n


def sequence_attribution_sidecar(*, blocks, components_per_probe,
                                 authoritative_totals, gate_relative=1e-3,
                                 arithmetic_scope, sequence_length=None,
                                 selected_tokens_per_row=None,
                                 n_sequences=None, calibration_sha256=None,
                                 with_leaveout=None):
    """Build the #1962 descriptive per-block signed sidecar for one cost row.

    ``blocks`` are whole caller-owned units of the calibration draw (capture
    batches or invocations; per-sequence only when every block is exactly one
    complete sequence). The authoritative whole-draw fields are not touched:
    the sidecar reports its own per-block components, the residual against
    the authoritative totals with the gate it must satisfy and the method
    that states its denominator, the attribution c_i = .5 mean_p a_pi*total_p
    computed against those authoritative totals, and — for genuine equal
    whole single-sequence blocks — the delete-one leaveout prices with their
    jackknife standard error. All of it is conditional on the fixed
    calibration: no generalization or draw-sampling error is claimed.
    """
    if (type(gate_relative) is not int and type(gate_relative) is not float) \
            or not 0.0 < float(gate_relative) < 1.0:
        raise ValueError("sequence attribution gate must be a fraction in (0, 1)")
    gate_relative = float(gate_relative)
    blocks = [dict(block) for block in blocks]
    if not blocks:
        raise ValueError("sequence attribution needs at least one caller-noted block")
    expected = None
    for index, block in enumerate(blocks):
        if (not isinstance(block, Mapping)
                or set(block) != {"block_index", "first_sequence", "sequences"}
                or type(block["block_index"]) is not int
                or block["block_index"] != index
                or type(block["first_sequence"]) is not int or block["first_sequence"] < 0
                or type(block["sequences"]) is not int or block["sequences"] < 1):
            raise ValueError(
                "sequence attribution blocks must be noted once, in order, nonempty")
        if expected is not None and block["first_sequence"] < expected:
            raise ValueError("sequence attribution blocks must not overlap or reorder")
        expected = block["first_sequence"] + block["sequences"]
    noted = sum(block["sequences"] for block in blocks)
    if n_sequences is None:
        if blocks[0]["first_sequence"] != 0:
            raise ValueError(
                "sequence attribution needs n_sequences when blocks do not start the draw")
        n_sequences = noted
    if type(n_sequences) is not int or n_sequences < noted:
        raise ValueError("sequence attribution n_sequences must cover the noted blocks")
    if expected > n_sequences:
        raise ValueError("sequence attribution block extends outside the calibration draw")
    for label, value in (("sequence_length", sequence_length),
                         ("selected_tokens_per_row", selected_tokens_per_row)):
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError(f"sequence attribution {label} must be a positive integer")
    if (sequence_length is not None and selected_tokens_per_row is not None
            and selected_tokens_per_row > sequence_length):
        raise ValueError("sequence attribution selected tokens exceed the sequence length")
    per_sequence = all(block["sequences"] == 1 for block in blocks)
    if arithmetic_scope is None or not isinstance(arithmetic_scope, str) \
            or not arithmetic_scope:
        raise ValueError("sequence attribution needs the collector's arithmetic scope")
    components = [
        [{key: float(value[key]) for key in ("weight", "activation", "mixed", "total")}
         for value in probe]
        for probe in components_per_probe]
    totals = [float(value) for value in authoritative_totals]
    if len(components) != len(totals) \
            or any(len(probe) != len(blocks) for probe in components):
        raise ValueError("sequence attribution components must cover every probe and block")
    for probe in components:
        for value in probe:
            if not all(math.isfinite(x) for x in value.values()):
                raise ValueError("sequence attribution components must be finite")
            if not math.isclose(value["weight"] + value["activation"] + value["mixed"],
                                value["total"], rel_tol=1e-12, abs_tol=1e-30):
                raise ValueError(
                    "sequence attribution block components must sum to the block total")
    residual = _attribution_reconciliation_residuals(components, totals)
    norms = _attribution_reconciliation_norms(components)
    for value, norm in zip(residual, norms):
        if not math.isfinite(value) or not math.isfinite(norm):
            raise ValueError("sequence attribution reconciliation must be finite")
        if norm == 0.0:
            if value != 0.0:
                raise ValueError(
                    "sequence attribution zero-scale blocks must reconcile exactly")
        elif abs(value) > gate_relative * norm:
            raise ValueError(
                f"sequence attribution residual {value!r} exceeds the reported gate "
                f"{gate_relative!r} on this probe's block scale {norm!r}")
    attribution = [_attribution_value(components, index, totals)
                   for index in range(len(blocks))]
    if calibration_sha256 is not None \
            and (not isinstance(calibration_sha256, str)
                 or re.fullmatch(r"[a-f0-9]{64}", calibration_sha256) is None):
        raise ValueError("sequence attribution calibration binding must be a sha256")
    sidecar = {
        "schema": SEQUENCE_ATTRIBUTION_SCHEMA,
        "scope": "per_sequence" if per_sequence else "capture_batch_block",
        "block_geometry": {
            "sequence_length": (int(sequence_length)
                                if sequence_length is not None else None),
            "selected_tokens_per_row": (int(selected_tokens_per_row)
                                        if selected_tokens_per_row is not None else None),
            "n_sequences": int(n_sequences),
            "blocks": blocks,
            "calibration_sha256": calibration_sha256,
        },
        "arithmetic_scope": arithmetic_scope,
        "components_per_probe": components,
        "reconciliation": {
            "residual_per_probe": residual, "norm_per_probe": norms,
            "gate_relative": gate_relative,
            "gate_method": SEQUENCE_ATTRIBUTION_GATE_METHOD,
        },
        "attribution_per_block": attribution,
    }
    if with_leaveout is True and not (len(blocks) >= 2
                                      and len({block["sequences"] for block in blocks}) == 1
                                      and blocks[0]["first_sequence"] == 0
                                      and noted == n_sequences):
        raise ValueError(
            "sequence leaveout needs at least two equal whole blocks covering the draw")
    if (with_leaveout is True
            or (with_leaveout is None and len(blocks) >= 2
                and len({block["sequences"] for block in blocks}) == 1
                and blocks[0]["first_sequence"] == 0 and noted == n_sequences)):
        # Delete-one over equal whole blocks, descriptive and conditional on
        # the fixed draw: leaveblock_i = Nseq/(Nseq-k) * .5 mean_p(t_p-a_pi)^2
        # for uniform k-sequence blocks (per-sequence is k=1). A one-block or
        # unequal-block scope publishes no standard error rather than a fake
        # one; the exchangeability assumption is stated, never implied.
        k = blocks[0]["sequences"]
        scale = int(n_sequences) / (int(n_sequences) - k)
        count = len(blocks)
        prices = [scale * _leaveout_value(components, index, totals)
                  for index in range(count)]
        mean = math.fsum(prices) / count
        standard_error = math.sqrt(
            (count - 1) / count * math.fsum((price - mean) ** 2 for price in prices))
        if not math.isfinite(standard_error):
            raise ValueError("sequence leaveout standard error must be finite")
        sidecar["leaveout"] = {
            "price_per_block": prices, "jackknife_standard_error": standard_error,
            "delete_one_scale": scale, "sequences_per_block": k,
            "assumption": ("exchangeable equal whole blocks of the fixed "
                           "calibration draw; conditional fixed probes, no "
                           "generalization claim"),
            "uncertainty_scope": SEQUENCE_LEAVEOUT_SCOPE,
        }
    return sidecar


def sequence_cohort_summary(sidecar, *, first_block_index, block_count):
    """Descriptive restricted-price summary over WHOLE noted blocks.

    A cohort can never cut a coarse block. The N/m renormalization is stated
    with the selected-token geometry of the row's token scope so the scaled
    estimate is not read as a different position window. This is a
    conditional fixed-probe diagnostic; it publishes no cost row and no
    generalization claim.
    """
    if not isinstance(sidecar, Mapping) \
            or sidecar.get("schema") != SEQUENCE_ATTRIBUTION_SCHEMA:
        raise ValueError("sequence cohort needs a sequence attribution sidecar")
    geometry = sidecar["block_geometry"]
    blocks = geometry["blocks"]
    if (type(first_block_index) is not int or type(block_count) is not int
            or first_block_index < 0 or block_count < 1
            or first_block_index + block_count > len(blocks)):
        raise ValueError("sequence cohort must select whole noted blocks in range")
    selected = blocks[first_block_index:first_block_index + block_count]
    components = sidecar["components_per_probe"]
    cohort_sequences = sum(block["sequences"] for block in selected)
    restricted = 0.5 * math.fsum(
        squared_signed(math.fsum(value["total"] for value in probe[first_block_index:
                                                               first_block_index + block_count]))
        for probe in components) / len(components)
    scale = geometry["n_sequences"] / cohort_sequences
    return {
        "schema": "prismaquant.joint_aura.sequence_cohort.v1",
        "first_block_index": first_block_index, "block_count": block_count,
        "first_sequence": selected[0]["first_sequence"],
        "sequences": cohort_sequences,
        "restricted_price": restricted,
        "renormalized_scale": scale,
        "renormalized_full_draw_estimate": restricted * scale,
        "selected_tokens_per_row": geometry.get("selected_tokens_per_row"),
        "binding": (f"whole blocks [{first_block_index}, "
                    f"{first_block_index + block_count}) of calibration "
                    f"{geometry.get('calibration_sha256')}"),
    }


def sample_moments(values: list[float]) -> tuple[float, float]:
    """Return the sample mean and its empirical standard error."""
    if len(values) < 2 or any(not math.isfinite(value) for value in values):
        raise ValueError("joint AURA diagnostic requires finite aligned samples")
    mean = math.fsum(value / len(values) for value in values)
    # hypot avoids overflow in the sum of squared deviations.
    stderr = math.hypot(*(value - mean for value in values)) / math.sqrt(
        len(values) * (len(values) - 1))
    if not math.isfinite(mean) or not math.isfinite(stderr):
        raise ValueError("joint AURA diagnostic sample moments overflow")
    return mean, stderr


def _loss_moments(squared):
    n = len(squared)
    if n < 2:
        raise ValueError("joint AURA requires at least two probes for sampling uncertainty")
    mean = sum(squared) / n
    variance = sum((value - mean)**2 for value in squared) / (n - 1)
    return 0.5 * mean, 0.5 * math.sqrt(variance / n)


def signed_sequence_probes(signed, sidecar):
    """Yield per-probe tuples of signed sequence projections (callers validate draw geometry)."""
    if sidecar is None or sidecar["block_geometry"]["n_sequences"] == 1:
        return ((total,) for total in signed)
    return (tuple(block["total"] for block in draw) for draw in sidecar["components_per_probe"])


def row_uncertainty(samples, *, scale=1.0):
    """SE of a sum of independent sequence contributions, each averaged over probes."""
    means = [scale * (math.fsum(column) / len(column)) for column in zip(*samples, strict=True)]
    count = len(means)
    stderr = None
    if count > 1:
        mean = math.fsum(means) / count
        stderr = math.sqrt(count / (count - 1)) * math.hypot(*(x - mean for x in means))
        if not math.isfinite(stderr):
            raise ValueError("joint AURA sequence standard error must be finite")
    return {"row_standard_error": stderr, "row_uncertainty_scope": ROW_UNCERTAINTY_SCOPE}


def _per_sequence_prices(probe, signed, sidecar):
    shape = probe.get("calibration_shape")
    if (not isinstance(shape, (list, tuple)) or len(shape) != 2
            or any(type(dim) is not int or dim < 1 for dim in shape)):
        raise ValueError("joint AURA per-sequence pricing requires the priced calibration shape")
    count, length = shape
    layout = probe.get("noise_layout")
    if count > 1 or layout is not None:
        scope = probe.get("token_scope")
        tokens = {"all": length, "last": 1, "causal": length - 1}.get(scope, 0) if isinstance(scope, str) else 0
        # This scalar reader accepts the v1 Fisher wire contract without loading torch.
        expected = {"schema": "prismaquant.kl_fisher.global_row.v1", "global_rows": count,
                    "sequence_length": length, "selected_tokens_per_row": tokens,
                    "global_token_count": count * tokens, "token_scope": scope}
        if (not isinstance(layout, Mapping) or not tokens
                or any(type(layout.get(k)) is not type(v) or layout[k] != v for k, v in expected.items())
                or type(layout.get("vocab_size")) is not int or layout["vocab_size"] < 1):
            raise ValueError("joint AURA per-sequence pricing requires independent global-row probes")
    if count > 1:
        geometry = sidecar.get("block_geometry") if isinstance(sidecar, Mapping) else None
        reconciliation = sidecar.get("reconciliation") if isinstance(sidecar, Mapping) else None
        gate_relative = reconciliation.get("gate_relative") if isinstance(reconciliation, Mapping) else None
        # Sidecar validation derives the scope and checks block order and coverage.
        if (not isinstance(geometry, Mapping) or sidecar.get("scope") != "per_sequence"
                or geometry.get("n_sequences") != count
                or geometry.get("calibration_sha256") != probe["calibration_sha256"]):
            raise ValueError("joint AURA per-sequence pricing requires complete single-sequence blocks")
        if (type(gate_relative) not in (int, float)
                or not math.isfinite(float(gate_relative))
                or float(gate_relative) > 1e-3):
            raise ValueError("joint AURA per-sequence pricing requires reconciliation gate_relative <= 1e-3")
    try:
        squares = [[squared_signed(x) for x in draw] for draw in signed_sequence_probes(signed, sidecar)]
        samples = [math.fsum(draw) for draw in squares]
        loss, stderr = sample_moments([0.5 * x for x in samples])
        return samples, loss, stderr, row_uncertainty(squares, scale=0.5)
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("joint AURA requires finite per-sequence probe samples") from exc


def make_joint_aura_entry(*, operator_identity, probe_identity, signed_components,
                          sequence_attribution=None):
    """Publish one complete, aligned cost row, also used by checkpoint replay."""
    signed = [float(value["total"]) for value in signed_components]
    uncertainty = {}
    if uses_sequence_aggregation(operator_identity):
        squared, loss, stderr, uncertainty = _per_sequence_prices(probe_identity, signed, sequence_attribution)
    else:
        squared = [squared_signed(value) for value in signed]
        loss, stderr = _loss_moments(squared)
    row = {
        "cost_currency": JOINT_CURRENCY, "cost_source": "joint_aura",
        "fisher_application_count": 1, "activation_quantization_included": True,
        "output_mse_measured": False, "predicted_dloss": loss,
        "predicted_dloss_stderr": stderr,
        "signed_per_probe": signed, "signed_components_per_probe": signed_components,
        "x2_per_probe": squared,
        "probe_ids": [probe_identity["seed_base"] + k for k in range(len(signed))],
        "probe_identity": probe_identity,
        "probe_identity_sha256": joint_identity_sha256(probe_identity),
        "joint_operator_identity": operator_identity,
        "joint_operator_identity_sha256": joint_identity_sha256(operator_identity),
        "measurement_status": "research",
        "uncertainty_scope": PROBE_UNCERTAINTY_SCOPE, **uncertainty,
    }
    if sequence_attribution is not None:
        row["sequence_attribution"] = sequence_attribution
    validate_joint_aura_entry(row)
    return row


#: Probe coordinates, draw, token selection, noise layout and KL units are
#: mathematical data contracts. Only the producer/arithmetic/source remainder
#: is recorded-versus-running provenance (D32); unknown fields fail closed.
PROBE_IDENTITY_SEAL_FIELDS = frozenset({
    'producer_source_sha256', 'arithmetic', 'source_model', 'source_execution'})


def probe_identity_walls_differ(left, right) -> bool:
    """Whether two rows describe different vectors, tokens or mathematical units."""
    if not isinstance(left, Mapping) or not isinstance(right, Mapping):
        return left != right
    if uses_sequence_aggregation(left) != uses_sequence_aggregation(right):
        return True
    left_math = {name: left[name] for name in left if name not in PROBE_IDENTITY_SEAL_FIELDS}
    right_math = {name: right[name] for name in right if name not in PROBE_IDENTITY_SEAL_FIELDS}
    return DIRECT_ASCII_STRICT.sha256(left_math) != DIRECT_ASCII_STRICT.sha256(right_math)


def probe_identity_seals(identity) -> dict:
    """Only the D32 source/producer/arithmetic provenance remainder."""
    if not isinstance(identity, Mapping):
        return {}
    return {name: identity.get(name) for name in sorted(PROBE_IDENTITY_SEAL_FIELDS)}


def require_probe_alignment(left: Mapping, right: Mapping, *, where: str, message: str) -> None:
    """Separate usable sample dimensions from recorded probe metadata (D32)."""
    if (joint_identity_sha256(left['probe_ids']) != joint_identity_sha256(right['probe_ids'])
            or probe_identity_walls_differ(left['probe_identity'], right['probe_identity'])):
        raise ValueError(message)
    seal_check('probe identity', probe_identity_seals(left['probe_identity']),
               probe_identity_seals(right['probe_identity']), where=where,
               same=left['probe_identity_sha256'] == right['probe_identity_sha256'],
               refusal=lambda: ValueError(message))


class JointCellCoordinateError(ValueError):
    """A joint row found under a key its own operator identity does not name.

    Distinct from the ``ValueError`` ``validate_joint_aura_entry`` raises for a
    malformed row, so a caller can turn the coordinate mismatch into its own
    refusal while leaving malformed-evidence failures exactly as they were.
    """


def paired_candidate_difference(entry_a: Mapping, entry_b: Mapping) -> dict:
    """A minus B with common-probe covariance retained, conditional on calibration."""
    if not validate_joint_aura_entry(entry_a) or not validate_joint_aura_entry(entry_b):
        raise ValueError("paired joint AURA requires joint rows")
    require_probe_alignment(entry_a, entry_b, where='paired candidate',
        message='paired joint AURA probe alignment mismatch')
    if uses_sequence_aggregation(entry_a["joint_operator_identity"]):
        summary = _paired_assignment_moments([(entry_a, entry_b)], "additive")
    else:
        summary = paired_squared_probe_summary(entry_a["x2_per_probe"], entry_b["x2_per_probe"])
    return {**summary, "probe_ids": list(entry_a["probe_ids"]),
            "probe_identity_sha256": entry_a["probe_identity_sha256"],
            "uncertainty_scope": "probe_sampling_conditional_on_fixed_calibration",
            **(dev_stamp(timestamped=False) if dev_mode_enabled() else {})}


def paired_squared_probe_summary(squared_a, squared_b) -> dict:
    """Bare A-minus-B moments retaining common-probe covariance.

    Callers own sample alignment and source admission. This arithmetic does not
    publish a cost row, source identity, model-quality verdict or confidence
    interval. Validated rows and explicitly historical raw-sample diagnostics
    use the same operation order, including scaling after subtraction.
    """
    if (not isinstance(squared_a, (list, tuple)) or not isinstance(squared_b, (list, tuple))
            or len(squared_a) != len(squared_b) or len(squared_a) < 2):
        raise ValueError("paired squared probes require at least two aligned samples")
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not math.isfinite(value) or value < 0 for value in (*squared_a, *squared_b)):
        raise ValueError("paired squared probes require finite nonnegative scalars")
    values = [0.5 * (a - b) for a, b in zip(squared_a, squared_b)]
    n = len(values)
    mean = sum(values) / n
    try:
        variance = sum((value - mean)**2 for value in values) / (n - 1)
        stderr = math.sqrt(variance / n)
    except OverflowError as exc:
        raise ValueError("paired squared probe moments overflow") from exc
    if not math.isfinite(mean) or not math.isfinite(stderr):
        raise ValueError("paired squared probe moments must be finite")
    return {"mean_difference": mean, "paired_standard_error": stderr,
            "difference_per_probe": values}


def _validated_assignment(rows: Mapping, objective: str) -> dict:
    if objective not in ASSIGNMENT_OBJECTIVES:
        raise ValueError(f"unsupported joint AURA assignment objective: {objective!r}")
    if not isinstance(rows, Mapping) or not rows:
        raise ValueError("joint AURA assignment requires a nonempty unit roster")
    if any(not isinstance(name, str) or not name for name in rows):
        raise ValueError("joint AURA assignment requires named units")
    ordered = {name: rows[name] for name in sorted(rows)}
    reference = next(iter(ordered.values()))
    for name, row in validated_assignment_rows(ordered):
        if row["joint_operator_identity"]["qname"] != name:
            raise ValueError(f"joint AURA assignment operator coordinate mismatch: {name}")
        if row is not reference:
            require_probe_alignment(row, reference, where=f'assignment {name}',
                message='joint AURA assignment probe alignment mismatch')
    return ordered


def _assignment_metadata(rows: Mapping, objective: str) -> dict:
    reference = next(iter(rows.values()))
    identities = {name: row["joint_operator_identity_sha256"]
                  for name, row in rows.items()}
    return {
        "objective": objective, "cost_currency": JOINT_CURRENCY,
        "probe_ids": list(reference["probe_ids"]),
        "probe_identity_sha256": reference["probe_identity_sha256"],
        "operator_identity_sha256_by_unit": identities,
        "assignment_identity_sha256": joint_identity_sha256(identities),
        "uncertainty_scope": PROBE_UNCERTAINTY_SCOPE,
        "measurement_status": "research",
        **(dev_stamp(timestamped=False) if dev_mode_enabled() else {}),
    }


def _quadratic_sample(sample, objective):
    return 0.5 * (math.fsum(x * x for x in sample) if objective == "additive"
                  else math.fsum(sample) ** 2)


def _sequence_samples(rows, price):
    columns = [signed_sequence_probes(row["signed_per_probe"], row.get("sequence_attribution"))
               for row in rows]
    losses = [[price(sample) for sample in zip(*draw, strict=True)] for draw in zip(*columns, strict=True)]
    return [math.fsum(draw) for draw in losses], row_uncertainty(losses)


def signed_probe_quadratic_summary(columns, *, objective: str = "additive") -> dict:
    """Quadratic moments of complete finite unit/probe columns, without pricing.

    This owns only arithmetic. Raw diagnostic callers must authenticate their
    measurements; assignment callers still require complete validated rows.
    """
    if objective not in ASSIGNMENT_OBJECTIVES:
        raise ValueError(f"unsupported joint AURA assignment objective: {objective!r}")
    columns = list(columns)
    if (not columns or len(columns[0]) < 2
            or any(len(column) != len(columns[0]) for column in columns)):
        raise ValueError("joint AURA requires complete aligned unit/probe columns")
    if any(not math.isfinite(value) for column in columns for value in column):
        raise ValueError("joint AURA requires finite signed unit/probe columns")
    values = [_quadratic_sample(sample, objective) for sample in zip(*columns)]
    mean, stderr = sample_moments(values)
    return {"mean": mean, "standard_error": stderr, "per_probe": values}


def assignment_probe_summary(rows: Mapping, *, objective: str = "additive") -> dict:
    """Summarize one complete assignment on validated, common signed probes.

    The additive objective squares each unit's projection. The joint quadratic
    objective sums unit projections before squaring. Per-sequence rows apply
    the objective within each sequence and sum the results for each probe.
    """
    rows = _validated_assignment(rows, objective)
    if uses_sequence_aggregation(next(iter(rows.values()))["joint_operator_identity"]):
        values, uncertainty = _sequence_samples(rows.values(), lambda sample: _quadratic_sample(sample, objective))
        mean, stderr = sample_moments(values)
        moments = {"mean": mean, "standard_error": stderr, "per_probe": values, **uncertainty}
    else:
        moments = signed_probe_quadratic_summary(
            (row["signed_per_probe"] for row in rows.values()), objective=objective)
    return {"schema": "prismaquant.joint_aura.assignment_summary.v1",
            **_assignment_metadata(rows, objective),
            **moments}


def paired_assignment_difference(
    rows_a: Mapping, rows_b: Mapping, *, objective: str = "additive",
    attribution_groups: Mapping | None = None,
) -> dict:
    """A minus B, retaining common-probe covariance conditional on calibration.

    Both arms must name the complete same unit roster, including unchanged
    units (which still contribute cross terms to ``joint_quadratic``). Each
    candidate binds its own stored render/activation operator. Certified mode
    requires matching probe/source metadata; dev mode stamps differences and
    uses those samples unchanged. Numeric dimensions stay mandatory.
    """
    a, b = _validated_assignment(rows_a, objective), _validated_assignment(rows_b, objective)
    if a.keys() != b.keys():
        raise ValueError("paired joint AURA requires the same complete unit roster")
    pairs = []
    for name in a:
        left, right = a[name], b[name]
        operator_a, operator_b = left["joint_operator_identity"], right["joint_operator_identity"]
        require_probe_alignment(left, right, where=f'paired assignment {name}',
            message='paired joint AURA assignment probe alignment mismatch')
        for field in ('shape', 'dtype', 'logical_bytes'):
            if operator_a['source_weight'][field] != operator_b['source_weight'][field]:
                raise ValueError(f'paired joint AURA source weight geometry mismatch: {name}')
        seal_check('source weight identity', operator_a['source_weight'], operator_b['source_weight'],
            where=f'paired assignment {name}',
            same=joint_identity_sha256(operator_a['source_weight']) == joint_identity_sha256(operator_b['source_weight']),
            refusal=lambda: ValueError(f'paired joint AURA source weight identity mismatch: {name}'))
        if operator_a['format'] == operator_b['format']:
            seal_check('operator identity', left['joint_operator_identity_sha256'],
                right['joint_operator_identity_sha256'], where=f'paired assignment {name}',
                refusal=lambda: ValueError(f'paired joint AURA changed operator identity for the same candidate: {name}'))
        pairs.append((left, right))
    moments = _paired_assignment_moments(pairs, objective)
    metadata_a, metadata_b = _assignment_metadata(a, objective), _assignment_metadata(b, objective)
    grouped = {}
    if attribution_groups is not None:
        if objective != "additive":
            raise ValueError("paired attribution groups require the additive allocator currency")
        for group, names in sorted(attribution_groups.items()):
            names = sorted(names)
            if not names or len(names) != len(set(names)) or any(name not in a for name in names):
                raise ValueError(f"paired attribution group has invalid unit roster: {group}")
            grouped[group] = {"members": names, **_paired_assignment_moments(
                [(a[name], b[name]) for name in names], objective)}
    return {
        "schema": "prismaquant.joint_aura.paired_assignment_difference.v1",
        "objective": objective, "cost_currency": JOINT_CURRENCY,
        **moments, "probe_ids": metadata_a["probe_ids"],
        "probe_identity_sha256": metadata_a["probe_identity_sha256"],
        "assignment_a": metadata_a, "assignment_b": metadata_b,
        "uncertainty_scope": PROBE_UNCERTAINTY_SCOPE, "measurement_status": "research",
        **({"group_differences": grouped} if attribution_groups is not None else {}),
        **(dev_stamp(timestamped=False) if dev_mode_enabled() else {}),
    }


def _paired_sample(sample, objective, *, squared=False):
    """Price aligned A, B unit pairs. Keep signed terms until the final sum."""
    if objective == "additive" and not squared:
        sample = tuple(x * x for x in sample)
    signed = (value if i % 2 == 0 else -value for i, value in enumerate(sample))
    if objective == "additive":
        return math.fsum(0.5 * value for value in signed)
    return 0.5 * math.fsum(signed) * math.fsum(sample)


def _paired_assignment_moments(pairs, objective):
    rows = [row for pair in pairs for row in pair]
    uncertainty = {}
    if uses_sequence_aggregation(rows[0]["joint_operator_identity"]):
        values, uncertainty = _sequence_samples(rows, lambda sample: _paired_sample(sample, objective))
    else:
        key = "x2_per_probe" if objective == "additive" else "signed_per_probe"
        values = [_paired_sample(sample, objective, squared=True)
                  for sample in zip(*(row[key] for row in rows))]
    mean, stderr = sample_moments(values)
    return {"mean_difference": mean, "paired_standard_error": stderr,
            "difference_per_probe": values, **uncertainty}
