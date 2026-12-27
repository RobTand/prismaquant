"""Check that the optimizer compares costs in one unit.

Check each explicit currency against the recorded objective.
Stock and joint AURA producers use a separate cost_currency field.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any
from .joint_aura_rows import probe_identity_walls_differ

#: COST_MODE -> the objective currency the run's DP ranks in, read off the
#: COST_RENDER x COST_OBJECTIVE decomposition `run-pipeline.sh` resolves
#: (re-vet R3 block); anything else is refused rather than defaulted.
COST_MODE_OBJECTIVE_CURRENCY = {
    "aura": "aura-adjoint",
}


class CostCurrencyError(RuntimeError):
    """A cost table cannot be ranked in this run's objective currency."""


def first_joint_probe_identity(costs):
    """The probe identity the first joint AURA row of ``costs`` carries, or None."""

    for per_unit in costs.values() if isinstance(costs, Mapping) else ():
        if not isinstance(per_unit, Mapping):
            continue
        for entry in per_unit.values():
            if isinstance(entry, Mapping) and isinstance(entry.get("probe_identity"), Mapping):
                return entry["probe_identity"]
    return None


def campaign_currency_families():
    """Return the format families that require a currency on each priced rung."""
    from .lane_declarations import format_families

    return tuple(family for family in format_families()
                 if family.cost_currency is not None)


def _campaign_currency_rows(costs: Mapping[str, Any]) -> Iterator[tuple[str, str, Any]]:
    """Check required family stamps and yield every explicit currency on a usable row."""
    from . import format_registry as fr

    declared = campaign_currency_families()
    membership: dict[str, tuple[str, str] | None] = {}
    for unit, rows in costs.items():
        if not isinstance(rows, Mapping):
            continue
        for fmt, entry in rows.items():
            if not isinstance(entry, Mapping) or "error" in entry:
                continue
            if declared and fmt not in membership:
                family = fr.format_family_of(fmt)
                if family is None or family.cost_currency is None:
                    membership[fmt] = None
                else:
                    try:
                        member = fr.parse_family_rung(fmt) is not None
                    except ValueError as exc:
                        raise CostCurrencyError(f"cost row {unit}/{fmt}: {exc}") from exc
                    membership[fmt] = ((family.label, family.cost_currency)
                                       if member else None)
            owner = membership.get(fmt)
            if owner is not None and entry.get("currency") != owner[1]:
                raise CostCurrencyError(
                    f"{owner[0]} cost row {unit}/{fmt} has missing or unknown "
                    f"currency={entry.get('currency')!r}; its producer must "
                    f"stamp the measured campaign currency {owner[1]!r}")
            if "currency" in entry:
                yield unit, fmt, entry["currency"]


def require_run_currency(cost_data: Mapping[str, Any]) -> dict[str, Any]:
    """Validate each price against the objective recorded in the cost payload."""
    if not isinstance(cost_data, Mapping):
        raise CostCurrencyError("cost payload is not a mapping")
    costs = cost_data.get("costs")
    if not isinstance(costs, Mapping):
        raise CostCurrencyError("cost payload carries no 'costs' table")
    joint = _require_joint_run_currency(cost_data, costs)
    provenance = cost_data.get("provenance")
    mode = provenance.get("cost_mode") if isinstance(provenance, Mapping) else None
    expected = COST_MODE_OBJECTIVE_CURRENCY.get(mode) if isinstance(mode, str) else None
    count = 0
    for unit, fmt, currency in _campaign_currency_rows(costs):
        if mode is None or mode == "":
            raise CostCurrencyError(f"{unit}/{fmt}: currency={currency!r} requires provenance.cost_mode")
        if expected is None:
            raise CostCurrencyError(f"{unit}/{fmt}: cost_mode={mode!r} names no objective")
        if not isinstance(currency, str) or currency != expected:
            raise CostCurrencyError(
                f"{unit}/{fmt}: cost_mode={mode!r} expected currency={expected!r}, got {currency!r}")
        count += 1
    return joint if joint is not None else dict(cost_mode=mode, expected_currency=expected, rate_rows=count)


def require_sampled_joint_run_currency(cost_data):
    """Validate pilot joint currency without admitting it to ordinary allocation.

    This entry point is for the atomic research proposal adapter only.  The
    ordinary ``require_run_currency`` retains its unconditional pilot refusal.
    """
    from .joint_eval_observation import STATUS, observation_status
    provenance = cost_data.get("provenance", {})
    panel = provenance.get("joint_eval")
    anchors = provenance.get("joint_anchors", {})
    if (not isinstance(panel, Mapping) or panel.get("status") != STATUS
            or not isinstance(anchors, Mapping) or anchors.get("joint_eval") != panel):
        raise CostCurrencyError("sampled joint proposal requires a bound diagnostic pilot panel")
    costs, stats = cost_data.get("costs"), cost_data.get("stats")
    if (not isinstance(costs, Mapping) or not isinstance(stats, Mapping)
            or set(costs) != set(stats) or not costs):
        raise CostCurrencyError("sampled joint pilot has an incomplete unit roster")
    for name, entries in costs.items():
        status = stats[name].get("joint_eval_status")
        count = stats[name].get("joint_eval_observations")
        if (not isinstance(count, Mapping) or type(count.get("n_probes")) is not int
                or count["n_probes"] <= 0 or count.get("count_scope") != "summed_over_probes"
                or not isinstance(count.get("per_probe"), list)
                or len(count["per_probe"]) != count["n_probes"]
                or any(observation_status(item) not in ("observed", "unknown_unobserved")
                       for item in count["per_probe"])
                or any(count.get(key) != sum(item[key] for item in count["per_probe"])
                       for key in ("tokens", "calls"))
                or status != observation_status(count)):
            raise CostCurrencyError(f"{name}: pilot observation counts/status mismatch")
        for fmt, row in entries.items():
            if row.get("joint_eval_status") != status or row.get("joint_eval_observations") != count:
                raise CostCurrencyError(f"{name}/{fmt}: pilot observation identity mismatch")
            probe = row.get('probe_identity', {})
            if (probe.get('n_probes') != count['n_probes'] or
                    len(row.get('probe_ids', ())) != count['n_probes'] or
                    len(row.get('signed_per_probe', ())) != count['n_probes'] or
                    len(row.get('x2_per_probe', ())) != count['n_probes']):
                raise CostCurrencyError(f'{name}/{fmt}: observation probes differ from joint probe identity')
            if status == 'unknown_unobserved' and (
                    any(value != 0.0 for value in row['signed_per_probe']) or
                    any(value != 0.0 for value in row['x2_per_probe'])):
                raise CostCurrencyError(f'{name}/{fmt}: unobserved panel row has nonzero projection')
    answer = _require_joint_run_currency(cost_data, costs, sampled_research=True)
    if answer is None or answer["joint_aura_rows"] != sum(map(len, costs.values())):
        raise CostCurrencyError("sampled joint proposal requires homogeneous joint rows")
    return answer


def _require_joint_run_currency(cost_data, costs, *, sampled_research=False):
    """Joint AURA is an explicitly attested homogeneous measurement table.

    A weight-only AURA row and a joint row use related quadratic objectives,
    but mixing them makes the unmeasured activation side look free. Require
    every usable row, including the BF16 control, to carry the same complete
    joint measurement and probe identity before the allocator sees it.
    """
    provenance = cost_data.get("provenance")
    provenance = provenance if isinstance(provenance, Mapping) else {}
    anchors = provenance.get('joint_anchors')
    if (not sampled_research and ('joint_eval' in provenance
            or isinstance(anchors, Mapping) and 'joint_eval' in anchors
            or any(isinstance(entry, Mapping) and 'joint_eval_status' in entry
                   for rows in costs.values() if isinstance(rows, Mapping)
                   for entry in rows.values()))):
        raise CostCurrencyError('diagnostic joint evaluation requires a separate sampled-proposal '
                                'path or validated promotion; ordinary allocation/export remains closed')
    rows = [(unit, fmt, entry) for unit, per_unit in costs.items()
            if isinstance(per_unit, Mapping)
            for fmt, entry in per_unit.items()
            if isinstance(entry, Mapping) and "error" not in entry]
    claimed = provenance.get("joint_activation") is True or any(
        entry.get("cost_source") == "joint_aura"
        or entry.get("cost_currency") == "joint_aura_predicted_dloss"
        or "joint_operator_identity" in entry
        or "joint_operator_identity_sha256" in entry
        for _, _, entry in rows)
    if not claimed:
        return None
    from prismaquant.joint_aura_rows import JOINT_AURA_COST_CURRENCY, validate_joint_aura_entry
    from .glm_mtp import MTP_OBJECTIVE_SCHEMA
    from . import format_registry as fr

    if (provenance.get("cost_mode") != "aura"
            or provenance.get("joint_activation") is not True
            or provenance.get("cost_currency") != JOINT_AURA_COST_CURRENCY):
        raise CostCurrencyError("joint AURA requires matching aura/joint provenance")
    if not rows:
        raise CostCurrencyError("joint AURA table has no measured rows")
    probe_identity = None
    previous = None
    rate_count = 0
    for unit, fmt, entry in rows:
        try:
            if not validate_joint_aura_entry(entry):
                raise ValueError("mixes joint and non-joint cost rows")
            operator = entry["joint_operator_identity"]
            if operator["qname"] != unit or operator["format"] != fmt:
                raise ValueError("operator identity differs from its cost-table key")
            # Body provenance cannot turn a separately measured MTP objective
            # into a body price, even when every row shares that objective.
            objective = entry["probe_identity"].get("objective")
            if isinstance(objective, Mapping) and objective.get("schema") == MTP_OBJECTIVE_SCHEMA:
                raise ValueError("MTP objective cannot be admitted as a body joint AURA price")
            current = entry["probe_identity_sha256"]
            if probe_identity is not None and current != probe_identity:
                # Each row already validates its own bytes and sample moments.
                # Recorded probe/capture/producer metadata is a D32 seal, not
                # a reason to regenerate or silently relabel stored rows.
                refusal = ValueError("rows do not share one probe/calibration identity")
                if probe_identity_walls_differ(previous, entry['probe_identity']):
                    raise refusal
                from .dev_mode import seal_check
                seal_check("probe identity", previous, entry["probe_identity"],
                           where=f"joint AURA cost row {unit}/{fmt}",
                           same=False, refusal=refusal)
            probe_identity = current
            previous = entry["probe_identity"]
            rate_count += fr.parse_family_rung(fmt) is not None
        except (ValueError, TypeError, KeyError) as exc:
            raise CostCurrencyError(f"joint AURA cost row {unit}/{fmt}: {exc}") from exc
    return {"cost_mode": "aura", "expected_currency": "aura-adjoint",
            "cost_currency": JOINT_AURA_COST_CURRENCY,
            "rate_rows": rate_count, "joint_aura_rows": len(rows),
            "probe_identity_sha256": probe_identity,
            "activation_quantization_included": True,
            "measurement_status": "research"}
