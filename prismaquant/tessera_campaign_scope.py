"""The joint campaign scope: what a joint pass evaluates, derived from the bound census and plan.

Torch-free and below ``tessera_campaign_table``, so ``joint_catalog_extension`` can verify a
scope without importing the campaign table.
"""
from __future__ import annotations

import json
from pathlib import Path

from .digests import bytes_sha256hex, file_sha256hex

#: The calibration census ``--calibration-census`` reads and ``--census-out``
#: writes: the per-unit calibration row counts of the whole priced scope.
CENSUS_SCHEMA = "prismaquant.tessera_campaign_census.v1"


#: The scope a joint pass evaluates, and the two shapes it can take.  A
#: campaign-scoped pass evaluates every unit and every window the campaign's
#: census defines; a diagnostic pass evaluates an explicitly frozen window
#: subset of that same roster.  The scope is *derived* from the census and
#: campaign plan the joint plan binds by sha256 -- never from a tally the plan
#: states about itself -- so a roster or window set narrowed without moving the
#: declared count cannot read as complete.  Two rosters of equal length with
#: different members are different scopes; so are two window sets of equal size
#: with different membership.
CAMPAIGN_SCOPE_SCHEMA = "prismaquant.tessera_joint_campaign_scope.v1"


COMPLETE_CAMPAIGN_SCOPE = "complete_campaign"


DIAGNOSTIC_SCOPE = "diagnostic_window_subset"


CAMPAIGN_SCOPE_KINDS = (COMPLETE_CAMPAIGN_SCOPE, DIAGNOSTIC_SCOPE)


PANEL_SCHEMA = "prismaquant.tessera_joint_eval_panel.v1"


PANEL_STATUS = "diagnostic_pilot"


class ScopeRefused(RuntimeError):
    """A joint row's evaluated scope is not the scope it is submitted for."""


def _bound_bytes(path: Path, expected: str, *, label: str, where: str,
                 mismatch_detail: str = "") -> bytes:
    raw = path.read_bytes()
    actual = bytes_sha256hex(raw)
    if actual != expected:
        raise ScopeRefused(
            f"{label}: {where} is {path}, which hashes to {actual}, "
            f"not the bound {expected}{mismatch_detail}")
    return raw


def _bound_json(plan: dict, key: str, *, label: str) -> dict:
    """The JSON artifact a joint plan binds by path and sha256, re-checked."""
    declared = (plan.get("inputs") or {}).get(key)
    if (not isinstance(declared, dict) or not isinstance(declared.get("path"), str)
            or not isinstance(declared.get("sha256"), str)):
        raise ScopeRefused(f"{label}: joint plan inputs.{key} is not a bound artifact")
    raw = _bound_bytes(Path(declared["path"]), declared["sha256"],
                       label=label, where=f"plan inputs.{key}")
    return json.loads(raw.decode("utf-8"))


def _bound_digest(container: dict, key: str, *, label: str, where: str) -> str:
    """One artifact a plan binds by path and sha256, re-checked, as its digest.

    The same check ``_bound_json`` makes, for the artifacts a scope *names* but
    never parses: the calibration tokens, the canonical capture manifest and the
    merged campaign checkpoint are large or non-JSON, and a digest is all the
    identity needs.  Omitting the check would let a plan bind a digest it does
    not hold.
    """
    declared = (container or {}).get(key)
    if (not isinstance(declared, dict) or not isinstance(declared.get("path"), str)
            or not isinstance(declared.get("sha256"), str) or not declared["sha256"]):
        raise ScopeRefused(f"{label}: {where} is not a bound artifact")
    path = Path(declared["path"])
    actual = file_sha256hex(path)
    if actual != declared["sha256"]:
        raise ScopeRefused(
            f"{label}: {where} is {path}, which hashes to {actual}, not the "
            f"bound {declared['sha256']}")
    return actual


def _census_draw(census: dict, *, label: str) -> dict:
    """The frozen draw a census was taken on, or a refusal naming the field."""
    draw: dict = {}
    for field in ("model", "text_sha256", "fit_ids_sha256"):
        value = census.get(field)
        if not isinstance(value, str) or not value:
            raise ScopeRefused(
                f"{label}: the census declares no {field}, so the calibration "
                "draw it was taken on is unidentified; a roster and a window "
                "count are not a draw")
        draw[field] = value
    for field in ("seed", "layer_stride"):
        value = census.get(field)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ScopeRefused(
                f"{label}: the census declares no integer {field}, so the "
                "calibration draw it was taken on is unidentified")
        draw[field] = value
    return draw


def joint_campaign_scope(plan: dict, *, label: str = "joint row") -> dict:
    """The exact roster and window identity one joint plan evaluates.

    Read from the plan's own bound census and campaign plan.  A plan whose
    census roster is not the campaign plan's roster, whose ``calib_seqlen`` is
    not the census ``seqlen``, or whose declared unit/group tallies do not
    equal the roster it actually bound refuses here -- the counts are checked
    against the identity, not accepted in place of it.
    """
    from prismaquant.cost_stage_checkpoint import canonical_json_sha256

    inputs = plan.get("inputs")
    if not isinstance(inputs, dict):
        raise ScopeRefused(f"{label}: the joint plan declares no inputs block")
    census = _bound_json(plan, "census", label=label)
    campaign = _bound_json(plan, "campaign_plan", label=label)
    if census.get("schema") != CENSUS_SCHEMA:
        raise ScopeRefused(
            f"{label}: census schema is {census.get('schema')!r}, expected {CENSUS_SCHEMA}")
    if Path(campaign["census"]).resolve() != Path(inputs["census"]["path"]).resolve():
        raise ScopeRefused(
            f"{label}: the campaign plan and the joint plan name different censuses")
    roster = census.get("unit_shapes")
    groups = census.get("anchor_groups")
    if (not isinstance(roster, dict) or not roster
            or not isinstance(groups, dict) or not groups):
        raise ScopeRefused(f"{label}: the census carries no exact roster")
    owners: set = set()
    for row in campaign.get("rows") or []:
        owners.update(row.get("members") or [])
    if owners != set(roster):
        raise ScopeRefused(
            f"{label}: the census roster is not the campaign plan's roster "
            f"({len(owners)} campaign members, {len(roster)} census units)")
    # The census is the window authority: a plan that narrows its own
    # ``n_calib_samples`` is a narrower scope, not the campaign's.
    campaign_windows = census.get("nsamples")
    seqlen = census.get("seqlen")
    if (isinstance(campaign_windows, bool) or not isinstance(campaign_windows, int)
            or campaign_windows <= 0 or not isinstance(seqlen, int) or seqlen <= 0):
        raise ScopeRefused(
            f"{label}: the census declares no window count or sequence length")
    execution = plan.get("execution") or {}
    if execution.get("calib_seqlen") != seqlen:
        raise ScopeRefused(
            f"{label}: plan calib_seqlen {execution.get('calib_seqlen')!r} is not "
            f"the census seqlen {seqlen!r}")
    evaluated = execution.get("n_calib_samples")
    panel = plan.get("joint_eval")
    if panel is None:
        kind, selection = COMPLETE_CAMPAIGN_SCOPE, None
        windows = evaluated
    else:
        kind = DIAGNOSTIC_SCOPE
        if (not isinstance(panel, dict) or panel.get("schema") != PANEL_SCHEMA
                or panel.get("status") != PANEL_STATUS):
            raise ScopeRefused(
                f"{label}: a narrow scope needs an explicit {PANEL_SCHEMA} "
                f"panel with status {PANEL_STATUS!r}")
        selected = panel.get("selection")
        windows = selected.get("size") if isinstance(selected, dict) else None
        if (isinstance(windows, bool) or not isinstance(windows, int)
                or not 0 < windows < campaign_windows):
            raise ScopeRefused(
                f"{label}: a diagnostic scope selects a strict, sized subset of the "
                f"{campaign_windows}-window campaign, got {windows!r}")
        if panel.get("shape") != [windows, seqlen]:
            raise ScopeRefused(
                f"{label}: the diagnostic panel shape {panel.get('shape')!r} is not "
                f"[{windows}, {seqlen}]")
        selection = canonical_json_sha256(panel, where=f"{label} joint evaluation panel")
    if isinstance(windows, bool) or not isinstance(windows, int) or windows <= 0:
        raise ScopeRefused(f"{label}: the plan evaluates no windows")
    if kind == COMPLETE_CAMPAIGN_SCOPE and windows != campaign_windows:
        raise ScopeRefused(
            f"{label}: a campaign-scoped plan evaluates all {campaign_windows} "
            f"windows, got {windows}; freeze the subset as an explicit diagnostic panel")
    declared = (inputs.get("required_source_units"),
                inputs.get("required_campaign_groups"))
    if declared != (len(roster), len(groups)):
        raise ScopeRefused(
            f"{label}: the plan declares {declared[0]!r}/{declared[1]!r} units/groups "
            f"but bound {len(roster)}/{len(groups)}; a count is not the roster")
    # The draw and the capture are the other half of "the same calibration
    # contract": the roster says which Linears were priced, this says over which
    # windows, which corpus revision and which tokenizer ids, and which captured
    # activations were read. Read from the plan's own bound artifacts, so a plan
    # cannot restate one it does not hold.
    calibration_sha256 = canonical_json_sha256({
        "census_draw": _census_draw(census, label=label),
        "window_count": campaign_windows,
        "calib_seqlen": seqlen,
        "calibration_input_sha256": _bound_digest(
            plan, "calibration_input", label=label,
            where="joint plan calibration_input"),
        "canonical_capture_sha256": _bound_digest(
            plan, "canonical_capture", label=label,
            where="joint plan canonical_capture"),
    }, where=f"{label} calibration identity")
    # The candidate roster is `identity.units[unit].menu` inside the campaign's
    # merged checkpoint, and the joint loader refuses any priced rung outside
    # it. Binding that artifact binds the exact (unit, format) roster the pass
    # is admitted against: a reduced or substituted menu is different bytes, so
    # it is a different campaign. The bind costs ONE sequential read of the
    # artifact per submission (``_bound_digest`` hashes it rather than trusting
    # the plan's own number); what it avoids is parsing the identity into the
    # graph, which is the memory the joint loader's streaming seal exists to
    # remove.
    campaign_checkpoint_sha256 = _bound_digest(
        inputs, "merged_checkpoint", label=label,
        where="joint plan inputs.merged_checkpoint")
    return {
        "schema": CAMPAIGN_SCOPE_SCHEMA,
        "kind": kind,
        "source_roster_sha256": canonical_json_sha256(
            sorted(roster), where=f"{label} source roster"),
        "source_unit_count": len(roster),
        "campaign_group_roster_sha256": canonical_json_sha256(
            groups, where=f"{label} campaign group roster"),
        "campaign_group_count": len(groups),
        "window_count": windows,
        "campaign_window_count": campaign_windows,
        "calib_seqlen": seqlen,
        "selection_sha256": selection,
        "calibration_sha256": calibration_sha256,
        "campaign_checkpoint_sha256": campaign_checkpoint_sha256,
    }


CAMPAIGN_IDENTITY_SCHEMA = "prismaquant.tessera_joint_campaign_identity.v1"


#: The fields of the frozen campaign identity a submission has to reproduce.
#: ``window_count`` is deliberately absent: the campaign identity names the
#: campaign's own window total, and whether a plan evaluates all of it is the
#: ``kind`` the caller requires, not a property of the campaign.
#: ``selection_sha256`` is absent for the same reason -- a diagnostic subset is
#: a different ``kind`` of the same campaign, and its panel identity travels in
#: the scope the submission is stamped with. ``calibration_sha256`` is NOT
#: absent: the pilot and the full continuation read one draw and one capture, so
#: both have to reproduce it, and it deliberately excludes the panel so that
#: they can.
CAMPAIGN_IDENTITY_FIELDS = (
    "source_unit_count", "source_roster_sha256",
    "campaign_group_count", "campaign_group_roster_sha256",
    "campaign_window_count", "calib_seqlen",
    "calibration_sha256", "campaign_checkpoint_sha256")


def campaign_identity(scope: dict) -> dict:
    """The frozen identity of the campaign a scope belongs to.

    Derived from a plan's bound census so that the pilot and the full
    continuation can be held to one roster and one window total without either
    of them restating it.  An operator seals this once and passes it to every
    joint submission; the generic path never hardcodes the numbers.
    """
    record = {"schema": CAMPAIGN_IDENTITY_SCHEMA,
              **{field: scope[field] for field in CAMPAIGN_IDENTITY_FIELDS}}
    return record


def verify_joint_campaign_scope(plan: dict, *, require_scope: str,
                                campaign: dict, label: str = "joint row") -> dict:
    """Refuse a joint submission whose scope is not the scope it claims.

    ``require_scope`` is what the caller is submitting *for*, and a diagnostic
    subset is not the campaign's score: asking for ``complete_campaign`` and
    handing it a plan that evaluates 16 of 512 windows refuses here, before the
    read set is built, rather than surfacing as a shortfall in the merged cost
    after the GPU window has closed.

    ``campaign`` is the frozen campaign identity the submission belongs to.  It
    is required: a plan is self-consistent with whatever census it binds, so
    without an identity that is fixed *outside* the plan a coherently narrowed
    roster would still read as the whole campaign.  Every identity field is
    compared exactly -- the counts are a convenience of the record, not the
    acceptance.
    """
    if require_scope not in CAMPAIGN_SCOPE_KINDS:
        raise ScopeRefused(
            f"{label}: unknown required scope {require_scope!r}; expected one of "
            f"{', '.join(CAMPAIGN_SCOPE_KINDS)}")
    if not isinstance(campaign, dict) or campaign.get("schema") != CAMPAIGN_IDENTITY_SCHEMA:
        raise ScopeRefused(
            f"{label}: a joint submission must bind a {CAMPAIGN_IDENTITY_SCHEMA} "
            "campaign identity; a plan's own census cannot show its own scope is "
            "the campaign's")
    # A field the identity does not carry cannot be compared, and "absent"
    # compares unequal to every value -- which is how an identity sealed before
    # the calibration and candidate-roster binding would refuse the *right*
    # plan with a message about the wrong thing. Name the re-seal instead.
    absent = [field for field in CAMPAIGN_IDENTITY_FIELDS if field not in campaign]
    if absent:
        raise ScopeRefused(
            f"{label}: the frozen campaign identity carries no "
            f"{', '.join(absent)}; it predates binding the calibration draw, the "
            "capture and the campaign's candidate roster, and must be re-sealed "
            "from a campaign-scoped plan before it can stand for the campaign")
    scope = joint_campaign_scope(plan, label=label)
    for field in CAMPAIGN_IDENTITY_FIELDS:
        declared = campaign.get(field)
        if declared != scope[field]:
            raise ScopeRefused(
                f"{label}: the plan's {field} is {scope[field]!r}, not the frozen "
                f"campaign identity's {declared!r}; a roster of equal length with "
                "different members is a different campaign")
    if scope["kind"] != require_scope:
        raise ScopeRefused(
            f"{label}: this submission requires a {require_scope} scope, but the "
            f"plan evaluates {scope['kind']} ({scope['window_count']} of "
            f"{scope['campaign_window_count']} windows over "
            f"{scope['source_unit_count']} units, selection "
            f"{scope['selection_sha256']}). A diagnostic subset is its own "
            "evidence; submit the campaign-scoped plan for the campaign's score.")
    return scope
