"""Recover the published campaign binding from its existing sealed quantum.

The interrupted producer's caller identity remains evidence. A new capture's
receipt uses the canonical roster and scope already sealed by the campaign.
No numeric measurement or old boundary identity is changed.
"""
from __future__ import annotations

from .digests import bytes_sha256hex, text_sha256hex
from .schemas import strict_json_loads
from .staged_manifest import read_document

PROOF_READ_MAX_BYTES = 64 << 20


class ForwardRecoveryRefused(RuntimeError):
    pass


def read_recovery_proof(path, expected=None, *, limit=PROOF_READ_MAX_BYTES):
    raw, _identity = read_document(path, limit)
    sha = bytes_sha256hex(raw)
    if expected is not None and sha != expected:
        raise ForwardRecoveryRefused('recovery proof SHA256 mismatch')
    def invalid(key):
        return ForwardRecoveryRefused(f'invalid recovery JSON: {key}')
    return strict_json_loads(raw, duplicate=invalid, constant=invalid), sha


def resolve_forward_campaign(document, *, plan_sha256, prepared_sha256,
                             read_manifest_sha256, formats_by_qname,
                             calibration_shape):
    from .cost_stage_checkpoint import canonical_json_sha256
    from .joint_campaign_ledger import (require_quantum_campaign, roster_digest)

    bound = document['source_campaign_record']
    record, _ = read_recovery_proof(bound['path'], bound['sha256'])
    campaign = record['campaign']
    # Existing consumer validates the record's own canonical identity, schema,
    # exact campaign digests, scope and checkpoint binding.
    require_quantum_campaign(record, campaign)
    for field, expected in (('plan_sha256', plan_sha256),
                            ('prepared_sha256', prepared_sha256),
                            ('read_manifest_sha256', read_manifest_sha256)):
        if campaign.get(field) != expected:
            raise RuntimeError('forward recovery campaign differs in ' + field)
    names = sorted(formats_by_qname)
    canonical_roster = roster_digest(names)
    if campaign['unit_roster_sha256'] != canonical_roster:
        raise RuntimeError('forward recovery campaign unit roster differs')
    scope = campaign['campaign_scope']
    if (scope.get('source_unit_count') != len(names) or
            scope.get('source_roster_sha256') != canonical_json_sha256(
                names, where='forward recovery source roster') or
            list(calibration_shape) != [scope.get('window_count'),
                                        scope.get('calib_seqlen')] or
            scope.get('kind') != 'complete_campaign' or
            scope.get('window_count') != scope.get('campaign_window_count')):
        raise RuntimeError('forward recovery complete campaign geometry/roster differs')
    published = {field: campaign[field] for field in (
        'plan_sha256', 'prepared_sha256', 'read_manifest_sha256',
        'unit_roster_sha256', 'campaign_scope')}
    if document.get('published_campaign_identity') != published:
        raise RuntimeError('forward recovery published campaign identity differs')
    old = document['campaign_identity']
    for field in ('plan_sha256', 'prepared_sha256', 'read_manifest_sha256'):
        if old.get(field) != published[field]:
            raise RuntimeError('forward recovery original campaign differs in ' + field)
    # Precisely the historical caller bug: trailing newline and absent scope.
    # Also accept already-canonical records; no arbitrary rebinding exception.
    old_roster = text_sha256hex(''.join(name + '\n' for name in names))
    if (old.get('unit_roster_sha256') not in (old_roster, canonical_roster) or
            old.get('campaign_scope') not in (None, scope)):
        raise RuntimeError('forward recovery original caller binding is unsupported')
    return published
