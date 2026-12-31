"""Bind signed offers to BOINC work units and deliver committed outbox rows."""
from dataclasses import asdict, dataclass
import logging
import re
from typing import Protocol

from . import dag_federated_protocol as wire
from .contract_checks import Contract

_check = Contract(prefix="BOINC: ")
_log = logging.getLogger(__name__)
_MAX_INPUT = 1 << 20
_OFFER_ID = re.compile("[0-9a-f]{32}")
_BOINC_ACTIONS = ("offer", "offer_publish", "offer_replace", "offer_cancel")


class BoincServerSubmissionClient(Protocol):
    """Stage the bundle as argv[-1]. Run create_work with an argument list. Never set command_line.

    Use the fixed project templates. Deduplicate both operations by workunit name. Raise OSError on delivery failure.
    """

    def submit_workunit(self, argv: list[str], payload: bytes) -> None: ...
    def cancel_workunit(self, boinc_wu_name: str) -> None: ...


@dataclass(frozen=True)
class BoincWorkunitPayload:
    offer: wire.BoincWorkOfferRef
    bundle: bytes

    @property
    def argv(self) -> list[str]:
        name = self.offer.boinc_wu_name
        return ["create_work", "--appname", self.offer.boinc_app_name, "--wu_name", name, name + ".json"]


def _require_binding(offer, manifest):
    _check.require(type(offer) is wire.BoincWorkOfferRef and type(manifest) is wire.WorkManifestV2
                   and offer.signature and manifest.signature and offer.manifest_sha256 == manifest.sha256
                   and offer.campaign_id == manifest.binding.campaign_id and offer.cell_id == manifest.cell_id,
                   "offer and signed manifest differ")
    for token in (offer.offer_id, offer.supersedes_offer_id_or_none):
        if token is not None:
            _check.string(token, where="offer_id", pattern=_OFFER_ID)


def build_boinc_workunit_payload(offer_ref: wire.BoincWorkOfferRef, work_manifest: wire.WorkManifestV2, *,
                                 boinc_project_url: str, controller_public_key: bytes) -> BoincWorkunitPayload:
    _require_binding(offer_ref, work_manifest)
    _check.require(offer_ref.boinc_project_url == boinc_project_url and offer_ref.authentic(controller_public_key)
                   and work_manifest.authentic(controller_public_key), "wrong project or controller signature")
    bundle = wire.codec.encoded(dict(offer_ref=asdict(offer_ref), work_manifest=asdict(work_manifest)))
    _check.require(len(bundle) <= _MAX_INPUT, "offer exceeds the input limit")
    return BoincWorkunitPayload(offer_ref, bundle)


def outbound_sender(client: BoincServerSubmissionClient, *, boinc_project_url, controller_public_key, clock, relay_send):
    """Acknowledge the committed outbox row only after all BOINC operations succeed."""
    def send(queue, seq, kind, message):
        if queue != wire.TrustClass.PUBLIC_VOLUNTEER or kind not in _BOINC_ACTIONS:
            return relay_send(queue, seq, kind, message)
        try:
            if kind == "offer_cancel":
                _check.exact_mapping(message, keys=frozenset({"kind", "offer_id", "workunit_name"}), where=kind)
                token = _check.string(message["offer_id"], where="offer_id", pattern=_OFFER_ID)
                _check.require(message["kind"] == kind and message["workunit_name"] == "pq_" + token,
                               "wrong cancellation target")
                client.cancel_workunit(message["workunit_name"])
            else:
                _check.exact_mapping(message, keys=frozenset({"offer", "manifest"}), where=kind)
                ref = wire.BoincWorkOfferRef.parse(message["offer"])
                payload = build_boinc_workunit_payload(ref, wire.WorkManifestV2.parse(message["manifest"]),
                                                       boinc_project_url=boinc_project_url,
                                                       controller_public_key=controller_public_key)
                previous = ref.supersedes_offer_id_or_none
                _check.require(kind == "offer" or (kind == "offer_replace") == bool(previous), "wrong offer action")
                if previous:
                    client.cancel_workunit("pq_" + previous)
                if clock() < ref.offer_expires_utc_s:
                    client.submit_workunit(payload.argv, payload.bundle)
        except OSError:
            _log.exception("BOINC delivery pending for outbox row %s", seq)
            return False
        return True

    return send
