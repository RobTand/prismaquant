"""Close the selected checkpoint's optional byte-matched uniform control."""
from contextlib import contextmanager
from functools import partial

from .digests import DIRECT_ASCII_STRICT as codec
from .pact_campaign_io import campaign_json, require, require_spark_host, write


def served_weight_digest(checkpoint, threads=None):
    """The digest of the served weights. ``threads`` limits the hash engine, which takes its whole budget by default."""
    require_spark_host()
    from . import shipcard, shipcard_rs
    from .digests import canonical_json_sha256

    manifest = shipcard.build_weight_content_manifest(checkpoint) if threads is None else shipcard_rs.run_shipcard(
        shipcard_rs.shipcard_engine(), "weight_manifest", root=checkpoint, threads=threads,
        exact=dict(schema=shipcard.WEIGHT_CONTENT_MANIFEST_SCHEMA, algorithm="sha256"))
    return canonical_json_sha256(manifest, where="served weight content")


@contextmanager
def _weight_digests(paths):
    """One function for each checkpoint that gives its digest. The hashes share the thread budget of one engine and overlap
    if it has a thread for each. A refusal cancels a hash that waits and does not wait for one that runs."""
    from .io_engine import ENGINE
    from .shipcard_rs import _sc_threads

    share, extra = divmod(_sc_threads(), len(paths))
    if not share:
        yield [partial(served_weight_digest, path) for path in paths]
        return
    hashes = []
    try:
        for i, path in enumerate(paths):
            hashes.append(ENGINE.submit(served_weight_digest, path, share + (i < extra)))
        yield [h.result for h in hashes]
    finally:
        for h in hashes:
            h.cancel()


def fill_control(spec, base, output, selected, arms):
    """Check both independent checkpoints against the promoted matched-byte control."""
    from .pact_v2_promotion import validated_pact_v2_receipt

    require_spark_host()
    require(not {"control_plan_report", "control_record", "shipcard"} & spec.keys(),
            "legacy control reports cannot verify a PQX release")
    candidate, control = arms[selected], arms[spec["control"]]
    require(candidate["kind"] == "pact" and control["kind"] == "uniform", "wrong byte-match arm kinds")
    paths = [base / spec[k] for k in ("candidate_dir", "control_dir")]
    require(not paths[0].samefile(paths[1]), "control must be a second checkpoint")
    receipt = validated_pact_v2_receipt(campaign_json((output / selected / "admitted.json").read_bytes()))
    require(receipt is not None, "control needs a promoted PQX assignment")
    count = candidate["artifact"]["quantizable_params"]
    require(type(count) is int and count > 0 and count == control["artifact"]["quantizable_params"],
            "different quantizable populations")
    with _weight_digests(paths) as digests:
        for arm, key, digest in zip((candidate, control), ("selected", "control"), digests, strict=True):
            artifact, measured = arm["artifact"], receipt.pqx[key]
            require(artifact["weight_content_sha256"] == digest()
                    and artifact["assignment_sha256"] == measured["assignment_sha256"]
                    and artifact["exported_wire_sha256"] == measured["artifact_sha256"]
                    and artifact["wire_bytes"] == measured["payload_bytes"],
                    f"{key} differs from the promoted PQX control comparison")
    return write(output, "control-measured.json", codec.encoded({
        key: receipt.pqx[key] for key in ("selected", "control", "control_slack")}))
