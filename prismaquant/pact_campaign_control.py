"""Close the selected checkpoint's optional byte-matched uniform control."""
from contextlib import contextmanager
from fractions import Fraction
from functools import partial

from .digests import DIRECT_ASCII_STRICT as codec
from .pact_campaign_io import read_pin, require, write, require_spark_host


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
    require_spark_host()
    from tessera.uniform_control import main as verify_bytes

    from .shipcard_cli import main as shipcard

    candidate = arms[selected]
    control = arms[spec["control"]]
    require(candidate["kind"] == "pact" and control["kind"] == "uniform", "wrong byte-match arm kinds")
    paths = [base / spec[k] for k in ("candidate_dir", "control_dir")]
    require(paths[0].resolve() != paths[1].resolve(), "control must be a second checkpoint")
    planned = read_pin(base, spec["control_plan_report"])
    rule = planned["control"]
    # The verify CLI compares actual exported roles. Its report has no search bracket.
    # Retain the producer plan's rung, dominance and slack contract for the shipcard.
    with _weight_digests(paths) as digests:
        for arm, path, digest in zip((candidate, control), paths, digests, strict=True):
            require(arm["artifact"]["weight_content_sha256"] == digest(),
                    "shipcard checkpoint differs from the served weight content")
            ref = arm["artifact"]["manifest"]
            manifest = read_pin(path, dict(ref, path="tessera_serving_manifest.json"))
            if arm is control:
                from tessera.serving_plan import family_for
                from tessera.alphabet import grid_for_name

                expected = family_for(grid_for_name(rule["grid"])), rule["q256"]
                lut = rule["grid"] == "E2M1x2"
                require(all((m["family"], r["q256"]) == expected
                            and ((lut and "scale_group_k" not in rule) or
                                 r.get("scale_group_k", m.get("scale_group_k", 16 if lut else None)) == rule.get("scale_group_k"))
                            for m in manifest["modules"].values()
                            for r in m["roles"]), "served control differs from the producer's uniform rung")
    count = candidate["artifact"]["quantizable_params"]
    require(count > 0 and count == control["artifact"]["quantizable_params"], "different quantizable populations")
    measured_path = output / "control-measured.json"
    args = ["verify", *map(str, paths), "--params", str(count),
            "--max-relative-slack", str(float(Fraction(*rule["match"]["max_relative_slack"]))),
            "--candidate-kl", str(candidate["metrics"]["kl_mean"]), "--control-kl", str(control["metrics"]["kl_mean"]),
            "--metric", "kl_vs_bf16", "--candidate-label", selected, "--report", str(measured_path)]
    require(verify_bytes(args) == 0, "exported candidate and control failed the byte match")
    card = read_pin(base, spec["shipcard"])
    write(output, "shipcard.json", codec.encoded(card))
    gold = read_pin(base, spec["control_record"])
    gold_path = output / "control-gold.json"
    write(output, gold_path.name, codec.encoded(gold))
    card_path = output / "shipcard.json"
    require(shipcard(["fill-control", str(card_path), "--control-block", str(measured_path),
                      "--control-record", str(gold_path), "--control-model-dir", str(paths[1]),
                      "--model-dir", str(paths[0]), "--tool", card["slots"]["gold.kl"]["tool"]]) == 0,
            "shipcard refused the control gold record")
    require(shipcard(["verify", str(card_path), "--model-dir", str(paths[0])]) == 0,
            "shipcard verification failed after fill-control")
    from .pact_campaign_io import campaign_json
    binding = campaign_json(card_path.read_bytes())["slots"]["uniform_control"]["manifest_binding"]
    for prefix, arm in (("candidate",candidate), ("control",control)):
        require(binding[prefix+"_weight_content_sha256"] == arm["artifact"]["weight_content_sha256"],
                "closed shipcard differs from the served weight content")
