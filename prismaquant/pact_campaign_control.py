"""Close the selected checkpoint's optional byte-matched uniform control."""
from fractions import Fraction
from pathlib import Path

from .digests import DIRECT_ASCII_STRICT as codec
from .pact_campaign_io import read_json, read_pin, require, write


def fill_control(spec, base, output, selected, arms):
    from tessera.uniform_control import main as verify_bytes

    from .shipcard import load_shipcard, verify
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
    for arm, path in zip((candidate, control), paths, strict=True):
        ref = arm["artifact"]["manifest"]
        manifest = read_pin(path, dict(ref, path="tessera_serving_manifest.json"))
        if arm is control:
            from tessera.serving_plan import family_for
            from tessera.alphabet import grid_for_name

            expected = family_for(grid_for_name(rule["grid"])), rule["q256"]
            require(all((m["family"], r["q256"]) == expected for m in manifest["modules"].values()
                        for r in m["roles"]), "served control differs from the producer's uniform rung")
    count = candidate["artifact"]["quantizable_params"]
    require(count > 0 and count == control["artifact"]["quantizable_params"], "different quantizable populations")
    measured_path = output / "control-measured.json"
    args = ["verify", *map(str, paths), "--params", str(count),
            "--max-relative-slack", str(float(Fraction(*rule["match"]["max_relative_slack"]))),
            "--candidate-kl", str(candidate["metrics"]["kl_mean"]), "--control-kl", str(control["metrics"]["kl_mean"]),
            "--metric", "kl_vs_bf16", "--candidate-label", selected, "--report", str(measured_path)]
    require(verify_bytes(args) == 0, "exported candidate and control failed the byte match")
    measured = read_json(measured_path.read_bytes())
    block = dict(planned, candidate_label=selected, control=dict(rule, match=measured["match"]), verdict=measured["verdict"])
    write(output, "control-block.json", codec.encoded(block))
    card = read_pin(base, spec["shipcard"])
    write(output, "shipcard.json", codec.encoded(card))
    gold = read_pin(base, spec["control_record"])
    gold_path = output / "control-gold.json"
    write(output, gold_path.name, codec.encoded(gold))
    card_path = output / "shipcard.json"
    require(shipcard(["fill-control", str(card_path), "--control-block", str(output / "control-block.json"),
                      "--control-record", str(gold_path), "--control-model-dir", str(paths[1]),
                      "--model-dir", str(paths[0]), "--tool", card["slots"]["gold.kl"]["tool"]]) == 0,
            "shipcard refused the control gold record")
    problems = verify(load_shipcard(card_path), model_dir=paths[0], required=("gold.kl", "uniform_control"))
    require(not problems, f"control closure failed: {problems}")
