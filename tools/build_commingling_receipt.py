"""Convert the December 2026 GB10 dense benchmark. Run with python -m tools.build_commingling_receipt."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from prismaquant.commingling_receipt import (
    COMMINGLING_RECEIPT_SCHEMA, E4M3_LAYOUT_EVIDENCE, ComminglingReceipt, exact_ms, exact_receipt_json,
)
from prismaquant.contract_checks import Contract
from prismaquant.cost_stage_checkpoint import atomic_write_bytes
from prismaquant.digests import DIRECT_ASCII_STRICT, bytes_sha256hex

# The legacy files lack a common run ID and explicit launch flags. These exact pairs
# ran with the scoped flags below. A new producer should record its launch and result digest.
_RUNS = {
    "eager": ("ca7a132296df7929cffc698a975bbbaec5915c1ad4b6ee8ab2602ab4d9590755",
              "a16610e344bccedfe46c12486b2ba767add6dcff41e04ea2dee4911b2b83ce0f"),
    "graph": ("519abcf1d8022e727890fa3abda9eae4cf294f6f4a167d6193ee630d47863ec3",
              "e4ddfc9b307d086845d57899c201c3db72dea79db75d46b3ab94d89fb8d66c9d"),
}
_SITE_GROUPS = ("mlp.gate_proj", "mlp.up_proj")
_TICKS_PER_MS = 10**18  # The recorded means have at most 18 decimal places.
gb10 = Contract(prefix="GB10 commingling: ")


def _gb10_inventory(fixture, phases):
    operators, inventory = {}, []
    for tag, fmt in sorted(fixture["formats"].items()):
        family, rate = fmt.rsplit("_R", 1)
        for group, (columns, roles) in sorted(fixture["shapes"].items()):
            label = f"{tag}/{group}"
            shared_site = group in _SITE_GROUPS
            modules = [f"model.layers.{n}.{group}" for n in range(1 if shared_site else 24)]
            widths = [width for role, width in roles]
            launches = {p: fixture["launch_pairs"][tag][group][str(phase["M"])] for p, phase in phases.items()}
            operators[label] = dict(rank=0, modules=modules, family=family, structure="dense",
                                    quantizer={"T4": "scaled_fp4_quant", "T8": "scaled_fp8_quant", "T16": "bf16"}[tag],
                                    role_order=[role for role, width in roles],
                                    role_rows=widths, columns=columns, reference_rungs=[int(rate)] * len(roles),
                                    alias="shared_input/x" if shared_site else f"per_layer/{group}/input", launches=launches)
            if family == "TESSERA_E4M3_K1":
                gb10.require(any(pair[1] == "native_window_decode_once_e4m3" for pair in launches.values()),
                             "missing decode-once launch")
                # The pinned prepare() checks the private weight storage of every physical module.
                # DecodedE4M3 defines the two tensor sizes. The run did not census other backings.
                for module in modules:
                    for tensor, size in (("decoded.weight", sum(widths) * columns), ("decoded.scale", 4 * sum(widths))):
                        inventory.append(dict(rank=0, backing=f"{tag}/{module}/{tensor}", byte_count=size,
                                              owners=[dict(operator=label, module=module, tensor=tensor)],
                                              evidence=E4M3_LAYOUT_EVIDENCE))
    return operators, inventory


def _gb10_document(run, watts, evidence):
    mode = run["mode"]
    digests = tuple(evidence[name]["sha256"] for name in ("results", "power"))
    gb10.require(_RUNS.get(mode) == digests, "unbound GB10 results/power pair or launch flags")
    gb10.require(run["measurement_status"] == "complete" and not watts["errors"], "incomplete measurement")
    rows, fixture = run["rows"], run["fixture"]
    gb10.require(rows.keys() == watts["rows"].keys(), "power schedules differ")
    if mode == "graph":
        gb10.require(rows.keys() == run["captures"].keys() and all(
            c["status"] == "captured" and c["replay_matches_eager"] is True for c in run["captures"].values()),
            "missing graph replay evidence")
    phases = {f"M{m}": dict(M=m, batch_size=None, context_length=None) for m in sorted({r["M"] for r in rows.values()})}
    operators, inventory = _gb10_inventory(fixture, phases)
    sites = []
    for key, row in sorted(rows.items()):
        phase = key.split("/")[0]
        work = watts["rows"][key]["work"]
        gb10.require(key == f"M{row['M']}/{row['schedule']}" and row["mode"] == mode
                     and work["steps"] == row["steps_per_batch"] * row["batches"]
                     and work["work_tokens"] == row["M"] * work["steps"], f"{key}: workload denominator mismatch")
        if row["kind"] != "shared_input":
            continue
        # The residual belongs to the whole joined two-reader site, including overlap.
        refs = row["additive_reference"]
        estimate = exact_ms(row["mean_ms"]) - sum(exact_ms(rows[f"{phase}/{name}"]["mean_ms"]) * exact_ms(weight)
                                                 for name, weight in refs.items())
        ticks = estimate * _TICKS_PER_MS
        gb10.require(ticks.denominator == 1, f"{key}: estimate cannot be expressed in whole ticks")
        left, right = row["readers"]
        shared = bool(row.get("twice_reference"))
        calls = row["quantizer_calls"]
        expected_calls = 1 if shared or right == "T16" else 2
        gb10.require(type(calls) is int and calls == expected_calls and (not shared or left == right),
                     f"{key}: quantizer_calls disagree with the reader schedule")
        right_alias = "left" if calls == 1 else "right"
        aliases = ["left", "identity" if right == "T16" else right_alias]
        price = dict(estimate_ticks=ticks.numerator, interval_ticks=None, aa_band_ticks=None, evidence="results",
                     aa_evidence=None, status="hold", admitted_ticks=None)
        sites.append(dict(phase=phase, site="model.layers.0.mlp/shared_input",
                          readers=[f"{left}/{_SITE_GROUPS[0]}", f"{right}/{_SITE_GROUPS[1]}"], aliases=aliases, price=price))

    rt = run["runtime"]
    # The checkpoint fingerprint covers only the source tensors used by this layer-0 fixture.
    digest = DIRECT_ASCII_STRICT.sha256
    weights = {tag: {name: item["weight_sha256"] for name, item in fixture["weights"][tag].items()}
               for tag in ("T4", "T8", "T16")}
    gb10.require(weights["T4"] == weights["T8"] == weights["T16"], "T4, T8 and T16 source weight hashes differ")
    scope = dict(checkpoint_kind="operator_fixture", checkpoint_sha256=digest([fixture["model"], fixture["source_layer"], weights["T8"]]),
                 profile_sha256=digest(fixture), runtime_image_digest=rt["image_digest"], tessera_commit=rt["tessera_commit"],
                 contract_sha256=rt["contract_sha256"], kernel_build_sha256=digest(fixture["extensions"]),
                 tessera_serve_mode="resident", tessera_e4m3_decode_once="1", forward_compiled=False,
                 execution_mode="cuda_graph" if mode == "graph" else mode,
                 runtime_flags={"TESSERA_DENSE_FUSED": "1", "TESSERA_FUSED_E4M3_MMA": "e4m3"},
                 tensor_parallel=1, rank_ownership=[f"{watts['active_host']}/{rt['device']}/0"], structure="dense", phases=phases,
                 operators=operators, fixed_launches={p: [] for p in phases}, routing_trace_sha256=None, routing_histogram={},
                 timing_rule=run["protocol"]["latency"], workload_denominator="input_tokens_per_operator_step",
                 protocol_sha256=digest([run["protocol"], run["seed"], rt, watts["method"]]),
                 required_fused_strata=[])
    # Aggregate contrasts mix both switch directions. The all-family bank also stays resident
    # for every schedule. Neither contrast measures a directed edge or an active-set checkpoint.
    return dict(schema=COMMINGLING_RECEIPT_SCHEMA, scope=scope, ticks_per_ms=_TICKS_PER_MS, evidence=evidence,
                site_rows=sites, boundary_rows=[], checkpoint_rows=[], fused_models=[],
                inventory_basis="decoded_copy_only", resident_inventory=inventory)


def build_commingling_receipt(results: Path, power: Path, output: Path) -> str:
    """Publish a validated receipt. These GB10 samples have no matched A/A trials."""
    output = Path(output)
    directory = output.parent.resolve()
    evidence = {}

    def source(label, path):
        path = Path(path).resolve()
        gb10.require(path != output.resolve(), "output would overwrite input evidence")
        data = path.read_bytes()
        # Keep receipts portable inside their directory. Name external GB10 run files by their absolute path.
        stored_path = path.relative_to(directory) if path.is_relative_to(directory) else path
        evidence[label] = dict(path=str(stored_path), byte_count=len(data), sha256=bytes_sha256hex(data))
        return gb10.mapping(exact_receipt_json(data), where=label)

    run, watts = source("results", results), source("power", power)
    try:
        document = _gb10_document(run, watts, evidence)
    except KeyError as exc:
        raise gb10.exception(f"missing input field or row {exc}") from exc
    data = DIRECT_ASCII_STRICT.encoded(document) + b"\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    ComminglingReceipt.parse(exact_receipt_json(data), directory=output.parent, expected_scope=document["scope"])
    atomic_write_bytes(output, data)
    return bytes_sha256hex(data)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("results", "power", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    print(build_commingling_receipt(**vars(parser.parse_args(argv))))


if __name__ == "__main__":
    main()
