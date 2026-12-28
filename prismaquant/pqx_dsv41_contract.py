"""The numerical contract shared by the DSV4.1 workers and the pool reader."""
from math import isfinite


def measured(value):
    return type(value) in (int, float) and isfinite(value) and value >= 0


def rejections(loss, guard, limit):
    """Missing measurements reject a cell. Invalid measurements invalidate its record."""
    row, rel = guard["max_row_rel_frob"], guard["rel_frob"]
    if not all(v is None or measured(v) for v in (row, rel)):
        raise ValueError("guard error")
    return [*guard["reasons"], *(name for name, bad in (
        ("loss", not measured(loss)), ("nonfinite_error", row is None or rel is None),
        ("campaign_max_row_rel_frob", row is None or row > limit)) if bad)]


def check_method(m, where="B2 method"):
    """The pinned sweep uses Rademacher probes at unit temperature on the fit draw."""
    if not (m.get("draw_role") == "b2_fit" and m.get("probe_distribution") == "rademacher"
            and type(m.get("temperature")) in (int, float) and m["temperature"] == 1
            and type(m.get("seed")) is int and all(type(m.get(k)) is int and m[k] > 0 for k in ("probes", "seq_len"))):
        raise ValueError(f"{where}: B2 method requires b2_fit, rademacher, temperature 1 and exact integers for seed, probes and seq_len")


DECISION_SCHEMA_V2 = "prismaquant.pqx_release_decision.v2"
_DECISION_V2_FIXED_TOP = ("config_sha256", "index_sha256", "source_tensors_sha256", "identity_sha256", "guard")
_DECISION_V2_FIXED_BOUND = ("capture_manifest_sha256", "generation_id")
_DECISION_V2_FIXED_B2 = ("contract", "draw_sha256", "mask_sha256", "draw_role", "seed", "probes", "seq_len", "probe_distribution", "temperature")


def check_decision_v2_agreement(evidence, base_evidence, require, where="decision v2"):
    """Decision v2 base and union evidence must agree on everything except writer, pool, plan, depth and roster."""
    for key in _DECISION_V2_FIXED_TOP:
        require(evidence[key] == base_evidence[key], f"{where}: differs in {key}")
    for key in _DECISION_V2_FIXED_BOUND:
        require(evidence["bound"][key] == base_evidence["bound"][key], f"{where}: differs in bound.{key}")
    for key in _DECISION_V2_FIXED_B2:
        require(evidence["b2"][key] == base_evidence["b2"][key], f"{where}: differs in b2.{key}")
