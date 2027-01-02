"""The numerical contract shared by the DSV4.1 workers and the pool reader."""
from math import isfinite
import re

from .digests import is_sha256hex

ROUTED_ENCODER = "urtq1-2"
ROUTED_RATES = (0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.5, 4, 4.5)
POOL_ROWS = 16384
SWIGLU_PRICE = "swiglu_vjp_w2_norm2"
PRICE_ROLES = ("w1", "w3")  # In the order of the pinned SwiGLU cotangents.


def routed_schedule(samples, width, role):
    """Return the feedback and damping for each routed input basis."""
    if role == "w2":
        return 0.5, 1.025 - samples / (samples + width)
    return 1.0, 0.3


def factor_dsv41_gram(encoder, hess, samples, prior, role):
    """Select the prior and schedule for the pinned encoder shared by the workers."""
    if (type(samples) is not int or samples < 0 or role not in (*PRICE_ROLES, "w2")
            or (prior is not None) != (role != "w2" or samples == 0)):
        raise ValueError("invalid routed Gram inputs or prior")
    return encoder.factor_routed_gram(hess, samples, prior, *routed_schedule(samples, len(hess), role))


def valid_routed_price(row, *, numeric_contract):
    """Check a routed marker after its wire shape has been verified. Old B2 rows can lack a price label."""
    unit, label = row.get("unit_price"), row.get("price", "unit (routed policy)")
    if numeric_contract is None:
        return "numeric_contract" not in row and unit is True and "price_sha256" not in row and (label == "unit (routed policy)" or
            isinstance(label, str) and re.fullmatch(r"unit \(verified: (?:0|[1-9][0-9]*) visits, 0 completion cotangents\)", label) is not None)
    role, n, floors = row["leaf"].rsplit(".", 1)[-1], row.get("samples"), row.get("floored_rows")
    if not (row.get("numeric_contract") == numeric_contract == ROUTED_ENCODER and role in (*PRICE_ROLES, "w2")
            and type(n) is int and n >= 0 and type(floors) is int and 0 <= floors < row["shape"][0]):
        return False
    priced = role in PRICE_ROLES and n > 0
    beta, sigma = routed_schedule(n, row["shape"][1], role)
    return (unit is (not priced) and row.get("price") == (SWIGLU_PRICE if priced else "unit (routed policy)")
            and (is_sha256hex(row.get("price_sha256")) if priced else "price_sha256" not in row and floors == 0)
            and row.get("near_miss_prior") is (role == "w2" and n == 0)
            and type(row.get("beta")) in (int, float) and type(row.get("sigma_reg")) in (int, float)
            and (row.get("beta"), row.get("sigma_reg")) == (beta, sigma))


class RoutedInputs:
    """All projections of an expert share one visit count. Each leaf shares one price digest across the rates of one numerical family of hosts.

    ``fleet`` = ``{host: family}`` of the pinned fleet. An unknown host is never consistent. Without a fleet, all rows are of one family. The last bits of
    an FP32 price differ between a Spark and celestia, so only the digest can differ between two families. In 539 units of Wave B, 5,433 leaves had cells
    of both families. Each one had equal counts of visits and floored rows, so these counts must agree on all hosts."""

    def __init__(self, fleet=None):
        self.fleet, self.samples, self.floors, self.prices = fleet, {}, {}, {}

    def consistent(self, row):
        leaf, n, price = row["leaf"], row["samples"], row.get("price_sha256")
        family, floor = self.fleet and self.fleet.get(row.get("host")), (row["floored_rows"], price is None)
        return ((self.fleet is None or family is not None) and self.samples.setdefault(leaf.rsplit(".", 1)[0], n) == n
                and self.floors.setdefault(leaf, floor) == floor and self.prices.setdefault((leaf, family), price) == price)


PLANES = ("ext.trellis", "urtq1", "su", "sv")


def cell_planes(fmt):
    if fmt.startswith("MXL1_"):
        from .mxl1 import PLANES as lattice
        return lattice
    return PLANES


def cell_layout(row, header, *, allow_v11=False):
    """A cell binds its rate and exact plane inventory to one codec."""
    fmt, rate = row["format"], row["rate"]
    if fmt.startswith("MXL1_"):
        from .mxl1 import check_tensors
        from .urtq_names import format_mxl1_name
        if fmt != format_mxl1_name(rate) or row["scale_dtype"] != "e8m0":
            raise ValueError("invalid MXL1 format or exponent dtype")
        return check_tensors(header, rate, row["shape"], row.get("mxl1"))
    from .urtq_names import format_urtq_name
    from .urtq_spec import check_urtq_tensors
    kw = dict(allow_v11=True) if allow_v11 else {}
    if "mxl1" in row or fmt != format_urtq_name(rate, **kw):
        raise ValueError("invalid URTQ1 cell format or rate")
    return check_urtq_tensors(header, rate, row["scale_dtype"], row["shape"], **kw)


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
