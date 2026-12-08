"""Read catalog metadata and check it against the supplied wire and Hessian contracts.

A v1 catalog has one measured cost source. V2 indexes each cell's source so a
carried v1 cell keeps its original bytes and measured cost (PQ #1432).
Callers supply the readers for the installed wire contract and authenticated Hessian files.
"""
import json
import pickle

from .schemas import Contract
from .stage_inputs import read_bound as _read_bound

CATALOG_SCHEMA_V1 = "prismaquant.t4_adopted_catalog.v1"
CATALOG_SCHEMA_V2 = "prismaquant.t4_adopted_catalog.v2"
CATALOG_SCHEMAS = (CATALOG_SCHEMA_V1, CATALOG_SCHEMA_V2)

_require = Contract(ValueError, "joint catalog extension: ").require


def require_catalog_match(a, b, message):
    _require(a == b, message + " differs")


def read_catalog_json(bound, label):
    return json.loads(_read_bound(bound, label))


def catalog_sources(catalog):
    """Return the measured sources of a v1 or v2 catalog, including partial catalogs."""
    if catalog.get("schema") == CATALOG_SCHEMA_V2:
        return list(catalog.get("sources") or ())
    return [{"cost": catalog.get("cost"), "anchor_journal": catalog.get("anchor_journal"),
             "reseal_proof": catalog.get("reseal_proof")}]


def catalog_view(catalog):
    """Check the declared formats and return the source index for each cell in catalog order."""
    _require(isinstance(catalog, dict), "candidate catalog is not a mapping")
    schema = catalog.get("schema")
    _require(schema in CATALOG_SCHEMAS, f"candidate overlay schema {schema!r} is not a known catalog schema")
    cells = catalog.get("cells")
    _require(isinstance(cells, list) and cells, "overlay cells are missing")
    if schema == CATALOG_SCHEMA_V1:
        _require(isinstance(catalog.get("format"), str), "v1 catalog names no added format")
        formats = (catalog["format"],)
        cell_sources = [0] * len(cells)
    else:
        formats = catalog.get("formats")
        _require(isinstance(formats, list) and formats and all(isinstance(f, str) for f in formats)
                 and formats == sorted(set(formats)), "v2 catalog formats must be a sorted unique list")
        formats = tuple(formats)
        cell_sources = catalog.get("cell_sources")
        _require(isinstance(cell_sources, list) and len(cell_sources) == len(cells),
                 "v2 catalog cell_sources must name one source per cell")
    sources = catalog_sources(catalog)
    _require(bool(sources) and all(isinstance(source, dict) and isinstance(source.get("cost"), dict)
                                   for source in sources), "catalog names no measured cost source")
    _require(all(type(index) is int and 0 <= index < len(sources) for index in cell_sources),
             "catalog cell names no declared source")
    for cell in cells:
        _require(isinstance(cell, dict) and cell.get("format") in formats,
                 "catalog cell format is not a declared added format")
    require_catalog_match(sorted({cell["format"] for cell in cells}), list(formats), "catalog declared formats")
    carried = catalog.get("carried_from", [])
    _require(isinstance(carried, list) and all(isinstance(b, dict) and set(b) == {"path", "sha256"}
                                               for b in carried), "catalog carried_from must be bindings")
    return {"formats": formats, "sources": sources, "cell_sources": cell_sources, "carried_from": carried}


def extended_roster(formats, added):
    """Insert sorted additions before BF16 so the loaded roster matches Stage B's prepared order (PQ #990)."""
    formats = tuple(formats)
    added = (added,) if isinstance(added, str) else tuple(added)
    _require(bool(formats) and formats[-1] == "BF16", "base candidate roster must retain terminal BF16")
    _require(len(set(added)) == len(added) and "BF16" not in added, "added candidates must be distinct Tessera formats")
    _require(not set(added) & set(formats), "added candidate is already in the base roster")
    return (*formats[:-1], *sorted(added), "BF16")


def _family_attested_template(contract, family):
    """Validate and extract the rung-invariant attested wire template for ``family``."""
    rows = [row for row in contract.get("formats") or () if isinstance(row, dict) and row.get("family") == family]
    _require(len(rows) == 1, f"the pinned Tessera contract publishes {len(rows)} format rows for {family}")
    row = rows[0]
    _require(row.get("kind") == "tessera_wire", f"{family} is not a Tessera wire family")
    pattern = row.get("name_pattern")
    span = row.get("reader_rate_range_q256")
    step = row.get("reader_rate_step_q256")
    _require(isinstance(span, list) and len(span) == 2 and all(type(v) is int for v in span),
             f"{family} publishes no reader_rate_range_q256")
    _require(type(step) is int and step > 0, f"{family} publishes no reader_rate_step_q256")
    low, high = span
    entries = row.get("attested_wire")
    _require(isinstance(entries, list) and entries and all(isinstance(e, dict) for e in entries),
             f"{family} publishes no attested_wire entries")
    templates = [{key: value for key, value in entry.items() if key != "q256"} for entry in entries]
    _require(all(template == templates[0] for template in templates),
             f"{family}: attested_wire entries disagree on a field other than q256")
    grid = row.get("grid")
    _require(isinstance(grid, str) and templates[0].get("grid", grid) == grid,
             f"{family}: attested_wire grid differs from the format row")
    return pattern, low, high, step, grid, templates[0]


def added_format_recipe(read_contract, /, fmt, *, contract=None):
    """Build the wire recipe from the family's attested template and reader rate range."""
    family, sep, rate = str(fmt).rpartition("_R")
    _require(bool(sep and family and rate.isdigit()), f"added format {fmt!r} is not spelled FAMILY_R<q256>")
    q256 = int(rate)
    if contract is None:
        contract = read_contract()
    pattern, low, high, step, grid, template = _family_attested_template(contract, family)
    if pattern is not None:
        require_catalog_match(pattern.format(k=q256), fmt, f"{fmt}: the contract's name pattern")
    _require(low <= q256 <= high, f"{fmt}: q256 {q256} is outside the reader range [{low}, {high}]")
    _require((q256 - low) % step == 0, f"{fmt}: q256 {q256} is off the reader step {step} from {low}")
    return {**template, "grid": grid, "q256": q256}


def _hessian_reference_commitments(open_reference, /, hessian, where):
    """Check a workspace's capture seal and binding before reading its unit commitments."""
    path = hessian.get("capture_path") if isinstance(hessian, dict) else None
    _require(isinstance(path, str) and bool(path), where + " Hessian reference path is missing")
    with open_reference(path) as owner:
        require_catalog_match(owner.descriptor["capture_sha256"], hessian.get("capture_sha256"), where + " Hessian reference seal")
        require_catalog_match(owner.binding(), hessian.get("reference_binding"), where + " Hessian reference binding")
        return owner.binding(), owner.committed_units()


def _overlay_hessian_commitments(open_reference, /, overlay_hessian, panel_hessian):
    """Return each workspace's unit digests after checking their common capture and census."""
    _require(isinstance(overlay_hessian, dict) and overlay_hessian.get("reference_binding") is not None
             and panel_hessian.get("reference_binding") is not None,
             "overlay measured H capture_sha256 differs")
    overlay_binding, overlay_units = _hessian_reference_commitments(
        open_reference, overlay_hessian, "overlay measured")
    panel_binding, panel_units = _hessian_reference_commitments(open_reference, panel_hessian, "panel")
    require_catalog_match(overlay_binding, panel_binding, "overlay measured H canonical capture and census")
    return overlay_units, panel_units


def hessian_references(payload):
    """Read Hessian provenance from the panel and each bound overlay cost file."""
    provenance = (payload or {}).get("provenance") or {}
    primary = provenance.get("hessian")
    captures = {}

    def add(hessian):
        if isinstance(hessian, dict) and hessian.get("capture_sha256"):
            captures.setdefault(hessian["capture_sha256"], dict(hessian))

    add(primary)
    overlays = []
    if provenance.get("catalog_extension") is not None:
        document = read_catalog_json(provenance["catalog_extension"], "catalog extension")
        plan = read_catalog_json(document["inputs"]["extended_plan"], "extended plan")
        overlays.append(plan.get("inputs", {}).get("candidate_overlay"))
    overlays.append(provenance.get("candidate_overlay"))
    for bound in overlays:
        if bound is None:
            continue
        catalog = read_catalog_json(bound, "candidate overlay")
        for source in catalog_sources(catalog):
            costs = pickle.loads(_read_bound(source["cost"], "overlay measured scalar costs"))
            add((costs.get("provenance") or {}).get("hessian"))
    return {"primary": primary.get("capture_sha256") if isinstance(primary, dict) else None,
            "captures": captures}
