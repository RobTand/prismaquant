"""The selective encode manifest shared by the planner, dispatcher and pool readers."""
from collections import defaultdict
import math
from typing import Callable, Mapping, Sequence

from .contract_checks import Contract
from .digests import DIRECT_ASCII_STRICT as codec, is_sha256hex

MANIFEST_SCHEMA = "prismaquant.selective_encode_manifest.v1"
NATIVE_MXFP4 = "MXFP4_NATIVE"
MXFP4_Q256 = 1088  # Two 4-bit codes per byte and one scale byte per 32 weights.
PRICE_MODE_POST_THETA = "post_theta"
PRICE_MODE_FROZEN_RANK1 = "frozen_rank1"
PRICE_MODES = (PRICE_MODE_POST_THETA, PRICE_MODE_FROZEN_RANK1)
CELL_KINDS = ("anchor", "panel_certainty", "panel_random", "winner", "boundary", "guard_fallback", "fill")
WAVE0_NON_FILL_KINDS = frozenset({"anchor", "panel_certainty", "panel_random"})
WAVE1_NON_FILL_KINDS = frozenset({"winner", "boundary", "guard_fallback"})

MAX_UNIT_SECONDS_CEILING = 555.0
MAX_EXPERTS_PER_UNIT_CEILING = 16

#: The winners of a probe (#6661). A unit names the rates of each expert, so the encoder factors the Grams of an expert one time.
WINNER_SCHEMA = "prismaquant.selective_encode_manifest.v2"
WINNER_CODECS = ("URTQ1", "MXL1")
WINNER_PACKER = frozenset({"max_unit_seconds", "setup_seconds", "seconds_per_expert", "seconds_per_expert_rung", "max_experts_per_unit"})
_WINNER_KEYS = frozenset({"schema", "projections_per_expert", "tier_rungs", "codec_family", "packer", "units", "seeds"})
_WINNER_UNIT_KEYS = frozenset({"unit_id", "layer", "codec", "expert_rates", "expert_rungs", "predicted_seconds"})
_SEED_KEYS = frozenset({"unit_id", "layer", "expert_rates", "path", "sha256"})

check = Contract(ValueError, "sparse PACT: ")


def _check_positive_strictly_increasing_ints(values: Sequence[int], name: str, *, min_len: int = 1) -> tuple[int, ...]:
    check.require(
        isinstance(values, (tuple, list))
        and len(values) >= min_len
        and all(type(v) is int and v > 0 for v in values)
        and all(a < b for a, b in zip(values, values[1:])),
        f"{name} must be at least {min_len} strictly increasing positive integer(s)",
    )
    return tuple(values)


def _check_nonneg_strictly_increasing_ints(values: Sequence[int], name: str, *, min_len: int = 1) -> tuple[int, ...]:
    check.require(
        isinstance(values, (tuple, list))
        and len(values) >= min_len
        and all(type(v) is int and v >= 0 for v in values)
        and all(a < b for a, b in zip(values, values[1:])),
        f"{name} must be at least {min_len} strictly increasing non-negative integer(s)",
    )
    return tuple(values)


def _check_nonneg_int(value: int, name: str) -> int:
    check.require(type(value) is int and value >= 0, f"{name} must be a non-negative integer")
    return value


def _check_pos_int(value: int, name: str) -> int:
    check.require(type(value) is int and value > 0, f"{name} must be a positive integer")
    return value


def _check_finite_number(value: float, name: str, *, strictly_positive: bool = False) -> float:
    check.require(
        type(value) in (int, float)
        and math.isfinite(value)
        and (value > 0.0 if strictly_positive else value >= 0.0),
        f"{name} must be a finite {'positive' if strictly_positive else 'non-negative'} number",
    )
    return float(value)


def native_anchor_rungs(codec_family, tier_rungs, anchor_rungs):
    """Only the unchanged DSV4.1 routed MXFP4 source has a known zero loss."""
    check.require(isinstance(codec_family, Mapping) and codec_family.keys() == {str(q) for q in tier_rungs}
                  and all(type(f) is str and f.strip() == f and f for f in codec_family.values()),
                  "codec_family must identify each rung")
    native = tuple(q for q in tier_rungs if codec_family[str(q)] == NATIVE_MXFP4)
    check.require(not native or (native == (MXFP4_Q256,) and MXFP4_Q256 in anchor_rungs),
                  "native MXFP4 must be a 4.25 bpw anchor")
    return native


def _selective_unit_id(layer: int, wave: int, rates: Sequence[int], batch: int) -> str:
    return f"L{layer:02d}-w{wave}-r{'_'.join(map(str, rates))}-b{batch:03d}"


_MANIFEST_TOP_KEYS = frozenset({
    "schema", "wave", "projections_per_expert", "tier_rungs", "anchor_rungs",
    "b2_probes", "panel_seed", "price_mode", "packer", "panel", "cost_summary", "units",
})
_PACKER_KEYS = frozenset({
    "max_unit_seconds", "base_overhead_seconds", "seconds_per_expert_rung",
    "max_experts_per_unit", "preferred_expert_multiple", "allow_fill",
})
_UNIT_KEYS = frozenset({
    "unit_id", "wave", "layer", "experts", "rates_q256", "expert_rungs", "leaf_cells",
    "fill_cells", "fill_expert_rungs", "fill_leaf_cells", "cells_by_kind", "cell_counts_by_kind", "predicted_seconds",
})
_COST_SUMMARY_KEYS = frozenset({
    "total_grid_expert_rungs", "total_grid_leaf_cells",
    "selected_expert_rungs", "selected_leaf_cells",
    "fill_expert_rungs", "fill_leaf_cells",
    "charged_expert_rungs", "charged_leaf_cells",
    "charged_fraction", "cell_counts_expert_rungs", "cell_counts_leaf_cells",
    "unit_count", "total_predicted_seconds", "max_unit_predicted_seconds",
})


def _parse_manifest_rung_seconds(raw, tier_rungs: tuple[int, ...]) -> Callable[[int], float]:
    if isinstance(raw, Mapping):
        want_keys = {str(q) for q in tier_rungs}
        check.require(
            set(raw.keys()) == want_keys,
            "packer.seconds_per_expert_rung mapping must specify every tier rung exactly once",
        )
        per_q = {
            q: _check_finite_number(raw[str(q)], f"packer.seconds_per_expert_rung[{q}]", strictly_positive=True)
            for q in tier_rungs
        }
        return lambda q: per_q[q]
    scalar = _check_finite_number(raw, "packer.seconds_per_expert_rung", strictly_positive=True)
    return lambda _q: scalar


def validate_selective_encode_manifest(manifest: Mapping) -> None:
    """Fail-closed validation of a ``prismaquant.selective_encode_manifest.v1`` document."""
    check.require(
        isinstance(manifest, Mapping) and set(manifest) in (_MANIFEST_TOP_KEYS, _MANIFEST_TOP_KEYS | {"codec_family"}),
        "invalid selective encode manifest top-level keys",
    )
    check.require(manifest["schema"] == MANIFEST_SCHEMA, f"unsupported manifest schema {manifest['schema']!r}")
    wave = _check_nonneg_int(manifest["wave"], "manifest.wave")
    proj_mult = _check_pos_int(manifest["projections_per_expert"], "manifest.projections_per_expert")
    tier_rungs = _check_positive_strictly_increasing_ints(manifest["tier_rungs"], "manifest.tier_rungs", min_len=2)
    anchor_rungs = _check_positive_strictly_increasing_ints(manifest["anchor_rungs"], "manifest.anchor_rungs", min_len=1)
    check.require(set(anchor_rungs) <= set(tier_rungs), "manifest.anchor_rungs must be a subset of tier_rungs")
    native = native_anchor_rungs(manifest["codec_family"], tier_rungs, anchor_rungs) if "codec_family" in manifest else ()
    encode_rungs = tuple(q for q in tier_rungs if q not in native)
    _check_pos_int(manifest["b2_probes"], "manifest.b2_probes")
    check.require(type(manifest["panel_seed"]) is int, "manifest.panel_seed must be an integer")
    check.require(manifest["price_mode"] in PRICE_MODES, f"invalid manifest.price_mode {manifest['price_mode']!r}")

    packer = manifest["packer"]
    check.require(isinstance(packer, Mapping) and set(packer.keys()) == _PACKER_KEYS, "invalid manifest.packer keys")
    max_sec = _check_finite_number(packer["max_unit_seconds"], "packer.max_unit_seconds", strictly_positive=True)
    check.require(
        max_sec <= MAX_UNIT_SECONDS_CEILING,
        f"packer.max_unit_seconds {max_sec} exceeds hard ceiling {MAX_UNIT_SECONDS_CEILING}",
    )
    base_sec = _check_finite_number(packer["base_overhead_seconds"], "packer.base_overhead_seconds")
    check.require(base_sec < max_sec, "packer.base_overhead_seconds must be < max_unit_seconds")
    rung_sec = _parse_manifest_rung_seconds(packer["seconds_per_expert_rung"], encode_rungs)
    max_exp = _check_pos_int(packer["max_experts_per_unit"], "packer.max_experts_per_unit")
    check.require(
        max_exp <= MAX_EXPERTS_PER_UNIT_CEILING,
        f"packer.max_experts_per_unit {max_exp} exceeds hard ceiling {MAX_EXPERTS_PER_UNIT_CEILING}",
    )
    _check_pos_int(packer["preferred_expert_multiple"], "packer.preferred_expert_multiple")
    allow_fill = packer["allow_fill"]
    check.require(type(allow_fill) is bool, "packer.allow_fill must be a bool")

    panel_doc = manifest["panel"]
    check.require(isinstance(panel_doc, Mapping) and bool(panel_doc), "manifest.panel must be a non-empty dict")
    panel_layers: dict[int, tuple[set[int], set[int], set[int]]] = {}
    expected_w0_kinds: dict[tuple[int, int, int], str] = {}
    total_grid_er = 0
    anchor_set = set(anchor_rungs)
    for l_str, prec in panel_doc.items():
        check.require(isinstance(l_str, str) and l_str.isdecimal() and str(int(l_str)) == l_str, f"invalid manifest.panel layer key {l_str!r}")
        layer = int(l_str)
        check.require(
            isinstance(prec, Mapping) and set(prec.keys()) == {"experts", "expert_ids", "certainty", "random"},
            f"layer {layer}: invalid panel record",
        )
        n_e = _check_pos_int(prec["experts"], f"panel[{layer}].experts")
        check.require(n_e >= 2, f"panel[{layer}].experts must be >= 2")
        expert_ids = _check_nonneg_strictly_increasing_ints(prec["expert_ids"], f"panel[{layer}].expert_ids", min_len=2)
        check.require(len(expert_ids) == n_e, f"panel[{layer}].expert_ids length differs from experts")
        expert_id_set = set(expert_ids)
        cert = prec["certainty"]
        rand = prec["random"]
        check.require(
            isinstance(cert, list) and isinstance(rand, list)
            and all(type(x) is int and x >= 0 for x in cert)
            and all(type(x) is int and x >= 0 for x in rand)
            and cert == sorted(set(cert))
            and rand == sorted(set(rand))
            and set(cert).isdisjoint(set(rand))
            and (set(cert) | set(rand)) <= expert_id_set
            and bool(cert or rand),
            f"panel[{layer}]: invalid certainty/random expert lists",
        )
        cert_set, rand_set = set(cert), set(rand)
        panel_layers[layer] = (expert_id_set, cert_set, rand_set)
        total_grid_er += n_e * len(encode_rungs)
        for ex_id in expert_ids:
            for q in encode_rungs:
                if q in anchor_set:
                    expected_w0_kinds[(layer, ex_id, q)] = "anchor"
                elif ex_id in cert_set:
                    expected_w0_kinds[(layer, ex_id, q)] = "panel_certainty"
                elif ex_id in rand_set:
                    expected_w0_kinds[(layer, ex_id, q)] = "panel_random"

    units = manifest["units"]
    check.require(isinstance(units, list), "manifest.units must be a list")
    seen_ids: set[str] = set()
    seen_cells: set[tuple[int, int, int]] = set()
    seen_w0_non_fill: dict[tuple[int, int, int], str] = {}
    agg_kinds = {k: 0 for k in CELL_KINDS}
    sum_pred_sec = 0.0
    max_pred_sec = 0.0
    rung_set = set(encode_rungs)
    batches = defaultdict(int)

    for u in units:
        check.require(isinstance(u, Mapping) and set(u.keys()) == _UNIT_KEYS, "invalid manifest unit keys")
        uid = u["unit_id"]
        check.require(isinstance(uid, str) and bool(uid) and uid not in seen_ids, f"invalid or duplicate unit_id {uid!r}")
        seen_ids.add(uid)
        check.require(type(u["wave"]) is int and u["wave"] == wave, f"{uid}: unit wave disagrees with manifest wave")
        layer = u["layer"]
        check.require(type(layer) is int and layer in panel_layers, f"{uid}: unknown layer {layer!r}")
        expert_id_set, cert_set, rand_set = panel_layers[layer]
        panel_set = cert_set | rand_set
        experts = _check_nonneg_strictly_increasing_ints(u["experts"], f"{uid}.experts", min_len=1)
        check.require(set(experts) <= expert_id_set, f"{uid}: experts outside panel[{layer}].expert_ids")
        check.require(len(experts) <= max_exp, f"{uid}: experts count {len(experts)} exceeds max_experts_per_unit={max_exp}")
        rates = _check_positive_strictly_increasing_ints(u["rates_q256"], f"{uid}.rates_q256", min_len=1)
        check.require(set(rates) <= rung_set, f"{uid}: rates_q256 outside tier_rungs")
        check.require(f"w{wave}" in uid and f"L{layer:02d}" in uid, f"{uid}: unit_id must encode layer and wave")

        er = len(experts) * len(rates)
        check.require(u["expert_rungs"] == er, f"{uid}: expert_rungs mismatch")
        check.require(u["leaf_cells"] == er * proj_mult, f"{uid}: leaf_cells mismatch")

        fill_cells = u["fill_cells"]
        check.require(isinstance(fill_cells, list), f"{uid}: fill_cells must be a list")
        if not allow_fill:
            check.require(not fill_cells, f"{uid}: fill_cells present while packer.allow_fill is False")
        seen_fill: set[tuple[int, int]] = set()
        ex_set, rt_set = set(experts), set(rates)
        for pair in fill_cells:
            check.require(
                isinstance(pair, list) and len(pair) == 2 and type(pair[0]) is int and type(pair[1]) is int,
                f"{uid}: invalid fill_cells entry {pair!r}",
            )
            f_ex, f_q = pair[0], pair[1]
            check.require(f_ex in ex_set and f_q in rt_set, f"{uid}: fill cell {pair} outside unit box")
            check.require((f_ex, f_q) not in seen_fill, f"{uid}: duplicate fill cell {pair}")
            check.require(
                f_q not in anchor_set and f_ex not in panel_set,
                f"{uid}: fill cell {pair} overlaps Wave-0 anchor or panel population fit cell",
            )
            seen_fill.add((f_ex, f_q))
        check.require(fill_cells == sorted(fill_cells), f"{uid}: fill_cells must be canonically sorted")
        check.require(u["fill_expert_rungs"] == len(fill_cells), f"{uid}: fill_expert_rungs mismatch")
        check.require(u["fill_leaf_cells"] == len(fill_cells) * proj_mult, f"{uid}: fill_leaf_cells mismatch")

        for ex_id in experts:
            for q in rates:
                key = (layer, ex_id, q)
                check.require(key not in seen_cells, f"{uid}: duplicate cell {key} across manifest units")
                seen_cells.add(key)

        cbk = u["cells_by_kind"]
        check.require(
            isinstance(cbk, Mapping) and set(cbk.keys()) <= set(CELL_KINDS) and bool(cbk),
            f"{uid}: invalid cells_by_kind mapping",
        )
        box_cells = {(ex_id, q) for ex_id in experts for q in rates}
        partition_cells: set[tuple[int, int]] = set()
        for kind, pairs in cbk.items():
            check.require(isinstance(pairs, list) and bool(pairs), f"{uid}: cells_by_kind[{kind!r}] must be non-empty list")
            kind_seen: set[tuple[int, int]] = set()
            for pair in pairs:
                check.require(
                    isinstance(pair, list) and len(pair) == 2 and type(pair[0]) is int and type(pair[1]) is int,
                    f"{uid}: invalid cells_by_kind[{kind!r}] entry {pair!r}",
                )
                c_ex, c_q = pair[0], pair[1]
                check.require((c_ex, c_q) in box_cells, f"{uid}: cells_by_kind[{kind!r}] cell {pair} outside unit box")
                check.require((c_ex, c_q) not in partition_cells, f"{uid}: cell {pair} assigned to multiple kinds")
                kind_seen.add((c_ex, c_q))
                partition_cells.add((c_ex, c_q))
                g_key = (layer, c_ex, c_q)
                if wave == 0:
                    if kind == "fill":
                        check.require(g_key not in expected_w0_kinds, f"{uid}: Wave-0 fill cell overlaps required Wave-0 cell")
                    else:
                        check.require(kind in WAVE0_NON_FILL_KINDS, f"{uid}: invalid Wave-0 cell kind {kind!r}")
                        check.require(
                            expected_w0_kinds.get(g_key) == kind,
                            f"{uid}: Wave-0 cell {g_key} labeled {kind!r}, expected {expected_w0_kinds.get(g_key)!r}",
                        )
                        seen_w0_non_fill[g_key] = kind
                else:
                    check.require(
                        kind == "fill" or kind in WAVE1_NON_FILL_KINDS,
                        f"{uid}: Wave-{wave} manifest cannot carry Wave-0 kind {kind!r}",
                    )
                    check.require(
                        g_key not in expected_w0_kinds,
                        f"{uid}: Wave-{wave} cell {g_key} overlaps Wave-0 anchor or panel population",
                    )
            check.require(pairs == sorted(pairs), f"{uid}: cells_by_kind[{kind!r}] must be canonically sorted")
        check.require(partition_cells == box_cells, f"{uid}: cells_by_kind does not partition unit box")
        check.require(cbk.get("fill", []) == fill_cells, f"{uid}: cells_by_kind['fill'] disagrees with fill_cells")
        if "codec_family" in manifest:
            check.require(uid == _selective_unit_id(layer, wave, rates, batches[layer, rates]), f"{uid}: invalid packed unit ID")
            batches[layer, rates] += 1

        ukinds = u["cell_counts_by_kind"]
        expected_ukinds = {k: len(v) for k, v in cbk.items()}
        check.require(
            isinstance(ukinds, Mapping) and dict(ukinds) == expected_ukinds,
            f"{uid}: cell_counts_by_kind disagrees with cells_by_kind",
        )
        for k, v in ukinds.items():
            agg_kinds[k] += v

        pred_sec = _check_finite_number(u["predicted_seconds"], f"{uid}.predicted_seconds", strictly_positive=True)
        expected_sec = base_sec + float(len(experts)) * sum(rung_sec(q) for q in rates)
        check.require(
            math.isclose(pred_sec, expected_sec, rel_tol=1e-9, abs_tol=1e-5),
            f"{uid}: predicted_seconds {pred_sec} disagrees with recomputed {expected_sec:.6f}",
        )
        check.require(
            pred_sec <= MAX_UNIT_SECONDS_CEILING and expected_sec <= max_sec,
            f"{uid}: predicted_seconds {expected_sec} exceeds max_unit_seconds {max_sec}",
        )
        sum_pred_sec += pred_sec
        max_pred_sec = max(max_pred_sec, pred_sec)

    if wave == 0:
        check.require(
            seen_w0_non_fill == expected_w0_kinds,
            f"Wave-0 manifest covers {len(seen_w0_non_fill)}/{len(expected_w0_kinds)} required Wave-0 cells",
        )

    cs = manifest["cost_summary"]
    check.require(isinstance(cs, Mapping) and set(cs.keys()) == _COST_SUMMARY_KEYS, "invalid manifest.cost_summary keys")
    if not agg_kinds["boundary"]:
        del agg_kinds["boundary"]
    fill_er = agg_kinds["fill"]
    sel_er = sum(v for k, v in agg_kinds.items() if k != "fill")
    charged_er = sel_er + fill_er
    expected_frac = charged_er / float(total_grid_er) if total_grid_er > 0 else 0.0
    check.require(
        cs["total_grid_expert_rungs"] == total_grid_er
        and cs["total_grid_leaf_cells"] == total_grid_er * proj_mult
        and cs["selected_expert_rungs"] == sel_er
        and cs["selected_leaf_cells"] == sel_er * proj_mult
        and cs["fill_expert_rungs"] == fill_er
        and cs["fill_leaf_cells"] == fill_er * proj_mult
        and cs["charged_expert_rungs"] == charged_er
        and cs["charged_leaf_cells"] == charged_er * proj_mult
        and math.isclose(float(cs["charged_fraction"]), expected_frac, rel_tol=1e-12, abs_tol=1e-15)
        and cs["cell_counts_expert_rungs"] == agg_kinds
        and cs["cell_counts_leaf_cells"] == {k: v * proj_mult for k, v in agg_kinds.items()}
        and cs["unit_count"] == len(units)
        and math.isclose(float(cs["total_predicted_seconds"]), sum_pred_sec, rel_tol=1e-9, abs_tol=1e-5)
        and math.isclose(float(cs["max_unit_predicted_seconds"]), max_pred_sec, rel_tol=1e-9, abs_tol=1e-5),
        "manifest.cost_summary disagrees with packed units",
    )


def winner_unit_id(layer, family, batch):
    return f"L{layer:02d}-p1-{family.lower()}-b{batch:03d}"


def winner_seconds(packer, family, experts, rungs):
    """Setup, one pair of FP64 Grams and factors for each expert, and one encode for each of its rates."""
    return packer["setup_seconds"] + experts * packer["seconds_per_expert"] + rungs * packer["seconds_per_expert_rung"][family]


def check_winner_packer(packer):
    check.require(isinstance(packer, Mapping) and packer.keys() == WINNER_PACKER
                  and isinstance(packer["seconds_per_expert_rung"], Mapping) and packer["seconds_per_expert_rung"].keys() == set(WINNER_CODECS),
                  "invalid winner packer")
    for value in (packer["setup_seconds"], packer["seconds_per_expert"], *packer["seconds_per_expert_rung"].values()):
        _check_finite_number(value, "winner packer seconds", strictly_positive=True)
    _check_pos_int(packer["max_experts_per_unit"], "packer.max_experts_per_unit")
    check.require(_check_finite_number(packer["max_unit_seconds"], "packer.max_unit_seconds") <= MAX_UNIT_SECONDS_CEILING,
                  f"packer.max_unit_seconds exceeds {MAX_UNIT_SECONDS_CEILING}")


def validate_winner_manifest(manifest: Mapping) -> None:
    """Fail-closed validation of a ``selective_encode_manifest.v2``. Each cell is in one new unit of one codec, or comes from one prior seed."""
    check.require(isinstance(manifest, Mapping) and manifest.keys() == _WINNER_KEYS and manifest["schema"] == WINNER_SCHEMA
                  and manifest["projections_per_expert"] == 3, "invalid winner manifest")
    rungs, families, packer = manifest["tier_rungs"], manifest["codec_family"], manifest["packer"]
    _check_positive_strictly_increasing_ints(rungs, "winner tier_rungs")
    check.require(isinstance(families, Mapping) and families.keys() == set(map(str, rungs)) and set(families.values()) <= set(WINNER_CODECS),
                  "winner codec_family must identify each rung")
    check_winner_packer(packer)
    check.require(isinstance(manifest["units"], list) and isinstance(manifest["seeds"], list), "winner units and seeds must be lists")
    names, cells, batches = set(), set(), defaultdict(int)
    for box, seed in [*((u, False) for u in manifest["units"]), *((u, True) for u in manifest["seeds"])]:
        check.require(isinstance(box, Mapping) and box.keys() == (_SEED_KEYS if seed else _WINNER_UNIT_KEYS), "invalid winner unit keys")
        uid, layer, rates = box["unit_id"], _check_nonneg_int(box["layer"], "winner layer"), box["expert_rates"]
        check.require(type(uid) is str and uid and uid not in names, f"invalid or duplicate unit_id {uid!r}")
        names.add(uid)
        check.require(isinstance(rates, Mapping) and rates and all(type(e) is str and e.isdecimal() and str(int(e)) == e for e in rates), f"{uid}: invalid expert_rates")
        for e, qs in rates.items():
            check.require(set(_check_positive_strictly_increasing_ints(qs, f"{uid}: rates of expert {e}")) <= set(rungs), f"{uid}: a rate outside the menu")
            own = {(layer, int(e), q) for q in qs}
            check.require(cells.isdisjoint(own), f"{uid}: duplicate winner of expert {e}")
            cells |= own
        if seed:
            check.require(type(box["path"]) is str and box["path"].startswith("/") and is_sha256hex(box["sha256"]), f"{uid}: a seed needs a pinned unit record")
            continue
        family, count = box["codec"], sum(map(len, rates.values()))
        check.require(family in WINNER_CODECS and {families[str(q)] for qs in rates.values() for q in qs} == {family}, f"{uid}: a unit has one codec")
        check.require(uid == winner_unit_id(layer, family, batches[layer, family]), f"{uid}: invalid packed unit ID")
        batches[layer, family] += 1
        check.require(box["expert_rungs"] == count and len(rates) <= packer["max_experts_per_unit"]
                      and box["predicted_seconds"] == winner_seconds(packer, family, len(rates), count) <= packer["max_unit_seconds"],
                      f"{uid}: wrong cost, or a unit above its limits")


def manifest_sha256(manifest: Mapping) -> str:
    """Canonical SHA-256 digest of a validated selective encode manifest."""
    winners = isinstance(manifest, Mapping) and manifest.get("schema") == WINNER_SCHEMA
    (validate_winner_manifest if winners else validate_selective_encode_manifest)(manifest)
    return codec.sha256(manifest)
