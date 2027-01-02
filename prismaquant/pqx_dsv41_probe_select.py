"""Choose the format of each DSV4.1 unit from the probe documents, and build the work that the choice needs (#6661).

The price of an expert at a rung is a quadratic KL in nats for each active target. It is the sum over w1, w3 and w2 of

    1/2 * visits * Fisher energy of one visit / outputs * codec loss of one visit

* The visits are those of the capture. Wave 1 calibration uses raw capture visits, and the production uniform exposure prior is applied afterward so calibration does not cancel it.
* The Fisher energy is that of the teacher on the encode draw. The codec loss is the undamped loss of ``pqx_dsv41_probe``.
* The Wave 1 B2 gives one factor to all rungs of an expert. It is fitted on the URTQ1 rungs that the probe and Wave 1 share, and on no other rate.
* The dense units and the head have their exact Wave 1 B2, because the pool takes their bytes from Wave 1.
* When ``flip_mu > 0``, a symmetric active-parameter rate-distortion regularizer is added to both routed experts (planned exposure share) and dense leaves (active parameter share relative to routed active parameters).

There is no panel, no anchor and no B2 of a new render. ``allocate_winners`` then finds the optimum for the byte cap of each target. Each function gets
its inputs by digest, and the controller derives every output again."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from fractions import Fraction
from functools import partial
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from . import pqx_dsv41_sparse as layout
from .digests import DIRECT_ASCII_STRICT as codec, IncrementalSha256, bytes_sha256hex
from .pact_selective_manifest import WINNER_SCHEMA, check_winner_packer, manifest_sha256, winner_seconds, winner_unit_id
from .pqx_dsv41_pool import (
    cells, check, encode_dsv41_json, is_digest, leaves_of, load_dsv41_json, need, parse_dsv41_json, picked, plan_allows_v11, rate, routed_format,
)
from .pqx_dsv41_probe import ROLES, codec_rates, validate_probe_doc

POLICY, PRIOR_SEED, INDEX = "dsv41.probe_policy.v1", "dsv41.prior_seed.v1", "dsv41.probe_index.v1"
PRIOR_PROBES = "dsv41.prior_probes.v1"
SELECTION, RELEASE_PRICES, SOLVE = "dsv41.probe_selection.v1", "dsv41.probe_release_prices.v1", "dsv41.probe_solve.v1"
#: MXL1 and URTQ1 share one price scale. 128 experts and 57,828 active targets gave no stable correction (#6661).
PRICE = dict(routing_prior_beta=0.15, fisher_prior_visits=200, alpha_mxl1=1.0, flip_mu=0.0)
SLICES = ("urtq1", "mxl1")
STACK = "layers.{}.ffn.experts".format


# ---- the policy ----------------------------------------------------------------------------------------------------------


def read_probe_policy(ref, file_pin):
    """The pinned policy of a probe campaign. ``file_pin`` resolves each path against the folder of the policy."""
    path = file_pin(ref, "probe", Path())
    doc, base = load_dsv41_json(**path)[0], Path(path["path"]).parent
    need(isinstance(doc, dict) and doc.get("schema") == POLICY, "unknown probe policy")
    check.exact_mapping(doc, keys={"schema", "probe", "wave1_b2", "prior_seed", "source_sha256", "packer", "targets", "skip_refine_b2"} | (doc.keys() & {"price", "vllm_pqx_src", "prior_probes"}),
                        where="probe policy")
    need(type(doc["skip_refine_b2"]) is bool, "skip_refine_b2 is true or false")
    price = PRICE | check.mapping(doc.get("price", {}), where="probe price")
    need(price.keys() == PRICE.keys() and all(type(v) in (int, float) and math.isfinite(v) for v in price.values())
         and 0 < price["routing_prior_beta"] < 1 and price["fisher_prior_visits"] >= 0 and price["alpha_mxl1"] > 0
         and price["flip_mu"] >= 0, "invalid probe price")
    need(check.mapping(doc["probe"], where="probe settings").keys() == set(SLICES), "the probe needs urtq1 and mxl1 settings")
    for name, v in doc["probe"].items():
        check.exact_mapping(v, keys={"blocks", "batch"} | ({"group"} if name == "mxl1" else set()), where=f"probe {name}")
        for where, n in dict({k: v[k] for k in v if k != "batch"}, **check.mapping(v["batch"], where="probe batch")).items():
            check.integer(n, where=f"probe {name} {where}", minimum=1)
    check_winner_packer(doc["packer"])
    targets = {}
    need(isinstance(doc["targets"], dict) and doc["targets"], "the probe policy has no target")
    for name, target in doc["targets"].items():
        from .pact_campaign_io import campaign_label
        from .pqx_schedule import PQX_RUNTIME

        check.exact_mapping(target, keys={"cap_bytes", "plan_inputs", "topology", "solve"}, where=f"target {name}")
        solve = check.mapping(target["solve"], where=f"{name} solve")
        need(solve.get("runtime") == PQX_RUNTIME, f"target {name}: the solve needs runtime {PQX_RUNTIME!r}, because an estimate never exports")
        need("flip_mu" not in solve, f"target {name}: set flip_mu in policy price, not target solve")
        check.integer(target["cap_bytes"], where=f"{name} cap_bytes", minimum=1)
        targets[campaign_label(name)] = dict(target, **{k: file_pin(target[k], f"{name} {k}", base) for k in ("plan_inputs", "topology")})
    return dict(doc, price=price, targets=targets, **{k: file_pin(doc[k], k, base) for k in ("wave1_b2", "prior_seed", "source_sha256", "prior_probes") if k in doc})


def file_pins(value):
    """Each file pin of a request."""
    if isinstance(value, dict) and value.keys() == {"path", "sha256"}:
        yield value
    elif isinstance(value, (dict, list)):
        for v in value.values() if isinstance(value, dict) else value:
            yield from file_pins(v)


def _solve_request(target, plan, policy):
    """The release solve of one target, without its pool."""
    return dict(target["solve"], lane="pqx", plan_inputs=target["plan_inputs"], topology=target["topology"], tier_rungs=menu_rungs(plan), min_rung_q256=menu_rungs(plan)[0],
                target_resident_bytes=[target["cap_bytes"]], routing_prior_beta=policy["price"]["routing_prior_beta"])


def _cli(run_stage, stage, raw, output):
    """Run one stage of the campaign CLI in this process on the request ``raw``. The CLI ends with an exit code, and its caller needs the error."""
    request = output.with_name(f"{output.name}-request.json")
    request.write_bytes(raw)
    try:
        run_stage([stage, str(request), str(output)])
    except SystemExit as exc:
        raise exc.__context__ or ValueError(f"{stage} ended with {exc.code}") from None


def use_reader(policy):
    """Make the pinned reader importable. Its contract checks the digest of its source."""
    if "vllm_pqx_src" in policy and policy["vllm_pqx_src"] not in sys.path:
        sys.path.insert(0, policy["vllm_pqx_src"])


def check_targets(policy, plan, run_stage):
    """Refuse a target whose plan, memory, cap or reader the release solve would refuse. This is before the first probe."""
    need(callable(run_stage), "a probe campaign needs the campaign CLI (run_stage) for its release solves")
    use_reader(policy)
    with TemporaryDirectory() as tmp:
        for name, target in policy["targets"].items():
            check_target(target, plan)
            _cli(run_stage, "check-solve", codec.encoded(_solve_request(target, plan, policy)), Path(tmp) / name)


def check_target(target, plan):
    """The Stage 0 plan of a target, if it has the checkpoint, the roster and the menu of ``plan``."""
    release, _ = load_dsv41_json(**target["plan_inputs"])
    need(release["release_topology"] in ("tp1", "tp2") and release.get("codec_family") == plan["codec_family"], "a probe target needs TP1 or TP2 and the menu of the plan")
    need(layout.release_roster(release, plan) == release["roster_sha256"], "the release plan has another checkpoint, roster or menu")
    return release


# ---- inputs --------------------------------------------------------------------------------------------------------------


def check_prior_probes(ref, capture_sha256, refs, code_sha256):
    """With a ``prior_probes`` pin, allow only its documents and its probe code identity. Each call reads the pinned file again."""
    if ref is not None:
        prior, _ = read_prior_probes(ref, capture_sha256)
        need(refs == prior["probes"] and code_sha256 == prior["probe_code_sha256"], "the probes are not those of the pinned prior_probes")


def read_probes(refs, plan, settings, capture_sha256, code_sha256, prior_probes=None):
    """``(samples [L, E], codec loss [L, 3, E, R], MXL1 planes {(layer, expert): [3]}, shapes)`` of the complete probe."""
    L, E, menu = plan["layers"], plan["experts"], plan["menus"]["routed"]
    need(refs.keys() == {f"L{l:02d}-{s}" for l in range(L) for s in SLICES}, "the selection needs each layer and codec of the probe")
    check_prior_probes(prior_probes, capture_sha256, refs, code_sha256)
    samples, loss, planes, x2, shapes = np.full((L, E), -1), np.full((L, 3, E, len(menu)), np.nan), {}, {}, None
    for name, ref in sorted(refs.items()):
        layer, part = int(name[1:3]), name[4:]
        doc, rates = load_dsv41_json(**ref)[0], codec_rates(plan, part)
        validate_probe_doc(doc, layer=layer, codec=part, rates=rates, blocks=settings[part]["blocks"], experts=E,
                           capture_manifest_sha256=capture_sha256, code_sha256=code_sha256, shapes=shapes)
        held, job = doc.get("capture"), doc.get("job")
        need(isinstance(held, dict) and held.get("sha256") == capture_sha256, f"{name}: the probe record has another capture")
        need(isinstance(job, dict) and type(job.get("exit")) is int and job["exit"] == 0, f"{name}: the probe job has no exit status 0")
        shapes, rows = doc["shapes"], [doc["experts"][str(e)] for e in range(E)]
        n = np.array([r["samples"] for r in rows])
        need((samples[layer] < 0).all() or (samples[layer] == n).all() and math.isclose(x2[layer], doc["x2"], rel_tol=1e-9), f"{name}: the codecs saw other inputs")
        samples[layer], x2[layer] = n, doc["x2"]
        loss[layer][:, :, [menu.index(r) for r in rates]] = np.array([r["losses"] for r in rows]).transpose(1, 0, 2)
        planes |= {(layer, e): [{k: v for k, v in p.items() if k != "plane_bytes"} for p in r["mxl1_planes"]] for e, r in enumerate(rows) if "mxl1_planes" in r}
    need(np.isfinite(loss).all() and (samples >= 0).all(), "the probe does not cover each expert and rate")
    return samples, loss, planes, shapes


def _vector_sums(path, want):
    """``{name: FP64 sum}`` of a file of FP32 vectors, from one read of bytes that have the tensor digest ``want``."""
    raw, h, out = Path(path).read_bytes(), IncrementalSha256(), {}
    start = 8 + int.from_bytes(raw[:8], "little")
    head = parse_dsv41_json(raw[8:start], str(path))
    head.pop("__metadata__", None)
    for name, row in sorted(head.items()):
        a, b = row["data_offsets"]
        need(row["dtype"] == "F32" and len(row["shape"]) == 1 and b - a == 4 * row["shape"][0], f"{path}: {name} is not an FP32 vector")
        h.update(f"{name}|torch.float32|{tuple(row['shape'])}|".encode())
        h.update(memoryview(raw)[start + a:start + b])
        out[name] = float(np.frombuffer(raw, "<f4", row["shape"][0], start + a).sum(dtype=np.float64))
    need(h.hexdigest() == want, f"{path}: the bytes differ from their recorded digest")
    return out


def _read_fisher_with_active(capture, plan):
    """``(sum over the outputs, visits, active_experts_per_token)`` of the capture Fisher.

    ``active_experts_per_token`` is the exact mean routed-to-dense visit ratio across layers when dense leaves are recorded in the Fisher files, or ``None``
    when the capture Fisher records routed leaves only."""
    root, populations, seen = Path(capture["root"]), set(), []
    manifest, _ = load_dsv41_json(root / "CAPTURE_MANIFEST.json", capture["sha256"])
    total, visits = np.zeros((2, plan["layers"], 3, plan["experts"]))
    dense_by_layer = {}
    routed_sums_by_layer = {}
    for part, pin in sorted(manifest["parts"].items()):
        doc, _ = load_dsv41_json(root / part / "COMPLETE.json", pin)
        if doc["kind"] != "fisher":
            continue
        populations.add(tuple(doc["rows"]))
        for l in range(*doc["layers"]):
            here, name = root / part, f"fisher_{l:02d}"
            facts = load_dsv41_json(here / f"{name}.json", doc["markers"][f"{name}.json"])[0]["leaves"]
            sums = _vector_sums(here / f"{name}.safetensors", doc["files"][f"{name}.safetensors"]["tensors_sha256"])
            seen.append(l)
            prefix = f"{STACK(l)}."
            dense_visits_set = set()
            for k, v in facts.items():
                if not k.startswith(prefix):
                    dv = v.get("visits") if isinstance(v, dict) else None
                    need(type(dv) is int and dv > 0, f"layer {l}: Fisher dense leaf {k} visits must be a positive integer")
                    dense_visits_set.add(dv)
            dense_by_layer[l] = dense_visits_set
            role_sums = []
            for p, role in enumerate(ROLES):
                role_total = 0
                for e in range(plan["experts"]):
                    leaf = f"{STACK(l)}.{e}.{role}"
                    entry = facts.get(leaf)
                    rv = entry.get("visits") if isinstance(entry, dict) else None
                    need(type(rv) is int and rv >= 0, f"layer {l}: Fisher routed leaf {leaf} visits must be a non-negative integer")
                    visits[l, p, e], total[l, p, e] = rv, sums.get(f"{leaf}.p_out", 0.0)
                    role_total += rv
                role_sums.append(role_total)
            routed_sums_by_layer[l] = role_sums
    need(len(populations) == 1 and sorted(seen) == list(range(plan["layers"])), "the price needs one Fisher population that has each layer once")
    need((visits.sum(2) > 0).all() and (total.sum(2) > 0).all(), "a routed layer without a Fisher")
    active = None
    if any(dense_by_layer.values()):
        ratios = []
        for l in range(plan["layers"]):
            dv = dense_by_layer[l]
            need(len(dv) == 1, f"layer {l}: Fisher dense leaves must share one visit count")
            dense_visits = next(iter(dv))
            role_sums = set(routed_sums_by_layer[l])
            need(len(role_sums) == 1, f"layer {l}: routed Fisher roles disagree on total visits")
            ratios.append(Fraction(next(iter(role_sums)), dense_visits))
        active = sum(ratios, Fraction(0)) / plan["layers"]
        need(active > 0, "active experts per token must be positive")
    return total, visits, active


def read_fisher(capture, plan):
    """``(sum over the outputs, visits) [L, 3, E]`` of the routed output Fisher of the capture. Its manifest pins each part, and the part pins each file."""
    return _read_fisher_with_active(capture, plan)[:2]


@dataclass(frozen=True)
class Wave1:
    """The B2 of the prior pool: the exact price of each dense cell, and the joint B2 of each expert at the shared URTQ1 rungs."""
    dense: dict
    joint: np.ndarray  # [L, E, shared rungs], NaN where the guard of Wave 1 refused a projection.
    columns: list  # The index in the routed menu of each shared rung.
    visits: np.ndarray  # [L, E]: contributing rows of the three projections.
    counts: dict  # {leaf: contributing rows}
    evidence: dict
    targets: int
    shards: int
    spans: np.ndarray  # [L, E]: the shards that reached the expert.


def read_receipts(ref):
    """``(name, receipt)`` of each receipt beside a pinned B2 manifest. The manifest has its digest."""
    manifest, _ = load_dsv41_json(**ref)
    need(manifest.get("schema") == "dsv41.b2_manifest.v2" and manifest["receipts"], "not a B2 manifest")
    for name, sha in sorted(manifest["receipts"].items()):
        doc, _ = load_dsv41_json(Path(ref["path"]).parent / "receipts" / f"{name}.json", sha)
        need(doc["schema"] == "prismaquant.pqx_b2_pool.v2", f"{name}: not a B2 receipt")
        yield name, doc


def read_scored_pool(ref):
    """``({admitted file: tensor digest}, {leaf: {format: the guard admitted it}}, binding)`` of a pinned pool, from its unit records."""
    from .io_engine import ordered_thread_map

    (pool, _), root, files, cells = load_dsv41_json(**ref), Path(ref["path"]).parent, {}, defaultdict(dict)

    def read(item):
        name, sha = item
        r = load_dsv41_json(root / name / "COMPLETE.json", sha)[0]
        if not r["rejected"]:
            unit_files = {f"{name}/{f}": v["tensors_sha256"] for f, v in r["files"].items()}
        else:
            unit_files = {}
            for m, msha in r["markers"].items():
                f = str(Path(m).with_suffix(".safetensors"))
                need(f in r["files"], f"{name}/{m}: marker has no render file")
                marker = load_dsv41_json(root / name / m, msha)[0]
                if any(row["admitted"] for row in marker["rows"]):
                    unit_files[f"{name}/{f}"] = r["files"][f]["tensors_sha256"]
        return unit_files, r["cells"]

    for unit_files, unit_cells in ordered_thread_map(read, pool["units"].items(), max_workers=8):
        files |= unit_files
        for x, q, ok in unit_cells:
            cells[x][routed_format(pool.get("plan", {}) if ".experts." in x else {}, q, allow_v11=True)] = ok
    return files, cells, pool["bound"]


def read_wave1(ref, plan, pool_ref, draw):
    """The prior B2 at the formats that the plan also has. The receipts must score each admitted cell of the pinned pool on the whole pinned draw."""
    from .pqx_b2_receipts import check_b2_receipt, covers, draw_targets

    L, E, v11 = plan["layers"], plan["experts"], plan_allows_v11(plan)
    menu = [routed_format(plan, r, allow_v11=v11) for r in plan["menus"]["routed"]]
    leaves = [f"{STACK(l)}.{e}.{role}" for l in range(L) for e in range(E) for role in ROLES]
    files, scored, bound = read_scored_pool(pool_ref)
    need(len({frozenset(scored.get(x, ())) for x in leaves}) == 1, "the experts of Wave 1 have different menus")
    # Only the formats of Wave 1 that the menu also has. A name holds the codec, so 2.5 bpw URTQ1 is not 2.5 bpw MXL1.
    columns = [i for i, f in enumerate(menu) if f in scored.get(leaves[0], ())]
    need(columns, "Wave 1 and the probe share no routed format")
    admitted = {x: {f for f, ok in formats.items() if ok} for x, formats in scored.items()}
    evidence, routed, dense, weights, rows, counts = None, [], defaultdict(dict), [], [], Counter()
    reached = np.zeros(L * E, dtype=int)
    for name, doc in read_receipts(ref):
        if evidence is None:
            evidence = doc["evidence"]
            need(evidence["pool_manifest_sha256"] == pool_ref["sha256"] and evidence["bound"] == bound, "the Wave 1 B2 did not score the pool of the prior seed")
            targets = draw_targets(Path(), draw, evidence)
        span, active = check_b2_receipt(doc, evidence, targets, scored.keys())
        b2, count, renders = doc["b2"], doc["contributing"], doc["renders"]
        lost = sorted(x for x, formats in admitted.items() if x not in b2 or b2[x].keys() != formats)
        need(not lost, f"{name}: the receipt does not score each admitted cell of {lost[:4]}, or it scores another one")
        need(renders == files, f"{name}: scored other bytes than those of the pool")
        routed.append([[b2[leaf].get(menu[i], math.nan) for i in columns] for leaf in leaves])
        for leaf in b2.keys() - set(leaves):
            for fmt, value in b2[leaf].items():
                dense[leaf].setdefault(fmt, []).append(value)
        weights.append(active), rows.append(span), counts.update(count)
        reached += np.array([count[x] for x in leaves]).reshape(-1, 3).sum(1) > 0
    total = sum(weights)
    need(covers(rows, targets), "the receipts do not cover each row of the draw once")
    need(all(counts[x] > 0 for x in scored.keys() - set(leaves)), "a dense unit without a contribution")
    exact = {leaf: {f: float(sum(Fraction(x) * w for x, w in zip(v, weights)) / total) for f, v in menus.items()} for leaf, menus in dense.items()}
    mean = np.average(np.array(routed), axis=0, weights=weights).reshape(L, E, 3, -1)
    visits = np.array([counts[x] for x in leaves], dtype=float).reshape(L, E, 3).sum(2)
    return Wave1(exact, mean.sum(2), columns, visits, dict(counts), evidence, total, len(weights), reached.reshape(L, E))


# ---- prices --------------------------------------------------------------------------------------------------------------


FACTOR_PRIOR_VISITS = 300.0


def expert_factor(ratio, n, *, max_prior_visits=FACTOR_PRIOR_VISITS):
    """Shrink the geometric mean of measured over predicted B2 of an expert to 1 in log space, weighted by its visits.

    The prior is at most ``max_prior_visits``, capped at ``median(n)`` so small or zero-median draws keep proportional weight.
    Without a positive finite ratio, or with zero visits, the factor is 1.

    The routed prices have a digest, and the last bit of the NumPy ``log`` and ``exp`` depends on the CPU. Thus this uses ``decimal``.
    The weight is in [0, 1], so each factor is between ``min(1, ratios)`` and ``max(1, ratios)``: it is finite and positive."""
    r_arr, n_arr = np.asarray(ratio, dtype=np.float64), np.asarray(n, dtype=np.float64)
    need(np.isfinite(n_arr).all() and (n_arr >= 0).all(), "visit counts must be finite and nonnegative")
    need(math.isfinite(max_prior_visits) and max_prior_visits >= 0, "max_prior_visits must be finite and nonnegative")
    k = min(float(np.median(n_arr)), float(max_prior_visits)) if n_arr.size else 0.0
    out = np.ones(n_arr.shape, dtype=np.float64)
    with localcontext(Context(prec=28, rounding=ROUND_HALF_EVEN)):
        dk = Decimal.from_float(k)
        for idx in np.ndindex(n_arr.shape):
            ni = float(n_arr[idx])
            vals = [float(x) for x in r_arr[idx] if math.isfinite(x) and x > 0.0]
            if not (ni > 0.0 and vals):
                continue
            log_mean = sum((Decimal.from_float(v).ln() for v in vals), Decimal(0)) / len(vals)
            dn = Decimal.from_float(ni)
            out[idx] = float((dn / (dn + dk) * log_mean).exp())
    return out


def _exact_rate_distortion(rate_value):
    """Cross-CPU bit-exact relative squared error ``(1.145 if R <= 1 else 1.17) * 4^-R``."""
    need(type(rate_value) in (int, float) and math.isfinite(rate_value) and rate_value > 0,
         f"invalid rate for rate-distortion: {rate_value!r}")
    with localcontext(Context(prec=28, rounding=ROUND_HALF_EVEN)):
        dr = Decimal.from_float(float(rate_value))
        coeff = Decimal("1.145") if dr <= 1 else Decimal("1.17")
        return float(coeff * (Decimal(4) ** (-dr)))


def _routed_rate_distortion(menu, lattice, loss, samples):
    """Per-rung relative squared error ``[R]`` for routed flip regularization.

    URTQ1 rungs use ``_exact_rate_distortion``. MXL1 rungs scale the highest URTQ1 rung's
    distortion by the empirical median probe loss ratio across seen experts and projections,
    falling back to ``_exact_rate_distortion`` when no positive URTQ1 anchor loss exists."""
    rd = np.array([_exact_rate_distortion(r) for r in menu], dtype=np.float64)
    urtq_cols = [i for i, is_mxl in enumerate(lattice) if not is_mxl]
    mxl_cols = [i for i, is_mxl in enumerate(lattice) if is_mxl]
    if not (urtq_cols and mxl_cols):
        return rd
    anchor = max(urtq_cols, key=lambda i: menu[i])
    base = loss[:, :, :, anchor]
    seen = (samples > 0)[:, None, :]
    for c in mxl_cols:
        col = loss[:, :, :, c]
        valid = seen & np.isfinite(base) & (base > 0.0) & np.isfinite(col) & (col >= 0.0)
        if valid.any():
            rd[c] = float(np.median(col[valid] / base[valid])) * rd[anchor]
    return rd


def _format_rate_distortion(fmt):
    """Cross-CPU bit-exact rate-distortion for a dense format name."""
    from .urtq_names import is_mxl1_format_name, is_urtq_format_name, parse_mxl1_format_name, parse_urtq_format_name

    if fmt in ("BF16", "PASSTHROUGH"):
        return 0.0
    if is_urtq_format_name(fmt):
        return _exact_rate_distortion(parse_urtq_format_name(fmt, allow_v11=True))
    if is_mxl1_format_name(fmt):
        return _exact_rate_distortion(parse_mxl1_format_name(fmt))
    raise ValueError(f"unsupported dense format for flip_mu rate-distortion: {fmt!r}")


def _dense_flip_penalty(unit, fmt, *, flip_mu, routed_active_params):
    """Symmetric active-parameter rate-distortion penalty for one dense leaf format."""
    if flip_mu == 0.0:
        return 0.0
    need(routed_active_params is not None and routed_active_params > 0,
         "flip_mu > 0 requires positive routed active parameters from capture Fisher")
    params = int(unit["out_features"]) * int(unit["in_features"])
    return flip_mu * (params / routed_active_params) * _format_rate_distortion(fmt)


def _planned_samples(samples, routing_prior_beta):
    """Blend raw capture visits with uniform layer exposure."""
    return (1.0 - routing_prior_beta) * samples + routing_prior_beta * samples.mean(1, keepdims=True)


def _routed_per_sample(samples, loss, fisher, visits, outputs, *, lattice, fisher_prior_visits, alpha_mxl1):
    """Expected KL price ``[L, E, R]`` per routed token before exposure weighting and Wave 1 calibration."""
    energy = (fisher + fisher_prior_visits * fisher.sum(2, keepdims=True) / visits.sum(2, keepdims=True)) / (visits + fisher_prior_visits)
    error = (energy / np.asarray(outputs, dtype=float)[:, None])[..., None] * loss
    seen = (samples > 0)[:, None, :, None]
    need(seen.any(2).all(), "a layer without a routed token")
    error = np.where(seen, error, np.nanmedian(np.where(seen, error, np.nan), axis=2, keepdims=True))  # No token: the median expert of the layer.
    scale = visits.sum(2) / samples.sum(1)[:, None]  # The Fisher counts only its own rows.
    return (0.5 * scale[:, :, None, None] * error).sum(1) * np.where(lattice, alpha_mxl1, 1.0)


def price_routed(samples, loss, fisher, visits, outputs, *, lattice, routing_prior_beta, fisher_prior_visits, alpha_mxl1, flip_mu=0.0):
    """The joint price ``[L, E, R]`` of each expert before its Wave 1 factor. ``outputs`` is the output width of w1, w3 and w2."""
    del flip_mu  # Added post-calibration in price_from_probes.
    planned = _planned_samples(samples, routing_prior_beta)
    return planned[..., None] * _routed_per_sample(
        samples, loss, fisher, visits, outputs, lattice=lattice, fisher_prior_visits=fisher_prior_visits, alpha_mxl1=alpha_mxl1)


@dataclass(frozen=True)
class Prices:
    routed: np.ndarray  # [L, E, R], infinite where the guard of Wave 1 or of the prior seed refused the format.
    factor: np.ndarray  # [L, E]
    planes: dict
    shapes: dict
    wave1: Wave1
    flip_mu: float = 0.0
    routed_active_params: float | None = None
    routed_b2: np.ndarray | None = None
    routed_penalty: np.ndarray | None = None


def price_from_probes(spec, plan):
    """Every price of the campaign, from the pinned files that ``spec`` names."""
    policy, families = spec["policy"], plan["codec_family"]
    price_cfg = PRICE | policy["price"]
    flip_mu_raw = price_cfg["flip_mu"]
    need(type(flip_mu_raw) in (int, float) and math.isfinite(flip_mu_raw) and flip_mu_raw >= 0, "invalid probe price")
    flip_mu = float(flip_mu_raw)
    samples, loss, planes, shapes = read_probes(spec["probes"], plan, policy["probe"], spec["capture"]["sha256"], spec["probe_code_sha256"], policy.get("prior_probes"))
    fisher, visits, active_experts = _read_fisher_with_active(spec["capture"], plan)
    seed, _ = read_prior_seed(policy["prior_seed"], spec["capture"]["sha256"])
    wave1 = read_wave1(policy["wave1_b2"], plan, seed["dense_head_pool"], spec["draw"])
    need(wave1.evidence["bound"]["capture_manifest_sha256"] == spec["capture"]["sha256"]
         and wave1.evidence["source_tensors_sha256"] == plan["source_tensors_sha256"], "the Wave 1 B2 is of another capture or checkpoint")
    lattice = np.array([families[str(int(256 * r))] == "MXL1" for r in plan["menus"]["routed"]])
    need(not lattice[wave1.columns].any(), "the Wave 1 factor takes URTQ1 rungs only")
    per_sample = _routed_per_sample(
        samples, loss, fisher, visits, [shapes[r][0] for r in ROLES], lattice=lattice,
        fisher_prior_visits=price_cfg["fisher_prior_visits"], alpha_mxl1=price_cfg["alpha_mxl1"])
    # Calibrate Wave 1 against raw capture visits (beta=0) so expert_factor does not cancel the production exposure prior.
    raw_shared = samples[..., None] * per_sample[:, :, wave1.columns]
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(np.isfinite(wave1.joint) & (raw_shared > 0), wave1.joint / raw_shared, np.nan)
    factor = expert_factor(ratio, wave1.visits)
    planned = _planned_samples(samples, price_cfg["routing_prior_beta"])
    routed_b2 = planned[..., None] * per_sample * factor[..., None]
    routed_active_params = None
    if active_experts is not None:
        expert_params = sum(int(shapes[r][0]) * int(shapes[r][1]) for r in ROLES)
        routed_active_params = float(Fraction(plan["layers"] * expert_params) * active_experts)
    routed_penalty = None
    if flip_mu > 0.0:
        need(routed_active_params is not None and routed_active_params > 0,
             "flip_mu > 0 requires dense leaf visits in capture Fisher to derive active experts per token")
        rd = _routed_rate_distortion(plan["menus"]["routed"], lattice, loss, samples)
        # sum_e planned_e == sum_e samples_e identically; use exact integer samples sum for cross-CPU bit determinism.
        exposure = planned / samples.sum(1, keepdims=True) / plan["layers"]
        routed_penalty = (flip_mu * exposure)[..., None] * rd[None, None, :]
        routed = routed_b2 + routed_penalty
    else:
        routed = routed_b2.copy()
    routed_b2[:, :, wave1.columns] = np.where(np.isfinite(wave1.joint), routed_b2[:, :, wave1.columns], np.inf)
    routed[:, :, wave1.columns] = np.where(np.isfinite(wave1.joint), routed[:, :, wave1.columns], np.inf)
    if routed_penalty is not None:
        routed_penalty[:, :, wave1.columns] = np.where(np.isfinite(wave1.joint), routed_penalty[:, :, wave1.columns], np.inf)
    for cell in _prior_seed_refused(seed, spec["capture"]["sha256"], plan, wave1.evidence["guard"]):
        routed_b2[cell] = np.inf
        routed[cell] = np.inf
        if routed_penalty is not None:
            routed_penalty[cell] = np.inf
    need(np.isfinite(routed).any(2).all() and not np.isnan(routed).any() and (factor > 0).all(), "an expert without a price")
    return Prices(
        routed, factor, planes, shapes, wave1, flip_mu=flip_mu, routed_active_params=routed_active_params,
        routed_b2=routed_b2, routed_penalty=routed_penalty)


def _formats_of_rate(q):
    """The routed format of each codec that has the rate ``q``."""
    for family in ("URTQ1", "MXL1"):
        try:
            yield routed_format(dict(codec_family={str(int(256 * q)): family}), q, allow_v11=True)
        except ValueError:  # This codec does not have the rate.
            pass


def _marker_of(layer, expert, q):
    return layout.expert_file(f"{STACK(layer)}.{expert}.w1", q).removesuffix(".safetensors") + ".json"


def _seed_cells(pin, r, experts=None):
    """``({(leaf, q): admitted}, {marker: (expert, q)})`` of a routed unit record. Each expert and rate has its three projections, and the markers of the
    record are those of its cells. So a lost marker cannot change which unit supplies a cell."""
    unit, cells, held, markers = r["unit"], r["cells"], {}, {}
    need(unit.get("kind") == "experts" and "expert_ids" in unit and type(unit.get("layer")) is int and unit["layer"] >= 0,
         f"{pin['path']}: not a routed unit with one file for each expert and rate")
    need(isinstance(cells, list) and cells and all(isinstance(c, (list, tuple)) and len(c) == 3 and isinstance(c[0], str) and type(c[1]) in (int, float)
                                                   and math.isfinite(c[1]) and type(c[2]) is bool for c in cells), f"{pin['path']}: a cell without a guard verdict")
    for leaf, q, ok in cells:
        stem, _, role = leaf.rpartition(".")
        stack, _, expert = stem.rpartition(".")
        need(stack == STACK(unit["layer"]) and role in ROLES and expert.isdecimal() and str(int(expert)) == expert and (experts is None or int(expert) < experts),
             f"{pin['path']}: {leaf} is not a routed leaf of the unit")
        need(int(expert) in unit["expert_ids"], f"{pin['path']}: the unit does not have the expert of {leaf}")
        name, cell = _marker_of(unit["layer"], int(expert), q), (int(expert), q)
        need(markers.setdefault(name, cell) == cell, f"{pin['path']}: two rates have the marker {name}")
        held[leaf, q] = ok
    need(len(held) == len(cells), f"{pin['path']}: a cell that occurs twice")
    need(all((f"{STACK(unit['layer'])}.{expert}.{role}", q) in held for expert, q in markers.values() for role in ROLES), f"{pin['path']}: a cell without its three projections")
    need(isinstance(r["markers"], dict) and r["markers"].keys() == markers.keys(), f"{pin['path']}: the markers differ from the cells of the unit")
    return held, markers


def _seed_marker(pin, r, held, cell, name, guard=None):
    """``(marker, file)`` of the marker ``name`` of the expert and rate ``cell``. The record pins the marker and its render file by digest, and the rows
    of the marker are the cells of the record."""
    (expert, q), file, files = cell, name.removesuffix(".json") + ".safetensors", r["files"]
    need(is_digest(r["markers"][name]) and isinstance(files, dict) and file in files and isinstance(files[file], dict) and is_digest(files[file].get("tensors_sha256")),
         f"{pin['path']}: no digest of {name} or of its file")
    m = load_dsv41_json(Path(pin["path"]).parent / name, r["markers"][name])[0]
    need(m["bind"] == r["bind"] and m["files"] == {file: files[file]} and (guard is None or m["guard"] == guard), f"{pin['path']}: {name} is of another unit or guard")
    rows = m["rows"]
    need(len(rows) == 3 and {row["leaf"] for row in rows} == {f"{STACK(r['unit']['layer'])}.{expert}.{role}" for role in ROLES}
         and all(row["rate"] == q and row["format"] == rows[0]["format"] and type(row["admitted"]) is bool and row["admitted"] == held[row["leaf"], q] for row in rows),
         f"{pin['path']}: the rows of {name} differ from the cells of the unit")
    need(rows[0]["format"] in _formats_of_rate(q), f"{pin['path']}: {name} has no format of the rate {q}")
    return m, file


def _prior_seed_refused(seed, capture_sha256, plan, guard):
    """``{(layer, expert, column)}`` of the routed cells that the guard refused in the prior seed and that ``_seeded`` cannot take from another unit.

    Without a refused cell, this reads no marker. A format names its codec, so a refused 2.5 bpw URTQ1 render says nothing about 2.5 bpw MXL1."""
    from .io_engine import ordered_thread_map
    from .pqx_b2_receipts import check_verdict

    columns = {routed_format(plan, r, allow_v11=plan_allows_v11(plan)): i for i, r in enumerate(plan["menus"]["routed"])}

    def load(pin):
        r = layout.seed_record(dict(seed=pin, source_tensors_sha256=plan["source_tensors_sha256"]), seed["code_sha256"], capture_sha256)
        held, markers = _seed_cells(pin, r, plan["experts"])
        need(r["unit"]["layer"] < plan["layers"], f"{pin['path']}: not a routed unit of this plan")
        return pin, r, held, markers

    records, refused = list(ordered_thread_map(load, seed["routed_units"], max_workers=16)), defaultdict(set)
    for _, r, held, markers in records:
        layer = r["unit"]["layer"]
        refused[layer] |= {name for name, (expert, q) in markers.items() if not all(held[f"{STACK(layer)}.{expert}.{role}", q] for role in ROLES)}

    def read(item):
        (pin, r, held, markers), name = item
        m, _ = _seed_marker(pin, r, held, markers[name], name, guard)
        for row in m["rows"]:
            check_verdict(row, guard, f"{pin['path']}: {name}")
        return pin["sha256"], r["unit"]["layer"], markers[name][0], m["rows"]

    # Each unit that has the marker of a refused cell, in list order: as in ``index_prior_seed``, the first admitted row wins.
    holders = [(record, name) for record in records for name in sorted(record[3].keys() & refused[record[1]["unit"]["layer"]])]
    first, lost = {}, set()
    for sha, layer, expert, rows in ordered_thread_map(read, holders, max_workers=16):
        for row in rows:
            if row["admitted"]:
                first.setdefault((row["leaf"], row["format"]), sha)
            elif row["format"] in columns:
                lost.add((layer, expert, row["format"]))
    owners = lambda layer, expert, fmt: {first.get((f"{STACK(layer)}.{expert}.{role}", fmt)) for role in ROLES}
    return {(layer, expert, columns[fmt]) for layer, expert, fmt in lost if len(owners(layer, expert, fmt)) != 1 or None in owners(layer, expert, fmt)}


# ---- bytes ---------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Problem:
    """One choice for each expert and each dense block. A layer also holds one map for each codec that it uses, of ``fee`` bytes on each rank."""
    loss: np.ndarray  # [L, E, R]
    size: np.ndarray  # [L, E, R, ranks] int64, with the table entry of the expert.
    lattice: np.ndarray  # [R]
    dense_loss: np.ndarray  # [D, J], infinite after the last option of a block.
    dense_size: np.ndarray  # [D, J, ranks] int64
    fee: int
    room: np.ndarray  # [ranks]: the cap less the fixed tensors.

    def used(self, routed, dense):
        size = np.take_along_axis(self.size, routed[..., None, None], 2).sum((0, 1, 2)) + self.dense_size[np.arange(len(dense)), dense].sum(0)
        mine = self.lattice[routed]
        return size + self.fee * int(mine.any(1).sum() + (~mine).any(1).sum())

    def total(self, routed, dense):
        return math.fsum([*np.take_along_axis(self.loss, routed[..., None], 2).ravel().tolist(), *self.dense_loss[np.arange(len(dense)), dense].tolist()])


def routed_bytes(release, plan, planes):
    """``[L, E, R, ranks]``: the resident bytes of each expert on each rank, with its entry in the table of its plan (148 B URTQ1, 192 B MXL1). The price of a
    URTQ1 expert is that of the release schedule, so each plane has its slot in the slab of the pinned runtime."""
    from .pqx_schedule import PQX_RUNTIME, pqx_cohorts, validate_pqx_assignment
    from .pqx_topology import TOPOLOGIES, mxl1_rank_bytes

    topology, units = release["release_topology"], release["units"]
    ranks, menu = TOPOLOGIES[topology][0], plan["menus"]["routed"]
    out = np.zeros((plan["layers"], plan["experts"], len(menu), ranks), dtype=np.int64)
    own, tokens = lambda l, e: [units[f"{STACK(l)}.{e}.{role}"] for role in ROLES], dict(compat_profile=release["compat_profile"], must_understand=release["must_understand"])
    first = {f"{STACK(0)}.0.{role}": u for role, u in zip(ROLES, own(0, 0))}
    _, roles = pqx_cohorts(first, True, **tokens)
    for i, r in enumerate(menu):
        if plan["codec_family"][str(int(256 * r))] == "URTQ1":  # Each expert has the same shapes, and the wire has no content-dependent part.
            fmt = routed_format(plan, r, allow_v11=True)
            out[:, :, i] = validate_pqx_assignment(dict.fromkeys(first, fmt), first, roles, True, ranks, runtime=PQX_RUNTIME, **tokens)[1]
            continue
        for (l, e), info in planes.items():
            held = [mxl1_rank_bytes(u | dict(mxl1=p), r, range(ranks))[1] for u, p in zip(own(l, e), info, strict=True)]
            out[l, e, i] = np.sum(held, axis=0) + 192  # Three 64-byte entries of Mxfp4MoePlan (vllm-pqx#36).
    return out


def make_problem(prices, plan, release, cap):
    """``(problem, [[assignment of each option] of each dense block])`` of one target. ``release`` is its Stage 0 plan."""
    from .pact_campaign_mixed import pqx_block_options
    from .pqx_runtime import pricing_scope
    from .pqx_schedule import PQX_RUNTIME
    from .pqx_topology import TOPOLOGIES

    ranks, units = TOPOLOGIES[release["release_topology"]][0], release["units"]
    need(all([units[f"{STACK(l)}.{e}.{r}"][k] for k in ("out_features", "in_features")] == prices.shapes[r]
             for l in range(plan["layers"]) for e in range(plan["experts"]) for r in ROLES), "the release plan has another routed shape")
    dense = {n: u for n, u in units.items() if u["structure"] != "routed_moe"}
    costs = {
        n: {
            f: dict(b2=v + _dense_flip_penalty(dense[n], f, flip_mu=prices.flip_mu, routed_active_params=prices.routed_active_params))
            for f, v in prices.wave1.dense["head" if n == "lm_head" else n].items()
        }
        for n in dense
    }
    need(all(costs.values()), "a dense leaf without a price")
    with pricing_scope():
        size = routed_bytes(release, plan, prices.planes)
        blocks = list(pqx_block_options(dense, costs, gated=release.get("gated", True), degree=ranks, phase_ms={"capacity": 0}, compat_profile=release["compat_profile"], runtime=PQX_RUNTIME,
                                        must_understand=release["must_understand"], fused_groups=release.get("fused_groups", []), unified_memory=release.get("unified_memory")))
    width = max(map(len, blocks))
    loss, held = np.full((len(blocks), width), np.inf), np.zeros((len(blocks), width, ranks), dtype=np.int64)
    for i, menu in enumerate(blocks):
        loss[i, :len(menu)], held[i, :len(menu)] = [float(Fraction(o["loss"])) for o in menu], [o["resident_bytes"] for o in menu]
    lattice = np.array([plan["codec_family"][str(int(256 * r))] == "MXL1" for r in plan["menus"]["routed"]])
    problem = Problem(prices.routed, size, lattice, loss, held, 8 * plan["experts"],
                      np.array([cap - n for n in release["fixed_resident"]], dtype=np.int64))
    return problem, [[o["assignment"] for o in menu] for menu in blocks]


def _dense_menu(name, plan):
    from .pqx_dsv41_pool import menu_of

    return menu_of("head" if name == "lm_head" else name, plan["menus"])


# ---- the allocation ------------------------------------------------------------------------------------------------------


def _weigh(size, lam):
    """``size [..., ranks]`` times ``lam``. A BLAS product can differ in its last bit between two CPUs, and the controller repeats this on its own host."""
    return sum(size[..., r] * float(x) for r, x in enumerate(lam))


def _relax(q, lam, *, reduced=True):
    """``(bound, routed choice, dense choice, reduced costs)`` of the Lagrange relaxation at the multipliers ``lam`` of the ranks.

    A layer takes the best of URTQ1 alone, MXL1 alone and both, because each codec that it uses adds one map. The reduced cost of an option is the
    least increase of the bound when the option is forced. So no solution below ``bound + x`` has an option with a larger reduced cost than ``x``."""
    cost, dense, fee = q.loss + _weigh(q.size, lam), q.dense_loss + _weigh(q.dense_size, lam), q.fee * math.fsum(lam)
    one = [np.where(a, cost, np.inf).min(2) for a in (~q.lattice, q.lattice)]
    best = np.stack([*one, np.minimum(*one)])  # [codecs of the layer, L, E]
    layer = best.sum(2) + fee * np.array([1, 1, 2])[:, None]
    state, least = layer.argmin(0), layer.min(0)
    allowed = np.stack([~q.lattice, q.lattice, np.ones_like(q.lattice)])[state]
    routed, chosen = np.where(allowed[:, None], cost, np.inf).argmin(2), dense.argmin(1)
    if not reduced:
        return routed, chosen
    with np.errstate(invalid="ignore"):
        rest = np.where(np.isfinite(layer)[..., None], layer[..., None] - best, np.inf)  # The layer without this expert.
    through = np.where(q.lattice, np.minimum(rest[1], rest[2])[..., None], np.minimum(rest[0], rest[2])[..., None])
    low = dense.min(1)
    bound = math.fsum([*low.tolist(), *least.tolist(), *(-float(x) * int(n) for x, n in zip(lam, q.room))])
    return bound, routed, chosen, (through + cost - least[:, None, None], dense - low[:, None])


def _multipliers(q):
    """The multipliers of the best bound: a bisection of their sum, inside a bisection of the share of rank 0."""
    def excess(lam):
        return [float(x) for x in q.used(*_relax(q, lam, reduced=False)) - q.room]

    def scale(share, guess, tolerance):
        over = lambda t: math.fsum(a * b for a, b in zip(share, excess([t * x for x in share]))) > 0
        lo, hi = guess / 1.5, guess * 1.5
        while not over(lo) and lo > 1e-40:
            lo, hi = lo / 4, lo
        while over(hi):
            need(hi < 1e40, "the smallest formats exceed the byte cap of the target")
            lo, hi = hi, 4 * hi
        while hi - lo > tolerance * hi:
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if over(mid) else (lo, mid)
        return hi

    ranks = len(q.room)
    if max(excess([0.0] * ranks)) <= 0:
        return [0.0] * ranks
    a, b, size, share = 0.0, 1.0, 1e-12, [1.0]
    if ranks == 2:
        while b - a > 1e-9:
            share = [0.5 * (a + b), 1 - 0.5 * (a + b)]
            size = scale(share, size, 1e-9)
            over = excess([size * x for x in share])
            a, b = (share[0], b) if over[0] > over[1] else (a, share[0])
    size = scale(share, size, 1e-14)
    return [size * x for x in share]


def _core(q, keep, keep_dense, limits):
    """The exact optimum over the options ``keep`` and ``keep_dense``, or ``None`` if they have no solution. An item with one option is fixed."""
    from itertools import product

    from .pact_exact_v2 import solve_additive_blocks

    routed, dense = keep.argmax(2), keep_dense.argmax(1)
    free, free_dense = np.argwhere(keep.sum(2) > 1).tolist(), np.flatnonzero(keep_dense.sum(1) > 1).tolist()
    fixed = keep.sum(2) == 1
    # A codec of a layer with a fixed expert has its map. Without one, each choice of the open maps is its own problem.
    maps = [(l, lattice, bool((fixed[l] & (q.lattice[routed[l]] == lattice)).any()), bool((keep[l] & (q.lattice == lattice)).any())) for l in range(len(keep)) for lattice in (False, True)]
    open_maps = [m[:2] for m in maps if m[3] and not m[2]]
    need(len(open_maps) <= 8, "too many open codec maps for one exact search")
    base = np.take_along_axis(q.size, routed[..., None, None], 2)[:, :, 0][fixed].sum(0) + q.fee * sum(m[2] for m in maps)
    rows = np.flatnonzero(keep_dense.sum(1) == 1)
    base, found = base + q.dense_size[rows, dense[rows]].sum(0), None
    option = lambda key, j, loss, size: (((key, str(j)),), Fraction(float(loss)), tuple(size.tolist()))
    for chosen in product((True, False), repeat=len(open_maps)):
        refused = {m for m, used in zip(open_maps, chosen) if not used}
        blocks = [[option(f"{l}.{e}", j, q.loss[l, e, j], q.size[l, e, j]) for j in np.flatnonzero(keep[l, e]) if (l, bool(q.lattice[j])) not in refused] for l, e in free]
        blocks += [[option(f"d{d}", j, q.dense_loss[d, j], q.dense_size[d, j]) for j in np.flatnonzero(keep_dense[d])] for d in free_dense]
        caps = (q.room - base - q.fee * sum(chosen)).tolist()
        if min(caps) < 0 or not all(blocks):
            continue
        got = solve_additive_blocks(blocks, (0,) * len(caps), tuple(caps), "dsv41_probe_core", limits=limits) if blocks else {}
        if got is not None:
            a, b = routed.copy(), dense.copy()
            for l, e in free:
                a[l, e] = int(got[f"{l}.{e}"])
            for d in free_dense:
                b[d] = int(got[f"d{d}"])
            found = min(filter(None, (found, (a, b))), key=lambda x: q.total(*x))
    return found


def allocate_winners(q):
    """``(routed choice [L, E], dense choice [D], certificate)``: the least loss within the cap of each rank.

    An option with a larger reduced cost than ``loss - bound`` of some solution is in no better one. So the exact PACT engine solves the items that have
    options of low reduced cost, and the limit on that cost grows until it holds this gap. The result is then the optimum of the whole problem. An
    engine search that exceeds its limits ends the proof, and the certificate has the gap to the bound."""
    from .pact_exact_v2 import Limits

    lam = _multipliers(q)
    bound, routed, dense, reduced = _relax(q, lam)
    best = (routed, dense) if (q.used(routed, dense) <= q.room).all() else None
    distance = lambda: math.inf if best is None else q.total(*best) - bound
    costs, chosen = np.sort(np.concatenate([x[np.isfinite(x)] for x in reduced])), routed.size + len(dense)
    margin, items, refusal, more = 1e-13 * abs(bound), 0, None, 100  # The sums of 16,000 terms round, so the proof has a margin.
    optimal = distance() <= 0
    while not optimal and refusal is None:
        gap = distance() * (1 + 1e-9) + margin
        limit = min(costs[min(chosen + more, len(costs)) - 1], gap)
        keep = [x <= limit for x in reduced]
        keep[0][np.arange(len(routed))[:, None], np.arange(routed.shape[1]), routed], keep[1][np.arange(len(dense)), dense] = True, True
        items = int(sum((x.sum(-1) > 1).sum() for x in keep))
        try:
            best = min(filter(None, (best, _core(q, *keep, Limits()))), key=lambda x: q.total(*x), default=None)
            optimal, more = limit in (gap, costs[-1]) or distance() * (1 + 1e-9) + margin <= limit, 2 * more
        except ValueError as exc:
            refusal = str(exc)
    need(best is not None, f"no allocation within the byte cap of each rank: {refusal}")
    used, loss = q.used(*best), q.total(*best)
    need((used <= q.room).all(), "the allocation exceeds the byte cap of a rank")
    return *best, dict(method="lagrange_core_v1", optimal=bool(optimal), multipliers=lam, lagrange_bound=bound, loss=loss, core_items=items,
                       relative_gap=0.0 if optimal else distance() / loss, refusal=refusal)


def menu_rungs(plan):
    return [int(256 * r) for r in plan["menus"]["routed"]]


def solve_probe_targets(prices, plan, policy):
    """``({target: record}, {(layer, expert, rung)})``: the optimum of each target, and the union of their routed winners."""
    targets, winners, rungs = {}, set(), menu_rungs(plan)
    use_reader(policy)
    for name, target in sorted(policy["targets"].items()):
        release = check_target(target, plan)
        q, menus = make_problem(prices, plan, release, target["cap_bytes"])
        routed, dense, certificate = allocate_winners(q)
        need(certificate["relative_gap"] <= 1e-4, f"{name}: the allocation is not within 0.01% of its bound: {certificate}")
        used = q.used(routed, dense)
        dense_chosen = dict(sorted((n, f) for i, menu in zip(dense, menus) for n, f in menu[i].items()))
        if prices.flip_mu > 0.0:
            routed_b2 = prices.routed_b2 if prices.routed_b2 is not None else prices.routed
            predicted_kl = math.fsum([
                *np.take_along_axis(routed_b2, routed[..., None], 2).ravel().tolist(),
                *(prices.wave1.dense["head" if n == "lm_head" else n][f] for n, f in dense_chosen.items()),
            ])
            flip_penalty = math.fsum([
                *(np.take_along_axis(prices.routed_penalty, routed[..., None], 2).ravel().tolist()
                  if prices.routed_penalty is not None else ()),
                *(_dense_flip_penalty(release["units"][n], f, flip_mu=prices.flip_mu,
                                      routed_active_params=prices.routed_active_params)
                  for n, f in dense_chosen.items()),
            ])
            extra_loss = dict(flip_penalty=flip_penalty, objective=certificate["loss"])
        else:
            predicted_kl, extra_loss = certificate["loss"], {}
        targets[name] = dict(
            topology=release["release_topology"], codec_family=plan["codec_family"], cap_bytes=target["cap_bytes"], plan_sha256=target["plan_inputs"]["sha256"], predicted_kl=predicted_kl,
            **extra_loss,
            resident_by_rank=[int(n) + fixed for n, fixed in zip(used, release["fixed_resident"], strict=True)], certificate=certificate,
            routed={str(l): [rungs[i] for i in row] for l, row in enumerate(routed.tolist())},
            dense=dense_chosen,
            experts_by_rung={str(q256): int((routed == i).sum()) for i, q256 in enumerate(rungs)})
        winners |= {(l, e, rungs[i]) for l, row in enumerate(routed.tolist()) for e, i in enumerate(row)}
    return targets, winners


# ---- the prior seed ------------------------------------------------------------------------------------------------------


def read_prior_seed(ref, capture_sha256):
    """``(document, SHA-256)`` of a pinned ``dsv41.prior_seed.v1``: finished units of the same capture, and the encoder identities that may have made them."""
    doc, sha = load_dsv41_json(**ref)
    check.exact_mapping(doc, keys={"schema", "capture_manifest_sha256", "dense_head_pool", "routed_units", "code_sha256"}, where="prior seed")
    codes, pins = doc["code_sha256"], [doc["dense_head_pool"], *check_list(doc["routed_units"])]
    need(doc["schema"] == PRIOR_SEED and doc["capture_manifest_sha256"] == capture_sha256, "the prior seed is of another capture")
    need(isinstance(codes, list) and codes and all(map(is_digest, codes)) and codes == sorted(set(codes)), "the prior seed needs the encoder identities that it allows")
    need(all(isinstance(p, dict) and p.keys() == {"path", "sha256"} and is_digest(p["sha256"]) and str(p["path"]).startswith("/") for p in pins)
         and len({p["sha256"] for p in pins}) == len(pins), "the prior seed needs one absolute path and one SHA-256 for each unit")
    return doc, sha


def check_list(value):
    need(isinstance(value, list), "the routed units of a prior seed are a list")
    return value


def read_prior_probes(ref, capture_sha256):
    """``(document, SHA-256)`` of a pinned ``dsv41.prior_probes.v1``: the probe documents of an earlier campaign on the same capture, and their code identity."""
    doc, sha = load_dsv41_json(**ref)
    check.exact_mapping(doc, keys={"schema", "capture_manifest_sha256", "probe_code_sha256", "probes"}, where="prior probes")
    need(doc["schema"] == PRIOR_PROBES and doc["capture_manifest_sha256"] == capture_sha256, "the prior probes are of another capture")
    need(is_digest(doc["probe_code_sha256"]), "the prior probes need the identity of their probe code")
    need(isinstance(doc["probes"], dict) and doc["probes"] and all(isinstance(p, dict) and p.keys() == {"path", "sha256"} and is_digest(p["sha256"]) and str(p["path"]).startswith("/")
         for p in doc["probes"].values()), "the prior probes need one absolute path and one SHA-256 for each document")
    return doc, sha


def dense_seeds(doc):
    """``{unit: pin of its record}`` of the head and each dense unit in the pool that the prior seed names."""
    ref = doc["dense_head_pool"]
    pool, _ = load_dsv41_json(**ref)
    need(pool.get("schema") in ("dsv41.pool_manifest.v1", layout.MANIFEST) and pool["bound"]["capture_manifest_sha256"] == doc["capture_manifest_sha256"]
         and not pool.get("federated_candidate"), "the dense pool of the prior seed is of another capture")
    return {n: dict(path=str(Path(ref["path"]).parent / n / "COMPLETE.json"), sha256=sha) for n, sha in pool["units"].items() if n == "head" or n.endswith("-dense")}


def check_dense_prices(plan, dense, doc):
    """The prior B2 has a price for each dense cell that the guard admitted in the seeded units, and for no other. These units have the menu of ``plan``."""
    for unit in (u for u in plan["units"] if u["kind"] != "experts"):
        held, admitted = layout.seed_record(unit, doc["code_sha256"], doc["capture_manifest_sha256"])["cells"], {x: set() for x in leaves_of(unit, plan)}
        need({(x, r) for x, r, _ in held} == cells(unit, plan), f"{unit['id']}: the prior seed has another menu")
        for x, r, ok in held:
            admitted[x] |= {routed_format({}, r, allow_v11=True)} if ok else set()
        need(all(dense[x].keys() == formats for x, formats in admitted.items()), f"{unit['id']}: the prior B2 did not score the cells that the guard admitted")


def index_prior_seed(ref, capture_sha256, source_sha256, winners):
    """``(document, SHA-256, {(leaf, canonical format): (unit, pin, file)})`` of the admitted routed cells that have the expert and the rate of a winner.

    The format names the codec. A rate does not: 2.5 and 3 bpw were URTQ1 in Wave B and are MXL1 now. The units of one campaign have 24,000 markers, so
    only those of these cells are read. The first unit of the list wins."""
    from .io_engine import ordered_thread_map

    (doc, sha), wanted = read_prior_seed(ref, capture_sha256), defaultdict(set)
    for layer, expert, q in winners:
        wanted[layer].add(_marker_of(layer, expert, rate(q)))

    def rows(pin):
        r, out = layout.seed_record(dict(seed=pin, source_tensors_sha256=source_sha256), doc["code_sha256"], capture_sha256), []
        held, markers = _seed_cells(pin, r)
        for name in sorted(markers.keys() & wanted.get(r["unit"]["layer"], set())):
            m, file = _seed_marker(pin, r, held, markers[name], name)
            out += [(row["leaf"], row["format"], file) for row in m["rows"] if row["admitted"]]
        return r["unit"]["id"], out

    index = {}
    for pin, (name, admitted) in zip(doc["routed_units"], ordered_thread_map(rows, doc["routed_units"], max_workers=16), strict=True):
        for leaf, fmt, file in admitted:
            index.setdefault((leaf, fmt), (name, pin, file))
    return doc, sha, index


def _seeded(index, plan, layer, expert, q):
    """The seed that holds all three projections of one winner in the codec of the plan, or ``None``."""
    fmt = routed_format(plan, rate(q), allow_v11=plan_allows_v11(plan))
    found = [index.get((f"{STACK(layer)}.{expert}.{role}", fmt)) for role in ROLES]
    return found[0] if found[0] is not None and found[0] == found[1] == found[2] else None


# ---- the new work --------------------------------------------------------------------------------------------------------


def _pack_winners(rungs, packer, family):
    """Cut ``[(expert, rungs)]`` into as few contiguous parts of equal time as the limits permit."""
    seconds = partial(winner_seconds, packer, family)
    fits = lambda part: part and len(part) <= packer["max_experts_per_unit"] and seconds(len(part), sum(len(q) for _, q in part)) <= packer["max_unit_seconds"]
    need(all(fits([x]) for x in rungs), "one expert exceeds the time of a unit")
    cost = np.array([packer["seconds_per_expert"] + len(q) * packer["seconds_per_expert_rung"][family] for _, q in rungs])
    middle = (np.cumsum(cost) - cost / 2) / cost.sum()
    for n in range(1, len(rungs)):
        parts = [[x for x, m in zip(rungs, middle) if i <= m * n < i + 1] for i in range(n)]
        if all(map(fits, parts)):
            return parts
    return [[x] for x in rungs]


def build_probe_wave1_manifest(winners, plan, packer, index):
    """The ``selective_encode_manifest.v2`` of the winners: the cells that the prior seed holds, and new units of one layer and one codec by expert."""
    seeds, rest = {}, defaultdict(lambda: defaultdict(list))
    for layer, expert, q in sorted(winners):
        if held := _seeded(index, plan, layer, expert, q):
            name, pin, file = held
            need(file == layout.expert_file(f"{STACK(layer)}.{expert}.w1", rate(q)), f"{pin['path']}: {file} is of another expert or rate")
            box = seeds.setdefault(pin["sha256"], dict(pin, unit_id=f"{name}-{pin['sha256'][:8]}", layer=layer, expert_rates={}))
            need(box["layer"] == layer, f"{pin['path']}: a unit of two layers")
            box["expert_rates"].setdefault(str(expert), []).append(q)
        else:
            rest[layer, plan["codec_family"][str(q)]][expert].append(q)
    units = []
    for (layer, family), experts in sorted(rest.items()):
        for i, part in enumerate(_pack_winners(sorted(experts.items()), packer, family)):
            count = sum(len(q) for _, q in part)
            units.append(dict(unit_id=winner_unit_id(layer, family, i), layer=layer, codec=family, expert_rates={str(e): q for e, q in part}, expert_rungs=count,
                              predicted_seconds=winner_seconds(packer, family, len(part), count)))
    return dict(schema=WINNER_SCHEMA, projections_per_expert=3, tier_rungs=menu_rungs(plan), codec_family=plan["codec_family"], packer=packer, units=units,
                seeds=sorted(seeds.values(), key=lambda s: s["unit_id"]))


def probe_index(spec):
    """The complete probe as one document, for a campaign that stops there."""
    plan, _ = load_dsv41_json(**spec["plan"])
    read_probes(spec["probes"], plan, spec["policy"]["probe"], spec["capture"]["sha256"], spec["probe_code_sha256"], spec["policy"].get("prior_probes"))
    return dict(probes=dict(schema=INDEX, plan_sha256=spec["plan"]["sha256"], code_sha256=spec["probe_code_sha256"], probes=spec["probes"]))


def probe_select(spec):
    """``{selection, wave, plan}``: the optimum of each target, the work that is left, and the pool plan of the winners."""
    plan, plan_sha = load_dsv41_json(**spec["plan"])
    policy, capture = spec["policy"], spec["capture"]
    need(layout.is_probe_plan(plan) and plan["probe_wave"] is None, "the selection needs the plan of a probe campaign")
    prices = price_from_probes(spec, plan)
    seed, seed_sha = read_prior_seed(policy["prior_seed"], capture["sha256"])
    check_dense_prices(plan, prices.wave1.dense, seed)
    targets, winners = solve_probe_targets(prices, plan, policy)
    *_, index = index_prior_seed(policy["prior_seed"], capture["sha256"], plan["source_tensors_sha256"], winners)
    wave = build_probe_wave1_manifest(winners, plan, policy["packer"], index)
    expanded = layout.rebuild_probe_plan(plan, wave)
    counts = {name: sum(len(q) for box in boxes for q in box["expert_rates"].values()) for name, boxes in (("seeded", wave["seeds"]), ("to_encode", wave["units"]))}
    need(sum(counts.values()) == len(winners), "a winner is lost")
    factor = prices.factor.ravel()
    selection = dict(
        schema=SELECTION, inputs={k: spec[k] for k in ("policy", "probes", "capture", "probe_code_sha256", "plan", "draw")}, plan_sha256=plan_sha,
        prior_seed_sha256=seed_sha, wave_sha256=manifest_sha256(wave), expanded_plan_sha256=bytes_sha256hex(encode_dsv41_json(expanded)), targets=targets,
        routed_prices_sha256=bytes_sha256hex(prices.routed.astype("<f8").tobytes()), winners=dict(counts, units=len(wave["units"]), total=len(winners)),
        wave1=dict(shared_formats=[routed_format(plan, plan["menus"]["routed"][i], allow_v11=True) for i in prices.wave1.columns],
                   refused_cells=int(np.isinf(prices.routed).sum()), factor_percentiles=[float(x) for x in np.percentile(factor, (5, 50, 95))]))
    return dict(selection=selection, wave=wave, plan=expanded)


# ---- the live pilots of the new units ------------------------------------------------------------------------------------


def new_units(plan):
    return [u for u in plan["units"] if u["kind"] == "experts" and "seed" not in u]


@dataclass(frozen=True)
class Pass:
    """One live parity job for each family of hosts: the experts of ``unit`` that have one of ``rates``."""
    unit: dict
    rates: list
    families: dict | None  # The ``codec_family`` of an MXL1 pass.

    @property
    def hosts(self):
        """MXL1 has no serving kernel on celestia."""
        return ("spark",) if self.families else ("spark", "celestia")


def pilot_passes(plan, refine_b2):
    """``{name: Pass}`` of a few passes that together run each codec and rate of the new units live. Largest gain first.

    An expert runs at one rate in a pass, so a small unit can need more than one. A B2 of the winners also needs the bit parity of its MXL1 render. Without a
    new MXL1 unit, one pass on a seeded unit gives that proof."""
    family, out = lambda r: plan["codec_family"][str(int(256 * r))], {}

    def live(unit, rates):
        """A unit has one codec here. The rates that one pass of ``unit`` runs, if it can take only ``rates``."""
        if not rates:
            return Pass(unit, [], None)
        families = lambda rates: {str(int(256 * r)): "MXL1" for r in rates} if family(rates[0]) == "MXL1" else None
        runs = sorted(set(picked([[x, r, True] for x, r in sorted(cells(unit, plan))], sparse=True, families=families(rates), rates=rates)[0].values()))
        return Pass(unit, runs, families(runs))

    def add(found):
        name, n = found.unit["id"], sum(p.unit["id"] == found.unit["id"] for p in out.values())
        out[f"{name}-pass{n + 1}" if n else name] = found

    units = sorted(new_units(plan), key=lambda u: u["id"])
    todo = {r for u in units for r in u["rates"]}  # A rate has one codec in a plan.
    while todo:
        add(max((live(u, [r for r in u["rates"] if r in todo]) for u in units), key=lambda p: len(p.rates)))
        todo -= set([*out.values()][-1].rates)
    if refine_b2 and not any(p.families for p in out.values()):
        lattice = lambda u: [r for r in u.get("rates", ()) if family(r) == "MXL1"]
        if seeded := next((u for u in plan["units"] if u["kind"] == "experts" and lattice(u)), None):
            add(live(seeded, lattice(seeded)))
    return out


# ---- the release solve ---------------------------------------------------------------------------------------------------


def probe_release_costs(plan, plan_sha256, root, prices_doc, evidence, targets, workers=None):
    """The ``SparseReleaseCosts`` of one target: its winners alone, at the prices of the probe, on the sealed pool.

    ``prices_doc`` pins the selection. The prices come again from the files that the selection pins. The joint price of an expert is on w2, as in
    ``sparse_release_costs``. Each other format of the menu is in ``not_encoded``: this pool does not offer it."""
    from .pact_campaign_prices import SparseReleaseCosts
    from .pact_routed_tiered_dp import ROUTING_EVIDENCE_KIND, ROUTING_PRIOR_SCHEMA, ROUTING_PRIOR_SOURCE
    from .pqx_b2_receipts import CONTRACT, POOL_GATE_ESTIMATOR, _read_pool, pool_leaves

    need(prices_doc.keys() == {"schema", "target", "selection"} and prices_doc["schema"] == RELEASE_PRICES, "not the prices of a probe target")
    selection, _ = load_dsv41_json(**prices_doc["selection"])
    need(selection["schema"] == SELECTION and prices_doc["target"] in selection["targets"], "the selection has no such target")
    spec, target = selection["inputs"], selection["targets"][prices_doc["target"]]
    need(spec["policy"]["prior_seed"]["sha256"] == selection["prior_seed_sha256"], "the selection has another prior_seed than its policy")
    base, _ = load_dsv41_json(**spec["plan"])
    prices = price_from_probes(spec, base)
    policy, name = spec["policy"], prices_doc["target"]
    derived, _ = solve_probe_targets(prices, base, dict(policy, targets={name: policy["targets"][name]}))
    need(codec.encoded(derived[name]) == codec.encoded(target), f"{name}: the winners or the certificate of the selection are not those of its prices")
    method, wave1, beta = evidence["b2"], prices.wave1, policy["price"]["routing_prior_beta"]
    need(target["plan_sha256"] == plan_sha256 and bytes_sha256hex(prices.routed.astype("<f8").tobytes()) == selection["routed_prices_sha256"]
         and method == wave1.evidence["b2"] and sum(targets) == wave1.targets, "the prices are of another plan, probe or B2 draw")
    stored, sealed = _read_pool(root, plan, evidence, workers)
    need(sealed is not None and evidence["bound"]["plan_sha256"] == selection["expanded_plan_sha256"] and sealed["prior_seed"]["manifest_sha256"] == selection["prior_seed_sha256"],
         "the pool is not the one of the selection")
    rungs, menus, leaf_of = menu_rungs(base), {}, {unit: leaf for leaf, unit in pool_leaves(plan).items()}
    for name, unit in plan["units"].items():
        if unit["structure"] == "routed_moe":
            _, layer, _, _, expert, role = name.split(".")
            q = target["routed"][layer][int(expert)]
            fmt, value = routed_format(base, rate(q), allow_v11=True), float(prices.routed[int(layer), int(expert), rungs.index(q)]) if role == "w2" else 0.0
            offered = [routed_format(base, r, allow_v11=True) for r in base["menus"]["routed"]]
        else:
            fmt = target["dense"][name]
            value = wave1.dense[leaf_of[name]][fmt] + _dense_flip_penalty(
                unit, fmt, flip_mu=prices.flip_mu, routed_active_params=prices.routed_active_params)
            offered = [routed_format({}, r, allow_v11=True) for r in _dense_menu(name, base)]
        row, file, digest = stored.get((name, fmt), ({}, None, None))
        menus[name] = row.get("admitted") is True and dict(guard=row["guard"] | dict(reasons=row["rejected"]), shape=row["shape"], render=dict(file=file, tensors_sha256=digest), b2=value,
                                                           **({"mxl1": row["mxl1"]} if "mxl1" in row else {})), fmt, sorted({*offered} - {fmt})
    refused = sorted(f"{n}|{fmt}" for n, (row, fmt, _) in menus.items() if not row)
    need(not refused, f"the sealed pool does not admit {len(refused)} winners: {refused[:8]}")
    k, stacks = min(float(np.median(wave1.visits)), FACTOR_PRIOR_VISITS), {}
    shared = [[p, routed_format(base, base["menus"]["routed"][i], allow_v11=True)] for p in ("down", "gate", "up") for i in wave1.columns]
    for l in range(base["layers"]):  # The factor is a credibility weight n / (n + k). Only the ratio k = w / t enters, so t is 1.
        active = int((wave1.visits[l] > 0).sum())
        stacks[STACK(l)] = dict(experts=base["experts"], active_experts=active, zero_exposure_experts=base["experts"] - active, spans=wave1.shards,
                                df_w=int(np.maximum(wave1.spans[l] - 1, 0).sum()), total_exposure=float(wave1.visits[l].sum()), mode="eb", k=k, w=k, t=1.0, cells=shared,
                                monotonicity_inversions=int((np.diff(np.where(np.isfinite(prices.routed[l]), prices.routed[l], 0.0), axis=1) > 0).sum()))
    return SparseReleaseCosts(
        token_scope="completion", completion_tokens=wave1.targets, plan_inputs_sha256=plan_sha256, fit_ids_sha256=method["draw_sha256"], completion_mask_sha256=method["mask_sha256"],
        guard_version=evidence["guard"]["version"], total_seqs=len(targets), k_probes=method["probes"], seed_base=method["seed"], seq_len=method["seq_len"],
        probe_distribution=method["probe_distribution"], temperature=method["temperature"], components=["W", "A", "WA"], weight_delta_contract=CONTRACT, evidence=evidence,
        gate_estimator=POOL_GATE_ESTIMATOR, sequences_with_gradient={n: wave1.counts[leaf_of[n]] for n in plan["units"]}, per_unit={n: {fmt: row} for n, (row, fmt, _) in menus.items()},
        not_encoded={n: rest for n, (_, _, rest) in menus.items() if rest},
        routing_prior=dict(schema=ROUTING_PRIOR_SCHEMA, source=ROUTING_PRIOR_SOURCE, evidence_kind=ROUTING_EVIDENCE_KIND, beta=beta, stacks=stacks),
        probe_evidence=dict(
            selection=prices_doc["selection"], target=prices_doc["target"], flip_mu=prices.flip_mu,
            routed_price=("planned visits * Fisher energy * probe loss * Wave 1 expert factor"
                          + (" + flip_mu * exposure * rate_distortion" if prices.flip_mu > 0 else "")),
            dense_price=("Wave 1 B2" + (" + flip_mu * active_param_share * rate_distortion" if prices.flip_mu > 0 else ""))))


def _release_solves(spec, output, plan, pool):
    """``(name, folder, {file: bytes})`` of each target: all that its release solve reads, from the pins of the request."""
    policy, pins = spec["policy"], spec["pins"]
    refused = [f"{leaf}|{r}" for u in pool.units.values() if u["kind"] == "experts" for leaf, r, ok in pool.record(u)["cells"] if not ok]
    need(not refused, f"the guard refused {len(refused)} winners: {refused[:8]}")
    prior = next(read_receipts(policy["wave1_b2"]))[1]["evidence"]
    evidence = dict({k: pins["source"][k] for k in ("config_sha256", "index_sha256")}, source_tensors_sha256=pins["source_tensors_sha256"], pool_manifest_sha256=pool.sha256,
                    identity_sha256=prior["identity_sha256"], bound=pool.bound, guard=pool.guard, b2=prior["b2"])
    for name, target in sorted(policy["targets"].items()):
        here, release = output / "targets" / name, load_dsv41_json(**target["plan_inputs"])[0]
        files = {"release_decision.json": codec.encoded(dict(schema="prismaquant.pqx_release_decision.v1", plans={release["release_topology"]: target["plan_inputs"]["sha256"]},
                                                             evidence=evidence | dict(roster_sha256=release["roster_sha256"]))),
                 "probe_prices.json": codec.encoded(dict(schema=RELEASE_PRICES, target=name, selection=spec["selection"]))}
        decision, prices = (dict(path=str(here / f), sha256=bytes_sha256hex(raw)) for f, raw in files.items())
        files["solved-request.json"] = codec.encoded(dict(_solve_request(target, plan, policy), b2_pool=dict(
                root=str(pool.root), decision=decision, draw=spec["draw"], capture_manifest=dict(path=str(Path(spec["capture"]["root"]) / "CAPTURE_MANIFEST.json"), sha256=spec["capture"]["sha256"]),
                source_tensors=dict(path=spec["source_tensors"], sha256=pins["source_tensors_sha256"]), source_sha256=policy["source_sha256"], probe=prices)))
        yield name, here, files


def _solved_arm(name, here, cap):
    """``(pin of the frontier, document, arm name)`` of a release solve that has a solution."""
    path, arm = here / "solved/tiered_frontier.json", f"pact-{cap}"
    solved, sha = load_dsv41_json(path)
    row = solved["arms"][arm]
    need("points" in row, f"{name}: the release solve has no solution at {cap} B: {row.get('status')}: {row.get('refusal')}")
    return dict(path=str(path), sha256=sha), solved, arm


def check_probe_solve(spec, output, plan, pool, run_stage, *, publish=False):
    """The summary of the published release solves, after each one is that of this request and has the choice and the bytes of the selection.

    The ``verify-arm`` stage of the campaign CLI derives each arm again from its pins. Its assignment must have each byte of the published one. The worker
    uses ``publish`` to write that file first. The controller repeats the derivation in a temporary folder."""
    policy, (selection, _) = spec["policy"], load_dsv41_json(**spec["selection"])
    inputs, prior = selection["inputs"], policy.get("prior_probes")
    need(inputs["policy"].get("prior_probes") == prior, "the selection has another prior_probes than the policy")
    check_prior_probes(prior, inputs["capture"]["sha256"], inputs["probes"], inputs["probe_code_sha256"])
    sealed = load_dsv41_json(pool.root / "POOL_MANIFEST.json", pool.sha256)[0].get("prior_seed", {})
    need(inputs["policy"].get("prior_seed") == policy["prior_seed"] and policy["prior_seed"]["sha256"] == selection["prior_seed_sha256"] == sealed.get("manifest_sha256"),
         "the selection or the pool has another prior_seed than the policy")
    need(codec.sha256(inputs["policy"]) == codec.sha256(policy), "the selection has another policy than the solve request")
    targets, measured = {}, list(read_receipts(spec["b2"])) if "b2" in spec else []
    for name, here, files in _release_solves(spec, output, plan, pool):
        need(all((here / f).read_bytes() == raw for f, raw in files.items()), f"{name}: another solve request")
        chosen, (ref, solved, arm_name) = selection["targets"][name], _solved_arm(name, here, policy["targets"][name]["cap_bytes"])
        arm, asked = solved["arms"][arm_name], parse_dsv41_json(files["solved-request.json"])
        asked.pop("workers", None)  # Their number changes no output byte, so the summary leaves it out.
        need(solved["inputs"] == asked, f"{name}: the release solve is of another request")
        with TemporaryDirectory() as tmp:
            _cli(run_stage, "verify-arm", codec.encoded(dict(solved=ref, arm=arm_name)), Path(tmp) / "verified")
            verified = (Path(tmp) / "verified/assignment.json").read_bytes()
        if publish:
            (here / "verified").mkdir()
            (here / "verified/assignment.json").write_bytes(verified)
        sidecar, sidecar_sha = load_dsv41_json(here / "verified/assignment.json")
        need(sidecar_sha == bytes_sha256hex(verified), f"{name}: the published assignment is not that of the solved arm")
        want = chosen["dense"] | {f"{STACK(l)}.{e}.{role}": routed_format(dict(codec_family=chosen["codec_family"]), rate(q), allow_v11=True)
                                  for l, row in chosen["routed"].items() for e, q in enumerate(row) for role in ROLES}
        need(sidecar.items() >= want.items() and len(sidecar) == len(want) + 1, f"{name}: the release solve has another assignment than the selection")
        need(chosen["resident_by_rank"] == arm["resident_by_rank"], f"{name}: the release holds {arm['resident_by_rank']} B, and the selection charged {chosen['resident_by_rank']} B")
        total = sum(b2["active_targets"] for _, b2 in measured)
        scores = {"b2_kl": math.fsum(b2["b2"]["head" if n == "lm_head" else n][f] * b2["active_targets"] for _, b2 in measured for n, f in want.items()) / total} if measured else {}
        targets[name] = dict(solved=ref, arm=arm_name, use=arm["use"], bpp=arm["bpp"],
                             assignment=dict(path=str(here / "verified/assignment.json"), sha256=sidecar_sha), resident_by_rank=arm["resident_by_rank"],
                             predicted_kl=chosen["predicted_kl"], **{k: chosen[k] for k in ("flip_penalty", "objective") if k in chosen}, **scores)
    return dict(schema=SOLVE, targets=targets, selection=spec["selection"], plan=spec["plan"], pool=spec["pool"], source_sha256=policy["source_sha256"], prior_seed=policy["prior_seed"],
                wave1_b2=policy["wave1_b2"], policy_sha256=codec.sha256(policy), **{k: spec[k] for k in ("b2",) if k in spec})


def build_probe_solve_artifacts(spec, output, plan, pool, run_stage):
    """Publish each target as the release solve of its winners, at the prices of the probe and without a B2 of the new renders.

    The pool must admit every winner. ``run_stage`` is the campaign CLI: its ``solve`` stage prices the sealed bytes, and ``verify-arm`` derives the arm
    again, as the exporter does. ``tiered_frontier.json`` is the input of ``pqx_export``. A person still approves it: ``approved_solve_sha256``, and
    ``experiment`` for MXL1."""
    use_reader(spec["policy"])
    for name, here, files in _release_solves(spec, output, plan, pool):
        here.mkdir(parents=True)
        for file, raw in files.items():
            (here / file).write_bytes(raw)
        _cli(run_stage, "solve", files["solved-request.json"], here / "solved")
        _solved_arm(name, here, spec["policy"]["targets"][name]["cap_bytes"])
    (output / "solve.json").write_bytes(encode_dsv41_json(check_probe_solve(spec, output, plan, pool, run_stage, publish=True)))
