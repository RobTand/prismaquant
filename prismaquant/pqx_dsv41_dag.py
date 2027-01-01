"""DeepSeek-V4.1 ``pqx-1.0`` as stages of the one fleet DAG: verified capture, depth gate, URTQ1 encode and B2 scores.

``pact_campaign_reconcile run RECIPE OUT`` runs this graph on the same controller, ledger, backend and telemetry as each PACT
campaign. This module has no scheduler. It has the graph, the CPU stages and the check of each result. It imports no Torch: the
GPU workers are in ``pqx_dsv41_workers.py``.

::

    dsv41_capture ─► dsv41_encode[pilots] ─► dsv41_parity[LAYER-FAMILY] ─► dsv41_depth_gate ─► dsv41_encode[all others]
                                                                                                     │
    dsv41_b2_decision ─┬─► first forward ─┬─► first reverse ─► dsv41_b2_pilot ─┬─► other forwards
                       └─► top preload ───┘                                   └─► later preloads

* The capture is an input. Its manifest, generation and parts are read, never written.
* The depth pilots include one dense unit and routed work per depth layer and the head. Each eligible producer
  must also encode a representative unit of each kind before bulk work. Extra copies stay outside the pool.
* A unit may run on each host that ``admits`` accepts, so the controller gives it to the next free GPU.
* The sweep numerics are three files outside this repository. Their digest is part of the identity of the capture, so a job
  refuses any other bytes. See ``pqx_dsv41_workers.py``.
* With a sparse policy, the first B2 receipt union determines the next manifest. Only the selected cells need new work.
* With a probe policy (#6661), ``dsv41_probe`` prices each routed cell from a few blocks and stores no render. ``dsv41_select`` then needs no panel, no
  anchor and no B2. It pins the winners, and only the winners that no prior seed holds get an encode job. See ``pqx_dsv41_probe_select.py``::

    dsv41_capture ─► dsv41_probe[LAYER-CODEC] ─► dsv41_select ─► dsv41_encode[winners] ─► dsv41_parity ─► dsv41_depth_gate[refine] ─► dsv41_encode[refine] ─► dsv41_solve

* A new B2 cut or host leaves the original encode keys unchanged.
"""
from collections import Counter
from dataclasses import replace
from fractions import Fraction
from functools import partial
import math
import os
from pathlib import Path
import re
import shutil

from .dag_graph import CampaignGraph, Node, stage_of
from .dag_protocol import ResourceReq
from .digests import DIRECT_ASCII_STRICT as codec, IncrementalSha256, bytes_sha256hex, file_sha256hex
from .pqx_dsv41_contract import (
    DECISION_SCHEMA_V2, PLANES, ROUTED_ENCODER, RoutedInputs, cell_layout, cell_planes,
    check_decision_v2_agreement, check_method, rejections, valid_routed_price,
)
from .pqx_dsv41_pool import (
    DEPTH_LAYERS, _POOL_DTYPES, _file_stamp, _fmt_name, cells, check, check_depth_layers, check_shared,
    dsv41_header, encode_dsv41_json, expert_ids, is_digest, is_probe_plan, is_sparse_plan, leaves_of, load_dsv41_json,
    check_families, make_plan, menu_of, need, parse_dsv41_json, picked, plan_allows_v11, routed_format, unit_rates,
)
from .pqx_dsv41_sparse import SEED_CODE, check_sparse_manifest, check_sparse_plan, make_probe_plan, make_sparse_plan, native_shapes, unit_codes
from .urtq_names import parse_urtq_format_name

SCHEMA = "prismaquant.dsv41_campaign.v1"
QM = "dsv41_qm"
QM_PINS = "f55e5e49ac3b0363a8e70c731cd031d75ccda5f993fa4ab43326359c049cff19"
QM_POOL = "a305188b82c6c692a8a5c3e1f881306c1b88d6a94dae78e400b38de5614a914a"
TARGETS = (QM, "dsv41_capture", "dsv41_probe", "dsv41_depth_gate", "dsv41_encode", "dsv41_b2_pilot", "dsv41_b2", "dsv41_select", "dsv41_solve")
STAGES = frozenset((*TARGETS, "dsv41_parity", "dsv41_b2_decision", "dsv41_wave_decision"))
SECTIONS = dict(pins="dsv41_capture", runtime="dsv41_capture", encode="dsv41_capture", execution="dsv41_capture",
                b2="dsv41_b2_pilot", pool="dsv41_b2_pilot", sparse_policy="dsv41_b2_pilot", probe="dsv41_capture")
PROBE_TARGETS = ("dsv41_capture", "dsv41_probe", "dsv41_select", "dsv41_solve")
V11_B2_FILES = ("pqx_rates.py", "pqx_spec.py", "urtq_names.py", "urtq_spec.py")
V11_CODEC_FILES = (*V11_B2_FILES, "urtq_encode_fast.py")
V11_B2_MODULES = tuple(f.removesuffix(".py") for f in V11_B2_FILES)
V11_CODEC_MODULES = tuple(f.removesuffix(".py") for f in V11_CODEC_FILES)
SPARSE_FILES = ("pqx_dsv41_sparse.py", "pact_selective_manifest.py")
PROBE_FILES = ("pqx_dsv41_probe.py", "pqx_dsv41_probe_select.py", "pqx_dsv41_sparse.py", "pqx_sparse_wave.py", "pqx_schedule.py", "pqx_topology.py", "mxl1.py",
               "pact_campaign_mixed.py", "pact_exact_v2.py", "pqx_b2_receipts.py", "pqx_runtime.py")
PROBE_SOLVE_FILES = (*PROBE_FILES, "pact_campaign.py", "pact_campaign_prices.py", "pact_v2_cli.py", "pqx_b2_pool.py", "pqx_tiered_solve.py")
PROBE_OPS = ("probe_index", "probe_select", "winner_depth", "probe_solve")
DECISION_SCHEMA = "prismaquant.pqx_release_decision.v1"
WAVE_DECISION = "dsv41.wave_decision.v1"
BUDGET, WALL_S, SOFT_S = 36 << 30, 600, 555
L2_LEAVES = {"model.layers.2.ffn.shared_experts.w1": "layers.2.ffn.shared_experts.w1",
             "model.layers.2.self_attn.wq_b": "layers.2.attn.wq_b"}
L2_GROUPS = ((20, 28), (28, 36))
FAMILIES = ("spark", "celestia")
PILOT_SCOPE = "standalone_moe_plan_unpadded_trellis_plane_table_v2"
MIXED_BOUNDARIES = ("complete_bf16", "partial_fp32")
NUMERICS = ("dsv41_common.py", "dsv41_engram.py", "dsv41_sweep.py")
CONTRACT = "fp32_render_and_delta"
#: How a kind of host encodes. The batch and the tile limit are those of the qualified runs of that kind.
KINDS = {"spark": dict(cores=10, batch=8, max_tiles=2048, unified=True, bank_cache=False),
         "celestia": dict(cores=6, batch=4, max_tiles=1024, unified=False, bank_cache=True),
         "trixie": dict(cores=4, batch=4, max_tiles=1024, unified=False, bank_cache=True, lab=True)}
# 23.6 s for six rates and 593 s for 16 experts at ten rates on Spark. Keep the qualified 16 × 6 workload.
# One layer of the probe, live on layer 29 (#6661): seven URTQ1 rates took 272 s on a Spark and 276 s on celestia. Five MXL1 rates took 352 s on a Spark.
ESTIMATE_S = dict(expert_rate=4, setup=30, dense=175, head=230, parity=200, b2=500, probe_urtq1=275, probe_mxl1=355)
NVME = Path("/nvme")


# ---- JSON and digests ---------------------------------------------------------------------------------------------------


def read(path):
    return load_dsv41_json(path)[0]


def write_dsv41_json(path, doc):
    from .cost_stage_checkpoint import atomic_write_bytes
    atomic_write_bytes(Path(path), encode_dsv41_json(doc))


digest, file_sha = codec.sha256, file_sha256hex


def tree_sha(root, names=None):
    """One digest of the relative names and bytes of a tree, or of ``names`` in it. Compiled files do not count."""
    root, h = Path(root), IncrementalSha256()
    files = [root / n for n in names] if names else [p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    for p in sorted(files):
        h.update(f"{p.relative_to(root)}|{file_sha(p)}\n".encode())
    return h.hexdigest()


def _parse_fmt(name, *, allow_v11=False):
    if name.startswith("MXL1_"):
        from .urtq_names import parse_mxl1_format_name
        return parse_mxl1_format_name(name)
    return parse_urtq_format_name(name, allow_v11=True) if allow_v11 else parse_urtq_format_name(name)


def producer_host_pins(pins):
    """Producer host pins (wheel/image/io_rs) for probe and encode. Falls back to capture pins["hosts"] when split pins are absent."""
    return pins.get("producer_hosts", pins["hosts"])


def producer_wheels(runtime):
    """Producer wheel paths for probe and encode. Falls back to runtime["wheels"] when split wheels are absent."""
    return runtime.get("producer_wheels", runtime["wheels"])


def producer_images(runtime):
    """Producer container images for probe and encode. Falls back to runtime["images"] when split images are absent."""
    return runtime.get("producer_images", runtime["images"])


def parity_host_pins(pins):
    """Host pins for parity. Falls back to the producer pins."""
    return pins.get("parity_hosts", producer_host_pins(pins))


def parity_wheels(runtime):
    """Wheel paths for parity. Falls back to the producer wheels."""
    return runtime.get("parity_wheels", producer_wheels(runtime))


def parity_images(runtime):
    """Container images for parity. Falls back to the producer images."""
    return runtime.get("parity_images", producer_images(runtime))


def without_parity(pins):
    """The pins of a capture or B2 request. A new parity pin then keeps that key and the keys that chain from it."""
    return {k: v for k, v in pins.items() if k != "parity_hosts"}


def _fleet_pins(pins, hosts):
    """``hosts`` for each kind of host in the fleet."""
    return {k: hosts[k] for k in sorted({v["kind"] for v in pins["fleet"].values()})}


def worker_files(*, allow_v11=False, plan=None):
    """Checkout Python modules hashed into the encode worker identity."""
    base = ("pqx_dsv41_workers.py", "pqx_dsv41_contract.py")
    if is_sparse_plan(plan):
        base += ("pqx_dsv41_dag.py", "pqx_dsv41_pool.py", *SPARSE_FILES)
    if plan and "codec_family" in plan:
        return tuple(dict.fromkeys((*base, "pqx_dsv41_dag.py", "pqx_dsv41_pool.py", "mxl1.py", *V11_CODEC_FILES)))
    return (*base, *V11_CODEC_FILES) if allow_v11 else base


def b2_writer_files(*, allow_v11=False, plan=None):
    """Checkout Python modules hashed into the B2 writer identity."""
    base = ("pqx_dsv41_dag.py", "pqx_dsv41_workers.py", "pqx_dsv41_contract.py", "pqx_dsv41_pool.py")
    if is_sparse_plan(plan):
        base += (*SPARSE_FILES, "pact_sparse_select.py", "pact_sparse_surface.py", "pact_routed_tiered_dp.py")
    if plan and "codec_family" in plan:
        return tuple(dict.fromkeys((*base, "pqx_dsv41_pool.py", "mxl1.py", *V11_B2_FILES)))
    return (*base, *V11_B2_FILES) if allow_v11 else base


def encode_code_sha256(numerics_sha256, harness, *, allow_v11=False, plan=None):
    """Canonical digest of the encoder checkout modules, pinned numerics, and harness."""
    return digest([tree_sha(Path(__file__).parent, worker_files(allow_v11=allow_v11, plan=plan)), numerics_sha256, harness])


def probe_code_sha256(numerics_sha256, harness, plan):
    """The identity of the probe: the encoder of the plan and the code that samples its blocks."""
    return digest([encode_code_sha256(numerics_sha256, harness, allow_v11=True, plan=plan), file_sha(Path(__file__).with_name("pqx_dsv41_probe.py"))])


def merged_manifest_sha256(base_code_sha256, base_pool_manifest_sha256, delta_code_sha256):
    """Deterministic bound.manifest_sha256 for a merged base+delta pool."""
    return digest(dict(base_code_sha256=base_code_sha256, base_pool_manifest_sha256=base_pool_manifest_sha256, delta_code_sha256=delta_code_sha256))


def spec_allows_v11(spec):
    return bool(spec.get("allow_v11") or plan_allows_v11(spec.get("plan_doc")))


def is_delta_plan(plan):
    return bool(isinstance(plan, dict) and plan.get("schema") == "dsv41.dag.v5" and "base_pool_manifest_sha256" in plan)


def admission_span(unit):
    """Host admission checks only the count. The worker takes the actual IDs from the unit."""
    return [0, len(unit["expert_ids"])] if "expert_ids" in unit else unit["experts"]


def delta_units(plan):
    return [u for u in plan["units"] if u.get("delta")] if is_delta_plan(plan) else list(plan["units"])


# ---- the finished capture ------------------------------------------------------------------------------------------------


def parts(plan):
    """``{name: {kind, rows, layers}}`` of every part of a capture. Refuses a gap, an overlap or a foreign Fisher population."""
    blocks, layers, out = plan["blocks"], plan["layers"], {}
    need(blocks and blocks[0][0] == 0 and all(a < b for a, b in blocks) and all(x[1] == y[0] for x, y in zip(blocks, blocks[1:])), f"capture blocks do not tile the draw: {blocks}")
    out |= {f"rows_{a:03d}_{b:03d}": dict(kind="block", rows=[a, b], layers=[0, layers]) for a, b in blocks}
    edges, seen = {x for b in blocks for x in b}, []
    for f in plan["fishers"]:
        (a, b), cuts = f["rows"], f["parts"]
        need(a < b and {a, b} <= edges and all(b <= c or d <= a for c, d in seen), f"Fisher rows {f['rows']} are not whole, separate blocks")
        tiles(cuts, layers, "Fisher parts")
        seen.append((a, b))
        out |= {f"fisher_{a:03d}_{b:03d}_L{lo:02d}_{hi:02d}": dict(kind="fisher", rows=[a, b], layers=[lo, hi]) for lo, hi in cuts}
    need(seen and set(plan["active"]) == {f"{a}:{b}" for a, b in [*map(tuple, blocks), *seen]}, "the capture plan needs a Fisher population and one active count for each span")
    return out


def tiles(cuts, layers, what):
    """The cuts go from the last layer down to layer 0, without a gap."""
    need(cuts and cuts[0][1] == layers and cuts[-1][0] == 0 and all(lo < hi for lo, hi in cuts) and all(x[0] == y[1] for x, y in zip(cuts, cuts[1:])), f"{what} do not tile the layers: {cuts}")


def expected_files(part, layers):
    """``(tensor files, markers)`` that a part must hold: no more and no fewer."""
    lo, hi = part["layers"]
    if part["kind"] == "block":
        return ({f"layer_{l:02d}/{k}.safetensors" for l in range(lo, hi) for k in ("dense", "bank")} | {"head.safetensors"},
                {f"layer_{l:02d}.meta.json" for l in range(lo, hi)} | {"head.meta.json"})
    names = {f"fisher_{l:02d}" for l in range(lo, hi)} | ({"fisher_head"} if hi == layers else set())
    return {f"{n}.safetensors" for n in names}, {f"{n}.json" for n in names}


def dsv41_capture_identity(pins, numerics_sha256):
    """The inputs, the method and the code that every output of the campaign generation depends on."""
    return dict({k: pins[k] for k in ("source", "draws", "engram", "harness", "method")}, schema="dsv41.identity.v1", host=pins["hosts"]["spark"], numerics_sha256=numerics_sha256)


def generation(path, pins=None, sha256=None):
    """A checked ``GENERATION.json``. With ``pins`` it must have the plan and the identity of the campaign."""
    g, _ = load_dsv41_json(path, sha256)
    need(g["schema"] == "dsv41.generation.v1" and re.fullmatch(r"[0-9a-f]{32}", g["generation_id"]) and g["identity_sha256"] == digest(g["identity"]), f"{path}: identity digest")
    parts(g["plan"])
    if pins is not None:
        need(g["plan"] == pins["capture"], f"{path}: another capture plan")
        mine = dsv41_capture_identity(pins, pins["numerics_sha256"])
        need(g["identity"] == mine, f"{path}: another identity in {sorted(k for k in mine if g['identity'].get(k) != mine[k])}")
    return g


def _check_part(g, name, doc, kept):
    """``COMPLETE.json`` of one part against its generation: identity, coverage, clean jobs and limits. ``kept`` parts are older than the
    count that the sweep observed. Only their pinned digest allows that."""
    want, layers = parts(g["plan"])[name], g["plan"]["layers"]
    need(doc["schema"] == ("dsv41.complete.v1" if kept else "dsv41.complete.v2") and doc["part"] == name and doc["generation_id"] == g["generation_id"] and doc["identity_sha256"] == g["identity_sha256"], f"{name}: another generation or identity")
    need(all(doc[k] == want[k] for k in ("kind", "rows", "layers")), f"{name}: {doc['kind']} rows {doc['rows']} layers {doc['layers']}")
    files, markers = expected_files(want, layers)
    need(set(doc["files"]) == files and set(doc["markers"]) == markers, f"{name}: the file set is partial or foreign")
    need(all(is_digest(v["tensors_sha256"]) and v["bytes"] > 0 for v in doc["files"].values()) and all(map(is_digest, doc["markers"].values())), f"{name}: a file has no digest")
    active = g["plan"]["active"]["{}:{}".format(*want["rows"])]
    need(doc["active_targets"] == active and (kept or type(doc["observed_active_targets"]) is int and doc["observed_active_targets"] == active), f"{name}: the mask has {active} active targets")
    sweep = doc["jobs"]["sweep"]  # Only a synthetic generation, which names no source, may come from a CPU host.
    need(all(doc["jobs"][k]["exit"] == 0 for k in ("sweep", "verify")) and (sweep.get("free", "").startswith("status=FREE ") or sweep["host"] == "cpu" and "source" not in g["identity"]), f"{name}: no clean Flux verdict")
    need(0 < doc["peak_bytes"] <= BUDGET and 0 < doc["wall_s"] <= SOFT_S, f"{name}: {doc['peak_bytes']} B, {doc['wall_s']} s")
    return doc


def _check_files(here, doc):
    """A part holds exactly its committed files: each marker with its SHA-256 and each tensor file with its length. Each encoder hashes the
    tensor bytes that it uses."""
    have = {str(p.relative_to(here)) for p in here.rglob("*") if p.is_file()} - {"COMPLETE.json"}
    named = set(doc["files"]) | set(doc["markers"])
    receipt = have - named
    need(named <= have and len(receipt) == 1 and re.fullmatch(r"sweep_[^/]+\.json", *receipt), f"{here.name}: missing or foreign files {sorted(have ^ named)[:4]}")
    need(all(file_sha(here / k) == v for k, v in doc["markers"].items()), f"{here.name}: a marker changed")
    for name, v in doc["files"].items():
        with open(here / name, "rb") as f:
            need(8 + int.from_bytes(f.read(8), "little") + v["bytes"] == os.fstat(f.fileno()).st_size, f"{here.name}/{name}: length")


def open_capture(root, sha256, pins=None, *, kept=None, files=False):
    """``(generation, {part: COMPLETE.json})`` of the approved capture: all of it, only it, and from one generation. Nothing is written.

    ``kept`` = ``{part: SHA-256}`` of the qualified parts of the first form. The pins name them. Each digest of the manifest must be a digest. A null once disabled its comparison, so changed bytes passed (Astra WS-C R2 P1-1).
    """
    root = Path(root)
    need(is_digest(sha256), f"the capture manifest needs a SHA-256, not {sha256!r}")
    m, _ = load_dsv41_json(root / "CAPTURE_MANIFEST.json", sha256)
    need(isinstance(m, dict) and set(m) == {"schema", "generation_id", "identity_sha256", "generation_sha256", "parts"} and m["schema"] == "dsv41.capture_manifest.v1" and isinstance(m["parts"], dict) and m["parts"], f"{root}: the capture manifest has another form, or no parts")
    bad = [k for k, v in dict(m["parts"], generation_sha256=m["generation_sha256"], identity_sha256=m["identity_sha256"]).items() if not is_digest(v)]
    need(not bad, f"{root}: the capture manifest has no SHA-256 for {bad}")
    g = generation(root / "GENERATION.json", pins, m["generation_sha256"])
    need(m["generation_id"] == g["generation_id"] and m["identity_sha256"] == g["identity_sha256"], "the manifest is of another generation")
    names, have = set(parts(g["plan"])), {p.name for p in root.iterdir() if p.is_dir()}
    need(set(m["parts"]) == names == have, f"{root}: missing or foreign parts {sorted(names ^ have)}")
    kept, done = pins["continuation"]["parts"] if pins else kept or {}, {}
    for n in sorted(names):
        doc, sha = load_dsv41_json(root / n / "COMPLETE.json", m["parts"][n])
        need(kept.get(n) in (None, sha), f"{n}: not the qualified part")
        done[n] = _check_part(g, n, doc, n in kept)
        if files:
            _check_files(root / n, doc)
    return g, done


# ---- hosts ---------------------------------------------------------------------------------------------------------------


GIB = 1 << 30
MEMORY_FIELDS = ("cgroup_peak_bytes", "cgroup_file_bytes", "rss_bytes", "gpu_envelope_bytes", "combined_bytes", "booked_gib")


def booking(unified, host_limit_bytes, vram_limit_bytes):
    """H includes file cache, workers, staging and pinned RAM. Only UMA charges Flux for the GPU envelope too."""
    h = check.integer(host_limit_bytes, where="host_limit_bytes", minimum=1)
    u = check.integer(vram_limit_bytes, where="vram_limit_bytes", minimum=0)
    booked = (h + (u if unified else 0) + GIB - 1) // GIB
    need(not unified or h < 91 * GIB and booked <= 108, f"Spark memory limits exceeded: host {h} B, booking {booked} GiB")
    return dict(unified=unified, host_limit_bytes=h, vram_limit_bytes=u, booked_gib=booked)


def attempt_spec(request):
    """Attach the selected limits only to the private worker and verification inputs."""
    spec, limits = request["spec"], request["limits"]
    budget = booking(spec.get("host", {}).get("unified", False), limits["host_limit_bytes"], limits["vram_limit_bytes"])
    need(budget["booked_gib"] == limits["memory_gib"], "attempt booking differs from limits")
    return dict(spec, budget=budget)


def check_memory(doc, budget):
    """Recompute the charge. File pages already belong to the cgroup peak. Keep the independent process guard."""
    peak, file, rss, gpu, combined, booked = (check.integer(doc.get(k), where=k, minimum=0) for k in MEMORY_FIELDS)
    need(budget == booking(budget["unified"], budget["host_limit_bytes"], budget["vram_limit_bytes"]), "inconsistent memory limits")
    need(0 < peak <= budget["host_limit_bytes"] and file <= peak and 0 < rss <= budget["host_limit_bytes"],
         f"host memory evidence exceeds bounds: peak {peak}, file {file}, RSS {rss}")
    need(gpu <= budget["vram_limit_bytes"] and bool(gpu) == bool(budget["vram_limit_bytes"])
         and doc.get("timings", {}).get("peak_vram_bytes", gpu) == gpu, f"GPU envelope {gpu} B outside limits")
    charge = gpu if budget["unified"] else 0
    need(combined == peak + charge and max(combined, rss + charge) <= booked * GIB and booked == budget["booked_gib"],
         f"wrong memory booking: {combined} B, {booked} GiB")
    return {k: doc[k] for k in MEMORY_FIELDS}


def check_final_memory(sample, budget, final_peak):
    check_memory(sample, budget)
    peak = max(sample["cgroup_peak_bytes"], check.integer(final_peak, where="final cgroup peak", minimum=1))
    charge = peak + (budget["vram_limit_bytes"] if budget["unified"] else 0)
    need(peak <= budget["host_limit_bytes"] and charge <= budget["booked_gib"] * GIB,
         f"final cgroup peak {peak} B exceeds the attempt limits")


def encode_shape(unit, memory_bounds=None):
    if unit["kind"] == "head":
        return "head"
    if unit["kind"] == "dense" and memory_bounds and "dense" in memory_bounds:
        return "dense"
    return "encode"


def encode_resources(unit, plan):
    """Estimate compute and reserve the three routed projections, headers and marker records."""
    if unit["kind"] != "experts":
        return ESTIMATE_S[unit["kind"]], 4 << 30
    from .urtq_spec import urtq_linear_bytes

    cells = Counter(r for e in expert_ids(unit) for r in unit_rates(f"layers.0.ffn.experts.{e}.w1", unit, plan["menus"]))
    # Both orientations have the same wire length. Allow 4 KiB per cell and 1 MiB for unit metadata.
    wire = 0
    for r, n in cells.items():
        if plan.get("codec_family", {}).get(str(int(r * 256))) == "MXL1":
            from .mxl1 import linear_bytes
            wire += n * linear_bytes(5120, 2304, r, span=27, exceptions=5120 * 2304 // 512).disk_bytes
        else:
            wire += n * urtq_linear_bytes(5120, 2304, r, allow_v11=plan_allows_v11(plan)).disk_bytes
    count = sum(cells.values())
    seconds = unit.get("predicted_seconds", ESTIMATE_S["setup"] + count * ESTIMATE_S["expert_rate"])
    return math.ceil(seconds), 3 * (wire + 4096 * count) + (1 << 20)


def b2_shape(part):
    return "b2_forward" if part["layers"] is None else "b2_reverse"


def admits(policy, host, stage, kind, experts=None):
    """Refuse a unit that ``host`` may not run. A host with ``kinds`` is qualified for these only, and for at most ``max_experts`` experts in
    one job. So trixie encodes routed experts and nothing else: no parity, no dense leaf, no head and no score."""
    v, n = policy.get(host), experts[1] - experts[0] if experts else 0
    need(v is not None and stage in v["stages"] and kind in v.get("kinds", ("experts", "dense", "head")) and (kind != "experts" or 0 < n <= v.get("max_experts", n)), f"{host} may not run {stage} of {kind} {experts or ''}")


def _may(policy, *what):
    try:
        admits(policy, *what)
    except ValueError:
        return False
    return True


def uses_mxl1(plan, unit):
    families = plan.get("codec_family")
    return bool(families and unit["kind"] == "experts" and
                any(families[str(int(256*r))] == "MXL1" for r in unit.get("rates", plan["menus"]["routed"])))


def require_volunteer_unit(plan, unit):
    need(unit["kind"] == "experts", "only routed experts can use volunteer wires")
    need(not unit.get("delta") and not is_delta_plan(plan), "federated volunteer wires do not support delta units")
    need(not uses_mxl1(plan, unit), "unsupported federated codec family")
    need("numeric_contract" not in plan, "numeric_contract requires a native encoder")


def encode_hosts(docs, fleet, unit, *, plan=None):
    """The hosts of one unit, in inventory order. An added host also needs a pinned ``host_evidence.v1`` for exactly this image and wheel.

    Only the Sparks have measured dense and head rates."""
    from .fleet_defaults import BUILTIN_FLEET

    policy, found = docs["pins"]["fleet"], []
    images, host_pins = producer_images(docs["runtime"]), producer_host_pins(docs["pins"])
    for h in fleet.hosts:
        if not h.gpus or not _may(policy, h.host, "encode", unit["kind"], admission_span(unit)):
            continue
        kind = policy[h.host]["kind"]
        if kind != "spark" and uses_mxl1(plan or docs.get("encode", {}), unit):
            continue
        if h.host in BUILTIN_FLEET:
            ok = unit["kind"] == "experts" or kind == "spark"
        else:
            ok = h.refusal("encode", image=images[kind], kernel=host_pins[kind]["wheel_sha256"], device_bytes=7_689 << 20) is None
        found += [h.host] * ok
    return tuple(found)


# ---- the encode plan -----------------------------------------------------------------------------------------------------


def encode_plan(spec):
    """Do not let a worker expand a different box or interpret an unknown codec as URTQ1."""
    unit, plan = spec["unit"], spec.get("plan_doc")
    pinned = "plan_doc" not in spec and "plan" in spec
    if pinned:
        plan, _ = load_dsv41_json(**_file_pin(spec["plan"], "encode plan"))
        entry = next((u for u in plan["units"] if u["id"] == unit["id"]), None)
        need(codec.encoded(entry) == codec.encoded(unit) and spec_allows_v11(spec) == plan_allows_v11(plan), "another encode plan")
    need(isinstance(plan, dict), "missing encode plan")
    check_families(plan)
    need(spec.get("mxl1", False) is ("codec_family" in plan), "codec family and MXL1 worker differ")
    if not is_sparse_plan(plan):
        need("expert_ids" not in unit and "selective_manifest" not in spec, "explicit expert IDs require a pinned sparse plan")
        return plan
    need(spec.get("allow_v11", False) is plan_allows_v11(plan), "sparse rate capability differs from plan")
    if pinned:
        if "waves" in plan or "manifest_sha256" in unit or "codec_family" in plan:
            check_sparse_plan(plan, plan)
            need(spec.get("source_tensors_sha256") == plan["source_tensors_sha256"], "another sparse source")
        if "selective_manifest" not in spec:
            return plan
    if unit["kind"] == "experts":
        from . import pqx_dsv41_sparse as sparse
        ref = _file_pin(spec.get("selective_manifest"), "selective manifest")
        if "expert_rates" in unit:
            need(codec.encoded(unit) == codec.encoded(sparse.pinned_winner_unit(ref, unit["id"], spec["source_tensors_sha256"])) and "seed" not in unit,
                 "work unit differs from the selective manifest")
            return plan
        batch = sparse.pinned_rate_batch(ref, unit["id"], allow_v11=plan_allows_v11(plan), plan=plan)
        need(is_digest(spec.get("source_tensors_sha256")) and unit.get("source_tensors_sha256") == spec["source_tensors_sha256"],
             "another sparse source")
        jobs = batch["jobs"]
        expected = dict(id=batch["unit_id"], kind="experts", layer=jobs[0]["layer"],
                        expert_ids=sorted({j["expert"] for j in jobs}), rates=sorted({sparse.rate(j["rate_q256"]) for j in jobs}),
                        manifest_sha256=batch["manifest_sha256"], source_tensors_sha256=spec["source_tensors_sha256"],
                        predicted_seconds=batch["predicted_seconds"])
        need(codec.encoded(unit) == codec.encoded(expected), "work unit differs from the selective manifest")
    return plan


def pilots(plan, *, routed_only=False, units=None):
    """Use full-menu panels. MXL1 needs a whole expert for each live rate."""
    first = {}
    pool_units = plan["units"] if units is None else units
    for u in pool_units:
        if routed_only:
            if u["kind"] == "experts" and u["layer"] in plan["depth_layers"]:
                first.setdefault((u["layer"], "experts"), u["id"])
        elif u["layer"] in (-1, *plan["depth_layers"]):
            first.setdefault((u["layer"], u["kind"]), u["id"])
    want = {(l, "experts") for l in plan["depth_layers"]} if routed_only else {(-1, "head"), *((l, k) for l in plan["depth_layers"] for k in ("dense", "experts"))}
    need(set(first) == want, "the plan has no required pilot units for each depth layer")
    if is_sparse_plan(plan) or "codec_family" in plan:
        menu = plan["menus"]["routed"]
        for layer in plan["depth_layers"]:
            full = [u for u in pool_units if u["layer"] == layer and u["kind"] == "experts" and u.get("rates", menu) == menu]
            need(full, f"layer {layer}: no pilot covers all planned routed rates")
            slots = 0
            for i, unit in enumerate(sorted(full, key=lambda u: -len(expert_ids(u)))):
                first[layer, "experts" if not i else unit["id"]] = unit["id"]
                slots += (1 if "codec_family" in plan else 3) * len(expert_ids(unit))
                if slots >= len(menu):
                    break
            need(slots >= len(menu), f"layer {layer}: too few full-menu expert slots to cover all routed rates")
    return first


# ---- the bytes of one unit -----------------------------------------------------------------------------------------------


def producer_pilots(plan, eligible, first, *, units=None):
    """Use the largest eligible span. Prefer distinct depth pilots and reuse the unit as a probe if needed."""
    candidates, selected = {}, {}
    for unit in (plan["units"] if units is None else units):
        name = unit["id"]
        for host in eligible[name]:
            candidates.setdefault((host, unit["kind"]), []).append(unit)
    for (host, kind), choices in sorted(candidates.items()):
        def priority(u):
            lo, hi = admission_span(u) or (0, 0)
            return hi - lo, u["id"] in first, u["id"] not in selected

        unit = max(choices, key=priority)
        name = unit["id"]
        if name in selected:
            name = f"pilot-{host}-{name}"
        selected[name] = host, unit
    return selected


def reasons(guard, rate, base):
    """The reasons of the base guard, made again from the errors of the record. ``None`` is an infinite error."""
    rel, worst = (math.inf if guard[k] is None else guard[k] for k in ("rel_frob", "max_row_rel_frob"))
    if guard["rel_frob"] is None and guard["reasons"] == ["nonfinite_render"]:
        return ["nonfinite_render"]
    excess = math.sqrt(max(0.0, rel * rel - 4.0 ** -rate)) if rate < 2 else rel
    return [name for name, hit in (("dead_row_leak", guard["max_row_rel_frob"] is None), ("rel_frob", excess > base["rel_frob"]),
                                   ("max_row_rel_frob", worst > base["row_rel_frob"] and excess > base["row_min_rel_frob"])) if hit]


def fisher_label(leaf):
    return "exact completion diagonal" if leaf == "head" else "completion-masked Rademacher estimate"


def check_rows(name, rows, head, guard, *, allow_v11=False, plan=None, numeric_contract=None):
    """Each row has exactly its tensors, of the shapes and types of its rate, and no tensor is left. Its verdict follows from its record."""
    own = []
    for r in rows:
        mine = {k: f"{r['leaf']}|{r['format']}.{k}" for k in cell_planes(r["format"])}
        own += mine.values()
        g, where = r["guard"], f"{name}: {r['leaf']} {r['rate']}"
        codec = plan if plan and ".experts." in r["leaf"] else {}
        need(set(mine.values()) <= set(head) and r["format"] == routed_format(codec, r["rate"], allow_v11=allow_v11), f"{where}: tensors")
        layout = cell_layout(r, {k: head[v] for k, v in mine.items()}, allow_v11=allow_v11)
        need((r["wire_bytes"], r["resident_bytes"]) == (layout.disk_bytes, layout.resident_bytes), f"{where}: bytes")
        if ".ffn.experts." in r["leaf"]:
            valid = "price" in r and valid_routed_price(r, numeric_contract=numeric_contract)
        else:
            valid = ("numeric_contract" not in r and "price_sha256" not in r
                     and r.get("unit_price") is False and r.get("price") == fisher_label(r["leaf"]))
        need(valid, f"{where}: wrong price policy")
        need(r["guard_version"] == guard["version"] and set(g) == {"rel_frob", "max_row_rel_frob", "reasons"} and type(r["admitted"]) is bool
             and r["rejected"] == rejections(r["proxy_error"], g, guard["max_row_rel_frob"]) and g["reasons"] == reasons(g, r["rate"], guard["base"]) and r["admitted"] == (not r["rejected"]), f"{where}: guard")
    need(len(own) == len(set(own)) and set(own) == set(head), f"{name}: a tensor without a row, or two rows for one tensor")


def check_unit(doc):
    budget = doc["budget"]
    check_memory(doc, budget)
    process = doc["rss_bytes"] + (doc["gpu_envelope_bytes"] if budget["unified"] else 0)
    need(doc["peak_bytes"] == process and 0 < doc["wall_s"] <= SOFT_S, f"{doc['unit']['id']}: invalid process peak or duration")


def _without_rate(cells):
    return sorted({x for x, _, _ in cells} - {x for x, _, ok in cells if ok})


def check_unit_files(here, unit, plan, guard, digests, bind, *, rows=None, preload=False, allow_v11=False):
    """``{files, markers, cells}`` of the output of one encode job. Its worker read each file again after the write, and compared the tensor
    digest. This reads each marker and header. Parity and B2 hash the payload that they use."""
    have = {str(p.relative_to(here)) for p in here.rglob("*") if p.is_file()} - {"unit.json", "COMPLETE.json"}
    out, want = dict(files={}, markers={}, cells=[]), cells(unit, plan)
    v11 = bool(allow_v11 or plan_allows_v11(plan))
    unit_prices, inputs = set(), RoutedInputs()
    for name in sorted(n for n in have if n.endswith(".json")):
        (m, out["markers"][name]), file = load_dsv41_json(here / name), name.removesuffix(".json") + ".safetensors"
        need(m["bind"] == bind and m["guard"] == guard and m["digests"] == digests and set(m["files"]) == {file} <= have and is_digest(m["files"][file]["tensors_sha256"]), f"{unit['id']}/{name}: another job, guard, checkpoint or file")
        head = dsv41_header(here / file, m["files"][file]["tensors_sha256"] if preload else None)
        need(sum(b - a for a, b in (h["data_offsets"] for h in head.values())) == m["files"][file]["bytes"], f"{unit['id']}/{file}: payload bytes")
        check_rows(name, m["rows"], head, guard, allow_v11=v11, plan=plan, numeric_contract=plan.get("numeric_contract"))
        if "expert_ids" in unit:
            from .pqx_dsv41_sparse import expert_file
            need(len(m["rows"]) == 3 and all(expert_file(r["leaf"], r["rate"]) == file for r in m["rows"]),
                 f"{file}: expected one expert and rate")
        for r in m["rows"]:
            leaf = r["leaf"]
            if r["unit_price"]:
                unit_prices.add(leaf)
            if "numeric_contract" in r:
                need(inputs.consistent(r), f"{leaf}: inconsistent encoder inputs")
        out["files"][file] = m["files"][file]
        if rows is not None:
            rows[file] = m["rows"]
        out["cells"] += [[r["leaf"], r["rate"], r["admitted"]] for r in m["rows"]]
    need(have == set(out["files"]) | set(out["markers"]), f"{unit['id']}: foreign files {sorted(have ^ (set(out['files']) | set(out['markers'])))[:4]}")
    out["cells"].sort()
    seen = [(x, r) for x, r, _ in out["cells"]]
    need(len(seen) == len(want) and set(seen) == want, f"{unit['id']}: {len(seen)} cells, the plan has {len(want)}")
    lost = _without_rate(out["cells"])
    need(not lost or (is_sparse_plan(plan) and "expert_ids" in unit), f"{unit['id']}: leaves without an admitted rate: {lost[:4]}. The reader of the pool refuses a native fallback, because it has no B2")
    out["unit_price_leaves"] = sorted(unit_prices)
    return out


# ---- live parity and the depth gate --------------------------------------------------------------------------------------


def check_live(name, doc, cell_list, limits, *, head=False, routed_only=False, sparse=False, families=None, rates=None):
    """The live plans ran for each leaf of ``cell_list``, which comes from the accepted units and never from the receipt.

    A layer needs a dense measurement and a MoE measurement (or MoE only when ``routed_only`` is set for a delta parity job).
    All errors are finite and within ``limits``, and no plan holds another number of bytes."""
    (rates, lost), linear, moe = picked(cell_list, sparse=sparse, families=families, rates=rates), doc["live"]["linear"], doc["live"]["moe"]
    need(doc.get("codec_family") == families, f"{name}: another parity codec family")
    need(not lost and doc["native_fallback"] == [], f"{name}: a native fallback that the plan does not have: {lost or doc['native_fallback']}")
    if families:
        need(doc.get("accounting_scope") == PILOT_SCOPE, f"{name}: invalid standalone accounting scope")
    alone = {x: r for x, r in rates.items() if ".experts." not in x}
    routed = {x.rpartition(".")[0] for x in rates if ".experts." in x}
    if routed_only:
        need(not head and not alone and routed and doc["rates"] == rates and linear == {} and isinstance(moe, dict) and bool(moe),
             f"{name}: routed-only parity requires MoE leaves and no dense leaves")
    else:
        need(rates and doc["rates"] == rates and linear and {x: r["rate"] for x, r in linear.items()} == alone, f"{name}: the live plans are not those of each dense leaf")
        need(head == (not routed) and (moe is None if head else isinstance(moe, dict) and bool(moe)), f"{name}: a layer needs a live MoE measurement, and the head has none")
    errors = [(x, k, r.get(k)) for x, r in linear.items() for k in ("rel_m1", "rel_m32")]
    if not head:
        expected = sorted({r for x, r in rates.items() if ".experts." in x})
        need(type(moe.get("experts")) is int and moe["experts"] == len(routed) > 0 and moe.get("rates") == expected
             and all(type(r) in (int, float) for r in moe["rates"]), f"{name}: the live MoE plan does not have each expert")
        if families:
            from .urtq_names import MXL1_RATES
            need({int(q) / 256 for q in families} == set(expected), f"{name}: incomplete planned routed rates")
            required = [[m, b, r, p] for m in (6, 64) for b in MIXED_BOUNDARIES for r in expected for p in ("w1", "w2", "w3")]
            need(moe.get("completed") == required, f"{name}: incomplete MoE calls by shape, boundary, rate and projection")
            need(doc.get("mxl1_b2_rates") == list(MXL1_RATES), f"{name}: incomplete MXL1 B2 bit parity")
        for m in ("m6", "m64"):
            row = check.mapping(moe.get(m), where=f"{name}: moe {m}")
            errors.extend((f"moe {m}", k, row.get(k)) for k in ("rel_post_down", "rel_teacher_pre_down"))
    bad = [(x, k, v) for x, k, v in errors if type(v) not in (int, float) or not 0 <= v <= limits[k]]
    need(errors and not bad, f"{name}: live errors over the limits: {bad[:4]}")
    deltas = [r["resident_delta"] for r in linear.values()] + ([] if head else [moe.get("resident_delta")])
    need(doc["resident_delta_bytes"] == deltas and all(type(x) is int and x == 0 for x in [*deltas, *doc["resident_delta_bytes"]]), f"{name}: resident delta {doc['resident_delta_bytes']}")


def check_parity(name, doc, spec, units):
    """One parity receipt against the units that the DAG accepted: this layer, this family, the pinned runtime and each cell."""
    env, kind = doc["env"], spec["family"]
    host = spec["policy"].get(env["WSC_HOST"], {})
    need(host.get("kind") == kind and "parity" in host["stages"] and [env["WSC_IMAGE_ID"], env["WSC_WHEEL_SHA"]] == [spec["hosts"][kind][k] for k in ("image_id", "wheel_sha256")], f"{name}: judged on another host, image or wheel {env}")
    check_memory(doc, doc["budget"])
    for unit in units.values():
        check_unit(unit)
    listed = sorted(c for u in units.values() for c in u["cells"])
    need(doc["schema"] == "dsv41.parity.v6" and doc["layer"] == spec["layer"] and doc["guard"] == spec["guard"] and doc["units"] == {n: digest(u) for n, u in units.items()}
         and doc["cell_list"] == listed and doc["stored_guard_checked"] == sum(ok for *_, ok in listed), f"{name}: parity of another layer, guard or unit, or not of each cell")
    routed_only = bool(spec.get("routed_only"))
    kinds = {("head" if x == "head" else "experts" if ".experts." in x else "dense") for x, *_ in listed}
    if routed_only:
        need(kinds == {"experts"}, f"{name}: routed-only parity needs only expert units")
    else:
        need(kinds == ({"head"} if spec["layer"] == -1 else {"dense", "experts"}), f"{name}: needs a dense and an expert unit")
    check_live(name, doc, listed, spec["limits"], head=spec["layer"] == -1, routed_only=routed_only,
               sparse=any("expert_ids" in u["unit"] for u in units.values()), families=spec.get("plan_doc", {}).get("codec_family"), rates=spec.get("rates"))
    return doc


def _units(refs):
    """``{unit: its accepted record}`` of the pinned unit records."""
    return {n: load_dsv41_json(ref["path"], ref["sha256"])[0] for n, ref in refs.items()}


def l2_inputs(evidence, capture, refs, units):
    """Bind each Fisher cell to its accepted file and the complete dense Gram population."""
    _, parts = open_capture(capture["root"], capture["sha256"], kept=capture["kept"])
    grams = {n: d["files"]["layer_02/dense.safetensors"]["tensors_sha256"]
             for n, d in parts.items() if d["kind"] == "block"}
    cells = {}
    for name, unit in units.items():
        need(is_digest(evidence.get("code_sha256")) and evidence["code_sha256"] == unit["code_sha256"],
             "paired L2 encoder differs from the pilot")
        if unit["unit"]["kind"] != "dense":
            continue
        for marker, sha in unit["markers"].items():
            m, _ = load_dsv41_json(Path(refs[name]["path"]).parent / marker, sha)
            need(codec.encoded(evidence.get("guard")) == codec.encoded(m["guard"]), "paired L2 guard differs from the pilot")
            file = marker.removesuffix(".json") + ".safetensors"
            for row in m["rows"]:
                cells[row["leaf"], row["rate"]] = row["admitted"], unit["files"][file]["tensors_sha256"]
    return cells, digest(grams)


def check_paired_l2(pairs, menus, cells, grams_sha256):
    """Compare token losses on common rates. A Fisher refusal of a usable unit rate holds either group immediately."""
    unit_cells = {}
    expected, losses = set(), {}
    for leaf, internal in L2_LEAVES.items():
        rates = menu_of(internal, menus)
        need(rates and len(set(rates)) == len(rates), f"{leaf}: missing or repeated planned rates")
        for rows in L2_GROUPS:
            expected.update((leaf, rows, rate) for rate in rates)
            losses[leaf, rows] = Fraction()
    need(isinstance(pairs, list), "missing paired L2 results")
    for pair in pairs:
        check.mapping(pair, where="L2 pair")
        leaf, rate = pair.get("leaf"), pair.get("rate")
        f, u = (check.mapping(pair.get(k), where=f"L2 {k}") for k in ("fisher", "unit"))
        for arm in (f, u):
            rows, seeds, loss = arm.get("rows"), arm.get("probe_seeds"), arm.get("token_loss")
            need(isinstance(rows, list) and all(type(i) is int for i in rows) and tuple(rows) in L2_GROUPS
                 and isinstance(seeds, list) and seeds and all(type(s) is int and s >= 0 for s in seeds) and len(set(seeds)) == len(seeds)
                 and is_digest(arm.get("tensors_sha256")) and arm.get("grams_sha256") == grams_sha256, f"{leaf}: invalid L2 provenance")
            need(type(arm.get("admitted")) is bool and type(loss) in (int, float) and 0 <= loss < math.inf, f"{leaf}: invalid L2 admission or loss")
        need(all(f[k] == u[k] for k in ("grams_sha256", "rows", "probe_seeds")), f"{leaf}: mismatched L2 pair")
        span = tuple(f["rows"])
        need(type(leaf) is str and type(rate) in (int, float) and (leaf, span, rate) in expected, f"{leaf}: repeated or unplanned L2 cell")
        expected.remove((leaf, span, rate))
        need(f["admitted"] or not u["admitted"], f"{leaf}: Fisher lost unit rate {rate} on {span}")
        key = L2_LEAVES[leaf], rate
        need((f["admitted"], f["tensors_sha256"]) == cells.get(key), f"{leaf}: Fisher cell differs from the pilot")
        cell = u["admitted"], u["tensors_sha256"]
        need(unit_cells.setdefault(key, cell) == cell, f"{leaf}: conflicting unit cell across L2 groups")
        if u["admitted"]:
            losses[leaf, span] += Fraction(f["token_loss"]) - Fraction(u["token_loss"])
    need(not expected, f"missing L2 pairs: {sorted(expected)[:4]}")
    for leaf in L2_LEAVES:
        need(not all(losses[leaf, rows] > 0 for rows in L2_GROUPS), f"{leaf}: higher Fisher token loss on both row groups")


def paired_plan_matches(plan, plan_sha, paired_sha):
    """The dense L2 pilots belong to the original panel. Only routed cells can follow it."""
    if paired_sha == plan_sha:
        return True
    if not is_sparse_plan(plan) or len(plan["waves"]) < 2:
        return False
    from .pqx_dsv41_sparse import rebuild_sparse_plan
    return any(paired_sha == bytes_sha256hex(encode_dsv41_json(rebuild_sparse_plan(plan, plan["waves"][:i])))
               for i in range(1, len(plan["waves"])))


def parity_families(plan, layer):
    return ("spark",) if plan.get("codec_family") and int(layer) >= 0 else FAMILIES


def check_depth(spec):
    """E-C: judge each parity receipt again, on each family, before the fan-out."""
    routed_only = bool(spec.get("routed_only"))
    layers = {str(l) for l in (spec["depth_layers"] if routed_only else (*spec["depth_layers"], -1))}
    need(set(spec["parity"]) == layers and all(
        "spark" in by and set(by) == set(parity_families(by["spark"]["spec"].get("plan_doc", {}), layer))
        for layer, by in spec["parity"].items()),
        f"the depth gate needs a parity receipt of the layers {sorted(layers)} on each required family")
    need(is_digest(spec["plan"].get("sha256")) and is_digest(spec["capture"].get("sha256")), "missing depth plan or capture digest")
    plan, plan_sha = load_dsv41_json(spec["plan"]["path"], spec["plan"]["sha256"])
    need(plan["depth_layers"] == spec["depth_layers"], "another depth plan")
    check_depth_layers(plan["layers"], plan["depth_layers"])
    if is_sparse_plan(plan) or "codec_family" in plan:
        _check_pool_plan(plan, plan)
        by_id = {u["id"]: u for u in plan["units"]}
        pilot_ids = pilots(plan)
    worst, l2, live_moe_rates = {}, None, {f: set() for f in FAMILIES}
    for layer, by in spec["parity"].items():
        refs = by["spark"]["spec"]["units"]
        need(all(refs == item["spec"]["units"] and item["spec"].get("plan_doc", {}).get("codec_family") == plan.get("codec_family") for item in by.values()), f"{layer}: families used different units")
        units = _units(refs)
        if is_sparse_plan(plan) or "codec_family" in plan:
            need(set(units) == {i for (l, _), i in pilot_ids.items() if l == int(layer)}
                 and all(u["unit"] == by_id[n] and u["code_sha256"] == spec["code_sha256"]
                         and {(x, r) for x, r, _ in u["cells"]} == cells(by_id[n], plan) for n, u in units.items()),
                 f"{layer}: parity units differ from the sparse depth plan")
        need(all(u["capture"]["sha256"] == spec["capture"]["sha256"] and u["unit"]["layer"] == int(layer) for u in units.values()),
             f"{layer}: another capture or layer")
        if layer == "2":
            l2 = refs, units
        for family, item in by.items():
            doc, _ = load_dsv41_json(item["parity"]["path"], item["parity"]["sha256"])
            need(item["spec"]["layer"] == int(layer) and item["spec"]["family"] == family, "a parity receipt under another layer or family")
            check_parity(f"depth parity of layer {layer} on {family}", doc, item["spec"], units)
            if isinstance(doc["live"].get("moe"), dict):
                live_moe_rates[family].update(doc["live"]["moe"].get("rates", ()))
                if is_sparse_plan(plan) or "codec_family" in plan:
                    missing = sorted(set(plan["menus"]["routed"]) - set(doc["live"]["moe"]["rates"]))
                    need(not missing, f"depth parity on {family} layer {layer} missed planned routed rates {missing}")
            for row in (*doc["live"]["linear"].values(), *(doc["live"]["moe"] or {}).values()):
                for k in spec["limits"].keys() & (row.keys() if isinstance(row, dict) else ()):
                    worst[k] = max(worst.get(k, 0.0), row[k])
    proofs = {}
    for name, item in spec["producers"].items():
        unit, = _units({name: item["unit"]}).values()
        need(unit["host"] == item["host"] and unit["unit"] == item["work"] and unit["code_sha256"] == spec["code_sha256"]
             and unit["capture"] == spec["capture"] and unit["job"]["exit"] == 0, f"{name}: invalid producer pilot")
        check_unit(unit)
        proofs[name] = item["unit"]
    planned = {r for u in delta_units(plan) for r in u["rates"]} if routed_only else set(plan["menus"]["routed"])
    for family in parity_families(plan, 0):
        missing_rates = sorted(planned - live_moe_rates[family])
        need(not missing_rates, f"depth parity on {family} did not exercise planned {'delta ' if routed_only else ''}rates {missing_rates}")
    if routed_only:
        need(is_delta_plan(plan), "routed-only depth gate requires a dsv41.dag.v5 delta plan")
        base_depth = spec.get("base_depth")
        base_pool = spec.get("base_pool")
        need(isinstance(base_depth, dict) and is_digest(base_depth.get("sha256")) and base_depth.get("path"),
             "routed-only depth gate requires a pinned base_depth receipt")
        need(isinstance(base_pool, dict) and "pool" in base_pool and "plan" in base_pool,
             "routed-only depth gate requires a pinned base_pool")
        base_doc, base_depth_sha = load_dsv41_json(base_depth["path"], base_depth["sha256"])
        need(isinstance(base_doc, dict) and base_doc.get("schema") == "dsv41.depth.v4" and base_doc.get("verdict") == "PASS"
             and base_doc.get("capture_manifest_sha256") == spec["capture"]["sha256"]
             and base_doc.get("plan_sha256") == plan["base_plan_sha256"],
             "base_depth receipt does not match base plan or capture")
        base_manifest, base_manifest_sha = load_dsv41_json(_pool_file(base_pool["pool"]["path"]), base_pool["pool"]["sha256"])
        need(base_manifest_sha == plan["base_pool_manifest_sha256"]
             and base_manifest["bound"]["depth_receipt_sha256"] == base_depth_sha
             and base_manifest["bound"]["plan_sha256"] == plan["base_plan_sha256"],
             "base_pool manifest does not bind the pinned base_depth receipt")
        return dict(schema="dsv41.depth.v5", verdict="PASS", routed_only=True, base_depth=base_depth,
                    base_plan_sha256=plan["base_plan_sha256"], base_pool_manifest_sha256=base_manifest_sha,
                    producers=proofs, limits=spec["limits"], largest=worst, plan_sha256=plan_sha,
                    capture_manifest_sha256=spec["capture"]["sha256"],
                    parity={l: {f: i["parity"] for f, i in v.items()} for l, v in spec["parity"].items()})
    paired = spec.get("paired_l2")
    if "2" in layers or spec.get("require_paired_l2") or paired is not None:
        need(l2 and isinstance(paired, dict) and is_digest(paired.get("sha256")) and paired.get("path"), "need L2 pilots and pinned paired L2 evidence")
        try:
            evidence, _ = load_dsv41_json(paired["path"], paired["sha256"])
        except OSError as exc:
            raise ValueError("cannot read paired L2 evidence") from exc
        need(isinstance(evidence, dict) and evidence.get("schema") == "dsv41.paired_l2.v1" and evidence.get("draw_role") == "encode"
             and paired_plan_matches(plan, plan_sha, evidence.get("plan_sha256"))
             and evidence.get("capture_manifest_sha256") == spec["capture"]["sha256"],
             "paired L2 evidence needs this encode draw, plan and capture")
        check_paired_l2(evidence.get("pairs"), plan["menus"], *l2_inputs(evidence, spec["capture"], *l2))
    proof = _b2_parity_proof(plan)
    return dict(schema="dsv41.depth.v4", verdict="PASS", **proof, producers=proofs, limits=spec["limits"], largest=worst, plan_sha256=plan_sha, capture_manifest_sha256=spec["capture"]["sha256"], paired_l2=paired,
                parity={l: {f: i["parity"] for f, i in v.items()} for l, v in spec["parity"].items()})


def check_winner_depth(spec):
    """Judge each live pilot of the winners again, before the other new units start. The dense units passed their own depth gate in the prior seed."""
    from .pqx_dsv41_probe_select import pilot_passes, read_prior_seed
    from .pqx_dsv41_sparse import seed_record

    plan, plan_sha = load_dsv41_json(**spec["plan"])
    units, pilots, worst = {u["id"]: u for u in plan["units"]}, pilot_passes(plan, spec["refine_b2"]), {}
    seed, seed_sha = read_prior_seed(spec["prior_seed"], spec["capture"]["sha256"])
    need(spec["parity"].keys() == {f"{n}-{family}" for n, x in pilots.items() for family in x.hosts}, "the depth gate needs each live pilot on each family")

    def accepted(name, pin):
        if "seed" in units[name]:
            need(pin == units[name]["seed"], f"{name}: another seeded unit")
            r = seed_record(units[name], seed["code_sha256"], spec["capture"]["sha256"])
            check_unit(r)
            return r
        r, _ = load_dsv41_json(**pin)
        need(r["unit"] == units[name] and r["code_sha256"] == spec["code_sha256"] and r["capture"] == spec["capture"] and r["job"]["exit"] == 0, f"{name}: another pilot unit")
        check_unit(r)
        return r

    for label, item in spec["parity"].items():
        pilot, _, family = label.rpartition("-")
        (run, request), (doc, _) = (pilots[pilot], item["spec"]), load_dsv41_json(**item["parity"])
        name = run.unit["id"]
        need(request["units"].keys() == {name} and request["family"] == family and request["layer"] == run.unit["layer"] and request["routed_only"] is True
             and request["plan_doc"].get("codec_family") == run.families and request["rates"] == run.rates, f"{label}: another parity request")
        check_parity(f"parity of {label}", doc, request, {name: accepted(name, request["units"][name])})
        need(doc["live"]["moe"]["rates"] == run.rates, f"{label}: the guard took a rate from the live pilot")
        for row in doc["live"]["moe"].values():
            for k in spec["limits"].keys() & (row.keys() if isinstance(row, dict) else ()):
                worst[k] = max(worst.get(k, 0.0), row[k])
    for name, item in spec["producers"].items():
        need(accepted(item["work"], item["unit"])["host"] == item["host"], f"{name}: another producer")
    return dict(
        schema="dsv41.depth.v6", verdict="PASS", **(_b2_parity_proof(plan) if any(x.families for x in pilots.values()) else {}), plan_sha256=plan_sha, capture_manifest_sha256=spec["capture"]["sha256"],
        code_sha256=spec["code_sha256"], limits=spec["limits"], largest=worst, producers=spec["producers"], parity={k: v["parity"] for k, v in spec["parity"].items()},
        prior_seed_sha256=seed_sha)


def _b2_parity_proof(plan):
    if "codec_family" not in plan:
        return {}
    from .urtq_names import MXL1_RATES
    return dict(mxl1_b2=dict(rates=list(MXL1_RATES), writer_sha256=writer_sha256(plan=plan)))


def depth_gate(spec, output):
    write_dsv41_json(output / "depth_gate.json", check_depth(spec))


# ---- the sealed pool -----------------------------------------------------------------------------------------------------


def _prior_seed(spec):
    """What a pool records of its pinned prior seed: the manifest, and the encoder identities that it allows."""
    from .pqx_dsv41_probe_select import read_prior_seed

    doc, sha = read_prior_seed(spec["prior_seed"], spec["capture"]["sha256"])
    return dict(manifest_sha256=sha, code_sha256=doc["code_sha256"])


def _producer_fleet(spec):
    """The numerical family of each pinned host. The reader of a pool compares price digests only inside one family."""
    return dict(fleet={h: v["kind"] for h, v in spec["pins"]["fleet"].items()}) if "fleet" in spec["pins"] else {}


def _seed_part(unit, plan, codes, capture_sha256):
    """The record of a seeded unit, cut to the cells that the plan takes from it. The seal then reads and hashes each of its files as for a new unit."""
    from .pqx_dsv41_sparse import expert_file, seed_record

    r = seed_record(unit, codes, capture_sha256)
    want = cells(unit, plan)
    held = [c for c in r["cells"] if (c[0], c[1]) in want]
    need({(x, q) for x, q, _ in held} == want and (unit["kind"] != "experts" or all(ok for *_, ok in held)), f"{unit['id']}: the prior seed has no admitted cell for each winner")
    files = {expert_file(x, q) for x, q in want} if unit["kind"] == "experts" else set(r["files"])
    names = {x for x, _ in want}
    return dict(r, cells=held, files={f: r["files"][f] for f in files}, markers={m: v for m, v in r["markers"].items() if m.removesuffix(".json") + ".safetensors" in files},
                unit_price_leaves=[x for x in r["unit_price_leaves"] if x in names])


def seal_pool(spec, output):
    """Link the files of each accepted unit into one pool directory, and bind each marker to the whole campaign. No payload byte is copied.

    When ``spec["base_pool"]`` is present, hard-links both the immutable base pool units and the newly accepted delta units into one merged
    pool directory with explicit ``base_pool`` provenance and per-unit ``code_sha256`` without modifying any byte of the base pool.

    The form is the one that ``pqx_b2_pool.read_pool`` reads: ``POOL_MANIFEST.json``, then ``UNIT/COMPLETE.json``, markers and tensor files."""
    from .io_engine import ordered_thread_map

    def unit_origin(record):
        if record.get("schema") == "dsv41.federated_unit.v2" or (
                record.get("schema") == "dsv41.pool_unit.v2" and "verified" in record):
            return dict(verified=record["verified"], candidate_receipts=record["candidate_receipts"])
        origin = {k: record[k] for k in ("host", "job", "peak_bytes", "wall_s")}
        if "candidate_receipts" in record:
            origin["candidate_receipts"] = record["candidate_receipts"]
        return origin

    plan, _ = load_dsv41_json(spec["plan"]["path"], spec["plan"]["sha256"])
    base_spec = spec.get("base_pool")
    if base_spec is None:
        seeded = {u["id"]: u for u in plan["units"] if "seed" in u}
        need(set(spec["units"]) == {u["id"] for u in plan["units"]} - seeded.keys(), "the pool needs each unit of the plan")
        records, seed = _units(spec["units"]), None
        schema, metadata = "dsv41.pool_manifest.v1", {}
        if is_sparse_plan(plan):
            from . import pqx_dsv41_sparse as sparse
            _check_pool_plan(plan, plan)
            need(bytes_sha256hex(encode_dsv41_json(plan)) == spec["plan"]["sha256"], "noncanonical sparse plan")
            for u in plan["units"]:
                if "seed" in u:
                    continue
                r = records[u["id"]]
                need(r["unit"] == u and r["bind"]["unit"] == u["id"]
                     and r["capture"]["sha256"] == spec["capture"]["sha256"]
                     and {(x, q) for x, q, _ in r["cells"]} == cells(u, plan), f"{u['id']}: foreign sparse unit")
            schema = sparse.MANIFEST
            metadata = dict(plan=plan) if is_probe_plan(plan) else dict(plan=plan, anchor_candidates=sparse.anchor_candidates(plan))
            if seeded:
                seed = metadata["prior_seed"] = _prior_seed(spec)
            metadata |= _producer_fleet(spec)
            native = {}
            if sparse.has_native(plan):
                metadata["native_source"] = spec.get("native_source")
                native = native_shapes(plan, metadata["native_source"], spec["pins"]["source"]["index_sha256"])
        if "codec_family" in plan:
            depth, _ = load_dsv41_json(spec["depth"]["path"], spec["depth"]["sha256"])
            proof = _b2_parity_proof(plan)
            need(depth.get("verdict") == "PASS" and depth.get("plan_sha256") == spec["plan"]["sha256"]
                 and depth.get("capture_manifest_sha256") == spec["capture"]["sha256"]
                 and (depth.get("mxl1_b2") == proof["mxl1_b2"] or is_probe_plan(plan) and "mxl1_b2" not in depth), "missing MXL1 depth parity for this B2 writer")
            metadata.update(proof if "mxl1_b2" in depth else {})
        code = {r["code_sha256"] for r in records.values()} or {spec["code_sha256"]}  # The prior seed can hold every winner.
        need(len(code) == 1 and all(map(is_digest, code)), f"the units have {len(code)} versions of the encoder code")
        if is_sparse_plan(plan):
            need(spec["code_sha256"] in code, "foreign sparse encoder identity")
            by_id = {u["id"]: u for u in plan["units"]}
            records |= {n: _seed_part(u, plan, seed["code_sha256"], spec["capture"]["sha256"]) for n, u in seeded.items()}
            foreign = {r["host"] for r in records.values() if "host" in r} - metadata["fleet"].keys() if "fleet" in metadata else ()
            need(not foreign, f"the pinned fleet has no producer {sorted(foreign)}")
        pool = output / "pool"
        pool.mkdir(parents=True)
        bound = dict(manifest_sha256=code.pop(), capture_manifest_sha256=spec["capture"]["sha256"], plan_sha256=spec["plan"]["sha256"], depth_receipt_sha256=spec["depth"]["sha256"], generation_id=spec["generation_id"], pool=str(pool))
        if seed:
            bound[SEED_CODE] = digest(seed["code_sha256"])
        pins = spec["units"] | {n: u["seed"] for n, u in seeded.items()}

        def seal(item):
            name, r = item
            here, source, bind, markers = pool / name, Path(pins[name]["path"]).parent, bound | dict(unit=name, claim=r["bind"]["claim"]), {}
            for file in r["files"]:
                (here / file).parent.mkdir(parents=True, exist_ok=True)
                os.link(source / file, here / file)
            for marker, sha in r["markers"].items():
                m, _ = load_dsv41_json(source / marker, sha)
                if is_sparse_plan(plan):
                    need(m["bind"] == r["bind"] and all(row["leaf"] not in native or native[row["leaf"]] == row["shape"]
                                                         for row in m["rows"]), f"{name}: foreign marker or native MXFP4 shape")
                raw = encode_dsv41_json(m | dict(bind=bind))
                (here / marker).write_bytes(raw)
                markers[marker] = bytes_sha256hex(raw)
            origin = unit_origin(r)
            if is_sparse_plan(plan):
                stamps = {f: _file_stamp(here / f) for f in r["files"]}
                got = check_unit_files(here, by_id[name], plan, spec["pins"]["guard"], checkpoint(spec["pins"]["source"]),
                                       bind, preload=True)
                need(got["markers"] == markers and all(got[k] == r[k] for k in ("files", "cells", "unit_price_leaves")),
                     f"{name}: sparse payload differs from accepted unit")
                origin.update(payload_stamps=stamps, code_sha256=r["code_sha256"])
            ref = spec.get("fallback_receipts", {}).get(pins[name]["sha256"])
            if ref and "verified" not in origin:
                receipts, _ = load_dsv41_json(ref["path"], ref["sha256"])
                origin["candidate_receipts"] = {f"{v['leaf_id']}|{v['rate_label']}": v for v in receipts}
            raw = encode_dsv41_json(dict(schema="dsv41.pool_unit.v2", bind=bind, **origin, files=r["files"], markers=markers, cells=r["cells"], rejected=sum(not ok for *_, ok in r["cells"]), without_rate=_without_rate(r["cells"]), unit_price_leaves=r["unit_price_leaves"],
                            unit_record_sha256=pins[name]["sha256"]))
            (here / "COMPLETE.json").write_bytes(raw)
            return name, bytes_sha256hex(raw)

        federated = spec.get("fallback_receipts") or any(r.get("schema") == "dsv41.federated_unit.v2" for r in records.values())
        origin = dict(federated_candidate=True) if federated else {}
        if "numeric_contract" in plan:
            need(not federated and plan["numeric_contract"] == ROUTED_ENCODER, "unsupported pool encoder contract")
            origin["numeric_contract"] = plan["numeric_contract"]
        write_dsv41_json(pool / "POOL_MANIFEST.json", dict(schema=schema, bound=bound, native_fallback=[], **metadata, **origin, units=dict(ordered_thread_map(seal, records.items(), max_workers=8))))
        return

    need(is_delta_plan(plan), "merged seal requires a dsv41.dag.v5 delta plan")
    base_manifest_path = _pool_file(base_spec["pool"]["path"])
    base_sha_before = file_sha(base_manifest_path)
    need(base_sha_before == base_spec["pool"]["sha256"] == plan["base_pool_manifest_sha256"],
         "base_pool manifest SHA-256 differs from delta plan")
    base_plan, base_pool = open_pool(dict(
        plan=base_spec["plan"], pool=base_spec["pool"], capture=spec["capture"],
        generation_id=spec["generation_id"], pins=spec["pins"],
    ))
    need(base_spec["plan"]["sha256"] == plan["base_plan_sha256"], "base_pool plan SHA-256 differs from delta plan")
    if "path" in spec["depth"]:
        depth_doc, _ = load_dsv41_json(spec["depth"]["path"], spec["depth"]["sha256"])
        need(depth_doc.get("schema") == "dsv41.depth.v5"
             and depth_doc["base_depth"]["sha256"] == base_pool.bound["depth_receipt_sha256"],
             "merged seal depth receipt does not match base pool depth receipt")
    delta_by_id = {u["id"]: u for u in delta_units(plan)}
    delta_ids = set(delta_by_id)
    base_ids = set(base_pool.units)
    need(base_ids.isdisjoint(delta_ids) and base_ids | delta_ids == {u["id"] for u in plan["units"]},
         "base and delta unit sets do not partition the merged plan")
    need(set(spec["units"]) == delta_ids, "merged seal needs each delta unit of the plan")
    records = _units(spec["units"])
    need(not spec.get("fallback_receipts") and not any(r.get("schema") == "dsv41.federated_unit.v2" for r in records.values()),
         "merged v1.1 seal does not support federated delta units or fallback_receipts")
    delta_codes = {r["code_sha256"] for r in records.values()}
    need(len(delta_codes) == 1, f"delta units have {len(delta_codes)} versions of the encoder code")
    delta_code = delta_codes.pop()
    base_code = base_pool.bound["manifest_sha256"]
    need(is_digest(base_code) and is_digest(delta_code), "invalid base or delta encoder code digest")
    pool = output / "pool"
    pool.mkdir(parents=True)
    bound = dict(
        manifest_sha256=merged_manifest_sha256(base_code, base_pool.sha256, delta_code),
        capture_manifest_sha256=spec["capture"]["sha256"],
        plan_sha256=spec["plan"]["sha256"],
        depth_receipt_sha256=spec["depth"]["sha256"],
        generation_id=spec["generation_id"],
        pool=str(pool),
    )
    base_pool_meta = dict(
        manifest_sha256=base_pool.sha256,
        plan_sha256=plan["base_plan_sha256"],
        code_sha256=base_code,
        delta_code_sha256=delta_code,
        depth_receipt_sha256=base_pool.bound["depth_receipt_sha256"],
    )
    digests = checkpoint(spec["pins"]["source"])
    allow_v11 = plan_allows_v11(plan)

    def seal_base(item):
        name, u = item
        d = base_pool.record(u)
        base_pool.check_files(u, d, preload=True)
        here, source, bind, markers = pool / name, base_pool.root / name, bound | dict(unit=name, claim=d["bind"]["claim"]), {}
        for file in d["files"]:
            (here / file).parent.mkdir(parents=True, exist_ok=True)
            os.link(source / file, here / file)
        for marker, sha in d["markers"].items():
            m, _ = load_dsv41_json(source / marker, sha)
            raw = encode_dsv41_json(m | dict(bind=bind))
            (here / marker).write_bytes(raw)
            markers[marker] = bytes_sha256hex(raw)
        origin = unit_origin(d)
        raw = encode_dsv41_json(dict(
            schema="dsv41.pool_unit.v2", bind=bind, **origin, code_sha256=base_code,
            files=d["files"], markers=markers, cells=d["cells"], rejected=d["rejected"],
            without_rate=d["without_rate"], unit_price_leaves=d["unit_price_leaves"],
            unit_record_sha256=d["unit_record_sha256"],
            source_pool_unit_sha256=base_pool.records[name],
        ))
        (here / "COMPLETE.json").write_bytes(raw)
        return name, bytes_sha256hex(raw)

    def seal_delta(item):
        name, r = item
        here, source, bind, markers = pool / name, Path(spec["units"][name]["path"]).parent, bound | dict(unit=name, claim=r["bind"]["claim"]), {}
        got = check_unit_files(source, delta_by_id[name], plan, spec["pins"]["guard"], digests, r["bind"], preload=True, allow_v11=allow_v11)
        need(all(got[k] == r[k] for k in ("files", "markers", "cells")), f"{name}: delta unit files differ from unit record")
        for file in r["files"]:
            (here / file).parent.mkdir(parents=True, exist_ok=True)
            os.link(source / file, here / file)
        for marker, sha in r["markers"].items():
            m, _ = load_dsv41_json(source / marker, sha)
            raw = encode_dsv41_json(m | dict(bind=bind))
            (here / marker).write_bytes(raw)
            markers[marker] = bytes_sha256hex(raw)
        origin = {k: r[k] for k in ("host", "job", "peak_bytes", "wall_s")}
        raw = encode_dsv41_json(dict(
            schema="dsv41.pool_unit.v2", bind=bind, **origin, code_sha256=delta_code,
            files=r["files"], markers=markers, cells=r["cells"], rejected=sum(not ok for *_, ok in r["cells"]),
            without_rate=[], unit_price_leaves=r["unit_price_leaves"],
            unit_record_sha256=spec["units"][name]["sha256"],
        ))
        (here / "COMPLETE.json").write_bytes(raw)
        return name, bytes_sha256hex(raw)

    sealed = dict(ordered_thread_map(seal_base, base_pool.units.items(), max_workers=8))
    sealed |= dict(ordered_thread_map(seal_delta, records.items(), max_workers=8))
    origin = dict(federated_candidate=True) if base_pool.federated else {}
    write_dsv41_json(
        pool / "POOL_MANIFEST.json",
        dict(schema="dsv41.pool_manifest.v1", bound=bound, base_pool=base_pool_meta, native_fallback=[], **origin, units=sealed),
    )
    need(file_sha(base_manifest_path) == base_sha_before, "base_pool manifest changed during merged seal")
    merged = Pool(pool, file_sha(pool / "POOL_MANIFEST.json"), plan, spec["pins"]["guard"], digests)
    list(ordered_thread_map(merged.layer, range(-1, plan["layers"]), max_workers=8))


def _pool_file(path):
    """Check the original components before any normalization can hide a link."""
    p = Path(path).absolute()
    canonical = Path(os.path.abspath(p))
    need(all(not d.is_symlink() and d.is_dir() for d in reversed(p.parents))
         and not p.is_symlink() and p.is_file() and p.resolve() == canonical, f"missing or linked pool input {p}")
    return canonical


class Pool:
    """A sealed pool, from the pinned SHA-256 of ``POOL_MANIFEST.json``: unit records, then markers, then tensor files. It refuses all that
    the reader of PrismaQuant refuses, but before a GPU job starts."""

    def __init__(self, root, sha256, plan, guard, digests):
        need(is_digest(sha256), "the pool manifest needs a SHA-256")
        manifest = _pool_file(Path(root) / "POOL_MANIFEST.json")
        self.root, self.plan, self.guard, self.digests = manifest.parent, plan, guard, digests
        m, self.sha256 = load_dsv41_json(manifest, sha256)
        if is_sparse_plan(plan):
            check_sparse_manifest(m, plan)
        else:
            need(isinstance(m, dict) and m.get("schema") == "dsv41.pool_manifest.v1" and not {"plan", "C_0"} & m.keys(),
                 "invalid pool manifest")
        need(isinstance(m.get("bound"), dict)
             and m["bound"].get("pool") == str(self.root) and m.get("native_fallback") == [] and isinstance(m.get("units"), dict),
             f"{root}: the pool is of another place, or has a native fallback without a B2")
        self.bound, self.records, self.units = m["bound"], m["units"], {u["id"]: u for u in plan["units"]}
        self.mxl1_b2 = m.get("mxl1_b2")
        self.federated = m.get("federated_candidate") is True
        need(m.get("numeric_contract") == plan.get("numeric_contract") and
             ("numeric_contract" not in m or m["numeric_contract"] == ROUTED_ENCODER and not self.federated and "base_pool" not in m),
             "pool encoder contract differs from the plan")
        self.allow_v11 = plan_allows_v11(plan)
        self.codes = (lambda u: unit_codes(m, u)) if is_sparse_plan(plan) else None
        self.base_pool = m.get("base_pool")
        if self.base_pool is not None:
            need(isinstance(self.base_pool, dict)
                 and self.base_pool.keys() == {"manifest_sha256", "plan_sha256", "code_sha256", "delta_code_sha256", "depth_receipt_sha256"}
                 and all(is_digest(v) for v in self.base_pool.values())
                 and self.bound["manifest_sha256"] == merged_manifest_sha256(
                     self.base_pool["code_sha256"], self.base_pool["manifest_sha256"], self.base_pool["delta_code_sha256"]),
                 f"{root}: invalid merged pool base_pool provenance")
        have = {p.name for p in self.root.iterdir()} - {"POOL_MANIFEST.json"}
        need(set(self.records) == set(self.units) == have, f"{root}: missing or foreign units {sorted(have ^ set(self.units))[:4]}")

    def record(self, u):
        here, bind = self.root / u["id"], self.bound | dict(unit=u["id"])
        sha = self.records[u["id"]]
        need(is_digest(sha), f"{u['id']}: missing unit digest")
        d, _ = load_dsv41_json(_pool_file(here / "COMPLETE.json"), sha)
        if is_sparse_plan(self.plan):
            need(d.get("code_sha256") in self.codes(u) and ("seed" not in u or d["unit_record_sha256"] == u["seed"]["sha256"]), f"{u['id']}: sparse encoder identity mismatch")
        if self.base_pool is not None:
            expected_code = self.base_pool["delta_code_sha256"] if u.get("delta") else self.base_pool["code_sha256"]
            need(d.get("code_sha256") == expected_code, f"{u['id']}: merged pool unit code_sha256 mismatch")
        if self.federated and "verified" in d:
            self._check_federated_cells(u, d)
            need(u["kind"] == "experts" and not {"host", "job", "peak_bytes", "wall_s"} & d.keys()
                 and all(map(is_digest, d["verified"].values())),
                 "invalid federated unit record")
        else:
            need("verified" not in d and d["job"]["exit"] == 0, "failed native job or volunteer marker")
        need(d["bind"] == bind | dict(claim=d["bind"]["claim"]), f"{u['id']}: foreign unit")
        return d

    def _check_federated_cells(self, u, d):
        need(not uses_mxl1(self.plan, u), "unsupported federated codec family")
        planned = cells(u, self.plan)
        need(isinstance(d["verified"], dict) and {(n, r) for n, r, _ in d["cells"]} == planned and
             d["verified"].keys() == {f"{n}|{_fmt_name(r, allow_v11=self.allow_v11)}" for n, r in planned},
             "invalid federated unit record")

    def check_files(self, u, d, *, rows=None, preload=False):
        here = self.root / u["id"]
        need(not any(p.is_symlink() for p in (here, *here.rglob("*"))), f"{u['id']}: a symbolic link in the pool")
        got = check_unit_files(here, u, self.plan, self.guard, self.digests, d["bind"], rows=rows, preload=preload, allow_v11=self.allow_v11)
        if is_sparse_plan(self.plan):
            need(d["without_rate"] == _without_rate(got["cells"]), f"{u['id']}: invalid guard summary")
        if self.federated and "verified" in d:
            self._check_federated_cells(u, d)
        need(all(got[k] == d[k] for k in ("files", "markers", "cells", "unit_price_leaves")), f"{u['id']}: the record is not that of its files")

    def unit(self, u):
        """``[(marker row, file, tensor digest)]`` of one unit."""
        d, rows = self.record(u), {}
        self.check_files(u, d, rows=rows)
        return [(r, f"{u['id']}/{file}", d["files"][file]["tensors_sha256"]) for file, group in rows.items() for r in group]

    def layer(self, layer):
        """``({leaf: {format: marker row}}, {(leaf, format): file}, {file: tensor digest})`` of one layer, or of the head (-1)."""
        rows, at, files, planes = {}, {}, {}, {}
        for u in self.units.values():
            for r, file, sha in self.unit(u) if u["layer"] == layer else ():
                need((r["leaf"], r["format"]) not in at, f"{file}: repeated cell {r['leaf']}|{r['format']}")
                if "mxl1" in r:
                    need(planes.setdefault(r["leaf"], r["mxl1"]) == r["mxl1"], f"{file}: MXL1 plane differs across rates")
                rows.setdefault(r["leaf"], {})[r["format"]], at[r["leaf"], r["format"]], files[file] = r, file, sha
        need(at, f"the pool has no layer {layer}")
        return rows, at, files


def dsv41_roster_sha256(layers, source, *, allow_v11=False, plan=None):
    """The PrismaQuant identity of what the pool holds: the checkpoint, and each leaf with its shape, source tensor, rows and menu.
    ``layers`` gives the marker rows of each layer. ``pqx_topology.pool_roster_sha256`` computes the same digest from the release plan."""
    shapes, sources, rows, menus = {}, {}, {}, {}
    for got in layers:
        for leaf, menu in got.items():
            name, (stem, group, g) = "lm_head" if leaf == "head" else leaf, leaf.partition(".wo_a.g")
            shapes[name] = next(iter(menu.values()))["shape"]
            sources[name] = (stem + ".wo_a" if group else leaf) + ".weight"
            if group:
                rows[name] = [int(g) * shapes[name][0], (int(g) + 1) * shapes[name][0]]
            stem, routed, _ = leaf.partition(".experts.")
            rates = plan["menus"]["routed"] if routed and is_sparse_plan(plan) else sorted(r["rate"] for r in menu.values())
            formats = [routed_format(plan if plan and routed else {}, r, allow_v11=allow_v11) for r in rates]
            need(menus.setdefault(stem + ".experts" if routed else name, formats) == formats, f"{leaf}: the experts of a layer have different menus")
    return digest(dict(config=source["config_sha256"], index=source["index_sha256"], shapes=shapes, sources=sources, rows=rows, menus=menus))


# ---- the release decision and the B2 shards ------------------------------------------------------------------------------

EVIDENCE = dict(top={"config_sha256", "index_sha256", "source_tensors_sha256", "roster_sha256", "pool_manifest_sha256", "identity_sha256", "bound", "guard", "b2"},
                bound={"manifest_sha256", "capture_manifest_sha256", "plan_sha256", "depth_receipt_sha256", "generation_id", "pool"},
                b2={"contract", "writer_sha256", "draw_sha256", "mask_sha256", "seed", "probes", "seq_len", "draw_role", "probe_distribution", "temperature"})


def writer_sha256(*, allow_v11=False, plan=None):
    """The digest of the code that makes and writes the scores. The release decision names it."""
    return tree_sha(Path(__file__).parent, b2_writer_files(allow_v11=allow_v11, plan=plan))


def _validate_decision_evidence(e, path):
    need(isinstance(e, dict) and set(e) == EVIDENCE["top"] and isinstance(e.get("bound"), dict) and set(e["bound"]) - {SEED_CODE} == EVIDENCE["bound"]
         and isinstance(e.get("b2"), dict) and set(e["b2"]) == EVIDENCE["b2"], f"{path}: the evidence has other fields")
    need(all(is_digest(d[k]) for d in (e, e["bound"], e["b2"]) for k in d if k.endswith("_sha256")) and e["b2"]["contract"] == CONTRACT, f"{path}: a digest or the contract of the evidence")
    check_method(e["b2"], str(path))


def read_dsv41_decision(path, sha256, *, wave=False):
    """The pinned ``prismaquant.pqx_release_decision.v1`` (or ``.v2`` for an incremental union) with exact field checks."""
    need(is_digest(sha256), "decision needs a SHA-256")
    doc, _ = load_dsv41_json(path, sha256)
    need(isinstance(doc, dict), f"{path}: not a release decision")
    schema = doc.get("schema")
    if wave:
        need(schema == WAVE_DECISION and doc.keys() == {"schema", "plans", "evidence", "selection_sha256"}
             and (doc["selection_sha256"] is None or is_digest(doc["selection_sha256"])),
             f"{path}: invalid derived wave decision")
    elif schema == DECISION_SCHEMA:
        need(set(doc) == {"schema", "plans", "evidence"}, f"{path}: not a release decision")
    elif schema == DECISION_SCHEMA_V2:
        need(set(doc) == {"schema", "plans", "evidence", "base_evidence", "base_decision_sha256"} and is_digest(doc["base_decision_sha256"]),
             f"{path}: invalid v2 release decision")
    else:
        raise ValueError(f"DSV4.1: {path}: not a release decision")
    _validate_decision_evidence(doc["evidence"], path)
    if schema == DECISION_SCHEMA_V2:
        _validate_decision_evidence(doc["base_evidence"], path)
        check_decision_v2_agreement(doc["evidence"], doc["base_evidence"], need, str(path))
    need(isinstance(doc["plans"], dict) and doc["plans"] and all(map(is_digest, doc["plans"].values())), f"{path}: the decision approves no plan")
    return doc


def decided(evidence, facts):
    """Refuse a run whose facts are not those of the decision, value by value and type by type. Nothing was computed yet."""
    flat = lambda e: {f"{k}.{x}" if isinstance(v, dict) else k: codec.text(y) for k, v in e.items() for x, y in (v.items() if isinstance(v, dict) else [(None, v)])}
    a, b = flat(evidence), flat(facts)
    need(a == b, f"the release decision is not for this run. It differs in {sorted(k for k in {*a, *b} if a.get(k) != b.get(k))}")


def active_spans(active, rows):
    spans = sorted(list(map(int, key.split(":"))) for key in active)
    need(spans and all(0 <= a < b <= rows and f"{a}:{b}" in active for a, b in spans)
         and [0, *(b for _, b in spans)] == [*(a for a, _ in spans), rows], f"the shards do not tile the draw: {spans}")
    return spans


def b2_shards(tuning, layers, rows):
    """``{shard: {rows, cuts}}``. The shards tile the draw, and the cuts tile the layers."""
    spans = lambda texts: [list(map(int, x.split(":"))) for x in texts]
    shards, cuts = active_spans(tuning["active"], rows), spans(tuning["cuts"])
    tiles(cuts, layers, "the B2 cuts")
    return {f"{a:03d}_{b:03d}": dict(rows=[a, b], cuts=cuts) for a, b in shards}


def _fit_name(name):
    return ((name == "b2_fit" or name.startswith("b2_fit_")) and "heldout" not in name.lower()
            and name.isprintable() and not any(c in name for c in "/\\:"))


def check_b2_draw(b2, draws=None):
    """Select one fit draw by name and role without inspecting its siblings."""
    name = check.string(check.mapping(b2, where="B2").get("draw"), where="B2 draw")
    path = Path(name)
    need(path.name == name and path.suffix == ".safetensors" and _fit_name(path.stem), f"B2 draw needs a plain b2_fit .safetensors filename: {name}")
    need(b2.get("draw_role") == "b2_fit", "B2 method requires the b2_fit draw")
    if draws is not None:
        pin = check.mapping(draws, where="B2 draws").get(name)
        need(isinstance(pin, dict) and pin.get("role", "b2_fit") == "b2_fit", f"B2 draw {name} needs a fit pin")
    return name


def check_b2_engram(engram, pinned_engram=None):
    """Return the exact pinned files for this fit prefix. An empty list means there are no pins."""
    need(isinstance(engram, (str, Path)) and engram, "B2 Engram needs a prefix")
    prefix = Path(engram)
    need(_fit_name(prefix.name) and str(engram).isprintable() and ":" not in str(engram) and "\\" not in str(engram), f"invalid B2 Engram prefix {prefix}")
    if pinned_engram is None or not check.mapping(pinned_engram, where="B2 Engram pins"):
        return []
    files = [f for f in sorted(pinned_engram) if f.startswith(f"{prefix.name}_L")]
    need(files and all(_fit_name(f) and f.endswith(".safetensors") for f in files), f"missing or invalid B2 Engram files for {prefix}")
    return [prefix.parent / f for f in files]


RUNTIME_MOUNTS = ("model", "numerics", "src", "harness", "sizing", "source_tensors", "io_rs_root")


def check_b2_mounts(runtime, mounts):
    """Reject a mount that equals, contains, or lies inside the draw or Engram directory through either spelling."""
    protected = [Path(runtime["draws"])] if "draws" in runtime else []
    if "engram" in runtime:
        protected.append(Path(runtime["engram"]).parent)
    paths = lambda p: (Path(os.path.abspath(p)), Path(p).resolve())
    dirs = {d for p in protected for d in paths(p)}
    ancestors = {a for d in dirs for a in (d, *d.parents)}
    for mount in mounts:
        need(":" not in str(mount), f"unsafe B2 mount {mount}")
        mpaths = paths(mount)
        need(ancestors.isdisjoint(mpaths) and dirs.isdisjoint(a for m in mpaths for a in (m, *m.parents)), f"unsafe B2 mount {mount}")


def check_b2_inputs(spec):
    pins, runtime = spec.get("pins", {}), spec.get("runtime", {})
    draws = check.mapping(pins["draws"], where="B2 draws") if "draws" in pins else None
    name = check_b2_draw(spec.get("b2"), draws)
    files = check_b2_engram(runtime["engram"], pins.get("engram")) if "engram" in runtime else []
    mounts = [runtime[k] for k in (*RUNTIME_MOUNTS, "staged_model") if k in runtime]
    if "capture" in spec:
        mounts.append(spec["capture"]["root"])
    check_b2_mounts(runtime, mounts)
    return name, files


def b2_draw_disjoint_provenance(capture_manifest_sha256, generation_id):
    return dict(source="pinned_capture_markers", capture_manifest_sha256=capture_manifest_sha256,
                generation_id=generation_id, encode_verified_distinct_draws=3,
                note="B2 is isolated from sealed draws; draw disjointness is proven by the pinned capture markers verified during encode")


def mask_facts(path):
    """The SHA-256 of the raw completion mask of a draw, its shape, and its scored targets for each row, after the shift to the next token."""
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        x = parse_dsv41_json(f.read(n), str(path))["completion_mask"]
        need(x["dtype"] == "BOOL" and len(x["shape"]) == 2, f"{path}: the mask is {x['dtype']} {x['shape']}")
        f.seek(8 + n + x["data_offsets"][0])
        raw = f.read(x["data_offsets"][1] - x["data_offsets"][0])
    rows, width = x["shape"]
    return bytes_sha256hex(raw), x["shape"], [sum(raw[r * width + 1:(r + 1) * width]) for r in range(rows)]


def sweep_method(pins, b2):
    method = {k: pins["method"][k] for k in ("seed", "probes", "seq_len")} | {k: b2[k] for k in ("draw_role", "probe_distribution", "temperature")}
    check_method(method)
    return method


def b2_facts(spec, plan, pool, capture_identity_sha256, roster):
    """The evidence of this run, from the bytes that are here now."""
    name, _ = check_b2_inputs(spec)
    b2, pins, runtime = spec["b2"], spec["pins"], spec["runtime"]
    pinned = pins["draws"][name]
    draw = Path(runtime["draws"]) / name
    need(not draw.is_symlink(), f"B2 draw {draw} is a symlink")
    mask, shape, active = mask_facts(draw)
    need((file_sha(draw), mask, shape) == (pinned["sha256"], pinned["mask_sha256"], [pinned["rows"], pins["method"]["seq_len"]]), "the draw or its mask is not the pinned one")
    for a, b in active_spans(b2["active"], len(active)):
        span = f"{a}:{b}"
        count = b2["active"][span]
        need(type(count) is int and count == sum(active[a:b]) > 0, f"rows {span}: the mask has {sum(active[a:b])} active targets, not {count!r}")
    need(sum(b2["active"].values()) == sum(active) == pinned["active_targets"], "the B2 shards do not cover the draw")
    need(file_sha(runtime["source_tensors"]) == pins["source_tensors_sha256"], "the source tensor record is not the pinned one")
    method = sweep_method(pins, b2)
    allow_v11 = bool(getattr(pool, "allow_v11", False) or plan_allows_v11(plan))
    return dict({k: pins["source"][k] for k in ("config_sha256", "index_sha256")}, source_tensors_sha256=pins["source_tensors_sha256"], roster_sha256=roster, pool_manifest_sha256=pool.sha256, identity_sha256=capture_identity_sha256,
                bound=pool.bound, guard=pool.guard, b2=dict(method, contract=CONTRACT, writer_sha256=writer_sha256(allow_v11=allow_v11, plan=plan), draw_sha256=pinned["sha256"], mask_sha256=mask))


def _file_pin(ref, name, base=Path()):
    check.mapping(ref, where=name)
    need(ref.keys() == {"path", "sha256"} and is_digest(ref["sha256"]), f"{name} must be a file pin with a SHA-256")
    return dict(ref, path=str(base / check.string(ref["path"], where=f"{name} path")))


def _check_pool_plan(plan, capture_plan):
    schema = plan.get("schema") if isinstance(plan, dict) else None
    if is_sparse_plan(plan):
        return check_sparse_plan(plan, capture_plan)
    need(schema in ("dsv41.dag.v4", "dsv41.dag.v5") and plan.get("native_fallback") == []
         and isinstance(plan.get("units"), list) and plan["units"] and isinstance(plan.get("menus"), dict)
         and plan["menus"].keys() == {"head", "attn", "shared", "routed"}, "invalid B2 pool plan")
    if schema == "dsv41.dag.v4":
        need(plan.keys() <= {"schema", "units", "menus", "native_fallback", "layers", "experts", "groups", "depth_layers"}, "invalid B2 pool plan")
        allow_v11 = False
    else:
        need(plan.keys() <= {"schema", "units", "menus", "native_fallback", "layers", "experts", "groups", "depth_layers", "allow_v11", "codec_family", "numeric_contract", "base_plan_sha256", "base_pool_manifest_sha256"}
             and type(plan.get("allow_v11")) is bool, "invalid v5 B2 pool plan")
        allow_v11 = plan["allow_v11"]
        has_base = ("base_plan_sha256" in plan, "base_pool_manifest_sha256" in plan)
        if "numeric_contract" in plan:
            need(allow_v11 and not any(has_base) and plan["numeric_contract"] == ROUTED_ENCODER, "invalid routed encoder contract")
        need(has_base in ((False, False), (True, True)), "v5 pool plan must carry both base digests or neither")
        if has_base == (True, True):
            need("codec_family" not in plan, "a v4 delta requires URTQ1")
            need(is_digest(plan["base_plan_sha256"]) and is_digest(plan["base_pool_manifest_sha256"]), "invalid v5 base pool digests")
    layers, experts, _ = (check.integer(plan.get(k), where=k, minimum=1) for k in ("layers", "experts", "groups"))
    check_families(plan)
    need(layers == capture_plan["layers"], "pool plan differs from capture layers")
    for key in ("head", "attn", "shared", "routed"):
        rates = plan["menus"].get(key)
        need(isinstance(rates, list) and rates and len({routed_format(plan if key == "routed" else {}, r, allow_v11=allow_v11) for r in rates}) == len(rates), f"invalid pool menu for {key}")
    routed_menu = {routed_format(plan, r, allow_v11=allow_v11) for r in plan["menus"]["routed"]}
    seen, dense, spans_by_rate = set(), set(), {}
    for u in plan["units"]:
        need(isinstance(u, dict) and {"id", "kind", "layer", "experts"} <= u.keys() <= ({"id", "kind", "layer", "experts"} if schema == "dsv41.dag.v4" else {"id", "kind", "layer", "experts", "rates", "delta"})
             and type(u["layer"]) is int and isinstance(u["id"], str) and u["id"] not in seen, "invalid or repeated pool unit")
        name, kind, layer, span = (u[k] for k in ("id", "kind", "layer", "experts"))
        seen.add(name)
        if kind == "head":
            need(name == "head" and layer == -1 and span is None and "rates" not in u and "delta" not in u, "invalid pool head")
        elif kind == "dense":
            need(0 <= layer < layers and name == f"L{layer:02d}-dense" and span is None and "rates" not in u and "delta" not in u, "invalid dense pool unit")
            dense.add(layer)
        else:
            is_delta = u.get("delta") is True
            need(kind == "experts" and 0 <= layer < layers and isinstance(span, list) and len(span) == 2
                 and all(type(i) is int for i in span) and 0 <= span[0] < span[1] <= experts
                 and u.get("delta", False) in (False, True)
                 and name == f"L{layer:02d}-e{span[0]:03d}-{span[1]:03d}" + ("-v11" if is_delta else ""), "invalid expert pool unit")
            urates = u.get("rates")
            if urates is not None:
                need(isinstance(urates, list) and urates and len({routed_format(plan, r, allow_v11=allow_v11) for r in urates}) == len(urates), "invalid unit rates")
                u_fmts = {routed_format(plan, r, allow_v11=allow_v11) for r in urates}
                need(u_fmts <= routed_menu, "unit rates outside routed menu")
            else:
                need(not is_delta, "delta unit must declare its rates")
                u_fmts = routed_menu
            for fmt in u_fmts:
                spans_by_rate.setdefault((layer, fmt), []).append(span)
    need("head" in seen and len(dense) == layers, "incomplete pool plan")
    for layer in range(layers):
        for fmt in routed_menu:
            cuts = spans_by_rate.get((layer, fmt))
            need(cuts, f"layer {layer}: missing routed rate {fmt} in pool plan")
            tiles(sorted(cuts, reverse=True), experts, f"pool expert spans L{layer:02d} {fmt}")
    if "depth_layers" in plan:
        check_depth_layers(layers, plan["depth_layers"])
        pilots(plan, routed_only=is_delta_plan(plan), units=delta_units(plan) if is_delta_plan(plan) else None)


def make_plan_for_spec(capture_plan, spec, gen=None):
    encode = spec["encode"]
    if "probe" in spec:
        from .pqx_dsv41_probe_select import dense_seeds, read_prior_seed
        seed, _ = read_prior_seed(spec["probe"]["prior_seed"], spec["capture"]["sha256"])
        return make_probe_plan(capture_plan, encode, dense_seeds(seed), source_tensors_sha256=spec["pins"]["source_tensors_sha256"])
    if "selective_manifests" in encode:
        waves = [load_dsv41_json(**ref)[0] for ref in encode["selective_manifests"]]
        plan = make_sparse_plan(capture_plan, encode, waves, source_tensors_sha256=spec["pins"]["source_tensors_sha256"])
        need(waves[0]["b2_probes"] == spec["pins"]["method"]["probes"], "sparse probe count changed")
        _check_pool_plan(plan, capture_plan)
        return plan
    if "base_pool" not in encode:
        return make_plan(capture_plan, encode)
    base_ref = encode["base_pool"]
    base_plan, _ = open_pool(dict(
        plan=base_ref["plan"], pool=base_ref["pool"], capture=spec["capture"],
        generation_id=spec["capture"]["generation_id"] if "generation_id" not in spec else spec["generation_id"],
        pins=spec["pins"],
    ), gen)
    return make_plan(capture_plan, encode, base_plan=base_plan,
                     base_plan_sha256=base_ref["plan"]["sha256"],
                     base_pool_manifest_sha256=base_ref["pool"]["sha256"])


def open_pool(spec, gen=None):
    """Check the seal against the pinned capture and plan. The seal names the encoder that made the pool."""
    plan_ref, pool_ref = (_file_pin(spec.get(k), k) for k in ("plan", "pool"))
    manifest = Path(pool_ref["path"])
    need(manifest.name == "POOL_MANIFEST.json", "pool must pin POOL_MANIFEST.json")
    plan, sha = load_dsv41_json(_pool_file(plan_ref["path"]), plan_ref["sha256"])
    pins, capture = spec["pins"], spec["capture"]
    capture_plan = gen["plan"] if gen is not None else pins["capture"]
    if not is_sparse_plan(plan):
        _check_pool_plan(plan, capture_plan)
    pool = Pool(manifest.parent, pool_ref["sha256"], plan, pins["guard"], checkpoint(pins["source"]))
    if is_sparse_plan(plan):
        need(plan["layers"] == capture_plan["layers"] and plan["source_tensors_sha256"] == pins["source_tensors_sha256"]
             and (is_probe_plan(plan) or plan["waves"][0]["b2_probes"] == pins["method"]["probes"]), "sparse source or probe count changed")
    if "encode" in spec:
        need(plan == make_plan_for_spec(capture_plan, spec, gen), "pool plan differs from encode")
    bound = pool.bound
    need(bound.keys() - {SEED_CODE} == EVIDENCE["bound"] and all(is_digest(v) for k, v in bound.items() if k.endswith("_sha256"))
         and bound["capture_manifest_sha256"] == capture["sha256"] and bound["plan_sha256"] == sha
         and bound["generation_id"] == spec["generation_id"] and (gen is None or gen["generation_id"] == spec["generation_id"]),
         "pool binding differs from capture, generation or plan")
    return plan, pool


def checkpoint(source):
    return {k: source[k] for k in ("config_sha256", "index_sha256")}


def _check_incremental_b2_config(b2, allow_v11):
    routed_filter = b2.get("routed_formats_filter")
    if routed_filter is None:
        need("pilot_check_formats" not in b2 and "base_decision" not in b2 and "base_receipts" not in b2,
             "incremental B2 fields require routed_formats_filter")
        return None, frozenset()
    need(isinstance(routed_filter, list) and routed_filter and all(type(f) is str for f in routed_filter)
         and len(set(routed_filter)) == len(routed_filter), "routed_formats_filter must be a non-empty list of distinct format names")
    for f in routed_filter:
        _parse_fmt(f, allow_v11=allow_v11)
    pilot_formats = b2.get("pilot_check_formats")
    need(isinstance(pilot_formats, list) and pilot_formats and all(type(f) is str for f in pilot_formats)
         and len(set(pilot_formats)) == len(pilot_formats),
         "incremental B2 requires non-empty pilot_check_formats of distinct format names")
    for f in pilot_formats:
        _parse_fmt(f, allow_v11=allow_v11)
    need(set(routed_filter).isdisjoint(pilot_formats), "pilot_check_formats must be disjoint from routed_formats_filter")
    need("base_decision" in b2 and "base_receipts" in b2, "incremental B2 requires base_decision and base_receipts")
    return frozenset(routed_filter), frozenset(pilot_formats)


PILOT_REPLAY_RTOL = 2.0 ** -24  # FP32 product unit roundoff; bounds GB10 FP64 index_add_ atomic reduction-order drift.


def _check_pilot_replay_value(val, base_val, where):
    """Compare a replayed pilot B2 cell against its sealed base receipt with a dtype-derived relative bound (zero matches only +0.0)."""
    need(type(val) is float and type(base_val) is float and math.isfinite(val) and math.isfinite(base_val)
         and val >= 0.0 and base_val >= 0.0
         and not (val == 0.0 and math.copysign(1.0, val) < 0)
         and not (base_val == 0.0 and math.copysign(1.0, base_val) < 0),
         f"{where}: pilot replay mismatch (invalid float): {val!r} vs {base_val!r}")
    if base_val == 0.0 or val == 0.0:
        need(val == 0.0 and base_val == 0.0, f"{where}: pilot replay mismatch (zero vs nonzero): {val!r} != {base_val!r}")
        return 0.0
    rel = abs(val - base_val) / max(abs(val), abs(base_val))
    need(rel <= PILOT_REPLAY_RTOL, f"{where}: pilot replay mismatch: {val!r} vs {base_val!r} (rel={rel:.3e} > {PILOT_REPLAY_RTOL:.3e})")
    return rel


def _pool_roster(spec, plan, pool):
    from .io_engine import ordered_thread_map

    if any(uses_mxl1(plan, u) for u in plan["units"]) if is_probe_plan(plan) else "codec_family" in plan:
        need(pool.mxl1_b2 == _b2_parity_proof(plan)["mxl1_b2"], "pool lacks MXL1 bit parity for this B2 writer")
    layers = list(ordered_thread_map(pool.layer, range(-1, plan["layers"]), max_workers=8))
    roster = dsv41_roster_sha256([rows for rows, *_ in layers], spec["pins"]["source"], allow_v11=pool.allow_v11, plan=plan)
    need(roster == spec["b2"]["roster_sha256"], f"the pool has the roster {roster}, not the pinned {spec['b2']['roster_sha256']}")
    return layers, roster


def b2_decision(spec, output):
    """Prove the whole decision before the first forward job. Then list what each layer must score."""
    check_b2_inputs(spec)

    decision = read_dsv41_decision(**spec["decision"], wave="wave_inputs" in spec)
    g, _ = open_capture(spec["capture"]["root"], spec["capture"]["sha256"], spec["pins"])
    plan, pool = open_pool(spec, g)
    check_b2_mounts(spec["runtime"], (pool.root, spec["plan"]["path"], spec["decision"]["path"]))
    layers, roster = _pool_roster(spec, plan, pool)
    decided(decision["evidence"], b2_facts(spec, plan, pool, g["identity_sha256"], roster))
    filter_set, pilot_set = _check_incremental_b2_config(spec["b2"], pool.allow_v11)
    delta_unit_ids = set()
    if filter_set is not None:
        need(decision["schema"] == DECISION_SCHEMA_V2, "incremental B2 requires a prismaquant.pqx_release_decision.v2 decision")
        need(pool.base_pool is not None and is_delta_plan(plan), "incremental B2 requires a merged delta pool and dsv41.dag.v5 delta plan")
        need(pool.base_pool["manifest_sha256"] == plan["base_pool_manifest_sha256"]
             and pool.base_pool["plan_sha256"] == plan["base_plan_sha256"],
             "merged pool base_pool provenance disagrees with delta plan")
        base_dec_ref = spec["b2"]["base_decision"]
        check_b2_mounts(spec["runtime"], (base_dec_ref["path"], *(ref["path"] for ref in spec["b2"]["base_receipts"].values())))
        base_dec = read_dsv41_decision(base_dec_ref["path"], base_dec_ref["sha256"])
        need(base_dec_ref["sha256"] == decision["base_decision_sha256"] and base_dec["evidence"] == decision["base_evidence"],
             "base_decision does not match decision v2 base_evidence")
        base_ev = decision["base_evidence"]
        need(base_ev["pool_manifest_sha256"] == pool.base_pool["manifest_sha256"]
             and base_ev["bound"]["plan_sha256"] == pool.base_pool["plan_sha256"]
             and base_ev["bound"]["manifest_sha256"] == pool.base_pool["code_sha256"]
             and base_ev["bound"]["depth_receipt_sha256"] == pool.base_pool["depth_receipt_sha256"],
             "base_decision evidence does not match merged pool base_pool provenance")
        delta_unit_ids = {u["id"] for u in delta_units(plan)}
        sealed_delta_fmts = {_fmt_name(r, allow_v11=pool.allow_v11) for u in delta_units(plan) for r in u["rates"]}
        sealed_base_routed_fmts = {
            _fmt_name(r, allow_v11=pool.allow_v11)
            for u in plan["units"] if u["kind"] == "experts" and not u.get("delta")
            for r in (u["rates"] if u.get("rates") is not None else plan["menus"]["routed"])
        }
        need(filter_set == sealed_delta_fmts,
             f"routed_formats_filter {sorted(filter_set)} differs from sealed delta formats {sorted(sealed_delta_fmts)}")
        need(pilot_set <= sealed_base_routed_fmts,
             f"pilot_check_formats {sorted(pilot_set)} not in sealed base routed formats {sorted(sealed_base_routed_fmts)}")
        want_shards = {"{:03d}_{:03d}".format(*map(int, key.split(":"))) for key in spec["b2"]["active"]}
        need(set(spec["b2"]["base_receipts"]) == want_shards, "base_receipts shards differ from B2 active shards")
    expected = {}
    full_menu_all, base_renders_all = {}, {}
    units = refinement_units(plan) if "refinement" in spec else None
    for layer, (rows, at, files) in zip(range(-1, plan["layers"]), layers):
        full_menu = {x: sorted(f for f, r in by.items() if r["admitted"]) for x, by in rows.items()}
        need(all(fs or (is_sparse_plan(plan) and ".experts." in x) for x, fs in full_menu.items()),
             f"layer {layer}: a leaf without an admitted rate")
        full_renders = {at[x, f]: files[at[x, f]] for x, good in full_menu.items() for f in good}
        full_menu_all |= full_menu
        if units is not None:
            selected = {x: [f for f in fs if at[x, f].partition("/")[0] in units] for x, fs in full_menu.items()}
            renders = {k: v for k, v in full_renders.items() if k.partition("/")[0] in units}
            expected[str(layer)] = dict(menu=selected, renders=renders)
        elif filter_set is None:
            expected[str(layer)] = dict(menu=full_menu, renders=full_renders)
        else:
            delta_menu = {x: [f for f in fs if ".experts." in x and f in filter_set] for x, fs in full_menu.items()}
            delta_renders = {at[x, f]: files[at[x, f]] for x, good in delta_menu.items() for f in good}
            base_renders = {at[x, f]: files[at[x, f]] for x, good in full_menu.items()
                            for f in good if not (".experts." in x and f in filter_set)}
            need(set(base_renders).isdisjoint(delta_renders) and (base_renders | delta_renders) == full_renders
                 and all(f.partition("/")[0] not in delta_unit_ids for f in base_renders)
                 and all(f.partition("/")[0] in delta_unit_ids for f in delta_renders),
                 f"layer {layer}: base and delta render files overlap or omit full_renders")
            base_renders_all |= base_renders
            entry = dict(menu=delta_menu, renders=delta_renders, base_renders=base_renders,
                         full_menu=full_menu, full_renders=full_renders)
            if pilot_set:
                pilot_menu = {x: sorted(set(delta_menu[x]) | {f for f in fs if ".experts." in x and f in pilot_set})
                              for x, fs in full_menu.items()}
                pilot_renders = {at[x, f]: files[at[x, f]] for x, good in pilot_menu.items() for f in good}
                entry.update(pilot_menu=pilot_menu, pilot_renders=pilot_renders)
            expected[str(layer)] = entry
    if filter_set is not None:
        for shard, ref in sorted(spec["b2"]["base_receipts"].items()):
            base_r, _ = load_dsv41_json(ref["path"], ref["sha256"])
            rows_span = [int(x) for x in shard.split("_")]
            active = spec["b2"]["active"]["{}:{}".format(*rows_span)]
            need(base_r.get("schema") == "prismaquant.pqx_b2_pool.v2" and base_r.get("evidence") == decision["base_evidence"]
                 and base_r.get("rows") == rows_span and base_r.get("active_targets") == active,
                 f"base receipt {shard}: invalid schema, evidence, rows or active_targets")
            need(set(base_r["b2"]) == set(full_menu_all), f"base receipt {shard}: leaf set differs from merged pool")
            need(base_r.get("renders") == base_renders_all,
                 f"base receipt {shard}: renders differ from sealed base pool")
            for leaf, full_fs in full_menu_all.items():
                base_fs = set(base_r["b2"][leaf])
                delta_fs = {f for f in full_fs if ".experts." in leaf and f in filter_set}
                need(base_fs.isdisjoint(delta_fs) and sorted(base_fs | delta_fs) == full_fs,
                     f"base receipt {shard}: {leaf} base+delta formats do not partition full menu")
                for pf in pilot_set:
                    if ".experts." in leaf and pf in full_fs:
                        need(pf in base_fs, f"base receipt {shard}: pilot_check format {pf} missing on {leaf}")
    write_dsv41_json(output / "expected.json", expected)
    write_dsv41_json(output / "evidence.json", decision["evidence"])


def refinement_units(plan):
    need(is_sparse_plan(plan) and len(plan["waves"]) > 1, "missing refinement wave")
    return {u["unit_id"] for u in plan["waves"][-1]["units"]}


def _preload_receipt(spec, *, warm):
    """Count sealed payload bytes. Only the worker reads the payloads."""
    plan, pool = open_pool(spec)
    lo, hi = spec["layers"]
    need(type(lo) is type(hi) is int and 0 <= lo < hi <= plan["layers"], "invalid preload cut")
    routed_filter = spec.get("b2", {}).get("routed_formats_filter")
    active_formats = None
    if routed_filter is not None:
        active_formats = set(routed_filter)
        if spec.get("pilot_check") and spec.get("b2", {}).get("pilot_check_formats"):
            active_formats |= set(spec["b2"]["pilot_check_formats"])
    files = size = 0
    selected = refinement_units(plan) if "refinement" in spec else None
    for unit in plan["units"]:
        if selected is not None and unit["id"] not in selected:
            continue
        layer = unit["layer"]
        if lo <= layer < hi or layer == -1 and hi == plan["layers"]:
            if active_formats is not None:
                if unit["kind"] != "experts":
                    continue
                u_fmts = {routed_format(plan, r, allow_v11=pool.allow_v11) for r in unit_rates(f"layers.{layer}.ffn.experts.0.w1", unit, plan["menus"])}
                if u_fmts.isdisjoint(active_formats):
                    continue
            record = pool.record(unit)
            if warm:
                pool.check_files(unit, record, preload=True)
            files += len(record["files"])
            size += sum(f["bytes"] for f in record["files"].values())
    return dict(schema="dsv41.b2_preload.v1", layers=[lo, hi], files_count=files, bytes_warmed=size,
                pool_manifest_sha256=pool.sha256, digests_verified=True)


def preload_cut(spec, output):
    write_dsv41_json(output / "preload.json", _preload_receipt(spec, warm=True))


def check_layer(name, layer, doc, part, evidence, expected, layers, experts_per_token):
    """The scores of one layer: exactly its admitted cells, the files of the pool with their digests, and each token of the shard."""
    r, method, rows = doc["b2"], evidence["b2"], part["rows"]
    where = f"{name}: layer {layer}"
    need((doc["rows"], doc["probes"], doc["contract"]) == (rows, method["probes"], CONTRACT) and r["sha256"] == digest({k: v for k, v in r.items() if k != "sha256"}), f"{where}: another shard or a changed record")
    need(r["layers"] == ([-1] if layer == layers - 1 else []) + [layer], f"{where}: scores of {r['layers']}")
    use_pilot = bool(part.get("pilot_check"))
    menu, renders = {}, {}
    for l in r["layers"]:
        entry = expected[str(l)]
        mk, rk = ("pilot_menu", "pilot_renders") if (use_pilot and "pilot_menu" in entry) else ("menu", "renders")
        menu, renders = menu | entry[mk], renders | entry[rk]
    need({k: sorted(v) for k, v in r["b2"].items()} == menu and set(r["contributing"]) == set(r["visits"]) == set(menu), f"{where}: the scores do not cover each admitted cell once")
    need(r["renders"] == renders, f"{where}: scored other bytes than those of the pool")
    for leaf, by in r["b2"].items():
        n, visits = r["contributing"][leaf], r["visits"][leaf]
        need(type(n) is int and 0 <= n <= visits * method["probes"] and (n > 0 or ".experts." in leaf) and all(type(v) is float and math.isfinite(v) and v >= 0 and (n > 0 or v == 0) for v in by.values()), f"{where}: {leaf}: {n} contributions, {visits} visits, {by}")
    tokens = (rows[1] - rows[0]) * method["seq_len"]  # Each token goes to a fixed number of experts, so a lost expert changes the sum.
    for w in ("w1", "w3", "w2"):
        total = sum(v for k, v in r["visits"].items() if ".experts." in k and k.endswith("." + w))
        need(total == tokens * experts_per_token, f"{where}: {total} routed visits of {w}, {tokens} tokens have {tokens * experts_per_token}")
    need(all(v == tokens for k, v in r["visits"].items() if ".experts." not in k), f"{where}: a dense leaf did not see each token")


def part_memory(doc, here):
    part, host, file = doc["part"], doc["env"]["WSC_HOST"], doc["sweep"]
    memory = check_memory(doc, doc["budget"])
    sweep, _ = load_dsv41_json(here / file, doc["files"][file])
    peaks = sweep["peaks"]
    cuda, hwm, total = (check.integer(peaks.get(k), where=k, minimum=1) for k in ("cuda_reserved", "maxrss", "conservative_uma"))
    rss = max(hwm, check.integer(peaks.get("rss", 0), where="rss", minimum=0))
    # CUDA and ru_maxrss are high-water marks. The largest VmRSS can occur before the last CUDA reservation.
    need(max(cuda + hwm, rss) <= total <= min(cuda + rss, BUDGET) and 0 < sweep["wall_s"] <= SOFT_S
         and cuda <= memory["gpu_envelope_bytes"] and rss <= memory["rss_bytes"],
         f"{part['name']}: sweep limits or memory evidence")
    return sweep, dict(memory, host=host, peak_bytes=peaks["conservative_uma"], wall_s=sweep["wall_s"])


def check_part(spec, here):
    """The output of one B2 job: its receipt, each file by digest, and each number."""
    doc = read(here / "part.json")
    need(doc["budget"] == spec["budget"], "another attempt budget")
    part, name = spec["part"], spec["part"]["name"]
    need(doc["schema"] == "dsv41.b2_part.v2" and doc["part"] == part and doc["env"]["WSC_HOST"] == spec["host"]["name"] in spec["b2"]["hosts"], f"{name}: another part or host")
    runtime = spec["host"]["pins"]
    need([doc["env"].get(k) for k in ("WSC_IMAGE_ID", "WSC_WHEEL_SHA")] == [runtime["image_id"], runtime["wheel_sha256"]],
         f"{name}: wrong B2 image or wheel")
    have = {p.name for p in here.iterdir()} - {"part.json"}
    want = {"head.safetensors", "head.meta.json"} if part["layers"] is None else {f"b2_{l:02d}.json" for l in range(*part["layers"])}
    need(have == set(doc["files"]) == want | {doc["sweep"]} and all(file_sha(here / k) == v for k, v in doc["files"].items()), f"{name}: a file is missing, foreign or changed")
    sweep, _ = part_memory(doc, here)
    pins, method, d = spec["pins"], spec["evidence_doc"]["b2"], sweep["identity"]["draw"]
    provenance = b2_draw_disjoint_provenance(spec["capture"]["sha256"], spec["generation_id"])
    need("disjoint" in d and d["disjoint"] is None and codec.encoded(d.get("disjoint_provenance"))
         == codec.encoded(doc.get("draw_disjoint_provenance")) == codec.encoded(provenance),
         f"{name}: invalid draw disjointness provenance")
    check_method(method)
    actual = sweep_method(pins, spec["b2"])
    need(codec.encoded(actual) == codec.encoded({k: method[k] for k in actual}), f"{name}: method differs from decision")
    need((sweep["identity"]["generation_id"], sweep["identity"]["identity_sha256"], sweep["rows"]) == (spec["generation_id"], spec["evidence_doc"]["identity_sha256"], part["rows"]), f"{name}: the sweep is of another generation or shard")
    need([d["sha256"], d["rows"], d["role"], sweep["seed"], sweep["probes"], sweep["seq_len"]] == [method["draw_sha256"], part["rows"], method["draw_role"], method["seed"], method["probes"], method["seq_len"]], f"{name}: another draw or method")
    active = spec["b2"]["active"]["{}:{}".format(*part["rows"])]
    need({k: sweep["digests"][k] for k in ("config_sha256", "index_sha256")} == checkpoint(pins["source"]) and type(sweep["active_targets"]) is int and sweep["active_targets"] == active, f"{name}: another checkpoint, or not {active} active targets")
    last = part["layers"] is not None and part["layers"][0] == 0
    directory = state_dir(here if part["layers"] is None else Path(spec["forward"]))
    previous = spec["state"]
    need(sweep["env"] == doc["env"] and sweep["args"]["state"] == directory
         and (previous is None if part["layers"] is None else previous["dir"] == directory
              and sweep["args"]["handoff_sha256"] == previous["sha256"]), f"{name}: foreign runtime or input state")
    sha = check.mapping(sweep.get("handoff", {}), where=f"{name}: handoff").get("sha256")
    need((sha is None if last else is_digest(sha)) and doc["state"] == dict(dir=directory, sha256=sha),
         f"{name}: invalid state or handoff")
    expected, _ = load_dsv41_json(spec["expected"]["path"], spec["expected"]["sha256"]) if part["layers"] else ({}, None)
    for l in range(*part["layers"] or (0, 0)):
        check_layer(name, l, read(here / f"b2_{l:02d}.json"), part, spec["evidence_doc"], expected, spec["layers"], spec["b2"]["experts_per_token"])
    return doc


def check_pilot(spec):
    """One forward part and one cut of the first shard passed all checks within the limits. Only then may the other shards start.

    For incremental B2, also verifies ``contributing`` parity and ``pilot_check_formats`` replay against the pinned base receipt
    on the pilot cut before releasing the remaining cuts and shards."""
    docs = [load_dsv41_json(ref["path"], ref["sha256"])[0] for ref in spec["parts"]]
    need([b2_shape(d["part"]) for d in docs] == ["b2_forward", "b2_reverse"]
         and docs[0]["part"]["rows"] == docs[1]["part"]["rows"] and docs[0]["env"]["WSC_HOST"] == docs[1]["env"]["WSC_HOST"],
         "B2 pilot needs the forward and first reverse on one host and shard")
    parts = {d["part"]["name"]: part_memory(d, Path(ref["path"]).parent)[1] for ref, d in zip(spec["parts"], docs)}
    need(len(parts) == 2, "duplicate pilot part")
    out = dict(schema="dsv41.b2_pilot.v2", process_budget_bytes=BUDGET, limit_s=SOFT_S, parts=parts)
    if "pilot_check_formats" in spec:
        rev_ref, rev_doc = spec["parts"][1], docs[1]
        need(rev_doc["part"].get("pilot_check") is True, "incremental B2 pilot reverse part missing pilot_check flag")
        pilot_set = frozenset(spec["pilot_check_formats"])
        need(bool(pilot_set), "incremental B2 pilot requires non-empty pilot_check_formats")
        decision = read_dsv41_decision(spec["decision"]["path"], spec["decision"]["sha256"])
        need(decision["schema"] == DECISION_SCHEMA_V2, "incremental B2 pilot requires decision v2")
        base_dec = read_dsv41_decision(spec["base_decision"]["path"], spec["base_decision"]["sha256"])
        need(spec["base_decision"]["sha256"] == decision["base_decision_sha256"]
             and base_dec["evidence"] == decision["base_evidence"],
             "incremental B2 pilot base_decision mismatch")
        base_r, _ = load_dsv41_json(spec["base_receipt"]["path"], spec["base_receipt"]["sha256"])
        rows = rev_doc["part"]["rows"]
        shard = "{:03d}_{:03d}".format(*rows)
        need(base_r.get("schema") == "prismaquant.pqx_b2_pool.v2" and base_r.get("evidence") == decision["base_evidence"]
             and base_r.get("rows") == rows and base_r.get("active_targets") == spec["active"],
             f"{shard}: pilot base receipt does not match decision v2 base_evidence")
        expected, _ = load_dsv41_json(spec["expected"]["path"], spec["expected"]["sha256"])
        rev_dir = Path(rev_ref["path"]).parent
        checked, active_checked, seen_formats, active_seen_formats, max_rel = 0, 0, set(), set(), 0.0
        for l in range(*rev_doc["part"]["layers"]):
            file = f"b2_{l:02d}.json"
            need(is_digest(rev_doc["files"].get(file)), f"{shard}: missing pilot layer digest {file}")
            r, _ = load_dsv41_json(rev_dir / file, rev_doc["files"][file])
            for leaf, count in r["b2"]["contributing"].items():
                need(base_r["contributing"].get(leaf) == count,
                     f"{shard}: pilot contributing mismatch on {leaf}: {count!r} != {base_r['contributing'].get(leaf)!r}")
            for layer_id in r["b2"]["layers"]:
                pmenu = expected[str(layer_id)].get("pilot_menu", {})
                for leaf, fmts in pmenu.items():
                    for pf in fmts:
                        if pf in pilot_set:
                            need(leaf in r["b2"]["b2"] and pf in r["b2"]["b2"][leaf],
                                 f"{shard}: pilot cell {leaf}|{pf} missing from pilot reverse part")
                            need(leaf in base_r["b2"] and pf in base_r["b2"][leaf],
                                 f"{shard}: pilot cell {leaf}|{pf} missing from base receipt")
                            rel = _check_pilot_replay_value(r["b2"]["b2"][leaf][pf], base_r["b2"][leaf][pf], f"{shard}: {leaf}|{pf}")
                            max_rel = max(max_rel, rel)
                            seen_formats.add(pf)
                            checked += 1
                            if r["b2"]["contributing"].get(leaf, 0) > 0:
                                active_seen_formats.add(pf)
                                active_checked += 1
        need(checked > 0 and seen_formats == pilot_set,
             f"{shard}: pilot replay verified {sorted(seen_formats)}, expected {sorted(pilot_set)}")
        need(active_seen_formats == pilot_set,
             f"{shard}: pilot replay had zero positive-contributing cells for {sorted(pilot_set - active_seen_formats)}")
        out["pilot_replay"] = dict(checked=checked, active_checked=active_checked, formats=sorted(seen_formats),
                                   max_rel_err=max_rel, rtol=PILOT_REPLAY_RTOL)
    return out


def b2_pilot(spec, output):
    write_dsv41_json(output / "pilot.json", check_pilot(spec))


def joined_receipts(spec):
    """Rebuild the exact receipt bytes and manifest from the accepted part pins.

    When ``routed_formats_filter`` is set, merges each shard's incremental delta cells with its pinned base receipt within the shard and
    leaf, verifying exact ``contributing`` parity across all leaves, exact base render equality, pilot replay within ``PILOT_REPLAY_RTOL``
    (zero matching only ``+0.0``) with positive-contributing coverage on ``pilot_check_formats``, disjoint cell union, and full merged-pool
    render coverage."""
    need(set(spec["shards"]) == {"{:03d}_{:03d}".format(*map(int, key.split(":"))) for key in spec["b2"]["active"]},
         "B2 receipt shards differ from the draw")
    routed_filter = spec["b2"].get("routed_formats_filter")
    if routed_filter is None:
        receipts, total = {}, 0
        for shard, refs in spec["shards"].items():
            got, rows = dict(renders={}, contributing={}, b2={}), None
            for ref in refs:
                need(is_digest(ref["sha256"]), "missing B2 part digest")
                doc, _ = load_dsv41_json(ref["path"], ref["sha256"])
                rows = doc["part"]["rows"]
                need("{:03d}_{:03d}".format(*rows) == shard, "B2 part belongs to another shard")
                for l in range(*doc["part"]["layers"]):
                    file = f"b2_{l:02d}.json"
                    need(is_digest(doc["files"][file]), "missing layer digest")
                    r, _ = load_dsv41_json(Path(ref["path"]).parent / file, doc["files"][file])
                    for k, v in got.items():
                        need(not set(v) & set(r["b2"][k]), f"{shard}: layer {l} repeats {k}")
                        v |= r["b2"][k]
            active = spec["b2"]["active"]["{}:{}".format(*rows)]
            if "refinement" in spec:
                prior = spec["refinement"]
                prev, _ = load_dsv41_json(**prior["receipts"][shard])
                original = read_dsv41_decision(**prior["decision"], wave=True)
                need(prev["schema"] == "prismaquant.pqx_b2_pool.v2" and prev["evidence"] == original["evidence"]
                     and prev["rows"] == rows and prev["active_targets"] == active and prev["contributing"] == got["contributing"]
                     and prev["b2"].keys() == got["b2"].keys() and prev["renders"].keys().isdisjoint(got["renders"]),
                     f"{shard}: prior wave differs from the refinement")
                check_decision_v2_agreement(spec["evidence_doc"], prev["evidence"], need, "sparse wave")
                got["renders"].update(prev["renders"])
                for leaf, cells in prev["b2"].items():
                    need(cells.keys().isdisjoint(got["b2"][leaf]), f"{leaf}: duplicate wave score")
                    got["b2"][leaf].update(cells)
            total += active
            receipt = dict(got, schema="prismaquant.pqx_b2_pool.v2", evidence=spec["evidence_doc"], rows=rows, active_targets=active)
            receipts[f"b2_{shard}"] = bytes_sha256hex(encode_dsv41_json(receipt))
            yield f"receipt/{shard}", f"receipts/b2_{shard}.json", receipt
        manifest = dict(schema="dsv41.b2_manifest.v2", decision_sha256=spec["decision"]["sha256"], active_targets=total, receipts=receipts)
        if "bound" in spec["evidence_doc"]:
            bound = spec["evidence_doc"]["bound"]
            manifest["draw_disjoint_provenance"] = b2_draw_disjoint_provenance(bound["capture_manifest_sha256"], bound["generation_id"])
        yield "manifest", "B2_MANIFEST.json", manifest
        return

    decision = read_dsv41_decision(spec["decision"]["path"], spec["decision"]["sha256"])
    need(decision["schema"] == DECISION_SCHEMA_V2 and decision["evidence"] == spec["evidence_doc"],
         "incremental B2 join requires matching prismaquant.pqx_release_decision.v2")
    base_dec_ref = spec["b2"]["base_decision"]
    base_dec = read_dsv41_decision(base_dec_ref["path"], base_dec_ref["sha256"])
    need(base_dec_ref["sha256"] == decision["base_decision_sha256"] and base_dec["evidence"] == decision["base_evidence"],
         "incremental B2 join base_decision mismatch")
    expected, _ = load_dsv41_json(spec["expected"]["path"], spec["expected"]["sha256"])
    full_menu, full_renders, base_renders = {}, {}, {}
    for entry in expected.values():
        full_menu |= entry["full_menu"]
        full_renders |= entry["full_renders"]
        base_renders |= entry["base_renders"]
    filter_set = frozenset(routed_filter)
    pilot_set = frozenset(spec["b2"].get("pilot_check_formats", ()))
    need(bool(pilot_set), "incremental B2 join requires non-empty pilot_check_formats")
    receipts, total, pilot_checked, pilot_seen_formats, pilot_active_formats = {}, 0, 0, set(), set()
    for shard, refs in spec["shards"].items():
        base_ref = spec["b2"]["base_receipts"][shard]
        base_r, _ = load_dsv41_json(base_ref["path"], base_ref["sha256"])
        rows_expected = [int(x) for x in shard.split("_")]
        active = spec["b2"]["active"]["{}:{}".format(*rows_expected)]
        need(base_r.get("schema") == "prismaquant.pqx_b2_pool.v2" and base_r.get("evidence") == decision["base_evidence"]
             and base_r.get("rows") == rows_expected and base_r.get("active_targets") == active,
             f"{shard}: base receipt does not match decision v2 base_evidence")
        need(base_r.get("renders") == base_renders, f"{shard}: base receipt renders differ from sealed base pool")
        got, pilot_seen, rows = dict(renders={}, contributing={}, b2={}), {}, None
        for ref in refs:
            need(is_digest(ref["sha256"]), "missing B2 part digest")
            doc, _ = load_dsv41_json(ref["path"], ref["sha256"])
            rows = doc["part"]["rows"]
            need(rows == rows_expected, "B2 part belongs to another shard")
            is_pilot = bool(doc["part"].get("pilot_check"))
            for l in range(*doc["part"]["layers"]):
                file = f"b2_{l:02d}.json"
                need(is_digest(doc["files"][file]), "missing layer digest")
                r, _ = load_dsv41_json(Path(ref["path"]).parent / file, doc["files"][file])
                for k in ("contributing", "b2"):
                    need(not set(got[k]) & set(r["b2"][k]), f"{shard}: layer {l} repeats {k}")
                    got[k] |= r["b2"][k]
                for rf, rsha in r["b2"]["renders"].items():
                    if rf in got["renders"]:
                        need(got["renders"][rf] == rsha, f"{shard}: conflicting render digest for {rf}")
                    else:
                        got["renders"][rf] = rsha
                if is_pilot and pilot_set:
                    for leaf, by in r["b2"]["b2"].items():
                        for pf in pilot_set:
                            if pf in by:
                                pilot_seen[leaf, pf] = by[pf]
        need(got["contributing"] == base_r["contributing"], f"{shard}: contributing counts differ from base receipt")
        for (leaf, pf), val in pilot_seen.items():
            need(leaf in base_r["b2"] and pf in base_r["b2"][leaf], f"{shard}: pilot cell {leaf}|{pf} missing from base")
            base_val = base_r["b2"][leaf][pf]
            _check_pilot_replay_value(val, base_val, f"{shard}: {leaf}|{pf}")
            pilot_seen_formats.add(pf)
            pilot_checked += 1
            if got["contributing"].get(leaf, 0) > 0:
                pilot_active_formats.add(pf)
        merged_renders = dict(base_r["renders"])
        for rf, rsha in got["renders"].items():
            if rf in merged_renders:
                need(merged_renders[rf] == rsha, f"{shard}: render digest mismatch on {rf}")
            else:
                merged_renders[rf] = rsha
        need(merged_renders == full_renders, f"{shard}: merged renders differ from merged pool")
        merged_b2 = {}
        for leaf, full_fs in sorted(full_menu.items()):
            base_cells = dict(base_r["b2"].get(leaf, {}))
            delta_cells = {fmt: val for fmt, val in got["b2"][leaf].items() if fmt in filter_set}
            extra = set(got["b2"][leaf]) - filter_set - pilot_set
            need(not extra, f"{shard}: unexpected delta format(s) on {leaf}: {sorted(extra)}")
            need(set(base_cells).isdisjoint(delta_cells), f"{shard}: duplicate B2 cell on {leaf}")
            merged_leaf = base_cells | delta_cells
            need(sorted(merged_leaf) == full_fs, f"{shard}: merged formats differ from full menu on {leaf}")
            merged_b2[leaf] = merged_leaf
        total += active
        receipt = dict(renders=merged_renders, contributing=got["contributing"], b2=merged_b2,
                       schema="prismaquant.pqx_b2_pool.v2", evidence=spec["evidence_doc"], rows=rows, active_targets=active)
        receipts[f"b2_{shard}"] = bytes_sha256hex(encode_dsv41_json(receipt))
        yield f"receipt/{shard}", f"receipts/b2_{shard}.json", receipt
    need(pilot_checked > 0 and pilot_seen_formats == pilot_set,
         f"pilot_check_formats verified {sorted(pilot_seen_formats)}, expected {sorted(pilot_set)}")
    need(pilot_active_formats == pilot_set,
         f"pilot_check_formats had zero positive-contributing cells for {sorted(pilot_set - pilot_active_formats)}")
    manifest = dict(schema="dsv41.b2_manifest.v2", decision_sha256=spec["decision"]["sha256"],
                    base_decision_sha256=decision["base_decision_sha256"], active_targets=total, receipts=receipts)
    if "bound" in spec["evidence_doc"]:
        bound = spec["evidence_doc"]["bound"]
        manifest["draw_disjoint_provenance"] = b2_draw_disjoint_provenance(bound["capture_manifest_sha256"], bound["generation_id"])
    yield "manifest", "B2_MANIFEST.json", manifest


def b2_receipts(spec, output):
    (output / "receipts").mkdir(parents=True)
    for _, name, doc in joined_receipts(spec):
        write_dsv41_json(output / name, doc)


# ---- the workers of the CPU stages ---------------------------------------------------------------------------------------


def verify_capture(spec, output):
    """Read the finished capture: each digest, marker and length. Then write the plan of the pool."""
    g, done = open_capture(spec["capture"]["root"], spec["capture"]["sha256"], spec["pins"], files=True)
    need(spec["capture"].get("generation_id", g["generation_id"]) == g["generation_id"], f"generation {g['generation_id']}")
    write_dsv41_json(output / "capture.json", dict(schema="dsv41.capture_input.v1", root=spec["capture"]["root"], manifest_sha256=spec["capture"]["sha256"], generation_id=g["generation_id"], identity_sha256=g["identity_sha256"], parts=sorted(done)))
    write_dsv41_json(output / "plan.json", spec["plan"])


STATE = Path("/var/tmp/pq-dsv41-state")


def state_dir(forward):
    """The forward output path ends in the node key, attempt and result."""
    key, number = forward.parent.parent.name, forward.parent.name
    need(forward.name == "result" and is_digest(key) and re.fullmatch("[1-9][0-9]*", number), "not the state of a B2 shard")
    return str(NVME / f"b2-{key}-{number}")


def drop_attempts(forward):
    prefix, _, attempt = Path(state_dir(forward)).name.rpartition("-")
    for path in STATE.glob(prefix + "-*"):
        suffix = path.name[len(prefix) + 1:]
        if re.fullmatch("[1-9][0-9]*", suffix) and int(suffix) <= int(attempt):
            shutil.rmtree(path)


def drop_state(spec, output):
    """Remove only this forward attempt and its predecessors on the selected host."""
    drop_attempts(Path(spec["forward"]))
    write_dsv41_json(output / "dropped.json", dict(schema="dsv41.b2_dropped.v1", shard=spec["shard"]))


def _verify_wave_inputs(spec):
    """Recheck direct file pins after the cold verifier releases the pool and DP tables."""
    if spec["op"] == "wave_decision":
        pins = [spec["plan"], spec["pool"], spec["wave_inputs"]["plan_inputs"], *([spec["refinement"]["selection"]] if "refinement" in spec else [])]
    elif spec["op"] in PROBE_OPS:
        from .pqx_dsv41_probe_select import file_pins
        pins = file_pins(spec)
    else:
        pins = [spec["plan"], spec["pool"], spec["draw"], spec["decision"], spec["manifest"], spec["policy"]["solve"]["plan_inputs"], *spec["receipts"].values()]
    for ref in pins:
        need(file_sha(Path(ref["path"])) == ref["sha256"], f"changed wave input {ref['path']}")


def wave_outputs(spec):
    if spec["op"] == "winner_depth":
        return dict(depth=check_winner_depth(spec))
    if spec["op"] in PROBE_OPS:
        from . import pqx_dsv41_probe_select
        return getattr(pqx_dsv41_probe_select, spec["op"])(spec)
    if spec["op"] != "wave_decision":
        from .pqx_sparse_wave import derive_sparse_frontier
        return derive_sparse_frontier(spec, read_dsv41_decision(**spec["decision"], wave=True))
    from .pqx_sparse_wave import check_release

    plan, pool = open_pool(spec)
    release, sha = load_dsv41_json(**spec["wave_inputs"]["plan_inputs"])
    selection = spec.get("refinement")
    expected = spec["wave_inputs"]["plan_sha256"]
    if selection:
        record, _ = load_dsv41_json(**selection["selection"])
        need(record["plan_sha256"] == expected and record["inputs"]["receipts"] == selection["receipts"],
             "foreign sparse selection")
        expected = record["expanded_plan_sha256"]
    need(pool.bound["plan_sha256"] == expected, "wave plan digest mismatch")
    identity = generation(Path(spec["capture"]["root"]) / "GENERATION.json", spec["pins"])["identity_sha256"]
    _, roster = _pool_roster(spec, plan, pool)
    evidence = b2_facts(spec, plan, pool, identity, roster)
    check_release(release, plan, evidence)
    return dict(decision=dict(schema=WAVE_DECISION, plans={release["release_topology"]: sha}, evidence=evidence,
                              selection_sha256=selection and selection["selection"]["sha256"]))


def run_wave_stage(spec, output):
    for name, doc in wave_outputs(spec).items():
        write_dsv41_json(output / f"{name}.json", doc)


def probe_solve(spec, output, run_stage):
    from .pqx_dsv41_probe_select import build_probe_solve_artifacts
    build_probe_solve_artifacts(spec, output, *open_pool(spec), run_stage)


CPU = {"capture": verify_capture, "depth": depth_gate, "seal": seal_pool, "decision": b2_decision, "preload": preload_cut,
       "pilot": b2_pilot, "receipts": b2_receipts, "drop": drop_state, **dict.fromkeys(PROBE_OPS, run_wave_stage), "probe_solve": probe_solve,
       **dict.fromkeys(("wave_decision", "select", "sparse_solve"), run_wave_stage)}


# ---- acceptance ----------------------------------------------------------------------------------------------------------


def _check_producer(doc, spec):
    """The host, image, wheel, capture and code of a producer record are those of its request."""
    kind = spec["policy"][doc["host"]]["kind"]
    need(doc["capture"] == spec["capture"] and doc["job"]["exit"] == 0 and [doc["env"]["WSC_IMAGE_ID"], doc["env"]["WSC_WHEEL_SHA"]] == [spec["host_pins"][kind][k] for k in ("image_id", "wheel_sha256")], f"{spec['unit']['id']}: another capture, image or wheel")
    need(doc["host"] == doc["env"]["WSC_HOST"] == spec["host"]["name"] == spec.get("pilot_host", doc["host"]) and doc["code_sha256"] == spec["code_sha256"], "another encode host or worker")


def check_probe(doc, spec, files=()):
    """A probe document is complete, and it is that of its request."""
    from .pqx_dsv41_probe import validate_probe_doc

    unit = spec["unit"]
    validate_probe_doc(doc, layer=unit["layer"], codec=spec["codec"], rates=unit["rates"], blocks=spec["settings"]["blocks"], experts=len(unit["expert_ids"]),
                       capture_manifest_sha256=spec["capture"]["sha256"], code_sha256=spec["code_sha256"], files=files)
    check_unit(doc | dict(unit=unit))
    _check_producer(doc, spec)


def accept_dsv41(stage, spec, output, run_stage=None):
    """Check the output of a stage again in the controller. Return its named, pinned files. ``run_stage`` is the campaign CLI, for the release solve."""
    ref = lambda name: dict(path=str(output / name), sha256=file_sha(output / name))
    op = spec["op"]
    if CPU.get(op) == run_wave_stage:
        outputs = {}
        for role, doc in wave_outputs(spec).items():
            item = ref(f"{role}.json")
            need(item["sha256"] == bytes_sha256hex(encode_dsv41_json(doc)), f"another wave {role}")
            outputs[role] = item
        return outputs
    if op == QM:
        path = output / "measurement.json"
        doc, sha = load_dsv41_json(path)
        case, settings = spec["case"], spec["qm"]
        if case["arm"] == "ablation":
            info = doc["reference"]
            need(doc["schema"] == "dsv41.route_ablation.v1" and doc["layer"] == case["layer"]
                 and doc["routed_bpw"] == case["rate"] and len(doc["router_delta_ci95"]) == 2
                 and all(doc["mode_4"][mode]["layer"] == 39 for mode in ("fixed", "live_router", "live_both", "routes_only")),
                 "incomplete route ablation")
        else:
            info, v = doc["measurement"], doc["verification"]
            need(doc["run_digest_sha256"] == v["run_digest_sha256"] ==
                 digest({k: val for k, val in doc.items() if k not in ("verification", "run_digest_sha256")})
                 and v["verification_digest_sha256"] == digest({k: val for k, val in v.items() if k != "verification_digest_sha256"})
                 and not v.get("rejection_reasons") and v["status"] == "verified"
                 and v["exact_logit_hash_matches"] == v["sampled_public_rows"] == 6
                 and len(v["sampled_row_checks"]) == 6 and all(r["logit_hash_match"] is True for r in v["sampled_row_checks"])
                 and all(info[k] == val for k, val in case.items()), "unverified or different QuantMark arm")
        need(info["scope"] == settings["scope"] and info["provenance"] ==
             dict(prismaquant_commit=spec["commit"], image_digest=settings["image_digest"]), "different QM worker")
        return dict(measurement=dict(path=str(path), sha256=sha))
    if op in ("probe", "encode", "parity"):
        doc = read(output / dict(probe="probe.json", encode="unit.json", parity="parity.json")[op])
        need(doc["budget"] == spec["budget"], "another attempt budget")
    if op == "capture":
        doc = read(output / "capture.json")
        need(read(output / "plan.json") == spec["plan"] and doc["manifest_sha256"] == spec["capture"]["sha256"], "another plan or capture")
        return dict(capture=ref("capture.json"), plan=ref("plan.json"))
    if op == "probe":
        files = [str(p.relative_to(output)) for p in output.rglob("*") if p.is_file()]
        check_probe(doc, spec, files)
        need(files == ["probe.json"], f"{spec['unit']['id']}: a probe has one document: {files[:4]}")
        return dict(probe=ref("probe.json"))
    if op == "probe_solve":
        from .pqx_dsv41_probe_select import check_probe_solve
        need(read(output / "solve.json") == check_probe_solve(spec, output, *open_pool(spec), run_stage), "another probe solve")
        return dict(solve=ref("solve.json"))
    if op == "encode":
        unit = spec["unit"]
        host = spec["policy"].get(doc["host"], {})
        plan = encode_plan(spec)
        need(not uses_mxl1(plan, unit) or host.get("kind") == "spark", "MXL1 requires native sm_121a")
        admits(spec["policy"], doc["host"], "encode", unit["kind"], admission_span(unit))
        check_unit(doc)
        got = check_unit_files(output, unit, plan, spec["guard"], spec["digests"], doc["bind"], allow_v11=spec_allows_v11(spec))
        need(doc["schema"] == "dsv41.encode_unit.v1" and doc["unit"] == unit and doc["bind"]["unit"] == unit["id"] and all(doc[k] == v for k, v in got.items()) and doc["read_back"] == len(got["files"]), f"{unit['id']}: the record is not that of its files")
        _check_producer(doc, spec)
        return dict(unit=ref("unit.json"))
    if op == "parity":
        need(doc["env"]["WSC_HOST"] == spec["host"]["name"], "another parity host")
        check_parity(f"parity of layer {spec['layer']} on {spec['family']}", doc, spec, _units(spec["units"]))
        return dict(parity=ref("parity.json"))
    if op == "depth":
        doc = read(output / "depth_gate.json")
        need(doc == check_depth(spec), "another depth gate")
        return dict(depth=ref("depth_gate.json"))
    if op == "seal":
        manifest = output / "pool/POOL_MANIFEST.json"
        m, sha = load_dsv41_json(manifest)
        plan_doc, plan_sha = load_dsv41_json(**spec["plan"])
        need(m["bound"]["plan_sha256"] == plan_sha and m.get("numeric_contract") == plan_doc.get("numeric_contract"),
             "pool encoder contract or plan mismatch")
        if is_sparse_plan(plan_doc):
            pool = Pool(manifest.parent, sha, plan_doc, spec["pins"]["guard"], checkpoint(spec["pins"]["source"]))
            seed = _prior_seed(spec) if "prior_seed" in spec else None
            need(pool.bound == dict(manifest_sha256=spec["code_sha256"], capture_manifest_sha256=spec["capture"]["sha256"],
                                    plan_sha256=spec["plan"]["sha256"], depth_receipt_sha256=spec["depth"]["sha256"],
                                    generation_id=spec["generation_id"], pool=str(manifest.parent), **({SEED_CODE: digest(seed["code_sha256"])} if seed else {}))
                 and m.get("native_source") == spec.get("native_source") and m.get("prior_seed") == seed and m.get("fleet") == _producer_fleet(spec).get("fleet"), "foreign sparse seal")
            for name, u in pool.units.items():
                record = pool.record(u)
                need(record["unit_record_sha256"] == (u["seed"] if "seed" in u else spec["units"][name])["sha256"], f"{name}: another accepted unit")
                # A later hard link changes ctime, too. Rehash on any change since the seal read the bytes.
                here = pool.root / name
                if record.get("payload_stamps") != {f: _file_stamp(here / f) for f in record["files"]}:
                    pool.check_files(u, record, preload=True)
        elif spec.get("base_pool") is not None:
            want_units = {u["id"] for u in plan_doc["units"]}
            need(m["units"].keys() == want_units and "base_pool" in m
                 and m["bound"]["pool"] == str(output / "pool") and m["bound"]["depth_receipt_sha256"] == spec["depth"]["sha256"],
                 "another merged pool")
        else:
            need(m["units"].keys() == spec["units"].keys() and m["bound"]["pool"] == str(output / "pool") and m["bound"]["depth_receipt_sha256"] == spec["depth"]["sha256"], "another pool")
        return dict(pool=dict(path=str(manifest), sha256=sha))
    if op == "decision":
        need(read(output / "evidence.json") == read_dsv41_decision(**spec["decision"], wave="wave_inputs" in spec)["evidence"], "another decision")
        return dict(evidence=ref("evidence.json"), expected=ref("expected.json"))
    if op == "preload":
        doc, sha = load_dsv41_json(output / "preload.json")
        need(codec.encoded(doc) == codec.encoded(_preload_receipt(spec, warm=False)), "invalid preload receipt")
        return dict(preload=dict(path=str(output / "preload.json"), sha256=sha))
    if op == "b2":
        check_part(spec, output)
        return dict(part=ref("part.json"))
    if op == "pilot":
        need(read(output / "pilot.json") == check_pilot(spec), "another B2 pilot")
        return dict(pilot=ref("pilot.json"))
    if op == "drop":
        need(read(output / "dropped.json")["shard"] == spec["shard"], "another shard")
        return dict(dropped=ref("dropped.json"))
    need(op == "receipts", "unknown B2 operation")
    outputs = {}
    for role, name, doc in joined_receipts(spec):
        sha = bytes_sha256hex(encode_dsv41_json(doc))
        need(file_sha(output / name) == sha, f"another B2 {role}")
        outputs[role] = dict(path=str(output / name), sha256=sha)
    need({p.name for p in (output / "receipts").iterdir()} == {f"b2_{s}.json" for s in spec["shards"]}, "foreign B2 receipt")
    return outputs


# ---- the recipe and the graph --------------------------------------------------------------------------------------------


def _check_target(docs, until):
    if "probe" in docs:
        need(until in PROBE_TARGETS and "encode" in docs and not {"pool", "sparse_policy"} & docs.keys(), f"a probe recipe needs an encode plan and one of the targets {PROBE_TARGETS}")
        return
    need(until != "dsv41_probe", "the probe target needs a probe policy")
    if until in ("dsv41_select", "dsv41_solve"):
        need("sparse_policy" in docs, "sparse target needs a sparse_policy")
    if until == QM:
        need("qm" in docs and not {"pool", "capture", "encode", "b2"} & docs.keys(), "QM needs a separate pinned recipe")
        return
    if "pool" in docs:
        need("sparse_policy" not in docs, "sparse waves need a capture and encode plan")
        need(until in ("dsv41_b2_pilot", "dsv41_b2") and "b2" in docs, "pool requires a B2 target and b2 settings")
    else:
        need("encode" in docs, "missing encode section")


def _check_dsv41_encode(encode, *, probe=False):
    sparse = "selective_manifests" in check.mapping(encode, where="encode")
    required = {"menus", "experts", "o_groups", "selective_manifests" if sparse else "experts_per_unit"}
    optional = {"depth_layers", "paired_l2", "allow_v11", "codec_family"}
    if probe:  # The winners and the prior seed give the units.
        required, optional = {"menus", "experts", "o_groups", "allow_v11", "codec_family"}, {"depth_layers"}
    elif sparse:
        refs = encode["selective_manifests"]
        need(isinstance(refs, list) and refs, "selective_manifests needs an ordered list of pins")
    else:
        optional |= {"base_pool", "base_depth"}
    need(required <= encode.keys() <= required | optional, "missing or unknown encode setting")
    if "allow_v11" in encode:
        need(type(encode["allow_v11"]) is bool, "encode.allow_v11 must be a boolean")
    if "base_pool" in encode or "base_depth" in encode:
        need("base_pool" in encode and "base_depth" in encode, "delta encode requires both base_pool and base_depth")
        need("paired_l2" not in encode, "delta encode inherits paired L2 via base_depth and does not set paired_l2")


def _pool_input_refs(section, base=Path()):
    section = check.mapping(section, where="pool")
    need({"plan", "pool"} <= section.keys() <= {"schema", "plan", "pool"}
         and section.get("schema", "dsv41.pool_input.v1") == "dsv41.pool_input.v1", "invalid pool input schema or fields")
    refs = {k: _file_pin(section[k], k, base) for k in ("plan", "pool")}
    for ref in refs.values():
        ref["path"] = str(_pool_file(ref["path"]))
    return refs


def _pool_input(docs, base=Path(), gen=None):
    refs = _pool_input_refs(docs["pool"], base)
    check_b2_mounts(docs["runtime"], (Path(refs["pool"]["path"]).parent, refs["plan"]["path"]))
    if "encode" in docs:
        _check_dsv41_encode(docs["encode"])
    plan, _ = open_pool(dict(docs, **refs, generation_id=docs["capture"]["generation_id"]), gen)
    docs["pool"] = refs
    return plan


def recipe(path, until):
    """``(raw recipe, documents)``. Each section is a file pin, and only the sections of the target are read."""
    raw = Path(path).read_bytes()
    doc, docs = parse_dsv41_json(raw, str(path)), {}
    if until == QM:
        from .dag_flux_backend import GpuAdmission

        need(doc.keys() == {"schema", "pins", "execution", "qm"} and doc["schema"] == SCHEMA
             and doc["pins"]["sha256"] == QM_PINS, "expected the pinned QM recipe")
        for key in ("pins", "execution", "qm"):
            ref = _file_pin(doc[key], key, Path(path).resolve().parent)
            docs[key], _ = load_dsv41_json(**ref)
            if key == "pins":
                docs["pins_file"] = ref["path"]
        docs["gpu_admission"] = GpuAdmission.from_execution(docs["execution"], Path(path).parent, docs["qm"]["hosts"])
        need(docs["gpu_admission"] is not None, "GPU stages require io_gate_path and admission_path")
        return raw, docs
    need(isinstance(doc, dict) and doc["schema"] == SCHEMA and doc.keys() <= {"schema", "capture", *SECTIONS}, "unknown recipe section")
    base = Path(path).parent
    pool_base = base
    encode_base = base
    b2_base = base
    _check_target(doc, until)
    for name, first in SECTIONS.items():
        if name not in doc and (name in ("pool", "encode", "sparse_policy", "probe") or name == "b2" and "probe" in doc):
            continue
        if TARGETS.index(first) <= TARGETS.index(until):
            ref = _file_pin(doc.get(name), name, base)
            if name == "pool":
                pool_base = _pool_file(ref["path"]).parent
            elif name == "encode":
                encode_base = Path(ref["path"]).parent
            elif name == "b2":
                b2_base = Path(ref["path"]).parent
            if name == "sparse_policy":
                from .pqx_sparse_wave import read_policy
                docs[name] = read_policy(ref, _file_pin, docs["execution"])
            elif name == "probe":
                from .pqx_dsv41_probe_select import read_probe_policy
                docs[name] = read_probe_policy(ref, _file_pin)
                need(docs[name]["skip_refine_b2"] or "b2" in doc, "a B2 of the winners needs a b2 section")
            else:
                docs[name], _ = load_dsv41_json(**ref)
    capture = check.mapping(doc["capture"], where="capture")
    need(capture.keys() == {"root", "sha256", "generation_id"} and is_digest(capture["sha256"]), "capture needs a root, the SHA-256 of its manifest and a generation_id")
    docs["capture"] = dict(capture, root=str(base / capture["root"]))
    if "b2" in docs:
        check_b2_inputs(docs)
    docs["capture"]["root"] = str(Path(docs["capture"]["root"]).resolve())
    from .dag_flux_backend import GpuAdmission

    pins = docs["pins"]
    sparks = (host for host, policy in pins["fleet"].items() if policy["kind"] == "spark")
    docs["gpu_admission"] = GpuAdmission.from_execution(docs["execution"], Path(path).parent, sparks)
    need(until == "dsv41_capture" or docs["gpu_admission"] is not None, "GPU stages require io_gate_path and admission_path")
    pins["numerics_sha256"] = check.sha256(docs["runtime"]["numerics_sha256"], where="numerics_sha256")
    limits = {k: pins["parity"][k] for k in ("rel_m1", "rel_m32", "rel_post_down", "rel_teacher_pre_down")}
    need(limits == dict(rel_m1=2 ** -8, rel_m32=2 ** -8, rel_post_down=2 ** -8, rel_teacher_pre_down=2 ** -7), f"the parity limits are not the approved BF16 limits: {limits}")
    if "encode" in docs:
        _check_dsv41_encode(docs["encode"], probe="probe" in docs)
        if "selective_manifests" in docs["encode"]:
            refs = docs["encode"]["selective_manifests"]
            docs["encode"]["selective_manifests"] = [_file_pin(r, "selective manifest", encode_base) for r in refs]
        if "base_pool" in docs["encode"]:
            bp = _pool_input_refs(docs["encode"]["base_pool"], encode_base)
            if "b2" in docs:
                check_b2_mounts(docs["runtime"], (Path(bp["pool"]["path"]).parent, bp["plan"]["path"]))
            open_pool(dict(plan=bp["plan"], pool=bp["pool"], capture=docs["capture"], generation_id=docs["capture"]["generation_id"], pins=pins))
            docs["encode"]["base_pool"] = bp
            bd = _file_pin(docs["encode"]["base_depth"], "base_depth", encode_base)
            docs["encode"]["base_depth"] = dict(bd, path=str(Path(bd["path"]).resolve()))
    if "pool" in docs:
        _pool_input(docs, pool_base)
    if "paired_l2" in docs.get("encode", {}):
        ref = _file_pin(docs["encode"]["paired_l2"], "paired_l2", base)
        docs["encode"]["paired_l2"] = dict(ref, path=str(Path(ref["path"]).resolve()))
    if "b2" in docs:
        b2 = docs["b2"]
        need({"hosts", "draw", "draw_role", "probe_distribution", "temperature", "roster_sha256", "active", "cuts", "experts_per_token"} <= b2.keys(), "b2 needs its tuning and a release decision")
        sweep_method(pins, b2)
        if {"sparse_policy", "probe"} & docs.keys():
            need(("probe" in docs or "selective_manifests" in docs["encode"]) and not {"decision", "base_decision", "base_receipts", "routed_formats_filter"} & b2.keys(),
                 "sparse waves require selective manifests and a derived decision")
        else:
            need("decision" in b2, "b2 needs its tuning and a release decision")
            ref = _file_pin(b2["decision"], "decision", base)
            check_b2_mounts(docs["runtime"], (ref["path"],))
            ref = b2["decision"] = dict(ref, path=str(Path(ref["path"]).resolve()))
            read_dsv41_decision(**ref)
        if "routed_formats_filter" in b2:
            need("base_decision" in b2 and "base_receipts" in b2, "incremental B2 requires base_decision and base_receipts")
            bd = _file_pin(b2["base_decision"], "base_decision", b2_base)
            check_b2_mounts(docs["runtime"], (bd["path"],))
            bd = b2["base_decision"] = dict(bd, path=str(Path(bd["path"]).resolve()))
            read_dsv41_decision(bd["path"], bd["sha256"])
            check.mapping(b2["base_receipts"], where="base_receipts")
            resolved = {}
            for shard, rref in b2["base_receipts"].items():
                rr = _file_pin(rref, f"base_receipts[{shard}]", b2_base)
                check_b2_mounts(docs["runtime"], (rr["path"],))
                resolved[shard] = dict(rr, path=str(Path(rr["path"]).resolve()))
            b2["base_receipts"] = resolved
        need(set(b2["hosts"]) <= {h for h, v in pins["fleet"].items() if v["kind"] == "spark"}, "only the Sparks score")
    return raw, docs


def _bind_dsv41(docs, documents):
    """The attempt names its host, how that host encodes and, for an added host, the document that admits it."""
    def bind(request, chosen):
        host, = chosen
        v = docs["pins"]["fleet"][host]
        kind = KINDS[v["kind"]]
        spec = request["spec"]
        if spec["op"] == QM:
            spec["host"] = dict(kind, name=host, kind=v["kind"], image=spec["qm"]["image"])
            if host in documents:
                spec["host_eligibility"] = documents[host]
            return request
        is_b2 = spec["op"] == "b2"
        runtime, pins = docs["runtime"], docs["pins"]
        if is_b2:
            images, wheels, hpins = runtime["images"], runtime["wheels"], pins["hosts"]
        elif spec["op"] == "parity":
            images, wheels, hpins = parity_images(runtime), parity_wheels(runtime), parity_host_pins(pins)
        else:
            images, wheels, hpins = producer_images(runtime), producer_wheels(runtime), producer_host_pins(pins)
        spec["host"] = dict(kind, name=host, kind=v["kind"], model=docs["b2"]["hosts"][host] if is_b2 else v["model"],
                            image=images[v["kind"]], wheel=wheels[v["kind"]], pins=hpins[v["kind"]])
        if host in documents:
            spec["host_eligibility"] = documents[host]
        return request
    return bind


def graph(docs, out, until, fleet, documents, launcher, store, run_stage=None):
    """Build the DSV4.1 nodes with the fleet and storage policy of the campaign controller."""
    _check_target(docs, until)
    if "b2" in docs:
        check_b2_inputs(docs)
    execution = docs["execution"]
    revisions = execution.get("revisions", {})
    pins = docs["pins"]
    base = ResourceReq.from_dict(dict(dict(cores=4, memory_gib=8, walltime_s=1800, ttl_s=1800, placement="x86_64"), **execution["resources"]))
    need(base.output_bytes > 0 and not base.gpus and not base.io_preload, "execution.resources needs the output bytes of a CPU stage")
    from .fleet_defaults import SPARK_SHARED_GIB

    nodes, prepare = {}, {}
    contract = dict(root=Path(out) / "objects", prepare=lambda name, parents: prepare[name](parents), store=store,
                    accept=partial(accept_dsv41, run_stage=run_stage) if "probe" in docs else accept_dsv41)
    inventory = {h.host: h for h in fleet.hosts}

    def add(name, after, make, req=base, bind=None, colocate=None, cache_group=None, any_after=()):
        identity = dict(output_root=codec.sha256(str(out)), worker=worker_sha)
        # The request of a capture has its complete plan. So a fix of the price code keeps the capture and the probes after it.
        if name in ("dsv41_select", "dsv41_solve") or "probe" in docs and not req.gpus and name != "dsv41_capture":
            identity["pricing"] = solve_sha if name == "dsv41_solve" else price_sha
        if not req.gpus:
            req = replace(req, host_limit_bytes=req.memory_gib * GIB)
        nodes[name] = Node((*launcher, "--worker", stage_of(name)), after=tuple(dict.fromkeys(after)), resource_req=req, bind_host=bind, colocate=colocate, revision=revisions.get(name),
                           cache_group=cache_group, any_after=any_after, input_pins=identity,
                           verify_inputs=_verify_wave_inputs if stage_of(name) in ("dsv41_wave_decision", "dsv41_select", "dsv41_solve") else None)
        prepare[name] = make

    def check_revisions():
        unknown = revisions.keys() - nodes.keys()
        need(not unknown, f"unknown execution.revisions nodes: {sorted(unknown)}")

    def gpu(hosts, shape, estimate, output_bytes):
        amounts, drains = {}, set()
        for h in hosts:
            cap, kind = inventory[h], KINDS[pins["fleet"][h]["kind"]]
            need(cap.uma == kind["unified"] and cap.shares_per_gpu == (4 if cap.uma else 1), f"{h}: incompatible memory or GPU shares")
            bounds = execution.get("memory_bounds", {}).get(shape, {}).get(h)
            need(isinstance(bounds, dict) and bounds.keys() == {"host_limit_bytes", "vram_limit_bytes"}, f"{h}: missing memory bounds for {shape}")
            budget = booking(cap.uma, **bounds)
            size = budget["booked_gib"]
            need(0 < budget["vram_limit_bytes"] <= cap.device_bytes and size <= cap.memory_gib, f"{h}: {shape} exceeds host or device capacity")
            amounts[h] = dict(cores=kind["cores"], memory_gib=size, **bounds)
            if cap.uma and size > SPARK_SHARED_GIB:
                drains.add(h)
        pool = "gb10" if drains == amounts.keys() else None
        if not pool:
            for h in drains:
                amounts[h]["exclusive"] = h
        most = max(amounts.values(), key=lambda a: a["memory_gib"])
        default = {k: v for k, v in most.items() if k != "exclusive"}
        req = ResourceReq(**default, gpus=1, exclusive=pool, walltime_s=WALL_S, ttl_s=WALL_S, placement="gpu", filesystem=base.filesystem,
                          output_bytes=output_bytes, eligible_hosts=tuple(hosts), estimated_duration_s=estimate, per_host={h: a for h, a in amounts.items() if a != default})
        return req, _bind_dsv41(docs, documents)

    if until == QM:
        worker_sha = tree_sha(Path(__file__).parent, (*worker_files(), "pqx_dsv41_dag.py", "dsv41_qm_suite.py", "dsv41_route_ablation.py"))
        _qm_nodes(docs, add, gpu)
        need(not revisions.keys() - nodes.keys(), "unknown QM revision")
        return CampaignGraph(nodes, **contract)

    runtime, capture = docs["runtime"], docs["capture"]
    g = generation(Path(capture["root"]) / "GENERATION.json", pins)
    plan = _pool_input(docs, gen=g) if "pool" in docs else make_plan_for_spec(g["plan"], docs, gen=g)
    if not {"pool", "probe"} & docs.keys() and not is_delta_plan(plan) and until != "dsv41_capture" and plan["layers"] > max(DEPTH_LAYERS):
        need(docs["encode"].get("paired_l2"), "production depth needs paired_l2")
    worker_sha = tree_sha(Path(__file__).parent, worker_files(allow_v11=plan_allows_v11(plan), plan=plan))

    if "sparse_policy" in docs:
        price_sha = solve_sha = tree_sha(Path(__file__).parent, ("pqx_sparse_wave.py", "pqx_sparse_costs.py", "pqx_b2_receipts.py",
                             "pact_sparse_select.py", "pact_sparse_surface.py", "pact_routed_tiered_dp.py", "pact_campaign_prices.py",
                             "pqx_topology.py", "mxl1.py", "pact_exact_v2.py"))
    elif "probe" in docs:
        price_sha, solve_sha = (tree_sha(Path(__file__).parent, files) for files in (PROBE_FILES, PROBE_SOLVE_FILES))
        from .pqx_dsv41_probe_select import check_targets
        check_targets(docs["probe"], plan, run_stage)

    shared = dict(capture={k: capture[k] for k in ("root", "sha256")} | dict(kept=pins["continuation"]["parts"]),
                  runtime={k: runtime[k] for k in sorted(set(runtime) - {"images", "wheels", "producer_images", "producer_wheels", "parity_images", "parity_wheels"})},
                  guard=pins["guard"], digests=checkpoint(pins["source"]))
    if "pool" not in docs:
        add("dsv41_capture", (), lambda p: dict(op="capture", capture=capture, pins=without_parity(pins), plan=plan))
        if until == "dsv41_capture":
            check_revisions()
            return CampaignGraph(nodes, **contract)
        (_probe_nodes if "probe" in docs else _encode_nodes)(docs, plan, add, gpu, shared, fleet, worker_sha, base)
    if "b2" in docs and "probe" not in docs:
        _b2_nodes(docs, plan, add, gpu, shared)
    expansion = None
    if "sparse_policy" in docs:
        from .pqx_sparse_wave import validate_policy
        validate_policy(docs["sparse_policy"], plan)
        if until in ("dsv41_select", "dsv41_solve"):
            _sparse_target(docs, add, "dsv41_select")
    if until == "dsv41_solve":
        def derive(receipt):
            before = set(nodes)
            (_winner_nodes if "probe" in docs else _refine_nodes)(docs, plan, receipt, add, gpu, shared, fleet, worker_sha, base)
            check_revisions()
            return {n: v for n, v in nodes.items() if n not in before}
        expansion = "dsv41_select", derive
    required = {expansion[0] if expansion else until}
    for name in reversed(CampaignGraph(nodes).nodes):
        if name in required:
            required.update(nodes[name].after, nodes[name].any_after)
    if not expansion:
        check_revisions()
    return CampaignGraph({n: v for n, v in nodes.items() if n in required}, expansion=expansion, **contract)


def _qm_nodes(docs, add, gpu):
    """One independent Spark request per source, student or intervention. Join only aligned scores."""
    cfg, pins = docs["qm"], docs["pins"]
    commit, hosts, groups = docs["execution"]["commit"], sorted(cfg["hosts"]), set(cfg["groups"])
    need(hosts and all(pins["fleet"][h]["kind"] == "spark" for h in hosts)
         and len(hosts) == len(set(hosts)) and re.fullmatch("[0-9a-f]{40}", commit)
         and re.fullmatch("sha256:[0-9a-f]{64}", cfg["image_digest"]) and is_digest(cfg["runner_sha256"]),
         "invalid QM Spark worker pins")
    need(cfg["scope"] in ("fc70", "full_standard") and groups and groups <= {"A", "B", "E", "ablation"}
         and len(cfg["groups"]) == len(groups), "invalid QM scope or unsupported Spark group")
    wall = check.integer(cfg["walltime_s"], where="QM walltime_s", minimum=60)
    common = dict(op=QM, qm=cfg, commit=commit, pins_file=docs["pins_file"], model=pins["shared_source"]["path"])
    scores = []

    def node(name, case, after=()):
        req, bind = gpu(hosts, f"qm_{case['arm']}", wall - 45, 4 << 20)
        need(req.exclusive == "gb10", "QM requires exclusive Spark memory bounds")
        label = f"{QM}[{name}]"
        add(label, after, lambda p: dict(common, case=case, against=[p[k]["measurement"] for k in after]),
            replace(req, walltime_s=wall, ttl_s=wall), bind)
        if case["arm"] != "ablation":
            scores.append(label)

    if "A" in groups:
        for product in ("fp8_fp4", "bf16"):
            for kv in ("fp4", "fp8", "bf16"):
                node(f"A-{product}-{kv}", dict(arm="A", product_precision=product, kv=kv),
                     tuple(scores) if product == kv == "bf16" else ())
    for arm in ("B", "E"):
        if arm in groups:
            node(arm, dict(arm=arm, kv="bf16" if arm == "B" else "fp8_ds_mla"), tuple(scores))
    if "ablation" in groups:
        for layer in range(6):
            for rate in (1, 2, 3):
                node(f"L{layer:02d}-{rate}", dict(arm="ablation", layer=layer, rate=rate))


_label = lambda layer: "head" if layer == -1 else f"L{layer:02d}"
_unit_name = "dsv41_encode[{}]".format


def _producer(docs, plan, shared, worker_sha):
    """``(what all producer requests share, {kind of host: its pins}, the encoder identity)``."""
    pins = docs["pins"]
    flags = (dict(allow_v11=True) if plan_allows_v11(plan) else {}) | (dict(mxl1=True) if "codec_family" in plan else {})
    common = dict(shared, source=pins["source"], harness=pins["harness"], source_tensors_sha256=pins["source_tensors_sha256"], shared_source=pins["shared_source"],
                  numerics_sha256=pins["numerics_sha256"], policy=pins["fleet"], **flags)
    return common, _fleet_pins(pins, producer_host_pins(pins)), digest([worker_sha, pins["numerics_sha256"], pins["harness"]])


def _judges(docs, fleet, family):
    policy = docs["pins"]["fleet"]
    hosts = [h.host for h in fleet.hosts if policy.get(h.host, {}).get("kind") == family and "parity" in policy[h.host]["stages"]]
    need(hosts, f"no {family} host may judge the parity")
    return hosts


def _seal_request(docs, base):
    """The pins and the resources of a seal that reads every payload byte again."""
    pins, slow = docs["pins"], dict(cores=max(base.cores, 8), walltime_s=max(base.walltime_s, 10800), ttl_s=max(base.ttl_s, 10800))
    return dict(pins=dict(capture=pins["capture"], guard=pins["guard"], source=checkpoint(pins["source"]), fleet=pins["fleet"])), replace(base, **slow)


def _unit_nodes(docs, plan, add, gpu, fleet, units, first, request, *, start="dsv41_capture", gate="dsv41_depth_gate", candidates=None):
    """One encode job for each unit. The units of ``first`` and one unit for each producer host start at once. The others wait for ``gate``."""
    eligible = {name: encode_hosts(docs, fleet, u, plan=plan) for name, u in units.items()}
    producers = producer_pilots(plan, eligible, set(first), units=list(units.values()) if candidates is None else candidates)
    for name, u in (units | {k: u for k, (_, u) in producers.items()}).items():
        hosts = (producers[name][0],) if name in producers else eligible[name]
        need(hosts, f"no host may encode {name}")
        make = request(u, pilot_host=hosts[0]) if name in producers else request(u)
        after = (start, *(() if name in first or name in producers else (gate,)))
        # A sparse job reads the capture and its own manifest by pin. The depth
        # verdict gates dispatch but its plan digest includes future waves.
        add(_unit_name(name), () if is_sparse_plan(plan) else after, make, *gpu(hosts, encode_shape(u, docs["execution"].get("memory_bounds")), *encode_resources(u, plan)),
            any_after=after[-1:] if is_sparse_plan(plan) else (), cache_group=f"dsv41_source:{_label(u['layer'])}")
    return producers


def _encode_nodes(docs, plan, add, gpu, shared, fleet, worker_sha, base):
    pins, capture = docs["pins"], docs["capture"]
    allow_v11, routed_only = plan_allows_v11(plan), is_delta_plan(plan)
    active_units = delta_units(plan)
    by_id = {u["id"]: u for u in active_units}
    first = pilots(plan, routed_only=routed_only, units=active_units)
    limits = {k: v for k, v in pins["parity"].items() if k.startswith("rel_")}
    plan_ref = lambda p: p["dsv41_capture"]["plan"]
    common, host_pins, code = _producer(docs, plan, shared, worker_sha)
    judge_pins = _fleet_pins(pins, parity_host_pins(pins))
    routed_flag = dict(routed_only=True) if routed_only else {}
    plan_doc = {k: plan[k] for k in ("menus", "groups", "codec_family", "numeric_contract") if k in plan}
    parity_doc = plan_doc.copy()
    pilot_units = active_units
    if is_sparse_plan(plan):
        plan_doc.update(schema=plan["schema"], **(dict(allow_v11=True) if allow_v11 else {}))
        manifests = {box["unit_id"]: ref for wave, ref in zip(plan["waves"], docs["encode"]["selective_manifests"], strict=True)
                     for box in wave["units"]}
        # Later waves must not change which Wave-0 units run on a specific producer.
        first_wave = {box["unit_id"] for box in plan["waves"][0]["units"]}
        pilot_units = [u for u in active_units if u["kind"] != "experts" or u["id"] in first_wave]

    def encode(unit, **pilot):
        if "expert_ids" in unit:
            pilot["selective_manifest"] = manifests[unit["id"]]
        return lambda p: dict(common, op="encode", unit=unit, generation_id=capture["generation_id"], plan_doc=plan_doc, host_pins=host_pins, code_sha256=code, **pilot)

    producers = _unit_nodes(docs, plan, add, gpu, fleet, by_id, first.values(), encode, candidates=pilot_units)

    def parity(layer, family, ids):
        return lambda p: dict(common, op="parity", layer=layer, family=family, limits=limits, units={i: p[_unit_name(i)]["unit"] for i in ids}, plan_doc=parity_doc, hosts=judge_pins, **routed_flag)

    judged = {}
    parity_layers = tuple(plan["depth_layers"]) if routed_only else (*plan["depth_layers"], -1)
    for layer in parity_layers:
        ids = [i for (l, _), i in first.items() if l == layer]
        for family in parity_families(plan, layer):
            name = f"dsv41_parity[{_label(layer)}-{family}]"
            judged[layer, family] = name, parity(layer, family, ids)
            add(name, map(_unit_name, ids), judged[layer, family][1], *gpu(_judges(docs, fleet, family), "parity", ESTIMATE_S["parity"], 1 << 30))

    def depth(p):
        # The judge gets the same request that the parity node had, so it repeats the same comparison.
        at = {str(l): {f: dict(parity=p[name]["parity"], spec=make(p)) for (m, f), (name, make) in judged.items() if m == l} for l in parity_layers}
        keep = ("layer", "family", "limits", "units", "guard", "policy", "hosts", *(("plan_doc",) if "codec_family" in plan else ()), *(("routed_only",) if routed_only else ()))
        proofs = {k: dict(host=h, work=u, unit=p[_unit_name(k)]["unit"]) for k, (h, u) in producers.items()}
        extra = (dict(routed_only=True, base_depth=docs["encode"]["base_depth"], base_pool=docs["encode"]["base_pool"])
                 if routed_only else dict(require_paired_l2=2 in plan["depth_layers"], paired_l2=docs["encode"].get("paired_l2")))
        return dict(op="depth", producers=proofs, code_sha256=code, depth_layers=plan["depth_layers"], **extra,
                    limits=limits, plan=plan_ref(p), capture=shared["capture"], parity={l: {f: dict(i, spec={k: i["spec"][k] for k in keep}) for f, i in v.items()} for l, v in at.items()})

    add("dsv41_depth_gate", ("dsv41_capture", *(n for n, _ in judged.values()), *map(_unit_name, first.values()), *map(_unit_name, producers)), depth)
    seal_extra, seal_req = {}, base
    if routed_only or is_sparse_plan(plan):
        seal_extra, seal_req = _seal_request(docs, base)
        if routed_only:
            seal_extra["base_pool"] = docs["encode"]["base_pool"]
        else:
            from .pqx_dsv41_sparse import has_native
            seal_extra["code_sha256"] = code
            if has_native(plan):
                seal_extra["native_source"] = dict(shared=pins["shared_source"], tensors=shared["runtime"]["source_tensors"])
    add("dsv41_encode", ("dsv41_capture", "dsv41_depth_gate", *map(_unit_name, by_id)), lambda p: dict(
        op="seal", plan=plan_ref(p), capture=capture, generation_id=capture["generation_id"], depth=p["dsv41_depth_gate"]["depth"],
        units={i: p[_unit_name(i)]["unit"] for i in by_id}, **seal_extra), seal_req)


def _probe_nodes(docs, plan, add, gpu, shared, fleet, worker_sha, base):
    """One probe for each layer and codec, and the selection that reads them. A Spark takes MXL1 first, because those jobs are longer and no other host runs them.

    A policy with ``prior_probes`` has no probe job. The selection reads the pinned documents and their code identity in place of them."""
    from .pqx_dsv41_probe import codec_rates

    policy = docs["probe"]
    work = [(part, settings, dict(id=f"{_label(layer)}-{part}", kind="experts", layer=layer, expert_ids=list(range(plan["experts"])), rates=codec_rates(plan, part)))
            for part, settings in policy["probe"].items() for layer in range(plan["layers"])]
    if "prior_probes" in policy:
        from .pqx_dsv41_probe_select import read_prior_probes

        prior, _ = read_prior_probes(policy["prior_probes"], shared["capture"]["sha256"])
        need(prior["probes"].keys() == {u["id"] for *_, u in work}, "prior_probes must cover each layer and codec of the plan")
        code, names = prior["probe_code_sha256"], ()
        probes = lambda p: prior["probes"]
    else:
        pins, (common, host_pins, _) = docs["pins"], _producer(docs, plan, shared, worker_sha)
        code, names = probe_code_sha256(pins["numerics_sha256"], pins["harness"], plan), [f"dsv41_probe[{u['id']}]" for *_, u in work]
        for name, (part, settings, unit) in zip(names, work):
            hosts = [h for h in encode_hosts(docs, fleet, unit, plan=plan) if pins["fleet"][h]["kind"] in settings["batch"]]
            need(hosts, f"no host may probe {unit['id']}")
            add(name, ("dsv41_capture",), lambda p, part=part, unit=unit, settings=settings: dict(
                common, op="probe", codec=part, unit=unit, settings=settings, generation_id=docs["capture"]["generation_id"], plan_doc=_plan_doc(plan), host_pins=host_pins, code_sha256=code),
                *gpu(hosts, f"probe_{part}", ESTIMATE_S[f"probe_{part}"], 4 << 20))
        probes = lambda p: {u["id"]: p[name]["probe"] for (*_, u), name in zip(work, names)}
    draw = _fit_draw(docs)
    for name, op in (("dsv41_probe", "probe_index"), ("dsv41_select", "probe_select")):
        add(name, ("dsv41_capture", *names), lambda p, op=op: dict(
            op=op, policy=policy, draw=draw, capture=shared["capture"], probe_code_sha256=code, plan=p["dsv41_capture"]["plan"], probes=probes(p)))


def _fit_draw(docs):
    """The pin of the one B2 draw of the capture. The prior B2 must name it."""
    (name, draw), = ((n, v) for n, v in docs["pins"]["draws"].items() if n.startswith("b2_fit"))
    return dict(path=str(Path(docs["runtime"]["draws"]) / name), sha256=draw["sha256"])


def _plan_doc(plan, **changed):
    """The part of a probe plan that a producer needs."""
    return {k: v for k, v in (plan | changed).items() if k in ("schema", "allow_v11", "menus", "groups", "codec_family", "numeric_contract") and v is not None}


def _winner_nodes(docs, prior, receipt, add, gpu, shared, fleet, worker_sha, base):
    """The work after the selection of a probe campaign. A few new units run live on each family, and then the other new units start."""
    from .pqx_dsv41_probe_select import SELECTION, new_units, pilot_passes
    from .pqx_dsv41_sparse import manifest_sha256, rebuild_probe_plan

    policy, pins, capture = docs["probe"], docs["pins"], docs["capture"]
    record, _ = load_dsv41_json(**receipt["selection"])
    wave, _ = load_dsv41_json(**receipt["wave"])
    plan, sha = load_dsv41_json(**receipt["plan"])
    need(record["schema"] == SELECTION and digest(record["inputs"]["policy"]) == digest(policy) and record["wave_sha256"] == manifest_sha256(wave)
         and record["expanded_plan_sha256"] == sha and codec.encoded(rebuild_probe_plan(prior, wave)) == codec.encoded(plan), "foreign probe selection")
    common, host_pins, code = _producer(docs, plan, shared, worker_sha)
    units, live, judged = {u["id"]: u for u in new_units(plan)}, pilot_passes(plan, not policy["skip_refine_b2"]), {}
    first = {x.unit["id"] for x in live.values()} & units.keys()
    limits = {k: v for k, v in pins["parity"].items() if k.startswith("rel_")}
    judge_pins = _fleet_pins(pins, parity_host_pins(pins))
    producers = _unit_nodes(docs, plan, add, gpu, fleet, units, first, lambda unit, **pilot: lambda p: dict(
        common, op="encode", unit=unit, generation_id=capture["generation_id"], plan_doc=_plan_doc(plan), host_pins=host_pins, code_sha256=code, selective_manifest=receipt["wave"], **pilot),
        start="dsv41_select", gate="dsv41_depth_gate[refine]")
    for name, x in live.items():
        for family in x.hosts:
            judged[f"{name}-{family}"] = lambda p, x=x, unit=x.unit, family=family: dict(
                common, op="parity", layer=unit["layer"], family=family, limits=limits, units={unit["id"]: unit.get("seed") or p[_unit_name(unit["id"])]["unit"]},
                plan_doc=_plan_doc(plan, codec_family=x.families), rates=x.rates, hosts=judge_pins, routed_only=True)
            add(f"dsv41_parity[{name}-{family}]", ("dsv41_select" if "seed" in x.unit else _unit_name(x.unit["id"]),), judged[f"{name}-{family}"], *gpu(_judges(docs, fleet, family), "parity", ESTIMATE_S["parity"], 1 << 30))
    keep = ("layer", "family", "limits", "units", "guard", "policy", "hosts", "plan_doc", "routed_only", "rates")
    add("dsv41_depth_gate[refine]", ("dsv41_select", *map("dsv41_parity[{}]".format, judged), *map(_unit_name, sorted(first | producers.keys()))), lambda p: dict(
        op="winner_depth", plan=receipt["plan"], capture=shared["capture"], code_sha256=code, limits=limits, prior_seed=policy["prior_seed"], refine_b2=not policy["skip_refine_b2"],
        parity={k: dict(parity=p[f"dsv41_parity[{k}]"]["parity"], spec={f: v for f, v in make(p).items() if f in keep}) for k, make in judged.items()},
        producers={k: dict(host=h, work=u["id"], unit=p[_unit_name(k)]["unit"]) for k, (h, u) in producers.items()}))
    extra, request = _seal_request(docs, base)
    add("dsv41_encode[refine]", ("dsv41_select", "dsv41_depth_gate[refine]", *map(_unit_name, units)), lambda p: dict(
        op="seal", plan=receipt["plan"], capture=capture, generation_id=capture["generation_id"], depth=p["dsv41_depth_gate[refine]"]["depth"],
        units={i: p[_unit_name(i)]["unit"] for i in units}, code_sha256=code, prior_seed=policy["prior_seed"], **extra), request)
    scored = () if policy["skip_refine_b2"] else ("dsv41_b2[refine]",)
    if scored:
        first = next(iter(policy["targets"].values()))
        _b2_nodes(dict(docs, sparse_policy=dict(plan_sha256=sha, solve=dict(plan_inputs=first["plan_inputs"]))), plan, _refined(add), gpu, shared)
    add("dsv41_solve", ("dsv41_select", "dsv41_encode[refine]", *scored), lambda p: dict(
        op="probe_solve", policy=policy, selection=receipt["selection"], plan=receipt["plan"], pool=p["dsv41_encode[refine]"]["pool"], capture=capture, generation_id=capture["generation_id"],
        pins={k: pins[k] for k in ("capture", "guard", "source", "source_tensors_sha256", "method")}, draw=_fit_draw(docs), source_tensors=docs["runtime"]["source_tensors"],
        **{"b2": p[n]["manifest"] for n in scored}))


def _b2_nodes(docs, plan, add, gpu, shared):
    """Each shard is a chain on one host: a forward job leaves its state on the local NVMe, and each reverse job takes one cut of the layers.

    The first part and the first cut of the first shard are the pilot. No other forward job starts before it passed."""
    b2, pins, capture = docs["b2"], docs["pins"], docs["capture"]
    name, _ = check_b2_inputs(docs)
    shards = b2_shards(b2, plan["layers"], pins["draws"][name]["rows"])
    tuning = {k: v for k, v in b2.items() if k != "decision"}
    pinned = docs.get("pool")
    parents = () if pinned else ("dsv41_capture", "dsv41_encode")
    v11_flag = dict(allow_v11=True) if plan_allows_v11(plan) else {}
    if "codec_family" in plan:
        v11_flag["mxl1"] = True
    incremental = "routed_formats_filter" in b2
    has_pilot_check = incremental and bool(b2.get("pilot_check_formats"))

    context = {}
    if "sparse_policy" in docs:
        policy = docs["sparse_policy"]
        context["wave_inputs"] = dict(plan_sha256=policy["plan_sha256"], plan_inputs=policy["solve"]["plan_inputs"])
        if "refinement" in docs:
            context["refinement"] = docs["refinement"]

    def decision(p):
        return b2["decision"] if not context else p["dsv41_wave_decision"]["decision"]

    def common(p):
        refs = pinned or dict(plan=p["dsv41_capture"]["plan"], pool=p["dsv41_encode"]["pool"])
        return dict(shared, pins=without_parity(pins), b2=tuning, generation_id=capture["generation_id"], **refs, **context)

    if context:
        add("dsv41_wave_decision", parents, lambda p: dict(common(p), op="wave_decision"))
        parents += ("dsv41_wave_decision",)
    add("dsv41_b2_decision", parents, lambda p: dict(common(p), decision=decision(p), op="decision"))
    requests = {k: gpu(sorted(b2["hosts"]), k, ESTIMATE_S["b2"], 1 << 30) for k in ("b2_forward", "b2_reverse")}
    filesystem = requests["b2_forward"][0].filesystem
    preload = ResourceReq(cores=2, memory_gib=2, io_preload=True, walltime_s=1800, placement="cpu",
                          filesystem=filesystem, output_bytes=1 << 20, estimated_duration_s=240)
    drop_gib = check.integer(docs["execution"].get("drop_memory_gib", 2), where="drop_memory_gib", minimum=1, maximum=90)
    drop = ResourceReq(cores=1, memory_gib=drop_gib, walltime_s=600, placement="aarch64", filesystem=filesystem,
                       output_bytes=1 << 20, exclusive="gb10" if drop_gib * GIB > BUDGET else None)

    def part(shard, rows, layers, above, forward=None, *, pilot_check=False):
        def make(p):
            held = p["dsv41_b2_decision"]
            state = above and load_dsv41_json(p[above]["part"]["path"], p[above]["part"]["sha256"])[0]["state"]
            owner = forward and Path(p[forward]["part"]["path"]).parent
            if owner:
                need(state["dir"] == state_dir(owner) and is_digest(state["sha256"]), "invalid predecessor state")
            part_doc = dict(name=f"{shard}-" + ("forward" if layers is None else "L{:02d}_{:02d}".format(*layers)), rows=rows, layers=layers)
            if pilot_check:
                part_doc["pilot_check"] = True
            return dict(common(p), decision=decision(p), op="b2", forward=str(owner) if owner else None, part=part_doc, layers=plan["layers"], state=state, expected=held["expected"], evidence=held["evidence"],
                        evidence_doc=load_dsv41_json(held["evidence"]["path"], held["evidence"]["sha256"])[0], **v11_flag)
        return make

    inputs = (*parents, "dsv41_b2_decision")
    first = next(iter(shards))
    cuts = shards[first]["cuts"]
    labels = [f"L{lo:02d}_{hi:02d}" for lo, hi in cuts]
    loads = [f"dsv41_b2[preload-{label}]" for label in labels]
    parts_of = {s: [f"dsv41_b2[{s}-{label}]" for label in ("forward", *labels)] for s in shards}
    for i, cut in enumerate(cuts):
        deps = (*parents, "dsv41_b2_pilot", loads[i-1]) if i else inputs
        # The fastest shard sets the read-ahead limit. Its identity is not a pool input.
        progress = tuple(parts[i-1] for parts in parts_of.values()) if i >= 2 else ()
        preload_pilot = dict(pilot_check=True) if (i == 0 and has_pilot_check) else {}
        add(loads[i], deps, lambda p, cut=cut, pp=preload_pilot: dict(common(p), op="preload", layers=cut, **pp), preload, any_after=progress)
    for shard, v in shards.items():
        gate = () if shard == first else ("dsv41_b2_pilot",)
        names = parts_of[shard]
        add(names[0], (*inputs, *gate), part(shard, v["rows"], None, None), *requests["b2_forward"])
        for i, cut in enumerate(cuts):
            pilot = ("dsv41_b2_pilot",) if shard == first and i == 1 else ()
            add(names[i+1], (*inputs, names[0], names[i], *pilot, loads[i]),
                part(shard, v["rows"], cut, names[i], names[0], pilot_check=(shard == first and i == 0 and has_pilot_check)),
                *requests["b2_reverse"], colocate=names[i], cache_group=f"dsv41_pool:{labels[i]}")
        if shard == first:
            if incremental:
                add("dsv41_b2_pilot", (*names[:2], "dsv41_b2_decision"), lambda p, names=tuple(names[:2]), first=first: dict(
                    op="pilot", parts=[p[n]["part"] for n in names],
                    expected=p["dsv41_b2_decision"]["expected"],
                    decision=b2["decision"], base_decision=b2["base_decision"],
                    base_receipt=b2["base_receipts"][first],
                    pilot_check_formats=b2["pilot_check_formats"],
                    routed_formats_filter=b2["routed_formats_filter"],
                    active=b2["active"]["{}:{}".format(*shards[first]["rows"])]))
            else:
                add("dsv41_b2_pilot", names[:2], lambda p, names=tuple(names[:2]): dict(op="pilot", parts=[p[n]["part"] for n in names]))
        add(f"dsv41_b2[{shard}-drop]", (names[0], names[-1], "dsv41_b2_pilot"), lambda p, name=names[0], shard=shard: dict(op="drop", shard=shard, forward=str(Path(p[name]["part"]["path"]).parent)), drop, colocate=names[0])
    decision_parent = ("dsv41_wave_decision",) if context else ()
    add("dsv41_b2", (*decision_parent, "dsv41_b2_decision", "dsv41_b2_pilot", *(n for names in parts_of.values() for n in names[1:]), *(f"dsv41_b2[{s}-drop]" for s in shards)), lambda p: dict(
        op="receipts", b2=tuning, decision=decision(p), **context, evidence_doc=load_dsv41_json(p["dsv41_b2_decision"]["evidence"]["path"], p["dsv41_b2_decision"]["evidence"]["sha256"])[0],
        shards={s: [p[n]["part"] for n in names[1:]] for s, names in parts_of.items()},
        **(dict(expected=p["dsv41_b2_decision"]["expected"]) if incremental else {})))


def _sparse_target(docs, add, name, extra=()):
    def make(p):
        scores = p["dsv41_b2"]
        draw = docs["b2"]["draw"]
        return dict(op="select" if name == "dsv41_select" else "sparse_solve", policy=docs["sparse_policy"],
                    experts_per_token=docs["b2"]["experts_per_token"],
                    draw=dict(path=str(Path(docs["runtime"]["draws"]) / draw), sha256=docs["pins"]["draws"][draw]["sha256"]),
                    plan=p["dsv41_capture"]["plan"], pool=p["dsv41_encode"]["pool"], manifest=scores["manifest"],
                    decision=p["dsv41_wave_decision"]["decision"],
                    receipts={k.split("/")[1]: v for k, v in scores.items() if k.startswith("receipt/")})

    add(name, ("dsv41_capture", "dsv41_encode", "dsv41_wave_decision", "dsv41_b2", *extra), make)


def _refined(add, new_units=frozenset()):
    """``add`` for the nodes after the barrier. It gives them their own names, and the selection takes the place of the capture."""
    def rename(n):
        if n == "dsv41_capture":
            return "dsv41_select"
        if n in ("dsv41_depth_gate", "dsv41_encode", "dsv41_wave_decision") or n.startswith("dsv41_b2"):
            return n.replace("[", "[refine-") if "[" in n else n + "[refine]"
        return n

    def append(name, after, make, *args, colocate=None, any_after=(), **kw):
        if name.startswith(("dsv41_parity[", "dsv41_encode[")) and name not in new_units:
            return
        deps = {n: rename(n) for n in after}
        add(rename(name), deps.values(), lambda p: make({n: p[parent] for n, parent in deps.items()}), *args,
            colocate=colocate and rename(colocate), any_after=tuple(map(rename, any_after)), **kw)
    return append


def _refine_nodes(docs, prior, receipt, add, gpu, shared, fleet, worker_sha, base):
    """Reuse the same encode and B2 builders. The barrier supplies the next plan and every new job inherits its pin."""
    from .pqx_dsv41_sparse import manifest_sha256, rebuild_sparse_plan

    record, _ = load_dsv41_json(**receipt["selection"])
    wave, _ = load_dsv41_json(**receipt["wave"])
    plan, sha = load_dsv41_json(**receipt["plan"])
    policy = docs["sparse_policy"]
    need(record["schema"] == "prismaquant.dsv41_sparse_selection.v1" and record["policy_sha256"] == digest(policy)
         and record["plan_sha256"] == policy["plan_sha256"] and record["wave_sha256"] == manifest_sha256(wave)
         and record["expanded_plan_sha256"] == sha and wave["wave"] == len(prior["waves"]),
         "foreign sparse expansion")
    if not wave["units"]:
        need(sha == policy["plan_sha256"], "empty expansion changed the plan")
        return _sparse_target(docs, add, "dsv41_solve", ("dsv41_select",))
    expected = rebuild_sparse_plan(prior, [*prior["waves"], wave])
    need(codec.encoded(expected) == codec.encoded(plan), "expanded plan differs from selected cells")
    new_units = {f"dsv41_encode[{u}]" for u in refinement_units(plan)}
    enc = docs["encode"]
    docs = dict(docs, encode=dict(enc, selective_manifests=[*enc["selective_manifests"], receipt["wave"]]),
                refinement=dict(selection=receipt["selection"], **record["inputs"]))
    append = _refined(add, new_units)
    _encode_nodes(docs, plan, append, gpu, shared, fleet, worker_sha, base)
    _b2_nodes(docs, plan, append, gpu, shared)
    _sparse_target(docs, append, "dsv41_solve")


def __getattr__(name):
    if name == "FEDERATED_DAG_FAMILY":
        from .dag_federated_contracts import DagModelFamily
        return DagModelFamily.DSV41_UNIT_JSON
    if name == "verify_mode_a_pool":
        from .pqx_dsv41_mode_a import verify_mode_a_pool
        return verify_mode_a_pool
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
