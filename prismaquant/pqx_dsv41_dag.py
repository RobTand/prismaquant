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
* The depth pilots include one dense unit and one expert unit per depth layer and the head. Each eligible producer
  must also encode a representative unit of each kind before bulk work. Extra copies stay outside the pool.
* A unit may run on each host that ``admits`` accepts, so the controller gives it to the next free GPU.
* The sweep numerics are three files outside this repository. Their digest is part of the identity of the capture, so a job
  refuses any other bytes. See ``pqx_dsv41_workers.py``.
* ``b2`` settings enter only the B2 requests, so a new cut or host changes no node key of the encode.
"""
from dataclasses import asdict, replace
from fractions import Fraction
from functools import partial
import math
import os
from pathlib import Path
import re
import shutil

from .contract_checks import Contract, strict_json_loads
from .dag_federated_contracts import DagModelFamily, validate_dag_stage_order
from .dag_graph import CampaignGraph, Node, stage_of
from .dag_protocol import ResourceReq
from .digests import DIRECT_ASCII_INDENT1_STRICT, DIRECT_ASCII_STRICT as codec, IncrementalSha256, bytes_sha256hex, file_sha256hex
from .pqx_dsv41_contract import check_method, rejections
from .urtq_names import format_urtq_name
from .urtq_spec import check_urtq_tensors

SCHEMA = "prismaquant.dsv41_campaign.v1"
TARGETS = ("dsv41_capture", "dsv41_depth_gate", "dsv41_encode", "dsv41_b2_pilot", "dsv41_b2")
STAGES = frozenset((*TARGETS, "dsv41_parity", "dsv41_b2_decision"))
SECTIONS = dict(pins="dsv41_capture", runtime="dsv41_capture", encode="dsv41_capture", b2="dsv41_b2_pilot", execution="dsv41_capture", pool="dsv41_b2_pilot")
check = Contract(ValueError, "DSV4.1: ")
need = check.require

BUDGET, WALL_S, SOFT_S = 36 << 30, 600, 555
DEPTH_LAYERS = (2, 10, 20, 30, 39)
L2_LEAVES = {"model.layers.2.ffn.shared_experts.w1": "layers.2.ffn.shared_experts.w1",
             "model.layers.2.self_attn.wq_b": "layers.2.attn.wq_b"}
L2_GROUPS = ((20, 28), (28, 36))
FAMILIES = ("spark", "celestia")
NUMERICS = ("dsv41_common.py", "dsv41_engram.py", "dsv41_sweep.py")
CONTRACT = "fp32_render_and_delta"
PLANES = ("ext.trellis", "urtq1", "su", "sv")
_POOL_DTYPES = {"I16": "int16", "I32": "int32", "F16": "float16", "BF16": "bfloat16"}
#: How a kind of host encodes. The batch and the tile limit are those of the qualified runs of that kind.
KINDS = {"spark": dict(cores=10, batch=8, max_tiles=2048, unified=True, bank_cache=False),
         "celestia": dict(cores=6, batch=4, max_tiles=1024, unified=False, bank_cache=True),
         "trixie": dict(cores=4, batch=4, max_tiles=1024, unified=False, bank_cache=True, lab=True)}
#: Measured seconds of one unit on a Spark: 16 experts at 23.6 s, a dense unit and the head, each with 30 s to start.
ESTIMATE_S = dict(experts=410, dense=175, head=230, parity=200, b2=500)
_HEX = re.compile(r"[0-9a-f]{64}")
NVME = Path("/nvme")


# ---- JSON and digests ---------------------------------------------------------------------------------------------------


def parse_dsv41_json(raw, where="JSON"):
    return strict_json_loads(raw, duplicate=lambda k: ValueError(f"{where}: repeated key {k}"), constant=lambda k: ValueError(f"{where}: {k}"))


def load_dsv41_json(path, sha256=None):
    """``(document, SHA-256)`` from one read, so no other bytes can be checked than those that are used."""
    raw = Path(path).read_bytes()
    sha = bytes_sha256hex(raw)
    need(sha256 in (None, sha), f"{path}: SHA-256 {sha}, not {sha256}")
    return parse_dsv41_json(raw, str(path)), sha


def read(path):
    return load_dsv41_json(path)[0]


def encode_dsv41_json(doc):
    return DIRECT_ASCII_INDENT1_STRICT.encoded(doc) + b"\n"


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


def is_digest(value):
    return type(value) is str and _HEX.fullmatch(value) is not None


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


def encode_hosts(docs, fleet, unit):
    """The hosts of one unit, in inventory order. An added host also needs a pinned ``host_evidence.v1`` for exactly this image and wheel.

    Only the Sparks have measured dense and head rates."""
    from .fleet_defaults import BUILTIN_FLEET

    policy, found = docs["pins"]["fleet"], []
    for h in fleet.hosts:
        if not h.gpus or not _may(policy, h.host, "encode", unit["kind"], unit["experts"]):
            continue
        kind = policy[h.host]["kind"]
        if h.host in BUILTIN_FLEET:
            ok = unit["kind"] == "experts" or kind == "spark"
        else:
            ok = h.refusal("encode", image=docs["runtime"]["images"][kind], kernel=docs["pins"]["hosts"][kind]["wheel_sha256"], device_bytes=7_689 << 20) is None
        found += [h.host] * ok
    return tuple(found)


# ---- the encode plan -----------------------------------------------------------------------------------------------------


def check_depth_layers(layers, depths):
    need(isinstance(depths, (list, tuple)) and depths and all(type(l) is int and 0 <= l < layers for l in depths)
         and len(set(depths)) == len(depths), "depth_layers must name distinct body layers")
    need(layers <= max(DEPTH_LAYERS) or set(DEPTH_LAYERS) <= set(depths), f"depth_layers must include {DEPTH_LAYERS}")


def make_plan(capture_plan, encode):
    """Every unit of the pool: routed spans inside one layer, the dense leaves of each layer, and the head. No unit names a host."""
    layers, experts, size = capture_plan["layers"], check.integer(encode["experts"], where="experts", minimum=1), check.integer(encode["experts_per_unit"], where="experts_per_unit", minimum=1)
    units = [dict(id="head", kind="head", layer=-1, experts=None)]
    for l in range(layers - 1, -1, -1):
        units.append(dict(id=f"L{l:02d}-dense", kind="dense", layer=l, experts=None))
        units += [dict(id=f"L{l:02d}-e{lo:03d}-{min(lo + size, experts):03d}", kind="experts", layer=l, experts=[lo, min(lo + size, experts)]) for lo in range(0, experts, size)]
    depths = encode.get("depth_layers", DEPTH_LAYERS)
    check_depth_layers(layers, depths)
    return dict(schema="dsv41.dag.v4", units=units, menus=encode["menus"], native_fallback=[], layers=layers, experts=experts, groups=check.integer(encode["o_groups"], where="o_groups", minimum=1), depth_layers=list(depths))


def leaves_of(unit, plan):
    """The leaf names of one unit, as the sweep names them."""
    p = f"layers.{unit['layer']}."
    if unit["kind"] == "head":
        return ["head"]
    if unit["kind"] == "experts":
        return [f"{p}ffn.experts.{e}.{w}" for e in range(*unit["experts"]) for w in ("w1", "w3", "w2")]
    return [f"{p}attn.{w}" for w in ("wq_a", "wq_b", "wkv", "wo_b", *(f"wo_a.g{g}" for g in range(plan["groups"])))] + [f"{p}ffn.shared_experts.{w}" for w in ("w1", "w3", "w2")]


def menu_of(leaf, menus):
    return menus["head" if leaf == "head" else "routed" if ".experts." in leaf else "shared" if ".shared_experts." in leaf else "attn"]


def cells(unit, plan):
    return {(x, r) for x in leaves_of(unit, plan) for r in menu_of(x, plan["menus"])}


def pilots(plan):
    """The units that prove the depth: the dense unit and the first expert unit of each depth layer, and the head."""
    first = {}
    for u in plan["units"]:
        if u["layer"] in (-1, *plan["depth_layers"]):
            first.setdefault((u["layer"], u["kind"]), u["id"])
    need(set(first) == {(-1, "head"), *((l, k) for l in plan["depth_layers"] for k in ("dense", "experts"))}, "the plan has no dense and expert unit of each depth layer")
    return first


# ---- the bytes of one unit -----------------------------------------------------------------------------------------------


def producer_pilots(plan, eligible, first):
    """Use the largest eligible span. Prefer distinct depth pilots and reuse the unit as a probe if needed."""
    candidates, selected = {}, {}
    for unit in plan["units"]:
        name = unit["id"]
        for host in eligible[name]:
            candidates.setdefault((host, unit["kind"]), []).append(unit)
    for (host, kind), choices in sorted(candidates.items()):
        def priority(u):
            lo, hi = u["experts"] or (0, 0)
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


def dsv41_header(path, tensors_sha256=None):
    """Check one open file. Preload uses the encoder's name-ordered tensor digest, with 4 MiB reads."""
    with open(path, "rb", opener=lambda p, flags: os.open(p, flags | os.O_NOFOLLOW)) as f:
        fd, size = f.fileno(), os.fstat(f.fileno()).st_size
        n = int.from_bytes(f.read(8), "little")
        need(0 < n <= min(size - 8, 100_000_000), f"{path}: invalid header length")
        head, start = parse_dsv41_json(f.read(n), str(path)), 8 + n
        head.pop("__metadata__", None)
        at = 0
        for row in sorted(head.values(), key=lambda row: row["data_offsets"]):
            a, b = row["data_offsets"]
            need(type(a) is type(b) is int and at == a <= b, f"{path}: invalid tensor span")
            at = b
        need(start + at == size, f"{path}: bytes after the last tensor, or a cut file")
        if tensors_sha256 is not None:
            from .pqx_pool import _hash_span

            window = 32 << 20
            h = IncrementalSha256()
            for name, row in sorted(head.items()):
                dtype, shape = row["dtype"], tuple(row["shape"])
                a, b = row["data_offsets"]
                need(dtype in _POOL_DTYPES and all(type(x) is int and x > 0 for x in shape)
                     and b - a == math.prod(shape) * (4 if dtype == "I32" else 2), f"{path}: invalid {name}")
                h.update(f"{name}|torch.{_POOL_DTYPES[dtype]}|{shape}|".encode())
                for offset in range(start + a, start + b, window):
                    end = min(offset + window, start + b)
                    _hash_span(fd, offset, end, h, path)
                    if size > window and end < size and hasattr(os, "posix_fadvise"):
                        os.posix_fadvise(fd, offset, end - offset, os.POSIX_FADV_DONTNEED)
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(fd, 0, size, os.POSIX_FADV_DONTNEED)
            need(h.hexdigest() == tensors_sha256 and os.fstat(fd).st_size == size, f"{path}: tensor digest or size differs")
        return head


def fisher_label(leaf):
    return "exact completion diagonal" if leaf == "head" else "completion-masked Rademacher estimate"


def check_rows(name, rows, head, guard):
    """Each row has exactly its four tensors, of the shapes and types of its rate, and no tensor is left. Its verdict follows from its record."""
    own = []
    for r in rows:
        mine = {k: f"{r['leaf']}|{r['format']}.{k}" for k in PLANES}
        own += mine.values()
        g, where = r["guard"], f"{name}: {r['leaf']} {r['rate']}"
        need(set(mine.values()) <= set(head) and r["format"] == format_urtq_name(r["rate"]), f"{where}: tensors")
        layout = check_urtq_tensors({k: head[v] for k, v in mine.items()}, r["rate"], r["scale_dtype"], r["shape"])
        need((r["wire_bytes"], r["resident_bytes"]) == (layout.disk_bytes, layout.resident_bytes), f"{where}: bytes")
        routed, price = ".ffn.experts." in r["leaf"], r.get("price")
        valid = (price == "unit (routed policy)" or isinstance(price, str) and re.fullmatch(
            r"unit \(verified: (?:0|[1-9][0-9]*) visits, 0 completion cotangents\)", price)) if routed else price == fisher_label(r["leaf"])
        need(r.get("unit_price") is routed and valid, f"{where}: wrong price policy")
        need(r["guard_version"] == guard["version"] and set(g) == {"rel_frob", "max_row_rel_frob", "reasons"} and type(r["admitted"]) is bool
             and r["rejected"] == rejections(r["proxy_error"], g, guard["max_row_rel_frob"]) and g["reasons"] == reasons(g, r["rate"], guard["base"]) and r["admitted"] == (not r["rejected"]), f"{where}: guard")
    need(len(own) == len(set(own)) and set(own) == set(head), f"{name}: a tensor without a row, or two rows for one tensor")


def check_unit(doc):
    budget = doc["budget"]
    check_memory(doc, budget)
    process = doc["rss_bytes"] + (doc["gpu_envelope_bytes"] if budget["unified"] else 0)
    need(doc["peak_bytes"] == process and 0 < doc["wall_s"] <= SOFT_S, f"{doc['unit']['id']}: invalid process peak or duration")


def check_unit_files(here, unit, plan, guard, digests, bind, *, rows=None, preload=False):
    """``{files, markers, cells}`` of the output of one encode job. Its worker read each file again after the write, and compared the tensor
    digest. This reads each marker and header. Parity and B2 hash the payload that they use."""
    have = {str(p.relative_to(here)) for p in here.rglob("*") if p.is_file()} - {"unit.json", "COMPLETE.json"}
    out, want = dict(files={}, markers={}, cells=[]), cells(unit, plan)
    for name in sorted(n for n in have if n.endswith(".json")):
        (m, out["markers"][name]), file = load_dsv41_json(here / name), name.removesuffix(".json") + ".safetensors"
        need(m["bind"] == bind and m["guard"] == guard and m["digests"] == digests and set(m["files"]) == {file} <= have and is_digest(m["files"][file]["tensors_sha256"]), f"{unit['id']}/{name}: another job, guard, checkpoint or file")
        head = dsv41_header(here / file, m["files"][file]["tensors_sha256"] if preload else None)
        need(sum(b - a for a, b in (h["data_offsets"] for h in head.values())) == m["files"][file]["bytes"], f"{unit['id']}/{file}: payload bytes")
        check_rows(name, m["rows"], head, guard)
        out["files"][file] = m["files"][file]
        if rows is not None:
            rows[file] = m["rows"]
        out["cells"] += [[r["leaf"], r["rate"], r["admitted"]] for r in m["rows"]]
    need(have == set(out["files"]) | set(out["markers"]), f"{unit['id']}: foreign files {sorted(have ^ (set(out['files']) | set(out['markers'])))[:4]}")
    out["cells"].sort()
    seen = [(x, r) for x, r, _ in out["cells"]]
    need(len(seen) == len(want) and set(seen) == want, f"{unit['id']}: {len(seen)} cells, the plan has {len(want)}")
    lost = sorted({x for x, _ in seen} - {x for x, _, ok in out["cells"] if ok})
    need(not lost, f"{unit['id']}: leaves without an admitted rate: {lost[:4]}. The reader of the pool refuses a native fallback, because it has no B2")
    out["unit_price_leaves"] = sorted({x for x, _ in seen if ".ffn.experts." in x})
    return out


# ---- live parity and the depth gate --------------------------------------------------------------------------------------


def picked(cell_list):
    """The rate of each leaf that parity bundles. Mixed rates on purpose: expert ``e`` takes its admitted rate ``e mod n``."""
    good = {}
    for x, r, ok in sorted(cell_list):
        good.setdefault(x, []).extend([r] if ok else [])
    return {x: v[(int(x.split(".")[4]) if ".experts." in x else 0) % len(v)] for x, v in good.items() if v}, sorted(x for x, v in good.items() if not v)


def check_live(name, doc, cell_list, limits, *, head=False):
    """The live plans ran for each leaf of ``cell_list``, which comes from the accepted units and never from the receipt.

    A layer needs a dense measurement and a MoE measurement. Without that, a receipt that rejected its own experts passed (Astra WS-C R2
    P1-2). All errors are finite and within ``limits``, and no plan holds another number of bytes."""
    (rates, lost), linear, moe = picked(cell_list), doc["live"]["linear"], doc["live"]["moe"]
    need(not lost and doc["native_fallback"] == [], f"{name}: a native fallback that the plan does not have: {lost or doc['native_fallback']}")
    alone = {x: r for x, r in rates.items() if ".experts." not in x}
    routed = {x.rpartition(".")[0] for x in rates if ".experts." in x}
    need(rates and doc["rates"] == rates and linear and {x: r["rate"] for x, r in linear.items()} == alone, f"{name}: the live plans are not those of each dense leaf")
    need(head == (not routed) and (moe is None if head else isinstance(moe, dict) and bool(moe)), f"{name}: a layer needs a live MoE measurement, and the head has none")
    errors = [(x, k, r.get(k)) for x, r in linear.items() for k in ("rel_m1", "rel_m32")]
    if not head:
        expected = sorted({r for x, r in rates.items() if ".experts." in x})
        need(type(moe.get("experts")) is int and moe["experts"] == len(routed) > 0 and moe.get("rates") == expected
             and all(type(r) in (int, float) for r in moe["rates"]), f"{name}: the live MoE plan does not have each expert")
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
    kinds = {("head" if x == "head" else "experts" if ".experts." in x else "dense") for x, *_ in listed}
    need(kinds == ({"head"} if spec["layer"] == -1 else {"dense", "experts"}), f"{name}: needs a dense and an expert unit")
    check_live(name, doc, listed, spec["limits"], head=spec["layer"] == -1)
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


def check_depth(spec):
    """E-C: judge each parity receipt again, on each family, before the fan-out."""
    layers = {str(l) for l in (*spec["depth_layers"], -1)}
    need(set(spec["parity"]) == layers and all(set(v) == set(FAMILIES) for v in spec["parity"].values()), f"the depth gate needs a parity receipt of the layers {sorted(layers)} on each of {FAMILIES}")
    need(is_digest(spec["plan"].get("sha256")) and is_digest(spec["capture"].get("sha256")), "missing depth plan or capture digest")
    plan, plan_sha = load_dsv41_json(spec["plan"]["path"], spec["plan"]["sha256"])
    need(plan["depth_layers"] == spec["depth_layers"], "another depth plan")
    check_depth_layers(plan["layers"], plan["depth_layers"])
    worst, l2 = {}, None
    for layer, by in spec["parity"].items():
        refs = by["spark"]["spec"]["units"]
        need(refs == by["celestia"]["spec"]["units"], f"{layer}: families used different units")
        units = _units(refs)
        need(all(u["capture"]["sha256"] == spec["capture"]["sha256"] and u["unit"]["layer"] == int(layer) for u in units.values()),
             f"{layer}: another capture or layer")
        if layer == "2":
            l2 = refs, units
        for family, item in by.items():
            doc, _ = load_dsv41_json(item["parity"]["path"], item["parity"]["sha256"])
            need(item["spec"]["layer"] == int(layer) and item["spec"]["family"] == family, "a parity receipt under another layer or family")
            check_parity(f"depth parity of layer {layer} on {family}", doc, item["spec"], units)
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
    paired = spec.get("paired_l2")
    if "2" in layers or spec.get("require_paired_l2") or paired is not None:
        need(l2 and isinstance(paired, dict) and is_digest(paired.get("sha256")) and paired.get("path"), "need L2 pilots and pinned paired L2 evidence")
        try:
            evidence, _ = load_dsv41_json(paired["path"], paired["sha256"])
        except OSError as exc:
            raise ValueError("cannot read paired L2 evidence") from exc
        need(isinstance(evidence, dict) and evidence.get("schema") == "dsv41.paired_l2.v1" and evidence.get("draw_role") == "encode"
             and evidence.get("plan_sha256") == plan_sha and evidence.get("capture_manifest_sha256") == spec["capture"]["sha256"],
             "paired L2 evidence needs this encode draw, plan and capture")
        check_paired_l2(evidence.get("pairs"), plan["menus"], *l2_inputs(evidence, spec["capture"], *l2))
    return dict(schema="dsv41.depth.v4", verdict="PASS", producers=proofs, limits=spec["limits"], largest=worst, plan_sha256=plan_sha, capture_manifest_sha256=spec["capture"]["sha256"], paired_l2=paired,
                parity={l: {f: i["parity"] for f, i in v.items()} for l, v in spec["parity"].items()})


def depth_gate(spec, output):
    write_dsv41_json(output / "depth_gate.json", check_depth(spec))


# ---- the sealed pool -----------------------------------------------------------------------------------------------------


def validate_federated_stages(parents):
    validate_dag_stage_order(DagModelFamily.DSV41_UNIT_JSON, parents)


def unit_wire_digests(output, unit):
    from .pqx_b2_pool import pool_tensor_digests

    digests = {}
    for file, meta in unit["files"].items():
        path = _pool_file(output / file)
        need(path.is_relative_to(output.resolve()), "wire outside the unit")
        pool_tensor_digests(path, meta["tensors_sha256"], set(), observed_cells=digests)
    return digests


def write_federated_unit(output, spec, receipts, *, verifier_key):
    """Check every assembled tensor against the verifier. The result has no native job or memory sample."""
    unit = spec["unit"]
    need(unit["kind"] == "experts", "only routed experts can use volunteer wires")
    groups, verified = {}, {}
    got = check_unit_files(output, unit, spec["plan_doc"], spec["guard"], spec["digests"], spec["bind"], rows=groups)
    for r in receipts:
        key = f"{r.leaf_id}|{r.rate_label}"
        need(r.verification_mode == "CANDIDATE" and r.authentic(verifier_key)
             and r.manifest_sha256 == spec["manifests"][r.leaf_id] and key not in verified,
             f"{key}: invalid verifier receipt")
        verified[key] = r
    digests = unit_wire_digests(output, got)
    for rows in groups.values():
        for row in rows:
            key = f"{row['leaf']}|{row['format']}"
            r = verified[key]
            need(r.wire_sha256 == digests[key] and r.full_gram_distortion == row["proxy_error"]
                 and r.fp64_row_collapse_guard_passed is row["admitted"],
                 f"{key}: wire or verdict differs")
    need(verified.keys() == digests.keys() and len(verified) == len(got["cells"]), "unexpected federated cells")
    write_dsv41_json(output / "unit.json", dict(got, schema="dsv41.federated_unit.v2", unit=unit,
        bind=spec["bind"], capture=spec["capture"], code_sha256=spec["code_sha256"],
        verified={key: r.sha256 for key, r in verified.items()},
        candidate_receipts={key: asdict(r) for key, r in verified.items()}))


def seal_pool(spec, output):
    """Link the files of each accepted unit into one pool directory, and bind each marker to the whole campaign. No payload byte is copied.

    The form is the one that ``pqx_b2_pool.read_pool`` reads: ``POOL_MANIFEST.json``, then ``UNIT/COMPLETE.json``, markers and tensor files."""
    from .io_engine import ordered_thread_map

    plan, _ = load_dsv41_json(spec["plan"]["path"], spec["plan"]["sha256"])
    need(set(spec["units"]) == {u["id"] for u in plan["units"]}, "the pool needs each unit of the plan")
    records = _units(spec["units"])
    code = {r["code_sha256"] for r in records.values()}
    need(len(code) == 1, f"the units have {len(code)} versions of the encoder code")
    pool = output / "pool"
    pool.mkdir(parents=True)
    bound = dict(manifest_sha256=code.pop(), capture_manifest_sha256=spec["capture"]["sha256"], plan_sha256=spec["plan"]["sha256"], depth_receipt_sha256=spec["depth"]["sha256"], generation_id=spec["generation_id"], pool=str(pool))

    def seal(item):
        name, r = item
        here, source, bind, markers = pool / name, Path(spec["units"][name]["path"]).parent, bound | dict(unit=name, claim=r["bind"]["claim"]), {}
        for file in r["files"]:
            (here / file).parent.mkdir(parents=True, exist_ok=True)
            os.link(source / file, here / file)
        for marker, sha in r["markers"].items():
            m, _ = load_dsv41_json(source / marker, sha)
            raw = encode_dsv41_json(m | dict(bind=bind))
            (here / marker).write_bytes(raw)
            markers[marker] = bytes_sha256hex(raw)
        origin = (dict(verified=r["verified"], candidate_receipts=r["candidate_receipts"])
                  if r.get("schema") == "dsv41.federated_unit.v2" else
                  {k: r[k] for k in ("host", "job", "peak_bytes", "wall_s")})
        ref = spec.get("fallback_receipts", {}).get(spec["units"][name]["sha256"])
        if ref and "verified" not in origin:
            receipts, _ = load_dsv41_json(ref["path"], ref["sha256"])
            origin["candidate_receipts"] = {f"{v['leaf_id']}|{v['rate_label']}": v for v in receipts}
        raw = encode_dsv41_json(dict(schema="dsv41.pool_unit.v2", bind=bind, **origin, files=r["files"], markers=markers, cells=r["cells"], rejected=sum(not ok for *_, ok in r["cells"]), without_rate=[], unit_price_leaves=r["unit_price_leaves"],
                        unit_record_sha256=spec["units"][name]["sha256"]))
        (here / "COMPLETE.json").write_bytes(raw)
        return name, bytes_sha256hex(raw)

    federated = spec.get("fallback_receipts") or any(r.get("schema") == "dsv41.federated_unit.v2" for r in records.values())
    origin = dict(federated_candidate=True) if federated else {}
    write_dsv41_json(pool / "POOL_MANIFEST.json", dict(schema="dsv41.pool_manifest.v1", bound=bound, native_fallback=[], **origin, units=dict(ordered_thread_map(seal, records.items(), max_workers=8))))


def _pool_file(path):
    """Check the original components before any normalization can hide a link."""
    p = Path(path).absolute()
    canonical = Path(os.path.abspath(p))
    need(all(not d.is_symlink() and d.is_dir() for d in reversed(p.parents))
         and not p.is_symlink() and p.is_file() and p.resolve() == canonical, f"missing or linked pool input {p}")
    return canonical


def verify_mode_a_pool(manifest, seal, verifier_public_key, *, selection=None, experts=None):
    """Bind each selected expert to a sealed candidate receipt and a signed trusted wire."""
    from .dag_federated_contracts import resolve_mode_a_cell
    from .dag_federated_protocol import EXPERT_ROLE_ORDER, ServerVerifiedReceipt, shipcard_eligible
    from .io_engine import ordered_thread_map

    mode = manifest["mode_a"]
    need(not manifest.get("federated_candidate") and (mode["candidate_pool_id"], mode["candidate_manifest_sha256"]) ==
         (seal.candidate_pool_id, seal.candidate_manifest_sha256), "different Stage 8 candidate")
    candidate, _ = load_dsv41_json(_pool_file(Path(seal.candidate_pool_id) / "POOL_MANIFEST.json"),
                                    seal.candidate_manifest_sha256)
    trusted = mode.get("trusted_receipts")
    need(isinstance(trusted, dict) and trusted, "missing trusted receipts")
    decisions = {cell: resolve_mode_a_cell(**facts) for cell, facts in mode["cells"].items()}

    def read_stage8_unit(item):
        root, name, sha = item
        need(Path(name).name == name and name not in ("", ".", "..") and is_digest(sha), "invalid unit pin")
        return load_dsv41_json(_pool_file(Path(root) / name / "COMPLETE.json"), sha)[0]

    def records(root, doc):
        units = ((root, name, sha) for name, sha in doc["units"].items())
        return ordered_thread_map(read_stage8_unit, units, max_workers=8)

    sources, routed, admitted = {}, set(), set()
    for unit in records(seal.trusted_pool_id, manifest):
        need("verified" not in unit, "volunteer candidate in a release unit")
        admitted.update(f"{leaf}|{format_urtq_name(rate)}" for leaf, rate, ok in unit["cells"] if ok is True)
    for unit in records(seal.candidate_pool_id, candidate):
        receipts = unit.get("candidate_receipts", {})
        if "verified" in unit:
            need(unit["verified"] == {k: digest(v) for k, v in receipts.items()}, "wrong candidate receipt pins")
        for cell, doc in receipts.items():
            routed.add(cell.partition("|")[0])
            if cell in trusted:
                need(cell not in sources, "duplicate candidate receipt pin")
                sources[cell] = doc, "CANDIDATE" if "verified" in unit else "TRUSTED_FALLBACK_ENCODE"
    need(sources.keys() == trusted.keys(), "unbound trusted receipts")
    leaves, roles = set(), set()
    for cell, (doc, kind) in sources.items():
        source, result = ServerVerifiedReceipt.parse(doc), ServerVerifiedReceipt.parse(trusted[cell])
        leaf, label = source.leaf_id, source.rate_label
        need(cell == f"{leaf}|{label}" and leaf not in leaves and cell in admitted and cell in decisions
             and source.verification_mode == kind and source.authentic(verifier_public_key)
             and source.fp64_row_collapse_guard_passed is True and source.role == leaf.rsplit(".", 1)[-1]
             and source.wire_sha256 == mode["cells"][cell]["candidate_wire_sha256"]
             and (selection is None or selection.get(leaf) == label), "wrong selected candidate receipt")
        need((result.worker_claim_sha256 is None or result.worker_claim_sha256 == source.worker_claim_sha256)
             and shipcard_eligible(result, verifier_public_key, manifest_sha256=source.manifest_sha256,
                 cell_id=source.cell_id, leaf_id=leaf, role=source.role, rate_label=label,
                 wire_sha256=decisions[cell].bound_wire_sha256), "wrong trusted leaf receipt")
        leaves.add(leaf)
        roles.add((source.manifest_sha256, source.cell_id, source.role))
    need(leaves == routed and len(leaves) == len(roles), "incomplete selected expert receipts")
    if experts is not None:
        need(roles == {(m.sha256, m.cell_id, role) for m in experts for role in EXPERT_ROLE_ORDER},
             "different expert manifest roster")
    return decisions


class Pool:
    """A sealed pool, from the pinned SHA-256 of ``POOL_MANIFEST.json``: unit records, then markers, then tensor files. It refuses all that
    the reader of PrismaQuant refuses, but before a GPU job starts."""

    def __init__(self, root, sha256, plan, guard, digests):
        need(is_digest(sha256), "the pool manifest needs a SHA-256")
        manifest = _pool_file(Path(root) / "POOL_MANIFEST.json")
        self.root, self.plan, self.guard, self.digests = manifest.parent, plan, guard, digests
        m, self.sha256 = load_dsv41_json(manifest, sha256)
        need(isinstance(m, dict) and m.get("schema") == "dsv41.pool_manifest.v1" and isinstance(m.get("bound"), dict)
             and m["bound"].get("pool") == str(self.root) and m.get("native_fallback") == [] and isinstance(m.get("units"), dict),
             f"{root}: the pool is of another place, or has a native fallback without a B2")
        self.bound, self.records, self.units = m["bound"], m["units"], {u["id"]: u for u in plan["units"]}
        self.federated = m.get("federated_candidate") is True
        have = {p.name for p in self.root.iterdir()} - {"POOL_MANIFEST.json"}
        need(set(self.records) == set(self.units) == have, f"{root}: missing or foreign units {sorted(have ^ set(self.units))[:4]}")

    def record(self, u):
        here, bind = self.root / u["id"], self.bound | dict(unit=u["id"])
        sha = self.records[u["id"]]
        need(is_digest(sha), f"{u['id']}: missing unit digest")
        d, _ = load_dsv41_json(_pool_file(here / "COMPLETE.json"), sha)
        if self.federated and "verified" in d:
            need(u["kind"] == "experts" and not {"host", "job", "peak_bytes", "wall_s"} & d.keys()
                 and isinstance(d["verified"], dict) and all(map(is_digest, d["verified"].values())),
                 "invalid federated unit record")
        else:
            need("verified" not in d and d["job"]["exit"] == 0, "failed native job or volunteer marker")
        need(d["bind"] == bind | dict(claim=d["bind"]["claim"]), f"{u['id']}: foreign unit")
        return d

    def check_files(self, u, d, *, rows=None, preload=False):
        here = self.root / u["id"]
        need(not any(p.is_symlink() for p in (here, *here.rglob("*"))), f"{u['id']}: a symbolic link in the pool")
        got = check_unit_files(here, u, self.plan, self.guard, self.digests, d["bind"], rows=rows, preload=preload)
        if self.federated and "verified" in d:
            need(d["verified"].keys() == {f"{leaf}|{format_urtq_name(rate)}" for leaf, rate, _ in got["cells"]},
                 "invalid federated unit record")
        need(all(got[k] == d[k] for k in ("files", "markers", "cells")), f"{u['id']}: the record is not that of its files")

    def unit(self, u):
        """``[(marker row, file, tensor digest)]`` of one unit."""
        d, rows = self.record(u), {}
        self.check_files(u, d, rows=rows)
        return [(r, f"{u['id']}/{file}", d["files"][file]["tensors_sha256"]) for file, group in rows.items() for r in group]

    def layer(self, layer):
        """``({leaf: {format: marker row}}, {(leaf, format): file}, {file: tensor digest})`` of one layer, or of the head (-1)."""
        rows, at, files = {}, {}, {}
        for u in self.units.values():
            for r, file, sha in self.unit(u) if u["layer"] == layer else ():
                need((r["leaf"], r["format"]) not in at, f"{file}: repeated cell {r['leaf']}|{r['format']}")
                rows.setdefault(r["leaf"], {})[r["format"]], at[r["leaf"], r["format"]], files[file] = r, file, sha
        need(at, f"the pool has no layer {layer}")
        return rows, at, files


def dsv41_roster_sha256(layers, source):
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
            formats, (stem, routed, _) = [format_urtq_name(r) for r in sorted(r["rate"] for r in menu.values())], leaf.partition(".experts.")
            need(menus.setdefault(stem + ".experts" if routed else name, formats) == formats, f"{leaf}: the experts of a layer have different menus")
    return digest(dict(config=source["config_sha256"], index=source["index_sha256"], shapes=shapes, sources=sources, rows=rows, menus=menus))


# ---- the release decision and the B2 shards ------------------------------------------------------------------------------

EVIDENCE = dict(top={"config_sha256", "index_sha256", "source_tensors_sha256", "roster_sha256", "pool_manifest_sha256", "identity_sha256", "bound", "guard", "b2"},
                bound={"manifest_sha256", "capture_manifest_sha256", "plan_sha256", "depth_receipt_sha256", "generation_id", "pool"},
                b2={"contract", "writer_sha256", "draw_sha256", "mask_sha256", "seed", "probes", "seq_len", "draw_role", "probe_distribution", "temperature"})


def writer_sha256():
    """The digest of the code that makes and writes the scores. The release decision names it."""
    return tree_sha(Path(__file__).parent, ("pqx_dsv41_dag.py", "pqx_dsv41_workers.py", "pqx_dsv41_contract.py"))


def read_dsv41_decision(path, sha256):
    """The pinned ``prismaquant.pqx_release_decision.v1`` with the exact fields and types of its reader."""
    need(is_digest(sha256), "decision needs a SHA-256")
    doc, _ = load_dsv41_json(path, sha256)
    need(isinstance(doc, dict) and set(doc) == {"schema", "plans", "evidence"} and doc["schema"] == "prismaquant.pqx_release_decision.v1", f"{path}: not a release decision")
    e = doc["evidence"]
    need(set(e) == EVIDENCE["top"] and set(e["bound"]) == EVIDENCE["bound"] and set(e["b2"]) == EVIDENCE["b2"], f"{path}: the evidence has other fields")
    need(all(is_digest(d[k]) for d in (e, e["bound"], e["b2"]) for k in d if k.endswith("_sha256")) and e["b2"]["contract"] == CONTRACT, f"{path}: a digest or the contract of the evidence")
    need(isinstance(doc["plans"], dict) and doc["plans"] and all(map(is_digest, doc["plans"].values())), f"{path}: the decision approves no plan")
    check_method(e["b2"], str(path))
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
    return dict({k: pins["source"][k] for k in ("config_sha256", "index_sha256")}, source_tensors_sha256=pins["source_tensors_sha256"], roster_sha256=roster, pool_manifest_sha256=pool.sha256, identity_sha256=capture_identity_sha256,
                bound=pool.bound, guard=pool.guard, b2=dict(method, contract=CONTRACT, writer_sha256=writer_sha256(), draw_sha256=pinned["sha256"], mask_sha256=mask))


def _file_pin(ref, name, base=Path()):
    check.mapping(ref, where=name)
    need(ref.keys() == {"path", "sha256"} and is_digest(ref["sha256"]), f"{name} must be a file pin with a SHA-256")
    return dict(ref, path=str(base / check.string(ref["path"], where=f"{name} path")))


def _check_pool_plan(plan, capture_plan):
    need(isinstance(plan, dict) and plan.get("schema") == "dsv41.dag.v4" and plan.get("native_fallback") == []
         and plan.keys() <= {"schema", "units", "menus", "native_fallback", "layers", "experts", "groups", "depth_layers"}
         and isinstance(plan.get("units"), list) and plan["units"] and isinstance(plan.get("menus"), dict)
         and plan["menus"].keys() == {"head", "attn", "shared", "routed"}, "invalid B2 pool plan")
    layers, experts, _ = (check.integer(plan.get(k), where=k, minimum=1) for k in ("layers", "experts", "groups"))
    need(layers == capture_plan["layers"], "pool plan differs from capture layers")
    for key in ("head", "attn", "shared", "routed"):
        rates = plan["menus"].get(key)
        need(isinstance(rates, list) and rates and len({format_urtq_name(r) for r in rates}) == len(rates), f"invalid pool menu for {key}")
    seen, dense, spans = set(), set(), {}
    for u in plan["units"]:
        need(isinstance(u, dict) and u.keys() == {"id", "kind", "layer", "experts"} and type(u["layer"]) is int
             and isinstance(u["id"], str) and u["id"] not in seen, "invalid or repeated pool unit")
        name, kind, layer, span = (u[k] for k in ("id", "kind", "layer", "experts"))
        seen.add(name)
        if kind == "head":
            need(name == "head" and layer == -1 and span is None, "invalid pool head")
        elif kind == "dense":
            need(0 <= layer < layers and name == f"L{layer:02d}-dense" and span is None, "invalid dense pool unit")
            dense.add(layer)
        else:
            need(kind == "experts" and 0 <= layer < layers and isinstance(span, list) and len(span) == 2
                 and all(type(i) is int for i in span) and 0 <= span[0] < span[1] <= experts
                 and name == f"L{layer:02d}-e{span[0]:03d}-{span[1]:03d}", "invalid expert pool unit")
            spans.setdefault(layer, []).append(span)
    need("head" in seen and len(dense) == layers and spans.keys() == dense, "incomplete pool plan")
    for cuts in spans.values():
        tiles(sorted(cuts, reverse=True), experts, "pool expert spans")
    if "depth_layers" in plan:
        check_depth_layers(layers, plan["depth_layers"])
        pilots(plan)


def open_pool(spec, gen=None):
    """Check the seal against the pinned capture and plan. The seal names the encoder that made the pool."""
    plan_ref, pool_ref = (_file_pin(spec.get(k), k) for k in ("plan", "pool"))
    manifest = Path(pool_ref["path"])
    need(manifest.name == "POOL_MANIFEST.json", "pool must pin POOL_MANIFEST.json")
    plan, sha = load_dsv41_json(_pool_file(plan_ref["path"]), plan_ref["sha256"])
    pins, capture = spec["pins"], spec["capture"]
    capture_plan = gen["plan"] if gen is not None else pins["capture"]
    _check_pool_plan(plan, capture_plan)
    if "encode" in spec:
        need(plan == make_plan(capture_plan, spec["encode"]), "pool plan differs from encode")
    pool = Pool(manifest.parent, pool_ref["sha256"], plan, pins["guard"], checkpoint(pins["source"]))
    bound = pool.bound
    need(bound.keys() == EVIDENCE["bound"] and all(is_digest(v) for k, v in bound.items() if k.endswith("_sha256"))
         and bound["capture_manifest_sha256"] == capture["sha256"] and bound["plan_sha256"] == sha
         and bound["generation_id"] == spec["generation_id"] and (gen is None or gen["generation_id"] == spec["generation_id"]),
         "pool binding differs from capture, generation or plan")
    return plan, pool


def checkpoint(source):
    return {k: source[k] for k in ("config_sha256", "index_sha256")}


def b2_decision(spec, output):
    """Prove the whole decision before the first forward job. Then list what each layer must score."""
    check_b2_inputs(spec)
    from .io_engine import ordered_thread_map

    decision = read_dsv41_decision(spec["decision"]["path"], spec["decision"]["sha256"])
    g, _ = open_capture(spec["capture"]["root"], spec["capture"]["sha256"], spec["pins"])
    plan, pool = open_pool(spec, g)
    check_b2_mounts(spec["runtime"], (pool.root, spec["plan"]["path"], spec["decision"]["path"]))
    layers = list(ordered_thread_map(pool.layer, range(-1, plan["layers"]), max_workers=8))
    roster = dsv41_roster_sha256([rows for rows, *_ in layers], spec["pins"]["source"])
    need(roster == spec["b2"]["roster_sha256"], f"the pool has the roster {roster}, not the pinned {spec['b2']['roster_sha256']}")
    decided(decision["evidence"], b2_facts(spec, plan, pool, g["identity_sha256"], roster))
    expected = {}
    for layer, (rows, at, files) in zip(range(-1, plan["layers"]), layers):
        menu = {x: sorted(f for f, r in by.items() if r["admitted"]) for x, by in rows.items()}
        need(all(menu.values()), f"layer {layer}: a leaf without an admitted rate")
        expected[str(layer)] = dict(menu=menu, renders={at[x, f]: files[at[x, f]] for x, good in menu.items() for f in good})
    write_dsv41_json(output / "expected.json", expected)
    write_dsv41_json(output / "evidence.json", decision["evidence"])


def _preload_receipt(spec, *, warm):
    """Count sealed payload bytes. Only the worker reads the payloads."""
    plan, pool = open_pool(spec)
    lo, hi = spec["layers"]
    need(type(lo) is type(hi) is int and 0 <= lo < hi <= plan["layers"], "invalid preload cut")
    files = size = 0
    for unit in plan["units"]:
        layer = unit["layer"]
        if lo <= layer < hi or layer == -1 and hi == plan["layers"]:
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
    menu, renders = {}, {}
    for l in r["layers"]:
        menu, renders = menu | expected[str(l)]["menu"], renders | expected[str(l)]["renders"]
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
    """One forward part and one cut of the first shard passed all checks within the limits. Only then may the other shards start."""
    docs = [load_dsv41_json(ref["path"], ref["sha256"])[0] for ref in spec["parts"]]
    need([b2_shape(d["part"]) for d in docs] == ["b2_forward", "b2_reverse"]
         and docs[0]["part"]["rows"] == docs[1]["part"]["rows"] and docs[0]["env"]["WSC_HOST"] == docs[1]["env"]["WSC_HOST"],
         "B2 pilot needs the forward and first reverse on one host and shard")
    parts = {d["part"]["name"]: part_memory(d, Path(ref["path"]).parent)[1] for ref, d in zip(spec["parts"], docs)}
    need(len(parts) == 2, "duplicate pilot part")
    return dict(schema="dsv41.b2_pilot.v2", process_budget_bytes=BUDGET, limit_s=SOFT_S, parts=parts)


def b2_pilot(spec, output):
    write_dsv41_json(output / "pilot.json", check_pilot(spec))


def joined_receipts(spec):
    """Rebuild the exact receipt bytes and manifest from the accepted part pins."""
    need(set(spec["shards"]) == {"{:03d}_{:03d}".format(*map(int, key.split(":"))) for key in spec["b2"]["active"]},
         "B2 receipt shards differ from the draw")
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
        total += active
        receipt = dict(got, schema="prismaquant.pqx_b2_pool.v2", evidence=spec["evidence_doc"], rows=rows, active_targets=active)
        receipts[f"b2_{shard}"] = bytes_sha256hex(encode_dsv41_json(receipt))
        yield f"receipt/{shard}", f"receipts/b2_{shard}.json", receipt
    manifest = dict(schema="dsv41.b2_manifest.v2", decision_sha256=spec["decision"]["sha256"], active_targets=total, receipts=receipts)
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


CPU = {"capture": verify_capture, "depth": depth_gate, "seal": seal_pool, "decision": b2_decision, "preload": preload_cut,
       "pilot": b2_pilot, "receipts": b2_receipts, "drop": drop_state}


# ---- acceptance ----------------------------------------------------------------------------------------------------------


def accept_dsv41(stage, spec, output):
    """Check the output of a stage again in the controller. Return its named, pinned files."""
    ref = lambda name: dict(path=str(output / name), sha256=file_sha(output / name))
    op = spec["op"]
    if op in ("encode", "parity"):
        doc = read(output / ("unit.json" if op == "encode" else "parity.json"))
        need(doc["budget"] == spec["budget"], "another attempt budget")
    if op == "capture":
        doc = read(output / "capture.json")
        need(read(output / "plan.json") == spec["plan"] and doc["manifest_sha256"] == spec["capture"]["sha256"], "another plan or capture")
        return dict(capture=ref("capture.json"), plan=ref("plan.json"))
    if op == "encode":
        unit = spec["unit"]
        host = spec["policy"].get(doc["host"], {})
        admits(spec["policy"], doc["host"], "encode", unit["kind"], unit["experts"])
        check_unit(doc)
        got = check_unit_files(output, unit, spec["plan_doc"], spec["guard"], spec["digests"], doc["bind"])
        need(doc["schema"] == "dsv41.encode_unit.v1" and doc["unit"] == unit and doc["bind"]["unit"] == unit["id"] and all(doc[k] == v for k, v in got.items()) and doc["read_back"] == len(got["files"]), f"{unit['id']}: the record is not that of its files")
        need(doc["capture"] == spec["capture"] and doc["job"]["exit"] == 0 and [doc["env"]["WSC_IMAGE_ID"], doc["env"]["WSC_WHEEL_SHA"]] == [spec["host_pins"][host["kind"]][k] for k in ("image_id", "wheel_sha256")], f"{unit['id']}: another capture, image or wheel")
        need(doc["host"] == doc["env"]["WSC_HOST"] == spec["host"]["name"] == spec.get("pilot_host", doc["host"]) and doc["code_sha256"] == spec["code_sha256"], "another encode host or worker")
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
        m = read(output / "pool/POOL_MANIFEST.json")
        need(m["units"].keys() == spec["units"].keys() and m["bound"]["pool"] == str(output / "pool") and m["bound"]["depth_receipt_sha256"] == spec["depth"]["sha256"], "another pool")
        return dict(pool=ref("pool/POOL_MANIFEST.json"))
    if op == "decision":
        need(read(output / "evidence.json") == read_dsv41_decision(spec["decision"]["path"], spec["decision"]["sha256"])["evidence"], "another decision")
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
    if "pool" in docs:
        need(until in ("dsv41_b2_pilot", "dsv41_b2") and "b2" in docs, "pool requires a B2 target and b2 settings")
    else:
        need("encode" in docs, "missing encode section")


def _check_dsv41_encode(encode):
    required = {"menus", "experts", "experts_per_unit", "o_groups"}
    need(required <= check.mapping(encode, where="encode").keys() <= required | {"depth_layers", "paired_l2"}, "missing or unknown encode setting")


def _pool_input(docs, base=Path(), gen=None):
    section = check.mapping(docs["pool"], where="pool")
    need({"plan", "pool"} <= section.keys() <= {"schema", "plan", "pool"}
         and section.get("schema", "dsv41.pool_input.v1") == "dsv41.pool_input.v1", "invalid pool input schema or fields")
    refs = {k: _file_pin(section[k], k, base) for k in ("plan", "pool")}
    for ref in refs.values():
        ref["path"] = str(_pool_file(ref["path"]))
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
    need(isinstance(doc, dict) and doc["schema"] == SCHEMA and doc.keys() <= {"schema", "capture", *SECTIONS}, "unknown recipe section")
    base = Path(path).parent
    pool_base = base
    _check_target(doc, until)
    for name, first in SECTIONS.items():
        if name in ("pool", "encode") and name not in doc:
            continue
        if TARGETS.index(first) <= TARGETS.index(until):
            ref = _file_pin(doc.get(name), name, base)
            if name == "pool":
                pool_base = _pool_file(ref["path"]).parent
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
    if "pool" in docs:
        _pool_input(docs, pool_base)
    else:
        _check_dsv41_encode(docs["encode"])
    if "paired_l2" in docs.get("encode", {}):
        ref = _file_pin(docs["encode"]["paired_l2"], "paired_l2", base)
        docs["encode"]["paired_l2"] = dict(ref, path=str(Path(ref["path"]).resolve()))
    if "b2" in docs:
        b2 = docs["b2"]
        need({"hosts", "draw", "draw_role", "probe_distribution", "temperature", "roster_sha256", "active", "cuts", "experts_per_token", "decision"} <= b2.keys(), "b2 needs its tuning and a release decision")
        ref = _file_pin(b2["decision"], "decision", base)
        check_b2_mounts(docs["runtime"], (ref["path"],))
        ref = b2["decision"] = dict(ref, path=str(Path(ref["path"]).resolve()))
        sweep_method(pins, b2)
        read_dsv41_decision(ref["path"], ref["sha256"])  # Its form, before anything runs. The decision node proves its content.
        need(set(b2["hosts"]) <= {h for h, v in pins["fleet"].items() if v["kind"] == "spark"}, "only the Sparks score")
    return raw, docs


def _bind_dsv41(docs, documents):
    """The attempt names its host, how that host encodes and, for an added host, the document that admits it."""
    def bind(request, chosen):
        host, = chosen
        v = docs["pins"]["fleet"][host]
        kind = KINDS[v["kind"]]
        spec = request["spec"]
        spec["host"] = dict(kind, name=host, kind=v["kind"], model=docs["b2"]["hosts"][host] if spec["op"] == "b2" else v["model"], image=docs["runtime"]["images"][v["kind"]], wheel=docs["runtime"]["wheels"][v["kind"]], pins=docs["pins"]["hosts"][v["kind"]])
        if host in documents:
            spec["host_eligibility"] = documents[host]
        return request
    return bind


def graph(docs, out, until, fleet, documents, launcher, store):
    """Build the DSV4.1 nodes with the fleet and storage policy of the campaign controller."""
    _check_target(docs, until)
    if "b2" in docs:
        check_b2_inputs(docs)
    execution = docs["execution"]
    revisions = execution.get("revisions", {})
    pins, runtime, capture = docs["pins"], docs["runtime"], docs["capture"]
    g = generation(Path(capture["root"]) / "GENERATION.json", pins)
    plan = _pool_input(docs, gen=g) if "pool" in docs else make_plan(g["plan"], docs["encode"])
    if "pool" not in docs and until != "dsv41_capture" and plan["layers"] > max(DEPTH_LAYERS):
        need(docs["encode"].get("paired_l2"), "production depth needs paired_l2")
    base = ResourceReq.from_dict(dict(dict(cores=4, memory_gib=8, walltime_s=1800, ttl_s=1800, placement="x86_64"), **execution["resources"]))
    need(base.output_bytes > 0 and not base.gpus and not base.io_preload, "execution.resources needs the output bytes of a CPU stage")
    shared = dict(capture={k: capture[k] for k in ("root", "sha256")} | dict(kept=pins["continuation"]["parts"]), runtime={k: runtime[k] for k in sorted(set(runtime) - {"images", "wheels"})}, guard=pins["guard"], digests=checkpoint(pins["source"]))
    from .fleet_defaults import SPARK_SHARED_GIB

    nodes, prepare = {}, {}
    inventory = {h.host: h for h in fleet.hosts}
    worker_sha = tree_sha(Path(__file__).parent, ("pqx_dsv41_workers.py", "pqx_dsv41_contract.py"))

    def add(name, after, make, req=base, bind=None, colocate=None, cache_group=None, any_after=()):
        if not req.gpus:
            req = replace(req, host_limit_bytes=req.memory_gib * GIB)
        nodes[name] = Node((*launcher, "--worker", stage_of(name)), after=tuple(dict.fromkeys(after)), resource_req=req, bind_host=bind, colocate=colocate, revision=revisions.get(name),
                           cache_group=cache_group, any_after=any_after, input_pins=dict(output_root=codec.sha256(str(out)), worker=worker_sha))
        prepare[name] = make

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

    if "pool" not in docs:
        add("dsv41_capture", (), lambda p: dict(op="capture", capture=capture, pins=pins, plan=plan))
        if until == "dsv41_capture":
            return CampaignGraph(nodes, root=Path(out) / "objects", prepare=lambda name, parents: prepare[name](parents), accept=accept_dsv41, store=store)
        _encode_nodes(docs, plan, add, gpu, shared, fleet, worker_sha)
    if "b2" in docs:
        _b2_nodes(docs, plan, add, gpu, shared)
    required = {until}
    for name in reversed(CampaignGraph(nodes).nodes):
        if name in required:
            required.update(nodes[name].after, nodes[name].any_after)
    unknown = revisions.keys() - nodes.keys()
    need(not unknown, f"unknown execution.revisions nodes: {sorted(unknown)}")
    return CampaignGraph({n: v for n, v in nodes.items() if n in required}, root=Path(out) / "objects", prepare=lambda name, parents: prepare[name](parents), accept=accept_dsv41, store=store)


def _encode_nodes(docs, plan, add, gpu, shared, fleet, worker_sha):
    pins, capture, execution = docs["pins"], docs["capture"], docs["execution"]
    by_id, first, limits = {u["id"]: u for u in plan["units"]}, pilots(plan), {k: v for k, v in pins["parity"].items() if k.startswith("rel_")}
    unit_name = "dsv41_encode[{}]".format
    label = lambda layer: "head" if layer == -1 else f"L{layer:02d}"
    host_pins = {k: pins["hosts"][k] for k in sorted({v["kind"] for v in pins["fleet"].values()})}
    plan_ref = lambda p: p["dsv41_capture"]["plan"]
    code = digest([worker_sha, pins["numerics_sha256"], pins["harness"]])

    def encode(unit, **pilot):
        return lambda p: dict(shared, op="encode", unit=unit, plan_doc={k: plan[k] for k in ("menus", "groups")}, generation_id=capture["generation_id"], source=pins["source"], harness=pins["harness"], source_tensors_sha256=pins["source_tensors_sha256"],
                              shared_source=pins["shared_source"], numerics_sha256=pins["numerics_sha256"], policy=pins["fleet"], host_pins=host_pins,
                              code_sha256=code, **pilot)

    eligible = {name: encode_hosts(docs, fleet, u) for name, u in by_id.items()}
    producers = producer_pilots(plan, eligible, set(first.values()))
    for name, u in (by_id | {k: u for k, (_, u) in producers.items()}).items():
        hosts = (producers[name][0],) if name in producers else eligible[name]
        need(hosts, f"no host may encode {name}")
        gate = () if name in first.values() or name in producers else ("dsv41_depth_gate",)
        make = encode(u, pilot_host=hosts[0]) if name in producers else encode(u)
        request = gpu(hosts, encode_shape(u, execution.get("memory_bounds")), ESTIMATE_S[u["kind"]], 2 << 30 if u["kind"] == "experts" else 4 << 30)
        add(unit_name(name), ("dsv41_capture", *gate), make, *request, cache_group=f"dsv41_source:{label(u['layer'])}")

    def parity(layer, family, ids):
        def make(p):
            return dict(shared, op="parity", layer=layer, family=family, limits=limits, units={i: p[unit_name(i)]["unit"] for i in ids}, plan_doc={k: plan[k] for k in ("menus", "groups")}, source=pins["source"], harness=pins["harness"],
                        source_tensors_sha256=pins["source_tensors_sha256"], shared_source=pins["shared_source"], numerics_sha256=pins["numerics_sha256"], policy=pins["fleet"], hosts=host_pins)
        return make

    judged = {}
    for layer in (*plan["depth_layers"], -1):
        ids = [i for (l, _), i in first.items() if l == layer]
        for family in FAMILIES:
            hosts = [h.host for h in fleet.hosts if pins["fleet"].get(h.host, {}).get("kind") == family and "parity" in pins["fleet"][h.host]["stages"]]
            need(hosts, f"no {family} host may judge the parity")
            name = f"dsv41_parity[{label(layer)}-{family}]"
            judged[layer, family] = name, parity(layer, family, ids)
            add(name, map(unit_name, ids), judged[layer, family][1], *gpu(hosts, "parity", ESTIMATE_S["parity"], 1 << 30))

    def depth(p):
        # The judge gets the same request that the parity node had, so it repeats the same comparison.
        at = {str(l): {f: dict(parity=p[name]["parity"], spec=make(p)) for (m, f), (name, make) in judged.items() if m == l} for l in (*plan["depth_layers"], -1)}
        keep = ("layer", "family", "limits", "units", "guard", "policy", "hosts")
        proofs = {k: dict(host=h, work=u, unit=p[unit_name(k)]["unit"]) for k, (h, u) in producers.items()}
        return dict(op="depth", producers=proofs, code_sha256=code, depth_layers=plan["depth_layers"], require_paired_l2=2 in plan["depth_layers"], paired_l2=docs["encode"].get("paired_l2"),
                    limits=limits, plan=plan_ref(p), capture=shared["capture"], parity={l: {f: dict(i, spec={k: i["spec"][k] for k in keep}) for f, i in v.items()} for l, v in at.items()})

    add("dsv41_depth_gate", ("dsv41_capture", *(n for n, _ in judged.values()), *map(unit_name, first.values()), *map(unit_name, producers)), depth)
    add("dsv41_encode", ("dsv41_capture", "dsv41_depth_gate", *map(unit_name, by_id)), lambda p: dict(
        op="seal", plan=plan_ref(p), capture=capture, generation_id=capture["generation_id"], depth=p["dsv41_depth_gate"]["depth"], units={i: p[unit_name(i)]["unit"] for i in by_id}))


def _b2_nodes(docs, plan, add, gpu, shared):
    """Each shard is a chain on one host: a forward job leaves its state on the local NVMe, and each reverse job takes one cut of the layers.

    The first part and the first cut of the first shard are the pilot. No other forward job starts before it passed."""
    b2, pins, capture = docs["b2"], docs["pins"], docs["capture"]
    name, _ = check_b2_inputs(docs)
    shards = b2_shards(b2, plan["layers"], pins["draws"][name]["rows"])
    tuning = {k: v for k, v in b2.items() if k != "decision"}
    pinned = docs.get("pool")
    parents = () if pinned else ("dsv41_capture", "dsv41_encode")

    def common(p):
        refs = pinned or dict(plan=p["dsv41_capture"]["plan"], pool=p["dsv41_encode"]["pool"])
        return dict(shared, pins=pins, b2=tuning, decision=b2["decision"], generation_id=capture["generation_id"], **refs)

    add("dsv41_b2_decision", parents, lambda p: dict(common(p), op="decision"))
    requests = {k: gpu(sorted(b2["hosts"]), k, ESTIMATE_S["b2"], 1 << 30) for k in ("b2_forward", "b2_reverse")}
    filesystem = requests["b2_forward"][0].filesystem
    preload = ResourceReq(cores=2, memory_gib=2, io_preload=True, walltime_s=1800, placement="cpu",
                          filesystem=filesystem, output_bytes=1 << 20, estimated_duration_s=240)
    drop_gib = check.integer(docs["execution"].get("drop_memory_gib", 2), where="drop_memory_gib", minimum=1, maximum=90)
    drop = ResourceReq(cores=1, memory_gib=drop_gib, walltime_s=600, placement="aarch64", filesystem=filesystem,
                       output_bytes=1 << 20, exclusive="gb10" if drop_gib * GIB > BUDGET else None)

    def part(shard, rows, layers, above, forward=None):
        def make(p):
            held = p["dsv41_b2_decision"]
            state = above and load_dsv41_json(p[above]["part"]["path"], p[above]["part"]["sha256"])[0]["state"]
            owner = forward and Path(p[forward]["part"]["path"]).parent
            if owner:
                need(state["dir"] == state_dir(owner) and is_digest(state["sha256"]), "invalid predecessor state")
            return dict(common(p), op="b2", forward=str(owner) if owner else None, part=dict(name=f"{shard}-" + ("forward" if layers is None else "L{:02d}_{:02d}".format(*layers)), rows=rows, layers=layers), layers=plan["layers"], state=state, expected=held["expected"], evidence=held["evidence"],
                        evidence_doc=load_dsv41_json(held["evidence"]["path"], held["evidence"]["sha256"])[0])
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
        add(loads[i], deps, lambda p, cut=cut: dict(common(p), op="preload", layers=cut), preload, any_after=progress)
    for shard, v in shards.items():
        gate = () if shard == first else ("dsv41_b2_pilot",)
        names = parts_of[shard]
        add(names[0], (*inputs, *gate), part(shard, v["rows"], None, None), *requests["b2_forward"])
        for i, cut in enumerate(cuts):
            pilot = ("dsv41_b2_pilot",) if shard == first and i == 1 else ()
            add(names[i+1], (*inputs, names[0], names[i], *pilot, loads[i]), part(shard, v["rows"], cut, names[i], names[0]),
                *requests["b2_reverse"], colocate=names[i], cache_group=f"dsv41_pool:{labels[i]}")
        if shard == first:
            add("dsv41_b2_pilot", names[:2], lambda p, names=tuple(names[:2]): dict(op="pilot", parts=[p[n]["part"] for n in names]))
        add(f"dsv41_b2[{shard}-drop]", (names[0], names[-1], "dsv41_b2_pilot"), lambda p, name=names[0], shard=shard: dict(op="drop", shard=shard, forward=str(Path(p[name]["part"]["path"]).parent)), drop, colocate=names[0])
    add("dsv41_b2", ("dsv41_b2_decision", "dsv41_b2_pilot", *(n for names in parts_of.values() for n in names[1:]), *(f"dsv41_b2[{s}-drop]" for s in shards)), lambda p: dict(
        op="receipts", b2=tuning, decision=b2["decision"], evidence_doc=load_dsv41_json(p["dsv41_b2_decision"]["evidence"]["path"], p["dsv41_b2_decision"]["evidence"]["sha256"])[0],
        shards={s: [p[n]["part"] for n in names[1:]] for s, names in parts_of.items()}))
