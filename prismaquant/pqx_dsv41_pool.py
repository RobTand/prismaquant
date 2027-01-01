"""DSV4.1 pool plans and pinned files shared by workers and evidence readers."""
import math
import os
from pathlib import Path
import re

from .contract_checks import Contract, strict_json_loads
from .digests import DIRECT_ASCII_INDENT1_STRICT, IncrementalSha256, bytes_sha256hex
from .pqx_dsv41_contract import ROUTED_ENCODER, ROUTED_RATES
from .urtq_names import format_urtq_name

EXPERT_RATE_LIMIT = 16 * 6

check = Contract(ValueError, "DSV4.1: ")
need = check.require

DEPTH_LAYERS = (2, 10, 20, 30, 39)
_POOL_DTYPES = {"I16": "int16", "I32": "int32", "F16": "float16", "BF16": "bfloat16"}
_HEX = re.compile(r"[0-9a-f]{64}")


def parse_dsv41_json(raw, where="JSON"):
    return strict_json_loads(raw, duplicate=lambda k: ValueError(f"{where}: repeated key {k}"), constant=lambda k: ValueError(f"{where}: {k}"))


def load_dsv41_json(path, sha256=None):
    """``(document, SHA-256)`` from one read, so no other bytes can be checked than those that are used."""
    raw = Path(path).read_bytes()
    sha = bytes_sha256hex(raw)
    need(sha256 in (None, sha), f"{path}: SHA-256 {sha}, not {sha256}")
    return parse_dsv41_json(raw, str(path)), sha


def encode_dsv41_json(doc):
    return DIRECT_ASCII_INDENT1_STRICT.encoded(doc) + b"\n"


def is_digest(value):
    return type(value) is str and _HEX.fullmatch(value) is not None


def _fmt_name(rate, *, allow_v11=False):
    return format_urtq_name(rate, allow_v11=True) if allow_v11 else format_urtq_name(rate)


def routed_format(plan, rate, *, allow_v11=False):
    family = plan["codec_family"].get(str(int(rate * 256))) if "codec_family" in plan else "URTQ1"
    if family == "MXL1":
        from .urtq_names import format_mxl1_name
        return format_mxl1_name(rate)
    need(family == "URTQ1", "unsupported routed codec family")
    return _fmt_name(rate, allow_v11=allow_v11)


def check_families(plan):
    families = plan.get("codec_family")
    if "codec_family" in plan:
        need(isinstance(families, dict) and families.keys() == {str(int(256 * r)) for r in plan["menus"]["routed"]}
             and "MXL1" in families.values() and set(families.values()) <= {"URTQ1", "MXL1"},
             "invalid routed codec_family map")


def plan_allows_v11(plan):
    return bool(isinstance(plan, dict) and plan.get("allow_v11"))


def is_sparse_plan(plan):
    return isinstance(plan, dict) and plan.get("schema") == "dsv41.dag.v6"


def is_probe_plan(plan):
    """A v6 plan whose routed cells are the winners of a probe (#6661). It has no panel, no anchor and no Wave 0."""
    return is_sparse_plan(plan) and "probe_wave" in plan


def expert_ids(unit):
    return unit["expert_ids"] if "expert_ids" in unit else range(*unit["experts"])


def rate(q):
    return q // 256 if q % 256 == 0 else q / 256


def unit_rates(leaf, unit, menus):
    """Use the unit's rate list for delta and selective work, and the list of the expert for a unit of winners. Other units use the menu of the leaf."""
    if isinstance(unit, dict) and "expert_rates" in unit:
        need(unit.get("kind") == "experts" and ".experts." in leaf, f"{leaf}: unit rates are only valid for routed expert units")
        return list(map(rate, unit["expert_rates"][leaf.split(".")[4]]))
    if isinstance(unit, dict) and "rates" in unit:
        need(unit.get("kind") == "experts" and ".experts." in leaf, f"{leaf}: unit rates are only valid for routed expert units")
        return list(unit["rates"])
    return menu_of(leaf, menus)


def check_depth_layers(layers, depths):
    need(isinstance(depths, (list, tuple)) and depths and all(type(l) is int and 0 <= l < layers for l in depths)
         and len(set(depths)) == len(depths), "depth_layers must name distinct body layers")
    need(layers <= max(DEPTH_LAYERS) or set(DEPTH_LAYERS) <= set(depths), f"depth_layers must include {DEPTH_LAYERS}")


def make_plan(capture_plan, encode, *, base_plan=None, base_plan_sha256=None, base_pool_manifest_sha256=None):
    """Every unit of the pool: routed spans inside one layer, the dense leaves of each layer, and the head. No unit names a host.

    When ``base_plan`` is given, produces a ``dsv41.dag.v5`` merged plan keeping all immutable base units (with their base routed rates
    pinned per unit) and appending routed-only delta units ``L{l:02d}-e{lo:03d}-{hi:03d}-v11`` for the disjoint incremental routed menu."""
    layers, experts, size = capture_plan["layers"], check.integer(encode["experts"], where="experts", minimum=1), check.integer(encode["experts_per_unit"], where="experts_per_unit", minimum=1)
    groups = check.integer(encode["o_groups"], where="o_groups", minimum=1)
    depths = encode.get("depth_layers", DEPTH_LAYERS)
    check_depth_layers(layers, depths)
    allow_v11 = bool(encode.get("allow_v11", False))
    menus = check.mapping(encode["menus"], where="encode menus")
    need(menus.keys() <= {"head", "attn", "shared", "routed"}, "unknown encode menu key")
    if allow_v11 and base_plan is None:
        menus = {"routed": list(ROUTED_RATES), **menus}
    rates = menus.get("routed")
    need(isinstance(rates, list) and rates, "missing or invalid routed rates")
    size = min(size, EXPERT_RATE_LIMIT // len(rates))
    need(size > 0, "too many routed rates for one expert")
    if base_plan is None:
        encode = dict(encode, menus=menus)
        units = [dict(id="head", kind="head", layer=-1, experts=None)]
        for l in range(layers - 1, -1, -1):
            units.append(dict(id=f"L{l:02d}-dense", kind="dense", layer=l, experts=None))
            units += [dict(id=f"L{l:02d}-e{lo:03d}-{min(lo + size, experts):03d}", kind="experts", layer=l, experts=[lo, min(lo + size, experts)]) for lo in range(0, experts, size)]
        check_families(encode)
        if not allow_v11 and "codec_family" not in encode:
            return dict(schema="dsv41.dag.v4", units=units, menus=encode["menus"], native_fallback=[], layers=layers, experts=experts, groups=groups, depth_layers=list(depths))
        for key in ("head", "attn", "shared", "routed"):
            rates = encode["menus"].get(key)
            need(isinstance(rates, list) and rates and len({routed_format(encode, r, allow_v11=allow_v11) if key == "routed"
                 else _fmt_name(r, allow_v11=allow_v11) for r in rates}) == len(rates), f"invalid v1.1 menu for {key}")
        family = {"codec_family": encode["codec_family"]} if "codec_family" in encode else {}
        if allow_v11:
            family["numeric_contract"] = ROUTED_ENCODER
        return dict(schema="dsv41.dag.v5", allow_v11=allow_v11, **family, units=units, menus=encode["menus"], native_fallback=[], layers=layers, experts=experts, groups=groups, depth_layers=list(depths))
    need("codec_family" not in encode, "a v4 delta requires URTQ1")
    need(is_digest(base_plan_sha256) and is_digest(base_pool_manifest_sha256), "delta plan requires base_plan_sha256 and base_pool_manifest_sha256")
    need(isinstance(base_plan, dict) and base_plan.get("schema") == "dsv41.dag.v4", "delta plan requires a dsv41.dag.v4 base plan")
    need((base_plan["layers"], base_plan["experts"], base_plan["groups"]) == (layers, experts, groups), "delta plan dimensions differ from base plan")
    for fixed in ("head", "attn", "shared"):
        if fixed in menus:
            need(menus[fixed] == base_plan["menus"][fixed], f"delta encode may not change {fixed} menu")
    delta_routed = list(menus["routed"])
    need(delta_routed and len({_fmt_name(r, allow_v11=allow_v11) for r in delta_routed}) == len(delta_routed), "invalid delta routed menu")
    base_routed = list(base_plan["menus"]["routed"])
    base_names = {_fmt_name(r, allow_v11=allow_v11) for r in base_routed}
    delta_names = {_fmt_name(r, allow_v11=allow_v11) for r in delta_routed}
    need(base_names.isdisjoint(delta_names), f"delta routed menu overlaps base menu: {sorted(base_names & delta_names)}")
    combined_menus = dict(base_plan["menus"], routed=sorted([*base_routed, *delta_routed]))
    units = []
    for u in base_plan["units"]:
        copy = dict(u)
        if copy["kind"] == "experts":
            copy["rates"] = list(base_routed)
        units.append(copy)
    for l in range(layers - 1, -1, -1):
        units += [dict(id=f"L{l:02d}-e{lo:03d}-{min(lo + size, experts):03d}-v11", kind="experts", layer=l,
                       experts=[lo, min(lo + size, experts)], rates=list(delta_routed), delta=True)
                  for lo in range(0, experts, size)]
    return dict(schema="dsv41.dag.v5", allow_v11=allow_v11, base_plan_sha256=base_plan_sha256,
                base_pool_manifest_sha256=base_pool_manifest_sha256, units=units, menus=combined_menus,
                native_fallback=[], layers=layers, experts=experts, groups=groups, depth_layers=list(depths))


def leaves_of(unit, plan):
    """The leaf names of one unit, as the sweep names them."""
    p = f"layers.{unit['layer']}."
    if unit["kind"] == "head":
        return ["head"]
    if unit["kind"] == "experts":
        return [f"{p}ffn.experts.{e}.{w}" for e in expert_ids(unit) for w in ("w1", "w3", "w2")]
    return [f"{p}attn.{w}" for w in ("wq_a", "wq_b", "wkv", "wo_b", *(f"wo_a.g{g}" for g in range(plan["groups"])))] + [f"{p}ffn.shared_experts.{w}" for w in ("w1", "w3", "w2")]


def menu_of(leaf, menus):
    return menus["head" if leaf == "head" else "routed" if ".experts." in leaf else "shared" if ".shared_experts." in leaf else "attn"]


def cells(unit, plan):
    return {(x, r) for x in leaves_of(unit, plan) for r in unit_rates(x, unit, plan["menus"])}


def picked(cell_list, *, sparse=False, families=None, rates=None):
    """Choose mixed live rates for the parity bundle. Sparse pilots maximize coverage across complete experts. ``rates`` limits one pass of a winner pilot."""
    good = {}
    for x, r, ok in sorted(cell_list):
        good.setdefault(x, []).extend([r] if ok and (rates is None or r in rates) else [])
    triples = {}
    if families:
        for x in list(good):
            if ".experts." in x:
                triples.setdefault(x.rpartition(".")[0], []).append(x)
        for stem, leaves in triples.items():
            need(set(leaves) == {stem + "." + r for r in ("w1", "w2", "w3")}, f"incomplete expert {stem}")
            good[stem] = sorted(set.intersection(*(set(good.pop(x)) for x in leaves)))
    lost = sorted(x for x, v in good.items() if not v)
    rates = {x: v[(int(x.split(".")[1]) + int(x.split(".")[4]) if ".experts." in x else 0) % len(v)] for x, v in good.items() if v}
    if sparse or triples:
        # Live MoE requires complete triples. Still check the stored guard on every admitted leaf.
        incomplete = {x.rpartition(".")[0] for x in lost if ".experts." in x and not triples}
        rates = {x: r for x, r in rates.items() if x.rpartition(".")[0] not in incomplete}
        if sparse:
            lost = [x for x in lost if ".experts." not in x]
        # Match distinct rates to live slots. A greedy choice can strand a rate after guard rejections.
        slots = [x for x in rates if ".experts." in x]
        need(slots, "sparse pilot has no complete admitted expert")
        matched = {}

        def assign(rate, seen):
            for x in slots:
                if x not in seen and rate in good[x]:
                    seen.add(x)
                    if x not in matched or assign(matched[x], seen):
                        matched[x] = rate
                        return True
            return False

        for rate in sorted({r for x in slots for r in good[x]}):
            assign(rate, set())
        rates.update(matched)
        for stem, leaves in triples.items():
            if stem in rates:
                rates.update(dict.fromkeys(leaves, rates.pop(stem)))
    return rates, lost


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


def _file_stamp(path):
    s = path.stat()
    return f"{s.st_size} {s.st_mtime_ns} {s.st_ctime_ns}"


def check_shared(shared, model):
    """The file server changes ctime on each write after the shard SHA-256 check."""
    need(Path(model) == Path(shared["path"]), f"{model}: this host reads the shared model {shared['path']}")
    for name, want in shared["shards"].items():
        need(_file_stamp(Path(model) / name) == want, f"{name}: changed after its SHA-256 was proved. Hash it again and pin it")
