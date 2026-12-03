"""Find duplicate function structures, helper names, and digest sites (PQ #1295).

Near-duplicate bodies retain AST kinds, attribute names, and called names.
They omit local names, literals, and docstrings. blake2b hashes 6-token
shingles. Seeded MinHash proposes cross-file pairs. Exact Jaccard similarity
must reach ``THRESHOLD``. Same-name groups contain module-level functions.
Primitive sites are raw ``hashlib`` calls and literal ``sort_keys=True`` JSON
encodings, with import aliases resolved. Sites in ``DIGEST_OWNERS`` are exempt.

``tests/test_duplication_baseline.py`` enforces the absolute ceiling in
``tests/fixtures/duplication_baseline.json``. Shrink needs no fixture edit.
The PQ graph-impact adapter also refuses growth against the live base.
``--write-baseline`` can record gains and retains ``must_differ`` reasons
for pairs that still exist (PQ #1302).

``--coverage-report PATH`` audits every Git-tracked path, records exclusions,
and includes same-file pairs. Matches need semantic review. The report does
not prove equivalent behavior or change the default gate's population.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import subprocess
from collections import defaultdict, deque
from itertools import repeat
from operator import and_, mul, xor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCANNED = ("prismaquant", "tools")
# Image-side patch scripts cannot import PQ owners. MANIFEST.json binds their
# bytes to the pinned image. Consolidation requires an image rebuild (PQ #1302).
EXCLUDED_PARTS = {"vendored", "archive", "__pycache__", "serving_runtime_patches"}
BASELINE = ROOT / "tests" / "fixtures" / "duplication_baseline.json"
THRESHOLD = 0.9
MIN_LINES = 6
MIN_SHINGLES = 20
SHINGLE = 6
_K, _BANDS = 64, 16
_HASH_MUL = 0x9E3779B97F4A7C15
_HASH_MASK = (1 << 61) - 1
# CLI entry points are expected once per script, not duplication.
ENTRY_POINTS = frozenset({"main", "_main", "parse_args", "_parse_args",
                          "build_parser", "_build_parser", "cli"})
# The hash-checked stdlib core is shared byte-identically across four repos.
# Its helper names cannot depend on PQ owners. Structure and digest scanning
# still cover this exact file; adjacent adapters retain every check.
STANDALONE_HELPER_NAMESPACES = frozenset({'tools.ci.graph_impact'})
DIGEST_OWNERS = frozenset({"prismaquant/digests.py", "prismaquant/tensor_digests.py"})

_AST_NODE_META: dict[type, tuple[str, tuple[str, ...], int]] = {}
_NP_STATE = None


def _load_numpy_minhash():
    global _NP_STATE
    if _NP_STATE is not None:
        return _NP_STATE
    try:
        import numpy as np
    except ImportError:
        _NP_STATE = False
    else:
        _NP_STATE = (np, np.uint64(_HASH_MUL), np.uint64(_HASH_MASK))
    return _NP_STATE


def _node_meta(cls: type) -> tuple[str, tuple[str, ...], int]:
    meta = _AST_NODE_META.get(cls)
    if meta is not None:
        return meta
    tag = 1 if issubclass(cls, ast.Attribute) else (2 if issubclass(cls, ast.Call) else 0)
    meta = (cls.__name__, getattr(cls, "_fields", ()), tag)
    _AST_NODE_META[cls] = meta
    return meta


def _iter_stmt_children(node: ast.AST):
    """Yield direct child statement/clause nodes in AST ``_fields`` order."""
    for field in ("body", "handlers", "orelse", "finalbody", "cases"):
        yield from node.__dict__.get(field) or ()


def _files(root: Path):
    for top in SCANNED:
        for path in sorted((root / top).rglob("*.py")):
            if EXCLUDED_PARTS.isdisjoint(path.relative_to(root).parts):
                yield path


def _tokens(node: ast.AST) -> list[str]:
    out: list[str] = []
    append = out.append
    todo: list[ast.AST] = [node]
    todo_append = todo.append
    idx = 0
    meta_map = _AST_NODE_META
    get_meta = _node_meta
    ast_type = ast.AST
    name_type = ast.Name
    list_type = list
    while idx < len(todo):
        sub = todo[idx]
        idx += 1
        cls = type(sub)
        meta = meta_map.get(cls)
        if meta is None:
            meta = get_meta(cls)
        kind, fields, tag = meta
        if tag == 1:
            kind = f"{kind}.{sub.attr}"
        elif tag == 2 and isinstance(sub.func, name_type):
            kind = f"{kind}:{sub.func.id}"
        append(kind)
        if fields:
            sub_dict = sub.__dict__
            for field in fields:
                val = sub_dict.get(field)
                if val is None:
                    continue
                if type(val) is list_type:
                    for item in val:
                        if isinstance(item, ast_type):
                            todo_append(item)
                elif isinstance(val, ast_type):
                    todo_append(val)
    return out


def _shingles(tokens: list[str]) -> frozenset[int]:
    return frozenset(
        int.from_bytes(hashlib.blake2b(
            "\x1f".join(tokens[i:i + SHINGLE]).encode(), digest_size=8).digest(), "big")
        for i in range(max(0, len(tokens) - SHINGLE + 1)))


def _minhash_signature(shingles: frozenset[int], salts: list[int], *, _salts_arr=None) -> list[int]:
    if not salts:
        return []
    np_state = _load_numpy_minhash()
    if np_state:
        np, mul_u64, mask_u64 = np_state
        salts_arr = np.array(salts, dtype=np.uint64)[None, :] if _salts_arr is None else _salts_arr
        arr = np.fromiter(shingles, dtype=np.uint64, count=len(shingles))
        if arr.size <= 4096:
            return ((((arr[:, None] ^ salts_arr) * mul_u64) & mask_u64).min(axis=0)).tolist()
        acc = None
        for start in range(0, arr.size, 4096):
            part = (((arr[start:start + 4096, None] ^ salts_arr) * mul_u64) & mask_u64).min(axis=0)
            acc = part if acc is None else np.minimum(acc, part)
        return acc.tolist()
    return [
        min(map(and_, map(mul, map(xor, shingles, repeat(s)), repeat(_HASH_MUL)), repeat(_HASH_MASK)))
        for s in salts
    ]


def _import_aliases(tree: ast.AST) -> dict[str, str]:
    """Collect imports belonging to one lexical owner, not its children.

    ``import hashlib as h`` yields ``h -> hashlib``; ``from hashlib import
    sha256`` yields ``sha256 -> hashlib.sha256``. Same-owner conditional or
    repeated imports keep the syntactic last-import convention. This is not
    data-flow resolution: assignments, parameter/comprehension-target
    shadowing, star imports and global/nonlocal declarations are unresolved.
    """
    aliases: dict[str, str] = {}
    pending = deque(_iter_stmt_children(tree))
    skip_types = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    import_type = ast.Import
    import_from_type = ast.ImportFrom
    while pending:
        node = pending.popleft()
        if isinstance(node, skip_types):
            continue
        if isinstance(node, import_type):
            for alias in node.names:
                aliases[alias.asname or alias.name] = alias.name
        elif isinstance(node, import_from_type) and node.module:
            module = node.module
            for alias in node.names:
                aliases[alias.asname or alias.name] = f"{module}.{alias.name}"
        else:
            pending.extend(_iter_stmt_children(node))
    return aliases


def _resolved_callee(func: ast.expr, aliases: dict[str, str]) -> str | None:
    """The dotted callee for ``Name`` and ``Name.attr`` calls, else None."""
    if isinstance(func, ast.Name):
        return aliases.get(func.id, func.id)
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        return aliases.get(func.value.id, func.value.id) + "." + func.attr
    return None


def digest_sites(root: Path = ROOT) -> list[str]:
    """Every primitive digest site, as ``family:file::scope`` strings.

    Families retain the round-2 count snapshots' rules: a call whose
    alias-resolved callee starts with ``hashlib.`` is a ``hashlib`` site; a
    ``json.dumps``/``json.JSONEncoder`` call with literal ``sort_keys=True``
    is a ``sorted-json`` site (``json.dump`` and dynamic ``sort_keys`` values
    are outside this static method). Both families are returned for every
    scanned file; the ratchet gates only the sites outside
    :data:`DIGEST_OWNERS`.

    Import aliases belong to their lexical owners. This static inventory
    does not resolve dynamic rebinding, parameter or comprehension-target
    shadowing, star imports, or global/nonlocal declarations.
    """
    sites: set[str] = set()
    for path in _files(root):
        rel = path.relative_to(root).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        sites.update(_digest_sites(rel, tree))
    return sorted(sites)


def _digest_sites(rel: str, tree: ast.Module) -> set[str]:
    """Return ``family:file::scope`` strings from the lexical scope traversal.

    The scope is the dotted chain of function/class names, or ``<module>``
    at module level. A site is identified by scope, not line number, so the
    baseline does not churn when unrelated lines shift; several calls of
    one family inside the same scope count as one ratcheted site.
    Definition headers use the enclosing environment while retaining their
    historical function/class site label. Class imports apply to the class
    body, but methods and nested expression scopes do not close over them.
    The alias collector's documented static limits still apply here.
    """
    sites: set[str] = set()
    def_types = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    comp_types = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)

    def visit_children(node, scope_label, scope_parts, aliases, enclosing, *, skip=None):
        node_dict = node.__dict__
        for field in _node_meta(type(node))[1]:
            if field == skip:
                continue
            value = node_dict.get(field)
            if isinstance(value, list):
                for child in value:
                    if isinstance(child, ast.AST):
                        visit(child, scope_label, scope_parts, aliases, enclosing)
            elif isinstance(value, ast.AST):
                visit(value, scope_label, scope_parts, aliases, enclosing)

    def visit(node, scope_label, scope_parts, aliases, enclosing):
        if isinstance(node, def_types):
            next_parts = scope_parts + [node.name]
            next_label = ".".join(next_parts)
            visit_children(node, next_label, next_parts, aliases, enclosing, skip="body")
            own = _import_aliases(node)
            local = {**enclosing, **own} if own else enclosing
            closure = enclosing if isinstance(node, ast.ClassDef) else local
            for child in node.body:
                visit(child, next_label, next_parts, local, closure)
            return
        if isinstance(node, ast.Lambda):
            visit(node.args, scope_label, scope_parts, aliases, enclosing)
            visit(node.body, scope_label, scope_parts, enclosing, enclosing)
            return
        if isinstance(node, comp_types):
            # Only the first iterator is evaluated in the enclosing class
            # body; the rest runs in the comprehension's implicit scope.
            for index, generator in enumerate(node.generators):
                visit(generator.iter, scope_label, scope_parts,
                      aliases if index == 0 else enclosing, enclosing)
                visit(generator.target, scope_label, scope_parts, enclosing, enclosing)
                for condition in generator.ifs:
                    visit(condition, scope_label, scope_parts, enclosing, enclosing)
            for child in ((node.key, node.value) if isinstance(node, ast.DictComp) else (node.elt,)):
                visit(child, scope_label, scope_parts, enclosing, enclosing)
            return
        if isinstance(node, ast.Call):
            callee = _resolved_callee(node.func, aliases)
            if callee is not None:
                if callee.startswith("hashlib."):
                    sites.add(f"hashlib:{rel}::{scope_label}")
                elif callee in ("json.dumps", "json.JSONEncoder"):
                    if any(keyword.arg == "sort_keys"
                           and isinstance(keyword.value, ast.Constant)
                           and keyword.value.value is True
                           for keyword in node.keywords):
                        sites.add(f"sorted-json:{rel}::{scope_label}")
        visit_children(node, scope_label, scope_parts, aliases, enclosing)

    root_aliases = _import_aliases(tree)
    visit(tree, "<module>", [], root_aliases, root_aliases)
    return sites


def file_inventory(rel, source, *, include_same_file, salts, _salts_arr=None):
    fingerprints = []
    functions = {}
    namespace = rel.removesuffix('.py').replace('/', '.')
    tree = ast.parse(source)
    names = [top.name for top in tree.body
             if isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef))
             and not top.name.startswith("__") and top.name not in ENTRY_POINTS
             and namespace not in STANDALONE_HELPER_NAMESPACES]

    def walk(node, scope):
        for child in _iter_stmt_children(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                qual = scope + [child.name]
                location = f"{rel}:{child.lineno}" if include_same_file else rel
                identity = f"{location}::{'.'.join(qual)}"
                if not isinstance(child, ast.ClassDef):
                    functions[identity] = {"line": child.lineno, "end_line": child.end_lineno}
                if not isinstance(child, ast.ClassDef) and child.end_lineno - child.lineno >= MIN_LINES:
                    body = child.body
                    if (body and isinstance(body[0], ast.Expr)
                            and isinstance(body[0].value, ast.Constant)
                            and isinstance(body[0].value.value, str)):
                        body = body[1:]
                    shingles = _shingles([t for stmt in body for t in _tokens(stmt)])
                    if len(shingles) >= MIN_SHINGLES:
                        signature = _minhash_signature(shingles, salts, _salts_arr=_salts_arr)
                        fingerprints.append((identity, list(shingles), signature))
                walk(child, qual)
            else:
                walk(child, scope)

    walk(tree, [])
    if source.isascii() and "hashlib" not in source and "sort_keys" not in source:
        digest_calls = []
    else:
        digest_calls = sorted(_digest_sites(rel, tree))
    return fingerprints, functions, digest_calls, names


def _scan_paths(root: Path, paths: list[Path], *, include_same_file: bool, cache=None) -> dict:
    fingerprints = []
    functions = {}
    sites = set()
    names: dict[str, set[str]] = defaultdict(set)
    rng = random.Random(7)
    salts = [rng.getrandbits(61) for _ in range(_K)]
    np_state = _load_numpy_minhash()
    salts_arr = np_state[0].array(salts, dtype=np_state[0].uint64)[None, :] if np_state else None
    rows = _K // _BANDS
    buckets = defaultdict(list)

    def collect(rel, source):
        return file_inventory(
            rel, source, include_same_file=include_same_file, salts=salts, _salts_arr=salts_arr)

    for path in paths:
        rel = path.relative_to(root).as_posix()
        local, locations, digest_calls, helpers = (
            collect(rel, path.read_text(encoding="utf-8")) if cache is None else
            cache.read('duplication', root, rel, collect, encoding="utf-8"))
        functions.update(locations)
        sites.update(digest_calls)
        for name in helpers:
            names[name].add(rel)
        for identity, shingles, signature in local:
            index = len(fingerprints)
            fingerprints.append((identity, identity.split("::", 1)[0], frozenset(shingles)))
            for band in range(_BANDS):
                buckets[(band, tuple(signature[band * rows:(band + 1) * rows]))].append(index)
    pairs = set()
    seen_pairs: set[tuple[int, int]] = set()
    for members in buckets.values():
        m_len = len(members)
        if m_len < 2:
            continue
        for i in range(m_len):
            mi = members[i]
            id_a, file_a, sh_a = fingerprints[mi]
            len_a = len(sh_a)
            for j in range(i + 1, m_len):
                mj = members[j]
                key = (mi, mj) if mi < mj else (mj, mi)
                if key in seen_pairs:
                    continue
                seen_pairs.add(key)
                id_b, file_b, sh_b = fingerprints[mj]
                if not include_same_file and file_a == file_b:
                    continue
                len_b = len(sh_b)
                if min(len_a, len_b) / max(len_a, len_b) < THRESHOLD:
                    continue
                inter = len(sh_a & sh_b)
                if inter / (len_a + len_b - inter) >= THRESHOLD:
                    pairs.add((id_a, id_b) if id_a <= id_b else (id_b, id_a))
    return {
        "near_duplicates": sorted([list(p) for p in pairs]),
        "same_name_helpers": {n: sorted(m) for n, m in sorted(names.items()) if len(m) > 1},
        # The ratcheted set: every primitive digest site outside the owners.
        "primitive_digest_sites": [s for s in sorted(sites)
                                   if s.split(":", 1)[1].split("::", 1)[0] not in DIGEST_OWNERS],
        "functions": dict(sorted(functions.items())),
    }


def scan(root: Path = ROOT, *, cache=None) -> dict:
    live = _scan_paths(root, list(_files(root)), include_same_file=False, cache=cache)
    del live["functions"]
    return live


def growth(before: dict, after: dict) -> dict:
    """Return new pairs, helper members, and digest sites."""
    def entries(report):
        return {
            "near_duplicates": set(map(tuple, report["near_duplicates"])),
            "same_name_helpers": {(name, path) for name, paths in report["same_name_helpers"].items() for path in paths},
            "primitive_digest_sites": set(report["primitive_digest_sites"]),
        }
    previous = entries(before)
    return {key: sorted(values - previous[key]) for key, values in entries(after).items() if values - previous[key]}


def coverage_report(root: Path = ROOT) -> dict:
    """Account for tracked paths and report expanded structural candidates.

    Git metadata and readable, valid Python are required. Failure refuses
    the report instead of silently dropping paths. Exclusions are the
    existing scanner's, not new exemptions. Deprecated GGUF may appear as
    read-only evidence; its preservation policy still applies.
    """
    tracked = subprocess.check_output(
        ["git", "-C", str(root), "ls-files", "--cached", "-z"])
    files = []
    paths = []
    for rel in sorted(set(tracked.decode("utf-8").split("\0")) - {""}):
        path = root / rel
        excluded = sorted(EXCLUDED_PARTS.intersection(path.relative_to(root).parts))
        row = {"path": rel, "in_default_gate": not excluded and rel.endswith(".py")
               and path.relative_to(root).parts[0] in SCANNED}
        if excluded:
            row.update(analysis="excluded", excluded_parts=excluded)
        elif path.suffix != ".py":
            row["analysis"] = "not_python"
        else:
            if path.is_symlink():
                raise ValueError(f"refusing tracked Python symlink: {rel}")
            row["analysis"] = "python"
            paths.append(path)
        files.append(row)
    candidates = _scan_paths(root, paths, include_same_file=True)
    functions = candidates.pop("functions")
    return {
        "schema": "prismaquant.duplication_coverage.v1",
        "source_commit": subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip(),
        "tracked_dirty": bool(subprocess.check_output(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no", "-z"])),
        "files": files,
        "functions": functions,
        "candidates": candidates,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write-baseline", action="store_true")
    mode.add_argument("--coverage-report", type=Path)
    args = parser.parse_args()
    if args.coverage_report:
        report = coverage_report(ROOT)
        args.coverage_report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                                        encoding="utf-8")
        print(f"tracked paths: {len(report['files'])}; "
              f"Python paths analyzed: {sum(row['analysis'] == 'python' for row in report['files'])}; "
              f"candidate pairs: {len(report['candidates']['near_duplicates'])}")
        return 0
    live = scan()
    old = json.loads(BASELINE.read_text(encoding="utf-8")) if BASELINE.exists() else {}
    pairs = {tuple(p) for p in live["near_duplicates"]}
    live["must_differ"] = [row for row in old.get("must_differ", [])
                           if tuple(row["pair"]) in pairs]
    if args.write_baseline:
        BASELINE.parent.mkdir(parents=True, exist_ok=True)
        BASELINE.write_text(json.dumps(live, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    groups = live["same_name_helpers"]
    digest_count = len(live["primitive_digest_sites"])
    print(f"near-duplicate pairs >= {THRESHOLD}: {len(live['near_duplicates'])}; "
          f"same-name helper groups: {len(groups)} "
          f"({sum(len(v) for v in groups.values())} definitions); "
          f"must-differ pairs: {len(live['must_differ'])}; "
          f"gated primitive digest sites: {digest_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
