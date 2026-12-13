#!/usr/bin/env python3
"""Serve fingerprint — mechanize the §7.4 reproducibility contract.

R15 (`docs/audits/architecture_re-vet_2026-07-30.md`). KL is bit-identical
*within* one docker session and drifts 4-8x *across* sessions: loading any CUDA
extension into the serving process shifts allocator addresses, activations get
different pointer alignments, and alignment-sensitive cuBLAS/CUTLASS heuristics
pick different kernels. On the 27B this reads as two bit-reproducible states,
conf-KL 0.01134 vs 0.01328 (+-17%), keyed purely on whether one lane's CUDA
`.so` was resident during the dump. That measurement was taken on the
Gridbook lane, retired 2026-09-02 (archive/gridbook_lane_2026-09-02/), but the
mechanism is the loader's and not the lane's. The rule ("A/B arms must have
identical extension residency; deltas under ~+-20% across differing stacks are
not evidence") was prose with nothing enforcing it.

This module makes the stack an object:

* `collect_manifest()` reads the **server's** address space
  (`/proc/<pid>/maps`) - it must be server-side, because the measuring client
  cannot see the server's residency, which is exactly why the drift stayed
  invisible for so long.
* `fingerprint()` = sha256 of the canonical JSON of the manifest **minus argv
  paths**, so two artifacts served the same way share a fingerprint (an A/B
  needs that) while a changed image / extension set / eager flag does not.
* `native_extension_status` records, per pinned native-extension row, whether
  the scan found the library plus the row's `when_unavailable` block, so a
  §7.4 refusal can name the substitute decoder a serve without the library
  ran on (PrismaQuant #142). It is a deterministic projection of
  `resident_extensions` and is excluded from both fingerprints, so manifests
  written before it compare unchanged.

CLI (run inside the serving container, after READY):

    python3 -P /repo/tools/prismaquant_source_bootstrap.py \
        run-tool serve-fingerprint write \
        --out /dqruns/<run>/serve_manifest.json --image vllm-node:latest \
        --source-checkpoint /models/checkpoint --base-url http://127.0.0.1:8000

Stdlib only by construction: it must not import torch or vllm into the serving
container (an extra CUDA context on a 121 GiB unified pool is how boxes die),
so versions come from `importlib.metadata` and the GPU from NVML via
`nvidia-smi`.
"""
from __future__ import annotations

import argparse
import ast
import base64
from contextlib import contextmanager, nullcontext
import csv
import fcntl
import fnmatch
from functools import cache, partial
import hashlib
import importlib
import importlib.metadata as importlib_metadata
import ipaddress
import json
import os
import re
import runpy
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import urlsplit, urlunsplit

MANIFEST_SCHEMA = "prismaquant.serve_manifest/1"
MANIFEST_FILENAME = "serve_manifest.json"
VLLM_COMPILATION_PROVENANCE_SCHEMA = (
    "prismaquant.vllm_compilation_provenance/1"
)
VLLM_RUNTIME_PIN_SCHEMA = "prismaquant.vllm_runtime_pin.v1"
VLLM_REPOSITORY = "https://github.com/vllm-project/vllm.git"
GOLD_PRODUCER_IDENTITY_SCHEMA = "prismaquant.gold_producer_identity/1"
MODELS_ENDPOINT_BINDING_SCHEMA = (
    "prismaquant.server_models_endpoint_binding/1"
)

# Six lane-owned members (the assignment/environment registries, the two
# runtime pins, the serving-pin reader and the DSv4 contract) left this
# closure when the Gridbook lane was retired 2026-09-02; the files now live
# under archive/gridbook_lane_2026-09-02/ and no gold tool imports them.
# The Tessera serving pin JSON joined it on 2026-09-03 instead: the serve
# fingerprint reads its extension rows from that file at runtime (below), so
# the transported snapshot is digest-covered for the very bytes the
# container-side tool decides on. It is the one non-`.py` member;
# `gold_producer_identity` hashes bytes, not language.
_GOLD_PRODUCER_COMMON_FILES = (
    "prismaquant/loopback_http.py",
    "prismaquant/tessera_runtime/tessera_serving_runtime_pin.json",
    "tools/dsv4_wikitext_inputs.py",
    "tools/prepare_dsv4_wikitext_inputs.py",
    "tools/prismaquant_source_bootstrap.py",
    "tools/serve_fingerprint.py",
    "tools/spec_decode_guard.py",
)
_GOLD_PRODUCER_TOOL_FILES = {
    "build_streamed_full_kl_teacher": (
        "tools/build_streamed_full_kl_teacher.py",
        "prismaquant/container_runtime_identity.py",
        "tools/full_kl_teacher_payload.py",
    ),
    # Bind the estimator label and the shared fidelity schema to each result.
    "measure_vllm_full_kl": (
        "prismaquant/measurement_fidelity.py",
        "tools/gold_engine_options.py",
        "tools/gold_measurement_fidelity.py",
        "tools/full_kl_teacher_payload.py",
        "tools/measure_vllm_full_kl.py",
    ),
    "measure_vllm_wikitext_ppl": (
        "prismaquant/measurement_fidelity.py",
        "tools/gold_engine_options.py",
        "tools/gold_measurement_fidelity.py",
        "tools/full_kl_teacher_payload.py",
        "tools/measure_vllm_wikitext_ppl.py",
    ),
    # The served-lane gold tool.  It owns no `LLM`, so it needs neither the
    # teacher payload nor the DSv4 in-process contract -- the common files
    # above already bind the serve fingerprint and spec-decode guard it does
    # use.
    "measure_served_gold": (
        "tools/measure_served_gold.py",
    ),
}

# Performance-sensitive variables that the release attestation is permitted to
# carry.  Values are read from the server processes' /proc entries, never from
# the short-lived ``docker exec`` process that writes the manifest.
# Three PQ_GRIDBOOK_RUNTIME_* pins and one environment registry were projected
# here until the Gridbook lane retired 2026-09-02 -- see
# archive/gridbook_lane_2026-09-02/.
#
# The list is defined below, after the Tessera pin read: its third member is
# the serving runtime's own residency knob, whose NAME comes from the pin
# rather than being typed here.  It holds two kinds of names, and the comment
# on each member says which: names whose ABSENCE is the proof (the serving
# process must resolve its imports from the installed distribution rather
# than a working-directory shadow), and the one name whose VALUE is recorded
# (two serves of one artifact in different residency modes must not share a
# performance-stack fingerprint).

#: Extensions whose residency moves the numbers (§7.4) and that are matched by
#: a SUBSTRING of the mapped path.
# The Gridbook `.so` was named here until that lane retired 2026-09-02
# (archive/gridbook_lane_2026-09-02/). A lane whose kernels are not matched
# here fingerprints as "nothing resident", so any new serving lane must be
# matched -- but a lane whose runtime PUBLISHES how to match its libraries
# belongs in `TESSERA_NATIVE_EXTENSIONS` below and not in this alternation:
# a substring search is this file's own predicate, and only the runtime's is
# the runtime's.
# `fla` is matched by its installed package DIRECTORY (`/fla/`), never by the
# bare three letters: a free `fla` alternative matches any path containing
# those letters (`libflac.so`, `conflate`), which made `flashinfer` redundant
# and could false-refuse a comparable A/B when the spurious library is
# resident in exactly one arm.
SUBSTRING_EXTENSION_PATTERN = re.compile(
    r"prismaquant|pq_(?:cb|mxfp8|fp8_source)|flashinfer|"
    r"causal_conv1d|/fla/")

#: The collective-library environment a multi-node measurement's fabric is
#: REQUESTED through. These are NCCL's own variable names.
#
# They live here, rather than in the gold tool that reads them, for the reason
# stated in this module's docstring: `serve_fingerprint` runs inside the serving
# container from a bootstrapped snapshot that ships the tool files plus the pin
# JSON and no installed PrismaQuant, so a name it needs at import time cannot
# come from a sibling module that snapshot may not carry.
# `tools/gold_engine_options.py` imports the tuple from here and builds the
# recorded `gold_fabric_request` block from it, so the allowlist and the block
# cannot name different variables.
#
# Recording these is what stops two arms that crossed DIFFERENT fabrics from
# sharing a `performance_stack_fingerprint`: until they were projected,
# `tools/kl_ab.py` compared a sockets run against a RoCE run as matched and
# printed a delta. The projection records only names that are SET, so a
# single-box run that sets none of them hashes exactly as it did before.
NCCL_FABRIC_ENV = ("NCCL_IB_DISABLE", "NCCL_SOCKET_IFNAME", "NCCL_IB_HCA")

#: The rule name a published table uses to say "fnmatch the glob against the
#: BASENAME of a mapped `.so`".  Tessera's contract publishes it as a value
#: (`native_extensions[].match`) rather than as prose, precisely because a
#: consumer cannot otherwise tell a stem from a prefix from a pattern.
MATCH_BASENAME_FNMATCH = "basename_fnmatch"

#: The CUDA extensions the pinned Tessera release's plugin loads into a
#: serving process, and HOW to recognise them.
#
# These rows belong to the pinned Tessera RUNTIME CONTRACT, not to this file's
# judgement and not to a hand-written pin: since Tessera contract v7 the
# plugin publishes `native_extensions`, and each row's `module_name_prefix` is
# the very constant its JIT load path passes to `cpp_extension.load`. There is
# no exact basename to name -- the module name carries a build-identity hash,
# so the library on disk is `<prefix>_<identity>.so` (at contract v29 the
# example was `tessera_nvfp4_<identity>.so`; v31 retired that row and the
# table carries only `tessera_window_gemv`) -- which is why the
# table publishes a glob plus the `match` rule to apply it with.
#
# The chain is contract -> pin -> here, with a refusal at each link. This
# module is stdlib-only by construction (it runs inside the serving container
# from a bootstrapped snapshot that ships the tool files plus the pin JSON,
# and no installed PrismaQuant package), so it cannot import the contract
# reader or the pin reader module -- but it does not need to: the pin is a
# JSON file, and `_load_tessera_native_extensions_from_pin` reads the
# transported copy beside this tool and REFUSES a missing or malformed one.
# There is no constant to fall back to, because a fallback would restore the
# silent hole with a field to point at: a serving container running a snapshot
# of this tool from an older commit, beside a newer Tessera whose extension
# has been renamed, must refuse rather than fingerprint "no lane extension
# resident". The pin JSON travels with the tool because it is a member of
# `_GOLD_PRODUCER_COMMON_FILES`, so the transported snapshot is
# digest-covered for the bytes this predicate decides on;
# `tessera_runtime_contract.require_pin_native_extensions_match_contract`
# refuses a pin that is not the contract's table, and
# `tests/test_tessera_serve_fingerprint.py` refuses a tool that does not read
# the pin -- and refuses this file's predicate if it stops agreeing with the
# rule the contract names.
#
# Until 2026-09-03 no Tessera name was matched at all, so a serve running
# Tessera's own native span-2 decode fingerprinted identically to a stock
# serve and §7.4's "identical extension residency" rule could not see the one
# lane whose whole point is a custom decoder. Then it was matched by
# `re.escape("tessera_nvfp4")` anywhere in the mapped path -- a predicate that
# is not the runtime's, and that answers yes for
# `/root/.cache/torch_extensions/tessera_nvfp4_9f2c/unrelated.so`. Then the
# rows were carried here as a constant, refused only by the test suite on the
# tree the snapshot came from -- which is the hole this read closes.
#
# Since PrismaQuant #142 each row also carries the contract's
# `when_unavailable` block -- per residency mode, the substitute decoder a
# serve keeps running on when this library is absent, or that there is no
# serve at all. The manifest's `native_extension_status` projects these rows
# against what the scan found, so a §7.4 refusal names the substitute instead
# of implying a drift band. The block arrives through the pin read above,
# refused missing or malformed like the other three members, because a
# constant here would be a transcription no container-side refusal keeps
# honest; `tests/test_tessera_substitute_decoder.py` refuses a carried block
# that is not the pin's.

#: The pin file as seen from this tool, in a developer checkout and in the
#: transported container snapshot alike: the snapshot root is this file's
#: canonical parent, and the pin is tracked versioned data under it.
TESSERA_SERVING_RUNTIME_PIN_RELATIVE = Path(
    "prismaquant") / "tessera_runtime" / "tessera_serving_runtime_pin.json"


def _reject_duplicate_pin_keys(
    pairs: list[tuple[str, Any]],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"serving pin repeats JSON key {key!r}")
        result[key] = value
    return result


def _read_tessera_serving_pin_payload(
    path: str | os.PathLike,
) -> dict[str, Any]:
    """The transported pin JSON as a dict, or a refusal.

    Shared by the extension-rows loader and the residency-env loader: one
    file, one refusal vocabulary. A missing or malformed pin refuses rather
    than running unbound -- without it a Tessera serve fingerprints as a
    stock serve, and an older snapshot's pin would fingerprint two residencies
    identically.
    """
    where = str(path)
    try:
        raw = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(
            f"Tessera serving pin is unreadable: {where}: {exc}. Without it "
            "a Tessera serve fingerprints as a stock serve, so the "
            "fingerprint refuses rather than runs unbound."
        ) from exc
    if Path(path).is_symlink():
        raise ValueError(
            f"Tessera serving pin must be one real file, not a symlink: {where}"
        )
    try:
        payload = json.loads(
            raw,
            object_pairs_hook=_reject_duplicate_pin_keys,
        )
    except ValueError as exc:
        raise ValueError(
            f"Tessera serving pin is not valid JSON: {where}: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise ValueError(
            f"Tessera serving pin must be a JSON object: {where}"
        )
    return payload


_FNMATCH_ATOM_RE = re.compile(r"\*+|\[(?:!|(?=[^!])).[^\]]*\]|.", re.DOTALL)
_EXTENSION_PREFIX_RE = re.compile(r"[a-z][a-z0-9_]*")


def fnmatch_globs_overlap(glob_a: str, glob_b: str) -> bool:
    """Exact decidable check: True iff any basename matches both fnmatch globs."""
    a_toks = ["*" if t.startswith("*") else t for t in _FNMATCH_ATOM_RE.findall(glob_a)]
    b_toks = ["*" if t.startswith("*") else t for t in _FNMATCH_ATOM_RE.findall(glob_b)]
    # Endpoint-closure basename alphabet U = [1..0x10FFFF] \ {'/'}; evaluated directly
    # with Python's own fnmatch.fnmatchcase so bracket semantics never diverge.
    pts = {1, 46, 48, 0x10FFFF}
    for ch in glob_a + glob_b:
        cp = ord(ch)
        pts.update(v for v in (cp - 1, cp, cp + 1) if 1 <= v <= 0x10FFFF and v != 47)
    chars = [chr(v) for v in sorted(pts)]
    a_sets = [None if t == "*" else frozenset(c for c in chars if fnmatch.fnmatchcase(c, t)) for t in a_toks]
    b_sets = [None if t == "*" else frozenset(c for c in chars if fnmatch.fnmatchcase(c, t)) for t in b_toks]
    # 2D dynamic program: prev[j] holds whether a_toks[:i] and b_toks[:j] share a basename.
    cols = len(b_sets)
    prev = [False] * (cols + 1)
    prev[0] = True
    for j in range(1, cols + 1):
        prev[j] = prev[j - 1] and b_sets[j - 1] is None
    for a_set in a_sets:
        curr = [False] * (cols + 1)
        curr[0] = prev[0] and a_set is None
        for j in range(1, cols + 1):
            b_set = b_sets[j - 1]
            if a_set is None and b_set is None:
                curr[j] = prev[j] or curr[j - 1]
            elif a_set is None:
                curr[j] = prev[j] or (curr[j - 1] and bool(b_set))
            elif b_set is None:
                curr[j] = curr[j - 1] or (prev[j] and bool(a_set))
            else:
                curr[j] = prev[j - 1] and bool(a_set & b_set)
        prev = curr
    return prev[cols]


def _library_matchers_overlap(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """True iff any basename matches both library matcher globs."""
    return fnmatch_globs_overlap(a["filename_glob"], b["filename_glob"])


def _load_tessera_native_extensions_from_pin(
    path: str | os.PathLike,
) -> tuple[dict[str, Any], ...]:
    """The pin's `serving_native_extensions` rows, or a refusal.

    `path` is a parameter (rather than hard-wired to the tool-relative file)
    so tests can prove a rename propagates and a missing file refuses; the
    import-time call below passes the transported pin beside this tool. Every
    failure raises `ValueError`: falling back to a constant would fingerprint
    a renamed extension as "nothing resident" with nothing refusing it.

    Since PrismaQuant #142 each row also carries the contract's
    `when_unavailable` block -- per residency mode, the substitute decoder a
    serve keeps running on when this library is absent, or that there is no
    serve at all. It is refused missing or malformed like the other members:
    the manifest's `native_extension_status` projects it, and a §7.4 refusal
    names the substitute, so a mistranscribed block would name the wrong
    fallback with nothing refusing it.
    """
    where = str(path)
    payload = _read_tessera_serving_pin_payload(path)
    rows = payload.get("serving_native_extensions")
    if not isinstance(rows, list) or not rows:
        raise ValueError(
            f"Tessera serving pin {where} publishes no non-empty "
            "'serving_native_extensions' table: an empty table is a "
            "fingerprint that reports every serve identical"
        )
    parsed: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, row in enumerate(rows):
        at = f"{where}.serving_native_extensions[{index}]"
        if not isinstance(row, dict) or set(row) != {
            "module_name_prefix", "filename_glob", "match",
            "when_unavailable",
        }:
            observed = sorted(row) if isinstance(row, dict) else []
            raise ValueError(
                f"{at}: expected exactly "
                "['filename_glob', 'match', 'module_name_prefix', "
                "'when_unavailable'], got "
                f"{observed}. The keys are the runtime contract's own spelling."
            )
        prefix, glob, rule = (
            row["module_name_prefix"], row["filename_glob"], row["match"])
        if not isinstance(prefix, str) or _EXTENSION_PREFIX_RE.fullmatch(prefix) is None:
            raise ValueError(
                f"{at}.module_name_prefix must be a lowercase module-name prefix, got {prefix!r}")
        if prefix in seen:
            raise ValueError(f"{at}.module_name_prefix {prefix!r} is declared twice")
        seen.add(prefix)
        if not isinstance(glob, str) or not glob:
            raise ValueError(
                f"{at}.filename_glob must be a non-empty string")
        # By MEANING and not by spelling, the way the runtime's own validator
        # checks it: a library name the load path can produce must match, or
        # the pin transcribes a glob that matches nothing a serve maps.
        if not fnmatch.fnmatch(f"{prefix}0123456789abcdef.so", glob):
            raise ValueError(
                f"{at}.filename_glob {glob!r} matches no library name the "
                f"load path can produce ({prefix}<build identity>.so)"
            )
        if rule != MATCH_BASENAME_FNMATCH:
            raise ValueError(
                f"{at}.match is {rule!r}; expected {MATCH_BASENAME_FNMATCH!r}")
        when = row["when_unavailable"]
        if not isinstance(when, dict) or not when:
            raise ValueError(
                f"{at}.when_unavailable must be a non-empty object keyed by "
                "residency mode: it says what a serve does when this library "
                "is absent, which is what makes an absent .so readable"
            )
        behaviours: dict[str, dict[str, Any]] = {}
        for mode, behaviour in when.items():
            bat = f"{at}.when_unavailable[{mode!r}]"
            if not isinstance(mode, str) or not mode:
                raise ValueError(
                    f"{at}.when_unavailable keys must be non-empty residency "
                    f"mode names, got {mode!r}")
            if not isinstance(behaviour, dict):
                raise ValueError(
                    f"{bat} must be an object with 'status' and 'decoder'")
            if set(behaviour) != {"status", "decoder"}:
                raise ValueError(
                    f"{bat}: expected exactly ['decoder', 'status'], got "
                    f"{sorted(behaviour)}")
            status, decoder = behaviour["status"], behaviour["decoder"]
            if not isinstance(status, str) or not status:
                raise ValueError(
                    f"{bat}.status must be a non-empty string, "
                    f"got {status!r}")
            if decoder is not None and (
                    not isinstance(decoder, str) or not decoder):
                raise ValueError(
                    f"{bat}.decoder must be a decoder name or null, "
                    f"got {decoder!r}")
            behaviours[mode] = {"status": status, "decoder": decoder}
        parsed.append({
            "module_name_prefix": prefix,
            "filename_glob": glob,
            "match": rule,
            "when_unavailable": {
                mode: {"status": behaviour["status"],
                       "decoder": behaviour["decoder"]}
                for mode, behaviour in sorted(behaviours.items())
            },
        })
    for i, row_a in enumerate(parsed):
        for row_b in parsed[i + 1:]:
            if _library_matchers_overlap(row_a, row_b):
                raise ValueError(
                    f"{where}: library matchers {row_a['module_name_prefix']!r} "
                    f"({row_a['filename_glob']!r}) and {row_b['module_name_prefix']!r} "
                    f"({row_b['filename_glob']!r}) overlap on loadable basenames"
                )
    return tuple(parsed)


TESSERA_NATIVE_EXTENSIONS = (
    _load_tessera_native_extensions_from_pin(
        Path(__file__).resolve().parents[1]
        / TESSERA_SERVING_RUNTIME_PIN_RELATIVE
    )
)


def _load_tessera_override_libraries_from_pin(
    path: str | os.PathLike,
) -> tuple[dict[str, str], ...]:
    """The pin's ``serving_stock_override_libraries`` rows, or a refusal."""
    where = str(path)
    payload = _read_tessera_serving_pin_payload(path)
    rows = payload.get("serving_stock_override_libraries")
    if not isinstance(rows, list) or not rows:
        raise ValueError(
            f"Tessera serving pin {where} publishes no non-empty "
            "'serving_stock_override_libraries' table: omitting published stock "
            "kernel/activation override libraries would fingerprint an override "
            "serve identically to stock"
        )
    native_rows = _load_tessera_native_extensions_from_pin(path)
    native_prefixes = {row["module_name_prefix"] for row in native_rows}
    parsed: list[dict[str, str]] = []
    seen: set[str] = set()
    for index, row in enumerate(rows):
        at = f"{where}.serving_stock_override_libraries[{index}]"
        if not isinstance(row, dict) or set(row) != {"module_name_prefix", "filename_glob", "match"}:
            observed = sorted(row) if isinstance(row, dict) else []
            raise ValueError(
                f"{at}: expected exactly ['filename_glob', 'match', 'module_name_prefix'], got {observed}"
            )
        prefix, glob, rule = row["module_name_prefix"], row["filename_glob"], row["match"]
        if not isinstance(prefix, str) or _EXTENSION_PREFIX_RE.fullmatch(prefix) is None:
            raise ValueError(
                f"{at}.module_name_prefix must be a lowercase module-name prefix, got {prefix!r}")
        if prefix in seen or prefix in native_prefixes:
            raise ValueError(f"{at}.module_name_prefix {prefix!r} is declared twice")
        seen.add(prefix)
        if not isinstance(glob, str) or not glob:
            raise ValueError(f"{at}.filename_glob must be a non-empty string")
        if (not fnmatch.fnmatch(f"{prefix}.so", glob)
                or not fnmatch.fnmatch(f"{prefix}0123456789abcdef.so", glob)):
            raise ValueError(
                f"{at}.filename_glob {glob!r} must match both {prefix}.so and {prefix}<suffix>.so"
            )
        if rule != MATCH_BASENAME_FNMATCH:
            raise ValueError(f"{at}.match is {rule!r}; expected {MATCH_BASENAME_FNMATCH!r}")
        parsed.append({
            "module_name_prefix": prefix,
            "filename_glob": glob,
            "match": rule,
        })
    combined = [*native_rows, *parsed]
    for i, row_a in enumerate(combined):
        for row_b in combined[i + 1:]:
            if _library_matchers_overlap(row_a, row_b):
                raise ValueError(
                    f"{where}: library matchers {row_a['module_name_prefix']!r} "
                    f"({row_a['filename_glob']!r}) and {row_b['module_name_prefix']!r} "
                    f"({row_b['filename_glob']!r}) overlap on loadable basenames"
                )
    return tuple(parsed)


TESSERA_STOCK_OVERRIDE_LIBRARIES = (
    _load_tessera_override_libraries_from_pin(
        Path(__file__).resolve().parents[1]
        / TESSERA_SERVING_RUNTIME_PIN_RELATIVE
    )
)


_NATIVE_LIBRARY_NAME_RE = re.compile(r"[a-z0-9][a-z0-9._-]*")
_NATIVE_LIBRARY_MEMBERS = {"name", "filename_glob", "match", "abi_version", "sha256", "when_unavailable"}


def _load_tessera_native_libraries_from_pin(
    path: str | os.PathLike,
) -> tuple[dict[str, Any], ...]:
    """The pin's ``serving_native_libraries`` rows (contract v84), or a refusal."""
    where = str(path)
    payload = _read_tessera_serving_pin_payload(path)
    rows = payload.get("serving_native_libraries")
    if not isinstance(rows, list) or not rows:
        raise ValueError(
            f"Tessera serving pin {where} publishes no non-empty "
            "'serving_native_libraries' table: omitting published native "
            "libraries would fingerprint a Rust-backed serve identically to fallback"
        )
    native_rows = _load_tessera_native_extensions_from_pin(path)
    override_rows = _load_tessera_override_libraries_from_pin(path)
    taken = {row["module_name_prefix"] for row in (*native_rows, *override_rows)}
    parsed: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, row in enumerate(rows):
        at = f"{where}.serving_native_libraries[{index}]"
        if not isinstance(row, dict) or set(row) != _NATIVE_LIBRARY_MEMBERS:
            observed = sorted(row) if isinstance(row, dict) else []
            raise ValueError(f"{at}: expected exactly {sorted(_NATIVE_LIBRARY_MEMBERS)}, got {observed}")
        name, glob, rule = row["name"], row["filename_glob"], row["match"]
        if not isinstance(name, str) or _NATIVE_LIBRARY_NAME_RE.fullmatch(name) is None:
            raise ValueError(f"{at}.name must be a lowercase library basename, got {name!r}")
        if name in seen or name in taken:
            raise ValueError(f"{at}.name {name!r} is declared twice")
        seen.add(name)
        if not isinstance(glob, str) or not glob:
            raise ValueError(f"{at}.filename_glob must be a non-empty string")
        if not (fnmatch.fnmatch(name, glob) or fnmatch.fnmatch(f"memfd:{name}", glob)):
            raise ValueError(f"{at}.filename_glob {glob!r} must match {name!r} or 'memfd:{name}'")
        if rule != MATCH_BASENAME_FNMATCH:
            raise ValueError(f"{at}.match is {rule!r}; expected {MATCH_BASENAME_FNMATCH!r}")
        when = row["when_unavailable"]
        if not isinstance(when, dict) or set(when) != {"status", "decoder"}:
            raise ValueError(f"{at}.when_unavailable must have exact keys ['decoder', 'status']")
        status, decoder = when["status"], when["decoder"]
        if not isinstance(status, str) or not status:
            raise ValueError(f"{at}.when_unavailable.status must be a non-empty string")
        if decoder is not None and (not isinstance(decoder, str) or not decoder):
            raise ValueError(f"{at}.when_unavailable.decoder must be a non-empty string or null")
        abi, digests = row["abi_version"], row["sha256"]
        if type(abi) is not int or abi < 1:
            raise ValueError(f"{at}.abi_version must be a positive integer, got {abi!r}")
        if not (isinstance(digests, dict) and digests and all(
                isinstance(arch, str) and re.fullmatch(r"[a-z0-9_]+", arch)
                and isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest)
                for arch, digest in digests.items())):
            raise ValueError(f"{at}.sha256 must map each architecture to a lowercase SHA-256, got {digests!r}")
        parsed.append({
            "name": name,
            "filename_glob": glob,
            "match": rule,
            "abi_version": abi,
            "sha256": dict(digests),
            "when_unavailable": {"status": status, "decoder": decoder},
        })
    combined = [*native_rows, *override_rows, *parsed]
    for i, row_a in enumerate(combined):
        for row_b in combined[i + 1:]:
            if _library_matchers_overlap(row_a, row_b):
                id_a = row_a.get("module_name_prefix", row_a.get("name"))
                id_b = row_b.get("module_name_prefix", row_b.get("name"))
                raise ValueError(
                    f"{where}: library matchers {id_a!r} ({row_a['filename_glob']!r}) "
                    f"and {id_b!r} ({row_b['filename_glob']!r}) overlap on loadable basenames"
                )
    return tuple(parsed)


TESSERA_NATIVE_LIBRARIES = (
    _load_tessera_native_libraries_from_pin(
        Path(__file__).resolve().parents[1]
        / TESSERA_SERVING_RUNTIME_PIN_RELATIVE
    )
)


def _load_tessera_residency_env_from_pin(
    path: str | os.PathLike,
) -> str:
    """The pin's `serving_residency_env` name, or a refusal.

    The serving-lane env belongs to another runtime, so the name the
    environment projection records comes from the pin rather than being typed
    here -- the same principle-14 shape as the extension rows, through the
    same transported file. An older snapshot's pin has no such member, and
    running with the two-name allowlist would fingerprint two residencies
    identically, so that too refuses.
    """
    where = str(path)
    payload = _read_tessera_serving_pin_payload(path)
    name = payload.get("serving_residency_env")
    if (not isinstance(name, str)
            or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) is None):
        raise ValueError(
            f"Tessera serving pin {where} publishes no "
            "'serving_residency_env' environment-variable name: without it "
            "the fingerprint cannot record which residency produced a receipt"
        )
    return name


#: The serving runtime's one operator knob, READ from the transported pin
#: rather than typed: a serve command that omits it serves a different
#: residency than the pin's receipts covered. Spelled the same as the pin
#: reader's constant because it is the same value, not a second opinion.
TESSERA_SERVING_RESIDENCY_ENV = _load_tessera_residency_env_from_pin(
    Path(__file__).resolve().parents[1]
    / TESSERA_SERVING_RUNTIME_PIN_RELATIVE
)

SERVER_ENV_ALLOWLIST = (
    # ABSENCE is the proof: the serving process must not carry an explicit
    # Python module-search override.  ``server_environment_snapshot`` records
    # only set values, so validators prove affirmative absence by requiring
    # this allowlisted name to be missing from the exact process-environment
    # projection.  The short-lived fingerprint writer is bootstrapped from the
    # verified /repo snapshot with safe-path mode and no PYTHONPATH; it reads
    # the independently running server PIDs from /proc and is not one of them.
    "PYTHONPATH",
    # ABSENCE is the proof: Python's safe-path mode prevents the
    # empty-string/script-directory entry from taking precedence over the
    # exact installed serving package.
    "PYTHONSAFEPATH",
    # VALUE is the record: the serving runtime's own residency knob, named by
    # the pin above.  ``server_environment_snapshot`` projects it out of each
    # server process's environment and ``performance_stack_payload`` folds the
    # values into the performance-stack fingerprint, so two serves of one
    # artifact in different residency modes do not hash identically.
    TESSERA_SERVING_RESIDENCY_ENV,
    # VALUE is the record: NCCL's fabric selectors, for the same reason as the
    # knob above and discovered the same way.  A multi-node gold measurement
    # crosses either sockets or RoCE, the two are not interchangeable on this
    # Spark pair (RoCE `ibv_reg_mr` ENOMEM is unsolved), and until these names
    # were projected, two arms that crossed DIFFERENT fabrics produced the same
    # performance-stack fingerprint -- so ``tools/kl_ab.py`` called them matched
    # and printed a delta.  The projection records only names that are SET, so a
    # single-box run that sets none of them hashes exactly as it did before and
    # every receipt written earlier still replays its own fingerprint.
    #
    # This records the REQUEST, not the transport NCCL chose; the observation is
    # NCCL's own `NET/Socket`/`NET/IB` line (principle 14).  The names are
    # NCCL's own, and this module is where they are spelled: it is the one that
    # must stay importable from a transported container snapshot carrying no
    # PrismaQuant package, so it cannot reach into a sibling tool for them.
    # `tools/gold_engine_options.py` imports the tuple back from here.
    *NCCL_FABRIC_ENV,
)


def _basename_fnmatch(path: str, entry: Mapping[str, str]) -> bool:
    """`fnmatch` the row's glob against the basename of a mapped library.

    `fnmatch.fnmatch` and not `fnmatchcase` because it is the call the
    publishing runtime's own validator and reference test make, and "apply the
    rule the table names" means the same predicate rather than a defensible
    one.  (They differ only where `os.path.normcase` is not the identity, i.e.
    not on the Linux serving container.)
    """
    return fnmatch.fnmatch(os.path.basename(path), entry["filename_glob"])


#: Every `match` rule this module implements.  A row naming anything else is
#: REFUSED at import rather than matched with a rule of this file's choosing:
#: silently falling back to a substring search is how a fingerprint comes to
#: report a predicate the runtime never published.
_MATCH_RULES = {MATCH_BASENAME_FNMATCH: _basename_fnmatch}


def extension_predicate(entry: Mapping[str, str]):
    """The callable a published row's `match` rule names, or a refusal."""
    rule = entry.get("match")
    if rule not in _MATCH_RULES:
        raise ValueError(
            f"native extension row {entry!r} names match rule {rule!r}, which "
            f"this fingerprint does not implement (it knows "
            f"{sorted(_MATCH_RULES)}). A rule is published as a value because "
            "the predicate is not guessable from the glob, so an unknown rule "
            "is refused rather than approximated."
        )
    return _MATCH_RULES[rule]


# Fail at import, not at scan time: an unmatched row makes a Tessera serve
# fingerprint as a stock serve, and a scan that silently matched nothing is
# exactly the invisible failure §7.4 exists to prevent. The empty table is
# refused for the same reason the pin and the contract reader refuse it --
# "publishes nothing loadable" makes every serve fingerprint identical on the
# one axis §7.4 keys reproducibility on.
if not TESSERA_NATIVE_EXTENSIONS:
    raise ValueError(
        "TESSERA_NATIVE_EXTENSIONS is empty: a serve that maps the pinned "
        "runtime's decoder would fingerprint identically to a stock serve")
for _entry in (*TESSERA_NATIVE_EXTENSIONS, *TESSERA_STOCK_OVERRIDE_LIBRARIES, *TESSERA_NATIVE_LIBRARIES):
    extension_predicate(_entry)
del _entry


def matches_tracked_extension(path: str) -> bool:
    """Is this mapped library one whose residency moves the numbers?

    Two arms, because the tracked lanes answer the question two ways: the
    substring alternation for libraries this repository recognises by name,
    and -- for a runtime that publishes its own loadable libraries -- the rule
    that runtime names, applied to the glob it publishes.
    """
    if SUBSTRING_EXTENSION_PATTERN.search(path):
        return True
    return any(extension_predicate(entry)(path, entry)
               for entry in (*TESSERA_NATIVE_EXTENSIONS,
                             *TESSERA_STOCK_OVERRIDE_LIBRARIES,
                             *TESSERA_NATIVE_LIBRARIES))


def native_extension_status(
    resident_basenames: Sequence[str] | None,
) -> list[dict[str, Any]]:
    """Expected-vs-found per pinned native-extension row (PrismaQuant #142).

    One entry per row of ``TESSERA_NATIVE_EXTENSIONS``: the row's
    ``module_name_prefix``/``filename_glob``/``match``, whether any found
    basename satisfies the row's own rule, and the row's ``when_unavailable``
    block saying what an absent library *means*.  This is a PROJECTION of
    ``resident_extensions`` through the carried rows, not a second
    observation, so it cannot disagree with the scan -- and it is why the
    manifest can distinguish "the Tessera decoder was expected and is
    missing" from "this stack simply has no Tessera in it".

    ``resident_basenames`` is ``resident_extensions`` as the scan recorded it
    (``None`` reads as nothing found, never as proof of anything).
    """
    found = [str(name) for name in (resident_basenames or ())]
    status: list[dict[str, Any]] = []
    for entry in TESSERA_NATIVE_EXTENSIONS:
        predicate = extension_predicate(entry)
        resident = any(predicate(name, entry) for name in found)
        status.append(
            {
                "module_name_prefix": entry["module_name_prefix"],
                "filename_glob": entry["filename_glob"],
                "match": entry["match"],
                "resident": bool(resident),
                "when_unavailable": {
                    mode: {"status": behaviour["status"],
                           "decoder": behaviour["decoder"]}
                    for mode, behaviour in sorted(
                        entry["when_unavailable"].items())
                },
            }
        )
    return status


def native_library_status(
    resident_basenames: Sequence[str] | None,
) -> list[dict[str, Any]]:
    """Expected-vs-found per pinned native library row (contract v84, #6050).

    One entry per row of ``TESSERA_NATIVE_LIBRARIES``: the row's ``name``,
    ``filename_glob`` and ``match``, whether any found basename satisfies the
    row's rule, and its ``when_unavailable`` status and substitute decoder
    (for example ``python_reference``) -- what an absent library *means*. Like
    ``native_extension_status`` it is a projection of ``resident_extensions``,
    kept under its own key so manifests written before it still replay.

    ``abi_version`` and the per-architecture ``sha256`` are the values the
    pinned runtime publishes for the library. They say which library the pin
    expects; they are not a digest of the library this serve mapped.
    """
    found = [str(name) for name in (resident_basenames or ())]
    return [
        {
            "name": entry["name"],
            "filename_glob": entry["filename_glob"],
            "match": entry["match"],
            "resident": any(extension_predicate(entry)(name, entry) for name in found),
            "abi_version": entry["abi_version"],
            "sha256": dict(entry["sha256"]),
            "when_unavailable": dict(entry["when_unavailable"]),
        }
        for entry in TESSERA_NATIVE_LIBRARIES
    ]


#: Packages whose version pins the numeric stack.
TRACKED_PACKAGES = (
    "vllm", "torch", "flashinfer-python", "prismaquant",
    "causal-conv1d", "flash-linear-attention", "transformers",
)

#: Keys excluded from the fingerprint: they identify the *run*, not the *stack*.
_FINGERPRINT_EXCLUDED = frozenset({
    "created", "launch_argv", "processes", "model", "container", "hostname",
    "serve_fingerprint", "schema", "served_model_name", "written_by",
    # Chronology labels distinguish two observations of one live server; they
    # must not make the serving stack itself appear to change between a
    # required pre/post snapshot pair.
    "attestation_phase",
    # Live PIDs define a session, not a numeric serving stack. Their stable
    # identities remain represented by ``processes``/``serve_session_id``.
    "measurement_parent_pid", "engine_descendant_pids",
    # Where ``checkpoint_identity`` came from (#5826); the identity itself is fingerprinted.
    "checkpoint_identity_source",
    # Expected-vs-found per pinned native-extension row (PrismaQuant #142).
    # Excluded deliberately: it is a deterministic projection of
    # ``resident_extensions`` -- which IS fingerprinted -- through the
    # tool-carried rows, so it adds no identity beyond what the hash already
    # covers, and including it would move every recorded fingerprint and make
    # no manifest written before the change compare to one written after.
    # ``tools/kl_ab.py`` replays it against ``resident_extensions`` and
    # refuses a manifest whose projection is stale, so the exclusion hides
    # nothing: a tampered block fails validation rather than passing quietly.
    "native_extension_status",
    # The same projection for the pinned native libraries (#6050), excluded for the same reason.
    "native_library_status",
    # Session-scoped live `/v1/models` observation (`created` timestamp) and
    # local checkpoint digests identify the served artifact/session rather than
    # the numeric serving stack, matching `model` and `created` above.
    "models_endpoint_session",
    "checkpoint_identity",
})

_IN_PROCESS_OBSERVED_FIELDS = frozenset({
    "measurement_parent_pid",
    "engine_descendant_pids",
})

_PATH_PLACEHOLDER = "<path>"
_ARM_MODEL_PLACEHOLDER = "<arm-model>"


# ---------------------------------------------------------------------------
# Process inspection
# ---------------------------------------------------------------------------
def _read_cmdline(pid: str | int) -> list[str]:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except Exception:
        return []
    return _decode_cmdline(raw)


def _decode_cmdline(raw: bytes) -> list[str]:
    return [os.fsdecode(part) for part in raw.removesuffix(b"\0").split(b"\0")] if raw else []


def _read_process_name(pid: str | int) -> str:
    try:
        return Path(f"/proc/{pid}/comm").read_text(encoding="utf-8").strip()
    except Exception:
        return ""


def _process_stat_field(text: str, field: int) -> int | None:
    close = text.rfind(")")
    if close < 0:
        return None
    try:
        value = int(text[close + 2:].split()[field - 3])
    except (IndexError, ValueError):
        return None
    return value if value >= 0 else None


def _process_parent_pid(pid: str | int) -> int | None:
    """Parent PID from ``/proc/<pid>/stat``, whose comm may contain spaces."""
    try:
        return _process_stat_field(Path(f"/proc/{pid}/stat").read_text(encoding="utf-8"), 4)
    except (OSError, ValueError):
        return None


_CENSUS_DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


@contextmanager
def _opened_proc_entry(path, flags, *, dir_fd=None, mount_id=None, read_mount_id=None):
    fd = os.open(path, flags, dir_fd=dir_fd)
    try:
        if read_mount_id is not None:
            try:
                observed = read_mount_id(fd)
            except (OSError, ValueError) as exc:
                raise ValueError(f"cannot read procfs mount ID for {path}: {exc}") from exc
            if observed != mount_id:
                raise ValueError(f"procfs mount ID differs or is unavailable for {path}")
        yield fd
    finally:
        os.close(fd)


def _read_proc_file(name, parent_fd, open_entry, *, encoding=None):
    with open_entry(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent_fd) as fd:
        with open(fd, "rb" if encoding is None else "r", encoding=encoding, closefd=False) as handle:
            return handle.read()


def _census_pid_exited(directory: Path, error: OSError, proc_fd=None) -> bool:
    if not isinstance(error, (FileNotFoundError, ProcessLookupError)):
        return False
    try:
        os.stat(directory.name if proc_fd is not None else directory,
                dir_fd=proc_fd, follow_symlinks=False)
    except (FileNotFoundError, ProcessLookupError):
        if directory.parent != Path("/proc"):
            return True
        try:
            os.kill(int(directory.name), 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            pass
    return False


def _read_process_ppid(
    pid: int,
    *,
    proc_root: str | os.PathLike = "/proc",
    strict: bool = False,
    proc_fd=None,
    open_entry=_opened_proc_entry,
) -> int | None:
    """Read one kernel-authored ``PPid`` field fail-closed.

    A process may exit while ``/proc`` is being enumerated. Missing,
    malformed, duplicated, or negative fields are therefore treated as
    unreadable, never as proof that the process belongs to a measurement.
    """
    directory = Path(proc_root) / str(pid)
    try:
        path = directory.name if proc_fd is not None else directory
        with open_entry(path, _CENSUS_DIRECTORY_FLAGS, dir_fd=proc_fd) as pid_fd:
            lines = _read_proc_file("status", pid_fd, open_entry, encoding="utf-8").splitlines()
            stat_parent = _process_stat_field(
                _read_proc_file("stat", pid_fd, open_entry, encoding="utf-8"), 4,
            ) if strict else None
        values = [line.removeprefix("PPid:").strip() for line in lines if line.startswith("PPid:")]
        if len(values) != 1 or re.fullmatch(r"[0-9]+", values[0]) is None:
            raise ValueError("expected a single numeric PPid field")
        parent = int(values[0])
        if strict and parent != stat_parent:
            raise ValueError("stat and status disagree on parent PID")
        return parent
    except (OSError, ValueError) as exc:
        if strict and not (isinstance(exc, OSError) and _census_pid_exited(directory, exc, proc_fd)):
            raise ValueError(f"unreadable ancestry for PID {pid}: {exc}") from exc
        return None


def _proc_pids(*, proc_root: str | os.PathLike | int = "/proc", strict: bool = False) -> list[int]:
    try:
        names = os.listdir(proc_root)
    except OSError as exc:
        if strict:
            raise ValueError(f"unreadable PID census: {exc}") from exc
        return []
    return sorted(int(name) for name in names if name.isdigit())


def descendant_process_pids(
    parent_pid: int,
    *,
    proc_root: str | os.PathLike = "/proc",
) -> list[int]:
    """Transitive descendants proven by the live kernel PPid graph.

    No argv search participates in membership. An unrelated vLLM server in
    the same PID namespace can have a convincing process title, but cannot be
    admitted unless it descends from the measurement process.
    """
    if isinstance(parent_pid, bool) or not isinstance(parent_pid, int):
        raise TypeError("parent_pid must be an integer PID")
    if parent_pid <= 0:
        raise ValueError("parent_pid must be positive")

    children = _process_children(_proc_pids(proc_root=proc_root), proc_root=proc_root)
    return sorted(_walk_process_children([parent_pid], children))


def _process_children(pids, *, strict=False, **proc_options):
    children: dict[int, list[int]] = {}
    for pid in pids:
        ppid = _read_process_ppid(pid, strict=strict, **proc_options)
        if strict and ppid == pid:
            raise ValueError(f"invalid ancestry for PID {pid}")
        if ppid is None or ppid == pid:
            continue
        children.setdefault(ppid, []).append(pid)
    return children


def _walk_process_children(roots, children):
    descendants = set(roots)
    pending = [child for root in roots for child in children.get(root, ())]
    while pending:
        pid = pending.pop()
        if pid in descendants:
            continue
        descendants.add(pid)
        pending.extend(children.get(pid, ()))
    return descendants.difference(roots)


def argv_identifies_vllm_engine(argv: Sequence[str]) -> bool:
    """Whether argv explicitly identifies EngineCore/a vLLM engine.

    The common vLLM v1 title is ``VLLM::EngineCore``. Module-style launchers
    such as ``python -m vllm.v1.engine.core`` are accepted too, while a plain
    ``vllm serve`` front end is deliberately not an engine witness.
    """
    values = [str(value) for value in argv if str(value)]
    if not values:
        return False
    joined = " ".join(values)
    if re.search(
        r"(?:^|[^a-z0-9])engine[\s._:-]*core(?:$|[^a-z0-9])",
        joined,
        flags=re.IGNORECASE,
    ):
        return True
    has_vllm = re.search(
        r"(?:^|[^a-z0-9])vllm(?:$|[^a-z0-9])",
        joined,
        flags=re.IGNORECASE,
    ) is not None
    has_engine = re.search(
        r"(?:^|[^a-z0-9])engine(?:$|[^a-z0-9])",
        joined,
        flags=re.IGNORECASE,
    ) is not None
    return has_vllm and has_engine


@cache
def _digest_owner():
    return runpy.run_path(str(Path(__file__).resolve().parents[1] / "prismaquant/digests.py"))


def _canonical_sha256(payload: object) -> str:
    owner = _digest_owner()
    return owner["bytes_sha256hex"](owner["DIRECT_ASCII_STRICT"].encoded(payload))


def _read_process_environment(pid: str | int) -> dict[str, str] | None:
    if int(pid) == os.getpid():
        # /proc/self/environ is the exec-time snapshot on Linux and does not
        # reflect os.environ mutations used by in-process measurement tools or
        # their tests.  For the process doing the measurement, this mapping is
        # the actual live environment; server-side release snapshots inspect
        # different vLLM PIDs and always use /proc.
        return dict(os.environ)
    try:
        raw = Path(f"/proc/{pid}/environ").read_bytes()
    except Exception:
        return None
    return _decode_environment(raw)


def _decode_environment(raw: bytes) -> dict[str, str] | None:
    result: dict[str, str] = {}
    for entry in raw.split(b"\0"):
        if not entry:
            continue
        name, separator, value = entry.partition(b"=")
        if not separator:
            return None
        decoded_name = name.decode("utf-8", "strict")
        if decoded_name in result:
            return None
        result[decoded_name] = value.decode("utf-8", "strict")
    return result


def server_environment_snapshot(
    pids: Sequence[int],
    names: Sequence[str] = SERVER_ENV_ALLOWLIST,
    *,
    environment_bytes: Mapping[int, bytes] | None = None,
) -> dict[str, Any]:
    """Exact allowlisted environment shared by every inspected server process."""
    allowlist = sorted(set(names))
    rows: list[dict[str, Any]] = []
    unreadable: list[int] = []
    for pid in sorted(set(pids)):
        try:
            environment = (_read_process_environment(pid) if environment_bytes is None
                           else _decode_environment(environment_bytes[pid]))
        except (UnicodeError, ValueError):
            environment = None
        if environment is None:
            unreadable.append(pid)
            continue
        selected = {
            name: environment[name] for name in allowlist if name in environment
        }
        rows.append(
            {
                "pid": pid,
                "values": selected,
                "sha256": _canonical_sha256(selected),
            }
        )
    distinct = {
        _digest_owner()["DIRECT_ASCII_LAX"].text(row["values"]) for row in rows
    }
    consensus = dict(rows[0]["values"]) if rows and len(distinct) == 1 else None
    return {
        "schema": "prismaquant.server_process_environment/1",
        "allowlist": allowlist,
        "readable_pids": [row["pid"] for row in rows],
        "unreadable_pids": unreadable,
        "consistent": consensus is not None and not unreadable,
        "values": consensus,
        "processes": rows,
    }


def _process_start_time_ticks(pid: int) -> int | None:
    try:
        return _process_stat_field(Path(f"/proc/{pid}/stat").read_text(encoding="utf-8"), 22)
    except (OSError, ValueError):
        return None


def _readlink(path: str) -> str | None:
    try:
        return os.readlink(path)
    except Exception:
        return None


def _host_boot_id() -> str | None:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip().lower()
    except Exception:
        return None


def _proc_pid_namespace(pid_fd, open_entry):
    with open_entry("ns", _CENSUS_DIRECTORY_FLAGS, dir_fd=pid_fd) as ns_fd:
        return os.readlink("pid", dir_fd=ns_fd)


def host_identity(*, self_pid_fd=None, open_entry=_opened_proc_entry) -> dict[str, Any]:
    """Stable host-boot identity, safe to persist without exposing machine-id."""
    try:
        machine_id = Path("/etc/machine-id").read_text().strip().lower()
    except Exception:
        machine_id = None
    return {
        "hostname": socket.gethostname(),
        "boot_id": _host_boot_id(),
        "machine_id_sha256": (
            _digest_owner()["bytes_sha256hex"](machine_id.encode("ascii"))
            if machine_id
            else None
        ),
        "pid_namespace": (_readlink("/proc/self/ns/pid") if self_pid_fd is None
                          else _proc_pid_namespace(self_pid_fd, open_entry)),
    }


def process_identities(
    pids: Sequence[int], *, boot_id: str | None, proc_fd=None, open_entry=_opened_proc_entry,
    environment_bytes: dict[int, bytes] | None = None,
) -> list[dict[str, Any]]:
    """PID-reuse-safe identities for the exact inspected process set."""
    rows: list[dict[str, Any]] = []
    for pid in sorted(set(pids)):
        if proc_fd is None:
            argv = _read_cmdline(pid)
            start_time = _process_start_time_ticks(pid)
            namespace = _readlink(f"/proc/{pid}/ns/pid")
            executable = _readlink(f"/proc/{pid}/exe")
        else:
            with open_entry(str(pid), _CENSUS_DIRECTORY_FLAGS, dir_fd=proc_fd) as pid_fd:
                argv = _decode_cmdline(_read_proc_file("cmdline", pid_fd, open_entry))
                start_time = _process_stat_field(_read_proc_file("stat", pid_fd, open_entry, encoding="utf-8"), 22)
                namespace = _proc_pid_namespace(pid_fd, open_entry)
                executable = os.readlink("exe", dir_fd=pid_fd)
                if environment_bytes is not None:
                    environment_bytes[pid] = _read_proc_file("environ", pid_fd, open_entry)
        if not argv or start_time is None or namespace is None or executable is None:
            rows.append(
                {
                    "pid": pid,
                    "argv": argv,
                    "cmdline": " ".join(argv),
                    "start_time_ticks": start_time,
                    "pid_namespace": namespace,
                    "executable": executable,
                    "identity_sha256": None,
                }
            )
            continue
        identity = {
            "pid": pid,
            "start_time_ticks": start_time,
            "pid_namespace": namespace,
            "executable": executable,
            "argv": argv,
        }
        rows.append(
            {
                "pid": pid,
                "argv": argv,
                "cmdline": " ".join(argv),
                "start_time_ticks": start_time,
                "pid_namespace": namespace,
                "executable": executable,
                "identity_sha256": process_identity_sha256(
                    identity, boot_id=boot_id
                ),
            }
        )
    return rows


def process_identity_sha256(
    process: Mapping[str, Any], *, boot_id: str | None
) -> str:
    return _canonical_sha256(
        {
            "boot_id": boot_id,
            "pid": process.get("pid"),
            "start_time_ticks": process.get("start_time_ticks"),
            "pid_namespace": process.get("pid_namespace"),
            "executable": process.get("executable"),
            "argv": process.get("argv"),
        }
    )


def serve_session_fingerprint(manifest: Mapping[str, Any]) -> str:
    processes = manifest.get("processes")
    process_hashes = [
        row.get("identity_sha256")
        for row in processes
        if isinstance(row, Mapping)
    ] if isinstance(processes, list) else []
    return _canonical_sha256(
        {
            "host_identity": manifest.get("host_identity"),
            "gpu_uuid": manifest.get("gpu_uuid"),
            "process_identity_sha256": sorted(process_hashes),
            "listener": manifest.get("listener_binding"),
        }
    )


def _looks_like_vllm_process(pid: int, pattern: str = "vllm") -> bool:
    return _is_vllm_process(_read_cmdline(pid), _read_process_name(pid), pattern)


def _is_vllm_process(argv: Sequence[str], name: str, pattern: str) -> bool:
    """Identify the executable/module or worker title, never payload arguments.

    A measurement client commonly carries ``--image spark-vllm@sha256:...``.
    Treating that argument as a process identity adds the client itself to
    every serve manifest, so a fresh client falsely looks like a fresh serve.
    """
    target = pattern.lower()

    def title(value: str) -> bool:
        value = Path(value).name.lower()
        return (value == target or value.startswith(target + "::")
                or re.match(r"^enginecore(?:$|[_:.])", value) is not None)

    if title(name) or (argv and title(argv[0])):
        return True
    if not argv or not Path(argv[0]).name.lower().startswith("python"):
        return False
    index = 1
    while index < len(argv):
        value = argv[index]
        if value == "-m":
            return index + 1 < len(argv) and (
                argv[index + 1] == target or argv[index + 1].startswith(target + "."))
        if value == "-c":
            return False  # any Python source here is payload, not process identity
        if value in ("-W", "-X", "--check-hash-based-pycs"):
            index += 2
        elif value.startswith("-"):
            index += 1
        else:
            return title(value)  # the script; never scan its arguments
    return False


def vllm_serve_argv(argv: Sequence[str]) -> list[str] | None:
    """Read the serve command from a native or Python console-script argv."""
    if argv and Path(argv[0]).name.startswith("python"):
        argv = argv[1:]
    if len(argv) >= 3 and Path(argv[0]).name == "vllm" and argv[1] == "serve":
        return ["vllm", *argv[1:]]
    return None


def find_server_pids(pattern: str = "vllm", *, proc_fd=None, open_entry=_opened_proc_entry) -> list[int]:
    """Discover vLLM processes and every descendant of each serve command.

    Both matter: on vLLM v1 the API front-end and the EngineCore worker are
    different processes, and it is the *engine* that has the kernels resident.
    """
    strict = proc_fd is not None
    census = _proc_pids(proc_root=proc_fd if strict else "/proc", strict=strict)
    pids, roots = set(), set()
    for pid in census:
        if strict:
            try:
                with open_entry(str(pid), _CENSUS_DIRECTORY_FLAGS, dir_fd=proc_fd) as pid_fd:
                    argv = _decode_cmdline(_read_proc_file("cmdline", pid_fd, open_entry))
                    name = os.fsdecode(_read_proc_file("comm", pid_fd, open_entry)).strip()
            except OSError as exc:
                if not _census_pid_exited(Path("/proc") / str(pid), exc, proc_fd):
                    raise
                continue
        else:
            argv, name = _read_cmdline(pid), _read_process_name(pid)
        if _is_vllm_process(argv, name, pattern):
            pids.add(pid)
            if vllm_serve_argv(argv) is not None:
                roots.add(pid)
    if roots:
        children = _process_children(census, strict=strict, proc_fd=proc_fd, open_entry=open_entry)
        pids.update(_walk_process_children(roots, children))
    return sorted(pids)


def find_in_process_server_pids(root_pid: int | None = None) -> list[int]:
    """Measurement process plus all of its live vLLM/EngineCore descendants.

    vLLM v1 constructs ``LLM`` in the measuring Python process but executes
    kernels in a spawned EngineCore.  A self-only maps/env snapshot therefore
    attests the wrong address space.  Restricting discovery to the current
    process tree avoids accidentally binding an unrelated server elsewhere in
    the same container or host.
    """
    root = os.getpid() if root_pid is None else int(root_pid)
    try:
        entries = sorted(int(value) for value in os.listdir("/proc") if value.isdigit())
    except Exception:
        return [root]
    children: dict[int, list[int]] = {}
    for pid in entries:
        parent = _process_parent_pid(pid)
        if parent is not None:
            children.setdefault(parent, []).append(pid)
    descendants: set[int] = set()
    pending = list(children.get(root, ()))
    while pending:
        pid = pending.pop()
        if pid in descendants:
            continue
        descendants.add(pid)
        pending.extend(children.get(pid, ()))
    selected = {root}
    selected.update(pid for pid in descendants if _looks_like_vllm_process(pid))
    return sorted(selected)


def _process_socket_inodes(
    pids: Sequence[int], *, proc_root="/proc", proc_fd=None, open_entry=_opened_proc_entry,
) -> tuple[dict[str, set[int]], list[int]]:
    owners: dict[str, set[int]] = {}
    unreadable: list[int] = []
    for pid in sorted(set(pids)):
        directory = Path(proc_root) / str(pid)
        try:
            inodes = set()
            path = directory.name if proc_fd is not None else directory
            with open_entry(path, _CENSUS_DIRECTORY_FLAGS, dir_fd=proc_fd) as pid_fd, \
                    open_entry("fd", _CENSUS_DIRECTORY_FLAGS, dir_fd=pid_fd) as fd, \
                    os.scandir(fd) as entries:
                for entry in entries:
                    match = re.fullmatch(r"socket:\[([0-9]+)\]", os.readlink(entry.name, dir_fd=fd))
                    if match:
                        inodes.add(match.group(1))
        except OSError as exc:
            if not _census_pid_exited(directory, exc, proc_fd):
                unreadable.append(pid)
            continue
        for inode in inodes:
            owners.setdefault(inode, set()).add(pid)
    return owners, unreadable


def _decode_proc_address(value: str, family: str) -> str | None:
    try:
        raw = bytes.fromhex(value)
        if family == "ipv4":
            if len(raw) != 4:
                return None
            return str(ipaddress.IPv4Address(raw[::-1]))
        if len(raw) != 16:
            return None
        # Linux exposes each 32-bit word in host byte order in /proc/net/tcp6.
        reordered = b"".join(
            raw[index:index + 4][::-1] for index in range(0, 16, 4)
        )
        return str(ipaddress.IPv6Address(reordered))
    except (ValueError, ipaddress.AddressValueError):
        return None


def _tcp_listen_rows(*, self_pid_fd=None, open_entry=_opened_proc_entry) -> list[dict[str, Any]]:
    if self_pid_fd is None:
        return _parse_tcp_listeners(lambda name: Path("/proc/net", name).read_text(encoding="ascii"))
    with open_entry("net", _CENSUS_DIRECTORY_FLAGS, dir_fd=self_pid_fd) as net_fd:
        return _parse_tcp_listeners(lambda name: _read_proc_file(name, net_fd, open_entry, encoding="ascii"))


def _parse_tcp_listeners(read_table) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for family, path in (("ipv4", "tcp"), ("ipv6", "tcp6")):
        try:
            table = read_table(path)
        except (OSError, UnicodeError) as exc:
            raise ValueError(f"unreadable TCP table {path}: {exc}") from exc
        header, _, body = table.partition("\n")
        columns = header.split()
        if (not table.endswith("\n") or columns[:2] != ["sl", "local_address"]
                or columns[2:3] not in (["rem_address"], ["remote_address"])
                or columns[3:12] != "st tx_queue rx_queue tr tm->when retrnsmt uid timeout inode".split()):
            raise ValueError(f"incomplete TCP table {path}")
        for line in body.splitlines():
            fields = line.split()
            if (len(fields) < 10 or not fields[0].endswith(":")
                    or not re.fullmatch(r"[0-9A-F]{2}", fields[3]) or not fields[9].isdecimal()):
                raise ValueError(f"incomplete TCP row in {path}")
            if fields[3] != "0A":
                continue
            address_hex, separator, port_hex = fields[1].partition(":")
            address = _decode_proc_address(address_hex, family)
            if address is None or not separator or not re.fullmatch(r"[0-9A-F]{4}", port_hex):
                raise ValueError(f"incomplete TCP listener in {path}")
            rows.append({"family": family, "address": address, "port": int(port_hex, 16),
                         "socket_inode": fields[9]})
    rows.sort(key=lambda row: (row["family"], row["address"], row["port"], row["socket_inode"]))
    return rows


def process_tcp_listeners(
    pids: Sequence[int], *, proc_fd=None, self_pid_fd=None, open_entry=_opened_proc_entry,
) -> dict[str, Any]:
    """TCP LISTEN sockets actually held by the inspected process set."""
    owners, unreadable_pids = _process_socket_inodes(pids, proc_fd=proc_fd, open_entry=open_entry)
    try:
        rows = _tcp_listen_rows(self_pid_fd=self_pid_fd, open_entry=open_entry)
        tables_readable = True
    except (OSError, ValueError):
        rows = []
        tables_readable = False
    return {
        "schema": "prismaquant.server_tcp_listeners/1",
        "tables_readable": tables_readable,
        "unreadable_pids": unreadable_pids,
        "listeners": [
            {**row, "pids": sorted(owners[row["socket_inode"]])}
            for row in rows if row["socket_inode"] in owners
        ],
    }


def residency_scan(
    pids: Iterable[int | str],
) -> tuple[list[str], list[int], list[int]]:
    """`(basenames, readable_pids, unreadable_pids)` from `/proc/<pid>/maps`.

    The unreadable list is not bookkeeping: reading the maps of a root-owned
    container process from the host is denied, and that denial looks exactly
    like "no extensions are resident" — the false negative that would make two
    different stacks fingerprint identically. The caller records readability so
    an unverified scan can never masquerade as a verified empty one.
    """
    found: set[str] = set()
    readable: list[int] = []
    unreadable: list[int] = []
    for pid in pids:
        try:
            text = Path(f"/proc/{pid}/maps").read_text(errors="replace")
        except Exception:
            unreadable.append(int(pid))
            continue
        readable.append(int(pid))
        for line in text.splitlines():
            parts = line.split(None, 5)
            if len(parts) < 6:
                continue
            path = parts[5].strip()
            if path.endswith(" (deleted)"):
                path = path[:-len(" (deleted)")]
            if not (path.startswith("/") or path.startswith("memfd:")):
                continue
            if ".so" not in path:
                continue
            if matches_tracked_extension(path):
                found.add(os.path.basename(path))
    return sorted(found), readable, unreadable


def resident_extensions(pids: Iterable[int | str]) -> list[str]:
    """Sorted, de-duplicated basenames of the tracked `.so`s mapped by `pids`."""
    return residency_scan(pids)[0]


def package_versions(names: Sequence[str] = TRACKED_PACKAGES) -> dict[str, str]:
    """Installed versions via metadata only — never imports the package."""
    from importlib.metadata import PackageNotFoundError, version

    out: dict[str, str] = {}
    for name in names:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            continue
        except Exception:
            continue
    return out


def _torch_compile_wrapper_contract(source: str) -> dict[str, Any]:
    """Prove the installed vLLM wrapper's direct ``torch.compile`` call.

    Runtime logs expose the resolved compilation mode, but they do not print
    the Python keyword arguments passed to ``torch.compile``.  The strict Ada
    lane therefore binds the installed wrapper bytes and derives the two
    load-bearing keyword values from its AST.  Exactly one direct call is
    accepted so a second, weaker path cannot hide behind one good call.
    """

    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ValueError("installed vLLM compilation wrapper is not valid Python") from exc
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "compile"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "torch"
    ]
    if len(calls) != 1:
        raise ValueError(
            "installed vLLM wrapper must contain exactly one direct "
            f"torch.compile call, observed {len(calls)}"
        )
    keywords = {
        keyword.arg: keyword.value
        for keyword in calls[0].keywords
        if keyword.arg is not None
    }
    fullgraph = keywords.get("fullgraph")
    dynamic = keywords.get("dynamic")
    if not (
        isinstance(fullgraph, ast.Constant)
        and fullgraph.value is True
        and isinstance(dynamic, ast.Constant)
        and dynamic.value is False
    ):
        raise ValueError(
            "installed vLLM wrapper must call torch.compile with literal "
            "fullgraph=True and dynamic=False"
        )
    if "backend" not in keywords:
        raise ValueError(
            "installed vLLM wrapper does not forward an explicit compile backend"
        )
    return {
        "direct_torch_compile_calls": 1,
        "fullgraph": True,
        "dynamic": False,
        "backend_explicit": True,
    }


def _normalized_vllm_runtime_pin(
    expected_pin: Mapping[str, Any],
) -> dict[str, Any]:
    """Return the closed official-VCS identity for a strict vLLM install."""

    required = {
        "schema",
        "repository",
        "commit",
        "version",
        "record_sha256",
    }
    if (
        not isinstance(expected_pin, Mapping)
        or set(expected_pin) != required
        or expected_pin.get("schema") != VLLM_RUNTIME_PIN_SCHEMA
        or expected_pin.get("repository") != VLLM_REPOSITORY
        or re.fullmatch(
            r"[0-9a-f]{40}", str(expected_pin.get("commit", ""))
        ) is None
        or not isinstance(expected_pin.get("version"), str)
        or not str(expected_pin.get("version"))
        or re.fullmatch(
            r"[0-9a-f]{64}", str(expected_pin.get("record_sha256", ""))
        ) is None
    ):
        raise ValueError(
            "vLLM runtime pin must be the closed official VCS/RECORD identity"
        )
    return {key: expected_pin[key] for key in sorted(required)}


def validate_vllm_pep610_direct_url(
    direct_url: object,
    expected_pin: Mapping[str, Any],
) -> None:
    """Require one exact official vLLM Git revision, never a fork or wheel."""

    pin = _normalized_vllm_runtime_pin(expected_pin)
    expected_vcs = {
        "vcs": "git",
        "requested_revision": pin["commit"],
        "commit_id": pin["commit"],
    }
    if (
        not isinstance(direct_url, Mapping)
        or set(direct_url) != {"url", "vcs_info"}
        or direct_url.get("url") != VLLM_REPOSITORY
        or direct_url.get("vcs_info") != expected_vcs
    ):
        raise ValueError(
            "installed vLLM PEP 610 direct_url is not the exact official "
            "pinned VCS commit"
        )


def vllm_compilation_provenance(
    expected_pin: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Bind the installed vLLM wrapper and its fullgraph compile contract.

    This is metadata/source inspection only: it never imports vLLM and never
    creates a CUDA context.  The package RECORD proves the inspected wrapper
    is an installed distribution member; ``find_spec`` proves the top-level
    import resolves to that same distribution rather than a CWD/PYTHONPATH
    shadow.
    """

    strict_pin = (
        _normalized_vllm_runtime_pin(expected_pin)
        if expected_pin is not None
        else None
    )
    try:
        distribution = importlib_metadata.distribution("vllm")
    except Exception as exc:
        raise ValueError("the vLLM distribution is not installed") from exc
    name = str(distribution.metadata.get("Name", "")).strip().lower()
    version = str(distribution.version)
    if (
        name != "vllm"
        or not version
        or (strict_pin is not None and version != strict_pin["version"])
    ):
        raise ValueError("installed vLLM distribution name/version is malformed")

    files = tuple(distribution.files or ())
    init_items = [item for item in files if str(item) == "vllm/__init__.py"]
    wrapper_items = [
        item for item in files
        if str(item) == "vllm/compilation/wrapper.py"
    ]
    if len(init_items) != 1 or len(wrapper_items) != 1:
        raise ValueError(
            "installed vLLM distribution must contain exactly one package "
            "initializer and compilation wrapper"
        )
    installed_init = Path(distribution.locate_file(init_items[0]))
    wrapper_path = Path(distribution.locate_file(wrapper_items[0]))
    for path, label in (
        (installed_init, "initializer"),
        (wrapper_path, "compilation wrapper"),
    ):
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"installed vLLM {label} is missing or is a symlink")
    installed_init = installed_init.resolve(strict=True)
    wrapper_path = wrapper_path.resolve(strict=True)
    package_root = installed_init.parent.resolve(strict=True)
    try:
        wrapper_path.relative_to(package_root)
    except ValueError as exc:
        raise ValueError("installed vLLM wrapper escapes its package root") from exc

    spec = importlib.util.find_spec("vllm")
    spec_origin = getattr(spec, "origin", None)
    search = getattr(spec, "submodule_search_locations", None)
    if not isinstance(spec_origin, str) or search is None:
        raise ValueError("vLLM import resolution has no concrete package origin")
    try:
        resolved_origin = Path(spec_origin).resolve(strict=True)
        resolved_search = sorted({
            str(Path(item).resolve(strict=True)) for item in search
        })
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError("vLLM import resolution paths are unreadable") from exc
    if resolved_origin != installed_init or resolved_search != [str(package_root)]:
        raise ValueError(
            "vLLM import resolution differs from the installed distribution "
            "(CWD/PYTHONPATH shadow suspected)"
        )

    record_items = [
        item for item in files
        if item.name == "RECORD" and ".dist-info" in str(item.parent)
    ]
    if len(record_items) != 1:
        raise ValueError("installed vLLM distribution must contain one RECORD")
    record_path = Path(distribution.locate_file(record_items[0]))
    if not record_path.is_file() or record_path.is_symlink():
        raise ValueError("installed vLLM RECORD is missing or is a symlink")
    record_path = record_path.resolve(strict=True)
    record_rows: dict[str, tuple[str, str]] = {}
    try:
        with record_path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.reader(handle):
                if len(row) != 3 or not row[0] or row[0] in record_rows:
                    raise ValueError("malformed or duplicate RECORD row")
                record_rows[row[0]] = (row[1], row[2])
    except Exception as exc:
        raise ValueError("installed vLLM RECORD is malformed") from exc

    identity = _file_identity(wrapper_path)
    record_hash, record_size = record_rows.get(
        "vllm/compilation/wrapper.py", ("", "")
    )
    if not record_hash.startswith("sha256="):
        raise ValueError("installed vLLM RECORD has no wrapper SHA-256")
    try:
        encoded = record_hash.removeprefix("sha256=")
        decoded = base64.urlsafe_b64decode(
            encoded + "=" * (-len(encoded) % 4)
        ).hex()
    except Exception as exc:
        raise ValueError("installed vLLM RECORD wrapper digest is malformed") from exc
    if (
        decoded != identity["sha256"]
        or not record_size.isdigit()
        or int(record_size) != identity["bytes"]
    ):
        raise ValueError("installed vLLM wrapper differs from its RECORD")
    record_identity = _file_identity(record_path)
    direct_url = None
    direct_relative = None
    direct_identity = None
    if strict_pin is not None:
        if record_identity["sha256"] != strict_pin["record_sha256"]:
            raise ValueError(
                "installed vLLM RECORD differs from the exact runtime pin"
            )
        direct_relative, direct_path = _distribution_file(
            distribution, filename="direct_url.json", distribution_name="vLLM"
        )
        direct_path = direct_path.resolve(strict=True)
        try:
            direct_url = json.loads(direct_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(
                "installed vLLM direct_url.json is unreadable"
            ) from exc
        validate_vllm_pep610_direct_url(direct_url, strict_pin)
        direct_identity = _file_identity(direct_path)
        direct_hash, direct_size = record_rows.get(
            direct_relative, ("", "")
        )
        if (
            _decode_record_sha256(
                direct_hash, path=direct_relative, distribution_name="vLLM"
            )
            != direct_identity["sha256"]
            or not direct_size.isdigit()
            or int(direct_size) != direct_identity["bytes"]
        ):
            raise ValueError(
                "installed vLLM direct_url.json differs from its RECORD"
            )
    try:
        source = wrapper_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise ValueError("installed vLLM wrapper source is unreadable") from exc

    receipt: dict[str, Any] = {
        "schema": VLLM_COMPILATION_PROVENANCE_SCHEMA,
        "name": "vllm",
        "version": version,
        "distribution_package_root": str(package_root),
        "module_origin": str(installed_init),
        "wrapper_path": str(wrapper_path),
        "wrapper_identity": identity,
        "compile_contract": _torch_compile_wrapper_contract(source),
    }
    if strict_pin is not None:
        receipt.update({
            "runtime_pin": strict_pin,
            "direct_url": direct_url,
            "direct_url_path": str(direct_path),
            "direct_url_identity": direct_identity,
            "record_path": str(record_path),
            "record_identity": record_identity,
        })
    receipt["identity_sha256"] = _canonical_sha256(receipt)
    return receipt


def _file_identity(path: Path) -> dict[str, Any]:
    """Exact bytes of one installed/source file."""
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
            size += len(block)
    return {"bytes": size, "sha256": digest.hexdigest()}


def _decode_record_sha256(
    value: str,
    *,
    path: str,
    distribution_name: str,
) -> str:
    prefix = "sha256="
    if not isinstance(value, str) or not value.startswith(prefix):
        raise ValueError(
            f"{distribution_name} RECORD has no sha256 for {path}"
        )
    encoded = value[len(prefix):]
    try:
        raw = base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))
    except Exception as exc:
        raise ValueError(
            f"{distribution_name} RECORD has an invalid sha256 for {path}"
        ) from exc
    if len(raw) != hashlib.sha256().digest_size:
        raise ValueError(
            f"{distribution_name} RECORD has an invalid sha256 for {path}"
        )
    return raw.hex()


def _distribution_file(
    distribution: importlib_metadata.Distribution,
    *,
    filename: str,
    distribution_name: str,
) -> tuple[str, Path]:
    matches = [
        item for item in (distribution.files or ())
        if item.name == filename and ".dist-info" in str(item.parent)
    ]
    if len(matches) != 1:
        raise ValueError(
            f"installed {distribution_name} distribution must contain exactly "
            f"one {filename}"
        )
    relative = str(matches[0])
    path = Path(distribution.locate_file(matches[0]))
    if not path.is_file() or path.is_symlink():
        raise ValueError(
            f"installed {distribution_name} {filename} is missing or is a symlink"
        )
    return relative, path


# An installed-distribution attestation lived here: PEP 610 direct_url (VCS or
# pinned wheel), the RECORD-vs-bytes closure over the installed CUDA/Python
# sources, the import-origin proof, and the PQ_GRIDBOOK_RUNTIME_* environment
# pin that supplied the expected identity. Its subject was the Gridbook lane,
# retired 2026-09-02, so the proof has nothing left to prove; the code went to
# archive/gridbook_lane_2026-09-02/ along with the lane.
# The equivalent vLLM attestation above is untouched -- it binds the
# compressed-tensors lane's runtime and is still live.


def git_provenance(repo: str | os.PathLike | None = None) -> dict[str, Any]:
    """Full producer commit plus an independently observed clean-tree bit."""
    root = Path(repo) if repo is not None else Path(__file__).resolve().parents[1]
    commit_override = os.environ.get(
        "PRISMAQUANT_IDENTITY_GIT_COMMIT", ""
    ).strip().lower()
    if commit_override and re.fullmatch(
        r"(?:[0-9a-f]{40}|[0-9a-f]{64})", commit_override
    ) is None:
        raise ValueError(
            "PRISMAQUANT_IDENTITY_GIT_COMMIT must be a full 40- or 64-hex commit"
        )
    dirty_text = os.environ.get(
        "PRISMAQUANT_IDENTITY_GIT_DIRTY", ""
    ).strip().lower()
    dirty_values = {
        "0": False, "false": False, "no": False,
        "1": True, "true": True, "yes": True,
    }
    if dirty_text and dirty_text not in dirty_values:
        raise ValueError(
            "PRISMAQUANT_IDENTITY_GIT_DIRTY must be one of "
            "0/1/false/true/no/yes"
        )

    def run(*arguments: str) -> str | None:
        try:
            return subprocess.run(
                ["git", *arguments], cwd=root, check=True, text=True,
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=30,
            ).stdout.strip()
        except Exception:
            return None

    observed = run("rev-parse", "HEAD")
    tree = run("rev-parse", "HEAD^{tree}")
    status = run("status", "--porcelain=v1", "--untracked-files=all")
    observed_dirty = None if status is None else bool(status)
    if (
        commit_override
        and observed is not None
        and commit_override != observed.lower()
    ):
        raise ValueError(
            "PRISMAQUANT_IDENTITY_GIT_COMMIT contradicts the mounted checkout"
        )
    dirty_override = dirty_values[dirty_text] if dirty_text else None
    if (
        dirty_override is not None
        and observed_dirty is not None
        and dirty_override is not observed_dirty
    ):
        raise ValueError(
            "PRISMAQUANT_IDENTITY_GIT_DIRTY contradicts the mounted checkout"
        )
    return {
        "commit": commit_override or observed,
        "tree": tree,
        "dirty": dirty_override if dirty_override is not None else observed_dirty,
    }


def git_commit(repo: str | os.PathLike | None = None) -> str | None:
    """Compatibility projection of :func:`git_provenance`."""
    return git_provenance(repo).get("commit")


def gold_producer_identity(measurement_tool: str,
                           root: Path = Path(__file__).resolve().parents[1]) -> dict[str, Any]:
    """Bind a gold number to clean producer code and its exact source bytes."""
    tool_files = _GOLD_PRODUCER_TOOL_FILES.get(measurement_tool)
    if tool_files is None:
        raise ValueError(f"unknown gold measurement tool {measurement_tool!r}")
    provenance = git_provenance()
    commit = provenance.get("commit")
    if not isinstance(commit, str) or re.fullmatch(
        r"(?:[0-9a-f]{40}|[0-9a-f]{64})", commit
    ) is None:
        raise ValueError("gold producer identity has no full git commit")
    if provenance.get("dirty") is not False:
        raise ValueError(
            "gold producer identity requires a proven clean PrismaQuant tree"
        )

    names = sorted(set(_GOLD_PRODUCER_COMMON_FILES + tuple(tool_files)))
    source_files: dict[str, dict[str, Any]] = {}
    for name in names:
        path = root / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"gold producer source is missing or a symlink: {name}")
        source_files[name] = _file_identity(path)
    return {
        "schema": GOLD_PRODUCER_IDENTITY_SCHEMA,
        "measurement_tool": measurement_tool,
        "git_commit": commit,
        "git_tree": provenance.get("tree"),
        "git_dirty": False,
        "source_files": source_files,
        "source_files_sha256": _canonical_sha256(source_files),
    }


def artifact_binding(
    model_dir: str | os.PathLike,
    *,
    launch_model: str | os.PathLike | None = None,
) -> dict[str, Any]:
    """Bind a live server manifest to the exact mounted model artifact."""
    root = Path(model_dir)
    try:
        resolved_root = root.resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"served artifact path cannot be resolved: {root}") from exc
    if not resolved_root.is_dir():
        raise ValueError(f"served artifact path is not a directory: {resolved_root}")
    if launch_model is not None:
        launch_path = Path(launch_model)
        if not launch_path.is_absolute():
            raise ValueError("serve launch model must be an absolute artifact path")
        try:
            resolved_launch = launch_path.resolve(strict=True)
            same_artifact = os.path.samefile(resolved_root, resolved_launch)
        except OSError as exc:
            raise ValueError(
                f"serve launch model cannot be resolved: {launch_model}"
            ) from exc
        if not same_artifact:
            raise ValueError(
                "--artifact-dir does not resolve to the artifact in the serve argv"
            )
    from prismaquant.shipcard import (
        CARD_FIGURE_FILENAMES, _hash_regular_in_dir_fd, compute_model_sha,
        is_route_census_evidence_file, route_census_evidence_name,
    )

    quant_path = resolved_root / "quant_config.json"
    payload = json.loads(quant_path.read_text(encoding="utf-8"))
    provenance = payload.get("provenance") if isinstance(payload, dict) else None
    inventory = provenance.get("artifact_inventory") if isinstance(
        provenance, dict
    ) else None
    if (
        not isinstance(inventory, dict)
        or inventory.get("schema")
        != "prismaquant.cb_export_artifact_inventory.v1"
        or inventory.get("scope") != "all_regular_files_recursive"
    ):
        raise ValueError("served artifact has no finalized recursive CB inventory")
    file_bytes = inventory.get("file_bytes")
    if not isinstance(file_bytes, dict) or not file_bytes:
        raise ValueError("served artifact inventory has no file ledger")
    # Post-export DOCUMENTATION shares the model_sha exclusion doctrine
    # (prismaquant.shipcard): the README, the card figures, and the shipcard
    # itself are written after the exporter finalizes the inventory, and
    # documenting an artifact must not make it unservable-for-measurement.
    # Exact filenames, not a category — and each is tolerated only when the
    # finalized inventory does NOT list it, so an inventoried file can never
    # dodge its byte check by wearing a documentation name.
    documentation_names = {
        "README.md",
        "shipcard.json",
        *CARD_FIGURE_FILENAMES,
    }
    observed: dict[str, int] = {}
    for path in sorted(resolved_root.rglob("*")):
        if path.is_symlink():
            raise ValueError(
                f"served artifact contains symlink {path.relative_to(resolved_root)}"
            )
        if path.is_file():
            rel = path.relative_to(resolved_root).as_posix()
            if rel in documentation_names and rel not in file_bytes:
                continue
            if rel.endswith(".json") and is_route_census_evidence_file(rel):
                fd = os.open(resolved_root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
                try:
                    size, digest, _ = _hash_regular_in_dir_fd(fd, rel, where=str(resolved_root))
                finally:
                    os.close(fd)
                if rel != route_census_evidence_name(digest):
                    raise ValueError(
                        "served artifact files differ from finalized inventory: "
                        f"census evidence digest differs from filename: {rel}"
                    )
                if rel not in file_bytes:
                    continue
            else:
                size = path.stat().st_size
            observed[rel] = size
    if observed != file_bytes or sum(observed.values()) != inventory.get(
        "export_directory_bytes"
    ):
        raise ValueError("served artifact files differ from finalized inventory")
    owner = _digest_owner()
    canonical = owner["DIRECT_ASCII_STRICT"].encoded(inventory)
    return {
        "schema": "prismaquant.served_artifact_binding/1",
        "resolved_path": str(resolved_root),
        "launch_model": str(launch_model) if launch_model is not None else None,
        "model_sha": compute_model_sha(resolved_root),
        "artifact_inventory_sha256": owner["bytes_sha256hex"](canonical),
        "artifact_bytes": sum(observed.values()),
    }


def checkpoint_guard(
    artifact_dir: str | os.PathLike,
) -> tuple[dict[str, str], tuple[int, int] | None]:
    """Return ``(checkpoint_identity_dict, (dev, ino))`` from one directory snapshot."""
    root = Path(artifact_dir)
    if not root.is_dir():
        return {}, None
    from prismaquant.shipcard import snapshot_checkpoint_identity

    snap = snapshot_checkpoint_identity(
        root.resolve(), require_serving_manifest=False, allow_symlinks=True
    )
    out = {"model_sha": snap["model_sha"]}
    weight_sha = snap.get("weight_content_sha256")
    if isinstance(weight_sha, str) and len(weight_sha) == 64:
        out["weight_content_sha256"] = weight_sha
    manifest = snap.get("manifest_summary")
    manifest_sha = snap.get("manifest_sha256") or (
        manifest.get("manifest_sha256") if isinstance(manifest, Mapping) else None
    )
    if isinstance(manifest_sha, str) and len(manifest_sha) == 64:
        out["tessera_serving_manifest_sha256"] = manifest_sha
    root_id = snap.get("root_identity")
    dev_ino = (
        (int(root_id["device"]), int(root_id["inode"]))
        if isinstance(root_id, Mapping)
        else None
    )
    return out, dev_ino


def checkpoint_identity(artifact_dir: str | os.PathLike) -> dict[str, str]:
    """Bind ``model_sha``, ``weight_content_sha256``, and ``tessera_serving_manifest_sha256``."""
    return checkpoint_guard(artifact_dir)[0]


_FICLONE = 0x40049409


def _stage_file_zero_copy(src: Path, dst: Path) -> None:
    """Clone (reflink) one regular file, else copy it.

    Never a hardlink: linking changes the source inode's ``st_ctime`` and
    ``st_nlink``, which invalidates stat-keyed digest caches over the source
    (TR3's authenticated digest cache) and shares the attested inode with the
    staged view.  Without reflink (ext4 on Spark) staging costs one full copy.
    """
    try:
        with src.open("rb") as src_f, dst.open("wb") as dst_f:
            fcntl.ioctl(dst_f.fileno(), _FICLONE, src_f.fileno())
        return
    except OSError:
        dst.unlink(missing_ok=True)
    shutil.copy2(src, dst)


def _tree_regular_stat_map(root: Path) -> dict[str, tuple[int, int, int, int, int]]:
    stats: dict[str, tuple[int, int, int, int, int]] = {}
    for entry in sorted(root.rglob("*")):
        st = entry.lstat()
        if stat.S_ISREG(st.st_mode):
            rel = entry.relative_to(root).as_posix()
            stats[rel] = (
                int(st.st_dev),
                int(st.st_ino),
                int(st.st_size),
                int(st.st_mtime_ns),
                int(st.st_ctime_ns),
            )
    return stats


@contextmanager
def staged_checkpoint_view(model_path: str | os.PathLike):
    """Stage a private immutable view of a local checkpoint before engine loading.

    Yields ``(load_path, identity_dict, verify_unchanged)``:
    - Resolves Hub-style symlinks into real regular files in a private ``0o700``
      directory (reflink, else copy; never a hardlink, which bumps the source ctime).
    - Computes cryptographic ``checkpoint_identity`` from the staged view so
      vLLM loads the exact staged bytes, defeating swap-and-restore TOCTOU.
    - ``verify_unchanged()`` re-checks both the staged view (every inode/stat +
      identity) and the source directory identity before results are written.
    """
    src_root = Path(model_path)
    if not src_root.is_dir():
        yield str(model_path), {}, lambda: None
        return

    real_src = src_root.resolve(strict=True)
    src_identity_before, src_root_before = checkpoint_guard(real_src)
    try:
        stage_dir = Path(
            tempfile.mkdtemp(prefix=".pq-staged-ckpt-", dir=str(real_src.parent))
        )
    except OSError:
        stage_dir = Path(tempfile.mkdtemp(prefix=".pq-staged-ckpt-"))
    try:
        os.chmod(stage_dir, 0o700)
        for dirpath, dirnames, filenames in os.walk(real_src, followlinks=True):
            dirnames[:] = sorted(
                d for d in dirnames if not d.startswith(".pq-staged-ckpt-")
            )
            cur = Path(dirpath)
            rel_dir = cur.relative_to(real_src)
            dst_dir = stage_dir / rel_dir
            dst_dir.mkdir(parents=True, exist_ok=True)
            for fname in sorted(filenames):
                if fname.startswith("shipcard.json.tmp"):
                    continue
                src_entry = cur / fname
                resolved_file = src_entry.resolve(strict=True)
                st = resolved_file.lstat()
                if not stat.S_ISREG(st.st_mode):
                    continue
                _stage_file_zero_copy(resolved_file, dst_dir / fname)

        staged_identity, staged_root_id = checkpoint_guard(stage_dir)
        if staged_identity != src_identity_before:
            raise RuntimeError(
                "checkpoint changed while staging immutable view before engine load"
            )
        staged_stats_before = _tree_regular_stat_map(stage_dir)

        def verify_unchanged() -> None:
            if _tree_regular_stat_map(stage_dir) != staged_stats_before:
                raise RuntimeError(
                    "candidate checkpoint changed while scoring: staged checkpoint files mutated"
                )
            if checkpoint_guard(stage_dir) != (staged_identity, staged_root_id):
                raise RuntimeError(
                    "candidate checkpoint changed while scoring: staged checkpoint identity drifted"
                )
            if checkpoint_guard(real_src) != (src_identity_before, src_root_before):
                raise RuntimeError("candidate checkpoint changed while scoring")

        yield str(stage_dir), dict(staged_identity), verify_unchanged
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


def gpu_identity() -> dict[str, Any]:
    """Stable GPU UUID, name, driver, and SM without a CUDA context."""
    try:
        out = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=name,uuid,driver_version,compute_cap",
             "--format=csv,noheader"],
            check=True, text=True, timeout=30,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        ).stdout.strip().splitlines()
    except Exception:
        return {
            "gpu_name": None,
            "gpu_uuid": None,
            "driver_version": None,
            "compute_capability": None,
            "gpu_compute_capabilities": [],
            "gpu_count": 0,
        }
    if not out:
        return {
            "gpu_name": None,
            "gpu_uuid": None,
            "driver_version": None,
            "compute_capability": None,
            "gpu_compute_capabilities": [],
            "gpu_count": 0,
        }
    rows = [next(csv.reader([line]), []) for line in out]
    rows = [[field.strip() for field in row] for row in rows]

    def capability(value: str | None) -> list[int] | None:
        match = re.fullmatch(r"([0-9]+)[.]([0-9]+)", str(value or ""))
        if match is None:
            return None
        return [int(match.group(1)), int(match.group(2))]

    capabilities = [
        capability(row[3] if len(row) > 3 else None) for row in rows
    ]
    first = rows[0]
    return {
        "gpu_name": first[0] if first else None,
        "gpu_uuid": first[1] if len(first) > 1 else None,
        "driver_version": first[2] if len(first) > 2 else None,
        "compute_capability": capabilities[0],
        "gpu_compute_capabilities": capabilities,
        "gpu_count": len(out),
    }


# ---------------------------------------------------------------------------
# argv handling
# ---------------------------------------------------------------------------
def elide_argv_paths(argv: Sequence[str]) -> list[str]:
    """Replace every path-like token with `<path>`.

    This is what makes the fingerprint a property of the *stack* rather than of
    the run: arm A and arm B of an A/B name different artifact directories and
    different output files, and must still share a fingerprint, while
    `--enforce-eager`, `--kv-cache-dtype fp8` or a changed image must not.
    """
    out: list[str] = []
    for token in argv:
        if "/" in token or token.startswith("~"):
            out.append(_PATH_PLACEHOLDER)
        else:
            out.append(token)
    return out


def _flag_value(argv: Sequence[str], flag: str) -> str | None:
    for index, token in enumerate(argv):
        if token == flag:
            return argv[index + 1] if index + 1 < len(argv) else ""
        if token.startswith(flag + "="):
            return token.split("=", 1)[1]
    return None


def _serve_model(argv: Sequence[str]) -> str | None:
    explicit = _flag_value(argv, "--model")
    if explicit:
        return explicit
    for index, token in enumerate(argv):
        if token == "serve" and index + 1 < len(argv):
            return argv[index + 1]
    return None


def normalize_performance_argv(argv: Sequence[str]) -> list[str]:
    """Canonical server argv with arm identity and report destinations masked.

    Where a run writes its report changes nothing it measures, so two arms
    that differ only in ``--output`` share one performance stack.
    """
    result: list[str] = []
    serve_index = next((index for index, value in enumerate(argv) if value == "serve"), None)
    model_positional = serve_index + 1 if serve_index is not None else None
    masked_value_flags = {"--model", "--served-model-name", "--output", "--out",
                          "--meta-output", "--gold-record-out", "--report",
                          "--qualify-then-score"}
    index = 0
    while index < len(argv):
        token = str(argv[index])
        if model_positional is not None and index == model_positional:
            result.append(_ARM_MODEL_PLACEHOLDER)
            index += 1
            continue
        matched = next(
            (
                flag
                for flag in masked_value_flags
                if token == flag or token.startswith(flag + "=")
            ),
            None,
        )
        if matched is None:
            result.append(token)
            index += 1
            continue
        if token == matched:
            result.extend([matched, _ARM_MODEL_PLACEHOLDER])
            index += 2
        else:
            result.append(matched + "=" + _ARM_MODEL_PLACEHOLDER)
            index += 1
    return result


def performance_stack_payload(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Release stack identity with candidate/baseline names intentionally absent."""
    listener = manifest.get("listener_binding")
    listener_stack = None
    if isinstance(listener, Mapping):
        listener_stack = {
            "base_url": listener.get("base_url"),
            "launch_host": listener.get("launch_host"),
            "launch_port": listener.get("launch_port"),
        }
    environment = manifest.get("server_process_environment")
    environment_values = environment.get("values") if isinstance(
        environment, Mapping
    ) else None
    return {
        "image": manifest.get("image"),
        # Host boot, container hostname/PID namespace, and process IDs define
        # live sessions, not the matched stack. Same-Spark equality is checked
        # explicitly from boot_id + physical GPU UUID across arms.
        "gpu_name": manifest.get("gpu_name"),
        "gpu_uuid": manifest.get("gpu_uuid"),
        "gpu_count": manifest.get("gpu_count"),
        "driver_version": manifest.get("driver_version"),
        "compute_capability": manifest.get("compute_capability"),
        "gpu_compute_capabilities": manifest.get(
            "gpu_compute_capabilities"
        ),
        "package_versions": manifest.get("package_versions"),
        "vllm_compilation_provenance": manifest.get(
            "vllm_compilation_provenance"
        ),
        # Two keys left this payload when that lane retired 2026-09-02
        # (Gridbook, archive/gridbook_lane_2026-09-02/); a
        # manifest written before that date therefore no longer reproduces its
        # recorded performance_stack_fingerprint.
        "resident_extensions": manifest.get("resident_extensions"),
        "residency_readable": manifest.get("residency_readable"),
        "normalized_serve_argv": manifest.get("normalized_performance_argv"),
        "server_environment": environment_values,
        "listener": listener_stack,
    }


def performance_stack_fingerprint(manifest: Mapping[str, Any]) -> str:
    return _canonical_sha256(performance_stack_payload(manifest))


def _canonical_base_url(value: str) -> tuple[str, str, int]:
    parsed = urlsplit(value)
    if (
        parsed.scheme not in {"http", "https"}
        or parsed.username is not None
        or parsed.password is not None
        or parsed.hostname is None
        or parsed.query
        or parsed.fragment
        or parsed.path not in {"", "/"}
    ):
        raise ValueError("base URL must be an origin-only http(s) URL without credentials")
    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError as exc:
        raise ValueError("base URL has an invalid port") from exc
    host = parsed.hostname.lower()
    display_host = f"[{host}]" if ":" in host else host
    default_port = 443 if parsed.scheme == "https" else 80
    netloc = display_host if port == default_port else f"{display_host}:{port}"
    return urlunsplit((parsed.scheme, netloc, "", "", "")), host, port


def _models_endpoint_url(value: str) -> str:
    """Canonical ``/v1/models`` URL for an origin or OpenAI base URL."""
    parsed = urlsplit(value)
    if parsed.path.rstrip("/") not in {"", "/v1", "/v1/models"}:
        raise ValueError("models binding URL must be an origin, /v1, or /v1/models")
    origin = urlunsplit((parsed.scheme, parsed.netloc, "", parsed.query, parsed.fragment))
    canonical_origin, _host, _port = _canonical_base_url(origin)
    return canonical_origin + "/v1/models"


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"models response repeats JSON key {key!r}")
        result[key] = value
    return result


def models_endpoint_binding_from_bytes(
    raw: bytes,
    *,
    request_url: str,
    expected_served_model: str,
) -> dict[str, Any]:
    """Bind the exact model-list bytes returned by one live server session."""
    if not isinstance(raw, bytes) or not raw:
        raise ValueError("models endpoint returned an empty response")
    if len(raw) > 16 * 1024 * 1024:
        raise ValueError("models endpoint response exceeds the 16 MiB evidence limit")
    if not isinstance(expected_served_model, str) or not expected_served_model:
        raise ValueError("expected served model must be non-empty")
    try:
        payload = json.loads(
            raw.decode("utf-8", "strict"),
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f"models response contains non-finite number {value}")
            ),
        )
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("models endpoint did not return valid UTF-8 JSON") from exc
    rows = payload.get("data") if isinstance(payload, Mapping) else None
    if (
        not isinstance(payload, Mapping)
        or payload.get("object") != "list"
        or not isinstance(rows, list)
        or len(rows) != 1
        or not isinstance(rows[0], Mapping)
    ):
        raise ValueError("models endpoint must return exactly one model card")
    row = rows[0]
    created = row.get("created")
    root = row.get("root")
    owned_by = row.get("owned_by")
    if (
        row.get("id") != expected_served_model
        or row.get("object") != "model"
        or isinstance(created, bool)
        or not isinstance(created, int)
        or created <= 0
        or not isinstance(root, str)
        or not root
        or not isinstance(owned_by, str)
        or not owned_by
    ):
        raise ValueError(
            "models endpoint card lacks the exact id/object/created/root/owner identity"
        )
    stable_model = {
        "id": expected_served_model,
        "object": "model",
        "owned_by": owned_by,
        "root": root,
        "max_model_len": row.get("max_model_len"),
    }
    canonical_identity = {
        "response_object": "list",
        "model_count": 1,
        "model": stable_model,
    }
    return {
        "schema": MODELS_ENDPOINT_BINDING_SCHEMA,
        "request_url": _models_endpoint_url(request_url),
        "response_sha256": _digest_owner()["bytes_sha256hex"](raw),
        "response_bytes": len(raw),
        "canonical_identity_sha256": _canonical_sha256(canonical_identity),
        **canonical_identity,
    }


def models_endpoint_binding_identity(
    binding: Mapping[str, Any],
) -> dict[str, Any]:
    """Path-independent projection shared by the server and validation client."""
    full_keys = {
        "schema", "request_url", "response_sha256", "response_bytes",
        "canonical_identity_sha256", "response_object", "model_count", "model",
    }
    identity_keys = {
        "schema", "canonical_identity_sha256", "response_object",
        "model_count", "model",
    }
    observed_keys = set(binding) if isinstance(binding, Mapping) else set()
    model = binding.get("model") if isinstance(binding, Mapping) else None
    response_sha = binding.get("response_sha256") if isinstance(
        binding, Mapping
    ) else None
    if (
        not isinstance(binding, Mapping)
        or observed_keys not in (full_keys, identity_keys)
        or binding.get("schema") != MODELS_ENDPOINT_BINDING_SCHEMA
        or binding.get("response_object") != "list"
        or binding.get("model_count") != 1
        or not isinstance(model, Mapping)
        or set(model) != {"id", "object", "owned_by", "root", "max_model_len"}
        or not isinstance(model.get("id"), str)
        or not model.get("id")
        or model.get("object") != "model"
        or not isinstance(model.get("owned_by"), str)
        or not model.get("owned_by")
        or not isinstance(model.get("root"), str)
        or not model.get("root")
        or (
            model.get("max_model_len") is not None
            and (
                isinstance(model.get("max_model_len"), bool)
                or not isinstance(model.get("max_model_len"), int)
                or model.get("max_model_len", 0) <= 0
            )
        )
    ):
        raise ValueError("models endpoint binding is malformed or non-canonical")
    if observed_keys == full_keys and (
        _models_endpoint_url(str(binding.get("request_url", "")))
        != binding.get("request_url")
        or not isinstance(response_sha, str)
        or re.fullmatch(r"[0-9a-f]{64}", response_sha) is None
        or isinstance(binding.get("response_bytes"), bool)
        or not isinstance(binding.get("response_bytes"), int)
        or binding.get("response_bytes", 0) <= 0
    ):
        raise ValueError("models endpoint observation is malformed or non-canonical")
    identity = {
        "response_object": "list",
        "model_count": 1,
        "model": dict(model),
    }
    canonical_sha = binding.get("canonical_identity_sha256")
    if (
        not isinstance(canonical_sha, str)
        or re.fullmatch(r"[0-9a-f]{64}", canonical_sha) is None
        or canonical_sha != _canonical_sha256(identity)
    ):
        raise ValueError("models endpoint canonical identity digest is stale")
    return {
        "schema": MODELS_ENDPOINT_BINDING_SCHEMA,
        "canonical_identity_sha256": canonical_sha,
        **identity,
    }


def _fetch_models_endpoint_bytes(
    base_url: str,
    *,
    timeout: float = 30.0,
) -> tuple[str, bytes]:
    from prismaquant.loopback_http import open_direct_loopback

    request_url = _models_endpoint_url(base_url)
    request = urllib.request.Request(
        request_url,
        method="GET",
        headers={"Accept": "application/json", "Accept-Encoding": "identity"},
    )
    try:
        with open_direct_loopback(request, timeout=timeout) as response:
            if response.status < 200 or response.status >= 300:
                raise ValueError(
                    f"GET {request_url} returned HTTP {response.status}"
                )
            raw = response.read(16 * 1024 * 1024 + 1)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ValueError(f"GET {request_url} failed: {exc}") from exc
    return request_url, raw


def stable_served_model_projection(row: Mapping[str, Any]) -> dict[str, Any]:
    """Project stable `/v1/models` fields, omitting volatile `created`/`permission`."""
    if not isinstance(row, Mapping):
        raise ValueError("models endpoint row must be an object")
    return {
        "id": row.get("id"),
        "object": row.get("object"),
        "owned_by": row.get("owned_by"),
        "root": row.get("root"),
        "parent": row.get("parent"),
        "max_model_len": row.get("max_model_len"),
    }


def _models_endpoint_session_from_bytes(
    raw: bytes,
    *,
    expected_served_model: str,
) -> dict[str, Any]:
    payload = json.loads(raw.decode("utf-8", "strict"))
    row = payload["data"][0]
    projected = stable_served_model_projection(row)
    projected["id"] = expected_served_model
    return projected


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_WILDCARD_HOSTS = frozenset({"0.0.0.0", "::", "*"})


def _norm_host(host: str) -> str:
    """Lowercase; an IPv4-mapped IPv6 address names its IPv4 address."""
    text = host.lower().strip("[]")
    try:
        address = ipaddress.ip_address(text)
    except ValueError:
        return text
    return str(getattr(address, "ipv4_mapped", None) or address)


def _same_host(a: str, b: str) -> bool:
    """One address; ``localhost`` may name either loopback, a literal names its own family."""
    a, b = _norm_host(a), _norm_host(b)
    return a == b or ("localhost" in (a, b) and {a, b} <= _LOOPBACK_HOSTS)


def _reaches(url_host: str, address: str) -> bool:
    """Whether a socket bound to ``address`` accepts a connection to ``url_host``."""
    # An IPv6 wildcard reaches IPv4 only when its IPV6_V6ONLY is 0, which
    # /proc/net/tcp6 does not show; an IPv4 destination needs an IPv4 socket.
    bound = _norm_host(address)
    if bound == "*":
        return True
    if bound in {"::", "0.0.0.0"}:
        return url_host == "localhost" or (":" in url_host) == (bound == "::")
    return _same_host(url_host, bound)


def _host_matches_listener(
    url_host: str,
    *,
    listener_url_host: str | None,
    launch_host: str | None,
    listener_addresses: set[str],
) -> bool:
    u = _norm_host(url_host)
    if listener_url_host is not None and not _same_host(u, listener_url_host):
        return False
    if launch_host is not None:
        if _norm_host(launch_host) in _WILDCARD_HOSTS:
            if listener_url_host is None and u not in _LOOPBACK_HOSTS:
                return False
        if not _reaches(u, launch_host):
            return False
    return not listener_addresses or any(_reaches(u, addr) for addr in listener_addresses)


def listener_origin_matches(base_url: str, listener: Mapping[str, Any]) -> bool:
    """Validate full `(scheme, host, port)` origin of `base_url` against `listener_binding`."""
    if not isinstance(listener, Mapping):
        return False
    try:
        _canon, url_host, url_port = _canonical_base_url(base_url)
        url_scheme = urlsplit(base_url).scheme.lower()
    except ValueError:
        return False
    launch_port = listener.get("launch_port")
    if type(launch_port) is not int or url_port != launch_port:
        return False
    listener_base = listener.get("base_url")
    listener_url_host: str | None = None
    if listener_base is not None:
        if not isinstance(listener_base, str) or not listener_base.strip():
            return False
        try:
            _lcanon, listener_url_host, listener_url_port = _canonical_base_url(listener_base)
            listener_scheme = urlsplit(listener_base).scheme.lower()
        except ValueError:
            return False
        if listener_scheme != url_scheme or listener_url_port != url_port:
            return False
    launch_host = listener.get("launch_host")
    if launch_host is not None and not isinstance(launch_host, str):
        return False
    raw_rows = listener.get("listeners")
    addresses: set[str] = set()
    if isinstance(raw_rows, list):
        for row in raw_rows:
            if isinstance(row, Mapping) and row.get("port") == launch_port:
                addr = row.get("address")
                if isinstance(addr, str) and addr:
                    addresses.add(addr)
    return _host_matches_listener(
        url_host,
        listener_url_host=listener_url_host,
        launch_host=launch_host,
        listener_addresses=addresses,
    )


def _listening_socket_inodes_for_port(port: int, **proc_options) -> set[str] | None:
    try:
        return {row["socket_inode"] for row in _tcp_listen_rows(**proc_options) if row["port"] == port}
    except (OSError, ValueError):
        return None


@contextmanager
def _admitted_procfs(proc_root="/proc", *, mountinfo_path=None, read_mount_id=None):
    from prismaquant.mount_facts import descriptor_mount_id, find_mount, opened_proc_self

    if read_mount_id is None:
        read_mount_id = descriptor_mount_id
    try:
        fd = os.open(proc_root, _CENSUS_DIRECTORY_FLAGS)
    except OSError as exc:
        raise ValueError(f"cannot verify procfs mount at {proc_root}: {exc}") from exc
    try:
        try:
            mount_id = read_mount_id(fd)
        except (OSError, ValueError) as exc:
            raise ValueError(f"cannot verify procfs mount at {proc_root}: {exc}") from exc
        mount = find_mount(proc_root, table=mountinfo_path, mount_id=mount_id,
                           proc_root=proc_root, proc_fd=fd, read_mount_id=read_mount_id) if mount_id else None
        if (mount is None or mount.filesystem != "proc" or mount.root != "/"
                or mount.point != "/" + os.path.abspath(proc_root).lstrip("/")):
            raise ValueError(f"cannot verify procfs mount at {proc_root}")
        if "subset" in mount.options or mount.options.get("hidepid", "0") not in {"0", "off"}:
            raise ValueError(f"procfs visibility is restricted at {proc_root}")
        open_entry = partial(_opened_proc_entry, mount_id=mount_id, read_mount_id=read_mount_id)
        with opened_proc_self(fd, open_entry) as self_pid_fd:
            yield fd, open_entry, self_pid_fd
    finally:
        os.close(fd)


def live_listener_process_tree(listener, *, proc_root="/proc", mountinfo_path=None, read_mount_id=None):
    """Discover listener owners and their descendants in the current PID namespace."""
    with _admitted_procfs(proc_root, mountinfo_path=mountinfo_path, read_mount_id=read_mount_id) as (
        proc_fd, open_entry, self_pid_fd,
    ):
        port = listener["launch_port"]
        tcp_options = dict(self_pid_fd=self_pid_fd, open_entry=open_entry)
        rows = [row for row in _tcp_listen_rows(**tcp_options) if row["port"] == port]
        census = _proc_pids(proc_root=proc_fd, strict=True)
        proc_options = dict(proc_root=proc_root, proc_fd=proc_fd, open_entry=open_entry)
        owners, unreadable = _process_socket_inodes(census, **proc_options)
        if unreadable:
            raise ValueError(f"live listener census contains unreadable descriptors for PIDs {unreadable}")
        live = {row["socket_inode"]: sorted(owners.get(row["socket_inode"], ())) for row in rows}
        recorded = {str(row["socket_inode"]): row.get("pids") for row in listener["listeners"]
                    if row.get("port") == port}
        if not live or not all(live.values()) or live != recorded:
            raise ValueError("live TCP listener owners differ from the serve manifest or are unreadable")
        children = _process_children(census, strict=True, **proc_options)
        if set(_proc_pids(proc_root=proc_fd, strict=True)).difference(census):
            raise ValueError("PID census changed during listener owner discovery")
        if {row["socket_inode"] for row in _tcp_listen_rows(**tcp_options) if row["port"] == port} != live.keys():
            raise ValueError("live TCP listener set changed during owner discovery")
    owner_pids = {pid for group in live.values() for pid in group}
    pids = owner_pids | _walk_process_children(owner_pids, children)
    return {"listeners": rows}, owner_pids, sorted(pids), children


def verify_live_listener_session(
    manifest: Mapping[str, Any],
    *,
    base_url: str,
    require_complete_listener_set: bool = False,
) -> str | None:
    """Verify `serve_session_id`, full listener origin, and live server session without `/proc/*/fd`."""
    session_id = manifest.get("serve_session_id")
    if not isinstance(session_id, str) or re.fullmatch(r"[0-9a-f]{64}", session_id) is None:
        return "serve_manifest.json lacks a valid 64-hex serve_session_id"
    try:
        expected_session = serve_session_fingerprint(manifest)
    except Exception as exc:
        return f"serve_manifest.json serve_session_id cannot be replayed: {exc}"
    if session_id != expected_session:
        return "serve_manifest.json serve_session_id disagrees with its recorded processes/listener"
    listener = manifest.get("listener_binding")
    if not isinstance(listener, Mapping) or not listener_origin_matches(base_url, listener):
        return f"{base_url} origin does not match serve_manifest.json listener_binding"

    # Re-verify the live server from this boot and PID namespace: the recorded
    # PIDs still carry their identities and still own the listening socket
    # inode in /proc/net/tcp{,6} (never /proc/*/fd).  Anything this process
    # cannot observe is a refusal, never a pass: run the scorer where the
    # server's PIDs are visible (inside the serving container).
    recorded_host = manifest.get("host_identity")
    recorded_boot = recorded_host.get("boot_id") if isinstance(recorded_host, Mapping) else None
    current_boot = _host_boot_id() if require_complete_listener_set else host_identity().get("boot_id")
    if not isinstance(recorded_boot, str) or not recorded_boot or recorded_boot != current_boot:
        return "live server session is unverifiable: serve_manifest.json boot_id differs from this host's"
    processes = manifest.get("processes")
    if not isinstance(processes, list) or not processes or not all(
            isinstance(row, Mapping) and type(row.get("pid")) is int and row["pid"] > 0
            for row in processes):
        return "serve_manifest.json processes carry malformed PID entries"
    pids = [row["pid"] for row in processes]
    launch_port = listener.get("launch_port")
    if require_complete_listener_set:
        try:
            with _admitted_procfs() as (proc_fd, open_entry, self_pid_fd):
                cur_pid_ns = _proc_pid_namespace(self_pid_fd, open_entry)
                live_processes = process_identities(pids, boot_id=current_boot, proc_fd=proc_fd, open_entry=open_entry)
                live_inodes = _listening_socket_inodes_for_port(
                    launch_port, self_pid_fd=self_pid_fd, open_entry=open_entry,
                )
        except (OSError, ValueError) as exc:
            return f"live server session cannot verify process identity: {exc}"
    else:
        cur_pid_ns = _readlink("/proc/self/ns/pid")
        live_processes = process_identities(pids, boot_id=current_boot)
        live_inodes = _listening_socket_inodes_for_port(launch_port)
    if not cur_pid_ns or {row.get("pid_namespace") for row in processes} != {cur_pid_ns}:
        return ("live server session is unverifiable: serve_manifest.json PID namespace "
                "differs from this process's; run the scorer inside the serving container")
    live_by_pid = {row["pid"]: row.get("identity_sha256") for row in live_processes if isinstance(row, Mapping)}
    for row in processes:
        observed = live_by_pid.get(row["pid"])
        if observed is None or observed != row.get("identity_sha256"):
            return (
                f"live server PID {row['pid']} identity changed since serve_manifest.json "
                "(server restarted or replaced)"
            )
    recorded_inodes = {
        str(lrow["socket_inode"])
        for lrow in (listener.get("listeners") or [])
        if isinstance(lrow, Mapping)
        and lrow.get("port") == launch_port
        and lrow.get("socket_inode") is not None
    }
    if not recorded_inodes:
        return "serve_manifest.json listener_binding records no listening socket inode"
    if live_inodes is None:
        return "live server session is unverifiable: a required TCP table is unreadable or incomplete"
    if not live_inodes & recorded_inodes:
        return f"recorded TCP listener socket on port {launch_port} is no longer bound"
    if require_complete_listener_set and live_inodes != recorded_inodes:
        return f"live TCP listener set on port {launch_port} differs from the serve manifest"
    return None


def query_models_endpoint_binding(
    base_url: str,
    *,
    expected_served_model: str,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Read and bind the exact `/v1/models` response from a live endpoint."""
    request_url, raw = _fetch_models_endpoint_bytes(base_url, timeout=timeout)
    return models_endpoint_binding_from_bytes(
        raw,
        request_url=request_url,
        expected_served_model=expected_served_model,
    )


def listener_binding(
    launch_argv: Sequence[str],
    listeners: Mapping[str, Any],
    *,
    base_url: str | None,
) -> dict[str, Any] | None:
    if base_url is None:
        return None
    canonical_url, url_host, url_port = _canonical_base_url(base_url)
    launch_host = _flag_value(launch_argv, "--host") or "0.0.0.0"
    raw_port = _flag_value(launch_argv, "--port") or "8000"
    try:
        launch_port = int(raw_port)
    except ValueError as exc:
        raise ValueError("serve argv --port is not an integer") from exc
    if not 0 < launch_port <= 65535 or url_port != launch_port:
        raise ValueError("base URL port does not equal the server launch/listener port")
    rows = listeners.get("listeners") if isinstance(listeners, Mapping) else None
    if not isinstance(rows, list):
        raise ValueError("server TCP listener census is unavailable")
    matching = [
        row
        for row in rows
        if isinstance(row, Mapping) and row.get("port") == launch_port
    ]
    if not matching:
        raise ValueError("no inspected server process owns the declared TCP listener")
    addresses = {_norm_host(str(row.get("address"))) for row in matching}
    if not (addresses & _WILDCARD_HOSTS) and not any(
            _same_host(launch_host, addr) for addr in addresses):
        raise ValueError("actual server listener address differs from --host")
    if _norm_host(url_host) not in _LOOPBACK_HOSTS:
        raise ValueError("release benchmark base URL must target the local server")
    return {
        "schema": "prismaquant.server_listener_binding/1",
        "base_url": canonical_url,
        "launch_host": launch_host,
        "launch_port": launch_port,
        "listeners": matching,
    }


def require_process_filesystem_view(pids, *, proc=None):
    """Require every serving process to resolve paths in the validator's filesystem view."""
    from prismaquant.mount_facts import descriptor_mount_id

    flags = os.O_PATH | os.O_DIRECTORY
    with (_admitted_procfs() if proc is None else nullcontext(proc)) as (proc_fd, open_entry, self_pid_fd):
        with open_entry("ns", _CENSUS_DIRECTORY_FLAGS, dir_fd=self_pid_fd) as ns_fd:
            local_ns = os.stat("mnt", dir_fd=ns_fd)
        with _opened_proc_entry("root", flags, dir_fd=self_pid_fd) as local_fd:
            local_root = os.fstat(local_fd)
            local_mount = descriptor_mount_id(local_fd)
        if not local_mount:
            raise ValueError("local filesystem root mount ID is unavailable")
        for pid in pids:
            with open_entry(str(pid), _CENSUS_DIRECTORY_FLAGS, dir_fd=proc_fd) as pid_fd:
                try:
                    with open_entry("ns", _CENSUS_DIRECTORY_FLAGS, dir_fd=pid_fd) as ns_fd:
                        remote_ns = os.stat("mnt", dir_fd=ns_fd)
                except (OSError, ValueError) as exc:
                    raise ValueError(f"cannot read mount namespace for serving PID {pid}: {exc}") from exc
                if not os.path.samestat(local_ns, remote_ns):
                    raise ValueError(f"mount namespace differs for serving PID {pid}")
                try:
                    with _opened_proc_entry("root", flags, dir_fd=pid_fd) as remote_fd:
                        remote_root = os.fstat(remote_fd)
                        remote_mount = descriptor_mount_id(remote_fd)
                except (OSError, ValueError) as exc:
                    raise ValueError(f"cannot read filesystem root for serving PID {pid}: {exc}") from exc
                if not remote_mount:
                    raise ValueError(f"filesystem root mount ID is unavailable for serving PID {pid}")
                if not os.path.samestat(local_root, remote_root) or local_mount != remote_mount:
                    raise ValueError(f"filesystem root differs for serving PID {pid}")


def verify_live_checkpoint_load(manifest, *, base_url, model_name, model_dir, checkpoint_snapshot):
    """Read the pre-load binding from the processes that serve this endpoint."""
    from prismaquant.checkpoint_identity import (
        CHECKPOINT_LOAD_ENV, FORBIDDEN_LOAD_ENV_VARS, LOCAL_EXECUTOR_FLAG,
        check_load_environment, check_serve_flags, checkpoint_identity_from_snapshot,
    )
    from prismaquant.shipcard import load_view_stat_sha256, open_checkpoint_snapshot

    if not isinstance(manifest, Mapping) or manifest.get("schema") != MANIFEST_SCHEMA:
        raise ValueError("invalid serve manifest")
    if manifest.get("served_model_name") != model_name:
        raise ValueError("serve manifest names a different served model")
    session_error = verify_live_listener_session(manifest, base_url=base_url, require_complete_listener_set=True)
    if session_error is not None:
        raise ValueError(session_error)
    listeners, owners, pids, children = live_listener_process_tree(manifest["listener_binding"])
    if pids != sorted(row["pid"] for row in manifest["processes"]):
        raise ValueError("live vLLM serving process set differs from the serve manifest")
    settings = set()
    commands = {}
    with _admitted_procfs() as proc:
        proc_fd, open_entry, _ = proc
        require_process_filesystem_view(pids, proc=proc)
        for pid in pids:
            with open_entry(str(pid), _CENSUS_DIRECTORY_FLAGS, dir_fd=proc_fd) as pid_fd:
                environment = _decode_environment(_read_proc_file("environ", pid_fd, open_entry))
                if environment is None:
                    raise ValueError(f"cannot parse environment for serving PID {pid}")
                check_load_environment(environment)
                settings.add(tuple(environment.get(name) for name in (CHECKPOINT_LOAD_ENV, *FORBIDDEN_LOAD_ENV_VARS)))
                command = vllm_serve_argv(_decode_cmdline(_read_proc_file("cmdline", pid_fd, open_entry)))
                if command is not None:
                    commands[pid] = command
    raw = settings.pop()[0] if len(settings) == 1 else None
    if raw is None:
        raise ValueError("serve has no engine-load checkpoint binding; use python -m prismaquant.serve_checkpoint")
    binding = json.loads(raw)
    if not isinstance(binding, dict) or not isinstance(binding.get("load_view_root"), str):
        raise ValueError("serve has no verified load view")
    identity = checkpoint_identity_from_snapshot(checkpoint_snapshot)
    if (binding.get("checkpoint_identity") != identity
            or binding.get("load_content_sha256") != checkpoint_snapshot["load_content_sha256"]
            or binding.get("source_stat_sha256") != checkpoint_snapshot["load_stat_sha256"]()):
        raise ValueError("live engine-load checkpoint identity or file stats differ from the artifact")
    view_root = Path(binding["load_view_root"])
    argv = binding.get("vllm_argv")
    if (not isinstance(argv, list) or not all(isinstance(arg, str) for arg in argv)
            or argv[:3] != ["vllm", "serve", str(view_root)]):
        raise ValueError("engine-load binding has no verified vLLM serve argv")
    if LOCAL_EXECUTOR_FLAG not in check_serve_flags(argv[3:]):
        raise ValueError("engine-load binding has no explicit local executor backend")
    if list(commands.values()) != [argv]:
        raise ValueError("live vLLM serve argv differs from the engine-load binding")
    api_pid = next(iter(commands))
    listener_binding(argv, listeners, base_url=base_url)
    if not owners <= {api_pid, *_walk_process_children([api_pid], children)}:
        raise ValueError("live vLLM serve command differs from the listener process tree")
    view_identity = binding.get("load_view_dir_identity")
    view_stats = load_view_stat_sha256(view_root, view_identity)
    if view_stats != binding.get("stat_sha256"):
        raise ValueError("live load view file stats differ from the engine-load binding")
    with open_checkpoint_snapshot(view_root, verify_weight_content=True) as live_view:
        if (checkpoint_identity_from_snapshot(live_view) != identity
                or live_view["load_content_sha256"] != checkpoint_snapshot["load_content_sha256"]):
            raise ValueError("live load view content differs from the artifact")
        live_view["load_stat_sha256"]()
        if load_view_stat_sha256(view_root, view_identity) != view_stats:
            raise ValueError("live load view file stats differ from the engine-load binding")
    if "checkpoint_identity" in manifest and manifest["checkpoint_identity"] != identity:
        raise ValueError("serve manifest checkpoint identity differs from the live engine-load binding")
    live = query_models_endpoint_binding(base_url, expected_served_model=model_name)
    live_identity = models_endpoint_binding_identity(live)
    live_root = Path(live_identity["model"]["root"])
    if live_root != view_root:
        try:
            if load_view_stat_sha256(live_root, view_identity) != view_stats:
                raise ValueError("file stats differ")
        except (OSError, ValueError) as exc:
            raise ValueError(f"live /v1/models root differs from the verified load view: {exc}") from exc
    if live_identity != models_endpoint_binding_identity(manifest.get("models_endpoint_binding")):
        raise ValueError("live /v1/models binding differs from the serve manifest")
    require_process_filesystem_view(pids)
    return identity


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------
def collect_manifest(
    *,
    pids: Sequence[int] | None = None,
    launch_argv: Sequence[str] | None = None,
    image: str | None = None,
    source: str = "server",
    extra: Mapping[str, Any] | None = None,
    artifact_dir: str | os.PathLike | None = None,
    source_checkpoint: str | os.PathLike | None = None,
    base_url: str | None = None,
    attestation_phase: str = "snapshot",
    server_environment_names: Sequence[str] = SERVER_ENV_ALLOWLIST,
    vllm_pin_attestation: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the manifest for a live serving (or measuring) process."""
    if attestation_phase not in {"snapshot", "pre", "post"}:
        raise ValueError("attestation_phase must be snapshot, pre, or post")
    if source_checkpoint is not None and (artifact_dir is not None or base_url is None or source != "server"):
        raise ValueError("--source-checkpoint requires a live server and --base-url")
    verify_server = source == "server"
    with (_admitted_procfs() if verify_server else nullcontext()) as proc:
        if proc is not None:
            proc_fd, open_entry, self_pid_fd = proc
            discovered = find_server_pids(proc_fd=proc_fd, open_entry=open_entry)
            if pids is not None and sorted(set(pids)) != discovered:
                raise ValueError("server attestation must inspect the complete auto-discovered vLLM process set")
            pids = discovered
        elif pids is None:
            pids = find_server_pids()
        pids = sorted(set(pids))
        if not pids:
            if source == "server":
                raise ValueError("no live vLLM server processes were found")
            pids = [os.getpid()]
        if proc is not None:
            host = host_identity(self_pid_fd=self_pid_fd, open_entry=open_entry)
            environment_bytes = {}
            processes = process_identities(pids, boot_id=host.get("boot_id"), proc_fd=proc_fd,
                                           open_entry=open_entry, environment_bytes=environment_bytes)
            process_environment = server_environment_snapshot(
                pids, names=server_environment_names, environment_bytes=environment_bytes,
            )
            del environment_bytes
            listener_census = process_tcp_listeners(
                pids, proc_fd=proc_fd, self_pid_fd=self_pid_fd, open_entry=open_entry,
            )
        else:
            host = host_identity()
            processes = process_identities(pids, boot_id=host.get("boot_id"))
            process_environment = server_environment_snapshot(pids, names=server_environment_names)
            listener_census = process_tcp_listeners(pids)

    if launch_argv is None or verify_server:
        candidates = [row["argv"] for row in processes]
        argv = next((candidate for candidate in candidates if (
            vllm_serve_argv(candidate) if source_checkpoint is not None else "serve" in candidate
        )), candidates[0])
        if verify_server and (not argv or (launch_argv is not None and list(launch_argv) != argv)):
            raise ValueError("launch argv differs from the live server process or is unavailable")
        launch_argv = argv or sys.argv
    launch_argv = list(launch_argv)
    launch_model = _serve_model(launch_argv)

    enforce_eager = "--enforce-eager" in launch_argv or (
        "--enforce_eager" in launch_argv)
    extensions, readable_pids, unreadable_pids = residency_scan(pids)
    bound_listener = listener_binding(
        launch_argv, listener_census, base_url=base_url
    )
    endpoint_models = None
    endpoint_session = None
    if base_url is not None:
        expected_served = str(_flag_value(launch_argv, "--served-model-name") or "")
        request_url, raw_models = _fetch_models_endpoint_bytes(base_url)
        bound_models = models_endpoint_binding_from_bytes(
            raw_models,
            request_url=request_url,
            expected_served_model=expected_served,
        )
        endpoint_models = models_endpoint_binding_identity(bound_models)
        endpoint_session = _models_endpoint_session_from_bytes(
            raw_models,
            expected_served_model=expected_served,
        )
    gpu = gpu_identity()
    installed_packages = package_versions()
    if vllm_pin_attestation is not None and "vllm" not in installed_packages:
        raise ValueError(
            "a strict vLLM runtime pin was supplied but vLLM is not installed"
        )
    vllm_compilation = None
    if vllm_pin_attestation is not None:
        vllm_compilation = vllm_compilation_provenance(
            vllm_pin_attestation
        )
    manifest: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "created": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "attestation_phase": attestation_phase,
        "source": source,
        "hostname": host["hostname"],
        "host_identity": host,
        "image": image or os.environ.get("PQ_SERVE_IMAGE"),
        "model": launch_model,
        "served_model_name": _flag_value(launch_argv, "--served-model-name"),
        "launch_argv": launch_argv,
        "launch_flags": elide_argv_paths(launch_argv),
        "normalized_performance_argv": normalize_performance_argv(launch_argv),
        "enforce_eager": bool(enforce_eager),
        "quantization": _flag_value(launch_argv, "--quantization"),
        "kv_cache_dtype": _flag_value(launch_argv, "--kv-cache-dtype"),
        "speculative_config": _flag_value(launch_argv, "--speculative-config"),
        "package_versions": installed_packages,
        "resident_extensions": extensions,
        # Expected-vs-found per pinned native-extension row (PrismaQuant
        # #142): which libraries the pinned runtime was expected to load, and
        # which of them the scan found, plus what an absent one means.  Only
        # the basenames the scan found move the fingerprint; this block is
        # their deterministic projection and is excluded from it (see
        # `_FINGERPRINT_EXCLUDED`), so old and new manifests stay comparable.
        "native_extension_status": native_extension_status(extensions),
        "native_library_status": native_library_status(extensions),
        # False whenever any inspected process's address space could not be
        # read (the host-side-of-a-container case): an unverified scan must not
        # fingerprint the same as a verified "nothing resident".
        "residency_readable": bool(readable_pids) and not unreadable_pids,
        "processes": processes,
        "server_process_environment": process_environment,
        # Compatibility field for existing endpoint/gold readers. Its source
        # is now the actual server processes rather than docker-exec.
        "pq_env": process_environment.get("values") or {},
        "listener_census": listener_census,
        "listener_binding": bound_listener,
        "models_endpoint_binding": endpoint_models,
    }
    if endpoint_session is not None:
        manifest["models_endpoint_session"] = endpoint_session
    if vllm_compilation is not None:
        manifest["vllm_compilation_provenance"] = vllm_compilation
    manifest.update(gpu)
    process_hashes = [row.get("identity_sha256") for row in processes]
    manifest["serve_session_id"] = (
        serve_session_fingerprint(manifest) if all(isinstance(value, str) for value in process_hashes) else None
    )
    if source_checkpoint is not None:
        from prismaquant.shipcard import open_checkpoint_snapshot

        from prismaquant.checkpoint_identity import ENGINE_LOAD_BINDING

        with open_checkpoint_snapshot(source_checkpoint, verify_weight_content=True) as snapshot:
            manifest["checkpoint_identity"] = verify_live_checkpoint_load(
                manifest, base_url=base_url, model_name=expected_served,
                model_dir=source_checkpoint, checkpoint_snapshot=snapshot,
            )
        manifest["checkpoint_identity_source"] = ENGINE_LOAD_BINDING
    elif artifact_dir is not None:
        if source == "server" and base_url is not None:
            require_process_filesystem_view(pids)
        resolved_artifact = Path(artifact_dir).resolve(strict=True)
        if not resolved_artifact.is_dir():
            raise ValueError(f"--artifact-dir is not a directory: {artifact_dir}")
        if launch_model is not None:
            launch_path = Path(launch_model)
            if not launch_path.is_absolute():
                raise ValueError("serve launch model must be an absolute artifact path")
            try:
                resolved_launch = launch_path.resolve(strict=True)
                same_artifact = os.path.samefile(resolved_artifact, resolved_launch)
            except OSError as exc:
                raise ValueError(
                    f"serve launch model cannot be resolved: {launch_model}"
                ) from exc
            if not same_artifact:
                raise ValueError(
                    "--artifact-dir does not resolve to the artifact in the serve argv"
                )
        if (resolved_artifact / "quant_config.json").is_file():
            manifest["artifact_binding"] = artifact_binding(
                resolved_artifact, launch_model=launch_model
            )
        cid = checkpoint_identity(resolved_artifact)
        if cid:
            manifest["checkpoint_identity"] = cid
    elif isinstance(launch_model, str) and launch_model and Path(launch_model).is_dir():
        if source == "server" and base_url is not None:
            require_process_filesystem_view(pids)
        try:
            cid = checkpoint_identity(launch_model)
        except ModuleNotFoundError:
            cid = {}
        if cid:
            manifest["checkpoint_identity"] = cid
    if extra:
        annotations = dict(extra)
        if any(
            not isinstance(key, str)
            or not key
            or key.startswith("_")
            or key in manifest
            or key in _IN_PROCESS_OBSERVED_FIELDS
            for key in annotations
        ):
            raise ValueError(
                "extra annotations must use unique non-reserved public keys"
            )
        manifest.update(annotations)
    manifest["performance_stack_fingerprint"] = performance_stack_fingerprint(
        manifest
    )
    manifest["serve_fingerprint"] = fingerprint(manifest)
    return manifest


def fingerprint_payload(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """The manifest reduced to what defines the numeric stack."""
    return {
        key: value for key, value in manifest.items()
        if key not in _FINGERPRINT_EXCLUDED
    }


def fingerprint(manifest: Mapping[str, Any]) -> str:
    payload = fingerprint_payload(manifest)
    owner = _digest_owner()
    return owner["bytes_sha256hex"](owner["DIRECT_ASCII_LAX_DEFAULT_STR"].encoded(payload))


def manifest_differences(
    left: Mapping[str, Any] | None,
    right: Mapping[str, Any] | None,
) -> list[str]:
    """Fingerprint-relevant keys on which two manifests disagree."""
    if not left or not right:
        return []
    a, b = fingerprint_payload(left), fingerprint_payload(right)
    return sorted(
        key for key in set(a) | set(b) if a.get(key) != b.get(key)
    )


def self_manifest(
    *,
    image: str | None = None,
    extra: Mapping[str, Any] | None = None,
    artifact_dir: str | os.PathLike | None = None,
    require_engine_descendant: bool = False,
) -> dict[str, Any]:
    """Manifest of this process and its complete descendant process tree.

    `tools/measure_vllm_full_kl.py` and `tools/measure_vllm_wikitext_ppl.py`
    construct their own `LLM`.  On vLLM v1 the Python process is the front end
    and a spawned EngineCore holds the kernels, so both address spaces are
    required for authoritative residency/environment evidence. Membership is
    ancestry-only, excluding unrelated vLLM processes in the same container.

    Set ``require_engine_descendant`` for release measurements that must prove
    a descendant whose argv identifies EngineCore/a vLLM engine was alive.
    """
    if not isinstance(require_engine_descendant, bool):
        raise TypeError("require_engine_descendant must be a bool")
    parent_pid = os.getpid()
    descendants = descendant_process_pids(parent_pid)
    engine_descendants = [
        pid
        for pid in descendants
        if argv_identifies_vllm_engine(_read_cmdline(pid))
    ]
    if require_engine_descendant and not engine_descendants:
        raise ValueError(
            "in-process serve manifest found no live EngineCore/VLLM engine "
            "descendant of the measurement process"
        )

    manifest = collect_manifest(
        pids=[parent_pid, *descendants],
        launch_argv=list(sys.argv),
        image=image,
        source="in_process",
        extra=extra,
        artifact_dir=artifact_dir,
    )
    manifest["measurement_parent_pid"] = parent_pid
    manifest["engine_descendant_pids"] = engine_descendants
    # An in-process caller could also cross-check an expected serving-runtime
    # distribution pin here; the only such pin was the Gridbook lane's, and
    # that lane retired 2026-09-02 -- archive/gridbook_lane_2026-09-02/.
    # Keep the invariant explicit if the fingerprint projection evolves. Live
    # PIDs are excluded today; the full process identities bind the session.
    manifest["serve_fingerprint"] = fingerprint(manifest)
    return manifest


def load_manifest(path: str | os.PathLike) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def find_manifest(model_dir: str | os.PathLike | None) -> Path | None:
    if not model_dir:
        return None
    candidate = Path(model_dir) / MANIFEST_FILENAME
    return candidate if candidate.is_file() else None


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _publish_external_serve_manifest(out: Path, source: Path, payload: bytes) -> None:
    from prismaquant.cost_stage_checkpoint import publish_new_bytes
    from prismaquant.io_buffers import open_nofollow_directory

    def refuse_unreadable_directory(error):
        raise error

    source_directories = set()
    source_fd = open_nofollow_directory(source)
    try:
        for _, _, _, fd in os.fwalk(".", dir_fd=source_fd, onerror=refuse_unreadable_directory):
            info = os.fstat(fd)
            source_directories.add((info.st_dev, info.st_ino))
    finally:
        os.close(source_fd)

    def refuse_checkpoint_directory(fd):
        info = os.fstat(fd)
        if (info.st_dev, info.st_ino) in source_directories:
            raise ValueError("--out must be outside the source checkpoint directory")

    parent_fd = open_nofollow_directory(out.parent, create=True, check=refuse_checkpoint_directory)
    try:
        if not publish_new_bytes(out, payload, parent_fd=parent_fd):
            raise ValueError(f"--out already exists: {out}")
    finally:
        os.close(parent_fd)


def _cmd_write(args: argparse.Namespace) -> int:
    if args.pid is not None:
        raise ValueError(
            "--pid is not permitted for server attestations; inspect the complete vLLM process set"
        )
    # The DSv4 release container deliberately has no installed PrismaQuant.
    # When an exact transported root is present, prove the lazy shipcard import
    # used by artifact_binding resolves to that snapshot before inspecting or
    # writing any serving evidence. The outer launcher separately re-hashes the
    # complete snapshot closure immediately before this command.
    transported_root = os.environ.get("PQ_RUNTIME_PRISMAQUANT_ROOT")
    if transported_root is not None:
        root = Path(transported_root)
        if not root.is_absolute() or root.is_symlink():
            raise ValueError(
                "transported PrismaQuant root must be absolute and non-symlink"
            )
        root = root.resolve(strict=True)
        module = importlib.import_module("prismaquant.shipcard")
        module_file = getattr(module, "__file__", None)
        expected = (root / "prismaquant" / "shipcard.py").resolve(strict=True)
        if not isinstance(module_file, str) or Path(module_file).resolve(
            strict=True
        ) != expected:
            raise ValueError(
                "serve fingerprint shipcard import escapes the reviewed snapshot"
            )
    # The RTX4090 FP8-CB environment profile, its strict artifact/content
    # receipt replay, and the paired DSpark runtime-evidence closure all lived
    # here; they belonged to the Gridbook lane, which retired 2026-09-02 (see
    # archive/gridbook_lane_2026-09-02/). What survives is lane-independent: an
    # optional exact vLLM runtime pin, which the profile used to gate but which
    # binds the vanilla-vLLM install on its own.
    vllm_pin_attestation = None
    if args.vllm_runtime_pin is not None:
        pin_path = Path(args.vllm_runtime_pin)
        if (
            not pin_path.is_absolute()
            or not pin_path.is_file()
            or pin_path.is_symlink()
        ):
            raise ValueError(
                "strict vLLM runtime pin must be one absolute ordinary file"
            )
        try:
            vllm_pin_attestation = _normalized_vllm_runtime_pin(
                json.loads(pin_path.read_text(encoding="utf-8"))
            )
        except Exception as exc:
            raise ValueError(
                "strict vLLM runtime pin is unreadable or invalid"
            ) from exc
    out = Path(args.out)
    source = None
    if args.source_checkpoint is not None:
        source = Path(args.source_checkpoint).resolve(strict=True)
        if out.resolve().is_relative_to(source):
            raise ValueError("--out must be outside the source checkpoint directory")
    manifest = collect_manifest(
        pids=None,
        image=args.image,
        artifact_dir=args.artifact_dir,
        source_checkpoint=args.source_checkpoint,
        base_url=args.base_url,
        attestation_phase=args.attestation_phase,
        vllm_pin_attestation=vllm_pin_attestation,
    )
    payload = json.dumps(manifest, indent=2, default=str) + "\n"
    if source is not None:
        _publish_external_serve_manifest(out.absolute(), source, payload.encode())
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(payload)
    print(f"[serve-manifest] {out} fingerprint="
          f"{manifest['serve_fingerprint'][:16]} "
          f"extensions={manifest['resident_extensions']}")
    if not manifest["residency_readable"]:
        print("[serve-manifest] WARN could not read every inspected process's "
              "/proc/<pid>/maps — the extension list is INCOMPLETE. Run this "
              "inside the serving container (docker exec), not on the host: "
              "an unreadable scan is not evidence that nothing is resident.")
    return 0


def _cmd_show(args: argparse.Namespace) -> int:
    manifest = load_manifest(args.manifest)
    print(json.dumps(manifest, indent=2, default=str))
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    from prismaquant.validate_quantized_model import main as validate

    return int(validate(args.validate_args, verify_checkpoint=verify_live_checkpoint_load))


def main(argv: list[str] | None = None) -> int:
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    if raw_argv and raw_argv[0] == "validate":
        from prismaquant.validate_quantized_model import main as validate

        return int(validate(raw_argv[1:], verify_checkpoint=verify_live_checkpoint_load))
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    p_write = sub.add_parser(
        "write", help="write serve_manifest.json for the live server")
    p_write.add_argument("--out", required=True)
    p_write.add_argument("--image", default=None,
                         help="container image tag the server runs in")
    p_write.add_argument("--pid", type=int, default=None,
                         help="retained argument; refuses partial server attestation. "
                              "Omit to discover all server and engine processes")
    checkpoint = p_write.add_mutually_exclusive_group()
    checkpoint.add_argument(
        "--artifact-dir",
        default=None,
        help="exact mounted artifact served by this process",
    )
    checkpoint.add_argument("--source-checkpoint", help="source checkpoint to verify against the live load view")
    p_write.add_argument(
        "--base-url",
        default=None,
        help="local benchmark origin bound to the actual server listener",
    )
    p_write.add_argument(
        "--attestation-phase",
        choices=("snapshot", "pre", "post"),
        default="snapshot",
        help="chronology role for this immutable server snapshot",
    )
    # The lane-specific options (--dspark-runtime-evidence,
    # --server-environment-profile, --artifact-content-receipt,
    # --rtx4090-runtime-contract) and the rtx4090-artifact-preflight
    # subcommand went with the Gridbook lane, retired 2026-09-02; see
    # archive/gridbook_lane_2026-09-02/.
    p_write.add_argument(
        "--vllm-runtime-pin",
        default=None,
        help=(
            "closed official-VCS vLLM pin; binds the installed vanilla-vLLM "
            "distribution to one exact commit and RECORD"
        ),
    )
    p_write.set_defaults(func=_cmd_write)

    p_show = sub.add_parser("show", help="pretty-print a manifest")
    p_show.add_argument("manifest")
    p_show.set_defaults(func=_cmd_show)

    p_validate = sub.add_parser(
        "validate", add_help=False,
        help="run ship_gate validation bound to the live server checkpoint",
    )
    p_validate.add_argument("validate_args", nargs=argparse.REMAINDER)
    p_validate.set_defaults(func=_cmd_validate)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
