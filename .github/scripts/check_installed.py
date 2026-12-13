#!/usr/bin/env python3
"""Post-install gate: exercise the wheel from site-packages, not the checkout.

Run this from a directory that is NOT the repo root, so `import prismaquant`
cannot resolve to the source tree. It asserts the install is genuinely
non-editable and then does the one thing an import smoke test does not: reads
the runtime JSON specs back out of site-packages, which is where a
package-data regression actually shows up. It also requires the Rust engines
of a platform wheel: it refuses an install without them.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import prismaquant

where = os.path.dirname(prismaquant.__file__)
print(f"prismaquant resolved from: {where}")
if "site-packages" not in where and "dist-packages" not in where:
    sys.exit("prismaquant did not resolve from site-packages — this check must "
             "run outside the repo root, or the wheel is not installed")

# Serving-constraint specs: read from the installed package's JSON.
from prismaquant import serving_profiles as sp  # noqa: E402

for name in ("vllm_packed_moe", "vllm_qwen3_5_packed_moe", "gguf", "research"):
    profile = sp.load_serving_profile(name)
    if profile is None:
        sys.exit(f"serving profile {name!r} did not load from the install")
    print(f"  serving profile OK: {name}")

# Model-structure specs: the spec directory must exist inside the package and
# carry every arch the source tree ships.
spec_dir = os.path.join(where, "model_profiles", "specs")
specs = sorted(f for f in os.listdir(spec_dir) if f.endswith(".json"))
if not specs:
    sys.exit(f"no model-structure specs under {spec_dir} — package-data broke")
print(f"  model-structure specs OK: {len(specs)} ({', '.join(specs)})")

# Lane specs (re-vet R16): the per-lane ship-gate declaration is package data
# too — an install that cannot resolve it silently loses the only place the
# bar is defined.
from prismaquant.lane_declarations import all_lane_specs  # noqa: E402

lanes = all_lane_specs()
if len(lanes) < 3:
    sys.exit(f"lane specs missing from the install (found {len(lanes)}) — "
             "package-data broke")
print(f"  lane specs OK: {len(lanes)} "
      f"({', '.join(spec.id for spec in lanes)})")

# run-pipeline.sh is the orchestrator, shipped as package data.
pipeline = os.path.join(where, "run-pipeline.sh")
if not os.path.isfile(pipeline):
    sys.exit(f"run-pipeline.sh missing from the install ({pipeline})")
print("  run-pipeline.sh OK")

# Canonical IQ tables must ship. Without them the first real GGUF encode
# raises FileNotFoundError. (The CB lattice table checked here went with the
# retired codebook lane, archived 2026-09-25, #1304.)
from prismaquant.gguf_iq_formats import _tables as iq_tables  # noqa: E402

iq = iq_tables("cpu")
required_iq = {
    "grid_iq2_xxs", "grid_iq2_xs", "grid_iq2_s",
    "grid_iq3_xxs", "grid_iq3_s", "ksigns", "kvalues_iq4nl",
}
if set(iq) != required_iq:
    sys.exit(f"installed IQ tables differ from canonical keys: {sorted(iq)}")
print(f"  IQ tables OK: {len(iq)}")

# The pipeline's final refusal display is packaged rather than pointing at the
# repository-only tools/ tree.
shipcard = subprocess.run(
    [sys.executable, "-m", "prismaquant.shipcard_cli", "--help"],
    capture_output=True, text=True,
)
if shipcard.returncode != 0:
    sys.exit(f"installed shipcard CLI failed:\n{shipcard.stderr}")
print("  shipcard CLI OK")

# The CLI entry point every downstream user touches first.
r = subprocess.run([sys.executable, "-m", "prismaquant.allocator", "--help"],
                   capture_output=True, text=True)
if r.returncode != 0:
    sys.exit(f"`python -m prismaquant.allocator --help` failed:\n{r.stderr}")
print("  allocator CLI OK")

# The Rust engines of the platform wheel. No engine variable is set and a hosted runner has no fleet mount, so
# each engine must come from the install, verified against its pin. The five libraries are loaded, which
# checks their ABI on this glibc, pq-io-rs hashes a file with its own SHA-256, and one binary runs.
from prismaquant import allocator_core_rs, anchored_cost_rs, catalog_rs, io_rs, joint_quanta_rs, rust_engines  # noqa: E402

if overrides := sorted(rust_engines.ALLOWED_ENV_KEYS & os.environ.keys()):
    sys.exit(f"unset {overrides}: this check must find the engines of the install")
bundle = os.path.join(os.path.realpath(where), "_rust_engines") + os.sep
engines = {crate: rust_engines.locate_engine(crate) for crate in sorted(rust_engines.KNOWN_CRATES)}
for crate, (path, pin) in engines.items():  # the binary bridges refuse a file without the execute bit
    if not path.startswith(bundle) or not pin or not os.access(path, os.X_OK):
        sys.exit(f"{crate} resolved to {path!r}, not to a pinned executable engine of the install ({bundle})")
for load in (allocator_core_rs.allocator_core_engine, anchored_cost_rs.engine, catalog_rs.catalog_rs_engine,
             io_rs.library, joint_quanta_rs.joint_quanta_engine):
    if load() is None:
        sys.exit(f"{load.__module__} loaded no library from the install")
path, pin = engines["pq-io-rs"]
with open(path, "rb") as handle:  # the resolver hashed this file to its pin with hashlib
    answer = io_rs.hash_files([(handle.fileno(), os.fstat(handle.fileno()).st_size)], workers=1)
if answer != [pin]:
    sys.exit(f"pq-io-rs answered {answer}, not {pin}")
usage = subprocess.run([engines["pq-graph-rs"][0], "--help"], capture_output=True, text=True)
if usage.returncode != 0 or not usage.stdout.startswith("Usage: pq-graph-rs"):
    sys.exit(f"the packaged pq-graph-rs did not run: status {usage.returncode}\n{usage.stderr}")
print(f"  Rust engines OK: {len(engines)} located in the install, 5 libraries loaded, pq-graph-rs executed")

print("installed wheel verified")
