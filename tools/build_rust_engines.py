"""Build the engine of every Python bridge with cargo and record them in rust/target/engines.json.

Each entry records the SHA-256 of the crate's build inputs; prismaquant.rust_engines.locate_engine
uses an entry only while the checkout still holds those sources, and before the published fleet build.
pq-graph-rs is CI tooling that Bazel builds, so it is built here only with --all, for a platform wheel
(tools/build_platform_wheel.py).
"""
import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prismaquant import rust_engines  # noqa: E402
from prismaquant.digests import file_digest_sha256hex  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def cargo_build(crate: str, target: Path) -> str:
    """Path of the crate's one cdylib or binary, built with its own Cargo.lock."""
    manifest = str(ROOT / "rust/crates" / crate / "Cargo.toml")
    out = subprocess.run(
        ["cargo", "build", "--release", "--locked", "--message-format=json",
         "--manifest-path", manifest, "--target-dir", str(target)],
        check=True, stdout=subprocess.PIPE, text=True).stdout
    found = {path for message in map(json.loads, out.splitlines())
             if message.get("reason") == "compiler-artifact" and message["manifest_path"] == manifest
             for path in ([message["executable"]] if message["executable"] else
                          [p for p in message["filenames"] if p.endswith(".so")])}
    if len(found) != 1:
        raise SystemExit(f"{crate} built {sorted(found)}, not exactly one engine")
    return found.pop()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--all", action="store_true", help="also build pq-graph-rs, which a platform wheel carries")
    everything = parser.parse_args().all
    target = rust_engines.LOCAL_MANIFEST_PATH.parent
    crates = {}
    for crate, (path_env, sha_env, mode) in sorted(rust_engines.KNOWN_CRATES.items()):
        if crate == "pq-graph-rs" and not everything:  # CI tooling that Bazel builds; no Python bridge runs it
            continue
        path = cargo_build(crate, target)
        with open(path, "rb") as handle:
            entry = {"path": path, "path_env": path_env, "sha256": file_digest_sha256hex(handle),
                     "source_sha256": rust_engines.crate_source_sha256(crate),
                     "sha256_env": sha_env}
        if mode is not None:
            entry |= {"mode_env": mode[0], "mode_value": mode[1][0]}
        crates[crate] = entry
    rust_engines.LOCAL_MANIFEST_PATH.write_text(json.dumps(
        {"schema": rust_engines.MANIFEST_SCHEMA, "arch": platform.machine(), "crates": crates}, indent=2) + "\n")
    print(rust_engines.LOCAL_MANIFEST_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
