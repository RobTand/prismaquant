#!/usr/bin/env python3
"""Build and self-verify a read-only TESSERA_LOAD_BUILT native extension bank (#5973).

Run inside a pinned Tessera serving container on the target GPU. Compiles the
contract-declared retained CUDA extensions once through Tessera's own loaders,
copies each bare ``<module>.so`` to ``<out>/<module>/<module>.so``, records
exact raw ELF, canonical code, and cubin SHA-256 digests plus captured ``cflags``
in ``<out>/build.json``, and self-verifies every module in a fresh subprocess
with ``TESSERA_LOAD_BUILT=<out>`` and ``torch.utils.cpp_extension.load`` disabled.

Imports only stdlib and ``prismaquant.digests`` at import time (imports ``torch``
and ``tessera`` lazily inside the serving container).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile

from prismaquant.digests import (
    DIRECT_ASCII_INDENT2_STRICT,
    DIRECT_ASCII_STRICT,
    bytes_sha256hex,
    file_sha256hex,
)

DEFAULT_MODULES = (
    "tessera_routed_fused_value",
    "tessera_routed_fused_mma_e4m3",
    "tessera_routed_fused_e4m3",
    "tessera_routed_fused_e2m1",
    "tessera_regdirect_routed",
    "tessera_two_term_fp8_quant",
    "tessera_window_gemv",
)

_TMPXFT_BYTES = re.compile(rb"tmpxft_[0-9a-fA-F_]+")
_TMPXFT_TEXT = re.compile(r"tmpxft_[0-9a-fA-F_]+")
_IMAGE_DIGEST_RE = re.compile(r"sha256:[0-9a-f]{64}")
_HEX40_RE = re.compile(r"[0-9a-f]{40}")
_DEFAULT_EXTENSION_ENV = (
    ("TESSERA_ROUTED_FUSED_VALUE_A_PREFETCH", "0"),
    ("TESSERA_ROUTED_FUSED_FP4_A_PREFETCH", "0"),
    ("TESSERA_WINDOW_GEMV_PF", "1"),
)


def _find_cuobjdump() -> str:
    found = shutil.which("cuobjdump")
    if found:
        return found
    candidates = []
    cuda_home = os.environ.get("CUDA_HOME")
    if cuda_home:
        candidates.append(str(Path(cuda_home) / "bin" / "cuobjdump"))
    candidates.append("/usr/local/cuda/bin/cuobjdump")
    for candidate in candidates:
        if os.access(candidate, os.X_OK):
            return candidate
    try:
        import triton
        path = triton.knobs.nvidia.cuobjdump.path
        if path and os.access(path, os.X_OK):
            return path
    except Exception:
        pass
    raise RuntimeError("cuobjdump is required to compute canonical cubin code digests")


def _canonical_code_digests(so_path: Path) -> tuple[str, list[str]]:
    """Compute canonical SASS/cubin digests with ephemeral nvcc tmpxft_<PID> tokens masked."""
    cuobjdump = _find_cuobjdump()
    with tempfile.TemporaryDirectory(prefix="tessera-bank-elf-") as tmpdir:
        tmp = Path(tmpdir)
        subprocess.run([cuobjdump, "--extract-elf", "all", str(so_path)], cwd=tmp, check=True, capture_output=True)
        cubins = sorted(p for p in tmp.iterdir() if p.is_file() and p.suffix in (".cubin", ".elf"))
        if not cubins:
            raise RuntimeError(f"{so_path.name}: cuobjdump extracted zero embedded cubins")
        cubin_hashes = []
        for cubin in cubins:
            sass = subprocess.run([cuobjdump, "--dump-sass", str(cubin)], check=True, capture_output=True, text=True)
            masked_sass = _TMPXFT_TEXT.sub("tmpxft_MASKED", sass.stdout).encode("utf-8")
            cubin_hashes.append(bytes_sha256hex(masked_sass))
    objcopy = shutil.which("objcopy")
    if not objcopy:
        raise RuntimeError("objcopy is required to compute canonical host .text digests")
    with tempfile.TemporaryDirectory(prefix="tessera-bank-text-") as tmpdir:
        text_out = Path(tmpdir) / "host.text"
        done = subprocess.run([objcopy, "--dump-section", f".text={text_out}", str(so_path)],
                              capture_output=True, text=True)
        if done.returncode != 0 or not text_out.is_file():
            raise RuntimeError(f"{so_path.name}: objcopy failed to dump .text (rc={done.returncode}): {done.stderr}")
        host_code = text_out.read_bytes()
        if not host_code:
            raise RuntimeError(f"{so_path.name}: objcopy produced empty .text section")
    canonical_payload = {
        "cubin_canonical_sha256s": cubin_hashes,
        "host_text_sha256": bytes_sha256hex(_TMPXFT_BYTES.sub(b"tmpxft_MASKED", host_code)),
    }
    library_canonical = DIRECT_ASCII_STRICT.sha256(canonical_payload)
    return library_canonical, cubin_hashes


def _load_tessera_module(name: str):
    if name == "tessera_routed_fused_value":
        from tessera import routed_fused
        return routed_fused._ext("value")
    if name == "tessera_routed_fused_mma_e4m3":
        from tessera import routed_fused
        return routed_fused._ext("e4m3mma")
    if name == "tessera_routed_fused_e4m3":
        from tessera import routed_fused
        return routed_fused._ext("e4m3")
    if name == "tessera_routed_fused_e2m1":
        from tessera import routed_fused_e2m1
        return routed_fused_e2m1._ext()
    if name == "tessera_regdirect_routed":
        from tessera import regdirect_routed
        return regdirect_routed._ext()
    if name == "tessera_two_term_fp8_quant":
        from tessera import two_term_fp8_cuda
        return two_term_fp8_cuda._ext()
    if name == "tessera_window_gemv":
        from tessera import kernel_window_gemv
        return kernel_window_gemv._ext()
    raise ValueError(f"unsupported retained Tessera module: {name!r}")


def _verify_bank_subprocess(out_dir: Path, modules: list[str]) -> list[dict]:
    """Load every built module in a fresh subprocess with nvcc JIT hard-disabled."""
    script = (
        "import json, os, sys\n"
        "from torch.utils import cpp_extension\n"
        "def _forbid(*a, **kw):\n"
        "    raise AssertionError('cpp_extension.load called under TESSERA_LOAD_BUILT')\n"
        "cpp_extension.load = _forbid\n"
        f"sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r})\n"
        "from tools import build_tessera_extension_bank as builder\n"
        "loaded = {}\n"
        "for name in json.loads(sys.argv[1]):\n"
        "    lib = builder._load_tessera_module(name)\n"
        "    loaded[name] = lib.__file__\n"
        "print(json.dumps(loaded))\n"
    )
    with tempfile.TemporaryDirectory(prefix="tessera-bank-verify-") as rec_dir:
        env = os.environ.copy()
        env["TESSERA_LOAD_BUILT"] = str(out_dir)
        env["NATIVE_LIBRARY_RECORD_DIR"] = rec_dir
        done = subprocess.run([sys.executable, "-B", "-c", script, json.dumps(modules)],
                              env=env, capture_output=True, text=True)
        if done.returncode != 0:
            raise RuntimeError(f"bank self-verification failed (rc={done.returncode}):\n{done.stderr}\n{done.stdout}")
        loaded = json.loads(done.stdout)
        expected_paths = {name: str(out_dir / name / f"{name}.so") for name in modules}
        if loaded != expected_paths:
            raise RuntimeError(f"loaded paths differ from bank: got {loaded}, expected {expected_paths}")
        records = []
        for path in sorted(Path(rec_dir).glob("pid-*.jsonl")):
            for line in path.read_text().splitlines():
                if line.strip():
                    records.append(json.loads(line))
        if {r["name"] for r in records} != set(modules):
            raise RuntimeError(f"incomplete load_built audit records: got {sorted(r['name'] for r in records)}")
        if any(r.get("identity_check") != "PASS" for r in records):
            raise RuntimeError(f"load_built identity check failed: {records}")
        return records


DEFAULT_CONTRACT_PATH = Path("/run/prismaquant/tessera_runtime_contract.json")


def build_bank(out_dir: Path, modules: list[str], *, image_digest: str | None = None,
               tessera_commit: str | None = None, contract_path: Path | None = None) -> dict:
    if not modules or any(name not in DEFAULT_MODULES for name in modules):
        raise ValueError(f"modules must be a non-empty subset of {list(DEFAULT_MODULES)}")
    if not isinstance(image_digest, str) or _IMAGE_DIGEST_RE.fullmatch(image_digest) is None:
        raise ValueError("build_bank requires --image-digest (or PACT_IMAGE_DIGEST) as sha256:<hex64>")
    if contract_path is None:
        if DEFAULT_CONTRACT_PATH.is_file():
            contract_path = DEFAULT_CONTRACT_PATH
        else:
            raise ValueError(
                f"build_bank requires --contract naming the pinned campaign runtime_contract.json "
                f"(or mounted {DEFAULT_CONTRACT_PATH})"
            )
    contract_path = Path(contract_path).resolve(strict=True)
    if not contract_path.is_file():
        raise ValueError(f"campaign runtime contract must be a regular file: {contract_path}")
    contract_doc = json.loads(contract_path.read_bytes())
    contract_bare = {
        row["module_name_prefix"]
        for row in contract_doc.get("native_extensions", ())
        if isinstance(row, dict)
        and isinstance(row.get("module_name_prefix"), str)
        and not row["module_name_prefix"].endswith("_")
    }
    if set(modules) != contract_bare:
        raise ValueError(
            f"requested modules {sorted(set(modules))} differ from pinned contract bare native_extensions {sorted(contract_bare)}"
        )
    if tessera_commit is None and Path("/opt/tessera/commit").is_file():
        tessera_commit = Path("/opt/tessera/commit").read_text().strip()
    if not isinstance(tessera_commit, str) or _HEX40_RE.fullmatch(tessera_commit) is None:
        raise ValueError("build_bank requires a 40-char tessera_commit (via --tessera-commit or /opt/tessera/commit)")
    for env_key, default in _DEFAULT_EXTENSION_ENV:
        if os.environ.get(env_key, default) != default:
            raise RuntimeError(f"{env_key} must stay at its canonical serving default {default!r}")
    import torch
    from torch.utils import cpp_extension
    from tessera.serving import backend as serving_backend
    from tessera.serving.source_identity import serving_source_sha256

    cuda_ver = torch.version.cuda
    if not isinstance(cuda_ver, str) or not cuda_ver:
        raise RuntimeError("build_bank requires a CUDA build of PyTorch with torch.version.cuda set")
    source_sha = serving_source_sha256()

    out_dir = out_dir.resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise RuntimeError(f"output directory must be empty or absent: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    token = serving_backend.probed_platform_token(torch=torch)
    os.environ.pop("TESSERA_LOAD_BUILT", None)

    captured_cflags: dict[str, list[str]] = {}
    orig_load = cpp_extension.load

    def _recording_load(*args, **kwargs):
        mod_name = kwargs.get("name") or (args[0] if args else None)
        cuda_flags = list(kwargs.get("extra_cuda_cflags") or ())
        if isinstance(mod_name, str):
            captured_cflags[mod_name] = cuda_flags
        return orig_load(*args, **kwargs)

    cpp_extension.load = _recording_load
    rows = []
    try:
        with tempfile.TemporaryDirectory(prefix="tessera-bank-build-") as build_root:
            os.environ["TORCH_EXTENSIONS_DIR"] = build_root
            for name in sorted(set(modules)):
                lib = _load_tessera_module(name)
                src_so = Path(lib.__file__).resolve(strict=True)
                if src_so.name != f"{name}.so":
                    raise RuntimeError(f"{name}: expected bare {name}.so, got {src_so.name}")
                cflags = captured_cflags.get(name)
                if not cflags:
                    raise RuntimeError(f"{name}: failed to capture extra_cuda_cflags from cpp_extension.load")
                if not serving_backend.retained_flags_match(token, cflags):
                    raise RuntimeError(f"{name}: captured cflags {cflags!r} do not match platform {token!r}")
                dst_dir = out_dir / name
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst_so = dst_dir / f"{name}.so"
                shutil.copy2(src_so, dst_so)
                so_sha = file_sha256hex(dst_so)
                canonical_sha, cubin_shas = _canonical_code_digests(dst_so)
                rows.append({
                    "key": f"{name}:{token}",
                    "name": name,
                    "cflags": cflags,
                    "library_so_sha256": so_sha,
                    "library_canonical_code_sha256": canonical_sha,
                    "cubin_canonical_sha256s": cubin_shas,
                })
    finally:
        cpp_extension.load = orig_load

    doc: dict = {
        "schema": "prismaquant.tessera_extension_bank.v1",
        "image_digest": image_digest,
        "platform_token": token,
        "contract_sha256": file_sha256hex(contract_path),
        "tessera_commit": tessera_commit,
        "serving_source_sha256": source_sha,
        "packages": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": cuda_ver,
        },
        "libraries": rows,
    }

    raw = DIRECT_ASCII_INDENT2_STRICT.encoded(doc) + b"\n"
    manifest_path = out_dir / "build.json"
    manifest_path.write_bytes(raw)

    # Lock read-only before self-verification to prove zero build-tree writes.
    for row in rows:
        (out_dir / row["name"] / f"{row['name']}.so").chmod(0o444)
        (out_dir / row["name"]).chmod(0o555)
    manifest_path.chmod(0o444)
    out_dir.chmod(0o555)

    records = _verify_bank_subprocess(out_dir, [row["name"] for row in rows])
    return {
        "path": str(out_dir),
        "build_json_sha256": bytes_sha256hex(raw),
        "platform_token": token,
        "verified_modules": sorted(r["name"] for r in records),
        "libraries": {r["name"]: r["sha256"] for r in records},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build and verify a read-only TESSERA_LOAD_BUILT bank.")
    ap.add_argument("--out", required=True, type=Path, help="Empty/new directory to populate with build.json and .so files")
    ap.add_argument("--modules", nargs="+", default=list(DEFAULT_MODULES), help="Exact bare Tessera module names to build")
    ap.add_argument("--image-digest", default=os.environ.get("PACT_IMAGE_DIGEST"), help="Required sha256:<hex64> serving image digest")
    ap.add_argument("--tessera-commit", default=None, help="40-char Tessera commit SHA (defaults to /opt/tessera/commit)")
    ap.add_argument("--contract", type=Path, default=None, help="Pinned campaign runtime_contract.json path (defaults to /run/prismaquant/tessera_runtime_contract.json)")
    args = ap.parse_args(argv)
    summary = build_bank(args.out, list(args.modules), image_digest=args.image_digest,
                         tessera_commit=args.tessera_commit, contract_path=args.contract)
    print(DIRECT_ASCII_INDENT2_STRICT.text(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
