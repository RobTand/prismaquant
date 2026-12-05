"""Pin and describe the fla kernel configs that this process uses (#3446).

run-pipeline.sh sets FLA_CACHE_MODE=strict and FLA_CONFIG_DIR to prismaquant/fla_configs/gb10/.
PACT capture stages set FLA_CACHE_MODE=strict and resolve FLA_CONFIG_DIR per installed Triton minor
(e.g. gb10 for Triton 3.6, gb10-triton-3.8 for Triton 3.8) so Triton 3.8 pins never override Triton
3.6 compiler-race restrictions. Strict mode serves only the fla_cache_autotune kernels;
initialize_model_runtime() calls pin_fla_configs() to fill the plain triton.autotune caches.
A key that is not in the files — or whose cached config disagrees with its pin — still autotunes;
fla_config_identity() records it as data.
"""
from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import json
import os
import sys
from pathlib import Path

import re

from .digests import canonical_json_sha256, file_sha256hex

#: fla kernels with a plain @triton.autotune, which strict mode does not read.
#: fla-core 0.6.1 moved fused_norm_gate under fla.modules.norm.fused_norm_gate.
PLAIN_AUTOTUNED = {
    "layer_norm_gated_fwd_kernel": ("fla.modules.fused_norm_gate", "fla.modules.norm.fused_norm_gate"),
    "layer_norm_gated_bwd_kernel": ("fla.modules.fused_norm_gate", "fla.modules.norm.fused_norm_gate"),
}


def _pinned_entries(root: Path, name: str) -> list[dict]:
    return list(json.loads((root / f"{name}.json").read_text())["autotune_entries"].values())


def _triton_minor(version: str | None) -> tuple[int, int] | None:
    if not isinstance(version, str):
        return None
    parts = version.strip().split(".")
    if len(parts) < 2 or not (parts[0].isdigit() and parts[1].isdigit()):
        return None
    return int(parts[0]), int(parts[1])


_REQUIRED_CONFIG_KEYS = frozenset(("kwargs", "num_warps", "num_stages", "num_ctas"))


def triton_importable() -> bool:
    """Return True if Triton is loaded or discoverable on sys.path."""
    if "triton" in sys.modules:
        return True
    try:
        return importlib.util.find_spec("triton") is not None
    except (ImportError, ValueError):
        return False


def installed_triton_version() -> str | None:
    """Return the installed Triton version string, falling back to import if dist-info is absent."""
    triton = sys.modules.get("triton")
    if triton is not None:
        version = getattr(triton, "__version__", None)
        if isinstance(version, str) and version:
            return version
    try:
        return importlib.metadata.version("triton")
    except importlib.metadata.PackageNotFoundError:
        pass
    if triton is None and triton_importable():
        try:
            loaded = importlib.import_module("triton")
        except ModuleNotFoundError:
            return None
        version = getattr(loaded, "__version__", None)
        if isinstance(version, str) and version:
            return version
    return None


def _valid_config_dict(cfg: object) -> bool:
    if not isinstance(cfg, dict) or not (_REQUIRED_CONFIG_KEYS <= cfg.keys()):
        return False
    if not isinstance(cfg["kwargs"], dict):
        return False
    if any(type(cfg[k]) is not int or cfg[k] <= 0 for k in ("num_warps", "num_stages", "num_ctas")):
        return False
    maxnreg = cfg.get("maxnreg")
    if maxnreg is not None and (type(maxnreg) is not int or maxnreg <= 0):
        return False
    ir_override = cfg.get("ir_override")
    return ir_override is None or isinstance(ir_override, str)


_HEX32_RE = re.compile(r"[0-9a-f]{32}")


def _fla_cache_validators():
    """Return upstream FLA (AutotuneKey, KernelConfigFile) when fla is importable, else (None, None)."""
    try:
        cache_mod = importlib.import_module("fla.ops.utils.cache")
    except ModuleNotFoundError as exc:
        if _is_missing_candidate_module(exc, "fla.ops.utils.cache"):
            return None, None
        raise
    return getattr(cache_mod, "AutotuneKey", None), getattr(cache_mod, "KernelConfigFile", None)


def _valid_pin_file(path: Path, target_minor: tuple[int, int], *, verify_fla: bool = False) -> int:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return 0
    if not isinstance(data, dict) or data.get("kernel_name") != path.stem:
        return 0
    if _triton_minor(data.get("triton_version")) != target_minor:
        return 0
    default_config = data.get("default_config")
    if default_config is not None and not _valid_config_dict(default_config):
        return 0
    entries = data.get("autotune_entries")
    if not isinstance(entries, dict) or not entries:
        return 0
    autotune_key_cls, config_file_cls = _fla_cache_validators() if verify_fla else (None, None)
    if config_file_cls is not None and config_file_cls.from_dict(path, data) is None:
        return 0
    for key_hash, entry in entries.items():
        if not isinstance(key_hash, str) or _HEX32_RE.fullmatch(key_hash) is None:
            return 0
        if not isinstance(entry, dict):
            return 0
        key = entry.get("autotune_key")
        if not isinstance(key, list) or not key or any(isinstance(item, (list, dict)) for item in key):
            return 0
        if not _valid_config_dict(entry.get("config")):
            return 0
        if autotune_key_cls is not None:
            try:
                expected_hash = autotune_key_cls.key_hash(key)
            except (TypeError, ValueError):
                return 0
            if key_hash != expected_hash:
                return 0
    return len(entries)


def _dir_matches_triton_minor(directory: Path, target_minor: tuple[int, int], *, verify_fla: bool = False) -> bool:
    if not directory.is_dir():
        return False
    files = sorted(directory.glob("*.json"))
    if not files:
        return False
    total = 0
    for path in files:
        count = _valid_pin_file(path, target_minor, verify_fla=verify_fla)
        if count <= 0:
            return False
        total += count
    return total > 0


def dir_matches_triton_version(directory: Path, triton_version: str | None = None) -> bool:
    """Return True iff every JSON pin in ``directory`` matches the installed Triton minor."""
    version = triton_version if triton_version is not None else installed_triton_version()
    target_minor = _triton_minor(version)
    if target_minor is None:
        return False
    return _dir_matches_triton_minor(directory, target_minor, verify_fla=True)


def resolve_fla_config_dir(
    root: Path | None = None,
    *,
    arch: str = "gb10",
    triton_version: str | None = None,
) -> Path | None:
    """Select the FLA config directory whose recorded triton_version matches this runtime."""
    version = triton_version if triton_version is not None else installed_triton_version()
    target_minor = _triton_minor(version)
    if target_minor is None:
        return None
    base = root if root is not None else Path(__file__).resolve().parent / "fla_configs"
    major, minor = target_minor
    for candidate in (base / f"{arch}-triton-{major}.{minor}", base / arch):
        if _dir_matches_triton_minor(candidate, target_minor):
            return candidate
    return None


def _is_missing_candidate_module(exc: ModuleNotFoundError, module: str) -> bool:
    missing = exc.name
    return bool(missing) and (module == missing or module.startswith(missing + "."))


def _resolve_plain_tuner(name: str, modules: tuple[str, ...]):
    last_exc: ModuleNotFoundError | None = None
    for module in modules:
        try:
            loaded = importlib.import_module(module)
        except ModuleNotFoundError as exc:
            if not _is_missing_candidate_module(exc, module):
                raise
            last_exc = exc
            continue
        tuner = getattr(loaded, name, None)
        if tuner is not None:
            return tuner
    if "fla" not in sys.modules and importlib.util.find_spec("fla") is None:
        return None
    if last_exc is not None:
        raise last_exc
    raise AttributeError(f"plain FLA tuner {name!r} not found in {modules!r}")


def pin_fla_configs() -> None:
    """Fill the plain fla autotuners' caches from FLA_CONFIG_DIR (strict mode only)."""
    root = os.environ.get("FLA_CONFIG_DIR")
    if os.environ.get("FLA_CACHE_MODE") != "strict" or not root:
        return
    try:
        import triton
    except ModuleNotFoundError as exc:
        if exc.name == "triton":
            return
        raise
    runtime_minor = _triton_minor(getattr(triton, "__version__", None))
    root_path = Path(root)
    for name, modules in PLAIN_AUTOTUNED.items():
        path = root_path / f"{name}.json"
        if not path.is_file():
            continue
        data = json.loads(path.read_text())
        file_minor = _triton_minor(data.get("triton_version"))
        if runtime_minor is not None and file_minor != runtime_minor:
            continue
        tuner = _resolve_plain_tuner(name, modules)
        if tuner is None:
            continue
        while not hasattr(tuner, "cache"):  # @triton.heuristics wraps the Autotuner
            tuner = tuner.fn
        for entry in data["autotune_entries"].values():
            c = entry["config"]
            cfg_kw = dict(num_warps=c["num_warps"], num_stages=c["num_stages"],
                          num_ctas=c["num_ctas"], maxnreg=c.get("maxnreg"))
            if c.get("ir_override") is not None:
                cfg_kw["ir_override"] = c["ir_override"]
            tuner.cache[tuple(entry["autotune_key"])] = triton.Config(c["kwargs"], **cfg_kw)


def _config_matches(observed, expected: dict | None) -> bool:
    if expected is None:
        return observed is None
    if not isinstance(expected, dict) or observed is None:
        return False
    return (
        getattr(observed, "kwargs", None) == expected.get("kwargs")
        and getattr(observed, "num_warps", None) == expected.get("num_warps")
        and getattr(observed, "num_stages", None) == expected.get("num_stages")
        and getattr(observed, "num_ctas", None) == expected.get("num_ctas")
        and getattr(observed, "maxnreg", None) == expected.get("maxnreg")
        and getattr(observed, "ir_override", None) == expected.get("ir_override")
    )


def _autotuned_keys(files: list[Path]) -> list[dict]:
    """Every Triton autotuner cache entry in this process that is not backed by its pin."""
    autotuner = getattr(sys.modules.get("triton.runtime.autotuner"), "Autotuner", None)
    if autotuner is None:
        return []
    pinned: dict[str, dict[str, dict | None]] = {
        path.stem: {
            json.dumps(e["autotune_key"]): e.get("config")
            for e in _pinned_entries(path.parent, path.stem)
        }
        for path in files
    }
    found, seen = [], set()
    for module in list(sys.modules.values()):
        for obj in list(getattr(module, "__dict__", {}).values()):
            for _ in range(3):  # Heuristics -> Autotuner; never chase an unrelated chain
                if obj is None or isinstance(obj, autotuner):
                    break
                obj = obj.fn if type(obj).__name__ == "Heuristics" else None
            if not isinstance(obj, autotuner) or id(obj) in seen:
                continue
            seen.add(id(obj))
            name = obj.base_fn.__name__
            kernel_pins = pinned.get(name, {})
            for key, observed in obj.cache.items():
                key_json = json.dumps(list(key))
                if key_json not in kernel_pins or not _config_matches(observed, kernel_pins[key_json]):
                    found.append({"kernel": name, "key": list(key)})
    return sorted(found, key=lambda row: (row["kernel"], json.dumps(row["key"])))


def fla_config_identity() -> dict:
    """The fla cache mode, the config directory, a SHA-256 over its files and
    every kernel key that autotuned in this process instead of using a pin."""
    root = os.environ.get("FLA_CONFIG_DIR")
    files = sorted(Path(root).glob("*.json")) if root and Path(root).is_dir() else []
    return {
        "mode": os.environ.get("FLA_CACHE_MODE", "disabled"),
        "dir": root,
        "files": len(files),
        "sha256": canonical_json_sha256(
            {path.name: file_sha256hex(path) for path in files},
            where="fla config set") if files else None,
        "autotuned": _autotuned_keys(files),
    }
