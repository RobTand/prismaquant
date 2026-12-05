"""The pinned fla kernel configs load in fla's strict format (#3446)."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
import pytest

from prismaquant.fla_config_pin import fla_config_identity, resolve_fla_config_dir

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "prismaquant" / "fla_configs" / "gb10"
CONFIGS_TRITON38 = ROOT / "prismaquant" / "fla_configs" / "gb10-triton-3.8"


@pytest.mark.parametrize(("directory", "expected_files", "expected_minor"), [
    (CONFIGS, 13, "3.6."),
    (CONFIGS_TRITON38, 11, "3.8."),
])
def test_every_entry_is_keyed_as_fla_strict_mode_looks_it_up(directory, expected_files, expected_minor):
    files = sorted(directory.glob("*.json"))
    assert len(files) == expected_files
    for path in files:
        data = json.loads(path.read_text())
        assert data["kernel_name"] == path.stem
        assert data["triton_version"].startswith(expected_minor)
        for key_hash, entry in data["autotune_entries"].items():
            key = json.dumps(entry["autotune_key"], separators=(",", ":"), sort_keys=True)
            assert key_hash == hashlib.md5(key.encode()).hexdigest()  # AutotuneKey.key_hash
            assert {"kwargs", "num_warps", "num_stages", "num_ctas"} <= entry["config"].keys()


def test_resolve_fla_config_dir_scopes_by_triton_minor(tmp_path):
    from prismaquant.fla_config_pin import dir_matches_triton_version, _config_matches
    from types import SimpleNamespace
    assert resolve_fla_config_dir(triton_version="3.6.0") == CONFIGS
    assert resolve_fla_config_dir(triton_version="3.8.0") == CONFIGS_TRITON38
    assert resolve_fla_config_dir(triton_version="3.9.0") is None
    empty_dir = tmp_path / "empty_pins"
    empty_dir.mkdir()
    valid_cfg = {"kwargs": {}, "num_warps": 4, "num_stages": 2, "num_ctas": 1, "maxnreg": None, "ir_override": None}
    null_hash = hashlib.md5(b"null").hexdigest()
    nested_hash = hashlib.md5(b"[[1]]").hexdigest()
    good_hash = hashlib.md5(b"[1]").hexdigest()
    for bad in (
        {"kernel_name": "l2norm_fwd_kernel", "triton_version": "3.8.0", "autotune_entries": {}},
        {"kernel_name": "l2norm_fwd_kernel", "triton_version": "3.8.0", "autotune_entries": {null_hash: {"autotune_key": None, "config": valid_cfg}}},
        {"kernel_name": "l2norm_fwd_kernel", "triton_version": "3.8.0", "autotune_entries": {nested_hash: {"autotune_key": [[1]], "config": valid_cfg}}},
        {"kernel_name": "l2norm_fwd_kernel", "triton_version": "3.8.0", "default_config": "bad", "autotune_entries": {good_hash: {"autotune_key": [1], "config": valid_cfg}}},
    ):
        (empty_dir / "l2norm_fwd_kernel.json").write_text(json.dumps(bad))
        assert not dir_matches_triton_version(empty_dir, "3.8.0")
    cfg = SimpleNamespace(kwargs={}, num_warps=4, num_stages=2, num_ctas=1, maxnreg=None, ir_override="alt.ttir")
    assert not _config_matches(cfg, {"kwargs": {}, "num_warps": 4, "num_stages": 2, "num_ctas": 1, "maxnreg": None, "ir_override": None})


def test_run_pipeline_exports_strict_mode_and_the_repo_config_dir():
    script = (ROOT / "prismaquant" / "run-pipeline.sh").read_text()
    assert 'export FLA_CACHE_MODE="${FLA_CACHE_MODE:-strict}"' in script
    assert 'export FLA_CONFIG_DIR="${FLA_CONFIG_DIR:-$PIPELINE_SCRIPT_DIR/fla_configs/gb10}"' in script


def test_identity_digest_follows_the_file_contents(tmp_path, monkeypatch):
    copy = tmp_path / "gb10"
    shutil.copytree(CONFIGS, copy)
    monkeypatch.setenv("FLA_CACHE_MODE", "strict")
    monkeypatch.setenv("FLA_CONFIG_DIR", str(copy))
    before = fla_config_identity()
    assert before["mode"] == "strict" and before["files"] == 13 and len(before["sha256"]) == 64
    target = copy / "l2norm_fwd_kernel.json"
    doc = json.loads(target.read_text())
    first = next(iter(doc["autotune_entries"].values()))
    first["config"]["num_warps"] = 1 if first["config"]["num_warps"] != 1 else 2
    target.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    assert fla_config_identity()["sha256"] != before["sha256"]
    monkeypatch.delenv("FLA_CONFIG_DIR")
    unset = fla_config_identity()
    assert {k: unset[k] for k in ("mode", "dir", "files", "sha256")} == {
        "mode": "strict", "dir": None, "files": 0, "sha256": None,
    }


def test_plain_autotuned_kernels_have_pins_and_need_strict_mode(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from prismaquant import fla_config_pin
    for name in fla_config_pin.PLAIN_AUTOTUNED:
        keys = [e["autotune_key"][:2] for e in fla_config_pin._pinned_entries(CONFIGS, name)]
        assert sorted(keys) == [[128, 1], [128, 24]]
    monkeypatch.delenv("FLA_CACHE_MODE", raising=False)
    monkeypatch.setenv("FLA_CONFIG_DIR", str(CONFIGS))
    fla_config_pin.pin_fla_configs()  # no strict mode: imports nothing, changes nothing

    # Resolve fla-core 0.6.1 moved module path (fla.modules.norm.fused_norm_gate) and populate both tuners.
    fwd = SimpleNamespace(cache={})
    bwd = SimpleNamespace(cache={})
    fake_triton = SimpleNamespace(
        __version__="3.6.0",
        Config=lambda kwargs, **kw: SimpleNamespace(kwargs=kwargs, **kw),
    )

    def fake_import(mod):
        if mod == "fla.modules.fused_norm_gate":
            raise ModuleNotFoundError("No module named 'fla.modules.fused_norm_gate'", name=mod)
        if mod == "fla.modules.norm.fused_norm_gate":
            return SimpleNamespace(layer_norm_gated_fwd_kernel=fwd, layer_norm_gated_bwd_kernel=bwd)
        raise AssertionError(f"unexpected import {mod}")

    monkeypatch.setenv("FLA_CACHE_MODE", "strict")
    monkeypatch.setitem(sys.modules, "triton", fake_triton)
    monkeypatch.setattr(fla_config_pin.importlib, "import_module", fake_import)
    fla_config_pin.pin_fla_configs()
    assert len(fwd.cache) == 2 and len(bwd.cache) == 2

    # Unrelated transitive import errors must propagate instead of silently skipping pinning.
    def broken_import(mod):
        raise ModuleNotFoundError("No module named 'missing_dep'", name="missing_dep")

    monkeypatch.setattr(fla_config_pin.importlib, "import_module", broken_import)
    with pytest.raises(ModuleNotFoundError, match="missing_dep"):
        fla_config_pin.pin_fla_configs()

    # Cross-minor or unversioned pins must not load on Triton 3.8.
    fwd.cache.clear()
    bwd.cache.clear()
    fake_triton.__version__ = "3.8.0"
    monkeypatch.setattr(fla_config_pin.importlib, "import_module", fake_import)
    fla_config_pin.pin_fla_configs()
    assert fwd.cache == {} and bwd.cache == {}
    no_ver = tmp_path / "no_ver"
    shutil.copytree(CONFIGS, no_ver)
    for name in fla_config_pin.PLAIN_AUTOTUNED:
        p = no_ver / f"{name}.json"
        doc = json.loads(p.read_text())
        doc.pop("triton_version", None)
        p.write_text(json.dumps(doc))
    monkeypatch.setenv("FLA_CONFIG_DIR", str(no_ver))
    fla_config_pin.pin_fla_configs()
    assert fwd.cache == {} and bwd.cache == {}


def test_identity_reports_sorted_unpinned_autotuner_keys_once(tmp_path, monkeypatch):
    import sys
    from types import ModuleType, SimpleNamespace

    class Autotuner:
        def __init__(self, name, cache):
            self.base_fn = SimpleNamespace(__name__=name)
            self.cache = dict(cache)

    class Heuristics:
        def __init__(self, fn):
            self.fn = fn

    config = tmp_path / "z_kernel.json"
    contents = (
        '{"autotune_entries": {"pinned": {"autotune_key": [1]}, '
        '"checked": {"autotune_key": [3], "config": {"kwargs": {}, "num_warps": 16, '
        '"num_stages": 2, "num_ctas": 1, "maxnreg": null}}}}\n'
    ).encode()
    config.write_bytes(contents)
    wrong_cfg = SimpleNamespace(kwargs={}, num_warps=4, num_stages=2, num_ctas=1, maxnreg=None)
    module = ModuleType("fixture_fla_tuners")
    module.z = Autotuner("z_kernel", {(2,): None, (1,): wrong_cfg, (3,): wrong_cfg, (10,): None})
    module.alias = module.z
    module.a = Heuristics(Autotuner("a_kernel", {(1,): None}))
    monkeypatch.setitem(sys.modules, "triton.runtime.autotuner", SimpleNamespace(Autotuner=Autotuner))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setenv("FLA_CONFIG_DIR", str(tmp_path))

    assert fla_config_identity()["autotuned"] == [
        {"kernel": "a_kernel", "key": [1]},
        {"kernel": "z_kernel", "key": [10]},
        {"kernel": "z_kernel", "key": [1]},
        {"kernel": "z_kernel", "key": [2]},
        {"kernel": "z_kernel", "key": [3]},
    ]
    assert module.z.cache == {(2,): None, (1,): wrong_cfg, (3,): wrong_cfg, (10,): None}
    assert module.a.fn.cache == {(1,): None}
    assert config.read_bytes() == contents
