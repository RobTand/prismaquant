"""The first text-only config input must use declared metadata delivery."""
import builtins
import io
import json
import os
from pathlib import Path

import pytest

from prismaquant import residency_map, sensitivity_probe, staged_whole_file
from prismaquant.staged_tier_policy import TierPolicyRefused
from staged_native_fixtures import bind, publish_inputs

_METADATA = ("config.json", "model.safetensors.index.json")


@pytest.fixture(autouse=True)
def _owned_resolver(monkeypatch):
    monkeypatch.setattr(residency_map, "_RESOLVER", None)
    yield
    residency_map.reset_residency_resolver_for_tests()


def _checkpoint(tmp_path, *, rewrite=False):
    root = tmp_path / "pool"
    root.mkdir()
    config = {"model_type": "pq_cpu_fixture", "architectures": []}
    if rewrite:
        config["num_local_experts"] = 2
    (root / "config.json").write_text(json.dumps(config))
    (root / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"model.layers.0.proj.weight": "weights.safetensors"}}))
    (root / "weights.safetensors").write_bytes(b"payload is not read in this test")
    return root, config


def _activate(tmp_path, monkeypatch, root, *, missing=None):
    paths = {str(root / name) for name in _METADATA}
    files = [root / name for name in _METADATA if name != missing]
    bind(monkeypatch, publish_inputs(tmp_path, files))

    def guard(original):
        def opened(path, *args, **kwargs):
            if isinstance(path, (str, bytes, os.PathLike)):
                name = os.fsdecode(path)
                if not os.path.isabs(name) and kwargs.get("dir_fd") is not None:
                    name = os.path.join(os.readlink(f"/proc/self/fd/{kwargs['dir_fd']}"), name)
                if os.path.abspath(name) in paths:
                    raise AssertionError(f"undeclared pool metadata open: {name}")
            return original(path, *args, **kwargs)
        return opened

    for owner in (builtins, io, os):
        monkeypatch.setattr(owner, "open", guard(owner.open))


@pytest.mark.parametrize("rewrite", [False, True])
def test_first_config_read_uses_actual_staged_material(tmp_path, monkeypatch, rewrite):
    root, config = _checkpoint(tmp_path, rewrite=rewrite)
    _activate(tmp_path, monkeypatch, root)
    result = Path(sensitivity_probe._stage_text_only_impl(
        str(root), staging_root=tmp_path / "work"))
    if rewrite:
        assert result.parent == tmp_path / "work"
        assert result != root
        expected = dict(config, num_experts=2)
        assert json.loads((result / "config.json").read_text()) == expected
    else:
        assert result == root
    report = residency_map.residency_report()
    assert report is not None and report["fallbacks"] == []


def test_missing_config_binding_refuses_before_bootstrap(tmp_path, monkeypatch):
    root, _ = _checkpoint(tmp_path)
    _activate(tmp_path, monkeypatch, root, missing="config.json")
    with pytest.raises(TierPolicyRefused):
        sensitivity_probe._stage_text_only_impl(str(root), staging_root=tmp_path / "work")
    assert not (tmp_path / "work").exists()


def test_damaged_staged_config_refuses_before_bootstrap(tmp_path, monkeypatch):
    root, _ = _checkpoint(tmp_path)
    _activate(tmp_path, monkeypatch, root)
    original = staged_whole_file.read_staged_entry

    def damaged(*args, **kwargs):
        return original(*args, **kwargs) + b" "

    monkeypatch.setattr(staged_whole_file, "read_staged_entry", damaged)
    with pytest.raises(TierPolicyRefused, match="digest"):
        sensitivity_probe._stage_text_only_impl(str(root), staging_root=tmp_path / "work")
    assert not (tmp_path / "work").exists()


@pytest.mark.parametrize("rewrite", [False, True])
def test_inactive_input_keeps_legacy_transforms_and_source_config(tmp_path, rewrite):
    root, config = _checkpoint(tmp_path, rewrite=rewrite)
    before = (root / "config.json").read_bytes()
    result = Path(sensitivity_probe._stage_text_only_impl(
        str(root), staging_root=tmp_path / "work"))
    if rewrite:
        assert json.loads((result / "config.json").read_text()) == dict(config, num_experts=2)
    else:
        assert result == root
    assert (root / "config.json").read_bytes() == before
