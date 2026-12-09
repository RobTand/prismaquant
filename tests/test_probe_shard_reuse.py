"""Tests for the probe's shard schedule: which body, MTP, visual and head
regexes it scopes for a model."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import types
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from prismaquant.incremental_probe import (
    build_extended_shard_regexes,
    build_shard_schedule,
)
from prismaquant.model_profiles.registry import DeadVendoredOverrideError, detect_profile


def test_extended_shards_skip_declared_mtp_when_index_has_no_mtp(tmp_path, capsys):
    (tmp_path / "config.json").write_text(json.dumps({
        "num_hidden_layers": 2,
        "num_nextn_predict_layers": 1,
    }))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {
            "model.layers.0.self_attn.q_proj.weight": "model-00001.safetensors",
            "model.layers.1.self_attn.q_proj.weight": "model-00001.safetensors",
        }
    }))

    regexes = build_extended_shard_regexes(
        str(tmp_path),
        1,
        include_visual=False,
        include_lm_head=False,
    )

    assert regexes == [r"model\.layers\.0\.", r"model\.layers\.1\."]
    assert not any("mtp" in regex for regex in regexes)
    assert "skipping MTP shards" in capsys.readouterr().out


def test_extended_shards_include_mtp_when_index_has_mtp_but_config_omits_count(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({
        "num_hidden_layers": 2,
    }))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {
            "model.layers.0.self_attn.q_proj.weight": "model-00001.safetensors",
            "model.layers.1.self_attn.q_proj.weight": "model-00001.safetensors",
            "mtp.fc.weight": "model-00001.safetensors",
            "mtp.layers.0.self_attn.q_proj.weight": "model-00001.safetensors",
        }
    }))

    regexes = build_extended_shard_regexes(
        str(tmp_path),
        1,
        include_body=False,
        include_visual=False,
        include_lm_head=False,
    )

    assert regexes == [r"(?:mtp\.fc|mtp\.layers\.0\.)"]


def test_extended_shards_use_profile_visual_prefix(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "gemma4",
        "num_hidden_layers": 2,
        "vision_config": {"num_hidden_layers": 3},
    }))

    regexes = build_extended_shard_regexes(
        str(tmp_path),
        2,
        include_body=False,
        include_mtp=False,
        include_lm_head=False,
    )

    assert regexes == [
        r"model\.vision_tower\.vision_model\.encoder\.layers\.(?:0|1|2)\.",
        r"^(?!model\.vision_tower\.vision_model\.encoder\.layers\.\d+\.)"
        r"(?:model\.vision_tower|model\.embed_vision)\.",
    ]


# Own the DSv4 namespace: upstream `transformers.models.deepseek_v4` imported earlier in a
# shared session makes the vendored-override guard refuse detection (#5878). The guard stays.
@pytest.mark.own_process
def test_shard_schedule_uses_profile_body_and_head_names(tmp_path, capsys):
    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "deepseek_v4",
        "num_hidden_layers": 2,
        "num_nextn_predict_layers": 1,
    }))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {
            "layers.0.attn.wkv.weight": "model-00001.safetensors",
            "layers.1.attn.wkv.weight": "model-00001.safetensors",
            "mtp.0.attn.wkv.weight": "model-00001.safetensors",
        }
    }))

    schedule = build_shard_schedule(
        model_path=str(tmp_path),
        num_body_layers=2,
        body_layers_per_shard=1,
        body_layer_range=(0, 2),
        include_mtp=True,
        include_visual=False,
        include_lm_head=True,
        unified_body_sweep=False,
    )

    assert schedule.regexes() == [
        r"layers\.0\.",
        r"layers\.1\.",
        r"mtp\.0\.",
        # DeepseekV4ForCausalLM exposes live module `lm_head` for checkpoint `head.weight`.
        r"^lm_head$",
    ]
    assert schedule.body_layer_indices() == frozenset({0, 1})
    assert "skipping MTP" not in capsys.readouterr().out


def test_upstream_deepseek_v4_import_still_refuses_detection(tmp_path, monkeypatch):
    """The guard behind #5878 stays: a foreign deepseek_v4 module refuses detection."""
    foreign = types.ModuleType("transformers.models.deepseek_v4")
    foreign.__file__ = "/upstream/transformers/models/deepseek_v4/__init__.py"
    monkeypatch.setitem(sys.modules, "transformers.models.deepseek_v4", foreign)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "deepseek_v4"}))
    with pytest.raises(DeadVendoredOverrideError):
        detect_profile(str(tmp_path))


_PREDECESSOR = """
import importlib
from pathlib import Path

import transformers

mod = importlib.import_module("transformers.models.deepseek_v4")
assert Path(mod.__file__).resolve() == (
    Path(transformers.__file__).resolve().parent / "models/deepseek_v4/__init__.py")
"""

_GUARD = """
import json
import sys
from pathlib import Path

import pytest
import transformers

from prismaquant.model_profiles.registry import DeadVendoredOverrideError, detect_profile

CONFIG = Path(__file__).parent / "config.json"


def test_guard():
    mod = sys.modules["transformers.models.deepseek_v4"]
    assert Path(mod.__file__).resolve() == (
        Path(transformers.__file__).resolve().parent / "models/deepseek_v4/__init__.py")
    CONFIG.write_text(json.dumps({"model_type": "deepseek_v4"}))
    with pytest.raises(DeadVendoredOverrideError):
        detect_profile(str(CONFIG.parent))
"""


def test_shard_schedule_survives_real_upstream_deepseek_v4_import(tmp_path):
    """Real upstream import first, then the own_process test, then the guard (#5878)."""
    root = Path(__file__).resolve().parents[1]
    predecessor = tmp_path / "test_upstream_dsv4_predecessor.py"
    guard = tmp_path / "test_upstream_dsv4_guard.py"
    predecessor.write_text(_PREDECESSOR + "\n\ndef test_predecessor():\n    pass\n")
    guard.write_text(_GUARD)
    junit = tmp_path / "junit.xml"
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("PYTEST_") and k != "PQ_OWN_PROCESS_REPORT"}
    argv = [sys.executable, "-s", "-m", "pytest", "-q", "--no-header",
            "-p", "no:cacheprovider", "--rootdir", str(root),
            "--basetemp", str(tmp_path / "base"), f"--junitxml={junit}"]
    if (root / "pytest.ini").exists():
        argv += ["-c", str(root / "pytest.ini")]
    argv += [str(predecessor),
             f"{Path(__file__).resolve()}::test_shard_schedule_uses_profile_body_and_head_names",
             str(guard)]
    proc = subprocess.run(argv, cwd=root, env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    cases = ET.parse(junit).getroot().iter("testcase")
    outcomes = {c.get("name"): [ch.tag for ch in c] for c in cases}
    assert outcomes.keys() >= {"test_predecessor", "test_guard",
                               "test_shard_schedule_uses_profile_body_and_head_names"}
    assert not any(outcomes.values()), outcomes
