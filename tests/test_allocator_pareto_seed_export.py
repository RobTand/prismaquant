from __future__ import annotations

import csv
import json
import pickle
import subprocess
import sys
from pathlib import Path

import pytest


def _write_seed_inputs(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
    }))

    names = [
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.v_proj",
        "model.layers.0.mlp.gate_proj",
        "model.layers.0.mlp.up_proj",
        "model.layers.0.mlp.down_proj",
        "mtp.layers.0.mlp.down_proj",
        "lm_head",
    ]
    stats = {}
    costs = {}
    for idx, name in enumerate(names):
        stats[name] = {
            "h_trace": float(idx + 1),
            "n_params": 128 * 128,
            "in_features": 128,
            "out_features": 128,
        }
        costs[name] = {
            "NVFP4": {"predicted_dloss": 10.0 + idx},
            "MXFP8_E4M3": {"predicted_dloss": 1.0 + 0.1 * idx},
            "BF16": {"predicted_dloss": 0.0},
        }

    probe_path = tmp_path / "probe.pkl"
    cost_path = tmp_path / "cost.pkl"
    with open(probe_path, "wb") as f:
        pickle.dump({"stats": stats, "meta": {"model": str(model_dir)}}, f)
    with open(cost_path, "wb") as f:
        pickle.dump({
            "costs": costs,
            "formats": ["NVFP4", "MXFP8_E4M3", "BF16"],
        }, f)
    return model_dir, names, probe_path, cost_path


def test_allocator_exports_expanded_pareto_seed_assignments(tmp_path):
    model_dir, names, probe_path, cost_path = _write_seed_inputs(tmp_path)
    expected_assignment_names = set(names) - {"lm_head"}

    out_dir = tmp_path / "pareto_seeds"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "prismaquant.allocator",
            "--probe",
            str(probe_path),
            "--costs",
            str(cost_path),
            "--model-override",
            str(model_dir),
            "--formats",
            "NVFP4,MXFP8_E4M3,BF16",
            "--target-bits",
            "8.0",
            "--pareto-targets",
            "4.6,8.0,16.0",
            "--bit-precision",
            "0.1",
            "--layer-config",
            str(tmp_path / "layer_config.json"),
            "--pareto-csv",
            str(tmp_path / "pareto.csv"),
            "--pareto-output-dir",
            str(out_dir),
        ],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
    )

    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["schema"] == "prismaquant.allocator.pareto_manifest.v1"
    assert len(manifest["candidates"]) >= 2

    from prismaquant.footprint import assignment_serialization_sha256
    from prismaquant.layer_config import load_assignment

    saw_mxfp8 = False
    for row in manifest["candidates"]:
        payload = json.loads(Path(row["path"]).read_text())
        assert payload["schema"] == "prismaquant.allocator.pareto_assignment.v2"
        assignment = payload["assignment"]
        assert assignment_serialization_sha256(load_assignment(row["path"])) == (
            assignment_serialization_sha256(assignment)
        )
        assert set(assignment) == expected_assignment_names
        assert all(".__siblings__." not in name for name in assignment)
        assert len(payload["label"]) > len("allocator_target_")
        assert assignment["mtp.layers.0.mlp.down_proj"] == "BF16"
        assert "lm_head" not in assignment
        saw_mxfp8 = saw_mxfp8 or "MXFP8_E4M3" in assignment.values()

        qkv_formats = {
            assignment[name]
            for name in names
            if name.endswith((".q_proj", ".k_proj", ".v_proj"))
        }
        gate_up_formats = {
            assignment[name]
            for name in names
            if name.endswith((".gate_proj", ".up_proj"))
        }
        assert len(qkv_formats) == 1
        assert len(gate_up_formats) == 1

    assert saw_mxfp8


def test_mtp_drift_after_fixed_format_accounting_is_refused(
    tmp_path, monkeypatch,
):
    import prismaquant.allocator as allocator

    # The allocator imports this class. The class is the same object.
    AssignmentSpace = allocator.AssignmentSpace
    model_dir, _names, probe_path, cost_path = _write_seed_inputs(tmp_path)
    original_expand = AssignmentSpace.expand

    def drifting_expand(self, *args, **kwargs):
        expansion = original_expand(self, *args, **kwargs)
        # Drift the final assignment. Keep the before-promotion copy equal,
        # so that the promotion no-op check passes.
        for table in (expansion.before_promotion, expansion.assignment):
            for name in table:
                if name.startswith("mtp."):
                    table[name] = "NVFP4"
        return expansion

    monkeypatch.setattr(AssignmentSpace, "expand", drifting_expand)
    # The MTP candidate set holds only BF16. Skip this earlier check.
    monkeypatch.setattr(
        allocator,
        "_validate_assignment_candidate_membership",
        lambda *args, **kwargs: None,
    )

    with pytest.raises(
        AssertionError,
        match="MTP assignment drifted after fixed-format accounting",
    ):
        allocator.main([
            "--probe",
            str(probe_path),
            "--costs",
            str(cost_path),
            "--model-override",
            str(model_dir),
            "--formats",
            "NVFP4,MXFP8_E4M3,BF16",
            "--target-bits",
            "8.0",
            "--layer-config",
            str(tmp_path / "layer_config.json"),
            "--pareto-csv",
            str(tmp_path / "pareto.csv"),
        ])


def test_allocator_excludes_fixed_quantized_mtp_from_body_budget(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
    }))

    names = [
        "model.layers.0.mlp.down_proj",
        "mtp.layers.0.mlp.down_proj",
    ]
    stats = {
        name: {
            "h_trace": 1.0,
            "n_params": 128 * 128,
            "in_features": 128,
            "out_features": 128,
        }
        for name in names
    }
    costs = {
        "model.layers.0.mlp.down_proj": {
            "NVFP4": {"predicted_dloss": 100.0},
            "BF16": {"predicted_dloss": 0.0},
        },
        "mtp.layers.0.mlp.down_proj": {
            "NVFP4": {"predicted_dloss": 7.0},
            "BF16": {"predicted_dloss": 0.0},
        },
    }

    probe_path = tmp_path / "probe.pkl"
    cost_path = tmp_path / "cost.pkl"
    with open(probe_path, "wb") as f:
        pickle.dump({"stats": stats, "meta": {"model": str(model_dir)}}, f)
    with open(cost_path, "wb") as f:
        pickle.dump({"costs": costs, "formats": ["NVFP4", "BF16"]}, f)

    pareto_path = tmp_path / "pareto.csv"
    layer_config_path = tmp_path / "layer_config.json"
    from prismaquant import allocator

    allocator.main([
        "--probe", str(probe_path),
        "--costs", str(cost_path),
        "--model-override", str(model_dir),
        "--target-profile", "research",
        "--formats", "NVFP4,BF16",
        "--mtp-format", "NVFP4",
        "--target-bits", "10.5",
        "--pareto-targets", "10.5",
        "--bit-precision", "0.1",
        "--layer-config", str(layer_config_path),
        "--pareto-csv", str(pareto_path),
    ])

    with open(pareto_path, newline="") as f:
        row = next(csv.DictReader(f))

    assert row["feasible"] == "True"
    # Exact assignment payload accounting includes the two fp32 global-scale
    # scalars emitted for each NVFP4 Linear (8 B / 16,384 params here).
    assert float(row["achieved_bits"]) == 4.50390625
    assert float(row["predicted_dloss"]) == 100.0
    assert float(row["aux_fixed_predicted_dloss"]) == 7.0
    assert float(row["total_predicted_dloss_with_aux"]) == 107.0
    assert int(row["layers_NVFP4"]) == 1
    assert int(row.get("layers_BF16") or 0) == 0

    layer_config = json.loads(layer_config_path.read_text())
    assert layer_config["mtp.layers.0.mlp.down_proj"]["data_type"] == "nv_fp"


@pytest.mark.parametrize("missing", [(), ("probe",), ("cost",), ("probe", "cost")])
def test_allocator_selects_fp8_head_with_fixed_nvfp4_mtp(tmp_path, missing):
    import torch
    from safetensors.torch import save_file

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "tie_word_embeddings": False,
    }))
    body = "model.layers.0.mlp.down_proj"
    head = "lm_head"
    mtp = "mtp.layers.0.mlp.down_proj"
    stats = {name: {"n_params": 128 * 128, "in_features": 128, "out_features": 128}
             for name in (body, head, mtp)}
    save_file({name + ".weight": torch.zeros((128, 128), dtype=torch.bfloat16)
               for name in stats}, model_dir / "model.safetensors")
    costs = {
        body: {"FP8_E4M3": {"predicted_dloss": 1.0}, "BF16": {"predicted_dloss": 0.0}},
        head: {"FP8_E4M3": {"predicted_dloss": 3.0}, "BF16": {"predicted_dloss": 0.0}},
        mtp: {"NVFP4": {"predicted_dloss": 7.0}},
    }
    if "probe" in missing:
        del stats[head]
    if "cost" in missing:
        del costs[head]
    probe_path = tmp_path / "probe.pkl"
    probe_path.write_bytes(pickle.dumps({"stats": stats, "meta": {"model": str(model_dir)}}))
    cost_path = tmp_path / "cost.pkl"
    cost_path.write_bytes(pickle.dumps({
        "costs": costs, "formats": ["FP8_E4M3", "BF16", "NVFP4"]}))
    layer_config_path = tmp_path / "layer_config.json"
    result = subprocess.run([
        sys.executable, "-m", "prismaquant.allocator",
        "--probe", str(probe_path), "--costs", str(cost_path),
        "--formats", "FP8_E4M3,BF16", "--mtp-format", "NVFP4",
        "--target-bits", "9.0", "--pareto-targets", "9.0",
        "--layer-config", str(layer_config_path), "--pareto-csv", str(tmp_path / "pareto.csv"),
    ], capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])

    if missing:
        assert result.returncode != 0
        assert "eligible output head 'lm_head' requires probe and cost rows" in result.stderr
        assert not layer_config_path.exists()
        return

    assert result.returncode == 0, result.stdout + result.stderr
    config = json.loads(layer_config_path.read_text())
    assert config[head]["bits"] == 8
    assert config[mtp]["bits"] == 4
    meta = config["__prismaquant__"]
    assert meta["body_assignment_quantizable_params"] == 128 * 128
    assert meta["quantizable_population"]["selectable"] == {
        "params": 2 * 128 * 128, "tensor_payload_bytes": 2 * (128 * 128 + 128 * 4), "bpp": 8.25,
    }
    fixed = json.loads((tmp_path / "format_applicability.json").read_text())["fixed_format_assignment"]
    assert fixed["linears_by_kind"] == {"mtp": 1}
    assert fixed["params"] == 128 * 128
