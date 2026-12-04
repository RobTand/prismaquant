"""Mutable body units cannot disappear between probe, admission and emission."""
from __future__ import annotations

import json
import pickle
import re

import pytest

from prismaquant import allocator
from prismaquant.layer_config import load_assignment


def _inputs(tmp_path):
    names = [f"model.layers.{i}.self_attn.o_proj" for i in range(4)]
    probe = {"stats": {
        name: {"h_trace": 1.0 + 0.1 * i, "n_params": 4096 * 4096, "shape": [4096, 4096]}
        for i, name in enumerate(names)
    }, "meta": {"model": None}}
    formats = {"NVFP4": 1e-4, "FP8_E4M3": 1e-6}
    payload = {"costs": {
        name: {fmt: dict(weight_mse=loss * i, output_mse=loss * i,
                         output_mse_measured=True, predicted_dloss=loss * i)
               for fmt, loss in formats.items()}
        for i, name in enumerate(names, 1)
    }, "meta": {"formats": list(formats)}}
    probe_path, cost_path = tmp_path / "probe.pkl", tmp_path / "cost.pkl"
    output = tmp_path / "layer_config.json"
    argv = [
        "--probe", str(probe_path), "--costs", str(cost_path),
        "--formats", ",".join(formats), "--target-bits", "8.0",
        "--pareto-targets", "5.0,8.0", "--layer-config", str(output),
        "--pareto-csv", str(tmp_path / "pareto.csv"),
        "--allow-default-profile",
    ]
    return probe, payload, probe_path, cost_path, output, argv


@pytest.mark.parametrize("gap", ["missing_cost", "all_error", "all_masked"])
def test_real_main_refuses_an_omitted_mutable_body_unit(tmp_path, gap):
    probe, payload, probe_path, cost_path, output, argv = _inputs(tmp_path)
    name = sorted(probe["stats"])[-1]
    if gap == "missing_cost":
        del payload["costs"][name]
    elif gap == "all_error":
        payload["costs"][name] = {
            fmt: {"error": "measurement failed"}
            for fmt in payload["costs"][name]
        }
    else:
        # Only NVFP4 has a cost, and its group size cannot serve this width.
        payload["costs"][name].pop("FP8_E4M3")
        probe["stats"][name].update(
            n_params=32 * 33, in_features=33, out_features=32, shape=[32, 33])
    probe_path.write_bytes(pickle.dumps(probe))
    cost_path.write_bytes(pickle.dumps(payload))

    with pytest.raises((SystemExit, ValueError),
                       match="(?s)candidate coverage.*" + re.escape(name)):
        allocator.main(argv)
    assert not output.exists()


def test_real_main_refuses_a_body_unit_dropped_by_profile_filter(tmp_path):
    probe, payload, probe_path, cost_path, output, argv = _inputs(tmp_path)
    name = sorted(probe["stats"])[-1]
    payload["costs"][name] = {
        "FP8_E5M2": payload["costs"][name]["FP8_E4M3"],
    }
    probe_path.write_bytes(pickle.dumps(probe))
    cost_path.write_bytes(pickle.dumps(payload))
    argv[argv.index("--formats") + 1] += ",FP8_E5M2"
    argv += ["--target-profile", "vllm_packed_moe"]

    # Legacy rows carry no in/out dimensions, so serving-profile filtering
    # occurs after candidate construction and aggregation.
    with pytest.raises((SystemExit, ValueError),
                       match="(?s)candidate coverage.*" + re.escape(name)):
        allocator.main(argv)
    assert not output.exists()


@pytest.mark.parametrize("scope", [
    "complete_body", "lane_refused_head", "uniform_visual", "fixed_mtp", "unpriced_mtp",
])
def test_real_main_preserves_explicit_fixed_and_exempt_scopes(tmp_path, scope):
    probe, payload, probe_path, cost_path, output, argv = _inputs(tmp_path)
    body_names = set(probe["stats"])
    body_params = sum(row["n_params"] for row in probe["stats"].values())
    extra_name = {
        "lane_refused_head": "lm_head",
        "uniform_visual": "model.visual.blocks.0.attn.qkv",
        "fixed_mtp": "mtp.layers.0.proj",
        "unpriced_mtp": "mtp.layers.0.proj",
    }.get(scope)
    if extra_name is not None:
        probe["stats"][extra_name] = dict(probe["stats"][sorted(body_names)[0]])
        if scope == "fixed_mtp":
            payload["costs"][extra_name] = {"BF16": {"predicted_dloss": 0.0}}

    probe_path.write_bytes(pickle.dumps(probe))
    cost_path.write_bytes(pickle.dumps(payload))
    allocator.main(argv)
    assignment = load_assignment(output)
    assert body_names <= assignment.keys()
    metadata = json.loads(output.read_text())["__prismaquant__"]
    assert metadata["body_assignment_quantizable_params"] == body_params
    if scope in {"uniform_visual", "fixed_mtp"}:
        assert assignment[extra_name] == "BF16"
    elif extra_name is not None:
        assert extra_name not in assignment
