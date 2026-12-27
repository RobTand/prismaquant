import importlib.metadata
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

UNITS = ["model.layers.0.a", "model.layers.0.b", "model.layers.1.c"]
COLUMNS = 64
OUTPUT_FEATURES = 8
ROWS = 4
LOAD_POLICY = dict(schema="prismaquant.verified_activation_load.v1",
                   max_buffer_bytes=1024 ** 2, max_scratch_bytes=1024 ** 2)


def _consumer(delivery, sink, *, clock):
    from prismaquant.io_spans import observed_future_result

    return observed_future_result(delivery, sink=sink, kind="row-stream-load",
                                  info={"unit": "unit"}, clock=clock)


def stream_fixture(monkeypatch, tmp_path):
    """Publish three dense units from two layers. Preserve the inputs for exact comparisons."""
    from safetensors.torch import save_file

    from prismaquant import calibration_capture as campaign, calibration_capture_cache as cc
    from prismaquant import calibration_forward, cost_streaming, layer_streaming, model_profiles
    from prismaquant.calibration_census import (
        CAPTURE_UNITS_SCHEMA, calibration_census, resolve_capture_groups,
    )
    from prismaquant.calibration_data import calibration_identity
    from prismaquant.model_profiles import DefaultProfile

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    generator = torch.Generator().manual_seed(640)
    weights = {name: torch.randn(OUTPUT_FEATURES, COLUMNS, generator=generator).bfloat16()
               for name in UNITS}
    head = torch.randn(32, COLUMNS, generator=torch.Generator().manual_seed(641)).bfloat16()
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text(json.dumps(dict(
        model_type="llama", num_hidden_layers=2, hidden_size=COLUMNS,
        num_attention_heads=4, intermediate_size=128, vocab_size=len(head))))
    shards = {
        "head.safetensors": {"lm_head.weight": head},
        "layer0.safetensors": {name + ".weight": weights[name] for name in UNITS[:2]},
        "layer1.safetensors": {UNITS[2] + ".weight": weights[UNITS[2]]},
    }
    weight_map = {}
    for filename, values in shards.items():
        save_file(values, str(source / filename))
        weight_map.update(dict.fromkeys(values, filename))
    (source / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))

    def build(path, *, source_authentication, device, dtype, **kwargs):
        model = torch.nn.Module()
        model.model = torch.nn.Module()
        model.model.layers = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
        model.config = SimpleNamespace(_attn_implementation="eager")
        for name, value in weights.items():
            parent, leaf = name.rsplit(".", 1)
            linear = torch.nn.Linear(COLUMNS, OUTPUT_FEATURES, bias=False, device="meta")
            linear.weight = torch.nn.Parameter(value, requires_grad=False)
            setattr(model.get_submodule(parent), leaf, linear)
        model.lm_head = torch.nn.Linear(COLUMNS, len(head), bias=False, device="meta", dtype=dtype)
        files, keys = layer_streaming._build_weight_map(path, source_authentication=source_authentication)
        layer_streaming._materialize(model, ["lm_head."], files, keys, device, dtype,
                                     source_authentication=source_authentication)
        torch.testing.assert_close(model.lm_head.weight, head, rtol=0, atol=0)
        return SimpleNamespace(model=model, shutdown=lambda: None)

    monkeypatch.setattr(model_profiles, "detect_profile", lambda *_a, **_k: DefaultProfile())
    monkeypatch.setattr(cost_streaming, "build_streamed_causal_lm", build)
    tokens, text = [torch.ones(1, 256, dtype=torch.long)], "one draw"
    monkeypatch.setattr(campaign, "_calibration_tokens", lambda *_a, **_k: (tokens, text))
    monkeypatch.setattr(calibration_forward, "capture_activation_statistics",
                        lambda *_a, **_k: pytest.fail("repeated calibration forward"))

    version = importlib.metadata.version("transformers")
    contract = dict(schema="prismaquant.streaming_initialization.v1",
        scope="streamed_text_source_forward", status="completed",
        transformers_version=version, model_class="SyntheticSource",
        dtype="torch.bfloat16", layers_prefix="model.layers.", num_layers=2,
        persistent_tensors=4, derived_buffers=0,
        state_sha256="a" * 64, source_map_sha256="b" * 64)
    calibration = calibration_identity(text, tokens, fit_tokens=ROWS,
        source="wikitext-2-raw-v1/train", split_role="calibration", model=str(source),
        seed=0, nsamples=32, seqlen=512, fit_tokens_min=ROWS)
    groups = resolve_capture_groups(UNITS, profile=DefaultProfile(), expert_members={})
    census = calibration_census(
        dict.fromkeys(UNITS, ROWS), dict(zip(UNITS, (3.0, 5.0, 7.0))),
        args=SimpleNamespace(model=str(source), nsamples=32, seqlen=512, seed=0, layer_stride=1),
        groups=groups, dense_targets=UNITS, expert_targets=[],
        shapes={name: [OUTPUT_FEATURES, COLUMNS] for name in UNITS}, identity=calibration,
        model_load_contract=contract, attention_implementation="eager",
        capture_runtime=dict(torch=torch.__version__, cuda=torch.version.cuda,
                             transformers=version))
    census_path = tmp_path / "census.json"
    census_path.write_text(json.dumps(census))
    acts, hessians = {}, {}
    for name in UNITS:
        rows = torch.randn(ROWS, COLUMNS, generator=generator)
        acts[name], hessians[name] = rows, rows.T @ rows + torch.eye(COLUMNS)
    canonical = cc.capture_identity(census_path, calibration=calibration, max_act_rows=ROWS,
        model_load_contract=contract, attention_implementation="eager")
    complete = cc.publish_capture(tmp_path / "capture", census_path=census_path,
        identity=canonical, acts=acts, hessians=hessians, counts=census["counts"],
        maxima=census["max_abs"])

    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps(dict(schema=CAPTURE_UNITS_SCHEMA, groups=[
        dict(key=key, members=list(members)) for key, members in sorted(groups.items())])))
    argv = ["--model", str(source), "--out", str(tmp_path / "capture.json"),
            "--cache-dir", str(tmp_path / "cache"),
            "--attention-implementation", "eager", "--streaming",
            "--streaming-cache-headroom-gb", "0", "--units", str(selection),
            "--calibration-census", str(census_path), "--calibration-cache", complete["path"],
            "--calibration-cache-sha256", complete["sha256"], "--nsamples", "32",
            "--seqlen", "512", "--layer-stride", "1", "--max-act-rows", str(ROWS),
            "--capture-load-policy", json.dumps(LOAD_POLICY)]
    state = dict(root=tmp_path, capture=Path(complete["path"]).parent,
                 manifest=Path(complete["path"]), census=census, canonical=canonical,
                 calibration=calibration, acts=acts, hessians=hessians, record=complete,
                 census_path=census_path, source=source, weights=weights)
    return campaign, argv, state
