"""An 864-unit selected capture must account for every resident tensor (#1761).

The source header describes one synthetic layer. No source tensors are allocated.
"""
import json
import math

import pytest

from prismaquant import campaign_rows, source_read_plan

GIB = 1024 ** 3
MIB = 1024 ** 2
BASELINE_BYTES = 954859520
LOAD_POLICY = {"schema": "prismaquant.verified_activation_load.v1",
               "max_buffer_bytes": 629147557, "max_scratch_bytes": 2097152}


@pytest.fixture
def geometry(monkeypatch, tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(dict(
        model_type="llama", architectures=["LlamaForCausalLM"], num_hidden_layers=1,
        hidden_size=4096, intermediate_size=2048, num_attention_heads=32)))
    shapes, header = {}, {}
    for expert in range(288):
        for leaf, shape in (("gate", [2048, 4096]), ("up", [2048, 4096]),
                            ("down", [4096, 2048])):
            name = f"model.layers.0.experts.{expert}.{leaf}"
            shapes[name] = shape
            start = len(header) * 16 * MIB
            header[name + ".weight"] = dict(dtype="BF16", shape=shape,
                                            data_offsets=[start, start + 16 * MIB])
    monkeypatch.setattr(source_read_plan, "read_artifact_shard_headers",
                        lambda model: {"synthetic.safetensors": header})
    argv = ["--streaming", "--streaming-cache-slots", "2",
            "--streaming-prefetch-workers", "1", "--streaming-cache-headroom-gb", "24",
            "--max-act-rows", "512", "--source-snapshot-policy", "selected-tensors-v1",
            "--capture-load-policy", json.dumps(LOAD_POLICY)]
    spec = dict(model=str(tmp_path), campaign_argv=argv, cpus=6, headroom_gb=24,
                process_baseline_bytes=BASELINE_BYTES)
    return spec, dict(unit_shapes=shapes, counts=dict.fromkeys(shapes, 512))


@pytest.mark.parametrize("checkpoint_kind", ["absent", "manifest", "unit-shards"])
def test_selected_capture_cannot_resume_on_a_stream_only_budget(tmp_path, geometry, checkpoint_kind):
    spec, census = geometry
    checkpoint = tmp_path / "cost.anchors.json"
    if checkpoint_kind == "manifest":
        checkpoint.write_text("{}")
    elif checkpoint_kind == "unit-shards":
        units = tmp_path / "cost.anchors.json.parts" / "units"
        units.mkdir(parents=True)
        (units / "unit.pkl").write_bytes(b"presence only")
    members = sorted(census["unit_shapes"])
    plan = campaign_rows.streamed_resource_plan(spec, census, members, selected_source=True)
    assert plan["schema"] == "prismaquant.selected_capture_resources.v1"
    assert plan["source_tensor_keys"] == [name + ".weight" for name in members]
    # Two 4096-column inputs and one 2048-column input per expert, all FP32.
    expected = dict(source_window_bytes=864 * 16 * MIB, nonbody_source_bytes=0,
        loader_transient_bytes=0, declared_headroom_bytes=24 * GIB,
        selected_hessian_bytes=288 * 144 * MIB, selected_prefix_bytes=288 * 20 * MIB,
        entry_validation_bytes=72 * MIB, capture_serialized_buffer_bytes=629147557,
        capture_source_page_cache_bytes=629147557, capture_load_scratch_bytes=2 * MIB)
    assert plan["terms"] == expected
    demand = campaign_rows.row_memory_demand(spec, members, census, selected_source=True)
    assert demand["plan_bytes"] == plan["memory_bytes"] == sum(expected.values())
    total = sum(expected.values()) + BASELINE_BYTES + campaign_rows.guard_margin_bytes()
    assert demand["demand_bytes"] == total
    assert demand["mem_gb"] == math.ceil(total / GIB) > 69
    with pytest.raises(ValueError, match="unrecognized arguments: --checkpoint"):
        campaign_rows.streamed_resource_plan(
            spec | {"campaign_argv": [*spec["campaign_argv"], "--checkpoint", str(checkpoint)]},
            census, members, selected_source=True)
