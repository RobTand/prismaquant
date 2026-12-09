"""The actual exact-wrapper gate must refuse partially loaded packed experts."""
from __future__ import annotations

import json
from copy import deepcopy
from functools import cache

import pytest
import torch
from safetensors.torch import save_file

from prismaquant.model_profiles.qwen3_5 import Qwen3_5Profile
from prismaquant.mtp_production_cache import _load_exact_mtp_wrapper

@pytest.fixture(scope="module")
def mtp_sources(tmp_path_factory):
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig

    config = Qwen3_5MoeTextConfig(
        architectures=["Qwen3_5MoeForCausalLM"], vocab_size=128, hidden_size=64,
        intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, max_position_embeddings=128, rms_norm_eps=1e-6,
        attention_bias=False, attention_dropout=0.0, attn_output_gate=True,
        tie_word_embeddings=False, layer_types=["full_attention", "full_attention"],
        linear_num_key_heads=4, linear_num_value_heads=8, linear_key_head_dim=16,
        linear_value_head_dim=16, linear_conv_kernel_dim=4, mtp_num_hidden_layers=1,
        partial_rotary_factor=0.25, num_experts=4, num_experts_per_tok=2,
        moe_intermediate_size=64, shared_expert_intermediate_size=64,
    )
    state = Qwen3_5Profile().build_mtp_module(deepcopy(config)).state_dict()
    expert_prefix = "mtp.layers.0.mlp.experts."
    experts, two_inter, hidden = state.pop("layers.0.mlp.experts.gate_up_proj").shape
    del state["layers.0.mlp.experts.down_proj"]
    inter = two_inter // 2
    complete = {"mtp." + name: torch.full_like(value, 0.125) for name, value in state.items()}
    for expert in range(experts):
        for projection, shape, value in (
            ("gate_proj", (inter, hidden), (expert + 1) / 8),
            ("up_proj", (inter, hidden), (expert + 1) / 4),
            ("down_proj", (hidden, inter), (expert + 1) / 16),
        ):
            complete[f"{expert_prefix}{expert}.{projection}.weight"] = torch.full(shape, value)
    last = f"{expert_prefix}{experts - 1}."
    missing = {"missing_expert": last, "missing_up": last + "up_proj.",
               "missing_down": last + "down_proj.", "missing_fc": "mtp.fc.weight"}

    @cache
    def source(scope):
        raw = {} if scope == "empty" else {
            name: value for name, value in complete.items()
            if not name.startswith(missing.get(scope, "<complete>"))
        }
        root = tmp_path_factory.mktemp(scope)
        (root / "config.json").write_text(config.to_json_string())
        save_file(raw, root / "model.safetensors")
        (root / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": dict.fromkeys(raw, "model.safetensors"),
        }))
        return root, frozenset(raw)

    def inputs(scope):
        root, names = source("complete" if scope == "no_targets" else scope)
        return root, deepcopy(config), Qwen3_5Profile(), names, experts, inter

    return inputs


@pytest.mark.parametrize("scope", ["complete", "missing_expert", "missing_up", "missing_down"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
def test_exact_mtp_wrapper_requires_every_packed_expert_source_slice(mtp_sources, monkeypatch, scope, dtype):
    from transformers import AutoConfig

    root, config, profile, raw, experts, inter = mtp_sources(scope)
    monkeypatch.setattr(AutoConfig, "from_pretrained", lambda *args, **kwargs: config)

    if scope != "complete":
        with pytest.raises(RuntimeError, match="MTP source/module coverage failure"):
            _load_exact_mtp_wrapper(str(root), profile, device=torch.device("cpu"), dtype=dtype)
        return
    wrapper, linears, source_count = _load_exact_mtp_wrapper(
        str(root), profile, device=torch.device("cpu"), dtype=dtype,
    )
    assert source_count == len(raw)
    assert "mtp.fc" in linears
    parameters = dict(wrapper.mtp.named_parameters())
    gate_name = "layers.0.mlp.experts.gate_up_proj"
    down_name = "layers.0.mlp.experts.down_proj"
    for expert in range(experts):
        assert torch.all(parameters[gate_name][expert, :inter] == (expert + 1) / 8)
        assert torch.all(parameters[gate_name][expert, inter:] == (expert + 1) / 4)
        assert torch.all(parameters[down_name][expert] == (expert + 1) / 16)


@pytest.mark.parametrize("scope", ["complete", "missing_expert", "missing_up", "missing_down", "empty"])
def test_probe_mtp_source_admission_preserves_empty_skip(mtp_sources, scope):
    from prismaquant.incremental_probe import _load_mtp_source_for_probe

    root, config, profile, raw, _, _ = mtp_sources(scope)
    module = profile.build_mtp_module(config)
    if scope not in {"complete", "empty"}:
        with pytest.raises(RuntimeError, match="incremental MTP probe: MTP source/module coverage failure"):
            _load_mtp_source_for_probe(profile, module, str(root))
    else:
        loaded = _load_mtp_source_for_probe(profile, module, str(root))
        assert loaded.keys() == {key.removeprefix("mtp.") for key in raw}
        if scope == "complete":
            assert torch.all(module.fc.weight == 0.125)
        else:
            assert loaded == {}


@pytest.mark.parametrize("scope", ["complete", "missing_up", "missing_down", "missing_fc", "empty", "no_targets"])
def test_mtp_cost_admits_source_before_measurement_and_preserves_no_target_skip(tmp_path, monkeypatch, mtp_sources, scope):
    import pickle
    from types import SimpleNamespace
    from prismaquant import incremental_measure_quant_cost as cost

    root, config, _, _, _, _ = mtp_sources(scope)
    observed = []

    def measure(module, **kwargs):
        assert torch.all(module.mtp.fc.weight == 0.125)
        observed.append(kwargs["target_names"])
        return {}

    monkeypatch.setattr(cost, "_run_cost_measurement", measure)
    output = tmp_path / "cost.pkl"

    def run():
        cost._run_mtp_cost_shard(
            SimpleNamespace(model=SimpleNamespace(config=config)),
            model_path=str(root if scope != "no_targets" else tmp_path / "absent"),
            linear_include=r"^mtp\.",
            probe_stats={} if scope == "no_targets" else {"mtp.fc": {}},
            act_cache=None, specs=[], device="cpu", dtype=torch.bfloat16,
            mode="unbatched", chunk_size=1,
            output_path=str(output), model_name=str(root), probe_path="probe.pkl",
        )

    if scope not in {"complete", "no_targets"}:
        with pytest.raises(RuntimeError, match="incremental MTP cost: MTP source/module coverage failure"):
            run()
        assert observed == []
        assert not output.exists()
    else:
        run()
        assert observed == ([{"mtp.fc"}] if scope == "complete" else [])
        with output.open("rb") as file:
            assert pickle.load(file)["costs"] == {}
