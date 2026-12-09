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
from safetensors.torch import load, save
from prismaquant import export_native_compressed as exporter
from transformers import AutoConfig
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
from prismaquant.model_profiles.validate import _check_mtp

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


# Native MTP materialization must not emit constructor bytes absent from source.
INITIAL_VALUE = -7.0


GATE = "layers.0.mlp.experts.gate_up_proj"


DOWN = "layers.0.mlp.experts.down_proj"


class _InitializedQwenMtpProfile(Qwen3_5Profile):
    def build_mtp_module(self, text_config):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            module = super().build_mtp_module(text_config)
        with torch.no_grad():
            for parameter in module.parameters():
                parameter.fill_(INITIAL_VALUE)
        return module


def _minimal_moe_text_config():
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig

    return Qwen3_5MoeTextConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=128,
        rms_norm_eps=1e-6, attention_bias=False, attention_dropout=0.0, attn_output_gate=True,
        tie_word_embeddings=False, layer_types=["full_attention", "full_attention"],
        linear_num_key_heads=4, linear_num_value_heads=8, linear_key_head_dim=16,
        linear_value_head_dim=16, linear_conv_kernel_dim=4, mtp_num_hidden_layers=1,
        partial_rotary_factor=0.25, num_experts=4, num_experts_per_tok=2,
        moe_intermediate_size=64, shared_expert_intermediate_size=64,
    )


@pytest.fixture(scope="module")
def complete_source():
    config = _minimal_moe_text_config()
    state = _InitializedQwenMtpProfile().build_mtp_module(config).state_dict()
    experts, two_inter, hidden = state[GATE].shape
    inter = two_inter // 2
    expected = {name: torch.full_like(value, 0.125) for name, value in state.items()}
    raw = {
        "mtp." + name: value.to(torch.bfloat16)
        for name, value in expected.items() if name not in {GATE, DOWN}
    }
    expected["norm.weight"].fill_(0.123456)
    raw["mtp.norm.weight"] = expected["norm.weight"].clone()
    expected["fc.weight"].fill_(0.234567)
    raw["mtp.fc.weight"] = expected["fc.weight"].clone()
    for expert in range(experts):
        for projection, shape, value in (
            ("gate_proj", (inter, hidden), (expert + 1) / 8),
            ("up_proj", (inter, hidden), (expert + 1) / 4),
            ("down_proj", (hidden, inter), (expert + 1) / 16),
        ):
            if projection == "gate_proj":
                expected[GATE][expert, :inter].fill_(value)
            elif projection == "up_proj":
                expected[GATE][expert, inter:].fill_(value)
            else:
                expected[DOWN][expert].fill_(value)
            raw[f"mtp.layers.0.mlp.experts.{expert}.{projection}.weight"] = torch.full(shape, value)
    return experts, inter, save(raw), save(expected)


@pytest.mark.parametrize("scope", [
    "complete", "missing_expert", "missing_up", "missing_down", "missing_fc",
])
def test_native_mtp_materialization_requires_complete_source(tmp_path, monkeypatch, scope, complete_source):
    from transformers import AutoConfig

    experts, inter, source_bytes, expected_bytes = complete_source
    config = _minimal_moe_text_config()
    raw = load(source_bytes)
    expert = f"mtp.layers.0.mlp.experts.{experts - 1}"
    for name in {
        "complete": (),
        "missing_expert": tuple(f"{expert}.{proj}_proj.weight" for proj in ("gate", "up", "down")),
        "missing_up": (f"{expert}.up_proj.weight",),
        "missing_down": (f"{expert}.down_proj.weight",),
        "missing_fc": ("mtp.fc.weight",),
    }[scope]:
        del raw[name]
    root = tmp_path / "model"
    root.mkdir()
    (root / "config.json").write_text(config.to_json_string())
    save_file(raw, root / "model.safetensors")
    (root / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {name: "model.safetensors" for name in raw},
    }))
    monkeypatch.setattr(AutoConfig, "from_pretrained", lambda *args, **kwargs: config)
    monkeypatch.setattr(exporter, "_PRODUCTION_WEIGHT_CACHE", None)

    def materialize():
        return exporter._materialize_mtp_tensors(
            str(root), {"mtp.fc": "BF16"}, profile=_InitializedQwenMtpProfile(),
            bf16_passthrough=set(), hist={}, device="cpu",
        )

    if scope == "complete":
        output = materialize()
        for name, value in load(expected_bytes).items():
            actual = output["mtp." + name]
            dtype = torch.float32 if name in {"norm.weight", "fc.weight", GATE, DOWN} else torch.bfloat16
            assert actual.dtype == dtype
            assert torch.equal(actual, value.to(dtype)), name
        return

    with pytest.raises(RuntimeError, match="MTP source/module coverage failure"):
        output = materialize()
        if scope == "missing_fc":
            name = "mtp.fc.weight"
            witness = output[name]
        elif scope == "missing_down":
            name = "mtp." + DOWN
            witness = output[name][experts - 1]
        else:
            name = "mtp." + GATE
            witness = output[name][experts - 1, inter:]
        assert witness.numel() > 0
        assert torch.all(witness == INITIAL_VALUE)
        pytest.fail(
            f"native MTP materialization returned {name} shape={tuple(output[name].shape)} "
            f"with {witness.numel()} BF16 constructor values {INITIAL_VALUE} absent from "
            f"checkpoint source ({scope}); complete source coverage must refuse before output"
        )


# Profile validation must check the source weights named in its result.
@cache
def _mtp_source_bytes():
    config = Qwen3_5MoeTextConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=128,
        rms_norm_eps=1e-6, attention_bias=False, attention_dropout=0.0, attn_output_gate=True,
        tie_word_embeddings=False, layer_types=["full_attention", "full_attention"],
        linear_num_key_heads=4, linear_num_value_heads=8, linear_key_head_dim=16,
        linear_value_head_dim=16, linear_conv_kernel_dim=4, mtp_num_hidden_layers=1,
        partial_rotary_factor=0.25, num_experts=4, num_experts_per_tok=2,
        moe_intermediate_size=64, shared_expert_intermediate_size=64,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        module = Qwen3_5Profile().build_mtp_module(config)
    raw = {"mtp." + name: torch.full_like(tensor, 0.125)
           for name, tensor in module.state_dict().items()}
    return config.to_json_string(), save(raw)


@pytest.mark.parametrize("scope", [
    "complete", "missing_fc", "missing_packed_parent", "empty", "unmatched",
    "missing_up_slice", "missing_file", "malformed",
])
def test_profile_mtp_validation_checks_actual_source_coverage(tmp_path, monkeypatch, scope):
    config_json, weights = _mtp_source_bytes()
    config = Qwen3_5MoeTextConfig.from_dict(json.loads(config_json))
    profile = Qwen3_5Profile()
    raw = load(weights)
    if scope == "missing_fc":
        del raw["mtp.fc.weight"]
    elif scope == "missing_packed_parent":
        del raw["mtp.layers.0.mlp.experts.down_proj"]
    elif scope == "empty":
        raw.clear()
    elif scope == "unmatched":
        raw["mtp.not_a_module.weight"] = torch.zeros(1)
    elif scope == "missing_up_slice":
        gate_up = raw.pop("mtp.layers.0.mlp.experts.gate_up_proj")
        inter = gate_up.shape[1] // 2
        for expert in range(gate_up.shape[0]):
            raw[f"mtp.layers.0.mlp.experts.{expert}.gate_proj.weight"] = gate_up[expert, :inter].clone()
            if expert != gate_up.shape[0] - 1:
                raw[f"mtp.layers.0.mlp.experts.{expert}.up_proj.weight"] = gate_up[expert, inter:].clone()
    root = tmp_path / "model"
    root.mkdir()
    (root / "config.json").write_text(config_json)
    save_file(raw, root / "model.safetensors")
    (root / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {name: "model.safetensors" for name in raw},
    }))
    if scope == "missing_file":
        (root / "model.safetensors").unlink()
    elif scope == "malformed":
        (root / "model.safetensors").write_bytes(b"not a safetensors container")
    monkeypatch.setattr(AutoConfig, "from_pretrained", lambda *args, **kwargs: config)

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        result = _check_mtp(profile, config.to_dict(), str(root))
    if scope == "complete":
        assert result.ok, str(result)
    else:
        assert not result.ok, (
            f"MTP source validator accepted {scope}: {result}; "
            "constructing a module does not establish source coverage"
        )
        assert "MTP source load failed" in result.detail


def test_profile_validation_preserves_no_mtp_skip(tmp_path):
    from prismaquant.model_profiles import DefaultProfile

    result = _check_mtp(DefaultProfile(), {}, str(tmp_path / "absent"))
    assert result.ok, str(result)
    assert "skipped" in result.detail


def test_profile_resolution_accepts_declared_forms_and_rejects_other_classes():
    from prismaquant.model_profiles.validate import _get_profile

    for spelling in ("Qwen3_5Profile", "prismaquant.model_profiles.qwen3_5.Qwen3_5Profile",
                     "prismaquant.model_profiles.qwen3_5:Qwen3_5Profile"):
        profile, source = _get_profile(spelling, "/unused")
        assert type(profile) is Qwen3_5Profile
        assert source == "explicit: Qwen3_5Profile"
    with pytest.raises(SystemExit, match="Could not resolve profile"):
        _get_profile("MissingProfileForTest", "/unused")
    with pytest.raises(SystemExit, match="not a ModelProfile subclass"):
        _get_profile("builtins:dict", "/unused")
