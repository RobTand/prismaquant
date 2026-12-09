"""Every validation metric must measure the configured production render."""
from __future__ import annotations

from copy import deepcopy
import json
import math
import pickle
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from prismaquant import format_registry, model_runtime, validation_harness
from prismaquant.production_weight_cache import ProductionWeightCache
from prismaquant.streamed_model_identity import build_source_model_binding
from prismaquant.model_runtime import genuine_weight_initialization


FORMAT = "INT8_W8A16"


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(max_position_embeddings=128)
        self.embed = nn.Embedding(8, 128)
        self.proj = nn.Linear(128, 8, bias=False)
        with torch.no_grad():
            self.embed.weight.copy_(torch.eye(8, 128))
            self.proj.weight.copy_(torch.linspace(-2, 2, 1024).reshape(8, 128))

    def forward(self, input_ids, labels=None):
        logits = self.proj(self.embed(input_ids))
        loss = logits.sum() * 0
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, 8), labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        return SimpleNamespace(logits=logits, loss=loss)


class _Tokenizer:
    pad_token_id = 0
    eos_token = None
    model_max_length = 128

    def __call__(self, text, *, add_special_tokens=False, return_tensors="pt"):
        del add_special_tokens, return_tensors
        return SimpleNamespace(input_ids=torch.tensor(
            [[ord(char) % 8 for char in text] or [0]], dtype=torch.long))


def _dataset(name, config, *, split, cache_dir):
    del config, split, cache_dir
    if "mmlu" in name:
        return [{"question": "Which letter comes first?", "choices": ["A", "B"],
                 "answer": 0, "subject": "letters"}]
    return [{"text": "abcdefgh" * 16}]


def _install_local_inputs(monkeypatch, model, tokenizer):
    datasets = ModuleType("datasets")
    datasets.load_dataset = _dataset
    transformers = ModuleType("transformers")
    transformers.AutoModelForCausalLM = SimpleNamespace(
        from_pretrained=lambda *_args, **_kwargs: model)
    transformers.AutoTokenizer = SimpleNamespace(
        from_pretrained=lambda *_args, **_kwargs: tokenizer)
    monkeypatch.setitem(sys.modules, "datasets", datasets)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr(model_runtime, "initialize_model_runtime", lambda: None)
    for name in ("PRISMAQUANT_VALIDATION_CUDA_GRAPHS", "PRISMAQUANT_KL_CUDA_GRAPHS",
                 "PRISMAQUANT_VALIDATION_SKIP_END_KL",
                 "PRISMAQUANT_SHARED_WEIGHT_FORMAT_CACHE"):
        monkeypatch.setenv(name, "0")
    monkeypatch.delenv("PRISMAQUANT_VALIDATION_FAKE_METRICS", raising=False)
    monkeypatch.delenv("PRISMAQUANT_VALIDATION_WIKITEXT_STRIDE", raising=False)
    for name in ("PRISMAQUANT_VALIDATION_PROD_CACHE",
                 "PRISMAQUANT_VALIDATION_PROD_CACHE_DIR",
                 "PRISMAQUANT_VALIDATION_PROD_CACHE_LRU_GB"):
        monkeypatch.delenv(name, raising=False)


def _expected_last_token_kl(model, ids, student_weight):
    with torch.no_grad():
        hidden = model.embed(ids)[:, -1:, :]
        teacher = F.log_softmax(F.linear(hidden, model.proj.weight).float(), dim=-1)
        student = F.log_softmax(F.linear(hidden, student_weight).float(), dim=-1)
        return float((teacher.exp() * (teacher - student)).sum(dim=-1).mean())


@pytest.fixture(scope="module")
def source_checkpoint(tmp_path_factory):
    model_dir = tmp_path_factory.mktemp("source")
    with torch.random.fork_rng(devices=[]):
        model = _Model().eval()
    save_file(model.state_dict(), str(model_dir / "model.safetensors"))
    (model_dir / "config.json").write_text(json.dumps(vars(model.config)))
    ids = validation_harness._fixed_calib_ids(
        _Tokenizer(), _dataset, cache_dir=model_dir, n_samples=2, seqlen=8,
        split="test", seed=42)
    rtn_weight = format_registry.get_format(FORMAT).quantize_dequantize(model.proj.weight.detach().clone())
    return model_dir, lambda: deepcopy(model), _expected_last_token_kl(model, ids, rtn_weight)


def _validate(model_dir, cache_dir):
    return validation_harness.validate_artifact(
        str(model_dir), {"proj": FORMAT}, cache_dir=cache_dir, device="cpu",
        dtype="fp32", n_wikitext_tokens=32, n_mmlu_questions=1,
        calib_seqlen=8, calib_n_samples=2, calib_split="test", calib_seed=42,
        progress=False,
    )


def test_real_validation_uses_one_production_render_for_ppl_mmlu_and_end_kl(
        tmp_path, monkeypatch, source_checkpoint):
    model_dir, make_model, rtn = source_checkpoint
    model, tokenizer = make_model(), _Tokenizer()
    _install_local_inputs(monkeypatch, model, tokenizer)
    original = model.proj.weight.detach().clone()
    cached_weight = torch.zeros_like(original)
    cache = ProductionWeightCache(
        weights={("proj", FORMAT): cached_weight}, levers={},
        metadata={
            "source_binding": build_source_model_binding(model_dir, dtype=torch.float32),
        },
    )
    cache_path = tmp_path / "production.pkl"
    with cache_path.open("wb") as stream:
        pickle.dump(cache, stream)
    monkeypatch.setenv("PRISMAQUANT_VALIDATION_PROD_CACHE", str(cache_path))
    monkeypatch.setenv("PRISMAQUANT_VALIDATION_PROD_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("PRISMAQUANT_VALIDATION_PROD_CACHE_LRU_GB", "1")

    configured = []
    reads = []
    real_enable_lru, real_get = ProductionWeightCache.enable_lru, ProductionWeightCache.get

    def enable_lru(self, max_bytes):
        configured.append(id(self))
        return real_enable_lru(self, max_bytes)

    def get(self, *args, **kwargs):
        reads.append(id(self))
        return real_get(self, *args, **kwargs)

    monkeypatch.setattr(ProductionWeightCache, "enable_lru", enable_lru)
    monkeypatch.setattr(ProductionWeightCache, "get", get)
    ids = validation_harness._fixed_calib_ids(
        tokenizer, _dataset, cache_dir=tmp_path, n_samples=2, seqlen=8,
        split="test", seed=42)
    expected = _expected_last_token_kl(model, ids, cached_weight)
    assert abs(expected - rtn) > 0.1, "fixture must distinguish cached and RTN weights"

    result = _validate(model_dir, tmp_path)

    assert result["ppl_wikitext"] == pytest.approx(8.0, rel=1e-6)
    assert result["ppl_mmlu_acc"] == 1.0
    assert math.isfinite(result["end_kl"])
    assert result["end_kl"] == pytest.approx(expected, abs=1e-6)
    assert abs(result["end_kl"] - rtn) > 0.1
    assert len(configured) == 1
    assert reads and set(reads) == set(configured)
    assert torch.equal(model.proj.weight, original)
    assert not model.proj._forward_pre_hooks
    assert not model.proj._forward_hooks


def test_real_validation_without_production_cache_preserves_rtn_and_teacher(
        tmp_path, monkeypatch, source_checkpoint):
    model_dir, make_model, expected = source_checkpoint
    model = make_model()
    _install_local_inputs(monkeypatch, model, _Tokenizer())
    original = model.proj.weight.detach().clone()
    result = _validate(model_dir, tmp_path)
    assert result["end_kl"] == pytest.approx(expected, abs=1e-6)
    assert torch.equal(model.proj.weight, original)
    assert not model.proj._forward_pre_hooks
    assert not model.proj._forward_hooks


# --- moved from test_validation_cache_source_binding_audit.py -------------------------------

UNIT = "bert.encoder.layer.0.intermediate.dense"


def _wikitext_dataset(_name, _config, *, split, cache_dir):
    del split, cache_dir
    return [{"text": "abcdefgh" * 16}]


def _local_inputs(monkeypatch):
    # The real transformers loads here; the other tests in this file stub it.
    from transformers import AutoTokenizer

    tokenizer_paths = []

    def load_tokenizer(path, *_args, **_kwargs):
        tokenizer_paths.append(str(path))
        return _Tokenizer()

    datasets = ModuleType("datasets")
    datasets.load_dataset = _wikitext_dataset
    monkeypatch.setitem(sys.modules, "datasets", datasets)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", load_tokenizer)
    for name in ("PRISMAQUANT_VALIDATION_CUDA_GRAPHS", "PRISMAQUANT_KL_CUDA_GRAPHS",
                 "PRISMAQUANT_VALIDATION_SKIP_END_KL",
                 "PRISMAQUANT_SHARED_WEIGHT_FORMAT_CACHE"):
        monkeypatch.setenv(name, "0")
    monkeypatch.delenv("PRISMAQUANT_VALIDATION_FAKE_METRICS", raising=False)
    monkeypatch.delenv("PRISMAQUANT_VALIDATION_WIKITEXT_STRIDE", raising=False)
    return tokenizer_paths


@pytest.mark.parametrize(
    "cache_case", [
        "changed_weights", "missing_binding", "effective_dtype", "matching", "remote_snapshot",
    ]
)
def test_validation_binds_configured_cache_before_attachment(
    tmp_path, monkeypatch, cache_case,
):
    from transformers import AutoModelForCausalLM, BertConfig

    tokenizer_paths = _local_inputs(monkeypatch)
    torch.manual_seed(121)
    with genuine_weight_initialization():
        source_model = AutoModelForCausalLM.from_config(BertConfig(
            vocab_size=8, hidden_size=32, intermediate_size=64,
            num_hidden_layers=1, num_attention_heads=2,
            max_position_embeddings=128, is_decoder=True,
        )).eval()
    model_dir = tmp_path / "source"
    source_model.save_pretrained(model_dir, safe_serialization=True)
    cache_dtype = torch.bfloat16 if cache_case == "effective_dtype" else torch.float32
    binding = build_source_model_binding(model_dir, dtype=cache_dtype)
    original = source_model.get_submodule(UNIT).weight.detach().clone()
    rendered = format_registry.get_format(FORMAT).quantize_dequantize(original)
    metadata = {} if cache_case == "missing_binding" else {"source_binding": binding}
    cache = ProductionWeightCache(
        weights={(UNIT, FORMAT): rendered.to(cache_dtype)}, levers={}, metadata=metadata,
    )
    cache_path = tmp_path / "production.pkl"
    cache_path.write_bytes(pickle.dumps(cache))
    if cache_case == "changed_weights":
        with torch.no_grad():
            source_model.get_submodule(UNIT).weight.add_(0.5)
        source_model.save_pretrained(model_dir, safe_serialization=True)

    model_reference = str(model_dir)
    snapshot_calls, model_paths = [], []
    if cache_case == "remote_snapshot":
        model_reference = "audit/remote-source"

        def snapshot_download(*, repo_id, local_files_only):
            snapshot_calls.append((repo_id, local_files_only))
            return str(model_dir)

        real_loader = AutoModelForCausalLM.from_pretrained

        def load_model(path, *args, **kwargs):
            model_paths.append(str(path))
            return real_loader(path, *args, **kwargs)

        monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot_download)
        monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", load_model)

    events = []
    for name in ("relocate", "enable_lru", "get"):
        real_method = getattr(ProductionWeightCache, name)

        def observed(self, *args, _name=name, _method=real_method, **kwargs):
            events.append(_name)
            return _method(self, *args, **kwargs)

        monkeypatch.setattr(ProductionWeightCache, name, observed)
    monkeypatch.setenv("PRISMAQUANT_VALIDATION_PROD_CACHE", str(cache_path))
    monkeypatch.setenv("PRISMAQUANT_VALIDATION_PROD_CACHE_DIR", str(tmp_path / "weights"))
    monkeypatch.setenv("PRISMAQUANT_VALIDATION_PROD_CACHE_LRU_GB", "1")

    def validate():
        return validation_harness.validate_artifact(
            model_reference, {UNIT: FORMAT}, cache_dir=tmp_path / "metrics",
            device="cpu", dtype="bf16", n_wikitext_tokens=32, n_mmlu_questions=0,
            calib_seqlen=8, calib_n_samples=2, progress=False,
        )

    if cache_case not in {"matching", "remote_snapshot"}:
        with pytest.raises(ValueError, match="source binding|source.*differs"):
            validate()
        assert events == []
        assert tokenizer_paths == []
        return

    result = validate()
    assert math.isfinite(result["ppl_wikitext"])
    assert math.isfinite(result["end_kl"])
    assert events[:2] == ["relocate", "enable_lru"]
    assert "get" in events
    assert tokenizer_paths == [str(model_dir)]
    if cache_case == "remote_snapshot":
        assert snapshot_calls == [(model_reference, False)]
        assert model_paths == [str(model_dir)]
