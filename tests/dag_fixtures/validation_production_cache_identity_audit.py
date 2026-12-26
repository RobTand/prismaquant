"""Extracted fixtures from tests/test_validation_production_cache_identity_audit.py (auto-split to avoid test-to-test imports)."""

from __future__ import annotations
import sys
from types import ModuleType, SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F
from prismaquant import model_runtime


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
