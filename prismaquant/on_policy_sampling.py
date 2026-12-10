"""Backends that sample a completion from the unquantized target model.

A backend turns one rendered prompt into the exact token ids the model
sampled. Three exist: the pinned vLLM server's ``/v1/completions`` and
``/v1/chat/completions`` over an injected ``post(path, payload) -> dict``
transport (tests inject a fake; production injects an HTTP client), and a
local Hugging Face ``generate`` for small-model runs where no server runs.

Token fidelity is the contract: a server answer is accepted only when it
returns the sampled ids themselves and their count equals
``usage.completion_tokens``. Re-tokenized text is never a sample, because
reasoning and tool-call parsers can move or strip tokens.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Protocol

from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja")


@dataclass(frozen=True)
class Sampling:
    temperature: float = 0.7
    top_p: float = 0.95
    max_new_tokens: int = 1024
    seed: int = 0

    def __post_init__(self):
        if not (self.temperature > 0 and 0 < self.top_p <= 1 and self.max_new_tokens >= 1
                and type(self.seed) is int):
            raise ValueError("on-policy sampling needs temperature > 0, 0 < top_p <= 1, max_new_tokens >= 1 and an integer seed")


@dataclass(frozen=True)
class Request:
    """One prompt: ``prompt_ids`` is the local render of ``messages``/``tools``/``template_kwargs``."""
    prompt_ids: tuple[int, ...]
    messages: tuple[Mapping, ...]
    tools: tuple[Mapping, ...]
    template_kwargs: Mapping


class Sampler(Protocol):
    def complete(self, request: Request, sampling: Sampling, seed: int) -> list[int]: ...


class ModelTokens(Protocol):
    """The target model's tokenizer side: exact chat template, decode, identity."""
    model_id: str
    tokenizer_sha256: str

    def render(self, messages, tools, template_kwargs) -> list[int]: ...
    def decode(self, ids: Sequence[int]) -> str: ...


def _fail(message):
    raise ValueError(f"on-policy sampling: {message}")


def _sampled_ids(response, *, expected_prompt_ids=None):
    """The sampled ids of one server answer, refused unless the ids themselves came back and agree with the usage."""
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        _fail("server answer needs exactly one choice")
    choice = choices[0]
    ids = choice.get("token_ids")
    if not isinstance(ids, list) or not ids or any(type(t) is not int or t < 0 for t in ids):
        _fail("server answer carries no sampled token ids (return_token_ids unsupported)")
    usage = response.get("usage") or {}
    if usage.get("completion_tokens") != len(ids):
        _fail(f"sampled ids ({len(ids)}) differ from usage.completion_tokens ({usage.get('completion_tokens')})")
    echoed = choice.get("prompt_token_ids", response.get("prompt_token_ids"))
    if expected_prompt_ids is not None and echoed is not None and list(echoed) != list(expected_prompt_ids):
        _fail("server rendered a different prompt than the local chat template")
    return ids


class CompletionsSampler:
    """``/v1/completions`` with the locally rendered prompt ids as the prompt: no server-side template."""

    def __init__(self, post: Callable[[str, dict], dict], model: str):
        self.post, self.model = post, model

    def complete(self, request, sampling, seed):
        payload = dict(model=self.model, prompt=list(request.prompt_ids), max_tokens=sampling.max_new_tokens,
                       temperature=sampling.temperature, top_p=sampling.top_p, seed=seed, n=1,
                       skip_special_tokens=False, return_token_ids=True)
        return _sampled_ids(self.post("/v1/completions", payload), expected_prompt_ids=request.prompt_ids)


class ChatSampler:
    """``/v1/chat/completions``; the server's own rendering must equal the local one, id for id."""

    def __init__(self, post: Callable[[str, dict], dict], model: str):
        self.post, self.model = post, model

    def complete(self, request, sampling, seed):
        payload = dict(model=self.model, messages=list(request.messages), max_tokens=sampling.max_new_tokens,
                       temperature=sampling.temperature, top_p=sampling.top_p, seed=seed, n=1,
                       skip_special_tokens=False, return_token_ids=True,
                       chat_template_kwargs=dict(request.template_kwargs))
        if request.tools:
            payload["tools"] = list(request.tools)
        response = self.post("/v1/chat/completions", payload)
        if response.get("prompt_token_ids") is None and (response.get("choices") or [{}])[0].get("prompt_token_ids") is None:
            _fail("chat answer does not echo prompt_token_ids; template equality cannot be shown")
        return _sampled_ids(response, expected_prompt_ids=request.prompt_ids)


def tokenizer_sha256(directory) -> str:
    """One digest over the tokenizer files a model directory holds, named and in fixed order."""
    root = Path(directory)
    files = {name: bytes_sha256hex((root / name).read_bytes()) for name in TOKENIZER_FILES if (root / name).is_file()}
    if not files:
        _fail(f"no tokenizer files under {root}")
    return codec.sha256(files)


GENERATION_EXTRAS = ("top_k", "min_p", "repetition_penalty")


class HfTokenizer:
    """The tokenizer side of a local model directory: chat-template render, decode, identity. Loads no weights."""

    def __init__(self, directory):
        from transformers import AutoTokenizer

        self.directory = Path(directory)
        self.model_id = self.directory.name
        self.tokenizer_sha256 = tokenizer_sha256(directory)
        self.tokenizer = AutoTokenizer.from_pretrained(directory)
        config = self.directory / "generation_config.json"
        raw = config.read_bytes() if config.is_file() else None
        self.generation_config = None if raw is None else dict(
            sha256=bytes_sha256hex(raw), extras={k: v for k, v in json.loads(raw).items() if k in GENERATION_EXTRAS})

    def render(self, messages, tools, template_kwargs):
        text = self.tokenizer.apply_chat_template(list(messages), tools=list(tools) or None, tokenize=False,
                                                  add_generation_prompt=True, **dict(template_kwargs))
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, ids):
        return self.tokenizer.decode(list(ids), skip_special_tokens=False)


class HfModel(HfTokenizer):
    """A local Hugging Face model: the tokenizer side plus ``generate``. The generation config's own
    ``top_k``/``min_p``/``repetition_penalty`` apply, and the manifest records them."""

    def __init__(self, directory, *, device="cpu", dtype="bfloat16"):
        import torch
        from transformers import AutoModelForCausalLM

        from .model_runtime import initialize_model_runtime

        initialize_model_runtime()
        super().__init__(directory)
        self.device = device
        self.model = AutoModelForCausalLM.from_pretrained(directory, dtype=getattr(torch, dtype)).to(device).eval()

    def complete(self, request, sampling, seed):
        import torch

        torch.manual_seed(seed)
        prompt = torch.tensor([list(request.prompt_ids)], device=self.device)
        with torch.no_grad():
            out = self.model.generate(prompt, attention_mask=torch.ones_like(prompt), do_sample=True,
                                      temperature=sampling.temperature, top_p=sampling.top_p,
                                      max_new_tokens=sampling.max_new_tokens,
                                      pad_token_id=self.tokenizer.eos_token_id)
        ids = out[0, prompt.shape[1]:].tolist()
        if not ids:
            _fail("generate returned no tokens")
        return ids
