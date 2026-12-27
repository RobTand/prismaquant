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
from copy import copy
from dataclasses import dataclass
import importlib.metadata
import json
from pathlib import Path
from threading import Lock
from typing import Protocol

from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex, file_sha256hex
from .on_policy_verify import IMAGE_REFERENCE
from .prompt_encoder import checkpoint_reference_impl_files, resolve_prompt_encoder
from .tokenizer_files import build_tokenizer_identity

INDEX = "model.safetensors.index.json"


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
    checkpoint: dict

    def render(self, messages, tools, template_kwargs) -> list[int]: ...
    def decode(self, ids: Sequence[int]) -> str: ...


def _fail_on_policy_sampling(message):
    raise ValueError(f"on-policy sampling: {message}")


def _echoed_prompt_ids(response):
    """The one prompt-id echo of an answer: top-level and choice-level copies must agree when both are present."""
    copies = [c for c in (response.get("prompt_token_ids"), (response["choices"][0]).get("prompt_token_ids"))
              if c is not None]
    if any(not isinstance(c, list) or any(type(t) is not int for t in c) for c in copies):
        _fail_on_policy_sampling("prompt_token_ids must be a list of ints")
    if len({tuple(c) for c in copies}) > 1:
        _fail_on_policy_sampling("top-level and choice-level prompt_token_ids disagree")
    return copies[0] if copies else None


class RequestCancelled(RuntimeError):
    """Raised inside a worker when a discarded in-flight sampling request is aborted."""


class RequestCancellation:
    """Thread-safe cancellation handle that interrupts an in-flight transport."""

    def __init__(self):
        self._lock = Lock()
        self._cancelled = False
        self._callbacks: list[Callable[[], None]] = []

    @property
    def cancelled(self) -> bool:
        with self._lock:
            return self._cancelled

    def register(self, callback: Callable[[], None]) -> None:
        run_now = False
        with self._lock:
            if self._cancelled:
                run_now = True
            else:
                self._callbacks.append(callback)
        if run_now:
            callback()

    def unregister(self, callback: Callable[[], None]) -> None:
        with self._lock:
            try:
                self._callbacks.remove(callback)
            except ValueError:
                pass

    def cancel(self) -> None:
        with self._lock:
            if self._cancelled:
                return
            self._cancelled = True
            callbacks = list(self._callbacks)
            self._callbacks.clear()
        for callback in callbacks:
            try:
                callback()
            except Exception:
                pass


class _ServerSampler:
    """A vLLM endpoint over an injected ``post(path, payload) -> dict``, bound to one served model and image."""
    path, require_echo = "", False

    def __init__(self, post: Callable[[str, dict], dict], model: str, image: str):
        if not IMAGE_REFERENCE.fullmatch(str(image)):
            _fail_on_policy_sampling("a server backend needs its serving image as name@sha256:<digest>")
        self.post, self.model, self.image, self.seen_models = post, model, image, set()
        self._models_lock = Lock()

    @property
    def serving(self):
        with self._models_lock:
            return dict(backend=self.path, served_model_name=self.model, image=self.image,
                        response_models=sorted(self.seen_models))

    def payload(self, request, sampling, seed):
        raise NotImplementedError

    def _sampled_ids(self, response, expected_prompt_ids):
        """The sampled ids of one server answer, refused unless the ids themselves came back, agree with the usage,
        follow the local prompt render, and were sampled by the named served model."""
        choices = response.get("choices")
        if not isinstance(choices, list) or len(choices) != 1:
            _fail_on_policy_sampling("server answer needs exactly one choice")
        if response.get("model") != self.model:
            _fail_on_policy_sampling(f"server answered as model {response.get('model')!r}, not {self.model!r}")
        with self._models_lock:
            self.seen_models.add(response["model"])
        ids = choices[0].get("token_ids")
        if not isinstance(ids, list) or not ids or any(type(t) is not int or t < 0 for t in ids):
            _fail_on_policy_sampling("server answer carries no sampled token ids (return_token_ids unsupported)")
        usage = response.get("usage") or {}
        if usage.get("completion_tokens") != len(ids):
            _fail_on_policy_sampling(f"sampled ids ({len(ids)}) differ from usage.completion_tokens ({usage.get('completion_tokens')})")
        echoed = _echoed_prompt_ids(response)
        if echoed is None and self.require_echo:
            _fail_on_policy_sampling("chat answer does not echo prompt_token_ids; template equality cannot be shown")
        if echoed is not None and list(echoed) != list(expected_prompt_ids):
            _fail_on_policy_sampling("server rendered a different prompt than the local chat template")
        return ids

    def complete(self, request, sampling, seed):
        response = self.post(self.path, self.payload(request, sampling, seed))
        return self._sampled_ids(response, request.prompt_ids)

    def _complete_cancellable(self, request, sampling, seed, cancel: RequestCancellation):
        if cancel.cancelled:
            raise RequestCancelled("on-policy request cancelled")
        payload = self.payload(request, sampling, seed)
        post_cancellable = getattr(self.post, "post_cancellable", None)
        if post_cancellable is not None:
            response = post_cancellable(self.path, payload, cancel)
        else:
            response = self.post(self.path, payload)
        if cancel.cancelled:
            raise RequestCancelled("on-policy request cancelled")
        return self._sampled_ids(response, request.prompt_ids)


def require_concurrent_sampler(sampler) -> None:
    """Fail closed unless ``sampler`` supports isolated ordered concurrent provenance commits."""
    if not isinstance(sampler, _ServerSampler):
        raise ValueError(
            "on-policy concurrency > 1 requires a CompletionsSampler or ChatSampler "
            f"(got {type(sampler).__name__})"
        )


def submit_completion(pool, sampler, request, sampling, seed):
    """Return ``(resolve, cancel)``. Only a consumed server answer contributes provenance."""
    require_concurrent_sampler(sampler)
    worker = copy(sampler)
    worker.seen_models = set()
    worker._models_lock = Lock()
    cancel = RequestCancellation()
    future = pool.submit(worker._complete_cancellable, request, sampling, seed, cancel)

    def result():
        try:
            return future.result()
        finally:
            with sampler._models_lock:
                sampler.seen_models.update(worker.seen_models)

    def cancel_request():
        cancel.cancel()
        future.cancel()

    return result, cancel_request


class CompletionsSampler(_ServerSampler):
    """``/v1/completions`` with the locally rendered prompt ids as the prompt: no server-side template."""
    path = "/v1/completions"

    def payload(self, request, sampling, seed):
        return dict(model=self.model, prompt=list(request.prompt_ids), max_tokens=sampling.max_new_tokens,
                    temperature=sampling.temperature, top_p=sampling.top_p, seed=seed, n=1,
                    skip_special_tokens=False, return_token_ids=True)


class ChatSampler(_ServerSampler):
    """``/v1/chat/completions``; the server's own rendering must equal the local one, id for id."""
    path, require_echo = "/v1/chat/completions", True

    def payload(self, request, sampling, seed):
        payload = dict(model=self.model, messages=list(request.messages), max_tokens=sampling.max_new_tokens,
                       temperature=sampling.temperature, top_p=sampling.top_p, seed=seed, n=1,
                       skip_special_tokens=False, return_token_ids=True,
                       chat_template_kwargs=dict(request.template_kwargs))
        if request.tools:
            payload["tools"] = list(request.tools)
        return payload


def on_policy_checkpoint_identity(directory) -> dict:
    """Bind config, index, weight shards and any profile-declared reference implementation."""
    root = Path(directory)
    names = ["config.json", *([INDEX] if (root / INDEX).is_file() else []),
             *sorted(p.name for p in root.glob("*.safetensors"))]
    missing = [n for n in names if not (root / n).is_file()]
    if missing or not any(n.endswith(".safetensors") for n in names):
        _fail_on_policy_sampling(f"{root} is not a safetensors checkpoint directory ({missing or 'no weight shards'})")
    raw = (root / "config.json").read_bytes()
    files = {"config.json": bytes_sha256hex(raw)}
    files.update(checkpoint_reference_impl_files(root, json.loads(raw)))
    files.update((name, file_sha256hex(root / name)) for name in names[1:])
    return dict(files=files, sha256=codec.sha256(files))


GENERATION_EXTRAS = ("top_k", "min_p", "repetition_penalty")


class HfTokenizer:
    """The tokenizer side of a local model directory: chat-template render, decode, identity. Loads no weights."""

    def __init__(self, directory, *, prompt_encoder=None):
        from transformers import AutoTokenizer

        self.directory = Path(directory)
        self.model_id = self.directory.name
        self.prompt_encoder = encoder = resolve_prompt_encoder(directory, prompt_encoder=prompt_encoder)
        self.require_completions_backend = bool(encoder and encoder.require_completions_backend)
        identity = build_tokenizer_identity(directory, prompt_encoder=encoder.spec if encoder else None)
        if encoder and identity["files"][encoder.spec["module_path"]]["sha256"] != encoder.module_sha256:
            _fail_on_policy_sampling("prompt encoder changed during tokenizer initialization")
        self.tokenizer_sha256 = identity["content_sha256"]
        self.checkpoint = on_policy_checkpoint_identity(directory)
        compat = self.directory / "tokenizer-compat"
        self.tokenizer = AutoTokenizer.from_pretrained(compat if compat.is_dir() else directory, trust_remote_code=False)
        config = self.directory / "generation_config.json"
        raw = config.read_bytes() if config.is_file() else None
        self.generation_config = None if raw is None else dict(
            sha256=bytes_sha256hex(raw), extras={k: v for k, v in json.loads(raw).items() if k in GENERATION_EXTRAS})

    def render(self, messages, tools, template_kwargs):
        if self.prompt_encoder is not None:
            return self.prompt_encoder.render(self.tokenizer, messages, tools, template_kwargs)
        text = self.tokenizer.apply_chat_template(list(messages), tools=list(tools) or None, tokenize=False,
                                                  add_generation_prompt=True, **dict(template_kwargs))
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, ids):
        return self.tokenizer.decode(list(ids), skip_special_tokens=False)

    @property
    def bos_token_id(self):
        """An unpacked trace skips a sequence that repeats this token after its first position."""
        return self.tokenizer.bos_token_id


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
        self.serving = dict(backend="hf", device=device, dtype=dtype, torch=torch.__version__,
                            transformers=importlib.metadata.version("transformers"))
        self.model = AutoModelForCausalLM.from_pretrained(
            directory, dtype=getattr(torch, dtype), trust_remote_code=False).to(device).eval()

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
            _fail_on_policy_sampling("generate returned no tokens")
        return ids
