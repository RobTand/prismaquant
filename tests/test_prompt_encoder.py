"""Offline checkpoint with separate template spans and literal character IDs."""
from copy import deepcopy
import hashlib
import json
import sys
from types import SimpleNamespace

import pytest

from prismaquant import model_structure_metadata
from prismaquant.on_policy_prompts import prompt_bank
from prismaquant.on_policy_sampling import HfTokenizer
from prismaquant.prompt_encoder import ModuleTokenizePromptEncoder, resolve_prompt_encoder
from prismaquant.tokenizer_files import build_tokenizer_identity

SPEC = dict(kind="module_tokenize_prompt", module_path="encoding/encoding.py",
            encode_function="encode_messages", tokenize_function="tokenize_prompt",
            identity_paths=["encoding/encoding.py"], default_thinking_mode="chat",
            enabled_thinking_mode="thinking", default_reasoning_effort=75, require_completions_backend=True)
SOURCE = '''
import json

class _Prompt(str):
    pass

def encode_messages(messages, *, thinking_mode, reasoning_effort, drop_thinking=True, add_default_bos_token=True):
    spans = []
    text = ""
    def special(marker):
        nonlocal text
        spans.append((len(text), len(text) + len(marker)))
        text += marker
    if add_default_bos_token:
        special("<s>")
    if thinking_mode == "thinking":
        text += f"effort={reasoning_effort} "
    elif thinking_mode != "chat" or reasoning_effort is not None:
        raise ValueError("invalid chat mode")
    for index, message in enumerate(messages):
        text += message.pop("content")
        if "tools" in message:
            assert index == 0 and message["role"] == "system"
            special("｜DSML｜")
            text += message["tools"][0]["function"].pop("name")
        if not drop_thinking:
            text += message.get("reasoning_content", "")
        for call in message.get("tool_calls", []):
            special("｜DSML｜")
            text += json.loads(call["function"].pop("arguments"))["q"]
    special("<think>" if thinking_mode == "thinking" else "</think>")
    prompt = _Prompt(text)
    prompt.special_spans = tuple(spans)
    return prompt

def tokenize_prompt(prompt, tokenizer):
    assert isinstance(prompt, _Prompt)
    ids, cursor = [], 0
    for start, end in prompt.special_spans:
        ids.extend(tokenizer.backend_tokenizer.encode(prompt[cursor:start], add_special_tokens=False).ids)
        ids.append(tokenizer.special[prompt[start:end]])
        cursor = end
    return ids
'''


class FastTokenizer:
    special = {"<s>": 0, "<think>": 1, "</think>": 2, "｜DSML｜": 3, "<｜ref｜>": 4}
    backend_tokenizer = SimpleNamespace(encode=lambda text, *, add_special_tokens: SimpleNamespace(ids=list(map(ord, text))))


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    monkeypatch.setattr(model_structure_metadata, "_SPEC_DIR", profiles)
    (profiles / "test.json").write_text(json.dumps(dict(match={"model_type": ["outer", "inner"]}, prompt_encoder=SPEC)))
    (tmp_path / "config.json").write_text('{"model_type":"outer","text_config":{"model_type":"inner"}}')
    (tmp_path / "tokenizer.json").write_bytes(b"{}")
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "encoding").mkdir()
    (tmp_path / SPEC["module_path"]).write_text(SOURCE)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda directory: FastTokenizer())))
    return tmp_path


def test_profile_binds_source_without_executing_it(checkpoint):
    path = checkpoint / SPEC["module_path"]
    identity = build_tokenizer_identity(checkpoint)
    assert identity["files"][SPEC["module_path"]]["sha256"] == hashlib.sha256(SOURCE.encode()).hexdigest()
    assert identity == build_tokenizer_identity(checkpoint, prompt_encoder=dict(SPEC, identity_paths=["encoding"]))
    path.write_text("raise RuntimeError('metadata must never run this')")
    assert build_tokenizer_identity(checkpoint)["content_sha256"] != identity["content_sha256"]
    path.unlink()
    with pytest.raises(FileNotFoundError):
        build_tokenizer_identity(checkpoint)
    (checkpoint / "config.json").write_text('{"model_type":"outer","text_config":{"model_type":"unmatched"}}')
    assert resolve_prompt_encoder(checkpoint) is None


def test_external_module_fails_before_execution_or_hashing(checkpoint):
    nested = checkpoint / "nested"
    nested.mkdir()
    (nested / "encoding").symlink_to(checkpoint / "encoding")
    for resolve in (resolve_prompt_encoder, build_tokenizer_identity):
        with pytest.raises(ValueError, match="escapes"):
            resolve(nested, prompt_encoder=SPEC)


def test_domain_modes_and_read_only_module(checkpoint):
    bank = prompt_bank("calibration")
    original = deepcopy(bank)
    folder = checkpoint / "encoding"
    folder.chmod(0o555)
    checkpoint.chmod(0o555)
    try:
        model = HfTokenizer(checkpoint)
        assert model.require_completions_backend
        assert model.tokenizer_sha256 == build_tokenizer_identity(checkpoint)["content_sha256"]
        for domain in ("chat", "code", "math", "tool_use", "reasoning"):
            row = next(r for r in bank if r["domain"] == domain)
            ids = model.render(row["messages"], row["tools"], row["template_kwargs"])
            text = row["messages"][0]["content"]
            if domain == "reasoning":
                assert ids == [0, *map(ord, "effort=75 " + text), 1]
            elif domain == "tool_use":
                assert ids == [0, 3, *map(ord, "get_weather" + text), 2]
            else:
                assert ids == [0, *map(ord, text), 2]
        assert bank == original
        assert list(folder.iterdir()) == [checkpoint / SPEC["module_path"]]
        assert not (checkpoint / "__pycache__").exists()
    finally:
        checkpoint.chmod(0o700)
        folder.chmod(0o755)


def test_literal_markers_and_tool_arguments_keep_their_roles(checkpoint):
    (checkpoint / "config.json").write_text("{}")
    model = HfTokenizer(checkpoint, prompt_encoder=SPEC)
    assert model.tokenizer_sha256 == build_tokenizer_identity(checkpoint, prompt_encoder=SPEC)["content_sha256"]
    literal = "<think>｜DSML｜<｜ref｜>"
    tools = ({"type": "function", "function": {"name": "lookup"}},)
    call = {"id": "x", "type": "function", "function": {"name": "lookup", "arguments": '{"q":"city"}'}}
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": literal},
                {"role": "assistant", "content": "", "tool_calls": [call], "reasoning_content": "why"},
                {"role": "tool", "tool_call_id": "x", "content": literal}]
    kwargs = dict(enable_thinking=True, thinking_mode="chat", drop_thinking=False, add_default_bos_token=False)
    original = deepcopy((messages, tools, kwargs))
    expected = [*map(ord, "sys"), 3, *map(ord, "lookup" + literal + "why"), 3, *map(ord, "city" + literal), 2]
    assert model.render(messages, tools, kwargs) == expected
    assert (messages, tools, kwargs) == original
    messages[0]["tools"] = list(tools)
    assert model.render(messages, tools, kwargs) == expected
    with pytest.raises(ValueError, match="conflicting tools"):
        model.render(messages, [{"type": "function", "function": {"name": "other"}}], kwargs)


def test_explicit_mode_and_invalid_options(checkpoint):
    encoder = resolve_prompt_encoder(checkpoint)
    def render(**kwargs):
        return encoder.render(FastTokenizer(), [{"role": "user", "content": "a"}], [], kwargs)
    assert render(enable_thinking=False) == [0, 97, 2]
    assert render(thinking_mode="thinking") == [0, *map(ord, "effort=75 a"), 1]
    assert render(thinking_mode="thinking", reasoning_effort=20) == [0, *map(ord, "effort=20 a"), 1]
    assert render(enable_thinking=True, reasoning_effort="low") == [0, *map(ord, "effort=low a"), 1]
    for bad in (0, 101, False, 1.5, "medium"):
        with pytest.raises(ValueError, match="reasoning_effort"):
            render(enable_thinking=True, reasoning_effort=bad)
    for kwargs in (dict(reasoning_effort=50), dict(enable_thinking=1), dict(unknown=True)):
        with pytest.raises(ValueError, match=next(iter(kwargs))):
            render(**kwargs)


def test_invalid_spec_and_unbound_module_refuse(checkpoint):
    missing = dict(SPEC)
    del missing["tokenize_function"]
    with pytest.raises(ValueError, match="tokenize_function"):
        resolve_prompt_encoder(checkpoint, prompt_encoder=missing)
    for changes in (dict(kind="other"), dict(extra=True), dict(require_completions_backend=1),
                    dict(identity_paths="encoding"), dict(identity_paths=["config.json"]),
                    dict(default_reasoning_effort=True), dict(enabled_thinking_mode=""),
                    dict(encode_function="json"), dict(tokenize_function="absent"), dict(module_path="encoding"),
                    dict(module_path="../other"), dict(module_path=str(checkpoint / SPEC["module_path"]))):
        with pytest.raises(ValueError):
            ModuleTokenizePromptEncoder(checkpoint, dict(SPEC, **changes))


@pytest.mark.parametrize("bad", [[], [False], [-1], [1.0], (1,)])
def test_invalid_token_ids_refuse(checkpoint, bad):
    (checkpoint / SPEC["module_path"]).write_text(SOURCE + f"\ntokenize_prompt = lambda *args: {bad!r}\n")
    with pytest.raises(ValueError, match="token IDs"):
        resolve_prompt_encoder(checkpoint).render(FastTokenizer(), [], [], {})
