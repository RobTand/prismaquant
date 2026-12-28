"""Offline checkpoint with separate template spans and literal character IDs."""
from copy import deepcopy
from pathlib import Path
import json
import sys
from types import SimpleNamespace

import pytest

from prismaquant import deepseek_v41_prompt_encoding as deepseek_v41_encoding
from prismaquant.on_policy_prompts import prompt_bank
from prismaquant.on_policy_sampling import HfTokenizer
from prismaquant.prompt_encoder import ModuleTokenizePromptEncoder, read_inert_source_py, resolve_prompt_encoder
from prismaquant.tokenizer_files import build_tokenizer_identity

SPEC = dict(kind="module_tokenize_prompt", module_path="encoding/encoding.py",
            encode_function="encode_messages", tokenize_function="tokenize_prompt",
            identity_paths=["encoding/encoding.py"], default_thinking_mode="chat",
            enabled_thinking_mode="thinking", default_reasoning_effort=75, require_completions_backend=True)
SOURCE = Path(deepseek_v41_encoding.__file__).read_bytes()


class Backend:
    tokens = ["<｜begin▁of▁sentence｜>", "<think>", "</think>", "｜DSML｜", "<｜ref｜>",
              "<｜User｜>", "<｜Assistant｜>", "<｜System｜>", "<｜end▁of▁sentence｜>"]

    def get_vocab_size(self, *, with_added_tokens):
        return 256

    def get_added_tokens_decoder(self):
        return dict(enumerate(self.tokens))

    def to_str(self):
        return json.dumps({"added_tokens": [dict(id=i, content=t) for i, t in enumerate(self.tokens)]})

    @classmethod
    def from_str(cls, data):
        assert json.loads(data)["added_tokens"] == []
        return cls()

    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return SimpleNamespace(ids=list(map(ord, text)))


class FastTokenizer:
    backend_tokenizer = Backend()


def thinking_ids(effort, text):
    prefix = f"Reasoning Effort: {effort} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
    return [0, 7, *map(ord, prefix), 5, *map(ord, text), 6, 1]


def tool_ids(schemas):
    # The fake tokenizer uses IDs 1 and 2 for thinking markers and 3 for DSML.
    template = """

## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<\x03 calls>" block like the following:

<\x03 calls>
<\x03 invoke name="$TOOL_NAME">
<\x03 parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</\x03 parameter>
...
</\x03 invoke>
<\x03 invoke name="$TOOL_NAME2">
...
</\x03 invoke>
</\x03 calls>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by \x01), you MUST output your complete reasoning inside \x01...\x02 BEFORE any tool calls or final response.

Otherwise, output directly after \x02 with tool calls or final response.

### Available Tool Schemas

{schemas}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
"""
    return list(map(ord, template.format(schemas=schemas)))


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text('{"model_type":"deepseek_v41"}')
    (tmp_path / "inference").mkdir()
    for name in ("model", "kernel", "convert", "engram", "generate"):
        (tmp_path / "inference" / f"{name}.py").write_bytes(b"raise AssertionError")
    (tmp_path / "tokenizer.json").write_bytes(b"{}")
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    (tmp_path / "encoding").mkdir()
    (tmp_path / SPEC["module_path"]).write_bytes(SOURCE)

    def load(directory, *, trust_remote_code):
        assert trust_remote_code is False
        return FastTokenizer()

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=load)))
    return tmp_path


def test_profile_binds_source_without_executing_it(checkpoint):
    path = checkpoint / SPEC["module_path"]
    identity = build_tokenizer_identity(checkpoint)
    assert identity["files"][SPEC["module_path"]]["sha256"] == "bd194ea0bb5f65f0ceb16d9c7264edcc78e7abfee39b3722d943813626c5487f"
    assert identity == build_tokenizer_identity(checkpoint, prompt_encoder=dict(SPEC, identity_paths=["encoding"]))
    path.write_text("raise RuntimeError('metadata must never run this')")
    assert build_tokenizer_identity(checkpoint)["content_sha256"] != identity["content_sha256"]
    path.unlink()
    with pytest.raises(FileNotFoundError):
        build_tokenizer_identity(checkpoint)
    (checkpoint / "config.json").write_text('{"model_type":"deepseek_v41","text_config":{"model_type":"unmatched"}}')
    assert resolve_prompt_encoder(checkpoint) is None


def test_external_module_fails_before_execution_or_hashing(checkpoint):
    nested = checkpoint / "nested"
    nested.mkdir()
    (nested / "encoding").symlink_to(checkpoint / "encoding")
    for resolve in (resolve_prompt_encoder, build_tokenizer_identity):
        with pytest.raises(ValueError, match="symlink"):
            resolve(nested, prompt_encoder=SPEC)


@pytest.mark.parametrize("alias", ["encoding", "encoding/encoding.py", "config.json"])
def test_internal_symlink_refused(checkpoint, alias):
    path = checkpoint / alias
    real = path.rename(path.with_name("real"))
    path.symlink_to(real)
    for resolve in (resolve_prompt_encoder, build_tokenizer_identity):
        with pytest.raises(ValueError, match="symlink"):
            resolve(checkpoint)


@pytest.mark.parametrize("name", ["../encoding.py", "encoding/../encoding/encoding.py", "/encoding.py",
                                  r"encoding\encoding.py", "C:/encoding.py"])
def test_inert_source_refuses_traversal(checkpoint, name):
    with pytest.raises(ValueError, match="relative path"):
        read_inert_source_py(checkpoint, name, "a" * 64)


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
                assert ids == thinking_ids(75, text)
            elif domain == "tool_use":
                schemas = "\n".join(json.dumps(tool["function"], sort_keys=True) for tool in row["tools"])
                assert ids == [0, 7, *tool_ids(schemas), 5, *map(ord, text), 6, 2]
            else:
                assert ids == [0, 5, *map(ord, text), 6, 2]
        assert bank == original
        assert list(folder.iterdir()) == [checkpoint / SPEC["module_path"]]
        assert not (checkpoint / "__pycache__").exists()
    finally:
        checkpoint.chmod(0o700)
        folder.chmod(0o755)


def test_literal_markers_and_tool_arguments_keep_their_roles(checkpoint):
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
    invocation = ('\n\n<\x03 calls>\n<\x03 invoke name="lookup">\n'
                  '<\x03 parameter name="q" string="true">city</\x03 parameter>\n</\x03 invoke>\n</\x03 calls>')
    expected = [7, *map(ord, "sys"), *tool_ids('{"name": "lookup"}'), 5, *map(ord, literal), 6, 2,
                *map(ord, invocation), 8, 5, *map(ord, f"<tool_result>{literal}</tool_result>"), 6, 2]
    assert model.render(messages, tools, kwargs) == expected
    assert (messages, tools, kwargs) == original
    thinking = model.render(messages, tools, {"enable_thinking": True, "drop_thinking": False})
    assert "why" in "".join(map(chr, thinking))
    messages[0]["tools"] = list(tools)
    assert model.render(messages, tools, kwargs) == expected
    with pytest.raises(ValueError, match="conflicting tools"):
        model.render(messages, [{"type": "function", "function": {"name": "other"}}], kwargs)


def test_explicit_mode_and_invalid_options(checkpoint):
    encoder = resolve_prompt_encoder(checkpoint)
    def render(**kwargs):
        return encoder.render(FastTokenizer(), [{"role": "user", "content": "a"}], [], kwargs)
    assert render(enable_thinking=False) == [0, 5, 97, 6, 2]
    assert render(thinking_mode="thinking") == thinking_ids(75, "a")
    assert render(thinking_mode="thinking", reasoning_effort=20) == thinking_ids(20, "a")
    assert render(enable_thinking=True, reasoning_effort="low") == thinking_ids(50, "a")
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
def test_invalid_token_ids_refuse(checkpoint, bad, monkeypatch):
    monkeypatch.setattr(deepseek_v41_encoding, "tokenize_prompt", lambda *args: bad)
    with pytest.raises(ValueError, match="token IDs"):
        resolve_prompt_encoder(checkpoint).render(FastTokenizer(), [], [], {})
