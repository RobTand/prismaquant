"""Profile-selected prompt rendering and its tokenizer identity, without torch."""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path, PureWindowsPath
import stat
import sys

from . import model_structure_metadata
from .contract_checks import Contract, exact_json_equals
from .dag_federated_contracts import (
    CampaignTrustPolicy, validate_vendored_prompt_encoder_pin, verify_inert_source_py_bytes,
)
from .digests import bytes_sha256hex
from .file_identity import durable_package_path

_CHECK = Contract(prefix="prompt_encoder: ")
_FIELDS = frozenset({
    "kind", "module_path", "encode_function", "tokenize_function", "identity_paths",
    "default_thinking_mode", "enabled_thinking_mode", "default_reasoning_effort",
    "require_completions_backend",
})


def _checkpoint_profile(root):
    try:
        raw = _read_member(root, "config.json")
    except FileNotFoundError:
        return None
    config = _CHECK.mapping(json.loads(raw), where="config.json")
    return model_structure_metadata.checkpoint_structure_document(config, config.get("text_config") or config)


def _checkpoint_encoder(root, spec):
    if spec is not None:
        return spec
    doc = _checkpoint_profile(root)
    if doc is not None and "prompt_encoder" in doc:
        return _CHECK.mapping(doc["prompt_encoder"], where="prompt_encoder")
    return None


def _member(root, name):
    path = Path(_CHECK.string(name, where="path"))
    if not path.parts or path.is_absolute() or ".." in path.parts or "\\" in name or PureWindowsPath(name).drive:
        _CHECK.fail(f"expected a relative path inside the model directory, got {name!r}")
    target = root
    for part in path.parts:
        target /= part
        _CHECK.require(not stat.S_ISLNK(target.lstat().st_mode), f"{name!r} contains a symlink (escapes model directory)")
    if path.suffix.lower() == ".py":
        _CHECK.require(not any(Path(entry).resolve() in target.parents for entry in sys.path if isinstance(entry, str)),
                       "checkpoint Python must stay outside the import path")
    return target


def _read_member(root, name):
    fd = os.open(_member(root, name), os.O_RDONLY | os.O_NOFOLLOW)
    try:
        _CHECK.require(stat.S_ISREG(os.fstat(fd).st_mode), f"expected a regular file at {name}")
    except BaseException:
        os.close(fd)
        raise
    with os.fdopen(fd, "rb") as stream:
        return stream.read()


def read_inert_source_py(root, name, expected_sha256, profile_id: str = "deepseek_v41") -> bytes:
    """Read one approved Python file for identity or export. Never import it."""
    _CHECK.sha256(expected_sha256, where="source pin")
    _CHECK.require(_CHECK.string(name, where="path").lower().endswith(".py"), "expected a Python source file")
    source = _read_member(Path(root).resolve(strict=True), name)
    verify_inert_source_py_bytes(CampaignTrustPolicy.audited_profile(profile_id), source,
                                 expected_sha256=expected_sha256, source_on_import_path=False)
    return source


def checkpoint_reference_impl_files(directory, config=None, *, expected=None):
    """Hash the declared reference files without importing checkpoint code."""
    root = Path(directory).resolve(strict=True)
    if config is None:
        config = json.loads(_read_member(root, "config.json"))
    files = {}
    spec = model_structure_metadata.checkpoint_capabilities(config)
    for name in spec.reference_impl_files:
        if expected is not None and name.lower().endswith(".py"):
            read_inert_source_py(root, name, expected.get(name))
            files[name] = expected[name]
            continue
        files[name] = bytes_sha256hex(_read_member(root, name))
    return files


def _identity_files(root, names):
    """Reject symbolic links before descent."""
    def visit(name):
        path = _member(root, name)
        name = Path(name).as_posix()
        if path.is_file():
            yield name
        elif path.is_dir():
            for child in sorted(path.iterdir()):
                if durable_package_path(Path(child.name)):
                    yield from visit(f"{name}/{child.name}")
        else:
            _CHECK.fail(f"invalid identity path {name!r}")

    _CHECK.require(isinstance(names, (list, tuple)), "identity paths must be an array")
    return tuple(name for entry in names for name in visit(entry))


def _module_files(root, spec):
    _CHECK.exact_mapping(spec, keys=_FIELDS, where="prompt_encoder")
    _CHECK.require(spec["kind"] == "module_tokenize_prompt", f"unknown kind {spec['kind']!r}")
    for key in ("encode_function", "tokenize_function"):
        _CHECK.require(_CHECK.string(spec[key], where=key).isidentifier(), f"invalid {key}")
    for key in ("default_thinking_mode", "enabled_thinking_mode"):
        _CHECK.string(spec[key], where=key)
    _CHECK.require(spec["default_thinking_mode"] != spec["enabled_thinking_mode"], "thinking modes must differ")
    _CHECK.integer(spec["default_reasoning_effort"], where="default_reasoning_effort", minimum=1, maximum=100)
    _CHECK.require(type(spec["require_completions_backend"]) is bool, "require_completions_backend must be boolean")
    names = spec["identity_paths"]
    _CHECK.require(isinstance(names, list) and names, "identity_paths must be a non-empty array")
    files = _identity_files(root, names)
    module = _CHECK.string(spec["module_path"], where="module_path")
    _CHECK.require(module in files, "identity_paths must include module_path")
    return files


def resolve_tokenizer_extra_paths(model_dir, *, prompt_encoder=None, extra_paths=()):
    """Return checkpoint-relative file names without executing checkpoint code."""
    root = Path(model_dir).resolve(strict=True)
    spec = _checkpoint_encoder(root, prompt_encoder)
    files = () if spec is None else _module_files(root, spec)
    return files + _identity_files(root, extra_paths)


def resolve_prompt_encoder(model_dir, *, prompt_encoder=None):
    spec = _checkpoint_encoder(Path(model_dir).resolve(strict=True), prompt_encoder)
    return None if spec is None else ModuleTokenizePromptEncoder(model_dir, spec)


class ModuleTokenizePromptEncoder:
    """Use only the reviewed package module. Keep the prompt intact until tokenization."""

    def __init__(self, model_dir, spec):
        root = Path(model_dir).resolve(strict=True)
        _module_files(root, spec)
        profile = _checkpoint_profile(root)
        _CHECK.require(profile is not None and exact_json_equals(profile.get("prompt_encoder"), spec),
                       "prompt encoder has no matching audited profile")
        pin = model_structure_metadata.vendored_prompt_encoder_pin(profile)
        module = validate_vendored_prompt_encoder_pin(
            pin, policy=CampaignTrustPolicy.audited_profile(profile["id"]),
            upstream_relpath=spec["module_path"], upstream_source=_read_member(root, spec["module_path"]),
            vendored_source=Path(__file__).with_name("deepseek_v41_prompt_encoding.py").read_bytes(),
            source_on_import_path=False)
        _CHECK.require(module == "prismaquant.deepseek_v41_prompt_encoding"
                       and spec["encode_function"] == "encode_messages" and spec["tokenize_function"] == "tokenize_prompt",
                       "unapproved prompt encoder")
        from .deepseek_v41_prompt_encoding import encode_messages, tokenize_prompt

        self.spec = dict(spec)
        self.require_completions_backend = spec["require_completions_backend"]
        self.module_sha256 = pin.upstream_sha256
        self._encode = encode_messages
        self._tokenize = tokenize_prompt

    def _options(self, template_kwargs):
        options = dict(template_kwargs)
        for key in ("enable_thinking", "drop_thinking", "add_default_bos_token"):
            if key in options:
                _CHECK.require(type(options[key]) is bool, f"{key} must be boolean")
        enabled = self.spec["enabled_thinking_mode"]
        default = self.spec["default_thinking_mode"]
        thinking = options.pop("enable_thinking", False)
        mode = options.pop("thinking_mode", enabled if thinking else default)
        _CHECK.require(mode in (enabled, default), f"invalid thinking_mode {mode!r}")
        effort = options.pop("reasoning_effort", self.spec["default_reasoning_effort"] if mode == enabled else None)
        if effort is not None:
            _CHECK.require(mode == enabled, f"reasoning_effort requires thinking_mode={enabled!r}")
            if effort not in ("low", "high", "max"):
                _CHECK.integer(effort, where="reasoning_effort", minimum=1, maximum=100)
        unknown = options.keys() - {"drop_thinking", "add_default_bos_token"}
        _CHECK.require(not unknown, f"unsupported template_kwargs {unknown}")
        return dict(thinking_mode=mode, reasoning_effort=effort, **options)

    def render(self, tokenizer, messages, tools, template_kwargs) -> list[int]:
        prepared = deepcopy(list(messages))
        if tools:
            if not prepared or prepared[0]["role"] != "system":
                prepared.insert(0, {"role": "system", "content": ""})
            system = prepared[0]
            if "tools" in system and not exact_json_equals(system["tools"], tools):
                _CHECK.fail("conflicting tools in the initial system message")
            system["tools"] = deepcopy(list(tools))
        prompt = self._encode(prepared, **self._options(template_kwargs))
        ids = self._tokenize(prompt, tokenizer)
        if not isinstance(ids, list) or not ids or any(type(t) is not int or t < 0 for t in ids):
            _CHECK.fail("tokenize_function must return a non-empty list of non-negative token IDs")
        return ids
