"""Profile-selected prompt rendering and its tokenizer identity, without torch."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path, PureWindowsPath
from types import ModuleType

from . import model_structure_metadata
from .contract_checks import Contract, exact_json_equals
from .digests import bytes_sha256hex
from .file_identity import durable_package_path

_CHECK = Contract(prefix="prompt_encoder: ")
_FIELDS = frozenset({
    "kind", "module_path", "encode_function", "tokenize_function", "identity_paths",
    "default_thinking_mode", "enabled_thinking_mode", "default_reasoning_effort",
    "require_completions_backend",
})


def _checkpoint_encoder(root, spec):
    if spec is not None:
        return spec
    path = root / "config.json"
    try:
        path.lstat()
    except FileNotFoundError:
        return None
    config = _CHECK.mapping(json.loads(path.read_bytes()), where="config.json")
    doc = model_structure_metadata.checkpoint_structure_document(config, config.get("text_config") or config)
    if doc is not None and "prompt_encoder" in doc:
        return _CHECK.mapping(doc["prompt_encoder"], where="prompt_encoder")
    return None


def _member(root, name):
    path = Path(_CHECK.string(name, where="path"))
    if not path.parts or path.is_absolute() or ".." in path.parts or "\\" in name or PureWindowsPath(name).drive:
        _CHECK.fail(f"expected a relative path inside the model directory, got {name!r}")
    target = (root / path).resolve(strict=True)
    if root not in target.parents:
        _CHECK.fail(f"{name!r} escapes the model directory")
    return target


def checkpoint_reference_impl_files(directory, config=None):
    """Hash the declared reference files without importing checkpoint code."""
    root = Path(directory).resolve(strict=True)
    if config is None:
        config = json.loads((root / "config.json").read_bytes())
    files = {}
    spec = model_structure_metadata.checkpoint_capabilities(config)
    for name in spec.reference_impl_files:
        path = _member(root, name)
        _CHECK.require(path.is_file(), f"invalid reference implementation file {name!r}")
        files[name] = bytes_sha256hex(path.read_bytes())
    return files


def _identity_files(root, names):
    """Keep the declared names, including aliases, but check every link before descent."""
    def visit(name, ancestors):
        path = _member(root, name)
        name = Path(name).as_posix()
        if path.is_file():
            yield name
        elif path.is_dir() and path not in ancestors:
            for child in sorted(path.iterdir()):
                if durable_package_path(Path(child.name)):
                    yield from visit(f"{name}/{child.name}", ancestors | {path})
        else:
            _CHECK.fail(f"invalid or cyclic identity path {name!r}")

    _CHECK.require(isinstance(names, (list, tuple)), "identity paths must be an array")
    return tuple(name for entry in names for name in visit(entry, set()))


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
    module = _member(root, spec["module_path"])
    _CHECK.require(module.is_file(), "module_path must name a regular file")
    names = spec["identity_paths"]
    _CHECK.require(isinstance(names, list) and names, "identity_paths must be a non-empty array")
    files = _identity_files(root, names)
    _CHECK.require(Path(spec["module_path"]).as_posix() in files, "identity_paths must include module_path")
    return module, files


def resolve_tokenizer_extra_paths(model_dir, *, prompt_encoder=None, extra_paths=()):
    """Return checkpoint-relative file names without executing checkpoint code."""
    root = Path(model_dir).resolve(strict=True)
    spec = _checkpoint_encoder(root, prompt_encoder)
    files = () if spec is None else _module_files(root, spec)[1]
    return files + _identity_files(root, extra_paths)


def resolve_prompt_encoder(model_dir, *, prompt_encoder=None):
    spec = _checkpoint_encoder(Path(model_dir), prompt_encoder)
    return None if spec is None else ModuleTokenizePromptEncoder(model_dir, spec)


class ModuleTokenizePromptEncoder:
    """Load a trusted checkpoint module once. Keep its prompt object intact until tokenization."""

    def __init__(self, model_dir, spec):
        path, _ = _module_files(Path(model_dir).resolve(strict=True), spec)
        self.spec = dict(spec, module_path=Path(spec["module_path"]).as_posix())
        self.require_completions_backend = spec["require_completions_backend"]
        source = path.read_bytes()
        self.module_sha256 = bytes_sha256hex(source)
        module = ModuleType(path.stem)
        module.__file__ = str(path)
        exec(compile(source.decode("utf-8"), str(path), "exec", dont_inherit=True), vars(module))
        self._encode = getattr(module, spec["encode_function"], None)
        self._tokenize = getattr(module, spec["tokenize_function"], None)
        _CHECK.require(callable(self._encode) and callable(self._tokenize),
                       "encode_function and tokenize_function must be callable")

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
