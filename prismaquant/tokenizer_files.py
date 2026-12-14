"""Local tokenizer file identity shared by probes, campaigns, and teacher payloads."""
from __future__ import annotations

import os
from pathlib import Path

from .digests import DIRECT_UTF8_STRICT, file_sha256hex
from .prompt_encoder import resolve_tokenizer_extra_paths


TOKENIZER_IDENTITY_SCHEMA = "prismaquant.tokenizer_identity/1"

_TOKENIZER_FILENAMES = (
    "added_tokens.json",
    "chat_template.json",
    "chat_template.jinja",
    "merges.txt",
    "sentencepiece.bpe.model",
    "special_tokens_map.json",
    "spiece.model",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "vocab.json",
)


def build_tokenizer_identity(model_dir: str | os.PathLike, *, prompt_encoder=None, extra_paths=()) -> dict[str, object]:
    """Bind local tokenizer files, chat templates and declared prompt encoder files."""
    root = Path(model_dir).resolve(strict=True)
    files: dict[str, dict[str, object]] = {}
    paths = [root / name for name in _TOKENIZER_FILENAMES]
    for directory in ("chat_templates", "additional_chat_templates", "tokenizer-compat"):
        paths.extend(sorted((root / directory).rglob("*")))
    names = [path.relative_to(root).as_posix() for path in paths if path.is_file()]
    names.extend(resolve_tokenizer_extra_paths(root, prompt_encoder=prompt_encoder, extra_paths=extra_paths))
    for name in dict.fromkeys(names):
        path = (root / name).resolve(strict=True)
        if root not in path.parents:
            raise ValueError(f"tokenizer file {name!r} escapes the model directory")
        files[name] = {"bytes": path.stat().st_size, "sha256": file_sha256hex(path)}
    if not files:
        raise ValueError(f"no tokenizer files found under {root}")
    value_bearing = {"files": files}
    return {
        "schema": TOKENIZER_IDENTITY_SCHEMA,
        "content_sha256": DIRECT_UTF8_STRICT.sha256(value_bearing),
        **value_bearing,
    }
