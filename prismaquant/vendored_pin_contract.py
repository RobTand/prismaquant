"""Leaf contract for audited vendored prompt encoder pins."""
from __future__ import annotations

from dataclasses import dataclass
import re

from .contract_checks import Contract

_check = Contract(prefix="federated: ")


def _repo_member(name: object) -> str:
    path = _check.string(name, where="repository path")
    _check.require("\\" not in path and ":" not in path and all(
        part not in ("", ".", "..") for part in path.split("/")), "invalid repository path")
    return path


@dataclass(frozen=True)
class VendoredPromptEncoderPin:
    profile_id: str
    upstream_relpath: str
    upstream_sha256: str
    vendored_module_path: str

    def __post_init__(self) -> None:
        _check.string(self.profile_id, where="profile_id")
        _check.require(_repo_member(self.upstream_relpath).endswith(".py"), "invalid upstream Python path")
        _check.sha256(self.upstream_sha256, where="upstream_sha256")
        module = _check.string(self.vendored_module_path, where="vendored_module_path")
        _check.require(
            re.fullmatch(r"prismaquant\.(?:vendored(?:\.[A-Za-z_]\w*)+|[A-Za-z_]\w*_prompt_encoding)",
                         module, re.ASCII)
            and not module.endswith(".py"),
            "expected a prismaquant.vendored module",
        )
