"""Producer Git and package identity used by AURA and its checkpoints."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

from prismaquant.digests import LengthFramedSourceSha256

from .producer_identity import (
    read_producer_git_commit,
    read_producer_git_head_commit,
    read_producer_package_sha256,
    read_producer_source_profile,
)


def producer_git_commit() -> str | None:
    return read_producer_git_commit(package_file=__file__)


def producer_git_head_commit() -> str | None:
    return read_producer_git_head_commit(package_file=__file__)


def producer_package_sha256(package_root: Path | None = None) -> str:
    return read_producer_package_sha256(
        package_root, package_file=__file__, hasher_cls=LengthFramedSourceSha256
    )


def _production_cache_source_profile(package_root: Path | None = None) -> tuple[str, dict[str, str]]:
    return read_producer_source_profile(
        package_root, package_file=__file__, hasher_cls=LengthFramedSourceSha256
    )


#: The sources whose bytes an AURA checkpoint's commit certifies: the cost
#: passes, the journal (identity, manifest and unit codecs, resume admission),
#: the price step (unit restore and capture, joint row completion) and this
#: recipe. The whole-package digest below binds every other module.
CHECKPOINT_PRODUCER_SOURCES = (
    "prismaquant/aura_cost.py",
    "prismaquant/aura_checkpoint_journal.py",
    "prismaquant/joint_price_step.py",
    "prismaquant/aura_provenance.py",
)


def checkpoint_git_commit() -> str:
    commit = producer_git_commit()
    if commit is None:
        raise RuntimeError("AURA checkpoint identity cannot resolve git commit")
    if os.environ.get("PRISMAQUANT_IDENTITY_GIT_COMMIT"):
        return commit
    repo_root = Path(__file__).resolve().parents[1]
    clean = subprocess.run(
        ["git", "diff", "--name-only", "--exit-code", commit, "--",
         *CHECKPOINT_PRODUCER_SOURCES],
        cwd=repo_root,
        stdout=subprocess.PIPE,
        text=True,
        check=False,
        timeout=10,
    )
    if clean.returncode != 0:
        drifted = (clean.stdout.split() if clean.returncode == 1 else []) or list(
            CHECKPOINT_PRODUCER_SOURCES)
        names = ", ".join(Path(path).name for path in drifted)
        refusal = RuntimeError(
            f"AURA checkpoint git identity is not exact: {names} "
            f"{'differs' if len(drifted) == 1 else 'differ'} from commit "
            f"{commit}; commit it before checkpoint/resume"
        )
        if clean.returncode != 1:
            raise refusal
        # Only status one reports source drift. Git errors still refuse.
        from prismaquant.dev_mode import seal_check

        seal_check(
            "AURA checkpoint producer source", commit, "changed working tree",
            where=", ".join(drifted), refusal=refusal,
        )
    return commit
