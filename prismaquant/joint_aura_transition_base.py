"""The byte-identical helpers the three closed joint source transitions share.

``joint_aura_retained_budget_transition``, ``joint_aura_run_transition`` and
``joint_aura_source_transition`` each carried their own copy of these spellings;
they now import them from here. Each transition passes its own sealed tables,
contract and capability type at call time, so a sibling's never move its proof.
The sealed source proofs pin each transition's own contract and rewrite table,
and those tables describe the campaign branch, not ``main`` (see
``docs/design/joint_run_source_transition_2026-09-18.md``), so moving a helper
here changes no sealed bytes: every body below is what the twins carried. ``_actual_execution`` takes the caller's own
``source_proof`` and the caller-side repo root, so each module's proof and
its ``__file__``-derived root still bind exactly as before.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import weakref

from .digests import DIRECT_UTF8_STRICT, LengthFramedSourceSha256, bytes_sha256hex, file_sha256hex


_COMMIT = r"[0-9a-f]{40}|[0-9a-f]{64}"
_BYTES = ("producer_source_sha256", "reconstructed_source_sha256", "transition_module_sha256")
PREPARED_SCHEMA = "prismaquant.tessera_joint_aura.prepared.v3"


def _require(ok, message):
    if not ok:
        raise ValueError(f"joint source transition: {message}")


def load_source_rewrites(path, sha256):
    """Read the pinned old and new source strings as data."""
    raw = path.read_bytes()
    _require(bytes_sha256hex(raw) == sha256, f"source rewrite data bytes changed: {path.name}")
    return json.loads(raw)


def package_files(root):
    """Each hashed file under the package root, as (name, bytes), in proof order."""
    for path in sorted(root.rglob("*")):
        if (not path.is_file() or "__pycache__" in path.relative_to(root).parts
                or path.suffix in {".pyc", ".pyo"}):
            continue
        yield path.relative_to(root).as_posix(), path.read_bytes()


def reconstruct_source(root, *, new_files, rewrites, contract, module):
    """Reverse the exact snippets, omit the new files: the old package must hash to the contract."""
    current, original = LengthFramedSourceSha256(), LengthFramedSourceSha256()
    seen = set()
    for name, payload in package_files(root):
        current.update(name, payload)
        if name in new_files:
            seen.add(name)
            continue
        for old, new in reversed(rewrites.get(name, ())):
            _require(payload.count(new.encode()) == 1, f"unapproved or missing source hunk in {name}")
            payload = payload.replace(new.encode(), old.encode(), 1)
            seen.add(name)
        original.update(name, payload)
    _require(seen == set(rewrites) | new_files, "incomplete source proof")
    _require(original.hexdigest() == contract["source_sha256"], "unapproved producer package change")
    return {"producer_source_sha256": current.hexdigest(),
            "reconstructed_source_sha256": original.hexdigest(),
            "transition_module_sha256": file_sha256hex(root / module)}


def write_receipt(receipt, output):
    """Create once; the receipt is never rewritten."""
    raw = DIRECT_UTF8_STRICT.encoded(receipt) + b"\n"
    with Path(output).open("xb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    return {"path": str(output), "sha256": bytes_sha256hex(raw)}


def read_bound_receipt(bound_receipt, *, fields, schema, version, contract):
    """The bound receipt's parsed fields and bytes, under exactly one closed contract."""
    path = _bound(bound_receipt, "transition receipt")
    raw = path.read_bytes()
    _require(bytes_sha256hex(raw) == bound_receipt["sha256"], "receipt changed during read")
    receipt = json.loads(raw)
    _require(isinstance(receipt, dict) and set(receipt) == fields, "unexpected receipt fields")
    _require(receipt["schema"] == schema and receipt["version"] == version and receipt["original"] == contract,
             "unapproved transition contract")
    return receipt, raw


def load_prepared_record(bindings, *, plan_sha256, contract):
    """The sealed PREPARED record, made by the contract's source against ``plan_sha256``."""
    prepared = json.loads(_bound(bindings["prepared"], "prepared").read_bytes())
    _bound(bindings["campaign_identity"], "campaign identity")
    _require(prepared.get("schema") == PREPARED_SCHEMA and prepared.get("status") == "complete",
             "prepared completion")
    _require(prepared.get("implementation_sha256") == contract["source_sha256"], "prepared source mismatch")
    _require(prepared.get("plan_sha256") == plan_sha256, "prepared plan mismatch")
    _require(prepared.get("measured_cells") == contract["measured_cells"], "prepared cell count mismatch")
    cache = prepared.get("production_cache")
    _require(isinstance(cache, dict) and cache.get("sha256") == contract["production_cache_sha256"],
             "PWC binding mismatch")
    _bound(cache, "prepared production cache")
    return prepared


def unit_provenance(checkpoint_dir, manifest, provenance, observed_git_commit):
    """Every manifest unit must carry ``provenance``; the count and the commit join it."""
    from .cost_stage_checkpoint import (unit_path as _aura_unit_checkpoint_path)
    from .aura_checkpoint_journal import (load_unit as _load_aura_unit_checkpoint)
    root = Path(checkpoint_dir)
    count = 0
    for row in manifest["units"]:
        name = row["qname"]
        path = _aura_unit_checkpoint_path(root, name)
        _require(path.is_file(), f"missing unit checkpoint: {name}")
        state = _load_aura_unit_checkpoint(path, qname=name, identity_sha256=manifest["identity_sha256"])
        _require(state.get("execution_provenance") == provenance,
                 f"unit lacks bound execution provenance: {name}")
        count += 1
    return {**provenance, "units": count, "observed_git_commit": observed_git_commit}


#: Each verified transition type, mapped by its own module to that module's verifier.
VERIFIERS = {}
#: Every capability a loader issued; ``require_issued_transition`` also requires its exact type.
_ISSUED = weakref.WeakSet()


def issue_transition(value):
    _ISSUED.add(value)
    return value


def require_issued_transition(value, kind, *, checkpoint_dir, resume, joint_activation):
    """An issued ``kind`` capability, used by the joint resume it is bound to, with unchanged receipt bytes."""
    _require(type(value) is kind and value in _ISSUED, "transition must be issued by the verified receipt loader")
    _require(resume is True and joint_activation is True and checkpoint_dir is not None and
             Path(checkpoint_dir).resolve() == Path(value._checkpoint_dir),
             "transition is restricted to bound joint resume")
    _require(file_sha256hex(value._receipt_path) == value._receipt_sha256, "admitted receipt bytes changed")


def verify_issued_transition(value, **kwargs):
    verify = VERIFIERS.get(type(value))
    _require(verify is not None, "transition must be issued by the verified receipt loader")
    return verify(value, **kwargs)


def _bound(record, label):
    _require(isinstance(record, dict) and set(record) == {"path", "sha256"},
             f"{label} requires independently bound path/SHA256")
    path = Path(record["path"])
    _require(path.is_file() and file_sha256hex(path) == record["sha256"], f"{label} bytes changed")
    return path


def actual_execution(source_proof, repo_root):
    """The package that is executing: its bytes, and the commit it runs as.

    ``source_proof`` is the caller's own proof builder; ``repo_root`` is the
    caller-side ``Path(__file__).resolve().parents[1]``. ``_checkpoint_git_commit``
    is the identity the checkpoint manifest will carry: the override when the
    launcher supplied one, else git's answer with its exactness check, else a
    refusal. Whichever it is, it must be the sealed checkout's own HEAD; a
    caller-chosen label is refused here.
    """
    observed = checkout_head_commit(repo_root)
    from .aura_provenance import (checkpoint_git_commit as _checkpoint_git_commit)
    commit = _checkpoint_git_commit()
    _require(commit == observed, "checkpoint Git identity contradicts the sealed checkout HEAD")
    return {"git_commit": commit, **source_proof()}


def _bytes_identity(execution):
    _require(isinstance(execution, dict) and all(
        isinstance(execution.get(key), str) and len(execution[key]) == 64 for key in _BYTES),
        "execution record lacks the package byte identity")
    return {key: execution[key] for key in _BYTES}


def checkout_head_commit(repo_root):
    """The sealed checkout's HEAD commit, read as files.

    The campaign image carries no git binary. A PrismaBuild checkout is
    detached at its snapshot commit (``.git/HEAD`` holds the id); a developer
    worktree may hold ``ref: refs/heads/...`` resolved through the loose ref,
    the common directory of a linked worktree, or ``packed-refs``.
    """
    root = Path(repo_root)
    git = root / ".git"
    if git.is_file():
        pointer = git.read_text().strip()
        _require(pointer.startswith("gitdir: "), "unreadable .git pointer")
        git = Path(pointer[len("gitdir: "):])
        if not git.is_absolute():
            git = root / git
    _require(git.is_dir() and (git / "HEAD").is_file(), "no sealed Git checkout at the package root")
    head = (git / "HEAD").read_text().strip()
    if re.fullmatch(_COMMIT, head):
        return head
    _require(head.startswith("ref: "), "unreadable HEAD")
    ref = head[len("ref: "):]
    common = git
    if (git / "commondir").is_file():
        common = (git / (git / "commondir").read_text().strip()).resolve()
    for candidate in (git / ref, common / ref):
        if candidate.is_file():
            value = candidate.read_text().strip()
            _require(re.fullmatch(_COMMIT, value) is not None, f"unreadable ref {ref}")
            return value
    packed = common / "packed-refs"
    if packed.is_file():
        for line in packed.read_text().splitlines():
            if not line or line[0] in "#^":
                continue
            value, _, name = line.partition(" ")
            if name == ref and re.fullmatch(_COMMIT, value):
                return value
    _require(False, f"HEAD ref {ref} is unresolved")


def _committed_package(repo_root):
    """Creating a receipt is a producer act: the package must be committed and clean."""
    try:
        status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all", "--", "prismaquant"],
                                cwd=repo_root, check=True, capture_output=True, text=True, timeout=10).stdout
        parent = subprocess.run(["git", "rev-parse", "HEAD^"], cwd=repo_root, check=True,
                                capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        _require(False, f"creating a transition requires git and a committed checkout: {exc}")
    _require(not status.strip(), "producer package must be committed and clean")
    _require(re.fullmatch(_COMMIT, parent) is not None, "unreadable parent commit")
    # A PrismaBuild snapshot commit exists only in its bundle; its parent is
    # the branch commit a reader can find. Recorded, never compared.
    return {"git_parent_commit": parent}
