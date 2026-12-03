#!/usr/bin/env python3
"""Install the Tessera the pin names into an interpreter, and check the bytes.

GitHub CI checks out ``RobTand/tessera`` at the commit
``tools/resolve_tessera_dev_pin.py`` prints and runs
``pip install --no-deps`` on that directory.  Nothing did the same for the
fleet interpreters, so ``/home/rob/venvs/pq-cpu312`` sat on a Tessera from an
ancestor of the pin: answer-equivalent, different bytes, and every
byte-identity assertion red on fleet workers while green in CI (issue #455).

This is that missing step, written so a re-pin can carry it.  A re-pin is
already a reviewed change to the pin JSON and the module constants together;
run this on the same change and the fleet moves with them instead of behind
them.

The pin is read the way the resolver reads it -- parsed out of
``prismaquant/tessera_runtime_contract.py`` -- so this tool imports neither
PrismaQuant nor Tessera and runs on an interpreter that has neither.

**The pin names a commit, and the check has to be the commit.**  An earlier
version of this tool compared the packaged ``runtime_contract.json`` alone and
stopped there.  That file is one file in the commit's tree, and two commits can
publish identical contract bytes while differing everywhere else -- tessera#437
rewrites the window encoder and leaves the contract untouched -- so a
contract-only gate reports "already the reviewed bytes" for a re-pin whose
entire content is new encoder code, and leaves the old encoder installed.  What
is compared now is a digest over the installed ``tessera`` package's own files
as well, taken under ``-I`` so it is the installed distribution answering and
not a checkout that happens to be on ``PYTHONPATH``.  The version string is no
check at all: the pin's version is static ``0.1.0`` and so was the stale
install's.

Usage::

    python tools/provision_tessera_pin.py --python /home/rob/venvs/pq-cpu312/bin/python

By default the source is materialised under ``/mnt/shared/tessera-pins/<commit>``
from a local Tessera clone.  That directory is a cache and not a
content-addressed store, whatever its name suggests: an interrupted ``tar``
leaves one with the right name and some of the right files.  So each tree is
written beside a manifest of its own digest, published with an atomic
``os.replace``, and reused only while it still digests to what the manifest
says.  A tree with no manifest is not assumed wrong: it is compared against a
fresh ``git archive`` and, when the bytes are the commit's, attested where it
stands.  Only a tree that neither holds its manifest nor matches the archive is
replaced, and the old one is kept.  Both of those paths need the clone.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import tomllib
import zipfile
from fnmatch import fnmatch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIN_SOURCE = ROOT / "prismaquant" / "tessera_runtime_contract.py"
PIN_NAME = "TESSERA_DEV_PIN_COMMIT"
SHA_NAME = "TESSERA_DEV_PIN_CONTRACT_SHA256"
DEFAULT_PINS_ROOT = Path("/mnt/shared/tessera-pins")
#: A bare mirror on the shared mount, because a fleet worker has no
#: Tessera worktree and every worker must be able to archive the pin.
DEFAULT_CLONE = Path("/mnt/shared/tessera-source.git")
CONTRACT_IN_TREE = Path("src/tessera/serving/runtime_contract.json")
PACKAGE_IN_TREE = Path("src/tessera")
PYPROJECT_IN_TREE = Path("pyproject.toml")
DEFAULT_STAGING_ROOT = Path("/home/rob/tmp")


def _literal(name: str, source: Path = PIN_SOURCE) -> str:
    """The one literal ``name`` assignment in ``source``, as a string."""

    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    values: list[object] = []
    for node in tree.body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if any(
            isinstance(target, ast.Name) and target.id == name
            for target in targets
        ):
            values.append(ast.literal_eval(node.value))
    if len(values) != 1:
        raise SystemExit(f"{source}: expected exactly one literal {name}")
    value = values[0]
    if not isinstance(value, str):
        raise SystemExit(f"{source}: {name} is not a string literal")
    return value


def reviewed_pin(source: Path = PIN_SOURCE) -> tuple[str, str]:
    """The reviewed ``(commit, contract_sha256)`` pair."""

    commit = _literal(PIN_NAME, source)
    if re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        raise SystemExit(f"{source}: {PIN_NAME} must be a full lowercase Git SHA")
    sha = _literal(SHA_NAME, source)
    if re.fullmatch(r"[0-9a-f]{64}", sha) is None:
        raise SystemExit(f"{source}: {SHA_NAME} must be a lowercase sha256")
    return commit, sha


MANIFEST = ".pinned-source.json"
#: Compiled bytecode is not source and does not travel with a commit, so it is
#: excluded from every digest here.  A tree's identity would otherwise depend
#: on whether anything had imported it, which is how an encoder identity hash
#: once came to cover ``.pyc`` files.
SKIP_DIRS = {"__pycache__", ".git"}
#: Excluded by name: it is written into the tree it describes.
SKIP_NAMES = {MANIFEST}


def _raise_walk_error(exc: OSError) -> None:
    raise exc


def _reject_symlinks(root: Path, *, skip_dirs: frozenset[str] = frozenset({".git"})) -> None:
    """Refuse symlinks and non-regular files inside ``root`` with traversal errors fatal."""
    st = os.lstat(root)
    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f"symlink root refused: {root}")
    if not stat.S_ISDIR(st.st_mode):
        raise ValueError(f"non-directory root refused: {root}")
    root_str = str(root)
    for dirpath, dirnames, filenames in os.walk(root, onerror=_raise_walk_error, followlinks=False):
        for name in dirnames:
            full = os.path.join(dirpath, name)
            dst = os.lstat(full)
            if stat.S_ISLNK(dst.st_mode):
                raise ValueError(f"symlink directory refused: {full}")
            if not stat.S_ISDIR(dst.st_mode):
                raise ValueError(f"non-directory entry refused: {full}")
        if dirpath == root_str:
            dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs)
        else:
            dirnames.sort()
        for name in filenames:
            full = os.path.join(dirpath, name)
            fst = os.lstat(full)
            if stat.S_ISLNK(fst.st_mode):
                raise ValueError(f"symlink file refused: {full}")
            if not stat.S_ISREG(fst.st_mode):
                raise ValueError(f"non-regular file refused: {full}")


def _verify_readable_regular(full: str) -> None:
    """Confirm ``full`` is a readable regular file (never following symlinks or blocking)."""
    fd = os.open(full, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError(f"non-regular file refused: {full}")
    finally:
        os.close(fd)


def _ensure_user_writable(root: Path) -> None:
    """Grant owner write/exec bits on a private staging copy of a read-only source."""
    os.chmod(root, os.stat(root).st_mode | 0o700)
    for dirpath, dirnames, filenames in os.walk(root, onerror=_raise_walk_error, followlinks=False):
        for name in dirnames:
            full = os.path.join(dirpath, name)
            if not os.path.islink(full):
                os.chmod(full, os.stat(full).st_mode | 0o700)
        for name in filenames:
            full = os.path.join(dirpath, name)
            if not os.path.islink(full):
                os.chmod(full, os.stat(full).st_mode | 0o200)


def tree_digest(root: Path, skip=None) -> tuple[str, int]:
    """``(sha256 over the tree's paths and bytes, file count)``.

    Path-and-content, not content alone: a tree that lost a file entirely, and
    a tree whose bytes moved, are both things this has to see, and a digest
    over concatenated contents would miss a rename.
    """
    _reject_symlinks(root)
    entries: list[tuple[Path, Path]] = []
    root_str = str(root)
    for dirpath, dirnames, filenames in os.walk(root, onerror=_raise_walk_error, followlinks=False):
        if dirpath == root_str:
            dirnames[:] = sorted(d for d in dirnames if d != ".git")
        else:
            dirnames.sort()
        for name in filenames:
            full = os.path.join(dirpath, name)
            fst = os.lstat(full)
            if stat.S_ISLNK(fst.st_mode):
                raise ValueError(f"symlink file refused: {full}")
            if not stat.S_ISREG(fst.st_mode):
                raise ValueError(f"non-regular file refused: {full}")
            path = Path(full)
            rel = path.relative_to(root)
            if rel.parent.name == "__pycache__" and path.suffix in {".pyc", ".pyo"}:
                _verify_readable_regular(full)
                continue
            if rel.name in SKIP_NAMES:
                continue
            if skip is not None and skip(rel):
                continue
            entries.append((rel, path))
    entries.sort(key=lambda item: item[0])
    h = hashlib.sha256()
    n = 0
    for rel, path in entries:
        h.update(str(rel).encode("utf-8"))
        h.update(b"\0")
        h.update(hashlib.sha256(path.read_bytes()).hexdigest().encode("ascii"))
        h.update(b"\n")
        n += 1
    return h.hexdigest(), n


def unshipped_packages(source: Path) -> list[str]:
    """Dotted subpackages the pinned tree's build config does not install.

    Read from the tree rather than known here.  Tessera excludes
    ``tessera._dev*`` -- its own merge-suite and import-graph tooling, which
    lives under ``src/`` because ``tools/`` imports it by module name.  A
    digest that counted those five files would compare a 76-file source tree
    against a 71-file install and report drift on a correctly provisioned
    interpreter, every run, forever.  The exclusion is a fact about the build
    backend, so it is taken from the backend's own configuration; Tessera's
    ``tools/check_wheel.py`` proves it on the built artifact.
    """

    pyproject = source / PYPROJECT_IN_TREE
    if not pyproject.is_file():
        raise SystemExit(f"{source} carries no {PYPROJECT_IN_TREE}")
    config = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    find = (config.get("tool", {}).get("setuptools", {})
            .get("packages", {}).get("find", {}))
    return list(find.get("exclude", []))


_BUILD_WHEEL_SCRIPT = (
    "import sys\n"
    "extra = sys.argv[2]\n"
    "if extra and extra not in sys.path:\n"
    "    sys.path.insert(0, extra)\n"
    "from setuptools import build_meta\n"
    "print(build_meta.build_wheel(sys.argv[1]))\n"
)


def _package_skip(patterns: list[str], package: str = "tessera"):
    """A ``tree_digest`` predicate for those patterns, over package paths."""

    if not patterns:
        return None

    def skip(rel: Path) -> bool:
        dotted = ".".join((package, *rel.parts[:-1]))
        return any(fnmatch(dotted, pattern) for pattern in patterns)

    return skip


def package_digest(root: Path, unshipped: list[str] | None = None):
    """The digest of the ``tessera`` package alone, as an install would see it."""
    return tree_digest(root, _package_skip(unshipped or []))


def _build_wheel_package(source: Path, dest: Path) -> Path:
    """Build a wheel from a private copy of ``source`` and extract ``tessera/``.

    Using the real setuptools backend rather than re-implementing package-data,
    ``MANIFEST.in``, ``include-package-data``, ``exclude-package-data``, or
    recursive ``**`` globs keeps ``expected_identity`` identical to what
    ``pip install --no-deps --no-build-isolation`` actually installs.
    """
    if not (source / PYPROJECT_IN_TREE).is_file():
        raise SystemExit(f"{source} carries no {PYPROJECT_IN_TREE}")
    try:
        _reject_symlinks(source)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"{source}: {exc}") from exc
    import setuptools
    from setuptools import build_meta as _build_meta  # noqa: F401 - declares Bazel dep

    setuptools_root = str(Path(setuptools.__file__).resolve().parents[1])
    with tempfile.TemporaryDirectory(prefix="tessera-wheel-") as work:
        work_path = Path(work)
        copy = work_path / "tree"
        wheels = work_path / "wheels"
        wheels.mkdir()
        shutil.copytree(source, copy, symlinks=True, ignore=shutil.ignore_patterns(".git"))
        _ensure_user_writable(copy)
        done = subprocess.run(
            [sys.executable, "-B", "-c", _BUILD_WHEEL_SCRIPT,
             str(wheels), setuptools_root],
            cwd=copy, capture_output=True, text=True,
        )
        if done.returncode != 0:
            detail = (done.stderr or done.stdout).strip().splitlines()[-3:]
            raise SystemExit(f"{source}: wheel build failed: {' | '.join(detail)}")
        built = sorted(wheels.glob("*.whl"))
        if len(built) != 1:
            raise SystemExit(f"{source}: expected 1 wheel, got {len(built)}")
        with zipfile.ZipFile(built[0]) as archive:
            for info in archive.infolist():
                if info.is_dir():
                    continue
                if ((info.external_attr >> 16) & 0o170000) == 0o120000:
                    raise SystemExit(f"{built[0]}: symlink member {info.filename!r} refused")
                parts = Path(info.filename).parts
                if not parts or parts[0] != "tessera":
                    continue
                if Path(info.filename).is_absolute() or ".." in parts:
                    raise SystemExit(f"{built[0]}: unsafe wheel member {info.filename!r}")
                out = dest.joinpath(*parts)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(archive.read(info))
    pkg = dest / "tessera"
    if not pkg.is_dir():
        raise SystemExit(f"{source}: built wheel carries no tessera/ package")
    return pkg


def _archive_into(commit: str, clone: Path, dest: Path) -> None:
    done = subprocess.run(
        ["git", "--no-optional-locks", "-C", str(clone), "rev-parse",
         "--git-dir"], capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(f"{clone} is not a Tessera clone; pass --clone")
    dest.mkdir(parents=True, exist_ok=True)
    archive = subprocess.run(
        ["git", "--no-optional-locks", "-C", str(clone),
         "archive", "--format=tar", commit],
        check=True, stdout=subprocess.PIPE,
    )
    subprocess.run(["tar", "-x", "-C", str(dest)],
                   check=True, input=archive.stdout)


def _manifest_holds(target: Path, commit: str) -> bool:
    """Does ``target`` still digest to what its own manifest recorded?"""

    manifest = target / MANIFEST
    if not manifest.is_file():
        return False
    try:
        held = json.loads(manifest.read_text(encoding="utf-8"))
    except ValueError:
        return False
    if held.get("commit") != commit:
        return False
    digest, count = tree_digest(target)
    return digest == held.get("tree_sha256") and count == held.get("files")


def _write_manifest(target: Path, commit: str) -> None:
    """Record what ``target`` digests to, atomically, beside itself.

    The manifest lives inside the tree it describes, so ``tree_digest``
    excludes it by name; otherwise writing it would change the thing it
    records and no cached tree could ever verify.
    """
    digest, count = tree_digest(target)
    body = json.dumps({"commit": commit, "tree_sha256": digest,
                       "files": count}, indent=1)
    scratch = target / f".{MANIFEST}.writing"
    scratch.write_text(body, encoding="utf-8")
    os.replace(scratch, target / MANIFEST)


class _PinsLock:
    """One writer at a time per commit, across hosts on the shared root.

    Two boxes provisioning the same pin at once is the ordinary case, not the
    exotic one: PrismaBuild runs actions concurrently and the pins root is
    NFS.  Without this they race to publish the same directory, and the loser
    quarantines the winner's freshly published tree as an intruder.
    """

    def __init__(self, pins_root: Path, commit: str) -> None:
        self.path = pins_root / f".lock-{commit}"

    def __enter__(self):
        import fcntl
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = open(self.path, "a+")
        fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        import fcntl
        fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
        self.handle.close()
        return False


def verified_source(commit: str, pins_root: Path) -> Path | None:
    """``pins_root/commit`` if it verifies against its own manifest, else None.

    Reads only.  ``--check-only`` runs on this, because a read-only check that
    writes the pinned tree into a shared directory to learn what to compare
    against is not read-only.
    """
    target = pins_root / commit
    return target if _manifest_holds(target, commit) else None


def materialise(commit: str, clone: Path, pins_root: Path,
                report: dict | None = None) -> Path:
    """Lay down ``commit``'s tree under ``pins_root``, verified, or repair it.

    Three states, three different right answers, and the first version of this
    collapsed them into one:

    * **Manifested and matching.** Reused, no clone needed.
    * **No manifest, right bytes.**  A tree written before this tool existed,
      or by a run that died after extracting and before attesting, is not
      assumed wrong.  Its content is compared against a fresh ``git archive``
      of the commit and, when equal, the manifest is written beside it.  The
      bytes are not replaced: rewriting a shared directory other boxes may be
      reading, to end with what is already there, is churn with a window in it.
    * **Anything else.** The tree is moved aside under a
      ``.quarantine-<commit>-...`` name and the fresh archive published in its
      place.  It is not deleted.  Something wrote to a shared pins root and
      those bytes are the only record of what; the quarantine path is returned
      in ``report`` so a run says where it went.

    **The repair path is not an atomic exchange, and needs a quiescent
    reader.**  A first publication is one ``os.replace`` onto a name that does
    not exist yet, so a reader sees nothing or the whole tree.  Replacing a
    wrong tree is two: the old name is vacated, then the new tree takes it.
    Between them the path is *absent*, and a reader opening it then gets
    ``FileNotFoundError`` rather than either version.  The manifest is written
    on the staged tree first, so a failure while hashing or attesting the
    replacement leaves the old tree still in place and the window unopened;
    once the quarantine rename has run the window is open until the second
    rename lands.  It is short and it is not zero.  Run a repair when nothing
    is serving out of that path, and read ``report["quarantined"]`` for where
    the predecessor went.

    Staging is ``mkdtemp`` under the pins root -- unique and owned, where the
    earlier PID-named scratch could collide between hosts on NFS and was
    removed by name, which is a directory another box may be extracting into.
    """
    target = pins_root / commit
    if _manifest_holds(target, commit):
        return target

    pins_root.mkdir(parents=True, exist_ok=True)
    with _PinsLock(pins_root, commit):
        # Re-checked under the lock: another box may have published it while
        # this one waited, and that tree is as good as one written here.
        if _manifest_holds(target, commit):
            return target

        staging = Path(tempfile.mkdtemp(dir=pins_root,
                                        prefix=f".materialising-{commit}-"))
        fresh = staging / "tree"
        try:
            _archive_into(commit, clone, fresh)
            if not (fresh / CONTRACT_IN_TREE).exists():
                raise SystemExit(f"{commit} carries no {CONTRACT_IN_TREE}")
            # Attested while it is still staging, and before any existing tree
            # is vacated: a failure hashing or writing this metadata then
            # leaves the old tree in place instead of leaving the path absent.
            _write_manifest(fresh, commit)

            if target.exists():
                if tree_digest(target)[0] == tree_digest(fresh)[0]:
                    # Already the commit, only unattested.  Attest in place.
                    _write_manifest(target, commit)
                    if report is not None:
                        report["source_state"] = "verified against a fresh archive"
                    return target
                quarantine = pins_root / (
                    f".quarantine-{commit}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
                    f"-{staging.name.rsplit('-', 1)[-1]}")
                os.replace(target, quarantine)
                print(f"{target}: does not hold {commit}; kept at {quarantine}",
                      file=sys.stderr)
                if report is not None:
                    report["quarantined"] = str(quarantine)

            os.replace(fresh, target)
            if report is not None:
                report.setdefault("source_state", "published from the clone")
            return target
        finally:
            shutil.rmtree(staging, ignore_errors=True)


def installed_identity(python: str,
                       unshipped: list[str] | None = None,
                       ) -> tuple[dict | None, str | None]:
    """That interpreter's Tessera: ``(identity, reason it is absent)``.

    Exactly one of the two is set.  The identity carries the packaged
    contract's sha256 AND a digest over the installed package's own files,
    because the pin names a COMMIT and the contract is one file in that
    commit's tree.  Two commits can publish identical contract bytes and
    differ everywhere else -- tessera#437 rewrites the window encoder and
    leaves the contract alone -- so a contract-only check reports "already the
    reviewed bytes" for a re-pin whose whole content is new encoder code, and
    leaves the old encoder installed.  That was this tool's own defect.

    The reason is carried rather than dropped because an absent Tessera has
    several causes an operator acts on differently: no such interpreter, no
    Tessera in it, or a Tessera installed without its packaged contract.  The
    GB10 venv reported a bare ``null`` on its first audit; it was the second.

    Run under ``-I``, so what is measured is the INSTALLED distribution.
    Without it a checkout on ``PYTHONPATH`` -- or a shadowing directory in the
    caller's cwd -- answers instead, and the tool would certify a package the
    fleet does not import.
    """

    # Compare the entire installed package against the built wheel inventory.
    # Traverse every directory (including __pycache__ and any stray .git) for
    # symlinks and readability, and exclude only interpreter-generated bytecode
    # directly inside __pycache__ so stray files under .git or __pycache__,
    # standalone .pyc modules, unreadable subtrees, and symlinks are caught.
    probe = (
        "import hashlib,json,os,stat,sys\n"
        "from importlib import metadata,util\n"
        "from pathlib import Path\n"
        "def _fail(err): raise err\n"
        "def _check_readable_reg(full):\n"
        "    fd = os.open(full, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)\n"
        "    try:\n"
        "        if not stat.S_ISREG(os.fstat(fd).st_mode):\n"
        "            raise ValueError('non-regular file in Tessera package refused')\n"
        "    finally:\n"
        "        os.close(fd)\n"
        "def digest(root):\n"
        "    entries=[]\n"
        "    for dp, dns, fns in os.walk(root, onerror=_fail, followlinks=False):\n"
        "        dns.sort()\n"
        "        for d in dns:\n"
        "            dst = os.lstat(os.path.join(dp, d))\n"
        "            if stat.S_ISLNK(dst.st_mode): raise ValueError('symlinked Tessera package refused')\n"
        "            if not stat.S_ISDIR(dst.st_mode): raise ValueError('non-directory entry in Tessera package refused')\n"
        "        for f in fns:\n"
        "            full = os.path.join(dp, f)\n"
        "            fst = os.lstat(full)\n"
        "            if stat.S_ISLNK(fst.st_mode): raise ValueError('symlinked Tessera package refused')\n"
        "            if not stat.S_ISREG(fst.st_mode): raise ValueError('non-regular file in Tessera package refused')\n"
        "            p = Path(full)\n"
        "            rel = p.relative_to(root)\n"
        "            if rel.parent.name == '__pycache__' and p.suffix in ('.pyc', '.pyo'):\n"
        "                _check_readable_reg(full)\n"
        "                continue\n"
        "            entries.append((rel, p))\n"
        "    entries.sort(key=lambda item: item[0])\n"
        "    h=hashlib.sha256(); n=0\n"
        "    for rel, p in entries:\n"
        "        h.update(str(rel).encode()); h.update(b'\\0')\n"
        "        h.update(hashlib.sha256(p.read_bytes()).hexdigest().encode())\n"
        "        h.update(b'\\n'); n+=1\n"
        "    return h.hexdigest(), n\n"
        "try:\n"
        "    spec = util.find_spec('tessera')\n"
        "    if spec is None or not spec.submodule_search_locations:\n"
        "        raise ModuleNotFoundError('No module named tessera')\n"
        "    roots = list(spec.submodule_search_locations)\n"
        "    if len(roots) != 1: raise ValueError('ambiguous tessera package roots')\n"
        "    pkg = Path(roots[0])\n"
        "    if pkg.is_symlink():\n"
        "        raise ValueError('symlinked Tessera package refused')\n"
        "    d, n = digest(pkg)\n"
        "    c = pkg / 'serving' / 'runtime_contract.json'\n"
        "    out = {'contract_sha256': hashlib.sha256(c.read_bytes()).hexdigest(),\n"
        "           'package_sha256': d, 'package_files': n,\n"
        "           'package_path': str(pkg)}\n"
        "    try:\n"
        "        dist = metadata.distribution('tessera-quant')\n"
        "        out.update(distribution=dist.metadata['Name'],\n"
        "            direct_url=json.loads(dist.read_text('direct_url.json') or '{}'),\n"
        "            import_owners=metadata.packages_distributions().get('tessera', []),\n"
        "            distribution_package_path=str(dist.locate_file('tessera')))\n"
        "    except metadata.PackageNotFoundError:\n"
        "        out.update(distribution=None, direct_url=None, import_owners=[],\n"
        "            distribution_package_path=None)\n"
        "except Exception as exc:\n"
        "    out = {'reason': type(exc).__name__ + ': ' + str(exc)}\n"
        "sys.stdout.write(json.dumps(out))\n"
    )
    try:
        done = subprocess.run([python, "-I", "-B", "-c", probe],
                              capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        # No such interpreter, or one that will not start.  The caller wants
        # "not the reviewed source", and an exception here would make a routine
        # audit of a machine that has no such venv look like a tool failure.
        return None, f"{type(exc).__name__}: {exc}"
    try:
        out = json.loads(done.stdout.strip() or "{}")
    except ValueError:
        out = {}
    if not isinstance(out, dict):
        out = {}
    if done.returncode == 0 and isinstance(out, dict) and out.get("contract_sha256") and out.get("package_sha256"):
        return out, None
    reason = out.get("reason") or (done.stderr.strip().splitlines() or
                                   ["the probe printed nothing"])[-1]
    return None, reason


def expected_identity(source: Path,
                      unshipped: list[str] | None = None) -> dict:
    """What a correct install of the pinned tree would report."""

    pkg = source / PACKAGE_IN_TREE
    if not pkg.is_dir():
        raise SystemExit(f"{source} carries no {PACKAGE_IN_TREE}")
    with tempfile.TemporaryDirectory(prefix="tessera-wheel-pkg-") as extracted:
        wheel_pkg = _build_wheel_package(source, Path(extracted))
        contract = wheel_pkg / "serving" / "runtime_contract.json"
        if not contract.is_file():
            raise SystemExit(f"{source}: built wheel carries no {CONTRACT_IN_TREE}")
        digest, count = tree_digest(wheel_pkg)
        contract_sha = hashlib.sha256(contract.read_bytes()).hexdigest()
    return {
        "contract_sha256": contract_sha,
        "package_sha256": digest,
        "package_files": count,
    }


def drift(installed: dict | None, expected: dict) -> list[str]:
    """Which fields disagree, named, so a report says what to repair."""

    if installed is None:
        return ["no Tessera to compare"]
    return [
        field for field in ("contract_sha256", "package_sha256")
        if installed.get(field) != expected[field]
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", required=True,
                        help="interpreter to provision")
    parser.add_argument("--prefix", type=Path,
                        help="explicit install prefix; jobs use a private scratch venv")
    parser.add_argument("--clone", type=Path, default=DEFAULT_CLONE,
                        help="local Tessera clone to archive the pin from")
    parser.add_argument("--pins-root", type=Path, default=DEFAULT_PINS_ROOT,
                        help="where pinned source trees are materialised")
    parser.add_argument("--pin-source", type=Path, default=PIN_SOURCE,
                        help="module holding the reviewed pin literals")
    parser.add_argument("--staging-root", type=Path,
                        default=DEFAULT_STAGING_ROOT,
                        help="where the build's copy of the pinned tree goes")
    parser.add_argument("--check-only", action="store_true",
                        help="report what is installed, write nothing")
    args = parser.parse_args(argv)

    commit, reviewed_sha = reviewed_pin(args.pin_source)
    report = {
        "python": args.python,
        "reviewed_commit": commit,
        "reviewed_contract_sha256": reviewed_sha,
    }

    # --check-only reads.  It does not materialise, because the pins root is
    # shared and a read-only check that lays a tree down in it is not one; an
    # operator running it to see where a box stands would find a directory
    # written by the question.  So it answers from a source that already
    # verifies, and says so when there is none rather than making one.
    if args.check_only:
        source = verified_source(commit, args.pins_root)
        if source is None:
            report["installed_before"], absent = installed_identity(args.python)
            if absent is not None:
                report["installed_absent_before"] = absent
            report["action"] = "none, --check-only and no verified pinned source"
            report["repair"] = (
                f"run without --check-only to publish {args.pins_root / commit} "
                "from the clone")
            print(json.dumps(report, indent=1))
            return 1
    else:
        source = materialise(commit, args.clone, args.pins_root, report)

    unshipped = unshipped_packages(source)
    report["source"] = str(source)
    report["unshipped_packages"] = unshipped
    expected = expected_identity(source, unshipped)
    report["expected"] = expected
    if expected["contract_sha256"] != reviewed_sha:
        raise SystemExit(
            f"{source} publishes contract {expected['contract_sha256']}, "
            f"reviewed is {reviewed_sha}"
        )

    installed, absent = installed_identity(args.python, unshipped)
    report["installed_before"] = installed
    if absent is not None:
        report["installed_absent_before"] = absent

    fields = drift(installed, expected)
    report["drift"] = fields
    if not fields:
        report["action"] = "none, already the reviewed source"
        print(json.dumps(report, indent=1))
        return 0
    if args.check_only:
        report["action"] = "none, --check-only"
        print(json.dumps(report, indent=1))
        return 1

    # The build gets a copy.  ``pip install <dir>`` runs the backend IN that
    # directory, and setuptools writes ``*.egg-info`` (and, uncached, a
    # ``build/``) into it -- so pointing pip at the pinned tree makes the tree
    # stop matching the manifest it was published with, and the next run
    # reports the pin's own source corrupt.  The frozen tree is an input.
    args.staging_root.mkdir(parents=True, exist_ok=True)
    build = Path(tempfile.mkdtemp(dir=args.staging_root,
                                  prefix=f"tessera-build-{commit[:12]}-"))
    try:
        copy = build / "tree"
        _reject_symlinks(source)
        shutil.copytree(source, copy, symlinks=True, ignore=shutil.ignore_patterns(".git"))
        _ensure_user_writable(copy)
        report["built_from"] = str(copy)
        # pip writes to stdout, and stdout here is the JSON report a caller
        # parses.  Its output is worth keeping and belongs on stderr with the
        # rest of the narration.
        done = subprocess.run(
            [args.python, "-I", "-m", "pip", "install", "--no-deps",
             "--no-build-isolation", "--force-reinstall",
             *(["--prefix", str(args.prefix)] if args.prefix is not None else []), str(copy)],
            capture_output=True, text=True,
        )
        sys.stderr.write(done.stdout)
        sys.stderr.write(done.stderr)
        if done.returncode != 0:
            report["action"] = "the install failed"
            report["pip_returncode"] = done.returncode
            report["pip_error"] = (done.stdout + done.stderr).strip().splitlines()[-1:]
            print(json.dumps(report, indent=1))
            return 1
    finally:
        shutil.rmtree(build, ignore_errors=True)

    # And proved rather than argued: the tree still answers its own manifest.
    report["source_intact_after_install"] = _manifest_holds(source, commit)

    after, after_absent = installed_identity(args.python, unshipped)
    report["installed_after"] = after
    if after_absent is not None:
        report["installed_absent_after"] = after_absent
    remaining = drift(after, expected)
    report["drift_after"] = remaining
    if remaining or not report["source_intact_after_install"]:
        report["action"] = "installed, and it did NOT take"
        print(json.dumps(report, indent=1))
        return 1
    report["action"] = "installed the reviewed source"
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
