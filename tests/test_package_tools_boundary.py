"""The package does not reach fleet tools (T1: tools keep argv and printing).

The wheel ships ``prismaquant`` only, so each reach into ``tools/`` fails in
an installed package. The gate finds three kinds in ``prismaquant/``:

- ``import``: an import of a module under ``tools``, at any depth;
- ``launch``: ``tools.<module>`` in a string or bytes constant, spelled to its
  last name, such as a ``python -m`` argument;
- ``path``: ``tools/<path>`` in such a constant, or ``"tools"`` as a ``/``
  operand or as an argument of ``Path``, ``os.path.join`` or ``joinpath``.

A docstring and a message are not a reach. A message is the text of a raised
exception, or the ``help``, ``description`` or ``epilog`` of an argparse call
(``ArgumentParser``, ``add_argument``, ``add_parser``, ``add_subparsers``,
``add_argument_group``). In another call such a keyword is data. A call
inside a message is code, and the gate reads it. ``tools/<path>`` below another
directory, such as ``/source/tools/x.py``, counts only when a path of the
repository starts with ``tools/<path>`` in its normal form (no ``.``, no
``..``); if none does, the path is in another tree. The start is sufficient, because a piece of an f-string ends where the
variable part starts.

Each ``import`` is one line of ``tests/boundary_allowlists/package_tools.txt``;
each ``launch`` and ``path`` is one line of ``package_tools_strings.txt``. A
new reach fails; the allowlists only shrink as the remaining owners move into
the package.
"""
from __future__ import annotations

import ast
import posixpath
import re
from collections import Counter

from tests.boundary_gate import ROOT, assert_equal, code_strings, python_files

_STRINGS = (("launch", re.compile(r"(?<![\w./-])tools(?:\.[A-Za-z_]\w*)+")),
            ("path", re.compile(r"(?<![\w.-])tools/[\w./-]*")))
_MESSAGES = ("help", "description", "epilog")
_PARSER_CALLS = ("ArgumentParser", "add_argument", "add_parser", "add_subparsers", "add_argument_group")
_PATH_CALLS = ("Path", "PurePath", "PurePosixPath", "join", "joinpath")


def _callee(node: ast.Call) -> str | None:
    return getattr(node.func, "attr", getattr(node.func, "id", None))


def _starts_a_path(token: str, repository) -> bool:
    """Whether a path of ``repository`` starts with ``token`` in its normal form, and ``token`` stays in tools."""
    # normpath removes the last "/", and without it tools/c/ is the start of tools/ci/x.py.
    start = posixpath.normpath(token) + "/" * token.endswith("/")
    return (start + "/").startswith("tools/") and any(path.startswith(start) for path in repository)


def _message_ids(tree: ast.AST) -> set[int]:
    """``id()`` of each constant of a message, through ``+`` and f-strings and no further."""
    pending = [arg for node in ast.walk(tree) if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call)
               for arg in node.exc.args]
    pending += [keyword.value for node in ast.walk(tree)
                if isinstance(node, ast.Call) and _callee(node) in _PARSER_CALLS
                for keyword in node.keywords if keyword.arg in _MESSAGES]
    ids: set[int] = set()
    while pending:
        node = pending.pop()
        if isinstance(node, ast.Constant):
            ids.add(id(node))
        elif isinstance(node, ast.JoinedStr):
            pending += node.values
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            pending += [node.left, node.right]
    return ids


def tools_references(source: str, repository=None) -> list[tuple[str, str]]:
    """``(kind, value)`` for each reach into ``tools``, spelled as written.

    ``repository`` holds the paths of the repository below ``tools``. It decides a ``tools/<path>`` below
    another directory. With ``None``, each such path counts.
    """
    tree = ast.parse(source)
    # Python can normalize a non-ASCII identifier to "tools".
    if "tools" not in source and source.isascii():
        return []
    messages = _message_ids(tree)
    found = [(kind, token) for node, value in code_strings(tree) if id(node) not in messages
             for kind, pattern in _STRINGS for match in pattern.finditer(value)
             # A sentence period is not part of a path.
             if (token := match[0].rstrip("."))
             and (value[match.start() - 1:match.start()] != "/" or repository is None
                  or _starts_a_path(token, repository))]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [("import", alias.name) for alias in node.names
                      if alias.name.split(".")[0] == "tools"]
        elif (isinstance(node, ast.ImportFrom) and node.level == 0
              and node.module and node.module.split(".")[0] == "tools"):
            found += ([("import", f"tools.{alias.name}") for alias in node.names]
                      if node.module == "tools" else [("import", node.module)])
        elif (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)
              and isinstance(node.right, ast.Constant) and node.right.value == "tools"):
            found.append(("path", "tools"))
        elif (isinstance(node, ast.Call) and _callee(node) in _PATH_CALLS
              and any(isinstance(arg, ast.Constant) and arg.value == "tools" for arg in node.args)):
            found.append(("path", "tools"))
    return found


def _repository() -> list[str]:
    return [path.relative_to(ROOT).as_posix() for path in (ROOT / "tools").rglob("*")]


def test_scanner_sees_every_import_form():
    source = ("import tools.a\nfrom tools import b as c\n"
              "def f():\n    from tools.d import e\n"
              "from .tools import x\nfrom toolsmith import y\n")
    assert sorted(tools_references(source)) == [("import", "tools.a"), ("import", "tools.b"), ("import", "tools.d")]
    assert tools_references("import ｔｏｏｌｓ.a\n") == [("import", "tools.a")]


def test_scanner_sees_launches_and_paths_in_strings():
    source = ('"""Docstring: tools.doc and tools/doc.py."""\n'
              'A = ["python3", "-m", "tools.a"]\nB = f"use {A} or tools.b.main, not functools.c"\n'
              'C = ROOT / "tools" / "c.json"\nD = b"/source/tools/d.py and x-tools/e.py"\n'
              'E = payload["tools"]\n')
    assert sorted(tools_references(source)) == [
        ("launch", "tools.a"), ("launch", "tools.b.main"), ("path", "tools"), ("path", "tools/d.py")]


def test_scanner_spells_a_reach_whole_and_reads_no_message():
    # A module name keeps each part. A sentence period is not part of a path.
    assert sorted(tools_references('A = ["-m", "tools.pkg.mod"]\nB = "run tools/b.py."\n')) == [
        ("launch", "tools.pkg.mod"), ("path", "tools/b.py")]
    # A message launches nothing: the text of a raised exception and an argparse help, description or epilog.
    assert tools_references('def f(p):\n    p.add_argument("--x", help="use python -m tools.h", epilog="tools/e.py")\n'
                            '    raise ValueError("see tools/r.py" + f"; {p} or tools.r2 " "write")\n') == []
    # A call inside a message is code.
    source = ('raise SystemExit(run(["python3", "-m", "tools.a"]))\n'
              'p.add_argument("--x", help=call("tools/b.py"))\nrun("python -m tools.c", shell=True)\n')
    assert sorted(tools_references(source)) == [("launch", "tools.a"), ("launch", "tools.c"), ("path", "tools/b.py")]
    # help= is a message only in an argparse call. In another call it is data that code can run.
    source = 'A = dict(help="tools.serve_fingerprint")\np.add_argument("--x", help="use tools.serve_fingerprint here")\n'
    assert tools_references(source) == [("launch", "tools.serve_fingerprint")]


def test_scanner_sees_path_calls_and_only_the_tools_of_this_repository():
    source = ('A = Path(ROOT, "tools", "a.py")\nB = os.path.join(ROOT, "tools", "b.py")\n'
              'C = ROOT.joinpath("tools")\nD = prompt.get("tools", [])\n')
    assert tools_references(source) == [("path", "tools")] * 3
    # tools/<path> below another directory is this repository's only when a path of the repository starts so.
    source = 'A = "/opt/fleet/tools/a.sh"\nB = "/source/tools/b.py"\nC = f"{ROOT}/tools/c.py"\nD = "tools/d.py"\n'
    assert sorted(tools_references(source, ["tools/b.py", "tools/c.py"])) == [
        ("path", "tools/b.py"), ("path", "tools/c.py"), ("path", "tools/d.py")]
    # A piece of an f-string is the start of a path. tools/pact_runtime_measure.py is in the repository.
    source = 'A = f"{source}/tools/pact_{stage}.py"\nB = "/mnt/shared/lead/tools/fxe.sh"\n'
    assert tools_references(source, _repository()) == [("path", "tools/pact_")]
    # "." and ".." name the same file. A path that leaves tools is not a path of tools.
    source = ('A = f"{root}/tools/./host_stage.py"\nB = f"{root}/tools/./host_{stage}.py"\n'
              'C = f"{root}/tools/ci/../host_stage.py"\nD = "/mnt/shared/tools/fxe.sh"\nE = "/source/tools/../to"\n')
    assert sorted(tools_references(source, ["tools/host_stage.py", "tools/ci/x.py"])) == [
        ("path", "tools/./host_"), ("path", "tools/./host_stage.py"), ("path", "tools/ci/../host_stage.py")]
    # The same on the tools tree of the repository, which has tools/pact_runtime_measure.py.
    source = 'A = f"{root}/tools/./pact_{stage}.py"\nB = "/mnt/shared/tools/fxe.sh"\n'
    assert tools_references(source, _repository()) == [("path", "tools/./pact_")]
    # A directory keeps its "/" in the normal form: tools/c/ is not the start of tools/ci/x.py.
    source = 'A = f"/opt/vendor/tools/c/{x}"\nB = f"{root}/tools/ci/{x}"\nC = f"{root}/tools/{x}"\n'
    assert sorted(tools_references(source, ["tools/ci/x.py"])) == [("path", "tools/"), ("path", "tools/ci/")]


def test_package_references_to_tools_equal_the_frozen_allowlists():
    repository = _repository()
    live = Counter(f"{rel}\t{kind}\t{value}"
                   for rel, source in python_files("prismaquant")
                   for kind, value in tools_references(source, repository))
    imports = Counter({key: count for key, count in live.items() if "\timport\t" in key})
    remedy = "move the logic into a package owner and leave tools argv and printing"
    assert_equal(imports, "package_tools.txt", remedy)
    assert_equal(live - imports, "package_tools_strings.txt", remedy)
