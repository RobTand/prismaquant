"""Freeze where PrismaQuant core reaches into the Tessera lane (#1534).

PrismaQuant may use Tessera, but the use belongs in the lane: the
``tessera_*`` modules, the lane adapters and the campaign modules. Core
should reach a lane through declared seams, as GGUF does (``lane_spec``,
``serving_profile_specs``, the format registry,
``WEIGHTED_RENDER_FAMILIES``). This test is the mechanical half of that
rule, step 0 of the decoupling plan in the 2026-09-27 coupling inventory.

**Rule 1, core.** Over the explicit core set ``CORE`` (``model_profiles/**``
included), it parses each module with ``ast`` and finds:

- imports of ``tessera...``, ``.tessera_*`` (any relative depth) and
  ``prismaquant.tessera_*``, at any depth, including
  ``from . import tessera_x``;
- calls to ``is_tessera_format_name``;
- ``str``/``bytes`` constants outside docstrings matching
  ``^tessera\\.[a-z0-9_.]+\\.v\\d+$`` or starting ``TESSERA_``.

**Rule 2, private helpers.** Over every ``prismaquant/`` module that is not
itself in the lane (no ``tessera_*`` path component), it finds
``from .tessera_x import _private`` and its absolute spelling, one entry
per private name.

The ``tessera_*``, ``joint_*``, ``glm_*``, ``stage_*``, ``native_*`` and
``quality_prefill_*`` families are outside the rule-1 fence. The PACT
solvers ``pact_exact_v2``, ``pact_rco`` and ``pact_v2_schedule_builder``
are inside it (#6491).

**Rule 3, external private names (#6491).** Over every ``prismaquant/``
module, lane modules included, it finds each import of the external
``tessera`` package that reaches a private name: a segment after
``tessera`` that starts with ``_`` and is not a ``__dunder__``. It reads
``import``, ``from ... import`` (one entry per imported name) and
``import_module``/``__import__`` calls with constant string arguments, at
any depth. Tessera is Layer 1 (bitstream, wire, pack, decode, serving
kernels, resident pricing, serving plan); PrismaQuant is Layer 2 (encoder
search, calibration, Hessians, optimization, PACT) and calls only the public
Layer 1 contract.

**Rule 4, frozen Tessera modules (#6491).** Over the same modules and
import forms, it finds each imported module or name inside a Tessera module
that the canonical inventory lists as Layer 2 (``layer2-import``), as
development-only (``dev-import``) or as Layer 1 mixed with Layer 2 code
(``mixed-import``). The three lists are pinned below as
``TESSERA_LAYER2_MODULES``, ``TESSERA_DEV_MODULES`` and
``TESSERA_MIXED_MODULES``. A ``from`` import gives one entry per name, so
one more name from a frozen module fails.

Each finding is one line of an allowlist under ``tests/boundary_allowlists/``
(``tessera_core.txt``, ``tessera_private.txt``,
``tessera_external_private.txt``, ``tessera_encoder_imports.txt``), keyed by
path and module, call or constant, never by line number. The test requires
exact multiset equality:

- a new reference, or one more occurrence of an allowlisted one, fails;
- a removed reference fails until its line is deleted in the same change.

The allowlists only shrink; CI refuses a pull request that adds a line.
Step 6 (lane hooks in core) empties ``tessera_core.txt`` apart from the
seam-conformant ``pipeline.py`` settings; step 7 (generic helpers out of the
lane modules) empties ``tessera_private.txt``; public Layer 1 names in
Tessera empty ``tessera_external_private.txt``; Layer 2 code moved into
PrismaQuant empties ``tessera_encoder_imports.txt``.
"""
from __future__ import annotations

import ast
import fnmatch
import importlib.util
import re
from collections import Counter

import pytest

from tests.boundary_gate import assert_equal, code_strings, escape, python_files
from prismaquant import tessera_campaign_table as table

CORE = (
    "allocator*", "aura_cost", "cost_*", "prepriced_cost", "pipeline",
    "format_registry", "serving_profiles", "shipcard*", "production_weight_cache",
    "perturbed_x_cache", "activation_cache_io", "select_validated_frontier",
    "layer_config", "autoscale", "unit_topology_restamp", "lane_spec",
    "kl_measurement", "export_native_compressed", "validate_*",
    "pact_exact_v2", "pact_rco", "pact_v2_schedule_builder",
)
_LITERAL = re.compile(r"^tessera\.[a-z0-9_.]+\.v\d+$")
_PREDICATE = "is_tessera_format_name"

# Rule 4 lists, verbatim from the canonical Tessera Layer 1/2 inventory
# (schema tessera.layer_boundary_inventory.v1, RobTand/tessera#3217,
# base_sha a87b3900776a850da9f74bf25f6ed31dcb8ed62c). Names are relative to the
# ``tessera`` package; ``.__init__`` marks a package. A new frozen module is a
# new line here; the allowlist then shows each import of it.
TESSERA_LAYER2_MODULES = frozenset({
    "activation_source", "cached_unit", "codebook", "compensate", "control", "encode",
    "encoder_identity", "fixture_build", "hessian_capture", "historical_producer",
    "linear_encoding", "lut_fused", "moe_hessian_ab", "moe_hessian_streaming",
    "producer_authority", "producer_plan", "row_weight", "tcq_fused", "tensor_digest",
    "uniform_control", "window_cost", "window_viterbi",
})
TESSERA_DEV_MODULES = frozenset({
    "_dev.__init__", "_dev.durable_progress", "_dev.pytest_population",
    "_dev.source_dependencies", "_dev.suite_deadline", "_dev.suite_source",
    "_dev.surface_publication", "dev_mode",
})
#: Layer 1 modules that also hold Layer 2 code (split candidates,
#: RobTand/tessera#3218). Every import of them is frozen, reader names included.
TESSERA_MIXED_MODULES = frozenset({
    "_encode_tables", "diagonals", "embedding_export", "export", "export_serving", "mcw1",
    "scale_channel", "unit_artifact", "vocab_swap",
})
_FROZEN = {module.removesuffix(".__init__"): kind
           for kind, modules in (("layer2-import", TESSERA_LAYER2_MODULES),
                                 ("dev-import", TESSERA_DEV_MODULES),
                                 ("mixed-import", TESSERA_MIXED_MODULES))
           for module in modules}


def is_core(rel: str) -> bool:
    if rel.startswith("prismaquant/model_profiles/"):
        return True
    top, _, name = rel.partition("/")
    if top != "prismaquant" or "/" in name:
        return False
    return any(fnmatch.fnmatchcase(name[:-3], pattern) for pattern in CORE)


def is_lane(rel: str) -> bool:
    return any(part.startswith("tessera_") for part in rel.split("/")[1:])


def _imports(node: ast.AST) -> list[tuple[str, list[str]]]:
    """``(module, names)`` for an import, spelled as written."""
    if isinstance(node, ast.Import):
        return [(alias.name, []) for alias in node.names]
    if not isinstance(node, ast.ImportFrom):
        return []
    dots = "." * node.level
    if node.module is None or node.module == "prismaquant":
        # ``from . import tessera_x`` or ``from prismaquant import tessera_x``
        # import the module itself.
        base = dots if node.module is None else "prismaquant."
        return [(base + alias.name, []) for alias in node.names]
    return [(dots + node.module, [alias.name for alias in node.names])]


def _lane_module(module: str) -> bool:
    if module.startswith("."):
        return module.lstrip(".").startswith("tessera_")
    return (module.split(".")[0] == "tessera"
            or module.startswith("prismaquant.tessera_"))


def _called(node: ast.Call) -> str | None:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def findings(tree: ast.AST, *, core=True, private=True):
    core_found, private_found = [], []
    for node in ast.walk(tree):
        for module, names in _imports(node):
            if not _lane_module(module):
                continue
            if core:
                core_found.append(("import", module))
            if private and module.split(".")[0] != "tessera":
                private_found.extend(("private-import", f"{module}.{name}") for name in names
                                     if name.startswith("_") and not name.startswith("__"))
        if core and isinstance(node, ast.Call) and _called(node) == _PREDICATE:
            core_found.append(("call", _PREDICATE))
    if core:
        core_found.extend(("literal", escape(text)) for _, text in code_strings(tree)
                          if _LITERAL.match(text) or text.startswith("TESSERA_"))
    return core_found, private_found


def _is_private_name(name: str) -> bool:
    return name.startswith("_") and not (len(name) > 4 and name.startswith("__") and name.endswith("__"))


def _external(module: str) -> bool:
    return module == "tessera" or module.startswith("tessera.")


_DYNAMIC_LOADERS = {"importlib": "import_module", "builtins": "__import__"}


def _loader_aliases(nodes: list[ast.AST]) -> dict[str, str]:
    """Map local aliases of ``import_module``/``__import__`` to their canonical name."""
    aliases = {"import_module": "import_module", "__import__": "__import__"}
    for node in nodes:
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module in _DYNAMIC_LOADERS:
            canonical = _DYNAMIC_LOADERS[node.module]
            for alias in node.names:
                if alias.asname and alias.name == canonical:
                    aliases[alias.asname] = canonical
    changed = True
    while changed:
        changed = False
        for node in nodes:
            if not isinstance(node, ast.Assign):
                continue
            if isinstance(node.value, ast.Name):
                canonical = aliases.get(node.value.id)
            elif isinstance(node.value, ast.Attribute) and node.value.attr in ("import_module", "__import__"):
                canonical = node.value.attr
            else:
                canonical = None
            if canonical:
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id not in aliases:
                        aliases[tgt.id] = canonical
                        changed = True
    return aliases


def _dynamic_targets(node: ast.Call, aliases: dict[str, str]) -> list[str]:
    """Modules/names that ``import_module``/``__import__`` names with string constants."""
    if isinstance(node.func, ast.Name):
        called = aliases.get(node.func.id)
    elif isinstance(node.func, ast.Attribute) and node.func.attr in ("import_module", "__import__"):
        called = node.func.attr
    else:
        return []
    if called is None:
        return []
    name_nodes = node.args[:1] or [k.value for k in node.keywords if k.arg == "name"]
    if not name_nodes or not (isinstance(name_nodes[0], ast.Constant) and isinstance(name_nodes[0].value, str)):
        return []
    name = name_nodes[0].value
    if name.startswith("."):
        if called == "__import__":
            return []
        pkg_nodes = node.args[1:2] or [k.value for k in node.keywords if k.arg == "package"]
        if not pkg_nodes or not (isinstance(pkg_nodes[0], ast.Constant)
                                 and isinstance(pkg_nodes[0].value, str) and pkg_nodes[0].value):
            return []
        try:
            name = importlib.util.resolve_name(name, pkg_nodes[0].value)
        except (ImportError, ValueError):
            return []
    if not _external(name):
        return []
    if called == "__import__":
        fl_nodes = node.args[3:4] or [k.value for k in node.keywords if k.arg == "fromlist"]
        if fl_nodes and isinstance(fl_nodes[0], (ast.Tuple, ast.List, ast.Set)):
            items = [f"{name}.{elt.value}" for elt in fl_nodes[0].elts
                     if isinstance(elt, ast.Constant) and isinstance(elt.value, str) and elt.value]
            if items:
                return items
    return [name]


def _tessera_targets(tree: ast.AST):
    """Each module or name of the external ``tessera`` package a module imports.

    ``from tessera.x import a, b`` gives ``tessera.x.a`` and ``tessera.x.b``;
    ``import tessera.x`` and ``import_module("tessera.x")`` give ``tessera.x``.
    """
    nodes = [node for node in ast.walk(tree)
             if isinstance(node, (ast.Import, ast.ImportFrom, ast.Call, ast.Assign))]
    aliases = _loader_aliases(nodes)
    for node in nodes:
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names if _external(alias.name))
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and _external(node.module or ""):
            yield from (f"{node.module}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Call):
            yield from _dynamic_targets(node, aliases)


def external_private(tree: ast.AST) -> list[tuple[str, str]]:
    """Rule 3: each imported Tessera module or name with a private segment."""
    return [("external-private-import", target) for target in _tessera_targets(tree)
            if any(map(_is_private_name, target.split(".")[1:]))]


def _frozen_kind(target: str) -> str | None:
    """The rule-4 kind of the longest frozen module that holds ``target``."""
    parts = target.split(".")[1:]
    return next((_FROZEN[name] for name in (".".join(parts[:n]) for n in range(len(parts), 0, -1))
                 if name in _FROZEN), None)


def encoder_imports(tree: ast.AST) -> list[tuple[str, str]]:
    """Rule 4: each imported Tessera module or name inside a frozen module."""
    return [(kind, target) for target in _tessera_targets(tree) if (kind := _frozen_kind(target))]


@pytest.fixture(scope="module")
def scan():
    rows = ([], [], [], [])
    for rel, source in python_files("prismaquant"):
        tree = ast.parse(source)
        found = (*findings(tree, core=is_core(rel), private=not is_lane(rel)),
                 external_private(tree), encoder_imports(tree))
        for row, hits in zip(rows, found):
            row.extend(f"{rel}\t{kind}\t{value}" for kind, value in hits)
    return tuple(map(tuple, rows))


def test_scanner_sees_every_reference_form():
    source = (
        '"""TESSERA_ in a docstring is prose."""\n'
        "import tessera.serving.contract\n"
        "from .tessera_menu import menu_mode, _bound\n"
        "from .. import tessera_formats\n"
        "from prismaquant.tessera_render import render\n"
        "from .tessera_runtime.pin import PIN\n"
        "def f(name):\n"
        "    from prismaquant import tessera_campaign\n"
        "    if tf.is_tessera_format_name(name) or is_tessera_format_name(name):\n"
        "        return b'TESSERA_', 'tessera.uniform_control.v1', f'{name}TESSERA_X'\n"
        "X = ('xTESSERA_', 'tessera.no_version', '_TESSERA_OK')\n"
    )
    core, private = findings(ast.parse(source))
    assert sorted(core) == [
        ("call", _PREDICATE), ("call", _PREDICATE),
        ("import", "..tessera_formats"), ("import", ".tessera_menu"),
        ("import", ".tessera_runtime.pin"), ("import", "prismaquant.tessera_campaign"),
        ("import", "prismaquant.tessera_render"), ("import", "tessera.serving.contract"),
        ("literal", "TESSERA_"), ("literal", "TESSERA_X"),
        ("literal", "tessera.uniform_control.v1"),
    ]
    assert private == [("private-import", ".tessera_menu._bound")]
    # Rule 2 leaves the external ``tessera`` package to rule 3; ``.joint`` is not a lane module.
    assert findings(ast.parse("from tessera.x import _y\nfrom .joint import _z\n"))[1] == []


def test_rule_three_sees_every_private_tessera_import():
    source = (
        "import tessera._dev, tessera._dev.foo, tessera.serving._internal\n"
        "from tessera import _y, _dev, __, ___\n"
        "from tessera.x import _y, __hidden\n"
        "from tessera._dev import a, b\n"
        "from tessera._dev import _secret\n"
        "from tessera._dev import *\n"
        "from tessera.serving._internal import x\n"
        "def f():\n"
        "    from tessera.x import _lazy\n"
        "    import_module('tessera._dev')\n"
        "    importlib.import_module('tessera._dev.foo')\n"
        "    __import__('tessera._tables')\n"
        "class C:\n"
        "    def m(self):\n"
        "        import_module('._p', 'tessera')\n"
        "        importlib.import_module('.._q', package='tessera.serving')\n"
        "        import_module(name='tessera._kw')\n"
        "        import_module('tessera._abs', package=None)\n"
        "        __import__('tessera', None, None, ('_encode_tables',))\n"
        "        __import__('tessera.fused', fromlist=('_HEADER',))\n"
        "        from importlib import import_module as load\n"
        "        from builtins import __import__ as load_raw\n"
        "        load('._r', 'tessera')\n"
        "        load_raw('tessera._raw')\n"
    )
    assert sorted(external_private(ast.parse(source))) == sorted(
        ("external-private-import", target) for target in (
            "tessera._dev", "tessera._dev.foo", "tessera.serving._internal",
            "tessera._y", "tessera._dev", "tessera.__", "tessera.___",
            "tessera.x._y", "tessera.x.__hidden", "tessera._dev.a", "tessera._dev.b",
            "tessera._dev._secret", "tessera._dev.*", "tessera.serving._internal.x",
            "tessera.x._lazy", "tessera._dev", "tessera._dev.foo", "tessera._tables",
            "tessera._p", "tessera._q", "tessera._kw", "tessera._abs",
            "tessera._encode_tables", "tessera.fused._HEADER",
            "tessera._r", "tessera._raw"))


def test_rule_three_ignores_public_names_and_other_packages():
    source = (
        "'''from tessera import _y'''\n"
        "import tessera, tessera.serving.contract\n"
        "from tessera import layout as _layout, __version__\n"
        "from tessera.x import __all__\n"
        "from tessera_other import _y\n"
        "import tessera_other._y\n"
        "from .tessera_x import _y\n"
        "from .joint import _z\n"
        "from prismaquant.tessera_x import _y\n"
        "# from tessera import _y\n"
        "X = 'tessera._dev'\n"
        "import_module(name)\n"
        "import_module('._dev', __package__)\n"
        "import_module('._dev')\n"
        "import_module('._dev', '')\n"
        "import_module('.._oob', 'tessera')\n"
        "import_module('tessera_other._y')\n"
        "import_module(namespace + '._dev')\n"
        "from importlib import import_module as load\n"
        "other.load('tessera._dev')\n"
        "__import__('tessera', fromlist=('container', '__version__'))\n"
    )
    assert external_private(ast.parse(source)) == []


def test_rule_four_sees_every_frozen_tessera_import():
    assert len(_FROZEN) == sum(map(len, (TESSERA_LAYER2_MODULES, TESSERA_DEV_MODULES,
                                         TESSERA_MIXED_MODULES))), "the three lists overlap"
    source = (
        "import tessera.encode, tessera._dev\n"
        "from tessera import encode, export, _dev, dev_mode\n"
        "from tessera.encode import encode_unit\n"
        "from tessera.export import encode_linear, HESSIAN_IDENTITY\n"
        "from tessera._dev.durable_progress import x\n"
        "from tessera.mcw1 import encode_mcw1\n"
        "from tessera.export_serving import *\n"
        "def f():\n"
        "    from tessera.hessian_capture import _capture\n"
        "    import_module('tessera.encode')\n"
        "    import_module('tessera.encode', package=None)\n"
        "    import_module('._dev', 'tessera')\n"
        "    __import__('tessera', fromlist=('encode',))\n"
        "    __import__('tessera', None, None, ('_encode_tables',))\n"
        "    __import__('tessera.encode', fromlist=(dyn,))\n"
        "    from importlib import import_module as load\n"
        "    load_fn = importlib.import_module\n"
        "    load('tessera.encode')\n"
        "    load_fn('tessera.export')\n"
    )
    layer2, dev, mixed = "layer2-import", "dev-import", "mixed-import"
    assert sorted(encoder_imports(ast.parse(source))) == sorted([
        (layer2, "tessera.encode"), (dev, "tessera._dev"),
        (layer2, "tessera.encode"), (mixed, "tessera.export"), (dev, "tessera._dev"),
        (dev, "tessera.dev_mode"), (layer2, "tessera.encode.encode_unit"),
        (mixed, "tessera.export.encode_linear"), (mixed, "tessera.export.HESSIAN_IDENTITY"),
        (dev, "tessera._dev.durable_progress.x"), (mixed, "tessera.mcw1.encode_mcw1"),
        (mixed, "tessera.export_serving.*"), (layer2, "tessera.hessian_capture._capture"),
        (layer2, "tessera.encode"), (layer2, "tessera.encode"), (dev, "tessera._dev"),
        (layer2, "tessera.encode"), (mixed, "tessera._encode_tables"),
        (layer2, "tessera.encode"), (layer2, "tessera.encode"), (mixed, "tessera.export"),
    ])


def test_rule_four_ignores_layer_one_modules():
    source = (
        "import tessera, tessera.decode, tessera.table_plan\n"
        "from tessera import __version__, resident_pricing, mcw1_wire, container as _encode\n"
        "from tessera.resident_pricing import price\n"
        "from tessera.serving.contract import contract\n"
        "from .encode import x\n"
        "from tessera_other.encode import y\n"
        "import_module('tessera.container')\n"
    )
    assert encoder_imports(ast.parse(source)) == []


def test_core_set_is_the_declared_fence():
    assert is_core("prismaquant/allocator_solver.py")
    assert is_core("prismaquant/activation_cache_io.py")
    assert is_core("prismaquant/model_profiles/specs/x.py")
    assert is_core("prismaquant/validate_native_export.py")
    # is_core inspects path strings only; compose from stems so static file-consumer
    # scanning does not add spurious edges (scan() gets //:files/prismaquant via test_inputs.bzl).
    for stem in ("pact_exact_v2", "pact_rco", "pact_v2_schedule_builder"):
        assert is_core("/".join(("prismaquant", f"{stem}.py")))
    assert not is_core("prismaquant/pact_other.py")
    assert not is_core("prismaquant/pact_exact_v2_extra.py")
    assert not is_core("prismaquant/tessera_menu.py")
    assert not is_core("prismaquant/joint_cost_quantum.py")
    assert not is_core("prismaquant/tessera_runtime/allocator.py")
    assert is_lane("prismaquant/tessera_runtime/pin.py")
    assert not is_lane("prismaquant/glm_mtp_capture.py")


def test_core_lane_references_equal_the_frozen_allowlist(scan):
    core, _, _, _ = scan
    assert_equal(Counter(core), "tessera_core.txt",
                 "reach the Tessera lane through a declared seam (lane_spec, "
                 "serving_profile_specs, the format registry), not a core import")


def test_private_lane_imports_equal_the_frozen_allowlist(scan):
    _, private, _, _ = scan
    assert_equal(Counter(private), "tessera_private.txt",
                 "a helper other modules need is not private to the lane: give "
                 "it a public name in a neutral module")


def test_external_private_tessera_imports_equal_the_frozen_allowlist(scan):
    _, _, external, _ = scan
    assert_equal(Counter(external), "tessera_external_private.txt",
                 "PrismaQuant calls only the public Tessera Layer 1 contract: ask "
                 "Tessera for a public name, never import a private one")


def test_tessera_encoder_imports_equal_the_frozen_allowlist(scan):
    _, _, _, encoder = scan
    assert_equal(Counter(encoder), "tessera_encoder_imports.txt",
                 "Layer 2 code (encoder search, calibration, Hessians, optimization) "
                 "belongs in PrismaQuant: move it here and import only Tessera "
                 "Layer 1 modules")


# --- moved from test_tessera_campaign_layout_names.py ---------------------------------------
# The campaign table's stage and checkpoint layout names have one owner.
#
# ``tessera_campaign_table`` names the stage its journals carry and the files a
# campaign row publishes. A package module that spells one of them again can be
# left behind by a rename and silently read or reseal a different layout.

OWNER = "prismaquant/tessera_campaign_table.py"
#: ``COST_NAME`` (``cost.pkl``) is also the pipeline's cost table, so only the
#: names no other artifact shares are held here.
NAMES = {table.STAGE, table.MANIFEST_NAME, table.PARTS_NAME}


def test_only_the_campaign_table_spells_its_layout_names():
    found = sorted(
        f"{rel}: {text!r}"
        for rel, source in python_files("prismaquant") if rel != OWNER
        for _node, text in code_strings(ast.parse(source)) if text in NAMES)
    assert found == [], "import the name from tessera_campaign_table"
