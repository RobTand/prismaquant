"""Keep the calibration census private and the checkpoint layout with its owner."""
from __future__ import annotations

import ast
from unicodedata import normalize

from prismaquant.joint_stage_b_head import RENDER_JOURNAL_STAGE
from tests.boundary_gate import code_strings, python_files

TABLE = "calibration_census"
OWNER = f"prismaquant.{TABLE}"
OWNER_PATH = OWNER.replace(".", "/") + ".py"


def _private(name: str) -> bool:
    return name.startswith("_") and not name.startswith("__")


def private_reaches(rel: str, source: str) -> list[str]:
    # Python normalizes identifiers. A relative import can get the name from its path.
    if TABLE not in rel and TABLE not in normalize("NFKC", source):
        return []
    package = rel[:-3].replace("/", ".").rpartition(".")[0].split(".")
    aliases, found = set(), []
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            aliases.update(alias.asname for alias in node.names
                           if alias.name == OWNER and alias.asname)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                base = ".".join(package[:len(package) - node.level + 1]
                                + ([base] if base else []))
            if base == OWNER:
                found += [alias.name for alias in node.names if _private(alias.name)]
            elif f"{base}.{TABLE}" == OWNER:
                aliases.update(alias.asname or alias.name for alias in node.names
                               if alias.name == TABLE)
    if aliases:
        found += [node.attr for node in ast.walk(tree)
                  if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                  and node.value.id in aliases and _private(node.attr)]
    return found


def test_scanner_sees_imports_and_attribute_reads():
    source = ("from prismaquant.calibration_census import _a, b\n"
              "from prismaquant import calibration_census as table\n"
              "table._c(table.d)\n")
    assert private_reaches("tools/x.py", source) == ["_a", "_c"]
    assert private_reaches("prismaquant/y.py",
                           "from .calibration_census import _e\n") == ["_e"]
    assert private_reaches("tools/x.py", source.replace("census", "censu\uff53")) == ["_a", "_c"]
    assert private_reaches("prismaquant/calibration_census/y.py",
                           "from . import _g\n") == ["_g"]


def test_no_module_reaches_a_private_census_name():
    found = sorted(f"{rel}: {name}"
                   for rel, source in python_files("prismaquant", "tools")
                   if rel != OWNER_PATH
                   for name in private_reaches(rel, source))
    assert found == [], "give the helper a public name in calibration_census"


def test_only_the_campaign_table_spells_its_layout_names():
    # The journal reader owns the stage. Reserve both checkpoint names. Other artifacts share cost.pkl.
    names = {RENDER_JOURNAL_STAGE, "cost.anchors.json", "cost.anchors.json.parts"}
    found = sorted(
        f"{rel}: {text!r}"
        for rel, source in python_files("prismaquant") if rel != "prismaquant/joint_stage_b_head.py"
        for _node, text in code_strings(ast.parse(source)) if text in names)
    assert found == [], "keep layout names in joint_stage_b_head"
