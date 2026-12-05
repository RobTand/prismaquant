"""The import parser loads with its own Bazel library and nothing else (#5669)."""
from tools.ci.graph_impact_imports import imported_names


def test_imported_names_runs_from_its_own_library():
    assert imported_names('import os') == {'os'}
