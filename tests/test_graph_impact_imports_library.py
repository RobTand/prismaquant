from tools.ci.graph_impact_imports import imported_names


def test_the_library_alone_brings_what_it_loads():
    # graph_impact_imports loads tools/bazel/build_files.py, which loads the gate selector at import (#5669).
    # This target imports no other CI tool, so a selector its library does not declare fails collection here.
    assert imported_names('import json\nfrom os import path\n') == {'json', 'os', 'os.path'}
