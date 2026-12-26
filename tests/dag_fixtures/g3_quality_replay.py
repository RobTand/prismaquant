"""Shared G3 paired comparison fixture for G3 replay and G3 DAG tests."""
import json
from pathlib import Path

import pytest

from prismaquant.g3_v2 import main
from prismaquant.quality_stage import artifact, write_result
from tests.dag_fixtures.g3_v2 import make_retained_configuration


@pytest.fixture(scope="module")
def g3_comparison_case(tmp_path_factory):
    root = tmp_path_factory.mktemp("g3-comparison")
    config = make_retained_configuration(root)
    protocol, panel, teacher, candidate = (
        json.loads(Path(link["path"]).read_text()) for link in
        (config["protocol"], config["panel"], config["teacher"], config["candidate"]["receipt"])
    )
    names = [f"w{i}" for i in range(25)]

    def bind_record(name, record):
        path = root / f"{name}.json"
        write_result(path, record)
        return artifact(path)

    def expand(rows):
        return [dict(rows[i % 2], window_id=name) for i, name in enumerate(names)]

    protocol["window_count"] = len(names)
    panel["windows"] = expand(panel["windows"])
    config["protocol"] = bind_record("paired-protocol", protocol)
    config["panel"] = bind_record("paired-panel", panel)
    teacher.update(windows=names, arrays=expand(teacher["arrays"]), panel=config["panel"])
    teacher_link = bind_record("paired-teacher", teacher)
    perturbed = expand(candidate["arrays"])
    paths, links = [], []
    for parity, label in enumerate(("pick", "baseline")):
        teacher_path = root / f"{label}-teacher.json"
        teacher_path.write_bytes(Path(teacher_link["path"]).read_bytes())
        config["teacher"] = artifact(teacher_path)
        rows = [row if i % 2 == parity else dict(row, **teacher["arrays"][i]) for i, row in enumerate(perturbed)]
        config["candidate"]["receipt"] = bind_record(
            f"{label}-candidate", dict(candidate, windows=names, panel=config["panel"], arrays=rows))
        config_path = bind_record(f"{label}-config", config)["path"]
        path = root / f"{label}-result.json"
        assert main(["--config", config_path, "--output", str(path)]) == 0
        paths.append(path)
        links.append(config["teacher"])
    return paths, names, links
