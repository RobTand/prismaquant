import json
import re
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "docs/measurements/pq2979-bf16-handoff-disposition/disposition.json"


def test_bf16_dispositions_cover_the_authorized_rows():
    record = json.loads(RECORD.read_text())
    authority = record["authority"]
    authorization = (ROOT / authority["authorization"]).read_text()
    expected = re.findall(
        r"^- `(tessera_bf16_k1_(dense|routed_moe)_sm121_(batch|decode)_resident_runtime_[0-9a-f]{64})`\n"
        r"  \| \w+ \| rungs q256 ([0-9, ]+) \| TP 2 \| ([\w, ]+)$",
        authorization,
        re.MULTILINE,
    )
    profiles = json.loads((ROOT / authority["fixture_profiles"]).read_text())["profiles"]
    assert record["profiles"] == profiles

    matrix = record["coverage_matrix"]
    cells = matrix["cells"]
    assert len(cells) == len(expected) == 4
    assert [
        (cell["cell_id"], cell["structure"], cell["regime"], cell["rungs_q256"], cell["profiles"])
        for cell in cells
    ] == [
        (cell_id, structure, regime, list(map(int, rungs.split(", "))), names.split(", "))
        for cell_id, structure, regime, rungs, names in expected
    ]

    counts = Counter(qualified=0, refused_admission=0, blocked_environment=0)
    for cell in cells:
        verdict = cell["verdict"]
        assert verdict in ("refused_admission", "blocked_environment"), cell["cell_id"]
        counts[verdict] += 1
        reason = record["reasons"][verdict]
        assert reason["reason"] and reason["evidence"], cell["cell_id"]
    assert matrix["counts"] == counts

    handoff = " ".join(RECORD.with_name("README.md").read_text().split())
    assert "Require observed dispatch of the intended BF16 dense or routed targets on every rank." in handoff
    assert (
        "An export, CPU preflight, CPU skip, BF16 passthrough, "
        "synthetic trace or empty trace cannot qualify a row."
    ) in handoff


def test_rejects_qualification_without_bf16_dispatch(monkeypatch):
    record = json.loads(RECORD.read_text())
    cell = record["coverage_matrix"]["cells"][0]
    assert not cell["observed_dispatch"]
    cell["verdict"] = "qualified"
    read_text = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda path, *args, **kwargs:
                        json.dumps(record) if path == RECORD else read_text(path, *args, **kwargs))
    with pytest.raises(AssertionError, match=cell["cell_id"]):
        test_bf16_dispositions_cover_the_authorized_rows()
