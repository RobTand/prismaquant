from pathlib import Path


def test_xdist_safety_investigation_records_scope_and_owners():
    path = Path(__file__).resolve().parents[1] / "docs/audits/xdist_safety_investigation_2026-11-30.md"
    record = path.read_text(encoding="utf-8")
    for topic in ("Shared paths", "Mutable globals", "Setup order", "Privileged lane", "Release failure owners"):
        assert f"## {topic}\n" in record
    assert "Unavailable on this CPU arm." in record
    for issue in (2749, 2750, 2751, 2753):
        assert f"[#{issue}](https://github.com/RobTand/prismaquant/issues/{issue})" in record
