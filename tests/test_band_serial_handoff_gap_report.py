from pathlib import Path


def test_band_serial_handoff_report_lists_pb_gaps_and_history():
    path = Path(__file__).resolve().parents[1] / "docs/audits/band_serial_handoff_1007.md"
    lines = path.read_text(encoding="utf-8").splitlines()
    for section in (
        "PB gap: L output declaration",
        "PB gap: L-1 input declaration",
        "PB gap: Egress after L-1 commits",
        "PB gap: Executed stage-read proof",
        "Historical PB runs (not verified here)",
    ):
        assert f"## {section}" in lines
