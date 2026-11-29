import json
from pathlib import Path


def test_d44_publication_record():
    record = Path(__file__).resolve().parents[1] / "docs/audits/d44_corrected_bundle_evidence.json"
    evidence = json.loads(record.read_text())
    assert evidence["publication"] == "https://github.com/RobTand/prismaquant/pull/2489"
    assert evidence["excerpt"] == (
        "The immutable artifact is corrected-de90c563e2.bundle with SHA-256 "
        "33e890ddea0624fe22ee2c27bac143178c6f58aa1f4d7ff1fa113537feb23aa7."
    )
