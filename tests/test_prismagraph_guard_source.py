from pathlib import Path

from prismaquant.digests import bytes_sha256hex, git_blob_sha1hex


def test_prismagraph_guard_source():
    root = Path(__file__).resolve().parents[1]
    scanner = (root / "prismaquant/vendored/tautology.py").read_bytes()
    blob_line = f"- Git blob: `{git_blob_sha1hex(scanner)}`."
    design = root / "docs/design/static_tautology_guard.md"
    record = root / "docs/audits/prismagraph_guard_source_3015.md"
    assert blob_line in design.read_text(encoding="utf-8").splitlines()
    lines = record.read_text(encoding="utf-8").splitlines()
    assert blob_line in lines
    contract = (root / "docs/audits/SB156-static-tautology-guard.md").read_bytes()
    parts = contract.split(b"[host path removed]")
    assert len(parts) == 2
    for index, part in enumerate(parts, 1):
        assert f"- Contract part {index} SHA-256: `{bytes_sha256hex(part)}`." in lines
