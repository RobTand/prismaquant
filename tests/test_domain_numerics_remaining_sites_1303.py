from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_census_link_and_family_dispositions():
    architecture = (ROOT / "docs/ARCHITECTURE.md").read_text(encoding="utf-8")
    census = ROOT / "docs/design/domain_numerics_remaining_sites_1303.md"
    assert "(design/domain_numerics_remaining_sites_1303.md)" in architecture
    assert census.is_file()
    text = census.read_text(encoding="utf-8")
    families = [
        "Safetensors headers and index/shard enumeration",
        "QName and layer grammar",
        "Forward KL",
        "E2M1",
        "FP8 and adjacent MX scales",
        "RMSNorm and related second moments",
    ]
    for family in families:
        section = text.split(f"## {family}\n", 1)
        assert len(section) == 2, family
        table = section[1].split("\n## ", 1)[0]
        assert "| Site locator | Owner and consumers | Source class | Contract | Disposition | Evidence or limit |" in table
        assert any(f"| {value} |" in table for value in ("Owner", "Retain", "Candidate")), family
