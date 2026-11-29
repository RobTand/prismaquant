from pathlib import Path


def test_fleet_conformance_record():
    record = Path("docs/measurements/pq2514-fleet-conformance.md").read_text()
    assert "tests/test_model_profile_conformance.py" in record
    assert "Glm5NextProfile" in record
    assert "not integration and not slow" in record
