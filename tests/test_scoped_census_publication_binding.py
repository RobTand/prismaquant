"""Frozen publication must refuse a census from other checkpoint weights."""
import shutil

from prismaquant import shipcard
from tests.publish_license_fixtures import _license_card
from tests.scoped_census_fixtures import OWNER, _fill_scoped_card_slots, checkpoint_identity, fixture
from tools import publish_artifact


def test_full_publish_on_pinned_head(tmp_path, monkeypatch, capsys):
    data = fixture(tmp_path, monkeypatch)
    census, _, build, root, units = data
    build["route_histogram"] = {"schema": shipcard.ROUTE_HISTOGRAM_SCHEMA,
        "units_total": len(units), "route_status_counts": {"backed_with_serve_flag": len(units)},
        "activation_contracts": {}}
    _license_card(root)
    census["checkpoint_identity"] = checkpoint_identity(root)
    shipcard.open_shipcard(root, build=build, lane="tessera")
    observed = next(iter(census["records"]["decode"].values()))
    path = root / "shipcard.json"
    _fill_scoped_card_slots(path, data, [OWNER], observed)
    first = shipcard.load_shipcard(path)
    assert len(first["slots"]) == 8 and shipcard.verify(first, model_dir=root) == []
    assert publish_artifact.main([str(root), "--repo-id", "rdtand/test-artifact", "--dry-run"]) == 0
    assert "frozen snapshot VERIFIED" in capsys.readouterr().out

    second = tmp_path / "other"
    shutil.copytree(root, second, ignore=shutil.ignore_patterns(
        "shipcard.json", shipcard.WEIGHT_CONTENT_MANIFEST_FILENAME))
    weight = second / "model.safetensors"
    original = weight.read_bytes()
    replacement = b"other-fixture-bytes!"
    assert len(original) == len(replacement) and original != replacement
    weight.write_bytes(replacement)
    second_card = shipcard.open_shipcard(second, build=build, lane="tessera")
    foreign = first["slots"]["route.census"]
    path = second / "shipcard.json"
    foreign = {
        **foreign, "model_sha": second_card["model_sha"],
        "weight_content_sha256": checkpoint_identity(second)["weight_content_sha256"],
    }
    _fill_scoped_card_slots(path, (*data[:3], second, units), [OWNER], observed, route_census=foreign)
    problems = shipcard.verify(shipcard.load_shipcard(path), model_dir=second)
    assert problems and all(p.startswith("route.census:") for p in problems)
    assert any("scoped census REFUSED" in p and "weight_content_sha256" in p for p in problems)
    assert publish_artifact.main([str(second), "--repo-id", "rdtand/test-artifact", "--dry-run",
                                  "--force-unverified", "--confirm-name", second.name]) == 1
    assert "canonical route census evidence failed frozen replay" in capsys.readouterr().err
