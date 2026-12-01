import json
from pathlib import Path

from prismaquant.digests import file_sha256hex, is_sha256hex
from prismaquant.lane_eligibility import EVIDENCE_SMOKE_NOT_RECORDED, EVIDENCE_SMOKE_STATUSES


def test_tp2_full_model_eager_smoke_manifest():
    root = Path(__file__).resolve().parents[1]
    path = root / "docs/measurements/tp2-full-model-eager-smoke-manifest-2026-11-30/manifest.json"
    assert path.is_file()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["schema"] == "prismaquant.tp2_full_model_eager_smoke_manifest.v1"
    assert manifest["complete"] is False
    evidence = manifest["evidence"]
    assert evidence.keys() >= {
        "w1_frozen_allocation", "w1_frozen_artifacts", "w2_exact_candidate",
        "full_checkpoint", "per_layer_census", "assignment", "encoded_artifacts",
        "rank0_native_launch", "rank0_native_completion", "rank0_configuration",
        "rank1_native_launch", "rank1_native_completion", "rank1_configuration",
        "actual_reduction_fabric", "actual_kv_topology", "kv_replication",
    }
    logs = manifest["raw_logs"]
    modes = {"eager_decode", "eager_batch"}
    assert logs.keys() >= {"rank0", "rank1"} | modes
    items = [(f"evidence.{key}", item) for key, item in evidence.items()]
    items.extend((f"raw_logs.{key}", item) for key, item in logs.items())
    assert manifest["smoke"].keys() == modes
    for mode, smoke in manifest["smoke"].items():
        assert smoke["status"] in EVIDENCE_SMOKE_STATUSES
        if smoke["status"] == EVIDENCE_SMOKE_NOT_RECORDED:
            assert smoke["receipt"] is None and smoke["control"] is None
            items.append((mode, {"unmeasured": smoke["unmeasured"]}))
        else:
            assert "unmeasured" not in smoke
            assert smoke["receipt"] and "unmeasured" not in smoke["receipt"]
            scope = smoke["scope"]
            assert scope.keys() == {"cell", "rung", "shape", "regime", "residency"}
            assert all(value not in (None, "", [], {}) for value in scope.values())
            items.append((f"{mode}.receipt", smoke["receipt"]))
            if smoke["control"] is not None:
                items.append((f"{mode}.control", smoke["control"]))

    for name, item in items:
        if "unmeasured" in item:
            assert item.keys() == {"unmeasured"} and item["unmeasured"].strip(), name
        else:
            digest = item["sha256"]
            assert isinstance(digest, str) and is_sha256hex(digest.lower()), name
            source = Path(item["source"])
            assert source.parts and not source.is_absolute() and ".." not in source.parts, name
            if "store" in item:
                assert item["store"].strip() and item["unverified"] is True, name
            else:
                assert (root / source).is_file(), name
                assert file_sha256hex(root / source) == digest.lower(), name
