"""Extracted fixtures from tests/test_pqx_export.py (auto-split to avoid test-to-test imports)."""

import json
from prismaquant import pact_campaign
from tests.pqx_dsv41_fixtures import sha


def export(root, arm="tier-384", name="out", **change):
    pinned = lambda name: dict(path=name, sha256=sha((root / name).read_bytes()))
    solve_ref = pinned("solved/tiered_frontier.json")
    spec = dict(lane="pqx", solved=solve_ref, approved_solve_sha256=solve_ref["sha256"], arm=arm, pool="pool", source_sha256=pinned("source_sha256.json"), workers=2) | change
    (root / "export.json").write_text(json.dumps(spec))
    pact_campaign.main(["export-arm", str(root / "export.json"), str(root / name)])
    return root / name / "release", json.loads((root / name / "export.json").read_bytes())


def tensors_of(folder):
    """``{name: (type, shape, bytes)}`` of every tensor file below a folder, read with no code under test."""
    out = {}
    for path in sorted(folder.rglob("*.safetensors")):
        blob = path.read_bytes()
        at = 8 + int.from_bytes(blob[:8], "little")
        for name, h in json.loads(blob[8:at]).items():
            if name != "__metadata__":
                assert name not in out, name
                out[name] = h["dtype"], h["shape"], blob[at + h["data_offsets"][0]:at + h["data_offsets"][1]]
    return out
