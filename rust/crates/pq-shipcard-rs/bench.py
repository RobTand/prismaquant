"""Time shipcard identity and content hashing on a synthetic artifact (PQ #5649).

``bench.py make DIR SHARDS MIB`` writes DIR plus DIR.ledger.json.
``bench.py run API DIR`` runs one public API (``accepted``, ``manifest`` or
``verify``) and prints its result, so arms can be compared byte for byte.
``PYTHONPATH`` picks the checkout under test; ``PQ_SHIPCARD_RS`` the engine, and
without it the Python reference runs.
"""
from __future__ import annotations

import json
import os
import struct
import sys
from pathlib import Path


def make(root: Path, shards: int, mib: int) -> None:
    from prismaquant.digests import bytes_sha256hex

    root.mkdir()
    ledger, block = {}, os.urandom(1 << 20)
    for i in range(shards):
        per = (mib << 20) // 64
        header = json.dumps({f"layer{i}.t{t}": {"dtype": "U8", "shape": [per], "data_offsets": [t * per, (t + 1) * per]}
                             for t in range(64)}).encode()
        with open(root / f"model-{i:05d}.safetensors", "wb") as out:
            out.write(struct.pack("<Q", len(header)) + header)
            for t in range(64):
                payload = (block * (per // len(block) + 1))[:per]
                out.write(payload)
                ledger[f"layer{i}.t{t}"] = bytes_sha256hex(payload)
    (root / "config.json").write_text(json.dumps({"architectures": ["Bench"]}))
    (root / "tokenizer.json").write_bytes(os.urandom(12 << 20))
    for name in ("tokenizer_config.json", "generation_config.json", "chat_template.jinja"):
        (root / name).write_text(name * 1000)
    groups = {f"g{i}": {"weights": {"num_bits": 4, "scale": i / 7}, "targets": [f"model.layers.{i}.mlp"]}
              for i in range(20000)}
    (root / "quant_config.json").write_text(json.dumps({"config_groups": groups, "provenance": {}}))
    Path(f"{root}.ledger.json").write_text(json.dumps(ledger))


def run(api: str, root: Path) -> object:
    from prismaquant import shipcard
    if "PQ_SHIPCARD_RS" not in os.environ:  # the Python reference arm
        shipcard.shipcard_rs.shipcard_engine = lambda: None

    if api == "accepted":
        return shipcard.accepted_model_shas(root)
    if api == "manifest":
        return shipcard.build_weight_content_manifest(root)
    receipt = shipcard.verify_safetensors_content_once(
        root, expected_weight_manifest=None,
        expected_tensor_sha256=json.loads(Path(f"{root}.ledger.json").read_text()),
        expected_files=sorted(p.name for p in root.glob("*.safetensors")))
    return {k: v for k, v in receipt.items() if k != "files"} | {
        "files": {n: {"sha256": r["sha256"], "tensor_sha256": r["tensor_sha256"]} for n, r in receipt["files"].items()}}


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
    else:
        print(json.dumps(run(sys.argv[2], Path(sys.argv[3])), sort_keys=True))
