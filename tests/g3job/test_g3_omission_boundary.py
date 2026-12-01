"""Retain checkpoint tensors unless each requested use replaces the whole tensor."""
import json

import pytest
import torch
from safetensors.torch import save_file

from g3_lib import check_identity, tensor_sha256
from g3_readset import SourceReads, build_manifest

QNAME = "model.language_model.layers.0.mlp.experts.0.gate_proj"
WEIGHT = QNAME + ".weight"
ATTENTION = "model.language_model.layers.0.self_attn.q_proj.weight"
SHARD = "model.safetensors"
SHAPE = (2, 4)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    root = tmp_path_factory.mktemp("g3-source")
    weight = torch.arange(8).reshape(SHAPE).to(torch.bfloat16)
    save_file({WEIGHT: weight, ATTENTION: torch.ones(4, 4, dtype=torch.bfloat16)}, str(root / SHARD))
    (root / (SHARD + ".index.json")).write_text(json.dumps({"weight_map": {WEIGHT: SHARD, ATTENTION: SHARD}}))
    (root / "config.json").write_text(json.dumps({
        "model_type": "glm5_next", "num_hidden_layers": 1, "num_nextn_predict_layers": 0}))
    (root / "candidate").write_bytes(b"abcDEFG")
    return root, tensor_sha256(weight)


@pytest.fixture
def source(checkpoint):
    root, digest = checkpoint
    return root, {"qname": QNAME, "kind": "routed", "role": "gate_proj", "expert": 0,
                  "source_sha256": digest, "a8_rendered_shape": list(SHAPE),
                  "a8_rendered_sha256": "a" * 64,
                  "a8_wire": {"shard": "candidate", "offset": 3, "length": 4}}


def test_source_use_of_shared_checkpoint_name_prevents_omission(source):
    root, row = source
    used = dict(row, a8_format="SOURCE")
    reads = SourceReads(root, ["a8_w"], {0: [row, used]})
    assert WEIGHT not in reads.omitted
    with reads.open(str(root / SHARD), framework="pt") as handle:
        check_identity(handle.get_tensor(WEIGHT), row["source_sha256"], QNAME)


def test_partial_or_unknown_replacement_shape_prevents_omission(source):
    root, row = source
    partial = dict(row, a8_rendered_shape=[1, 4])
    unknown = {key: value for key, value in row.items() if key != "a8_rendered_shape"}
    for replacement in (partial, unknown):
        reads = SourceReads(root, ["a8_w"], {0: [replacement]})
        assert WEIGHT not in reads.omitted
    assert SourceReads(root, ["a8_w"], {0: [row]}).omitted == {WEIGHT}


def test_manifest_assigns_wrapped_glm_source_to_its_layer(source):
    root, row = source
    reads = SourceReads(root, ["a8_w"], {0: [row]})
    manifest = build_manifest(reads, ["a8_w"], {0: [row]}, {"a8": str(root)}, [], [],
                              mount_prefix=str(root))
    offset = reads.entries[SHARD][ATTENTION]["offset"]
    index = next(i for i, e in enumerate(manifest["entries"])
                 if e["path"].endswith(SHARD) and e["offset"] == offset)
    phases = {p["name"]: p["entry_indices"] for p in manifest["read_plan"]["phases"]}
    assert index in phases["layer-00"]
    assert index not in phases["setup"]
