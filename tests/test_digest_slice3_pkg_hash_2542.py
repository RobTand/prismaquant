"""Compare live package digest routes to the original recipes.

Each oracle below is the pre-migration expression, written with ``hashlib``,
``struct`` and ``json`` directly, so the tests compare the migrated code with
the old bytes and refusals and not with the owner it now calls.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
import math
from pathlib import Path
import struct

import pytest
import torch

from prismaquant import digests, glm_routing_replay, moe_imatrix
from prismaquant import nvfp4_activation_contract as contract
from tools import duplication_inventory as inventory

LONE = "x\ud800y"


def _framed_u32(digest, *fields):
    for field in fields:
        encoded = str(field).encode("utf-8")
        digest.update(struct.pack("<I", len(encoded)))
        digest.update(encoded)


POLICY = sorted(contract.NVFP4_INPUT_GLOBAL_SCALE_POLICIES)[0]
CANONICAL = contract.resolve_input_global_scale_policy(POLICY)
SOURCE = sorted(contract.NVFP4_CALIBRATION_SOURCES)[0]
W13, W2 = contract.NVFP4_ROUTED_MOE_STAGES


@pytest.mark.parametrize("stage,target,value", [
    (W13, "model.layers.0.mlp.experts", 0.1), (W2, "é.experts", 448.0 / 6), (W13, "t", 3e-38)])
def test_stage_values_digest_keeps_the_old_bytes(stage, target, value):
    old = hashlib.sha256()
    _framed_u32(old, contract.NVFP4_ROUTED_MOE_STAGE_SCHEMA, CANONICAL, stage, target, SOURCE)
    old.update(struct.pack("<f", value))
    assert contract.stage_values_sha256(
        stage=stage, target=target, policy=POLICY, calibration_source=SOURCE,
        value=value) == old.hexdigest()


@pytest.mark.parametrize("kwargs", [dict(stage="w99"), dict(calibration_source="nope"),
                                    dict(value=0.0), dict(value=math.nan)])
def test_stage_values_digest_keeps_its_refusals(kwargs):
    args = dict(stage=W13, target="t", policy=POLICY, calibration_source=SOURCE, value=1.0)
    with pytest.raises(ValueError):
        contract.stage_values_sha256(**{**args, **kwargs})


def test_routed_stage_section_digest_keeps_the_old_bytes_and_refusal():
    hexes = [hashlib.sha256(bytes([i])).hexdigest() for i in range(4)]
    modules = {"m.b": {W13: {"stage_values_sha256": hexes[0]}, W2: {"stage_values_sha256": hexes[1]}},
               "m.é": {W2: {"stage_values_sha256": hexes[2]}, W13: {"stage_values_sha256": hexes[3]}}}
    old = hashlib.sha256()
    _framed_u32(old, contract.NVFP4_ROUTED_MOE_STAGE_SCHEMA)
    for module in sorted(modules):
        _framed_u32(old, module)
        for stage in (W13, W2):
            _framed_u32(old, stage)
            old.update(bytes.fromhex(modules[module][stage]["stage_values_sha256"]))
    assert contract.routed_moe_stages_sha256(modules) == old.hexdigest()
    with pytest.raises(ValueError, match="has no"):
        contract.routed_moe_stages_sha256({"m": {W13: {"stage_values_sha256": hexes[0]}}})


@pytest.mark.parametrize("scales", [{}, {"b.input_global_scale": 2.5, "a.é": 0.1, "z": 1e30}])
def test_target_values_digest_keeps_the_old_bytes(scales):
    old = hashlib.sha256()
    _framed_u32(old, contract.NVFP4_ACTIVATION_CONTRACT_SCHEMA, CANONICAL)
    for target in sorted(scales):
        _framed_u32(old, target)
        old.update(struct.pack("<f", float(scales[target])))
    assert contract.target_values_sha256(scales, policy=POLICY) == old.hexdigest()


def _old_imatrix(col_weights):
    def frame(payload):
        digest.update(len(payload).to_bytes(8, byteorder="little", signed=False))
        digest.update(payload)
    digest = hashlib.sha256((moe_imatrix.IMATRIX_VALUE_HASH_SCHEMA + "\0").encode("utf-8"))
    for name in sorted(col_weights):
        value = torch.as_tensor(col_weights[name]).to(dtype=torch.float32).contiguous()
        frame(name.encode("utf-8"))
        frame(json.dumps(list(value.shape), separators=(",", ":")).encode("ascii"))
        frame(value.numpy().astype("<f4", copy=False).tobytes(order="C"))
    return digest.hexdigest()


def test_imatrix_digest_keeps_the_old_bytes():
    weights = {"z.w2": torch.tensor([[1.0, 2.0], [3.0, 0.5]], dtype=torch.float64),
               "a.é": torch.tensor([0.25]), "m": torch.arange(6, dtype=torch.float16).reshape(1, 2, 3)}
    assert moe_imatrix.canonical_imatrix_sha256(weights) == _old_imatrix(weights)


@pytest.mark.parametrize("weights,match", [
    ({}, "nonempty mapping"), ({"": torch.ones(1)}, "nonempty strings"),
    ({"a": torch.tensor([math.nan])}, "finite"), ({"a": torch.tensor([-1.0])}, "negative"),
    ({"a": torch.ones(0)}, "nonempty")])
def test_imatrix_digest_keeps_its_refusals(weights, match):
    with pytest.raises(ValueError, match=match):
        moe_imatrix.canonical_imatrix_sha256(weights)


@pytest.mark.parametrize("qn", ["model.layers.3.mlp.experts", "é", ""])
def test_route_sample_seed_keeps_the_old_digest(qn):
    assert digests.bytes_sha256digest(qn.encode("utf-8"))[:8] == hashlib.sha256(qn.encode("utf-8")).digest()[:8]
    source = inspect.getsource(moe_imatrix.synthesize_packed_expert_col_weights)
    assert 'bytes_sha256digest(qn.encode("utf-8"))[:8]' in source


def test_glm_source_digests_keep_the_old_hex():
    for text in ("class Router:\n    pass\n", "é→ü 🙂"):
        assert digests.text_sha256hex(text) == hashlib.sha256(text.encode()).hexdigest()
    with pytest.raises(UnicodeEncodeError):
        digests.text_sha256hex(LONE)
    for raw in (b"", Path(inspect.getsourcefile(glm_routing_replay)).read_bytes(), bytearray(b"glm")):
        assert digests.bytes_sha256hex(raw) == hashlib.sha256(raw).hexdigest()


@pytest.mark.parametrize("module", [glm_routing_replay, moe_imatrix, contract],
                         ids=lambda module: module.__name__)
def test_migrated_module_has_no_primitive_digest_site(module):
    path = Path(inspect.getsourcefile(module))
    rel = path.relative_to(inventory.ROOT).as_posix()
    assert not inventory._digest_sites(rel, ast.parse(path.read_text(encoding="utf-8")))
