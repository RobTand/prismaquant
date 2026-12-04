"""Shared checks for native execution inputs, routes and preflight records."""
import copy
from typing import Mapping

from . import record_fields
from .digests import DIRECT_ASCII_STRICT, is_sha256hex
from .joint_aura_rows import joint_identity_sha256

INPUT_SCHEMA = "prismaquant.native_dense_inputs.v1"
PANEL_SCHEMA = "tessera.native_dense_panel.v1"
EXECUTION = {"owner_kind": "single_dense", "mode": "resident",
             "execution_mode": "eager", "tensor_parallel": 1, "bias": False}
PHASES = ("prefill", "decode")


def operator_route_identity(route):
    """The route class a table binding names, not the GEMM symbol alone.

    `TESSERA_FP8` and `TESSERA_NVFP4` both execute `torch._scaled_mm`, on
    differently packed operands under different activation contracts. A
    binding that carried only the symbol made the two indistinguishable in the
    one field a downstream consumer compares, so two route classes read as one.

    The identity is therefore the declared route itself -- every coordinate the
    producer declared and `consume_native_receipt` admitted the observed route
    against -- spelled by the same canonical `json.dumps` `identity_sha256`
    hashes with, so no second canonical form of a route exists in this tree and
    key order is not part of the answer. A route with no named symbol is
    refused rather than given an identity: a route nobody can execute is not a
    class.
    """
    if not isinstance(route, Mapping) or not isinstance(route.get("symbol"), str) or not route["symbol"].strip():
        raise ValueError("a declared route must name the symbol it executes")
    return DIRECT_ASCII_STRICT.text(route)


def require_panel_digest(value, name):
    if not is_sha256hex(value):
        raise ValueError(f"{name}: lowercase SHA256 required")
    return value


def require_panel_match(actual, expected, name):
    if joint_identity_sha256(actual) != joint_identity_sha256(expected):
        raise ValueError(f"native panel {name} differs from independently frozen input")


RUNTIME_FIELDS = ("execution", "image")
RUNTIME_OPTIONAL_FIELDS = ("schema", "distributed", "resource_collector")


def admit_panel_record(value, where, required, optional=()):
    """One Tessera-published object under the #1548 rule, refusing as ``ValueError``."""
    return record_fields.admit_fields(value, f"native {where}", required=required,
                                      optional=optional, error=ValueError)


def _executed(published, declared, name):
    """Tessera's executed block, compared on the fields this tree declared.

    The runtime echoes the execution (or rendezvous) it ran under. A field the
    runtime adds is not one this tree declared, so it cannot contradict the
    declaration and is left unread; a field it marks must-understand refuses.
    """
    if declared is None:
        require_panel_match(published, None, name)
        return
    admit_panel_record(published, name, required=tuple(declared))
    require_panel_match({key: published[key] for key in declared}, declared, name)


def require_native_execution(inputs, preflight):
    """Bind independently declared execution to Tessera's observed preflight.

    This is the bytes-only consumer of Tessera #639's execution/rendezvous
    grammar, not an import of its serving runtime. Both dense freezers use it.
    Legacy inputs lacking execution mean TP1, never the preflight's world.
    TP2 references/identities must already be rank-local; freezing cannot
    derive them from native output or relabel a whole-weight quality row.
    """
    execution = inputs.get("execution", EXECUTION)
    if not isinstance(execution, dict):
        raise ValueError("native execution must be an object")
    world = execution.get("tensor_parallel")
    if type(world) is not int or world not in (1, 2):
        raise ValueError("native execution.tensor_parallel must be integer 1 or 2")
    expected = dict(EXECUTION)
    if world == 2:
        axis = execution.get("tensor_parallel_cut_axis")
        if axis not in ("input", "output"):
            raise ValueError("native execution.tensor_parallel_cut_axis must be input or output")
        expected.update(tensor_parallel=world, tensor_parallel_cut_axis=axis)
    require_panel_match(execution, expected, "execution grammar")
    runtime = admit_panel_record(preflight["runtime"], "preflight runtime", RUNTIME_FIELDS,
                     RUNTIME_OPTIONAL_FIELDS)
    _executed(runtime["execution"], execution, "native execution")
    distributed = inputs.get("distributed")
    if distributed is None:
        if world != 1:
            raise ValueError("native TP2 requires an independent distributed block")
    else:
        fields = {"world_size", "rank", "init_method", "timeout_seconds"}
        if not isinstance(distributed, dict) or set(distributed) != fields:
            raise ValueError("native distributed block has missing or unknown fields")
        if type(distributed["world_size"]) is not int or distributed["world_size"] != world:
            raise ValueError("native distributed.world_size differs from execution")
        if type(distributed["rank"]) is not int or not 0 <= distributed["rank"] < world:
            raise ValueError("native distributed.rank is outside the declared world")
        if not isinstance(distributed["init_method"], str) or not distributed["init_method"].startswith("tcp://"):
            raise ValueError("native distributed.init_method must be an explicit tcp:// rendezvous")
        if type(distributed["timeout_seconds"]) is not int or distributed["timeout_seconds"] < 1:
            raise ValueError("native distributed.timeout_seconds must be a positive integer")
    _executed(runtime.get("distributed"), distributed, "native distributed rank/rendezvous")
    if world == 2:
        shape = inputs["shape"]
        if (not isinstance(shape, list) or len(shape) != 2
                or any(type(value) is not int or value < 1 for value in shape)):
            raise ValueError("native TP2 shape must be rank-local positive integer [N,K]")
        for key in ("source_weight", "rendered_weight"):
            require_panel_match(inputs[key]["shape"], shape, f"rank-local {key} shape")
        whole = list(shape)
        whole[0 if execution["tensor_parallel_cut_axis"] == "output" else 1] *= world
        require_panel_match(inputs["wire"]["record"]["identity"]["source"]["shape"], whole, "whole wire shape")
        scheme = preflight["operator"]["scheme"]
        require_panel_match([scheme["rows"], scheme["columns"]], whole, "whole native scheme shape")
        require_panel_match(scheme["roles"], [["weight", whole[0]]], "whole native scheme role")
        for phase in PHASES:
            item = inputs["phases"][phase]
            if type(item["m"]) is not int or item["m"] < 1:
                raise ValueError(f"native {phase}.m must be a positive integer")
            for key, width in (("input", shape[1]), ("reference_qdq", shape[1]),
                               ("reference_output", shape[0])):
                require_panel_match(item[key]["shape"], [item["m"], width], f"{phase} {key} shape")
    return dict(execution)


def require_registered_reference(reference):
    """Verify the arithmetic and the build that produced a static A4 price."""
    from .nvfp4_activation_contract import (
        SERVED_QUANTIZER_BACKEND_REGISTERED_OP, SERVED_QUANTIZER_IDENTITY_SCHEMA,
        SERVED_QUANTIZER_OP)

    if (not isinstance(reference, dict)
            or reference.get('schema') != SERVED_QUANTIZER_IDENTITY_SCHEMA
            or reference.get('backend') != SERVED_QUANTIZER_BACKEND_REGISTERED_OP
            or reference.get('op') != SERVED_QUANTIZER_OP
            or 'torch_git' not in reference
            or not all(isinstance(reference.get(key), str) and reference[key]
                       for key in ('platform', 'torch', 'vllm', 'image_content_sha256'))):
        raise ValueError('static native references require their registered served quantizer identity')


def require_reference_quantizer(data, activation, probe=None):
    """Check the static reference stamp before comparing reuse axes."""
    if not (activation.get('static_contract') or {}).get('measured_as_served'):
        return None
    from .nvfp4_activation_contract import served_quantizer_reuse_differences
    reference = data.get('reference_served_quantizer')
    require_registered_reference(reference)
    if probe is not None:
        actual = (probe.get('arithmetic') or {}).get('served_quantizer')
        if (not isinstance(actual, dict)
                or served_quantizer_reuse_differences(reference, actual)):
            raise ValueError('native reference quantizer differs from actual joint quality arithmetic')
    return copy.deepcopy(reference)
