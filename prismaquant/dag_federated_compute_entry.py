"""File-only entry point for one routed expert in the supervisor's network sandbox.

The supervisor places numeric_contract.json beside the request. Its signed digest
binds the sample count and leaf names that the closed IPC record does not carry.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import math
import os
from pathlib import Path
import signal
import sys
import time
from typing import Protocol

import numpy as np

from .dag_federated_contracts import required_offline_env
from .dag_federated_prep import (
    ENCODER_CONTRACT_VERSION, WEIGHT_ROLES, WIRE_MARKER, ExpertRoleWire, packed_gram_bytes,
    serialize_expert_rate_wire, unpack_gram,
)
from .dag_federated_protocol import (
    EXPERT_ROLE_ORDER, WIRE_PLANE_ORDER, WIRE_SCALE_DTYPE, GramPacking, InputRole, SandboxChildRequest,
    SandboxChildResult, check, codec, expert_rate_bytes, loads,
)
from .digests import bytes_sha256hex
from .io_engine import BoundedAsyncWriter, ordered_thread_map
from .staged_manifest import read_document, replace_private_file
from .urtq_names import is_v11_quarter_rate
from .urtq_spec import codeword_table, collapse_reasons, urtq_linear_bytes

Inputs = Mapping[InputRole, np.ndarray]
EncodeRate = Callable[[int | float], Sequence[ExpertRoleWire]]


class ExpertEncoderBackend(Protocol):
    """Build one resident encoder from verified arrays. Reuse its factors for every rate."""

    encoder_contract_version: str
    numeric_contract_sha256: str

    def prepare(self, request: SandboxChildRequest, inputs: Inputs) -> EncodeRate: ...


def _bf16_values(words):
    return (words.astype(np.uint32) << 16).view(np.float32)


def _verified_inputs(request: SandboxChildRequest) -> dict[InputRole, np.ndarray]:
    k, n = request.k, request.n

    def read(item):
        role = item.role
        weight = role in WEIGHT_ROLES
        width = n if role in (InputRole.GRAM_H2, InputRole.PRIOR_H2) else k
        size = 2 * k * n if weight else packed_gram_bytes(width)
        check.require(weight or item.gram_packing == GramPacking.FP32_UPPER_TRI_PACKED, "expected packed Gram")
        raw, _ = read_document(item.local_path, size)
        check.require(len(raw) == size and bytes_sha256hex(raw) == item.expected_sha256,
                      f"{role} size or SHA-256 mismatch")
        if weight:
            shape = (k, n) if role == InputRole.WEIGHT_W2 else (n, k)
            data = _bf16_values(np.frombuffer(raw, dtype="<u2")).reshape(shape)
            check.require(np.isfinite(data).all(), "nonfinite BF16 weight")
        else:
            data = unpack_gram(raw, width)
            check.require((data.diagonal() >= 0).all(), "negative Gram diagonal")
        return role, data

    return dict(ordered_thread_map(read, request.input_files, max_workers=2, max_in_flight=2))


class ReferenceCpuWireBackend:
    """Test double. Fit row scales to the first codeword and score the zero trellis."""

    encoder_contract_version = "urtq1-numpy-test-1"
    numeric_contract_sha256 = codec.sha256(dict(encoder=encoder_contract_version, scale=WIRE_SCALE_DTYPE))

    def prepare(self, request: SandboxChildRequest, inputs: Inputs) -> EncodeRate:
        check.require(request.gpu_device_num == 0, "reference device must be zero")
        code = np.float32(codeword_table()[0])

        def projection(role, weight, rate):
            n, k = weight.shape
            layout = urtq_linear_bytes(k, n, rate, allow_v11=is_v11_quarter_rate(rate))
            # Fit constant rows. Mixed signs can cause a real rejection of the stored render.
            su = np.where(np.any(weight != 0, axis=0), 0x3F80, 0).astype("<u2")
            peak = np.max(np.abs(weight), axis=1)
            value = np.copysign(peak, weight.sum(axis=1, dtype=np.float64)).astype(np.float32) / code
            bits = value.view(np.uint32)
            sv = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2")
            if rate < 1:
                # A zero shift rotates the repeated state even when the trellis is zero.
                import torch
                from .urtq_spec import render_urtq1

                scales = (torch.from_numpy(s.view("<i2")).view(torch.bfloat16) for s in (su, sv))
                render = render_urtq1(torch.zeros(layout.trellis_shape, dtype=torch.int16), *scales, rate).numpy()
            else:
                render = (code * _bf16_values(su)) * _bf16_values(sv)[:, None]
            source = weight.astype(np.float64)
            ref = np.square(source).sum(axis=1)
            err = np.square(render - source).sum(axis=1)
            live = ref > 0
            leak = bool(np.any(err[~live] > 0))
            rel = math.sqrt(float(err.sum() / ref.sum())) if live.any() else math.inf if leak else 0.0
            worst = math.sqrt(float(np.max(err[live] / ref[live], initial=0.0)))
            rejected = bool(collapse_reasons(rel, worst, rate, leak=leak))
            planes = dict(zip(WIRE_PLANE_ORDER, (bytes(layout.trellis_bytes), WIRE_MARKER,
                                                  su.tobytes(), sv.tobytes()), strict=True))
            return ExpertRoleWire(role, role, rejected, planes)

        def encode(rate):
            return tuple(projection(role, inputs[key], rate)
                         for role, key in zip(EXPERT_ROLE_ORDER, WEIGHT_ROLES, strict=True))

        return encode


def _check_gram_signal(samples, h, p):
    check.require(samples or not h.any(), "zero visits require an empty observed Gram")
    check.require(h.diagonal().max() > 0 or (p is not None and p.diagonal().max() > 0), "missing Gram signal")


class UrtqGpuBackend:
    """Use the production routed recipe with unit output prices and BF16 wire scales."""

    encoder_contract_version = ENCODER_CONTRACT_VERSION

    def __init__(self, contract: bytes):
        self.numeric_contract_sha256 = bytes_sha256hex(contract)
        self._contract = contract

    def _facts(self, request):
        doc = loads(self._contract)
        check.exact_mapping(doc, keys={"encoder", "price", "scale", "experts"}, where="numeric contract")
        check.require((doc["encoder"], doc["price"], doc["scale"]) ==
                      (self.encoder_contract_version, "routed_unit", WIRE_SCALE_DTYPE), "wrong numeric recipe")
        key = codec.sha256({f.role: f.expected_sha256 for f in request.input_files})
        facts = check.mapping(doc["experts"], where="experts").get(key)
        check.exact_mapping(facts, keys={"samples", "leaves"}, where="expert statistics")
        leaves = check.exact_mapping(facts["leaves"], keys=set(EXPERT_ROLE_ORDER), where="leaves")
        check.require(len({check.string(leaf, where="leaf") for leaf in leaves.values()}) == 3, "duplicate leaf")
        samples = check.integer(facts["samples"], where="routed samples", minimum=0)
        roles = {f.role for f in request.input_files}
        for width, prior in ((request.k, InputRole.PRIOR_H13), (min(request.k, request.n), InputRole.PRIOR_H2)):
            check.require((samples < width) == (prior in roles), "wrong near-miss prior roster")
        return samples, leaves

    def prepare(self, request: SandboxChildRequest, inputs: Inputs) -> EncodeRate:
        samples, leaves = self._facts(request)
        import torch
        from . import urtq_encode_fast as encoder
        from .urtq_spec import render_urtq1

        check.require(request.gpu_device_num < torch.cuda.device_count(), "unavailable GPU device")
        device = torch.device("cuda", request.gpu_device_num)
        torch.cuda.set_device(device)
        allow_v11 = any(map(is_v11_quarter_rate, request.rate_menu))
        ctx = encoder.DeviceEncoderContext(device, allow_v11=allow_v11)

        def factor(observed, prior):
            h, p = inputs[observed], inputs.get(prior)
            _check_gram_signal(samples, h, p)
            return encoder.factor_gram(torch.as_tensor(h, device=device), samples, is_moe_expert=True,
                                       prior=None if p is None else torch.as_tensor(p, device=device))

        h13 = factor(InputRole.GRAM_H13, InputRole.PRIOR_H13)
        h2 = factor(InputRole.GRAM_H2, InputRole.PRIOR_H2)
        weights = tuple(torch.as_tensor(inputs[key], device=device) for key in WEIGHT_ROLES)

        def plane(name, tensor):
            if name == "urtq1":
                return tensor.cpu().numpy().astype("<i4", copy=False).tobytes()
            words = tensor.contiguous().reshape(-1).view(torch.int16)
            return words.cpu().numpy().astype("<i2", copy=False).tobytes()

        def projection(role, weight, encoded, rate):
            t = encoded.tensors
            guard = encoded.guard
            if encoded.scale_dtype != "bf16":
                su, sv = t["su"].bfloat16(), t["sv"].bfloat16()
                t = dict(t, su=su, sv=sv)
                guard = encoder.guard_render(weight, render_urtq1(t["ext.trellis"], su, sv, rate), rate)
            planes = {name: plane(name, t[name]) for name in WIRE_PLANE_ORDER}
            return ExpertRoleWire(role, leaves[role], guard.escape, planes)

        def encode(rate):
            quarter = is_v11_quarter_rate(rate)
            batch = encoder.encode_urtq_batch(ctx, weights[:2], (h13, h13), rate, allow_v11=quarter)
            batch.append(encoder.encode_urtq_linear(ctx, weights[2], h2, rate, allow_v11=quarter))
            return tuple(projection(role, weight, encoded, rate)
                         for role, weight, encoded in zip(EXPERT_ROLE_ORDER, weights, batch, strict=True))

        return encode


def run_compute_child(request_path: Path, result_path: Path, *, backend: ExpertEncoderBackend | None = None,
                      monotonic: Callable[[], float] = time.monotonic) -> int:
    """Return 75 on yield. Publish a complete JSON list after each durable rate."""
    os.environ.update(required_offline_env())
    cancelled = False

    def cancel(signum, frame):
        nonlocal cancelled
        cancelled = True

    previous = signal.signal(signal.SIGTERM, cancel)
    encode = None
    try:
        request_path, result_path = Path(request_path).absolute(), Path(result_path).absolute()
        request = SandboxChildRequest.parse(loads(read_document(request_path, 256 << 10)[0]))
        contract_path = request_path.with_name("numeric_contract.json")
        sizes = expert_rate_bytes(request.k, request.n, request.rate_menu)
        inputs = {Path(f.local_path) for f in request.input_files}
        outputs = {Path(request.output_dir) / f"{label}.bin" for label in sizes}
        check.require(result_path not in inputs | outputs | {request_path, contract_path}
                      and not outputs.intersection({request_path, contract_path}), "conflicting child paths")
        if backend is None:
            backend = UrtqGpuBackend(read_document(contract_path, 16 << 20)[0])
        check.require(request.encoder_contract_version == backend.encoder_contract_version
                      and request.numeric_contract_sha256 == backend.numeric_contract_sha256, "encoder contract mismatch")
        completed = []

        def publish(raw, result):
            replace_private_file(Path(result.output_path(request)), raw)
            completed.append(result.canonical_bytes())
            replace_private_file(result_path, b"[" + b",".join(completed) + b"]")

        def stop():
            if cancelled:
                return True
            if monotonic() < request.deadline_monotonic_s:
                return False
            # The supervisor alone can extend the deadline in this read-only mount.
            try:
                raw, _ = read_document(request_path.parent / "lease" / "deadline", 64)
            except FileNotFoundError:
                return True
            return monotonic() >= float(raw)

        replace_private_file(result_path, b"[]")
        if stop():
            return request.cancellation.yield_exit_code
        arrays = _verified_inputs(request)
        if stop():
            return request.cancellation.yield_exit_code
        encode = backend.prepare(request, arrays)
        del arrays
        with BoundedAsyncWriter(max_pending=2, max_pending_bytes=max(sizes.values())) as writer:
            for rate in request.rate_menu:
                if stop():
                    break
                raw, upload = serialize_expert_rate_wire(encode(rate), request.k, request.n, rate)
                writer.submit(publish, raw, SandboxChildResult(upload), nbytes=len(raw))
        return 0 if len(completed) == len(request.rate_menu) else request.cancellation.yield_exit_code
    finally:
        del encode
        try:
            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_initialized():
                torch.cuda.empty_cache()
        finally:
            signal.signal(signal.SIGTERM, previous)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--result", required=True, type=Path)
    args = parser.parse_args(argv)
    return run_compute_child(args.request, args.result)


if __name__ == "__main__":
    raise SystemExit(main())
