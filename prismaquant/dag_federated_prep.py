"""Trusted expert sidecars and the raw three-projection URTQ1 upload format."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import os
from pathlib import Path

import numpy as np

from .artifact_store import publish_atomic, regular_file
from .dag_federated_contracts import Dsv41CellPlane, compute_dsv41_cell_wire_sha256
from .dag_federated_protocol import (
    EXPERT_ROLE_ORDER, WIRE_ENDIANNESS, WIRE_PLANE_ORDER, WIRE_SCALE_DTYPE,
    ComputeInputManifestV2, GramPacking, InputRole, InputSliceEntry, RoleUploadEntry,
    UploadReceiptMeta, check, codec, expert_rate_bytes, loads,
)
from .digests import bytes_sha256hex, chunks_sha256hex
from .safetensors_header import read_descriptor_header, validate_header_spans
from .staged_manifest import read_document
from .urtq_names import format_urtq_name, is_v11_quarter_rate, parse_urtq_format_name
from .urtq_spec import MARKER_BYTES, URTQ1_MARKER, require_aligned, urtq_linear_bytes

WEIGHT_ROLES = tuple(InputRole(f"WEIGHT_{role.upper()}") for role in EXPERT_ROLE_ORDER)
WIRE_MARKER = URTQ1_MARKER.to_bytes(MARKER_BYTES, WIRE_ENDIANNESS)
ENCODER_CONTRACT_VERSION = "urtq1-1"


def packed_gram_bytes(dim: int) -> int:
    check.integer(dim, where="Gram dimension", minimum=1)
    return dim * (dim + 1) // 2 * 4


def _pinned_metadata(pin, digest):
    raw = read_document(pin["path"], 1 << 20)[0]
    check.require(pin["sha256"] == digest == bytes_sha256hex(raw), "wrong public metadata pin")
    return raw


def prepared_inputs(manifest, pins, maximum):
    """Check all sizes before the controller admits a cell or writes any object."""
    raw = _pinned_metadata(pins["input_manifest"], manifest.input_manifest_sha256)
    inputs = ComputeInputManifestV2.parse(loads(raw))
    inputs.require_for(manifest)
    rates = manifest.expected_rate_bytes_map
    check.require(max(rates.values()) <= maximum, "candidate exceeds staging ceiling")
    sidecars = {}
    for entry in inputs.entries:
        if entry.role in WEIGHT_ROLES:
            check.require(entry.byte_size == 2 * manifest.k * manifest.n, "wrong BF16 weight size")
            continue
        width = manifest.n if entry.role in (InputRole.GRAM_H2, InputRole.PRIOR_H2) else manifest.k
        check.require(entry.gram_packing == GramPacking.FP32_UPPER_TRI_PACKED and entry.byte_start == 0
                      and entry.byte_size == packed_gram_bytes(width), "expected packed Gram")
        check.require(entry.byte_size <= maximum, "Gram exceeds staging ceiling")
        token = codec.sha256([manifest.sha256, entry.role])
        sidecars[entry.role] = "/".join(("sidecar", manifest.binding.campaign_id, manifest.cell_id, token, next(iter(rates))))
    return inputs, sidecars


def public_metadata(manifest, pins, maximum):
    inputs, keys = prepared_inputs(manifest, pins, maximum)
    contract = _pinned_metadata(pins["numeric_contract"], manifest.computation.numeric_contract_sha256)
    check.require(codec.encoded(check.mapping(loads(contract), where="contract")) == contract,
                  "noncanonical numeric contract")
    return inputs, keys, contract


def sidecars_for_offer(keys, generation):
    """Keep the DAG pins stable. Each signed reoffer starts a new staging generation."""
    if generation == 1:
        return keys
    result = {}
    for role, key in keys.items():
        prefix, token, label = key.rsplit("/", 2)
        result[role] = "/".join((prefix, codec.sha256([token, generation]), label))
    return result


def stage_sidecars(store, mint, inputs, keys, pins, expires):
    """A prep job can pin each role or publish a RollingGramWindow tree."""
    directory = Path(pins["input_manifest"]["path"]).parent
    for entry in inputs.entries:
        if entry.role not in keys:
            continue
        if entry.role in pins:
            check.require(pins[entry.role]["sha256"] == entry.sha256, "wrong sidecar pin")
            path = pins[entry.role]["path"]
        else:
            check.absolute_posix_path("/" + entry.source_uri_or_relpath, where="sidecar")
            path = (directory.parent if directory.name == "manifests" else directory) / entry.source_uri_or_relpath
        key = keys[entry.role]
        kind, campaign, cell, token, label = key.split("/")
        capability = mint.mint(kind=kind, campaign_id=campaign, cell_id=cell, upload_token_id=token,
                               rate_label=label, expected_byte_size=entry.byte_size, expires_utc_s=expires)
        body = read_document(path, entry.byte_size)[0]
        check.require(len(body) == entry.byte_size and bytes_sha256hex(body) == entry.sha256, "wrong sidecar bytes")
        receipt = store.put(capability, body, content_length=entry.byte_size, wire_sha256=entry.sha256)
        del body
        check.require(receipt["object_key"] == key and receipt["wire_sha256"] == entry.sha256
                      and receipt["byte_size"] == entry.byte_size, "wrong sidecar receipt")


def pack_gram(matrix: np.ndarray) -> bytes:
    """Store the upper triangle in row order. Check symmetry before rounding to FP32."""
    check.require(isinstance(matrix, np.ndarray) and matrix.ndim == 2 and matrix.shape[0] == matrix.shape[1] > 0
                  and matrix.dtype.kind == "f" and matrix.itemsize in (4, 8), "expected a square FP32 or FP64 Gram")
    check.require(np.array_equal(matrix, matrix.T), "asymmetric or nonfinite Gram")
    # Row views avoid two dense arrays of triangle indices.
    with np.errstate(over="ignore"):
        packed = np.concatenate([row[i:] for i, row in enumerate(matrix)], dtype="<f4")
    check.require(np.isfinite(packed).all(), "nonfinite FP32 Gram")
    return packed.tobytes()


def unpack_gram(raw: bytes, dim: int) -> np.ndarray:
    check.require(len(raw) == packed_gram_bytes(dim), "wrong packed Gram size")
    packed = np.frombuffer(raw, dtype="<f4")
    check.require(np.isfinite(packed).all(), "nonfinite FP32 Gram")
    matrix = np.empty((dim, dim), dtype=np.float32)
    offset = 0
    for i in range(dim):
        end = offset + dim - i
        matrix[i, i:] = matrix[i:, i] = packed[offset:end]
        offset = end
    return matrix


def _require_finite_bf16(raw: bytes, name: str) -> None:
    bits = np.frombuffer(raw, dtype="<u2")
    check.require(not np.any((bits & 0x7F80) == 0x7F80), f"nonfinite BF16 {name}")


def safetensors_weight_slice(path: Path, tensor: str, role: InputRole, *, k: int, n: int,
                             matrix_index: int = 0, source_uri_or_relpath: str | None = None) -> InputSliceEntry:
    """Select one contiguous BF16 matrix. A fused gate/up bank has two matrices per expert."""
    require_aligned(k, n)
    check.integer(matrix_index, where="matrix index", minimum=0)
    check.require(role in WEIGHT_ROLES, "expected a weight role")
    width, rows = (n, k) if role == InputRole.WEIGHT_W2 else (k, n)
    with regular_file(path) as stream:
        fd = stream.fileno()
        header, base, size = read_descriptor_header(fd, loads=loads)
        validate_header_spans(header, data_bytes=size - base, where=str(path))
        item = header[tensor]
        shape = item["shape"]
        check.require(item["dtype"] == "BF16" and len(shape) >= 2 and shape[-1] == width
                      and shape[-2] % rows == 0, "wrong expert weight geometry")
        lo, hi = item["data_offsets"]
        length = 2 * k * n
        start = base + lo + matrix_index * length
        check.require(start + length <= base + hi, "weight slice outside tensor")
        raw = os.pread(fd, length, start)
        check.require(len(raw) == length, "truncated weight slice")
    _require_finite_bf16(raw, "weight")
    return InputSliceEntry(role, source_uri_or_relpath or Path(path).name, start, start + length - 1,
                           length, bytes_sha256hex(raw), GramPacking.NONE)


class RollingGramWindow:
    """One writer per staging root. Only a seal releases a layer. Manifests survive a seal."""

    def __init__(self, root: Path, max_staged_layers: int = 2):
        self.root = Path(root)
        self.max_staged_layers = check.integer(max_staged_layers, where="layer limit", minimum=1)
        self._layers: dict[int, dict[Path, int]] = {}
        for directory in (self.root / "grams").glob("[0-9]*"):
            self._recover_layer(directory)
        check.require(len(self._layers) <= self.max_staged_layers, "too many staged layers")

    def _recover_layer(self, directory: Path) -> None:
        layer = int(directory.name)
        check.require(directory.name == str(layer) and not directory.is_symlink(), "invalid layer directory")
        for path in directory.glob(".stage-*"):
            path.unlink()
        objects = {}
        for path in directory.iterdir():
            check.sha256(path.name, where="Gram file")
            check.require(path.is_file() and not path.is_symlink(), "invalid staged Gram")
            objects[path] = path.stat().st_size
        if objects:
            self._layers[layer] = objects
        else:
            directory.rmdir()
            self._layers.pop(layer, None)

    @property
    def staged_bytes(self) -> int:
        """Count each staged Gram object once, even when several entries use it."""
        return sum(sum(objects.values()) for objects in self._layers.values())

    @property
    def staged_layers(self) -> tuple[int, ...]:
        return tuple(sorted(self._layers))

    def stage_gram(self, layer: int, role: InputRole, matrix: np.ndarray, *, stage: bool = True) -> InputSliceEntry:
        check.integer(layer, where="layer", minimum=0)
        role = InputRole(role)
        role.require_packing(GramPacking.FP32_UPPER_TRI_PACKED)
        check.require(not stage or layer in self._layers or len(self._layers) < self.max_staged_layers,
                      "seal a layer before staging another")
        raw = pack_gram(matrix)
        directory = self.root / "grams" / str(layer)
        if stage:
            directory.mkdir(parents=True, exist_ok=True)
            objects = self._layers.setdefault(layer, {})
            try:
                digest = publish_atomic(directory, raw)["sha256"]
            except BaseException:
                # The final link can exist even if the directory sync failed.
                self._recover_layer(directory)
                raise
            objects[directory / digest] = len(raw)
        else:
            digest = bytes_sha256hex(raw)
        path = directory / digest
        return InputSliceEntry(role, path.relative_to(self.root).as_posix(), 0, len(raw) - 1, len(raw),
                               digest, GramPacking.FP32_UPPER_TRI_PACKED)

    def seal_layer(self, layer: int) -> None:
        check.integer(layer, where="layer", minimum=0)
        objects = self._layers.get(layer)
        if objects is not None:
            for path in tuple(objects):
                path.unlink(missing_ok=True)
                del objects[path]
            (self.root / "grams" / str(layer)).rmdir()
            del self._layers[layer]

    def write_manifest(self, manifest: ComputeInputManifestV2) -> Path:
        directory = self.root / "manifests"
        name = f"{manifest.sha256}.json"
        publish_atomic(directory, manifest.canonical_bytes(), name=name)
        return directory / name


def build_expert_input_manifest(*, window: RollingGramWindow, layer: int, cell_id: str, source_weight_digest: str,
                                weights: Sequence[InputSliceEntry], gram_h13: np.ndarray, gram_h2: np.ndarray,
                                prior_h13: np.ndarray | None = None, prior_h2: np.ndarray | None = None,
                                stage: bool = True,
                                ) -> ComputeInputManifestV2:
    """Set stage=False to compute the same manifest without writing files or reserving a layer."""
    k, n = len(gram_h13), len(gram_h2)
    require_aligned(k, n)
    check.require(len(weights) == 3 and {w.role for w in weights} == set(WEIGHT_ROLES)
                  and all(w.byte_size == 2 * k * n for w in weights), "expected three complete BF16 weights")
    check.require((prior_h13 is None or prior_h13.shape == gram_h13.shape)
                  and (prior_h2 is None or prior_h2.shape == gram_h2.shape), "wrong prior shape")
    grams = ((InputRole.GRAM_H13, gram_h13), (InputRole.GRAM_H2, gram_h2),
             (InputRole.PRIOR_H13, prior_h13), (InputRole.PRIOR_H2, prior_h2))
    entries = tuple(weights) + tuple(window.stage_gram(layer, role, h, stage=stage)
                                     for role, h in grams if h is not None)
    manifest = ComputeInputManifestV2(cell_id, source_weight_digest, entries)
    if stage:
        window.write_manifest(manifest)
    return manifest


def expert_numeric_contract(experts: Sequence[tuple[ComputeInputManifestV2, int, Mapping[str, str]]]) -> bytes:
    """Pin the routed sample counts and leaf names for all experts under one computation digest."""
    records = {}
    for manifest, samples, leaves in experts:
        check.integer(samples, where="routed samples", minimum=0)
        check.require(set(leaves) == set(EXPERT_ROLE_ORDER) and len(set(leaves.values())) == 3, "wrong leaf roster")
        key = codec.sha256({e.role: e.sha256 for e in manifest.entries})
        check.require(key not in records, "ambiguous expert inputs")
        records[key] = dict(samples=samples, leaves=leaves)
    return codec.encoded(dict(encoder=ENCODER_CONTRACT_VERSION, price="routed_unit", scale=WIRE_SCALE_DTYPE,
                              experts=records))


def _expert_plane_layout(role, k, n, rate):
    check.require(role in EXPERT_ROLE_ORDER, "unknown expert role")
    if role == "w2":
        k, n = n, k
    sizes = urtq_linear_bytes(k, n, rate, allow_v11=is_v11_quarter_rate(rate))
    scale = {"bfloat16": "BF16"}[WIRE_SCALE_DTYPE]
    return (("I16", sizes.trellis_shape, sizes.trellis_bytes), ("I32", (), sizes.marker_bytes),
            (scale, (k,), sizes.suh_bytes), (scale, (n,), sizes.svh_bytes))


@dataclass(frozen=True)
class ExpertRoleWire:
    """Original little-endian plane bytes and the worker's verdict for one projection."""

    role: str
    leaf_id: str
    guard_rejected: bool
    planes: Mapping[str, bytes]

    def dsv41_planes(self, k: int, n: int, rate: int | float) -> tuple[Dsv41CellPlane, ...]:
        check.require(tuple(self.planes) == WIRE_PLANE_ORDER, "invalid wire plane order")
        check.require(self.planes["urtq1"] == WIRE_MARKER, "wrong URTQ1 marker")
        prefix = f"{self.leaf_id}|{format_urtq_name(rate, allow_v11=is_v11_quarter_rate(rate))}."
        result = []
        layout = _expert_plane_layout(self.role, k, n, rate)
        for (name, raw), (dtype, shape, size) in zip(self.planes.items(), layout, strict=True):
            check.require(len(raw) == size, f"wrong {name} byte count")
            if dtype == "BF16":
                _require_finite_bf16(raw, "scale")
            result.append(Dsv41CellPlane(prefix + name, dtype, shape, raw))
        return tuple(result)

    def dsv41_wire_sha256(self, k: int, n: int, rate: int | float) -> str:
        return compute_dsv41_cell_wire_sha256(self.dsv41_planes(k, n, rate))


def serialize_expert_rate_wire(roles: Sequence[ExpertRoleWire], k: int, n: int,
                               rate: int | float) -> tuple[bytes, UploadReceiptMeta]:
    """The upload hashes raw concatenations. DSV4.1 separately hashes named tensor records."""
    check.require(tuple(r.role for r in roles) == EXPERT_ROLE_ORDER, "invalid expert role order")
    parts, claims = [], []
    for role in roles:
        data = [p.data for p in role.dsv41_planes(k, n, rate)]
        parts.extend(data)
        claims.append(RoleUploadEntry(role.role, role.leaf_id, sum(map(len, data)), chunks_sha256hex(data),
                                      role.guard_rejected))
    raw = b"".join(parts)
    label = format_urtq_name(rate, allow_v11=is_v11_quarter_rate(rate))
    upload = UploadReceiptMeta(label, len(raw), bytes_sha256hex(raw), tuple(claims))
    upload.require_budget(expert_rate_bytes(k, n, (rate,)))
    return raw, upload


def parse_expert_rate_wire(raw: bytes, k: int, n: int, upload: UploadReceiptMeta) -> tuple[ExpertRoleWire, ...]:
    """Require the receipt because a raw trellis has no embedded checksum or role tags."""
    rate = parse_urtq_format_name(upload.rate_label, allow_v11=True)
    upload.require_budget(expert_rate_bytes(k, n, (rate,)))
    check.require(len(raw) == upload.byte_size and bytes_sha256hex(raw) == upload.wire_sha256,
                  "expert wire differs from receipt")
    roles, offset = [], 0
    for claim in upload.roles:
        start, planes = offset, {}
        layout = _expert_plane_layout(claim.role, k, n, rate)
        for name, (_, _, size) in zip(WIRE_PLANE_ORDER, layout, strict=True):
            planes[name] = raw[offset:offset + size]
            offset += size
        check.require(offset - start == claim.byte_size and chunks_sha256hex(planes.values()) == claim.wire_sha256,
                      "role wire differs from receipt")
        role = ExpertRoleWire(claim.role, claim.leaf_id, claim.guard_rejected, planes)
        role.dsv41_planes(k, n, rate)
        roles.append(role)
    return tuple(roles)
