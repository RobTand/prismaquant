"""Resolve Tessera activation operators and verify published probes."""

from bisect import bisect_left
from dataclasses import dataclass
from math import copysign, ldexp
import re
import struct
from typing import Mapping

from .activation_operators import FP8_T2, NVFP4_T2

ROW_TERM_OPS = {
    NVFP4_T2: "tessera.multi_term_nvfp4.quantize_nvfp4_multi_term_cuda",
    FP8_T2: "tessera.two_term_fp8_cuda.quantize_e4m3_two_term_packed",
}

_ROCM_FP8_OP = "tessera.rdna_quant.e4m3_per_row_unfloored_t2_packed"

_WIDTH = 64
_FP32_MAX = float.fromhex("0x1.fffffep127")
_E2M1 = (0., .5, 1., 1.5, 2., 3., 4., 6.)
_E4M3 = tuple(ldexp(8 + (code & 7), (code >> 3) - 10) if code >= 8
              else ldexp(code, -9) for code in range(127))
_BACKEND_PLATFORMS = {
    "cuda": r"sm_[0-9]+",
    "rocm": r"gfx[0-9a-f]+",
}


def _f32(value: float) -> float:
    return struct.unpack(">f", struct.pack(">f", value))[0]


def _encode_finite_grid(value: float, grid: tuple[float, ...], sign: int) -> int:
    magnitude = abs(value)
    upper = bisect_left(grid, magnitude)
    if upper == len(grid):
        code = upper - 1
    elif upper == 0:
        code = 0
    else:
        below = magnitude - grid[upper - 1]
        above = grid[upper] - magnitude
        code = upper - int(below < above or (below == above and upper % 2 == 1))
    return code | (sign if copysign(1., value) < 0 else 0)


def _decode_finite_grid(code: int, grid: tuple[float, ...], sign: int) -> float:
    return copysign(grid[code & (sign - 1)], -1. if code & sign else 1.)


def _probe_rows(name: str) -> dict[str, tuple[str, ...]]:
    def words(*values: float) -> tuple[str, ...]:
        return tuple(struct.pack(">f", value)[:2].hex() for value in values) + (
            "0000",) * (_WIDTH - len(values))

    if name == NVFP4_T2:
        anchor = list(words(6, -6, .25, .75, 1.25, 1.75, 2.5, 3.5, 5, -5,
                            -.25, -.75, -1.25, -1.75, -2.5, -3.5))
        anchor[16], anchor[32], anchor[48] = words(2688, 6 * 2**-10, 6.25)[:3]
        midpoints = (*range(2, 16), 32)
    else:
        anchor = list(words(448, -448, 1.0625, -1.0625, 1.1875, -1.1875,
                            2**-10, -2**-10, 2**-9, -2**-9, 416, -416))
        midpoints = range(2, 8)

    rows = {"Z": words(*([0., -0.] * 32)), "S": words(2**-133, -2**-133),
            "A": tuple(anchor)}
    for label, step in (("A-", -1), ("A+", 1)):
        neighbor = anchor.copy()
        for column in midpoints:
            neighbor[column] = f"{int(anchor[column], 16) + step:04x}"
        rows[label] = tuple(neighbor)
    rows["L"] = words(32768, -32768, 1, -1)
    if name == FP8_T2:
        rows["F"] = words(2**-10, -2**-10, 3 * 2**-13, -3 * 2**-13)
    return rows


@dataclass(frozen=True, slots=True)
class _Term:
    codes: bytes
    row_scales: tuple[str, ...]
    group_scales: bytes = b""

    def as_row(self) -> list:
        return [self.codes.hex(), list(self.row_scales), self.group_scales.hex()]


@dataclass(frozen=True, slots=True)
class RowTermVector:
    id: str
    inputs: tuple[tuple[str, ...], ...]
    active_mask: tuple[bool, ...]
    terms: tuple[_Term, ...]

    def as_row(self) -> list:
        return [self.id, [list(row) for row in self.inputs], list(self.active_mask),
                [term.as_row() for term in self.terms]]


def _require_probe_fields(value, keys, where):
    if not isinstance(value, Mapping) or value.keys() != keys:
        raise ValueError(f"{where} must contain exactly {sorted(keys)}")


def _hex_bytes(value, size, where):
    if not isinstance(value, str) or len(value) != 2 * size or not re.fullmatch(r"[0-9a-f]+", value):
        raise ValueError(f"{where} must contain {size} bytes in lowercase hexadecimal")
    return bytes.fromhex(value)


def parse_row_terms(entry, name: str, platform: str, where: str
                    ) -> tuple[str, str, str, tuple[RowTermVector, ...]]:
    """Require each frozen input and placement from one measured binary."""
    _require_probe_fields(entry, {"vectors"}, where)
    rows = _probe_rows(name)
    placements = {label: (label,) for label in rows}
    placements.update(ordered=tuple(rows), padded=(None, *rows, None))
    vectors = entry["vectors"]
    if not isinstance(vectors, list):
        raise ValueError(f"{where}.vectors must be an array")
    backend = next((candidate for candidate, pattern in _BACKEND_PLATFORMS.items()
                    if re.fullmatch(pattern, platform)), None)
    if backend is None:
        raise ValueError(f"{where}: unsupported row_terms_v1 platform {platform!r}")

    parsed: dict[str, RowTermVector] = {}
    bindings = set()
    for vector in vectors:
        _require_probe_fields(vector, {"id", "kind", "input_bf16_bits", "shape", "active_mask",
                               "backend", "op", "kernel_build", "terms"}, where)
        ident = vector["id"]
        if not isinstance(ident, str) or ident not in placements or ident in parsed:
            raise ValueError(f"{where}: duplicate or unknown row_terms_v1 id {ident!r}")
        at = f"{where}.{ident}"
        if vector["kind"] != "row_terms_v1" or vector["backend"] != backend:
            raise ValueError(f"{at}: invalid row_terms_v1 kind or backend")
        op = vector["op"]
        expected_op = ROW_TERM_OPS[name] if backend == "cuda" else (
            _ROCM_FP8_OP if name == FP8_T2 else None)
        if not isinstance(op, str) or not op.strip() or (expected_op is not None and op != expected_op):
            raise ValueError(f"{at}: invalid row_terms_v1 op {op!r}")
        build = vector["kernel_build"]
        if not isinstance(build, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", build):
            raise ValueError(f"{at}.kernel_build must identify the loaded binary by SHA-256")
        bindings.add((op, build))

        labels = placements[ident]
        inputs = tuple(rows.get(label, ("0000",) * _WIDTH) for label in labels)
        mask = tuple(label is not None for label in labels)
        shape = vector["shape"]
        active = vector["active_mask"]
        if (shape != [len(labels), _WIDTH] or any(type(n) is not int for n in shape)
                or active != list(mask) or any(type(b) is not bool for b in active)
                or vector["input_bf16_bits"] != [word for row in inputs for word in row]):
            raise ValueError(f"{at}: shape, active_mask or input_bf16_bits differs from the frozen probe")
        terms = vector["terms"]
        if not isinstance(terms, list) or len(terms) != 2:
            raise ValueError(f"{at}.terms must contain the high and low terms")
        parsed[ident] = RowTermVector(
            ident, inputs, mask,
            tuple(_parse_term(term, len(labels), name == NVFP4_T2, f"{at}.terms[{i}]")
                  for i, term in enumerate(terms)),
        )
    if parsed.keys() != placements.keys() or len(bindings) != 1:
        raise ValueError(f"{where}.vectors must cover the frozen placements from one op and kernel_build")
    op, build = bindings.pop()
    return backend, op, build, tuple(parsed[label] for label in placements)


def _parse_term(term, rows: int, nvfp4: bool, where: str) -> _Term:
    keys = {"codes_hex", "row_scale_f32_bits"}
    _require_probe_fields(term, keys | ({"group_scales_hex"} if nvfp4 else set()), where)
    codes = _hex_bytes(term["codes_hex"], rows * (_WIDTH // 2 if nvfp4 else _WIDTH),
                       f"{where}.codes_hex")
    group_scales = (_hex_bytes(term["group_scales_hex"], rows * (_WIDTH // 16),
                               f"{where}.group_scales_hex") if nvfp4 else b"")
    scales = term["row_scale_f32_bits"]
    if not isinstance(scales, list) or len(scales) != rows:
        raise ValueError(f"{where}.row_scale_f32_bits must contain one FP32 word per row")
    for word in scales:
        _hex_bytes(word, 4, f"{where}.row_scale_f32_bits")
    return _Term(codes, tuple(scales), group_scales)


def _nvfp4_term(row: tuple[float, ...]) -> tuple[bytes, float, bytes, tuple[float, ...]]:
    peak = max(map(abs, row))
    multiplier = _f32(min(_FP32_MAX, 2688. / peak)) if _f32(peak / 2688.) else 1.
    codes, scales, residual = bytearray(), bytearray(), []
    for offset in range(0, len(row), 16):
        group = row[offset:offset + 16]
        scale_code = _encode_finite_grid(_f32(_f32(max(map(abs, group)) / 6.) * multiplier), _E4M3, 128)
        scale = _E4M3[scale_code]
        scales.append(scale_code)
        nibbles = [_encode_finite_grid(_f32(_f32(value * multiplier) / scale) if scale else 0., _E2M1, 8)
                   for value in group]
        codes.extend(low | high << 4 for low, high in zip(nibbles[::2], nibbles[1::2]))
        for value, code in zip(group, nibbles):
            decoded = _f32(_f32(_decode_finite_grid(code, _E2M1, 8) * scale) / multiplier)
            residual.append(_f32(value - decoded))
    return bytes(codes), multiplier, bytes(scales), tuple(residual)


def _fp8_term(row: tuple[float, ...]) -> tuple[bytes, float, bytes, tuple[float, ...]]:
    scale = _f32(max(map(abs, row)) / 448.)
    # A zero scale uses the input directly. E4M3FN preserves the sign of zero.
    codes = bytes(_encode_finite_grid(_f32(value / scale) if scale else value, _E4M3, 128) for value in row)
    residual = tuple(_f32(value - _f32(_decode_finite_grid(code, _E4M3, 128) * scale))
                     for value, code in zip(row, codes))
    return codes, scale, b"", residual


def verify_row_terms(name: str, vectors: tuple[RowTermVector, ...]) -> None:
    """Check both terms of each row, including the zero-fill padding."""
    quantize = _nvfp4_term if name == NVFP4_T2 else _fp8_term
    for vector in vectors:
        rows = [tuple(struct.unpack(">f", bytes.fromhex(word + "0000"))[0] for word in row)
                for row in vector.inputs]
        for index, observed in enumerate(vector.terms):
            codes, scales, groups, residuals = zip(*(quantize(row) for row in rows))
            expected = _Term(b"".join(codes), tuple(struct.pack(">f", s).hex() for s in scales),
                             b"".join(groups))
            for field in ("codes", "row_scales", "group_scales"):
                if getattr(observed, field) != getattr(expected, field):
                    raise ValueError(f"{name}.{vector.id}.terms[{index}].{field} differs from the CPU reference")
            rows = residuals
