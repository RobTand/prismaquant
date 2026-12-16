"""Tessera units and a DIAG_SV test codec for the post-pack QAD tests."""
from dataclasses import replace

import torch
from tessera.alphabet import E2M1_GRID, E4M3_GRID
from tessera.container import parse, plane_ranges, serialize
from tessera.encode import encode_unit
from tessera.fused_frame import pack_fused
from tessera.manifest import BodyKind, ScalePlaneKind as Plane
from tessera.planes import PlaneKind
from tessera.unit_artifact import build_unit_artifact

from prismaquant.digests import bytes_sha256digest


def diag_sv_unit(kind, *, shape=(64, 64), fitted=False, release=0):
    grid = E4M3_GRID if kind in (Plane.CHANNEL, Plane.MX) and not release else E2M1_GRID
    rate = 4 if grid is E4M3_GRID else 2
    weights = torch.randn(shape, generator=torch.Generator().manual_seed(67)) / shape[1]**.5
    unit = encode_unit(weights, grid, (rate,) * shape[1], None, body=BodyKind.WINDOW, window_bits=8,
                       scale_plane=kind, with_diagonals=fitted, released_positions=release, scale_refit=0, completion=0)
    return build_unit_artifact(unit, "w", grid, rate * 256, None, fixture_id=None)[2]


def read_diag_sv(blob):
    art = parse(blob)
    for p, start, size, _ in plane_ranges(art.manifest, art.terminal):
        if p.kind is PlaneKind.DIAG_SV and size:
            return torch.frombuffer(bytearray(art.plane_region[start:start+size]), dtype=torch.float16)


def rewrite_diag_sv(blob, sv):
    """Use the pinned container writer and its digest checks for the test codec."""
    art = parse(blob)
    assert sv.device.type == "cpu" and sv.dtype == torch.float16 and sv.shape == (art.manifest.geometry.rows,)
    assert torch.isfinite(sv).all() and (sv > 0).all()
    region, planes = bytearray(art.plane_region), []
    for p, start, size, _ in plane_ranges(art.manifest, art.terminal):
        if p.kind is PlaneKind.DIAG_SV:
            data = sv.numpy().tobytes()
            assert len(data) == size
            region[start:start+size] = data
            p = replace(p, content_digest=bytes_sha256digest(data))
        planes.append(p)
    terms = tuple(replace(t, payload_digest=bytes_sha256digest(region[:t.exact_bytes])) for t in art.manifest.terminals)
    return serialize(replace(art.manifest, planes=tuple(planes), terminals=terms,
                             payload_digest=bytes_sha256digest(region)), bytes(region))


DIAG_SV_CODEC = read_diag_sv, rewrite_diag_sv


def fused_frame(*members):
    return torch.frombuffer(bytearray(pack_fused(members)), dtype=torch.uint8)
