"""Offline PQX lookup prices in B2 units (nats per token). No decoder weights are needed."""
from collections.abc import Mapping
import math

import torch

from . import mul1_ring_encode as ring, pqx_spec as spec
from .contract_checks import Contract

_check = Contract(ValueError)


def _tensor(value, name):
    if (not isinstance(value, torch.Tensor) or value.device.type != "cpu" or not value.numel()
            or value.is_complex() or value.dtype == torch.bool or not torch.isfinite(value).all()):
        raise ValueError(f"{name} must be a finite real CPU tensor")
    return value.detach()


def _weight(value, ple):
    w = _tensor(value, "weight")
    if w.ndim != 2 or not w.is_floating_point():
        raise ValueError("expected a floating weight matrix")
    if ple and (w.size(1) > spec.PLE_MAX_DIM or w.size(1) % spec.TILE):
        raise ValueError("invalid PLE dimension")
    return w


def _surrogate(weight, hits, hessian, diag_fisher, *, ple):
    """Validate curvature once per menu. Bound the FP64 difference buffer for large vocabularies."""
    rows, dim = weight.shape
    name = "row_hits" if ple else "token_probs"
    p = _tensor(hits, name).double()
    mass = p.sum().item()
    if (p.shape != (rows,) or (p < 0).any() or not math.isfinite(mass) or mass <= 0
            or not ple and abs(mass - 1) > 1e-5 or ple and mass > 1 and abs(mass - round(mass)) > 1e-5):
        raise ValueError(f"invalid {name} shape, sign or total")
    if (hessian is None) == (diag_fisher is None):
        raise ValueError("supply exactly one of hessian and diag_fisher")
    if hessian is not None:
        h = _tensor(hessian, "hessian").double()
        if h.shape != (dim, dim):
            raise ValueError("invalid hessian shape")
        tol = 1e-8 * max(1., torch.linalg.vector_norm(h).item())
        if not math.isfinite(tol) or torch.linalg.vector_norm(h - h.T) > tol:
            raise ValueError("hessian must be symmetric")
        if torch.linalg.eigvalsh((h + h.T) / 2)[0] < -tol:
            raise ValueError("hessian must be positive semidefinite")
    else:
        f = _tensor(diag_fisher, "diag_fisher")
        if f.shape not in ((dim,), weight.shape) or (f < 0).any():
            raise ValueError("invalid diag_fisher shape or sign")

    def score(candidate):
        candidate = _weight(candidate, ple)
        if candidate.shape != weight.shape:
            raise ValueError("weight shapes differ")
        step = max(1, (1 << 20) // dim)
        total = weight.new_zeros((), dtype=torch.float64)
        for start in range(0, rows, step):
            part = slice(start, start + step)
            delta = candidate[part].double() - weight[part].double()
            if hessian is None:
                total += (delta.square() * (f if f.ndim == 1 else f[part]) * p[part, None]).sum()
            else:
                covariance = (delta * p[part, None]).T @ delta
                total += (covariance * h).sum()
        if not torch.isfinite(total):
            raise ValueError("nonfinite KL surrogate")
        return max(0., 0.5 * total.item())

    return score


def kl_surrogate_embed_tokens(weight_orig, weight_cand, token_probs, *, hessian=None, diag_fisher=None) -> float:
    """One half the token probability weighted quadratic error, in nats per token."""
    return _surrogate(_weight(weight_orig, False), token_probs, hessian, diag_fisher, ple=False)(weight_cand)


def kl_surrogate_ple(weight_orig, weight_cand, row_hits, *, hessian=None, diag_fisher=None) -> float:
    """Use expected hits per token directly. Multiple heads can give more than one hit per token."""
    return _surrogate(_weight(weight_orig, True), row_hits, hessian, diag_fisher, ple=True)(weight_cand)


def _menu(kind, unified_memory, formats, *, tied=False, streamed=False):
    if type(streamed) is not bool:
        raise ValueError("streamed must be boolean")
    if formats is None:
        formats = () if streamed else ("BF16",)
        if not tied:
            formats += tuple(spec.format_mul1_ring_name(k, streamed=streamed) for k in (4, 6, 8))
        if unified_memory is False:
            formats += (spec.HOST_BF16_FORMAT,)
    if (not isinstance(formats, (list, tuple)) or not formats or not all(isinstance(f, str) for f in formats)
            or len(set(formats)) != len(formats)):
        raise ValueError(f"empty, duplicate or invalid {kind} formats")
    for fmt in formats:
        spec.check_lookup_format(kind, fmt, unified_memory, tied=tied, require=_check.require)
    return tuple(formats)


def embed_tokens_candidate_menu(*, unified_memory, tied=False, formats=None) -> tuple[str, ...]:
    return _menu("embed_tokens", unified_memory, formats, tied=tied)


def ple_candidate_menu(*, unified_memory, streamed=False, formats=None) -> tuple[str, ...]:
    return _menu("ple", unified_memory, formats, streamed=streamed)


def _price_lookup(owner, weight, kind, menu, unified_memory, hits, hessian, diag_fisher, measured_kl,
                  rank, ranks, workers, backend, **geometry):
    ple = kind == "ple"
    weight = _weight(weight, ple)
    if not isinstance(owner, str) or not owner:
        raise ValueError("invalid lookup owner")
    unit = dict(structure=kind, out_features=weight.size(0), in_features=weight.size(1), **geometry)
    if rank is not None:
        unit["rank"] = rank
    if ranks is not None:
        unit["ranks"] = ranks
    spec.pqx_declared_ranks(unit, owner)
    layouts = {fmt: spec.pqx_lookup_bytes(owner, unit, fmt, unified_memory) for fmt in menu}
    supplied = any(x is not None for x in (hits, hessian, diag_fisher))
    if measured_kl is not None:
        if supplied or not isinstance(measured_kl, Mapping) or measured_kl.keys() != layouts.keys():
            raise ValueError("measured_kl must cover exactly the menu and exclude surrogate inputs")
        basis = "measured_kl"
    elif supplied or any(map(spec.is_mul1_ring_ple_format_name, menu)):
        score = _surrogate(weight, hits, hessian, diag_fisher, ple=ple)
        basis = "hessian" if hessian is not None else "diag_fisher"

    prices, scores = {}, {}
    for fmt, layout in layouts.items():
        raw = fmt in ("BF16", spec.HOST_BF16_FORMAT)
        if measured_kl is not None:
            kl = measured_kl[fmt]
            if type(kl) not in (int, float) or not math.isfinite(kl) or kl < 0 or raw and kl != 0:
                raise ValueError(f"invalid measured_kl for {fmt}")
        elif raw:
            kl = 0.
        else:
            k, _ = spec.parse_mul1_ring_ple_format_name(fmt)
            if k not in scores:
                if ple:
                    packed = ring.encode_mul1_ring_ple(weight, k, workers=workers, backend=backend)
                    candidate = ring.decode_mul1_ring_ple(packed, k, weight.size(1))
                else:
                    _, planes = ring.encode_mul1_ring_embedding(weight, k, seed=unit["seed"], workers=workers, backend=backend)
                    candidate = ring.decode_mul1_ring_embedding(**planes, k=k)
                scores[k] = score(candidate)
            kl = scores[k]
        prices[fmt] = dict(b2=float(kl), shape=list(weight.shape), pricing_basis="lossless" if raw else basis,
                           disk_bytes=layout.disk_bytes, resident_bytes=layout.resident_bytes)
    return unit, prices


def price_embed_tokens_unit(owner, weight, *, unified_memory, tied=False, token_probs=None, hessian=None,
                            diag_fisher=None, measured_kl=None, formats=None, tp_axis="replicated", rank=None,
                            ranks=None, seed=0, workers=1, backend=None) -> tuple[dict, dict]:
    """Return the unit and its complete menu of unsharded prices. The schedule applies TP."""
    if type(seed) is not int:
        raise ValueError("invalid embedding seed")
    menu = embed_tokens_candidate_menu(unified_memory=unified_memory, tied=tied, formats=formats)
    return _price_lookup(owner, weight, "embed_tokens", menu, unified_memory, token_probs, hessian, diag_fisher,
                         measured_kl, rank, ranks, workers, backend, tp_axis=tp_axis, tied=tied, seed=seed)


def price_ple_unit(owner, weight, *, unified_memory, row_hits=None, hessian=None, diag_fisher=None,
                   measured_kl=None, formats=None, streamed=False, rank=None, ranks=None, workers=1,
                   backend=None) -> tuple[dict, dict]:
    """Price one replicated or streamed PLE table, excluding architecture-specific head metadata."""
    menu = ple_candidate_menu(unified_memory=unified_memory, streamed=streamed, formats=formats)
    return _price_lookup(owner, weight, "ple", menu, unified_memory, row_hits, hessian, diag_fisher,
                         measured_kl, rank, ranks, workers, backend, streamed=streamed)


def price_multi_ple_sidecar(tables, *, unified_memory, **defaults) -> tuple[dict[str, dict], dict[str, dict]]:
    """Map each owner to price_ple_unit arguments, including weight. Per-table fields override defaults."""
    if not isinstance(tables, Mapping) or not tables:
        raise ValueError("expected PLE tables")
    units, prices = {}, {}
    for owner, table in tables.items():
        args = dict(table) if isinstance(table, Mapping) else dict(weight=table)
        units[owner], prices[owner] = price_ple_unit(owner, unified_memory=unified_memory, **(defaults | args))
    return units, prices
