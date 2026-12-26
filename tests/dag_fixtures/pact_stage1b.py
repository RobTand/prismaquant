"""Extracted fixtures from tests/test_pact_stage1b.py (auto-split to avoid test-to-test imports)."""

from dataclasses import asdict
import json
import torch
from safetensors.torch import save
from prismaquant import urtq_spec
from prismaquant.activation_cache_io import write_activation_cache_entry
from prismaquant.urtq_lane import render_production as render_urtq
from prismaquant.digests import file_sha256hex
from prismaquant.pqx_cache import PqxCache
from prismaquant.pqx_pool import CacheKey
from prismaquant.pact_b2_rows import B2Rows
from prismaquant.pact_campaign_io import write
from prismaquant.pact_campaign_probe import measure_b2
from prismaquant.pact_campaign_wire import render_groups, scored_wires
from prismaquant.fold_alias import fold_alias, is_fold
from prismaquant.pact_stage1b import EncoderMetric, Folder
from prismaquant.tensor_digests import token_ids_int32_sha256


FMT = "URTQ1_KA4_M0000"


ALIAS = fold_alias(FMT, "full")


N, K, S, T, P = 32, 64, 6, 8, 2


UNIT = {"p": "model.p"}.__getitem__  # Projection name to capture unit.


def _gen(seed):
    return torch.Generator().manual_seed(seed)


ENCODER_ROWS = torch.arange(2 * T).reshape(2, T)


CAL_ID = token_ids_int32_sha256([ENCODER_ROWS])  # An entry encoded on the encoder draw carries its token digest.


def _pool(root, seed=3, cal_id=CAL_ID):
    g = _gen(seed)
    key = CacheKey("p", 4, "urtq1_cubic", "src", cal_id, "enc", 0.025, 19021, "refit_p2", "ieee_fp32", quant_format="urtq1")
    tensors = {"ext.trellis": torch.randint(-2**15, 2**15, (K // 16, N // 16, 64), dtype=torch.int16, generator=g),
               "urtq1": torch.tensor(urtq_spec.URTQ1_MARKER, dtype=torch.int32),
               "su": (0.01 * (1 + torch.rand(K, generator=g))).half(), "sv": (1 + torch.rand(N, generator=g)).half()}
    cache = PqxCache(root)
    cache.put_tensors(key, tensors)
    w_hat = render_urtq(torch.zeros(N, K), FMT, qname="p", levers=dict(urtq_tensors=tensors))
    # The source differs from the render by output and input scale errors and a small residual.
    weight = (w_hat * (1 + 0.1 * torch.randn(N, 1, generator=g)) * (1 + 0.1 * torch.randn(1, K, generator=g))
              + 1e-3 * w_hat.std() * torch.randn(N, K, generator=g))
    catalog = {FMT: {"p": dict(cache_key=asdict(key), file=key.path, size=cache.get(key)["size"])}}
    return key, tensors, weight, w_hat, catalog


def _capture(root, *, count=64, fisher=True, encoder_rows=None, fit_rows=None, mixing=None, seed=5, scope="all",
             fisher_sha256=None):
    """An encoder-draw capture written by the real capture entry writer, and the spec pins of both draws. The capture
    identity names its Fisher digest and the token scope of that Fisher."""
    g = _gen(seed)
    x = torch.randn(count, K, generator=g) @ (mixing if mixing is not None else torch.eye(K))
    entry = write_activation_cache_entry(root / "inputs", "model.p", x[:1], source="test", hessian=x.T @ x,
                                         count=count, max_abs=float(x.abs().max()))
    record = dict(path=str(entry.relative_to(root)), sha256=file_sha256hex(entry))
    receipt = {}
    if fisher:
        receipt["hout_diags"] = write(root, "hout_diags.safetensors", save({"model.p": 1 + torch.rand(N, generator=g)}))
    identity = dict(hout_diag_sha256=fisher_sha256 or receipt.get("hout_diags", {}).get("sha256"),
                    hout_diag_provenance=dict(token_scope=scope))
    manifest = write(root, "capture_manifest.json", json.dumps(dict(entries={"model.p": record}, identity=identity)).encode())
    encoder = encoder_rows if encoder_rows is not None else ENCODER_ROWS
    fit = fit_rows if fit_rows is not None else 1000 + torch.arange(S * T).reshape(S, T)
    enc_ref = write(root, "encoder_ids.safetensors", save({"input_ids": encoder}))
    fit_ref = write(root, "fit_ids.safetensors", save({"input_ids": fit}))
    receipt |= dict(inputs=dict(fit_ids=dict(enc_ref)), capture_manifest=manifest)
    receipt_ref = write(root, "hessians.json", json.dumps(receipt).encode())
    return dict(encoder_capture=receipt_ref, encoder_ids=enc_ref, fit_ids=fit_ref), fit


def _windows(weight, seed=11):
    g = _gen(seed)
    return [[(("p",), torch.randn(T, K, generator=g), (weight,), torch.randn(P, T, N, generator=g))] for _ in range(S)]


def _chain(tmp_path, *, count=64):
    """The Stage 1 order: decode with the folder, menus of rendered aliases, one scored call with rows, rows, select."""
    key, tensors, weight, w_hat, catalog = _pool(tmp_path / "pool")
    spec, fit = _capture(tmp_path / "capture", count=count)
    folder = Folder(PqxCache(tmp_path / "pool"), EncoderMetric(tmp_path / "capture", spec, UNIT, fit, "all"), "full")
    menu = [FMT, ALIAS]
    groups = [[f for f, _ in group] for group in render_groups(catalog, menu, "p", tmp_path / "pool")]
    assert groups == [menu]  # The fold alias decodes with its encoder wire.
    renders, cells = scored_wires({"p": weight}, menu, tmp_path / "pool", catalog, {}, {}, fold=folder)
    menus = {"p": [f for f in menu if not is_fold(f) or ("p", f) in renders]}
    rows = B2Rows(S, P)
    scores, _ = measure_b2(fit, {}, renders, menus, {}, P, windows=_windows(weight), sequence_rows=rows)
    cells = {fmt: dict(row, b2=scores["p", fmt]) for fmt, row in cells["p"].items()}
    tensors_out = folder.select("p", cells, scores, rows.result())
    return key, tensors, weight, w_hat, folder, renders, scores, cells, tensors_out


CLEAN, FLAGGED = (dict(rel_frob=0.1, max_row_rel_frob=1.0, reasons=r) for r in ([], ["rel_frob"]))
