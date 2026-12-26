"""Stage 1b (R1 P1-05): encoder-draw metric, fold, publish, read back, score both renders, price the measured minimum."""
from dataclasses import asdict
import json

import pytest
import torch
from safetensors.torch import save

from prismaquant import urtq_spec
from prismaquant.activation_cache_io import write_activation_cache_entry
from prismaquant.urtq_lane import render_production as render_urtq
from prismaquant.digests import file_sha256hex
from prismaquant.pqx_cache import PqxCache
from prismaquant.pqx_pool import CacheKey
from prismaquant.trace_disjointness import TraceDisjointnessError
from prismaquant.pact_b2_rows import B2Rows
from prismaquant.pact_campaign_io import write
from prismaquant.pact_campaign_probe import measure_b2
from prismaquant.pact_campaign_wire import render_groups, scored_wires
from prismaquant.fold_alias import fold_alias, is_fold
from prismaquant.pact_stage1b import EncoderMetric, Folder, allocation_from_prices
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


def test_stage1_chain_prices_the_lower_measured_render_and_carries_its_key(tmp_path):
    key, tensors, weight, w_hat, folder, renders, scores, cells, rows = _chain(tmp_path)
    record = folder.records["p", FMT]
    assert set(renders) == {("p", FMT), ("p", ALIAS)} and set(cells) == {FMT}  # The alias row merged into its cell.
    row = cells[FMT]
    assert row["b2_raw"] == scores["p", FMT] and row["b2_fold"] == scores["p", ALIAS]
    assert row["b2"] == min(row["b2_raw"], row["b2_fold"]) and row["b2_fold"] < row["b2_raw"]  # The fold wins here.
    assert row["render"] == "kl_fold_full" and row["cache_key"] == record["fold"]["cache_key"]
    assert row["wire_sha256"] == PqxCache(tmp_path / "pool").entry_digests(CacheKey(**row["cache_key"]))[0]
    assert row["recoverable"]["measured"] == dict(total=row["b2_raw"], irreducible=row["b2_fold"],
                                                  recoverable=row["b2_raw"] - row["b2_fold"])
    assert row["encoder_ids_sha256"] and row["fit_ids_sha256"] and row["health"]["clip_frac"] is not None
    # Both renders keep their signed rows; the per-sequence vector sums to the price.
    assert set(rows) == {f"p|{FMT}|{r}|{f}" for r in ("encoder", "kl_fold_full") for f in ("b2_seq", "z")}
    assert rows[f"p|{FMT}|kl_fold_full|b2_seq"].shape == (S,) and rows[f"p|{FMT}|encoder|z"].shape == (S, P)
    assert float(rows[f"p|{FMT}|kl_fold_full|b2_seq"].sum()) == pytest.approx(row["b2"], rel=1e-12)
    allocation = allocation_from_prices({"p": FMT}, {"p": cells})
    assert allocation == {"p": dict(format=FMT, cache_key=record["fold"]["cache_key"], size=row["cache_size"],
                                    sha256=row["wire_sha256"])}


def test_stored_fold_is_the_scaled_encoder_render_with_the_same_trellis(tmp_path):
    key, tensors, weight, w_hat, folder, renders, *_ = _chain(tmp_path)
    fold_key = CacheKey(**folder.records["p", FMT]["fold"]["cache_key"])
    assert fold_key.scale_fit == "kl_kfac_full" and fold_key.path != key.path
    _, stored, header = PqxCache(tmp_path / "pool").read_tensors(fold_key)
    assert torch.equal(stored["ext.trellis"], tensors["ext.trellis"]) and torch.equal(stored["urtq1"], tensors["urtq1"])
    # Independent oracle: the stored scales are the encoder scales times the solve, rounded once to the stored dtype.
    from prismaquant.pact_scale_projection import project_scales
    metric = folder.metric("p")
    fold = project_scales(weight.double(), w_hat.double(), *metric, sigma="full")
    expected = w_hat.double() * fold.out_scale[:, None] * fold.in_scale[None, :]
    eps = 1.01 * (2.0 ** -10 if fold_key.scale_dtype == "fp16" else 2.0 ** -7)  # Two roundings of the scales.
    assert torch.allclose(renders["p", ALIAS].double(), expected, rtol=eps, atol=0)
    assert '"theta_sha256"' in header["meta"] and folder.records["p", FMT]["theta_sha256"] in header["meta"]


def test_encoder_metric_refuses_a_shared_row_a_missing_fisher_and_another_draw(tmp_path):
    shared = 1000 + torch.arange(S * T).reshape(S, T)
    spec, fit = _capture(tmp_path / "a", encoder_rows=shared[:2])
    with pytest.raises(TraceDisjointnessError, match="encoder rows"):
        EncoderMetric(tmp_path / "a", spec, UNIT, fit, "all")
    spec, fit = _capture(tmp_path / "b", fisher=False)
    with pytest.raises(ValueError, match="capture_hout_diag"):
        EncoderMetric(tmp_path / "b", spec, UNIT, fit, "all")
    spec, fit = _capture(tmp_path / "c")
    with pytest.raises(ValueError, match="not of the encoder draw"):
        EncoderMetric(tmp_path / "c", dict(spec, encoder_ids=spec["fit_ids"]), UNIT, fit, "all")
    EncoderMetric(tmp_path / "c", spec, UNIT, fit, "all")  # The same capture with its own draw is admitted.


def test_a_stale_fold_entry_is_refused(tmp_path):
    key, tensors, weight, w_hat, catalog = _pool(tmp_path / "pool")
    spec, fit = _capture(tmp_path / "capture")
    folder = Folder(PqxCache(tmp_path / "pool"), EncoderMetric(tmp_path / "capture", spec, UNIT, fit, "all"), "full")
    first = folder("p", FMT, weight, key, tensors, w_hat)
    assert first is not None
    # Another solve (a different source) of the same cell finds the first entry at its key and must refuse it.
    with pytest.raises(ValueError, match="holds other planes for the same PQX cache key"):
        folder("p", FMT, weight * (1 + 0.1 * torch.randn(N, 1, generator=_gen(9))), key, tensors, w_hat)


def test_a_null_metric_writes_no_fold_and_prices_the_encoder_render(tmp_path):
    key, tensors, weight, w_hat, catalog = _pool(tmp_path / "pool")
    spec, fit = _capture(tmp_path / "capture", mixing=torch.zeros(K, K))  # Zero Gram: no curvature.
    folder = Folder(PqxCache(tmp_path / "pool"), EncoderMetric(tmp_path / "capture", spec, UNIT, fit, "all"), "full")
    renders, cells = scored_wires({"p": weight}, [FMT, ALIAS], tmp_path / "pool", catalog, {}, {}, fold=folder)
    assert set(renders) == {("p", FMT)} and folder.records["p", FMT]["reason"] == "null_metric"
    rows = B2Rows(S, P)
    scores, _ = measure_b2(fit, {}, renders, {"p": [FMT]}, {}, P, windows=_windows(weight), sequence_rows=rows)
    cells = {FMT: dict(cells["p"][FMT], b2=scores["p", FMT])}
    folder.select("p", cells, scores, rows.result())
    assert cells[FMT]["render"] == "encoder" and cells[FMT]["b2_fold"] is None and cells[FMT]["b2"] == scores["p", FMT]
    assert cells[FMT]["cache_key"] == asdict(key) and cells[FMT]["recoverable"]["reason"] == "null_metric"


@pytest.mark.parametrize("fold_b2", [2.0, 1.0])  # A losing fold and a tie both keep the encoder render.
def test_a_losing_or_tied_fold_keeps_the_encoder_key(tmp_path, fold_b2):
    key, tensors, weight, w_hat, folder, renders, scores, *_ = _chain(tmp_path)
    rows = B2Rows(S, P)
    measure_b2(torch.zeros(S, T, dtype=torch.long), {}, renders, {"p": [FMT, ALIAS]}, {}, P, windows=_windows(weight),
               sequence_rows=rows)
    cells = {FMT: dict(cache_path=key.path, cache_size=1, b2=1.0, guard=CLEAN),
             ALIAS: dict(cache_path="x", cache_size=2, b2=fold_b2, guard=CLEAN)}
    folder.select("p", cells, {("p", FMT): 1.0, ("p", ALIAS): fold_b2}, rows.result())
    row = cells[FMT]
    assert row["render"] == "encoder" and row["b2"] == 1.0 and row["cache_key"] == asdict(key)
    assert allocation_from_prices({"p": FMT}, {"p": cells})["p"]["cache_key"] == asdict(key)
    with pytest.raises(ValueError, match="measured minimum"):  # A row that prices the higher render is refused.
        allocation_from_prices({"p": FMT}, {"p": {FMT: dict(row, b2=fold_b2 + 1)}})


CLEAN, FLAGGED = (dict(rel_frob=0.1, max_row_rel_frob=1.0, reasons=r) for r in ([], ["rel_frob"]))


@pytest.mark.parametrize("wire", [False, True])
@pytest.mark.parametrize("raw,fold,fold_b2,ships", [
    (CLEAN, CLEAN, 0.5, "kl_fold_full"), (FLAGGED, CLEAN, 2.0, "kl_fold_full"), (CLEAN, FLAGGED, 0.5, "encoder"),
    (FLAGGED, FLAGGED, 0.5, None)])
def test_a_row_collapse_verdict_decides_before_the_measured_price(tmp_path, raw, fold, fold_b2, ships, wire):
    """WS-10b: B2 does not see a collapsed row. A flagged render loses to a clean one; two flagged renders cannot ship."""
    key, tensors, weight, w_hat, folder, renders, *_ = _chain(tmp_path)
    rows = B2Rows(S, P)
    measure_b2(torch.zeros(S, T, dtype=torch.long), {}, renders, {"p": [FMT, ALIAS]}, {}, P, windows=_windows(weight),
               sequence_rows=rows)
    cells = {FMT: dict(cache_path=key.path, cache_size=1, b2=1.0, guard=raw),
             ALIAS: dict(cache_path="x", cache_size=2, b2=fold_b2, guard=fold)}
    if wire:
        for fmt, cell in cells.items():
            if cell["guard"]["reasons"]:
                cell.update(guard=CLEAN, wire_health=fmt)
    folder.select("p", cells, {("p", FMT): 1.0, ("p", ALIAS): fold_b2}, rows.result())
    row = cells[FMT]
    if ships is None:
        assert row["wire_health"] == ALIAS if wire else row["guard"]["reasons"]
        with pytest.raises(ValueError, match="wire health" if wire else "row-collapse verdict"):
            allocation_from_prices({"p": FMT}, {"p": cells})
        return
    assert "wire_health" not in row and row["guard"] == CLEAN
    assert row["render"] == ships and row["b2"] == (1.0 if ships == "encoder" else fold_b2)
    assert allocation_from_prices({"p": FMT}, {"p": cells})["p"]["cache_key"] == row["cache_key"]


def test_an_entry_of_another_draw_and_a_keyless_trellis_row_are_refused(tmp_path):
    key, tensors, weight, w_hat, catalog = _pool(tmp_path / "pool", cal_id="another-draw")
    spec, fit = _capture(tmp_path / "capture")
    folder = Folder(PqxCache(tmp_path / "pool"), EncoderMetric(tmp_path / "capture", spec, UNIT, fit, "all"), "full")
    with pytest.raises(ValueError, match="not of the encoder draw"):
        folder("p", FMT, weight, key, tensors, w_hat)
    with pytest.raises(ValueError, match="names no pool entry"):
        allocation_from_prices({"p": FMT}, {"p": {FMT: dict(b2=1.0, guard=CLEAN)}})
    with pytest.raises(ValueError, match="row-collapse verdict"):
        allocation_from_prices({"p": FMT}, {"p": {FMT: dict(b2=1.0, cache_key=asdict(key), cache_size=1)}})
    assert allocation_from_prices({"p": "BF16"}, {"p": {"BF16": dict(b2=0.0)}}) == {"p": dict(format="BF16")}


def test_a_fold_alias_needs_a_folder(tmp_path):
    key, tensors, weight, w_hat, catalog = _pool(tmp_path / "pool")
    with pytest.raises(ValueError, match="needs a Stage 1b folder"):
        scored_wires({"p": weight}, [FMT, ALIAS], tmp_path / "pool", catalog, {}, {})


def test_a_fold_winning_allocation_compiles_its_pinned_fold_entry(tmp_path):
    """The allocation that Stage 1b prices is the export input: the release carries the fold entry's planes."""
    from safetensors.torch import save_file
    from prismaquant.pqx_compile import compile_pqx_checkpoint

    key, tensors, weight, w_hat, folder, renders, scores, cells, _ = _chain(tmp_path)
    allocation = allocation_from_prices({"p": FMT}, {"p": cells})
    assert CacheKey(**allocation["p"]["cache_key"]).scale_fit == "kl_kfac_full"
    src = tmp_path / "src"
    src.mkdir()
    save_file({"p.weight": weight.bfloat16().contiguous()}, str(src / "model.safetensors"))
    (src / "config.json").write_text(json.dumps({"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3"}))
    compile_pqx_checkpoint(src, tmp_path / "pool", allocation, tmp_path / "out", private=folder.metric.digests, sidecar_compression="gzip")
    _, stored, _ = PqxCache(tmp_path / "pool").read_tensors(CacheKey(**allocation["p"]["cache_key"]))
    from safetensors.torch import load_file
    released = load_file(str(tmp_path / "out" / "model.safetensors"))
    assert all(torch.equal(released[f"p.{s}"], stored[s]) for s in ("ext.trellis", "su", "sv"))
    assert not torch.equal(released["p.sv"], tensors["sv"])  # The fold's scale words, not the encoder's.
    with pytest.raises(ValueError):  # A pin that is not the fold entry's file is refused before publication.
        compile_pqx_checkpoint(src, tmp_path / "pool", {"p": dict(allocation["p"], sha256="0" * 64)}, tmp_path / "bad",
                               private=folder.metric.digests, sidecar_compression="gzip")


def test_every_stage1b_row_and_entry_key_is_denied_in_a_release(tmp_path):
    """A Stage 1b price row or fold entry key never reaches a published release (R1 P1-14 scope)."""
    from prismaquant.pqx_compile import PROVENANCE_DENIED_KEYS

    *_, folder, renders, scores, cells, _ = _chain(tmp_path)
    keys = set(cells[FMT]) - {"shape", "cache_path", "cache_size", "codec"}
    meta = {"raw_sha256", "theta_sha256", "wire_health", "wire_healths", *folder.metric.digests}
    assert keys | meta <= PROVENANCE_DENIED_KEYS, sorted((keys | meta) - PROVENANCE_DENIED_KEYS)


def test_the_encoder_fisher_must_be_the_captures_own_and_of_the_b2_scope(tmp_path):
    """R2 #5: a completion-scoped B2 draw refuses an all-token encoder Fisher, and a Fisher that is not the one the
    capture identity names is refused."""
    spec, fit = _capture(tmp_path / "all")
    EncoderMetric(tmp_path / "all", spec, UNIT, fit, "all")
    with pytest.raises(ValueError, match="not of the B2 scope 'completion'"):
        EncoderMetric(tmp_path / "all", spec, UNIT, fit, "completion")
    spec, fit = _capture(tmp_path / "other", fisher_sha256="0" * 64)
    with pytest.raises(ValueError, match="not the capture's own"):
        EncoderMetric(tmp_path / "other", spec, UNIT, fit, "all")
    spec, fit = _capture(tmp_path / "completion", scope="completion")
    EncoderMetric(tmp_path / "completion", spec, UNIT, fit, "completion")
