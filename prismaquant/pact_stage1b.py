"""Stage 1b: fold the scales of each stored trellis render inside Stage 1 and price the lower measured render.

With an ``encoder_capture`` in its spec, Stage 1 does these steps for each scale-bearing cell (URTQ1, and the
legacy mul1/RTQ1 comparison family):

1. It reads the undamped Gram ``H`` and the completion-masked output Fisher ``h`` from the capture of the encoder
   draw. No token row of that draw is a B2 row (H2).
2. It projects ``dW`` onto the scale tangent (``project_scales``), balances and casts the folded scales by the PQX
   6.3 rule, and publishes the same trellis bytes with the new scale words as a second pool entry
   (``CacheKey.scale_fit = kl_kfac_<sigma>``).
3. It reads that entry back, refuses an entry that is not this solve, and renders it as the format alias
   ``<format>#kl_kfac_<sigma>``. One ``measure_b2`` call then scores both renders on the same windows and probes and
   keeps their per-sequence rows.
4. ``select`` writes one price row per cell. ``b2`` is the lower measured value; ``render``, ``cache_key`` and
   ``wire_sha256`` name that render. The signed rows of both renders go to the shard tensors.

No prediction discounts a price. ``allocation_from_prices`` carries the winning pool key of each selected cell to
the export. ``pact_stage1b_run`` is the campaign entry point.
"""
from dataclasses import asdict, replace

from .digests import DIRECT_ASCII_STRICT as codec
from .fold_alias import fold_alias
from .pact_campaign_io import pin, pinned_bytes, read_pin, read_tensors, require
from .tensor_digests import tensor_sha256


class EncoderMetric:
    """``(H, h)`` of a unit from the capture of the encoder draw: the undamped Gram over its count, and the
    completion-masked output Fisher. ``unit_of`` maps a projection name to its capture unit. Each read verifies its
    pinned digest."""

    def __init__(self, base, spec, unit_of, fit, token_scope):
        from .trace_disjointness import require_disjoint_rows

        receipt = read_pin(base, spec["encoder_capture"])
        require("hout_diags" in receipt, "Stage 1b needs capture_hout_diag: true on the encoder draw")
        require(receipt["inputs"]["fit_ids"]["sha256"] == spec["encoder_ids"]["sha256"],
                "the encoder capture is not of the encoder draw")
        from .tensor_digests import token_ids_int32_sha256

        encoder = read_tensors(base, spec["encoder_ids"])["input_ids"]
        require_disjoint_rows(encoder, fit)
        self.cal_id = token_ids_int32_sha256([encoder])  # The cal_id of an entry encoded on this draw.
        self.root = pin(base, spec["encoder_capture"]).path.resolve().parent
        manifest = read_pin(self.root, receipt["capture_manifest"])
        identity = manifest["identity"]
        scope = (identity.get("hout_diag_provenance") or {}).get("token_scope", "all")
        require(identity.get("hout_diag_sha256") == receipt["hout_diags"]["sha256"] and scope == token_scope,
                f"the encoder Fisher (token_scope {scope!r}) is not the capture's own or not of the B2 scope "
                f"{token_scope!r}")
        self.entries = manifest["entries"]
        self.hout = read_tensors(self.root, receipt["hout_diags"])
        self.unit_of = unit_of
        self.digests = dict(encoder_capture_sha256=spec["encoder_capture"]["sha256"],
                            encoder_ids_sha256=spec["encoder_ids"]["sha256"], fit_ids_sha256=spec["fit_ids"]["sha256"])

    def __call__(self, name):
        import io
        import torch

        unit = self.unit_of(name)
        entry = torch.load(io.BytesIO(pinned_bytes(self.root, self.entries[unit])), map_location="cpu", weights_only=True)
        return entry["hessian"].double() / max(int(entry["count"]), 1), self.hout[unit].double()


class Folder:
    """Fold, publish and read back the scales of one stored trellis render. ``records`` keeps the evidence of each cell."""

    def __init__(self, cache, metric, sigma):
        """``cache`` is the writable pool (``pqx_cache.PqxCache``) that holds the encoder entries."""
        require(sigma in ("out", "full"), f"invalid fold sigma {sigma!r}")
        self.cache, self.metric, self.sigma, self.records = cache, metric, sigma, {}

    def __call__(self, name, fmt, weight, key, tensors, w_hat):
        """The folded ``(key, tensors)`` read back from the pool, or None when the fold does not exist."""
        import torch
        from . import urtq_spec
        from .pact_scale_projection import codec_health, project_scales, stored_fold

        require(key.cal_id == self.metric.cal_id, f"{name}/{fmt}: the encoder entry is not of the encoder draw")
        urtq = key.quant_format == urtq_spec.QUANT_FORMAT
        names = ("su", "sv") if urtq else ("suh", "svh")
        hess, h = (t.to(weight.device) for t in self.metric(name))
        n, k = weight.shape
        su, sv = (tensors[s].to(weight.device) for s in names)
        extrema = None
        if urtq:  # A rotated legacy code has no per-entry clipping interval.
            book = urtq_spec.codeword_values(torch.arange(65536, device=weight.device))
            extrema = float(book.min()), float(book.max())
        fold = project_scales(weight.double(), w_hat.double(), hess, h, sigma=self.sigma)
        raw_sha256 = self.cache.entry_digests(key)[0]
        record = self.records[name, fmt] = dict(
            codec=key.quant_format, raw=dict(cache_key=asdict(key), sha256=raw_sha256), predicted=fold.predicted,
            diagnostics=fold.diagnostics, health=codec_health(weight, w_hat, su[:k], sv[:n], extrema, hess, h))
        if fold.diagnostics["status"] == "null_metric":
            record["reason"] = "null_metric"
            return None
        pad = lambda s, t: torch.cat((s, s.new_ones(len(t) - len(s))))
        new_su, new_sv, dtype = stored_fold(su, sv, replace(fold, in_scale=pad(fold.in_scale, su), out_scale=pad(fold.out_scale, sv)))
        if not urtq and dtype != key.scale_dtype:  # The legacy descriptor fixes the scale dtype.
            record["reason"] = "scale_dtype_escalation"
            return None
        theta = tensor_sha256(torch.cat((fold.out_scale, fold.in_scale)).double())
        stored_su, stored_sv = torch.cat((new_su, new_sv)).cpu().split([len(new_su), len(new_sv)])  # One transfer.
        folded = dict(tensors, **{names[0]: stored_su.clone(), names[1]: stored_sv.clone()})
        fold_key = replace(key, scale_fit=f"kl_kfac_{self.sigma}", scale_dtype=dtype)
        meta = dict(raw_sha256=raw_sha256, theta_sha256=theta, **self.metric.digests)
        self.cache.put_tensors(fold_key, folded, meta)
        pin_record, stored, header = self.cache.read_tensors(fold_key, shape=list(weight.shape))
        require(header.get("meta") == codec.text(meta) and stored.keys() == folded.keys()
                and all(torch.equal(stored[s], folded[s]) for s in folded),
                f"{name}/{fmt}: the stored fold is not this solve")
        record.update(theta_sha256=theta, fold=dict(cache_key=asdict(fold_key), size=pin_record["size"],
                                                     sha256=self.cache.entry_digests(fold_key)[0]))
        return fold_key, stored

    def select(self, name, cells, scores, rows):
        """Merge each scale-bearing cell of ``name`` into one price row and return its row tensors.

        ``b2`` is the B2 of the render with the lower measured value; a tie keeps the encoder render. A render that the
        guard or the wire check flags loses to a clean one. If both fail, the row keeps the winner's flags."""
        tensors = {}
        for fmt, cell in list(cells.items()):
            record = self.records.get((name, fmt))
            if record is None:
                continue
            alias = fold_alias(fmt, self.sigma)
            fold_cell = cells.pop(alias, None)
            b2_raw = scores[name, fmt]
            b2_fold = scores[name, alias] if fold_cell else None
            guards = dict(encoder=cell.get("guard"), fold=(fold_cell or {}).get("guard"))
            healths = dict(encoder=cell.get("wire_health"), fold=(fold_cell or {}).get("wire_health"))
            flagged = [_escaped(guards[r]) or bool(healths[r]) for r in guards]
            won = b2_fold is not None and (b2_fold < b2_raw if flagged[0] == flagged[1] else flagged[0])
            renders = {"encoder": fmt} | ({f"kl_fold_{self.sigma}": alias} if fold_cell else {})
            for render, key in renders.items():  # b2_seq stays FP64 (its sum is the price); z is stored in FP32.
                tensors[f"{name}|{fmt}|{render}|b2_seq"] = rows[name, key]["b2_seq"].cpu()
                tensors[f"{name}|{fmt}|{render}|z"] = rows[name, key]["z"].float().cpu()
            render = f"kl_fold_{self.sigma}" if won else "encoder"
            chosen, winner = (fold_cell, record["fold"]) if won else (cell, record["raw"])
            measured = (None if b2_fold is None else
                        dict(total=b2_raw, irreducible=b2_fold, recoverable=b2_raw - b2_fold))
            diagnostics = record["diagnostics"]
            if guards["encoder"]:
                cell.update(guard=guards["fold" if won else "encoder"], guards=guards)
            if any(healths.values()):
                cell["wire_healths"] = healths
                if won:
                    cell.pop("wire_health", None)
                    if healths["fold"]:
                        cell["wire_health"] = healths["fold"]
            cell.update(
                b2=b2_fold if won else b2_raw, b2_raw=b2_raw, b2_fold=b2_fold, render=render, codec=record["codec"],
                cache_key=winner["cache_key"], cache_path=chosen["cache_path"], cache_size=chosen["cache_size"],
                wire_sha256=winner["sha256"], b2_seq=tensor_sha256(rows[name, renders[render]]["b2_seq"]),
                b2_z=tensor_sha256(rows[name, renders[render]]["z"].float()),
                recoverable=dict(sigma=self.sigma, solver="schur_cholesky_fp64", predicted=record["predicted"],
                                 measured=measured, theta_sha256=record.get("theta_sha256"),
                                 clamp_fraction=diagnostics.get("clamp_fraction"),
                                 cond_SK=diagnostics["cond_pivot_ratio"],
                                 status=diagnostics["status"], reason=record.get("reason")),
                health=_health(record, b2_raw, rows[name, fmt]), **self.metric.digests)
        return tensors


def _escaped(guard):
    """True for a verdict of the row-collapse guard with reasons. Only URTQ1 renders have a verdict."""
    return bool(guard and guard["reasons"])


def _health(record, b2_raw, rows):
    import torch

    total = record["predicted"]["total"]
    grad = rows.get("b2_grad_out")
    return dict(record["health"], b2_kfac_ratio=b2_raw / total if total else None,
                b2_grad_out_norm=None if grad is None else float(torch.linalg.vector_norm(grad)),
                dead_rows=record["diagnostics"]["dead_rows"], dead_cols=record["diagnostics"]["dead_cols"])


def allocation_from_prices(assignment, costs):
    """The export allocation of a solved assignment: a trellis cell carries the pool key of the render it priced."""
    from .urtq_lane import trellis_lane
    from .urtq_names import is_urtq_format_name

    allocation = {}
    for unit, fmt in assignment.items():
        row = costs[unit][fmt]
        require(not row.get("wire_health"), f"{unit}/{fmt}: failed wire health")
        allocation[unit] = dict(format=fmt)
        require(not trellis_lane(fmt) or "cache_key" in row, f"{unit}/{fmt}: a trellis price row names no pool entry")
        require(not is_urtq_format_name(fmt) or "guard" in row and not _escaped(row["guard"]),
                f"{unit}/{fmt}: an URTQ1 leaf needs a clean row-collapse verdict to ship")
        if "cache_key" in row:
            if "render" in row:  # A Stage 1b row prices the lower of its two measured renders that can ship.
                measured = {r: v for r, v in (("encoder", row["b2_raw"]), ("fold", row["b2_fold"]))
                            if v is not None and not _escaped(row.get("guards", {}).get(r))
                            and not row.get("wire_healths", {}).get(r)}
                winner = "encoder" if row["render"] == "encoder" else "fold"
                require(winner in measured and row["b2"] == measured[winner] == min(measured.values()),
                        f"{unit}/{fmt}: the price row does not price its measured minimum")
            allocation[unit].update(cache_key=row["cache_key"], size=row["cache_size"])
            if row.get("wire_sha256") is not None:
                allocation[unit]["sha256"] = row["wire_sha256"]
    return allocation
