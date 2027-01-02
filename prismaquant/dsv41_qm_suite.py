"""Public DeepSeek V4.1 QuantMark measurement worker. Run one arm per DAG node.

Put the QuantMark checkout fd25944 on PYTHONPATH. Use only the exact teacher
pack. The FC70 score uses the first 70 rows of that pack. Verification repeats
model inference on a separate draw of public rows. No private rows are present.
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import re
import sys
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import pqx_dsv41_dag as dag
from . import pqx_dsv41_workers as workers
from .io_engine import ordered_thread_map
from .mapped_weights import DescriptorShardReader
from .pqx_dsv41_dag import need

TEACHER = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
REVISION = "1589ebaad349c28fa53ee02584ff0b48c1728522"
TOKENIZER = "3f55a0acf07d08bb3e2e29a5c7346b00dc952a6ebfa4b8fe3465a953e059e30b"
PUBLIC = "598d1246e5444fb1ffb9e17d3c1737b07b2e9675b1ebe7dde94bba9a019b3d1e"
SOURCE = "f16a0e91e6edc522c5a856fcabceb74b5984984219d35a42dae75a34455cf508"
K3_SOURCE = "3795656241a7974fae69f95ad50e0b1570fdb7fb9844482a1a1647b6183808bf"
PINS = dag.QM_PINS
INDEX = "defec104573adef334cdd62afa003f4b939dbfdd5b027c1b429b040a6972e05e"
PRODUCTS = ("fp8_fp4", "bf16")
KV_MODES = ("fp4", "fp8", "bf16")
EXPORT_SOURCE = "16cb6389c23b3393e6d0460700695d9ddc00270adb0a6e1e84f7a5b4171716ba"
SCOPES = {"fc70": (70, 71874), "full_standard": (210, 208815)}
POPULATIONS = {
    "fc70": "b1aca1bc6b836b395ba65095e9ab87c2b05f8ae2d0c476a9118a9b74785fc623",
    "full_standard": "e2e5f4276e5d3e7b59675bae6fe97ecbfd4b39c7ffcae500d92c1e22d2a08cf5",
}
EXLR8 = {
    "bit285": "919cefb81ee7b363510556353cc97a6acc62665bbdf8f9b9115b3031d23a53d9",
    "bit293": "e984fb40f7484b1c4dde5790a9cae8a6e8eaa5b8cd5548e5341a85b21c5e2c03",
    "k3": "41a74cf8254840020a96fcdffe4ef968f8bd7ff20437e7f33dc4d1d4645cfcf5",
}
SEED = 6653
HEAD_TILE = 16  # SM121 has 101376 bytes of shared memory per CTA.


def quantmark():
    from quant.kl_eval import compare_kl, verify_fast as verifier

    for module, digest in (
        (verifier, "ea0bf06d8e6b150586542e6908d33ab90f056a87260f0b5df60f86092279899d"),
        (verifier.tp, "71dfa67b1981cc820cbef4a440e09b770560b873b7128a9dd15105c909acebb3"),
        (verifier.er, "6f0232ca59c40014dd999afaf2d9ae92469b1689b61257b271d9dcb3d31fbcd3"),
        (compare_kl, "95baab410ae63ce7531617f736394576caca7295f93b9db9940087c3f4c96132"),
    ):
        need(dag.file_sha(module.__file__) == digest, f"unexpected QuantMark code in {module.__file__}")
    return verifier, compare_kl


@dataclass
class Pack:
    manifest: dict
    rows: list[dict]
    tokens: np.ndarray
    mask: np.ndarray
    hidden: torch.Tensor
    head: torch.Tensor

    @classmethod
    def load(cls, root, scope, verifier):
        m, rows, ids, mask, hidden, head = verifier.tp.load_public_exact_teacher_pack(root)
        need((m["public_pack_sha256"], m["source_pack_sha256"], m["teacher_repo"], m["teacher_revision"],
              m["tokenizer_fingerprint_sha256"], m["teacher_dtype"], m["logit_hash_spec"]) ==
             (PUBLIC, SOURCE, TEACHER, REVISION, TOKENIZER, "bf16", verifier.tp.LOGIT_HASH_SPEC), "teacher identity")
        need((len(rows), len(hidden)) == SCOPES["full_standard"] and ids.shape == (210, 2048)
             and head.shape == (129280, 5120) and hidden.dtype == head.dtype == torch.bfloat16, "teacher geometry")
        n, total = SCOPES[scope]
        need(int(mask[:n].sum()) == total and all(r["slice"] == "fast_core" for r in rows[:70])
             and len({r["row_id"] for r in rows}) == len(rows) and len({r["domain"] for r in rows[:n]}) == 10,
             "QuantMark population")
        return cls(dict(m, split="fast_core" if scope == "fc70" else scope, public_rows=n, scored_tokens=total),
                   rows[:n], ids[:n], mask[:n], hidden[:total], head)


def domain_means(rows):
    groups = {}
    for row in rows:
        k, n = row["row_kl"], row["scored_tokens"]
        need(math.isfinite(k) and k >= 0 and type(n) is int and n > 0, "invalid KL or token count")
        groups.setdefault(row["domain"], []).append((k, n))
    need(len(groups) == 10, "expected ten domains")
    return {name: math.fsum(k * n for k, n in group) / sum(n for _, n in group)
            for name, group in groups.items()}


def macro(rows):
    return math.fsum(domain_means(rows).values()) / 10


def paired(base, candidate, compare):
    groups = {}
    for a, b in zip(base, candidate, strict=True):
        need(all(a[k] == b[k] for k in ("row_id", "domain", "slice", "scored_tokens")), "unpaired rows")
        groups.setdefault(a["domain"], []).append((a["row_kl"], b["row_kl"], a["scored_tokens"]))
    need(len({r["row_id"] for r in base}) == len(base), "duplicate paired row")
    a, b = macro(base), macro(candidate)
    triples = {domain: np.array(group, dtype=np.float64).T for domain, group in groups.items()}
    stats = compare._stratified_macro_bootstrap(triples, n_boot=10000, seed=SEED)
    return dict(rows=len(base), base_kl=a, candidate_kl=b, delta_kl=b - a, ci95=stats["ci95_abs"],
                seed=SEED, draws=10000, sampling="paired rows within each domain")


def reference_rows(card, summary, rows, *, anchor=None):
    """Require the exact FC70 population. K3 has a different source label and digest."""
    meta = card["metadata"]
    need((meta["teacher_repo"], meta["teacher_revision"], meta["tokenizer_fingerprint_sha256"],
          meta["kl_mode"], meta["kl_dtype"]) == (TEACHER, REVISION, TOKENIZER, "exact_full_vocab", "fp64"),
         "reference teacher")
    k3 = meta["arm"] == "ds41-exlr8-k3"
    need((card["pack_sha256"], meta["teacher_dtype"]) ==
         ((K3_SOURCE, "fp8_fp4_official") if k3 else (SOURCE, "bf16")), "reference pack")
    need(not k3 or anchor is not None, "K3 needs a reference with the pinned source")
    if anchor is not None:
        need(anchor["pack_sha256"] == SOURCE and len(card["public_binding"]) == 5
             and card["public_binding"] == anchor["public_binding"]
             and len(card["row_teacher_entropy"]) == len(rows)
             and card["row_teacher_entropy"] == anchor["row_teacher_entropy"], "public binding or teacher entropy")
    for field, key in (("ids", "row_id"), ("domains", "domain"), ("slices", "slice"), ("tokens", "scored_tokens")):
        need(card["row_" + field] == [r[key] for r in rows], f"reference row {field}")
    scores = [dict(r, row_kl=k) for r, k in zip(rows, card["row_kl"], strict=True)]
    need(summary["metadata"]["arm"] == meta["arm"] and summary["fast_core"]["rows"] == len(rows)
         and summary["fast_core"]["scored_tokens"] == sum(r["scored_tokens"] for r in rows)
         and math.isclose(macro(scores), summary["fast_core"]["macro_all_kl"], rel_tol=0, abs_tol=1e-12),
         "reference domain macro")
    return scores


def comparisons(root, rows, compare, stq=None):
    result = {}
    anchor = None
    for name, digest in EXLR8.items():
        arm = "ds41-exlr8-" + name
        path = root / arm / "scores"
        card, _ = dag.load_dsv41_json(path / "fast_core.json", digest)
        need(card["metadata"]["arm"] == arm, "reference arm")
        base = reference_rows(card, dag.read(path / "summary.json"), rows[:70], anchor=anchor)
        if name == "bit285":
            anchor = card
        result[arm] = dict(paired(base, rows[:70], compare), scope="fc70", source_pack=card["pack_sha256"],
                           eval_backend=card["metadata"]["eval_backend"], kv_cache_dtype=card["metadata"]["kv_cache_dtype"],
                           teacher_dtype=card["metadata"]["teacher_dtype"], score_sha256=digest)
    result["STQ"] = dict(scope="supplied full scores", tp1=0.19021, tp2=0.03011,
                         source="Astra 6.3 DSV4.1 audit, sections 8.4 and 9 (supplied STQ results)",
                         paired=None, reason="No public STQ row receipts supplied")
    if stq:
        doc, sha = dag.load_dsv41_json(stq)
        verifier, _ = quantmark()
        check_receipt(verifier, doc)
        need("stq" in doc["slug"].lower(), "expected an STQ receipt")
        result["STQ"] = dict(paired(doc["row_receipts"], rows, compare), score_sha256=sha)
    return result


def finite_kl(head, clean, perturbed, chunk=128):
    """Forward KL per token for the same FP32 head at an intermediate or final depth."""
    result = []
    for a, b in zip(clean.split(chunk), perturbed.split(chunk), strict=True):
        p, q = (torch.nn.functional.linear(x.float(), head).log_softmax(-1, dtype=torch.float64) for x in (a, b))
        result.append((p.exp() * (p - q)).sum(-1).clamp_min(0))
    return torch.cat(result)


def scored_masks(mask, device, batch):
    # QuantMark mask[t] scores the logits at input t. The final input has no target.
    mask = torch.as_tensor(mask > 0, device=device)
    return torch.nn.functional.pad(mask, (0, 1)).split(batch)


def sparse_counts(a, b):
    """Intersection and size of valid teacher sets. Exclude unreachable -1 slots."""
    need(a.shape == b.shape and a.ndim == 2, "sparse index geometry")
    if a.shape[1] == 0:
        return a.new_zeros(2, dtype=torch.int64)
    b = b.sort(-1).values
    valid = a >= 0
    match = a == b.gather(1, torch.searchsorted(b, a.contiguous()).clamp_max(b.shape[1] - 1))
    return torch.stack(((valid & match).sum(), valid.sum()))


def score_rows(pack, logits, tp):
    """Keep the unrounded FP64 sums. The public v1.1 serializer rounds each row."""
    offset = 0
    for row, ids, mask in zip(pack.rows, pack.tokens, pack.mask, strict=True):
        pos = np.flatnonzero(mask)
        end = offset + len(pos)
        m = tp.compute_exact_full_vocab_row_metrics(logits(ids, pos), pack.hidden[offset:end],
                                                   pack.head, row_id=row["row_id"], chunk_size=128)
        yield dict(row, row_kl=m["kl_sum"] / len(pos), row_top1_pct=100 * m["top1_hits"] / len(pos),
                   row_logit_hash=m["row_logit_hash"])
        offset = end


def check_replay(verifier, payload, checked, sample):
    need(checked["status"] == "verified" and not checked.get("rejection_reasons"), f"verify-fast rejected: {checked}")
    need(checked["run_digest_sha256"] == payload["run_digest_sha256"]
         and checked["commit_sha_verified"] == payload["commit_sha"]
         and checked["slug"] == payload["slug"] and checked["verifier_version"] == verifier.VERIFIER_VERSION
         and checked["verification_digest_sha256"] == verifier.compute_verification_digest(checked)
         and checked["sampled_public_rows"] == checked["exact_logit_hash_matches"] == len(sample) > 0
         and [r["row_id"] for r in checked["sampled_row_checks"]] == sample
         and all(r["logit_hash_match"] is True for r in checked["sampled_row_checks"]), "invalid verify-fast receipt")


def check_receipt(verifier, doc):
    need(doc["corpus_sha256"] == PUBLIC and doc["teacher_revision"] == REVISION and doc["teacher_repo"] == TEACHER
         and doc["tokenizer_hash"] == TOKENIZER and not verifier.check_submission_receipt_integrity(doc),
         "unbound comparison receipt")
    checks = doc["verification"]["sampled_row_checks"]
    sample = [r["row_id"] for r in checks]
    need(len(set(sample)) == len(sample) >= 6 and set(sample) <= {r["row_id"] for r in doc["row_receipts"]},
         "invalid verified sample")
    check_replay(verifier, doc, doc["verification"], sample)


def rejected_output_path(out: Path) -> Path:
    """Diagnostic path for a rejected QuantMark run, guaranteed distinct from ``out``."""
    out = Path(out)
    return out.with_suffix(".rejected.json") if out.suffix == ".json" else out.with_name(out.name + ".rejected.json")


def certify(verifier, payload, pack, replay, indices, *, on_rejected=None):
    need(not verifier.check_submission_receipt_integrity(payload), "invalid QuantMark submission")
    checked = verifier.verify_submission_fast(
        payload=payload, teacher_pack_manifest=pack.manifest, public_rows=pack.rows, public_tokens=pack.tokens,
        public_mask=pack.mask, public_teacher_hidden=pack.hidden, teacher_lm_head=pack.head, row_logit_fn=replay,
        sample_public_rows=len(indices), strict_logit_hash=True, seed=SEED, chunk_size=128, verbose=False,
        hardware=payload["hardware"])
    try:
        check_replay(verifier, payload, checked, [pack.rows[i]["row_id"] for i in indices])
    except Exception as exc:
        if on_rejected is not None:
            try:
                on_rejected(dict(payload, status="rejected", verification=checked, rejection_error=str(exc)))
            except Exception as write_exc:
                print(f"warning: failed to write rejected QuantMark diagnostic: {write_exc}", file=sys.stderr, flush=True)
        raise
    return checked


def qm_source_identity(product, kv):
    need(product in PRODUCTS and kv in KV_MODES, "unknown source product or KV mode")
    return dict(arm="A", name=f"ds41-a-{product}-{kv}", product_precision=product, kv=kv,
                repo=TEACHER, commit=REVISION, format="fp8_fp4_official", file="model.safetensors.index.json",
                sha256=INDEX, pins_sha256=PINS, bytes=510296712944, execution="official reference prefill")


def check_arm(info, rows, scope, provenance):
    need(info.get("arm") in ("A", "B", *NATIVE) and info.get("scope") == scope
         and info.get("corpus_sha256") == PUBLIC and info.get("provenance") == provenance
         and re.fullmatch("[0-9a-f]{40}", provenance.get("prismaquant_commit", ""))
         and re.fullmatch("sha256:[0-9a-f]{64}", provenance.get("image_digest", "")), "arm provenance")
    if info["arm"] == "A":
        expected = qm_source_identity(info.get("product_precision"), info.get("kv"))
        need(all(info.get(k) == v for k, v in expected.items()) and type(info.get("batch")) is int
             and 1 <= info["batch"] <= 4, "foreign source arm")
    else:
        need(info["name"] == f'ds41-{info["arm"].lower()}-{info["kv"]}' and info["format"] == "pqx"
             and dag.is_digest(info["export_sha256"]), "foreign student arm")
    population = [[r[k] for k in ("row_id", "domain", "slice", "scored_tokens")] for r in rows]
    need(all(r["tier"] == "public" for r in rows) and dag.digest(population) == POPULATIONS[scope], "arm population")


def source_floors(runs, compare):
    floors = {}
    sources = {(m["product_precision"], m["kv"]): rows for m, rows in runs.values() if m["arm"] == "A"}
    for product in PRODUCTS:
        source = {k: sources[product, k] for k in KV_MODES if (product, k) in sources}
        if len(source) == len(KV_MODES):
            best = min(sorted(source), key=lambda k: macro(source[k]))
            floors[product] = dict(lowest_measured_kv=best, kl=macro(source[best]),
                                   versus_lowest={k: paired(source[best], r, compare)
                                                  for k, r in source.items() if k != best})
    drift = {k: paired(sources["bf16", k], sources["fp8_fp4", k], compare)
             for k in KV_MODES if all((p, k) in sources for p in PRODUCTS)}
    return dict(source_floor=floors, fp8_fp4_minus_bf16=drift)


def isolation(rows, info, previous, verifier, compare):
    """Compare independent workers. Do not assign the combined B to E gap to one kernel."""
    scope, provenance = info["scope"], info["provenance"]
    check_arm(info, rows, scope, provenance)
    runs = {info["name"]: (info, rows)}
    pins = {}
    for path in previous:
        doc = dag.read(path)
        check_receipt(verifier, doc)
        other = doc["measurement"]
        check_arm(other, doc["row_receipts"], scope, provenance)
        need(doc["slice"] == ("fast_core" if scope == "fc70" else scope)
             and doc["public_only"] is True and doc["runner"] == "dsv41_qm_suite"
             and doc["kl_dtype"] == "fp64" and doc["kl_mode"] == "exact_full_vocab"
             and doc["teacher_dtype"] == "bf16" and doc["model_family"] == "ds41"
             and (doc["hf_repo"], doc["quant_file"], doc["format"]) ==
             (other["repo"], other["file"], other["format"]), "foreign arm receipt")
        need(doc["sequence_length"] == 2048 and other["name"] == doc["slug"] and other["commit"] == doc["commit_sha"]
             and other["sha256"] == doc["file_sha256"] and other["name"] not in runs, "duplicate or unbound arm")
        runs[other["name"]] = other, doc["row_receipts"]
        pins[other["name"]] = doc["run_digest_sha256"]
    need(len({m["sha256"] for m, _ in runs.values() if m["arm"] != "A"}) <= 1, "different PQX releases")
    need(len({(m["sha256"], m.get("batch")) for m, _ in runs.values() if m["arm"] == "A"}) <= 1,
         "different source checkpoints or batch sizes")
    results = {name: paired(base, rows, compare) for name, (_, base) in runs.items() if name in pins}
    result = dict(inputs=pins, candidate_minus_base=results, **source_floors(runs, compare))
    if {"B", "E"} <= {m["arm"] for m, _ in runs.values()}:
        result["B_to_E"] = "Combined effect of kernels, accumulation, KV and indexer"
    return result


def score_quantmark_arm(pack, backend, verifier, compare, refs, stq=None, previous=(), *, on_rejected=None):
    rows = list(score_rows(pack, backend.prepare(pack, range(len(pack.rows))), verifier.tp))
    info = backend.identity
    payload = verifier.er.build_v1_1_submission_payload(
        manifest=pack.manifest, model_family="ds41", slug=info["name"], display_label=info["name"],
        provider="PrismaQuant", fmt=info["format"], hf_repo=info["repo"], commit_sha=info["commit"],
        quant_file=info["file"], file_sha256=info["sha256"], disk_size_gib=info["bytes"] / (1 << 30),
        effective_bpw=info.get("bpp"), routed_bpw=info.get("routed_bpw"), runner="dsv41_qm_suite",
        hardware=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu", submitter="PrismaQuant",
        row_receipts=rows)
    for domain, kl in domain_means(rows).items():
        payload["by_domain"][domain]["mean_kl"] = kl
    payload.update(macro_all_kl=macro(rows), kl_dtype="fp64", row_receipts=rows, measurement=info,
                   sequence_length=pack.tokens.shape[1],
                   public_only=True, comparisons=comparisons(refs, rows, compare, stq))
    if previous:
        payload["isolation"] = isolation(rows, info, previous, verifier, compare)
    payload["row_receipts_sha256"] = verifier.er.compute_row_receipts_sha256(rows)
    payload["run_digest_sha256"] = verifier.er.compute_v1_1_run_digest(payload)
    indices = verifier.select_stratified_indices(pack.rows, 6, seed=SEED)
    replay = backend.prepare(pack, indices)
    payload["verification"] = certify(verifier, payload, pack, replay, indices, on_rejected=on_rejected)
    return payload


def load_release(root, export_sha):
    """The export binds the same release to the BF16 and live arms."""
    from .model_profiles.structure import load_structure_spec
    from .pqx_checkpoint import read_checkpoint_sums
    from .pqx_runtime import PIN_MXL1, PIN_V2
    from .urtq_names import MXL1_TOKEN
    from .urtq_spec import MOE_BOUNDARY_TOKENS, PQX_TOKENS, PQX_V11_TOKENS, URTQ1_QUARTER_RATES_TOKEN

    need(dag.is_digest(export_sha), "missing export digest")
    doc, _ = dag.load_dsv41_json(root / "export.json", export_sha)
    pin = doc["serve"]["env"]["PQX_RELEASE_SHA256"]
    sums = root / "release/SHA256SUMS"
    need(doc["source_sha256"] == EXPORT_SOURCE and dag.file_sha(sums) == pin and
         read_checkpoint_sums(sums) == {f: entry["sha256"] for f, entry in doc["files"].items()},
         "PQX source, release or runtime")
    tokens = doc.get("must_understand")
    cfg, _ = dag.load_dsv41_json(root / "release/config.json", doc["files"]["config.json"]["sha256"])
    qcfg = cfg.get("quantization_config", {})
    v11_allowed = PQX_V11_TOKENS - {"rtq1", "extended_half_rates", "period16_mask", "arbitrary_period16_mask"}
    release_spec = load_structure_spec("deepseek_v41").release
    topology = doc.get("topology")
    need(topology in release_spec.moe_boundaries, "PQX topology")
    need(isinstance(tokens, list) and all(type(t) is str for t in tokens) and len(set(tokens)) == len(tokens)
         and tokens == qcfg.get("must_understand") and "urtq1" in tokens
         and set(tokens) & MOE_BOUNDARY_TOKENS == {dict(release_spec.moe_boundaries)[topology]}
         and set(tokens) <= (v11_allowed if URTQ1_QUARTER_RATES_TOKEN in tokens else PQX_TOKENS),
         "PQX must_understand")
    has_mxl1 = MXL1_TOKEN in tokens
    valid_runtime = doc["runtime"] == PIN_MXL1 or (not has_mxl1 and doc["runtime"] == PIN_V2)
    need(valid_runtime, "PQX source, release or runtime")
    index, _ = dag.load_dsv41_json(root / "release/model.safetensors.index.json",
                                   doc["files"]["model.safetensors.index.json"]["sha256"])
    weight_map = index.get("weight_map", {})
    need(isinstance(weight_map, dict) and any(k.endswith(".mxl1_trellis") for k in weight_map) == has_mxl1,
         "PQX MXL1 leaves differ from must_understand")
    return doc


def arm_identity(args, export):
    common = dict(scope=args.scope, corpus_sha256=PUBLIC, provenance=args.provenance)
    if export is None:
        need(args.pins["source"]["index_sha256"] == INDEX, "source index pin")
        return common | qm_source_identity(args.product_precision, args.kv)
    return dict(common, name=f"ds41-{args.arm.lower()}-{args.kv}", format="pqx", arm=args.arm, kv=args.kv,
                product_precision="bf16" if args.arm == "B" else "native_pqx",
                repo=args.repo, commit=args.revision, file="SHA256SUMS", export_sha256=args.export_sha,
                sha256=export["serve"]["env"]["PQX_RELEASE_SHA256"], bytes=export["stored_bytes"],
                bpp=float(Fraction(export["bpp"])), routed_bpw=float(Fraction(export["routed_mean_bpw"])))


def render_pqx_weight(tensors, key, device, *, rate=None):
    """Use the producer's bounded decoder, including the v1.1 quarter rates."""
    from .urtq_spec import URTQ1_MARKER

    marker = tensors[key + ".urtq1"]
    need(marker.dtype == torch.int32 and marker.ndim == 0 and marker.item() == URTQ1_MARKER, f"{key} marker")
    t = tensors[key + ".ext.trellis"]
    words = t.shape[-1]
    actual = words // 16 if words % 16 == 0 else words / 16
    need(rate is None or actual == rate, f"{key} rate")
    return workers._render_urtq1_chunked(t, tensors[key + ".su"], tensors[key + ".sv"], actual, device).bfloat16()


def render_mxl1_weight(tensors, key, device, *, rate=None):
    """Decode a stored MXL1 weight via the exact wire oracle."""
    from . import mxl1, urtq_spec
    from .urtq_names import MXL1_RATES

    t = tensors[key + ".mxl1_trellis"]
    plane = tensors[key + ".mxl1_plane"]
    need(t.dtype == torch.int16 and t.ndim == 3 and plane.dtype == torch.int16 and plane.ndim == 1, f"{key} MXL1 tensors")
    words = t.shape[-1]
    actual = words // 16 if words % 16 == 0 else words / 16
    need(actual in MXL1_RATES and (rate is None or actual == rate), f"{key} MXL1 rate")
    k, n = 16 * t.shape[0], 16 * t.shape[1]
    checked = mxl1.inspect_plane(plane.cpu().numpy().tobytes())
    need(checked.shape == (n, k), f"{key} MXL1 plane shape")
    return urtq_spec.render_mxl1(t.to(device), plane, actual).bfloat16()


@contextmanager
def tiled_prefill(model):
    """Heads are independent. Keep the reference KV tile, slot order, sink and scale."""
    original = model.sparse_attn

    def attend(q, kv, sink, indices, scale):
        return torch.cat([original(query.contiguous(), kv, bias, indices, scale)
                          for query, bias in zip(q.split(HEAD_TILE, 2), sink.split(HEAD_TILE), strict=True)], 2)

    with model.set_dtype(torch.bfloat16), patch.object(model, "sparse_attn", attend):
        yield


@contextmanager
def kv_mode(model, mode):
    """Change only cache and index Q/K round trips in the official prefill.

    The FP8 arm models the GB10 record precision in BF16 storage. It leaves
    the RoPE tail intact. The GEMM inputs and the wo_a round trip stay fixed.
    """
    need(mode in KV_MODES, "unsupported KV mode")
    if mode == "fp4":
        yield
        return
    quant = model.act_quant

    def cache(x):
        if mode == "fp8":
            quant(x[..., :-64], 64, "ue8m0", torch.float8_e8m0fnu, True)
        return x

    def window(x, block_size, scale_fmt, scale_dtype, inplace=False):
        if inplace and x.ndim == 3 and x.shape[-1] == 512:
            return cache(x)
        return quant(x, block_size, scale_fmt, scale_dtype, inplace)

    def compressed_or_index(x, block_size, inplace, **kwargs):
        need(inplace and (block_size, x.shape[-1]) in ((16, 512), (32, 128)), "unexpected reference QDQ")
        if block_size == 16:
            return cache(x)
        return quant(x, 128, "ue8m0", torch.float32, True) if mode == "fp8" else x

    with patch.object(model, "act_quant", window), patch.object(model, "fp4_act_quant", compressed_or_index):
        yield


@dataclass
class State:
    h: torch.Tensor
    mix: torch.Tensor
    shared: object
    hashes: torch.Tensor

    def fork(self):
        # Blocks replace the activations. The shared runtime is mutable per trajectory.
        return State(self.h, self.mix, copy.copy(self.shared), self.hashes)


def _read_shard(path, names, expected):
    """Copy selected tensors out of the rotating direct buffers. Hash a new export in the same pass."""
    spans, writes, tensors = [], [], {}

    def plan(lo, hi, target=None):
        # Coalesce adjacent tensors, including small scales. Split large tensors at the buffer limit.
        while lo < hi:
            if not spans or spans[-1][1] != lo or lo - spans[-1][0] == workers.STEP:
                spans.append((lo, lo))
                writes.append([])
            base = spans[-1][0]
            end = min(hi, base + workers.STEP)
            spans[-1] = base, end
            if target is not None:
                writes[-1].append((lo - base, target[:end - lo]))
                target = target[end - lo:]
            lo = end

    with path.open("rb") as f, DescriptorShardReader(f.fileno(), "pt") as shard:
        cursor = 0
        for key in sorted(names, key=lambda k: shard.tensor_span(k)[0]):
            lo, hi, dtype, shape, code = shard.tensor_span(key)
            if code == "F8_E8M0":
                dtype = torch.float8_e8m0fnu
            need(dtype is not None, f"unsupported {key} dtype {code}")
            tensors[key] = torch.empty(shape, dtype=dtype, device="cpu")
            if expected is not None:
                plan(cursor, lo)
            plan(lo, hi, memoryview(tensors[key].reshape(-1).view(torch.uint8).numpy()))
            cursor = hi
        if expected is not None:
            plan(cursor, os.fstat(f.fileno()).st_size)
            digest = dag.IncrementalSha256()
    with closing(workers.direct(path, spans)) as reads:
        for targets, (buf, skip, size) in zip(writes, reads, strict=True):
            data = memoryview(buf)[skip:skip + size]
            if expected is not None:
                digest.update(data)
            for pos, target in targets:
                target[:] = data[pos:pos + len(target)]
    if expected is not None:
        need(digest.hexdigest() == expected, f"PQX file {path}")
    return tensors


class Reference:
    """Stream official Blocks. Keep each batch's shared attention state separate."""

    def __init__(self, args, export=None):
        from tokenizers import Tokenizer
        from types import SimpleNamespace

        self.identity = arm_identity(args, export)
        self.root = args.model if export is None else args.release / "release"
        self.export, self.device, self.batch = export, args.device, args.batch
        self.identity.update(batch=args.batch, checkpoint_pins=PINS, execution="official reference prefill")
        source = args.pins["source"]
        code = args.model / "inference"
        for file, pin in (
            ("model.py", "e5decd76fe70fd56ef2f10124d245c6f64fb6a0003cc9068a1d3182a168b8d2d"),
            ("kernel.py", "1236c3507019ed176f5dba5e04bcea58867cf654818c6cf138ed4845398c2455"),
            ("engram.py", "11f35ecbead8150c35aa002b3d180ef290b05a25afe883a11884f94d476d3897"),
            ("vision.py", "5d49edc196a4ef22384abe76d35a40098cbe1e74b586c8f66a2edff4f076b26c"),
            ("image_processor.py", "a7879f4e2459d35f23f6aa61d6eaa8d287e8a7c501bfe304864237b18ed2efe6"),
            ("config.json", "2e84f45cf1dac8c7fcbb200e96667d4b913275690668ed496f24c7747207a809"),
        ):
            need(dag.file_sha(code / file) == pin, f"reference file {file}")
        sys.path.insert(0, str(code))
        try:
            import model
        finally:
            sys.path.pop(0)
        need(all(Path(sys.modules[name].__file__).parent == code for name in
                 ("model", "kernel", "engram", "vision", "image_processor")), "wrong reference module")
        self.model = model
        config = dag.read(code / "config.json")
        config.update(max_batch_size=args.batch, max_seq_len=2048, vision_n_layers=0)
        self.bf16 = self.identity["product_precision"] == "bf16"
        if self.bf16:
            config.update(dtype="bf16", expert_dtype=None)
        dag.check_shared(args.pins["shared_source"], args.model)
        self.cfg = model.ModelArgs(**config)
        self.layout = model.EngramLayout.from_args(self.cfg)
        tokenizer = args.model / "tokenizer.json"
        need(dag.file_sha(tokenizer) == source["tokenizer_sha256"], "tokenizer")
        backend = Tokenizer.from_file(str(tokenizer))

        class Vocabulary(SimpleNamespace):
            def __len__(self):
                return backend.get_vocab_size()

        self.hash = model.NgramHashState(self.cfg, self.layout, Vocabulary(backend_tokenizer=backend)).to(self.device)
        index = "model.safetensors.index.json"
        self.source_root = args.model
        self.source_index = dag.load_dsv41_json(args.model / index, INDEX)[0]["weight_map"]
        self.index = self.source_index
        if export:
            self.index = dag.load_dsv41_json(self.root / index, export["files"][index]["sha256"])[0]["weight_map"]
            for layer in self.cfg.engram_layer_ids:
                for leaf in ("weight", "scale"):
                    self.index[f"layers.{layer}.engram.embed.{leaf}"] = f"engram/L{layer}.safetensors"
        self.checked = set()
        self.layers = [[] for _ in range(self.cfg.n_layers)]
        for key in self.index:
            if key.startswith("layers.") and ".engram.embed." not in key:
                self.layers[int(key.split(".")[1])].append(key)

    def read(self, keys):
        """Read the small weights. The row reader owns the Engram planes."""
        by_file = {}
        for key in keys:
            need(".engram.embed." not in key, "Engram requires row reads")
            by_file.setdefault(self.index[key], []).append(key)
        tensors = {}
        for file, names in by_file.items():
            expected = None
            if self.export and file not in self.checked:
                expected = self.export["files"][file]["sha256"]
                need(dag.is_digest(expected), f"PQX file {file}")
            tensors.update(_read_shard(self.root / file, names, expected))
            if expected is not None:
                self.checked.add(file)
        return tensors

    def layer_rows(self, layer, j, unique):
        from .row_embedding import RowEmbedding

        name = f"layers.{layer}.engram.embed."
        shape = self.layout.num_embeddings[j], self.layout.head_dim

        def planes(root, index):
            weight, scale = (root / index[name + leaf] for leaf in ("weight", "scale"))
            table = RowEmbedding(shape, [(weight, name + "weight")], device="cpu", dtype=torch.bfloat16,
                                 scale_parts=[(scale, name + "scale")])
            with closing(table):
                # A full draw touches over 14 GB of file pages. Drop each batch before the next read.
                planes = [torch.empty((len(unique), cols), dtype=dtype, device="cpu") for cols, dtype in table._row_layout()]
                start = 0
                for rows in unique.split(1 << 16):
                    try:
                        for dst, src in zip(planes, table._raw_rows(rows, None), strict=True):
                            dst[start:start + len(rows)].copy_(src)
                        start += len(rows)
                    finally:
                        for path in {weight, scale}:
                            workers._drop_page_cache(path)
                return planes

        source = planes(self.source_root, self.source_index)
        if self.export:
            # The export must preserve the source table. Verify all used bytes without scanning 98 GB.
            used = planes(self.root, self.index)
            need(all(torch.equal(a.view(torch.uint8), b.view(torch.uint8))
                     for a, b in zip(source, used, strict=True)), f"{name} changed rows")
        return dict(zip((name + "weight", name + "scale"), source, strict=True))

    def weight(self, raw, name):
        if name + ".ext.trellis" in raw:
            return render_pqx_weight(raw, name, self.device)
        if name + ".mxl1_trellis" in raw:
            return render_mxl1_weight(raw, name, self.device)
        if name + ".g0.ext.trellis" in raw:
            return torch.cat([render_pqx_weight(raw, f"{name}.g{i}", self.device) for i in range(self.cfg.o_groups)])
        weight = raw[name + ".weight"].to(self.device)
        if self.bf16 and weight.dtype == torch.int8:
            from .mxfp4_widen import dequantize_mxfp4_source

            return dequantize_mxfp4_source(weight, raw[name + ".scale"].to(self.device), dtype=torch.bfloat16)
        if weight.dtype == torch.float8_e4m3fn and (self.bf16 or name.endswith(".wo_a")):
            scale = raw[name + ".scale"].to(self.device)
            return (weight.float().unflatten(0, (-1, 32)).unflatten(-1, (-1, 32))
                    * scale.float()[:, None, :, None]).reshape_as(weight).bfloat16()
        return weight.view(torch.float4_e2m1fn_x2) if weight.dtype == torch.int8 else weight

    def start(self, tokens):
        embed = self.weight(self.read(["embed.weight"]), "embed")
        states = []
        for ids in torch.as_tensor(tokens, device=self.device, dtype=torch.long).split(self.batch):
            h = torch.nn.functional.embedding(ids, embed).unsqueeze(2).repeat(1, 1, self.cfg.hc_mult, 1)
            states.append(State(h, self.model.make_identity_pre_mix(h, self.cfg.hc_mult),
                                self.model.SharedAttentionRuntime(), self.hash(ids, 0)))
        return states

    def block(self, layer, raw):
        model = self.model
        prefix = f"layers.{layer}."
        # Allocate only the rows that this draw uses. Run the original embedding on remapped IDs.
        layout = self.layout
        if layer in self.cfg.engram_layer_ids:
            from dataclasses import replace

            j = layout.layer_ids.index(layer)
            sizes = list(layout.num_embeddings)
            sizes[j] = len(raw[prefix + "engram.embed.weight"])
            layout = replace(layout, num_embeddings=tuple(sizes))
        dtype = torch.bfloat16 if self.bf16 else torch.float8_e4m3fn
        with patch.object(model, "default_dtype", dtype), torch.device(self.device):
            block = model.Block(layer, self.cfg, layout)
        for name, param in block.named_parameters():
            key = prefix + name
            if ".engram.embed." in key:
                value = raw[key]
            elif name.endswith(".weight"):
                value = self.weight(raw, key.removesuffix(".weight"))
            else:
                value = raw[key.replace(".gate.bias", ".gate.e_score_correction_bias") if self.export else key]
            need(value.shape == param.shape, f"bad shape for {key}")
            param.copy_(value)
        return block.eval()

    def blocks(self, states):
        draws = {}
        for j, layer in enumerate(self.layout.layer_ids):
            ids = torch.cat([s.hashes[:, :, j] for s in states])
            unique, inverse = ids.unique(sorted=True, return_inverse=True)
            draws[layer] = j, unique.cpu()
            for s, indices in zip(states, inverse.split(self.batch), strict=True):
                s.hashes[:, :, j].copy_(indices)

        def read_layer(layer):
            raw = self.read(self.layers[layer])
            if layer in draws:
                raw.update(self.layer_rows(layer, *draws[layer]))
            return layer, raw

        # One current layer and one lookahead. An enumerate tuple would retain the previous raw layer.
        with closing(ordered_thread_map(read_layer, range(len(self.layers)), max_workers=2, max_in_flight=2)) as layers:
            for layer, raw in layers:
                block = self.block(layer, raw)
                del raw
                yield block
                del block

    def step(self, block, state):
        m = self.model
        m.shared_attn = state.shared
        h = state.h
        if block.engram is not None:
            h = block.engram(h, state.hashes[:, :, block.engram.layer_hash_index])
        with torch.device(self.device):
            state.h, state.mix = block(h, 0, state.mix, None)
        # The next batch overwrites the two buffers of an index-key owner.
        if block.attn.is_kv_source:
            state.shared.compress_kv = state.shared.compress_kv.clone()
            state.shared.index_k = state.shared.index_k.clone()

    def output(self):
        name = "lm_head" if self.export else "head"
        raw = self.read([k for k in self.index if k.startswith(name + ".") or k == "norm.weight"])
        norm = self.model.RMSNorm(self.cfg.dim, self.cfg.norm_eps).to(self.device)
        norm.weight.copy_(raw["norm.weight"])
        return norm, self.weight(raw, name).float()

    def prepare(self, pack, indices):
        # Preserve the first pass's batch shape and order during independent replay.
        starts = sorted({i // self.batch * self.batch for i in indices})
        groups = [range(i, min(i + self.batch, len(pack.rows))) for i in starts]
        selection = [i for group in groups for i in group]
        report = len(indices) == len(pack.rows)
        kv = self.identity["kv"]
        with tiled_prefill(self.model):
            states = self.start(pack.tokens[selection])
            original = [s.fork() for s in states] if report and kv != "fp4" else states
            masks = scored_masks(pack.mask[selection], self.device, self.batch)
            overlaps = {}
            hc_pre = None
            for block in self.blocks(states):
                if original is not states:
                    for state in original:
                        self.step(block, state)
                with kv_mode(self.model, kv):
                    for state in states:
                        self.step(block, state)
                if report and block.layer_id in self.cfg.index_source_layers:
                    counts = sum(sparse_counts(a.shared.topk_idxs[m], b.shared.topk_idxs[m])
                                 for a, b, m in zip(original, states, masks, strict=True))
                    hit, total = counts.tolist()
                    need(total > 0, "empty reference index sets")
                    overlaps[str(block.layer_id)] = dict(slots=total, matches=hit, overlap=hit / total)
                hc_pre = block.hc_pre if block.layer_id == self.cfg.n_layers - 1 else None
                del block  # Release the caller's reference before the generator builds the next block.
            need(hc_pre is not None, "incomplete reference replay")
            norm, head = self.output()
            hidden = {i: h for group, s in zip(groups, states, strict=True)
                      for i, h in zip(group, norm(hc_pre(s.h, s.mix)), strict=True)}
            if report:
                need(set(overlaps) == set(map(str, self.cfg.index_source_layers)), "missing index source")
                scores = []
                for group, base, mask in zip(groups, original, masks, strict=True):
                    clean = norm(hc_pre(base.h, base.mix))
                    for i, h, valid in zip(group, clean, mask, strict=True):
                        kl = finite_kl(head, h[valid], hidden[i][valid]).mean().item()
                        scores.append(dict(pack.rows[i], row_kl=kl))
                self.identity["kv_gate"] = dict(reference="inference/model.py", reference_kv="fp4",
                    product_precision=self.identity["product_precision"], index_topk=self.cfg.index_topk,
                    index_sources=overlaps, full_vocab_macro_kl=macro(scores), row_kl=[r["row_kl"] for r in scores])
        order = iter(indices)

        def logits(ids, pos):
            i = next(order)
            need(np.array_equal(ids, pack.tokens[i]) and np.array_equal(pos, np.flatnonzero(pack.mask[i])),
                 "replay order or mask")
            return torch.nn.functional.linear(hidden[i][pos].float(), head)

        return logits


NATIVE = {"C": ("nvfp4_ds_mla", "mxfp4"), "D": ("fp8_ds_mla", "mxfp4"), "E": ("fp8_ds_mla", "fp8")}


SIGNED_INTS = (torch.int8, torch.int16, torch.int32, torch.int64)


def sort_valid_topk_indices(indices: torch.Tensor) -> torch.Tensor:
    """Canonicalize sparse indexer top-k slots: valid nonnegative indices ascending, then ``-1`` sentinels."""
    need(isinstance(indices, torch.Tensor) and indices.ndim >= 1 and indices.dtype in SIGNED_INTS,
         "sparse top-k indices must be a >=1D signed integer tensor")
    if indices.numel() == 0:
        return indices
    valid = indices >= 0
    n_valid = valid.sum(dim=-1, keepdim=True)
    ordered = indices.masked_fill(~valid, torch.iinfo(indices.dtype).max).sort(dim=-1).values
    pos = torch.arange(indices.shape[-1], device=indices.device)
    return ordered.masked_fill_(pos >= n_valid, -1)


def sparse_attn_indexers(model):
    """Leaf sparse attention indexer ops (e.g. ``SparseAttnIndexer``) that write ``topk_indices_buffer``."""
    return [
        m for m in model.modules()
        if hasattr(m, "topk_tokens") and hasattr(m, "topk_indices_buffer")
        and not hasattr(m, "indexer_op") and hasattr(m, "register_forward_hook")
    ]


@contextmanager
def canonical_sparse_indexer_order(model):
    """Canonicalize every sparse indexer's top-k indices in place during prefill.

    vLLM's CUDA ``top_k_per_row_prefill`` returns the exact same index set in
    nondeterministic order across calls, changing ``FLASHINFER_MLA_SPARSE_DSV41``
    BF16 reduction order and breaking QuantMark ``verify-fast`` strict logit
    hashing. Sorting valid indices ascending with ``-1`` sentinels at the tail
    removes this top-k order nondeterminism during QuantMark scoring without
    patching core vLLM (normal serving keeps vanilla vLLM's unsorted order).
    Requires prompts long enough that vLLM invokes every sparse indexer op
    (``seq_len // compress_ratio > topk_tokens``; satisfied by QuantMark's
    fixed 2048-token rows).
    """
    indexers = sparse_attn_indexers(model)
    need(indexers, "missing SparseAttnIndexer modules")
    fired = set()
    hooks = []

    def make_hook(idx):
        def hook(mod, inp, kwargs, out):
            hidden = inp[0] if inp else kwargs.get("hidden_states")
            need(isinstance(hidden, torch.Tensor) and hidden.ndim >= 1,
                 "SparseAttnIndexer missing hidden_states input")
            target = mod.topk_indices_buffer if out is None else out
            need(isinstance(target, torch.Tensor) and target.ndim == 2,
                 "SparseAttnIndexer must produce a 2D topk_indices tensor")
            if out is not None and isinstance(mod.topk_indices_buffer, torch.Tensor):
                need(out.untyped_storage().data_ptr() == mod.topk_indices_buffer.untyped_storage().data_ptr(),
                     "SparseAttnIndexer output is detached from topk_indices_buffer")
            n, k = hidden.shape[0], mod.topk_tokens
            need(type(k) is int and k > 0 and target.shape[0] >= n and target.shape[1] >= k,
                 "SparseAttnIndexer output shape smaller than (num_tokens, topk_tokens)")
            buf = target[:n, :k]
            buf.copy_(sort_valid_topk_indices(buf))
            fired.add(idx)
            return out
        return hook

    try:
        for idx, mod in enumerate(indexers):
            hooks.append(mod.register_forward_hook(make_hook(idx), with_kwargs=True))
        yield
    finally:
        for handle in hooks:
            handle.remove()
    need(len(fired) == len(indexers), f"only {len(fired)}/{len(indexers)} SparseAttnIndexer modules executed")


def check_native_modes(model, arm):
    kv, index = NATIVE[arm]
    caches = {m.kv_cache_dtype for m in model.modules() if hasattr(m, "kv_mxfp8")}
    flags = {m.use_fp4_kv for m in model.modules() if hasattr(m, "topk_tokens") and hasattr(m, "use_fp4_kv")}
    need(caches == {kv} and flags == {index == "mxfp4"}, f"unsupported {arm} cache/index: {caches}, {flags}")


def check_resident(weights, resident, routes, *, mxl1_selected=False):
    from .model_profiles.structure import load_structure_spec
    from .pqx_runtime import require_census

    # The two Spark ranks each carry the runtime buffers from the TP1 envelope.
    memory = load_structure_spec("deepseek_v41").release.memory
    buffers = memory["envelopes"]["tp1"]["runtime_buffer_bytes"]
    require_census(resident, routes, weights + buffers, urtq_selected=True)
    for codec, counts in routes.items():
        if codec != "bf16":
            need(counts.get("plain", 0) == 0, f"non-native {codec} route")
    need(("mxl1" in routes) == mxl1_selected, "MXL1 route census differs from must_understand")
    if mxl1_selected:
        need(routes["mxl1"].get("native", 0) >= 1, "MXL1 export has no native mxl1 route")
    return buffers


class Native:
    """Use vLLM's in-process executor, one process per tensor-parallel rank."""

    def __init__(self, args, export):
        from . import pqx_runtime as runtime
        from .urtq_names import MXL1_TOKEN

        self.identity = arm_identity(args, export)
        kv, index = NATIVE[args.arm]
        self.tp = len(export["resident_by_rank"])
        need(self.tp == int(os.environ.get("WORLD_SIZE", "1")) in (1, 2), "launch one worker per export rank")
        for key, value in export["serve"]["env"].items():
            os.environ.setdefault(key, value)
        need(os.environ["PQX_RELEASE_SHA256"] == self.identity["sha256"], "release SHA256SUMS")
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        from vllm import LLM, SamplingParams
        from vllm_pqx import ops, runtime_contract

        has_mxl1 = MXL1_TOKEN in export.get("must_understand", ())
        use_mxl1 = export["runtime"] == runtime.PIN_MXL1
        need(use_mxl1 or not has_mxl1, "MXL1 export requires PIN_MXL1")
        pin = runtime.identity_mxl1() if use_mxl1 else runtime.identity_v2()
        need(export["runtime"] == pin, "PQX export runtime")
        wheel_sha = runtime.verify_extension_wheel(args.wheel)
        need(wheel_sha == (runtime.MXL1_WHEEL_SHA256 if use_mxl1 else runtime.V2_WHEEL_SHA256), "PQX extension wheel")
        if args.arm in ("C", "D"):
            need(torch.cuda.get_device_capability()[0] == 10,
                 f"{args.arm} needs an SM10x MXFP4 indexer. On GB10 report B to E as a combined change.")
        self.llm = LLM(model=str(args.release / "release"), load_format="pqx", tensor_parallel_size=self.tp,
                       distributed_executor_backend="external_launcher" if self.tp > 1 else "uni",
                       skip_tokenizer_init=True, language_model_only=True, enforce_eager=True, seed=SEED,
                       kv_cache_dtype=kv, attention_config={"indexer_kv_dtype": index}, enable_prefix_caching=False,
                       max_num_seqs=1, max_model_len=4096, max_num_batched_tokens=2048,
                       kv_cache_memory_bytes=348562368, gpu_memory_utilization=0.9)
        self.model, = self.llm.apply_model(lambda m: m)
        check_native_modes(self.model, args.arm)
        need(sparse_attn_indexers(self.model), "missing SparseAttnIndexer modules")
        rank = int(os.environ.get("RANK", "0"))
        resident, routes = runtime.census(self.model, device="cuda", rc=runtime_contract)
        allocated, reserved = runtime.device_memory_census()
        weights = export["resident_by_rank"][rank]
        buffers = check_resident(weights, resident, routes, mxl1_selected=has_mxl1)
        need(resident <= allocated <= reserved <= args.max_rank_bytes, "native allocator limit")
        activations = ops.urtq1_activation_census(self.model)
        need(activations, "missing PQX activation census")
        records = [dict(rank=rank, resident=resident, runtime_buffer_bytes=buffers, delta=resident - weights - buffers,
                        routes=routes, prefill_leaves=len(activations), activations_sha256=dag.digest(activations),
                        allocated=allocated, reserved=reserved, limit=args.max_rank_bytes)]
        if self.tp > 1:
            records = [records[0], None]
            torch.distributed.all_gather_object(records, records[0])
        self.identity.update(runtime=pin, wheel_sha256=wheel_sha, ranks=records, kv=kv, index=index,
                             decoder_replay="disabled for scoring", sparse_indexer_order="canonical_ascending",
                             inference="eager", promotion=False)
        self.sampling = SamplingParams(temperature=0, max_tokens=1, ignore_eos=True, detokenize=False)
        # Exercise ordinary bounded replay before installing a scoring hook.
        self.identity["generation"] = {}
        for n in (64, 1536):
            out, = self.llm.generate([dict(prompt_token_ids=list(range(n)))],
                                     SamplingParams(temperature=0, max_tokens=2, ignore_eos=True, detokenize=False),
                                     use_tqdm=False)
            ids = list(out.outputs[0].token_ids)
            need(len(ids) == 2, "incomplete live generation")
            self.identity["generation"][str(n)] = ids

    def prepare(self, pack, indices):
        return self.logits

    def logits(self, ids, pos):
        # Use the same full prefill shape as the reference. The mask only selects logits.
        prompt = ids.tolist()
        forward = self.model.forward
        captured = []

        def prefill(input_ids, *args, **kwargs):
            need(not captured and input_ids.tolist() == prompt, "expected one complete QuantMark prefill")
            replay = self.model.decoder_replay_layers
            with ExitStack() as stack:
                if replay is not None:
                    stack.enter_context(patch.object(replay, "replay_batch", None))
                stack.enter_context(canonical_sparse_indexer_order(self.model))
                h = forward(input_ids, *args, **kwargs)
            captured.append(h.index_select(0, torch.as_tensor(pos, device=h.device)))
            return h

        with patch.object(self.model, "forward", prefill):
            self.llm.generate([dict(prompt_token_ids=prompt)], self.sampling, use_tqdm=False)
        hidden, = captured
        out = torch.empty((len(pos), 129280), device=hidden.device, dtype=torch.float32)
        for dst, h in zip(out.split(128), hidden.split(128), strict=True):
            logits = self.model.compute_logits(h)
            if logits is not None:
                dst.copy_(logits)
            else:
                need(self.tp > 1 and torch.distributed.get_rank() != 0, "missing logits on driver")
            if self.tp > 1:
                torch.distributed.broadcast(dst, 0)
        return out


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack", type=Path, default=Path("/pack/full_standard"))
    p.add_argument("--scope", choices=SCOPES, default="fc70")
    p.add_argument("--model", type=Path, default=Path("/mnt/shared/models/DeepSeek-V4.1-Flash-1214"))
    p.add_argument("--pins", type=Path, default=Path("/pins.json"))
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--kv", choices=KV_MODES)
    p.add_argument("--prismaquant-commit", required=True)
    p.add_argument("--image-digest", required=True)
    p.add_argument("--out", required=True, type=Path)
    return p


def configure(args):
    need(1 <= args.batch <= 4 and not args.out.exists() and not rejected_output_path(args.out).exists(),
         "batch must be 1..4 and output/rejected paths must be new")
    need(re.fullmatch("[0-9a-f]{40}", args.prismaquant_commit)
         and re.fullmatch("sha256:[0-9a-f]{64}", args.image_digest), "invalid worker provenance")
    args.provenance = dict(prismaquant_commit=args.prismaquant_commit, image_digest=args.image_digest)
    args.pins, _ = dag.load_dsv41_json(args.pins, PINS)
    if args.arm not in NATIVE:
        os.environ.update(PQ_IO_RS="/pq_io_rs.so", PQ_IO_RS_SHA256=args.pins["hosts"]["spark"]["pq_io_rs_sha256"])
    args.device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(args.device)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")


def write_qm_measurement(args, result):
    import resource

    dag.write_dsv41_json(args.out.with_suffix(".memory.json"), dict(
        rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        gpu_envelope_bytes=torch.cuda.max_memory_reserved(args.device)))
    dag.write_dsv41_json(args.out, result)


@torch.inference_mode()
def main(argv=None):
    p = parser()
    p.add_argument("--arm", required=True, choices=list("ABCDE"))
    p.add_argument("--product-precision", choices=PRODUCTS, help="Arm A only. Default is official FP8/FP4.")
    p.add_argument("--refs", type=Path, default=Path("/quantmark/public_receipts"))
    p.add_argument("--stq", type=Path, help="Optional exact public STQ v1.1 row receipt")
    p.add_argument("--against", type=Path, action="append", default=[], help="Verified arm on the same rows")
    p.add_argument("--release", type=Path, default=Path("/export"))
    p.add_argument("--wheel", type=Path, default=Path("/pqx_ext.whl"))
    p.add_argument("--export-sha")
    p.add_argument("--repo", help="PQX artifact repository")
    p.add_argument("--revision", help="Git revision that identifies the release")
    p.add_argument("--max-rank-bytes", type=int, default=108 << 30)
    args = p.parse_args(argv)
    need(args.arm == "A" or args.product_precision is None, "only arm A selects product precision")
    args.product_precision = args.product_precision or "fp8_fp4"
    if args.arm in NATIVE:
        need(args.kv is None, "native arm fixes the KV and index formats")
        args.kv = NATIVE[args.arm][0]
    else:
        args.kv = args.kv or "fp4"
    configure(args)
    verifier, compare = quantmark()
    pack = Pack.load(args.pack, args.scope, verifier)
    export = None
    if args.arm != "A":
        need(args.repo and verifier.er._SHA40_RE.fullmatch(args.revision or ""), "pinned student identity")
        export = load_release(args.release, args.export_sha)
    backend = (Native if args.arm in NATIVE else Reference)(args, export)
    pack.head = pack.head.to(args.device, torch.float32)
    is_driver = int(os.environ.get("RANK", "0")) == 0
    on_rejected = (lambda doc: dag.write_dsv41_json(rejected_output_path(args.out), doc)) if is_driver else None
    payload = score_quantmark_arm(pack, backend, verifier, compare, args.refs, args.stq, args.against, on_rejected=on_rejected)
    if is_driver:
        write_qm_measurement(args, payload)
        print(args.out, payload["macro_all_kl"], payload["verification"]["status"], flush=True)


if __name__ == "__main__":
    main()
