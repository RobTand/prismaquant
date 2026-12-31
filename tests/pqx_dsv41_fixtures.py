"""A small DeepSeek-V4.1 campaign with real bytes: the source checkpoint, a published encoder pool, the decision record and the B2 receipts.

The names, types and shapes are those of the released checkpoint for the small text config. The pool has the directory layout and the digest
rule of the WS-C encoder. Both are written here from their description, with no code of the reader under test."""
import hashlib
import itertools
import json
from pathlib import Path
import random

import torch

from prismaquant import pact_campaign, pact_campaign_plan as planner
from prismaquant.digests import DIRECT_ASCII_STRICT as codec
from prismaquant.pact_campaign_io import write
from prismaquant.pqx_b2_pool import pool_leaves
from prismaquant.urtq_names import allows_v11, format_urtq_name
from prismaquant.urtq_spec import URTQ1_MARKER, parse_urtq_format_name, urtq_linear_bytes

RUNGS = (256, 384, 512, 640, 768, 896)
MENU, FOUR, HEAD = [format_urtq_name(q / 256 if q % 256 else q // 256) for q in RUNGS], format_urtq_name(4), format_urtq_name(6)
GUARD = dict(version="campaign-2", max_row_rel_frob=2.0, base=dict(rel_frob=0.5, row_rel_frob=2.0, row_min_rel_frob=0.35, low_rate="subtract 4^-rate below 2 bits"))
IDLE = 122_452_537_344  # The lowest idle MemAvailable of the measured one-Spark envelope.
FLOOR, KV = 6 << 30, 268_349_760
RESERVE = 7_953_770_432 + 537_716_544
WIRE = {torch.float32: "F32", torch.bfloat16: "BF16", torch.float16: "F16", torch.int16: "I16", torch.int32: "I32", torch.uint8: "U8", torch.int8: "I8", torch.bool: "BOOL",
        torch.int64: "I64"}
sha = lambda raw: hashlib.sha256(raw).hexdigest()
primes = lambda low: (n for n in itertools.count(low) if all(n % d for d in range(2, int(n ** 0.5) + 1)))


def text_config(layers=2, **changes):
    """The fields that the planner, the release and its reader use. Every layer count of two or more has two Engram tables."""
    draw = list(itertools.islice(primes(100), 12))
    return dict(model_type="deepseek_v41_text", num_hidden_layers=layers, num_nextn_predict_layers=1, hidden_size=128, moe_intermediate_size=64,
                n_routed_experts=4, num_experts_per_tok=2, vocab_size=256, tie_word_embeddings=False, o_groups=8, o_lora_rank=16, q_lora_rank=32,
                num_attention_heads=8, head_dim=64, index_n_heads=8, index_head_dim=32, hc_mult=4, sliding_window=4,
                kv_source_layer_ids=[0, layers // 2], index_source_layer_ids=[0, layers // 2], compress_ratios=[2] + [1] * layers,
                engram_layer_ids=[0, 1], engram_vocab_size=100, engram_n_heads=2, engram_head_dim=32, engram_max_ngram_size=4,
                engram_compressed_vocab_size=50, engram_num_embeddings=[sum(draw[:6]), sum(draw[6:])]) | changes


def raw(t):
    return WIRE[t.dtype], list(t.shape), t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def write_shard(path, tensors, order=None):
    header, end = {}, 0
    for name in order or tensors:
        dtype, shape, block = tensors[name]
        header[name] = dict(dtype=dtype, shape=shape, data_offsets=[end, end := end + len(block)])
    head = json.dumps(header).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(len(head).to_bytes(8, "little") + head + b"".join(tensors[n][2] for n in order or tensors))
    return end


def source_tensors(text, seed=3):
    """``{name: (type, shape, bytes)}`` of the released names: scaled E4M3 and packed 4-bit matrices, plain tensors and the parts that a text release leaves out."""
    g, out = torch.Generator().manual_seed(seed), {}
    H, I, Q, D, N, G, O, E, hc = (text[k] for k in ("hidden_size", "moe_intermediate_size", "q_lora_rank", "head_dim", "num_attention_heads", "o_groups", "o_lora_rank",
                                                   "n_routed_experts", "hc_mult"))
    code = lambda low, high, *shape: torch.randint(low, high, shape, dtype=torch.uint8, generator=g).numpy().tobytes()

    def plain(name, *shape, dtype=torch.bfloat16):
        out[name] = raw((torch.randn(shape, generator=g) * 0.1).to(dtype))

    def fp8(name, rows, cols, grid=None):  # Codes below 127 are finite, and so is each scale.
        grid = grid or (-(-rows // 32), -(-cols // 32))
        out[f"{name}.weight"], out[f"{name}.scale"] = ("F8_E4M3", [rows, cols], code(0, 127, rows, cols)), ("F8_E8M0", [*grid], code(110, 131, *grid))

    for i in range(text["num_hidden_layers"]):
        a, f = f"layers.{i}.attn", f"layers.{i}.ffn"
        for name, rows, cols in (("wq_a", Q, H), ("wq_b", N * D, Q), ("wkv", D, H), ("wo_a", G * O, N * D // G), ("wo_b", H, G * O)):
            fp8(f"{a}.{name}", rows, cols)
        for leaf, rows, cols in (("w1", I, H), ("w3", I, H), ("w2", H, I)):
            fp8(f"{f}.shared_experts.{leaf}", rows, cols)
            for e in range(E):
                out[f"{f}.experts.{e}.{leaf}.weight"] = ("I8", [rows, cols // 2], code(0, 256, rows, cols // 2))
                out[f"{f}.experts.{e}.{leaf}.scale"] = ("F8_E8M0", [rows, cols // 32], code(110, 131, rows, cols // 32))
        plain(f"{f}.gate.weight", E, H), plain(f"{f}.gate.bias", E, dtype=torch.float32), plain(f"{f}.gate.bias_vl", E, dtype=torch.float32)
        plain(f"{a}.attn_sink", N, dtype=torch.float32)
        for name, size in ((f"layers.{i}.attn_norm", H), (f"layers.{i}.ffn_norm", H), (f"{a}.q_norm", Q), (f"{a}.kv_norm", D)):
            plain(f"{name}.weight", size)
        for part, (name, shape) in itertools.product(("attn", "ffn"), dict(fn=((2 + hc) * hc, hc * H), base=((2 + hc) * hc,), scale=(3,)).items()):
            plain(f"layers.{i}.hc_{part}_{name}", *shape, dtype=torch.float32)
        if i in text["kv_source_layer_ids"]:
            qk = text["index_head_dim"]
            plain(f"{a}.compressor.wkv.weight", D, H), plain(f"{a}.compressor.norm.weight", D), plain(f"{a}.indexer.wk.weight", qk, D), plain(f"{a}.indexer.k_norm.weight", qk)
            if text["compress_ratios"][i] > 1:
                plain(f"{a}.compressor.wgate.weight", D, H)
        if i in text["index_source_layer_ids"]:
            fp8(f"{a}.indexer.wq_b", text["index_n_heads"] * text["index_head_dim"], Q), plain(f"{a}.indexer.weights_proj.weight", text["index_n_heads"], H)
        if i in text["engram_layer_ids"]:
            rows, dim = text["engram_num_embeddings"][text["engram_layer_ids"].index(i)], text["engram_head_dim"]
            fp8(f"layers.{i}.engram.embed", rows, dim, (rows, dim // 32))
            fp8(f"layers.{i}.engram.wkv", (hc + 1) * H, (text["engram_max_ngram_size"] - 1) * text["engram_n_heads"] * dim)
            plain(f"layers.{i}.engram.q_weight", hc, H), plain(f"layers.{i}.engram.k_weight", hc, H)
    for name, shape in (("embed.weight", (text["vocab_size"], H)), ("head.weight", (text["vocab_size"], H)), ("norm.weight", (H,)), ("image_start", (H,)),
                        ("image_newline", (H,)), ("aligner.w1.weight", (16, 16)), ("vision.blocks.0.attn.wqkv.weight", (48, 16)), ("mtp.0.attn_norm.weight", (H,))):
        plain(name, *shape)
    return out


def write_source(root, text, tensors, shards=3):
    """The checkpoint in ``shards`` files, with its index, config and one text file."""
    names, weight_map = list(tensors), {}
    root.mkdir(parents=True)
    for s in range(shards):
        file, part = f"model-{s + 1:05}-of-{shards:05}.safetensors", names[s::shards]
        write_shard(root / file, {n: tensors[n] for n in part})
        weight_map |= dict.fromkeys(part, file)
    (root / "model.safetensors.index.json").write_text(json.dumps(dict(metadata={}, weight_map=weight_map)))
    (root / "config.json").write_text(json.dumps(dict(model_type="deepseek_v41", architectures=["DeepseekV41ForCausalLM"], dtype="bfloat16", text_config=text, vision_config=dict(hidden_size=16),
                                                      quantization_config=dict(quant_method="fp8", weight_block_size=[32, 32], scale_fmt="ue8m0", expert_dtype="fp4"))))
    (root / "tokenizer.json").write_text("{}")
    (root / "encoding").mkdir()
    (root / "encoding/encoding.py").write_text("def encode_messages(messages):\n    return messages\n")


def make_plan(root, topology, text, **change):
    tables = [f"layers.{i}.engram.embed.weight" for i in text["engram_layer_ids"]] + ["embed.weight"] * (topology == "tp1")
    spec = dict(model="source", lane="pqx", tensor_parallel=2 if topology in ("tp2", "ep2") else 1, release_topology=topology, unified_memory=True, excluded_components=["vision", "mtp"],
                table_placements=[dict(tensor=t, kind="raw", tier="local_nvme") for t in tables], compat_profile="extended", must_understand=["per_expert_mixed_k"],
                candidate_formats=dict(dense=[*MENU[-2:], FOUR], routed_moe=MENU, lm_head=[HEAD])) | change
    planner.build_campaign_plan(spec, root, root / "plan")
    return json.loads((root / "plan/plan_inputs.json").read_bytes()), json.loads((root / "plan/topology.json").read_bytes())


def tensors_sha256(tensors):
    """The digest rule of the encoder: name, torch type, shape and bytes, in name order."""
    h, kinds = hashlib.sha256(), {v: str(k) for k, v in WIRE.items()}
    for name in sorted(tensors):
        dtype, shape, block = tensors[name]
        h.update(f"{name}|{kinds[dtype]}|{tuple(shape)}|".encode() + block)
    return h.hexdigest()


def urtq1(g, k, n, rate, scale=torch.float16):
    side = lambda size: (torch.rand(size, generator=g) + 0.5).to(scale)
    return {"ext.trellis": raw(torch.randint(-2 ** 15, 2 ** 15, (k // 16, n // 16, int(16 * rate)), dtype=torch.int16, generator=g)),
            "urtq1": raw(torch.tensor(URTQ1_MARKER, dtype=torch.int32)), "su": raw(side(k)), "sv": raw(side(n))}


def pool_unit(unit):
    """``(work unit, local file)``. The two expert units of a layer have equal local file names."""
    part = unit.split(".")
    if ".experts." in unit:
        return f"L{part[1]}_experts_{int(part[4]) // 2 * 2}", f"layer_{part[1]}/ffn_experts_{'w2' if part[5] == 'w2' else 'w1'}"
    return ("head", "head") if len(part) == 1 else (f"L{part[1]}_dense", f"layer_{part[1]}/{'_'.join(part[2:])}")


def write_pool(root, plan, topology, escaped=(), seed=11, encoder=None):
    """Publish one file for each group of leaves, its marker, a record for each work unit and the manifest. Returns ``(bound, manifest digest, {(unit, format): (file, digest)})``."""
    g, files = torch.Generator().manual_seed(seed), {}
    menus = {m: [f for _, f in b["candidate_formats"]] for b in topology["blocks"] for m in b["members"]}
    names = {u: leaf for leaf, u in pool_leaves(plan).items()}
    for unit in sorted(plan["units"]):
        files.setdefault(pool_unit(unit), []).append(unit)
    bound = dict(manifest_sha256=sha(b"encode code"), capture_manifest_sha256=sha((root / "CAPTURE_MANIFEST.json").read_bytes()), plan_sha256=sha(b"encode plan"),
                 depth_receipt_sha256=sha(b"depth"), generation_id="g" * 32, pool="/campaign/pool_v1")
    digests, records, cells = {k: plan[k] for k in ("config_sha256", "index_sha256")}, {}, {}
    for (part, local), units in files.items():
        tensors, rows, bind = {}, [], bound | dict(unit=part, claim=f"claim-{part}")
        for unit, fmt in ((u, f) for u in units for f in menus[u]):
            if encoder and fmt.startswith("MXL1_"):
                row, planes = encoder(names[unit], fmt, plan["units"][unit])
                rows.append(row)
                tensors |= {f"{names[unit]}|{fmt}.{suffix}": raw(t) for suffix, t in planes.items()}
                continue
            n, k, rate, bad = plan["units"][unit]["out_features"], plan["units"][unit]["in_features"], parse_urtq_format_name(fmt, allow_v11=allows_v11(plan)), (unit, fmt) in escaped
            layout, reasons = urtq_linear_bytes(k, n, rate, allow_v11=allows_v11(plan)), ["max_row_rel_frob"] * (bad and rate >= 2)
            tensors |= {f"{names[unit]}|{fmt}.{s}": t for s, t in urtq1(g, k, n, rate).items()}
            rows.append(dict(leaf=names[unit], unit_price=".ffn.experts." in names[unit], format=fmt, rate=rate, shape=[n, k], scale_dtype="fp16", wire_bytes=layout.disk_bytes, resident_bytes=layout.resident_bytes,
                             guard=dict(rel_frob=0.4, max_row_rel_frob=2.5 if bad else 0.5, reasons=reasons), guard_version=GUARD["version"], proxy_error=4.0 ** -rate,
                             rejected=[*reasons, "campaign_max_row_rel_frob"] if bad else [], admitted=not bad))
        file, digest = f"{local}.safetensors", tensors_sha256(tensors)
        held = {file: dict(bytes=write_shard(root / "pool" / part / file, tensors, sorted(tensors)), tensors_sha256=digest)}
        marker = json.dumps(dict(rows=rows, files=held, digests=digests, guard=GUARD, bind=bind, inputs=[])).encode()
        (root / "pool" / part / f"{local}.json").write_bytes(marker)
        record = records.setdefault(part, dict(schema="dsv41.pool_unit.v2", bind=bind, files={}, markers={}, cells=[]))
        record["files"] |= held
        record["markers"][f"{local}.json"] = sha(marker)
        record["cells"] = sorted(record["cells"] + [[r["leaf"], r["rate"], r["admitted"]] for r in rows])
        cells |= {(u, f): (f"{part}/{file}", digest) for u in units for f in menus[u]}
    return bound, commit_pool(root / "pool", records, bound), cells


def commit_pool(pool, records, bound):
    for part, record in records.items():
        (pool / part / "COMPLETE.json").write_text(json.dumps(record))
    raw_manifest = json.dumps(dict(schema="dsv41.pool_manifest.v1", bound=bound, native_fallback=[], units={p: sha((pool / p / "COMPLETE.json").read_bytes()) for p in records})).encode()
    (pool / "POOL_MANIFEST.json").write_bytes(raw_manifest)
    return sha(raw_manifest)


def recommit(root, docs=()):
    """Publish an edited pool again, as its owner can: new digests in the records, the manifest, the decision and the receipts."""
    pool, decision = root / "pool", json.loads((root / "decision.json").read_bytes())
    records = {p.parent.name: json.loads(p.read_bytes()) for p in pool.glob("*/COMPLETE.json")}
    for part, record in records.items():
        record["markers"] = {m: sha((pool / part / m).read_bytes()) for m in record["markers"]}
    decision["evidence"]["pool_manifest_sha256"] = commit_pool(pool, records, json.loads((pool / "POOL_MANIFEST.json").read_bytes())["bound"])
    (root / "decision.json").write_bytes(codec.encoded(decision))
    for doc in docs:
        doc["evidence"] = decision["evidence"]


#: Scored targets of the six draw rows after the shift. The two receipts have 30 and 10.
ACTIVE, SPANS = (8, 8, 7, 7, 5, 5), ((0, 4), (4, 6))


def campaign(root, topology="tp1", escaped=(), spans=SPANS, text=None, weights=None, encoder=None, **change):
    """``(plan, B2 receipts)`` of a published campaign below ``root``."""
    text = text or text_config()
    write_source(root / "source", text, source_tensors(text))
    plan, topo = make_plan(root, topology, text, **change)
    (root / "CAPTURE_MANIFEST.json").write_text(json.dumps(dict(schema="dsv41.capture_manifest.v1", generation_id="g" * 32, identity_sha256=sha(b"identity"))))
    mask = torch.zeros((len(ACTIVE), 16), dtype=torch.bool)
    for row, n in enumerate(ACTIVE):
        mask[row, 1:1 + n] = True
    mask[0, 0] = True  # The first position is never a target.
    write_shard(root / "draw.safetensors", dict(input_ids=raw(torch.arange(mask.numel()).view(mask.shape)), completion_mask=raw(mask)))
    files = [*sorted((root / "source").glob("*.safetensors")), root / "source/tokenizer.json", root / "source/encoding/encoding.py"]
    sums = {p.relative_to(root / "source").as_posix(): sha(p.read_bytes()) for p in files}
    (root / "source_sha256.json").write_text(json.dumps(sums))
    (root / "source_tensors.json").write_text(json.dumps(dict(schema="dsv41.source_tensors.v1", shards=dict(list(sums.items())[1:3]), tensors={})))  # As in the campaign, one shard is not in it.
    bound, manifest, cells = write_pool(root, plan, topo, escaped, encoder=encoder)
    evidence = dict({k: plan[k] for k in ("config_sha256", "index_sha256", "roster_sha256")}, source_tensors_sha256=sha((root / "source_tensors.json").read_bytes()), pool_manifest_sha256=manifest,
                    identity_sha256=sha(b"identity"), bound=bound, guard=GUARD, b2=dict(
                        contract="fp32_render_and_delta", writer_sha256=sha(b"writer"), draw_sha256=sha((root / "draw.safetensors").read_bytes()), mask_sha256=sha(raw(mask)[2]),
                        draw_role="b2_fit", seed=7, probes=2, seq_len=16, probe_distribution="rademacher", temperature=1.0))
    (root / "decision.json").write_bytes(codec.encoded(dict(schema="prismaquant.pqx_release_decision.v1", evidence=evidence, plans={topology: sha((root / "plan/plan_inputs.json").read_bytes())})))
    names, rng = {u: leaf for leaf, u in pool_leaves(plan).items()}, random.Random(5)
    weights = weights or {u: 10 ** rng.uniform(-1, 1) for u in sorted(plan["units"])}
    docs = [dict(schema="prismaquant.pqx_b2_pool.v2", evidence=evidence, rows=list(span), active_targets=sum(ACTIVE[slice(*span)]), renders={}, contributing={}, b2={}) for span in spans]
    for (unit, fmt), (file, digest) in cells.items():
        for j, doc in enumerate(docs):
            doc["contributing"][names[unit]] = 3
            menu = doc["b2"].setdefault(names[unit], {})
            if (unit, fmt) not in escaped:
                doc["renders"][file], menu[fmt] = digest, weights[unit] * 4.0 ** (-plan["format_entries"][fmt]["q256"] / 256) * (1 + j)
    return plan, docs


def solve_spec(root, docs, **change):
    pins = lambda name: dict(path=name, sha256=sha((root / name).read_bytes()))
    for old in root.glob("b2_*.json"):
        old.unlink()
    receipts = [dict(path=f"b2_{i}.json", sha256=write(root, f"b2_{i}.json", codec.encoded(doc))["sha256"]) for i, doc in enumerate(docs)]
    topology = json.loads((root / "plan/plan_inputs.json").read_bytes())["release_topology"]
    one = topology == "tp1"
    targets = [336, 368] if one else [384, 640]
    return dict(lane="pqx", plan_inputs=pins("plan/plan_inputs.json"), topology=pins("plan/topology.json"), tier_rungs=list(RUNGS), min_rung_q256=256, target_rungs=targets,
                b2_pool=dict(root="pool", receipts=receipts, decision=pins("decision.json"), draw=pins("draw.safetensors"), capture_manifest=pins("CAPTURE_MANIFEST.json"),
                             source_tensors=pins("source_tensors.json"), source_sha256=pins("source_sha256.json")),
                uniform_rungs=[384] if one else [384, 640], mem_available_bytes=IDLE, admission_limit_bytes=108 << 30, context_tokens=8192, sequences=1, kv_cache_bytes=KV,
                runtime="vllm-pqx", workers=1, **({} if one else dict(reserve_bytes=18 << 30 if topology == "tp2" else RESERVE))) | change


def solve(root, docs, **change):
    """Run the solve stage from a spec file that names each input by its digest. It is priced with the pinned vllm-pqx, which must be importable."""
    (root / "solve.json").write_text(json.dumps(solve_spec(root, docs, **change)))
    pact_campaign.main(["solve", str(root / "solve.json"), str(root / "solved")])
    return json.loads((root / "solved/tiered_frontier.json").read_bytes())


def assignment_of(root, arm):
    (point,) = arm["points"].values()
    return json.loads((Path(root) / "solved" / point["assignment"]["path"]).read_bytes())
