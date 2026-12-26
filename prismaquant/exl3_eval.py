"""Stage 4 for one strict EXL3 text arm in a fresh, single-device process."""
from collections import Counter
from contextlib import ExitStack
from math import fsum, isclose, isfinite
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace

SCHEMA = "exl3.serve_evidence.v1"
EXPECTED_EXLLAMAV3_VERSION = "1.7.4"
SCOPE = ("exllamav3_version", "extension_sha256", "load_arena", "expandable_segments", "allocator_conf",
         "int8_prefill", "gate_ids_sha256", "teacher_logits_sha256", "teacher_dtype", "source_sha256",
         "git_commit", "variant", "head_bits", "spec_decode_detected")
_ALLOC_ENV_KEYS = ("EXL3_EXPANDABLE_SEGMENTS", "PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF",
                   "PYTORCH_HIP_ALLOC_CONF")


def dense_retained_cache_bytes(hidden_size, intermediate_size, q_dim):
    """Count eight shared C++ buffers for distinct dense widths H, M and Q in exllamav3 1.7.4.

    BC_GatedMLP uses 128H + 256M bytes across four buffers (mlp.py:837-840, MAX_BSZN=32).
    Four BC_LinearEXL3 bsz1_xh buffers use 6H + 4M + 4Q bytes (exl3.py:93).
    The loader measures actual storages, including shared widths, BlockSparseMLP and GatedDeltaNet.
    """
    if any(type(n) is not int or n <= 0 for n in (hidden_size, intermediate_size, q_dim)):
        raise ValueError("expected positive integer widths")
    return 134 * hidden_size + 260 * intermediate_size + 4 * q_dim


def _allocator_identity(torch_mod, environ=None, *, platform=None):
    """Mirror exllamav3.__init__._default_allocator_settings and capture allocator env strings."""
    env = os.environ if environ is None else environ
    plat = sys.platform if platform is None else platform
    is_hip = bool(getattr(getattr(torch_mod, "version", None), "hip", None))
    conf = ";".join(f"{k}={env[k]}" for k in _ALLOC_ENV_KEYS if k in env)
    if "PYTORCH_CUDA_ALLOC_CONF" in env:
        raw = env["PYTORCH_CUDA_ALLOC_CONF"]
    elif is_hip and ("PYTORCH_HIP_ALLOC_CONF" in env or "PYTORCH_ALLOC_CONF" in env):
        raw = env["PYTORCH_HIP_ALLOC_CONF"] if "PYTORCH_HIP_ALLOC_CONF" in env else env["PYTORCH_ALLOC_CONF"]
    else:
        raw = None
    if raw is not None:
        expandable = False
        for item in raw.split(","):
            key, sep, val = item.partition(":")
            if sep and key.strip() == "expandable_segments":
                expandable = val.strip().lower() == "true"
    elif plat == "win32":
        expandable = False
    elif is_hip:
        expandable = env.get("EXL3_EXPANDABLE_SEGMENTS") == "1"
    else:
        expandable = env.get("EXL3_EXPANDABLE_SEGMENTS", "1") != "0"
    return expandable, conf


def _exl3_runtime():
    """Set EXL3_INT8_PREFILL=0 and EXL3_LOAD_ARENA in a fresh process before importing exllamav3.
    backend.py:47 and blocksparse_mlp.cpp:795 cache the prefill setting.
    """
    from exllamav3 import Config, Model
    from exllamav3.ext import exllamav3_ext
    from exllamav3.loader.safetensors import SafetensorsCollection, VariantSafetensorsCollection
    from exllamav3.modules.quant.exl3 import int8_prefill_mode
    from exllamav3.util.tensor import g_tensor_cache
    from exllamav3.version import __version__
    from prismaquant.digests import file_sha256hex
    from prismaquant.shipcard import open_checkpoint_snapshot
    import torch

    ext_file = getattr(exllamav3_ext, "__file__", None)
    if not ext_file:
        raise ValueError("exllamav3_ext has no backing shared library path")
    expandable, allocator_conf = _allocator_identity(torch)
    return SimpleNamespace(config=Config.from_directory, model=Model.from_config, collection=SafetensorsCollection,
                           variant=VariantSafetensorsCollection, cache=g_tensor_cache, cuda=torch.cuda,
                           version=__version__, extension_sha256=file_sha256hex(Path(ext_file)),
                           expandable_segments=expandable, allocator_conf=allocator_conf,
                           prefill=int8_prefill_mode, snapshot=open_checkpoint_snapshot)


def _overlay(cfg, runtime, pool, allocation, source):
    """Index strict pool spans under their full names. Share one arena across all chosen units.

    Screening only: requires an immutable pool because exllamav3 reopens selected files by path, and upstream
    VariantSafetensorsCollection.get_tensor_sizes enumerates only the base collection (single-device load only).
    """
    from prismaquant.pqx_compile import _PACKED_EXPERT
    from prismaquant.pqx_pool import CacheKey, PqxReader
    from prismaquant.pact_campaign_io import require

    # A leaf filter cannot hide a packed tensor. Qualify both sides for root-level experts.
    experts = {(m[1], m[2]) for leaf in allocation
               if (m := re.fullmatch(r"(.+\.experts)\.\d+\.(gate|up|down)_proj", f"root.{leaf}"))}
    if experts:
        for name in cfg.stc.tensor_file_map:
            match = _PACKED_EXPERT.fullmatch(f"root.{name}")
            if match and any((match[1], proj) in experts for proj in match[2].split("_")):
                raise ValueError(f"packed MoE source tensor {name}: compile the checkpoint first")

    reader = PqxReader(pool)
    require(reader.pool is not None, "missing EXL3 pool directory")
    stc = runtime.collection(reader.pool)
    require(not stc.tensor_file_map and allocation, "expected per-unit EXL3 pool")
    for leaf, item in allocation.items():
        key = item["cache_key"]
        if isinstance(key, dict):
            key = CacheKey(**key)
        require((key.unit, key.source_id, key.encoder_version) == (leaf, source, runtime.version), "wrong pool key")
        found = reader.locate_header(key, size=item.get("size"))
        require(found, "missing strict EXL3 entry")
        where, pin, header = found
        require("trellis" in header, "strict EXL3 eval refuses .ext.trellis")
        path = str(Path(where) / pin["path"])
        names = {f"{leaf}.{k}": v for k, v in header.items()}
        start = pin["size"] - max(v["data_offsets"][1] for v in header.values())
        stc.file_headers[path] = dict(names, _header_offset=start)
        stc.handles[path] = None
        stc.tensor_files.append(path)
        stc.tensor_file_map.update(dict.fromkeys(names, path))
    require(cfg.stc.arena_enable == stc.arena_enable, "inconsistent load arenas")
    variant = runtime.variant(cfg.stc)
    variant.add_stc([leaf + ".*" for leaf in allocation], stc)
    cfg.stc = variant
    if "lm_head" in allocation:
        cfg.tie_word_embeddings = False
    return stc.tensor_file_map


def _cuda_allocation_snapshot(cuda):
    cuda.synchronize(0)
    return cuda.memory_allocated(0), {
        b["address"]: (b["requested_size"], b["size"])
        for s in cuda.memory_snapshot() if s["device"] == 0
        for b in s["blocks"] if b["state"] == "active_allocated"}


def _load_and_reconcile(model, runtime, before, disk, predicted, *, max_output_size=2048, max_output_factor=5):
    """Keep integer addresses only. The C++ owners survive GTensorCache.drop_all."""
    from prismaquant.pact_campaign_io import require

    cache, owners, retained, cpu, refused = runtime.cache, {}, {}, {}, Counter()
    drop = cache.drop_all

    def remember(t, kind):
        if getattr(t, "is_cuda", False):
            if getattr(getattr(t, "device", None), "index", 0) != 0:
                return
            storage = t.untyped_storage()
            target = retained if kind == "cache" else owners
            target.setdefault(storage.data_ptr(), (kind, storage.nbytes()))
        elif kind == "weight" and hasattr(t, "untyped_storage"):
            storage = t.untyped_storage()
            cpu[storage.data_ptr()] = storage.nbytes()

    def capture():
        for _, tensor in cache.cache.values():
            remember(tensor, "cache")
        drop()

    gen = getattr(cache, "gen", None)
    require(type(gen) is int and gen == 0 and not cache.cache, "use a fresh EXL3 process")
    cache.drop_all = capture
    try:
        model.load(device="cuda:0", max_output_size=max_output_size, max_output_factor=max_output_factor)
    finally:
        cache.drop_all = drop
        if cache.cache:
            drop()
    allocated, blocks = _cuda_allocation_snapshot(runtime.cuda)
    start, old = before
    require(old.items() <= blocks.items(), "pre-existing CUDA allocation changed")
    delta = allocated - start
    live = blocks.keys() - old.keys()
    todo, visited = [model], set()
    for module in model:
        todo.append(module)
        try:
            tensors = module.get_tensors()
        except (AssertionError, NotImplementedError):
            refused[type(module).__name__] += 1
            continue
        for t in tensors.values():
            remember(t, "weight")
    while todo:
        obj = todo.pop()
        if id(obj) in visited:
            continue
        visited.add(id(obj))
        if hasattr(obj, "untyped_storage"):
            remember(obj, "aux")
        elif isinstance(obj, (list, tuple, dict)):
            todo.extend(obj.values() if isinstance(obj, dict) else obj)
        elif hasattr(obj, "__dict__") and not callable(obj):
            todo.extend(v for k, v in vars(obj).items() if k not in ("config", "stc", "parent"))
    owners = retained | owners
    totals = Counter()
    for ptr in live & owners.keys():
        kind, n = owners[ptr]
        requested, size = blocks[ptr]
        require(requested == n and size >= n > 0 and size % 512 == 0, "CUDA block differs from its storage")
        totals[kind] += n
        totals["rounding"] += size - n
    explained = sum(totals.values())
    missing = delta - explained
    return dict(memory_allocated_delta_bytes=delta, disk_tensor_bytes=disk, predicted_whole_model_bytes=predicted,
                disk_matches_spec_0b=disk == predicted, weight_cpu_bytes=sum(cpu.values()),
                aligned_explained_cuda_bytes=explained, unique_cuda_storages=len(live & owners.keys()),
                cache_storage_bytes=sorted(owners[p][1] for p in live & retained.keys() if owners[p][0] == "cache"),
                weight_cuda_bytes=totals["weight"], cache_cuda_bytes=totals["cache"], aux_cuda_bytes=totals["aux"],
                allocator_padding_bytes=totals["rounding"], unexplained_cuda_bytes=missing,
                unowned_blocks=len(live - owners.keys()), get_tensors_refused_modules=dict(refused),
                ok=bool(totals["weight"] and not missing and live <= owners.keys() and disk == predicted))


def _score(model, base, spec, scope, plan, shard=None):
    """Return the scored gate windows as ``(window, row)`` pairs, the window count and the teacher dtype."""
    import torch
    from prismaquant import pact_campaign_gold as gold
    from prismaquant.on_policy_verify import completion_scope
    from prismaquant.pact_campaign_io import pin, read_pin, read_tensors, require

    gate = read_tensors(base, spec["gate_ids"])
    ids, mask = gate["input_ids"], gate.get("completion_mask")
    require(ids.ndim == 2 and ids.dtype in (torch.int32, torch.int64) and completion_scope(ids, mask),
            "need completion-masked gate IDs")
    index = read_pin(base, spec["teacher_logits"])
    root = pin(base, spec["teacher_logits"]).path.parent
    require(index.get("schema") == gold.LOGIT_SCHEMA, "expected teacher logits v2")
    gold.teacher_index(index, scope, spec["gate_ids"]["sha256"], ids.tolist(), plan=plan, spec=spec)
    require(0 <= int(ids.min()) and int(ids.max()) < index["vocab_size"], "gate ID outside vocabulary")
    from prismaquant.replica_shards import take_shard

    windows = []
    with torch.inference_mode():
        for i in take_shard(range(len(ids)), shard):
            tokens, flags, teacher = ids[i], mask[i], index["windows"][i]
            logits = model.forward(tokens[None].long(), {"attn_mode": "flash_attn_nc"})
            require(logits.shape == (1, len(tokens), index["vocab_size"]), "invalid served logits")
            probe = SimpleNamespace(rank=0, hidden=logits[0], score_logits=lambda rows: (rows, None))
            value = gold.score_window(probe, tokens.tolist(), None, dict(teacher, path=root / teacher["path"]),
                                      completion_mask=flags)
            windows.append((i, {k: v for k, v in value.items() if k != "dispatch"}))
            del probe, logits
    return windows, len(ids), index["stored_dtype"]


def exl3_eval(directory, *, base, spec, scope, plan, git_commit, pool=None, backend=None,
              max_output_size=2048, max_output_factor=5, shard=None):
    """Use an open checkpoint snapshot for a release or a pinned allocation for a pool screen.

    ``shard = (index, count)`` scores one part of the gate windows in this process and on its one visible device.
    It returns a shard record. ``join_exl3`` builds the evidence from the records of all parts.
    """
    from prismaquant.digests import DIRECT_ASCII_STRICT as codec
    from prismaquant.pqx_pool import require_exl3_version, check_pqx_header
    from prismaquant.pact_campaign_io import require

    rt = backend or _runtime()
    require_exl3_version(EXPECTED_EXLLAMAV3_VERSION, rt.version)
    with ExitStack() as stack:
        snapshot = {} if pool is not None else stack.enter_context(rt.snapshot(directory, verify_weight_content=True))
        before = _cuda_allocation_snapshot(rt.cuda)
        cfg = rt.config(str(directory))
        main = cfg.stc
        stack.callback(lambda: cfg.stc.close())
        files = main.tensor_file_map.keys()
        if pool is not None:
            chosen = _overlay(cfg, rt, pool, plan["allocation"], scope.checkpoint_sha256)
            files = {k for k in files if cfg.stc.find_stc(k) is main} | chosen.keys()
        require(not any(k.endswith((".ext.trellis", ".trellis_ext")) for k in files), "strict EXL3 eval refuses .ext.trellis")
        sizes = {k: cfg.stc.get_tensor_size(k) for k in files}
        leaves = {k.removesuffix(".trellis") for k in sizes if k.endswith(".trellis")}
        rates = plan["assignment"] | {"lm_head": plan.get("head_bits", 6)}
        require(leaves == rates.keys() and "lm_head" not in plan["assignment"] and plan["assignment"]
                and not getattr(cfg, "tie_word_embeddings", False), "wrong quantized population or tied head")
        headers = {leaf: {} for leaf in leaves}
        for name in sizes:
            leaf, _, suffix = name.rpartition(".")
            if leaf in leaves:
                stc = cfg.stc.find_stc(name)
                headers[leaf][suffix] = stc.file_headers[stc.tensor_file_map[name]][name]
        shapes, logical = {}, plan.get("logical_shapes", {})
        require(isinstance(logical, dict) and logical.keys() <= rates.keys(), "invalid logical_shapes")
        for leaf, rate in rates.items():
            h = headers[leaf]
            dims = logical.get(leaf)
            require(leaf not in logical or isinstance(dims, list) and len(dims) == 2, "invalid logical shape")
            # The pool checks padding against the native weight shape [out, in].
            check_pqx_header(h, rate, shape=dims[::-1] if dims else None)
            if leaf != "lm_head":
                widths = dims or [h["suh"]["shape"][0], h["svh"]["shape"][0]]
                shapes[leaf] = [*widths, "bias" in h]
        model = rt.model(cfg)
        stack.callback(model.unload)
        rec = _load(model, rt, before, sum(sizes.values()), plan["bytes"]["whole_model_tensor_bytes"],
                    max_output_size=max_output_size, max_output_factor=max_output_factor)
        windows, count, dtype = _score(model, Path(base), spec, scope, plan, shard)
        identity = dict(exllamav3_version=rt.version, extension_sha256=rt.extension_sha256,
                        load_arena=int(main.arena_enable), expandable_segments=rt.expandable_segments,
                        allocator_conf=rt.allocator_conf, int8_prefill=rt.prefill,
                        gate_ids_sha256=spec["gate_ids"]["sha256"], teacher_logits_sha256=spec["teacher_logits"]["sha256"],
                        source_sha256=scope.checkpoint_sha256, git_commit=git_commit, variant=pool is not None,
                        teacher_dtype=dtype, head_bits=rates["lm_head"], spec_decode_detected=False)
        body = sum(n for k, n in sizes.items() if k.rpartition(".")[0] in plan["assignment"])
        require(pool is not None or not snapshot["check_unchanged"](), "checkpoint changed during evaluation")
        evidence = dict(schema=SCHEMA, **identity, serve_fingerprint=codec.sha256(identity),
                        model=str(Path(directory).resolve()),
                        assignment=dict(plan["assignment"]), body_shapes=shapes, body_bytes=body,
                        model_sha=snapshot.get("model_sha"), weight_content_sha256=snapshot.get("weight_content_sha256"))
        if shard is not None:
            from prismaquant.replica_shards import replica, runtime_identity, shard_record
            import torch
            runtime = runtime_identity("cuda" if torch.cuda.is_available() else "cpu")
            return shard_record(dict(evidence=evidence, windows=count, runtime=runtime), replica(resident_reconciliation=rec), windows)
        return _evidence(evidence, [row for _, row in windows], rec)


def _evidence(evidence, windows, reconciliation):
    from prismaquant.pact_campaign_gold import completion_metrics

    return dict(evidence, metrics=completion_metrics(windows, student=True), resident_reconciliation=reconciliation)


def join_exl3(shards):
    """Build the evidence from the shards of all gate windows.

    ``replica_reconciliations`` keeps the device-local census of each replica with its ID, in window order.
    ``resident_reconciliation`` is the census of the replica that scored window 0.
    """
    from prismaquant.pact_campaign_io import require
    from prismaquant.replica_shards import join_shards, ordered_shards, shard_provenance

    require(shards, "no EXL3 shards")
    binding = shards[0]["binding"]
    windows = join_shards(range(binding["windows"]), binding, shards)
    require(isinstance(binding.get("runtime"), dict), "the EXL3 shards name no runtime")
    owners = [shard["replica"] for shard in ordered_shards(range(binding["windows"]), shards)]
    censuses = [owner["resident_reconciliation"] for owner in owners]
    require(all(census["ok"] is True for census in censuses), "a replica has an unreconciled resident census")
    e = _evidence(binding["evidence"], windows, censuses[0])
    if not e["variant"]:
        for census in censuses:
            _validate(dict(e, resident_reconciliation=census))
    return dict(e, shard_runtime=binding["runtime"], shards=shard_provenance(shards), replica_reconciliations=[
        dict(replica=owner["id"], **owner["resident_reconciliation"]) for owner in owners])


def stock_u(model, body, bpw, *, strategy=None):
    if strategy is None:
        from exllamav3.conversion.allocation import create_q_strategy as strategy
    rates, _ = strategy(model, None, model.config, bpw, 6, 4, 0, half_steps=True)
    return {k: rates[k] for k in body}


def size_gate(candidate, baseline, *, require_match):
    if any(type(n) is not int or n <= 0 for n in (candidate, baseline)):
        raise ValueError("invalid body byte count")
    if type(require_match) is not bool:
        raise ValueError("require_match must be a bool")
    delta = candidate - baseline
    matched = abs(delta) * 1000 <= baseline
    return dict(delta_bytes=delta, bytes_ok=delta <= 0 and (matched or not require_match), matched_within_0p1pct=matched)


def uniform_control(candidate, control):
    """Compare two release records. Only a byte match qualifies for the uniform-control slot.

    ``verdict["beat_control"]`` requires both strictly lower KL and ``bytes_ok`` (``delta_bytes <= 0``).
    """
    from prismaquant.pqx_spec import rate_to_q256
    from prismaquant.pact_campaign_io import require
    from prismaquant.shipcard_slots import compute_kl_ratio

    for arm in (candidate, control):
        _validate(arm)
    require(candidate["serve_fingerprint"] == control["serve_fingerprint"] and
            candidate["body_shapes"] == control["body_shapes"] and len(set(control["assignment"].values())) == 1 and
            candidate["weight_content_sha256"] != control["weight_content_sha256"], "wrong uniform control")
    a, b = candidate["body_bytes"], control["body_bytes"]
    gate = size_gate(a, b, require_match=False)
    match = dict(candidate_bits=8 * a, control_bits=8 * b,
                 varying_params=sum(i * o for i, o, _ in control["body_shapes"].values()),
                 max_relative_slack=[1, 1000], byte_matched=abs(a - b) * 1000 <= a, slack_bits=8 * (b - a))
    x, y = (arm["metrics"]["all_token_kl_mean"] for arm in (candidate, control))
    ratio, status, beat = compute_kl_ratio(x, y)
    return dict(schema="pqx.uniform_control.v1", delta_bytes=gate["delta_bytes"], bytes_ok=gate["bytes_ok"],
                control=dict(grid="mul1", q256=rate_to_q256(next(iter(control["assignment"].values()))), match=match),
                verdict=dict(measured=True, metric="kl_vs_bf16", candidate=x, control=y,
                             beat_control=bool(beat and gate["bytes_ok"]),
                             candidate_over_control=ratio, candidate_over_control_status=status))


def _validate_exl3_evidence(e):
    from prismaquant.digests import DIRECT_ASCII_STRICT as codec, is_sha256hex
    from prismaquant.pqx_spec import exl3_linear_bytes, validate_exl3_rate
    from prismaquant.pact_campaign_io import require

    try:
        require(e["schema"] == SCHEMA and e["variant"] is False and e["spec_decode_detected"] is False and
                all(type(e[k]) is str and e[k].strip() for k in ("git_commit", "model")) and
                type(e["load_arena"]) is int and e["load_arena"] in (0, 1) and
                type(e["expandable_segments"]) is bool and type(e["allocator_conf"]) is str and
                type(e["int8_prefill"]) is int and e["int8_prefill"] == 0 and e["teacher_dtype"] == "bfloat16" and
                e["exllamav3_version"] == EXPECTED_EXLLAMAV3_VERSION and
                e["serve_fingerprint"] == codec.sha256({k: e[k] for k in SCOPE}) and
                all(is_sha256hex(e[k]) for k in ("extension_sha256", "weight_content_sha256", "model_sha",
                                                 "gate_ids_sha256", "teacher_logits_sha256", "source_sha256")), "wrong EXL3 evidence")
        validate_exl3_rate(e["head_bits"])
        rates, shapes = e["assignment"], e["body_shapes"]
        require(isinstance(rates, dict) and rates and "lm_head" not in rates and isinstance(shapes, dict)
                and rates.keys() == shapes.keys(), "invalid EXL3 body")
        body = 0
        for leaf, shape in shapes.items():
            require(type(leaf) is str and leaf.strip() and isinstance(shape, list) and len(shape) == 3 and
                    all(type(n) is int and n > 0 for n in shape[:2]) and type(shape[2]) is bool, "invalid body shape")
            rate = validate_exl3_rate(rates[leaf])
            body += exl3_linear_bytes(*shape[:2], rate, has_bias=shape[2]).disk_bytes
        require(type(e["body_bytes"]) is int and e["body_bytes"] == body, "invalid EXL3 body bytes")

        r = e["resident_reconciliation"]
        parts = ("weight_cuda_bytes", "cache_cuda_bytes", "aux_cuda_bytes", "allocator_padding_bytes")
        counts = parts + ("memory_allocated_delta_bytes", "disk_tensor_bytes", "predicted_whole_model_bytes",
                          "unowned_blocks", "unexplained_cuda_bytes", "aligned_explained_cuda_bytes",
                          "weight_cpu_bytes", "unique_cuda_storages")
        cache, refused = r["cache_storage_bytes"], r["get_tensors_refused_modules"]
        require(all(type(r[k]) is int and r[k] >= 0 for k in counts) and r["ok"] is True and
                r["unowned_blocks"] == r["unexplained_cuda_bytes"] == 0 and r["weight_cuda_bytes"] > 0 and
                isinstance(cache, list) and all(type(n) is int and n > 0 for n in cache) and
                sum(cache) == r["cache_cuda_bytes"] and
                len(cache) + 1 + bool(r["aux_cuda_bytes"]) <= r["unique_cuda_storages"] and
                r["unique_cuda_storages"] * 512 <= r["memory_allocated_delta_bytes"] and
                isinstance(refused, dict) and all(type(k) is str and k.strip() and type(n) is int and n > 0
                                                  for k, n in refused.items()) and
                sum(r[k] for k in parts) == r["aligned_explained_cuda_bytes"] == r["memory_allocated_delta_bytes"] and
                r["memory_allocated_delta_bytes"] % 512 == 0 and r["disk_matches_spec_0b"] is True and
                r["disk_tensor_bytes"] == r["predicted_whole_model_bytes"] > body, "invalid reconciliation")

        m = e["metrics"]
        c, p = m["completion_token_count"], m["prompt_token_count"]
        weights, samples = m["completion_tokens_per_sample"], m["kl_per_sample"]
        prompt = m["prompt_kl_mean"]
        require(m["eval_mask_scope"] == "completion" and m["kl_tail_domain"] == "sequence" and
                isinstance(weights, list) and isinstance(samples, list) and type(m["scored_window_count"]) is int and
                all(type(n) is int and n >= 0 for n in [c, p, *weights]) and sum(weights) == c > 0 and
                len(samples) == m["scored_window_count"] == sum(map(bool, weights)) >= 2 and
                (p or prompt is None) and all(type(n) in (int, float) and isfinite(n) and n >= 0 for n in
                    [*samples, m["kl_mean"], m["kl_max"], m["all_token_kl_mean"], prompt if p else 0]) and
                max(samples) == m["kl_max"] and
                isclose(fsum(n * x for n, x in zip(filter(bool, weights), samples)), c * m["kl_mean"]) and
                isclose((c + p) * m["all_token_kl_mean"], c * m["kl_mean"] + (p * prompt if p else 0)), "invalid KL")
    except (KeyError, TypeError, AttributeError, OverflowError) as error:
        raise ValueError(f"malformed EXL3 evidence: {error}") from error


_runtime, _load, _validate = _exl3_runtime, _load_and_reconcile, _validate_exl3_evidence


def validate_shipcard(record_path, *, snapshot, expected_sha256, model_dir):
    from prismaquant.pact_campaign_io import read_pin, require
    from prismaquant.shipcard import GOLD_PRODUCER_RECORD_SCHEMA, verify_gold_producer_record
    from prismaquant.shipcard_slots import make_gold_record

    try:
        path = Path(record_path)
        e = read_pin(path.parent, dict(path=path.name, sha256=expected_sha256))
        _validate(e)
        m = e["metrics"]
        payload = dict(kl_mean=m["all_token_kl_mean"], n_positions=m["completion_token_count"] + m["prompt_token_count"],
                       score_positions="all", teacher_payload_sha256=e["teacher_logits_sha256"],
                       **{k: e[k] for k in ("model", "model_sha", "weight_content_sha256", "git_commit",
                                            "serve_fingerprint", "spec_decode_detected")})
        draft = make_gold_record(payload, slot="gold.kl", model_sha=snapshot["model_sha"], record_path=record_path,
                                 checkpoint_snapshot=snapshot, tool="exl3_eval")
        require(draft.structurally_valid and not draft.problems, f"invalid gold.kl record {draft.problems}")
        record = dict(draft.record, measurement_schema=GOLD_PRODUCER_RECORD_SCHEMA, evidence_sha256=expected_sha256)
        problems = verify_gold_producer_record(record, slot="gold.kl", model_dir=model_dir, checkpoint_snapshot=snapshot)
        require(not problems, f"invalid producer record {problems}")
        return record
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"malformed EXL3 record: {error}") from error
