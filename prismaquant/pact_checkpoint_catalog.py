"""Select and materialize checkpoints from a PACT Hugging Face catalog."""

from __future__ import annotations

from bisect import bisect_right
from collections import namedtuple

from .contract_checks import Contract, exact_json_equals, strict_json_loads
from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from .model_structure_metadata import checkpoint_capabilities
from .pact_campaign_roles import (
    EDITIONS, EMBEDDING_OWNERS, MTP_COUNTS, OPTIONAL_HEADS as HEADS, is_weight_only_embedding_format,
    qwen4_mtp_shares_vocab, resolve_platform_tier, tessera_supports_qwen4_mtp_wires, tie_word_embeddings_flags,
    requires_mtp_wire_lookup, tier_admits,
)
from .pact_embedding import HOST_BF16_FORMAT, UMA_HOST_REFUSAL, embedding_owners, is_mcw1_format, is_raw_embedding_format
from .pact_platform_tiers import device_platform, format_operator, is_unified_memory_platform, operator_problem, platform_contract

GB = 10**9
INDEX = "manifests/index.json"
SENSITIVITY = "sensitivity.json"
SERVING = "manifests/serving.json"
CONFIG = "config.json"
WEIGHT_INDEX = "model.safetensors.index.json"
MANIFEST = "tessera_serving_manifest.json"
LOADER_FILES = (CONFIG, WEIGHT_INDEX, MANIFEST)
REVISION_README = "README" + ".md"
LICENSE_FILE = "LICENSE"
SHIPCARD = "shipcard.json"
WEIGHT_CONTENT = "weight_content_manifest.json"
UPLOAD_PLAN = "upload-plan.json"
SNAPSHOT_PREFIX = ".prismaquant-publish-snapshot-"
MTP_HEAD_ERROR = "The pinned MTP draft loader needs passthrough lm_head.weight or tied embeddings. Tessera wire heads need draft-loader support."
HF_ENGINE_ARGS = ("--tokenizer-mode", "hf")
DISK_ENGINE_ARGS = ("--engram-config", '{"disk_offload":true}')
TEXT_ENGINE_ARGS = ("--language-model-only",)
CUDAGRAPH_SAFE_ENV = {"VLLM_USE_BREAKABLE_CUDAGRAPH": "0"}
_RESERVED_SERVING_ENV = frozenset({"TESSERA_SERVE_MODE"})
_PEAK_MEMORY_FIELDS = ("peak_gpu_bytes", "peak_gpu_reserved_bytes", "peak_host_bytes", "peak_uma_bytes")
_PEAK_DEVICE_FIELDS = ("peak_gpu_bytes", "peak_gpu_reserved_bytes", "peak_uma_bytes")
_PEAK_RECEIPT_KEYS = frozenset((*_PEAK_MEMORY_FIELDS, "receipt_sha256", "enforce_eager"))
CHECK = Contract()
require = CHECK.require
_FILE_CHARACTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.@+-"
_HEX_CHARACTERS = "0123456789abcdef"
SCHEMA = "prismaquant.pact_checkpoint_catalog"
INDEX_SCHEMA = f"{SCHEMA}.index.v2"
SENSITIVITY_SCHEMA = f"{SCHEMA}.sensitivity.v2"
CARD_WINDOWS = (
    (10, "7", "9", ".5"), (12, "8.5", "11", ".5"), (16, "11", "14.5", ".5"),
    (20, "14", "18", ".5"), (24, "17", "21.5", ".5"), (32, "22.5", "29", ".5"),
    (40, "28", "36", "1"), (48, "33.5", "43", "1"), (64, "45", "57.5", "1"),
    (72, "50.5", "65", "2"), (80, "56", "72", "2"), (96, "67", "86.5", "2"),
    (128, "90", "115", "4"), (141, "99", "127", "4"), (192, "134", "173", "4"),
)


def flat_filename(name):
    return name[:1].isalnum() and not name.strip(_FILE_CHARACTERS)


def gb_bytes(value):
    digits = value.replace(".", "", 1) if isinstance(value, str) else ""
    if digits.isascii() and digits.isdecimal():
        whole, _, fraction = value.partition(".")
        require(not fraction[9:].rstrip("0"), "GB must represent a nonnegative whole byte count")
        return int(whole or "0") * GB + int(fraction[:9].ljust(9, "0"))
    from decimal import Decimal, InvalidOperation

    try:
        numerator, denominator = Decimal(value).as_integer_ratio()
    except (InvalidOperation, OverflowError, TypeError, ValueError) as exc:
        raise ValueError("GB must be a finite decimal") from exc
    size, remainder = divmod(numerator * GB, denominator)
    require(size >= 0 and remainder == 0, "GB must represent a nonnegative whole byte count")
    return size


def encode_choices(indices, width):
    from .catalog_rs import rs_encode_choices
    return rs_encode_choices(indices, width)


def encode_block_menus(blocks, shards):
    formats = sorted({fmt for menu in blocks.values() for fmt in menu})
    by_format = {fmt: i for i, fmt in enumerate(formats)}
    by_shard = {shard: i for i, shard in enumerate(sorted(shards))}
    return dict(formats=formats, blocks={
        block: [[by_format[fmt], by_shard[name], wire, resident, loss]
                for fmt, (name, wire, resident, loss) in sorted(menu.items())]
        for block, menu in blocks.items()
    })


def _checked_json(raw, digest, schema):
    if digest is not None or schema in ("sensitivity", "serving"):
        require(bytes_sha256hex(raw) == CHECK.sha256(digest, where=schema), f"{schema}: SHA-256 differs")
    doc = strict_json_loads(raw, duplicate=lambda key: ValueError(f"duplicate field {key}"),
                            constant=lambda value: ValueError(f"invalid number {value}"))
    expected = {"index": INDEX_SCHEMA, "sensitivity": SENSITIVITY_SCHEMA}.get(schema, f"{SCHEMA}.{schema}.v1")
    require(isinstance(doc, dict) and doc.get("schema") == expected, f"invalid {schema} schema")
    return doc


def verify_revision_trees(output, *, spec=None, shipcard=None, freeze_revision=None, stored_blobs=None):
    """Compare the plan to local files or to the publisher's frozen bytes."""
    from stat import S_ISREG

    plan = output / UPLOAD_PLAN
    require(not plan.is_symlink() and plan.is_file(), "upload-plan.json must be a regular file")
    receipt = _checked_json(plan.read_bytes(), None, "upload")
    revisions = receipt["revisions"]
    require({"main", "catalog"} <= revisions.keys(), "upload plan requires main and catalog revisions")
    for name, files in revisions.items():
        required = {INDEX, SENSITIVITY, SERVING} if name == "catalog" else set(LOADER_FILES)
        if name == "main":
            required.update((REVISION_README, INDEX, SENSITIVITY))
        require(required <= files.keys(), f"missing required files in revision {name}")
    roster = {p.name for p in output.iterdir()
              if not (p.name.startswith(SNAPSHOT_PREFIX) and not p.is_symlink() and p.is_dir())}
    require(roster == revisions.keys() | {UPLOAD_PLAN}, "revision roster differs")
    digests = {}
    unique_inodes = {}
    verified_paths = []
    roots, frozen = {}, {}
    for name, files in revisions.items():
        require(flat_filename(name), "invalid revision name")
        root = roots[name] = output / name
        require(root.is_dir() and not root.is_symlink(), f"invalid revision tree at {name}")
        paths = {}
        for path in root.rglob("*"):
            require(not path.is_symlink(), f"symlink in revision {name} at {path.name}")
            if not path.is_dir():
                paths[path.relative_to(root).as_posix()] = path
        require(paths.keys() == files.keys(), f"file roster differs in revision {name}")
        if freeze_revision is not None:
            roots[name], observed, frozen[name] = freeze_revision(root, files)
            require(observed == files, f"frozen files differ from upload plan in revision {name}")
            continue
        for filename, path in paths.items():
            stat = path.stat()
            record = files[filename]
            require(S_ISREG(stat.st_mode) and stat.st_size == record["bytes"], f"file identity differs for {path}")
            inode = stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
            if inode not in unique_inodes:
                unique_inodes[inode] = str(path)
            verified_paths.append((path, inode, record["sha256"]))
    if unique_inodes:
        from .catalog_rs import rs_hash_files_parallel
        entries = [(path, dev, ino, size) for (dev, ino, size, _, _), path in unique_inodes.items()]
        digests = dict(zip(unique_inodes, rs_hash_files_parallel(entries), strict=True))
    for path, inode, expected_sha in verified_paths:
        st = path.lstat()
        require(
            S_ISREG(st.st_mode)
            and (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns) == inode,
            f"file identity differs for {path}",
        )
        require(digests[inode] == expected_sha, f"file identity differs for {path}")
    _verify_catalog_revisions(roots, frozen, revisions, spec, receipt.get("reuse"), shipcard, stored_blobs)
    return revisions


def _mtp_fields(config):
    text = config.get("text_config", config)
    configs = (config, text) if text is not config else (config,)
    counts = [(obj, key) for obj in configs for key in MTP_COUNTS if key in obj]
    nested = [obj["mtp"] for obj in configs if "mtp" in obj]
    for obj in nested:
        require(isinstance(obj, dict) and "num_hidden_layers" in obj, "invalid MTP layer config")
        counts.append((obj, "num_hidden_layers"))
    values = {CHECK.integer(obj[key], where=key, minimum=0) for obj, key in counts}
    require(len(values) <= 1, "MTP config layer counts disagree")
    return counts, nested, bool(values - {0})


def available_heads(config):
    if "vision_config" in config:
        require(isinstance(config["vision_config"], dict) and config["vision_config"], "invalid vision_config")
    return "vision_config" in config, _mtp_fields(config)[2]


def _mtp_engine_args(tokens):
    CHECK.integer(tokens, where="mtp_speculative_tokens", minimum=1)
    return ("--speculative-config", codec.text(dict(method="mtp", num_speculative_tokens=tokens)))


MTP_ENGINE_ARGS = _mtp_engine_args(1)


def required_engine_args(config, vision, mtp=False):
    architectures = set(config["architectures"])
    spec = checkpoint_capabilities(config)
    # A wrapper can use a different native tokenizer config. The loader follows its architecture.
    loader = checkpoint_capabilities({"architectures": config["architectures"]}).serving
    wrapper = bool(architectures) and architectures <= set(loader.vision_architectures)
    serving = loader if wrapper else spec.serving
    speculative = _mtp_engine_args(serving.mtp_speculative_tokens) if mtp else ()
    if wrapper or "vision_config" in config:
        require(available_heads(config)[0], "vision architecture has no vision_config")
        require(vision or architectures and serving.text_only_engine_args is not None
                and (wrapper or not serving.vision_architectures),
                "text-only loading has no verified engine argument for this vision architecture")
        return speculative if vision else serving.text_only_engine_args + speculative
    require(architectures and all(name.endswith("ForCausalLM") for name in architectures),
            "checkpoint architecture has no verified text-only loader")
    return speculative


def _launch_requirements(config, ple, backend, published):
    serving = checkpoint_capabilities(config).serving
    cuda_ple = bool(ple["shards"]) and backend == "cuda"
    return serving.require_tokenizer_mode_hf, cuda_ple, cuda_ple and (serving.require_engram_disk_offload_on_cuda or published)


def launch_args(spec, config, ple, backend):
    """Resolve loader requirements from the pinned asset paths before flattening them."""
    from pathlib import Path

    compat = any("tokenizer-compat" in Path(ref["path"]).parts for ref in spec["assets"].values())
    hf, cuda_ple, required = _launch_requirements(config, ple, backend, "repo_id" in spec)
    mode = spec.get("tokenizer_mode", "hf" if compat or hf else "auto")
    require(mode in ("auto", "hf") and (not (compat or hf) or mode == "hf"),
            "The profile or compatibility assets require --tokenizer-mode hf")
    disk = spec.get("engram_disk_offload", required)
    require(type(disk) is bool and (not disk or cuda_ple), "Engram disk offload requires CUDA and PLE shards")
    require(not required or disk, "CUDA PLE launch requires Engram disk offload")
    return (HF_ENGINE_ARGS if mode == "hf" else ()) + (DISK_ENGINE_ARGS if disk else ())


def engine_options(plan):
    """Keep the measured context, cache and backend options. Head selection owns the other flags."""
    mapping = CHECK.mapping(plan, where="engine_options")
    return {key: mapping[key] for key in ("max_model_len", "max_num_seqs", "max_num_batched_tokens",
                                          "gpu_memory_utilization", "kv_cache_memory_bytes", "moe_backend",
                                          "load_format", "safetensors_load_strategy", "compilation_config")
            if key in mapping}


def option_args(options):
    ordered = engine_options(options)
    require(options == ordered, "unknown catalog engine option")
    args = []
    for key, value in ordered.items():
        if key in ("moe_backend", "load_format", "safetensors_load_strategy"):
            require(isinstance(value, str) and flat_filename(value), f"invalid {key}")
        elif key == "gpu_memory_utilization":
            require(type(value) in (float, int) and 0 < value <= 1, f"invalid {key}")
        elif key == "compilation_config":
            require(isinstance(value, dict) and bool(value), f"invalid {key}")
            args.extend(("--compilation-config", codec.text(value)))
            continue
        else:
            CHECK.integer(value, where=key, minimum=1)
        args.extend(("--" + key.replace("_", "-"), str(value)))
    return tuple(args)


def merge_engine_options(plan_engine_options, spec):
    """Merge pinned plan engine options with optional package spec options, rejecting conflicts."""
    pinned = CHECK.mapping(plan_engine_options, where="engine_options")
    if "engine_options" not in spec:
        return dict(pinned)
    extra = CHECK.mapping(spec["engine_options"], where="spec.engine_options")
    require(extra.keys() <= set(engine_options(extra)) | {"enforce_eager"}, "unknown spec engine option")
    require(all(k not in pinned or exact_json_equals(pinned[k], v) for k, v in extra.items()),
            "spec engine_options differs from the plan")
    return dict(pinned) | dict(extra)


def _is_env_name(name):
    return (type(name) is str and bool(name) and name.isascii()
            and (name[0].isupper() or name[0] == "_")
            and all(ch.isupper() or ch.isdigit() or ch == "_" for ch in name))


def serving_env(env):
    """Validate and sort environment overrides emitted before ``vllm serve``."""
    mapping = CHECK.mapping(env, where="serving_env")
    for key in mapping:
        require(_is_env_name(key), f"invalid serving_env name {key!r}")
        require(key not in _RESERVED_SERVING_ENV, f"serving_env cannot override {key}")
    result = {}
    for key in sorted(mapping):
        text = CHECK.string(mapping[key], where=f"serving_env[{key}]")
        require("\x7f" not in text, f"serving_env[{key}] contains control characters")
        result[key] = text
    return result


def default_enforce_eager(env, options=None):
    """Return True unless CUDA-graph-safe env options or ``compilation_config`` opt into graphs."""
    opts = options or {}
    return not ("compilation_config" in opts or any(env.get(k) == v for k, v in CUDAGRAPH_SAFE_ENV.items()))


def serving_launch(spec, plan_engine_options=None):
    """Resolve validated ``(serving_env, enforce_eager)`` from spec and plan engine options."""
    env = serving_env(spec["serving_env"]) if "serving_env" in spec else {}
    opts = CHECK.mapping(plan_engine_options if plan_engine_options is not None else {}, where="engine_options")
    plan_eager = opts["enforce_eager"] if "enforce_eager" in opts else None
    spec_eager = spec["enforce_eager"] if "enforce_eager" in spec else None
    if "enforce_eager" in opts:
        require(type(plan_eager) is bool, "engine_options.enforce_eager must be a boolean")
    if "enforce_eager" in spec:
        require(type(spec_eager) is bool, "enforce_eager must be a boolean")
    if plan_eager is not None and spec_eager is not None:
        require(plan_eager is spec_eager, "enforce_eager differs from engine_options")
    eager = spec_eager if spec_eager is not None else (
        plan_eager if plan_eager is not None else default_enforce_eager(env, opts))
    require(not (eager and "compilation_config" in opts), "enforce_eager=True conflicts with compilation_config")
    return env, eager


def serve_command(model, args, revision=None, *, tp_size=1, ep_size=1, env=None, enforce_eager=True, **dimensions):
    from shlex import join, quote
    from .pact_checkpoint_files import parallel_rank_count

    parallel_rank_count(dict(tp_size=tp_size, ep_size=ep_size, **dimensions))
    require(type(enforce_eager) is bool, "enforce_eager must be a boolean")
    extra_env = serving_env(env) if env is not None else {}
    arg_list = list(args)
    has_compilation = any(arg == "--compilation-config" or arg.startswith("--compilation-config=") for arg in arg_list)
    require(not (enforce_eager and ("--no-enforce-eager" in arg_list or has_compilation))
            and not (not enforce_eager and "--enforce-eager" in arg_list),
            "serve_command eager flag conflicts with engine args")
    prefix = ["TESSERA_SERVE_MODE=resident", *(f"{key}={quote(value)}" for key, value in extra_env.items())]
    target = [model] if revision is None else [model, "--revision", revision]
    eager_flag = ["--enforce-eager"] if enforce_eager and "--enforce-eager" not in arg_list else []
    return " ".join(prefix) + " " + join([
        "vllm", "serve", *target, "--dtype", "bfloat16", "--tensor-parallel-size", str(tp_size),
        *(["--enable-expert-parallel"] if ep_size > 1 else []), *eager_flag, *arg_list])


def _pick_peak_bytes(row, keys, *, where):
    found = {}
    for key in keys:
        if key in row and row[key] is not None:
            found[key] = CHECK.integer(row[key], where=f"{where}.{key}", minimum=1)
    values = set(found.values())
    require(len(values) <= 1, f"{where}: conflicting {', '.join(sorted(found))}")
    return next(iter(values), None)


def _checked_memory_record(raw, *, where):
    rec = CHECK.mapping(raw, where=where)
    require(all(type(k) is str for k in rec) and rec.keys() <= _PEAK_RECEIPT_KEYS, f"invalid {where} fields")
    require(type(rec.get("enforce_eager")) is bool, f"{where}.enforce_eager must be a boolean")
    cleaned = {
        "receipt_sha256": CHECK.sha256(rec.get("receipt_sha256"), where=f"{where}.receipt_sha256"),
        "enforce_eager": rec["enforce_eager"],
    }
    for key in _PEAK_MEMORY_FIELDS:
        if key in rec:
            cleaned[key] = CHECK.integer(rec[key], where=f"{where}.{key}", minimum=1)
    require(any(key in cleaned for key in _PEAK_MEMORY_FIELDS),
            f"{where}: memory receipt has no peak memory measurement")
    if "peak_gpu_bytes" in cleaned and "peak_gpu_reserved_bytes" in cleaned:
        require(cleaned["peak_gpu_reserved_bytes"] >= cleaned["peak_gpu_bytes"],
                f"{where}: peak GPU reserved bytes below allocated bytes")
    return cleaned


def _checked_memory_receipts(raw):
    mapping = CHECK.mapping(raw, where="memory_receipts")
    for key in mapping:
        require(type(key) is str and flat_filename(key), f"invalid memory_receipts tier {key!r}")
    return {key: _checked_memory_record(mapping[key], where=f"memory_receipts[{key}]") for key in sorted(mapping)}


def parse_memory_receipt(raw, choice, *, eager, where, sha256):
    """Extract exact integer peak memory bytes from a passing serving or benchmark receipt."""
    row = CHECK.mapping(raw, where=where)
    require(type(eager) is bool, "enforce_eager must be a boolean")
    require("verdict" in row or "passed" in row,
            f"{where}: memory receipt must declare verdict='pass' or passed=true")
    if "verdict" in row:
        require(row["verdict"] == "pass", f"{where}: memory receipt verdict is not pass")
    if "passed" in row:
        require(row["passed"] is True, f"{where}: memory receipt did not pass")
    if "fallback_dispatches" in row:
        require(CHECK.integer(row["fallback_dispatches"], where=f"{where}.fallback_dispatches", minimum=0) == 0,
                f"{where}: memory receipt recorded fallback dispatches")
    if "resident_delta_bytes" in row:
        require(CHECK.integer(row["resident_delta_bytes"], where=f"{where}.resident_delta_bytes", minimum=0) == 0,
                f"{where}: memory receipt resident_delta_bytes must be zero")
    resident_keys = [key for key in ("resident_model_bytes", "live_resident_bytes", "expected_resident_bytes") if key in row]
    require(bool(resident_keys),
            f"{where}: memory receipt must declare resident_model_bytes, live_resident_bytes or expected_resident_bytes")
    for key in resident_keys:
        require(CHECK.integer(row[key], where=f"{where}.{key}", minimum=0) == choice.resident_bytes,
                f"{where}: memory receipt {key} differs from tier resident bytes")
    for key, expected in (("vision", choice.vision), ("mtp", choice.mtp), ("enforce_eager", eager)):
        require(key in row, f"{where}: memory receipt missing {key}")
        require(row[key] is expected, f"{where}: memory receipt {key} differs from tier")
    record = {
        "receipt_sha256": CHECK.sha256(sha256, where=f"{where}.sha256"),
        "enforce_eager": eager,
    }
    for field, aliases in (
        ("peak_gpu_bytes", ("peak_gpu_bytes", "peak_torch_allocated_bytes")),
        ("peak_gpu_reserved_bytes", ("peak_gpu_reserved_bytes", "peak_torch_reserved_bytes")),
        ("peak_host_bytes", ("peak_host_bytes", "peak_ram_bytes")),
        ("peak_uma_bytes", ("peak_uma_bytes",)),
    ):
        value = _pick_peak_bytes(row, aliases, where=where)
        if value is not None:
            record[field] = value
    cleaned = _checked_memory_record(record, where=where)
    for key in _PEAK_DEVICE_FIELDS:
        if key in cleaned:
            require(cleaned[key] >= choice.resident_bytes, f"{where}: {key} below tier resident bytes")
    return cleaned


def load_memory_receipts(spec, base, choices, *, flagship, eager):
    """Read and validate SHA-256-pinned memory receipts from a package spec."""
    if "memory_receipts" not in spec:
        return {}
    from .pact_campaign_io import read_pin

    mapping = CHECK.mapping(spec["memory_receipts"], where="memory_receipts")
    for key in mapping:
        require(type(key) is str and flat_filename(key), f"invalid memory_receipts tier {key!r}")
    receipts = {}
    for key in sorted(mapping):
        ref = CHECK.mapping(mapping[key], where=f"memory_receipts[{key}]")
        digest = CHECK.sha256(ref.get("sha256"), where=f"memory_receipts[{key}].sha256")
        tier = flagship if key == "main" else key
        require(tier not in receipts, f"duplicate memory receipt for tier {tier}")
        require(tier in choices, f"memory receipt names an unknown catalog tier {key!r}")
        row = read_pin(base, ref)
        receipts[tier] = parse_memory_receipt(row, choices[tier], eager=eager, where=f"memory_receipts[{key}]", sha256=digest)
    return dict(sorted(receipts.items()))


def _expected_peak_fields(record):
    rec = record or {}
    fields = {key: rec.get(key) for key in ("peak_host_bytes", "peak_gpu_bytes", "peak_uma_bytes")}
    if "peak_gpu_reserved_bytes" in rec:
        fields["peak_gpu_reserved_bytes"] = rec["peak_gpu_reserved_bytes"]
    return fields


def apply_peak_memory(target, record):
    """Copy validated peak memory bytes (or None when unmeasured) onto a tier or describe dict."""
    target.update(_expected_peak_fields(record))
    if not record or "peak_gpu_reserved_bytes" not in record:
        target.pop("peak_gpu_reserved_bytes", None)
    return target


def _format_bytes(size):
    return f"{size} B ({size / (1 << 30):.3f} GiB)"


def _peak_memory_text(info):
    gpu = info.get("peak_gpu_bytes")
    gpu_res = info.get("peak_gpu_reserved_bytes")
    host = info.get("peak_host_bytes")
    uma = info.get("peak_uma_bytes")
    parts = []
    if gpu is not None and gpu_res is not None:
        parts.append(f"GPU {_format_bytes(gpu)} allocated")
        parts.append(f"GPU {_format_bytes(gpu_res)} reserved")
    elif gpu is not None:
        parts.append(f"GPU {_format_bytes(gpu)}")
    elif gpu_res is not None:
        parts.append(f"GPU reserved {_format_bytes(gpu_res)}")
    if host is not None:
        parts.append(f"host RAM {_format_bytes(host)}")
    if uma is not None:
        parts.append(f"UMA {_format_bytes(uma)}")
    if not parts:
        return None
    unmeasured = []
    if uma is None:
        if host is None:
            unmeasured.append("host RAM")
        if gpu is None and gpu_res is None:
            unmeasured.append("GPU memory")
    suffix = (f" Peak {' and '.join(unmeasured)} {'is' if len(unmeasured) == 1 else 'are'} unmeasured."
              if unmeasured else "")
    return f"Measured peak memory: {'; '.join(parts)}.{suffix}"


def _pinned_platform_contract():
    """Return the installed platform contract only when it is the exact pinned Tessera runtime."""
    from .tessera_serving_runtime_pin import load_tessera_serving_runtime_pin, require_exact_tessera_runtime_pin

    contract = platform_contract()
    require_exact_tessera_runtime_pin(load_tessera_serving_runtime_pin(), installed_contract_sha256=bytes_sha256hex(contract[0]))
    return contract


def _card_image(index):
    from ipaddress import ip_address
    import re
    from urllib.parse import urlsplit

    priced = CHECK.string(index["serving_image"], where="serving_image")
    image = CHECK.string(index.get("public_serving_image", priced), where="public_serving_image")
    ref, _, digest = image.partition("@")
    require(re.fullmatch(r"sha256:[0-9a-f]{64}", digest) and priced.partition("@")[2] == digest,
            "public_serving_image must match the priced serving_image digest")
    parsed = urlsplit("//" + ref)
    host = (parsed.hostname or "").removesuffix(".")
    require(re.fullmatch(r"(?:[a-zA-Z0-9.-]+|\[[0-9A-Fa-f:.]+\])(?::[0-9]+)?/[a-zA-Z0-9_./:-]+", ref)
            and parsed.port != 0, "public_serving_image needs a registry and image path")
    try:
        address = ip_address(host)
    except ValueError:
        public = ("." in host and not ("." + host).endswith((".localhost", ".local", ".lan", ".internal", ".home.arpa", ".localdomain"))
                  and host.split(".")[-1].isalpha() and all(host.split(".")))
    else:
        public = address.is_global and not address.is_multicast
    require(public, "Set public_serving_image to a public registry with the same digest")
    return image


def publication_fields(spec, priced, plan, config):
    from pathlib import Path
    from .pact_campaign_io import priced_serving_image

    if "repo_id" not in spec:
        return {}
    model = CHECK.string(spec.get("base_model", config.get("_name_or_path") or plan["model"]), where="base_model")
    fields = dict(repo_id=spec["repo_id"], serving_image=priced_serving_image(priced),
                  base_model=model if model.count("/") == 1 and not model.startswith("/") else Path(model).name)
    if "public_serving_image" in spec:
        fields["public_serving_image"] = spec["public_serving_image"]
    _card_image(fields)
    return fields


def _has_dedicated_mtp_embedding(tensors):
    for name in tensors:
        bare = name.removeprefix("model.language_model.").removeprefix("language_model.")
        if bare.startswith(("mtp.embed_tokens.", "model.mtp.embed_tokens.")):
            return True
    return False


def mtp_head_error(config, tensors):
    tied = any(tie_word_embeddings_flags(config))
    shares_vocab = qwen4_mtp_shares_vocab(config)
    head = checkpoint_capabilities(config).lm_head_name or "lm_head"
    has_tessera_head = any(name.endswith((".wire_bytes", ".wire")) and
                           ("." + name.rsplit(".", 1)[0]).endswith("." + head) for name in tensors)
    has_bf16_head = head + ".weight" in tensors
    embeddings = embedding_owners(config)
    if shares_vocab:
        if _has_dedicated_mtp_embedding(tensors):
            return "Qwen4 MTP shared vocabulary refuses dedicated draft embedding tensors."
        if has_tessera_head and has_bf16_head:
            return "MTP checkpoint declares both passthrough and Tessera lm_head tensors."
        if not (has_bf16_head or has_tessera_head):
            return MTP_HEAD_ERROR
        if not any(owner + suffix in tensors for owner in embeddings for suffix in (".weight", ".wire_bytes")):
            return "Qwen4 MTP shared vocabulary requires target embed_tokens weights or Tessera wire."
        return None
    if has_tessera_head:
        return MTP_HEAD_ERROR
    if tied and not any(owner + ".weight" in tensors for owner in embeddings):
        return "The pinned MTP draft loader needs passthrough tied embeddings."
    if not tied and not has_bf16_head:
        return MTP_HEAD_ERROR
    return None


def component_config(config, *, vision, mtp):
    """Retain the loader architecture and set the MTP layer count."""
    from copy import deepcopy

    has_vision, has_mtp = available_heads(config)
    require(not vision or has_vision, "vision shards and vision_config disagree")
    require(not mtp or has_mtp, "MTP shards and config layer counts disagree")
    result = deepcopy(config)
    result.pop("language_model_only", None)
    require(result.get("speculative_config") is None, "speculative settings belong to the serving command")
    if not mtp:
        counts, nested, _ = _mtp_fields(result)
        for obj, key in counts:
            obj[key] = 0
        for obj in nested:
            if "layer_types" in obj:
                obj["layer_types"] = []
    return result


CheckpointChoice = namedtuple("CheckpointChoice", (
    "edition", "formats", "shards", "resident_bytes", "loss_ticks", "wire_bytes",
    "budget_bytes", "kv_reserve_bytes", "vision", "mtp", "required_engine_args",
))


class CheckpointCatalog:
    """Check a pinned catalog and find an exact budget optimum."""

    def __init__(self, index_raw, sensitivity_raw, *, index_sha256=None):
        from .pact_checkpoint_files import parallel_rank_count

        self.index = _checked_json(index_raw, index_sha256, "index")
        CHECK.sha256(self.index.get("serving_sha256"), where="serving")
        self.table = _checked_json(sensitivity_raw, self.index["sensitivity_sha256"], "sensitivity")
        self.shards = self.table["shards"]
        blocks = self.table["blocks"]
        formats, names = self.table["formats"], sorted(self.shards)
        self.mixed_formats = CHECK.mapping(self.table["mixed_formats"], where="mixed block formats")
        role_formats = {fmt: self.mixed_formats.get(fmt, fmt) for fmt in formats}
        require(formats == sorted(role_formats), "invalid catalog format roster")
        require(self.mixed_formats.keys() <= role_formats.keys(), "unowned mixed block formats")
        require(all(len(fmt) == 64 for fmt in self.mixed_formats)
                and not "".join(self.mixed_formats).strip(_HEX_CHARACTERS), "invalid mixed block choice digest")
        require(all(isinstance(role, str) for role in role_formats.values()), "unknown catalog format")
        representatives = set(role_formats.values())
        require(not any(map(is_mcw1_format, self.mixed_formats.values())), "an MCW1 body has no mixed block")
        self.allowed = {}
        for edition in EDITIONS:
            admitted = {role for role in representatives
                        if tier_admits(edition, role, fixed=is_raw_embedding_format(role) or is_mcw1_format(role))}
            self.allowed[edition] = {fmt for fmt, role in role_formats.items() if role in admitted}
        require(self.allowed["blackwell"] == role_formats.keys(), "unknown catalog format")
        self.formats, self.names = formats, names
        self.menus = tuple(blocks[block] for block in sorted(blocks))
        self.choice_width = self.table["choice_width"]
        self.components = self.table["components"]
        self.parallelism = CHECK.mapping(self.index.get("parallelism", {"tp_size": 1}), where="parallelism")
        parallel_rank_count(self.parallelism)
        self.fixed_formats = CHECK.mapping(self.table.get("fixed_formats"), where="fixed frame formats")
        self.text_engine_args = tuple(self.index["text_only_engine_args"])
        self.mtp_engine_args = _mtp_engine_args(self.index.get("mtp_speculative_tokens", 1))
        if "repo_id" in self.index:
            import re

            CHECK.string(self.index["repo_id"], where="repo_id", pattern=re.compile(r"rdtand/[A-Za-z0-9][A-Za-z0-9._-]*"))
            require("common_engine_args" in self.index, "published catalog requires common_engine_args")
        self.common_args = tuple(self.index.get("common_engine_args", ()))
        require(self.text_engine_args in ((), TEXT_ENGINE_ARGS)
                and self.common_args in ((), HF_ENGINE_ARGS, DISK_ENGINE_ARGS, HF_ENGINE_ARGS + DISK_ENGINE_ARGS),
                "invalid catalog engine arguments")
        self.common_args += option_args(self.index.get("engine_options", {}))
        self.serving_env, self.enforce_eager = serving_launch(self.index, self.index.get("engine_options"))
        require(self.components.keys() == {"base", "ple", *HEADS}, "invalid component roster")
        base_shards = set(self.components["base"]["shards"])
        mtp_shards = set(self.components["mtp"]["shards"])
        require(self.fixed_formats.keys() <= base_shards | mtp_shards, "a16 excludes a fixed frame format")
        for shard, fmt in self.fixed_formats.items():
            if shard in base_shards and shard.startswith("embed-tokens-"):
                require(is_weight_only_embedding_format(fmt),
                        f"invalid embedding fixed frame format {fmt}")
            else:  # an MCW1 body is an input embedding only (WIRE.md D6)
                require(not is_mcw1_format(fmt), f"{fmt} is an input embedding format only")
                require(tier_admits("blackwell" if shard in mtp_shards else "a16", fmt, fixed=True),
                        f"unknown fixed frame format {fmt}" if shard in mtp_shards else "a16 excludes a fixed frame format")
        shared_vocab = self.components["mtp"].get("shared_vocab", False)
        require(type(shared_vocab) is bool and not (shared_vocab and self.components["mtp"]["refusal"]),
                "invalid MTP shared_vocab flag")
        require(blocks and self.table["frontiers"].keys() == set(EDITIONS), "invalid edition or block roster")
        require(type(self.choice_width) is int
                and self.choice_width == max(1, (max(map(len, self.menus)) - 1).bit_length()) <= 16,
                "invalid frontier choice width")
        require(type(self.table["loss_scale"]) is int and self.table["loss_scale"] > 0, "invalid loss scale")
        require(0 < self.table["quantizable_params"] <= self.table["total_unique_params"], "invalid model counts")
        refs = []
        self.optional_residency = {}
        for name, record in self.components.items():
            refs.extend(record["shards"])
            resident = record["resident_bytes"]
            if name == "mtp" and record["refusal"]:
                require(resident is None and record["shards"] and "resident_receipt_sha256" not in record,
                        "refused MTP must have no resident price")
            else:
                CHECK.integer(resident, where="component resident bytes", minimum=0)
                if name in HEADS and record["shards"]:
                    require(resident > 0, f"{name} shards require positive resident bytes")
                    digest = CHECK.sha256(record.get("resident_receipt_sha256"), where=f"{name} residency receipt")
                    self.optional_residency[name] = dict(bytes=resident, sha256=digest)
                elif name in HEADS:
                    require(resident == 0 and "resident_receipt_sha256" not in record,
                            f"absent {name} cannot have a resident price")
            CHECK.integer(record["params"], where="component parameter count", minimum=0)
        if "payload_bytes" in self.components["ple"]:
            CHECK.integer(self.components["ple"]["payload_bytes"], where="PLE payload_bytes", minimum=0)
        require(codec.sha256(self.optional_residency) == self.index["optional_residency_sha256"],
                "optional residency differs from the catalog pin")
        require(sum(row["params"] for row in self.components.values()) == self.table["total_unique_params"]
                and self.components["base"]["params"] >= self.table["quantizable_params"], "model populations differ")
        require(self.components["ple"]["resident_bytes"] == 0, "host PLE has GPU resident bytes")
        require("--engram-config" not in self.common_args or self.components["ple"]["shards"],
                "Engram disk offload requires PLE shards")
        format_count, shard_count = len(formats), len(names)
        for block, menu in blocks.items():
            require(0 < len(menu) <= 65536, "invalid block menu")
            previous = -1
            for fmt, shard, wire, resident, loss in menu:
                if not (type(fmt) is int and previous < fmt < format_count
                        and type(shard) is int and 0 <= shard < shard_count):
                    raise ValueError("invalid block menu indexes")
                if not (type(wire) is type(resident) is type(loss) is int and wire >= 0 and resident >= 0 and loss >= 0):
                    raise ValueError("invalid block price")
                if is_raw_embedding_format(formats[fmt]):
                    require(block in EMBEDDING_OWNERS and loss == 0
                            and names[shard] == f"embed-tokens-{formats[fmt].lower()}.safetensors"
                            and (formats[fmt] == "BF16" or resident == 0),
                            "raw BF16 is only a zero-loss embedding choice")
                require(not is_mcw1_format(formats[fmt]) or block in EMBEDDING_OWNERS
                        and names[shard] == f"embed-tokens-{formats[fmt].lower()}.safetensors",
                        "MCW1 is only an input embedding choice")
                refs.append(names[shard])
                previous = fmt
        require(len(refs) == len(self.shards) and set(refs) == self.shards.keys(), "invalid shard ownership")
        assets = self.table["assets"]
        files, digests = self.shards | assets, []
        for name, record in files.items():
            size, digest = record["bytes"], record["sha256"]
            if not (name[:1].isalnum() and type(size) is int and size > 0 and type(digest) is str and len(digest) == 64):
                raise ValueError(f"invalid file identity for {name}")
            digests.append(digest)
        require(not "".join(files).strip(_FILE_CHARACTERS) and not "".join(digests).strip(_HEX_CHARACTERS),
                "invalid file identity")
        from tessera.shared_alphabet import SIDECAR_NAME
        require(self.shards.keys().isdisjoint(assets) and SIDECAR_NAME not in files, "loader asset collides with a shard")
        require({"tokenizer_config.json", "tokenizer.json"} <= assets.keys(),
                "loader assets need a tokenizer config and vocabulary")
        self.resident = {}
        size = (len(blocks) * self.choice_width + 7) // 8
        encoded_choice_length = 4 * ((size + 2) // 3)
        floor = self.components["base"]["resident_bytes"]
        for edition, rows in self.table["frontiers"].items():
            previous_resident, previous_loss = -1, None
            for resident, loss, indices in rows:
                if not (type(resident) is int and resident >= floor and resident > previous_resident
                        and type(loss) is int and loss >= 0
                        and (previous_loss is None or loss < previous_loss) and len(indices) == encoded_choice_length):
                    raise ValueError(f"invalid {edition} frontier")
                previous_resident, previous_loss = resident, loss
            require(rows, f"empty {edition} frontier")
            self.resident[edition] = tuple(row[0] for row in rows)
        self.memory_receipts = (_checked_memory_receipts(self.index["memory_receipts"])
                                if "memory_receipts" in self.index else {})
        require(self.memory_receipts.keys() <= self.index["tiers"].keys(),
                "memory receipt names an unknown catalog tier")
        for name, tier in self.index["tiers"].items():
            require(tier["required_engine_args"] == list(self.engine_args(tier["vision"], tier["mtp"])),
                    f"tier {name} engine arguments differ")
            if name == self.index.get("flagship") and "flagship_engine_args" in self.index:
                require(self.index["flagship_engine_args"] == tier["required_engine_args"],
                        "flagship engine arguments differ from its checkpoint")
            require(flat_filename(name) and tier["native_revision"] == self.native_revision(name, tier["vision"], tier["mtp"]),
                    f"native revision differs for {name}")
            extra = sum(head["resident_bytes"] for head in self._heads(tier["vision"], tier["mtp"]))
            resident = CHECK.integer(tier["resident_bytes"], where=f"{name} resident bytes", minimum=floor) - extra
            edition = tier["edition"]
            row = bisect_right(self.resident[edition], resident) - 1
            point = (self.table["release_rows"][edition][tier["release"]][1:] if "release" in tier
                     else self.table["frontiers"][edition][row])
            require(row >= 0 and point[:2] == [resident, tier["loss_ticks"]]
                    and tier["resident_bytes"] <= tier["budget_bytes"],
                    f"{name} resident bytes differ from its frontier point")
            receipt = self.memory_receipts.get(name)
            if receipt is not None:
                require(receipt["enforce_eager"] is self.enforce_eager,
                        f"{name} memory receipt enforce_eager differs from catalog launch")
                for key in _PEAK_DEVICE_FIELDS:
                    if key in receipt:
                        require(receipt[key] >= tier["resident_bytes"],
                                f"{name} memory receipt {key} below tier resident bytes")
            expected_peak = _expected_peak_fields(receipt)
            require(all(type(tier.get(k)) is type(expected_peak[k]) and tier.get(k) == expected_peak[k]
                        for k in ("peak_host_bytes", "peak_gpu_bytes", "peak_uma_bytes"))
                    and (("peak_gpu_reserved_bytes" in tier) == ("peak_gpu_reserved_bytes" in expected_peak))
                    and ("peak_gpu_reserved_bytes" not in expected_peak
                         or (type(tier["peak_gpu_reserved_bytes"]) is int
                             and tier["peak_gpu_reserved_bytes"] == expected_peak["peak_gpu_reserved_bytes"])),
                    f"{name} peak memory differs from its catalog receipt")

    def _serving_recipe(self, raw):
        recipe = _checked_json(raw, self.index["serving_sha256"], "serving")
        config = recipe["config"]
        require(exact_json_equals(recipe["manifest"].get("parallelism", {"tp_size": 1}), self.parallelism),
                "catalog parallelism differs from the serving recipe")
        require("quantization_config" not in config and codec.sha256(config) == recipe["config_sha256"],
                "serving recipe config differs from the source config digest")
        require(codec.sha256(recipe["optional_residency"]) == self.index["optional_residency_sha256"],
                "optional residency differs from the serving recipe")
        if "common_engine_args" in self.index:
            hf, cuda_ple, required = _launch_requirements(
                config, self.components["ple"], recipe["manifest"]["pricing_backend"], "repo_id" in self.index)
            disk = "--engram-config" in self.common_args
            require((not hf or "--tokenizer-mode" in self.common_args)
                    and (not disk or cuda_ple) and (not required or disk), "missing or incompatible launch flags")
        require(self.text_engine_args == required_engine_args(config, False)
                and self.text_engine_args + self.mtp_engine_args == required_engine_args(config, False, True)
                and tuple(recipe.get("common_engine_args", ())) == self.common_args,
                "serving recipe engine arguments differ")
        return recipe

    def engine_args(self, vision, mtp):
        return self.common_args + (() if vision else self.text_engine_args) + (self.mtp_engine_args if mtp else ())

    def native_revision(self, name, vision, mtp):
        declared = name == self.index.get("flagship") and self.index.get("flagship_engine_args") == list(self.engine_args(vision, mtp))
        return name if not mtp and (vision or not self.text_engine_args or declared) else None

    @property
    def frame_formats(self):
        if not hasattr(self, "_frame_formats"):
            self._frame_formats = ({name: fmt for name, fmt in self.fixed_formats.items()
                                    if fmt not in ("BF16", "PASSTHROUGH")}
                                   | {self.names[shard]: self.formats[fmt] for menu in self.menus for fmt, shard, *_ in menu})
        return self._frame_formats

    def _heads(self, vision, mtp):
        require(type(vision) is bool and type(mtp) is bool, "vision and MTP must be boolean")
        refusal = self.components["mtp"]["refusal"]
        require(not mtp or not refusal, refusal or MTP_HEAD_ERROR)
        heads = [self.components[key] for key, enabled in zip(HEADS, (vision, mtp), strict=True) if enabled]
        require(all(record["shards"] for record in heads), "requested optional head is absent")
        return heads

    def select(self, budget_bytes, edition, *, vision=False, mtp=False, kv_reserve_bytes=0, release=None):
        """Select a named release or the lowest-loss published point that fits with the requested heads.

        A complete frontier gives the exact optimum for each budget. Independent optimum cases give the
        minimum loss at their sampled caps. Named shared releases can spend their configured B2 allowance
        to reduce repository storage.
        """
        target = edition
        edition = resolve_platform_tier(target)
        require(type(budget_bytes) is int and type(kv_reserve_bytes) is int
                and 0 <= kv_reserve_bytes <= budget_bytes, "invalid weight budget or KV reserve")
        heads = self._heads(vision, mtp)
        extra = sum(record["resident_bytes"] for record in heads)
        cap = budget_bytes - kv_reserve_bytes
        row = bisect_right(self.resident[edition], cap - extra) - 1
        require(row >= 0, f"{edition} requires at least {self.resident[edition][0] + extra} resident bytes")
        if release is None:
            resident, loss, indices = self.table["frontiers"][edition][row]
        else:
            bound, resident, loss, indices = self.table["release_rows"][edition][release]
            require(resident + extra <= min(bound, cap), "named release exceeds its resident cap")
        from .catalog_rs import rs_decode_choices
        decoded_choices = rs_decode_choices(indices, len(self.menus), self.choice_width)
        formats, shards, wire, assigned_loss = [], [], 0, 0
        allowed = self.allowed[edition]
        for menu, choice in zip(self.menus, decoded_choices, strict=True):
            require(choice < len(menu), "frontier references a missing format")
            fmt_index, shard, nbytes, _, ticks = menu[choice]
            fmt = self.formats[fmt_index]
            if fmt not in allowed:
                raise ValueError(f"{edition} frontier contains an excluded format")
            formats.append(fmt)
            shards.append(self.names[shard])
            wire += nbytes
            assigned_loss += ticks
        require(assigned_loss == loss, "frontier loss differs from the selected prices")
        for part in [self.components["base"], self.components["ple"], *heads]:
            shards.extend(part["shards"])
        require(not mtp or self.components["mtp"].get("shared_vocab")
                or not any(name.startswith("lm-head-tessera_") for name in shards), MTP_HEAD_ERROR)
        if mtp:
            require(all(tier_admits(edition, self.fixed_formats[s], fixed=True)
                        for s in self.components["mtp"]["shards"] if s in self.fixed_formats),
                    f"{edition} excludes an MTP wire format")
        choice = CheckpointChoice(edition, tuple(formats), tuple(sorted(shards)), resident + extra, loss,
                                  wire, cap, kv_reserve_bytes, vision, mtp, self.engine_args(vision, mtp))
        require(HOST_BF16_FORMAT not in formats or not is_unified_memory_platform(target),
                f"{target}: {UMA_HOST_REFUSAL}. Select a catalog priced for unified memory")
        device = device_platform(target)
        if device:
            _pinned_platform_contract()
        if device and (problem := self._device_problem(device, choice)):
            for name, tier in self.index["tiers"].items():
                if (tier["native_revision"] == name and tier["resident_bytes"] <= cap
                        and (tier["vision"], tier["mtp"]) == (vision, mtp)):
                    other = self.select(tier["resident_bytes"], tier["edition"], vision=vision, mtp=mtp,
                                        release=tier.get("release"))
                    if not self._device_problem(device, other):
                        raise ValueError(f"{problem}. Operator-compatible revision: --revision {name}")
            raise ValueError(f"{problem}. No verified revision fits this request")
        return choice

    def _device_problem(self, device, choice):
        if "--engram-config" in choice.required_engine_args and not device.startswith("sm_"):
            return f"{device}: Engram disk offload requires CUDA. This catalog is priced for CUDA"
        for block, fmt in zip(sorted(self.table["blocks"]), choice.formats, strict=True):
            if problem := operator_problem(device, self.mixed_formats.get(fmt, fmt)):
                return f"{block}: {problem}"
        for shard in choice.shards:
            if shard in self.fixed_formats and (problem := operator_problem(device, self.fixed_formats[shard])):
                return f"{shard}: {problem}"

    def sidecar(self, choice):
        from .pact_checkpoint_files import selected_sidecar
        return selected_sidecar(self.table, choice.shards)

    def _tier_matches_choice(self, tier, choice):
        row = self.index["tiers"].get(tier)
        if row is None or (
            row["edition"], row["vision"], row["mtp"], row["resident_bytes"], row["loss_ticks"],
        ) != (choice.edition, choice.vision, choice.mtp, choice.resident_bytes, choice.loss_ticks):
            return False
        budget = row["budget_bytes"] if "release" in row else row["resident_bytes"]
        return self.select(budget, choice.edition, vision=choice.vision,
                           mtp=choice.mtp, release=row.get("release")).shards == choice.shards

    def describe(self, choice, *, card_bytes=None, tier=None):
        data, record = self.sidecar(choice)
        disk = sum(self.shards[name]["bytes"] for name in choice.shards) + len(data)
        whole = self.table["total_unique_params"]
        resident_params = self.components["base"]["params"] + sum(
            row["params"] for row in self._heads(choice.vision, choice.mtp))
        ple = self.components["ple"]
        host = ple.get("payload_bytes", 2 * ple["params"])
        # A host lookup holds the raw rows of one TP-sharded copy in each EP group.
        lookup = self.parallelism.get("ep_size", 1) * sum(
            row[2] for menu, fmt in zip(self.menus, choice.formats, strict=True) if fmt == HOST_BF16_FORMAT
            for row in menu if self.formats[row[0]] == fmt)
        operators = {format_operator(self.mixed_formats.get(fmt, fmt))[1] for fmt in choice.formats}
        operators.update(format_operator(self.fixed_formats[s])[1] for s in choice.shards if s in self.fixed_formats)
        info = dict(edition=choice.edition, vision=choice.vision, mtp=choice.mtp, budget_bytes=choice.budget_bytes,
                    activation_operators=sorted(operators), kv_reserve_bytes=choice.kv_reserve_bytes,
                    ple_storage_bytes=sum(self.shards[s]["bytes"] for s in ple["shards"]),
                    ple_host_bytes=host, uma_bytes_with_cpu_offload=choice.resident_bytes + host + lookup,
                    peak_host_bytes=None, peak_gpu_bytes=None, peak_uma_bytes=None,
                    engine_options=self.index.get("engine_options", {}),
                    required_engine_args=list(choice.required_engine_args), resident_params=resident_params,
                    resident_bytes=choice.resident_bytes, kv_headroom_bytes=(card_bytes or choice.budget_bytes
                    + choice.kv_reserve_bytes)
                    - choice.resident_bytes, disk_bytes=disk, loss_ticks=choice.loss_ticks,
                    payload_bpp=8 * choice.wire_bytes / self.table["quantizable_params"],
                    whole_model_resident_bpp=8 * choice.resident_bytes / resident_params,
                    whole_model_disk_bpp=8 * disk / whole,
                    shards=list(choice.shards), **(dict(shared_alphabet_bytes=len(data)) if record else {}),
                    **(dict(embed_host_bytes=lookup, host_resident_bytes=host + lookup) if lookup else {}))
        peak = (self.memory_receipts[tier]
                if tier is not None and tier in self.memory_receipts and self._tier_matches_choice(tier, choice)
                else None)
        return apply_peak_memory(info, peak)

    def tier_diff(self, before, after):
        def selected(name):
            row = self.index["tiers"][self.index["flagship"] if name == "main" else name]
            choice = self.select(row["resident_bytes"], row["edition"], vision=row["vision"], mtp=row["mtp"], release=row.get("release"))
            return set(choice.shards), len(self.sidecar(choice)[0])

        (left, old), (right, new) = selected(before), selected(after)
        added, removed = sorted(right - left), sorted(left - right)
        return dict(added=added, removed=removed, reused=sorted(left & right),
                    byte_delta=new - old + sum(self.shards[n]["bytes"] for n in added)
                    - sum(self.shards[n]["bytes"] for n in removed))

    def matching_tier(self, choice, release):
        matches = []
        for name, row in self.index["tiers"].items():
            if (row["edition"], row["vision"], row["mtp"], row["resident_bytes"], row["loss_ticks"]) != (
                    choice.edition, choice.vision, choice.mtp, choice.resident_bytes, choice.loss_ticks):
                continue
            if release is not None and row.get("release") != release:
                continue
            if "release" in row and self.select(row["budget_bytes"], choice.edition, vision=choice.vision,
                                                 mtp=choice.mtp, release=row["release"]).shards != choice.shards:
                continue
            matches.append((row["native_revision"] is None, row["budget_bytes"] != choice.budget_bytes, name))
        return min(matches)[-1] if matches else None

    def materialize(self, choice, fetch, output, *, acknowledge_engine_args=False, report=None):
        """Fetch catalog files with fetch(name), then publish a complete local checkpoint."""
        from contextlib import ExitStack
        from pathlib import Path
        from shlex import join
        from tempfile import TemporaryDirectory

        from .pact_checkpoint_files import HubFiles, freeze_file

        require(not choice.required_engine_args or acknowledge_engine_args is True,
                f"Use --acknowledge-engine-args to acknowledge required engine arguments: {join(choice.required_engine_args)}")
        require(not output.exists() and not output.is_symlink(), f"output exists at {output}")
        recipe = self._serving_recipe(Path(fetch(SERVING)).read_bytes())
        with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as tmp, ExitStack() as stack:
            stage = Path(tmp)
            self.write_checkpoint(choice, recipe, stage)
            metadata_bytes = sum(p.stat().st_size for p in stage.iterdir())
            files = self.selected_files(choice)
            hub = isinstance(fetch, HubFiles)
            if hub:
                resume = stack.enter_context(fetch.resume(files, choice, output, stage))
            download, disk = fetch.estimate(files, output=stage) if hub else (0, sum(r["bytes"] for r in files.values()))
            if report:
                report("checkpoint", download, disk + metadata_bytes)
            if hub:
                fetch.stage(files, stage, resume)
            else:
                for name, record in files.items():
                    freeze_file(Path(fetch(name)), stage / name, record["sha256"], record["bytes"])
            require(not output.exists() and not output.is_symlink(), f"output exists at {output}")
            stage.rename(output)

    def selected_files(self, choice):
        return dict(self.table["assets"], **{name: self.shards[name] for name in choice.shards})

    def revision_metadata(self, name, choice):
        """Build the card and exact weight claim before the shipcard binds the revision."""
        from pathlib import Path
        from shlex import join

        from .tessera_serving_pin_core import tessera_install_command

        repo = self.index.get("repo_id")
        if not repo and name != "main":
            return {}
        files, header = {}, ""
        if repo:
            template = Path(__file__).resolve().parents[1] / "licenses" / "PRISMAQUANT-WEIGHTS-LICENSE-1.0.md"
            license_text = template.read_text(encoding="utf-8").replace("<repository>", repo.split("/")[1])
            files[LICENSE_FILE] = license_text.encode()
            weights = {s: self.shards[s] for s in choice.shards}
            data, record = self.sidecar(choice)
            if record is not None:
                weights[record["file"]] = dict(bytes=len(data), sha256=record["sha256"])
            files[WEIGHT_CONTENT] = codec.encoded(dict(schema=self.index["weight_content_schema"], algorithm="sha256", files=weights))
            summary = license_text[license_text.index("> **TL;DR.**"):].split("\n\n", 1)[0]
            terms = license_text.split("Each release states these values in its model card:\n\n", 1)[1].split("\n\n", 1)[0]
            header = (f"---\nbase_model: {codec.text(self.index['base_model'])}\nlibrary_name: vllm\n"
                      "pipeline_tag: text-generation\ntags: [prismaquant, tessera, quantized]\n"
                      "license: other\nlicense_name: prismaquant-weights-license-1.0\n"
                      f"license_link: https://huggingface.co/{repo}/blob/main/LICENSE\n---\n\n{summary}\n\n{terms}\n\n"
                      "Accept the license on the Hub. Run `hf auth login` with read access.\n\n")
        else:
            header = "Local package. Set `repo_id` to `rdtand/<repository>` in the package spec before publication.\n\n"
        info = self.describe(choice, tier=self.index["flagship"] if name == "main" else name)
        text = (f"{header}# Tessera checkpoint\n\nMade with PrismaQuant by Robert Tand - https://github.com/RobTand/prismaquant\n\n"
                "Made with Tessera by Robert Tand - https://github.com/RobTand/tessera\n\n"
                f"The default tier is `{self.index['flagship']}`. Install Tessera in the vLLM environment.\n\n"
                f"```sh\n{tessera_install_command()}\n```\n\n"
                "The first start can compile CUDA extensions. Install `nvcc`, `ninja` and a C++ compiler. "
                "Include `tessera` in any `VLLM_PLUGINS` list. Use the parallel settings in the command.\n\n")
        if repo:
            text += f"Use only this serving image for this checkpoint `{_card_image(self.index)}`.\n\n"
        text += ("```sh\n" + serve_command(repo or "./main", choice.required_engine_args, name if repo else None,
                                           env=self.serving_env, enforce_eager=self.enforce_eager, **self.parallelism)
                 + "\n```\n\n"
                 f"GPU weights use {choice.resident_bytes} B. This excludes KV cache and workspace. "
                 f"Activation operators: {', '.join(info['activation_operators'])}.\n\n")
        if repo:
            request = dict(model=repo, messages=[dict(role="user", content="Hello")], max_tokens=32)
            text += ("Send a chat request after the server starts.\n\n```sh\n"
                     "curl http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' "
                     f"-d '{codec.text(request)}'\n```\n\n")
        if info.get("embed_host_bytes"):
            text += (f"The input embedding uses {info['embed_host_bytes']} B of pinned host RAM and no GPU memory. "
                     f"Host RAM for weights is {info['host_resident_bytes']} B with the PLE tables. "
                     "Serve this revision on a discrete GPU only.\n\n")
        memory_note = _peak_memory_text(info)
        if info["ple_storage_bytes"]:
            tail = f" {memory_note}" if memory_note else " Peak RAM and GPU memory are unmeasured."
            text += (f"PLE n-gram files use {info['ple_storage_bytes']} B on disk. CPU offload needs "
                     f"{info['ple_host_bytes']} B of host RAM for the source tables. On UMA, this shares GPU memory. "
                     f"CUDA disk offload uses `{join(DISK_ENGINE_ARGS)}`.{tail}\n\n")
        elif memory_note:
            text += f"{memory_note}\n\n"
        text += ("Use `native_revision` from `manifests/index.json` for the Hub revision. For a null revision, "
                 "materialize from `catalog` with `--acknowledge-engine-args`. "
                 "Pass the manifest's `required_engine_args` to vLLM.\n")
        if self.text_engine_args:
            text += ("\nText-only launch after materialization to `./checkpoint`\n\n```sh\n"
                     + serve_command("./checkpoint", self.engine_args(False, False),
                                     env=self.serving_env, enforce_eager=self.enforce_eager, **self.parallelism) + "\n```\n")
        if "mtp" in self.optional_residency:
            text += f"\nFor MTP, also pass `{join(self.mtp_engine_args)}`.\n"
        elif refusal := self.components["mtp"]["refusal"]:
            text += f"\n{refusal}\n"
        return files | {REVISION_README: text.encode()}

    def write_checkpoint(self, choice, recipe, output):
        data, record = self.sidecar(choice)
        docs = self._checkpoint_documents(choice, recipe, sidecar=(data, record))
        for name, doc in docs.items():
            with (output / name).open("xb") as handle:
                handle.write(codec.encoded(doc))

        if record:
            with (output / record["file"]).open("xb") as handle:
                handle.write(data)
        return (*docs, record["file"]) if record else tuple(docs)

    def _checkpoint_documents(self, choice, recipe, *, sidecar=None):
        from .pact_checkpoint_files import checkpoint_documents

        config = component_config(recipe["config"], vision=choice.vision, mtp=choice.mtp)
        args = self.common_args + required_engine_args(config, choice.vision, choice.mtp)
        counts, _, _ = _mtp_fields(config)
        layers = counts[0][0][counts[0][1]] if counts else 0
        documents = checkpoint_documents(self, choice, recipe, config, args, layers, sidecar or self.sidecar(choice))
        if choice.mtp:
            require(not self.components["mtp"].get("shared_vocab") or qwen4_mtp_shares_vocab(config), MTP_HEAD_ERROR)
            if (requires_mtp_wire_lookup(config)
                    and any(s in self.fixed_formats for s in self.components["mtp"]["shards"])):
                require(tessera_supports_qwen4_mtp_wires(),
                        "installed Tessera does not serve quantized Qwen4 MTP mtp.layers.* wires")
            if refusal := mtp_head_error(config, documents[1]["weight_map"]):
                raise ValueError(refusal)
        require(args == choice.required_engine_args, "checkpoint engine arguments differ")
        return dict(zip(LOADER_FILES, documents, strict=True))


def revision_shipcard(raw, root, shipcard, *, frozen_files=None):
    """Check the same release fields on intake and on frozen-tree replay."""
    from .pact_checkpoint_files import loader_json

    card = CHECK.mapping(loader_json(raw), where="shipcard")
    schema = shipcard.SCHEMA if shipcard is not None else "prismaquant.shipcard/1"
    require(card.get("schema") == schema, "invalid shipcard schema")
    for key in ("created", "model_dir"):
        CHECK.string(card.get(key), where=f"shipcard {key}")
    CHECK.integer(card.get("reserved_file_bytes"), where="shipcard reserved_file_bytes", minimum=1)
    CHECK.integer(card.get("artifact_bytes"), where="shipcard artifact_bytes", minimum=0)
    digest = CHECK.sha256(card.get("model_sha"), where="shipcard model_sha")
    build = CHECK.mapping(card.get("build"), where="shipcard build")
    require(build.get("research_only") is not True and card.get("forced_unverified") is not True,
            "research or forced-unverified shipcard cannot be published")
    slots = CHECK.mapping(card.get("slots"), where="shipcard slots")
    require(all(record is None or isinstance(record, dict) for record in slots.values()), "invalid shipcard slot")
    if shipcard is not None:
        identity = (shipcard.compute_model_sha(root) if frozen_files is None else
                    shipcard.snapshot_checkpoint_identity(root, frozen_files=frozen_files)["model_sha"])
        require(digest == identity, "shipcard model_sha differs from checkpoint")
        require(set(shipcard.required_slots(card, model_dir=root)) <= slots.keys(), "missing required shipcard slot")
    return card


def _verify_catalog_revisions(roots, frozen, revisions, spec, reuse, shipcard, stored_blobs):
    from .pact_checkpoint_reuse import revision_reuse
    from .companion_ple import FILENAME as COMPANION_PLE, verify_published as verify_companion_ple
    from .pact_checkpoint_files import parallel_rank_count, validate_loader_assets, verify_catalog_shards

    root = roots["catalog"]
    catalog = CheckpointCatalog((root / INDEX).read_bytes(), (root / SENSITIVITY).read_bytes())
    recipe = catalog._serving_recipe((root / SERVING).read_bytes())
    assets = catalog.table["assets"]
    if spec is not None:
        from pathlib import Path
        from .pact_campaign_io import campaign_json, read_pin
        from .pact_campaign_report import authenticate_catalog_recipe

        stored_blobs = authenticate_catalog_recipe(spec, catalog, recipe)
        source = campaign_json(Path(spec).read_bytes())
        require({k: v["sha256"] for k, v in source["assets"].items()} == {k: v["sha256"] for k, v in assets.items()},
                "loader assets differ from the spec")
        priced = read_pin(Path(spec).resolve().parent, source["variants"]["blackwell"]["prices"])
        plan = read_pin(Path(priced["input_directory"]), priced["inputs"]["plan_inputs"])
        require((lane := plan.get("lane", "tessera")) == "tessera",
                f"checkpoint catalog verification requires a tessera plan, got lane={lane!r}")
        publication = publication_fields(source, priced, plan, recipe["config"])
        merged_options = merge_engine_options(plan["engine_options"], source)
        expected_options = engine_options(merged_options)
        expected_env, expected_eager = serving_launch(source, merged_options)
        require(all(catalog.index.get(k) == source.get(k) for k in ("flagship", "flagship_engine_args"))
                and {k: catalog.index[k] for k in ("repo_id", "base_model", "serving_image", "public_serving_image")
                     if k in catalog.index} == publication
                and exact_json_equals(catalog.index.get("engine_options", {}), expected_options)
                and catalog.serving_env == expected_env and catalog.enforce_eager is expected_eager
                and catalog.common_args == launch_args(source, recipe["config"], catalog.components["ple"],
                                                       recipe["manifest"]["pricing_backend"]) + option_args(catalog.index.get("engine_options", {})),
                "catalog launch settings differ from the spec")
        expected, expected_choices, ladders = catalog_tiers(catalog, source, catalog.table.get("release_rows", {}))
        expected_receipts = load_memory_receipts(
            source, Path(spec).resolve().parent, expected_choices,
            flagship=catalog.index["flagship"], eager=expected_eager)
        require(exact_json_equals(catalog.memory_receipts, expected_receipts),
                "catalog memory receipts differ from the spec")
        require(codec.encoded(catalog.index["tiers"]) == codec.encoded(expected)
                and catalog.index.get("release_ladders", {}).keys() == ladders.keys(), "catalog tiers differ from the spec")
        for name, ref in source.get("shipcards", {}).items():
            require(revisions[name][SHIPCARD]["sha256"] == ref["sha256"], f"shipcard differs from the spec at {name}")
    companion = {name: revisions["catalog"][name] for name in revisions["catalog"].keys() & {COMPANION_PLE}}
    require(revisions["catalog"] == catalog.shards | assets | companion | {
        name: revisions["catalog"][name] for name in (INDEX, SENSITIVITY, SERVING)
    }, "catalog shard or asset roster differs from sensitivity")
    verify_companion_ple(root, companion, catalog.components["ple"])
    require(recipe["shards"].keys() == catalog.shards.keys(), "serving recipe shard roster differs from sensitivity")
    tiers = catalog.index["tiers"]
    published = {name: row for name, row in tiers.items() if row["native_revision"] is not None}
    flagship = catalog.index["flagship"]
    require(flagship in published and revisions.keys() == published.keys() | {"main", "catalog"}
            and all(row["native_revision"] == name for name, row in published.items()),
            "published revision roster differs from catalog")
    require(verify_catalog_shards(root, recipe, catalog, stored_blobs=stored_blobs) ==
            catalog.index["priced_frames_sha256"],
            "verified frame identities differ from priced frames")
    ple = catalog.components["ple"]
    require(sum(recipe["shards"][s]["payload_bytes"] for s in ple["shards"]) == ple.get("payload_bytes", 2 * ple["params"]),
            "PLE host bytes differ from the source payload")
    for component, record in catalog.optional_residency.items():
        payload = sum(recipe["shards"][name]["payload_bytes"] for name in catalog.components[component]["shards"])
        require(record["bytes"] >= payload > 0, f"{component} resident receipt is below its passthrough payload")
    backings = recipe["resident_backings"]
    require(codec.sha256(backings) == catalog.index["resident_backings_sha256"],
            "resident backings differ from the replayed census")
    fixed = catalog.components["base"]["resident_bytes"]
    routed = recipe["manifest"]["routed_moe"].get("modules") or any(
        row.get("structure") == "routed_moe" for shard in recipe["shards"].values() for row in shard["modules"].values())
    degree = parallel_rank_count(catalog.parallelism, routed=bool(routed))
    vectors = [[size] if degree == 1 else size for _, size in backings]
    variable = catalog.frame_formats.keys() - catalog.fixed_formats.keys()
    require(all(isinstance(row, list) and len(row) == degree and any(row)
                and all(type(n) is int and n >= 0 for n in row) and set(shards) <= variable
                for (shards, _), row in zip(backings, vectors)), "invalid resident census backing")
    floors = [sum(row[r] for (shards, _), row in zip(backings, vectors) if not shards) for r in range(degree)]
    require(max(floors) == fixed, "fixed floor differs from the resident census")
    by_shard = {shard: set() for shard in variable}
    for i, (shards, _) in enumerate(backings):
        for shard in shards:
            by_shard[shard].add(i)
    replayed = {}
    for edition, budgets in catalog.resident.items():
        named = catalog.table.get("release_rows", {}).get(edition, {})
        for budget, release in [*((b, None) for b in budgets), *((r[1], n) for n, r in named.items())]:
            choice = catalog.select(budget, edition, release=release)
            selected = set().union(*(by_shard[shard] for shard in choice.shards if shard in by_shard))
            ranks = [floor + sum(vectors[i][r] for i in selected) for r, floor in enumerate(floors)]
            if degree > 1:
                replayed[codec.sha256(choice.formats)] = ranks
            require(budget == max(ranks),
                    f"{edition} frontier resident bytes differ from the replayed census")
    require(exact_json_equals(catalog.table.get("resident_by_rank", {}), replayed),
            "resident_by_rank differs from the replayed census")
    validate_loader_assets(root, assets, recipe["config"])
    loader_digests = {}
    for name, tier in (published | {"main": tiers[flagship]}).items():
        choice = catalog.select(tier["resident_bytes"], tier["edition"], vision=tier["vision"], mtp=tier["mtp"], release=tier.get("release"))
        actual = revisions[name]
        expected = catalog.selected_files(choice)
        data, record = catalog.sidecar(choice)
        if record:
            expected[record["file"]] = dict(bytes=len(data), sha256=record["sha256"])
        if name == "main":
            expected.update({key: revisions["catalog"][key] for key in (INDEX, SENSITIVITY)})
        if "common_engine_args" in catalog.index:
            for filename, raw in catalog.revision_metadata(name, choice).items():
                expected[filename] = dict(bytes=len(raw), sha256=bytes_sha256hex(raw))
        elif name == "main":
            expected[REVISION_README] = actual[REVISION_README]
        if "repo_id" in catalog.index:
            from .shipcard_evidence import route_census_evidence_name

            require(SHIPCARD in actual, f"missing shipcard in revision {name}")
            views = frozen.get(name)
            raw = (roots[name] / SHIPCARD).read_bytes() if views is None else views[SHIPCARD]["read_bytes"]()
            card = revision_shipcard(raw, roots[name], shipcard, frozen_files=views)
            expected[SHIPCARD] = actual[SHIPCARD]
            evidence = None
            if (census := card["slots"].get("route.census")) is not None:
                digest = CHECK.sha256(census.get("census_evidence_sha256"), where="route census")
                evidence = route_census_evidence_name(digest)
                require(evidence in actual and actual[evidence]["sha256"] == digest,
                        f"route census evidence differs in revision {name}")
                expected[evidence] = actual[evidence]
            model = {k: v for k, v in actual.items() if k not in (SHIPCARD, evidence)}
            require(card["build"]["revision"] == name and card["build"]["files_sha256"] == codec.sha256(model)
                    and card["artifact_bytes"] == sum(catalog.shards[s]["bytes"] for s in choice.shards) + len(data),
                    f"shipcard differs in revision {name}")
        require(expected == {key: value for key, value in actual.items() if key not in LOADER_FILES},
                f"shard or asset roster differs in revision {name}")
        identity = (choice.edition, choice.shards, choice.vision, choice.mtp)
        if identity not in loader_digests:
            loader_digests[identity] = {file: codec.sha256(doc)
                                        for file, doc in catalog._checkpoint_documents(choice, recipe, sidecar=(data, record)).items()}
        for file, digest in loader_digests[identity].items():
            require(actual[file]["sha256"] == digest, f"loader document {file} differs in revision {name}")
    if reuse is not None or "release_rows" in catalog.table:
        require(revision_reuse(revisions, recipe["shards"], catalog.index.get("release_ladders", {})) == reuse,
                "packaged file or raw wire reuse differs from the upload receipt")


def _budget_label(size):
    whole, remainder = divmod(size, GB)
    return f"{whole}.{f'{remainder:09d}'.rstrip('0') or '0'}gb"


def _card_caps(start, stop):
    return {"kv": start, "balanced": (start + stop) // 2, "max": stop}


def tier_grid(catalog, edition, *, vision=False, mtp=False, epsilon=None):
    """Clip card windows and alias the retained checkpoints."""
    from fractions import Fraction

    if epsilon is None:
        epsilon = Fraction(1, 2000)
    require(epsilon >= 0, "epsilon must be nonnegative")
    extra = sum(head["resident_bytes"] for head in catalog._heads(vision, mtp))
    low, high = (catalog.resident[edition][i] + extra for i in (0, -1))
    budgets, aliases = {low, high}, {}
    for card, *window in CARD_WINDOWS:
        start, stop, step = map(gb_bytes, window)
        if start > high or stop < low:
            continue
        clipped_start, clipped_stop = max(start, low), min(stop, high)
        first_step = start + (clipped_start - start + step - 1) // step * step
        budgets.update(range(first_step, clipped_stop + 1, step))
        budgets.update((clipped_start, clipped_stop))
        for mode, cap in _card_caps(clipped_start, clipped_stop).items():
            aliases[f"{card}gb-{mode}"] = card * GB, cap
    kept = []
    for cap in sorted(budgets):
        choice = catalog.select(cap, edition, vision=vision, mtp=mtp)
        if kept and (choice.loss_ticks == kept[-1].loss_ticks or cap != high
                     and kept[-1].loss_ticks - choice.loss_ticks < epsilon * catalog.table["loss_scale"]):
            continue
        kept.append(choice)
    sizes = [choice.resident_bytes for choice in kept]
    labels = {_budget_label(choice.budget_bytes): (choice, None) for choice in kept[1:-1]}
    labels["min"] = kept[0], None
    if high != low:
        labels["max"] = kept[-1]._replace(budget_bytes=high), None
    return (labels
            | {name: (kept[bisect_right(sizes, cap) - 1]._replace(budget_bytes=cap), card)
               for name, (card, cap) in aliases.items()})


def catalog_tiers(catalog, spec, releases):
    """Derive every tier and native revision from the authenticated frontiers."""
    from fractions import Fraction
    from .pact_campaign_io import campaign_label

    components, fixed_formats = catalog.components, catalog.fixed_formats
    tiers, choices, ladders = {}, {}, {}
    epsilon = Fraction(str(spec.get("epsilon", "0.0005")))
    for edition in EDITIONS:
        mtp_edition_ok = "mtp" in catalog.optional_residency and all(
            tier_admits(edition, fixed_formats[s], fixed=True) for s in components["mtp"]["shards"] if s in fixed_formats)
        for vision in (False, True) if components["vision"]["shards"] else (False,):
            for mtp in (False, True) if mtp_edition_ok else (False,):
                if edition in releases:
                    extra = sum(h["resident_bytes"] for h in catalog._heads(vision, mtp))
                    grid = {label: (catalog.select(cap, edition, vision=vision, mtp=mtp, release=label), None)
                            for label, (cap, resident, *_) in releases[edition].items() if resident + extra <= cap}
                else:
                    grid = tier_grid(catalog, edition, vision=vision, mtp=mtp, epsilon=epsilon)
                for label, (choice, card) in grid.items():
                    prefix = "" if card and edition == "blackwell" else f"{edition}-"
                    name = campaign_label(prefix + label + ("-vl" if vision else "") + ("-mtp" if mtp else ""))
                    require(name not in choices and name not in {"main", "catalog"}, f"tier name collision at {name}")
                    choices[name] = choice
                    info = catalog.describe(choice, card_bytes=card, tier=name)
                    del info["shards"]
                    del info["resident_params"]
                    info["native_revision"] = catalog.native_revision(name, vision, mtp)
                    if edition in releases:
                        info["release"] = label
                        if info["native_revision"]:
                            ladder = edition + ("-vl" if vision else "") + ("-mtp" if mtp else "")
                            ladders.setdefault(ladder, []).append(name)
                    tiers[name] = info
    return tiers, choices, ladders


def _selection_budget(flags):
    require(("budget" in flags) != ("card" in flags), "select requires one of --budget and --card")
    if "budget" in flags:
        require("mode" not in flags, "--mode requires --card")
        return gb_bytes(flags["budget"]), None
    mode = flags.get("mode", "balanced")
    require("kv-reserve" not in flags, "--card already reserves space. Use --budget with --kv-reserve")
    for card, start, stop, _ in CARD_WINDOWS:
        if flags["card"] == str(card):
            caps = _card_caps(gb_bytes(start), gb_bytes(stop))
            require(mode in caps, "--mode must be kv, balanced or max")
            return caps[mode], card * GB
    raise ValueError("Supported --card sizes in GB are " + ", ".join(str(row[0]) for row in CARD_WINDOWS))


def main(argv=None):
    from getopt import GetoptError, gnu_getopt
    from .tessera_serving_pin_core import load_tessera_serving_runtime_pin, tessera_install_command
    from pathlib import Path
    import sys

    argv = sys.argv[1:] if argv is None else argv
    if "-h" in argv or "--help" in argv:
        print("""Usage: (LOCAL_PACKAGE_ROOT | --hub REPO_ID) select (--edition a16|fp8|blackwell | --platform TARGET)
       (--budget GB | --vram-budget GB | --card GB [--mode kv|balanced|max])
       [--release NAME] [--vision | --no-vision] [--mtp | --no-mtp] [--kv-reserve GB]
       [--output CHECKPOINT] [--acknowledge-engine-args]
       (LOCAL_PACKAGE_ROOT | --hub REPO_ID) diff BEFORE AFTER
       LOCAL_PACKAGE_ROOT verify [--spec SPEC]
LOCAL_PACKAGE_ROOT contains catalog/ and main/. Use --hub OWNER/MODEL to pin the catalog commit.
Use tier keys for diff, release labels for --release and native_revision for vLLM --revision.
Use --edition to plan by precision. Use --platform with a GPU ID to check its operators.
--budget and --vram-budget limit resident weight bytes only (decimal GB). They exclude KV cache and workspace.
--kv-reserve subtracts from this limit. --card uses a card window. The default mode is balanced.
Transfer estimates count file bytes. They exclude filesystem overhead and temporary Hub metadata.
Without --release, select gives the lowest-loss published point that fits the budget.
Independent optimum cases give the minimum loss at their sampled caps.
A named shared release can spend its configured B2 allowance to reduce repository storage.""")
        return
    try:
        hub = argv[:1] == ["--hub"]
        if hub:
            argv = argv[1:]
        require(len(argv) >= 2, "expected LOCAL_PACKAGE_ROOT or --hub REPO_ID and select, diff, or verify")
        repository, command, *args = argv
        value_flags = ("budget", "vram-budget", "card", "mode", "edition", "platform", "release", "kv-reserve", "output")
        select_options = (*[name + "=" for name in value_flags],
                          "vision", "no-vision", "mtp", "no-mtp", "acknowledge-engine-args")
        options, operands = gnu_getopt(args, "", select_options if command == "select" else
                                      ("spec=",) if command == "verify" else ())
        require(command in ("select", "diff", "verify") and len(operands) == (2 if command == "diff" else 0),
                "expected select, diff BEFORE AFTER, or verify")
        flags = {}
        for key, value in options:
            flag = key.removeprefix("--")
            flags[flag.removeprefix("no-").removeprefix("vram-")] = (
                value if flag in value_flags else not flag.startswith("no-"))
        if command == "select":
            budget, card = _selection_budget(flags)
            require(("edition" in flags) != ("platform" in flags), "select requires one of --edition and --platform")
            if "edition" in flags:
                tier = flags["edition"]
                require(tier in EDITIONS, f"invalid --edition {tier!r}")
            else:
                try:
                    tier = flags["platform"]
                    resolve_platform_tier(tier)
                except ValueError as exc:
                    raise ValueError(f"--platform: {exc}") from exc
        _, supported = _pinned_platform_contract()
        if command == "verify":
            from pkgutil import resolve_name

            shipcard = resolve_name("prismaquant.shipcard")

            require(not hub, "verify requires LOCAL_PACKAGE_ROOT")
            require(len(options) <= 1, "verify accepts one --spec")
            root = Path(repository)
            spec = Path(options[0][1]) if options else None
            revisions = verify_revision_trees(root, spec=spec, shipcard=shipcard)
            missing = sum(len(shipcard.unfilled_slots(shipcard.load_shipcard(root / name / SHIPCARD), model_dir=root / name))
                          for name, files in revisions.items() if SHIPCARD in files)
            print(f"Verified {len(revisions)} revision trees. {missing} unfilled shipcard slots.")
            return
        transfer = {}

        def report(phase, download, disk):
            sizes = dict(download_bytes=download, additional_disk_bytes=disk)
            if phase == "checkpoint":
                transfer.update(sizes)
            print(codec.text(dict(phase=phase, **sizes)), file=sys.stderr, flush=True)

        if hub:
            from .pact_checkpoint_files import HubFiles
            fetch = HubFiles(repository, report)
        else:
            root = Path(repository) / "catalog"
            require(root.is_dir(), "LOCAL_PACKAGE_ROOT must contain catalog/. Use --hub OWNER/MODEL for a Hub ID")
            fetch = root.joinpath
        catalog = CheckpointCatalog(Path(fetch(INDEX)).read_bytes(), Path(fetch(SENSITIVITY)).read_bytes())
        if hub:
            require(catalog.index.get("repo_id") == repository and catalog.index.get("catalog_revision") == "catalog"
                    and "common_engine_args" in catalog.index, "Hub catalog repo_id, revision or common_engine_args differ")
        if command == "diff":
            result = catalog.tier_diff(*operands)
        else:
            choice = catalog.select(budget, tier, vision=flags.get("vision", False),
                                    mtp=flags.get("mtp", False), release=flags.get("release"), kv_reserve_bytes=gb_bytes(flags.get("kv-reserve", "0")))
            result = catalog.describe(choice, card_bytes=card)
            result["shards"] = {name: catalog.shards[name] for name in choice.shards}
            offline = device_platform(tier) is None
            if offline:
                result.update(device_check="none", attested_platforms=sorted(set().union(*supported.values())))
            apple = offline and tier.strip().lower() not in EDITIONS
            if name := catalog.matching_tier(choice, flags.get("release")):
                revision = catalog.index["tiers"][name]["native_revision"]
                result.update(tier=name, native_revision=revision)
                apply_peak_memory(result, catalog.memory_receipts.get(name))
                if not apple and revision and (repo := catalog.index.get("repo_id")):
                    result["serve_command"] = serve_command(
                        repo, choice.required_engine_args, revision,
                        env=catalog.serving_env, enforce_eager=catalog.enforce_eager, **catalog.parallelism)
            if result["ple_host_bytes"] and not apple:
                result["ple_guidance"] = ("CPU offload uses host RAM. On UMA, CPU and GPU share RAM. "
                                          """CUDA disk offload: --engram-config '{"disk_offload":true}'""")
            if "output" in flags:
                dest = Path(flags["output"])
                catalog.materialize(choice, fetch, dest, report=report,
                                    acknowledge_engine_args=flags.get("acknowledge-engine-args", False))
                result.update(transfer)
                if not apple:
                    if "serve_command" in result:
                        result["hub_serve_command"] = result["serve_command"]
                    result["serve_command"] = serve_command(
                        str(dest.resolve()), choice.required_engine_args,
                        env=catalog.serving_env, enforce_eager=catalog.enforce_eager, **catalog.parallelism)
            else:
                files = catalog.selected_files(choice)
                download, disk = fetch.estimate(files) if hub else (0, sum(r["bytes"] for r in files.values()))
                result.update(download_bytes=download, additional_disk_bytes=disk + result.get("shared_alphabet_bytes", 0))
            if apple:
                result.update(serve_command=None, message="Tessera has no Apple Silicon serve runtime yet. "
                              "python -m tessera.metal_pull is transport only.")
        if hub:
            result["catalog_commit"] = fetch.revision
        print(codec.text(result))
    except (GetoptError, ImportError, KeyError, TypeError, ValueError, OSError) as exc:
        message = f"unknown name {exc}" if isinstance(exc, KeyError) else str(exc)
        if isinstance(exc, ImportError) and (not exc.name or exc.name.split(".")[0] == "tessera"):
            pin = load_tessera_serving_runtime_pin()
            message = f"Tessera commit {pin.commit} is required. Run {tessera_install_command(pin)}"
        print(f"{sys.argv[0]}: {message}", file=sys.stderr)
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
