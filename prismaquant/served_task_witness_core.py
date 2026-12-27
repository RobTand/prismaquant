"""Core offline witness reader and verifier shared by CLI and task quality replay."""
from __future__ import annotations

import math
import os
from pathlib import Path
from urllib.parse import urlsplit

from .contract_checks import Contract, strict_json_loads
from .checkpoint_identity import SourceSnapshot
from .digests import DIRECT_ASCII_STRICT, IncrementalSha256, bytes_sha256hex, file_digest_sha256hex, is_sha256hex
from .file_identity import file_stat_signature
from .staged_manifest import open_regular


_stw_require = Contract(ValueError).require

VERDICT_SCHEMA = "prismaquant.endpoint_witness_verdict.v1"
SCHEMA = "prismaquant.endpoint_runtime_witness.v1"
COVERAGE = "successful-loader-inputs-and-post-load-resident-state"
QUALIFICATION_SCOPE = "runtime_byte_binding"
TOKENIZER_NAMES = ("tokenizer.json", "tokenizer_config.json", "vocab.json",
                   "merges.txt", "special_tokens_map.json")
# ByteLevel flags that no token ID depends on. A pre-tokenizer's `trim_offsets` only
# shapes reported offsets, and the ByteLevel decoder ignores every flag it carries.
# transformers rewrites them after loading `tokenizer.json`; the `tokenizers` library
# alone reproduces the file exactly.
# A pre-tokenizer's `add_prefix_space` and `use_regex` stay exact, because they change IDs.
BYTE_LEVEL_UNREAD_FLAGS = {"pre_tokenizer": ("trim_offsets",),
                           "decoder": ("add_prefix_space", "trim_offsets", "use_regex")}
DTYPE_BYTES = {"BOOL": 1, "I8": 1, "U8": 1, "I16": 2, "U16": 2, "I32": 4, "U32": 4,
               "I64": 8, "U64": 8, "F16": 2, "BF16": 2, "F32": 4, "F64": 8,
               "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1}


def _stw_fields(value, names, where):
    _stw_require(isinstance(value, dict), f"{where} is not an object")
    _stw_require(set(value) == set(names), f"{where} fields differ from {sorted(names)}")


def _stw_text(value, where):
    _stw_require(isinstance(value, str) and value, f"{where} is not non-empty text")


def _stw_sha(value, where):
    _stw_require(is_sha256hex(value), f"{where} is not sha256")


def _stw_number(value, where):
    _stw_require(type(value) in (float, int) and math.isfinite(value) and value > 0,
            f"{where} is not a positive finite time")


def _stw_relative(name):
    _stw_text(name, "file name")
    _stw_require(not name.startswith("/") and "\\" not in name
            and all(p not in ("", ".", "..") for p in name.split("/")),
            f"file name {name!r} is not relative")


def _stw_owner(value):
    _stw_fields(value, ("host", "boot_id", "pid", "start_ticks", "started_unix"), "process owner")
    _stw_text(value["host"], "owner host")
    _stw_text(value["boot_id"], "owner boot_id")
    for key in ("pid", "start_ticks"):
        _stw_require(type(value[key]) is int and value[key] > 0, f"owner {key} is not positive")
    _stw_number(value["started_unix"], "owner started_unix")


def _stw_attempt_id(value):
    _stw_owner(value)
    return f"{value['host']}/{value['boot_id']}/{value['pid']}/{value['start_ticks']}"


def _stw_fingerprint(receipt):
    return DIRECT_ASCII_STRICT.sha256({k: v for k, v in receipt.items() if k != "fingerprint"})


def _stw_tokenizer_vocab(backend):
    model = backend["model"]
    vocab = model["vocab"]
    if isinstance(vocab, list):  # Unigram vocabulary: [token, score], in ID order.
        vocab = {item[0]: i for i, item in enumerate(vocab)}
    _stw_require(isinstance(vocab, dict) and vocab, "tokenizer backend has no vocabulary")
    vocab = dict(vocab)
    for item in backend.get("added_tokens", []):
        vocab[item["content"]] = item["id"]
    _stw_require(all(isinstance(k, str) and type(v) is int and v >= 0 for k, v in vocab.items()),
            "tokenizer vocabulary has an invalid token ID")
    _stw_require(len(set(vocab.values())) == len(vocab), "tokenizer vocabulary repeats an ID")
    return vocab


def _stw_token_identity(backend):
    """The backend without the ByteLevel flags in BYTE_LEVEL_UNREAD_FLAGS."""
    _stw_require(isinstance(backend, dict), "tokenizer backend is not an object")
    def strip(node, flags):
        if not isinstance(node, dict):
            return node
        node = dict(node)
        if node.get("type") == "ByteLevel":
            for flag in flags:
                node.pop(flag, None)
        for key in ("pretokenizers", "decoders"):
            if isinstance(node.get(key), list):
                node[key] = [strip(child, flags) for child in node[key]]
        return node
    result = dict(backend)
    for slot, flags in BYTE_LEVEL_UNREAD_FLAGS.items():
        if slot in result:
            result[slot] = strip(result[slot], flags)
    return result


def _stw_file_fact(value, where):
    _stw_fields(value, ("sha256", "bytes", "dtype", "shape"), where)
    _stw_sha(value["sha256"], where)
    _stw_require(type(value["bytes"]) is int and value["bytes"] > 0, f"{where} bytes is not positive")
    _stw_text(value["dtype"], f"{where} dtype")
    _stw_require(isinstance(value["shape"], list) and all(type(n) is int and n > 0 for n in value["shape"])
            and value["bytes"] % math.prod(value["shape"]) == 0, f"{where} shape has invalid byte bounds")


def _stw_check_join(receipt):
    _stw_fields(receipt, ("schema", "listener", "launch", "lifetime", "artifacts", "tokenizer",
                     "byte_coverage", "qualification_scope", "fingerprint"), "receipt")
    _stw_require(receipt["schema"] == SCHEMA, "receipt schema is not supported")
    listener, launch, lifetime = receipt["listener"], receipt["launch"], receipt["lifetime"]
    _stw_fields(listener, ("endpoint", "served_alias", "owner"), "listener")
    _stw_owner(listener["owner"])
    _stw_text(listener["served_alias"], "listener alias")
    parsed = urlsplit(listener["endpoint"])
    _stw_require(parsed.scheme in ("http", "https") and parsed.hostname and parsed.port
            and parsed.path in ("", "/") and not parsed.username and not parsed.query
            and not parsed.fragment, "listener endpoint is not a direct HTTP address")
    _stw_fields(launch, ("attempt_id", "ranks"), "launch")
    _stw_require(launch["attempt_id"] == _stw_attempt_id(listener["owner"]),
            "launch attempt differs from the observed listener process")
    _stw_fields(lifetime, ("request_id", "started_unix", "finished_unix"), "lifetime")
    _stw_text(lifetime["request_id"], "lifetime request_id")
    _stw_number(lifetime["started_unix"], "lifetime started_unix")
    _stw_number(lifetime["finished_unix"], "lifetime finished_unix")
    _stw_require(listener["owner"]["started_unix"] <= lifetime["started_unix"] <= lifetime["finished_unix"],
            "listener observation is outside its process lifetime")
    ranks = launch["ranks"]
    _stw_require(isinstance(ranks, list) and ranks and all(type(r) is int for r in ranks)
            and ranks == list(range(len(ranks))), "launch ranks do not cover the complete world")
    artifacts = receipt["artifacts"]
    _stw_require(isinstance(artifacts, list) and len(artifacts) == len(ranks), "artifact ranks are incomplete")
    _stw_require([a["rank"] for a in artifacts] == ranks, "artifact ranks differ from launch ranks")
    common_files = None
    consumed = {}
    process_owners = set()
    for rank in artifacts:
        storage_field = ("unique_resident_bytes",) if "unique_resident_bytes" in rank else ()
        _stw_fields(rank, ("rank", "world_size", "owner", "request_id", "observed_unix", "models", *storage_field), "rank")
        _stw_require(type(rank["rank"]) is int and type(rank["world_size"]) is int
                and rank["world_size"] == len(ranks), "rank world size is inconsistent")
        _stw_owner(rank["owner"])
        process_key = _stw_attempt_id(rank["owner"])
        _stw_require(process_key not in process_owners, "two ranks name the same worker process")
        process_owners.add(process_key)
        _stw_require(rank["request_id"] == lifetime["request_id"], "rank observation mixes runtime requests")
        _stw_number(rank["observed_unix"], "rank observed_unix")
        _stw_require(lifetime["started_unix"] <= rank["observed_unix"] <= lifetime["finished_unix"],
                "rank observation is outside the runtime observation lifetime")
        _stw_require(isinstance(rank["models"], list) and rank["models"], "rank has no loaded model")
        if storage_field:
            sizes = [model.get("storage", {}).get("unique_resident_bytes") for model in rank["models"]]
            unique = rank["unique_resident_bytes"]
            _stw_require(all(type(n) is int and n > 0 for n in sizes) and type(unique) is int
                    and max(sizes) <= unique <= sum(sizes), "worker unique resident bytes differ from model storage")
        rank_files = {}
        for model in rank["models"]:
            storage_fields = ("storage",) if "storage" in model else ()
            _stw_fields(model, ("model_path", "load_started_unix", "load_finished_unix", "files", "inputs", "resident",
                           *storage_fields), "loaded model")
            if storage_fields:
                storage = model["storage"]
                total = storage["unique_resident_bytes"]
                _stw_require(type(total) is int and total > 0, "invalid unique resident bytes")
                if "tied_vocab" in storage:
                    vocab = storage["tied_vocab"]
                    owners = vocab["owner_ids"]
                    _stw_require(len(owners) == 2 and type(owners[0]) is int and owners[0] == owners[1],
                            "tied vocabulary owners differ")
                    _stw_sha(vocab["storage_id"], "tied vocabulary storage identity")
                    _stw_require(0 < vocab["unique_resident_bytes"] <= total and vocab["retained_bf16_table_bytes"] == 0,
                            "tied vocabulary storage size is invalid")
            _stw_text(model["model_path"], "loaded model path")
            _stw_number(model["load_started_unix"], "model load start")
            _stw_number(model["load_finished_unix"], "model load finish")
            _stw_require(rank["owner"]["started_unix"] <= model["load_started_unix"]
                    <= model["load_finished_unix"] <= lifetime["started_unix"],
                    "loaded byte observation is outside the worker process lifetime")
            _stw_require(isinstance(model["files"], dict) and model["files"], "loaded model has no source files")
            for name, source in model["files"].items():
                _stw_relative(name)
                _stw_fields(source, ("sha256", "bytes", "data_start", "tensors"), "loaded source")
                _stw_sha(source["sha256"], "loaded source digest")
                _stw_require(type(source["bytes"]) is int and type(source["data_start"]) is int
                        and 8 < source["data_start"] < source["bytes"], "source file has invalid byte bounds")
                _stw_require(isinstance(source["tensors"], dict) and source["tensors"], "source file has no tensor roster")
                ranges = []
                for tensor_name, descriptor in source["tensors"].items():
                    _stw_text(tensor_name, "source tensor name")
                    _stw_fields(descriptor, ("dtype", "shape", "data_offsets"), "source tensor")
                    _stw_text(descriptor["dtype"], "source dtype")
                    _stw_require(isinstance(descriptor["shape"], list)
                            and all(type(n) is int and n >= 0 for n in descriptor["shape"]), "source tensor shape is invalid")
                    bounds = descriptor["data_offsets"]
                    _stw_require(isinstance(bounds, list) and len(bounds) == 2
                            and all(type(n) is int for n in bounds) and 0 <= bounds[0] <= bounds[1]
                            <= source["bytes"] - source["data_start"], "source tensor offsets are invalid")
                    _stw_require(descriptor["dtype"] in DTYPE_BYTES
                            and math.prod(descriptor["shape"]) * DTYPE_BYTES[descriptor["dtype"]]
                            == bounds[1] - bounds[0], "source dtype or shape differs from byte bounds")
                    ranges.append(bounds)
                cursor = 0
                for start, end in sorted(ranges):
                    _stw_require(start == cursor, "source tensor roster has incomplete byte coverage")
                    cursor = end
                _stw_require(cursor + source["data_start"] == source["bytes"], "source tensor roster omits file bytes")
                _stw_require(name not in rank_files or rank_files[name] == source, "rank sources disagree on file bytes")
                rank_files[name] = source
            _stw_require(isinstance(model["resident"], dict) and model["resident"], "model has no resident byte observations")
            for name, fact in model["resident"].items():
                _stw_text(name, "resident tensor name")
                _stw_file_fact(fact, "resident tensor")
            _stw_require(isinstance(model["inputs"], list) and model["inputs"], "model has no successful loader inputs")
            for item in model["inputs"]:
                _stw_fields(item, ("file", "tensor", "start", "end", "sha256", "source_sha256", "target", "loaded_unix"),
                       "loader input")
                _stw_require(item["file"] in model["files"], "loader input names an unrelated source file")
                source = model["files"][item["file"]]
                _stw_require(item["tensor"] in source["tensors"], "loader input names an unrelated source tensor")
                start, end = source["tensors"][item["tensor"]]["data_offsets"]
                _stw_require(type(item["start"]) is int and type(item["end"]) is int
                        and start <= item["start"] < item["end"] <= end, "loader input has invalid byte bounds")
                _stw_text(item["target"], "loader target")
                _stw_sha(item["sha256"], "loader input digest")
                _stw_require(item["sha256"] == item["source_sha256"], "loaded input bytes differ from source bytes")
                _stw_number(item["loaded_unix"], "loaded input time")
                _stw_require(model["load_started_unix"] <= item["loaded_unix"] <= model["load_finished_unix"],
                        "loader input is outside its load lifetime")
                consumed.setdefault((item["file"], item["tensor"]), []).append((item["start"], item["end"]))
        if common_files is None:
            common_files = rank_files
        _stw_require(rank_files == common_files, "serving ranks disagree on loaded artifact files")
    payload_bytes = 0
    for name, source in common_files.items():
        for tensor_name, descriptor in source["tensors"].items():
            start, end = descriptor["data_offsets"]
            cursor = start
            for left, right in sorted(consumed.get((name, tensor_name), [])):
                _stw_require(left <= cursor, f"incomplete loaded byte coverage for {name}:{tensor_name}")
                cursor = max(cursor, right)
            _stw_require(cursor == end, f"incomplete loaded byte coverage for {name}:{tensor_name}")
            payload_bytes += end - start
    expected_coverage = {"kind": COVERAGE, "files": sorted(common_files), "tensor_payload_bytes": payload_bytes}
    _stw_require(isinstance(receipt["byte_coverage"], dict)
            and type(receipt["byte_coverage"].get("tensor_payload_bytes")) is int
            and receipt["byte_coverage"] == expected_coverage, "byte_coverage differs from observed loader inputs")
    tokenizer = receipt["tokenizer"]
    _stw_fields(tokenizer, ("path", "request_id", "observed_unix", "files", "backend", "vocab", "special_ids"), "tokenizer")
    _stw_text(tokenizer["path"], "server tokenizer path")
    _stw_require(tokenizer["request_id"] == lifetime["request_id"], "tokenizer observation mixes runtime requests")
    _stw_number(tokenizer["observed_unix"], "tokenizer observed_unix")
    _stw_require(lifetime["started_unix"] <= tokenizer["observed_unix"] <= lifetime["finished_unix"],
            "tokenizer observation is outside the runtime observation lifetime")
    _stw_require(isinstance(tokenizer["files"], dict) and "tokenizer.json" in tokenizer["files"], "tokenizer byte evidence is incomplete")
    for name, fact in tokenizer["files"].items():
        _stw_require(name in TOKENIZER_NAMES, "tokenizer source file is not supported")
        _stw_fields(fact, ("sha256", "bytes", "content"), "tokenizer source")
        _stw_sha(fact["sha256"], "tokenizer source digest")
        _stw_require(type(fact["bytes"]) is int and fact["bytes"] > 0, "tokenizer source size is invalid")
    _stw_require(_stw_token_identity(tokenizer["backend"]) == _stw_token_identity(tokenizer["files"]["tokenizer.json"]["content"]),
            "loaded tokenizer backend differs from tokenizer bytes")
    _stw_require(tokenizer["vocab"] == _stw_tokenizer_vocab(tokenizer["backend"]),
            "loaded tokenizer mapping differs from tokenizer bytes")
    config = tokenizer["files"].get("tokenizer_config.json", {}).get("content", {})
    special_map = tokenizer["files"].get("special_tokens_map.json", {}).get("content", {})
    _stw_fields(tokenizer["special_ids"], ("bos", "eos", "pad", "unk", "sep", "cls", "mask"), "tokenizer special IDs")
    for label, value in tokenizer["special_ids"].items():
        if value is None:
            continue
        declared = special_map.get(label + "_token", config.get(label + "_token"))
        if isinstance(declared, dict):
            declared = declared.get("content")
        _stw_require(type(value) is int and isinstance(declared, str)
                and tokenizer["vocab"].get(declared) == value, "loaded tokenizer special ID differs from tokenizer bytes")
    _stw_require(receipt["qualification_scope"] == QUALIFICATION_SCOPE,
            "receipt overstates its qualification scope")
    _stw_require(receipt["fingerprint"] == _stw_fingerprint(receipt), "receipt fingerprint differs from its bytes")
    return common_files


def _stw_check_expected_files(expected, observed, where):
    _stw_require(isinstance(expected, dict) and expected, f"{where} has no file bytes")
    for name, fact in expected.items():
        _stw_relative(name)
        _stw_fields(fact, ("sha256", "bytes"), f"{where} file {name}")
        _stw_sha(fact["sha256"], f"{where} file {name}")
        _stw_require(type(fact["bytes"]) is int and fact["bytes"] > 0,
                f"{where} file {name} bytes is not positive")
    actual = {name: {key: fact[key] for key in ("sha256", "bytes")}
              for name, fact in observed.items()}
    _stw_require(expected == actual, f"{where} file bytes differ from runtime observations")


def check_expectations(receipt, expected):
    """Check consumer facts without using them as runtime observations."""
    require_witness_integer_token_ids(receipt, "serving witness")
    require_witness_integer_token_ids(expected, "expected")
    sources = _stw_check_join(receipt)
    _stw_fields(expected, ("endpoint", "served_alias", "artifacts", "tokenizer", "attempt_id", "ranks"),
           "expected facts")
    for key, actual, where in (
        ("endpoint", receipt["listener"]["endpoint"], "endpoint"),
        ("served_alias", receipt["listener"]["served_alias"], "alias"),
        ("attempt_id", receipt["launch"]["attempt_id"], "attempt"),
    ):
        _stw_text(expected[key], f"expected {where}")
        _stw_require(expected[key] == actual, f"expected {where} differs from runtime observations")
    ranks = expected["ranks"]
    _stw_require(isinstance(ranks, list) and ranks and all(type(rank) is int for rank in ranks)
            and ranks == list(range(len(ranks))), "expected ranks do not cover the complete world")
    _stw_require(ranks == receipt["launch"]["ranks"], "receipt ranks differ from expected ranks")
    _stw_check_expected_files(expected["artifacts"], sources, "expected artifact")
    tokenizer = expected["tokenizer"]
    _stw_fields(tokenizer, ("files", "backend", "vocab", "special_ids"), "expected tokenizer")
    _stw_check_expected_files(tokenizer["files"], receipt["tokenizer"]["files"], "expected tokenizer")
    for key in ("backend", "vocab", "special_ids"):
        # Canonical JSON keeps booleans distinct from integer token IDs.
        _stw_require(DIRECT_ASCII_STRICT.text(tokenizer[key]) == DIRECT_ASCII_STRICT.text(receipt["tokenizer"][key]),
                f"expected tokenizer {key} differs from runtime observations")


def _stw_range_digest(handle, offset, size):
    handle.seek(offset)
    digest = IncrementalSha256()
    while size:
        block = handle.read(min(size, 8 << 20))
        _stw_require(block, "artifact tensor bytes ended before the loaded input")
        digest.update(block)
        size -= len(block)
    return digest.hexdigest()


def _stw_prove_files(receipt, served_dir, tokenizer_dir):
    root = Path.cwd() / served_dir
    token_root = Path.cwd() / tokenizer_dir if tokenizer_dir is not None else root
    view = SourceSnapshot(root, lambda path: file_stat_signature(path.lstat()))
    view.watch(token_root)
    sources, inputs = {}, {}
    for rank in receipt["artifacts"]:
        for model in rank["models"]:
            sources.update(model["files"])
            for item in model["inputs"]:
                inputs.setdefault(item["file"], []).append(item)
    for name, fact in sources.items():
        path = root / name
        _stw_require(path.resolve().is_relative_to(root.resolve()) and not path.is_symlink(),
                "source file escapes the artifact directory")
        view.watch(path)
        with os.fdopen(open_regular(path), "rb") as handle:
            _stw_require(os.fstat(handle.fileno()).st_size == fact["bytes"]
                    and file_digest_sha256hex(handle) == fact["sha256"],
                    "artifact file bytes differ from loaded source")
            handle.seek(0)
            length = int.from_bytes(handle.read(8), "little")
            _stw_require(length + 8 == fact["data_start"], "artifact header size differs from the loaded source")
            header = load_witness_evidence_json(handle.read(length), "artifact header")
            header.pop("__metadata__", None)
            _stw_require(header == fact["tensors"], "artifact tensor roster differs from the loaded source")
            observed = {}
            for item in inputs.get(name, ()):
                bounds = start, end = item["start"], item["end"]
                if bounds not in observed:
                    observed[bounds] = _stw_range_digest(handle, fact["data_start"] + start, end - start)
                _stw_require(observed[bounds] == item["sha256"], "artifact tensor bytes differ from loaded input")
    for name, fact in receipt["tokenizer"]["files"].items():
        path = token_root / name
        _stw_require(not path.is_symlink(), "tokenizer file is a symlink")
        view.watch(path)
        raw = read_witness_evidence_file(path)
        _stw_require(len(raw) == fact["bytes"] and bytes_sha256hex(raw) == fact["sha256"],
                "tokenizer file bytes differ from server observations")
        content = load_witness_evidence_json(raw, name) if name.endswith(".json") else raw.decode()
        _stw_require(DIRECT_ASCII_STRICT.text(content) == DIRECT_ASCII_STRICT.text(fact["content"]),
                "tokenizer source content differs from its bytes")
    view.require_unchanged()


def verify_recorded_witness(receipt, *, expected, served_dir=None, tokenizer_dir=None):
    """Return a refusal, or None after recorded proof. Prove no current endpoint."""
    try:
        check_expectations(receipt, expected)
        _stw_require(served_dir is not None, "no artifact directory proves the loaded bytes")
        _stw_prove_files(receipt, served_dir, tokenizer_dir)
    except (ValueError, KeyError, TypeError, AttributeError, OSError, OverflowError, IndexError) as exc:
        return f"REFUSED: {exc}"
    return None


def read_witness_evidence_file(filename: Path | str) -> bytes:
    with os.fdopen(open_regular(Path.cwd() / filename), "rb") as stream:
        return stream.read()


def load_witness_evidence_json(raw: bytes, label: str):
    return strict_json_loads(
        raw,
        duplicate=lambda key: ValueError(f"{label} has a duplicate key: {key}"),
        constant=lambda value: ValueError(f"{label} has a nonfinite value: {value}"),
    )


def require_witness_integer_token_ids(evidence: object, label: str) -> None:
    if not isinstance(evidence, dict) or not isinstance(tokenizer := evidence.get("tokenizer"), dict):
        return
    for field in ("vocab", "special_ids"):
        ids = tokenizer.get(field)
        if isinstance(ids, dict) and any(
            type(value) is not int and (field != "special_ids" or value is not None)
            for value in ids.values()
        ):
            raise ValueError(f"{label} tokenizer {field} requires integer token IDs")


def load_served_task_witness_expected(binding: dict[str, str]) -> dict[str, object]:
    """Read and authenticate an independently bound expected-facts document."""
    if (not isinstance(binding, dict) or set(binding) != {"path", "sha256"}
            or not isinstance(binding["path"], str) or not binding["path"]
            or not isinstance(binding["sha256"], str) or not binding["sha256"]):
        raise ValueError("serving witness expected facts require a bound path and SHA-256")
    raw = read_witness_evidence_file(binding["path"])
    if bytes_sha256hex(raw) != binding["sha256"]:
        raise ValueError("serving witness expected facts owned bytes identity mismatch")
    expected = load_witness_evidence_json(raw, "expected facts")
    if not isinstance(expected, dict):
        raise ValueError("expected facts must be a JSON object")
    require_witness_integer_token_ids(expected, "expected")
    return expected


def verify_witness_publication(
    publication: dict[str, str], *, expected: dict[str, object],
    served_dir: Path | str | None = None, tokenizer_dir: Path | str | None = None,
    prove_files: bool = True, require_runtime=None,
) -> dict[str, object]:
    """Verify the producer's witness and return its recorded binding summary.

    When ``prove_files`` is True (the default), verifies both recorded launch
    expectations and current artifact/tokenizer file bytes on disk. When False
    (dev-mode offline replay only), verifies owned witness bytes, full receipt
    join, fingerprint, and independent expectations without rehashing checkpoint
    files on disk. Neither mode verifies a currently loaded listener.
    """
    if (not isinstance(publication, dict) or set(publication) != {"path", "sha256"}
            or not isinstance(publication["path"], str) or not publication["path"]
            or not isinstance(publication["sha256"], str) or not publication["sha256"]):
        raise ValueError("serving witness requires a bound path and SHA-256")
    raw = read_witness_evidence_file(publication["path"])
    if bytes_sha256hex(raw) != publication["sha256"]:
        raise ValueError("serving witness owned bytes identity mismatch")
    receipt = load_witness_evidence_json(raw, "serving witness")
    require_witness_integer_token_ids(receipt, "serving witness")
    require_witness_integer_token_ids(expected, "expected")
    coverage = receipt.get("byte_coverage") if isinstance(receipt, dict) else None
    if (isinstance(coverage, dict) and "tensor_payload_bytes" in coverage
            and type(coverage["tensor_payload_bytes"]) is not int):
        raise ValueError("serving witness tensor_payload_bytes must be an integer")
    if require_runtime is not None:
        require_runtime()

    if prove_files:
        reason = verify_recorded_witness(receipt, expected=expected, served_dir=served_dir,
                                         tokenizer_dir=tokenizer_dir)
        if reason is not None:
            raise ValueError(reason)
    else:
        try:
            check_expectations(receipt, expected)
        except (ValueError, KeyError, TypeError, AttributeError, OSError, OverflowError, IndexError) as exc:
            raise ValueError(f"REFUSED: {exc}") from exc
    return {
        "schema": receipt["schema"],
        "publication": {
            "path": str((Path.cwd() / publication["path"]).resolve()),
            "sha256": publication["sha256"],
        },
        "endpoint": receipt["listener"]["endpoint"],
        "served_alias": receipt["listener"]["served_alias"],
        "attempt_id": receipt["launch"]["attempt_id"],
        "ranks": list(receipt["launch"]["ranks"]),
        "fingerprint": receipt["fingerprint"],
        "artifact_files": {
            name: {"sha256": fact["sha256"], "bytes": fact["bytes"]}
            for name, fact in sorted(expected["artifacts"].items())
        },
        "tokenizer_files": {
            name: {"sha256": fact["sha256"], "bytes": fact["bytes"]}
            for name, fact in sorted(expected["tokenizer"]["files"].items())
        },
        "qualification_scope": receipt["qualification_scope"],
        "proof_scope": "recorded_runtime_byte_binding",
        "verification_mode": "offline",
        "current_endpoint_verified": False,
    }
