"""Offline fixtures for serving-backed task_suite, witness, replay and ship-gate tests."""
from __future__ import annotations

import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import types

import requests
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from prismaquant.quality_replay import (
    OFFLINE_WITNESS_LIMITATION,
    SERVING_BACKEND_NAME,
    _raw_task_output_types,
    _task_tokenizer_files,
    require_serving_capabilities,
    verify_serving_backend_witness,
)
from prismaquant.quality_stage import artifact, evaluate_criteria
from prismaquant.streamed_model_identity import build_source_checkpoint_identity

TOKENIZER_FILENAMES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
)


def canonical_json_bytes(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _file_facts(raw: bytes) -> dict[str, object]:
    return {"sha256": _sha256_bytes(raw), "bytes": len(raw)}


def _build_safetensors_bytes(tensor_name: str, payload: bytes) -> bytes:
    header = canonical_json_bytes({
        tensor_name: {"dtype": "U8", "shape": [len(payload)], "data_offsets": [0, len(payload)]},
    })
    return len(header).to_bytes(8, "little") + header + payload


def _parse_safetensors_file(path: Path) -> tuple[bytes, int, dict[str, dict[str, object]]]:
    raw = path.read_bytes()
    header_len = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:8 + header_len])
    header.pop("__metadata__", None)
    return raw, 8 + header_len, header


def _build_tokenizer_witness_parts(tokenizer_dir: Path) -> tuple[dict, dict, dict, dict]:
    files_expected = {}
    files_witness = {}
    for name in TOKENIZER_FILENAMES:
        file_path = tokenizer_dir / name
        if not file_path.is_file():
            continue
        raw = file_path.read_bytes()
        facts = _file_facts(raw)
        files_expected[name] = facts
        content = json.loads(raw) if name.endswith(".json") else raw.decode()
        files_witness[name] = {**facts, "content": content}
    backend = files_witness["tokenizer.json"]["content"]
    raw_vocab = backend["model"]["vocab"]
    vocab = ({item[0]: i for i, item in enumerate(raw_vocab)}
             if isinstance(raw_vocab, list) else dict(raw_vocab))
    for item in backend.get("added_tokens", []):
        vocab[item["content"]] = item["id"]
    tok_cfg = files_witness.get("tokenizer_config.json", {}).get("content", {})
    special_map = files_witness.get("special_tokens_map.json", {}).get("content", {})
    special_ids = {}
    for label in ("bos", "eos", "pad", "unk", "sep", "cls", "mask"):
        declared = special_map.get(label + "_token", tok_cfg.get(label + "_token"))
        if isinstance(declared, dict):
            declared = declared.get("content")
        special_ids[label] = vocab.get(declared) if isinstance(declared, str) else None
    expected_tok = {
        "files": files_expected,
        "backend": backend,
        "vocab": vocab,
        "special_ids": special_ids,
    }
    witness_tok = {
        "files": files_witness,
        "backend": backend,
        "vocab": vocab,
        "special_ids": special_ids,
    }
    return expected_tok, witness_tok, vocab, special_ids


def write_witness_files(root: Path, witness: dict, expected: dict) -> tuple[dict[str, str], dict[str, str]]:
    witness_body = {k: v for k, v in witness.items() if k != "fingerprint"}
    signed = dict(witness_body, fingerprint=_sha256_bytes(canonical_json_bytes(witness_body)))
    witness_path = root / "witness.json"
    witness_raw = canonical_json_bytes(signed) + b"\n"
    witness_path.write_bytes(witness_raw)
    expected_path = root / "expected.json"
    expected_raw = canonical_json_bytes(expected) + b"\n"
    expected_path.write_bytes(expected_raw)
    publication = {"path": str(witness_path.resolve()), "sha256": _sha256_bytes(witness_raw)}
    expected_binding = {"path": str(expected_path.resolve()), "sha256": _sha256_bytes(expected_raw)}
    return publication, expected_binding


def make_serving_artifact_and_witness(
    root: Path,
    *,
    endpoint: str = "http://127.0.0.1:8158",
    served_alias: str = "tiny-tessera",
    attempt_id: str = "listener/boot/11/100",
    ranks: tuple[int, ...] = (0, 1),
    tessera_quant: bool = True,
    split_tokenizer: bool = True,
    model_dir: Path | None = None,
    tokenizer_dir: Path | None = None,
    weight_bytes: bytes = b"abcdef",
) -> dict[str, object]:
    """Build a real local checkpoint, tokenizer, and Tessera endpoint runtime witness."""
    root.mkdir(parents=True, exist_ok=True)
    served = model_dir if model_dir is not None else root / "artifact"
    if model_dir is None:
        served.mkdir(parents=True, exist_ok=True)
        cfg = {
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "vocab_size": 8,
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
        }
        if tessera_quant:
            cfg["quantization_config"] = {"quant_method": "tessera"}
        (served / "config.json").write_text(json.dumps(cfg))
        (served / "model.safetensors").write_bytes(_build_safetensors_bytes("weight", weight_bytes))
    tok_dir = tokenizer_dir if tokenizer_dir is not None else (
        root / "tokenizer" if split_tokenizer else served
    )
    if not (tok_dir / "tokenizer.json").is_file():
        tok_dir.mkdir(parents=True, exist_ok=True)
        tok = Tokenizer(WordLevel(
            {"<unk>": 0, "<pad>": 1, "a": 2, "b": 3, "c": 4, "d": 5, "q": 6, "x": 7},
            unk_token="<unk>",
        ))
        tok.pre_tokenizer = Whitespace()
        PreTrainedTokenizerFast(
            tokenizer_object=tok, unk_token="<unk>", pad_token="<pad>",
        ).save_pretrained(tok_dir)

    shard_files = sorted(served.glob("*.safetensors"))
    expected_artifacts = {}
    sources = {}
    tensor_payload_bytes = 0
    shard_tensors = []
    for shard_path in shard_files:
        raw, data_start, tensors = _parse_safetensors_file(shard_path)
        name = shard_path.name
        expected_artifacts[name] = _file_facts(raw)
        sources[name] = {**_file_facts(raw), "data_start": data_start, "tensors": tensors}
        for tensor_name, desc in tensors.items():
            start, end = desc["data_offsets"]
            tensor_payload_bytes += end - start
            shard_tensors.append((name, tensor_name, raw, data_start, start, end))

    expected_tok, witness_tok, _, _ = _build_tokenizer_witness_parts(tok_dir)
    host, boot_id, pid_text, ticks_text = attempt_id.split("/")
    owner = {
        "host": host,
        "boot_id": boot_id,
        "pid": int(pid_text),
        "start_ticks": int(ticks_text),
        "started_unix": 1,
    }
    request_id = "runtime-observation"
    rank_list = list(ranks)
    world_size = len(rank_list)
    rank_records = []
    for index, rank in enumerate(rank_list):
        inputs = []
        resident = {}
        for filename, tensor_name, raw, data_start, start, end in shard_tensors:
            total = end - start
            slice_start = start + (total * index) // world_size
            slice_end = start + (total * (index + 1)) // world_size
            if slice_end <= slice_start:
                slice_start, slice_end = start, end
            observed = _file_facts(raw[data_start + slice_start:data_start + slice_end])
            inputs.append({
                "file": filename,
                "tensor": tensor_name,
                "start": slice_start,
                "end": slice_end,
                "sha256": observed["sha256"],
                "source_sha256": observed["sha256"],
                "target": tensor_name,
                "loaded_unix": 3,
            })
            resident[tensor_name] = {**observed, "dtype": "U8", "shape": [slice_end - slice_start]}
        rank_records.append({
            "rank": rank,
            "world_size": world_size,
            "owner": dict(owner, pid=owner["pid"] + 10 + rank),
            "request_id": request_id,
            "observed_unix": 5,
            "models": [{
                "model_path": str(served),
                "load_started_unix": 2,
                "load_finished_unix": 3,
                "files": sources,
                "inputs": inputs,
                "resident": resident,
            }],
        })
    expected = {
        "endpoint": endpoint,
        "served_alias": served_alias,
        "attempt_id": attempt_id,
        "ranks": rank_list,
        "artifacts": expected_artifacts,
        "tokenizer": expected_tok,
    }
    witness = {
        "schema": "tessera.endpoint_runtime_witness.v1",
        "listener": {"endpoint": endpoint, "served_alias": served_alias, "owner": owner},
        "launch": {"attempt_id": attempt_id, "ranks": rank_list[:]},
        "lifetime": {"request_id": request_id, "started_unix": 4, "finished_unix": 6},
        "artifacts": rank_records,
        "tokenizer": {
            "path": str(tok_dir),
            "request_id": request_id,
            "observed_unix": 5,
            **witness_tok,
        },
        "byte_coverage": {
            "kind": "successful-loader-inputs-and-post-load-resident-state",
            "files": sorted(expected_artifacts),
            "tensor_payload_bytes": tensor_payload_bytes,
        },
        "qualification_scope": "runtime_byte_binding",
    }
    witness_root = root / "witness"
    witness_root.mkdir(parents=True, exist_ok=True)
    publication, expected_binding = write_witness_files(witness_root, witness, expected)
    return {
        "artifact_dir": served,
        "tokenizer_dir": tok_dir,
        "witness_root": witness_root,
        "publication": publication,
        "expected_binding": expected_binding,
        "expected": expected,
        "witness": witness,
    }


def make_serving_task_config(
    bundle: dict[str, object],
    *,
    base_url: str | None = None,
    tasks: list | None = None,
    capabilities: dict[str, bool] | None = None,
    criteria: list | None = None,
    limit: int | None = 1,
    extra_backend: dict | None = None,
) -> dict[str, object]:
    expected = bundle["expected"]
    backend = {
        "name": SERVING_BACKEND_NAME,
        "pretrained": str(bundle["artifact_dir"]),
        "base_url": base_url if base_url is not None else expected["endpoint"] + "/v1/completions",
        "served_alias": expected["served_alias"],
        "tokenizer": str(bundle["tokenizer_dir"]),
        "tokenizer_backend": "huggingface",
        "tokenized_requests": False,
        "batch_size": 1,
        "max_length": 64,
        "trust_remote_code": False,
        "capabilities": dict(capabilities) if capabilities is not None else {
            "prompt_echo": True,
            "token_logprobs": True,
            "loglikelihood_rolling": True,
            "generate_until": True,
        },
        "witness": {
            "publication": dict(bundle["publication"]),
            "expected": dict(bundle["expected_binding"]),
        },
    }
    if extra_backend:
        backend.update(extra_backend)
    return {
        "schema": "prismaquant.task_suite/1",
        "backend": backend,
        "tasks": tasks if tasks is not None else ["facts"],
        "sampling": {
            "limit": limit,
            "num_fewshot": 0,
            "random_seed": 0,
            "numpy_seed": 0,
            "torch_seed": 0,
            "fewshot_seed": 0,
        },
        "criteria": list(criteria) if criteria is not None else [
            {"metric": "facts/acc,none", "op": "ge", "threshold": 0.5},
        ],
    }


def make_serving_task_result(
    root: Path,
    config: dict[str, object],
    *,
    task_name: str = "facts",
    output_type: str = "multiple_choice",
    metric_name: str = "acc,none",
    metric_value: float = 1.0,
    config_sha256: str = "a" * 64,
) -> tuple[dict[str, object], Path]:
    backend = config["backend"]
    sampling = config["sampling"]
    raw = {
        "results": {
            task_name: {
                "name": task_name,
                "alias": task_name,
                "sample_len": sampling["limit"] or 1,
                metric_name: metric_value,
            },
        },
        "config": {
            "limit": sampling["limit"],
            "random_seed": sampling["random_seed"],
            "numpy_seed": sampling["numpy_seed"],
            "torch_seed": sampling["torch_seed"],
            "fewshot_seed": sampling["fewshot_seed"],
        },
        "n-samples": {task_name: {"original": sampling["limit"] or 1, "effective": sampling["limit"] or 1}},
        "n-shot": {task_name: sampling["num_fewshot"]},
        "versions": {task_name: "fixture"},
        "configs": {task_name: {"task": task_name, "output_type": output_type, "num_fewshot": sampling["num_fewshot"]}},
    }
    raw_path = root / "served_raw.lm_eval.json"
    raw_path.write_text(json.dumps(raw))
    metrics = {f"{task_name}/{metric_name}": metric_value}
    witness_summary = verify_serving_backend_witness(backend, prove_files=True)
    required = require_serving_capabilities(backend["capabilities"], _raw_task_output_types(raw, config))
    result = {
        "schema": "prismaquant.quality_stage/1",
        "stage": "task_suite",
        "configuration": {"schema": config["schema"], "sha256": config_sha256, "path": str(root / "config.json")},
        "measurement": {"status": "succeeded", "metric_kind": "task_metrics", "metrics": metrics, "error": None},
        "gate": evaluate_criteria(metrics, config["criteria"]),
        "identity": {
            "backend": {"lm-eval": "0.4.12", "torch": "0", "transformers": "0", "datasets": "0"},
            "backend_name": SERVING_BACKEND_NAME,
            "model": backend["pretrained"],
            "model_artifact": build_source_checkpoint_identity(Path(backend["pretrained"])),
            "base_url": backend["base_url"],
            "served_alias": backend["served_alias"],
            "capabilities": dict(backend["capabilities"]),
            "required_operations": required,
            "serving_witness": witness_summary,
            "tokenizer": backend["tokenizer"],
            "tokenizer_vocab_size": len(witness_summary["tokenizer_files"]),
            "tokenizer_files": _task_tokenizer_files(backend["tokenizer"]),
            "tokenizer_commit": None,
            "task_versions": raw["versions"],
            "task_configs": raw["configs"],
        },
        "population": {
            "device": "api",
            "tasks": [task_name],
            "samples": raw["n-samples"],
            "sampling": sampling,
            "skips": [],
        },
        "artifacts": [artifact(raw_path), dict(witness_summary["publication"])],
        "limitations": [
            OFFLINE_WITNESS_LIMITATION,
            "Task measurement through the serving API does not by itself establish GPU, native Tessera, or multi-host qualification.",
        ],
    }
    return result, raw_path


class LoopbackCompletionsServer:
    """Local loopback OpenAI /v1/completions server for offline protocol tests."""

    def __init__(
        self,
        *,
        honor_echo: bool = True,
        include_logprobs: bool = True,
        include_top_logprobs: bool = True,
        generated_text: str = "a",
    ) -> None:
        self.honor_echo = honor_echo
        self.include_logprobs = include_logprobs
        self.include_top_logprobs = include_top_logprobs
        self.generated_text = generated_text
        self.requests: list[dict[str, object]] = []
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def origin(self) -> str:
        assert self._server is not None
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    @property
    def base_url(self) -> str:
        return self.origin + "/v1/completions"

    def __enter__(self) -> "LoopbackCompletionsServer":
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                with parent._lock:
                    parent.requests.append({"path": self.path, "body": body})
                if self.path != "/v1/completions":
                    self.send_response(404)
                    self.end_headers()
                    return
                prompt = body.get("prompt", "")
                prompts = prompt if isinstance(prompt, list) and (not prompt or not isinstance(prompt[0], int)) else [prompt]
                echo = bool(body.get("echo", False))
                choices = []
                for idx, item in enumerate(prompts):
                    if echo:
                        tokens = item if isinstance(item, list) else str(item).split()
                        if not parent.include_logprobs:
                            choice = {"index": idx, "text": str(item), "logprobs": None, "finish_reason": "length"}
                        elif not parent.honor_echo:
                            choice = {
                                "index": idx,
                                "text": "x",
                                "logprobs": {
                                    "tokens": ["x"],
                                    "token_logprobs": [-0.5],
                                    "top_logprobs": [{"x": -0.5}] if parent.include_top_logprobs else [None],
                                },
                                "finish_reason": "length",
                            }
                        else:
                            # Score "a" higher than "b" so multiple-choice selects "a".
                            token_lps = [None]
                            top_lps = [None]
                            for tok in tokens[1:]:
                                lp = -0.1 if str(tok) in ("a", "2") else -2.0
                                token_lps.append(lp)
                                top_lps.append({str(tok): lp, "a": -0.1} if parent.include_top_logprobs else None)
                            token_lps.append(-0.3)
                            top_lps.append({"x": -0.3} if parent.include_top_logprobs else None)
                            choice = {
                                "index": idx,
                                "text": (str(item) + " x") if isinstance(item, str) else "x",
                                "logprobs": {
                                    "tokens": [str(t) for t in tokens] + ["x"],
                                    "token_logprobs": token_lps,
                                    "top_logprobs": top_lps,
                                },
                                "finish_reason": "length",
                            }
                    else:
                        choice = {
                            "index": idx,
                            "text": parent.generated_text,
                            "logprobs": None,
                            "finish_reason": "stop",
                        }
                    choices.append(choice)
                payload = json.dumps({
                    "id": "cmpl-loopback",
                    "object": "text_completion",
                    "model": body.get("model"),
                    "choices": choices,
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


def install_lm_eval_protocol_stub(monkeypatch, *, task_specs: dict[str, dict[str, object]]):
    """Install a local protocol-faithful lm_eval test stub using sys.modules."""
    recorded = {"local_completions_kwargs": [], "hflm_kwargs": []}

    class _TaskObj:
        def __init__(self, name: str, spec: dict[str, object]):
            self.task_name = name
            self.OUTPUT_TYPE = spec.get("output_type")
            self.config = dict(spec)

        def get_config(self, key: str):
            return self.config.get(key)

    class _TaskManager:
        pass

    def _get_task_dict(tasks, task_manager=None):
        result = {}
        for item in tasks:
            name = item if isinstance(item, str) else item["task"]
            spec = task_specs[name]
            if isinstance(spec, dict) and "group_members" in spec:
                result[name] = {
                    child_name: _TaskObj(child_name, child_spec)
                    for child_name, child_spec in spec["group_members"].items()
                }
            else:
                result[name] = _TaskObj(name, spec)
        return result

    class _LocalCompletionsAPI:
        def __init__(
            self,
            *,
            model=None,
            pretrained=None,
            base_url=None,
            tokenizer=None,
            tokenizer_backend="huggingface",
            batch_size=1,
            max_length=2048,
            trust_remote_code=False,
            seed=1234,
            tokenized_requests=True,
            timeout=30,
            **kwargs,
        ):
            recorded["local_completions_kwargs"].append({
                "model": model,
                "pretrained": pretrained,
                "base_url": base_url,
                "tokenizer": tokenizer,
                "tokenizer_backend": tokenizer_backend,
                "batch_size": batch_size,
                "max_length": max_length,
                "trust_remote_code": trust_remote_code,
                "seed": seed,
                "tokenized_requests": tokenized_requests,
                "timeout": timeout,
                **kwargs,
            })
            self.model = model or pretrained
            self.base_url = base_url
            self.tokenizer_backend = tokenizer_backend
            self.tokenized_requests = tokenized_requests
            self._seed = seed
            self.timeout = timeout
            self.tokenizer = AutoTokenizer.from_pretrained(
                tokenizer, trust_remote_code=trust_remote_code,
            )

        @staticmethod
        def parse_logprobs(outputs, tokens=None, ctxlens=None, **kwargs):
            res = []
            batch = outputs if isinstance(outputs, list) else [outputs]
            for out in batch:
                choices = sorted(out["choices"], key=lambda row: row["index"])
                for choice, ctxlen in zip(choices, ctxlens):
                    assert ctxlen > 0
                    tokens_logprobs = choice["logprobs"]["token_logprobs"][ctxlen:-1]
                    top_logprobs = choice["logprobs"]["top_logprobs"][ctxlen:-1]
                    is_greedy = all(tok == max(top.values()) for tok, top in zip(tokens_logprobs, top_logprobs))
                    res.append((sum(tokens_logprobs), is_greedy))
            return res

        @staticmethod
        def parse_generations(outputs, **kwargs):
            batch = outputs if isinstance(outputs, list) else [outputs]
            res = []
            for out in batch:
                ordered = sorted(out["choices"], key=lambda row: row["index"])
                res.extend(choice["text"] for choice in ordered)
            return res

        def _post(self, payload: dict) -> dict:
            response = requests.post(self.base_url, json=payload, timeout=self.timeout)
            response.raise_for_status()
            return response.json()

        def score_loglikelihood(self, context: str, continuation: str) -> tuple[float, bool]:
            ctx_ids = self.tokenizer(context, add_special_tokens=False).input_ids
            cont_ids = self.tokenizer(continuation, add_special_tokens=False).input_ids
            full_ids = ctx_ids + cont_ids
            prompt = full_ids if self.tokenized_requests else f"{context} {continuation}".strip()
            out = self._post({
                "model": self.model,
                "prompt": prompt,
                "temperature": 0,
                "max_tokens": 1,
                "logprobs": 1,
                "seed": self._seed,
                "echo": True,
            })
            return self.parse_logprobs(out, tokens=[full_ids], ctxlens=[len(ctx_ids)])[0]

        def run_generate(self, prompt: str, max_tokens: int = 8) -> str:
            out = self._post({
                "model": self.model,
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": 0,
                "stop": ["\n"],
                "seed": self._seed,
            })
            return self.parse_generations(out)[0]

    class _HFLM:
        def __init__(self, **kwargs):
            recorded["hflm_kwargs"].append(dict(kwargs))
            self.kwargs = kwargs
            self.model = types.SimpleNamespace(config=types.SimpleNamespace(_commit_hash=None))
            self.tokenizer = AutoTokenizer.from_pretrained(
                kwargs["tokenizer"], trust_remote_code=kwargs["trust_remote_code"],
            )

    def _simple_evaluate(
        *,
        model,
        tasks,
        num_fewshot=0,
        limit=None,
        random_seed=0,
        numpy_random_seed=0,
        torch_random_seed=0,
        fewshot_random_seed=0,
        log_samples=True,
        bootstrap_iters=0,
    ):
        del log_samples, bootstrap_iters
        results = {}
        n_samples = {}
        n_shot = {}
        versions = {}
        configs = {}
        for item in tasks:
            name = item if isinstance(item, str) else item["task"]
            spec = task_specs[name]
            output_type = spec["output_type"]
            if output_type in ("multiple_choice", "loglikelihood"):
                ll_a, _ = model.score_loglikelihood("q", "a")
                ll_b, _ = model.score_loglikelihood("q", "b")
                results[name] = {"acc,none": 1.0 if ll_a > ll_b else 0.0}
            elif output_type == "loglikelihood_rolling":
                ll, _ = model.score_loglikelihood("q", "a c")
                results[name] = {"word_perplexity,none": float(abs(ll))}
            elif output_type == "generate_until":
                generated = model.run_generate("q")
                results[name] = {"exact_match,none": 1.0 if generated.strip() == "a" else 0.0}
            else:
                raise ValueError(f"unsupported stub output_type {output_type!r}")
            eff = limit if limit is not None else 1
            n_samples[name] = {"original": eff, "effective": eff}
            n_shot[name] = num_fewshot
            versions[name] = "stub-1"
            configs[name] = {"task": name, "output_type": output_type, "num_fewshot": num_fewshot}
        return {
            "results": results,
            "config": {
                "limit": limit,
                "random_seed": random_seed,
                "numpy_seed": numpy_random_seed,
                "torch_seed": torch_random_seed,
                "fewshot_seed": fewshot_random_seed,
            },
            "n-samples": n_samples,
            "n-shot": n_shot,
            "versions": versions,
            "configs": configs,
        }

    lm_eval_mod = types.ModuleType("lm_eval")
    lm_eval_mod.simple_evaluate = _simple_evaluate
    tasks_mod = types.ModuleType("lm_eval.tasks")
    tasks_mod.TaskManager = _TaskManager
    tasks_mod.get_task_dict = _get_task_dict
    models_mod = types.ModuleType("lm_eval.models")
    openai_mod = types.ModuleType("lm_eval.models.openai_completions")
    openai_mod.LocalCompletionsAPI = _LocalCompletionsAPI
    hf_mod = types.ModuleType("lm_eval.models.huggingface")
    hf_mod.HFLM = _HFLM
    utils_mod = types.ModuleType("lm_eval.utils")
    utils_mod.handle_non_serializable = str

    for mod_name, mod in (
        ("lm_eval", lm_eval_mod),
        ("lm_eval.tasks", tasks_mod),
        ("lm_eval.models", models_mod),
        ("lm_eval.models.openai_completions", openai_mod),
        ("lm_eval.models.huggingface", hf_mod),
        ("lm_eval.utils", utils_mod),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod)
    return recorded
