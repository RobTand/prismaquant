"""Native smoke observations never construct original equality-measurement evidence."""
import copy
import errno
import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
import shutil
import sys
import tempfile
import types

import pytest

from prismaquant.digests import bytes_sha256hex
from prismaquant.shipcard import (
    _require_protected_path_chain, ensure_optional_slot, load_shipcard, open_shipcard, verify,
)
from tests.graph_receipt_fixtures import graph_fixture


@pytest.fixture
def protected_tmp(tmp_path):
    try:
        _require_protected_path_chain(tmp_path)
    except ValueError:
        with tempfile.TemporaryDirectory(prefix="pq-lv-", dir="/tmp") as directory:
            root = Path(directory)
            root.chmod(0o700)
            _require_protected_path_chain(root)
            yield root
        return
    yield tmp_path


@pytest.fixture
def native_graph(protected_tmp, monkeypatch):
    tmp_path = protected_tmp
    from prismaquant import validate_native_export as native

    model = tmp_path / "native"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"qwen3"}')
    (model / "model.safetensors").write_bytes(b"tiny native weights")
    open_shipcard(model, build={"achieved_bpp": {"value": 4.75}})
    ensure_optional_slot(model / "shipcard.json", "native_export.graph")
    producer, _ = graph_fixture(model, tensor_parallel_size=1)
    scope = producer["metrics"]["serve_scope"]

    @dataclass
    class Compilation:
        mode: int = 3
        custom_ops: list = field(default_factory=lambda: ["all"])
        cudagraph_capture_sizes: list = field(default_factory=lambda: [1, 2])

    config = types.SimpleNamespace(
        model_config=types.SimpleNamespace(model=str(model), max_model_len=8448),
        scheduler_config=types.SimpleNamespace(max_num_seqs=4),
        parallel_config=types.SimpleNamespace(
            tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1, data_parallel_rank=0,
            nnodes=1, node_rank=0, placement_group=None,
        ),
        speculative_config=None, compilation_config=Compilation(),
        kernel_config=types.SimpleNamespace(ir_op_priority={"rms_norm": ["native"]}),
    )
    observed_ranks = [{"rank": 0, "tensor_parallel_size": 1,
                       "image": scope["image"], "fabric": "none",
                       "runtime_src_sha256": scope["runtime_src_sha256"],
                       "model_config_sha256": scope["model_config_sha256"]}]
    calls = []

    class Engine:
        llm_engine = types.SimpleNamespace(vllm_config=config)

        def __init__(self, **kwargs):
            calls.append(copy.deepcopy(kwargs))
            config.model_config.model = kwargs["model"]
            config.model_config.tokenizer = kwargs["model"]
            config.model_config.hf_config_path = None
            tp = kwargs["tensor_parallel_size"]
            config.parallel_config.tensor_parallel_size = tp
            config.parallel_config.world_size = config.parallel_config.local_world_size = tp
            config.parallel_config.distributed_executor_backend = kwargs["distributed_executor_backend"]
            spec = kwargs["speculative_config"]
            if spec is not None:
                draft = spec.get("model")
                method = spec.get("method", "draft_model")
                config.speculative_config = types.SimpleNamespace(
                    **{**spec, "method": "mtp" if method == "qwen3_5_mtp" else method},
                    target_model_config=config.model_config,
                    draft_model_config=types.SimpleNamespace(model=draft, tokenizer=kwargs["model"]) if draft else None,
                )
            else:
                config.speculative_config = None
            if "compilation_config" in kwargs:
                kwargs["compilation_config"]["mutated_by_engine"] = True

        def apply_model(self, observer):
            return copy.deepcopy(observed_ranks)

        def generate(self, prompts, params):
            return [types.SimpleNamespace(prompt=prompts[0],
                outputs=[types.SimpleNamespace(text="native output")])]

    module = types.ModuleType("vllm")
    module.LLM = Engine
    module.SamplingParams = lambda **kwargs: kwargs
    monkeypatch.setitem(sys.modules, "vllm", module)
    monkeypatch.setattr(native, "_graph_image", lambda: scope["image"], raising=False)
    monkeypatch.setattr(native, "_graph_runtime_source_sha256",
                        lambda: scope["runtime_src_sha256"], raising=False)
    args = types.SimpleNamespace(
        graph_receipt=producer["metrics"]["graph_receipt_path"],
        compilation_config='{"mode":3,"cudagraph_capture_sizes":[1,2]}',
        max_model_len=9000, max_num_seqs=8, tensor_parallel_size=1,
        gpu_memory_utilization=0.5, max_new_tokens=16, prompt="native prompt",
        shipcard=str(model / "shipcard.json"), route_sweep_out=None,
    )
    return native, args, model, config, observed_ranks, calls
