"""Real resident source delivery uses the published decoder and memory guard."""
from __future__ import annotations

import importlib
import os
import sys
from threading import Event

import pytest
import torch

from prismaquant import memory_management as memory
from prismaquant import streaming_model as owner
from tests.native_source_contract_fixtures import (
    producer_source as _source, producer_cpu_guard as _cpu_guard,
)
import json
from safetensors.torch import load_file, save_file
import threading
from prismaquant import layer_streaming as decoder
from tests.native_source_contract_fixtures import (
    producer_cpu_guard, producer_source,
)


def _load(root, tmp_path, guard, *, dtype=torch.bfloat16, requires_grad=False, device="cpu"):
    return owner.load_resident_source_model(
        str(root), device=torch.device(device), dtype=dtype,
        offload_folder=str(tmp_path / "offload"), resource_check=guard.check,
        attn_implementation="eager", requires_grad=requires_grad)


def _check_values(model, expected, dtype, requires_grad):
    plan = owner._model_tensor_dtypes(model, dtype)
    for name, parameter in model.named_parameters():
        wanted = expected[name].to(dtype=plan.get(name, dtype), device=parameter.device)
        assert not parameter.is_meta, name
        assert parameter.dtype == wanted.dtype, name
        assert torch.equal(parameter, wanted), name
        assert parameter.requires_grad is requires_grad, name
    assert model.config._attn_implementation == "eager"
    assert model._prismaquant_resident_source_initialization["status"] == "completed"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32], ids=["bf16", "fp16", "fp32"])
@pytest.mark.parametrize("requires_grad", [False, True], ids=["frozen", "gradient"])
def test_real_resident_native_source_values_and_requested_semantics(tmp_path, monkeypatch, dtype, requires_grad):
    root, expected = _source(tmp_path)
    guard = _cpu_guard(tmp_path, monkeypatch)
    from transformers import AutoModelForCausalLM

    def no_payload_load(*args, **kwargs):
        pytest.fail("resident delivery must not run HF payload loading first")

    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", no_payload_load)
    model = _load(root, tmp_path, guard, dtype=dtype, requires_grad=requires_grad)
    _check_values(model, expected, dtype, requires_grad)
    assert guard.last["label"] == "resident_source:complete"


def test_resident_lookahead_overlaps_verified_layer_reads(tmp_path, monkeypatch):
    root, expected = _source(tmp_path)
    guard = _cpu_guard(tmp_path, monkeypatch)
    successor_started = Event()
    read = owner.StreamingContext._prefetch_worker

    def observe_read(context, layer):
        if layer == 0:
            assert successor_started.wait(30), "successor read did not overlap layer zero"
        elif layer == 1:
            successor_started.set()
        return read(context, layer)

    monkeypatch.setattr(owner.StreamingContext, "_prefetch_worker", observe_read)
    model = owner.load_resident_source_model(str(root), device="cpu", dtype=torch.bfloat16,
        offload_folder=str(tmp_path / "offload"), resource_check=guard.check,
        attn_implementation="eager", prefetch_headroom=guard.headroom_bytes)
    _check_values(model, expected, torch.bfloat16, False)


@pytest.mark.parametrize("native,tied", [(False, False), (True, True)], ids=["bf16_source", "tied_head"])
def test_real_resident_preserves_unscaled_source_and_tied_head(tmp_path, monkeypatch, native, tied):
    root, expected = _source(tmp_path, native=native, tied=tied)
    model = _load(root, tmp_path, _cpu_guard(tmp_path, monkeypatch), dtype=torch.float32)
    _check_values(model, expected, torch.float32, False)
    if tied:
        assert model.get_output_embeddings().weight is model.get_input_embeddings().weight


def test_real_guard_refuses_aggregate_before_source_payload(tmp_path, monkeypatch):
    root, _ = _source(tmp_path)
    guard = _cpu_guard(tmp_path, monkeypatch, capacity=memory.CaptureMemoryGuard.MARGIN_BYTES + 1)
    original = owner._materialize
    payload_calls = []

    def observed_payload(*args, **kwargs):
        payload_calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, "_materialize", observed_payload)
    with pytest.raises(RuntimeError):
        _load(root, tmp_path, guard)
    assert not payload_calls
    assert guard.last["label"] == "resident_source:before_payload"
    assert guard.last["future_allocation_bytes"] > 1


@pytest.mark.parametrize("tied", [False, True], ids=["untied", "tied"])
def test_real_prefetch_failure_shuts_down_existing_pool(tmp_path, monkeypatch, tied):
    root, _ = _source(tmp_path, tied=tied)
    guard = _cpu_guard(tmp_path, monkeypatch)
    pools = []
    contexts = []
    original_pool = owner.ThreadPoolExecutor
    original_context = owner._build_streaming_context
    original_materialize = owner._materialize

    def remove_source_after_head(*args, **kwargs):
        result = original_materialize(*args, **kwargs)
        (root / "model.safetensors").unlink()
        return result

    def pool(*args, **kwargs):
        result = original_pool(*args, **kwargs)
        pools.append(result)
        return result

    monkeypatch.setattr(owner, "ThreadPoolExecutor", pool)
    monkeypatch.setattr(owner, "_materialize", remove_source_after_head)
    def context(*args, **kwargs):
        result = original_context(*args, **kwargs)
        contexts.append(result)
        return result

    monkeypatch.setattr(owner, "_build_streaming_context", context)
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        _load(root, tmp_path, guard)
    assert pools
    assert all(not thread.is_alive() for pool in pools for thread in pool._threads)
    assert contexts
    assert all(parameter.is_meta for _, parameter in
               contexts[0].model.named_parameters(remove_duplicate=False))


def test_helper_reload_does_not_load_glm_parity_module(monkeypatch):
    parity = "test_glm5_next_streamed_forward_parity"
    monkeypatch.delitem(sys.modules, parity, raising=False)
    importlib.reload(sys.modules[_source.__module__])
    assert parity not in sys.modules, "the helper module must load the GLM parity module only inside _source"


def test_resident_requires_existing_memory_guard_before_loading(tmp_path):
    with pytest.raises(ValueError, match="memory guard"):
        owner.load_resident_source_model(
            str(tmp_path / "missing"), device=torch.device("cpu"), dtype=torch.bfloat16,
            offload_folder=str(tmp_path / "offload"), resource_check=None)


@pytest.mark.skipif(os.environ.get("PRISMAQUANT_TEST_RESIDENT_SOURCE_CUDA") != "1",
                    reason="CUDA source admission requires an explicitly admitted GPU run")
def test_real_resident_cuda_source_decode(tmp_path):
    assert torch.cuda.is_available(), "explicit CUDA admission requires a visible GPU"
    root, expected = _source(tmp_path)
    device = torch.device("cuda")
    envelope = min(torch.cuda.get_device_properties(device).total_memory // 2, 4 << 30)
    memory.enforce_device_envelope(device, envelope, where="resident source audit")
    guard = memory.CaptureMemoryGuard(device, device_bytes=envelope)
    model = _load(root, tmp_path, guard, device=device, dtype=torch.float32)
    _check_values(model, expected, torch.float32, False)


# --- Moved from tests/test_resident_packed_projection_geometry_audit.py (#6031). ---
# Real resident intake must preserve each configured expert projection.
#
# The source is a tiny BF16 Qwen3.5-MoE checkpoint; no reader, packer, install path,
# memory admission or initialization witness is replaced.

@pytest.mark.parametrize("offset_rows", [False, True],
                         ids=["configured-gate-up", "compensating-gate-up-rows"])
def test_resident_refuses_compensating_expert_projection_rows(
    tmp_path, monkeypatch, offset_rows,
):
    root, expected = _source(tmp_path, native=False)
    parent = next(name for name in sorted(expected)
                  if name.endswith(".experts.gate_up_proj"))
    prefix = parent.rsplit(".", 1)[0]
    gate_key = f"{prefix}.0.gate_proj.weight"
    up_key = f"{prefix}.0.up_proj.weight"
    configured_rows = expected[parent].shape[1] // 2
    assert configured_rows > 1
    if offset_rows:
        tensors = load_file(root / "model.safetensors")
        gate, up = tensors[gate_key], tensors[up_key]
        assert gate.shape == up.shape == (configured_rows, expected[parent].shape[2])
        assert not torch.equal(gate[0], up[0])
        tensors[gate_key] = torch.cat((gate, gate[:1]), dim=0)
        tensors[up_key] = up[1:].clone()
        assert tensors[gate_key].shape[0] + tensors[up_key].shape[0] == 2 * configured_rows
        replacement = root / "model.replacement.safetensors"
        save_file(tensors, replacement)
        replacement.replace(root / "model.safetensors")
        (root / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {name: "model.safetensors" for name in tensors},
        }))
        del tensors, gate, up

    payload_calls = []
    materialize = owner._materialize

    def observe_payload(*args, **kwargs):
        payload_calls.append(True)
        return materialize(*args, **kwargs)

    monkeypatch.setattr(owner, "_materialize", observe_payload)
    guard = _cpu_guard(tmp_path, monkeypatch)
    if offset_rows:
        with pytest.raises(ValueError, match="shape|rows"):
            _load(root, tmp_path, guard)
        assert not payload_calls, "configured source geometry must refuse before payload allocation"
        assert guard.last is None
    else:
        model = _load(root, tmp_path, guard)
        _check_values(model, expected, torch.bfloat16, False)
        assert payload_calls
        assert guard.last["label"] == "resident_source:complete"


@pytest.mark.parametrize("rows", [(4, 4, 4), (5, 4, 3), (5, 4, 4)],
                         ids=["three-equal-roles", "compensating-three-roles", "indivisible-live-rows"])
def test_packer_checks_each_declared_role_before_consuming_sources(rows):
    from prismaquant.layer_streaming import _pack_per_expert_into_packed

    projections = ("alpha", "beta", "gamma")
    source = {f"experts.0.{role}.weight": torch.full((height, 7), float(index))
              for index, (role, height) in enumerate(zip(projections, rows))}
    original = dict(source)
    arguments = dict(
        is_per_expert=lambda name: name.startswith("experts.0."),
        parent_for_projection=lambda role: "packed" if role in projections else None,
        projection_names_for=lambda parent: projections,
        live_param_shape={"experts.packed": (1, sum(rows), 7)}.get,
    )
    if len(set(rows)) > 1:
        with pytest.raises(ValueError, match="shape|rows"):
            _pack_per_expert_into_packed(source, **arguments)
        assert source.keys() == original.keys()
        assert all(source[key] is value for key, value in original.items())
    else:
        assert _pack_per_expert_into_packed(source, **arguments) == 1
        assert set(source) == {"experts.packed"}
        assert torch.equal(source["experts.packed"][0], torch.cat(list(original.values())))


# --- Moved from tests/test_resident_parallel_reader_failure_lifetime_audit.py (#6031). ---
# Actual resident failure must join its launched intra-layer readers.
#
# Hold one reader at safetensors get_tensor until the decoder joins its
# submitted readers. Check that the real join closes the held reader.

@pytest.mark.parametrize("failure", [None, "read", "submit"],
                         ids=["successful-read", "failed-first-reader", "failed-second-submit"])
def test_resident_joins_parallel_readers_before_return(tmp_path, monkeypatch, failure):
    root, expected = producer_source(tmp_path, native=False)
    monkeypatch.setenv("PRISMAQUANT_LAYER_READ_THREADS", "2")
    monkeypatch.setenv("PRISMAQUANT_RELEASE_SOURCE_PAGES", "0")
    guard = producer_cpu_guard(tmp_path, monkeypatch)
    keys, contexts = {}, []
    blocked = threading.Event()
    first_attempted = threading.Event()
    release = threading.Event()
    blocked_exited = threading.Event()
    build = owner._build_streaming_context
    safe_open = decoder.safe_open
    wait_futures = decoder.wait_futures

    def observe_context(*args, **kwargs):
        context = build(*args, **kwargs)
        selected = decoder.select_source_tensors(
            context.weight_shard, context.weight_ckpt,
            (f"{context.layers_prefix}0.",))
        assert len(selected) == 1
        pairs = next(iter(selected.values()))
        assert len(pairs) >= decoder._LAYER_READ_MIN_TENSORS
        chunks = decoder._split_pairs(pairs, 2)
        assert len(chunks) == 2
        keys.update(first=chunks[0][0][1], blocked=chunks[1][0][1])
        contexts.append(context)
        return context

    class Reader:
        def __init__(self, context):
            self.context = context
            self.held = False

        def __enter__(self):
            self.file = self.context.__enter__()
            return self

        def __getattr__(self, name):
            return getattr(self.file, name)

        def get_tensor(self, name):
            if name == keys.get("first" if failure == "submit" else "blocked"):
                self.held = True
                blocked.set()
                assert release.wait(10), "fixture did not release its held reader"
            elif name == keys.get("first"):
                assert blocked.wait(10), "fixture sibling reader did not enter"
                first_attempted.set()
                if failure == "read":
                    raise OSError("injected resident reader failure")
            return self.file.get_tensor(name)

        def __exit__(self, *args):
            try:
                return self.context.__exit__(*args)
            finally:
                if self.held:
                    blocked_exited.set()

    def join(futures):
        if release.is_set():
            return wait_futures(futures)
        assert blocked.wait(10), "real resident loader never launched the held reader"
        assert first_attempted.wait(10), "real resident loader never attempted the first reader"
        assert len(futures) == (1 if failure == "submit" else 2)
        assert not futures[-1].done(), "held reader finished before the join"
        release.set()
        joined, pending = wait_futures(futures)
        assert not pending and blocked_exited.is_set()
        return joined, pending

    monkeypatch.setattr(owner, "_build_streaming_context", observe_context)
    monkeypatch.setattr(decoder, "safe_open", lambda *args, **kwargs: Reader(safe_open(*args, **kwargs)))
    monkeypatch.setattr(decoder, "wait_futures", join)
    if failure == "submit":
        pool = decoder._layer_read_pool(2)
        submit = pool.submit
        held_futures = []

        def fail_second_submit(*args, **kwargs):
            if held_futures:
                assert blocked.wait(10), "first submitted reader did not enter"
                first_attempted.set()
                raise OSError("injected resident submission failure")
            future = submit(*args, **kwargs)
            held_futures.append(future)
            return future

        monkeypatch.setattr(pool, "submit", fail_second_submit)
    error = None
    try:
        model = owner.load_resident_source_model(
            str(root), device=torch.device("cpu"), dtype=torch.bfloat16,
            offload_folder=str(tmp_path / "offload"), resource_check=guard.check,
            attn_implementation="eager", requires_grad=False)
    except OSError as caught:
        error = caught
    finally:
        returned_while_blocked = not blocked_exited.is_set()
        release.set()
        if blocked.is_set():
            assert blocked_exited.wait(10), "fixture reader did not close"

    assert not returned_while_blocked, "resident loader returned before the held reader closed"
    assert contexts
    assert contexts[0].prefetch_pool._shutdown
    assert all(not thread.is_alive() for thread in contexts[0].prefetch_pool._threads)
    if failure is not None:
        assert isinstance(error, OSError), repr(error)
        message = ("injected resident reader failure" if failure == "read"
                   else "injected resident submission failure")
        assert message in str(error)
        assert all(value.is_meta for value in contexts[0].model.parameters())
    else:
        assert error is None, repr(error)
        _check_values(model, expected, torch.bfloat16, False)


# --- Moved from tests/test_resident_tail_reservation_audit.py (#6031). ---
# Actual resident admission versus an observed FP8 tail allocation request.
#
# Both resident cases use real intake and decoding. The large-block case observes the existing
# repeat_interleave request and stops before allocating more than 16 MiB. That
# is an allocation-shape boundary, not a measured peak or serving claim.

class _LargeTailAllocation(RuntimeError):
    pass


@pytest.mark.parametrize("block", [48, 1 << 20], ids=["existing-tail-block", "large-declared-tail-block"])
def test_resident_reservation_covers_observed_tail_allocation(tmp_path, monkeypatch, block):
    root, expected = _source(tmp_path)
    if block != 48:
        tensors = load_file(root / "model.safetensors")
        for scale_name in list(tensors):
            if scale_name.endswith("_scale_inv"):
                weight = tensors[scale_name.removesuffix("_scale_inv")]
                grid = tuple((size + block - 1) // block for size in weight.shape)
                tensors[scale_name] = torch.ones(grid, dtype=torch.float32)
        replacement = root / "model.replacement.safetensors"
        save_file(tensors, replacement)
        replacement.replace(root / "model.safetensors")
        del tensors, weight
        config_path = root / "config.json"
        config = json.loads(config_path.read_text())
        config["quantization_config"]["weight_block_size"] = [block, block]
        config_path.write_text(json.dumps(config))

    guard = _cpu_guard(tmp_path, monkeypatch)
    check = guard.check
    admissions = []

    def observe_admission(label, **kwargs):
        check(label, **kwargs)
        admissions.append((label, kwargs))

    guard.check = observe_admission
    active = threading.local()
    dequant = decoder._dequant_fp8_block_weight
    repeat = torch.Tensor.repeat_interleave
    allocations = []
    stopped = []

    def observe_decode(*args, **kwargs):
        active.inside_tail = True
        try:
            return dequant(*args, **kwargs)
        finally:
            active.inside_tail = False

    def observe_repeat(value, repeats, dim=None, *args, **kwargs):
        if getattr(active, "inside_tail", False):
            assert type(repeats) is int and dim in (0, 1)
            shape = list(value.shape)
            shape[dim] *= repeats
            allocation_bytes = value.numel() * repeats * value.element_size()
            label, reservation = admissions[-1]
            observed = (tuple(shape), allocation_bytes, label, reservation)
            allocations.append(observed)
            if allocation_bytes > 16 << 20:
                stopped.append(observed)
                raise _LargeTailAllocation("stopped before large padded tail allocation")
        return repeat(value, repeats, dim, *args, **kwargs)

    monkeypatch.setattr(decoder, "_dequant_fp8_block_weight", observe_decode)
    monkeypatch.setattr(torch.Tensor, "repeat_interleave", observe_repeat)
    try:
        model = _load(root, tmp_path, guard)
    except _LargeTailAllocation:
        assert block != 48
        assert len(stopped) == 1
        shape, allocation_bytes, label, reservation = stopped[0]
        assert label.startswith("resident_source:before_layer:")
        assert reservation["reserve_bytes"] >= allocation_bytes, (
            f"Resident admission {reservation['reserve_bytes']} cannot cover even "
            f"one observed tail allocation {shape} ({allocation_bytes} bytes)")
    else:
        if block == 48:
            _check_values(model, expected, torch.bfloat16, False)
            assert allocations
            assert all(len(shape) == 2 and shape[0] % block == 0 for shape, *_ in allocations)
        else:
            # A decoder that avoids padded repeats may complete instead.
            assert model._prismaquant_resident_source_initialization["status"] == "completed"
            assert all(not value.is_meta and torch.isfinite(value).all()
                       for value in model.parameters())
        assert guard.last["label"] == "resident_source:complete"


@pytest.mark.parametrize("shape,block", [
    ((7, 11), (4, 8)),
    ((8, 9), (4, 8)),
    ((9, 7), (1 << 20, 1 << 20)),
    ((9, 7), (1 << 20, 3)),
    ((33, 33), (32, 32)),
], ids=["two-tails", "one-tail", "large-block", "large-row-block", "single-element-tail"])
@pytest.mark.parametrize("order,dtype", [("f32_before_cast", torch.float32), ("bf16_before_multiply", torch.bfloat16)])
def test_tail_decode_matches_logical_coordinate_scale_oracle(shape, block, order, dtype):
    rows, columns = shape
    codes = torch.linspace(-3.0, 3.0, rows * columns).reshape(shape).to(torch.float8_e4m3fn)
    grid = tuple((size + width - 1) // width for size, width in zip(shape, block))
    scales = torch.linspace(0.2, 2.3, grid[0] * grid[1]).reshape(grid)
    # Index logical source coordinates directly; do not repeat a padded block.
    row_scales = scales.to(dtype)[torch.arange(rows) // block[0]]
    logical_scales = row_scales[:, torch.arange(columns) // block[1]]
    expected = (codes.to(dtype) * logical_scales).bfloat16()

    actual = decoder._dequant_fp8_block_weight(codes, scales, block, name="tail-oracle", cast_multiply_order=order)

    assert actual.shape == shape and actual.dtype == torch.bfloat16
    assert torch.equal(actual, expected)


def test_resident_demand_separates_packed_bytes_from_logical_values(tmp_path):
    """The meta layer has 64 logical weights and two exponent bytes."""
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Linear(32, 2, bias=False, device="meta")])
    name, scale = "layers.0.weight", "layers.0.scale"
    path = str(tmp_path / "weights.safetensors")
    save_file({name: torch.full((2, 16), 0x21, dtype=torch.int8),
               scale: torch.full((2, 1), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)}, path)
    mapping = decoder.Fp8ScaleInvMap({name: (path, scale)}, block=(1, 32), mxfp4_names=frozenset({name}))
    demand = owner._resident_source_demand(
        model, dtype=torch.bfloat16, heads=(), layers_prefix="layers.", num_layers=1,
        weight_shard={name: path}, weight_ckpt={name: name}, fp8_scale_inv_map=mapping,
        pack_experts=None, merge_concat=None)
    assert demand.final_bytes == {"head": 0, "0": 128}
    assert demand.window_cpu_bytes["0"] == 324
    assert demand.window_device_bytes["0"] == 708
