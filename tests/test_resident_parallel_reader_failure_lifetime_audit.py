"""Actual resident failure must join its launched intra-layer readers.

Hold one reader at safetensors get_tensor until the decoder joins its
submitted readers. Check that the real join closes the held reader.
"""
from __future__ import annotations

import threading

import pytest
import torch

from prismaquant import layer_streaming as decoder
from prismaquant import streaming_model as owner
from tests.native_source_contract_fixtures import (
    producer_cpu_guard, producer_source,
)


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
        plan = owner._model_tensor_dtypes(model, torch.bfloat16)
        for name, parameter in model.named_parameters():
            wanted = expected[name].to(dtype=plan.get(name, torch.bfloat16),
                                       device=parameter.device)
            assert not parameter.is_meta, name
            assert parameter.dtype == wanted.dtype, name
            assert torch.equal(parameter, wanted), name
            assert parameter.requires_grad is False, name
        assert model.config._attn_implementation == "eager"
        assert model._prismaquant_resident_source_initialization["status"] == "completed"
