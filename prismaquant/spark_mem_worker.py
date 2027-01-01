"""Use as the vLLM worker class for a Stage 4 profile only."""
from collections import Counter
import os
import sys
import time

import vllm
from vllm.v1.worker.gpu_worker import Worker
from vllm_pqx import ops

from . import pqx_runtime
from .spark_mem_profile import REPLAY_COUNTERS, check, engram_wkv_bytes, mark, routed_parity


def _profile_collectives(init_device, communicator):
    """Observe only PyNcclCommunicator._init_comm, from allocation through the synchronized warmup."""
    monitor = sys.monitoring
    tool, code = monitor.PROFILER_ID, communicator._init_comm.__code__

    def record(code, offset, *returned):
        frame = sys._getframe(1)
        # _init_comm <- PyNcclCommunicator.__init__ <- CudaCommunicator.__init__
        group = frame.f_back.f_back.f_locals.get("unique_name", "")
        role = group.partition(":")[0]
        if role in ("tp", "ep"):
            comm = frame.f_locals["self"]
            mark(role + ("_pynccl_warmup" if returned else "_pynccl_start"), None, (),
                 group=group, world_size=comm.world_size, nccl_version=comm.nccl_version)

    monitor.use_tool_id(tool, "Spark PyNCCL warmup")
    try:
        monitor.register_callback(tool, monitor.events.PY_START, record)
        monitor.register_callback(tool, monitor.events.PY_RETURN, record)
        monitor.set_local_events(tool, code, monitor.events.PY_START | monitor.events.PY_RETURN)
        return init_device()
    finally:
        monitor.set_local_events(tool, code, 0)
        monitor.register_callback(tool, monitor.events.PY_START, None)
        monitor.register_callback(tool, monitor.events.PY_RETURN, None)
        monitor.free_tool_id(tool)


def _pynccl_owners():
    """Name each live communicator once, even if TP and EP share it."""
    from vllm import envs
    from vllm.distributed.parallel_state import get_ep_group, get_tp_group

    seen, owners = {}, {}
    for role, group in (("tp", get_tp_group()), ("ep", get_ep_group())):
        comm = getattr(getattr(group, "device_communicator", None), "pynccl_comm", None)
        owners[role] = seen.setdefault(id(comm), role) if comm is not None and comm.available else None
    return dict(disabled=envs.VLLM_DISABLE_PYNCCL, owners=owners)


def _replay_counter():
    """Count completed replay calls with captured CUDA graphs, from warmup exit through the first real decode.

    Also count the CUDA graphs measured inside each replay, flagging any replay that executes fewer measured graphs than
    its ``num_graphs``, and sum what the allocator hands out while each graph replays. Its counters only grow, so they
    show a temporary allocation that the live bytes after the step do not show. The eager breaks between the graphs of
    one replay are not in the sum: vLLM allocates its indexer logits there, and vllm-pqx its Engram rows."""
    import torch
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture

    monitor = sys.monitoring
    tool, start, done = monitor.PROFILER_ID, monitor.events.PY_START, monitor.events.PY_RETURN
    replay, graph = BreakableCUDAGraphCapture.replay.__code__, torch.cuda.CUDAGraph.replay.__code__
    counts, before, replay_graphs = Counter(), {}, {}

    def allocator():
        stats = torch.cuda.memory_stats()
        return {key: stats[key] for key in REPLAY_COUNTERS}

    def started(code, offset):
        if code is graph:
            before.update(allocator())
        else:
            replay_graphs[id(sys._getframe(1))] = counts["graphs"]

    def replayed(code, offset, result):
        if code is graph:
            counts.update({key: n - before[key] for key, n in allocator().items()}, graphs=1)
        else:
            frame = sys._getframe(1)
            start_graphs = replay_graphs.pop(id(frame))
            expected = frame.f_locals["self"].num_graphs
            if expected:
                counts["replays"] += 1
                if counts["graphs"] - start_graphs < expected:
                    counts["unmeasured_replays"] += 1

    def stop():
        replay_graphs.clear()
        for code in (replay, graph):
            monitor.set_local_events(tool, code, 0)
        for event in (start, done):
            monitor.register_callback(tool, event, None)
        monitor.free_tool_id(tool)

    monitor.use_tool_id(tool, "Spark real decode")
    monitor.register_callback(tool, start, started)
    monitor.register_callback(tool, done, replayed)
    monitor.set_local_events(tool, replay, start | done)
    monitor.set_local_events(tool, graph, start | done)
    return counts, stop


class ProfileWorker(Worker):
    def init_device(self):
        check.require(self.rank == int(os.environ["DSV41_PROFILE_RANK"]), "wrong rank")
        mark("startup", None, ())
        if self.parallel_config.tensor_parallel_size == 2:
            from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

            result = _profile_collectives(super().init_device, PyNcclCommunicator)
            groups = _pynccl_owners()
        else:
            result = super().init_device()
            groups = None
        mark("nccl_init", None, (), pynccl=groups)
        return result

    def load_model(self, **kwargs):
        try:
            from vllm_pqx import runtime_contract as rc
        except ImportError:
            rc = None

        runtime = pqx_runtime.identity_mxl1() if hasattr(rc, "MXL1_RUNTIME_CONTRACT") else pqx_runtime.identity_v2()
        result = super().load_model(**kwargs)
        model = self.model_runner.get_model()
        activations = Counter(tuple(pair) for pair in ops.urtq1_activation_census(model).values())
        mark("weight_load", model, (), runtime=runtime, routes=ops.urtq1_route_census(model),
             engram_wkv_bytes=engram_wkv_bytes(model, ops.resident_tensors),
             activations=[[declared, executed, n] for (declared, executed), n in sorted(activations.items())])
        return result

    def _mark(self, phase, **evidence):
        mark(phase, self.model_runner.get_model(), self.model_runner.kv_caches, **evidence)

    def initialize_from_config(self, kv_cache_config):
        result = super().initialize_from_config(kv_cache_config)
        env = os.environ
        config = self.vllm_config
        live = dict(release_sha256=env["PQX_RELEASE_SHA256"], image_digest=env["DSV41_IMAGE_DIGEST"],
                    wheel_sha256=pqx_runtime.verify_extension_wheel(env["DSV41_WHEEL"]), vllm_version=vllm.__version__,
                    max_model_len=self.model_config.max_model_len, sequences=config.scheduler_config.max_num_seqs,
                    admission_limit_bytes=int(env["DSV41_ADMISSION_BYTES"]),
                    max_num_batched_tokens=config.scheduler_config.max_num_batched_tokens,
                    tp=self.parallel_config.tensor_parallel_size, expert_parallel=self.parallel_config.enable_expert_parallel,
                    eager=self.model_config.enforce_eager, prefix_caching=self.cache_config.enable_prefix_caching,
                    kv_cache_bytes=self.cache_config.kv_cache_memory_bytes, num_blocks=kv_cache_config.num_blocks,
                    free_floor_bytes=int(env["DSV41_FLOOR_BYTES"]), embed_mode=env["PQX_EMBED_MODE"],
                    engram_mode=env["PQX_ENGRAM_MODE"], allocator=env["PYTORCH_CUDA_ALLOC_CONF"],
                    gpu_memory_utilization=self.cache_config.gpu_memory_utilization)
        self._mark("kv_init", live=live)
        return result

    def compile_or_warm_up_model(self):
        runner = self.model_runner
        capture, execute = runner.capture_model, runner.execute_model

        def capture_once():
            self._mark("warmup")
            result = capture()
            config = self.vllm_config.compilation_config
            self._mark("graph_capture", graph=dict(cudagraph_mode=config.cudagraph_mode.name,
                       use_breakable_cudagraph=config.use_breakable_cudagraph,
                       cudagraph_capture_sizes=config.cudagraph_capture_sizes))
            return result

        runner.capture_model = capture_once
        try:
            result = super().compile_or_warm_up_model()
        finally:
            runner.capture_model = capture
        if self.model_config.enforce_eager:
            self._mark("warmup", h16=routed_parity(runner.get_model()))

        sequences = self.vllm_config.scheduler_config.max_num_seqs
        lengths, completed = {}, Counter()
        counts, stop = (None, None) if self.model_config.enforce_eager else _replay_counter()
        proved = False

        def observe(scheduler_output, *args, **kwargs):
            nonlocal proved
            cached = scheduler_output.scheduled_cached_reqs
            scheduled = scheduler_output.num_scheduled_tokens
            decoding = proved and any(n > 0 and scheduled.get(key, 0) > 0 for key, n in zip(cached.req_ids, cached.num_output_tokens, strict=True))
            if decoding:
                evidence = dict(t_start=time.time())
                if stop:
                    evidence.update(replays_before=counts["replays"], graphs_before=counts["graphs"])
            output = execute(scheduler_output, *args, **kwargs)
            if decoding:
                if stop:
                    stop()
                    evidence.update(replays_after=counts["replays"], graphs_after=counts["graphs"],
                                    unmeasured_replays=counts["unmeasured_replays"],
                                    replay_allocations={key: counts[key] for key in REPLAY_COUNTERS})
                runner.execute_model = execute
                self._mark("decode", t_end=time.time(), **evidence)
            elif scheduled and not proved:
                offsets = dict(zip(cached.req_ids, cached.num_computed_tokens, strict=True))
                for fresh in scheduler_output.scheduled_new_reqs:
                    check.require(fresh.req_id not in lengths, "repeated memory request")
                    lengths[fresh.req_id], offsets[fresh.req_id] = fresh.prompt_len, fresh.num_computed_tokens
                for key, count in scheduled.items():
                    check.require(offsets[key] == completed[key] and count > 0, "noncontiguous memory proof")
                    completed[key] += count
                    check.require(completed[key] <= lengths[key], "unexpected decode during prefill")
                # The memory batch generates one token. A prompt that finished earlier can already have lost its KV.
                if any(completed[k] == lengths[k] for k in scheduled):
                    check.require(len(scheduled) == len(lengths) == sequences and completed == lengths and len(set(lengths.values())) == 1,
                                  "memory prompts did not complete concurrently")
                    self._mark("prefill", memory_prompt_tokens=min(completed.values()), requests=len(scheduled))
                    proved = True
            return output

        runner.execute_model = observe
        return result
