"""Use as the vLLM worker class for a Stage 4 profile only."""
from collections import Counter
import os
import sys

import vllm
from vllm.v1.worker.gpu_worker import Worker
from vllm_pqx import ops

from . import pqx_runtime
from .digests import file_sha256hex
from .spark_mem_profile import check, engram_wkv_bytes, mark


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


class ProfileWorker(Worker):
    def init_device(self):
        check.require(self.rank == int(os.environ["DSV41_PROFILE_RANK"]), "wrong rank")
        mark("startup", None, ())
        if self.parallel_config.tensor_parallel_size == 2:
            from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

            result = _profile_collectives(super().init_device, PyNcclCommunicator)
        else:
            result = super().init_device()
        mark("nccl_init", None, ())
        return result

    def load_model(self, **kwargs):
        runtime = pqx_runtime.identity_v2()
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
                    wheel_sha256=file_sha256hex(env["DSV41_WHEEL"]), vllm_version=vllm.__version__,
                    max_model_len=self.model_config.max_model_len, sequences=config.scheduler_config.max_num_seqs,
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
            self._mark("warmup")

        # Complete the first fresh prompt, including every chunk. Count no decode tokens as prompt.
        request, completed, length = None, 0, None

        def observe(scheduler_output, *args, **kwargs):
            nonlocal request, completed, length
            output = execute(scheduler_output, *args, **kwargs)
            cached = scheduler_output.scheduled_cached_reqs
            if length is not None and completed == length:
                if any(n > 0 for n in cached.num_output_tokens):
                    self._mark("decode")
                    runner.execute_model = execute
            elif scheduler_output.num_scheduled_tokens:
                if request is None:
                    first, = scheduler_output.scheduled_new_reqs
                    request, length, offset = first.req_id, first.prompt_len, first.num_computed_tokens
                else:
                    offset = cached.num_computed_tokens[cached.req_ids.index(request)]
                check.require(offset == completed, "noncontiguous memory proof")
                completed += scheduler_output.num_scheduled_tokens[request]
                check.require(completed <= length, "unexpected decode during prefill")
                if completed == length:
                    self._mark("prefill", memory_prompt_tokens=length)
            return output

        runner.execute_model = observe
        return result
