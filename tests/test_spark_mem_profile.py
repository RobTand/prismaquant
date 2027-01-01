"""One CPU, 1 GiB. No network, GPU or live vLLM process."""
from contextlib import contextmanager, nullcontext
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import gettempdir
from types import SimpleNamespace as NS
from urllib.parse import parse_qs, urlparse

import pytest
import torch

from prismaquant import spark_mem_profile as profile


def test_only_owned_mappings_and_their_proportional_bytes(tmp_path):
    folder = tmp_path / "47"
    folder.mkdir()
    (folder / "comm").write_text("name) with space\n")
    (folder / "stat").write_text("47 (name) with space) S " + "0 " * 18 + "321 9000")
    (folder / "status").write_text("RssAnon: 5 kB\nRssShmem: 7 kB\n")
    (folder / "smaps_rollup").write_text("Pss: 10 kB\nPss_Shmem: 3 kB\n")
    (folder / "smaps").write_text(
        "a000-b000 rw-s 00001000 00:13 83 /dev/shm/big name\nRss: 4 kB\nPss: 4 kB\nShared_Clean: 0 kB\nShared_Dirty: 0 kB\n"
        "c000-e000 rw-p 00000000 00:00 0\nRss: 8 kB\nPss: 8 kB\nShared_Clean: 0 kB\nShared_Dirty: 0 kB\n"
        "e000-f000 r--p 00000000 00:14 83 /lib.so\nRss: 2 kB\nPss: 1 kB\nShared_Clean: 2 kB\nShared_Dirty: 0 kB\n")
    row = profile.process_memory(tmp_path, 47, "boot")
    assert (row["process_lifetime"], row["RssAnon"], row["RssShmem"]) == ("boot:321", 5120, 7168)
    assert row["smaps_rollup"] == dict(Pss=10240, Pss_Shmem=3072)
    first, second = row["shared_mappings"]
    assert (first["device"], first["inode"], first["offset"], first["name"]) == ("00:13", 83, 4096, "/dev/shm/big name")
    assert second["name"] == "/lib.so" and second["Pss"] == 1024


def test_views_charge_each_backing_once():
    a = torch.zeros(32, dtype=torch.float32)
    assert profile.unique_bytes([a[4:8], a[7:], a[:3].clone()]) == 140
    model = NS(named_modules=lambda: [("model.layers.1.engram.wkv", [a, a[1:], a[:2].clone()]), ("q_weight", [a])])
    assert profile.engram_wkv_bytes(model, lambda m, device: m) == {"layers.1.engram.wkv": 136}


def test_cuda_census_deduplicates_layer_pools_and_storage_views(monkeypatch):
    weights = torch.zeros(32, dtype=torch.float32)
    cache = torch.zeros(6, dtype=torch.int32)
    shared, other = NS(workspace_bytes=lambda: 336742144), NS(workspace_bytes=lambda: 4096)
    layers = [NS(_pqx_urtq1_workspace=shared), NS(quant_config=NS(_urtq_pool=other)),
              NS(_pqx_urtq1_workspace=shared, quant_config=NS(_urtq_pool=shared))]
    model = NS(modules=lambda: iter(layers))

    def resident(module, device):
        assert module is model and device == "cuda"
        return weights[:8], weights[8:]

    monkeypatch.setitem(sys.modules, "vllm_pqx", NS(ops=NS(resident_tensors=resident)))
    monkeypatch.setattr(torch, "cuda", NS(is_initialized=lambda: True, synchronize=lambda: None, memory_allocated=lambda: 400000000,
                                         memory_reserved=lambda: 500000000, mem_get_info=lambda: (600000000, 1100000000)))
    assert profile.cuda_memory(model, [cache, cache[1:]]) == dict(allocated=400000000, reserved=500000000, free=600000000,
        model_bytes=128, kv_bytes=24, unique_bytes=152, workspace_bytes=336746240)


def test_local_netdata_preserves_cadence_and_units():
    power = "nvidia_smi.spark_power_draw"

    def local(url, timeout):
        req = urlparse(url)
        assert req.hostname == "127.0.0.1" and timeout > 0
        if req.path.endswith("/charts"):
            reply = dict(charts={k: dict(update_every=10, units=u) for k, u in [(power, "W"), ("system.ram", "MiB")]})
        else:
            query = parse_qs(req.query)
            assert query["after"] == ["80"] and query["before"] == ["120"]
            reply = dict(labels=["time", "power_draw" if query["chart"] == [power] else "free"], data=[[110, 120], [100, 90]])
        return BytesIO(json.dumps(reply).encode())

    report = profile.spark_series(100, 110, local)
    assert report["power"]["data"] == [[100, 90], [110, 120]]
    assert report["memory"]["labels"] == ["time", "free"] and report["memory"]["units"] == "MiB"


@pytest.mark.parametrize("available,limit,error", [(1024, 3072, "free floor"), (3072, 3072, "insufficient startup memory"),
                                                   (8192, 2047, "exceeds admission_limit_bytes")])
def test_trace_refuses_floor_before_launch(tmp_path, monkeypatch, available, limit, error):
    monkeypatch.setenv("PQX_HOST_ID", "host")
    monkeypatch.setenv("FLUX_JOB_ID", "f123")
    monkeypatch.setattr(profile, "read_meminfo", lambda: dict.fromkeys(profile.MEMORY, available))
    monkeypatch.setattr(profile.csv, "writer", lambda out: NS(writerow=lambda row: pytest.fail("write before preflight")))
    export = tmp_path / "export.json"
    export.write_text(json.dumps(dict(conditions=dict(free_floor_bytes=2048, required_mem_available_bytes=[2048, 4096],
                                                     admission_limit_bytes=limit), serve=dict(env=dict(PQX_RELEASE_SHA256="a"*64)))))
    with pytest.raises(ValueError, match=error):
        profile.trace(["not-a-command"], tmp_path, 1, export)
    assert list(tmp_path.iterdir()) == [export]


def test_floor_kills_only_child_group_before_next_write(tmp_path, monkeypatch):
    samples = iter([dict.fromkeys(profile.MEMORY, n) for n in (4096, 1024)])
    killed = []
    child = NS(pid=91, poll=lambda: -9 if killed else None)

    @contextmanager
    def tick(guard, **kwargs):
        assert guard() is False
        yield

    monkeypatch.setattr(profile, "read_meminfo", lambda: next(samples))
    monkeypatch.setattr(profile, "PeriodicSampler", tick)
    monkeypatch.setattr(profile.subprocess, "Popen", lambda *args, **kwargs: nullcontext(child))
    monkeypatch.setattr(profile.os, "killpg", lambda pid, sig: killed.append((pid, sig)))
    memory = tmp_path / "samples.csv"
    with pytest.raises(ValueError, match="crossed the free floor"):
        profile._monitor([], dict(DSV41_PROFILE_SOCKET=""), {}, memory, tmp_path / "profile", 4096, 2048)
    assert killed == [(91, profile.signal.SIGKILL)]
    header, only_good_sample = memory.read_text().splitlines()
    assert header.split(",") == profile.HEADER and only_good_sample.endswith(",4,4,4,4,4,4")


@pytest.mark.parametrize("eager,sequences,leak,unmeasured", [
    (True, 1, None, None), (False, 1, None, None), (False, 2, "allocation.all.allocated", None),
    (False, 1, "segment.all.allocated", None), (False, 1, None, "decode_zero"),
    (False, 1, None, "decode_partial"), (False, 1, None, "earlier_zero"),
])
def test_phase_hooks_follow_completed_chunks_and_detach(tmp_path, monkeypatch, eager, sequences, leak, unmeasured):
    order, reads, replay_calls = [], [], 0
    stats = {"allocation.all.allocated": 900, "segment.all.allocated": 30, "requested_bytes.all.current": 7}

    class Graph:
        def replay(self):
            if leak:
                stats[leak] += 1

    class Capture:
        num_graphs = 2

        def replay(self):
            """Two CUDA graphs. The eager break between them allocates, as the sparse indexer does."""
            nonlocal replay_calls
            replay_calls += 1
            if (unmeasured == "earlier_zero" and replay_calls == 3) or (unmeasured == "decode_zero" and replay_calls == 4):
                return
            Graph().replay()
            stats.update({key: n + 5 for key, n in stats.items()})
            if unmeasured == "decode_partial" and replay_calls == 4:
                return
            Graph().replay()

    def execute(out):
        order.append("executed")
        if not eager:
            Capture().replay()

    class Worker:
        rank = 0

        def init_device(self):
            self.model_runner = NS(get_model=lambda: NS(named_modules=lambda: ()), kv_caches=["cache"], capture_model=lambda: order.append("captured"),
                                   execute_model=execute)
            self.model_config = NS(enforce_eager=eager, max_model_len=8192)
            self.cache_config = NS(enable_prefix_caching=False, kv_cache_memory_bytes=124060608, gpu_memory_utilization=.9)
            self.parallel_config = NS(tensor_parallel_size=1, enable_expert_parallel=False)
            self.vllm_config = NS(scheduler_config=NS(max_num_seqs=sequences, max_num_batched_tokens=2048))
            self.vllm_config.compilation_config = NS(cudagraph_mode=NS(name="PIECEWISE"), use_breakable_cudagraph=True,
                                                     cudagraph_capture_sizes=[1, 2, 4, 8])

        def load_model(self):
            order.append("loaded")

        def initialize_from_config(self, config):
            order.append("allocated")

        def compile_or_warm_up_model(self):
            if not eager:
                self.model_runner.capture_model()
                Capture().replay()

    def record(phase, model, caches, **evidence):
        if phase == "prefill":
            assert evidence == dict(memory_prompt_tokens=7, requests=sequences)
        if phase == "decode" and not eager:
            before_g, after_g = {
                None: (4, 6), "decode_zero": (4, 4), "decode_partial": (4, 5), "earlier_zero": (2, 4),
            }[unmeasured]
            assert (evidence["replays_before"], evidence["replays_after"]) == (2, 3)
            assert (evidence["graphs_before"], evidence["graphs_after"], evidence["unmeasured_replays"]) == (
                before_g, after_g, 0 if unmeasured is None else 1)
            assert evidence["replay_allocations"] == {"allocation.all.allocated": 0, "segment.all.allocated": 0} | ({leak: 6} if leak else {})
        if phase == "warmup":
            assert evidence == (dict(h16="each kind of routed layer") if eager else {})
        if phase == "kv_init":
            assert evidence["live"]["num_blocks"] == 1061 and evidence["live"]["kv_cache_bytes"] == 124060608
        order.append(phase)

    for key in ("PQX_RELEASE_SHA256", "DSV41_IMAGE_DIGEST", "DSV41_FLOOR_BYTES", "DSV41_ADMISSION_BYTES", "PQX_EMBED_MODE", "PQX_ENGRAM_MODE", "PYTORCH_CUDA_ALLOC_CONF"):
        monkeypatch.setenv(key, "1")
    monkeypatch.setenv("DSV41_WHEEL", __file__)
    monkeypatch.setenv("DSV41_PROFILE_RANK", "0")
    monkeypatch.setitem(sys.modules, "vllm", NS(__version__="v1"))
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu_worker", NS(Worker=Worker))
    monkeypatch.setitem(sys.modules, "vllm.compilation.breakable_cudagraph", NS(BreakableCUDAGraphCapture=Capture))
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda: reads.append(1) or dict(stats))
    monkeypatch.setitem(sys.modules, "vllm_pqx", NS(ops=NS(urtq1_route_census=lambda m: {}, urtq1_activation_census=lambda m: {}, resident_tensors=None)))
    spec = spec_from_file_location("prismaquant.spark_mem_worker", Path(profile.__file__).with_name("spark_mem_worker.py"))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.pqx_runtime, "identity_v2", lambda: {})
    monkeypatch.setattr(module.pqx_runtime, "verify_extension_wheel", lambda path: "a" * 64)
    monkeypatch.setattr(module, "mark", record)
    monkeypatch.setattr(module, "routed_parity", lambda model: "each kind of routed layer")
    worker = module.ProfileWorker()
    worker.parallel_config = NS(tensor_parallel_size=1)
    worker.init_device()
    worker.load_model()
    worker.initialize_from_config(NS(num_blocks=1061))
    runner = worker.model_runner
    original = runner.execute_model
    worker.compile_or_warm_up_model()
    requests = ["a", "b"][:sequences]
    start = [NS(req_id=k, prompt_len=7, num_computed_tokens=0) for k in requests]
    for fresh, offset, count, output in [(start, 0, 4, 0), ([], 4, 3, 0), ([], 7, 1, 1)]:
        keys = ["parity"] if output else requests
        cached = NS(req_ids=keys, num_output_tokens=[output]*len(keys), num_computed_tokens=[offset]*len(keys))
        runner.execute_model(NS(scheduled_new_reqs=fresh, num_scheduled_tokens=dict.fromkeys(keys, count), scheduled_cached_reqs=cached))
    expected_reads = 0 if eager else {None: 12, "decode_zero": 8, "decode_partial": 10, "earlier_zero": 8}[unmeasured]
    assert runner.execute_model is original and len(reads) == expected_reads
    Capture().replay()
    assert len(reads) == expected_reads  # The power windows pay nothing.
    assert order == ["startup", "nccl_init", "loaded", "weight_load", "allocated", "kv_init", "warmup",
                     *([] if eager else ["captured", "graph_capture"]), "executed", "executed", "prefill", "executed", "decode"]

    class Comm:
        def __init__(self):
            self.world_size, self.nccl_version = 2, 23000
            self._init_comm()

        def _init_comm(self):
            order.append("synchronized")

    def init_comms():
        for unique_name in ("tp:0", "ep:0"):
            Comm()

    order.clear()
    module._profile_collectives(init_comms, Comm)
    init_comms()
    assert order == ["tp_pynccl_start", "synchronized", "tp_pynccl_warmup",
                     "ep_pynccl_start", "synchronized", "ep_pynccl_warmup", "synchronized", "synchronized"]


def test_monitor_reads_only_the_child_while_it_is_at_a_phase(tmp_path, monkeypatch):
    monkeypatch.setenv("PQX_HOST_ID", "host")
    monkeypatch.setenv("FLUX_JOB_ID", "f123")
    monkeypatch.setenv("TMPDIR", gettempdir())
    monkeypatch.setattr(profile, "read_meminfo", lambda: dict.fromkeys(profile.MEMORY, 4096))
    export = tmp_path / "export.json"
    export.write_text(json.dumps(dict(conditions=dict(free_floor_bytes=2048, required_mem_available_bytes=[4096],
                                                     admission_limit_bytes=2048), serve=dict(env=dict(PQX_RELEASE_SHA256="a"*64)))))
    # The child blocks at the phase until its parent has persisted the process census.
    script = """
import os
from pathlib import Path
from prismaquant import spark_mem_profile as prof
local, results = map(Path, (os.environ["DSV41_LOCAL_DIR"], os.environ["DSV41_PROFILE_DIR"]))
assert local.parent == Path(os.environ["TMPDIR"])
assert (local / "memory_rank0.csv").exists() and not (results / "memory_rank0.csv").exists()
prof.cuda_memory = lambda *args: {"allocated": 0}
prof.mark("prefill", None, (), memory_prompt_tokens=128000, requests=1)
assert (local / "memory_proof.json").exists() and not (results / "trace_rank0.json").exists()
"""
    assert profile.trace([sys.executable, "-c", script], tmp_path, 0, export) == 0
    row = json.loads((tmp_path / "profile_rank0.jsonl").read_bytes())
    proof = json.loads((tmp_path / "memory_proof.json").read_bytes())
    child, = row["processes"]
    assert child["pid"] == proof["pid"] == row["pid"] and child["smaps_rollup"]["Pss"] > 0
    assert (proof["memory_prompt_tokens"], row["job_id"]) == (128000, "f123")
    receipt = json.loads((tmp_path / "trace_rank0.json").read_bytes())
    assert receipt["memory_sha256"] == profile.file_sha256hex(tmp_path / "memory_rank0.csv")
    assert receipt["profile_sha256"] == profile.file_sha256hex(tmp_path / "profile_rank0.jsonl")


def test_probe_uses_exported_cache_and_observed_work(monkeypatch):
    from prismaquant.spark_mem_probe import probe_argv, measure_probe

    monkeypatch.setenv("MASTER_ADDR", "192.0.2.99")
    monkeypatch.setenv("MASTER_PORT", "4567")
    spec = dict(topology="tp2", serve=dict(args=["--enforce-eager", "--kv-cache-memory-bytes", "2024842176"]))
    flags = probe_argv(spec, 1, "graph", 23000)
    assert flags[flags.index("--kv-cache-memory-bytes") + 1] == "2024842176"
    assert flags[flags.index("--node-rank") + 1] == "1" and "--headless" in flags and "--enforce-eager" not in flags
    assert json.loads(flags[flags.index("--compilation-config") + 1])["cudagraph_mode"] == "PIECEWISE"

    calls = []

    def complete(seed, length, generated, batch):
        calls.append((length, generated, batch))
        response = dict(usage=dict(prompt_tokens=length*batch, completion_tokens=generated*batch), choices=[dict(index=i) for i in range(batch)])
        if generated == 16:
            response["parity"] = [seed]*16, [-.5]*16
        return response

    report = measure_probe(complete, 131071, "graph", iter(range(0, 1000, 20)).__next__, sequences=2)
    assert calls[0] == (131071, 1, 2) and report["tokens"] == [i for i in range(4) for _ in range(16)]
    assert report["memory"] == dict(t_start=0, t_end=20, requests=2, prompt_tokens=262142, completion_tokens=2)
    assert report["windows"]["prefill"]["tokens"] == 4096 and report["windows"]["decode"]["tokens"] == 512
    with pytest.raises(ValueError, match="missing completions"):
        measure_probe(lambda *args: complete(*args[:-1], 1), 131071, "eager", sequences=2)
    with pytest.raises(ValueError, match="token usage drift"):
        measure_probe(lambda *args: complete(42, 128000, 1, 1), 131071, "eager")
    # Routed MXL1 uses the same graph flags.
    assert probe_argv(spec | dict(must_understand=["urtq1", "dsv41_mxl1_v1"]), 1, "graph", 23000) == flags


def test_profile_worker_selects_mxl1_runtime_identity_and_verifies_loaded_extension(tmp_path, monkeypatch):
    from zipfile import ZipFile

    seen = {}

    class Worker:
        rank = 0

        def load_model(self):
            self.model_runner = NS(get_model=lambda: NS(named_modules=lambda: ()), kv_caches=())
            self.model_config = NS(enforce_eager=True, max_model_len=8192)
            self.cache_config = NS(enable_prefix_caching=False, kv_cache_memory_bytes=124060608, gpu_memory_utilization=.9)
            self.parallel_config = NS(tensor_parallel_size=1, enable_expert_parallel=False)
            self.vllm_config = NS(scheduler_config=NS(max_num_seqs=1, max_num_batched_tokens=2048))

        def initialize_from_config(self, config):
            return config

    loaded_so = tmp_path / "_urtq.abi3.so"
    loaded_so.write_bytes(b"ELF-mxl1-sm121-exact")
    good_whl = tmp_path / "good.whl"
    with ZipFile(good_whl, "w") as zf:
        zf.writestr("pqx_ext/_urtq.abi3.so", b"ELF-mxl1-sm121-exact")
    bad_whl = tmp_path / "bad.whl"
    with ZipFile(bad_whl, "w") as zf:
        zf.writestr("pqx_ext/_urtq.abi3.so", b"ELF-stale-abi2-binary")

    for key in ("PQX_RELEASE_SHA256", "DSV41_IMAGE_DIGEST", "DSV41_FLOOR_BYTES", "DSV41_ADMISSION_BYTES", "PQX_EMBED_MODE", "PQX_ENGRAM_MODE", "PYTORCH_CUDA_ALLOC_CONF"):
        monkeypatch.setenv(key, "1")
    monkeypatch.setenv("DSV41_WHEEL", str(good_whl))
    monkeypatch.setitem(sys.modules, "vllm", NS(__version__="v1"))
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu_worker", NS(Worker=Worker))
    monkeypatch.setitem(sys.modules, "pqx_ext", NS(_urtq=NS(__file__=str(loaded_so))))
    monkeypatch.setitem(
        sys.modules,
        "vllm_pqx",
        NS(
            ops=NS(urtq1_route_census=lambda m: {}, urtq1_activation_census=lambda m: {}, resident_tensors=None),
            runtime_contract=NS(MXL1_RUNTIME_CONTRACT=dict(schema="mxl1")),
        ),
    )
    spec = spec_from_file_location("prismaquant.spark_mem_worker_mxl1_test", Path(profile.__file__).with_name("spark_mem_worker.py"))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    expected = dict(module.pqx_runtime.PIN_MXL1)
    monkeypatch.setattr(module.pqx_runtime, "identity_mxl1", lambda: expected)
    monkeypatch.setattr(module.pqx_runtime, "identity_v2", lambda: pytest.fail("unexpected identity_v2 call"))
    monkeypatch.setattr(module, "mark", lambda phase, model, caches, **evidence: seen.setdefault(phase, evidence))
    worker = module.ProfileWorker()
    worker.load_model()
    assert seen["weight_load"]["runtime"] == expected
    worker.initialize_from_config(NS(num_blocks=1061))
    assert seen["kv_init"]["live"]["wheel_sha256"] == profile.file_sha256hex(good_whl)

    monkeypatch.setenv("DSV41_WHEEL", str(bad_whl))
    seen.clear()
    with pytest.raises(ValueError, match="unexpected loaded URTQ extension"):
        worker.initialize_from_config(NS(num_blocks=1061))
    assert "kv_init" not in seen
