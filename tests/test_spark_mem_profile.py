"""One CPU, 1 GiB. No network, GPU or live vLLM process."""
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
import json
from pathlib import Path
import sys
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


def test_trace_refuses_floor_before_launch(tmp_path, monkeypatch):
    monkeypatch.setenv("PQX_HOST_ID", "host")
    monkeypatch.setenv("FLUX_JOB_ID", "f123")
    monkeypatch.setattr(profile, "read_meminfo", lambda: dict.fromkeys(profile.MEMORY, 1024))
    export = tmp_path / "export.json"
    export.write_text(json.dumps(dict(conditions=dict(free_floor_bytes=2048), serve=dict(env=dict(PQX_RELEASE_SHA256="a"*64)))))
    with pytest.raises(ValueError, match="free floor"):
        profile.trace(["not-a-command"], tmp_path, 0, export)
    assert (tmp_path / "memory_rank0.csv").read_text().splitlines()[1].endswith(",1,1,1,1,1,1")
    assert not (tmp_path / "trace_rank0.json").exists()


@pytest.mark.parametrize("eager", [True, False])
def test_phase_hooks_follow_completed_chunks_and_detach(tmp_path, monkeypatch, eager):
    order = []

    class Worker:
        rank = 0

        def init_device(self):
            self.model_runner = NS(get_model=lambda: NS(named_modules=lambda: ()), kv_caches=["cache"], capture_model=lambda: order.append("captured"),
                                   execute_model=lambda out: order.append("executed"))
            self.model_config = NS(enforce_eager=eager, max_model_len=8192)
            self.cache_config = NS(enable_prefix_caching=False, kv_cache_memory_bytes=124060608, gpu_memory_utilization=.9)
            self.parallel_config = NS(tensor_parallel_size=1, enable_expert_parallel=False)
            self.vllm_config = NS(scheduler_config=NS(max_num_seqs=1, max_num_batched_tokens=2048))
            self.vllm_config.compilation_config = NS(cudagraph_mode=NS(name="PIECEWISE"), use_breakable_cudagraph=True,
                                                     cudagraph_capture_sizes=[1, 2, 4, 8])

        def load_model(self):
            order.append("loaded")

        def initialize_from_config(self, config):
            order.append("allocated")

        def compile_or_warm_up_model(self):
            if not eager:
                self.model_runner.capture_model()

    def record(phase, model, caches, **evidence):
        if phase == "prefill":
            assert evidence == dict(memory_prompt_tokens=7)
        if phase == "kv_init":
            assert evidence["live"]["num_blocks"] == 1061 and evidence["live"]["kv_cache_bytes"] == 124060608
        order.append(phase)

    for key in ("PQX_RELEASE_SHA256", "DSV41_IMAGE_DIGEST", "DSV41_FLOOR_BYTES", "PQX_EMBED_MODE", "PQX_ENGRAM_MODE", "PYTORCH_CUDA_ALLOC_CONF"):
        monkeypatch.setenv(key, "1")
    monkeypatch.setenv("DSV41_WHEEL", __file__)
    monkeypatch.setenv("DSV41_PROFILE_RANK", "0")
    monkeypatch.setitem(sys.modules, "vllm", NS(__version__="v1"))
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu_worker", NS(Worker=Worker))
    monkeypatch.setitem(sys.modules, "vllm_pqx", NS(ops=NS(urtq1_route_census=lambda m: {}, urtq1_activation_census=lambda m: {}, resident_tensors=None)))
    spec = spec_from_file_location("prismaquant.spark_mem_worker", Path(profile.__file__).with_name("spark_mem_worker.py"))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.pqx_runtime, "identity_v2", lambda: {})
    monkeypatch.setattr(module, "mark", record)
    worker = module.ProfileWorker()
    worker.parallel_config = NS(tensor_parallel_size=1)
    worker.init_device()
    worker.load_model()
    worker.initialize_from_config(NS(num_blocks=1061))
    runner = worker.model_runner
    original = runner.execute_model
    worker.compile_or_warm_up_model()
    start = NS(req_id="a", prompt_len=7, num_computed_tokens=0)
    for fresh, offset, count, output in [([start], 0, 4, 0), ([], 4, 3, 0), ([], 7, 1, 1)]:
        cached = NS(req_ids=["a"], num_output_tokens=[output], num_computed_tokens=[offset])
        runner.execute_model(NS(scheduled_new_reqs=fresh, num_scheduled_tokens={"a": count}, scheduled_cached_reqs=cached))
    assert runner.execute_model is original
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
    monkeypatch.setattr(profile, "read_meminfo", lambda: dict.fromkeys(profile.MEMORY, 4096))
    export = tmp_path / "export.json"
    export.write_text(json.dumps(dict(conditions=dict(free_floor_bytes=2048), serve=dict(env=dict(PQX_RELEASE_SHA256="a"*64)))))
    # The child blocks at the phase until its parent has persisted the process census.
    script = """
import os
from prismaquant import spark_mem_profile as prof
prof.cuda_memory = lambda *args: {"allocated": 0}
prof.mark("prefill", None, (), memory_prompt_tokens=128000)
"""
    assert profile.trace([sys.executable, "-c", script], tmp_path, 0, export) == 0
    row = json.loads((tmp_path / "profile_rank0.jsonl").read_bytes())
    proof = json.loads((tmp_path / "memory_proof.json").read_bytes())
    child, = row["processes"]
    assert child["pid"] == proof["pid"] == row["pid"] and child["smaps_rollup"]["Pss"] > 0
    assert (proof["memory_prompt_tokens"], row["job_id"]) == (128000, "f123")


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

    def complete(seed, length, generated):
        calls.append((length, generated))
        if generated == 16:
            return [seed]*16, [-.5]*16

    report = measure_probe(complete, 131071, "graph", iter(range(0, 1000, 20)).__next__)
    assert calls[0] == (131071, 1) and report["tokens"] == [i for i in range(4) for _ in range(16)]
    assert report["windows"]["prefill"]["tokens"] == 4096 and report["windows"]["decode"]["tokens"] == 512
