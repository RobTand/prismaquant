"""Observe one vLLM worker inside the assigned container. Read Netdata on the host."""
import argparse
import csv
import heapq
import math
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from urllib.parse import urlencode
from urllib.request import urlopen

from .contract_checks import Contract, strict_json_loads
from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex, file_sha256hex
from .io_spans import PeriodicSampler, read_meminfo, read_proc_status

check = Contract(prefix="Spark profile: ")
MEMORY = ("MemAvailable", "MemFree", "Cached", "AnonPages", "Mapped", "SwapFree")
HEADER = ["time", *(f"{key}_kB" for key in MEMORY)]
PHASES = ("startup", "nccl_init", "weight_load", "kv_init", "warmup", "graph_capture", "prefill", "decode")
PYNCCL = ("tp_pynccl_start", "tp_pynccl_warmup", "ep_pynccl_start", "ep_pynccl_warmup")
REPLAY_COUNTERS = ("allocation.all.allocated", "segment.all.allocated")
# URTQ1 changes from FP32 to H16 above 3 slots for each global expert (pqx-ext, urtq_moe_h16): at 193 rows of 6 slots for 384 experts.
H16_ROWS, H16_REL_L2 = 193, 0.005
_MAPPING = re.compile(r"^([\da-f]+)-[\da-f]+ (\S+) (\S+) (\S+) (\d+)\s*(.*)$")


def profile_json(raw):
    return strict_json_loads(raw, duplicate=check.exception, constant=check.exception)


def _mappings(lines):
    current = None
    for line in lines:
        if match := _MAPPING.match(line):
            if current:
                yield current
            start, perms, offset, device, inode, name = match.groups()
            current = dict(name=name, device=device, inode=int(inode), offset=int(offset, 16),
                           start=int(start, 16), shared=perms.endswith("s"))
        elif line.startswith(("Rss:", "Pss:", "Shared_Clean:", "Shared_Dirty:")):
            field, size, unit = line.split()
            check.require(unit == "kB", "unexpected smaps unit")
            current[field[:-1]] = int(size) * 1024
    if current:
        yield current


def process_memory(proc, pid, boot):
    path = proc / str(pid)

    def lifetime():
        return boot + ":" + (path / "stat").read_text().rpartition(")")[2].split()[19]

    owner = lifetime()
    name = (path / "comm").read_text().strip()
    status = read_proc_status(path / "status")
    rollup = read_proc_status(path / "smaps_rollup")
    with (path / "smaps").open(errors="replace") as stream:
        shared = (m for m in _mappings(stream) if m["Rss"] and (m["shared"] or m["Shared_Clean"] or m["Shared_Dirty"]))
        mappings = heapq.nlargest(8, shared, key=lambda m: m["Rss"])
    check.require(owner == lifetime() and rollup["Pss"] >= 0, f"unstable PID {pid}")
    return dict(pid=pid, process_lifetime=owner, name=name, RssAnon=status["RssAnon"], RssShmem=status["RssShmem"],
                smaps_rollup=rollup, shared_mappings=mappings)


def worker_processes(parent, worker):
    """Read descendants from the monitor so that Linux ptrace_scope=1 permits smaps."""
    import psutil

    proc = Path("/proc")
    boot = (proc / "sys/kernel/random/boot_id").read_text().strip()
    rows = []
    command = psutil.Process(parent)
    for process in [command, *command.children(recursive=True)]:
        try:
            if process.status() != psutil.STATUS_ZOMBIE:
                rows.append(process_memory(proc, process.pid, boot))
        except (FileNotFoundError, ProcessLookupError, psutil.NoSuchProcess):
            continue
    check.require(worker in {p["pid"] for p in rows}, "worker outside monitored process tree")
    return rows


def unique_bytes(tensors):
    by_storage = {}
    for tensor in tensors:
        storage = tensor.untyped_storage()
        key, size = (tensor.device, storage.data_ptr()), storage.nbytes()
        check.require(by_storage.setdefault(key, size) == size, "ambiguous storage")
    return sum(by_storage.values())


def engram_wkv_bytes(model, resident_tensors):
    """Report storage already charged to the model. Include both planes of a native WKV."""
    return {name[name.rindex("layers."):]: unique_bytes(resident_tensors(module, device="cuda"))
            for name, module in model.named_modules() if name.endswith(".engram.wkv")}


def routed_parity(model):
    """Compare batches of each kind of routed layer with the same rows in calls of one row.

    The experts of a layer are URTQ1, MXL1 or both. vLLM calls ``apply`` of the method: it runs every codec of the layer and adds
    all slots. A plan of the layer runs only its own codec. The routes take each expert in turn, so each codec gets slots."""
    import torch
    from vllm_pqx import ops
    from vllm_pqx.moe import PqxMoEMethod

    kinds, cases = {}, []
    for name, layer in model.named_modules():
        if isinstance(getattr(layer, "quant_method", None), PqxMoEMethod):
            kinds.setdefault(tuple(sorted(ops.urtq1_route_census(layer))), (name, layer))
    for codecs, (name, layer) in kinds.items():
        method, generator = layer.quant_method, torch.Generator().manual_seed(410193)
        slots = H16_ROWS, method.topk
        batch = [t.to(next(layer.parameters()).device) for t in (
            torch.randn((H16_ROWS, method.hidden_size), generator=generator).mul(0.5).bfloat16(),
            torch.rand(slots, generator=generator).softmax(1),
            torch.arange(H16_ROWS * method.topk).view(slots) % method.global_num_experts)]

        def run(*calls):
            return torch.cat([method.apply(layer, *(t[rows] for t in batch)) for rows in calls]).double()

        with torch.inference_mode():
            single = run(*(slice(i, i + 1) for i in range(H16_ROWS)))
            small, full = run(slice(H16_ROWS - 1)), run(slice(H16_ROWS))
            error, scale = (full - single).norm(dim=1), single.norm(dim=1)
            cases.append(dict(layer=name, codecs=codecs, total=H16_ROWS, matched=int((error / scale <= H16_REL_L2).sum()),
                              fp32_small_m_bit_equal_pct=100 * (small == single[:-1]).double().mean().item(),
                              h16_rel_l2_error=(error.norm() / scale.norm()).item()))
    return cases


def cuda_memory(model, caches):
    import torch
    from vllm_pqx import ops

    if not torch.cuda.is_initialized():
        check.require(model is None and not caches, "missing CUDA context")
        return dict(allocated=0, reserved=0, model_bytes=0, kv_bytes=0, unique_bytes=0, workspace_bytes=0)
    torch.cuda.synchronize()
    weights = ops.resident_tensors(model, device="cuda") if model is not None else ()
    pools = {}
    for module in model.modules() if model is not None else ():
        for pool in (getattr(module, "_pqx_urtq1_workspace", None), getattr(getattr(module, "quant_config", None), "_urtq_pool", None)):
            if pool is not None:
                pools[id(pool)] = pool
    return dict(allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(), free=torch.cuda.mem_get_info()[0],
                model_bytes=unique_bytes(weights), kv_bytes=unique_bytes(caches), unique_bytes=unique_bytes((*weights, *caches)),
                workspace_bytes=sum(pool.workspace_bytes() for pool in pools.values()))


def mark(phase, model, caches, **evidence):
    start = time.time()
    row = dict(phase=phase, start=start, pid=os.getpid(), cuda=cuda_memory(model, caches), **evidence)
    with socket.socket(socket.AF_UNIX) as client:
        client.settimeout(120)
        client.connect(os.environ["DSV41_PROFILE_SOCKET"])
        client.sendall(codec.encoded(row))
        client.shutdown(socket.SHUT_WR)
        check.require(client.recv(1) == b"+", "monitor did not record phase")


def _record(channel, root, identity, parent, floor):
    with channel:
        channel.settimeout(120)
        with channel.makefile("rb") as stream:
            row = profile_json(stream.read())
        mem = read_meminfo()
        check.require(mem["MemAvailable"] >= floor, "phase crossed the free floor")
        row.update(identity, available=mem["MemAvailable"], swap_free=mem["SwapFree"], processes=worker_processes(parent, row["pid"]), end=time.time())
        with (root / f"profile_rank{identity['rank']}.jsonl").open("a") as stream:
            stream.write(codec.text(row) + "\n")
        if row["phase"] == "prefill" and identity["rank"] == 0:
            with (root / "memory_proof.json").open("x") as stream:
                codec.dump(identity | dict(pid=row["pid"], memory_prompt_tokens=row["memory_prompt_tokens"],
                                           requests=row["requests"], end=row["end"]), stream)
        channel.sendall(b"+")


def trace(command, root, rank, export):
    """Sample the whole command. A floor breach stops only its process group."""
    raw = export.read_bytes()
    spec = profile_json(raw)
    cond = spec["conditions"]
    floor = check.integer(cond["free_floor_bytes"], where="free_floor_bytes", minimum=1)
    check.require(0 <= rank < len(cond["required_mem_available_bytes"]), "invalid rank")
    required = check.integer(cond["required_mem_available_bytes"][rank], where="required memory", minimum=floor + 1)
    limit = check.integer(cond["admission_limit_bytes"], where="admission_limit_bytes", minimum=1)
    check.require(required - floor <= limit, "rank exceeds admission_limit_bytes")
    identity = dict(host_id=os.environ["PQX_HOST_ID"], job_id=os.environ["FLUX_JOB_ID"], rank=rank,
                    export_sha256=bytes_sha256hex(raw), release_sha256=spec["serve"]["env"]["PQX_RELEASE_SHA256"])
    env = dict(os.environ, DSV41_PROFILE_RANK=str(rank), DSV41_PROFILE_DIR=str(root), DSV41_FLOOR_BYTES=str(floor),
               DSV41_ADMISSION_BYTES=str(limit))
    for name, value in spec["serve"]["env"].items():
        check.require(name in {"PQX_RELEASE_SHA256", "PQX_EMBED_MODE", "PQX_ENGRAM_MODE", "PYTORCH_CUDA_ALLOC_CONF"}
                      and env.setdefault(name, value) == value, f"environment differs at {name}")
    root.mkdir(parents=True, exist_ok=True)
    receipt = f"trace_rank{rank}.json"
    check.require(not (root / receipt).exists(), "reuse of profile output")
    with TemporaryDirectory(dir=os.getenv("TMPDIR") or os.getenv("FLUX_SCRATCH")) as scratch:
        local = Path(scratch)
        memory, profile = local / f"memory_rank{rank}.csv", local / f"profile_rank{rank}.jsonl"
        env.update(DSV41_PROFILE_SOCKET=str(local / "phase"), DSV41_LOCAL_DIR=scratch)
        rc = _monitor(command, env, identity, memory, profile, required, floor)
        (local / receipt).write_bytes(codec.encoded(identity | dict(exit_code=rc, memory_sha256=file_sha256hex(memory),
                                                                   profile_sha256=file_sha256hex(profile))))
        # Copy completed files on the results filesystem. Link the receipt last and never overwrite evidence.
        with TemporaryDirectory(dir=root) as stage:
            for path in sorted(local.iterdir(), key=lambda p: p.name == receipt):
                if path.is_file():
                    os.link(shutil.copyfile(path, Path(stage) / path.name), root / path.name)
        return rc


def _monitor(command, env, identity, memory, profile, required, floor):
    with socket.socket(socket.AF_UNIX) as server, memory.open("x") as out:
        server.bind(env["DSV41_PROFILE_SOCKET"])
        server.listen()
        server.settimeout(0.25)
        writer = csv.writer(out)

        def sample(initial=False):
            mem = read_meminfo()
            check.require(mem["MemAvailable"] >= floor, "crossed the free floor")
            if initial:
                check.require(mem["MemAvailable"] >= required, "insufficient startup memory")
                writer.writerow(HEADER)
            writer.writerow([time.time(), *(mem[k] // 1024 for k in MEMORY)])

        sample(initial=True)
        profile.touch(exist_ok=False)
        with subprocess.Popen(command, env=env, start_new_session=True) as child:
            failures = []

            def guard():
                try:
                    sample()
                except Exception as exc:
                    failures.append(exc)
                    if child.poll() is None:
                        os.killpg(child.pid, signal.SIGKILL)
                    return False

            try:
                with PeriodicSampler(guard, interval_s=0.05, name="Spark floor", tick_first=False):
                    while child.poll() is None:
                        try:
                            channel, _ = server.accept()
                        except TimeoutError:
                            continue
                        _record(channel, profile.parent, identity, child.pid, floor)
                if failures:
                    raise failures[0]
                sample()
            finally:
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGKILL)
    return child.returncode


def spark_series(start, end, opener=urlopen):
    """Preserve timestamps, cadence, dimension names and units of the local charts."""
    def read(query):
        with opener("http://127.0.0.1:19999/api/v1/" + query, timeout=15) as response:
            return profile_json(response.read())

    charts = read("charts")["charts"]
    power, = (name for name in charts if name.startswith("nvidia_smi.") and name.endswith("_power_draw"))
    series = {}
    for key, name in (("power", power), ("memory", "system.ram")):
        meta = charts[name]
        step = meta["update_every"]
        query = urlencode(dict(chart=name, after=math.floor(start - 2 * step), before=math.ceil(end + step),
                               points=0, group="average", format="json", options="seconds"))
        deadline = time.monotonic() + 3 * step
        while True:
            raw = read("data?" + query)
            check.require(raw["data"] and raw["labels"][0] == "time", f"empty series {name}")
            if max(row[0] for row in raw["data"]) >= end:
                break
            check.require(time.monotonic() < deadline, f"stale series {name}")
            time.sleep(1)
        units = meta["units"]
        series[key] = dict(chart=name, labels=raw["labels"], units="W" if units.lower() in ("watt", "watts") else units,
                           data=sorted(raw["data"]), update_every=raw.get("view_update_every") or step)
    return series


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("trace", "netdata"))
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--export", type=Path)
    cmd = sys.argv[1:]
    boundary = cmd.index("--") if "--" in cmd else len(cmd)
    args = parser.parse_args(cmd[:boundary])
    if args.action == "trace":
        check.require(args.export and cmd[boundary + 1:], "trace needs --export and a command after --")
        return trace(cmd[boundary + 1:], args.results, args.rank, args.export)
    with (args.results / f"memory_rank{args.rank}.csv").open() as stream:
        rows = csv.DictReader(stream)
        start = float(next(rows)["time"])
        end = max(float(row["time"]) for row in rows)
    report = dict(rank=args.rank, job_id=os.environ["FLUX_JOB_ID"], host_id=socket.gethostname().split(".")[0], **spark_series(start, end))
    with (args.results / f"netdata_rank{args.rank}.json").open("x") as file:
        codec.dump(report, file)


if __name__ == "__main__":
    raise SystemExit(main())
