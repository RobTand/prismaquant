"""One Stage 4 workload inside a reserved rank. The DAG assigns ranks and modes."""
import argparse
import os
from pathlib import Path
from signal import SIGTERM
import subprocess
import time
from urllib.request import urlopen

from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from .spark_mem_profile import check, profile_json

GRAPH = dict(cudagraph_mode="PIECEWISE", use_breakable_cudagraph=True, cudagraph_capture_sizes=[1, 2, 4, 8])


def probe_argv(spec, rank, mode, port):
    flags = list(spec["serve"]["args"])
    if mode == "graph":
        flags.remove("--enforce-eager")
        flags += ["--compilation-config", codec.text(GRAPH)]
    if spec["topology"] == "tp2":
        flags += ["--nnodes", "2", "--node-rank", str(rank), "--master-addr", os.environ["MASTER_ADDR"],
                  "--master-port", os.environ["MASTER_PORT"], "--distributed-executor-backend", "mp"]
    frontend = ["--headless"] if rank else ["--served-model-name", "dsv41", "--host", "127.0.0.1", "--port", str(port)]
    return ["vllm", "serve", "/export/release", "--worker-cls", "prismaquant.spark_mem_worker.ProfileWorker",
            "--no-enable-flashinfer-autotune", *frontend, *flags]


def measure_probe(complete, length, mode, clock=time.time):
    """The first request belongs to the memory proof. Later requests do not change it."""
    complete(42, length, 1)
    tokens, logprobs = [], []
    for seed, size in enumerate((300, 40, 64, 17)):
        ids, scores = complete(seed, size, 16)
        check.require(len(ids) == len(scores) == 16, "short parity response")
        tokens.extend(ids)
        logprobs.extend(scores)
    report = dict(tokens=tokens, logprobs=logprobs)
    if mode == "graph":
        windows = {}
        for phase, size, generated, work in (("prefill", 2048, 1, 2048), ("decode", 64, 256, 256)):
            complete(500, size, 1)
            count, start = 0, clock()
            while clock() - start < 60:
                complete(600 + count, size, generated)
                count += 1
            windows[phase] = dict(t_start=start, t_end=clock(), tokens=count * work)
        report["windows"] = windows
    return report


def _client(endpoint, mode, length):
    # The pinned Stage 4 kit supplies only the deterministic prompt and HTTP helpers.
    from spark_2x_client import det_prompt_ids, extract_tokens_and_logprobs, post_completion

    def complete(seed, size, count):
        response = post_completion(endpoint, "dsv41", det_prompt_ids(seed, size), max_tokens=count,
                                   logprobs=1 if count == 16 else None, timeout=3600)
        usage = response["usage"]
        check.require((usage["prompt_tokens"], usage["completion_tokens"]) == (size, count), "token usage drift")
        return extract_tokens_and_logprobs(response) if count == 16 else None

    return measure_probe(complete, length, mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("eager", "graph"))
    parser.add_argument("--port", type=int, default=23296)
    args = parser.parse_args()
    rank = int(os.environ["DSV41_PROFILE_RANK"])
    root = Path(os.environ["DSV41_PROFILE_DIR"])
    raw = Path("/export/export.json").read_bytes()
    spec = profile_json(raw)
    cond = spec["conditions"]
    check.require(cond["context_tokens"] < cond.get("max_model_len", cond["context_tokens"]), "reserve an output slot in max_model_len")
    check.require(spec["topology"] in ("tp1", "tp2") and rank in range(len(spec["resident_by_rank"])), "invalid rank")
    env = os.environ.copy()
    if args.mode == "graph":
        env["DSV41_GRAPH_COUNT_OUT"] = str(root / "graph_replays_rank{rank}.json")
    else:
        env["DSV41_INSPECT_OUT"] = str(root / "inspect_rank{rank}.json")
    endpoint = f"http://127.0.0.1:{args.port}/v1"
    done = root / "probe.json"
    check.require(not done.exists(), "reuse of probe output")
    with subprocess.Popen(probe_argv(spec, rank, args.mode, args.port), env=env) as server:
        try:
            deadline = time.monotonic() + (7200 if rank else 2400)
            while True:
                check.require(server.poll() is None and time.monotonic() < deadline, "server exited or probe timed out")
                if rank:
                    if done.exists():
                        break
                else:
                    try:
                        with urlopen(endpoint + "/models", timeout=5) as reply:
                            if reply.status == 200:
                                break
                    except OSError:
                        pass
                time.sleep(1)
            if not rank:
                report = _client(endpoint, args.mode, cond["context_tokens"])
                report.update(job_id=env["FLUX_JOB_ID"], export_sha256=bytes_sha256hex(raw), mode=args.mode)
                check.require(server.poll() is None, "server exited during probe")
                pending = done.with_suffix(".tmp")
                pending.write_bytes(codec.encoded(report))
                pending.replace(done)
        finally:
            server.terminate()
            try:
                check.require(server.wait(timeout=120) in (0, -SIGTERM), "server shutdown failed")
            except subprocess.TimeoutExpired:
                server.kill()
                raise


if __name__ == "__main__":
    main()
