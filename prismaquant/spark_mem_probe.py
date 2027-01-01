"""One Stage 4 workload inside a reserved rank. The DAG assigns ranks and modes."""
import argparse
from collections import Counter
import os
from pathlib import Path
from signal import SIGTERM
import subprocess
import time
from urllib.request import urlopen

from .digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from .spark_mem_profile import check, profile_json
from .urtq_names import MXL1_TOKEN

GRAPH = dict(cudagraph_mode="PIECEWISE", use_breakable_cudagraph=True, cudagraph_capture_sizes=[1, 2, 4, 8])
PARITY_PROMPTS = (300, 40, 64, 17)
WINDOWS = {"prefill": (2048, 1), "decode": (64, 256)}


def probe_argv(spec, rank, mode, port):
    check.require(not (mode == "graph" and MXL1_TOKEN in spec.get("must_understand", ())),
                  "routed MXL1 requires eager mode")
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


def measure_probe(complete, length, mode, clock=time.time, sequences=1, *, collect_windows=None):
    """Keep HTTP usage and wall-clock intervals separate for the memory batch, parity requests and power windows."""
    def issue(totals, seed, size, count, batch=1):
        response = complete(seed, size, count, batch)
        usage, choices = response["usage"], response["choices"]
        check.require(len(choices) == batch and sorted(c["index"] for c in choices) == list(range(batch)), "missing completions")
        prompt, generated = (check.integer(usage[k], where=k, minimum=1) for k in ("prompt_tokens", "completion_tokens"))
        check.require((prompt, generated) == (batch * size, batch * count), "token usage drift")
        totals.update(requests=len(choices), prompt_tokens=prompt, completion_tokens=generated)
        return response

    memory, parity = Counter(), Counter()
    start = clock()
    issue(memory, 42, length, 1, sequences)
    report = dict(memory=dict(t_start=start, t_end=clock(), **memory))
    start = clock()
    tokens, logprobs = [], []
    for seed, size in enumerate(PARITY_PROMPTS):
        ids, scores = issue(parity, seed, size, 16)["parity"]
        check.require(len(ids) == len(scores) == 16, "short parity response")
        tokens.extend(ids)
        logprobs.extend(scores)
    report.update(tokens=tokens, logprobs=logprobs, parity=dict(t_start=start, t_end=clock(), **parity))
    if mode == "graph" if collect_windows is None else collect_windows:
        windows = {}
        for phase, (size, generated) in WINDOWS.items():
            issue(Counter(), 500, size, 1)
            work, start = Counter(), clock()
            while clock() - start < 60:
                issue(work, 600 + work["requests"], size, generated)
            windows[phase] = dict(t_start=start, t_end=clock(), tokens=work["prompt_tokens" if phase == "prefill" else "completion_tokens"], **work)
        report["windows"] = windows
    return report


def _client(endpoint, mode, cond, *, collect_windows=None):
    # The pinned Stage 4 kit supplies only the deterministic prompt and HTTP helpers.
    from spark_2x_client import det_prompt_ids, extract_tokens_and_logprobs, post_completion

    def complete(seed, size, count, batch):
        prompts = [det_prompt_ids(seed + i, size) for i in range(batch)]
        response = post_completion(endpoint, "dsv41", prompts[0] if batch == 1 else prompts, max_tokens=count,
                                   logprobs=1 if count == 16 else None, timeout=3600)
        if count == 16:
            response["parity"] = extract_tokens_and_logprobs(response)
        return response

    return measure_probe(complete, cond["context_tokens"], mode, sequences=cond["sequences"],
                         collect_windows=collect_windows)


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
    has_mxl1 = MXL1_TOKEN in spec.get("must_understand", ())
    check.require(not (args.mode == "graph" and has_mxl1), "routed MXL1 requires eager mode")
    check.require(cond["context_tokens"] < cond["max_model_len"], "reserve an output slot in max_model_len")
    check.require(spec["topology"] in ("tp1", "tp2") and rank in range(len(spec["resident_by_rank"])), "invalid rank")
    env = os.environ.copy()
    if args.mode == "eager":
        env["DSV41_INSPECT_OUT"] = str(Path(env["DSV41_LOCAL_DIR"]) / "inspect_rank{rank}.json")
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
                report = _client(endpoint, args.mode, cond, collect_windows=(args.mode == "graph" or has_mxl1))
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
