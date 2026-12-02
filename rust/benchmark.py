"""Run one CPU benchmark against pinned PACT inputs. Use the Flux runner."""
import json
import os
import signal
import sys
import time
from collections import Counter
from pathlib import Path

from prismaquant import pact_v2_binder as binder, pact_v2_cli as cli
from prismaquant.digests import DIRECT_ASCII_STRICT as codec

CAMPAIGN = Path("/mnt/shared/flux-jobs/pact-v2-full28-20261202/stage3-w1-5574/after")


def measure(name, inputs, backend, out):
    timings = []
    stacks = Counter()
    original = binder.solve_pact_v2

    def sample(_signum, frame):
        while frame and "pact_exact_v2" not in frame.f_code.co_filename:
            frame = frame.f_back
        if frame:
            stacks[frame.f_code.co_name] += 1

    def timed(*args, **kwargs):
        start = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            timings.append(time.perf_counter() - start)

    binder.solve_pact_v2 = timed
    start = time.time()
    signal.signal(signal.SIGPROF, sample)
    signal.setitimer(signal.ITIMER_PROF, .01, .01)
    try:
        if backend == "rust":
            inputs = dict(inputs, backend=backend)
        doc = binder.solve_and_publish_v2(**inputs)
        raw = codec.encoded(doc)
        # The Rust publication path already replays all points in one fresh solve.
        if backend == "python":
            for point in doc["points"]:
                binder.replay_pareto_v2(doc, raw, codec.sha256(doc), point_id=point["point_id"], **inputs)
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)
        binder.solve_pact_v2 = original
    end = time.time()
    assert doc["status"] in {"complete", "search_limit", "infeasible"}, doc["first_refusal"]
    result = dict(name=name, backend=backend, start=start, end=end, solve_s=timings[0],
                  solve_calls=timings, wall_s=end-start, counters=doc["counters"], status=doc["status"],
                  refusal=doc["first_refusal"], point_ids=[p["point_id"] for p in doc["points"]],
                  replayed=len(doc["points"]), samples=stacks)
    (out / (name + ".frontier.json")).write_bytes(raw)
    (out / (name + ".json")).write_text(json.dumps(result, indent=2))
    print(name, doc["status"], timings, doc["counters"], flush=True)


if __name__ == "__main__":
    backend, case = sys.argv[1:]
    original = list(CAMPAIGN.glob("*/" + case + "/solve.argv.json"))
    argv = json.loads(original[0].read_bytes())
    inputs = cli.PactV2Sweep.from_args(cli.build_parser(replay=False).parse_args(argv[3:])).solve_inputs()
    measure(case, inputs, backend, Path(os.environ["OUT"]))
