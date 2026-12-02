"""Run one CPU benchmark against pinned PACT inputs. Use the Flux runner."""
import json
import os
import signal
import sys
import time
from tempfile import TemporaryDirectory
from collections import Counter
from fractions import Fraction
from pathlib import Path

from prismaquant import pact_v2_binder as binder, pact_v2_cli as cli
from prismaquant.digests import DIRECT_ASCII_STRICT as codec
from tests.pact_v2_fixtures import BF, D, BlockOption, OperatorUse, TraceEdge, WorkloadCaps, historical_frontier_inputs, one_block, op_row, price, receipt_fixture, register

CAMPAIGN = Path("/mnt/shared/flux-jobs/pact-v2-full28-20261202/stage3-w1-5574/after")


def measure(name, inputs, backend, out, witness=None):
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
            if witness is not None:
                kwargs["baseline"] = tuple(sorted(witness["assignment"].items()))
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
    if witness is not None:
        assert doc["status"] == "complete" and codec.encoded(doc["points"]) == codec.encoded([witness])
    assert doc["status"] in {"complete", "search_limit", "infeasible"}, doc["first_refusal"]
    result = dict(name=name, backend=backend, incumbent=None if witness is None else witness["assignment_sha256"],
                  start=start, end=end, solve_s=timings[0],
                  solve_calls=timings, wall_s=end-start, counters=doc["counters"], status=doc["status"],
                  refusal=doc["first_refusal"], point_ids=[p["point_id"] for p in doc["points"]],
                  replayed=len(doc["points"]), samples=stacks)
    (out / (name + ".frontier.json")).write_bytes(raw)
    (out / (name + ".json")).write_text(json.dumps(result, indent=2))
    print(name, doc["status"], timings, doc["counters"], flush=True)


def moe_inputs(root, layers):
    receipt = receipt_fixture(root)
    receipt["scope"].update(structure="routed_moe", routing_trace_sha256="8"*64, routing_histogram={"0": 1})
    menus = []
    for layer in range(layers):
        for group in ("attention", "experts"):
            module = f"model.layers.{layer}.{group}"
            roles = ("out",) if group == "attention" else tuple(f"expert{i}.w2" for i in range(8))
            members = tuple(f"{module}.{role}" for role in roles)
            menu = []
            for k, (rung, size, resident, ticks) in enumerate(((512, 4, 7, 11), (768, 8, 14, 5), (1024, 14, 10, 9))):
                key = f"{module}/{rung}"
                op = op_row(BF, module, roles, (rung,)*len(roles))
                register(receipt, key, op | {"structure": "dense" if group == "attention" else "routed_moe"})
                loss = (2-k)*(9 + (layer*7 + len(roles)) % 17)
                menu.append(BlockOption(dict.fromkeys(members, f"{BF}_R{rung}"), loss, size*2**20,
                    {D: str(Fraction(ticks, 1000))}, (OperatorUse(key, module, members),),
                    (resident*2**20,), (0,), (0,)))
            menus.append(tuple(menu))
    edge = "physical"
    launch = [BF+"/kernel", D+"/decoder"]
    receipt["boundary_rows"] = [dict(phase=D, edge=edge, left=launch, right=launch, price=price(0))]
    receipt["checkpoint_rows"] = [dict(phase=D, active_set=[BF], price=price(0))]
    trace = tuple(TraceEdge(edge, i, i+1) for i in range(len(menus)-1))
    case = one_block(root, receipt, menus[0][0], blocks=tuple(menus), edges={D: trace})
    witness = [m[i % 3] for i, m in enumerate(menus)]
    caps = WorkloadCaps(sum(o.wire_bytes for o in witness), (sum(o.resident_bytes[0] for o in witness),),
                        None, sum(Fraction(o.phase_ms[D]) for o in witness))
    return case.inputs(caps=caps)


def inputs_for(case, root):
    if case == "frontier_292083c93":
        return historical_frontier_inputs(root)
    if case in ("moe45", "moe80"):
        return moe_inputs(root, int(case[3:]))
    path, = CAMPAIGN.glob("*/" + case + "/solve.argv.json")
    argv = json.loads(path.read_bytes())
    return cli.PactV2Sweep.from_args(cli.build_parser(replay=False).parse_args(argv[3:])).solve_inputs()


if __name__ == "__main__":
    backend, case, *frontiers = sys.argv[1:]
    witness = None
    if frontiers:
        path, = frontiers
        witness, = json.loads(Path(path).read_bytes())["points"]
    with TemporaryDirectory() as root:
        measure(case, inputs_for(case, Path(root)), backend, Path(os.environ["OUT"]), witness)
