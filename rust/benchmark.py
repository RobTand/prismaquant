"""Run one CPU benchmark against pinned PACT inputs. Use the Flux runner."""
import gzip
import json
import math
import os
import signal
import sys
import time
from tempfile import TemporaryDirectory
from urllib.parse import urlencode
from urllib.request import urlopen
from collections import Counter
from fractions import Fraction
from pathlib import Path

from prismaquant import pact_v2_binder as binder, pact_v2_cli as cli
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, is_sha256hex
from tests.pact_v2_fixtures import BF, D, BlockOption, OperatorUse, TraceEdge, WorkloadCaps, historical_frontier_inputs, one_block, op_row, price, receipt_fixture, register

CAMPAIGN = Path("/mnt/shared/flux-jobs/pact-v2-full28-20261202/stage3-w1-5574/after")


def measure(name, inputs, backend, out, witness=None):
    timings = []
    backends = []
    stacks = Counter()
    original = binder.solve_pact_v2

    def sample(_signum, frame):
        while frame and "pact_exact_v2" not in frame.f_code.co_filename:
            frame = frame.f_back
        if frame:
            stacks[frame.f_code.co_name] += 1

    def timed(*args, **kwargs):
        backends.append(kwargs.get("backend", "python"))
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
                  solve_calls=timings, solve_backends=backends, wall_s=end-start, counters=doc["counters"], status=doc["status"],
                  independent_python_verified=doc["independent_python_verified"],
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


def collect_host_series(windows, out):
    hosts = {"dl380g10": "127.0.0.1", "sparky": "192.168.1.180", "sparklina": "192.168.1.110"}
    series, busy = {}, {}
    for label, (start, end) in windows.items():
        series[label], busy[label] = {}, {}
        for host, address in hosts.items():
            charts = series[label][host] = {}
            for chart in ("system.cpu", "system.io", "system.ram"):
                query = urlencode(dict(chart=chart, after=math.floor(start), before=math.ceil(end),
                                       points=max(1, math.ceil(end-start)), group="average", options="seconds"))
                with urlopen(f"http://{address}:19999/api/v1/data?{query}", timeout=15) as response:
                    charts[chart] = json.load(response)
                assert charts[chart]["data"], (label, host, chart)
            cpu = charts["system.cpu"]
            user, system = (cpu["labels"].index(k) for k in ("user", "system"))
            samples = [r[user]+r[system] for r in cpu["data"] if r[user] is not None and r[system] is not None]
            busy[label][host] = {"rows": len(samples), "mean_user_plus_system_pct": sum(samples)/len(samples)}
    with gzip.open(out / "netdata.json.gz", "wt") as target:
        json.dump(dict(windows=windows, charts=series), target)
    return busy


def read_frontier(path, *, fixture=None, native=False):
    raw = path.read_bytes()
    doc = json.loads(raw)
    expected = doc if fixture is None else fixture
    if native:
        digest = os.environ.get("PACT_SOLVE_RS_SHA256")
        if not is_sha256hex(digest):
            raise ValueError("native comparison requires a trusted binary SHA-256 in PACT_SOLVE_RS_SHA256")
        expected = expected | dict(solver_backend="rust", solver_binary_sha256=digest,
                                   replay_backend="rust", independent_python_verified=True)
    elif "solver_backend" in doc:
        expected = expected | dict(solver_backend="python", solver_binary_sha256=None,
                                   replay_backend=None, independent_python_verified=False)
    if raw != codec.encoded(expected):
        raise ValueError(f"frontier bytes differ from the expected canonical JSON in {path}")
    return doc


def compare_receipts(python_full, python_synthetic, native, independent):
    out = Path(os.environ["OUT"])
    rows, windows = [], {}
    for path in sorted(native.glob("*.frontier.json")):
        name = path.name.removesuffix(".frontier.json")
        before = python_full if (python_full / path.name).is_file() else python_synthetic
        stats = [json.loads((d / (name + ".json")).read_bytes()) for d in (before, native)]
        fixture = (read_frontier(Path("tests/fixtures/pact_v2_frontier_292083c93.json"))
                   if name == "frontier_292083c93" else None)
        docs = [read_frontier(before / path.name, fixture=fixture), read_frontier(path, fixture=fixture, native=True)]
        for d, t in zip((before, native), stats):
            start, end = windows.get(d.name, (t["start"], t["end"]))
            windows[d.name] = min(start, t["start"]), max(end, t["end"])
        for key in ("caps", "limits", "mode", "scope_digest", "receipt_sha256", "schedule_sha256",
                    "workload_sha256", "loss_scale", "ticks_per_ms"):
            assert docs[0][key] == docs[1][key], (name, key)
        assert docs[1]["status"] == "complete"
        assert stats[1]["solve_backends"] == ["rust", "rust", "python"] and len(stats[1]["solve_calls"]) == 3
        oracle = docs[0]
        if oracle["status"] == "search_limit":
            assert name == "prefill_m512_tight_ram_fast_slo" and not oracle["points"]
            oracle = read_frontier(independent / path.name)
        assert oracle["status"] == "complete" and codec.encoded(oracle["points"]) == codec.encoded(docs[1]["points"]), name
        rows.append(dict(name=name, python=stats[0], rust=stats[1], replay_discrepancies=0))
    assert len(rows) == 9
    summary = {"cases": rows, "host_cpu": collect_host_series(windows, out)}
    (out / "comparison.json").write_text(json.dumps(summary, indent=2))
    for row in rows:
        print(row["name"], row["python"]["status"], row["python"]["solve_s"], row["rust"]["solve_s"],
              row["rust"]["counters"], "replay_discrepancies=0")


if __name__ == "__main__":
    if sys.argv[1] == "compare":
        compare_receipts(*map(Path, sys.argv[2:]))
        sys.exit(0)
    backend, case, *frontiers = sys.argv[1:]
    witness = None
    if frontiers:
        path, = frontiers
        witness, = json.loads(Path(path).read_bytes())["points"]
    with TemporaryDirectory() as root:
        measure(case, inputs_for(case, Path(root)), backend, Path(os.environ["OUT"]), witness)
