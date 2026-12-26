"""One path: each campaign runs on the auto-parallelizing fleet DAG, with its efficiency telemetry (``AGENTS.md`` principle 16).

One CPU and under 256 MiB. The scans read the source, and the runs use fake backends."""
import ast
from contextlib import closing
import inspect
import json
from pathlib import Path
from itertools import combinations

import pytest

from prismaquant import dag_flux_backend, dag_reconciler as dag, dag_telemetry as tel, pact_campaign_io as pio
from prismaquant import pact_campaign_reconcile as controller, g3_dag, pqx_dsv41_dag
from prismaquant.dag_graph import CampaignGraph, Node
from prismaquant.dag_protocol import ResourceReq
from tests.dag_fixtures.dag_reconciler import DONE, FakeJobBackend
from tests.dag_fixtures.dag_kernel import IMAGE, eligibility, kernel, trixie

ROOT = Path(__file__).resolve().parents[1]
CONTROLLER = "prismaquant/pact_campaign_reconcile.py"

#: Every module that starts a Flux job, and why. Shrink only: a new campaign stage is a node of the DAG, not another launcher.
LAUNCHERS = {
    "prismaquant/dag_flux_backend.py": "the backend of the fleet DAG",
    # Finite jobs from before the DAG. Each one submits rows of one tool and waits for them. None schedules a campaign.
    "prismaquant/quality_prefill_flux.py": "prefill documents of one quality receipt",
    "prismaquant/tessera_campaign_rows.py": "the rows of the GLM Stage A and Stage B tools",
    "tools/prepare_stageb_after_capture.py": "one metadata job",
}
#: The parts of a scheduler. Only the one controller may put them together.
PARTS = {"Reconciler", "ControllerLedger", "FluxBackend"}


def scan():
    """``{path: names}`` of the job starts and scheduler parts that each module calls, by any import spelling."""
    found = {}
    for root in ("prismaquant", "tools"):
        for path in sorted((ROOT / root).rglob("*.py")):
            tree = ast.parse(path.read_text())
            aliases = {a.asname or a.name: a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
            names = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    f = node.func
                    name = f.attr if isinstance(f, ast.Attribute) else aliases.get(f.id, f.id) if isinstance(f, ast.Name) else None
                    names |= {name} & {"submit_job", *PARTS}
                if isinstance(node, (ast.List, ast.Tuple)) and [getattr(e, "value", None) for e in node.elts[:2]] in (["flux", "submit"], ["flux", "batch"], ["flux", "run"], ["flux", "alloc"]):
                    names.add("flux command")
            if names:
                found[path.relative_to(ROOT).as_posix()] = names
    return found


def test_only_the_fleet_dag_schedules_a_campaign():
    found = scan()
    assert {p for p, names in found.items() if names & PARTS} == {CONTROLLER}
    launchers = {p for p, names in found.items() if names & {"submit_job", "flux command"}}
    assert launchers == LAUNCHERS.keys(), (
        f"new launchers: {sorted(launchers - LAUNCHERS.keys())}; make them nodes of the fleet DAG. "
        f"Gone: {sorted(LAUNCHERS.keys() - launchers)}; delete their lines")


def test_the_replaced_controllers_have_no_copy_here():
    """The scheduler of ``ws-c-multi-gpu``: its fan-out, claims, runners and launch scripts."""
    names = {p.name for root in ("prismaquant", "tools") for p in (ROOT / root).rglob("*") if p.is_file()}
    assert not names & {"dsv41_fanout.py", "dsv41_gate.py", "dsv41_dag.py", "dsv41_b2_runner.py", "dsv41_parity_runner.py", "gpu_job.sh", "submit.sh"}
    for module in ("pqx_dsv41_dag", "pqx_dsv41_workers", "g3_dag"):
        text = (ROOT / f"prismaquant/{module}.py").read_text()
        assert not any(word in text for word in ("fcntl", "submit_job", "while True", "SIGNOFF"))


def test_no_setting_turns_the_telemetry_off():
    """There is no argument, no environment variable and no recipe key for it."""
    assert not any("telemetry" in name for f in (dag.Reconciler.__init__, controller.run_campaign, controller.run_worker) for name in inspect.signature(f).parameters)
    trees = [ast.parse((ROOT / rel).read_text()) for rel in ("prismaquant/dag_telemetry.py", "prismaquant/dag_worker_telemetry.py")]
    read = {n.slice.value for tree in trees for n in ast.walk(tree) if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Attribute) and n.value.attr == "environ"}
    assert read == {"OUT"} and all("getenv" not in ast.dump(tree) for tree in trees)  # The record directory of the job, and no switch.
    source = (ROOT / CONTROLLER).read_text()
    assert source.count("telemetry.summarize()") == 1 and "WorkerTelemetry(" in source


@pytest.fixture
def ledger(tmp_path):
    with closing(dag.ControllerLedger(tmp_path / "db")) as db:
        yield db


def test_each_reconciler_writes_its_events(tmp_path, ledger):
    graph = CampaignGraph({"a": Node(("t",))})
    dag.Reconciler(graph, FakeJobBackend(), ledger, tmp_path / "pins").reconcile()
    events, bad = tel.read_events(tmp_path / "pins" / tel.EVENTS_FILE)  # A graph without a campaign directory uses its pins.
    assert bad == 0 and [e["event"] for e in events] == ["run_meta", "node_ready", "dispatched", "reconcile"]
    assert events[0]["parents"] == {"a": []} and events[0]["host_yield_threshold"] == tel.HOST_YIELD_THRESHOLD


class Backend(FakeJobBackend):
    def submit(self, spec, *, after):
        record = super().submit(spec, after=after)
        self.jobs[record.submission_id] = self.end
        return record


@pytest.mark.parametrize("outcome", ["done", "failed", "crash"])
def test_a_campaign_leaves_both_files_however_it_ends(tmp_path, monkeypatch, outcome):
    from prismaquant.dag_protocol import FailureClass, JobState, JobStatus

    backend = Backend()
    backend.end = DONE if outcome == "done" else JobStatus(JobState.FAILED, FailureClass.CONTRACT_FAILURE, "exit 2")
    graph = CampaignGraph({"dsv41_capture": Node(("t",))})
    monkeypatch.setattr(controller, "_family", lambda spec, until: (b"{}", dict(execution={}), lambda *_: graph, "dsv41_capture", pqx_dsv41_dag.TARGETS))
    monkeypatch.setattr(dag_flux_backend.flux, "_source_git", lambda *_: "c" * 40)
    if outcome == "crash":
        monkeypatch.setattr(backend, "submit", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("broker lost")))
    run = lambda: controller.run_campaign(tmp_path / "recipe", tmp_path / "out", backend=backend, ledger=tmp_path / "ledger", records=tmp_path / "records")
    if outcome == "crash":
        with pytest.raises(RuntimeError, match="broker lost"):
            run()
    else:
        assert run()["exit_code"] == dict(done=0, failed=2)[outcome]
    events, bad = tel.read_events(tmp_path / "out" / tel.EVENTS_FILE)
    summary = json.loads((tmp_path / "out" / tel.SUMMARY_FILE).read_bytes())
    assert events and bad == 0 and summary["schema"] == tel.SUMMARY_SCHEMA and summary["reason"] == "campaign ended"


def test_a_recipe_cannot_ask_for_a_serial_fleet():
    with pytest.raises(ValueError, match="max_concurrent"):
        controller._limits(dict(max_concurrent=1), True)
    assert controller._limits({}, True)["max_concurrent"] is None and controller._limits(dict(max_concurrent=2), True)["max_concurrent"] == 2


def test_the_one_scheduler_fills_each_admitted_host(tmp_path, ledger):
    """The built-in GPU hosts and a host from a pinned ``host_evidence.v1`` get work in the same tick."""
    fleet = pio.host_fleet(tmp_path, eligibility(tmp_path, trixie(tmp_path)))
    backend = FakeJobBackend()
    backend.capacities = dag_flux_backend.fleet_capacity(fleet)
    hosts = fleet.names("encode", image=IMAGE, kernel=kernel())
    assert set(hosts) == {"sparky", "sparklina", "celestia", "trixie"}
    req = ResourceReq(cores=4, memory_gib=10, gpus=1, placement="gpu", eligible_hosts=hosts)
    graph = CampaignGraph({f"wire[{i}]": Node(("t",), resource_req=req) for i in range(6)})
    run = dag.Reconciler(graph, backend, ledger, tmp_path / "pins")
    status = run.reconcile()
    assert {spec.resource_req.placement for spec in backend.specs} == {f"host:{h}" for h in hosts} and len(status.waiting) == 2
    backend.jobs = dict.fromkeys(backend.jobs, DONE)
    assert len(run.reconcile().records) == 6


def test_all_recipe_families_use_the_one_controller(tmp_path):
    families = (controller, pqx_dsv41_dag, g3_dag)
    recipe = tmp_path / "r.json"
    for a, b in combinations(families, 2):
        assert set(a.TARGETS).isdisjoint(b.TARGETS)
        for source, other in ((a, b), (b, a)):
            recipe.write_text(json.dumps(dict(schema=source.SCHEMA)))
            with pytest.raises(ValueError, match="is not a target"):
                controller._family(recipe, other.TARGETS[0])


def test_the_rule_is_written_where_agents_read_it():
    rules = " ".join((ROOT / "AGENTS.md").read_text().split())
    assert "16. **One path: the auto-parallelizing fleet DAG" in rules and "`tests/test_single_dag_path.py`" in rules
