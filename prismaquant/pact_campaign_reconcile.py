"""Plan or resume a pinned campaign with one command.

Use `python3 -m prismaquant.pact_campaign_reconcile plan campaign.json`.
Change `plan` to `reconcile` to run or resume. Use `status` to inspect jobs.

Example manifest for a custom job:
{"schema":"prismaquant.campaign_dag.v1","nodes":{"prepare":{"argv":["/bin/true"]}}}

For PACT, supply arms, canary and stages instead of nodes. Each stage declares
argv, optional resource_req, input_pins and a receipt path. Use {arm} and {name}
in argv and receipt. A node name overrides a stage template. Use the generated
container argv for measurement jobs. Set each join receipt to its protocol.json.
Declare output_bytes for each export-arm. Filters never remove a prerequisite.
"""

import argparse
from contextlib import closing
from pathlib import Path
import time

from .contract_checks import strict_json_loads
from .dag_graph import CampaignGraph, Node, stage_of
from .dag_protocol import JobBackend, JobState, ResourceReq, check
from .dag_reconciler import ControllerLedger, Reconciler


def campaign_graph(*, schema, nodes=None, arms=None, canary=None, stages=None, input_pins=None):
    check.require(schema == "prismaquant.campaign_dag.v1", "unknown campaign schema")
    used = set()

    def build(name):
        label = name if name in templates else stage_of(name)
        used.add(label)
        row = dict(templates[label])
        arm = name.partition("[")[2].removesuffix("]")

        def expand(arg):
            return arg.replace("{arm}", arm).replace("{name}", name)

        argv = row.pop("argv")
        check.require(isinstance(argv, list) and all(isinstance(arg, str) for arg in argv), "invalid argv")
        if "receipt" in row:
            row["receipt"] = expand(row["receipt"])
        return Node(tuple(map(expand, argv)), tuple(row.pop("after", ())),
                    ResourceReq(**row.pop("resource_req", {})), **row)

    if nodes is not None:
        check.require(arms is canary is stages is None, "choose nodes or PACT stages")
        templates = nodes
        return CampaignGraph({name: build(name) for name in nodes}, input_pins=input_pins)
    templates = stages
    check.require(isinstance(arms, list) and isinstance(stages, dict), "supply nodes or PACT arms and stages")
    graph = CampaignGraph.pact(arms, canary, build, input_pins=input_pins)
    check.require(used == stages.keys(), "unused stage template")
    return graph


def main(argv=None, *, backend: JobBackend | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("plan", "status", "reconcile"))
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without contacting a backend.")
    parser.add_argument("--once", action="store_true", help="Run one reconciliation pass.")
    parser.add_argument("--only-stage", action="append", default=[])
    parser.add_argument("--only-node", action="append", default=[])
    parser.add_argument("--max-concurrent", type=int, default=8)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--ceiling", type=float, default=0.88)
    parser.add_argument("--checkout", type=Path, default=Path.cwd())
    parser.add_argument("--ledger", type=Path, default=Path.home() / ".local/state/prismaquant/controller.sqlite3")
    parser.add_argument("--records", type=Path, default=Path("/mnt/shared/prismaquant/campaigns"))
    args = parser.parse_args(argv)
    filters = dict(only_stage=args.only_stage, only_node=args.only_node)
    try:
        graph = campaign_graph(**strict_json_loads(args.manifest.read_bytes(), duplicate=ValueError, constant=ValueError))
        targets = graph.select(**filters)
        check.require(targets, "no selected nodes")
        if args.action == "plan" or args.dry_run:
            print(*graph.plan(**filters), sep="\n")
            return 0
        if backend is None:
            from .dag_flux_backend import FluxBackend
            backend = FluxBackend(args.checkout, args.records)
        with closing(ControllerLedger(args.ledger)) as ledger:
            controller = Reconciler(graph, backend, ledger, args.records / "pins", ceiling=args.ceiling,
                                    max_concurrent=args.max_concurrent, max_retries=args.max_retries)
            previous = {}
            while True:
                result = controller.status() if args.action == "status" else controller.reconcile(**filters)
                for name in targets:
                    job = result.jobs.get(name)
                    line = result.waiting.get(name, "")
                    if job:
                        line = f"{job.state} attempt={result.records[name].attempt} {job.failure or ''} {job.detail}".strip()
                    if previous.get(name) != line:
                        print(name, line, flush=True)
                        previous[name] = line
                if result.halted:
                    print("Replan required" if result.replan_needed else "Contract failure")
                    return 1
                if args.action == "status" or args.once:
                    return int(any(j.state in (JobState.FAILED, JobState.DEPENDENCY_FAILED, JobState.UNKNOWN)
                                   for j in result.jobs.values()))
                if all(n in result.jobs and result.jobs[n].state == JobState.SUCCEEDED for n in targets):
                    return 0
                if not any(j.state in (JobState.PENDING, JobState.RUNNING) for j in result.jobs.values()):
                    return 1
                time.sleep(1)
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
