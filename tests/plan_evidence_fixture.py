"""Read-only dry-run plan fixture for joint dispatch tests."""
import json
from pathlib import Path


class PlanEvidence:
    """Read a dry-run plan with saved producer and pilot evidence. No job submission."""

    def __init__(self):
        self.rows, self.pending = [], []
        self.terminal, self.results = set(), {}

    def plan(self, main, argv, **options):
        from contextlib import redirect_stdout
        from io import StringIO

        with redirect_stdout(StringIO()) as report:
            code = main([*argv, "--dry-run"], _gateway=self, **options)
        plan = json.loads(report.getvalue()) if not code else {}
        self.rows = plan.get("rows", [])
        self.pending = [p["quantum_id"] for p in plan.get("band_serial_pending", [])]
        return code

    def seed(self, root):
        """Write prior native records for a later plan that reads them."""
        state = root / "layer-quanta/campaign-state.json"
        state.parent.mkdir(parents=True, exist_ok=True)
        with state.open("a") as stream:
            for row in self.rows:
                name = row["quantum_id"] or "stage-a"
                if row.get("handoff_template_document"):
                    path = Path(row["handoff_template"])
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps(row["handoff_template_document"], sort_keys=True, indent=2) + "\n")
                event = dict(row, schema="prismaquant.joint.native-event.v1", event=row["kind"] + "-submitted",
                             submission=dict(job_id=name, record_dir=str(root / name)))
                print(json.dumps(event), file=stream)

    def is_terminal_executed(self, saved):
        return saved["job_id"] in self.terminal

    def status(self, saved):
        return dict(status="succeeded" if self.is_terminal_executed(saved) else "running")

    def publish_result(self, selector, result):
        self.results[selector.job_number] = result

    def read_verified_result(self, selector):
        from prismaquant.joint_dispatch_pilot import PilotRefused

        if selector.job_number not in self.results:
            raise PilotRefused(f"no verified result published for {selector!r}")
        return self.results[selector.job_number]
