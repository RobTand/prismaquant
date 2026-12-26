"""Scientific barrier fixtures only. Real native admission is proven separately."""
import json
from pathlib import Path
from prismaquant import flux_jobs, tessera_campaign_rows


class FakeNative:
    def __init__(self, monkeypatch):
        self.submitted = []
        self.states = {}
        self.results = {}
        monkeypatch.setattr(tessera_campaign_rows, 'validate_row', lambda row: None)
        monkeypatch.setattr(tessera_campaign_rows, 'collect_rows', self.collect)
        monkeypatch.setattr(flux_jobs, 'load_submission', lambda record: self.states[str(Path(record).parents[1])])

    def seed(self, root, entry):
        from dataclasses import asdict
        from dispatch_stage_a_split import NATIVE_SUBMISSION_SCHEMA, submission_path, _write_json
        name = entry["name"]
        state = root / "native" / name / "attempt-1"
        rows = [entry["row"]]
        key = str(state)
        if key not in self.states:
            state.mkdir(parents=True)
            (state / 'manifest.json').write_text(json.dumps({'rows': rows}))
            job_id = f'fixture-flux-{len(self.submitted) + 1}'
            sub = flux_jobs.FluxSubmission(job_id, state / 'rows/00000', 'a' * 64)
            self.states[key] = sub
            self.submitted.append(job_id)
            self.results[key] = {'job_id': job_id, 'record_dir': str(sub.record_dir),
                                 'status': 'running', 'payload_exit': None, 'query_error': None}
        else:
            assert json.loads((state / 'manifest.json').read_text())['rows'] == rows
        sub = self.states[key]
        saved = dict(schema=NATIVE_SUBMISSION_SCHEMA, name=name, attempt="attempt-1", state_dir=key,
                     row=entry["row"], submissions=[dict(asdict(sub), record_dir=str(sub.record_dir))])
        _write_json(submission_path(root, name), saved)
        return saved

    def stage(self, root, names):
        from dispatch_stage_a_split import load_round, require_ready
        doc = load_round(root)
        entries = {entry["name"]: entry for entry in doc["rows"]}
        for name in names:
            require_ready(doc, root, entries[name])
        return [self.seed(root, entries[name]) for name in names]

    def collect(self, state_dir, *, wait=False):
        return [self.results[str(state_dir)]]

    def finish(self, job_id, returncode=0):
        result, = [r for r in self.results.values() if r['job_id'] == job_id]
        result.update(status='succeeded' if returncode == 0 else 'failed', payload_exit=returncode)

    def end(self, round_dir, name, *, returncode=0):
        saved = json.loads((Path(round_dir) / 'submissions' / f'{name}.json').read_text())
        self.finish(self.states[saved['state_dir']].job_id, returncode)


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
