"""Fake native Flux records for Stage A dispatch unit tests."""
from dataclasses import asdict
import json
from pathlib import Path

from prismaquant import flux_jobs, tessera_campaign_rows

NATIVE_SUBMISSION_SCHEMA = "prismaquant.split.native-submission.v1"


class FakeNative:
    def __init__(self, monkeypatch):
        self.submitted = []
        self.states = {}
        self.results = {}
        monkeypatch.setattr(tessera_campaign_rows, 'validate_row', lambda row: None)
        monkeypatch.setattr(tessera_campaign_rows, 'collect_rows', self.collect)
        monkeypatch.setattr(flux_jobs, 'load_submission', lambda record: self.states[str(Path(record).parents[1])])

    def seed(self, root, entry):
        name = entry["name"]
        state = Path(root) / "native" / name / "attempt-1"
        rows = [entry["row"]]
        key = str(state)
        if key not in self.states:
            state.mkdir(parents=True)
            (state / 'manifest.json').write_text(json.dumps({'rows': rows}))
            job_id = f'fFake{len(self.submitted) + 1:04d}'
            self.submitted.append(job_id)
            record = state / 'rows' / '00000'
            record.mkdir(parents=True)
            self.states[key] = flux_jobs.FluxSubmission(
                job_id=job_id, record_dir=record, launch_sha256='a' * 64,
                instance_uri='local:///fake', broker_starttime='1',
            )
            self.results[key] = {'job_id': job_id, 'record_dir': str(record),
                                 'status': 'running', 'payload_exit': None, 'query_error': None}
        else:
            assert json.loads((state / 'manifest.json').read_text())['rows'] == rows
        sub = self.states[key]
        saved = dict(schema=NATIVE_SUBMISSION_SCHEMA, name=name, attempt="attempt-1", state_dir=key,
                     row=entry["row"], submissions=[dict(asdict(sub), record_dir=str(sub.record_dir))])
        dest = Path(root) / "submissions" / f"{name}.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(saved, sort_keys=True, indent=2) + "\n")
        return saved

    def stage(self, root, names, *, load_round, require_ready):
        doc = load_round(root)
        entries = {entry["name"]: entry for entry in doc["rows"]}
        for name in names:
            require_ready(doc, root, entries[name])
        return [self.seed(root, entries[name]) for name in names]

    def collect(self, state_dir, *, wait=False):
        return [self.results[str(state_dir)]]

    def finish(self, job_id, returncode=0):
        for result in self.results.values():
            if result['job_id'] == job_id:
                result['status'] = 'succeeded' if returncode == 0 else 'failed'
                result['payload_exit'] = returncode
                return
        raise AssertionError(f'unknown fake job {job_id}')

    def end(self, round_dir, name, *, returncode=0):
        saved = json.loads((Path(round_dir) / 'submissions' / f'{name}.json').read_text())
        self.finish(self.states[saved['state_dir']].job_id, returncode)
