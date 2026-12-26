"""Extracted fixtures from tests/test_dag_reconciler.py (auto-split to avoid test-to-test imports)."""

from prismaquant.dag_protocol import ExclusiveLease, JobState, JobStatus, SubmissionId, SubmissionRecord


class FakeJobBackend:
    def __init__(self):
        self.records, self.jobs, self.events = {}, {}, []
        self.capacities, self.specs = {}, []
        self.lose_ack = False

    def host_capacity(self):
        return self.capacities

    def reconcile(self, node_key):
        self.events.append(("lookup", node_key))
        return self.records.get(node_key)

    def submit(self, spec, *, after):
        key = spec.node_key
        self.specs.append(spec)
        self.events.append(("submit", key, after))
        prior = self.records.get(key)
        history = (*prior.previous, prior.submission_id) if prior else ()
        assert spec.attempt == len(history) + 1
        sid = SubmissionId(f"job-{len(self.jobs)}")
        self.jobs[sid] = JobStatus(JobState.RUNNING)
        self.records[key] = SubmissionRecord(key, sid, history)
        if self.lose_ack:
            self.lose_ack = False
            raise TimeoutError
        return self.records[key]

    def poll(self, ids):
        return {sid: self.jobs[sid] for sid in ids}

    def acquire_exclusive_lease(self, host_or_pool, owner, ttl_s):
        hosts = sorted(host_or_pool.hosts[:host_or_pool.nodes])
        return ExclusiveLease(",".join(hosts) or str(host_or_pool), owner, 100 + ttl_s)

    def reclaim_expired_leases(self, *, protected, terminal):
        self.protected = protected


DONE = JobStatus(JobState.SUCCEEDED)
