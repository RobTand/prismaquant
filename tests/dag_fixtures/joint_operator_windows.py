"""Extracted fixtures from tests/test_joint_operator_windows.py (auto-split to avoid test-to-test imports)."""

import os
from prismaquant.joint_statistics_replay import SCHEMA


FIXTURE_PREFETCH_WORKERS = 2


def admissible_prefetch_workers(want=FIXTURE_PREFETCH_WORKERS):
    """Window workers that fit the CPUs this process was assigned.

    ``ProductionWeightCache._window_limits`` refuses a window whose worker
    count exceeds ``len(os.sched_getaffinity(0))``, and that refusal is
    correct production behavior: a shard admitted with one CPU may not open
    two loaders. A test that hardcodes the count therefore asserts on the
    host's CPU count rather than on the code (PQ #888), so the fixture asks
    for what it was given. The mask is read the same bare way the guard
    reads it, so the two can never disagree.
    """

    return max(1, min(int(want), len(os.sched_getaffinity(0))))


def policy(**overrides):
    # Merged, not splatted: a keyword this already names must override it
    # rather than raise `dict() got multiple values`, so a test that wants
    # a wider window than the mask allows can still ask for one by name.
    base = dict(schema=SCHEMA, max_statistics_bytes=2048, max_candidate_bytes=1024,
        max_render_resident_bytes=1024*1024, max_load_buffer_bytes=1024*1024,
        workspace_reserve_bytes=1024*1024, max_replay_cotangent_bytes=1024*1024,
        prefetch_workers=admissible_prefetch_workers())
    base.update(overrides)
    return base
