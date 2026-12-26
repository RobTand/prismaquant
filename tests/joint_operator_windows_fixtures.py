import os

from prismaquant.joint_statistics_replay import SCHEMA

FIXTURE_PREFETCH_WORKERS = 2


def admissible_prefetch_workers(want=FIXTURE_PREFETCH_WORKERS):
    return max(1, min(int(want), len(os.sched_getaffinity(0))))


def policy(**overrides):
    return {
        "schema": SCHEMA, "max_statistics_bytes": 2048, "max_candidate_bytes": 1024,
        "max_render_resident_bytes": 1 << 20, "max_load_buffer_bytes": 1 << 20,
        "workspace_reserve_bytes": 1 << 20, "max_replay_cotangent_bytes": 1 << 20,
        "prefetch_workers": admissible_prefetch_workers(), **overrides,
    }
