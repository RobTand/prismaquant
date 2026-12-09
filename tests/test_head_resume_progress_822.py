"""A durable reverified prefix needs one cumulative publication, not N writes."""
import json
from functools import partial

from prismaquant import tessera_joint_aura as bridge
from prismaquant.cost_stage_checkpoint import unit_path
from prismaquant.render_cache_paths import cache_weight_filename
from tests.campaign_sample_fixtures import fixture
import os
from pathlib import Path
import threading
from prismaquant import cost_stage_checkpoint as checkpoint


def _case(tmp_path, monkeypatch):
    config, names, fmt, _, _ = fixture(tmp_path)
    journal = tmp_path / 'head-walk'
    bridge.load_measured_anchor_input(config, verify_payloads=False, head_checkpoint=journal,
                                      head_walk_workers=1, progress_phase=None)
    writes = []
    log_progress = bridge.log_progress

    def observe(units, phase, unit=None):
        log_progress(units, phase, unit,
                     log=lambda line: writes.append(json.loads(line.split(': ', 1)[1])))

    monkeypatch.setattr(bridge, 'log_progress', observe)
    return config, sorted(names), fmt, journal, writes


def test_full_resume_publishes_one_actual_cumulative_record(tmp_path, monkeypatch):
    config, names, _, journal, writes = _case(tmp_path, monkeypatch)
    resumed = bridge.load_measured_anchor_input(
        config, verify_payloads=False, head_checkpoint=journal, head_resume=True)
    assert resumed.head_walk_resumed_units == len(names)
    assert resumed.progress_committed == len(names)
    assert [(r['units_completed'], r['unit']) for r in writes] == [(len(names), names[-1])]


def test_drifted_suffix_is_not_reported_as_replayed(tmp_path, monkeypatch):
    config, names, fmt, journal, writes = _case(tmp_path, monkeypatch)
    render = tmp_path / 'campaign/rows/row-0000/cache' / cache_weight_filename(names[1], fmt)
    render.write_bytes(render.read_bytes() + b'drift')
    real_load = bridge._load_unit

    def refuse_suffix(path, *, qname, **kwargs):
        if qname == names[1]:
            # Prefix publication happens after its fences pass, before any
            # unbanked suffix can claim a cumulative unit it has not finished.
            assert [r['units_completed'] for r in writes] == [1]
            raise ValueError('unverified suffix')
        return real_load(path, qname=qname, **kwargs)

    monkeypatch.setattr(bridge, '_load_unit', refuse_suffix)
    import pytest
    with pytest.raises(ValueError, match='unverified suffix'):
        bridge.load_measured_anchor_input(config, verify_payloads=False,
                                         head_checkpoint=journal, head_resume=True)
    assert [r['unit'] for r in writes] == [names[0]]


def test_corrupt_first_envelope_reports_no_replayed_prefix(tmp_path, monkeypatch):
    config, names, _, journal, writes = _case(tmp_path, monkeypatch)
    unit_path(journal, names[0]).write_bytes(b'corrupt')
    real_load = bridge._load_unit

    def fresh_only(path, *, qname, **kwargs):
        if qname == names[0]:
            assert writes == [], 'corrupt bank must not report replayed units'
        return real_load(path, qname=qname, **kwargs)

    monkeypatch.setattr(bridge, '_load_unit', fresh_only)
    resumed = bridge.load_measured_anchor_input(config, verify_payloads=False,
                                               head_checkpoint=journal, head_resume=True,
                                               head_walk_workers=1)
    assert resumed.head_walk_resumed_units == 0
    assert [r['units_completed'] for r in writes] == [1, 2]


def _replay_drive_writes(monkeypatch, writes):
    """How many commits landed while the replay drive itself was running."""
    seen = []
    drive = bridge._drive_ordered_walk

    def observed(roster, walk, commit, **kwargs):
        try:
            return drive(roster, walk, commit, **kwargs)
        finally:
            seen.append(len(writes))

    monkeypatch.setattr(bridge, '_drive_ordered_walk', observed)
    return seen


def test_replay_longer_than_the_cadence_commits_during_the_drive(tmp_path, monkeypatch):
    # #1518: a --head-resume replay that outlives its cadence reports its
    # cumulative verified prefix while the drive runs, not only at its end.
    config, names, _, journal, writes = _case(tmp_path, monkeypatch)
    cadence_s = 0.05
    clock = [0.0]
    monkeypatch.setattr(bridge, "_ProgressCadence", partial(
        bridge._ProgressCadence, clock=lambda: clock[0]))
    real_sha = bridge._sha

    def slow_sha(path):
        result = real_sha(path)
        # Keep real verification, advance only the cadence's injected clock.
        clock[0] += cadence_s * 1.5
        return result

    monkeypatch.setattr(bridge, '_sha', slow_sha)
    during = _replay_drive_writes(monkeypatch, writes)
    resumed = bridge.load_measured_anchor_input(
        config, verify_payloads=False, head_checkpoint=journal, head_resume=True,
        head_walk_workers=1, progress_interval_s=cadence_s)
    assert resumed.head_walk_resumed_units == len(names)
    units = [r['units_completed'] for r in writes]
    assert during[0] >= 2, f'the replay drive committed {during[0]} times while it ran'
    assert units == sorted(set(units)), 'cumulative counts never repeat or regress'
    assert units[0] == 1 and units[-1] == len(names)
    assert {r['phase'] for r in writes} == {'synthesize'}
    assert resumed.progress_committed == len(names)


def test_replay_cadence_uses_the_explicit_local_interval():
    cadence = bridge._ProgressCadence('synthesize', 600)
    assert cadence.cadence_s == 600.0
    assert not bridge._ProgressCadence('synthesize', None).active
    assert not bridge._ProgressCadence(None, 600).active
    import pytest
    for bad in (0, -1, float('inf'), float('nan'), '600', True):
        with pytest.raises(ValueError, match='progress_interval_s'):
            bridge._ProgressCadence('synthesize', bad)


def test_retired_watchdog_allowance_refuses_before_input_reads(monkeypatch):
    import pytest

    def refuse(*args, **kwargs):
        raise AssertionError('retired allowance reached input reads')

    monkeypatch.setattr(bridge, '_head_walk_worker_count', refuse)
    with pytest.raises(ValueError, match='retired PB no-progress watchdog'):
        bridge.load_measured_anchor_input({}, progress_allowance_s=60)


def test_replay_inside_one_window_writes_its_first_and_final_count_only(tmp_path, monkeypatch):
    # O(1) writes per window (#822's substance): a fast replay under a long
    # interval logs the first verified unit and the final count, nothing per unit.
    config, names, _, journal, writes = _case(tmp_path, monkeypatch)
    resumed = bridge.load_measured_anchor_input(
        config, verify_payloads=False, head_checkpoint=journal, head_resume=True,
        head_walk_workers=1, progress_interval_s=600)
    assert resumed.head_walk_resumed_units == len(names)
    assert [(r['units_completed'], r['unit']) for r in writes] == [(1, names[0]), (len(names), names[-1])]


def test_overlay_fence_continues_the_count_on_the_cadence(tmp_path, monkeypatch):
    # #1519: the candidate overlay's fence runs after the replay's last
    # commit. Its admitted cells continue the cumulative count on the same
    # cadence, and progress_committed carries the final count onward.
    from prismaquant import joint_catalog_extension as jce
    config, names, _, journal, writes = _case(tmp_path, monkeypatch)
    cadence_s = 0.05
    overlay_cells = 3
    calls = []
    clock = [0.0]
    monkeypatch.setattr(bridge, "_ProgressCadence", partial(
        bridge._ProgressCadence, clock=lambda: clock[0]))

    def slow_overlay(data, bound, **kwargs):
        calls.append(kwargs)
        progress = kwargs.get('progress')
        for index in range(overlay_cells):
            clock[0] += cadence_s * 1.5
            data.cells[names[0], f'OVERLAY_{index}'] = {'overlay': index}
            if progress is not None:
                progress(index + 1, f'{names[0]}@OVERLAY_{index}')
        return data

    monkeypatch.setattr(jce, 'attach_candidate_overlay', slow_overlay)
    config = dict(config, candidate_overlay={'path': 'fake', 'sha256': '0' * 64})
    before = len(writes)
    resumed = bridge.load_measured_anchor_input(
        config, verify_payloads=False, head_checkpoint=journal, head_resume=True,
        head_walk_workers=1, progress_interval_s=cadence_s)
    # The overlay's hash concurrency is the IO engine's, not the walk's (#1531).
    assert calls and 'hash_workers' not in calls[0]
    overlay = [r['units_completed'] for r in writes[before:] if r['units_completed'] > len(names)]
    assert len(overlay) >= 2, f'the overlay fence committed {len(overlay)} times'
    assert overlay[-1] == len(names) + overlay_cells
    units = [r['units_completed'] for r in writes]
    assert units == sorted(set(units))
    assert resumed.progress_committed == len(names) + overlay_cells


# Resume authenticates independent files concurrently, committing only a prefix.
def _overlap(reader):
    lock = threading.Lock()
    both = threading.Event()
    state = {'active': 0, 'peak': 0}

    def read(*args, **kwargs):
        with lock:
            state['active'] += 1
            state['peak'] = max(state['peak'], state['active'])
            if state['active'] == 2:
                both.set()
        try:
            # Model independent blocked filesystem reads. No duration is a
            # pass criterion; simultaneous live authentication is the claim.
            both.wait(0.5)
            return reader(*args, **kwargs)
        finally:
            with lock:
                state['active'] -= 1
    return read, state


def _parallel_case(tmp_path, monkeypatch):
    monkeypatch.setattr(os, 'sched_getaffinity', lambda _pid: {0, 1})
    config, names, _, _, _ = fixture(tmp_path)
    journal = tmp_path / 'head-walk'
    baseline = bridge.load_measured_anchor_input(config, verify_payloads=False,
                                                head_checkpoint=journal,
                                                progress_phase=None)
    return config, names, journal, baseline


def test_resume_envelopes_overlap_without_changing_verified_rows(tmp_path, monkeypatch):
    config, names, journal, baseline = _parallel_case(tmp_path, monkeypatch)
    read, concurrency = _overlap(checkpoint._load_unit)
    monkeypatch.setattr(checkpoint, '_load_unit', read)
    resumed = bridge.load_measured_anchor_input(config, verify_payloads=False,
                                                head_checkpoint=journal, head_resume=True,
                                                head_walk_workers=2, progress_phase=None)
    assert resumed.cells == baseline.cells
    assert resumed.head_walk_resumed_units == len(names)
    assert concurrency['peak'] == 2


def test_resume_fences_overlap_without_skipping_source_hashes(tmp_path, monkeypatch):
    config, names, journal, baseline = _parallel_case(tmp_path, monkeypatch)
    parts = tmp_path / 'merged/cost.anchors.json.parts'
    paths = {checkpoint.unit_path(parts, name) for name in names}
    original = bridge._sha
    read, concurrency = _overlap(original)
    hashed = []

    def guarded(path):
        if Path(path) in paths:
            hashed.append(Path(path))
            return read(path)
        return original(path)

    monkeypatch.setattr(bridge, '_sha', guarded)
    resumed = bridge.load_measured_anchor_input(config, verify_payloads=False,
                                                head_checkpoint=journal, head_resume=True,
                                                head_walk_workers=2, progress_phase=None)
    assert resumed.cells == baseline.cells
    assert resumed.head_walk_resumed_units == len(names)
    assert sorted(hashed) == sorted(paths)
    assert concurrency['peak'] == 2
