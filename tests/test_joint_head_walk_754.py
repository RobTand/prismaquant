"""The joint head walk banks its progress and fans out over PB's placement (#754).

Every action restart re-paid the whole roster walk: the head resolved 36,423
units, committed each one's count to PrismaBuild, and banked nothing, so the
withdrawn campaign night paid the walk three times. Two properties close that,
and neither may bend the other:

* **Resumable** -- each verified unit is journalled under the campaign's own
  checkpoint machinery (``prepare_journal``/``write_unit``), keyed to the
  inputs it verified, and a resume re-verifies the banked prefix against the
  bytes it was banked from before trusting a single row of it. Unverifiable
  state is discarded and re-walked, never trusted.
* **Parallel** -- per-unit walks overlap on the CPUs PrismaBuild assigned the
  container, while commitment stays in the walk's one deterministic order, so
  the journal's banked units are always a roster prefix and the durable
  sequence means what it meant serially.

The campaign input has two units, each with one measured rung and one render on disk.
"""
from __future__ import annotations

import json
import os
from threading import Barrier, Event

import pytest

from prismaquant import tessera_joint_aura as bridge
from prismaquant.cost_stage_checkpoint import unit_path
from tests.campaign_sample_fixtures import fixture
from prismaquant import tessera_joint_aura
from pathlib import Path


@pytest.fixture(scope="module")
def _campaign_input(tmp_path_factory):
    config, names, *_ = fixture(tmp_path_factory.mktemp("head-walk-input"))
    return json.dumps(config), tuple(names)


@pytest.fixture
def campaign_input(_campaign_input):
    config, names = _campaign_input
    return json.loads(config), names


def _reports(monkeypatch, bridge):
    seen = []
    monkeypatch.setattr(bridge, "log_progress",
                        lambda units, phase, unit=None: seen.append((units, phase, unit)))
    return seen


def _fresh_state(data):
    """The equivalence target: everything downstream consumes from here."""
    return (data.cells, data.formats_by_qname, data.progress_committed,
            data.synthesized_now, dict(data.payload))


# -- resumability -----------------------------------------------------------


def test_a_walk_interrupted_midway_resumes_and_matches_a_fresh_walk(
        tmp_path, monkeypatch, campaign_input):
    """The defect: an interrupted walk banked nothing and restarted from zero."""
    config, names = campaign_input
    # The walk visits the census roster in its one deterministic order --
    # ``sorted(names)`` -- not the fixture's list order, so every position
    # below is a roster position.
    first, second = sorted(names)
    journal = tmp_path / "head-walk"
    seen = _reports(monkeypatch, bridge)
    fresh = bridge.load_measured_anchor_input(config, verify_payloads=False,
                                              head_checkpoint=tmp_path / "fresh-walk")
    seen.clear()

    # An interruption on the second roster unit: the first is committed, and
    # the crash-window flush banks exactly the completed prefix.
    real_load = bridge._load_unit
    def break_on_second(path, *, qname, **kwargs):
        if qname == second:
            raise RuntimeError("interrupted mid-walk")
        return real_load(path, qname=qname, **kwargs)
    monkeypatch.setattr(bridge, "_load_unit", break_on_second)
    with pytest.raises(RuntimeError, match="interrupted mid-walk"):
        bridge.load_measured_anchor_input(config, verify_payloads=False,
                                          head_checkpoint=journal)
    assert unit_path(journal, first).is_file(), "the committed prefix is banked"
    assert not unit_path(journal, second).exists()
    # The interrupted run committed and reported exactly its prefix before
    # dying; the resume below owns a new channel and a zero count.
    assert [count for count, _, _ in seen] == [1]
    assert [unit for _, _, unit in seen] == [first]
    seen.clear()

    monkeypatch.setattr(bridge, "_load_unit", real_load)
    resumed = bridge.load_measured_anchor_input(config, verify_payloads=False,
                                                head_checkpoint=journal, head_resume=True)
    assert _fresh_state(resumed) == _fresh_state(fresh)
    assert resumed.head_walk_resumed_units == 1
    # The resumed walk re-verifies and re-reports the banked unit, in roster
    # order, never a count ahead of what it has re-checked.
    assert [count for count, _, _ in seen] == [1, 2]
    assert [unit for _, _, unit in seen] == sorted(names)


def test_a_corrupt_checkpoint_is_discarded_fail_closed_and_rewalked(tmp_path, campaign_input):
    """A checkpoint that fails its own verification is never trusted."""
    config, names = campaign_input
    journal = tmp_path / "head-walk"
    bridge.load_measured_anchor_input(config, verify_payloads=False, head_checkpoint=journal)
    unit_path(journal, names[1]).write_bytes(b"corrupt envelope")

    data = bridge.load_measured_anchor_input(config, verify_payloads=False,
                                             head_checkpoint=journal, head_resume=True)
    assert data.head_walk_resumed_units == 0, "nothing unverifiable is reused"
    assert (tmp_path / "head-walk.stale").is_dir(), "the corrupt journal is kept aside"
    fresh = bridge.load_measured_anchor_input(config, verify_payloads=False,
                                              head_checkpoint=tmp_path / "again")
    assert (data.cells, data.formats_by_qname, data.progress_committed) == \
           (fresh.cells, fresh.formats_by_qname, fresh.progress_committed)


def test_a_banked_unit_whose_inputs_drifted_is_rewalked_not_trusted(tmp_path):
    """The cursor re-verifies each banked unit against the bytes it names."""
    from prismaquant.render_cache_paths import cache_weight_filename

    config, names, fmt, _payload, _states = fixture(tmp_path)
    # Roster positions, not fixture list positions: the walk visits
    # ``sorted(names)``.
    first, second = sorted(names)
    journal = tmp_path / "head-walk"
    bridge.load_measured_anchor_input(config, verify_payloads=False, head_checkpoint=journal)
    render = tmp_path / "campaign/rows/row-0000/cache" / cache_weight_filename(second, fmt)
    render.write_bytes(render.read_bytes() + b"drifted")

    data = bridge.load_measured_anchor_input(config, verify_payloads=False,
                                             head_checkpoint=journal, head_resume=True)
    assert data.head_walk_resumed_units == 1, "the undrifted prefix re-verifies"
    fresh = bridge.load_measured_anchor_input(config, verify_payloads=False,
                                              head_checkpoint=tmp_path / "again")
    assert (data.cells, data.formats_by_qname) == (fresh.cells, fresh.formats_by_qname)


def test_a_journal_keyed_to_another_plan_is_ignored_not_reused(tmp_path, campaign_input):
    """A mismatched key is a fresh walk, not a refusal and not a reuse."""
    config, _ = campaign_input
    journal = tmp_path / "head-walk"
    bridge.load_measured_anchor_input(config, verify_payloads=False, head_checkpoint=journal)
    manifest = json.loads((journal / "manifest.json").read_text())
    manifest["identity"]["census"] = "0" * 64
    (journal / "manifest.json").write_text(json.dumps(manifest))

    data = bridge.load_measured_anchor_input(config, verify_payloads=False,
                                             head_checkpoint=journal, head_resume=True)
    assert data.head_walk_resumed_units == 0
    assert (tmp_path / "head-walk.stale").is_dir()


def test_a_journal_without_resume_is_refused_like_every_other_checkpoint(tmp_path, campaign_input):
    """The head journal is a checkpoint, not a cache: ``--resume`` opens it."""
    config, _ = campaign_input
    journal = tmp_path / "head-walk"
    bridge.load_measured_anchor_input(config, verify_payloads=False, head_checkpoint=journal)
    with pytest.raises(RuntimeError, match="pass --resume"):
        bridge.load_measured_anchor_input(config, verify_payloads=False,
                                          head_checkpoint=journal)


def test_a_scoped_read_cannot_bank_a_head_journal(tmp_path, campaign_input):
    """A partial roster is not the campaign's input and must not be journalled."""
    config, _ = campaign_input
    with pytest.raises(ValueError, match="scoped read"):
        bridge.load_measured_anchor_input(config, verify_payloads=False, unit_scope=(0, 2),
                                          head_checkpoint=tmp_path / "head-walk")


# -- parallelism ------------------------------------------------------------


def test_the_parallel_walk_commits_and_banks_exactly_what_the_serial_walk_does(
        tmp_path, monkeypatch, campaign_input):
    """However the walks finish, the durable sequence is the roster's order."""
    # I/O threads may wait concurrently on a one-core CPU reservation.
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0})
    config, names = campaign_input
    seen = _reports(monkeypatch, bridge)
    # The FIRST roster unit finishes last; the driver must still commit it
    # first, or the banked prefix and the reported counts would reorder. The
    # roster's first unit is ``sorted(names)[0]`` -- not the fixture list's
    # first -- or the gate would sit on the last unit walked and reorder
    # nothing.
    first = sorted(names)[0]
    later_finished = Event()
    finishes = []
    real_load = bridge._load_unit
    def slow_first(path, *, qname, **kwargs):
        if qname == first:
            assert later_finished.wait(5), "later unit never finished"
        result = real_load(path, qname=qname, **kwargs)
        finishes.append(qname)
        if qname != first:
            later_finished.set()
        return result
    monkeypatch.setattr(bridge, "_load_unit", slow_first)
    parallel = bridge.load_measured_anchor_input(config, verify_payloads=False,
                                                 head_checkpoint=tmp_path / "parallel-walk",
                                                 head_walk_workers=4)
    assert finishes == list(reversed(sorted(names)))
    monkeypatch.setattr(bridge, "_load_unit", real_load)
    serial = bridge.load_measured_anchor_input(config, verify_payloads=False,
                                               head_checkpoint=tmp_path / "serial-walk",
                                               head_walk_workers=1)
    assert _fresh_state(parallel) == _fresh_state(serial)
    assert [count for count, _, _ in seen] == [1, 2, 1, 2]
    assert [unit for _, _, unit in seen] == sorted(names) * 2


def test_worker_count_default_retains_the_pb_assigned_affinity(monkeypatch):
    """The default stays unchanged; explicit I/O width has its own ceiling."""
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1})
    assert bridge._head_walk_worker_count() == 2
    assert bridge._head_walk_worker_count(
        environ={bridge.HEAD_WALK_WORKERS_ENV: "1"}) == 1, "the A/B knob forces the serial path"
    assert bridge._head_walk_worker_count(1) == 1
    assert bridge._head_walk_worker_count(environ={bridge.HEAD_WALK_WORKERS_ENV: "3"}) == 3
    assert bridge._head_walk_worker_count(8) == 8
    with pytest.raises(ValueError, match="worker count"):
        bridge._head_walk_worker_count(environ={bridge.HEAD_WALK_WORKERS_ENV: "17"})
    with pytest.raises(ValueError, match="worker count"):
        bridge._head_walk_worker_count(environ={bridge.HEAD_WALK_WORKERS_ENV: "x"})
    with pytest.raises(ValueError, match="worker count"):
        bridge._head_walk_worker_count(environ={bridge.HEAD_WALK_WORKERS_ENV: "0"})
    # A whole-box reservation does not mint a thread per unit.
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(64)))
    assert bridge._head_walk_worker_count() == 16


def test_the_serial_driver_commits_each_unit_before_walking_the_next():
    from prismaquant.tessera_joint_aura import _drive_ordered_walk

    events = []
    _drive_ordered_walk(["a", "b"], lambda name: events.append(("walk", name)) or {},
                        lambda name, result: events.append(("commit", name)), workers=1)
    assert events == [("walk", "a"), ("commit", "a"), ("walk", "b"), ("commit", "b")]


def test_the_parallel_driver_commits_in_roster_order_however_walks_finish():
    from prismaquant.tessera_joint_aura import _drive_ordered_walk

    finishes = []
    later_finished = Event()
    later = Barrier(2, action=later_finished.set, timeout=5)
    def walk(name):
        if name == "a":
            assert later_finished.wait(5), "later walks never finished"
        finishes.append(name)
        if name != "a":
            later.wait()
        return {}
    committed = []
    _drive_ordered_walk(["a", "b", "c"], walk,
                        lambda name, result: committed.append(name), workers=3)
    assert committed == ["a", "b", "c"]
    assert finishes and finishes[-1] == "a", "the roster's first unit finished last"


def test_a_failing_unit_stops_the_walk_with_its_prefix_committed():
    from prismaquant.tessera_joint_aura import _drive_ordered_walk

    def walk(name):
        if name == "b":
            raise ValueError("boom")
        return {}
    committed = []
    with pytest.raises(ValueError, match="boom"):
        _drive_ordered_walk(["a", "b", "c"], walk,
                            lambda name, result: committed.append(name), workers=2)
    assert committed == ["a"], "the bankable state is always a roster prefix"


def test_a_walk_without_a_checkpoint_reports_and_behaves_as_before(tmp_path, monkeypatch):
    """The journal is opt-in: no checkpoint, the same walk, the same reports."""
    from prismaquant.joint_prewarm_phases import HEAD_PHASE

    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(4)))
    config, names, _fmt, _payload, _states = fixture(tmp_path)
    seen = _reports(monkeypatch, bridge)
    data = bridge.load_measured_anchor_input(config, verify_payloads=False,
                                             progress_phase=HEAD_PHASE,
                                             head_walk_workers=2)
    assert [count for count, _, _ in seen] == [1, 2]
    assert [unit for _, _, unit in seen] == sorted(names)
    assert data.progress_committed == 2
    assert data.head_walk_resumed_units == 0
    assert not (tmp_path / "head-walk").exists()


# The cuda head walk returns its retained decode pool at unit boundaries (#823).
class _ScriptedCuda:
    """torch.cuda stand-in with a scripted retained pool."""

    def __init__(self, *, reserved, allocated, fail=None):
        self._reserved = reserved
        self._allocated = allocated
        self._fail = fail
        self.empty_cache_calls = 0

    # torch.cuda API surface the reclaim reads
    def is_available(self):
        return True

    def memory_reserved(self):
        return self._reserved

    def memory_allocated(self):
        return self._allocated

    def empty_cache(self):
        if self._fail is not None:
            raise self._fail
        self.empty_cache_calls += 1
        self._reserved = self._allocated


def _install(monkeypatch, capsys, scripted):
    class _FakeTorch:
        cuda = scripted

    import sys

    monkeypatch.setitem(sys.modules, "torch", _FakeTorch)
    capsys.readouterr()
    return scripted


def test_below_gap_never_reclaims(monkeypatch, capsys):
    scripted = _install(
        monkeypatch, capsys,
        _ScriptedCuda(reserved=tessera_joint_aura.HEAD_WALK_RECLAIM_GAP_BYTES - 1,
                      allocated=0))
    tessera_joint_aura._reclaim_head_walk_allocator("cuda")
    assert scripted.empty_cache_calls == 0
    assert capsys.readouterr().out == ""


def test_past_gap_reclaims_once_and_names_the_pool(monkeypatch, capsys):
    scripted = _install(
        monkeypatch, capsys,
        _ScriptedCuda(reserved=tessera_joint_aura.HEAD_WALK_RECLAIM_GAP_BYTES + (512 << 20),
                      allocated=256 << 20))
    tessera_joint_aura._reclaim_head_walk_allocator("cuda")
    assert scripted.empty_cache_calls == 1
    out = capsys.readouterr().out
    assert "head-walk allocator reclaim" in out
    assert "2560 MiB" in out  # the gap, not the allocation, names the pool


def test_cpu_device_is_a_no_op_and_unavailable_cuda_is_silent(monkeypatch, capsys):
    class _Unavailable:
        @staticmethod
        def is_available():
            return False

    class _FakeTorch:
        cuda = _Unavailable()

    import sys

    monkeypatch.setitem(sys.modules, "torch", _FakeTorch)
    capsys.readouterr()
    tessera_joint_aura._reclaim_head_walk_allocator("cpu")
    tessera_joint_aura._reclaim_head_walk_allocator("cuda")  # unavailable -> silent
    assert capsys.readouterr().out == ""


def test_failing_reclaim_is_logged_not_raised(monkeypatch, capsys):
    scripted = _install(
        monkeypatch, capsys,
        _ScriptedCuda(reserved=tessera_joint_aura.HEAD_WALK_RECLAIM_GAP_BYTES * 4,
                      allocated=0, fail=RuntimeError("driver refused")))
    tessera_joint_aura._reclaim_head_walk_allocator("cuda")  # must not raise
    assert scripted.empty_cache_calls == 0
    assert "reclaim skipped" in capsys.readouterr().out


def test_every_unit_commitment_reaches_the_reclaim(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(
        tessera_joint_aura, "_reclaim_head_walk_allocator",
        lambda device, **_: calls.append(device), raising=True)
    from tests.campaign_sample_fixtures import fixture

    config, *_ = fixture(tmp_path)
    result = tessera_joint_aura.load_measured_anchor_input(
        config, verify_payloads=False, progress_phase=None)
    assert len(result.cells) >= 2
    assert calls == ["cpu"] * len(result.cells)


# A joint prepare's head phase reports the work it walks (#678).
def _progress_reports(monkeypatch, bridge):
    seen = []
    monkeypatch.setattr(bridge, "log_progress",
                        lambda units, phase, unit=None: seen.append((units, phase, unit)))
    return seen


def test_a_walk_that_synthesizes_nothing_still_reports_its_units(tmp_path, monkeypatch):
    """The defect: present renders, real work, no committed units."""
    from prismaquant import tessera_joint_aura as bridge

    config, names, _fmt, _payload, _states = fixture(tmp_path)
    seen = _progress_reports(monkeypatch, bridge)
    data = bridge.load_measured_anchor_input(config, verify_payloads=False)

    assert data.synthesized_now == 0, "the fixture's renders are already durable"
    # One cumulative report per resolved unit, in roster order, after that
    # unit's own reads -- never a count the walk has not reached.
    assert [count for count, _, _ in seen] == [1, 2]
    assert [unit for _, _, unit in seen] == sorted(names)
    assert data.progress_committed == 2


def test_the_caller_names_the_phase_and_can_decline_to_report(tmp_path, monkeypatch):
    """A name outside the submission's declared set grants no continuation, so
    the loader reports under the phase its caller declares and nothing else."""
    from prismaquant import tessera_joint_aura as bridge
    from prismaquant.joint_prewarm_phases import HEAD_PHASE

    config, _names, _fmt, _payload, _states = fixture(tmp_path)
    seen = _progress_reports(monkeypatch, bridge)

    head = bridge.load_measured_anchor_input(config, verify_payloads=False,
                                             progress_phase=HEAD_PHASE)
    assert {phase for _, phase, _ in seen} == {"head"}
    assert head.progress_committed == 2

    seen.clear()
    silent = bridge.load_measured_anchor_input(config, verify_payloads=False,
                                               progress_phase=None)
    assert seen == [] and silent.progress_committed == 0

    with pytest.raises(ValueError, match="progress_phase"):
        bridge.load_measured_anchor_input(config, verify_payloads=False, progress_phase="")


def test_prepare_manifest_refuses_changed_wire_bytes_before_decode(tmp_path):
    from prismaquant.digests import bytes_sha256hex
    from prismaquant.joint_prewarm_phases import load_prepare_read_set

    path = tmp_path / "manifest.json"
    changed = b"changed invalid JSON"
    path.write_bytes(changed)
    with pytest.raises(RuntimeError) as exc:
        load_prepare_read_set(str(path), bytes_sha256hex(b"original bytes"), "a" * 64)
    assert str(exc.value) == "joint prepare data manifest changed after submission"
    assert set(tmp_path.iterdir()) == {path}
    assert path.read_bytes() == changed


# The head walk resolves shared directories once, not once per cell (#711, #722).
def _spy_resolves(monkeypatch):
    seen = []
    real_resolve = Path.resolve

    def counting(self, *args, **kwargs):
        seen.append(str(self))
        return real_resolve(self, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", counting)
    return seen


def test_recorded_paths_match_the_legacy_fully_resolved_joins(tmp_path):
    """The join-from-resolved-roots records the same strings ``resolve()`` did."""
    from prismaquant import tessera_joint_aura as bridge
    from prismaquant.render_cache_paths import cache_weight_filename

    config, names, fmt, _payload, _states = fixture(tmp_path)
    data = bridge.load_measured_anchor_input(config, verify_payloads=False)
    wire_dir = (tmp_path / "merged/cache/wire").resolve()
    rowdir = (tmp_path / "campaign/rows/row-0000").resolve()
    assert len(data.cells) == 2 * 1
    for name in names:
        cell = data.cells[name, fmt]
        assert cell["wire"] == str(wire_dir / (name + ".tessera"))
        assert cell["render"] == str(
            rowdir / "cache" / cache_weight_filename(name, fmt))


def test_shared_directories_resolve_once_and_no_cell_file_resolves(tmp_path, monkeypatch):
    """The per-cell ``resolve()`` storm is gone; shared roots resolve once."""
    from prismaquant import tessera_joint_aura as bridge

    config, _names, _fmt, _payload, _states = fixture(tmp_path)
    seen = _spy_resolves(monkeypatch)
    start = len(seen)
    bridge.load_measured_anchor_input(config, verify_payloads=False)
    walked = seen[start:]
    wire_root = str(tmp_path / "merged/cache/wire")
    owner_root = str(tmp_path / "campaign/rows/row-0000")
    # Each shared directory is resolved exactly once for the whole walk,
    # however many cells it holds.
    assert walked.count(wire_root) == 1
    assert walked.count(owner_root) == 1
    # And no per-cell file path under either root is ever resolved: the old
    # loop resolved the wire twice and the render once per cell.
    cell_files = [path for path in walked
                  if path.startswith(wire_root + "/") or path.startswith(owner_root + "/")]
    assert cell_files == []


def test_a_symlinked_wire_is_still_refused(tmp_path):
    """Resolving once does not open the escape the per-cell resolve closed."""
    from prismaquant import tessera_joint_aura as bridge

    config, names, fmt, _payload, _states = fixture(tmp_path)
    target = tmp_path / "merged/cache/wire" / (names[0] + ".tessera")
    blob = target.read_bytes()
    target.unlink()
    target.symlink_to(tmp_path / "elsewhere.tessera")
    (tmp_path / "elsewhere.tessera").write_bytes(blob)
    with pytest.raises(ValueError, match="escaping wire path"):
        bridge.load_measured_anchor_input(config, verify_payloads=False,
                                          head_walk_workers=1)
