"""Host staging guards and cancellation used by retained-window publication."""
from __future__ import annotations

from prismaquant import aura_checkpoint_journal, cost_stage_checkpoint

import pickle
import hashlib
import threading
import weakref

import pytest

from prismaquant.joint_cost_quantum import quantum_runtime_execution
from prismaquant.io_engine import IOEngine
from prismaquant.joint_checkpoint_publication import CheckpointPublicationLedger
from prismaquant.tessera_publication import BoundedPublisher, PublicationError, PublicationJob
import gc
import prismaquant.joint_checkpoint_publication as publication


WAIT = 10


def _expected_unit_bytes(state):
    payload = pickle.dumps(dict(state), protocol=pickle.HIGHEST_PROTOCOL)
    return pickle.dumps({"schema": "prismaquant.aura_checkpoint.unit.v1", "qname": "unit",
                         "identity_sha256": "a" * 64,
                         "payload_sha256": hashlib.sha256(payload).hexdigest(), "payload": payload},
                        protocol=pickle.HIGHEST_PROTOCOL)


@pytest.mark.parametrize("state", [{"x": [1.0, 2.0], "nested": {"a": "b"}},
                                   {"text": "λ" * 1000, "raw": b"a" * 1000}])
def test_capped_publication_keeps_existing_envelope_bytes(tmp_path, state):
    expected = _expected_unit_bytes(state)
    writer = aura_checkpoint_journal.UnitCheckpointWriter(tmp_path, "a" * 64)
    writer.publish(qname="unit", state=state, max_bytes=len(expected))
    path = cost_stage_checkpoint.unit_path(tmp_path, "unit")
    assert path.read_bytes() == expected
    assert aura_checkpoint_journal.load_unit(path, qname="unit", identity_sha256="a" * 64) == state


def test_capped_publication_refuses_oversize_before_writing(tmp_path):
    writer = aura_checkpoint_journal.UnitCheckpointWriter(tmp_path, "a" * 64)
    with pytest.raises(ValueError, match="checkpoint.*(bound|limit|bytes)"):
        writer.publish(qname="unit", state={"blob": b"x" * 100_000}, max_bytes=4096)
    assert not cost_stage_checkpoint.unit_path(tmp_path, "unit").exists()


@pytest.mark.parametrize("budget", [True, False, -1, 1.5, "1024"])
def test_launch_refuses_invalid_publication_budget(budget):
    with pytest.raises(ValueError, match="checkpoint_publication_budget_bytes"):
        quantum_runtime_execution(
            {"execution": {"checkpoint_publication_budget_bytes": budget}},
            replay_regime={})


@pytest.mark.parametrize("jobs", [True, False, 0, -1, 1.5, "4"])
def test_launch_refuses_invalid_publication_job_limit(jobs):
    with pytest.raises(ValueError, match="checkpoint_publication_max_jobs"):
        quantum_runtime_execution(
            {"execution": {"checkpoint_publication_budget_bytes": 3 << 30,
                           "checkpoint_publication_max_jobs": jobs}},
            replay_regime={})


def test_job_limit_requires_positive_publication_budget():
    with pytest.raises(ValueError, match="checkpoint_publication_max_jobs"):
        quantum_runtime_execution(
            {"execution": {"checkpoint_publication_max_jobs": 4}},
            replay_regime={})


def test_explicit_job_limit_keeps_large_snapshot_slots_bounded():
    from prismaquant.joint_checkpoint_publication import publication_geometry

    windows = [{"names": [f"unit-{n}" for n in range(64)]}]
    assert publication_geometry(3 << 30, windows) == (128, (3 << 30) // 128)
    jobs, slot = publication_geometry(3 << 30, windows, max_jobs=4)
    assert jobs == 4 and slot == (3 << 30) // 4
    assert slot >= 533_498_496, "real unit conservative ownership bound does not fit"
    # A cap does not expand the old finite geometry for a smaller row.
    assert publication_geometry(3 << 30, [{"names": ["one"]}], max_jobs=4)[0] == 2


def test_publication_geometry_refuses_slots_at_the_fixed_encoding_bound():
    from prismaquant.joint_checkpoint_publication import (
        ENCODER_FIXED_BYTES, publication_geometry)

    windows = [{"names": ["unit"]}]
    with pytest.raises(ValueError) as refusal:
        publication_geometry(2 * ENCODER_FIXED_BYTES, windows)
    assert str(refusal.value) == (
        "checkpoint_publication_budget_bytes is too small for 2 bounded staging slots")
    assert publication_geometry(
        2 * (ENCODER_FIXED_BYTES + 1), windows) == (2, ENCODER_FIXED_BYTES + 1)
    assert windows == [{"names": ["unit"]}]


def test_single_slot_limit_serializes_without_unbounded_job_credit(tmp_path):
    durable = set()
    ledger = CheckpointPublicationLedger(
        checkpoint_writer=aura_checkpoint_journal.UnitCheckpointWriter(tmp_path, "a" * 64),
        windows=[{"names": ["one", "two"]}], completed=durable,
        acknowledge=lambda: None, window_done=lambda index: None,
        budget_bytes=16 << 20, max_jobs=1)
    try:
        ledger.start_window(0, ["one", "two"])
        assert ledger.submit("one", lambda limit: {"component": 1.0})
        assert ledger.submit("two", lambda limit: {"component": 2.0})
        ledger.flush()
        assert durable == {"one", "two"}
        assert ledger.stats()["charged_bytes"] == 0
    finally:
        ledger.close()


def test_cancel_keeps_running_charge_and_drops_unstarted_payload():
    engine = IOEngine()
    engine.width = 1
    publisher = BoundedPublisher(budget_bytes=16, max_jobs=3, submit_task=engine.submit,
                                 name="stage-b-checkpoint-publication")
    started, release = threading.Event(), threading.Event()
    writes = []

    class Payload:
        pass

    tail = Payload()
    reference = weakref.ref(tail)

    def first():
        started.set()
        assert release.wait(WAIT)
        writes.append("first")

    def second(payload=tail):
        writes.append("tail")

    try:
        publisher.reserve(8)
        publisher.submit(PublicationJob("first", 8, first))
        assert started.wait(WAIT)
        publisher.reserve(8)
        publisher.submit(PublicationJob("tail", 8, second))
        del tail, second
        assert publisher.cancel_pending() == ["tail"]
        assert reference() is None, "cancel returned credit with tail payload held"
        assert publisher.stats()["charged_bytes"] == 8
        assert publisher.outstanding == 1
        with pytest.raises(PublicationError):
            publisher.reserve(1)
        release.set()
        publisher.close()
        assert publisher.completed() == ["first"]
        assert publisher.stats()["charged_bytes"] == 0
        assert writes == ["first"]
        with pytest.raises(PublicationError):
            publisher.drain()
        assert engine.submit(lambda: "reader").result(timeout=WAIT) == "reader"
    finally:
        release.set()
        try:
            publisher.close()
        finally:
            if engine._pool is not None:
                engine._pool.shutdown(wait=True)


def test_snapshot_graph_refuses_unbounded_or_custom_reducers():
    from prismaquant.joint_checkpoint_publication import snapshot_bound

    with pytest.raises(ValueError, match="tensor-free"):
        snapshot_bound({"custom": object()}, limit=16 << 20)
    with pytest.raises(ValueError, match="staging bytes"):
        snapshot_bound({"blob": "x" * 100_000}, limit=1 << 20)
    graph = None
    for _ in range(70):
        graph = [graph]
    with pytest.raises(ValueError, match="depth"):
        snapshot_bound(graph, limit=16 << 20)


def test_ledger_refuses_tensor_state_before_deferred_publication(tmp_path):
    import torch
    source = {"tensor": torch.arange(8, dtype=torch.float32)}
    completed = set()
    ledger = CheckpointPublicationLedger(
        checkpoint_writer=aura_checkpoint_journal.UnitCheckpointWriter(tmp_path, "a" * 64),
        windows=[{"names": ["unit"]}], completed=completed,
        acknowledge=lambda: None, window_done=lambda index: None,
        budget_bytes=16 << 20)
    try:
        ledger.start_window(0, ["unit"])
        with pytest.raises(ValueError, match="tensor-free"):
            ledger.submit("unit", lambda limit: source)
        source["tensor"].fill_(999)
        ledger.flush()
        assert completed == set()
        assert ledger.stats()["charged_bytes"] == 0
        assert not cost_stage_checkpoint.unit_path(tmp_path, "unit").exists()
    finally:
        ledger.close()


def test_construction_bound_refuses_large_shape_before_copying():
    from prismaquant.joint_checkpoint_publication import check_construction

    with pytest.raises(ValueError, match="construction"):
        check_construction(references={}, rows=3, probes=10_000,
                           seed_base=7000, limit=16 << 20)
    with pytest.raises(ValueError, match="staging bytes"):
        check_construction(references={"resident": "x" * 1_000_000},
                           rows=3, probes=3, seed_base=7000, limit=16 << 20)
    check_construction(references={"x": [1.0, 2.0]}, rows=3, probes=3,
                       seed_base=7000, limit=16 << 20)


def test_ledger_reserves_before_snapshot_and_never_borrows_nested_graph(monkeypatch, tmp_path):
    entered, release = threading.Event(), threading.Event()
    consumer = threading.get_ident()
    writers = []
    durable, acknowledgements, windows = set(), [], []
    source = {"nested": {"components": [1.0, 2.0]}}
    atomic = aura_checkpoint_journal.atomic_write_bytes
    encode = aura_checkpoint_journal.UnitCheckpointWriter.publish
    encoders = []

    def checked_encode(writer, **kwargs):
        encoders.append(threading.get_ident())
        assert threading.get_ident() != consumer, "checkpoint serialization ran on consumer"
        return encode(writer, **kwargs)

    def held(path, body):
        writers.append(threading.get_ident())
        entered.set()
        assert release.wait(WAIT)
        atomic(path, body)

    monkeypatch.setattr(aura_checkpoint_journal, "atomic_write_bytes", held)
    monkeypatch.setattr(aura_checkpoint_journal.UnitCheckpointWriter, "publish", checked_encode)
    ledger = CheckpointPublicationLedger(
        checkpoint_writer=aura_checkpoint_journal.UnitCheckpointWriter(tmp_path, "a" * 64),
        windows=[{"names": ["unit"]}], completed=durable,
        acknowledge=lambda: acknowledgements.append(set(durable)),
        window_done=windows.append, budget_bytes=16 << 20)

    def state(limit):
        assert limit == ledger.stats()["slot_bytes"]
        assert ledger.stats()["charged_bytes"] >= ledger.stats()["slot_bytes"]
        return source

    try:
        ledger.start_window(0, ["unit"])
        assert ledger.submit("unit", state)
        assert entered.wait(WAIT)
        source["nested"]["components"][0] = 99.0
        ledger.poll()
        assert durable == set() and acknowledgements == [] and windows == []
        release.set()
        ledger.flush()
        assert durable == {"unit"}
        assert acknowledgements == [{"unit"}] and windows == [0]
        raw = cost_stage_checkpoint.unit_path(tmp_path, "unit").read_bytes()
        envelope = pickle.loads(raw)
        assert pickle.loads(envelope["payload"]) == {"nested": {"components": [1.0, 2.0]}}
        assert writers and all(worker != consumer for worker in writers)
        assert encoders and all(worker != consumer for worker in encoders)
        assert ledger.stats()["charged_bytes"] == 0
    finally:
        release.set()
        ledger.close()


def test_encoder_owns_snapshot_before_source_mutates(monkeypatch, tmp_path):
    entered, release = threading.Event(), threading.Event()
    source = {"nested": {"components": [1.0, 2.0]}}
    encode = aura_checkpoint_journal.UnitCheckpointWriter.publish
    expected = _expected_unit_bytes(source)

    def held_encode(writer, **kwargs):
        entered.set()
        assert release.wait(WAIT)
        return encode(writer, **kwargs)

    monkeypatch.setattr(aura_checkpoint_journal.UnitCheckpointWriter, "publish", held_encode)
    durable = set()
    ledger = CheckpointPublicationLedger(
        checkpoint_writer=aura_checkpoint_journal.UnitCheckpointWriter(tmp_path, "a" * 64),
        windows=[{"names": ["unit"]}], completed=durable,
        acknowledge=lambda: None, window_done=lambda index: None,
        budget_bytes=16 << 20)
    try:
        ledger.start_window(0, ["unit"])
        assert ledger.submit("unit", lambda limit: source)
        assert entered.wait(WAIT)
        source["nested"]["components"][0] = 99.0
        assert durable == set()
        release.set()
        ledger.flush()
        actual = cost_stage_checkpoint.unit_path(tmp_path, "unit").read_bytes()
        assert actual == expected
        assert ledger.stats()["encoded_bytes"] == len(expected)
        assert ledger.stats()["charged_bytes"] == 0
    finally:
        release.set()
        ledger.close()


@pytest.mark.parametrize("cycle", [False, True])
def test_owned_encoder_preserves_builtin_alias_bytes(tmp_path, cycle):
    shared = [1.0, 2.0]
    state: dict[str, object] = {"first": shared, "second": shared}
    if cycle:
        state["self"] = state
    expected = _expected_unit_bytes(state)
    ledger = CheckpointPublicationLedger(
        checkpoint_writer=aura_checkpoint_journal.UnitCheckpointWriter(tmp_path, "a" * 64),
        windows=[{"names": ["unit"]}], completed=set(),
        acknowledge=lambda: None, window_done=lambda index: None,
        budget_bytes=16 << 20)
    try:
        ledger.start_window(0, ["unit"])
        assert ledger.submit("unit", lambda limit: state)
        ledger.flush()
        assert cost_stage_checkpoint.unit_path(tmp_path, "unit").read_bytes() == expected
        assert ledger.stats()["charged_bytes"] == 0
    finally:
        ledger.close()


def test_third_checkpoint_window_publishes_the_held_prefix_before_resumed_windows(monkeypatch, tmp_path):
    entered, release = threading.Event(), threading.Event()
    publish = aura_checkpoint_journal.UnitCheckpointWriter.publish

    def held(writer, **kwargs):
        entered.set()
        assert release.wait(WAIT)
        return publish(writer, **kwargs)

    monkeypatch.setattr(aura_checkpoint_journal.UnitCheckpointWriter, "publish", held)
    completed, finished = {"resume-a", "resume-b"}, []
    windows = [{"names": [name]} for name in ("unit", "resume-a", "resume-b")]
    state = {"value": 7.0}
    ledger = CheckpointPublicationLedger(
        checkpoint_writer=aura_checkpoint_journal.UnitCheckpointWriter(tmp_path, "a" * 64),
        windows=windows, completed=completed, acknowledge=lambda: None,
        window_done=finished.append, budget_bytes=16 << 20)
    flush = ledger.flush

    def release_and_flush():
        release.set()
        flush()

    monkeypatch.setattr(ledger, "flush", release_and_flush)
    try:
        ledger.start_window(0, ["unit"])
        assert ledger.submit("unit", lambda limit: state)
        assert entered.wait(WAIT)
        ledger.start_window(1, ["resume-a"])
        assert finished == []
        assert completed == {"resume-a", "resume-b"}
        ledger.start_window(2, ["resume-b"])
        assert finished == [0, 1, 2]
        assert completed == {"unit", "resume-a", "resume-b"}
        assert cost_stage_checkpoint.unit_path(tmp_path, "unit").read_bytes() == _expected_unit_bytes({"value": 7.0})
        assert ledger.stats()["windows_pending_peak"] == 2
        assert ledger.stats()["pending_units"] == 0
        assert state == {"value": 7.0}
        assert windows == [{"names": ["unit"]}, {"names": ["resume-a"]}, {"names": ["resume-b"]}]
    finally:
        release.set()
        ledger.close()


def test_encoder_failure_is_not_a_durable_ack(monkeypatch, tmp_path):
    def fail_encode(writer, **kwargs):
        raise OSError("injected encoder-stage failure")

    monkeypatch.setattr(aura_checkpoint_journal.UnitCheckpointWriter, "publish", fail_encode)
    durable, windows = set(), []
    ledger = CheckpointPublicationLedger(
        checkpoint_writer=aura_checkpoint_journal.UnitCheckpointWriter(tmp_path, "a" * 64),
        windows=[{"names": ["unit"]}], completed=durable,
        acknowledge=lambda: None, window_done=windows.append,
        budget_bytes=16 << 20)
    ledger.start_window(0, ["unit"])
    assert ledger.submit("unit", lambda limit: {"component": 1.0})
    with pytest.raises(RuntimeError) as raised:
        ledger.flush()
    error: BaseException | None = raised.value
    messages = []
    while error is not None:
        messages.append(str(error))
        error = error.__cause__
    assert "injected encoder-stage failure" in " ".join(messages)
    assert durable == set() and windows == []
    assert not cost_stage_checkpoint.unit_path(tmp_path, "unit").exists()
    assert ledger.stats()["charged_bytes"] == 0
    # Cleanup joins ownership; drain already reported the publication failure.
    ledger.close()
    assert ledger.stats()["closed"]


# Moved from test_stageb_snapshot_lifetime_1367 (PQ #6031).
# Owned cyclic snapshots retire before reusable staging credit, without GC.
SNAPSHOT_WAIT = 15


@pytest.mark.parametrize("outcome", ["success", "failure", "cancel", "reject"])
def test_cyclic_snapshot_retirement_precedes_credit(monkeypatch, tmp_path, outcome):
    owned_ids = set()
    copy = publication.deepcopy
    encode = aura_checkpoint_journal.UnitCheckpointWriter.publish
    entered, release = threading.Event(), threading.Event()
    marker = f"snapshot-lifetime-{outcome}"
    source: dict[str, object] = {"marker": marker}
    source["self"] = source

    def live_snapshots():
        # The cyclic copies retain the same immutable string.
        return [id(item) for item in gc.get_referrers(marker)
                if type(item) is dict and id(item) in owned_ids and item.get("marker") == marker]

    def tracked_copy(value):
        owned = copy(value)
        owned_ids.add(id(owned))
        return owned

    def controlled_encode(writer, **kwargs):
        entered.set()
        assert release.wait(SNAPSHOT_WAIT)
        if outcome == "failure":
            raise OSError("injected cyclic snapshot encoder failure")
        return encode(writer, **kwargs)

    monkeypatch.setattr(publication, "deepcopy", tracked_copy)
    monkeypatch.setattr(aura_checkpoint_journal.UnitCheckpointWriter, "publish", controlled_encode)
    names = ["first", "tail-a", "tail-b"]
    durable = set()
    ledger = publication.CheckpointPublicationLedger(
        checkpoint_writer=aura_checkpoint_journal.UnitCheckpointWriter(tmp_path, "a" * 64),
        windows=[{"names": names}], completed=durable,
        acknowledge=lambda: None, window_done=lambda index: None,
        budget_bytes=16 << 20, max_jobs=3)
    enabled = gc.isenabled()
    gc.disable()
    try:
        ledger.start_window(0, names)
        if outcome == "reject":
            def reject(job):
                raise RuntimeError("injected snapshot submission refusal")
            monkeypatch.setattr(ledger._publisher, "submit", reject)
            with pytest.raises(RuntimeError, match="submission refusal"):
                ledger.submit("first", lambda limit: source)
        else:
            assert ledger.submit("first", lambda limit: source)
            assert entered.wait(SNAPSHOT_WAIT)
            assert ledger.submit("tail-a", lambda limit: source)
            assert ledger.submit("tail-b", lambda limit: source)
            if outcome == "cancel":
                assert ledger._publisher.cancel_pending() == ["tail-a", "tail-b"]
                # Queued owners must already have retired, while the running
                # owner still retains one slot and its original charge.
                assert len(live_snapshots()) == 1, "cancel returned credit for live cyclic snapshots"
                assert ledger.stats()["charged_bytes"] == ledger.stats()["slot_bytes"]
            release.set()
            if outcome == "failure":
                with pytest.raises(RuntimeError):
                    ledger.flush()
            elif outcome == "success":
                ledger.flush()
                assert durable == set(names)
        ledger.close()
        assert ledger.stats()["charged_bytes"] == 0
        assert not live_snapshots(), "publication returned credit for live cyclic snapshots"
        # Disposal is confined to the owned copy, not the consumer's graph.
        assert source["self"] is source and source["marker"] == marker
        if outcome in ("failure", "reject"):
            assert not durable
    finally:
        release.set()
        ledger.close()
        source.clear()
        if enabled:
            gc.enable()
        gc.collect(0)
