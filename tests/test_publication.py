"""Check ordered publication and ownership transfer with controlled barriers."""
from __future__ import annotations

import gc
import threading
import weakref

import pytest

from prismaquant.bounded_publication import (
    BoundedPublisher, PublicationError, PublicationJob,
)


# A barrier a test holds and a writer waits on.  ``timeout`` everywhere, so a
# defect in the code under test fails the test instead of hanging the shard.
WAIT = 20.0


def _publisher(**kwargs):
    kwargs.setdefault("budget_bytes", 1 << 20)
    return BoundedPublisher(**kwargs)


def _stage(publisher, job):
    """Reserve then submit, the way a producer must."""
    publisher.reserve(job.charged_bytes)
    publisher.submit(job)


def _start_until_budget_wait(monkeypatch, publisher, target):
    waiting = threading.Event()
    worker = threading.Thread(target=target)
    wait = publisher._cond.wait

    def observed_wait(*args, **kwargs):
        if threading.current_thread() is worker:
            waiting.set()
        return wait(*args, **kwargs)

    monkeypatch.setattr(publisher._cond, "wait", observed_wait)
    worker.start()
    assert waiting.wait(WAIT), "the producer did not wait for publication budget"
    return worker


# ---------------------------------------------------------------------------
# The publisher on its own
# ---------------------------------------------------------------------------


def test_jobs_publish_in_submission_order():
    order = []
    pub = _publisher()
    try:
        for index in range(8):
            _stage(pub, PublicationJob(
                key=index, charged_bytes=1,
                publish=lambda index=index: order.append(index)))
        assert pub.drain() == list(range(8))
        assert pub.stats()["schema"] == "prismaquant.bounded_publication.v1"
    finally:
        pub.close()
    assert order == list(range(8)), (
        "one writer thread and a FIFO queue is what makes recovery "
        f"deterministic; got {order}")


def test_the_budget_blocks_a_submit_until_the_writer_catches_up(monkeypatch):
    release = threading.Event()
    started = threading.Event()

    def slow():
        started.set()
        assert release.wait(WAIT), "writer never released"

    pub = BoundedPublisher(budget_bytes=100)
    try:
        _stage(pub, PublicationJob(key="a", charged_bytes=60, publish=slow))
        assert started.wait(WAIT)
        returned = threading.Event()

        def second():
            _stage(pub, PublicationJob(key="b", charged_bytes=60,
                                       publish=lambda: None))
            returned.set()

        worker = _start_until_budget_wait(monkeypatch, pub, second)
        assert not returned.is_set(), (
            "an over-budget reservation returned; staging is not bounded")
        release.set()
        assert returned.wait(WAIT), "submit never unblocked after the writer drained"
        worker.join(WAIT)
        assert pub.drain() == ["a", "b"]
        assert pub.stats()["peak_charged_bytes"] <= 100
        assert pub.stats()["submit_blocked_seconds"] > 0.0
    finally:
        release.set()
        pub.close()


def test_an_artifact_larger_than_the_whole_budget_is_refused(monkeypatch):
    """The declared bound is the bound, or it is not a bound."""
    published = []
    pub = BoundedPublisher(budget_bytes=8)
    try:
        with pytest.raises(PublicationError, match="does not fit"):
            pub.reserve(4096)
        # And nothing was staged behind the refusal.
        _stage(pub, PublicationJob(key="small", charged_bytes=8,
                                   publish=lambda: published.append("small")))
        assert pub.drain() == ["small"]
        assert published == ["small"]
        assert pub.stats()["peak_charged_bytes"] == 8
    finally:
        pub.close()


def test_a_reservation_is_needed_before_charged_bytes_are_submitted():
    pub = BoundedPublisher(budget_bytes=64)
    try:
        with pytest.raises(PublicationError, match="reserve"):
            pub.submit(PublicationJob(key="unreserved", charged_bytes=16,
                                      publish=lambda: None))
        # A zero-charge job carries no bytes and needs no room: the receipt
        # and journal jobs are ordering, not staging.
        pub.submit(PublicationJob(key="free", charged_bytes=0,
                                  publish=lambda: None))
        assert pub.drain() == ["free"]
    finally:
        pub.close()


def test_a_released_reservation_gives_its_room_back():
    pub = BoundedPublisher(budget_bytes=64)
    try:
        pub.reserve(64)
        pub.release(64)
        # If the release had not landed this would block until the timeout.
        _stage(pub, PublicationJob(key="after", charged_bytes=64,
                                   publish=lambda: None))
        assert pub.drain() == ["after"]
    finally:
        pub.close()


def test_a_writer_failure_drops_what_was_queued_behind_it_unwritten():
    written = []
    release = threading.Event()

    def first():
        assert release.wait(WAIT)
        raise OSError("no space left on device")

    pub = _publisher()
    try:
        _stage(pub, PublicationJob(key="a", charged_bytes=1, publish=first))
        _stage(pub, PublicationJob(
            key="b", charged_bytes=1, publish=lambda: written.append("b")))
        _stage(pub, PublicationJob(
            key="c", charged_bytes=1, publish=lambda: written.append("c")))
        release.set()
        with pytest.raises(PublicationError) as caught:
            pub.drain()
        assert isinstance(caught.value.__cause__, OSError)
        assert written == [], (
            "work queued behind a failed write must not be written: "
            f"{written} landed after the failure")
    finally:
        release.set()
        pub.close()


def test_grouped_publication_failure_releases_child_traceback_owners():
    class Owner:
        pass

    payload = bytearray(b"staged bytes")

    def child_failure():
        owner = Owner()
        owner.payload = payload
        try:
            raise OSError("staged child failed")
        except OSError as error:
            return error, weakref.ref(owner)

    child, owner_ref = child_failure()
    group = ExceptionGroup("publication batch", [child])
    assert child.__traceback__ is not None
    assert owner_ref() is not None

    def publish():
        raise group

    pub = _publisher()
    try:
        _stage(pub, PublicationJob(key="group", charged_bytes=12, publish=publish))
        with pytest.raises(PublicationError) as caught:
            pub.drain()
        assert caught.value.__cause__ is group
        assert pub.failure is group
        assert group.message == "publication batch"
        assert group.exceptions == (child,)
        assert type(child) is OSError
        assert str(child) == "staged child failed"
        assert child.__traceback__ is None
        assert pub.outstanding == 0
        gc.collect()
        assert owner_ref() is None
        assert payload == b"staged bytes"
    finally:
        pub.close()


def test_publication_failure_cycle_keeps_other_group_children_released():
    class Owner:
        pass

    payload = bytearray(b"staged bytes")

    def failure(message):
        owner = Owner()
        owner.payload = payload
        try:
            raise OSError(message)
        except OSError as error:
            return error, weakref.ref(owner)

    spare, spare_ref = failure("spare")
    first, first_ref = failure("first")
    second, second_ref = failure("second")
    first.__cause__ = second
    second.__cause__ = first
    group = ExceptionGroup("publication cycle", [spare, first])

    def publish():
        raise group

    pub = _publisher()
    try:
        _stage(pub, PublicationJob(key="cycle", charged_bytes=12, publish=publish))
        with pytest.raises(PublicationError) as caught:
            pub.drain()
        assert caught.value.__cause__ is group
        assert pub.failure is group
        assert group.exceptions == (spare, first)
        assert first.__cause__ is second
        assert second.__cause__ is first
        errors = (spare, first, second)
        assert [str(error) for error in errors] == ["spare", "first", "second"]
        assert all(error.__traceback__ is None for error in errors)
        assert pub.outstanding == 0
        gc.collect()
        assert all(ref() is None for ref in (spare_ref, first_ref, second_ref))
        assert payload == b"staged bytes"
    finally:
        pub.close()


def test_what_landed_before_a_failure_is_still_reported_for_recovery():
    release = threading.Event()
    pub = _publisher()
    try:
        _stage(pub, PublicationJob(key="done", charged_bytes=1,
                                   publish=lambda: None))

        def boom():
            assert release.wait(WAIT)
            raise OSError("no space left on device")

        _stage(pub, PublicationJob(key="bad", charged_bytes=1, publish=boom))
        release.set()
        with pytest.raises(PublicationError):
            pub.drain()
        # The first job's files exist. A resume that is told about them skips
        # work it really did; a resume that is not repeats it.
        assert pub.completed() == ["done"]
        assert isinstance(pub.failure, OSError)
    finally:
        release.set()
        pub.close()


def test_a_failure_reaches_a_submit_that_is_blocked_on_the_budget(monkeypatch):
    release = threading.Event()

    def boom():
        assert release.wait(WAIT)
        raise OSError("no space left on device")

    pub = BoundedPublisher(budget_bytes=100)
    try:
        _stage(pub, PublicationJob(key="bad", charged_bytes=60, publish=boom))
        raised = []

        def second():
            try:
                _stage(pub, PublicationJob(key="next", charged_bytes=60,
                                           publish=lambda: None))
            except BaseException as exc:  # noqa: BLE001
                raised.append(exc)

        worker = _start_until_budget_wait(monkeypatch, pub, second)
        release.set()
        worker.join(WAIT)
        assert not worker.is_alive(), (
            "a caller blocked on the budget must wake into the failure, not "
            "wait on a writer that has stopped")
        assert raised and isinstance(raised[0], PublicationError)
    finally:
        release.set()
        pub.close()


def test_a_zero_budget_is_refused_rather_than_silently_synchronous():
    with pytest.raises(ValueError):
        BoundedPublisher(budget_bytes=0)


def test_cancel_pending_disposes_only_the_queued_tail_before_join():
    started, release = threading.Event(), threading.Event()
    landed, disposed = [], []

    def publish():
        started.set()
        assert release.wait(WAIT)
        landed.append("first")

    pub = _publisher(budget_bytes=2)
    try:
        _stage(pub, PublicationJob("first", 1, publish, lambda: disposed.append("first")))
        assert started.wait(WAIT)
        _stage(pub, PublicationJob("tail", 1, lambda: landed.append("tail"),
                                   lambda: disposed.append("tail")))
        assert pub.cancel_pending() == ["tail"]
        assert disposed == ["tail"] and pub.outstanding == 1
        with pytest.raises(PublicationError):
            pub.drain()
    finally:
        release.set()
        pub.close()
    assert landed == pub.completed() == ["first"]
    assert disposed == ["tail", "first"]
