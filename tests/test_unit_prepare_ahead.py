"""The verified reader prepares the next capture while the first is pending."""
import json
from threading import Event

import pytest
import torch

from capture_row_stream_fixtures import LOAD_POLICY, UNITS, stream_fixture
from prismaquant import calibration_capture_cache as cc


def _prefetch(state):
    execution = {}
    values, record = cc.prefetch_capture(
        state["manifest"], expected_identity=state["canonical"], census=state["census"],
        names=list(reversed(UNITS)), device="cpu", expected_sha256=state["record"]["sha256"],
        verified_load_policy=LOAD_POLICY, load_execution=execution)
    return values, record, execution


def test_parallel_readers_publish_the_serial_tensors_and_ordered_receipt(tmp_path, monkeypatch):
    _, _, state = stream_fixture(monkeypatch, tmp_path)
    monkeypatch.setenv("PRISMAQUANT_CAPTURE_READ_THREADS", "1")
    serial, record, expected = _prefetch(state)
    second_ready = Event()
    first_ready = Event()
    read = cc._verified_capture_entry

    def prepare(path, name, **kwargs):
        if name == UNITS[0]:
            assert second_ready.wait(30)
        if name == UNITS[2]:
            assert first_ready.is_set()
        result = read(path, name, **kwargs)
        if name == UNITS[1]:
            second_ready.set()
        if name == UNITS[0]:
            first_ready.set()
        return result

    monkeypatch.setattr(cc, "_verified_capture_entry", prepare)
    monkeypatch.setenv("PRISMAQUANT_CAPTURE_READ_THREADS", "2")
    parallel, actual, receipt = _prefetch(state)
    assert first_ready.is_set() and second_ready.is_set()
    assert actual == record == state["record"]
    assert parallel[2:] == serial[2:] == (state["census"]["counts"], state["census"]["max_abs"])
    for index, kind in enumerate(("acts", "hessians")):
        assert list(parallel[index]) == UNITS
        for name in UNITS:
            assert torch.equal(parallel[index][name], serial[index][name])
            assert torch.equal(parallel[index][name], state[kind][name])
    assert json.dumps(receipt, sort_keys=True).encode() == json.dumps(expected, sort_keys=True).encode()
    assert receipt["loaded_entries"] == 3 and receipt["live_buffer_bytes"] == 0


def test_failed_reader_drains_and_discards_the_prepared_payload(tmp_path, monkeypatch):
    _, _, state = stream_fixture(monkeypatch, tmp_path)
    read = cc._verified_capture_entry
    ready = Event()
    prepared = []
    failure = RuntimeError("first entry refused")

    def prepare(path, name, **kwargs):
        if name == UNITS[0]:
            assert ready.wait(30)
            raise failure
        assert name == UNITS[1]
        payload, receipt = read(path, name, **kwargs)
        assert torch.equal(payload["inputs"], state["acts"][name])
        prepared.append(payload)
        ready.set()
        return payload, receipt

    monkeypatch.setattr(cc, "_verified_capture_entry", prepare)
    monkeypatch.setenv("PRISMAQUANT_CAPTURE_READ_THREADS", "2")
    with pytest.raises(RuntimeError) as caught:
        _prefetch(state)
    assert caught.value is failure
    assert prepared == [{}]


@pytest.mark.parametrize("threads", ["1", "2"])
def test_readers_refuse_changed_activation_and_hessian_bytes(tmp_path, monkeypatch, threads):
    _, _, state = stream_fixture(monkeypatch, tmp_path)
    entries = json.loads(state["manifest"].read_bytes())["entries"]
    path = state["capture"] / entries[UNITS[1]]["path"]
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 1
    path.write_bytes(data)
    monkeypatch.setenv("PRISMAQUANT_CAPTURE_READ_THREADS", threads)
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        _prefetch(state)


@pytest.mark.parametrize("value,expected", [(None, 1), ("0", 1), ("-2", 1), ("bad", 1), ("2", 2)])
def test_reader_count_is_explicit_and_bounded_below(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("PRISMAQUANT_CAPTURE_READ_THREADS", raising=False)
    else:
        monkeypatch.setenv("PRISMAQUANT_CAPTURE_READ_THREADS", value)
    assert cc.capture_read_threads() == expected
