"""Only one writer can publish a campaign file at a given path."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from threading import Barrier

import pytest

from prismaquant.pact_campaign_io import pinned_bytes, verify_pin, write


@pytest.mark.parametrize("other", ["same", "alias", "symlink"])
def test_collision_preserves_the_first_payload(tmp_path, other):
    first = write(tmp_path, "wires/one", b"original")
    if other == "symlink":
        (tmp_path / "link").symlink_to(tmp_path / "wires/one")
    name = {"same": "wires/one", "alias": "wires/./one", "symlink": "link"}[other]
    with pytest.raises(FileExistsError):
        write(tmp_path, name, b"replacement")
    assert pinned_bytes(tmp_path, first) == b"original"


def test_two_writers_publish_one_complete_payload(tmp_path):
    """Two CPU workers share less than 1 MiB of input."""
    ready = Barrier(2, timeout=30)
    def publish(raw):
        ready.wait()
        try:
            return write(tmp_path, "prices/table", raw)
        except FileExistsError:
            return None

    payloads = (b"a" * 65536, b"b" * 32768)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(publish, payloads))
    winner, = [i for i, record in enumerate(results) if record is not None]
    raw = payloads[winner]
    assert results[winner] == dict(path="prices/table", byte_count=len(raw), sha256=sha256(raw).hexdigest())
    assert pinned_bytes(tmp_path, results[winner]) == raw


@pytest.mark.parametrize("name,size,reason", [
    ("../one", 4, "invalid internal pin"),
    ("link", 4, "symlink component"),
    ("alias/one", 4, "symlink component"),
    ("wires/one", 5, "recorded size"),
])
def test_internal_pin_refuses_an_invalid_destination(tmp_path, name, size, reason):
    write(tmp_path, "wires/one", b"data")
    (tmp_path / "link").symlink_to(tmp_path / "wires/one")
    (tmp_path / "alias").symlink_to(tmp_path / "wires")
    assert verify_pin(tmp_path, dict(path="wires/one", size=4)) == tmp_path / "wires/one"
    with pytest.raises(ValueError, match=reason):
        verify_pin(tmp_path, dict(path=name, size=size))
