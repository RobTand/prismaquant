"""One CPU thread per worker. The scale case writes under 24 MiB and budgets 4 MiB for the join."""
from hashlib import sha256
import json
import os
import tracemalloc

import pytest

from prismaquant.artifact_store import publish_atomic
from prismaquant.pact_wire_catalog import Wave2CRecords, catalog_roles
from prismaquant.sharded_catalog import ShardedCatalogReader, ShardedCatalogWriter, stream_join_catalog_shards


def role(raw, **fields):
    digest = sha256(raw).hexdigest()
    return dict(blob_sha256=digest, source_wire_sha256=digest, blob_bytes=len(raw), **fields)


def catalog(root, shards):
    writer = ShardedCatalogWriter(root)
    for fmt, block, units in shards:
        rows = ((name, role(data, rel_path=name)) for name, data in sorted(units.items()))
        writer.add_shard(fmt, block, rows, read_role=lambda r: units[r["rel_path"]])
    return writer.finish()


def test_deterministic_root_and_physical_extent_index(tmp_path):
    shards = [("B", "layer.2", {"q": b"x"}), ("A", "layer.1", {"k": b"1", "q": b"2"}),
              ("A", "layer.0", {"q": b"3"})]
    pin = catalog(tmp_path, shards)
    assert catalog(tmp_path, reversed(shards)) == pin
    assert len(list(tmp_path.iterdir())) == 4
    root = (tmp_path / pin["path"]).read_bytes()
    assert pin["sha256"] == sha256(root).hexdigest()
    assert len(root) < 1024
    reader = ShardedCatalogReader(tmp_path, pin)
    assert [entry.key for entry in reader] == [
        ("A", "layer.0", "q"), ("A", "layer.1", "k"), ("A", "layer.1", "q"), ("B", "layer.2", "q")]
    for fmt, block, units in shards:
        digest, length, count = json.loads(root)["shards"][fmt][block]
        pack = (tmp_path / digest).read_bytes()
        assert (sha256(pack).hexdigest(), len(pack), len(units)) == (digest, length, count)
        for unit, raw in units.items():
            extent, = reader.lookup(fmt, block, unit).extents
            assert pack[extent.offset:extent.offset + extent.length] == extent.read() == raw
    with pytest.raises(KeyError):
        reader.lookup("A", "layer.1", "absent")


def test_wire_bridge_preserves_slice_order_receipts_and_binary_data(tmp_path):
    data = {"hi": b"\x00\xff\n", "lo": b"second\n"}
    parts = [role(raw, rel_path=name, identity={"dense_slice": i}, producer={"id": "a"})
             for i, (name, raw) in enumerate(data.items())]
    original = {"TESSERA_A": {"tensor": parts}}
    writer = ShardedCatalogWriter(tmp_path)
    writer.import_wire_catalog("body", original, read_role=lambda r: (bytes([x]) for x in data[r["rel_path"]]))
    entry = ShardedCatalogReader(tmp_path, writer.finish()).lookup("TESSERA_A", "body", "tensor")
    exported = entry.export_wire_catalog()
    assert exported == original
    assert catalog_roles(exported, "TESSERA_A", "tensor") == parts
    assert [extent.read() for extent in entry.extents] == list(data.values())
    assert entry.extents[1].offset == entry.extents[0].offset + 3


def test_only_historical_wave2c_records_can_bind_different_source_bytes(tmp_path):
    record = role(b"export", rel_path="q.wire")
    record["source_wire_sha256"] = sha256(b"original").hexdigest()
    cells = {"TESSERA_F": {"q": record}}
    writer = ShardedCatalogWriter(tmp_path)
    with pytest.raises(ValueError, match="invalid physical wire"):
        writer.import_wire_catalog("body", cells, read_role=lambda _: b"export")
    historical = Wave2CRecords(dict(schema="pact.lfm2_moe.wave2c.shared_export_cache.v1", catalog=cells))
    writer.import_wire_catalog("body", historical, read_role=lambda _: b"export")
    entry, = ShardedCatalogReader(tmp_path, writer.finish())
    assert catalog_roles(entry.export_wire_catalog(), "TESSERA_F@alias", "q") == [record]
    assert entry.extents[0].read() == b"export"


def test_failed_block_import_does_not_commit_earlier_formats(tmp_path):
    writer = ShardedCatalogWriter(tmp_path)
    writer.add_shard("A", "base", [("k", role(b"0"))], read_role=lambda _: b"0")
    before = writer.finish()
    cells = {"A": {"q": role(b"1")}, "B": {"q": role(b"2")}}
    with pytest.raises(ValueError, match="SHA-256"):
        writer.import_wire_catalog("body", cells, read_role=lambda _: b"1")
    assert writer.finish() == before
    blobs = {sha256(raw).hexdigest(): raw for raw in (b"1", b"2")}
    writer.import_wire_catalog("body", cells, read_role=lambda r: blobs[r["blob_sha256"]])
    rows = ShardedCatalogReader(tmp_path, writer.finish())
    assert [row.extents[0].read() for row in rows] == [b"0", b"1", b"2"]


@pytest.mark.parametrize("duplicate", [b"one", b"two"])
def test_join_refuses_two_owners_even_with_equal_payload(tmp_path, duplicate):
    readers = [ShardedCatalogReader(tmp_path, catalog(tmp_path, [("A", "block", {"key": value})]))
               for value in (b"one", duplicate)]
    with pytest.raises(ValueError, match="duplicate catalog key"):
        next(stream_join_catalog_shards(readers))


def test_bad_shard_never_publishes(tmp_path):
    writer = ShardedCatalogWriter(tmp_path)
    for rows, message in [
        ([("name", role(b"bad"))], "SHA-256"),
        ([("name", role(b"x"))], "length"),
        ([("name", [])], "empty wire"),
        ([("b", role(b"abc")), ("a", role(b"abc"))], "unordered"),
        ([("x", role(b"abc")), ("x", role(b"abc"))], "duplicate"),
    ]:
        with pytest.raises(ValueError, match=message):
            writer.add_shard("A", "block", rows, read_role=lambda _: b"abc")
    with pytest.raises(ValueError, match="empty"):
        writer.finish()
    assert not list(tmp_path.iterdir())


def test_tampered_pack_is_refused_before_first_row_and_other_shards_stay_lazy(tmp_path):
    pin = catalog(tmp_path, [("A", "1", {"a": b"aaa", "b": b"bbb"}), ("B", "2", {"c": b"ccc"})])
    reader = ShardedCatalogReader(tmp_path, pin)
    extent, = reader.lookup("A", "1", "b").extents
    stamp = extent.path.stat().st_mtime_ns
    extent.path.chmod(0o600)
    with extent.path.open("r+b") as handle:
        handle.seek(extent.offset)
        handle.write(b"bad")
    os.utime(extent.path, ns=(stamp, stamp - 2_000_000_000))
    with pytest.raises(ValueError, match="extent"):
        extent.read()
    with pytest.raises(ValueError, match="source changed"):
        reader.lookup("A", "1", "a")
    fresh = ShardedCatalogReader(tmp_path, pin)
    assert fresh.lookup("B", "2", "c").extents[0].read() == b"ccc"
    with pytest.raises(ValueError, match="shard"):
        next(stream_join_catalog_shards([fresh]))


def test_wrong_root_digest_and_oversized_pin(tmp_path):
    pin = catalog(tmp_path, [("F", "b", {"u": b"wire"})])
    path = tmp_path / pin["path"]
    path.chmod(0o600)
    path.write_bytes(b"x" * pin["byte_count"])
    with pytest.raises(ValueError, match="root"):
        ShardedCatalogReader(tmp_path, pin)
    with pytest.raises(ValueError, match="root"):
        ShardedCatalogReader(tmp_path, publish_atomic(tmp_path, b" " * (1 << 20)))


def test_streaming_merge_of_interleaved_units(tmp_path):
    readers = []
    for parity in (1, 0):
        writer = ShardedCatalogWriter(tmp_path)
        for fmt in ("fp8", "bf16"):
            rows = ((f"unit-{i:05}", role(b"wire", metadata="a" * 1024))
                    for i in range(parity, 6000, 2))
            writer.add_shard(fmt, "body", rows, read_role=lambda _: b"wire")
        pin = writer.finish()
        assert pin["byte_count"] < 1024
        readers.append(ShardedCatalogReader(tmp_path, pin))
    tracemalloc.start()
    try:
        count = 0
        for entry in stream_join_catalog_shards(readers):
            fmt = "bf16" if count < 6000 else "fp8"
            assert entry.key == (fmt, "body", f"unit-{count % 6000:05}")
            count += 1
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    print(f"joined {count} records, peak traced allocation {peak} bytes")
    assert count == 12000
    assert peak < 4 << 20
    for i in range(6000):
        entry = readers[1 - i % 2].lookup("fp8", "body", f"unit-{i:05}")
        assert entry.key == ("fp8", "body", f"unit-{i:05}")
