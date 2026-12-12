"""Owned safetensors reads: one pass to read and hash, and verified slices that read only their blocks (FABLE-2 T11)."""
import hashlib

import pytest
import torch
from safetensors.torch import save_file

from prismaquant import io_rs, mapped_weights
from prismaquant.mapped_weights import DescriptorShardReader

BLOCK = 64  # bytes: 16 float32 values


@pytest.fixture
def shard(tmp_path, monkeypatch):
    """A 40-block tensor behind a small one, and every byte the reader fetches from the file."""
    monkeypatch.setattr(mapped_weights, "SOURCE_SLICE_BLOCK_BYTES", BLOCK)
    path = tmp_path / "model.safetensors"
    values = {"a": torch.arange(8, dtype=torch.float32), "w": torch.arange(640, dtype=torch.float32).reshape(40, 16)}
    save_file(values, path)
    fetched, fill = [], DescriptorShardReader._fill_tensor_bytes

    def counted(self, view, offset):
        fetched.append(len(view))
        return fill(self, view, offset)

    monkeypatch.setattr(DescriptorShardReader, "_fill_tensor_bytes", counted)
    return path, values, fetched


def digest(tensor):
    return hashlib.sha256(tensor.numpy().tobytes()).hexdigest()


def test_a_verified_whole_tensor_is_read_and_hashed_in_one_pass(shard, monkeypatch):
    path, values, fetched = shard
    seen, native = [], []

    def read_hash(fd, offset, buffer, eof):
        native.append((len(buffer), eof))
        buffer[:] = values["w"].numpy().tobytes()
        return "one-pass"

    monkeypatch.setattr(io_rs, "library", lambda: object())
    monkeypatch.setattr(io_rs, "read_hash_into_buffer", read_hash)
    monkeypatch.setattr(mapped_weights, "bytes_sha256hex", lambda raw: pytest.fail("a second hash pass"))
    with open(path, "rb") as held, DescriptorShardReader(held.fileno(), "pt", verify_bytes=lambda *row: seen.append(row)) as reader:
        assert torch.equal(reader.get_tensor("w"), values["w"])
        # The Rust engine read and hashed the bytes; Python made no read and no second pass over them.
        assert native == [(2560, False)] and fetched == [] and seen == [("w", "one-pass", 2560)]
        monkeypatch.setattr(io_rs, "read_hash_into_buffer", lambda *args: None)  # the file ended early
        with pytest.raises(OSError, match="ended before the tensor"):
            reader.get_tensor("w")


def test_without_the_engine_or_a_verifier_the_python_read_is_unchanged(shard, monkeypatch):
    path, values, fetched = shard
    seen = []
    monkeypatch.setattr(io_rs, "library", lambda: None)
    monkeypatch.setattr(io_rs, "read_hash_into_buffer", lambda *args: pytest.fail("no engine"))
    with open(path, "rb") as held:
        with DescriptorShardReader(held.fileno(), "pt", verify_bytes=lambda *row: seen.append(row)) as reader:
            assert torch.equal(reader.get_tensor("w"), values["w"])
        assert seen == [("w", digest(values["w"]), 2560)]
        monkeypatch.setattr(io_rs, "library", lambda: object())
        with DescriptorShardReader(held.fileno(), "pt") as reader:  # nothing to verify: nothing is hashed
            assert torch.equal(reader.get_tensor("w"), values["w"])


@pytest.mark.parametrize("index", [slice(17, 19), (slice(30, 33), slice(4, 6)), [3, 38], (slice(None), 5)])
def test_a_later_verified_slice_reads_and_checks_only_its_blocks(shard, index):
    path, values, fetched = shard
    seen = []
    with open(path, "rb") as held, DescriptorShardReader(held.fileno(), "pt", verify_bytes=lambda *row: seen.append(row)) as reader:
        rows = reader.get_slice("w")
        assert torch.equal(rows[0:1], values["w"][0:1]) and torch.equal(rows[39:40], values["w"][39:40])
        # A verified slice walks the whole tensor: only that binds its bytes to the pinned digest. The first walk
        # hashes one time, as before; the second also keeps the digest of each block.
        assert sum(fetched) == 2 * 2560 and seen == [("w", digest(values["w"]), 2560)] * 2
        del fetched[:], seen[:]
        assert torch.equal(rows[index], values["w"][index])
        flat = torch.arange(640).reshape(40, 16)[index].flatten()
        blocks = int(flat.max()) * 4 // BLOCK - int(flat.min()) * 4 // BLOCK + 1
        # The old path read all 40 blocks again. The verifier gets the verified digest and the bytes that were read.
        assert sum(fetched) == blocks * BLOCK and seen == [("w", digest(values["w"]), blocks * BLOCK)]
        assert torch.equal(reader.get_slice("a")[2:5], values["a"][2:5])  # another tensor has its own walk
        assert seen[-1] == ("a", digest(values["a"]), 32)


def test_an_empty_verified_slice_charges_no_bytes(tmp_path):
    """#6312 item 4: ``[1:, 4:]`` of a ``(1, 4)`` tensor starts past the tensor's end, and the verifier got -16 bytes."""
    path, row = tmp_path / "row.safetensors", torch.arange(4, dtype=torch.float32).reshape(1, 4)
    save_file({"r": row}, path)
    seen = []
    with open(path, "rb") as held, DescriptorShardReader(held.fileno(), "pt", verify_bytes=lambda *got: seen.append(got)) as reader:
        rows = reader.get_slice("r")
        assert torch.equal(rows[0:1], row) and torch.equal(rows[:, 1:3], row[:, 1:3])  # two walks keep the block digests
        del seen[:]
        assert rows[1:, 4:].shape == (0, 0) and seen == [("r", digest(row), 0)]


def test_a_block_that_changed_after_the_verified_walk_is_refused_and_not_delivered(shard):
    path, values, fetched = shard
    seen = []

    def verify(name, found, size):
        seen.append((name, found, size))
        if found != digest(values[name]):
            raise RuntimeError("authenticated source content changed during consumption")

    with open(path, "r+b") as held, DescriptorShardReader(held.fileno(), "pt", verify_bytes=verify) as reader:
        rows = reader.get_slice("w")
        assert torch.equal(rows[0:1], values["w"][0:1]) and torch.equal(rows[1:2], values["w"][1:2])
        start = reader.tensor_span("w")[0]
        held.seek(start + 20 * BLOCK + 3)
        held.write(b"\xff")
        held.flush()
        assert torch.equal(rows[5:9], values["w"][5:9]) and torch.equal(rows[21:40], values["w"][21:40])
        del seen[:]
        with pytest.raises(RuntimeError, match="content changed during consumption"):
            rows[19:22]  # block 20 no longer continues the verified SHA-256 state
        assert len(seen) == 1 and seen[0][1] != digest(values["w"]) and seen[0][2] == 2 * BLOCK
        # A whole-tensor walk of the changed file has another digest, so a new reader refuses it at its first slice.
        with DescriptorShardReader(held.fileno(), "pt", verify_bytes=verify) as fresh:
            with pytest.raises(RuntimeError, match="content changed during consumption"):
                fresh.get_slice("w")[0:1]
        # A verifier that only records does not turn the refusal into a delivery.
        with DescriptorShardReader(held.fileno(), "pt", verify_bytes=lambda *row: None) as lax:
            held.seek(start + 20 * BLOCK + 3)
            held.write(b"\x00")
            held.flush()
            assert torch.equal(lax.get_slice("w")[0:1], values["w"][0:1]) and torch.equal(lax.get_slice("w")[1:2], values["w"][1:2])
            held.seek(start + 20 * BLOCK + 3)
            held.write(b"\xff")
            held.flush()
            with pytest.raises(RuntimeError, match="changed after its verified read"):
                lax.get_slice("w")[20:21]


def test_an_unverified_indexed_slice_reads_only_the_span_of_its_rows(shard):
    path, values, fetched = shard
    with open(path, "rb") as held, DescriptorShardReader(held.fileno(), "pt") as reader:
        assert torch.equal(reader.get_slice("w")[[10, 12]], values["w"][[10, 12]])
        assert sum(fetched) == 3 * BLOCK  # rows 10 to 12, not all 40
        del fetched[:]
        assert torch.equal(reader.get_slice("w")[7:9], values["w"][7:9]) and fetched == [2 * BLOCK]  # contiguous: one read


def test_the_engine_hashes_the_bytes_that_it_delivers(shard):
    """The real pq-io-rs pass: its digest is of the bytes in the buffer, so a changed shard never verifies."""
    if io_rs.library() is None:
        pytest.skip("pq-io-rs is not configured; the engine pass is not exercised")
    path, values, fetched = shard
    seen = []
    with open(path, "r+b") as held, DescriptorShardReader(held.fileno(), "pt", verify_bytes=lambda *row: seen.append(row)) as reader:
        assert torch.equal(reader.get_tensor("w"), values["w"])
        assert seen == [("w", digest(values["w"]), 2560)] and fetched == []
        held.seek(reader.tensor_span("w")[0] + 1000)
        held.write(b"\xff")
        held.flush()
        changed = reader.get_tensor("w")
        assert seen[1] == ("w", digest(changed), 2560) and seen[1][1] != seen[0][1] and not torch.equal(changed, values["w"])
