"""Read verified checkpoint metadata and tensor ranges from held files."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from pathlib import Path
import os
import stat

from .checkpoint_read_scope import require_single_checkpoint_config, use_checkpoint_reader
from .contract_checks import checkpoint_index_json
from .digests import bytes_sha256hex, file_digest_sha256hex
from .file_identity import file_stat_signature
from .safetensors_header import read_descriptor_header


class BoundCheckpoint:
    """Keep each authenticated shard open for the entire read transaction."""

    def __init__(self, root, checkpoint, resources):
        from .mapped_weights import DescriptorShardReader

        self.root = Path(os.path.abspath(root))
        self.resolved_root = self.root.resolve()
        self.roots = {self.root, self.resolved_root}
        self.metadata = {}
        self._files = {}
        self._readers = {}
        for row in checkpoint["metadata"]:
            path = self.root / row["name"]
            with self._open(path) as stream:
                raw = stream.read(row["size"] + 1)
            self._require_bytes(path, row, len(raw), bytes_sha256hex(raw))
            self.metadata[row["name"]] = raw
        if "config.json" in self.metadata:
            require_single_checkpoint_config(self.read_json(self.root / "config.json"))
        for row in checkpoint["shards"]:
            path = self.root / row["name"]
            stream = resources.enter_context(self._open(path))
            info = os.fstat(stream.fileno())
            digest = file_digest_sha256hex(stream, max_bytes=row["size"])
            self._require_bytes(path, row, info.st_size, digest)
            self._files[path.name] = stream, info
            self._readers[row["name"]] = resources.enter_context(
                DescriptorShardReader(stream.fileno(), framework="pt"))

        raw = self.metadata.get("model.safetensors.index.json")
        self.weight_map = (checkpoint_index_json(raw)["weight_map"] if raw is not None
                           else dict.fromkeys(self._readers["model.safetensors"].keys(), "model.safetensors"))
        by_shard = {}
        for key, shard in self.weight_map.items():
            by_shard.setdefault(shard, set()).add(key)
        if by_shard.keys() != self._readers.keys():
            raise ValueError("Checkpoint index and verified shard roster differ")
        for name, owned in by_shard.items():
            actual = set(self._readers[name].keys())
            if actual != owned:
                raise ValueError(
                    f"{name}: checkpoint shard ownership mismatch. "
                    f"Missing keys: {sorted(owned - actual)[:8]}. "
                    f"Unowned keys: {sorted(actual - owned)[:8]}.")
        self.require_unchanged()

    @staticmethod
    @contextmanager
    def _open(path):
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError(f"Checkpoint entry is not a regular file: {path}")
            stream = os.fdopen(fd, "rb")
        except BaseException:
            os.close(fd)
            raise
        with stream:
            yield stream

    @staticmethod
    def _require_bytes(path, row, size, digest):
        if size != row["size"] or digest != row["sha256"]:
            raise ValueError(f"Checkpoint source bytes differ from the binding: {path}")

    def require_unchanged(self):
        for name in self._files:
            self._require_unchanged(name)

    def _require_unchanged(self, name):
        stream, before = self._files[name]
        if file_stat_signature(os.fstat(stream.fileno())) != file_stat_signature(before):
            raise ValueError(f"Checkpoint source changed during load: {self.root / name}")

    def file_stat(self, path):
        return self._files[Path(path).name][1]

    @contextmanager
    def authenticated_fd(self, path):
        name = Path(path).name
        yield self._files[name][0].fileno()
        self._require_unchanged(name)

    @contextmanager
    def safe_open(self, _factory, path, *, framework, device="cpu"):
        if framework not in ("pt", "pytorch"):
            raise ValueError("Bound checkpoint reads require PyTorch")
        name = Path(path).name
        yield self._readers[name].on_device(device)
        self._require_unchanged(name)

    def read_header(self, path, *, loads):
        with self.authenticated_fd(path) as fd:
            return read_descriptor_header(fd, loads=loads)

    def read_json(self, path):
        return checkpoint_index_json(self.metadata[Path(path).name])

    def state_dict(self, weight_map):
        return {key: self._readers[shard].get_slice(key) for key, shard in weight_map.items()}


@contextmanager
def open_bound_checkpoint(root, checkpoint):
    with ExitStack() as resources:
        owner = BoundCheckpoint(root, checkpoint, resources)
        with use_checkpoint_reader(owner):
            yield owner
