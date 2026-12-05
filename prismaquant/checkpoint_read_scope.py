"""Route source reads to the checkpoint held by the caller."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import os
from pathlib import Path


_checkpoint_reader = ContextVar("checkpoint_reader", default=None)


@contextmanager
def use_checkpoint_reader(owner):
    token = _checkpoint_reader.set(owner)
    try:
        yield owner
    finally:
        _checkpoint_reader.reset(token)


def bound_checkpoint_for(path):
    owner = _checkpoint_reader.get()
    return owner if owner is not None and Path(os.path.abspath(path)).parent in owner.roots else None


def require_single_checkpoint_config(config):
    if "configuration_files" in config:
        raise RuntimeError("Versioned configuration files are unsupported (configuration_files)")


def open_checkpoint_shard(path, **kwargs):
    from safetensors import safe_open

    owner = bound_checkpoint_for(path)
    return safe_open(path, **kwargs) if owner is None else owner.safe_open(safe_open, path, **kwargs)
