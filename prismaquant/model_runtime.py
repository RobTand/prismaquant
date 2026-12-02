"""Explicit numerical model compatibility, initialized by model loaders."""
from __future__ import annotations

import contextlib as _contextlib

from .hf_model_bootstrap import _genuine_initializing, initialize_model_runtime


@_contextlib.contextmanager
def genuine_weight_initialization():
    """Enable weight initialization for models that run without a checkpoint.

    The bootstrap skips weight initialization for checkpoint skeletons.
    Use this context to avoid uninitialized weights in a model without a load:

        with genuine_weight_initialization():
            model = SomeForCausalLM(config)
    """
    initialize_model_runtime()
    token = _genuine_initializing.set(True)
    try:
        yield
    finally:
        _genuine_initializing.reset(token)
