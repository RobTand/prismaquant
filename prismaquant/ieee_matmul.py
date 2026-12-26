"""IEEE FP32 matmul precision for one scope. A leaf with no PrismaQuant import."""
from collections.abc import Iterator
from contextlib import contextmanager
from threading import Lock

import torch


_IEEE_LOCK, _ieee_users, _ieee_held = Lock(), 0, None


@contextmanager
def ieee_matmul_ctx():
    """Save the process settings on first entry. Only the last user restores them."""
    global _ieee_users, _ieee_held
    with _IEEE_LOCK:
        if not _ieee_users:
            held = _set_ieee()
            held.__enter__()
            _ieee_held = held
        _ieee_users += 1
    try:
        yield
        if any(b.matmul.fp32_precision != "ieee" for b in (torch.backends.cuda, torch.backends.mkldnn)):
            raise RuntimeError("the FP32 matmul precision changed inside an IEEE scope")
    finally:
        with _IEEE_LOCK:
            _ieee_users -= 1
            if not _ieee_users:
                _ieee_held.__exit__(None, None, None)


@contextmanager
def _set_ieee() -> Iterator[None]:
    """Keep the FP32 Hadamard factors at IEEE precision. Restore state even on failure."""
    backends = torch.backends.cuda.matmul, torch.backends.mkldnn.matmul
    old = [backend.fp32_precision for backend in backends]
    try:
        for backend in backends:
            backend.fp32_precision = "ieee"
        yield
    finally:
        try:
            backends[0].fp32_precision = old[0]
        finally:
            backends[1].fp32_precision = old[1]
