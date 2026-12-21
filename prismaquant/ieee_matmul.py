"""IEEE FP32 matmul precision for one scope. A leaf with no PrismaQuant import."""
from collections.abc import Iterator
from contextlib import contextmanager

import torch


@contextmanager
def ieee_matmul_ctx() -> Iterator[None]:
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
