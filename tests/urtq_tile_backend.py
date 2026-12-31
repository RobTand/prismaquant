"""CPU substitute for the URTQ1 search and pack extension ABI."""
import numpy as np
import torch

from prismaquant import urtq_spec


def _pack(windows, k2):
    """Append the low new bits of each window, most significant first; U32 words read from bit 31."""
    end = np.arange(1, 257) * k2 // 2
    width = np.diff(end, prepend=0)
    w = windows.astype(np.uint16).astype(np.int64)
    slot = np.repeat(np.arange(256), width)
    bits = (w[..., slot] >> (end[slot] - 1 - np.arange(end[-1]))) & 1
    return np.packbits(bits.astype(np.uint8), axis=-1).copy().view(">u4").astype("<u4").view("<i2")


def _disjoint(*tensors):
    spans = sorted((t.data_ptr(), t.data_ptr() + t.numel() * t.element_size()) for t in tensors if t.numel())
    return all(a_end <= b_start for (_, a_end), (b_start, _) in zip(spans, spans[1:]))


class TileBackend:
    """Enforces the C++ ABI checks of ``urtq_encode_host.cu``: dtypes, 2-D shapes, contiguity, workspace size and disjoint
    outputs. ``bits`` is the violation that its kernels report in the status word."""
    WORK_PER_TILE = 256 * 4

    def __init__(self, bits=0):
        self.bits, self.launches, self.gains, self.precisions = bits, [], [], set()

    def urtq_codeword_table(self, device):
        return torch.from_numpy(urtq_spec.codeword_table().copy())

    def urtq_trellis_search_workspace_bytes(self, tiles, k2):
        return tiles * self.WORK_PER_TILE

    def urtq_trellis_search(self, x, gain, k2, codes, values, work, *, prev=None, cut=0, affine=False, status=None):
        t = x.shape[0]
        for tensor, dtype in ((x, torch.float32), (gain, torch.float16), (codes, torch.int16), (values, torch.float32)):
            assert tensor.dtype == dtype and tensor.shape == (t, 256) and tensor.is_contiguous()
        assert work.dtype == torch.uint8 and work.ndim == 1 and work.is_contiguous()
        assert work.numel() >= self.urtq_trellis_search_workspace_bytes(t, k2) and status.dtype == torch.int32
        assert _disjoint(x, gain, codes, values, work, status) and prev is None and cut == 0 and torch.isfinite(x).all()
        self.launches.append(t)
        self.gains.append(gain.clone())
        self.precisions.add(torch.backends.mkldnn.matmul.fp32_precision)
        seed = x.mul(1024).round().to(torch.int64).sum(1) & 0x7FFF
        base = torch.arange(8 * k2, dtype=torch.int64)[None, :]
        stream = (((seed[:, None] * 1315423911 + base * 2654435761) & 0xFFFF) - 32768).to(torch.int16)
        windows = urtq_spec.urtq_windows(stream[:, None, :], k2 // 2 if k2 % 2 == 0 else k2 / 2).reshape(t, 256)
        codes.copy_(windows.to(torch.int16))
        values.copy_(urtq_spec.codeword_values(windows).float())
        status |= self.bits

    def urtq_pack(self, windows, k2, out, *, status=None):
        t = windows.shape[0]
        assert windows.dtype == out.dtype == torch.int16 and windows.shape == (t, 256) and out.shape == (t, 8 * k2)
        assert windows.is_contiguous() and out.is_contiguous() and _disjoint(windows, out)
        out.copy_(torch.from_numpy(_pack(windows.numpy().view(np.uint16), k2).copy()))
