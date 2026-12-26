"""Ordered maps and small problems for the tests of packages 05, 14 and 15."""
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import gzip
import json
from pathlib import Path
from threading import Barrier, Event

import torch
from torch import nn

from prismaquant import urtq_spec
from prismaquant.digests import bytes_sha256hex
from prismaquant.pact_campaign_roles import format_lane
from prismaquant.pact_release_master import ReleaseMaster
from prismaquant.pact_release_sharing import ReleaseBlock, ReleaseOption


def thread_map(workers, fn, items):
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(fn, items))


def reversed_map(fn, items):
    """Start all items together and make each one end after the item that follows it. Return the results in order."""
    items = list(items)
    if not items:
        return []
    start, ended = Barrier(len(items)), [Event() for _ in items]

    def run(i):
        start.wait(60)
        try:
            return fn(items[i])
        finally:
            assert i + 1 == len(items) or ended[i + 1].wait(60)
            ended[i].set()

    with ThreadPoolExecutor(len(items)) as pool:
        futures = [pool.submit(run, i) for i in range(len(items))]
        return [f.result() for f in futures]


class TileBackend:
    """A stand-in with the ``pqx_ext.encode`` ABI. Each result depends on its own tile alone, as in the real search."""
    WORK_PER_TILE = 1024

    def __init__(self):
        self.precisions = set()

    def urtq_codeword_table(self, device):
        return torch.from_numpy(urtq_spec.codeword_table().copy())

    def urtq_trellis_search_workspace_bytes(self, tiles, k2):
        return tiles * self.WORK_PER_TILE

    def urtq_trellis_search(self, x, gain, k2, codes, values, work, *, status):
        assert x.shape == gain.shape == codes.shape == values.shape and work.numel() >= len(x) * self.WORK_PER_TILE
        self.precisions.add(torch.backends.mkldnn.matmul.fp32_precision)
        seed = (x.mul(1024).round().long() + gain.float().mul(64).round().long()).sum(1) & 0x7FFF
        words = (seed[:, None] * 1315423911 + torch.arange(256)[None] * 2654435761) & 0xFFFF
        codes.copy_((words - 32768).to(torch.int16))
        values.copy_(urtq_spec.codeword_values(words).float())

    def urtq_pack(self, windows, k2, out, *, status):
        out.copy_(windows[:, :8 * k2] * 3 + windows.flip(1)[:, :8 * k2])


def historical_releases():
    """The recorded five-cap Blackwell release problem of 232 blocks."""
    source = json.loads(gzip.decompress(Path("tests/fixtures/pact_v86_blackwell_block_prices.json.gz").read_bytes()))
    blocks, payload = {}, {}
    for name, entries in source["blocks"].items():
        menu = []
        for fmt, size, loss in entries:
            family, _, q = format_lane(fmt)
            key = f"{name}/{fmt}"
            payload[key] = source["wire_bytes"][name][fmt]
            menu.append(ReleaseOption(fmt, ((family, q),), (key,), (size,), Fraction(loss)))
        blocks[name] = ReleaseBlock((tuple(menu),) * 5)
    return ReleaseMaster(blocks, payload, [n * 10**9 for n in (16, 20, 24, 28, 32)], [source["fixed_resident"]] * 5,
                         fixed_payload=source["fixed_source_bytes_total"])


def one_block_schedule(rows):
    """``(schedule, catalog, plan, members)`` of one block from ``(resident bytes, loss, rate, wire bytes)`` rows."""
    options, catalog = [], {}
    for size, loss, rate, wire in rows:
        fmt, digest = f"TESSERA_E4M3_K1_R{rate}", bytes_sha256hex(bytes([rate % 251]) * wire)
        catalog[fmt] = {"w": dict(blob_sha256=digest, source_wire_sha256=digest, blob_bytes=wire)}
        options.append(dict(operators=[dict(module="b")], assignment={"w": fmt}, resident_bytes=[size], wire_bytes=wire, loss=loss))
    return (dict(scope_digest="e" * 64, blocks=[options], fixed_resident=[0], fixed_wire=0), catalog,
            dict(fixed_source_bytes={}), dict(b=["w"]))


class TinyLM(nn.Module):
    """One gated residual step between an embedding and a head."""
    def __init__(self, seed, vocab=24, dim=16):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.embed = nn.Embedding(vocab, dim)
        self.q_proj, self.o_proj = (nn.Linear(dim, dim, bias=False) for _ in range(2))
        self.lm_head = nn.Linear(dim, vocab, bias=False)
        for p in self.parameters():
            p.data.copy_(0.3 * torch.randn(p.shape, generator=gen))
        self.eval().requires_grad_(False)

    def hidden(self, ids):
        x = self.embed(ids)[0, :-1]
        return x + self.o_proj(nn.functional.silu(self.q_proj(x)))


def urtq1_leaf(k, n):
    """The planes of one 4-bit URTQ1 leaf ``p`` with F16 scales."""
    gen = torch.Generator().manual_seed(29)
    return {"p.ext.trellis": torch.randint(-2**15, 2**15, (k // 16, n // 16, 64), generator=gen, dtype=torch.int16),
            "p.urtq1": torch.tensor(urtq_spec.URTQ1_MARKER, dtype=torch.int32),
            "p.su": (torch.rand(k, generator=gen) + .5).half(), "p.sv": (torch.rand(n, generator=gen) + .5).half()}
