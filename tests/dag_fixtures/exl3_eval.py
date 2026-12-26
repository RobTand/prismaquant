"""Extracted fixtures from tests/test_exl3_eval.py (auto-split to avoid test-to-test imports)."""

from contextlib import nullcontext
from math import log
from types import SimpleNamespace as NS
import pytest
import torch
from safetensors.torch import save_file
from prismaquant import pact_campaign_gold as gold
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, file_sha256hex
from prismaquant.pqx_spec import MUL1_MULTIPLIER


LAYER = "model.layers.0.mlp.gate_proj"


SOURCE = "1" * 64


SNAP = dict(model_sha="2" * 64, weight_content_sha256="3" * 64)


def pin(path):
    return dict(path=path.name, sha256=file_sha256hex(path))


def gate(root):
    ids = torch.arange(2)[:, None].repeat(1, 18)
    flags = torch.zeros_like(ids, dtype=torch.bool)
    flags[0, 17] = flags[1, 2] = flags[1, 4] = True
    path = root / "ids.safetensors"
    save_file(dict(input_ids=ids, completion_mask=flags), path)
    windows = []
    for i, tokens in enumerate(ids.tolist()):
        name = f"window-{i}.npy"
        probe = NS(rank=0, hidden=torch.zeros(18, 2, dtype=torch.bfloat16), score_logits=lambda x: (x, None))
        value = gold.score_window(probe, tokens, root / name, None, completion_mask=flags[i])
        windows.append(dict(value["window"], path=name))
    index = root / "teacher_logits.json"
    index.write_bytes(codec.encoded(dict(schema=gold.LOGIT_SCHEMA, windows=windows, gate_ids_sha256=pin(path)["sha256"],
                                         model_sha256=SOURCE, scope_digest="4" * 64, shape=[2, 17, 2],
                                         stored_dtype="bfloat16", vocab_size=2)))
    return dict(gate_ids=pin(path), teacher_logits=pin(index))


def encoded(rate):
    return dict(suh=torch.ones(128, dtype=torch.half), svh=torch.ones(128, dtype=torch.half),
                trellis=torch.zeros(8, 8, 16 * rate, dtype=torch.int16),
                mul1=torch.tensor(MUL1_MULTIPLIER, dtype=torch.uint32).view(torch.int32))


class Collection:
    def __init__(self, directory):
        self.file_headers, self.handles, self.tensor_file_map, self.tensor_files = {}, {}, {}, []
        self.arena_enable, self.closed = True, False

    def get_tensor_size(self, name):
        b, e = self.file_headers[self.tensor_file_map[name]][name]["data_offsets"]
        return e - b

    def close(self):
        self.closed = True

    def find_stc(self, name):
        return self


class Variant:
    def __init__(self, main):
        self.main, self.stcs = main, []

    def add_stc(self, filters, collection):
        self.stcs.append((filters, None, collection))

    def find_stc(self, name):
        (filters, _, overlay), = self.stcs
        return overlay if any(name.startswith(p[:-1]) for p in filters) else self.main

    def get_tensor_size(self, name):
        return self.find_stc(name).get_tensor_size(name)

    def close(self):
        self.main.close()
        self.stcs[0][2].close()


class GatedResidual:
    def get_tensors(self):
        raise AssertionError("released")


class Gather:
    def get_tensors(self):
        raise NotImplementedError


class Fake:
    def __init__(self, tmp):
        self.cache = NS(cache={}, gen=0)

        def drop_all():
            self.cache.cache.clear()
            self.cache.gen += 1

        self.cache.drop_all = drop_all
        self.allocs = {1: (256, 512)}
        self.main = Collection(tmp)
        dtypes = {torch.int16: "I16", torch.int32: "I32", torch.half: "F16"}
        for name, rate in ((LAYER, 2), ("lm_head", 6)):
            self.main.file_headers[name] = {}
            for suffix, t in encoded(rate).items():
                key = name + "." + suffix
                self.main.tensor_file_map[key] = name
                self.main.file_headers[name][key] = dict(data_offsets=[0, t.nbytes], shape=list(t.shape), dtype=dtypes[t.dtype])
        self.cfg = NS(stc=self.main)
        self.rt = NS(config=lambda _: self.cfg, model=lambda cfg: self, cuda=self, cache=self.cache, version="1.7.4",
                     extension_sha256="6" * 64, expandable_segments=True, allocator_conf="",
                     collection=Collection, variant=Variant, prefill=0,
                     snapshot=lambda *a, **kw: nullcontext(dict(SNAP, check_unchanged=lambda: [])))
        self.extra, self.unloaded = False, False

    def synchronize(self, device):
        assert device == 0

    def memory_allocated(self, device):
        return sum(n for _, n in self.allocs.values())

    def memory_snapshot(self):
        blocks = [dict(address=k, requested_size=n, size=b, state="active_allocated") for k, (n, b) in self.allocs.items()]
        return [dict(device=0, blocks=blocks + [dict(state="inactive")]), dict(device=1, blocks=blocks)]

    def allocate(self, n, b=None):
        ptr = len(self.allocs) + 1
        self.allocs[ptr] = n, b or n
        return NS(is_cuda=True, untyped_storage=lambda: NS(data_ptr=lambda: ptr, nbytes=lambda: n))

    def load(self, **kwargs):
        assert kwargs == dict(device="cuda:0", max_output_size=2048, max_output_factor=5)
        slab = self.allocate(128 << 20)
        self.weight = NS(get_tensors=lambda: {"a": slab, "b": slab})
        self.released = GatedResidual()
        self.released.rope = self.allocate(256, 512)
        self.gather = Gather()
        self.gather.table = self.allocate(512)
        for i, n in enumerate((327680, 1245184, 622592, 622592, 10240, 16384, 38912, 5120)):
            self.cache.cache[i] = (36, self.allocate(n))
        self.cache.cache[8] = (1, self.released.rope)
        self.cache.drop_all()
        if self.extra:
            self.allocate(16, 512)

    def __iter__(self):
        return iter((self.weight, self.released, self.gather))

    def forward(self, ids, params):
        assert ids.shape == (1, 18) and params == {"attn_mode": "flash_attn_nc"}
        out = torch.zeros(1, 18, 2, dtype=torch.float64)
        if ids[0, 0] == 0:
            out[0, 0, 0], out[0, 16, 0] = log(9), log(3)
        else:
            out[0, 1, 0] = log(7)
        return out

    def unload(self):
        self.unloaded = True


@pytest.fixture
def arm(tmp_path):
    fake = Fake(tmp_path)
    return dict(directory=tmp_path, base=tmp_path, spec=gate(tmp_path), backend=fake.rt,
                scope=NS(checkpoint_sha256=SOURCE, digest=lambda: "4" * 64), git_commit="5" * 40,
                plan=dict(assignment={LAYER: 2}, head_bits=6, bytes=dict(whole_model_tensor_bytes=17416)))
