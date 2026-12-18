"""CPU only. One worker and one child use at most 1 GiB. The model and CUDA allocator are fakes."""
from contextlib import nullcontext
from dataclasses import asdict
from math import cosh, log
import subprocess
import sys
from types import SimpleNamespace as NS

import pytest
import torch
from safetensors.torch import save_file

from prismaquant import exl3_eval as ev, pact_campaign_gold as gold
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, file_sha256hex
from prismaquant.exl3_cache import CacheKey, Exl3Cache
from prismaquant.exl3_spec import MUL1_MULTIPLIER, exl3_linear_bytes
from prismaquant.shipcard_slots import _replay_byte_match, parse_uniform_control_block, ship_slot

LAYER = "model.layers.0.mlp.gate_proj"
SOURCE = "1" * 64
SNAP = dict(model_sha="2" * 64, weight_content_sha256="3" * 64)


def test_stdlib_import():
    subprocess.run([sys.executable, "-S", "-c", """
import sys
sys.modules['torch'] = sys.modules['exllamav3'] = sys.modules['tessera'] = None
before = set(sys.modules)
import prismaquant.exl3_eval
for name in sys.modules.keys() - before:
    assert name in {'prismaquant', 'prismaquant.exl3_eval'} or name.partition('.')[0] in sys.stdlib_module_names, name
"""], check=True)


def test_dense_retained_cache():
    assert ev.dense_retained_cache_bytes(2560, 9728, 4096) == 2_888_704
    assert ev.dense_retained_cache_bytes(1024, 3072, 2048) == 944_128
    for dims in ((True, 2, 3), (1, 0, 3), (1, 2, -1), (1, 2.0, 3)):
        with pytest.raises(ValueError):
            ev.dense_retained_cache_bytes(*dims)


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


def card(e, path, snapshot=SNAP, digest=None):
    path = path / "evidence.json" if path.is_dir() else path
    path.write_bytes(codec.encoded(e))
    return ev.validate_shipcard(path, snapshot=snapshot, expected_sha256=digest or codec.sha256(e), model_dir=e["model"])


def test_stage4(arm, tmp_path):
    e = ev.exl3_eval(**arm)
    r, m = e["resident_reconciliation"], e["metrics"]
    assert r["ok"] and r["unexplained_cuda_bytes"] == 0 and r["weight_cuda_bytes"] == 128 << 20
    assert r["cache_cuda_bytes"] == 2888704 and r["aux_cuda_bytes"] == 768
    assert len(r["cache_storage_bytes"]) == 8 and r["unique_cuda_storages"] == 11
    assert r["get_tensors_refused_modules"] == {"GatedResidual": 1, "Gather": 1} and r["allocator_padding_bytes"] == 256
    assert m["completion_tokens_per_sample"] == [1, 2]
    a, b, prompt = [log(cosh(log(n) / 2)) for n in (3, 7, 9)]
    assert m["kl_mean"] == pytest.approx((a + b) / 3, abs=1e-14)
    assert m["kl_max"] == pytest.approx(max(a, b / 2), abs=1e-14)
    assert m["all_token_kl_mean"] == pytest.approx((a + b + prompt) / 34, abs=1e-14)
    result = card(e, tmp_path / "evidence.json")
    assert result["tool"] == "exl3_eval" and e["schema"] == "exl3.serve_evidence.v1"
    assert result["evidence_sha256"] == file_sha256hex(tmp_path / "evidence.json")
    assert result["metrics"]["kl_mean"] == m["all_token_kl_mean"] and result["metrics"]["n_positions"] == 34
    assert not ship_slot("gold.kl").replay(result, checkpoint_snapshot=SNAP)
    assert not any(k == "exllamav3" or k.startswith("exllamav3.") for k in sys.modules)


def test_reused_process_cache_gen_refused(arm):
    ev.exl3_eval(**arm)
    assert arm["backend"].cache.gen == 1
    with pytest.raises(ValueError, match="fresh EXL3 process"):
        ev.exl3_eval(**arm)


def test_allocator_identity_and_fingerprint(arm):
    cuda_torch = NS(version=NS(hip=None))
    hip_torch = NS(version=NS(hip="7.0"))
    assert ev._allocator_identity(cuda_torch, {}, platform="linux") == (True, "")
    assert ev._allocator_identity(cuda_torch, {"EXL3_EXPANDABLE_SEGMENTS": "0"}, platform="linux") == (
        False, "EXL3_EXPANDABLE_SEGMENTS=0")
    assert ev._allocator_identity(cuda_torch, {"PYTORCH_CUDA_ALLOC_CONF": ""}, platform="linux") == (
        False, "PYTORCH_CUDA_ALLOC_CONF=")
    assert ev._allocator_identity(
        cuda_torch, {"PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:512,expandable_segments:True"}, platform="linux"
    ) == (True, "PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512,expandable_segments:True")
    assert ev._allocator_identity(hip_torch, {}, platform="linux") == (False, "")
    assert ev._allocator_identity(hip_torch, {"EXL3_EXPANDABLE_SEGMENTS": "1"}, platform="linux") == (
        True, "EXL3_EXPANDABLE_SEGMENTS=1")
    assert ev._allocator_identity(
        hip_torch, {"EXL3_EXPANDABLE_SEGMENTS": "1", "PYTORCH_HIP_ALLOC_CONF": "expandable_segments:False"},
        platform="linux") == (False, "EXL3_EXPANDABLE_SEGMENTS=1;PYTORCH_HIP_ALLOC_CONF=expandable_segments:False")
    assert ev._allocator_identity(cuda_torch, {}, platform="win32") == (False, "")
    base = ev.exl3_eval(**arm)
    for field, value in (("expandable_segments", False), ("allocator_conf", "PYTORCH_CUDA_ALLOC_CONF="),
                         ("extension_sha256", "7" * 64)):
        arm["backend"].cache.gen = 0
        setattr(arm["backend"], field, value)
        assert ev.exl3_eval(**arm)["serve_fingerprint"] != base["serve_fingerprint"]


def test_overlay_indexes_second_pool(arm, tmp_path):
    drive0, drive1 = tmp_path / "drive0", tmp_path / "drive1"
    drive0.mkdir()
    key = CacheKey(LAYER, 2, "mul1", SOURCE, "cal", "1.7.4", 0.05, 1, "auto", "ieee_fp32")
    pin = Exl3Cache(drive1).put_tensors(key, encoded(2))
    runtime = arm["backend"]
    cfg = runtime.config(None)
    ev._overlay(cfg, runtime, [drive0, drive1], {LAYER: dict(cache_key=key, size=pin["size"])}, SOURCE)
    name = LAYER + ".trellis"
    selected = cfg.stc.find_stc(name)
    path = str(drive1.resolve() / key.path)
    assert selected.tensor_file_map[name] == path and list(selected.file_headers) == [path]
    assert selected.file_headers[path][name]["shape"] == [8, 8, 32]


@pytest.mark.parametrize("tied", [False, True])
def test_pool(arm, tmp_path, tied):
    pool = tmp_path / "pool"
    allocation = arm["plan"]["allocation"] = {}
    rates = arm["plan"]["assignment"] | ({"lm_head": 6} if tied else {})
    for leaf, rate in rates.items():
        key = CacheKey(leaf, rate, "mul1", SOURCE, "cal", "1.7.4", 0.05, 1, "auto", "ieee_fp32")
        path = pool / key.path
        path.parent.mkdir(parents=True)
        save_file(encoded(rate), path, metadata=Exl3Cache.metadata(key))
        allocation[leaf] = dict(cache_key=key if leaf == LAYER else asdict(key), size=path.stat().st_size)
    cfg = arm["backend"].config(None)
    main, cfg.tie_word_embeddings = cfg.stc, tied
    main.tensor_file_map = {k: v for k, v in main.tensor_file_map.items() if not tied and v == "lm_head"}
    main.tensor_file_map[LAYER + ".weight"] = "replaced"
    e = ev.exl3_eval(**arm, pool=pool)
    selected = cfg.stc.find_stc(LAYER + ".trellis")
    assert cfg.stc.find_stc("lm_head.trellis") is (selected if tied else main) and cfg.tie_word_embeddings is False
    path = pool / allocation[LAYER]["cache_key"].path
    assert selected.tensor_file_map[LAYER + ".trellis"] == str(path)
    assert selected.file_headers[str(path)]["_header_offset"] == 8 + int.from_bytes(path.read_bytes()[:8], "little")
    assert e["resident_reconciliation"]["ok"] and main.closed and selected.closed
    with pytest.raises(ValueError):
        card(e, tmp_path)
    cfg.stc = main
    allocation[LAYER]["size"] += 1
    with pytest.raises(ValueError, match="pinned size"):
        ev.exl3_eval(**arm, pool=pool)


@pytest.mark.parametrize("name", ["gate_up_proj", "gate_proj_scale", "gate_up_proj_scale_inv",
                                  "gate_proj_blocks", "gate_proj_amax", "gate_up_proj_outer_scale_denominator"])
def test_packed_source_needs_compilation(arm, tmp_path, name):
    prefix = "model.layers.0.mlp.experts."
    arm["backend"].config(None).stc.tensor_file_map[prefix + name] = "packed"
    arm["plan"]["allocation"] = {prefix + "0.gate_proj": {}}
    with pytest.raises(ValueError, match="packed MoE.*compile the checkpoint first"):
        ev.exl3_eval(**arm, pool=tmp_path)


def test_extended_tensor(arm):
    arm["backend"].config(None).stc.tensor_file_map["other.ext.trellis"] = "extra"
    with pytest.raises(ValueError, match=r"strict EXL3 eval refuses \.ext\.trellis"):
        ev.exl3_eval(**arm)


def test_failed_load_restores_cache(arm):
    fake = arm["backend"].model(None)
    drop = fake.cache.drop_all

    def fail(**kwargs):
        assert kwargs == dict(device="cuda:0", max_output_size=64, max_output_factor=2)
        fake.cache.cache[0] = (1, fake.allocate(512))
        raise RuntimeError("load failed")

    fake.load = fail
    with pytest.raises(RuntimeError, match="load failed"):
        ev.exl3_eval(**arm, max_output_size=64, max_output_factor=2)
    assert fake.cache.drop_all is drop and not fake.cache.cache and fake.unloaded and fake.main.closed


def test_other_device_cannot_own_local_block(arm):
    fake = arm["backend"].model(None)
    load = fake.load

    def load_with_alias(**kwargs):
        load(**kwargs)
        fake.gather.table.device = NS(index=1)

    fake.load = load_with_alias
    r = ev.exl3_eval(**arm)["resident_reconciliation"]
    assert not r["ok"] and r["unowned_blocks"] == 1 and r["unexplained_cuda_bytes"] == 512
    assert r["aux_cuda_bytes"] == 256


@pytest.mark.parametrize("address,block,reason", [(1, (128, 512), "pre-existing"), (3, (255, 512), "storage"),
                                                   (3, (256, 256), "storage")])
def test_invalid_allocator_snapshot(arm, address, block, reason):
    fake = arm["backend"].model(None)
    load = fake.load

    def change_block(**kwargs):
        load(**kwargs)
        fake.allocs[address] = block

    fake.load = change_block
    with pytest.raises(ValueError, match=reason):
        ev.exl3_eval(**arm)


def test_unowned_allocation(arm, tmp_path):
    fake = arm["backend"].model(None)
    fake.extra = True
    e = ev.exl3_eval(**arm)
    r = e["resident_reconciliation"]
    assert not r["ok"] and r["unowned_blocks"] == 1 and r["unexplained_cuda_bytes"] == 512
    r["ok"] = True
    with pytest.raises(ValueError):
        card(e, tmp_path)


def test_corruption(arm, tmp_path):
    e = ev.exl3_eval(**arm)
    with pytest.raises(ValueError):
        card(e, tmp_path, snapshot=dict(SNAP, weight_content_sha256="f" * 64))
    with pytest.raises(ValueError):
        card(dict(e, schema="unrecognized"), tmp_path)
    with pytest.raises(ValueError):
        card(dict(e, load_arena=0), tmp_path, digest=codec.sha256(e))
    with pytest.raises(ValueError):
        card(dict(e, int8_prefill=1), tmp_path)
    with pytest.raises(ValueError, match="wrong EXL3 evidence"):
        card(dict(e, git_commit="7" * 40), tmp_path)
    with pytest.raises(ValueError):
        card(dict(e, metrics=dict(e["metrics"], kl_max=-1)), tmp_path)


def test_bad_teacher(arm, tmp_path):
    path = tmp_path / "window-0.npy"
    raw = path.read_bytes()
    path.write_bytes(raw[:-1] + b"\x01")
    with pytest.raises(ValueError, match="digest"):
        ev.exl3_eval(**arm)
    fake = arm["backend"].model(None)
    assert fake.main.closed and fake.unloaded and not fake.cache.cache


def test_gate_and_control(arm):
    e = ev.exl3_eval(**arm)
    control = dict(e, weight_content_sha256="a" * 64)
    block = ev.uniform_control(e, control)
    nested, match, error = parse_uniform_control_block(block)
    assert not error and nested["q256"] == 512 and match["varying_params"] == 16384
    assert _replay_byte_match("uniform_control", match) == ([], True)
    assert "matched_within_0p1pct" not in block
    assert block["bytes_ok"] and block["verdict"]["candidate"] == e["metrics"]["all_token_kl_mean"]
    assert not block["verdict"]["beat_control"] and block["verdict"]["candidate_over_control"] == 1
    bigger = dict(control, assignment={LAYER: 3}, body_bytes=e["body_bytes"] + 2048)
    unmatched = ev.uniform_control(e, bigger)
    assert unmatched["bytes_ok"] and not unmatched["control"]["match"]["byte_matched"]
    assert not _replay_byte_match("uniform_control", unmatched["control"]["match"])[1]
    worse_ctrl = dict(control, metrics=dict(control["metrics"], kl_mean=1.0, kl_max=1.5, all_token_kl_mean=1.0,
                                            kl_per_sample=[0.0, 1.5], prompt_kl_mean=1.0))
    big = "model.layers.0.mlp.up_proj"
    big_bytes = exl3_linear_bytes(4096, 4096, 2).disk_bytes
    big_shapes = e["body_shapes"] | {big: [4096, 4096, False]}
    ctrl_body = e["body_bytes"] + big_bytes
    cand_body = ctrl_body + 2048
    ctrl_rec = dict(e["resident_reconciliation"], disk_tensor_bytes=cand_body + 1, predicted_whole_model_bytes=cand_body + 1)
    worse_ctrl = dict(worse_ctrl, assignment={LAYER: 2, big: 2}, body_shapes=big_shapes, body_bytes=ctrl_body,
                      resident_reconciliation=ctrl_rec)
    larger_cand = dict(e, assignment={LAYER: 3, big: 2}, body_shapes=big_shapes, body_bytes=cand_body,
                       resident_reconciliation=ctrl_rec)
    overshoot = ev.uniform_control(larger_cand, worse_ctrl)
    assert overshoot["control"]["match"]["byte_matched"] and not overshoot["bytes_ok"]
    assert overshoot["verdict"]["candidate"] < overshoot["verdict"]["control"] and not overshoot["verdict"]["beat_control"]
    with pytest.raises(ValueError):
        ev.uniform_control(e, e)
    with pytest.raises(ValueError):
        ev.uniform_control(e, dict(control, assignment={LAYER: 2, "x": 3}))
    with pytest.raises(TypeError):
        ev.size_gate(1000, 1000)
    with pytest.raises(ValueError):
        ev.size_gate(1000, 1000, require_match=0)
    with pytest.raises(ValueError):
        ev.size_gate(True, 1, require_match=False)
    assert ev.size_gate(1472627696, 1480082416, require_match=False) == dict(
        delta_bytes=-7454720, bytes_ok=True, matched_within_0p1pct=False)
    assert not ev.size_gate(1252672496, 1252508656, require_match=False)["bytes_ok"]
    assert ev.size_gate(1000, 1000, require_match=False)["bytes_ok"]
    assert ev.size_gate(999, 1000, require_match=True)["matched_within_0p1pct"]
    assert not ev.size_gate(1001, 1000, require_match=False)["bytes_ok"]
    assert not ev.size_gate(998, 1000, require_match=True)["bytes_ok"]
    assert ev.size_gate(998, 1000, require_match=False)["bytes_ok"]


def test_real_pin(arm, tmp_path):
    path = tmp_path / "evidence.json"
    e = ev.exl3_eval(**arm)
    path.write_bytes(codec.encoded(e) + b"\n")
    sha = file_sha256hex(path)
    assert ev.validate_shipcard(path, snapshot=SNAP, expected_sha256=sha, model_dir=tmp_path)["evidence_sha256"] == sha
    path.write_bytes(codec.encoded(e))
    with pytest.raises(ValueError, match="SHA-256"):
        ev.validate_shipcard(path, snapshot=SNAP, expected_sha256=sha, model_dir=tmp_path)


def test_real_checkpoint_binding(arm, tmp_path):
    from prismaquant.shipcard import open_checkpoint_snapshot

    root = tmp_path / "checkpoint"
    root.mkdir()
    (root / "config.json").write_text('{"model_type":"qwen3","tie_word_embeddings":false}')
    payload = {k + "." + s: t for k, rate in ((LAYER, 2), ("lm_head", 6)) for s, t in encoded(rate).items()}
    path = root / "model.safetensors"
    save_file(payload, path)
    arm["directory"], arm["backend"].snapshot = root, open_checkpoint_snapshot
    arm["plan"].pop("head_bits")
    e = ev.exl3_eval(**arm)
    with open_checkpoint_snapshot(root, verify_weight_content=True) as snap:
        assert card(e, tmp_path, snapshot=snap)["model_sha"] == snap["model_sha"]
    payload[LAYER + ".suh"][0] *= -1
    save_file(payload, path)
    with open_checkpoint_snapshot(root, verify_weight_content=True) as snap, pytest.raises(ValueError):
        card(e, tmp_path, snapshot=snap)


def test_mixed_stock_u_is_not_a_uniform_control(arm):
    e = ev.exl3_eval(**arm)
    other = "model.layers.0.mlp.up_proj"
    mixed = dict(e, assignment={LAYER: 2, other: 3}, body_bytes=2 * e["body_bytes"] + 2048,
                 body_shapes=e["body_shapes"] | {other: [128, 128, False]})
    with pytest.raises(ValueError, match="uniform control"):
        ev.uniform_control(mixed, dict(mixed, weight_content_sha256="a" * 64))


@pytest.mark.parametrize("key,value", [("kl_max", 0), ("prompt_token_count", True), ("kl_mean", 0),
                                        ("all_token_kl_mean", 0), ("kl_per_sample", [-1, 1])])
def test_metric_replay(arm, tmp_path, key, value):
    e = ev.exl3_eval(**arm)
    e["metrics"][key] = value
    with pytest.raises(ValueError, match="invalid KL"):
        card(e, tmp_path)


def test_malformed_evidence(arm, tmp_path):
    e = ev.exl3_eval(**arm)
    with pytest.raises(ValueError):
        card(dict(e, body_bytes=e["body_bytes"] - 1), tmp_path)
    r = e["resident_reconciliation"]
    with pytest.raises(ValueError):
        card(dict(e, resident_reconciliation=dict(r, unowned_blocks=False)), tmp_path)
    arm["backend"].cache.gen = 0
    arm["backend"].prefill = 1
    with pytest.raises(ValueError):
        card(ev.exl3_eval(**arm), tmp_path)
    arm["backend"].cache.gen = 0
    arm["backend"].config(None).tie_word_embeddings = True
    with pytest.raises(ValueError, match="tied head"):
        ev.exl3_eval(**arm)


def test_disk_mismatch(arm, tmp_path):
    arm["plan"]["bytes"]["whole_model_tensor_bytes"] += 1
    e = ev.exl3_eval(**arm)
    assert not e["resident_reconciliation"]["ok"]
    with pytest.raises(ValueError):
        card(e, tmp_path)


def test_logical_shapes(arm):
    arm["plan"]["logical_shapes"] = {LAYER: [99, 65]}
    e = ev.exl3_eval(**arm)
    assert e["body_shapes"] == {LAYER: [99, 65, False]} and e["body_bytes"] == 4612
    control = dict(e, weight_content_sha256="a" * 64)
    assert ev.uniform_control(e, control)["control"]["match"]["varying_params"] == 6435
    arm["plan"]["logical_shapes"][LAYER] = [129, 65]
    with pytest.raises(ValueError, match="padded"):
        ev.exl3_eval(**arm)


def test_strict_evidence_types(arm, tmp_path):
    e = ev.exl3_eval(**arm)
    r, m = e["resident_reconciliation"], e["metrics"]
    for field, value in (("git_commit", " "), ("model", ""), ("variant", 0), ("spec_decode_detected", 0),
                         ("load_arena", True), ("expandable_segments", 1), ("allocator_conf", None),
                         ("extension_sha256", "not-hex"), ("int8_prefill", False), ("teacher_dtype", "float16"),
                         ("exllamav3_version", "1.7.5"), ("head_bits", 4.5), ("assignment", {LAYER: 2.0})):
        bad = dict(e, **{field: value})
        bad["serve_fingerprint"] = codec.sha256({k: bad[k] for k in ev.SCOPE})
        with pytest.raises(ValueError):
            ev._validate(bad)
    for shape in ([128, 128], [True, 128, False], [128, 0, False], [128, 128, 0], (128, 128, False)):
        with pytest.raises(ValueError):
            ev._validate(dict(e, body_shapes={LAYER: shape}))
    for bad in (dict(e, metrics=None), dict(e, metrics=dict(m, kl_per_sample=tuple(m["kl_per_sample"]))),
                dict(e, metrics=dict(m, completion_tokens_per_sample=(1, 2))),
                dict(e, resident_reconciliation=dict(r, cache_storage_bytes=tuple(r["cache_storage_bytes"]))),
                dict(e, resident_reconciliation=dict(r, get_tensors_refused_modules=[]))):
        with pytest.raises(ValueError):
            ev._validate(bad)
    with pytest.raises(ValueError):
        card(e, tmp_path, snapshot={})
    del r["weight_cpu_bytes"]
    with pytest.raises(ValueError):
        ev._validate(e)
    with pytest.raises(ValueError):
        card(e, tmp_path)


def test_arena_identity(arm):
    e = ev.exl3_eval(**arm)
    arm["backend"].cache.gen = 0
    arm["backend"].config(None).stc.arena_enable = False
    other = ev.exl3_eval(**arm)
    assert other["load_arena"] == 0 and other["serve_fingerprint"] != e["serve_fingerprint"]
    with pytest.raises(ValueError):
        ev.uniform_control(e, dict(other, weight_content_sha256="b" * 64))


def test_scope_and_version(arm):
    arm["scope"].checkpoint_sha256 = "f" * 64
    with pytest.raises(ValueError, match="wrong held-out teacher"):
        ev.exl3_eval(**arm)
    arm["backend"].version = "1.7.5"
    with pytest.raises(ValueError, match="version mismatch"):
        ev.exl3_eval(**arm)


def test_snapshot_drift(arm):
    arm["backend"].snapshot = lambda *a, **kw: nullcontext(dict(SNAP, check_unchanged=lambda: ["changed"]))
    with pytest.raises(ValueError, match="checkpoint changed"):
        ev.exl3_eval(**arm)


def test_stock_control():
    model = NS(config=object())

    def strategy(*args, half_steps):
        assert args == (model, None, model.config, 3.25, 6, 4, 0) and half_steps
        return {"a": 3, "b": 3.5, "lm_head": 6}, None

    assert ev.stock_u(model, ["a", "b"], 3.25, strategy=strategy) == {"a": 3, "b": 3.5}


def test_bad_rate(arm):
    arm["plan"]["assignment"][LAYER] = 3
    with pytest.raises(ValueError, match="rate"):
        ev.exl3_eval(**arm)
