"""CPU only. One worker and one child use at most 1 GiB. A fake compiler writes the raw shards; the pool, the
release writer (pq-io-rs) and the validator are real."""
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import types
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file, save_file

from prismaquant import pqx_compile as xc, pqx_pool, io_rs
from prismaquant.pqx_cache import PqxCache
from prismaquant.pqx_spec import (ALIGN_4K, COMPAT_EXTENDED, COMPAT_STRICT, MUL1_MULTIPLIER,
                                   MalformedPqxCheckpointError, pqx_ngram_bytes, validate_strict_exllamav3_1_7)

MARK = MUL1_MULTIPLIER - 2**32
Q, DOWN, HEAD, NGRAM = "model.layers.0.self_attn.q_proj", "model.layers.0.mlp.down_proj", "lm_head", "model.ngram"
GATE, UP = "model.layers.0.mlp.experts.0.gate_proj", "model.layers.0.mlp.experts.0.up_proj"
DIMS = {Q: (128, 256), DOWN: (256, 128), HEAD: (128, 64), GATE: (128, 128), UP: (128, 128)}  # in_f, out_f
ROOT = Path(__file__).resolve().parents[1]


def pool_tensors(in_f, out_f, rate, bf16):
    i, o = -(-in_f // 128) * 128, -(-out_f // 128) * 128
    g = torch.Generator().manual_seed(in_f * 7 + out_f)
    scale = torch.bfloat16 if bf16 else torch.float16
    return {"ext.trellis" if bf16 else "trellis": torch.randint(0, 999, (i // 16, o // 16, int(16 * rate)), generator=g,
                                                                dtype=torch.int16),
            "suh": (torch.rand(i, generator=g) + 1).to(scale), "svh": (torch.rand(o, generator=g) + 1).to(scale),
            "mul1": torch.tensor(MARK, dtype=torch.int32)}


def build(tmp, rates, *, tied=False, bf16=(), ple=False):
    """A source checkpoint, a pool holding ``rates`` {leaf: K}, the allocation and arch_info."""
    src, pool = tmp / "src", tmp / "pool"
    src.mkdir()
    leaves = {"model.embed_tokens": dict(kind="embed_tokens", vocab_size=64, hidden_size=128), "model.norm": dict(shape=[128])}
    source = {"model.embed_tokens.weight": torch.ones(64, 128, dtype=torch.float16),
              "model.norm.weight": torch.ones(128, dtype=torch.float16)}
    allocation = {}
    for leaf, rate in rates.items():
        in_f, out_f = DIMS[leaf]
        leaves[leaf] = dict(in_f=in_f, out_f=out_f)
        if leaf != HEAD or not tied:
            source[f"{leaf}.weight"] = torch.zeros(out_f, in_f, dtype=torch.float16)
        fields = dict(quant_format="exl3_ext", scale_dtype="bf16") if leaf in bf16 else {}
        key = pqx_pool.CacheKey(leaf, rate, "mul1", "source", "draw", "1.7.4", 0.025, 7, "auto", "ieee_fp32", **fields)
        PqxCache(pool).put_tensors(key, pool_tensors(in_f, out_f, rate, leaf in bf16))
        allocation[leaf] = {"cache_key": asdict(key)}
    save_file(source, src / "model.safetensors")
    cfg = dict(architectures=["X"], tie_word_embeddings=tied, quantization_config=dict(quant_method="fp8"))
    if tied:
        cfg |= dict(tie_embedding=True, text_config=dict(tie_word_embeddings=True, tie_embedding=True))
    (src / "config.json").write_text(json.dumps(cfg))
    (src / "tokenizer.json").write_text('{"model": "bpe"}')
    if ple:
        rows, shard_rows, dim, heads, layers = 192, 16, 128, 16, 3
        row_words = pqx_ngram_bytes(rows, dim, 2).row_words
        leaves[NGRAM] = dict(kind="ple", rows=rows, dim=dim, heads=heads, layers=layers)
        ring = {f"{NGRAM}.shard_{n}.trellis": torch.full((shard_rows, row_words), n, dtype=torch.int16)
                for n in range(rows // shard_rows)}
        save_file(ring | {f"{NGRAM}.head_bias": torch.zeros(heads, dim, dtype=torch.float16),
                          f"{NGRAM}.head_offsets": torch.zeros(heads, dtype=torch.int64),
                          f"{NGRAM}.head_vocab_sizes": torch.ones(heads, dtype=torch.int64),
                          f"{NGRAM}.layer_multipliers": torch.ones(layers, dtype=torch.int64)}, src / xc.SIDECAR,
                  metadata=dict(format="exl3_ngram_trellis", version="1", codebook="mul1", K="2", rows=str(rows),
                                row_dim=str(dim), shard_rows=str(shard_rows), source="/srv/private/ngram"))
    return src, pool, allocation, dict(expected_leaves=leaves)


class FakeCompiler:
    """Writes what exllamav3 ``compile_model`` writes: shards, an index, a stale config and the tokenizer."""
    version = None

    def __init__(self, shards=1, mutate=None, duplicate=False, extra_files=(), skip_keys=(), copy_sidecar=False):
        self.shards, self.mutate, self.duplicate = shards, mutate, duplicate
        self.extra_files, self.skip_keys, self.copy_sidecar = extra_files, set(skip_keys), copy_sidecar

    def compile(self, args, pool, keys, *, mtp_model, vision_model):
        assert args["model_stc"] is True and args["codebook"] == "mul1" and not mtp_model and not vision_model
        src, out = Path(args["in_dir"]), Path(args["out_dir"])
        tensors = {k: v for k, v in load_file(src / "model.safetensors").items()
                   if k.rpartition(".")[0] not in keys and k not in self.skip_keys}
        for leaf, key in keys.items():
            tensors |= {f"{leaf}.{n}": t for n, t in PqxCache(pool).load_tensors(key)[0].items()}
        if self.mutate:
            self.mutate(tensors)
        names = sorted(tensors)
        chunks = [names[i::self.shards] for i in range(self.shards)]
        if self.duplicate:
            chunks[1].append(chunks[0][0])
        files = ["model.safetensors"] if self.shards == 1 else [
            f"model-{i:05}-of-{self.shards:05}.safetensors" for i in range(1, self.shards + 1)]
        for file, chunk in zip(files, chunks):
            save_file({k: tensors[k] for k in chunk}, out / file)
        if self.shards > 1:
            (out / xc.INDEX).write_text(json.dumps(dict(metadata=dict(total_size=0), weight_map={
                k: f for f, chunk in zip(files, chunks) for k in chunk})))
        (out / "config.json").write_text(json.dumps(dict(quantization_config=dict(original_quantization_config={}))))
        for name in (("tokenizer.json", xc.SIDECAR) if self.copy_sidecar else ("tokenizer.json",)):
            if (src / name).exists():
                shutil.copy(src / name, out / name)
        for name in self.extra_files:
            (out / name).write_bytes(b"x")


def compile_to(tmp, rates, backend=None, **kwargs):
    build_kwargs = {k: kwargs.pop(k) for k in ("tied", "bf16", "ple") if k in kwargs}
    src, pool, allocation, arch = build(tmp, rates, **build_kwargs)
    return xc.compile_checkpoint(src, pool, allocation, tmp / "out", arch_info=arch,
                                 backend=backend or FakeCompiler(), **kwargs), arch


def physical(out, arch):
    headers, markers, _, _ = xc.read_checkpoint_headers(out)
    index = json.loads((out / xc.INDEX).read_text()) if (out / xc.INDEX).exists() else None
    return headers, markers, dict(arch, index=index, has_separate_lm_head=HEAD in arch["expected_leaves"])


def configs(out):
    return [json.loads((out / name).read_text()) for name in ("config.json", "quantization_config.json")]


def test_compile_reads_second_pool(tmp_path):
    src, drive1, allocation, arch = build(tmp_path, {Q: 2, HEAD: 4})
    drive0, out = tmp_path / "drive0", tmp_path / "out"
    drive0.mkdir()
    receipt = xc.compile_checkpoint(src, [drive0, drive1], allocation, out, arch_info=arch, backend=FakeCompiler())
    assert receipt["compat_profile"] == COMPAT_STRICT and not list(drive0.iterdir())
    compiled = load_file(out / "model.safetensors")
    for name, tensor in pool_tensors(128, 256, 2, False).items():
        assert torch.equal(compiled[f"{Q}.{name}"], tensor)


@pytest.mark.parametrize("shards", [1, 3])
def test_strict_release(tmp_path, shards):
    before = io_rs.calls["write_concat"]
    receipt, arch = compile_to(tmp_path, {Q: 2, DOWN: 3, HEAD: 4}, FakeCompiler(shards))
    out = tmp_path / "out"
    assert io_rs.calls["write_concat"] - before == shards
    assert receipt["compat_profile"] == COMPAT_STRICT and receipt["must_understand"] == [] == receipt["strict_violations"]
    cfg, qcfg = configs(out)
    summary = {k: v for k, v in qcfg.items() if k != "tensor_storage"}
    assert cfg["quantization_config"] == summary and "original_quantization_config" not in json.dumps(cfg)
    assert summary["compat_profile"] == COMPAT_STRICT and summary["must_understand"] == [] and summary["head_bits"] == 4
    assert summary["shard_alignment"] == dict(header_align_bytes=4096, tensor_ordering="tiered_desc", pad_tensors=False)
    assert qcfg["tensor_storage"][HEAD]["logical_shape"] == [128, 64] and cfg["tie_word_embeddings"] is False
    assert receipt["bits"] == summary["bits"] == 8 * receipt["quantizable_resident_bytes"] / receipt["quantizable_params"]
    headers, markers, index_arch = physical(out, arch)
    assert validate_strict_exllamav3_1_7(cfg, qcfg, headers, markers, index_arch) == []
    assert (out / xc.INDEX).exists() == (shards > 1)
    if shards > 1:
        assert index_arch["index"]["weight_map"] == {k: f for f, h in headers.items() for k in h["tensors"]}
    for name, shard in headers.items():
        assert (8 + shard["header_len"]) % ALIGN_4K == 0
        sizes = {k: h["data_offsets"][1] - h["data_offsets"][0] for k, h in shard["tensors"].items()}
        order = sorted(sizes, key=lambda k: shard["tensors"][k]["data_offsets"])
        assert order == xc.tiered_tensor_order(sizes)
        tiers, marks = [xc.tier_sort_key(k, sizes[k])[0] for k in order], [k for k in order if k.endswith(".mul1")]
        assert tiers == sorted(tiers) and order[len(order) - len(marks):] == marks
    on_disk = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.name != xc.SUMS}
    assert (out / xc.SUMS).read_text().splitlines() == [f"{d}  {n}" for n, d in sorted(on_disk.items())]
    assert receipt["files"] == {n: dict(sha256=d, bytes=(out / n).stat().st_size) for n, d in on_disk.items()}
    assert receipt["sha256sums_sha256"] == hashlib.sha256((out / xc.SUMS).read_bytes()).hexdigest()
    assert (out / "tokenizer.json").read_text() == '{"model": "bpe"}'
    assert all(not p.stat().st_mode & 0o222 for p in out.iterdir())
    assert sorted(os.listdir(tmp_path)) == ["out", "pool", "src"]


@pytest.mark.parametrize("case, match", [
    ("drop_trellis", "missing"), ("drop_mul1", "missing"), ("extra", "unexpected"),
    ("duplicate", "is in both"), ("stray", "unexpected safetensors files")])
def test_inventory_refusals(tmp_path, case, match):
    mutate = {"drop_trellis": lambda t: t.pop(f"{Q}.trellis"), "drop_mul1": lambda t: t.pop(f"{HEAD}.mul1"),
              "extra": lambda t: t.update({"model.extra.weight": torch.ones(4, dtype=torch.float16)})}.get(case)
    backend = FakeCompiler(2 if case == "duplicate" else 1, mutate=mutate, duplicate=case == "duplicate",
                           extra_files=("extra.safetensors",) if case == "stray" else ())
    with pytest.raises((RuntimeError, ValueError), match=match):
        compile_to(tmp_path, {Q: 2, HEAD: 4}, backend)
    assert sorted(os.listdir(tmp_path)) == ["pool", "src"]


def test_untie_delta_lives_in_the_receipt(tmp_path):
    (tmp_path / "a").mkdir()
    receipt, _ = compile_to(tmp_path / "a", {Q: 2, HEAD: 4}, tied=True)
    cfg, qcfg = configs(tmp_path / "a" / "out")
    assert cfg["tie_word_embeddings"] is False is cfg["text_config"]["tie_word_embeddings"]
    assert "tie_embedding" not in cfg and "tie_embedding" not in cfg["text_config"]
    assert receipt["untie_delta"] == dict(untied=True, disk_bytes=8192 + 256 + 256 + 4, resident_bytes=8704)
    assert receipt["compat_profile"] == COMPAT_STRICT
    assert "untie" not in json.dumps(cfg) + json.dumps(qcfg)
    (tmp_path / "b").mkdir()
    receipt, _ = compile_to(tmp_path / "b", {Q: 2, HEAD: 4})
    assert receipt["untie_delta"] == dict(untied=False, disk_bytes=0, resident_bytes=0)
    (tmp_path / "c").mkdir()
    src, pool, allocation, arch = build(tmp_path / "c", {Q: 2, HEAD: 4})
    (src / "config.json").write_text(json.dumps(dict(architectures=["X"], tie_word_embeddings=True, text_config={})))
    receipt, _ = xc.compile_checkpoint(src, pool, allocation, tmp_path / "c" / "out", arch_info=arch,
                                       backend=FakeCompiler()), arch
    assert configs(tmp_path / "c" / "out")[0]["text_config"] == {"tie_word_embeddings": False}
    assert receipt["compat_profile"] == COMPAT_STRICT


@pytest.mark.parametrize("rates, bf16, tokens", [
    ({Q: 2, HEAD: 4}, {Q}, ["bf16_scales", "custom_rotation"]), ({GATE: 2, UP: 3, HEAD: 4}, (), ["split_gate_up_k"])])
def test_extended_tagging_and_strict_only(tmp_path, rates, bf16, tokens):
    (tmp_path / "a").mkdir()
    receipt, arch = compile_to(tmp_path / "a", rates, bf16=bf16)
    out = tmp_path / "a" / "out"
    assert receipt["compat_profile"] == COMPAT_EXTENDED and receipt["must_understand"] == tokens
    cfg, qcfg = configs(out)
    assert cfg["quantization_config"]["compat_profile"] == COMPAT_EXTENDED and qcfg["must_understand"] == tokens
    assert receipt["strict_violations"] == [f"must_understand: {t}" for t in tokens]
    headers, markers, index_arch = physical(out, arch)
    assert validate_strict_exllamav3_1_7(cfg, qcfg, headers, markers, index_arch) == receipt["strict_violations"]
    (tmp_path / "b").mkdir()
    with pytest.raises(ValueError, match="strict PQX compile refuses"):
        compile_to(tmp_path / "b", rates, bf16=bf16, strict_only=True)
    assert not (tmp_path / "b" / "out").exists()


@pytest.mark.parametrize("marker", [torch.tensor(5, dtype=torch.int32), torch.tensor([MARK], dtype=torch.int32)])
def test_bad_marker_is_malformed_not_extended(tmp_path, marker):
    with pytest.raises(MalformedPqxCheckpointError):
        compile_to(tmp_path, {Q: 2, HEAD: 4}, FakeCompiler(mutate=lambda t: t.update({f"{Q}.mul1": marker})))
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("shards", [1, 2])
def test_ple_sidecar_ring_adjacency_and_source(tmp_path, shards):
    # FakeCompiler skips *.safetensors like upstream compile.py:154-158; compile_checkpoint rewrites the sidecar.
    receipt, arch = compile_to(tmp_path, {Q: 2, HEAD: 4}, FakeCompiler(shards), ple=True)
    out = tmp_path / "out"
    headers, markers, index_arch = physical(out, arch)
    sidecar = headers[xc.SIDECAR]
    assert sidecar["__metadata__"]["source"] == "" and sidecar["__metadata__"]["format"] == "exl3_ngram_trellis"
    assert sidecar["tensors"][f"{NGRAM}.head_bias"]["data_offsets"] == [0, 4096]
    ring = [sidecar["tensors"][f"{NGRAM}.shard_{n}.trellis"]["data_offsets"] for n in range(12)]
    assert ring[0][0] == 4352 and ring[0][0] % 128 == 0 and all(a[1] == b[0] for a, b in zip(ring, ring[1:]))
    assert sidecar["tensors"][f"{NGRAM}.layer_multipliers"]["data_offsets"][0] == ring[-1][1]
    assert (out / xc.INDEX).exists()
    index = json.loads((out / xc.INDEX).read_text())
    assert xc.SIDECAR not in index["weight_map"].values() and not any(k.startswith(NGRAM) for k in index["weight_map"])
    assert validate_strict_exllamav3_1_7(*configs(out), headers, markers, index_arch) == []
    assert receipt["compat_profile"] == COMPAT_STRICT and xc.SIDECAR in receipt["files"]
    assert xc.tiered_tensor_order({"r.shard_1.trellis": 2048, "r.shard_0.trellis": 2048, "a": 128}) == [
        "r.shard_0.trellis", "r.shard_1.trellis", "a"]


def test_ple_backend_sidecar_emission_refused(tmp_path):
    with pytest.raises(RuntimeError, match="must not emit"):
        compile_to(tmp_path, {Q: 2, HEAD: 4}, FakeCompiler(1, copy_sidecar=True), ple=True)
    assert not (tmp_path / "out").exists()


def test_standalone_tensors_and_unexplained_source_refusal(tmp_path):
    (tmp_path / "ok").mkdir()
    src, pool, allocation, arch = build(tmp_path / "ok", {Q: 2, HEAD: 4})
    tensors = load_file(src / "model.safetensors")
    a_log, dt_bias = "model.layers.0.linear_attn.A_log", "model.layers.0.linear_attn.dt_bias"
    tensors[a_log] = torch.zeros(16, dtype=torch.float32)
    tensors[dt_bias] = torch.ones(16, dtype=torch.float32)
    save_file(tensors, src / "model.safetensors")
    with pytest.raises(ValueError, match="unexplained source tensor"):
        xc.compile_checkpoint(src, pool, allocation, tmp_path / "bad_out", arch_info=arch, backend=FakeCompiler())
    arch["expected_leaves"][a_log] = dict(kind="tensor", shape=[16], dtype="F32")
    arch["expected_leaves"][dt_bias] = dict(kind="tensor", shape=[16])
    receipt = xc.compile_checkpoint(src, pool, allocation, tmp_path / "ok_out", arch_info=arch, backend=FakeCompiler())
    assert receipt["compat_profile"] == COMPAT_STRICT
    headers, markers, index_arch = physical(tmp_path / "ok_out", arch)
    assert validate_strict_exllamav3_1_7(*configs(tmp_path / "ok_out"), headers, markers, index_arch) == []
    assert a_log in headers["model.safetensors"]["tensors"] and dt_bias in headers["model.safetensors"]["tensors"]
    tensors[f"{a_log}.extra"] = torch.zeros(4, dtype=torch.float32)
    save_file(tensors, src / "model.safetensors")
    with pytest.raises(ValueError, match="unexplained source tensor"):
        xc.compile_checkpoint(src, pool, allocation, tmp_path / "extra_out", arch_info=arch, backend=FakeCompiler())


def test_packed_moe_source_replacement_and_partial_refusal(tmp_path):
    src, pool = tmp_path / "src", tmp_path / "pool"
    src.mkdir()
    prefix = "model.layers.0.mlp.experts"
    packed = {f"{prefix}.gate_up_proj": torch.zeros(2, 256, 128, dtype=torch.float16),
              f"{prefix}.gate_up_proj_scale_inv": torch.ones(2, 2, dtype=torch.float32),
              f"{prefix}.down_proj": torch.zeros(2, 128, 128, dtype=torch.float16)}
    leaves = {"model.embed_tokens": dict(kind="embed_tokens", vocab_size=64, hidden_size=128), "model.norm": dict(shape=[128])}
    allocation = {}
    for e in range(2):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            leaf = f"{prefix}.{e}.{proj}"
            leaves[leaf] = dict(in_f=128, out_f=128)
            key = pqx_pool.CacheKey(leaf, 2, "mul1", "source", "draw", "1.7.4", 0.025, 7, "auto", "ieee_fp32")
            PqxCache(pool).put_tensors(key, pool_tensors(128, 128, 2, False))
            allocation[leaf] = {"cache_key": asdict(key)}
    save_file({"model.embed_tokens.weight": torch.ones(64, 128, dtype=torch.float16),
               "model.norm.weight": torch.ones(128, dtype=torch.float16)} | packed, src / "model.safetensors")
    (src / "config.json").write_text(json.dumps(dict(architectures=["X"], tie_word_embeddings=True)))
    arch = dict(expected_leaves=leaves, has_separate_lm_head=False)
    partial = {k: v for k, v in allocation.items() if k != f"{prefix}.1.up_proj"}
    with pytest.raises(ValueError, match="missing replacement leaves"):
        xc.compile_checkpoint(src, pool, partial, tmp_path / "partial", arch_info=arch, backend=FakeCompiler(skip_keys=packed))
    incomplete_arch = dict(arch, packed_source_tensors={f"{prefix}.down_proj": [f"{prefix}.0.down_proj"]})
    with pytest.raises(ValueError, match="does not match source expert projections"):
        xc.compile_checkpoint(src, pool, allocation, tmp_path / "inc1", arch_info=incomplete_arch,
                              backend=FakeCompiler(skip_keys=packed))
    omitted_leaves = {k: v for k, v in leaves.items() if k != f"{prefix}.1.down_proj"}
    omitted_arch = dict(arch, expected_leaves=omitted_leaves,
                        packed_source_tensors={f"{prefix}.down_proj": [f"{prefix}.0.down_proj"]})
    omitted_alloc = {k: v for k, v in allocation.items() if k != f"{prefix}.1.down_proj"}
    with pytest.raises(ValueError, match="does not match expected expert leaves"):
        xc.compile_checkpoint(src, pool, omitted_alloc, tmp_path / "inc2", arch_info=omitted_arch,
                              backend=FakeCompiler(skip_keys=packed))
    conflict_arch = dict(arch, expected_leaves=leaves | {f"{prefix}.down_proj": dict(kind="tensor", shape=[2, 128, 128])})
    with pytest.raises(ValueError, match="conflicts with declared leaf"):
        xc.compile_checkpoint(src, pool, allocation, tmp_path / "conflict", arch_info=conflict_arch,
                              backend=FakeCompiler(skip_keys=packed))
    receipt = xc.compile_checkpoint(src, pool, allocation, tmp_path / "out", arch_info=arch,
                                    backend=FakeCompiler(skip_keys=packed))
    assert receipt["compat_profile"] == COMPAT_STRICT
    headers, _, _, _ = xc.read_checkpoint_headers(tmp_path / "out")
    assert not (packed.keys() & headers["model.safetensors"]["tensors"].keys())
    with pytest.raises(RuntimeError, match="unexpected"):
        xc.compile_checkpoint(src, pool, allocation, tmp_path / "leak", arch_info=arch, backend=FakeCompiler())


def test_config_provenance_stripped_recursively(tmp_path):
    src, pool, allocation, arch = build(tmp_path, {Q: 2, HEAD: 4})
    (src / "config.json").write_text(json.dumps(dict(
        architectures=["X"], _name_or_path="/srv/private/root", original_quantization_config={"id": "r"},
        quantization_config={"quant_method": "fp8"}, tie_word_embeddings=True,
        text_config=dict(_name_or_path="/srv/private/text", quantization_config={"quant_method": "fp8"},
                         original_quantization_config={"id": "t"}, hidden_size=128),
        vision_config=dict(_name_or_path="/srv/private/vision", quantization_config={"stale": True}))))
    xc.compile_checkpoint(src, pool, allocation, tmp_path / "out", arch_info=arch, backend=FakeCompiler())
    cfg, qcfg = configs(tmp_path / "out")
    blob = json.dumps(cfg) + json.dumps(qcfg)
    for forbidden in ("_name_or_path", "original_quantization_config", "/srv/private/", '"stale"'):
        assert forbidden not in blob
    assert "quantization_config" not in cfg["text_config"] and "quantization_config" not in cfg["vision_config"]
    assert cfg["text_config"]["hidden_size"] == 128 and cfg["text_config"]["tie_word_embeddings"] is False


def test_reader_reads_headers_and_markers_only(tmp_path):
    compile_to(tmp_path, {Q: 2, HEAD: 4})
    reads, real = [], os.pread
    with patch.object(os, "pread", side_effect=lambda fd, n, offset: reads.append((n, offset)) or real(fd, n, offset)):
        _, markers, starts, _ = xc.read_checkpoint_headers(tmp_path / "out")
    assert markers == {f"{leaf}.mul1": MUL1_MULTIPLIER.to_bytes(4, "little") for leaf in (Q, HEAD)}
    assert all(read in ((8, 0), (starts["model.safetensors"] - 8, 8)) or read[0] == 4 for read in reads)
    assert sum(n for n, _ in reads) == starts["model.safetensors"] + 8
    link = tmp_path / "linked"
    link.mkdir()
    (link / "model.safetensors").symlink_to(tmp_path / "out" / "model.safetensors")
    with pytest.raises(ValueError, match="not a regular file"):
        xc.read_checkpoint_headers(link)
    (tmp_path / "linked-dir").symlink_to(link)
    with pytest.raises(OSError):
        xc.read_checkpoint_headers(tmp_path / "linked-dir")


@pytest.mark.parametrize("kind", ["dir", "symlink"])
def test_existing_output_refuses(tmp_path, kind):
    src, pool, allocation, arch = build(tmp_path, {Q: 2, HEAD: 4})
    out = tmp_path / "out"
    out.mkdir() if kind == "dir" else out.symlink_to(tmp_path / "elsewhere")
    with pytest.raises(FileExistsError):
        xc.compile_checkpoint(src, pool, allocation, out, arch_info=arch, backend=FakeCompiler())
    assert out.is_symlink() == (kind == "symlink") and not (tmp_path / "elsewhere").exists()


def isolated_compile(tmp):
    """Run in a child with pqx and exllamav3 blocked: the fake backend compiles, the default one cannot."""
    (tmp / "a").mkdir()
    compile_to(tmp / "a", {Q: 2, HEAD: 4})
    assert (tmp / "a" / "out" / xc.SUMS).is_file()
    (tmp / "b").mkdir()
    src, pool, allocation, arch = build(tmp / "b", {Q: 2})
    with pytest.raises(ImportError):
        xc.compile_checkpoint(src, pool, allocation, tmp / "b" / "out", arch_info=arch)
    assert not (tmp / "b" / "out").exists()


def test_import_and_compile_without_pqx_or_exllamav3(tmp_path):
    subprocess.run([sys.executable, "-c", """
import sys, runpy
sys.modules['pqx'] = sys.modules['exllamav3'] = None
ns = runpy.run_path(sys.argv[1])
from pathlib import Path
tmp = Path(sys.argv[2])
ns['isolated_compile'](tmp)
assert not any(m.startswith(('pqx', 'exllamav3', 'prismaquant.pqx_runtime', 'prismaquant.pact_campaign_package'))
               for m, module in sys.modules.items() if module is not None)
""", __file__, str(tmp_path)], check=True, timeout=120)


def test_missing_config_quantization_config_pickup(tmp_path):
    _, arch = compile_to(tmp_path, {Q: 2, HEAD: 4})
    cfg, qcfg = configs(tmp_path / "out")
    headers, markers, index_arch = physical(tmp_path / "out", arch)
    bare = {k: v for k, v in cfg.items() if k != "quantization_config"}
    assert validate_strict_exllamav3_1_7(bare, qcfg, headers, markers, index_arch, allow_missing_config_qcfg=True) == []
    with pytest.raises(MalformedPqxCheckpointError):
        validate_strict_exllamav3_1_7(bare, qcfg, headers, markers, index_arch)
    stale = dict(cfg, quantization_config=dict(cfg["quantization_config"], bits=9.0))
    with pytest.raises(MalformedPqxCheckpointError, match="config parity"):
        validate_strict_exllamav3_1_7(stale, qcfg, headers, markers, index_arch, allow_missing_config_qcfg=True)


def test_exl3_version_pickup(tmp_path, monkeypatch):
    assert pqx_pool.require_exl3_version("1.7.4", "1.7.4") == "1.7.4" and pqx_pool.require_exl3_version(None, "x") == "x"
    with pytest.raises(ValueError, match="exllamav3 version mismatch"):
        pqx_pool.require_exl3_version("1.7.4", "1.7.3")
    version = types.ModuleType("exllamav3.version")
    version.__version__ = "1.7.3"
    monkeypatch.setitem(sys.modules, "exllamav3", types.ModuleType("exllamav3"))
    monkeypatch.setitem(sys.modules, "exllamav3.version", version)
    with pytest.raises(ValueError, match="installed '1.7.3', expected '1.7.4'"):
        pqx_pool._exl3_decoder("1.7.4")
    src, pool, allocation, arch = build(tmp_path, {Q: 2})
    with pytest.raises(ValueError, match="installed '1.7.3', expected '1.7.4'"):
        xc.compile_checkpoint(src, pool, allocation, tmp_path / "out", arch_info=arch)
    with pytest.raises(ValueError, match="differ from '1.7.3'"):
        xc.compile_checkpoint(src, pool, allocation, tmp_path / "out", arch_info=arch, expected_exl3_version="1.7.3",
                              backend=FakeCompiler())
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("env_lane, plan, spec_extra, match", [
    ("retired", {"lane": "pqx"}, {}, "invalid container pact_lane 'retired'"),
    ("pqx", {"lane": None}, {}, "invalid plan lane None"),
    (None, {"lane": "bogus"}, {}, "invalid plan lane 'bogus'"),
    ("pqx", {"lane": "pqx"}, {"lane": "retired"}, "invalid spec lane 'retired'"),
    (None, {"lane": "retired"}, {"lane": "pqx"}, "invalid plan lane 'retired'"),
    ("pqx", {"lane": "pqx"}, {"lane": ["pqx"]}, "invalid spec lane"),
])
def test_container_lane_must_match_plan(tmp_path, monkeypatch, capsys, env_lane, plan, spec_extra, match):
    from prismaquant import pact_campaign

    raw = json.dumps(plan).encode()
    (tmp_path / "plan.json").write_bytes(raw)
    spec = dict(plan_inputs=dict(path="plan.json", sha256=hashlib.sha256(raw).hexdigest())) | spec_extra
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    monkeypatch.setenv("PACT_IMAGE_DIGEST", "sha256:" + "0" * 64)
    monkeypatch.delenv("PACT_LANE", raising=False)
    if env_lane:
        monkeypatch.setenv("PACT_LANE", env_lane)
    with pytest.raises(SystemExit) as exit_info:
        pact_campaign.main(["price", str(tmp_path / "spec.json"), str(tmp_path / "result")])
    assert exit_info.value.code == 2 and match in capsys.readouterr().err
    assert not (tmp_path / "result").exists()


def test_pool_collection_overlays_and_hides_replaced_unit(tmp_path, monkeypatch):
    _, pool, allocation, _ = build(tmp_path, {Q: 2})
    key = pqx_pool.CacheKey(**allocation[Q]["cache_key"])
    reader = pqx_pool.PqxReader(pool)
    pin, header = reader.tensor_header(key)
    raw = {f"{Q}.weight": torch.zeros(2, 2), f"{Q}.weight_scale_inv": torch.ones(1),
           f"{NGRAM}.shard_0.trellis": torch.zeros(4, dtype=torch.int16),
           "model.layers.0.mlp.experts.gate_up_proj": torch.zeros(2, 4, 4, dtype=torch.float16),
           "model.norm.weight": torch.ones(4, dtype=torch.float16)}

    class Main:
        tensor_file_map = {k: "m.safetensors" for k in raw}
        def has_tensor(self, k): return k in raw
        def get_tensor_size(self, k, optional=False): return raw[k].nbytes if k in raw else 0
        def get_tensor(self, k, device=None, optional=False, allow_bf16=False, *a, **kw): return raw.get(k)
        def list_tensors(self, prefix, only_serializable=False):
            return {k: dict(shape=list(v.shape), n_bytes=v.nbytes, dtype=str(v.dtype))
                    for k, v in raw.items() if k == prefix or k.startswith(prefix + ".")}

    class Base:
        def __init__(self, main): self.main = main
        def find_stc(self, k): return self.main
        def has_tensor(self, k): return self.main.has_tensor(k)
        def get_tensor_size(self, k, optional=False): return self.main.get_tensor_size(k, optional)
        def get_tensor(self, k, *a, **kw): return self.main.get_tensor(k, *a, **kw)
        def list_tensors(self, p, only_serializable=False): return self.main.list_tensors(p, only_serializable)

    mod = types.ModuleType("exllamav3.loader.safetensors")
    mod.VariantSafetensorsCollection = Base
    dtypes = {"I16": torch.int16, "I32": torch.int32, "F16": torch.float16, "BF16": torch.bfloat16}
    mod.convert_dtype = lambda dt: (dtypes[dt], None, 0)
    for name, value in (("exllamav3", types.ModuleType("exllamav3")),
                        ("exllamav3.loader", types.ModuleType("exllamav3.loader")),
                        ("exllamav3.loader.safetensors", mod)):
        monkeypatch.setitem(sys.modules, name, value)
    hidden = {f"{NGRAM}.shard_0.trellis", "model.layers.0.mlp.experts.gate_up_proj"}
    stc = xc._pool_collection(Main(), reader, {Q: key}, {Q: pin["size"]}, hidden)
    assert stc.has_tensor(f"{Q}.trellis") and stc.has_tensor("model.norm.weight")
    assert not stc.has_tensor(f"{Q}.weight") and not stc.has_tensor(f"{Q}.weight_scale_inv")
    assert all(not stc.has_tensor(k) and stc.get_tensor(k, optional=True) is None for k in hidden)
    assert not (hidden & stc.list_tensors("model", only_serializable=True).keys())
    assert not (hidden & stc.get_tensors("model").keys())
    assert stc.has_tensor_group(Q, [["trellis", "ext.trellis"], "suh", "svh", "mul1"])
    assert not stc.has_tensor_group(Q, ["weight"])
    assert stc.get_tensor_size(f"{Q}.weight", optional=True) == 0 and stc.get_tensor(f"{Q}.weight", optional=True) is None
    with pytest.raises(ValueError, match="replaced"):
        stc.get_tensor(f"{Q}.weight")
    want = {f"{Q}.{n}" for n in header}
    assert set(stc.get_tensors(Q)) == want and set(stc.list_tensors(Q, only_serializable=True)) == want
    assert stc.list_tensors(Q)[f"{Q}.trellis"]["torch_dtype"] is torch.int16
    assert sum(stc.get_tensor_sizes("model")) == raw["model.norm.weight"].nbytes + sum(
        h["data_offsets"][1] - h["data_offsets"][0] for h in header.values())
    with pytest.raises(ValueError, match="pinned size"):
        xc._pool_collection(Main(), reader, {Q: key}, {Q: pin["size"] + 1})


def test_containerfiles_are_pinned_and_clean():
    denied = [word[::-1] for word in ("/emoh/", "/tnm/", ".861.291", "ylno-daer--", "sboj-xulf")]
    spark = (ROOT / "tools/flux/exl3/Containerfile.spark").read_text()
    celestia = (ROOT / "tools/flux/exl3/Containerfile.celestia").read_text()
    for text in (spark, celestia):
        for needle in ("ARG BASE_IMAGE\n", "FROM ${BASE_IMAGE}", "sha256sum -c -", "--no-index --no-deps",
                       'exllamav3-"$EXLLAMAV3_VERSION"[-+]*.whl',
                       "exllamav3.version", "ARG EXLLAMAV3_VERSION=1.7.4", "MIT", "turboderp-org/exllamav3"):
            assert needle in text, needle
        assert not any(word in text for word in denied)
    assert "TORCH_CUDA_ARCH_LIST=12.1a" in spark and "PYTORCH_ROCM_ARCH=gfx1201" in celestia
