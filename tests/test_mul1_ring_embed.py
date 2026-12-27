"""CPU only. Each worker uses one core and at most 1 GiB."""
from dataclasses import asdict
import json
import struct
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file
from vllm_pqx import ring
from vllm_pqx.spec import load_and_validate_checkpoint

from prismaquant import layer_config, mul1_ring_encode as codec, pact_embedding, pqx_spec, urtq_spec
from prismaquant.pqx_cache import PqxCache
from prismaquant.pqx_compile import compile_pqx_checkpoint, compile_pqx_release, read_checkpoint_headers
from prismaquant.pqx_pool import CacheKey
from tests.pqx_release_fixtures import CONFIG, PRIVATE, Q, K, pinned_leaf, urtq

EMBED = "model.embed_tokens"
DEQUANT = codec.dequant_mul1_ring_rows
BAD_K = (0, 9, 4.5, True, "6")


def _literal(words, k, aux, rotate):
    """Scalar translation of ring_gpu.cu. Each thread reads its own 16 bits."""
    def half(n):
        return struct.unpack("<e", struct.pack("<H", n & 65535))[0]

    dim = len(aux)
    val = np.empty(dim, dtype=np.float32)
    for tid in range(dim):
        state = 0
        for m in range(16):
            bit = (tid - m // k) % dim * k + m % k
            state |= ((words[1 + bit // 16] >> (bit % 16)) & 1) << m
        z = sum(((state * 0x83DCD12D) & 0xFFFFFFFF).to_bytes(4, "little"))
        cw = np.float16((1024 + z) * half(0x1EEE) + half(0xC931))
        val[tid] = float(cw) * half(words[0])
    if not rotate:
        return torch.from_numpy(val) + aux
    for stride in (1, 2, 4, 8, 16, 32, 64, 128):
        old = val.copy()
        for tid in range(dim):
            mine, other = old[tid], old[tid ^ stride]
            val[tid] = other - mine if tid & stride else mine + other
    return torch.from_numpy(val) / 16 * aux


@pytest.mark.parametrize("k", range(1, 9))
def test_ring_kernel_bits_and_names(k):
    name = f"MUL1_RING_K{k}"
    assert codec.format_mul1_ring_name(k) == name and codec.parse_mul1_ring_format_name(name) == k
    gen = torch.Generator().manual_seed(92 + k)
    for rotate, dim in ((True, 256), (False, 48)):
        rows = torch.randint(-32768, 32768, (4, 1 + dim * k // 16), generator=gen, dtype=torch.int16)
        rows[:, 0] = torch.tensor([1.25, 0.03125, 0.7, 1.125]).half().view(torch.int16)
        aux = torch.randn(2, dim, generator=gen).half()
        heads = None if rotate else torch.tensor([1, -2, 5, 0], dtype=torch.int32)
        ids = [0, 1, 0, 1] if rotate else [1, 0, 1, 0]
        ref = torch.stack([_literal(w, k, aux[i], rotate) for w, i in zip(rows.tolist(), ids, strict=True)])
        for dtype in (torch.float32, torch.float16):
            out = torch.full((5, dim), 12, dtype=dtype)
            DEQUANT(rows, k, heads, aux, out, rotate)
            assert torch.equal(out[:4].view(torch.uint8), ref.to(dtype).view(torch.uint8)) and (out[4] == 12).all()
        if rotate:
            decoded = codec.decode_mul1_ring_embedding(rows.view(2, -1), aux, k)
            assert torch.equal(decoded, ref.view(2, -1).half().bfloat16())
    _, planes = codec.encode_mul1_ring_embedding(torch.randn(1, 256, generator=gen), k)
    assert planes["trellis"].shape == (1, 1 + 16 * k) and planes["trellis"].count_nonzero()


@pytest.mark.parametrize("k", range(1, 9))
def test_recovers_scale_and_packs_known_symbols(k):
    symbols = np.random.default_rng(k).integers(0, 1 << k, size=(1, 256), dtype=np.uint8)
    stream = sum(int(s) << (i * k) for i, s in enumerate(symbols[0]))
    wire = struct.pack("<e", 0.75) + stream.to_bytes(32 * k, "little")
    words = struct.unpack(f"<{1 + 16 * k}h", wire)
    signs = torch.tensor([[1, -1, -2, 0.5] * 64], dtype=torch.half)
    weight = _literal(words, k, signs[0], True).unsqueeze(0)
    _, planes = codec.encode_mul1_ring_embedding(weight, k, signs=signs, backend=lambda x, rate: symbols)
    assert planes["trellis"].numpy().tobytes() == wire
    assert torch.equal(codec.decode_mul1_ring_embedding(**planes, k=k, dtype=torch.float32), weight)


def test_groups_chunks_and_zero_scales():
    w = torch.randn(5, 512, generator=torch.Generator().manual_seed(48)).bfloat16()
    w[1] = w[3, 256:] = 0
    for chunk in (1, 3, 17, 256):
        desc, planes = codec.encode_mul1_ring_embedding(w, 6, seed=27, chunk_rows=chunk)
        if chunk == 1:
            first = planes
        assert all(torch.equal(t, first[s]) and t.is_contiguous() for s, t in planes.items())
    assert desc == dict(quant_format="mul1_ring", ring_kind="embed", codebook="mul1", bits_per_weight=6, logical_shape=[5, 512])
    assert planes["signs"].abs().eq(1).all()
    assert not planes["trellis"][1].any() and not planes["trellis"][3, 97:].any()
    _, zero = codec.encode_mul1_ring_embedding(torch.zeros(2, 512), 6, seed=27)
    assert torch.equal(zero["signs"], first["signs"]) and not zero["trellis"].any()
    assert not codec.decode_mul1_ring_embedding(**zero, k=6).any()


@pytest.mark.parametrize("skew", [False, True])
def test_reconstruction_improves_with_rate(skew):
    gen = torch.Generator().manual_seed(6581)
    w = torch.randn(6, 512, generator=gen)
    if skew:
        w *= torch.randn(6, 1, generator=gen).exp() * torch.randn(1, 512, generator=gen).exp()
    mse, cosine = float("inf"), 0
    for k in (4, 6, 8):
        _, planes = codec.encode_mul1_ring_embedding(w, k, seed=17)
        y = codec.decode_mul1_ring_embedding(**planes, k=k).double()
        err = (w - y).square().mean()
        sim = torch.nn.functional.cosine_similarity(w.double().flatten(), y.flatten(), dim=0)
        assert err < mse and sim > max(cosine, 0.96 if k == 4 else 0.99)
        mse, cosine = err, sim


@pytest.mark.parametrize("k", [4, 6, 8])
def test_sharded_reader_and_duplicate_ids(k, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    w = torch.randn(5, 512, generator=torch.Generator().manual_seed(7))
    _, planes = codec.encode_mul1_ring_embedding(w, k)
    t, s = planes["trellis"], planes["signs"]
    spec = ring.validate_embed_ring_spec(EMBED, t.shape, "I16", s.shape, "F16", 512)
    assert spec.k == k
    with pytest.raises(ValueError, match="tied"):
        ring.validate_embed_ring_spec(EMBED, t.shape, "I16", s.shape, "F16", 512, tied=True)
    ids = torch.tensor([[2, 0, 2, 1, 1, 0]] * 4)
    ref = codec.decode_mul1_ring_embedding(t, s, k)
    assert torch.equal(ring._embedding_forward(t, s, ids, 512, k, torch.bfloat16, DEQUANT), ref[ids])
    method = ring.PqxRingEmbeddingMethod(spec, ext=SimpleNamespace(ngram_dequant=DEQUANT))
    layer = torch.nn.Module()
    layer.num_embeddings_per_partition = 4
    layer.shard_indices = SimpleNamespace(org_vocab_start_index=2, org_vocab_end_index=5)
    method.create_weights(layer, 512, [4], 512, 5, torch.bfloat16)
    for name, param in layer.named_parameters():
        param.weight_loader(param, planes[name])
    method.process_weights_after_loading(layer)
    assert torch.equal(method.embedding(layer, ids), ref[ids + 2])
    assert not method.embedding(layer, torch.tensor([3])).any()
    with pytest.raises(ValueError, match="tied"):
        method.tie_weights(layer, layer)


def _source(tmp_path, cfg, **extra):
    src = tmp_path / "src"
    src.mkdir()
    w = torch.randn(3, 256, generator=torch.Generator().manual_seed(14)).bfloat16()
    save_file({EMBED + ".weight": w, **extra}, src / "model.safetensors")
    (src / "config.json").write_text(json.dumps(cfg))
    return src, w


@pytest.mark.parametrize("k,mixed", [(4, True), (6, True), (8, True), (6, False), (None, False), ("BF16", False)])
def test_checkpoint(tmp_path, k, mixed):
    pool, out = tmp_path / "pool", tmp_path / "out"
    is_ring = type(k) is int
    flags = {"tie_embedding": False} if is_ring else {"tie_word_embeddings": False}
    config = dict(CONFIG, hidden_size=256, vocab_size=3, text_config=flags, **flags)
    weights = {"lm_head.weight": torch.ones(3, 256).bfloat16(), K + ".weight": torch.eye(256).bfloat16()}
    allocation = {K: dict(format="FP8_E4M3"), "lm_head": dict(format="BF16")}
    if k:
        allocation[EMBED] = dict(format=codec.format_mul1_ring_name(k), seed=23) if is_ring else dict(format=k)
    if mixed:
        cache = PqxCache(pool)
        key = CacheKey(Q, 4, "urtq1_cubic", "src", "cal", "enc", 0.025, 19021, "refit_p2", "ieee_fp32",
                       quant_format="urtq1", scale_fit="kl_kfac_full")
        cache.put_tensors(key, urtq(4, k=256, n=256).tensors)
        weights[Q + ".weight"] = torch.eye(256).bfloat16()
        allocation[Q] = dict(format="URTQ1_KA4_M0000", cache_key=asdict(key), sha256=cache.entry_digests(key)[0])
    src, w = _source(tmp_path, config, **weights)
    compile_pqx_checkpoint(src, pool, allocation, out, private=PRIVATE)
    spec = load_and_validate_checkpoint(out)
    tensors = load_file(out / "model.safetensors")
    assert spec.raw_qcfg["codebook"] == ("urtq1_cubic" if mixed else "none")
    assert spec.must_understand == ({"custom_rotation", "urtq1", "native_fp8_fp4"} if mixed else {"native_fp8_fp4"})
    assert spec.leaves[EMBED].is_ring_embedding is is_ring
    if not is_ring:
        assert spec.leaves[EMBED].quant_format == "bf16"
        assert torch.equal(tensors[EMBED + ".weight"].view(torch.uint8), w.view(torch.uint8))
        return
    price = pqx_spec.pqx_embedding_bytes(3, 256, mode="trellis", bits=k)
    _, planes = codec.encode_mul1_ring_embedding(w, k, seed=23)
    assert all(torch.equal(tensors[EMBED + "." + s], t) for s, t in planes.items())
    assert sum(t.nbytes for n, t in tensors.items() if n.startswith(EMBED + ".")) == price.disk_bytes == price.resident_bytes
    cfg = json.loads((out / "config.json").read_text())
    shards, markers, _, _ = read_checkpoint_headers(out)
    for scope in (cfg, cfg["text_config"]):
        assert scope["tie_word_embeddings"] is False and "tie_embedding" not in scope
        for val in (True, None):
            scope["tie_word_embeddings"] = val
            with pytest.raises(ValueError, match="tie_word_embeddings"):
                urtq_spec.validate_pqx_1_0(cfg, spec.raw_qcfg, shards, markers)
        scope["tie_word_embeddings"] = False


def _open_dp_lower_bound(target_norm, k):
    """Exact open-path DP lower bound on circular MSE (<= exact tail-biting optimum)."""
    a, m = 1 << k, 1 << (16 - k)
    book = codec._book().numpy().astype(np.float64)
    dp = np.zeros(m, dtype=np.float64)
    for y in target_norm:
        c = dp[:, None] + np.square(book.reshape(m, a) - float(y))
        dp = c.reshape(a, m).min(axis=0)
    return float(dp.min())


def test_ring_join_near_optimal_all_rates():
    gen = torch.Generator().manual_seed(6581)
    w = torch.randn(2, 256, generator=gen)
    for k in range(1, 9):
        _, planes = codec.encode_mul1_ring_embedding(w, k, seed=17, scale_iters=0)
        signs = planes["signs"][0]
        for row in range(2):
            words = planes["trellis"][row].tolist()
            decoded = _literal(words, k, signs, True)
            actual_sse = float((decoded.double() - w[row].double()).square().sum())
            scale = float(planes["trellis"][row, :1].view(torch.float16).item())
            target = codec._walsh((w[row] / signs.float()).unsqueeze(0)).squeeze(0).numpy() / scale
            lb_sse = _open_dp_lower_bound(target, k) * (scale ** 2)
            assert actual_sse <= lb_sse * 1.10, f"K={k} row={row}: sse={actual_sse} vs lb={lb_sse}"


def test_subnormal_and_ultra_tiny_groups_and_workers():
    gen = torch.Generator().manual_seed(99)
    base = torch.randn(4, 512, generator=gen)
    w = torch.stack([base[0], base[1] * 1e-6, base[2] * 1e-30, base[3]])
    for k in (4, 6):
        _, single = codec.encode_mul1_ring_embedding(w, k, seed=11, chunk_rows=1, workers=1)
        _, multi = codec.encode_mul1_ring_embedding(w, k, seed=11, chunk_rows=1, workers=2)
        assert all(torch.equal(single[s], multi[s]) for s in single)
        y = codec.decode_mul1_ring_embedding(**single, k=k).double()
        rel_sub = float((y[1] - w[1].double()).norm() / w[1].double().norm())
        assert rel_sub < (0.09 if k == 4 else 0.035)
        assert not single["trellis"][2].any()


def test_invalid_inputs():
    w = torch.ones(1, 256)
    for k in BAD_K:
        with pytest.raises(ValueError):
            codec.format_mul1_ring_name(k)
        with pytest.raises(ValueError):
            codec.encode_mul1_ring_embedding(w, k)
    for value in (None, 6, "mul1_ring_k6", "MUL1_RING_K06", "MUL1_RING_K9", "MUL1_RING_K6\n"):
        assert not codec.is_mul1_ring_format_name(value)
        with pytest.raises(ValueError):
            codec.parse_mul1_ring_format_name(value)
    for weight in (w.long(), w[0], w[:0], w[:, :0], torch.ones(2, 384), w * torch.nan, w * torch.inf, w * 1e6):
        with pytest.raises(ValueError):
            codec.encode_mul1_ring_embedding(weight, 6)
    for opts in (dict(chunk_rows=0), dict(chunk_rows=True), dict(seed=False), dict(scale_iters=-1),
                 dict(workers=0), dict(workers=True),
                 *(dict(signs=t) for t in (w, w.half()[:, :-1], w.half() * 0, w.half() * torch.inf))):
        with pytest.raises(ValueError):
            codec.encode_mul1_ring_embedding(w, 6, **opts)


@pytest.mark.parametrize("t,td,s,sd", [
    ([3, 1], "I16", [1, 256], "F16"), ([3, 145], "I16", [1, 256], "F16"),
    ([3, 96], "I16", [1, 256], "F16"), ([3, 97], "I16", [2, 256], "F16"),
    ([3, 97], "I16", [1, 255], "F16"), ([3, 97], "I16", [1, 256], "BF16"),
    ([3, 97], "F16", [1, 256], "F16"), ([0, 97], "I16", [1, 256], "F16"),
])
def test_bad_layout(t, td, s, sd):
    with pytest.raises(ValueError):
        ring.validate_embed_ring_spec(EMBED, t, td, s, sd, 256)
    tensors = {EMBED + ".trellis": dict(shape=t, dtype=td), EMBED + ".signs": dict(shape=s, dtype=sd)}
    with pytest.raises(ValueError):
        urtq_spec.derive_pqx_tokens(dict(leaf_defaults=dict(quant_format="mul1_ring", bits_per_weight=6)),
                                    {"shard": dict(tensors=tensors)}, {})


def test_strict_and_compact_validation(tmp_path):
    desc, planes = codec.encode_mul1_ring_embedding(torch.zeros(3, 256), 6)
    out = tmp_path / "out"
    leaf = pinned_leaf(desc, planes, 768)
    compile_pqx_release(out, {EMBED: leaf},
                        config=dict(CONFIG, hidden_size=256, vocab_size=3, tie_word_embeddings=False), private=PRIVATE)
    shards, markers, _, _ = read_checkpoint_headers(out)
    qcfg = pqx_spec.read_pqx_sidecar(out)
    assert urtq_spec.derive_pqx_tokens(qcfg, shards, markers) == ([], set())
    published = json.loads((out / "config.json").read_text())
    assert load_and_validate_checkpoint(out).leaves[EMBED].is_ring_embedding
    del published["tie_word_embeddings"]
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        urtq_spec.validate_pqx_1_0(published, qcfg, shards, markers)
    summary = dict(quant_method="exl3", format_version="1.0", compat_profile=pqx_spec.COMPAT_STRICT,
                   codebook="mul1", must_understand=[])
    cfg = dict(quantization_config=summary, tie_word_embeddings=False, text_config=dict(tie_word_embeddings=False))
    arch = dict(expected_leaves={EMBED: dict(kind="embed_tokens", vocab_size=3, hidden_size=256)})
    stored = {EMBED + "." + s: dict(shape=list(t.shape), dtype=str(t.dtype), n_bytes=t.nbytes) for s, t in planes.items()}

    def strict(meta):
        sidecar = dict(summary, tensor_storage={EMBED: dict(meta, stored_tensors=stored)})
        return pqx_spec.validate_strict_exllamav3_1_7(cfg, sidecar, shards, markers, arch)

    for meta in (desc, {}):
        assert strict(meta) == []
        for scope in (cfg, cfg["text_config"]):
            scope["tie_word_embeddings"] = True
            assert strict(meta) == ["tie_word_embeddings must be false"]
            scope["tie_word_embeddings"] = False
    for change in (dict(ring_kind="ple"), dict(codebook="urtq1_cubic"), dict(logical_shape=[3, 255]),
                   dict(logical_shape=[2, 256]), *(dict(bits_per_weight=k) for k in (*BAD_K, 4))):
        with pytest.raises(ValueError):
            strict(desc | change)
        with pytest.raises(ValueError):
            urtq_spec.derive_pqx_tokens(dict(tensor_storage={EMBED: desc | change}), shards, markers)
    for suffix in planes:
        bad = pinned_leaf(desc, planes, 768)
        bad.pins[suffix] = "00" * 32
        with pytest.raises(ValueError, match="pin"):
            compile_pqx_release(tmp_path / "bad", {EMBED: bad},
                                config=dict(CONFIG, tie_word_embeddings=False), private=PRIVATE)


def test_owner_allowlist_and_implicit_tie_layouts(tmp_path):
    assert pqx_spec.EMBEDDING_LOOKUP_OWNERS == layer_config.EMBEDDING_LOOKUP_OWNERS == pact_embedding.EMBEDDING_OWNERS
    desc, planes = codec.encode_mul1_ring_embedding(torch.zeros(3, 256), 6)
    leaf = pinned_leaf(desc, planes, 768)
    # Implicit tie refused without a non-MTP output head; accepted with head.weight, VLM lm_head or URTQ1 lm_head.
    for idx, (cfg, extra_pt, extra_leaves, ok) in enumerate((
        (dict(CONFIG, model_type="gemma3_text"), {}, {}, False),
        (dict(CONFIG), {"mtp.head.weight": torch.zeros(3, 256).bfloat16()}, {}, False),
        (dict(CONFIG), {"head.weight": torch.zeros(3, 256).bfloat16()}, {}, True),
        (dict(CONFIG, text_config={}), {"language_model.lm_head.weight": torch.zeros(3, 256).bfloat16()}, {}, True),
        (dict(CONFIG), {}, {"lm_head": urtq(4, k=256, n=256)}, True),
    )):
        dest = tmp_path / f"layout-{idx}"
        owner = "embed" if "head.weight" in extra_pt else EMBED
        leaves_arg = {owner: leaf, **extra_leaves}
        if ok:
            compile_pqx_release(dest, leaves_arg, config=cfg, passthrough=extra_pt, private=PRIVATE)
            assert load_and_validate_checkpoint(dest).leaves[owner].is_ring_embedding
        else:
            with pytest.raises(ValueError, match="tie_word_embeddings"):
                compile_pqx_release(dest, leaves_arg, config=cfg, passthrough=extra_pt, private=PRIVATE)
            assert not dest.exists()
    # Non-embedding owners refused by compile_pqx_release and derive_pqx_tokens.
    for bad_owner in ("lm_head", Q, "layers.1.engram.embed_tokens"):
        with pytest.raises(ValueError, match="embedding owner"):
            compile_pqx_release(tmp_path / f"bad-{bad_owner.replace('.', '_')}", {bad_owner: leaf},
                                config=dict(CONFIG, tie_word_embeddings=False), private=PRIVATE)
    # DeepSeek-V4.1 "embed" owner + ring_backend passthrough accepted by compile_pqx_checkpoint.
    src = tmp_path / "dsv41"
    src.mkdir()
    w = torch.randn(3, 256, generator=torch.Generator().manual_seed(4)).bfloat16()
    save_file({"embed.weight": w, "head.weight": torch.ones(3, 256).bfloat16()}, src / "model.safetensors")
    (src / "config.json").write_text(json.dumps(dict(CONFIG, hidden_size=256, vocab_size=3)))
    calls = []
    compile_pqx_checkpoint(
        src, [], {"embed": dict(format="MUL1_RING_K6", seed=5)}, tmp_path / "dsv41-out", private=PRIVATE,
        ring_backend=lambda x, k: (calls.append((x.shape, k)), np.zeros(x.shape, dtype=np.uint8))[1], workers=2)
    assert calls and load_and_validate_checkpoint(tmp_path / "dsv41-out").leaves["embed"].is_ring_embedding


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("flag", ["tie_word_embeddings", "tie_embedding"])
def test_explicit_tie(tmp_path, nested, flag):
    flags = {flag: True}
    cfg = dict(text_config=flags) if nested else flags
    src, w = _source(tmp_path, cfg, **{"lm_head.weight": torch.zeros(3, 256)})
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        compile_pqx_checkpoint(src, [], {EMBED: dict(format="MUL1_RING_K6")}, tmp_path / "out", private=PRIVATE)
    leaf = pinned_leaf(*codec.encode_mul1_ring_embedding(torch.zeros_like(w), 6), w.numel())
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        compile_pqx_release(tmp_path / "out", {EMBED: leaf}, config=cfg, private=PRIVATE)


@pytest.mark.parametrize("error,extra_entry", [
    ("lm_head.weight", {}), ("cache_key", {"cache_key": {}}), ("bias", {}),
    ("unexpected mul1_ring keys", {"sede": 23}), ("unexpected mul1_ring keys", {"sha256": "00" * 32, "size": 1}),
])
def test_invalid_selection(tmp_path, error, extra_entry):
    extra = {EMBED + ".bias": torch.ones(3)} if error == "bias" else {}
    src, _ = _source(tmp_path, {} if error == "lm_head.weight" else dict(tie_word_embeddings=False), **extra)
    entry = dict(format="MUL1_RING_K6", **extra_entry)
    with pytest.raises(ValueError, match=error):
        compile_pqx_checkpoint(src, [], {EMBED: entry}, tmp_path / "out", private=PRIVATE)
    assert not (tmp_path / "out").exists()
