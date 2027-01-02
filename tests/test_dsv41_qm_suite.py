"""One CPU and 2 GiB including Torch. No network or shared model is required."""

import hashlib
import math
import os
import weakref
from contextlib import nullcontext
from threading import Event
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from prismaquant import dsv41_qm_suite as qm


def test_domain_weighting_and_fp64_precision():
    # The first domain has mean 1/4. Each other domain has KL 1/2.
    rows = [dict(domain="a", scored_tokens=9, row_kl=0.), dict(domain="a", scored_tokens=3, row_kl=1.)]
    rows += [dict(domain=str(i), scored_tokens=1000, row_kl=0.5) for i in range(9)]
    assert qm.macro(rows) == 0.475
    rows[-1]["row_kl"] += 1e-11
    assert qm.macro(rows) == pytest.approx(0.475000000001, abs=1e-16)
    with pytest.raises(ValueError, match="ten domains"):
        qm.macro(rows[:-1])
    rows[-1]["row_kl"] = math.nan
    with pytest.raises(ValueError, match="invalid KL"):
        qm.macro(rows)


def test_row_scoring_uses_masked_positions_and_unrounded_sums():
    pack = qm.Pack({}, [dict(row_id="a"), dict(row_id="b")], np.array([[3, 4, 5, 6], [7, 8, 9, 1]]),
                   np.array([[0, 1, 0], [1, 0, 1]]), torch.tensor([[0.], [2.], [-2.]]), torch.tensor([[1.], [0.]]))

    def metrics(logits, h, head, **kwargs):
        p, q = (x.double().log_softmax(-1) for x in (h @ head.T, logits))
        return dict(kl_sum=(p.exp() * (p - q)).sum().item(), top1_hits=int((p.argmax(1) == q.argmax(1)).sum()),
                    row_logit_hash=hashlib.sha256(logits.numpy().tobytes()).hexdigest())

    def logits(ids, pos):
        return torch.tensor([[float(i - 7), 0.] for i in ids[pos]])

    a, b = qm.score_rows(pack, logits, NS(compute_exact_full_vocab_row_metrics=metrics))
    assert a["row_kl"] == pytest.approx(math.log(math.cosh(1.5)), abs=1e-15)
    assert a["row_top1_pct"] == 0
    assert b["row_top1_pct"] == 50
    # Teacher logits [2,0], [-2,0]. Student logits [0,0], [2,0].
    expected = (math.tanh(1) - math.log(math.cosh(1)) + 2 * math.tanh(1)) / 2
    assert b["row_kl"] == pytest.approx(expected, abs=1e-15)


@pytest.fixture
def k3():
    # The ten published K3 domain means and token counts, compressed to one row per domain.
    means = [0.010905067020831325, 0.06856334266282264, 0.029556707809681334, 0.021672204675161073,
             0.03580256446369587, 0.047809802071383176, 0.04457094453847568, 0.03219573395221274,
             0.03886045783274555, 0.033864024415506615]
    counts = [2653, 5640, 2284, 4065, 5512, 4771, 13649, 13037, 13262, 7001]
    rows = [dict(row_id=str(i), domain=str(i), slice="fast_core", scored_tokens=n) for i, n in enumerate(counts)]
    metadata = dict(arm="ds41-exlr8-k3", teacher_repo=qm.TEACHER, teacher_revision=qm.REVISION,
                    tokenizer_fingerprint_sha256=qm.TOKENIZER, kl_dtype="fp64", kl_mode="exact_full_vocab",
                    teacher_dtype="fp8_fp4_official")
    binding = {str(i): str(i) * 64 for i in range(5)}
    anchor = dict(pack_sha256=qm.SOURCE, public_binding=binding.copy(), row_teacher_entropy=list(range(10)))
    card = dict(pack_sha256=qm.K3_SOURCE, metadata=metadata, public_binding=binding, row_teacher_entropy=list(range(10)),
                row_ids=[str(i) for i in range(10)], row_domains=[str(i) for i in range(10)],
                row_slices=["fast_core"] * 10, row_tokens=counts, row_kl=means)
    summary = dict(metadata=metadata.copy(), fast_core=dict(rows=10, scored_tokens=71874, macro_all_kl=0.03638008494425161))
    return card, summary, rows, anchor


def test_k3_uses_the_published_macro_and_reconciles_both_source_labels(k3):
    scores = qm.reference_rows(*k3[:3], anchor=k3[3])
    assert round(qm.macro(scores), 7) == 0.0363801
    k3[1]["fast_core"]["macro_all_kl"] = 0.03734
    with pytest.raises(ValueError, match="domain macro"):
        qm.reference_rows(*k3[:3], anchor=k3[3])


@pytest.mark.parametrize("field", ["row_teacher_entropy", "public_binding", "teacher_revision", "pack_sha256",
                                   "row_ids", "row_domains", "row_tokens", "row_slices", "missing_anchor"])
def test_never_pair_misaligned_teacher_receipts(k3, field):
    card, summary, rows, anchor = k3
    if field == "missing_anchor":
        anchor = None
    elif field == "teacher_revision":
        card["metadata"][field] = "b" * 40
    elif field == "public_binding":
        card[field]["2"] = "a" * 64
    elif field == "pack_sha256":
        card[field] = "b" * 64
    else:
        card[field][0] = -1
    with pytest.raises(ValueError):
        qm.reference_rows(card, summary, rows, anchor=anchor)


def test_pairing_checks_population_before_resampling(k3):
    rows = qm.reference_rows(*k3[:3], anchor=k3[3])
    with pytest.raises(ValueError, match="unpaired"):
        qm.paired(rows, rows[::-1], None)
    with pytest.raises(ValueError):
        qm.paired(rows, rows[:-1], None)


@pytest.mark.parametrize("change", [dict(status="rejected"), dict(rejection_reasons=["bad row"]),
                                    dict(verification_digest_sha256="bad"), dict(run_digest_sha256="stale"),
                                    dict(slug="foreign"), dict(verifier_version="old"),
                                    dict(commit_sha_verified="other"), dict(exact_logit_hash_matches=0),
                                    dict(sampled_public_rows=0), dict(sampled_row_checks=[]),
                                    dict(sampled_row_checks=[dict(row_id="x", logit_hash_match=False)])])
def test_verifier_requires_sealed_positive_replay(change):
    pack = qm.Pack({}, [dict(row_id="x")], None, None, None, None)
    payload = dict(run_digest_sha256="run", commit_sha="commit", hardware="cpu", slug="candidate")

    def reject_corruption(**kwargs):
        assert kwargs["strict_logit_hash"] is True
        return dict(status="verified", verification_digest_sha256="sealed", run_digest_sha256="run",
                    slug="candidate", verifier_version="v1",
                    commit_sha_verified="commit", sampled_public_rows=1, exact_logit_hash_matches=1,
                    sampled_row_checks=[dict(row_id="x", logit_hash_match=True)]) | change

    verifier = NS(VERIFIER_VERSION="v1", verify_submission_fast=reject_corruption,
                  check_submission_receipt_integrity=lambda data: [],
                  compute_verification_digest=lambda receipt: "sealed")
    with pytest.raises(ValueError, match="verify-fast"):
        qm.certify(verifier, payload, pack, None, [0])


def test_reference_rebuilds_complete_batches_for_a_nonsequential_replay():
    worker = object.__new__(qm.Reference)
    worker.batch, worker.identity = 2, {"kv": "fp4", "product_precision": "bf16"}
    worker.device, worker.cfg = "cpu", NS(n_layers=1, index_source_layers=[], index_topk=512)
    worker.model = NS(set_dtype=lambda dtype: nullcontext(), sparse_attn=None)
    pack = NS(rows=[dict(domain=str(i), scored_tokens=1) for i in range(10)],
              tokens=np.arange(30).reshape(10, 3), mask=np.array([[1, 0]] * 10))
    worker.start = lambda ids: [NS(h=t.float().unsqueeze(-1), mix=None) for t in torch.as_tensor(ids).split(2)]
    worker.blocks = lambda states: [NS(hc_pre=lambda h, mix: h, layer_id=0)]
    worker.output = lambda: (torch.nn.Identity(), torch.tensor([[1.], [-1.]]))

    def step(block, state):
        state.h += state.h[:, 0].sum()

    worker.step = step
    full = worker.prepare(pack, range(10))
    assert worker.identity["kv_gate"]["full_vocab_macro_kl"] == 0
    expected = [full(ids, [0]) for ids in pack.tokens]
    replay = worker.prepare(pack, [4, 1])
    assert replay(pack.tokens[4], [0]).tolist() == expected[4].tolist() == [[39., -39.]]
    assert replay(pack.tokens[1], [0]).tolist() == expected[1].tolist() == [[6., -6.]]
    with pytest.raises(ValueError, match="order or mask"):
        worker.prepare(pack, [0])(pack.tokens[0], [1])


def test_kv_switch_leaves_gemm_and_output_round_trips_alone():
    def quant(x, group, fmt, dtype, inplace):
        return x.fill_(group)

    model = NS(act_quant=quant, fp4_act_quant=lambda x, group, inplace: x.fill_(-1))
    with qm.kv_mode(model, "fp8"):
        kv = model.act_quant(torch.zeros(1, 1, 512), 32, "ue8m0", torch.float32, True)
        assert kv[0, 0].tolist() == [64] * 448 + [0] * 64
        assert model.fp4_act_quant(torch.zeros(1, 128), 32, True).mean() == 128
        assert model.act_quant(torch.zeros(1, 1, 512), 32, None, None).mean() == 32
        assert model.act_quant(torch.zeros(1, 1, 8, 512), 32, None, None, True).mean() == 32
    with qm.kv_mode(model, "bf16"):
        assert model.fp4_act_quant(torch.ones(1, 512), 16, True).mean() == 1
    assert model.fp4_act_quant(torch.zeros(1, 128), 32, True).mean() == -1


def test_no_native_fallback_or_empty_census():
    model = NS(modules=lambda: [NS(kv_mxfp8=False, kv_cache_dtype="fp8_ds_mla"), NS(topk_tokens=512, use_fp4_kv=False)])
    qm.check_native_modes(model, "E")
    for arm in ("C", "D"):
        with pytest.raises(ValueError, match="unsupported"):
            qm.check_native_modes(model, arm)
    with pytest.raises(ValueError, match="unsupported"):
        qm.check_native_modes(NS(modules=lambda: []), "E")


@pytest.mark.parametrize("weights,live", [(99999997888, 100537714432), (99999988416, 100537704960)])
def test_native_storage_matches_each_stage_four_rank_exactly(weights, live):
    # TP1 and TP2 counts from the respective Stage 4 serving receipts.
    routes = {"urtq1": {"native": 1, "fallback": 0}}
    assert qm.check_resident(weights, live, routes) == 537716544
    with pytest.raises(ValueError, match="resident delta 1 B"):
        qm.check_resident(weights, live + 1, routes)
    with pytest.raises(ValueError, match="fallback"):
        qm.check_resident(weights, live, routes | {"other": {"fallback": 1}})


def test_native_scoring_captures_only_the_requested_positions_and_restores_replay():
    replay = NS(replay_batch=object())
    original = replay.replay_batch

    class FakeIndexerOp(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.topk_tokens = 4
            self.topk_indices_buffer = torch.full((8, 4), -1, dtype=torch.int32)

        def forward(self, hidden_states):
            n = hidden_states.shape[0]
            self.topk_indices_buffer[:n] = torch.tensor(
                [[9, -1, 2, 5], [7, 0, -1, -1], [-1, -1, -1, -1], [4, 3, 2, 1]], dtype=torch.int32)[:n]
            return self.topk_indices_buffer

    class Model(torch.nn.Module):
        decoder_replay_layers = replay

        def __init__(self):
            super().__init__()
            self.indexer_op = FakeIndexerOp()
            self.observed_topk = None

        def forward(self, input_ids):
            assert replay.replay_batch is None
            assert input_ids.tolist() == [3, 5, 7, 9]
            self.observed_topk = self.indexer_op(input_ids)[:4].clone()
            return input_ids.float().reshape(-1, 1)

        def compute_logits(self, h):
            return h.expand(-1, 129280)

    worker = object.__new__(qm.Native)
    worker.model, worker.tp, worker.sampling = Model(), 1, None
    worker.llm = NS(generate=lambda batch, *_a, **_k: worker.model.forward(torch.tensor(batch[0]["prompt_token_ids"])))
    logits = worker.logits(np.array([3, 5, 7, 9]), np.array([1, 2]))
    assert logits[:, -1].tolist() == [5., 7.]
    assert worker.model.observed_topk.tolist() == [[2, 5, 9, -1], [0, 7, -1, -1], [-1, -1, -1, -1], [1, 2, 3, 4]]
    assert replay.replay_batch is original and "forward" not in vars(worker.model)
    # Hooks must be removed after logits() exits.
    after = worker.model.indexer_op(torch.zeros(4, dtype=torch.int32))[:4]
    assert after[0].tolist() == [9, -1, 2, 5]


def test_source_product_and_kv_deltas_are_separate_and_signed():
    def unique_draw(triples, n_boot, seed):
        # One row per domain gives an exact degenerate bootstrap distribution.
        d = np.mean([c - b for b, c, _ in triples.values()])
        return {"ci95_abs": [d, d]}

    runs = {}
    for product, drift in [("bf16", 0), ("fp8_fp4", .25)]:
        for kv, k in [("fp4", .5), ("fp8", .125), ("bf16", .375)]:
            rows = [dict(domain=i, row_id=i, slice="toy", scored_tokens=1, row_kl=k + drift) for i in range(10)]
            runs[product, kv] = (qm.qm_source_identity(product, kv), rows)
    stats = qm.source_floors(runs, NS(_stratified_macro_bootstrap=unique_draw))
    a = stats["source_floor"]["bf16"]
    assert a["lowest_measured_kv"] == "fp8" and a["kl"] == .125
    assert a["versus_lowest"]["fp4"]["delta_kl"] == .375
    assert stats["fp8_fp4_minus_bf16"]["fp8"]["ci95"] == [.25, .25]


@pytest.mark.parametrize("change", [dict(kv="nf4"), dict(product_precision="fp32"), dict(file="synthetic"),
                                    dict(repo="synthetic/test"), dict(commit="0" * 40), dict(sha256="0" * 64),
                                    dict(pins_sha256="1" * 64), dict(name="synthetic-fp4"), dict(corpus_sha256="0" * 64),
                                    dict(provenance={}), dict(batch=0)])
def test_source_floor_rejects_foreign_evidence_before_pairing(change):
    stamp = dict(prismaquant_commit="a" * 40, image_digest="sha256:" + "b" * 64)
    info = dict(qm.qm_source_identity("fp8_fp4", "fp4"), batch=1, scope="fc70", provenance=stamp, corpus_sha256=qm.PUBLIC)
    with pytest.raises(ValueError, match="arm population"):
        qm.check_arm(info, [], "fc70", stamp)
    with pytest.raises(ValueError, match="source|provenance"):
        qm.check_arm(info | change, [], "fc70", stamp)


def test_batch_runtimes_own_both_reused_index_source_buffers():
    worker = object.__new__(qm.Reference)
    worker.batch, worker.device, worker.cfg = 1, "cpu", NS(hc_mult=2)
    worker.model = NS(make_identity_pre_mix=lambda h, n: None, SharedAttentionRuntime=NS)
    worker.hash = lambda ids, pos: None
    worker.read = lambda keys: {"embed.weight": torch.arange(8.).reshape(8, 1)}
    worker.bf16 = True

    class Source:
        attn, engram = NS(is_kv_source=True), None
        kv, index = torch.zeros(1), torch.zeros(1)

        def __call__(self, h, *args):
            value = h[0, 0, 0, 0].item()
            worker.model.shared_attn.compress_kv = self.kv.fill_(value)
            worker.model.shared_attn.index_k = self.index.fill_(value + 10)
            return h, None

    block = Source()
    a, b = worker.start([[1, 2], [3, 4]])
    for state in (a, b):
        worker.step(block, state)
    assert (a.shared.compress_kv.item(), a.shared.index_k.item()) == (1, 11)
    assert (b.shared.compress_kv.item(), b.shared.index_k.item()) == (3, 13)


def test_sm121_head_tiles_are_bit_exact_with_masked_sparse_slots_and_sinks():
    generator = torch.Generator().manual_seed(131)
    q = torch.randn(1, 3, 64, 512, generator=generator).bfloat16()
    kv = torch.randn(1, 7, 512, generator=generator).bfloat16()
    sink = torch.linspace(-4, 4, 64)
    indices = torch.tensor([[[6, 0, 3], [5, -1, 2], [-1, -1, -1]]])

    def reference(query, keys, bias, positions, scale):
        selected = keys[0, positions.clamp_min(0)].float()
        scores = (query.float().unsqueeze(-2) * selected.unsqueeze(2)).sum(-1) * scale
        scores.masked_fill_(positions.unsqueeze(2) < 0, -torch.inf)
        sinks = bias[None, None, :, None].expand(*scores.shape[:-1], 1)
        mass = torch.cat([scores, sinks], -1).softmax(-1)[..., :-1]
        return (mass.unsqueeze(-1) * selected.unsqueeze(2)).sum(-2).bfloat16()

    def bounded(*args):
        assert args[0].shape[2] == 16 and args[0].is_contiguous()
        return reference(*args)

    model = NS(sparse_attn=bounded, set_dtype=lambda dtype: nullcontext())
    with qm.tiled_prefill(model):
        actual = model.sparse_attn(q, kv, sink, indices, 512 ** -0.5)
    assert torch.equal(actual, reference(q, kv, sink, indices, 512 ** -0.5))
    assert not actual[:, -1].count_nonzero() and model.sparse_attn is bounded


def test_source_products_preserve_lossless_wo_a_and_apply_block_scales():
    worker = object.__new__(qm.Reference)
    worker.device, worker.bf16 = "cpu", True
    w = torch.ones((64, 64), dtype=torch.bfloat16)
    assert worker.weight({"a.wo_a.weight": w}, "a.wo_a") is w
    scale = torch.tensor([[1., 2.], [4., 8.]]).to(torch.float8_e8m0fnu)
    raw = {"q.weight": w.to(torch.float8_e4m3fn), "q.scale": scale}
    result = worker.weight(raw, "q")
    assert result.dtype == torch.bfloat16
    assert result[::32, ::32].tolist() == [[1., 2.], [4., 8.]]
    expert = {"x.weight": torch.full((1, 16), 0x42, dtype=torch.int8), "x.scale": scale[:1, :1]}
    assert worker.weight(expert, "x").tolist() == [[1., 2.] * 16]
    worker.bf16 = False
    assert worker.weight(raw, "q").dtype == torch.float8_e4m3fn
    assert worker.weight(expert, "x").dtype == torch.float4_e2m1fn_x2
    assert torch.equal(worker.weight({"a.wo_a.weight": raw["q.weight"], "a.wo_a.scale": scale}, "a.wo_a"), result)


def test_direct_reads_own_split_tensors_and_hash_the_entire_release(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    shard = tmp_path / "part.safetensors"
    data = dict(marker=torch.tensor(42, dtype=torch.int32), w=torch.arange(125).reshape(5, 25).bfloat16(),
                s=torch.tensor([1., 2.]).to(torch.float8_e8m0fnu), other=torch.tensor([17], dtype=torch.int8))
    save_file(data, shard)
    blob = shard.read_bytes()
    ref = object.__new__(qm.Reference)
    ref.root, ref.index, ref.checked = tmp_path, {k: shard.name for k in data}, set()
    ref.export = dict(files={shard.name: dict(sha256=hashlib.sha256(blob).hexdigest())})
    reads = []

    def rotating(path, spans):
        buf = bytearray(32)
        for lo, hi in spans:
            assert 0 < hi - lo <= 17
            reads.append((lo, hi))
            buf[3:3 + hi - lo] = path.read_bytes()[lo:hi]
            yield buf, 3, hi - lo
        buf[:] = bytes(len(buf))

    monkeypatch.setattr(qm.workers, "STEP", 17)
    monkeypatch.setattr(qm.workers, "direct", rotating)
    result = ref.read(["s", "marker", "w"])
    assert set(result) == {"s", "marker", "w"}
    for key, value in result.items():
        assert value.dtype == data[key].dtype and value.shape == data[key].shape
        assert torch.equal(value.float(), data[key].float())
    assert sum(b - a for a, b in reads) == len(blob)
    reads.clear()
    assert ref.read(["marker"])["marker"].item() == 42
    assert sum(b - a for a, b in reads) == 4
    ref.checked.clear()
    save_file(dict(data, other=torch.tensor([18], dtype=torch.int8)), shard)
    with pytest.raises(ValueError, match="PQX file"):
        ref.read(["marker"])
    assert not ref.checked


@pytest.mark.parametrize("kv", ["fp8", "bf16"])
def test_full_standard_handoff_releases_l00_before_l01_allocation(kv):
    class ReachedL01(Exception):
        pass

    ref = object.__new__(qm.Reference)
    ref.identity = qm.qm_source_identity("bf16", kv)
    ref.batch, ref.device, ref.cfg = 4, "cpu", NS(n_layers=40, index_source_layers=[])
    ref.model = NS(set_dtype=lambda dtype: nullcontext(), sparse_attn=None, act_quant=None, fp4_act_quant=None)
    ref.layout, ref.layers = NS(layer_ids=()), [0, 1]
    pack = NS(rows=range(210), tokens=np.zeros((210, 2048), dtype=int), mask=np.ones((210, 2047), dtype=bool))
    ref.start = lambda tokens: [qm.State(torch.empty((*ids.shape, 4, 5120), dtype=torch.bfloat16, device="meta"),
                                        None, NS(), None) for ids in torch.as_tensor(tokens).split(ref.batch)]
    previous, residuals = [], []
    prefetched = Event()

    def read(layer):
        raw = torch.empty(1)
        if layer == 1:
            prefetched.set()
        return raw

    def step(block, state):
        assert prefetched.wait(30) and previous[-1]() is None
        state.h = torch.empty_like(state.h)
        residuals.append(weakref.ref(state.h))

    def build(layer, raw):
        assert all(handle() is None for handle in previous)
        block = torch.nn.Module()
        block.layer_id = layer
        block.experts = torch.nn.Parameter(torch.empty((384, 3, 2304, 5120), dtype=torch.bfloat16, device="meta"))
        if layer == 0:
            previous.extend(map(weakref.ref, (block, block.experts, raw)))
            return block
        streams = [r() for r in residuals]
        assert sum(len(h) for h in streams) == 420
        assert len(set(map(id, streams))) == len(streams)
        lower = block.experts.nbytes + sum(h.nbytes for h in streams)
        assert lower == 62_411_243_520
        budget = qm.dag.booking(True, 32 << 30, 76 << 30)
        sample = dict(cgroup_peak_bytes=1, cgroup_file_bytes=0, rss_bytes=1, gpu_envelope_bytes=lower,
                      combined_bytes=1 + lower, booked_gib=108)
        assert qm.dag.check_memory(sample, budget)["gpu_envelope_bytes"] == lower
        raise ReachedL01

    ref.read, ref.block, ref.step = read, build, step
    with pytest.raises(ReachedL01):
        ref.prepare(pack, range(210))


def test_engram_prefetch_reads_only_unique_rows_and_preserves_repeated_hashes(tmp_path, monkeypatch):
    from safetensors.torch import save_file
    from prismaquant import io_rs

    name = "layers.0.engram.embed."
    shard = tmp_path / "table.safetensors"
    data = {name + "weight": torch.arange(8.).reshape(-1, 1).repeat(1, 32).to(torch.float8_e4m3fn),
            name + "scale": torch.ones(8, 1).to(torch.float8_e8m0fnu)}
    save_file(data, shard)
    reads, drops = [], []

    def read(buffers, spans):
        for fd, offset, plane, start, size in spans:
            reads.append(size)
            memoryview(buffers[plane]).cast("B")[start:start + size] = os.pread(fd, size, offset)

    monkeypatch.setattr(io_rs, "pread_batch", read)
    monkeypatch.setattr(qm.workers, "_drop_page_cache", drops.append)
    worker = object.__new__(qm.Reference)
    worker.source_root, worker.export, worker.batch = tmp_path, None, 1
    worker.source_index = {k: shard.name for k in data}
    worker.layout = NS(layer_ids=(0,), num_embeddings=(8,), head_dim=32)
    worker.block, worker.layers = lambda i, raw: raw, [[]]
    states = [NS(hashes=torch.tensor([[[[6, 2, 6]]]])), NS(hashes=torch.tensor([[[[2, 6, 2]]]]))]
    raw, = worker.blocks(states)
    assert sum(reads) == 2 * (32 + 1)
    assert drops == [shard]
    assert [raw[name + "weight"].float()[s.hashes.flatten(), 0].tolist() for s in states] == [[6, 2, 6], [2, 6, 2]]


def test_kv_gate_compares_same_product_on_scored_tokens_only():
    ref = object.__new__(qm.Reference)
    ref.device, ref.batch = "cpu", 3
    ref.cfg = NS(n_layers=3, index_source_layers=[2], index_topk=512)
    ref.identity = dict(kv="bf16", product_precision="bf16")
    ref.model = NS(set_dtype=lambda dtype: nullcontext(), sparse_attn=None, act_quant=None, fp4_act_quant=None)
    pack = NS(rows=[dict(domain=str(i), scored_tokens=1) for i in range(10)],
              tokens=np.zeros((10, 2)), mask=np.ones((10, 1)))
    ref.start = lambda ids: [qm.State(t.unsqueeze(-1).float(), None, NS(), None) for t in torch.as_tensor(ids).split(3)]
    ref.blocks = lambda states: [NS(layer_id=2, hc_pre=lambda h, mix: h)]
    ref.output = lambda: (torch.nn.Identity(), torch.tensor([[1.], [0.]]))

    def step(block, state):
        original = ref.model.act_quant is None
        ids = [[2, 4, -1], [3, 2, 1]] if original else [[4, 8, -1], [1, 2, 3]]
        state.shared.topk_idxs = torch.tensor(ids).repeat(len(state.h), 1, 1)
        if not original:
            state.h = state.h + torch.tensor([[2.], [123.]])

    ref.step = step
    ref.prepare(pack, range(10))
    gate = ref.identity["kv_gate"]
    assert gate["full_vocab_macro_kl"] == pytest.approx(math.log(math.cosh(1)), abs=1e-15)
    assert gate["index_sources"] == {"2": dict(slots=20, matches=10, overlap=.5)}


def test_campaign_builds_deterministic_arms_and_isolated_gpu_requests(tmp_path):
    from prismaquant.fleet_defaults import BUILTIN_FLEET
    from prismaquant.pqx_dsv41_workers import _qm_container

    cfg = dict(groups=["E", "B", "A", "ablation"], hosts=["sparky"], scope="fc70", walltime_s=3600,
               runner_root=str(tmp_path), pack="/pack", deps="/deps", io_rs="/io", image="registry/cached",
               quantmark="/qm", image_digest="sha256:" + "a" * 64)
    (tmp_path / "lib").mkdir()
    for name in ("pq-flux-run", "lib/podman-nvidia.sh"):
        (tmp_path / name).write_text("#!/bin/sh")
    cfg["runner_sha256"] = qm.dag.tree_sha(tmp_path)
    bounds = dict(sparky=dict(host_limit_bytes=24 << 30, vram_limit_bytes=64 << 30))
    execution = dict(commit="b" * 40, resources=dict(output_bytes=4096),
                     memory_bounds={"qm_" + group: bounds for group in cfg["groups"]})
    docs = dict(qm=cfg, pins_file="/pins", execution=execution,
                pins=dict(fleet=dict(sparky=dict(kind="spark")), shared_source=dict(path="/model")))

    def graph():
        return qm.dag.graph(docs, tmp_path, "dsv41_qm", BUILTIN_FLEET, {}, ("python",), object)

    g = graph()
    assert len(g.nodes) == 26 and len(g.parents["dsv41_qm[E]"]) == 7
    assert len(g.parents["dsv41_qm[A-bf16-bf16]"]) == 5
    layers = {f"dsv41_qm[L{layer:02d}-{rate}]" for layer in range(6) for rate in (1, 2, 3)}
    assert all(not g.parents[name] for name in layers)
    key = "dsv41_qm[A-bf16-fp8]"
    job = g.bind(key, {}, {})
    assert graph().bind(key, {}, {}).spec.node_key == job.spec.node_key
    node = g.nodes[key]
    req = node.resource_req
    assert (req.gpus, req.exclusive, req.memory_gib, req.walltime_s) == (1, "gb10", 88, 3600)
    spec = node.bind_host(job.request, ("sparky",))["spec"]
    cmd = _qm_container(spec, tmp_path / "out", tmp_path, "qm")
    assert cmd[1:3] == ["--profile", "gpu-eval"] and cmd.count("--rw-mount") == 2
    assert "/model:/model" in cmd and "/pack:/pack/full_standard" in cmd
    assert cmd[-6:] == ["--arm", "A", "--product-precision", "bf16", "--kv", "fp8"]
    (tmp_path / "pq-flux-run").write_text("changed")
    with pytest.raises(ValueError, match="runner changed"):
        _qm_container(spec, tmp_path / "out", tmp_path, "qm")
    cfg["groups"] = ["D"]
    with pytest.raises(ValueError, match="unsupported Spark"):
        graph()


def test_load_release_and_resident_accept_pin_mxl1_and_reject_mismatches(tmp_path):
    from prismaquant.pqx_runtime import PIN_MXL1, PIN_V2

    def make_export(root, *, runtime_pin, must_understand, cfg_tokens=None, has_mxl1_leaf=None, topology="tp1"):
        rel = root / "release"
        rel.mkdir(parents=True)
        cfg = rel / "config.json"
        qm.dag.write_dsv41_json(cfg, dict(quantization_config=dict(
            must_understand=must_understand if cfg_tokens is None else cfg_tokens)))
        cfg_sha = hashlib.sha256(cfg.read_bytes()).hexdigest()
        index = rel / "model.safetensors.index.json"
        leaf = ("dsv41_mxl1_v1" in must_understand) if has_mxl1_leaf is None else has_mxl1_leaf
        wmap = {"layers.2.ffn.experts.17.w1.mxl1_trellis": "shard0.safetensors"} if leaf else {
            "layers.0.attn.wq.ext.trellis": "shard0.safetensors"}
        qm.dag.write_dsv41_json(index, dict(weight_map=wmap))
        idx_sha = hashlib.sha256(index.read_bytes()).hexdigest()
        sums = rel / "SHA256SUMS"
        sums.write_text(f"{cfg_sha}  config.json\n{idx_sha}  model.safetensors.index.json\n")
        sums_sha = hashlib.sha256(sums.read_bytes()).hexdigest()
        doc = dict(source_sha256=qm.EXPORT_SOURCE, topology=topology, runtime=runtime_pin,
                   must_understand=must_understand,
                   files={"config.json": dict(sha256=cfg_sha),
                          "model.safetensors.index.json": dict(sha256=idx_sha)},
                   serve=dict(env=dict(PQX_RELEASE_SHA256=sums_sha)))
        exp = root / "export.json"
        qm.dag.write_dsv41_json(exp, doc)
        return root, hashlib.sha256(exp.read_bytes()).hexdigest()

    base_tp1 = ["urtq1", "moe_reference_boundaries"]
    r1, s1 = make_export(tmp_path / "mxl1_v10", runtime_pin=PIN_MXL1, must_understand=base_tp1 + ["dsv41_mxl1_v1"])
    assert qm.load_release(r1, s1)["runtime"] == PIN_MXL1
    r2, s2 = make_export(tmp_path / "mxl1_zero_leaves", runtime_pin=PIN_MXL1,
                         must_understand=base_tp1 + ["urtq1_quarter_rates_v1"])
    assert qm.load_release(r2, s2)["runtime"] == PIN_MXL1
    r3, s3 = make_export(tmp_path / "v2_ok", runtime_pin=PIN_V2, must_understand=base_tp1 + ["urtq1_quarter_rates_v1"])
    assert qm.load_release(r3, s3)["runtime"] == PIN_V2
    r4, s4 = make_export(tmp_path / "v2_with_mxl1", runtime_pin=PIN_V2, must_understand=base_tp1 + ["dsv41_mxl1_v1"])
    with pytest.raises(ValueError, match="PQX source, release or runtime"):
        qm.load_release(r4, s4)
    for tag, kw, msg in (
        ("dup", dict(must_understand=["urtq1", "urtq1", "moe_reference_boundaries"]), "PQX must_understand"),
        ("unknown", dict(must_understand=base_tp1 + ["bogus_token"]), "PQX must_understand"),
        ("cfg_drift", dict(must_understand=base_tp1 + ["dsv41_mxl1_v1"], cfg_tokens=base_tp1), "PQX must_understand"),
        ("no_leaf", dict(must_understand=base_tp1 + ["dsv41_mxl1_v1"], has_mxl1_leaf=False), "MXL1 leaves differ"),
        ("extra_leaf", dict(must_understand=base_tp1, has_mxl1_leaf=True), "MXL1 leaves differ"),
    ):
        bad_r, bad_s = make_export(tmp_path / tag, runtime_pin=PIN_MXL1, **kw)
        with pytest.raises(ValueError, match=msg):
            qm.load_release(bad_r, bad_s)

    weights, live = 99999997888, 100537714432
    routes = {"urtq1": {"native": 2, "plain": 0, "fallback": 0}, "mxl1": {"native": 5, "plain": 0, "fallback": 0}}
    assert qm.check_resident(weights, live, routes, mxl1_selected=True) == 537716544
    with pytest.raises(ValueError, match="MXL1 route census differs"):
        qm.check_resident(weights, live, {"urtq1": {"native": 2, "plain": 0, "fallback": 0}}, mxl1_selected=True)
    with pytest.raises(ValueError, match="MXL1 route census differs"):
        qm.check_resident(weights, live, routes, mxl1_selected=False)
    with pytest.raises(ValueError, match="no native mxl1 route"):
        qm.check_resident(weights, live, {"urtq1": {"native": 2, "plain": 0, "fallback": 0},
                                          "mxl1": {"native": 0, "plain": 0, "fallback": 0}}, mxl1_selected=True)
    with pytest.raises(ValueError, match="non-native mxl1 route"):
        qm.check_resident(weights, live, {"urtq1": {"native": 2, "fallback": 0},
                                          "mxl1": {"native": 5, "plain": 1, "fallback": 0}}, mxl1_selected=True)


def test_reference_weight_decodes_mxl1_to_independent_bf16_oracle_and_rejects_bad_plane():
    import struct

    # Independently derived 16x32 canonical MXL1 plane: rows 0..7 use e=127 (unit=1, stretch=4.0),
    # rows 8..15 use e=128 (unit=2, stretch=10.0), selector bits 0xFF00 for the single 16-row group.
    # Tile 0 (k=0..15) is all-zero -> state 0x0000 -> codebook[0] = -1.5068359375 -> E2M1 -6.0 (* unit -> -6.0, -12.0).
    # Tile 1 (k=16..31) is all-ones -> state 0xFFFF -> codebook[414] = -0.1671142578 -> value -0.6685 -> -0.5 (*1 = -0.5)
    # on rows 0..7, and value -0.8356 -> -1.0 (*2 = -2.0) on rows 8..15.
    header = struct.pack("<4s4BII2f", b"MXL1", 127, 2, 127, 128, 16, 32, 4.0, 10.0)
    page = struct.pack("<IIH", 0, 0, 0xFF00) + bytes(62)
    plane = torch.frombuffer(bytearray(header + page), dtype=torch.int16).clone()
    trellis = torch.empty((2, 1, 52), dtype=torch.int16)
    trellis[0].zero_()
    trellis[1].fill_(-1)
    expected = torch.empty((16, 32), dtype=torch.bfloat16)
    expected[:8, :16] = -6.0
    expected[:8, 16:] = -0.5
    expected[8:, :16] = -12.0
    expected[8:, 16:] = -2.0

    key = "layers.2.ffn.experts.17.w1"
    worker = object.__new__(qm.Reference)
    worker.device, worker.bf16 = "cpu", True
    actual = worker.weight({f"{key}.mxl1_trellis": trellis, f"{key}.mxl1_plane": plane}, key)
    assert actual.dtype == torch.bfloat16 and actual.shape == (16, 32)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))

    bad_plane = struct.pack("<4s4BIIf", b"MXL1", 127, 1, 127, 127, 32, 32, 4.0) + bytes(72)
    with pytest.raises(ValueError, match="MXL1"):
        qm.render_mxl1_weight({f"{key}.mxl1_trellis": trellis,
                               f"{key}.mxl1_plane": torch.frombuffer(bytearray(bad_plane), dtype=torch.int16).clone()},
                              key, "cpu")
    with pytest.raises(ValueError, match="MXL1 rate"):
        qm.render_mxl1_weight({f"{key}.mxl1_trellis": trellis[..., :32], f"{key}.mxl1_plane": plane}, key, "cpu")


def test_sort_valid_topk_indices_canonicalizes_preserves_dtype_and_max_int():
    raw = torch.tensor([[12, -1, 0, 5, -1], [-1, -1, -1, -1, -1], [3, 1, 4, 1, 5]], dtype=torch.int32)
    ordered = qm.sort_valid_topk_indices(raw)
    assert ordered.dtype == torch.int32
    assert ordered.tolist() == [[0, 5, 12, -1, -1], [-1, -1, -1, -1, -1], [1, 1, 3, 4, 5]]
    assert torch.equal(qm.sort_valid_topk_indices(ordered), ordered)

    # Valid index equal to iinfo.max must NOT be mistaken for a -1 sentinel.
    edge_i8 = torch.tensor([127, -1, 0, -1, 127], dtype=torch.int8)
    assert qm.sort_valid_topk_indices(edge_i8).tolist() == [0, 127, 127, -1, -1]
    assert qm.sort_valid_topk_indices(edge_i8).dtype == torch.int8

    # Empty tensors and 3D shapes pass cleanly.
    for shape in ((0, 4), (2, 0)):
        empty = torch.empty(shape, dtype=torch.int32)
        assert qm.sort_valid_topk_indices(empty).shape == shape
    cube = torch.tensor([[[4, -1, 2]], [[1, 0, -1]]], dtype=torch.int32)
    assert qm.sort_valid_topk_indices(cube).tolist() == [[[2, 4, -1]], [[0, 1, -1]]]

    for bad in (torch.tensor([1.0, 2.0]), torch.tensor([True, False]), torch.tensor([1, 2], dtype=torch.uint8), torch.tensor(3, dtype=torch.int32)):
        with pytest.raises(ValueError, match="signed integer tensor"):
            qm.sort_valid_topk_indices(bad)


def test_canonical_sparse_indexer_order_hooks_leaf_ops_and_fails_closed():
    class LeafIndexer(torch.nn.Module):
        def __init__(self, k=4, rows=6):
            super().__init__()
            self.topk_tokens = k
            self.topk_indices_buffer = torch.full((rows, k), 99, dtype=torch.int32)

        def forward(self, hidden_states, *, mode="full"):
            n = min(hidden_states.shape[0], self.topk_indices_buffer.shape[0])
            self.topk_indices_buffer[:n] = torch.tensor([[8, -1, 3, 1], [2, 0, -1, -1]], dtype=torch.int32)[:n]
            if mode == "detach":
                return self.topk_indices_buffer.clone()
            if mode == "none":
                return None
            if mode == "slice":
                return self.topk_indices_buffer[:n]
            return self.topk_indices_buffer

    class WrapperIndexer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.indexer_op = LeafIndexer()
            self.topk_tokens = self.indexer_op.topk_tokens
            self.topk_indices_buffer = self.indexer_op.topk_indices_buffer

        def forward(self, hidden_states):
            return self.indexer_op(hidden_states)

    class TwoIndexerModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.wrapped = WrapperIndexer()
            self.direct = LeafIndexer()

    model = TwoIndexerModel()
    found = qm.sparse_attn_indexers(model)
    assert found == [model.wrapped.indexer_op, model.direct]

    x = torch.zeros((2, 8))
    with qm.canonical_sparse_indexer_order(model):
        out_a = model.wrapped(x)
        out_b = model.direct(hidden_states=x)
    assert out_a[:2].tolist() == [[1, 3, 8, -1], [0, 2, -1, -1]]
    assert out_b[:2].tolist() == [[1, 3, 8, -1], [0, 2, -1, -1]]
    # Untouched tail rows beyond n must not be modified.
    assert (out_a[2:] == 99).all() and (out_b[2:] == 99).all()
    # Hooks removed on exit.
    assert model.direct(x)[0].tolist() == [8, -1, 3, 1]

    # Hook also handles both out is None (pure in-place op) and sliced-view returns sharing topk_indices_buffer storage.
    for mode in ("none", "slice"):
        single = LeafIndexer()
        with qm.canonical_sparse_indexer_order(single):
            ret = single(x, mode=mode)
        assert single.topk_indices_buffer[:2].tolist() == [[1, 3, 8, -1], [0, 2, -1, -1]]
        assert (single.topk_indices_buffer[2:] == 99).all()
        if mode == "slice":
            assert ret.tolist() == [[1, 3, 8, -1], [0, 2, -1, -1]]
        else:
            assert ret is None

    # Partial execution fails closed.
    with pytest.raises(ValueError, match="only 1/2 SparseAttnIndexer"):
        with qm.canonical_sparse_indexer_order(model):
            model.wrapped(x)

    # Exception inside block propagates and cleans up hooks.
    with pytest.raises(RuntimeError, match="boom"):
        with qm.canonical_sparse_indexer_order(model):
            model.wrapped(x)
            raise RuntimeError("boom")
    assert model.direct(x)[0].tolist() == [8, -1, 3, 1]

    # Detached output tensor fails closed.
    with pytest.raises(ValueError, match="detached from topk_indices_buffer"):
        with qm.canonical_sparse_indexer_order(model):
            model.direct(x, mode="detach")

    # Undersized buffer fails closed.
    small = LeafIndexer(k=4, rows=1)
    with pytest.raises(ValueError, match="output shape smaller"):
        with qm.canonical_sparse_indexer_order(small):
            small.topk_indices_buffer = torch.zeros((1, 4), dtype=torch.int32)
            small(torch.zeros((2, 8)))

    # Model with zero indexers fails closed.
    with pytest.raises(ValueError, match="missing SparseAttnIndexer"):
        with qm.canonical_sparse_indexer_order(torch.nn.Linear(4, 4)):
            pass


def test_rejected_quantmark_run_preserves_diagnostics_without_writing_out(tmp_path, monkeypatch):
    assert qm.rejected_output_path(tmp_path / "arm_e.json") == tmp_path / "arm_e.rejected.json"
    assert qm.rejected_output_path(tmp_path / "arm_e") == tmp_path / "arm_e.rejected.json"
    assert qm.rejected_output_path(tmp_path / "arm_e.v2") == tmp_path / "arm_e.v2.rejected.json"
    assert qm.rejected_output_path(tmp_path / "arm_e.rejected.json") == tmp_path / "arm_e.rejected.rejected.json"
    assert qm.rejected_output_path(tmp_path / ".rejected.json") == tmp_path / ".rejected.rejected.json"
    assert qm.rejected_output_path(tmp_path / ".json") == tmp_path / ".json.rejected.json"

    pack = qm.Pack({}, [dict(row_id="r0")], None, None, None, None)
    payload = dict(run_digest_sha256="run", commit_sha="commit", hardware="cpu", slug="ds41-e-fp8_ds_mla",
                   macro_all_kl=0.270396, by_domain={"code": {"mean_kl": 0.3}}, row_receipts=[dict(row_id="r0", row_kl=0.27)])
    rejected_receipt = dict(
        status="rejected", rejection_reasons=["public_row_logit_hash_mismatch"],
        verification_digest_sha256="sealed", run_digest_sha256="run", slug="ds41-e-fp8_ds_mla",
        verifier_version="v1", commit_sha_verified="commit", sampled_public_rows=1, exact_logit_hash_matches=0,
        sampled_row_checks=[dict(row_id="r0", logit_hash_match=False, abs_kl_diff=2.4e-4)],
    )
    verifier = NS(
        VERIFIER_VERSION="v1",
        verify_submission_fast=lambda **kwargs: rejected_receipt,
        check_submission_receipt_integrity=lambda data: [],
        compute_verification_digest=lambda receipt: "sealed",
    )

    out_path = tmp_path / "arm_e.json"
    diag_path = qm.rejected_output_path(out_path)
    with pytest.raises(ValueError, match="verify-fast rejected"):
        qm.certify(verifier, payload, pack, None, [0], on_rejected=lambda doc: qm.dag.write_dsv41_json(diag_path, doc))
    assert not out_path.exists()
    assert diag_path.exists()
    saved = qm.dag.read(diag_path)
    assert saved["status"] == "rejected"
    assert saved["macro_all_kl"] == 0.270396
    assert saved["verification"] == rejected_receipt
    assert "verify-fast rejected" in saved["rejection_error"]
    assert "status" not in payload  # Caller's payload was not mutated in place.

    # configure() refuses to run when a stale rejected diagnostic already exists alongside --out.
    with pytest.raises(ValueError, match="output/rejected paths must be new"):
        qm.configure(NS(batch=1, out=out_path, prismaquant_commit="a" * 40, image_digest="sha256:" + "b" * 64, arm="E"))

    # Diagnostic write failure must never mask the original verification failure.
    def fail_write(_doc):
        raise OSError("disk full")

    with pytest.raises(ValueError, match="verify-fast rejected"):
        qm.certify(verifier, payload, pack, None, [0], on_rejected=fail_write)

    # End-to-end main() wiring: RANK=0 writes ONLY <stem>.rejected.json (never --out or .memory.json); RANK=1 writes nothing.
    for rank in ("0", "1"):
        run_out = tmp_path / f"main_rank{rank}.json"
        run_diag = qm.rejected_output_path(run_out)
        run_mem = run_out.with_suffix(".memory.json")

        def fake_configure(args):
            args.device = torch.device("cpu")
            args.provenance = dict(prismaquant_commit=args.prismaquant_commit, image_digest=args.image_digest)

        def fake_score(pk, bk, ver, cmp_, refs, stq, against, *, on_rejected=None):
            return qm.certify(ver, payload, pk, None, [0], on_rejected=on_rejected)

        with monkeypatch.context() as mp:
            mp.setenv("RANK", rank)
            mp.setattr(qm, "configure", fake_configure)
            mp.setattr(qm, "quantmark", lambda: (verifier, None))
            mp.setattr(qm.Pack, "load", staticmethod(lambda *a, **k: qm.Pack({}, [dict(row_id="r0")], None, None, None, torch.zeros((1, 1)))))
            mp.setattr(qm, "Reference", lambda args, exp: NS())
            mp.setattr(qm, "score_quantmark_arm", fake_score)
            with pytest.raises(ValueError, match="verify-fast rejected"):
                qm.main(["--arm", "A", "--prismaquant-commit", "a" * 40, "--image-digest", "sha256:" + "b" * 64, "--out", str(run_out)])
        assert not run_out.exists() and not run_mem.exists()
        if rank == "0":
            assert run_diag.exists()
            doc = qm.dag.read(run_diag)
            assert doc["status"] == "rejected" and doc["macro_all_kl"] == 0.270396 and doc["verification"] == rejected_receipt
        else:
            assert not run_diag.exists()
