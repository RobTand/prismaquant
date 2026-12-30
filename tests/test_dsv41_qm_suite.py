"""One CPU and 2 GiB including Torch. No network or shared model is required."""

import hashlib
import math
from contextlib import nullcontext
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
    worker.batch, worker.identity = 2, {"kv": "fp4"}
    worker.model = NS(set_dtype=lambda dtype: nullcontext())
    pack = NS(rows=range(5), tokens=np.arange(15).reshape(5, 3), mask=np.array([[1, 0]] * 5))
    worker.start = lambda ids: [NS(h=t.float().unsqueeze(-1), mix=None) for t in torch.as_tensor(ids).split(2)]
    worker.blocks = lambda states: [NS(hc_pre=lambda h, mix: h)]
    worker.output = lambda: (torch.nn.Identity(), torch.tensor([[1.], [-1.]]))

    def step(block, state):
        state.h += state.h[:, 0].sum()

    worker.step = step
    full = worker.prepare(pack, range(5))
    expected = [full(ids, [0]) for ids in pack.tokens]
    replay = worker.prepare(pack, [4, 1])
    assert replay(pack.tokens[4], [0]).tolist() == expected[4].tolist() == [[24., -24.]]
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

    class Model:
        decoder_replay_layers = replay

        def forward(self, input_ids):
            assert replay.replay_batch is None
            assert input_ids.tolist() == [3, 5, 7, 9]
            return input_ids.float().reshape(-1, 1)

        def compute_logits(self, h):
            return h.expand(-1, 129280)

    worker = object.__new__(qm.Native)
    worker.model, worker.tp, worker.sampling = Model(), 1, None
    worker.llm = NS(generate=lambda batch, *_a, **_k: worker.model.forward(torch.tensor(batch[0]["prompt_token_ids"])))
    logits = worker.logits(np.array([3, 5, 7, 9]), np.array([1, 2]))
    assert logits[:, -1].tolist() == [5., 7.]
    assert replay.replay_batch is original and "forward" not in vars(worker.model)
