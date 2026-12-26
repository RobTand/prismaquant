"""One CPU, 2 GiB per worker. No network, /mnt/shared, or GPU. Seeds are fixed."""
from dataclasses import replace
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest
from safetensors.torch import save_file
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from prismaquant import pact_qad as qad, pact_qad_diag_sv as diag, pact_qad_mtp as mtpqad
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, file_sha256hex
from prismaquant.on_policy_verify import completion_mask_sha256
from prismaquant.tensor_digests import token_ids_int32_sha256

D, V, L, SHARD = 64, 16, 12, "model.safetensors"
FIT = mtpqad.MtpQadConfig(steps=24, grad_accum_steps=2, learning_rate=.02, seed=463)
BODY_WIRE, MTP_WIRE = "model.layers.0.proj.wire_bytes", "mtp.layers.0.proj.wire_bytes"
RETAINED = {f"mtp.{name}.weight" for name in ("fc_embedding", "fc_hidden", "norm", "pre_fc_norm_embedding",
                                              "pre_fc_norm_hidden")}
CHECKPOINTING = []


@pytest.fixture(autouse=True)
def deterministic():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(6463)
            yield
    finally:
        torch.set_num_threads(threads)


class Shift(nn.Module):
    """Mix each token with the one before it, so a body state depends on two tokens."""
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(D, D, bias=False)

    def forward(self, x):
        return x + self.proj(nn.functional.pad(x[:, :-1], (0, 0, 1, 0)))


class Body(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = SimpleNamespace(**config)
        self.model = nn.Module()
        self.model.embed_tokens, self.model.norm = nn.Embedding(V, D), nn.RMSNorm(D)
        self.model.layers = nn.ModuleList([Shift()])
        self.lm_head = nn.Linear(D, V, bias=False)
        self.bfloat16()

    def forward(self, input_ids, use_cache=True):
        assert not use_cache
        return self.lm_head(self.model.norm(self.model.layers[0](self.model.embed_tokens(input_ids)))).float()


class Mtp(nn.Module):
    """A Qwen3.5-shaped draft step with the three-argument forward."""
    def __init__(self):
        super().__init__()
        self.pre_fc_norm_embedding, self.pre_fc_norm_hidden, self.norm = nn.RMSNorm(D), nn.RMSNorm(D), nn.RMSNorm(D)
        self.fc_embedding, self.fc_hidden = nn.Linear(D, D, bias=False), nn.Linear(D, D, bias=False)
        self.layers = nn.ModuleList([nn.Module()])
        self.layers[0].proj = nn.Linear(D, D, bias=False)
        self.checkpointing = None

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs):
        self.checkpointing = gradient_checkpointing_kwargs
        CHECKPOINTING.append(gradient_checkpointing_kwargs)

    def step(self, embeds, hidden):
        h = self.fc_embedding(self.pre_fc_norm_embedding(embeds)) + self.fc_hidden(self.pre_fc_norm_hidden(hidden))
        return self.norm(h + self.layers[0].proj(h))

    def forward(self, inputs_embeds, body_hidden_states, position_ids):
        if self.training and self.checkpointing:
            return checkpoint(self.step, inputs_embeds, body_hidden_states, **self.checkpointing)
        return self.step(inputs_embeds, body_hidden_states)


def make_profile(*, has_mtp=True, prefix="mtp.", build=Mtp, residual=False):
    return SimpleNamespace(name="mtp-test", has_mtp=lambda: has_mtp, mtp_source_prefix=lambda: prefix,
                           mtp_body_hidden=lambda r, head: r if residual else head,
                           build_mtp_module=lambda _config: build and build())


PROFILE = make_profile()


def write_split(path, ids, **masks):
    path.mkdir()
    save_file(dict(input_ids=ids, **masks), path / "ids.safetensors")
    doc = dict(rows=ids.size(0), seq_len=ids.size(1), row_sha256=[token_ids_int32_sha256([row]) for row in ids],
               packed_ids_sha256=token_ids_int32_sha256(ids), ids_file_sha256=file_sha256hex(path / "ids.safetensors"))
    if (mask := masks.get("completion_mask")) is not None:
        doc.update(completion_mask_sha256=completion_mask_sha256(mask), completion_tokens=int(mask.sum()),
                   prompt_tokens=int((~mask).sum()))
    (path / "manifest.json").write_bytes(codec.encoded(doc))
    return path


class Exact(nn.Module):
    """x_{s+1} = x_s + 3 (mod V). Each input alone gives 8 * e(x_{t+1}); a shifted input breaks the match."""
    def forward(self, inputs_embeds, body_hidden_states, position_ids):
        self.seen = position_ids
        rolled = torch.cat((body_hidden_states[..., :V].roll(3, -1), body_hidden_states[..., V:]), -1)
        return 4 * (inputs_embeds + rolled)


class Exact5(Exact):
    """The Qwen3.5 MtpModule signature."""
    def forward(self, inputs_embeds, body_hidden_states, position_embeddings, causal_mask, position_ids):
        out = super().forward(inputs_embeds, body_hidden_states, position_ids)
        self.seen = position_embeddings, causal_mask, position_ids
        return out


class Body16(Body):
    """BF16 logits make the top-k extraction use two token chunks."""
    def forward(self, input_ids, use_cache=True):
        return super().forward(input_ids, use_cache).bfloat16()


class Rotary(nn.Module):
    def forward(self, x, positions):
        return positions


@pytest.mark.parametrize("five", [False, True])
def test_token_and_mask_alignment(five, monkeypatch):
    fake = ModuleType("transformers.masking_utils")
    fake.create_causal_mask = lambda *, config, inputs_embeds, attention_mask, position_ids, cache: ("mask", config)
    monkeypatch.setitem(sys.modules, "transformers.masking_utils", fake)
    model = Body16({})
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.model.norm.weight.fill_(1)
        model.model.embed_tokens.weight[:, :V] = torch.eye(V)
        model.lm_head.weight[:, :V] = torch.eye(V).roll(3, 0)
    model.model.norm.eps = 0.  # norm(e_i) = 8 e_i exactly
    model.mtp = Exact5() if five else Exact()
    model.model.rotary_emb = Rotary()
    ids = (torch.arange(L) * 3 + torch.tensor([[1], [6]])) % V
    valid = torch.ones(2, L - 1, dtype=torch.bool)
    valid[0, 4] = False
    completion = torch.ones(2, L, dtype=torch.bool)
    completion[1, :5] = False
    window = mtpqad.MtpWindow("w", ids, valid, completion)
    profile = make_profile(residual=True)
    sample = mtpqad.draft_sample(model, profile, window, FIT)
    assert torch.equal(sample.input_ids.next_ids, ids[:, 1:-1])
    assert torch.equal(sample.input_ids.body_hidden, model.model.embed_tokens(ids[:, :-2]))
    body = model(ids[:, :-1], use_cache=False)[:, 1:].float()
    assert torch.equal(sample.teacher, body)
    assert torch.equal(sample.mask, valid[:, 1:] & completion[:, 2:]) and sample.mask.sum() == 2 * (L - 2) - 4
    draft = mtpqad.MtpDraft(model, "mtp.")
    logits = draft(sample.input_ids).float()
    assert torch.equal(logits, sample.teacher) and torch.equal(logits.argmax(-1), ids[:, 2:])
    assert (logits.argmax(-1) != ids[:, 1:-1]).all() and (logits.argmax(-1)[:, :-1] != ids[:, 3:]).all()
    positions = torch.arange(L - 2).expand(2, -1)
    if five:
        rope, mask, seen = model.mtp.seen
        assert torch.equal(rope, positions.view(1, 2, L - 2).expand(3, 2, L - 2)) and mask == ("mask", model.config)
        assert torch.equal(seen, positions)
    else:
        assert torch.equal(model.mtp.seen, positions)
    top = mtpqad.draft_sample(model, profile, window, replace(FIT, teacher_top_k=2)).teacher
    assert torch.equal(top.indices[..., 0], ids[:, 2:]) and top.temperature == 1
    assert torch.equal(top.log_probs, body.double().log_softmax(-1).topk(2).values.float())
    agree, accept = mtpqad.draft_agreement(logits, top, mask=sample.mask)
    assert agree.all() and torch.allclose(accept, torch.ones_like(accept))
    with pytest.raises(ValueError, match="teacher_top_k"):
        mtpqad.draft_sample(model, profile, window, replace(FIT, teacher_top_k=V))
    for kwargs, message in ((dict(input_ids=ids[:, :2]), "length > 2"), (dict(valid_mask=valid[:, 1:]), "valid_mask"),
                            (dict(completion_mask=completion.int()), "completion_mask"),
                            (dict(completion_mask=completion & False), "empty MTP token mask")):
        with pytest.raises(ValueError, match=message):
            replace(window, **dict(valid_mask=None, completion_mask=None) | kwargs)
    with pytest.raises(ValueError, match="overlapping"):
        mtpqad.run_mtp_qad(model, profile, [window], [window], FIT)


H, HC, RANK = 16, 4, 8


class HcBody(nn.Module):
    """Four hyper-connection branches. The final residual is wider than the head input."""
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace()
        self.model = nn.Module()
        self.model.embed_tokens, self.model.norm = nn.Embedding(V, H), nn.RMSNorm(H)
        self.model.layers = nn.ModuleList([nn.Linear(HC * H, HC * H)])
        self.lm_head = nn.Linear(H, V, bias=False)

    def forward(self, input_ids, use_cache=True):
        branches = self.model.layers[0](self.model.embed_tokens(input_ids).repeat(1, 1, HC))
        return self.lm_head(self.model.norm(branches.unflatten(-1, (HC, H)).mean(-2)))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.o_proj = nn.Linear(HC * H, HC * H, bias=False)

    def forward(self, hidden, position_embeddings, attention_mask):
        return hidden + self.o_proj(hidden)


class Mixer(nn.Module):
    """c93e56 stores input_mix_weight_down as [hc_lowrank, hc_count * H] and input_mix_weight_up as its transpose."""
    def __init__(self):
        super().__init__()
        self.hc_norm = nn.RMSNorm(HC * H)
        self.input_mix_weight_down = nn.Linear(HC * H, RANK, bias=False)
        self.input_mix_weight_up = nn.Linear(RANK, HC * H, bias=False)

    def forward(self, hidden):
        gate = self.input_mix_weight_up(self.input_mix_weight_down(self.hc_norm(hidden))).sigmoid()
        return (gate * hidden).unflatten(-1, (HC, H)).sum(-2)


def test_qwen4_c93e56_shaped_contract(monkeypatch):
    from prismaquant.model_profiles.qwen4_exp import Qwen4ExpProfile, Qwen4MoeMtp

    fake = ModuleType("transformers.masking_utils")
    fake.create_causal_mask = lambda *, config, inputs_embeds, attention_mask, position_ids, allow_is_causal_skip, cache: None
    monkeypatch.setitem(sys.modules, "transformers.masking_utils", fake)
    profile = Qwen4ExpProfile()
    profile.declare_config("qwen4_moe_text", ["Qwen4MoeForConditionalGeneration"])
    assert mtpqad.mtp_prefix(profile) == "mtp."

    def build(_config):
        draft = object.__new__(Qwen4MoeMtp)
        nn.Module.__init__(draft)
        draft.config = SimpleNamespace(hc_count=HC)
        draft.pre_fc_norm_embedding, draft.pre_fc_norm_hidden = nn.RMSNorm(H), nn.RMSNorm(HC * H)
        draft.fc_embedding, draft.fc_hidden = nn.Linear(H, H, bias=False), nn.Linear(H, H, bias=False)
        draft.layers, draft.rotary_emb, draft.hyper_connection_mixer = nn.ModuleList([Block()]), Rotary(), Mixer()
        return draft

    monkeypatch.setattr(profile, "build_mtp_module", build)
    model = HcBody()
    mtpqad.attach_mtp(model, profile, "mtp.")
    g = torch.Generator().manual_seed(93)
    train, held = ([mtpqad.MtpWindow(f"{name}{i}", torch.randint(V, (1, 10), generator=g)) for i in range(count)]
                   for name, count in (("fit", 3), ("eval", 2)))
    sample = mtpqad.draft_sample(model, profile, train[0], FIT)
    residual = model.model.layers[0](model.model.embed_tokens(train[0].input_ids[:, :-1]).repeat(1, 1, HC))[:, :-1]
    assert sample.input_ids.body_hidden.shape == (1, 8, HC * H) and torch.equal(sample.input_ids.body_hidden, residual)
    retained = {f"mtp.{name}.weight" for name in (
        "fc_embedding", "fc_hidden", "pre_fc_norm_embedding", "pre_fc_norm_hidden", "hyper_connection_mixer.hc_norm",
        "hyper_connection_mixer.input_mix_weight_down", "hyper_connection_mixer.input_mix_weight_up")}
    body = {k: t.clone() for k, t in model.state_dict().items() if not k.startswith("mtp.")}
    result = mtpqad.run_mtp_qad(model, profile, train, held, replace(FIT, steps=8),
                                retained=retained | body.keys(), trainable_filter=lambda *_: True)
    assert result.trainable_tensor_names == sorted(retained) and result.eval_kl_after < result.eval_kl_before
    assert all(p.grad is None for name, p in model.named_parameters() if not name.startswith("mtp."))
    assert all(torch.equal(t, model.state_dict()[k]) for k, t in body.items())


def test_cli_and_config(monkeypatch):
    configs = []
    monkeypatch.setattr(mtpqad, "distill_mtp_checkpoint", lambda **kwargs: configs.append(kwargs["config"]) or {})
    for flags in (["--teacher-top-k", "8", "--tune-diag-sv", "--diag-sv-lr", ".025"], ["--no-tune-diag-sv"]):
        mtpqad.main(["src", "out", "--train", "a", "--held-out", "b", *flags])
    assert configs == [mtpqad.MtpQadConfig(teacher_top_k=8, tune_diag_sv=True, diag_sv_lr=.025), mtpqad.MtpQadConfig()]
    for key, value in (("teacher_top_k", True), ("teacher_top_k", 0), ("teacher_top_k", 1.5), ("steps", True)):
        with pytest.raises(ValueError, match=key):
            mtpqad.MtpQadConfig(**{key: value})
    cli = [sys.executable, "-B", "-m", "prismaquant.pact_qad_mtp", "--help"]
    assert "--teacher-top-k" in subprocess.check_output(cli, text=True)


def test_run_mtp_qad_rejects_out_of_scope_diag_sv_controller():
    model = Body({})
    mtpqad.attach_mtp(model, PROFILE, "mtp.")
    model.bfloat16()
    g = torch.Generator().manual_seed(7)
    train = [mtpqad.MtpWindow("t0", torch.randint(V, (1, 8), generator=g))]
    held = [mtpqad.MtpWindow("e0", torch.randint(V, (1, 8), generator=g))]
    head_slot = diag.DiagSvSlot("lm_head", 0, "lm_head.wire_bytes", 0, "lm_head", V, "lm_head.weight", V, 0, None,
                                torch.ones(V, dtype=torch.float16))
    mtp_slot = diag.DiagSvSlot("mtp.layers.0.proj", 0, MTP_WIRE, 0, "proj", D, "mtp.layers.0.proj.weight", D, 0, None,
                               torch.ones(D, dtype=torch.float16))
    spoof_slot = diag.DiagSvSlot("mtp.fake", 0, "mtp.fake.wire_bytes", 0, "lm_head", V, "lm_head.weight", V, 0, None,
                                 torch.ones(V, dtype=torch.float16))
    for slots in ([head_slot], [mtp_slot, head_slot], [spoof_slot]):
        with pytest.raises(ValueError, match="QAD refused: .*outside mtp\\."):
            mtpqad.run_mtp_qad(model, PROFILE, train, held, replace(FIT, tune_diag_sv=True),
                               retained=set(), diag_sv_controller=diag.DiagSvController(slots))
    with pytest.raises(ValueError, match="QAD refused: .*tune_diag_sv=True"):
        mtpqad.run_mtp_qad(model, PROFILE, train, held, replace(FIT, tune_diag_sv=False),
                           retained=RETAINED, diag_sv_controller=diag.DiagSvController([mtp_slot]))


def test_topk_tail_no_fp32_cancellation_and_tie_agreement(monkeypatch):
    class FixedLogitsBody(nn.Module):
        def __init__(self, seq_logits):
            super().__init__()
            self.seq_logits = seq_logits
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(4, 2)
            self.model.layers = nn.ModuleList([nn.Identity()])
            self.lm_head = nn.Identity()

        def forward(self, input_ids, use_cache=True):
            h = self.model.layers[0](self.model.embed_tokens(input_ids))
            self.lm_head(h)
            return self.seq_logits

    # Body logits [0, -18]: in FP32, 1 - exp(log_softmax)[0] cancels to 0.
    seq = torch.tensor([[[0., 0.], [0., -18.], [0., -18.]]], dtype=torch.float32)
    body = FixedLogitsBody(seq)
    win = mtpqad.MtpWindow("tail", torch.tensor([[0, 1, 2, 3]]))
    top = mtpqad.draft_sample(body, PROFILE, win, replace(FIT, teacher_top_k=1)).teacher
    ref_p = seq[:, 1:].double().log_softmax(-1).exp()
    assert (top.tail_mass > 0).all()
    assert torch.allclose(top.tail_mass.double(), ref_p[..., 1], rtol=1e-6, atol=0)
    draft_same = torch.tensor([[[0., -18.], [0., -18.]]], dtype=torch.float32)
    draft_17 = torch.tensor([[[0., -17.], [0., -17.]]], dtype=torch.float32)
    draft_a = torch.tensor([[[0., -16.], [0., -16.]]], dtype=torch.float32)
    draft_b = torch.tensor([[[0., -30.], [0., -30.]]], dtype=torch.float32)

    def ref_kl(logit_tail):
        import math

        lp0, lp1 = -math.log1p(math.exp(-18.0)), -18.0 - math.log1p(math.exp(-18.0))
        lq0, lq1 = -math.log1p(math.exp(logit_tail)), logit_tail - math.log1p(math.exp(logit_tail))
        return math.exp(lp0) * (lp0 - lq0) + math.exp(lp1) * (lp1 - lq1)

    refs = [ref_kl(val) for val in (-18.0, -17.0, -16.0, -30.0)]
    assert refs[0] == 0.0 < refs[1] < refs[2] < refs[3]
    for requires_grad in (False, True):
        got = [float(qad.forward_kl_loss(d.clone().requires_grad_(requires_grad), top, temperature=1.))
               for d in (draft_same, draft_17, draft_a, draft_b)]
        assert got[0] < got[1] < got[2] < got[3]
        assert got == pytest.approx(refs, rel=1e-5, abs=1e-12)
    # Verify draft_agreement tail mass also avoids FP32 1 - sum(p) cancellation.
    tail_heavy = qad.TopKTail(torch.tensor([[[0]]]), torch.tensor([[[-20.]]]), torch.tensor([[1.]]), 1.)
    _, acc_tail = mtpqad.draft_agreement(torch.tensor([[[0., -18.]]]), tail_heavy)
    expected_tail_acc = torch.exp(torch.tensor(-20.)).double() + torch.tensor([0., -18.], dtype=torch.float64).softmax(-1)[1]
    assert torch.allclose(acc_tail.double(), expected_tail_acc, rtol=1e-5, atol=0)

    # Tied maxima: even if topk returns a higher-index winner, K=1 and K=2 match full-vocab argmax.
    tied = torch.tensor([[[1., 5., 5., 5.], [1., 5., 5., 5.], [1., 5., 5., 5.]]], dtype=torch.bfloat16)
    tied_body = FixedLogitsBody(tied)
    orig_topk = torch.Tensor.topk

    def reversed_tie_topk(self, k, dim=-1, **kw):
        vals, idx = orig_topk(self, k, dim=dim, **kw)
        if self.size(dim) == 4:
            alt = torch.tensor([3, 2, 1, 0], device=self.device)[:k].expand_as(idx)
            return self.gather(dim, alt), alt
        return vals, idx

    monkeypatch.setattr(torch.Tensor, "topk", reversed_tie_topk)
    for k in (1, 2):
        t_k = mtpqad.draft_sample(tied_body, PROFILE, win, replace(FIT, teacher_top_k=k)).teacher
        agree_k, _ = mtpqad.draft_agreement(tied[:, 1:], t_k)
        agree_full, _ = mtpqad.draft_agreement(tied[:, 1:], tied[:, 1:].float())
        assert agree_full.all() and torch.equal(agree_k, agree_full)


def test_mask_shape_and_per_row_scored_validation(tmp_path):
    ids = torch.arange(8).view(2, 4)
    one_empty = torch.tensor([[True, True, True], [False, False, False]])
    with pytest.raises(ValueError, match="empty MTP token mask"):
        mtpqad.MtpWindow("batch", ids, valid_mask=one_empty)
    extra_valid = torch.ones(3, 3, dtype=torch.bool)
    path = write_split(tmp_path / "extra", ids, valid_mask=extra_valid)
    with pytest.raises(ValueError, match="invalid valid_mask"):
        mtpqad.read_split(path)
