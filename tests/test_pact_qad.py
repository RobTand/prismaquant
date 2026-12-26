"""One CPU, two bounded reader threads, 2 GiB including the CLI child. No network or GPU."""
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from prismaquant import pact_qad as qad

D = 256
LEAVES = ("gate_proj", "up_proj", "down_proj")
FIT = qad.QadConfig(steps=32, learning_rate=0.012, seed=714, grad_accum_steps=2)


class Student(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed = nn.Embedding(8, D)
        self.norm = nn.RMSNorm(D)
        self.o_proj = nn.Linear(D, D, bias=False)
        self.router = nn.Linear(D, 2)
        self.experts = nn.ModuleList(nn.ModuleDict({k: nn.Linear(D, D, bias=False) for k in LEAVES}) for _ in range(2))
        self.readout = nn.Linear(D, 8)
        self.bfloat16()
        self.checkpointing = False
        self.replays = 0

    def gradient_checkpointing_enable(self):
        self.checkpointing = True

    def block(self, x):
        self.replays += 1
        x = self.norm(x + self.o_proj(x))
        probs = self.router(x).float().softmax(-1).to(x.dtype)
        outputs = [e.down_proj(nn.functional.silu(e.gate_proj(x)) * e.up_proj(x)) for e in self.experts]
        return x + (torch.stack(outputs, -1) * probs.unsqueeze(-2)).sum(-1)

    def forward(self, ids):
        x = self.embed(ids)
        # Different token orders must produce different contexts.
        x = x + x.cumsum(1) * 0.05
        if self.training and self.checkpointing:
            x = checkpoint(self.block, x, use_reentrant=False)
        else:
            x = self.block(x)
        return self.readout(x).float()


@pytest.fixture(autouse=True)
def deterministic():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(127)
            yield
    finally:
        torch.set_num_threads(threads)


@pytest.mark.parametrize("k", [2, 5])
def test_kl_matches_independent_float64_grouped_softmax(k):
    student = torch.randn(3, 5, requires_grad=True)
    teacher = torch.randn(3, 5)
    mask = torch.tensor([True, False, True])
    teacher[1] = torch.nan
    p, q = [(x[mask].double() / 2).softmax(-1) for x in (teacher, student)]
    _, indices = p.topk(k)
    if k < 5:
        a, b = [x.gather(-1, indices) for x in (p, q)]
        p, q = [torch.cat([x, 1 - x.sum(-1, keepdim=True)], -1) for x in (a, b)]
    ref = 4 * (p * (p / q).log()).sum(-1).mean()
    top, idx = (teacher / 2).log_softmax(-1).topk(k)
    tail = 1 - top.exp().sum(-1) if k < 5 else torch.zeros(3)
    value = qad.forward_kl_loss(student, qad.TopKTail(idx, top, tail, 2), temperature=2, mask=mask)
    torch.testing.assert_close(value, ref.float(), rtol=1e-5, atol=3e-7)
    if k == 5:
        for scores in (teacher, teacher.log_softmax(-1)):
            full = qad.forward_kl_loss(student, scores, temperature=2, mask=mask)
            torch.testing.assert_close(value, full, atol=3e-7, rtol=1e-6)
    torch.testing.assert_close(torch.autograd.grad(value, student)[0], torch.autograd.grad(ref, student)[0])


def test_subnormal_tail_and_zero_tail():
    student = torch.tensor([[500., 0., 0.]], requires_grad=True)
    teacher = qad.TopKTail(torch.tensor([[0]]), torch.tensor([[0.75]]).log(), torch.tensor([0.25]))
    loss = qad.forward_kl_loss(student, teacher)
    assert loss.item() == pytest.approx(.75*np.log(.75) + .25*(np.log(.25) + 500 - np.log(2)))
    torch.testing.assert_close(torch.autograd.grad(loss, student)[0], torch.tensor([[.25, -.125, -.125]]))
    one = replace(teacher, log_probs=torch.zeros(1, 1), tail_mass=torch.zeros(1))
    assert qad.forward_kl_loss(student, one) == 0
    with pytest.raises(ValueError, match="QAD refused: empty student logits"):
        qad.forward_kl_loss(torch.empty(0, 2), qad.TopKTail(torch.empty(0, 1, dtype=torch.long),
                                                            torch.empty(0, 1), torch.empty(0)))


@pytest.mark.parametrize("values", [[0., 0.], [1., 1., 1.], [0., -18.], [0., -100.]])
def test_stable_log_softmax_and_topk_kl_gradients_on_ties(values):
    z32 = torch.tensor([values], dtype=torch.float32, requires_grad=True)
    z64 = torch.tensor([values], dtype=torch.float64, requires_grad=True)
    out32 = qad.stable_log_softmax(z32, dim=-1)
    out64 = torch.nn.functional.log_softmax(z64, dim=-1)
    weights = torch.linspace(-0.7, 0.9, len(values), dtype=torch.float64).unsqueeze(0)
    g32 = torch.autograd.grad((out32 * weights.float()).sum(), z32)[0]
    g64 = torch.autograd.grad((out64 * weights).sum(), z64)[0]
    assert torch.isfinite(g32).all()
    torch.testing.assert_close(g32, g64.float(), rtol=1e-6, atol=1e-6)
    # Match forward_kl_loss TopKTail gradients, including zero gradient at the exact [0.5, 0.5] minimum on [0, 0].
    s = torch.tensor([values], dtype=torch.float32, requires_grad=True)
    p = torch.nn.functional.log_softmax(torch.tensor([values], dtype=torch.float64), dim=-1)
    top, idx = p.topk(1, dim=-1)
    tail = p.scatter(-1, idx, -torch.inf).logsumexp(-1).exp()
    loss = qad.forward_kl_loss(s, qad.TopKTail(idx, top, tail, 1.), temperature=1.)
    gs = torch.autograd.grad(loss, s)[0]
    assert torch.isfinite(gs).all()
    torch.testing.assert_close(gs, torch.zeros_like(gs), rtol=0, atol=1e-7)
    if values == [0., 0.]:
        skew = qad.forward_kl_loss(
            s, qad.TopKTail(torch.tensor([[0]]), torch.tensor([[0.25]], dtype=torch.float64).log(),
                            torch.tensor([0.75], dtype=torch.float64), 1.), temperature=1.)
        torch.testing.assert_close(torch.autograd.grad(skew, s)[0], torch.tensor([[0.25, -0.25]]), rtol=0, atol=1e-7)


def test_checkpoint_and_accumulation_match_combined_batch():
    model = Student({}).float()
    other = deepcopy(model)
    other.gradient_checkpointing_enable = None
    ids = torch.arange(8)[:, None]
    target = model(ids).detach() + torch.linspace(-1., 1., 8)
    whole = qad.QadSample("train", ids, target)
    parts = [qad.QadSample(str(i), ids[s], target[s]) for i, s in enumerate((slice(3), slice(3, 8)))]
    test_ids = ids.T.flip(-1)
    held = [qad.QadSample("held", test_ids, model(test_ids).detach() + torch.linspace(-1., 1., 8))]
    frozen = {k for k in model.state_dict() if k.startswith(("experts.", "o_proj."))}
    config = qad.QadConfig(steps=4, learning_rate=.001)
    qad.run_qad(model, parts, held, replace(config, grad_accum_steps=2), frozen=frozen)
    qad.run_qad(other, [whole], held, config, frozen=frozen)
    assert model.checkpointing and model.replays > other.replays + 2 * config.steps
    for key, t in model.state_dict().items():
        torch.testing.assert_close(t, other.state_dict()[key], rtol=1e-5, atol=2e-6)
    assert not any(model.get_parameter(key).requires_grad for key in frozen)


def test_refuse_invalid_training():
    model = nn.Linear(2, 2)
    sample = qad.QadSample("train", torch.eye(2), torch.ones(2, 2))
    held = [replace(sample, sample_id="eval")]
    with pytest.raises(ValueError, match="overlapping"):
        qad.run_qad(model, [sample], [sample])
    with pytest.raises(ValueError, match="no trainable"):
        qad.select_trainable_parameters(nn.Embedding(4, 4))
    with pytest.raises(ValueError, match="non-finite KL"):
        qad.run_qad(model, [replace(sample, teacher=torch.full((2, 2), torch.nan))], held)
    model.weight.register_hook(lambda grad: grad * torch.nan)
    with pytest.raises(RuntimeError, match="non-finite"):
        qad.run_qad(model, [sample], held)
