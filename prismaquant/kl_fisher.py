"""Single-point KL/Fisher utilities for LLM quantization surrogates.

For teacher logits ``z0`` and student logit perturbation ``dz``, forward KL
from the teacher distribution to the student distribution is locally

    0.5 * dz^T F dz

where ``F = diag(p) - p p^T`` is the categorical Fisher matrix at
``p = softmax(z0 / temperature)``, with an additional ``1 / temperature^2``
factor because the softmax is applied to scaled logits.  This module exposes
both an exact quadratic form for tests/diagnostics and a stochastic scalar
probe for adjoint sketches.
"""
from __future__ import annotations

import math

import torch

from prismaquant.digests import bytes_sha256digest


ROW_PROBE_LAYOUT = "prismaquant.kl_fisher.global_row.v1"


def forward_kl_per_token(student_log_probs: torch.Tensor,
                         teacher_log_probs: torch.Tensor) -> torch.Tensor:
    """Forward KL summed over vocabulary, retaining each token's value.

    Callers own log-softmax precision, temperature, token selection and final
    normalization. Preserve their dtypes and the existing broadcast arithmetic.
    """
    teacher_probs = teacher_log_probs.exp()
    return (teacher_probs * (teacher_log_probs - student_log_probs)).sum(dim=-1)


def select_token_scope(logits: torch.Tensor, token_scope: str) -> torch.Tensor:
    """Select the token positions used by a KL/Fisher metric."""
    if logits.dim() < 2:
        raise ValueError("logits must have at least batch and vocab dimensions")
    scope = str(token_scope)
    if scope == "last":
        if logits.size(-2) < 1:
            raise ValueError("last-token KL/Fisher requires at least one token")
        return logits[..., -1:, :]
    if scope == "all":
        return logits
    if scope == "causal":
        if logits.size(-2) < 2:
            raise ValueError("causal KL/Fisher requires sequence length >= 2")
        return logits[..., :-1, :]
    raise ValueError(f"unknown KL/Fisher token scope: {token_scope!r}")


def token_count_for_logits(logits: torch.Tensor) -> int:
    """Return the number of categorical distributions in a logits tensor."""
    if logits.dim() < 2:
        raise ValueError("logits must have at least batch and vocab dimensions")
    return int(math.prod(int(v) for v in logits.shape[:-1]))


def fisher_quadratic_form(
    teacher_logits: torch.Tensor,
    delta_logits: torch.Tensor,
    *,
    token_scope: str = "last",
    temperature: float = 1.0,
    position_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return the local second-order forward-KL approximation.

    The returned scalar is normalized like ``kl_divergence`` in
    ``build_rtn_cache.py``: mean over selected token positions, sum over vocab.
    A boolean ``position_mask`` over the selected positions keeps only its ``True`` positions in that mean.
    """
    if teacher_logits.shape != delta_logits.shape:
        raise ValueError("teacher_logits and delta_logits must have the same shape")
    temp = float(temperature)
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError("temperature must be positive")

    z = select_token_scope(teacher_logits, token_scope).float() / temp
    dz = select_token_scope(delta_logits, token_scope).float() / temp
    probs = torch.softmax(z, dim=-1)
    mean = torch.sum(probs * dz, dim=-1, keepdim=True)
    variance = torch.sum(probs * (dz - mean) * (dz - mean), dim=-1)
    if position_mask is None:
        return 0.5 * variance.mean()
    if _active_positions(position_mask, z) < 1:
        raise ValueError("position_mask selects no position")
    return 0.5 * variance[position_mask].mean()


def _active_positions(position_mask, scaled):
    """The count of ``True`` positions of a boolean mask over the leading (non-vocabulary) axes of ``scaled``."""
    if position_mask.dtype != torch.bool or tuple(position_mask.shape) != tuple(scaled.shape[:-1]):
        raise ValueError("position_mask must be a bool tensor over the selected token positions")
    return int(position_mask.sum())


def _fisher_distribution(logits, token_scope, temperature):
    temp = float(temperature)
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError("temperature must be positive")

    scaled = select_token_scope(logits, token_scope).float() / temp
    with torch.no_grad():
        probs = torch.softmax(scaled.detach(), dim=-1)
        root = torch.sqrt(torch.clamp(probs, min=0.0))
    return scaled, probs, root


def fisher_probe_logit_gradients(logits, *, seeds, token_scope="last", temperature=1.0, **sampling):
    """Yield ``autograd.grad(fisher_probe_scalar(logits, seed=s, ...), logits)`` per seed as a new tensor, bit for bit:
    the probe ``r`` divided by ``T`` in the logits dtype at the selected positions, as the backward computes it.
    ``sampling`` passes through, ``position_mask`` included."""
    teacher = _fisher_distribution(logits.detach(), token_scope, temperature)  # No graph: the probe is constant.
    for seed in seeds:
        probe = fisher_probe_scalar(logits, seed=seed, token_scope=token_scope, _teacher=teacher, _probe=True, **sampling)
        gradient = (probe / float(temperature)).to(logits.dtype)
        if token_scope != "all":
            select_token_scope(full := torch.zeros_like(logits), token_scope).copy_(gradient)
            gradient = full
        yield gradient


def fisher_probe_scalar(
    logits: torch.Tensor,
    *,
    seed: int,
    token_scope: str = "last",
    temperature: float = 1.0,
    distribution: str = "gaussian",
    token_count_override: int | None = None,
    global_row_offset: int | None = None,
    position_mask: torch.Tensor | None = None,
    _teacher=None,
    _probe: bool = False,
) -> torch.Tensor:
    """Return a scalar whose logit gradient is one KL/Fisher probe.

    If ``r`` is the gradient of this scalar with respect to logits, then
    ``E[r r^T]`` is the Fisher matrix of the selected teacher distributions,
    normalized by the number of selected token positions.  Backpropagating this
    scalar through a clean model therefore gives an unbiased low-rank probe of
    the single-point forward-KL quadratic surrogate.

    ``token_count_override`` replaces the ``1/sqrt(token_count)`` normalizer's
    token count with a caller-supplied global value. This is for accumulating
    a single probe across micro-batched forwards: each micro-batch must
    normalize by the GLOBAL token count, not its own slice's count, or the
    summed gradient is inflated by ``sqrt(n_microbatches)``.  Default ``None``
    preserves the standard per-call normalization exactly.

    ``global_row_offset`` opts into the versioned global-row noise layout.
    Each complete sequence row uses a SHA256-derived seed with fixed token and
    vocabulary geometry, independent of how rows are partitioned into calls.
    Callers must also supply the global token normalizer. None preserves the
    legacy generator and exact draws; it is not the row-indexed reference.

    A boolean ``position_mask`` over the selected positions zeroes the probe at
    its ``False`` positions after the full draw, so the draws at the other
    positions do not move. The normalizer then counts only ``True`` positions,
    and ``E[0.5 * <r, dz>^2]`` equals ``fisher_quadratic_form`` with the same
    mask. ``None`` keeps every position, bit for bit as before.
    """
    scaled, probs, root = _teacher if _teacher is not None else _fisher_distribution(logits, token_scope, temperature)
    positions = token_count_for_logits(scaled) if position_mask is None else _active_positions(position_mask, scaled)
    if token_count_override is not None:
        # A global count covers this call's positions; a zero-active microbatch still normalizes by it.
        if type(token_count_override) is not int or token_count_override < max(positions, 1):
            raise ValueError("token_count_override must be an int of at least 1 and of the selected positions")
        token_count = token_count_override
    elif position_mask is not None and positions < 1:
        raise ValueError("position_mask selects no position")
    else:
        token_count = max(positions, 1)
    with torch.no_grad():
        if global_row_offset is not None:
            if (type(global_row_offset) is not int or global_row_offset < 0
                    or scaled.ndim != 3 or token_count_override is None):
                raise ValueError("global-row probes require a nonnegative row offset, "
                                 "3D logits and the global token count")
        if distribution not in {"gaussian", "rademacher"}:
            raise ValueError(f"unknown Fisher probe distribution: {distribution!r}")
        generator = torch.Generator(device=scaled.device)

        def fill_noise(target, noise_seed):
            generator.manual_seed(noise_seed)
            if distribution == "gaussian":
                target.normal_(generator=generator)
            else:
                target.bernoulli_(0.5, generator=generator).mul_(2.0).sub_(1.0)

        noise = torch.empty_like(probs, dtype=torch.float32)
        if global_row_offset is None:
            fill_noise(noise, int(seed))  # at::randn is empty().normal_(), so the legacy draws hold.
        else:
            for local_row in range(scaled.shape[0]):
                domain = (f"{ROW_PROBE_LAYOUT}:{int(seed)}:{token_scope}:"
                          f"{global_row_offset + local_row}:"
                          f"{scaled.shape[1]}:{scaled.shape[2]}")
                row_seed = int.from_bytes(bytes_sha256digest(domain.encode("ascii"))[:8], "little")
                fill_noise(noise[local_row], row_seed)
        noise.mul_(root)
        probe = noise.sub_(probs * noise.sum(dim=-1, keepdim=True)).div_(math.sqrt(float(token_count)))
        if position_mask is not None:
            probe.masked_fill_(~position_mask.unsqueeze(-1), 0.0)
    return probe if _probe else torch.sum(scaled * probe)


def measure_teacher_noise_floor(model, gate_ids, completion_mask, *, sigma=3e-3, seed=1000):
    """Opt-in diagnostic, never run by a campaign: the teacher's KL against itself under the input noise of the
    ``qwen4-v89-kl-bisect`` probe. Window ``i`` adds ``sigma * rms * N(0, 1)`` to the ``get_input_embeddings()``
    output, where ``rms`` is the root mean square of each token's embedding and the noise comes from one generator
    seeded ``seed + i`` (the bisect's ``1000 + i``). For target ``t + 1`` of each window the FP64 forward KL of the
    perturbed against the clean next-token distribution is split by ``completion_mask[:, t + 1]``. The model runs in
    eval mode and gets its training flag back.
    """
    if (completion_mask.dtype != torch.bool or gate_ids.ndim != 2 or gate_ids.shape[1] < 2
            or completion_mask.shape != gate_ids.shape or not bool(completion_mask[:, 1:].any())):
        raise ValueError("completion_mask must be a bool tensor shaped like gate_ids with a completion target")
    if not (math.isfinite(sigma) and sigma >= 0):
        raise ValueError("sigma must be finite and nonnegative")
    embeddings = model.get_input_embeddings()
    state = {}

    def perturb(_module, _args, out):
        t = out if torch.is_tensor(out) else out[0]
        generator = torch.Generator(device=t.device).manual_seed(state["seed"])
        rms = t.float().pow(2).mean(-1, keepdim=True).sqrt()
        noisy = (t.float() + float(sigma) * rms * torch.randn(t.shape, generator=generator, device=t.device)).to(t.dtype)
        return noisy if torch.is_tensor(out) else type(out)((noisy, *out[1:]))

    sums, training = {True: [], False: []}, model.training
    model.eval()
    try:
        with torch.no_grad():
            for i, (row, mask) in enumerate(zip(gate_ids.to(embeddings.weight.device), completion_mask[:, 1:].tolist())):
                clean = model(input_ids=row[None], use_cache=False).logits[0, :-1].double().log_softmax(-1)
                state["seed"] = int(seed) + i
                handle = embeddings.register_forward_hook(perturb)
                try:
                    noisy = model(input_ids=row[None], use_cache=False).logits[0, :-1].double().log_softmax(-1)
                finally:
                    handle.remove()
                for value, scored in zip(forward_kl_per_token(noisy, clean).tolist(), mask, strict=True):
                    if not math.isfinite(value):
                        raise ValueError("nonfinite noise-floor KL")
                    sums[scored].append(max(0.0, value))  # Roundoff only: forward KL is nonnegative.
    finally:
        model.train(training)
    completion, prompt = math.fsum(sums[True]), math.fsum(sums[False])
    counts = len(sums[True]), len(sums[False])
    total = completion + prompt
    return dict(all_token_kl_mean=total / sum(counts), completion_kl_mean=completion / counts[0],
                prompt_kl_mean=prompt / counts[1] if counts[1] else None,
                prompt_share_of_kl=prompt / total if total > 0 else 0.0, prompt_token_fraction=counts[1] / sum(counts),
                completion_token_count=counts[0], sigma=float(sigma), seed=int(seed))
