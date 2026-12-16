"""Run an opt-in PACT joint-loss search from a trusted campaign specification."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from pkgutil import resolve_name

import torch
from torch import Tensor

from .contract_checks import Contract
from .digests import DIRECT_ASCII_STRICT as codec
from .pact_rco import (RCOOptimizer, RCOSearchStep, fixed_mask, init_logits_from_assignment,
                       number, require, retraction, round_assignment_dp)

_check = Contract(ValueError, prefix="RCO refused: ")


@dataclass(frozen=True)
class RCOConfig:
    steps: int = 100
    grad_accum_steps: int = 1
    lr: float = .05
    tau_start: float = 1.
    tau_end: float = .5
    gumbel_noise: bool = True
    hard: bool = True
    sharpness: float = 2.
    seed: int = 0
    atol: float = 1e-9
    rtol: float = 1e-9
    max_retraction_iter: int = 128
    max_dp_bins: int = 16384
    temperature: float = 1.
    rounding_score: str = "log_probs"

    def __post_init__(self):
        for name in ("steps", "grad_accum_steps", "max_retraction_iter", "max_dp_bins", "seed"):
            _check.integer(getattr(self, name), where=name, minimum=int(name != "seed"))
        for name in ("lr", "tau_start", "tau_end", "temperature", "sharpness", "atol", "rtol"):
            number(getattr(self, name), name, positive=name not in ("sharpness", "atol", "rtol"))
        require(type(self.gumbel_noise) is bool and type(self.hard) is bool, "invalid sampling flags")
        require(self.rounding_score in ("log_probs", "probs"), "invalid rounding score")


@dataclass(frozen=True)
class RCORunResult:
    assignment: dict[str, str]
    hard_dp_cost: Tensor
    expected_cost: Tensor
    telemetry: list[dict]
    final_alpha: Tensor
    final_probs: Tensor


def _names(names, size):
    require(isinstance(names, (tuple, list)) and len(names) == size and
            all(_check.string(s, where="menu name") for s in names) and len(set(names)) == size,
            "invalid or duplicate names")
    return names


def run_rco_search(group_names, candidate_formats, costs, valid, target, forward_fn, *,
                   warm_start=None, fixed_groups=(), config=RCOConfig()):
    """Use a common format list or one ordered list per group."""
    require(isinstance(costs, Tensor) and costs.ndim in (2, 3) and costs.numel(), "invalid prices")
    n, k = costs.shape[:2]
    names = _names(group_names, n)
    require(isinstance(candidate_formats, (tuple, list)) and len(candidate_formats), "missing formats")
    if isinstance(candidate_formats[0], str):
        menus = [_names(candidate_formats, k)] * n
    else:
        require(len(candidate_formats) == n, "missing group menus")
        menus = [_names(row, k) for row in candidate_formats]
    device = costs.device
    if valid is None:
        valid = torch.ones((n, k), dtype=torch.bool, device=device)
    require(isinstance(valid, Tensor) and valid.shape == (n, k) and valid.dtype == torch.bool
            and valid.any(1).all(), "invalid mask")
    valid = valid.to(device)
    if not isinstance(fixed_groups, Tensor):
        positions = {name: i for i, name in enumerate(names)}
        fixed_groups = [positions.get(g, g) for g in fixed_groups]
    opts = dict(atol=config.atol, rtol=config.rtol, max_iter=config.max_retraction_iter)
    if warm_start is None:
        alpha = torch.zeros_like(valid, dtype=torch.float64)
        restricted = fixed_mask(valid, fixed_groups, valid.long().argmax(1))
        require(torch.equal(valid, restricted), "a fixed group with multiple choices needs a warm start")
        retraction(alpha, costs, target, valid=valid, **opts)
    else:
        require(_check.mapping(warm_start, where="warm_start").keys() == set(names), "warm-start groups differ")
        chosen = [menu.index(warm_start[name]) for name, menu in zip(names, menus)]
        valid = fixed_mask(valid, fixed_groups, torch.tensor(chosen, device=device))
        alpha = init_logits_from_assignment(chosen, valid, costs, target, sharpness=config.sharpness, **opts)
    opt = RCOOptimizer(alpha.requires_grad_(), costs, target, valid=valid, lr=config.lr, **opts)
    step = RCOSearchStep(opt, forward_fn, grad_accum_steps=config.grad_accum_steps, hard=config.hard,
                         generator=torch.Generator(device=device).manual_seed(config.seed),
                         gumbel_noise=config.gumbel_noise, temperature=config.temperature)
    telemetry = []
    for i in range(config.steps):
        f = i / max(1, config.steps - 1)
        tau = (1 - f) * config.tau_start + f * config.tau_end
        stats = step.step(tau)
        telemetry.append(dict(step=i + 1, tau=tau, kl=stats.kl, expected_cost=stats.expected_cost.tolist(),
                              retraction_iters=stats.retraction_iters, grad_raw_norm=stats.grad_raw_norm,
                              grad_proj_norm=stats.grad_proj_norm))
    alpha = alpha.detach()
    probs = alpha.softmax(1)
    scores = probs if config.rounding_score == "probs" else alpha.log_softmax(1)
    selected, cost = round_assignment_dp(scores, costs, valid & alpha.isfinite(), target, max_bins=config.max_dp_bins)
    telemetry[-1]["hard_dp_cost"] = cost.tolist()
    assignment = {name: menu[j] for name, menu, j in zip(names, menus, selected)}
    return RCORunResult(assignment, cost, stats.expected_cost, telemetry, alpha, probs)


def _numeric_tensor(data, device):
    def types(x):
        if isinstance(x, list):
            for item in x:
                yield from types(item)
        else:
            yield type(x)

    kinds = set(types(data))
    require(kinds and kinds <= {int, float}, "expected numeric data")
    return torch.tensor(data, dtype=torch.float64 if float in kinds else torch.int64, device=device)


def run_rco_campaign(spec, base, output, *, forward_factory=None):
    """Only run trusted specs. The factory receives (spec, base, verified_catalog)."""
    from .pact_campaign_io import read_pin, write

    _check.mapping(spec, where="spec")
    require(("catalog" in spec) != ("sensitivity" in spec), "supply one catalog pin")
    pins = {key: spec[key] for key in ("catalog", "sensitivity", "warm_start") if key in spec}
    catalog = read_pin(base, pins.get("catalog", pins.get("sensitivity")))
    warm = _check.mapping(read_pin(base, pins["warm_start"]), where="warm_start") if "warm_start" in pins else None
    config = RCOConfig(**spec.get("config", {}))
    device = torch.device(spec.get("device", "cpu"))
    costs = _numeric_tensor(catalog["costs"], device)
    valid = torch.tensor(catalog["valid"], device=device) if "valid" in catalog else None
    target = spec["target"]
    if isinstance(target, list):
        target = _numeric_tensor(target, device)
    if forward_factory is None:
        forward_factory = resolve_name(spec["forward_factory"])
    result = run_rco_search(catalog["groups"], catalog["candidate_formats"], costs, valid, target,
                            forward_factory(spec, base, catalog), warm_start=warm,
                            fixed_groups=spec.get("fixed_groups", ()), config=config)
    assignment = write(output, "assignment.json", codec.encoded(result.assignment))
    receipt = dict(schema="prismaquant.pact_rco.receipt.v1", config=asdict(config),
                   pins=pins, spec_sha256=codec.sha256(spec), assignment=assignment,
                   hard_dp_cost=result.hard_dp_cost.tolist(), target=spec["target"],
                   expected_cost=result.expected_cost.tolist(), telemetry=result.telemetry)
    write(output, "rco_receipt.json", codec.encoded(receipt))
    return result


def main(argv=None):
    from .pact_campaign_io import campaign_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    run_rco_campaign(campaign_json(args.spec.read_bytes()), args.spec.resolve().parent, args.output)


if __name__ == "__main__":
    main()
