"""Run an opt-in PACT joint-loss search from a trusted campaign specification."""
from __future__ import annotations

import argparse
from copy import deepcopy
import os
import re
import subprocess
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from pkgutil import resolve_name
from tempfile import TemporaryDirectory

import torch
from torch import Tensor

from .contract_checks import Contract
from .digests import DIRECT_ASCII_STRICT as codec, is_sha256hex
from .pact_rco import (RCOOptimizer, RCOSearchStep, caps_to_json, caps_with_scale_from_json, fixed_mask,
                       init_logits_from_assignment, minimum_wire_bytes, number, priced_plan_to_json,
                       priced_plan_with_scales_from_json, reprice_on_plan, require, retraction,
                       round_assignment_dp_detailed, validate_catalog_against_plan, validate_repricing)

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
    rounding_mode: str
    unused_budget: Tensor
    dp_unused_budget: Tensor
    repriced: object = None  # pact_exact_v2.SignedTotals after re-pricing on a PACT plan


def _names(names, size):
    require(isinstance(names, (tuple, list)) and len(names) == size and
            all(_check.string(s, where="menu name") for s in names) and len(set(names)) == size,
            "invalid or duplicate names")
    return tuple(names)


def run_rco_search(group_names, candidate_formats, costs, valid, target, make_forward, *,
                   warm_start=None, fixed_groups=(), config=RCOConfig(), plan=None, caps=None,
                   loss_scale=None, ticks_per_ms=None, offset=None, base=Path(".")):
    """Use a common format list or one ordered list per group.

    make_forward(valid) gets the effective [N,K] mask after fixed groups and returns the window function.
    With a PACT plan and its caps, the rounded assignment must also fit after exact PACT re-pricing.
    """
    plan, caps, loss_scale, ticks_per_ms = _pricing_inputs(plan, caps, loss_scale, ticks_per_ms, base, {})
    require(isinstance(costs, Tensor) and costs.ndim in (2, 3) and costs.numel(), "invalid prices")
    costs = costs.detach().clone()
    if isinstance(target, Tensor):
        target = target.detach().clone()
    n, k = costs.shape[:2]
    names = _names(group_names, n)
    require(isinstance(candidate_formats, (tuple, list)) and len(candidate_formats), "missing formats")
    if isinstance(candidate_formats[0], str):
        menus = (_names(candidate_formats, k),) * n
    else:
        require(len(candidate_formats) == n, "missing group menus")
        menus = tuple(_names(row, k) for row in candidate_formats)
    device = costs.device
    if valid is None:
        valid = torch.ones((n, k), dtype=torch.bool, device=device)
    else:
        require(isinstance(valid, Tensor) and valid.shape == (n, k) and valid.dtype == torch.bool
                and valid.any(1).all(), "invalid mask")
        valid = valid.detach().to(device=device, copy=True)
    if plan is not None:
        validate_repricing(plan, caps, loss_scale=loss_scale, ticks_per_ms=ticks_per_ms)
        validate_catalog_against_plan(plan, names, menus, costs, valid, offset=offset)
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
    if plan is not None:
        minimum = minimum_wire_bytes(plan, names, menus, opt.valid)
        require(minimum <= caps.wire, f"minimum wire bytes {minimum} exceed cap {caps.wire}")
    require((opt.valid.sum(1) > 1).any(), "every group is fixed")
    step = RCOSearchStep(opt, make_forward(opt.valid.clone()), grad_accum_steps=config.grad_accum_steps,
                         hard=config.hard, generator=torch.Generator(device=device).manual_seed(config.seed),
                         gumbel_noise=config.gumbel_noise, temperature=config.temperature)
    telemetry = []
    for i in range(config.steps):
        f = i / max(1, config.steps - 1)
        tau = (1 - f) * config.tau_start + f * config.tau_end
        stats = step.step(tau)
        telemetry.append(dict(step=i + 1, tau=tau, kl=stats.kl, expected_cost=stats.expected_cost,
                              retraction_iters=stats.retraction_iters, grad_raw_norm=stats.grad_raw_norm,
                              grad_proj_norm=stats.grad_proj_norm))
    for row, cost in zip(telemetry, torch.stack([row["expected_cost"] for row in telemetry]).tolist(), strict=True):
        row["expected_cost"] = cost  # One device read for all steps.
    alpha = alpha.detach()
    probs = alpha.softmax(1)
    scores = probs if config.rounding_score == "probs" else alpha.log_softmax(1)
    # A saturated budget sets valid logits to -inf. Round over the finite support only.
    rounding = round_assignment_dp_detailed(scores, costs, opt.valid & alpha.isfinite(), target,
                                            max_bins=config.max_dp_bins)
    telemetry[-1]["hard_dp_cost"] = rounding.cost.tolist()
    assignment = {name: menu[j] for name, menu, j in zip(names, menus, rounding.chosen)}
    return RCORunResult(assignment, rounding.cost, stats.expected_cost, telemetry, alpha, probs,
                        rounding.rounding_mode, rounding.unused_budget, rounding.dp_unused_budget,
                        None if plan is None else reprice_on_plan(plan, caps, assignment, loss_scale=loss_scale,
                                                                 ticks_per_ms=ticks_per_ms))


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


_COMMIT_RE = re.compile(r"[0-9a-fA-F]{40}|[0-9a-fA-F]{64}")


def _head_commit():
    env = os.environ.get("PRISMAQUANT_IDENTITY_GIT_COMMIT", "").strip()
    if env:
        return env if _COMMIT_RE.fullmatch(env) else None
    try:  # A container launcher names the commit: the campaign image ships no git binary.
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True,
            text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    out = proc.stdout.strip()
    return out if proc.returncode == 0 and _COMMIT_RE.fullmatch(out) else None


def _rco_pin(pin, where):
    require(isinstance(pin, dict) and pin.keys() in ({"path", "sha256"}, {"path", "sha256", "byte_count"}),
            f"invalid {where} pin fields")
    path = _check.string(pin["path"], where=f"{where} path")
    require(".." not in Path(path).parts and not any(unicodedata.category(c) in ("Cc", "Cf", "Zl", "Zp")
                                                     for c in path), f"invalid {where} path")
    require(is_sha256hex(pin["sha256"]), f"invalid {where} SHA-256")
    size = pin.get("byte_count", 0)
    require(type(size) is int and size >= 0, f"invalid {where} byte_count")
    return dict(pin)


def _read_rco_pin(base, pins, name, pin):
    from .pact_campaign_io import campaign_json, pinned_bytes

    pins[name] = _rco_pin(pin, name)
    raw = pinned_bytes(base, pin)
    require(pin.get("byte_count", len(raw)) == len(raw), f"{name} byte_count differs")
    return campaign_json(raw)


def _pricing_inputs(plan, caps, loss_scale, ticks_per_ms, base, pins):
    require((plan is None) == (caps is None), "supply a PACT plan with its caps")
    if plan is None:
        require(loss_scale is ticks_per_ms is None, "scales require a PACT plan")
        return None, None, None, None
    if isinstance(plan, dict):
        plan, loss, ticks = priced_plan_with_scales_from_json(_read_rco_pin(base, pins, "plan", plan))
        for name, supplied, bound in (("loss_scale", loss_scale, loss), ("ticks_per_ms", ticks_per_ms, ticks)):
            require(supplied is None or type(supplied) is int and supplied == bound, f"{name} differs from plan")
        loss_scale, ticks_per_ms = loss, ticks
    if isinstance(caps, dict):
        if "path" in caps or "sha256" in caps:
            caps = _read_rco_pin(base, pins, "caps", caps)
        caps, ticks = caps_with_scale_from_json(caps)
        require(ticks_per_ms is not None, "supply plan ticks_per_ms with JSON caps")
        require(ticks == ticks_per_ms, f"caps ticks_per_ms {ticks} differs from plan ticks_per_ms {ticks_per_ms}")
    return plan, caps, 1 if loss_scale is None else loss_scale, 1 if ticks_per_ms is None else ticks_per_ms


def _rco_inputs(spec, base, plan, caps, loss_scale, ticks_per_ms):
    unknown = spec.keys() - {"catalog", "warm_start", "plan", "caps", "target", "fixed_groups", "config",
                             "device", "forward_factory", "factory_pins", "factory_config"}
    require(not unknown, f"unknown spec fields: {sorted(map(str, unknown))}")
    pins = {}

    def source(name, supplied):
        if name not in spec:
            return supplied
        require(supplied is None, f"duplicate {name} sources")
        return _check.mapping(spec[name], where=name)

    factory_pins = spec.get("factory_pins", {})
    require(isinstance(factory_pins, dict), "factory_pins must be an object")
    for name, pin in factory_pins.items():
        require(isinstance(name, str) and name, "invalid factory_pins key")
        _rco_pin(pin, f"factory_pins.{name}")
    pricing = _pricing_inputs(source("plan", plan), source("caps", caps), loss_scale, ticks_per_ms, base, pins)
    plan = pricing[0]
    require("catalog" in spec, "missing catalog pin")
    catalog = _check.mapping(_read_rco_pin(base, pins, "catalog", spec["catalog"]), where="catalog")
    scope = catalog.get("scope_digest")
    require("scope_digest" not in catalog or isinstance(scope, str) and scope, "invalid catalog scope_digest")
    warm = None
    if "warm_start" in spec:
        warm = _check.mapping(_read_rco_pin(base, pins, "warm_start", spec["warm_start"]), where="warm_start")
    if plan is not None:
        require(scope is not None and scope == getattr(plan, "scope_digest", None),
                "catalog scope_digest is missing or differs from the PACT plan")
        require("offset" not in catalog or isinstance(catalog["offset"], list), "invalid catalog offset")
    return catalog, warm, pricing, pins, factory_pins


def run_rco_campaign(spec, base, output, *, forward_factory=None, plan=None, caps=None,
                     loss_scale=None, ticks_per_ms=None):
    """Only run trusted specs. Publish the output directory atomically; it must be absent or empty.

    The factory receives (spec, base, verified_catalog, valid). valid is the effective [N,K] mask after
    fixed groups: load only those candidates. A PACT plan with its caps re-prices the assignment first.
    """
    from .pact_campaign_io import write

    _check.mapping(spec, where="spec")
    spec = deepcopy(spec)
    output = Path(output).absolute()
    require(not output.exists() or output.is_dir() and not any(output.iterdir()), "output must be absent or empty")
    catalog, warm, pricing, pins, factory_pins = _rco_inputs(spec, base, plan, caps, loss_scale, ticks_per_ms)
    plan, caps, loss_scale, ticks_per_ms = pricing
    spec_sha256 = codec.sha256(spec)
    config = RCOConfig(**spec.get("config", {}))
    device = torch.device(spec.get("device", "cpu"))
    costs = _numeric_tensor(catalog["costs"], device)
    valid = torch.tensor(catalog["valid"], device=device) if "valid" in catalog else None
    raw_target = deepcopy(spec["target"])
    target = raw_target
    if isinstance(target, list):
        target = _numeric_tensor(target, device)
    if forward_factory is None:
        forward_factory = resolve_name(spec["forward_factory"])
    result = run_rco_search(catalog["groups"], catalog["candidate_formats"], costs, valid, target,
                            lambda mask: forward_factory(deepcopy(spec), base, deepcopy(catalog), mask),
                            warm_start=warm, fixed_groups=spec.get("fixed_groups", ()), config=config,
                            plan=plan, caps=caps, loss_scale=loss_scale, ticks_per_ms=ticks_per_ms,
                            offset=catalog.get("offset"))
    totals = result.repriced
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as tmp:
        root = Path(tmp) / "result"
        assignment = write(root, "assignment.json", codec.encoded(result.assignment))
        receipt = dict(
            schema="prismaquant.pact_rco.receipt.v2", config=asdict(config), pins=pins, spec_sha256=spec_sha256,
            assignment=assignment, target=raw_target, hard_dp_cost=result.hard_dp_cost.tolist(),
            expected_cost=result.expected_cost.tolist(), rounding_mode=result.rounding_mode,
            unused_budget=result.unused_budget.tolist(), dp_unused_budget=result.dp_unused_budget.tolist(),
            catalog_scope_digest=catalog.get("scope_digest"),
            plan_scope_digest=None if plan is None else plan.scope_digest,
            plan_loss_scale=loss_scale, plan_ticks_per_ms=ticks_per_ms,
            plan_sha256=None if plan is None else codec.sha256(
                priced_plan_to_json(plan, loss_scale=loss_scale, ticks_per_ms=ticks_per_ms)),
            plan_caps=None if caps is None else caps_to_json(caps, ticks_per_ms=ticks_per_ms),
            repricing_verified=totals is not None, repriced_totals=None if totals is None else dict(
                loss=totals.loss, wire=totals.wire, resident_by_rank=totals.resident_by_rank,
                placement_by_rank=totals.placement_by_rank, workload_ticks=totals.workload_ticks),
            git_commit=_head_commit(), device=str(device), torch_version=torch.__version__,
            factory_name=f"{forward_factory.__module__}:{getattr(forward_factory, '__qualname__', None)}",
            factory_pins=factory_pins, telemetry=result.telemetry)
        write(root, "rco_receipt.json", codec.encoded(receipt))
        os.rename(root, output)  # Atomic. It replaces only an empty directory.
    return result


def _parse_nonneg_int(value):
    if not re.fullmatch("[0-9]+", value):
        raise argparse.ArgumentTypeError("expected a nonnegative integer in ASCII digits")
    return int(value)


def _parse_pos_int(value):
    n = _parse_nonneg_int(value)
    if not n:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def _parse_signed_int(value):
    if not re.fullmatch("-?[0-9]+", value):
        raise argparse.ArgumentTypeError("expected an integer in ASCII digits with an optional minus sign")
    return int(value)


def _parse_nonneg_int_list(value):
    return [_parse_nonneg_int(item) for item in value.split(",")]


def add_rco_arguments(parser):
    group = parser.add_argument_group("RCO exact re-pricing")
    for name in ("plan", "caps"):
        group.add_argument(f"--{name}", action="append", metavar="PATH",
                           help=f"Read the {name} JSON file. Relative paths start in the directory of the resolved spec file.")
        group.add_argument(f"--{name}-sha256", action="append", metavar="SHA256",
                           help=f"Verify the {name} file against this lowercase SHA-256 digest.")
    group.add_argument("--wire-cap-bytes", action="append", type=_parse_nonneg_int, metavar="N",
                       help="Limit total wire bytes. Supply --latency-cap-ticks and --ticks-per-ms too.")
    group.add_argument("--latency-cap-ticks", action="append", type=_parse_signed_int, metavar="N",
                       help="Limit workload latency in signed plan ticks.")
    group.add_argument("--ticks-per-ms", action="append", type=_parse_pos_int, metavar="N",
                       help="Set the positive tick count per millisecond. It must match the plan.")
    for name in ("resident", "placement"):
        group.add_argument(f"--{name}-cap-bytes", action="append", metavar="N[,N...]", type=_parse_nonneg_int_list,
                           help=f"Limit {name} bytes per rank. Supply one value per rank in rank order.")


def rco_cli_inputs(args):
    def single(name):
        values = getattr(args, name)
        if values is not None:
            require(len(values) == 1, f"duplicate --{name.replace('_', '-')}")
            return values[0]

    inputs = {}
    for name in ("plan", "caps"):
        path, digest = single(name), single(name + "_sha256")
        require((path is None) == (digest is None), f"--{name} and --{name}-sha256 must occur together")
        if path is not None:
            inputs[name] = dict(path=path, sha256=digest)
    limits = dict(wire=single("wire_cap_bytes"), resident=single("resident_cap_bytes"),
                  placement=single("placement_cap_bytes"), latency=single("latency_cap_ticks"),
                  ticks_per_ms=single("ticks_per_ms"))
    if any(v is not None for v in limits.values()):
        require("caps" not in inputs, "--caps conflicts with explicit caps")
        require(all(limits[key] is not None for key in ("wire", "latency", "ticks_per_ms")),
                "explicit caps require --wire-cap-bytes, --latency-cap-ticks and --ticks-per-ms")
        inputs["caps"] = limits
    return inputs


def main(argv=None):
    from .pact_campaign_io import campaign_json

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("spec", type=Path)
    parser.add_argument("output", type=Path)
    add_rco_arguments(parser)
    args = parser.parse_args(argv)
    try:
        run_rco_campaign(campaign_json(args.spec.read_bytes()), args.spec.resolve().parent, args.output,
                         **rco_cli_inputs(args))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
