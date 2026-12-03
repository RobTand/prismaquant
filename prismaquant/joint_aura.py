"""Research-only joint activation/weight AURA projections and row contract.

This owns no cache. A lease observes the existing streamed layer's baseline
activations and cotangents and consumes its resident production weight deltas.
QDQ is the same owner used by PerturbedActivationCache and assignment KL.
"""
from __future__ import annotations
from prismaquant import joint_aura_rows

from collections import defaultdict
from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass
import json
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from prismaquant.perturbed_x_cache import (
    _activation_max_abs_lookup, _activation_qdq, _first_tensor_location,
    _served_nvfp4_act_qdq_enabled,
)
from prismaquant.memory_management import env_truthy
from prismaquant.routed_experts import PackedExpertProjection
from .digests import DIRECT_ASCII_SPACED_STRICT, DIRECT_ASCII_STRICT, bytes_sha256hex
from .dev_mode import dev_mode_enabled, dev_stamp, seal_check


ASSIGNMENT_OBJECTIVES = ("additive", "joint_quadratic")


def make_joint_probe_identity(*, calibration_ids: torch.Tensor, source_model: Mapping,
                             n_probes: int, seed_base: int, token_scope: str,
                             temperature: float, producer_source_sha256: str,
                             source_execution: Mapping, arithmetic: Mapping) -> dict:
    return {
        "schema": "prismaquant.joint_aura.probes.v2",
        "source_model": source_model,
        "calibration_sha256": bytes_sha256hex(
            calibration_ids.detach().cpu().contiguous().numpy().tobytes()),
        "calibration_shape": list(calibration_ids.shape),
        "calibration_dtype": str(calibration_ids.dtype),
        "n_probes": n_probes, "seed_base": seed_base,
        "token_scope": token_scope, "temperature": temperature,
        "distribution": "rademacher", "normalization": "global_kl_fisher",
        "producer_source_sha256": producer_source_sha256,
        "source_execution": source_execution,
        "arithmetic": arithmetic,
    }


def activation_identity(spec, activation_max_abs: Mapping, qname: str) -> dict:
    """Bind the resolved QDQ policy, including its calibrated static scale."""
    from .joint_served_activation import ROW_TERM_BINDINGS_KEY, format_activation_maxima
    activation_max_abs = format_activation_maxima(activation_max_abs, spec)
    changes = spec.act_quant_changes_input
    operator = getattr(spec, "activation_contract", None)
    binding = None
    if operator is not None:
        binding = (activation_max_abs or {}).get(ROW_TERM_BINDINGS_KEY, {}).get(operator)
        if binding is None or binding.get("activation_contract") != operator:
            raise ValueError(f"{qname}: missing verified row_terms_v1 binding for {operator}")
    maximum = _activation_max_abs_lookup(activation_max_abs, qname) if changes and operator is None else None
    if maximum is not None and not math.isfinite(float(maximum)):
        raise ValueError(f"joint AURA activation maximum is nonfinite for {qname}")
    contract = spec.static_activation_contract if changes else None
    served = _served_nvfp4_act_qdq_enabled()
    static_scale = None
    if contract is not None and (contract.measured_as_served or served):
        static_scale = contract.require_input_global_scale(
            maximum, qname=qname, consumer="joint AURA",
        )
    quantizer = (contract.quantize_dequantize if static_scale is not None
                 else spec.activation_quantize_dequantize)
    return {
        "schema": "prismaquant.joint_aura.activation.v1",
        **({"activation_contract": operator, "row_terms_v1": dict(binding)}
           if operator is not None else {}),
        "quantizes_input": bool(changes),
        "act_bits": spec.act_bits,
        "act_dtype_name": spec.act_dtype_name,
        "act_group_size": spec.act_group_size,
        "quantizer": (f"{quantizer.__module__}.{quantizer.__qualname__}"
                      if changes else "identity"),
        "static_contract": ({
            "execution": contract.execution, "group_size": contract.group_size,
            "measured_as_served": contract.measured_as_served,
        } if contract is not None else None),
        "activation_max_abs": float(maximum) if maximum is not None else None,
        "input_global_scale": static_scale,
        "clip_enabled": bool(changes and operator is None and static_scale is None and env_truthy("PRISMAQUANT_PROD_ACT_SCALES", default=True)),
        "served_scales_enabled": served if operator is None else False,
    }


SOURCE_EXECUTION_SCHEMA = "prismaquant.joint_aura.source_execution.v1"
SOURCE_EXECUTION_KEYS = frozenset({"schema", "modules"})
SOURCE_EXECUTION_SELECTOR_KEYS = frozenset({"attention", "experts"})


def _source_execution_selectors(selectors):
    """The source identity's nonempty module-selector envelope, not its backends."""
    return (isinstance(selectors, dict) and bool(selectors)
            and set(selectors) <= SOURCE_EXECUTION_SELECTOR_KEYS)


def require_native_source_execution(value, *, unit):
    """Native panels require resolved eager/root/target backends and strict JSON.

    Unlike Original controls, native identities retain isinstance string checks
    and their direct unsorted JSON refusal; these are distinct caller policies.
    """
    if (not isinstance(value, dict) or set(value) != SOURCE_EXECUTION_KEYS
            or value["schema"] != SOURCE_EXECUTION_SCHEMA
            or not isinstance(value["modules"], dict) or not value["modules"]):
        raise ValueError("native MoE requires explicit source execution identity")
    for name, selectors in value["modules"].items():
        if not isinstance(name, str) or not _source_execution_selectors(selectors):
            raise ValueError("native MoE source execution selectors are malformed")
    for name in ("", unit):
        selectors = value["modules"].get(name, {})
        if selectors.get("attention") != "eager" or not isinstance(selectors.get("experts"), str) or not selectors["experts"]:
            raise ValueError("native MoE source execution lacks resolved root/target backends")
    json.dumps(value, allow_nan=False)
    return value


def source_execution_identity(model) -> dict:
    """Bind resolved dispatch selectors omitted by Transformers config dumps.

    Include module-local configs because a model may override a single layer's
    backend without changing the root config or any checkpoint tensor.
    """
    modules = {}
    for name, module in model.named_modules():
        config = getattr(module, "config", None)
        selectors = {}
        for label, field in (("attention", "_attn_implementation"),
                             ("experts", "_experts_implementation")):
            if config is not None and hasattr(config, field):
                # Take an independent JSON value, so later config mutation
                # cannot mutate the sealed identity through a shared dict.
                selectors[label] = json.loads(DIRECT_ASCII_SPACED_STRICT.text(
                    getattr(config, field)))
        if selectors:
            modules[name] = selectors
    from .glm_source_derivative import source_derivative_identity
    derivative = source_derivative_identity(model)
    if derivative is not None:
        return {"schema": "prismaquant.joint_aura.source_execution.v2", "modules": modules,
                "source_derivative": derivative}
    return {"schema": SOURCE_EXECUTION_SCHEMA, "modules": modules}


def arithmetic_identity(measurement_dtype, projection_backend=None, *, aggregation=joint_aura_rows.WHOLE_DRAW) -> dict:
    from prismaquant.joint_projection_contract import REFERENCE_IDENTITY, validate_projection_backend_identity
    from .matmul_arithmetic import bf16_reduction_stamp

    backend_identity = (dict(REFERENCE_IDENTITY) if projection_backend is None
                        else projection_backend.identity)
    validate_projection_backend_identity(backend_identity)
    if aggregation not in (joint_aura_rows.WHOLE_DRAW, joint_aura_rows.PER_SEQUENCE):
        raise ValueError(f"unknown joint AURA aggregation {aggregation!r}")
    return {
        "projection_backend": backend_identity,
        "projection_dtype": "torch.float32", "delta_dtype": "torch.float32",
        "measurement_dtype": str(measurement_dtype),
        "matmul_precision": torch.get_float32_matmul_precision(),
        "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        # Absent unless the bf16 reduced-precision reduction flag is off
        # (PQ #1028), so the default identity keeps its bytes.
        **bf16_reduction_stamp(),
        "weight_projection": "output_cotangent_fp32_gemm",
        "residual": "X_dW_T+dX_W_T+dX_dW_T",
        "aggregation": aggregation,
    }


def statistics_arithmetic_identity(dtype, backend, replay_regime=None, *, aggregation=joint_aura_rows.WHOLE_DRAW):
    """The statistics arithmetic, with any non-default Stage B replay regime.

    The default regime (``None``) returns the same identity as before regimes
    existed; see :mod:`prismaquant.joint_replay_regime`.
    """
    from .joint_replay_regime import stamp_replay_regime
    result = arithmetic_identity(dtype, backend, aggregation=aggregation)
    result.update(weight_projection='summed_output_operator_fp32_gemm',
        operator_accumulation='sum_fp32_matrices_in_backward_invocation_order',
        contraction_order='sum_operators_then_project_each_signed_component')
    return stamp_replay_regime(result, replay_regime)


def prefetch_joint_cache(cache, names, formats_by_qname, *, max_resident_bytes, max_workers=4):
    """Use the production cache's key resolver and prefetch; own no tensors."""
    keys = set()
    for name in names:
        for fmt in formats_by_qname[name]:
            resolved, missing = cache.assignment_keys({name: fmt})
            if missing:
                raise RuntimeError(f"joint AURA production cache missing {name}@{fmt}")
            keys.update(resolved)
    nbytes = cache.estimate_nbytes(list(keys))
    if nbytes > max_resident_bytes:
        raise RuntimeError("joint AURA production cache prefetch exceeds resident budget")
    loaded = cache.prefetch(list(keys), max_workers=max_workers)
    return {"entries": len(keys), "resident_bytes": nbytes, "loaded": loaded, "misses": 0}


def select_invocation_gradient(name, source_weight, x, gradient, *,
                               output_slice=None, row_slice=None):
    """One observed invocation's gradient operand, geometry-checked.

    A packed expert's hook sees the whole grouped output gradient; its rows
    are ``row_slice`` and its projection's columns ``output_slice``. The live
    statistics hook and the Stage B spill observer both select through here.
    """
    selected = gradient if row_slice is None else gradient[row_slice]
    selected = selected if output_slice is None else selected[..., output_slice]
    if x.device != selected.device or x.device != source_weight.device:
        raise RuntimeError(f"joint statistics residency mismatch for {name}")
    if (x.shape[:-1] != selected.shape[:-1] or x.shape[-1] != source_weight.shape[1]
            or selected.shape[-1] != source_weight.shape[0]):
        raise RuntimeError(f"joint statistics Linear geometry/shape mismatch for {name}")
    return selected


@dataclass(frozen=True)
class _JointActivationGroup:
    spec: object
    formats: tuple[str, ...]
    activation_identity_json: str


@dataclass(frozen=True)
class _JointTargetRequirements:
    shape: tuple[int, int]
    groups: tuple[_JointActivationGroup, ...]
    statistics_bytes: int


def _joint_projection_requirements(modules, specs_by_qname, *, activation_max_abs=None,
                                   projection_backend=None):
    """Resolve shared lease/planner admission without hooks or tensor allocation.

    Preserve target and format insertion order. Callable identity distinguishes
    dynamic groups only in this process; no pointer becomes persisted identity.
    Returned specs are borrowed for lease construction, never a tensor plan.
    """
    from .format_registry import FormatSpec
    from .joint_projection_backend import require_prewarmed_projection

    if (not isinstance(modules, Mapping) or not isinstance(specs_by_qname, Mapping)
            or set(modules) != set(specs_by_qname)):
        raise ValueError("joint AURA module/spec coverage differs")
    device = next((module.weight.device for module in modules.values()
                   if isinstance(module, (nn.Linear, PackedExpertProjection))), torch.device("cpu"))
    backend = require_prewarmed_projection(projection_backend, device=device)
    maxima = dict(activation_max_abs or {})
    dense_modules = [mod for mod in modules.values() if isinstance(mod, nn.Linear)]
    if len({id(mod) for mod in dense_modules}) != len(dense_modules):
        raise ValueError("joint AURA refuses aliased Linear modules")
    packed_aliases, requirements = set(), {}
    for name, module in modules.items():
        if not isinstance(name, str) or not name:
            raise ValueError("joint AURA target name must be nonempty text")
        if isinstance(module, PackedExpertProjection):
            if module.qname != name:
                raise ValueError(f"joint AURA packed projection name differs for {name}")
            rows = module.output_slice
            alias = (id(module.parameter), module.expert_id, rows.start, rows.stop)
            if alias in packed_aliases:
                raise ValueError("joint AURA refuses aliased packed projection views")
            packed_aliases.add(alias)
        elif not isinstance(module, nn.Linear):
            raise TypeError(f"joint AURA target {name} is not Linear")
        weight = module.weight
        if (not isinstance(weight, torch.Tensor) or weight.ndim != 2
                or any(size <= 0 for size in weight.shape) or not weight.is_floating_point()):
            raise ValueError(f"joint AURA target {name} requires a floating nonempty matrix")
        backend.require_device(weight.device)
        choices = specs_by_qname[name]
        if not isinstance(choices, Mapping) or not choices:
            raise ValueError(f"joint AURA missing spec coverage for {name}")
        grouped = {}
        for fmt, spec in choices.items():
            if not isinstance(fmt, str) or not fmt or not isinstance(spec, FormatSpec):
                raise ValueError(f"joint AURA invalid resolved format for {name}")
            receipt = activation_identity(spec, maxima, name)
            if receipt["input_global_scale"] is not None:
                if weight.shape[1] % spec.static_activation_contract.group_size:
                    raise ValueError(f"joint AURA static activation group geometry differs for {name}")
                # Static served QDQ owns this path, regardless of the unused
                # dynamic callable that a registry row happens to carry.
                callable_key = 0
            else:
                callable_key = id(spec.activation_quantize_dequantize)
            group = (joint_aura_rows.joint_identity_sha256(receipt), callable_key)
            grouped.setdefault(
                group, (spec, [], DIRECT_ASCII_STRICT.text(receipt)),
            )[1].append(fmt)
        groups = tuple(_JointActivationGroup(spec, tuple(formats), receipt)
                       for spec, formats, receipt in grouped.values())
        requirements[name] = _JointTargetRequirements(tuple(weight.shape), groups,
            weight.numel() * 4 * (1 + sum(group.spec.act_quant_changes_input for group in groups)))
    return backend, requirements


class SignedJointProjectionLease:
    """Observe a resident layer and retain only signed scalar probe terms.

    G.T@X gives the weight direction in FP32, including when parameter grads
    would otherwise have been rounded to BF16. G.T@dX is shared by formats
    with the same activation receipt AND the same dynamic QDQ callable.
    """

    def __init__(self, modules, specs_by_qname, delta_weights, *, activation_max_abs=None,
                 projection_backend=None, attribution=False, attribution_keys=None):
        if type(attribution) is not bool:
            raise TypeError("joint AURA block attribution flag must be boolean")
        self.attribution_enabled = attribution
        self._attribution_keys = attribution_keys
        self._attribution_blocks = []
        self._attribution_components = {}
        self._attribution_block = None
        self.modules = dict(modules)
        self.projection_backend, requirements = _joint_projection_requirements(
            self.modules, specs_by_qname, activation_max_abs=activation_max_abs,
            projection_backend=projection_backend)
        self._projection_product_sum = self.projection_backend.product_sum
        self.specs = specs_by_qname
        self.deltas = delta_weights
        self.activation_max_abs = dict(activation_max_abs or {})
        self.handles = []
        self.forward_originals = []
        self.active = False
        self.terms = {}
        self.groups = {}
        self._statistics_capacity_bytes = sum(row.statistics_bytes for row in requirements.values())
        self.telemetry = {"qdq_calls": 0, "operator_gemms": 0, "persistent_cache_entries": 0}
        for name, module in self.modules.items():
            self._validate_delta_coverage(name, module)
            self.groups[name] = tuple((group.spec, list(group.formats))
                                      for group in requirements[name].groups)

    def _validate_delta_coverage(self, name, module):
        expected = {fmt for qname, fmt in self.deltas if qname == name}
        if set(self.specs[name]) != expected:
            raise ValueError(f"joint AURA render/spec coverage mismatch for {name}")
        for fmt in expected:
            delta = self.deltas[(name, fmt)]
            if delta.device != module.weight.device or delta.shape != module.weight.shape:
                raise RuntimeError(f"joint AURA dW residency/shape differs for {name}@{fmt}")

    def __enter__(self):
        if self.handles or self.forward_originals:
            raise RuntimeError("joint AURA lease already entered")
        packed = {}
        try:
            for name, module in self.modules.items():
                if isinstance(module, PackedExpertProjection):
                    packed.setdefault(id(module.module), []).append(module)
                else:
                    self.handles.append(module.register_forward_hook(self._hook(name), with_kwargs=True))
            for members in packed.values():
                self._install_packed_observer(members)
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *_args):
        self._remove_observers()
        self.terms.clear()
        self._attribution_blocks = []
        self._attribution_components = {}
        self._attribution_block = None
        self.active = False

    def _remove_observers(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        for module, original in reversed(self.forward_originals):
            module.forward = original
        self.forward_originals.clear()

    def _install_packed_observer(self, members):
        """Observe the existing per-expert Linear slices without changing them.

        F.linear uses the packed Fisher/activation tap's exact dim-0 slice
        recognizer. F.grouped_mm uses the exact packed transpose and cumulative
        expert row offsets. Both execute the original operator unchanged; the
        baseline forward, expert backend and routing arithmetic are preserved.
        """
        from prismaquant.sensitivity_probe import _packed_expert_slice_index

        module = members[0].module
        original = module.forward
        parameters = {id(member.parameter): member.parameter for member in members}
        by_expert = {}
        for member in members:
            by_expert.setdefault((id(member.parameter), member.expert_id), []).append(member)

        def forward(*args, **kwargs):
            if not self.active:
                raise RuntimeError("joint AURA packed forward outside active probe")
            seen = set()
            original_linear = F.linear
            original_grouped = getattr(F, "grouped_mm", None)

            def linear(inputs, weight, bias=None):
                base = weight._base if weight._is_view() else weight
                parameter = parameters.get(id(base))
                if parameter is None:
                    return original_linear(inputs, weight, bias)
                expert = _packed_expert_slice_index(weight, parameter)
                if expert is None:
                    raise RuntimeError("joint AURA packed weight escaped its declared Linear slice")
                seen.add(id(parameter))
                output = original_linear(inputs, weight, bias)
                for member in by_expert.get((id(parameter), expert), ()):
                    self._observe(member.qname, member.weight, inputs, output, member.output_slice)
                return output

            def grouped(inputs, weight, *, offs=None, **kwargs):
                base = weight._base if weight._is_view() else weight
                parameter = parameters.get(id(base))
                if parameter is None:
                    return original_grouped(inputs, weight, offs=offs, **kwargs)
                expected = parameter.transpose(-2, -1)
                if (weight.shape != expected.shape or weight.stride() != expected.stride()
                        or weight.storage_offset() != expected.storage_offset()
                        or weight.untyped_storage().data_ptr() != parameter.untyped_storage().data_ptr()
                        or inputs.ndim != 2 or inputs.shape[1] != parameter.shape[2]
                        or not isinstance(offs, torch.Tensor) or offs.ndim != 1
                        or len(offs) != parameter.shape[0] or offs.dtype not in (torch.int32, torch.int64)):
                    raise RuntimeError("joint AURA grouped weight/offset geometry differs")
                ends = offs.tolist()
                if any(end < start for start, end in zip([0, *ends[:-1]], ends)) or ends[-1] > inputs.shape[0]:
                    raise RuntimeError("joint AURA grouped offsets are outside input rows")
                output = original_grouped(inputs, weight, offs=offs, **kwargs)
                seen.add(id(parameter))
                start = 0
                for expert, end in enumerate(ends):
                    if end > start:
                        for member in by_expert.get((id(parameter), expert), ()):
                            self._observe(member.qname, member.weight, inputs[start:end], output,
                                          member.output_slice, slice(start, end))
                    start = end
                return output

            F.linear = linear
            if original_grouped is not None:
                F.grouped_mm = grouped
            try:
                result = original(*args, **kwargs)
            finally:
                F.linear = original_linear
                if original_grouped is not None:
                    F.grouped_mm = original_grouped
            if seen != set(parameters):
                raise RuntimeError("joint AURA packed source did not execute declared F.linear/grouped_mm boundaries")
            return result

        self.forward_originals.append((module, original))
        module.forward = forward

    def note_block(self, block_index, *, first_sequence, sequences):
        """Note the caller-owned block every following invocation belongs to.

        Blocks are whole caller-owned units of the calibration draw, proven by
        the caller's own geometry — never derived by splitting flattened rows.
        A block of exactly one complete calibration sequence may publish
        per-sequence scope; anything coarser publishes capture-batch scope
        with no sequence-level draw error. Routed flattened invocations take
        the noted block as a whole; the instrument never invents coordinates
        inside them.
        """
        if not self.attribution_enabled:
            raise RuntimeError("joint AURA block attribution was not enabled")
        if (type(block_index) is not int or block_index != len(self._attribution_blocks)
                or type(first_sequence) is not int or first_sequence < 0
                or type(sequences) is not int or sequences < 1):
            raise ValueError(
                "joint AURA attribution blocks must be noted once, in order, nonempty")
        self._attribution_blocks.append({"block_index": block_index,
                                         "first_sequence": first_sequence,
                                         "sequences": sequences})
        # Components lists may predate this block (an earlier probe of the
        # same lease); every new block extends them with an exact zero.
        for per_block in self._attribution_components.values():
            per_block.append({"weight": 0.0, "activation": 0.0, "mixed": 0.0,
                              "total": 0.0})
        self._attribution_block = block_index

    def finish_attribution(self):
        """The descriptive per-block sidecar captured for one probe.

        Per-invocation contractions of the resident deltas — a different
        arithmetic from the authoritative accumulate-then-contract total,
        which stays bitwise unchanged. A block with no observed invocation is
        an exact zero, the same honest identity the row already records for a
        never-routed expert.
        """
        if not self.attribution_enabled:
            raise RuntimeError("joint AURA block attribution was not enabled")
        blocks = [dict(block) for block in self._attribution_blocks]

        def zero():
            return {"weight": 0.0, "activation": 0.0, "mixed": 0.0, "total": 0.0}

        components = {}
        for key in self.deltas:
            if self._attribution_keys is not None and key not in self._attribution_keys:
                continue
            per_block = self._attribution_components.get(key)
            components[key] = ([dict(value) for value in per_block] if per_block is not None
                               else [zero() for _ in blocks])
        self._attribution_blocks = []
        self._attribution_components = {}
        self._attribution_block = None
        return {"blocks": blocks, "components": components}

    def begin_probe(self):
        if self.active:
            raise RuntimeError("joint AURA probe already active")
        self.terms.clear()
        self.active = True

    def _hook(self, name):
        def observe(module, args, kwargs, output):
            _, _, x = _first_tensor_location(args, kwargs)
            self._observe(name, module.weight, x, output)
        return observe

    def _observe(self, name, source_weight, x, output, output_slice=None, row_slice=None):
        if not self.active:
            raise RuntimeError("joint AURA forward outside active probe")
        if not isinstance(x, torch.Tensor) or not isinstance(output, torch.Tensor):
            raise TypeError(f"joint AURA Linear {name} needs Tensor input/output")
        # Detach, without copying the baseline activation or retaining its
        # upstream graph. The existing reverse window owns its lifetime.
        x = x.detach()

        @torch.no_grad()
        def project(gradient):
            selected = gradient if row_slice is None else gradient[row_slice]
            selected = selected if output_slice is None else selected[..., output_slice]
            if x.device != selected.device or x.device != source_weight.device:
                raise RuntimeError(f"joint AURA residency mismatch for {name}")
            if x.shape[:-1] != selected.shape[:-1] or x.shape[-1] != source_weight.shape[1] or selected.shape[-1] != source_weight.shape[0]:
                raise RuntimeError(f"joint AURA Linear geometry/shape mismatch for {name}")
            x2 = x.reshape(-1, x.shape[-1]).float()
            g2 = selected.reshape(-1, selected.shape[-1]).float()
            gw = g2.T @ x2
            for spec, formats in self.groups[name]:
                d_operator = None
                activation = torch.zeros((), device=x.device)
                if spec.act_quant_changes_input:
                    quantized = _activation_qdq(x, spec, self.activation_max_abs, name, fp32=True)
                    if not isinstance(quantized, torch.Tensor) or quantized.shape != x.shape or quantized.device != x.device or quantized.dtype != (torch.float32 if spec.activation_contract else x.dtype):
                        raise RuntimeError(f"joint AURA QDQ changed residency/dtype/shape for {name}")
                    dx = quantized.reshape_as(x2).float() - x2
                    d_operator = g2.T @ dx
                    activation = self._projection_product_sum(d_operator, source_weight.float())
                    self.telemetry["qdq_calls"] += 1
                    self.telemetry["operator_gemms"] += 1
                for fmt in formats:
                    delta = self.deltas[(name, fmt)].float()
                    weight = self._projection_product_sum(gw, delta)
                    mixed = (self._projection_product_sum(d_operator, delta) if d_operator is not None
                             else torch.zeros((), device=x.device))
                    components = torch.stack((weight, activation, mixed))
                    key = (name, fmt)
                    if (self.attribution_enabled and (self._attribution_keys is None
                            or key in self._attribution_keys)):
                        if self._attribution_block is None:
                            raise RuntimeError(
                                "joint AURA attribution invocation outside a noted block")
                        per_block = self._attribution_components.get(key)
                        if per_block is None:
                            per_block = self._attribution_components[key] = [
                                {"weight": 0.0, "activation": 0.0, "mixed": 0.0,
                                 "total": 0.0} for _ in self._attribution_blocks]
                        block = per_block[self._attribution_block]
                        scalar = [float(value) for value in components.tolist()]
                        block["weight"] += scalar[0]
                        block["activation"] += scalar[1]
                        block["mixed"] += scalar[2]
                        block["total"] += scalar[0] + scalar[1] + scalar[2]
                    self.terms[key] = self.terms.get(key, 0) + components
            return gradient

        if output.requires_grad:
            output.register_hook(project)

    def finish_probe(self):
        if not self.active:
            raise RuntimeError("joint AURA probe is not active")
        self.active = False
        result = {}
        for key in self.deltas:
            values = self.terms.get(key)
            weight, activation, mixed = ([float(x) for x in values.tolist()]
                                         if values is not None else [0.0, 0.0, 0.0])
            total = weight + activation + mixed
            if not all(math.isfinite(x) for x in (weight, activation, mixed, total)):
                raise RuntimeError(f"joint AURA nonfinite signed projection for {key}")
            result[key] = {"weight": weight, "activation": activation, "mixed": mixed, "total": total}
        self.terms.clear()
        return result


def _materialize_scalars(scalars, *, cross_stream_devices=()):
    groups = defaultdict(list)
    batch = []
    try:
        for key in scalars:
            dtype = scalars[key].dtype
            # FP32 represents both finiteness flag values exactly.
            groups[scalars[key].device, torch.float32 if dtype == torch.bool else dtype].append(key)
        values = dict.fromkeys(scalars)
        for (device, _), keys in groups.items():
            if device in cross_stream_devices:
                stream = torch.cuda.current_stream(device)
                for key in keys:
                    scalars[key].record_stream(stream)
            batch.extend(scalars[key] for key in keys)
            values.update(zip(keys, torch.stack(batch).cpu().tolist()))
            batch.clear()
        return values
    finally:
        batch.clear()
        scalars.clear()


def _wait_for_producers(events):
    readers = {}
    for producer in events:
        reader = torch.cuda.current_stream(producer.device)
        if reader != producer:
            reader.wait_event(events[producer])
            readers[producer.device] = reader
    return readers


class JointOperatorStatisticsLease(SignedJointProjectionLease):
    """Opt-in, one-probe deferred contraction using the shared source observers.

    Retain sum(G.T @ X) and sum(G.T @ dX) per activation group, independent
    of candidate count. After baseline backwards finish, seal observation,
    release this lease's source references, and project caller-owned resident
    candidate dW quanta. The caller's ProductionWeightCache owns candidate
    prefetch and its physical budget. The lease holds only candidate scalars
    until the projection seal checks coverage and finiteness.

    ``max_statistics_bytes`` covers FP32 operator matrices only. Baseline
    source/activations/cotangents, GEMM inputs and temporary matrices, source
    conversion, projection workspaces, CUDA reservations and allocator overhead
    still need separate phase admission. This primitive is not a full fit gate.
    ``max_candidate_bytes`` charges complete backing storages, including any
    unselected data kept alive by a caller's view, for each projection quantum.
    Matrix accumulation changes rounding and has a distinct arithmetic identity.
    """

    def __init__(self, modules, specs_by_qname, *, max_statistics_bytes, max_candidate_bytes,
                 activation_max_abs=None, projection_backend=None):
        if type(max_statistics_bytes) is not int or max_statistics_bytes < 0:
            raise ValueError("joint statistics budget must be a nonnegative integer")
        if type(max_candidate_bytes) is not int or max_candidate_bytes <= 0:
            raise ValueError("joint candidate budget must be a positive integer")
        self.max_candidate_bytes = max_candidate_bytes
        if not modules or set(modules) != set(specs_by_qname) or any(not specs for specs in specs_by_qname.values()):
            raise ValueError("joint statistics module/spec coverage differs")
        # FormatSpec is mutable; freeze its resolved fields for this lease.
        specs = {name: {fmt: copy(spec) for fmt, spec in choices.items()}
                 for name, choices in specs_by_qname.items()}
        super().__init__(modules, specs, {}, activation_max_abs=activation_max_abs,
                         projection_backend=projection_backend)
        self._geometry = {name: (tuple(module.weight.shape), module.weight.device)
                          for name, module in self.modules.items()}
        self._sources = {name: self._source_fingerprint(module.weight)
                         for name, module in self.modules.items()}
        self._format_groups = {(name, fmt): index
                               for name, groups in self.groups.items()
                               for index, (_, formats) in enumerate(groups) for fmt in formats}
        self.statistics_capacity_bytes = self._statistics_capacity_bytes
        if self.statistics_capacity_bytes > max_statistics_bytes:
            raise RuntimeError("joint statistics matrices exceed statistics budget")
        self._operators = {}
        # Bytes held in ``_operators``, kept by ``_accumulate`` as it inserts:
        # the peak telemetry reads it on every observed invocation, and a sum
        # over every held matrix there made each hook O(held keys) (PQ #1395).
        self._resident_statistics_bytes = 0
        self._activation_terms = {}
        self._projection_scalars = {}
        self._operator_streams = {}
        self._operator_events = {}
        self._observation_events = {}
        self._projection_events = {}
        self._pending_backwards = 0
        self._observation_inputs = {}
        self._observed_tokens = {name: 0 for name in self.modules}
        self._observed_calls = {name: 0 for name in self.modules}
        self._phase = 'new'
        self.telemetry.update(statistics_capacity_bytes=self.statistics_capacity_bytes,
                              peak_statistics_bytes=0, projected_candidates=0,
                              peak_candidate_storage_bytes=0)

    def _validate_delta_coverage(self, name, module):
        # The exact candidate roster is sealed now; tensors arrive only after
        # source observation, through project(), which checks each quantum.
        if name not in self.specs or not self.specs[name]:
            raise ValueError(f"joint statistics missing spec coverage for {name}")

    @staticmethod
    def _source_fingerprint(weight):
        return (weight.data_ptr(), weight._version, tuple(weight.shape),
                tuple(weight.stride()), weight.storage_offset(), weight.dtype, weight.device)

    def _require_source(self, name, weight):
        if self._source_fingerprint(weight) != self._sources[name]:
            raise RuntimeError(f"joint statistics source weight changed for {name}")

    @property
    def resident_statistics_bytes(self):
        return self._resident_statistics_bytes

    def _clear_operators(self):
        self._operators.clear()
        self._resident_statistics_bytes = 0

    def _release_projections(self):
        self._clear_operators()
        self._activation_terms.clear()
        self._projection_scalars.clear()
        self._operator_streams.clear()
        self._operator_events.clear()
        self._observation_events.clear()
        self._projection_events.clear()

    def arithmetic_identity(self, measurement_dtype):
        return statistics_arithmetic_identity(measurement_dtype, self.projection_backend)

    def begin_probe(self):
        if self._phase != 'new' or not (self.handles or self.forward_originals):
            raise RuntimeError("joint statistics requires one new entered lease per probe")
        for name, module in self.modules.items():
            self._require_source(name, module.weight)
        self._phase, self.active = 'observing', True

    def __enter__(self):
        if self._phase != 'new':
            raise RuntimeError("joint statistics cannot reenter a consumed lease")
        return super().__enter__()

    def _accumulate(self, key, matrix, incoming_stream=None):
        # ``add_`` never resizes a held matrix, so only an insert moves the count.
        if key in self._operators:
            operator = self._operators[key]
            if incoming_stream is not None:
                operator.record_stream(incoming_stream)
            operator.add_(matrix)
        else:
            self._operators[key] = matrix
            self._resident_statistics_bytes += matrix.numel() * matrix.element_size()
        self.telemetry['peak_statistics_bytes'] = max(
            self.telemetry['peak_statistics_bytes'], self._resident_statistics_bytes)

    def _release_observation_inputs(self):
        for inputs in self._observation_inputs.values():
            inputs.clear()
        self._observation_inputs.clear()

    def _fail_observation(self):
        # A QDQ/GEMM may fail after an earlier operator committed.
        # Never allow a caught backward failure to become a retry.
        self._phase, self.active = 'failed', False
        self._remove_observers()
        self.modules.clear()
        self._release_projections()
        self._release_observation_inputs()

    @torch.no_grad()
    def _observe_invocation(self, name, source_weight, x, gradient,
                            output_slice=None, row_slice=None):
        """The one statistics arithmetic for one observed backward invocation.

        The live hook below and the Stage B spill replay
        (``joint_replay_spill``) both call this, so they share the slice
        selection, the ``.float()`` upcasts, the GEMMs, the QDQ, the
        accumulation and the observation counters. ``x`` is the Linear's
        input as the hook holds it and ``gradient`` its output gradient; a
        spill replay passes the already selected gradient with no slices.
        """
        if self._phase != 'observing' or not self.active:
            raise RuntimeError("joint statistics backward outside active observation")
        try:
            self._require_source(name, source_weight)
            selected = select_invocation_gradient(
                name, source_weight, x, gradient,
                output_slice=output_slice, row_slice=row_slice)
            x2 = x.reshape(-1, x.shape[-1]).float()
            g2 = selected.reshape(-1, selected.shape[-1]).float()
            self._observe_rows(name, x, x2, g2, calls=1)
        except BaseException:
            self._fail_observation()
            raise

    def observe_row_chunk(self, name, source_weight, x_rows, g_rows, *, calls):
        """One GEMM per operator over a chunk of a Linear's replayed rows.

        The Stage B ``operator_gemm`` replay regime (PQ #994) concatenates a
        Linear's spilled rows in capture order and feeds them here a chunk at
        a time; ``calls`` counts the invocations whose first row is in the
        chunk. Same upcasts, QDQ and accumulation as :meth:`_observe_invocation`,
        over rows that cut across invocations, so the activation QDQ must be
        row-local (``joint_replay_spill.require_row_local_activation_qdq``).
        """
        if self._phase != 'observing' or not self.active:
            raise RuntimeError("joint statistics backward outside active observation")
        try:
            self._require_source(name, source_weight)
            if x_rows.dim() != 2 or type(calls) is not int or calls < 0:
                raise RuntimeError(f"joint statistics row chunk is malformed for {name}")
            select_invocation_gradient(name, source_weight, x_rows, g_rows)
            self._observe_rows(name, x_rows, x_rows.float(), g_rows.float(), calls=calls)
        except BaseException:
            self._fail_observation()
            raise

    def _observe_rows(self, name, x, x2, g2, *, calls):
        """Accumulate a block of rows: the operator GEMM, then each QDQ group's.

        ``x`` is the input as the QDQ reads it; ``x2`` and ``g2`` are its rows
        and the selected gradient's rows in FP32.
        """
        # Count actual backward observations, including an invoked
        # expert whose exact contribution is zero. An uninvoked
        # expert remains count=0 and has UNKNOWN pilot cost.
        self._observed_tokens[name] += int(x2.shape[0])
        self._observed_calls[name] += calls
        stream = incoming_stream = None
        if x.device.type == 'cuda':
            stream = torch.cuda.current_stream(x.device)
            previous = self._operator_streams.get(name)
            if previous is not None and previous != stream:
                stream.wait_event(self._operator_events[previous])
                incoming_stream = stream
        self._accumulate((name, None), g2.T @ x2, incoming_stream)
        self.telemetry['operator_gemms'] += 1
        for index, (spec, _) in enumerate(self.groups[name]):
            if not spec.act_quant_changes_input:
                continue
            quantized = _activation_qdq(x, spec, self.activation_max_abs, name, fp32=True)
            if (not isinstance(quantized, torch.Tensor) or quantized.shape != x.shape
                    or quantized.device != x.device or quantized.dtype != (torch.float32 if spec.activation_contract else x.dtype)):
                raise RuntimeError(f"joint statistics QDQ changed residency/dtype/shape for {name}")
            dx = quantized.reshape_as(x2).float() - x2
            self._accumulate((name, index), g2.T @ dx, incoming_stream)
            self.telemetry['qdq_calls'] += 1
            self.telemetry['operator_gemms'] += 1
        if stream is not None:
            self._operator_events[stream] = stream.record_event(self._operator_events.get(stream))
            self._operator_streams[name] = stream

    def _observe(self, name, source_weight, x, output, output_slice=None, row_slice=None):
        if self._phase != 'observing' or not self.active:
            raise RuntimeError("joint statistics forward outside active observation")
        self._require_source(name, source_weight)
        if not isinstance(x, torch.Tensor) or not isinstance(output, torch.Tensor):
            raise TypeError(f"joint statistics Linear {name} needs Tensor input/output")
        inputs = [x.detach(), source_weight]
        consumed = False

        @torch.no_grad()
        def collect(gradient):
            nonlocal consumed
            if self._phase != 'observing' or not self.active or consumed:
                raise RuntimeError("joint statistics backward outside active observation")
            try:
                x, source_weight = inputs
                self._observe_invocation(name, source_weight, x, gradient,
                                         output_slice, row_slice)
                consumed = True
                self._pending_backwards -= 1
            except BaseException:
                self._fail_observation()
                raise
            finally:
                inputs.clear()
                self._observation_inputs.pop(id(inputs), None)
            return gradient

        if output.requires_grad:
            self._pending_backwards += 1
            self._observation_inputs[id(inputs)] = inputs
            output.register_hook(collect)

    @torch.no_grad()
    def finish_observations(self):
        if self._phase != 'observing':
            raise RuntimeError("joint statistics observations are not active")
        if self._pending_backwards:
            raise RuntimeError("joint statistics has pending backward observations")
        scalars = {}
        try:
            readers = _wait_for_producers(self._operator_events)
            if readers:
                for operator in self._operators.values():
                    if operator.device in readers:
                        operator.record_stream(readers[operator.device])
            self._operator_events.clear()
            self._operator_streams.clear()
            for name, module in self.modules.items():
                self._require_source(name, module.weight)
                for index in range(len(self.groups[name])):
                    key = (name, index)
                    operator = self._operators.get(key)
                    if operator is not None:
                        scalars[key] = self._projection_product_sum(operator, module.weight.float())
            values = _materialize_scalars(scalars)
            for (name, _), value in values.items():
                if not math.isfinite(value):
                    raise RuntimeError(f"joint statistics nonfinite activation projection for {name}")
            self._activation_terms = values
            for device in {device for _, device in self._geometry.values() if device.type == 'cuda'}:
                stream = torch.cuda.current_stream(device)
                self._observation_events[device] = (stream, stream.record_event())
        except BaseException:
            self._fail_observation()
            raise
        finally:
            operator = None
            scalars.clear()
        self._remove_observers()
        self.modules.clear()
        self._phase, self.active = 'ready', False

    def _wait_for_observation(self, stream):
        observer, ready = self._observation_events[stream.device]
        if stream == observer:
            return False
        stream.wait_event(ready)
        return True

    @torch.no_grad()
    def operator_diagnostics(self, *, collect_col_energy: bool):
        """Reduce complete FP32 GW sums without materializing leaf gradients.

        This is a different diagnostic arithmetic from accumulating gradients
        rounded to a BF16 parameter dtype. Returned column vectors own compact
        CPU storage; no operator matrix escapes its existing lease lifetime.
        One per-target squared-matrix temporary belongs to caller admission.
        """
        if self._phase != 'ready':
            raise RuntimeError('joint statistics diagnostics require a ready observation seal')
        if type(collect_col_energy) is not bool:
            raise ValueError('joint statistics column-energy request must be boolean')
        readers = {}
        for device in self._observation_events:
            stream = torch.cuda.current_stream(device)
            if self._wait_for_observation(stream):
                readers[device] = stream
        result, traces = {}, {}
        for name, (shape, _) in self._geometry.items():
            operator = self._operators.get((name, None))
            row = {'g_trace': 0.0}
            if operator is None:
                if collect_col_energy:
                    row['col_energy'] = torch.zeros(shape[1], dtype=torch.float32, device='cpu')
            else:
                if operator.device in readers:
                    operator.record_stream(readers[operator.device])
                squared = operator.square()
                traces[name] = squared.sum()
                if collect_col_energy:
                    row['col_energy'] = squared.sum(dim=0).to('cpu', copy=True)
                del squared
            result[name] = row
            row['observed_tokens'] = self._observed_tokens[name]
            row['observed_calls'] = self._observed_calls[name]
        values = _materialize_scalars(traces)
        for name, trace in values.items():
            if not math.isfinite(trace):
                raise RuntimeError(f'joint statistics nonfinite diagnostic for {name}')
            row = result[name]
            row['g_trace'] = trace
            if collect_col_energy and not bool(torch.isfinite(row['col_energy']).all()):
                raise RuntimeError(f'joint statistics nonfinite column diagnostic for {name}')
        return result

    @torch.no_grad()
    def project(self, delta_weights):
        """Queue one candidate quantum. The projection seal checks finiteness."""
        if self._phase != 'ready':
            raise RuntimeError("joint statistics is not ready for candidate projection")
        if not isinstance(delta_weights, Mapping) or not delta_weights:
            raise ValueError("joint statistics requires a nonempty candidate quantum")
        storages = {}
        for key, delta in delta_weights.items():
            if key not in self._format_groups:
                raise ValueError(f"joint statistics unknown candidate {key}")
            if key in self._projection_scalars:
                raise ValueError(f"joint statistics duplicate candidate {key}")
            shape, device = self._geometry[key[0]]
            if (not isinstance(delta, torch.Tensor) or tuple(delta.shape) != shape
                    or delta.device != device or not delta.is_floating_point()):
                raise RuntimeError(f"joint statistics candidate residency/dtype/shape differs for {key}")
            storage = delta.untyped_storage()
            storages[(delta.device, storage.data_ptr())] = storage.nbytes()
        candidate_bytes = sum(storages.values())
        if candidate_bytes > self.max_candidate_bytes:
            raise RuntimeError("joint statistics candidate storage exceeds candidate budget")
        streams = {device: torch.cuda.current_stream(device) for device, _ in storages
                   if device.type == 'cuda'}
        for stream in streams.values():
            if stream not in self._projection_events:
                self._wait_for_observation(stream)
        # Commit scalar results only after the whole quantum succeeds.
        queued = {}
        try:
            for key, delta in delta_weights.items():
                name = key[0]
                group = self._format_groups[key]
                dw = delta.float()
                gw = self._operators.get((name, None))
                ga = self._operators.get((name, group))
                if delta.device in streams:
                    stream = streams[delta.device]
                    delta.record_stream(stream)
                    if stream != self._observation_events[delta.device][0]:
                        for operator in (gw, ga):
                            if operator is not None:
                                operator.record_stream(stream)
                queued[key] = (
                    self._projection_product_sum(gw, dw) if gw is not None else None,
                    self._projection_product_sum(ga, dw) if ga is not None else None,
                    torch.isfinite(dw).all() if gw is None else None,
                )
            for stream in streams.values():
                self._projection_events[stream] = stream.record_event(self._projection_events.get(stream))
            self._projection_scalars.update(queued)
            self.telemetry['projected_candidates'] += len(queued)
        finally:
            queued.clear()
        self.telemetry['peak_candidate_storage_bytes'] = max(
            self.telemetry['peak_candidate_storage_bytes'], candidate_bytes)

    def finish_projections(self):
        """Return signed terms after coverage and finiteness checks pass."""
        if self._phase != 'ready':
            raise RuntimeError("joint statistics is not ready to seal projections")
        self._phase = 'failed'
        try:
            if self._projection_scalars.keys() != self._format_groups.keys():
                raise RuntimeError("joint statistics candidate coverage is incomplete")
            readers = _wait_for_producers(self._projection_events)
            values = _materialize_scalars({
                (key, index): scalar for key, scalars in self._projection_scalars.items()
                for index, scalar in enumerate(scalars) if scalar is not None},
                cross_stream_devices=readers)
            result = {}
            for key in self._projection_scalars:
                if not values.get((key, 2), True):
                    raise RuntimeError(f"joint statistics nonfinite unrouted candidate for {key}")
                weight = values.get((key, 0), 0.)
                activation = self._activation_terms.get((key[0], self._format_groups[key]), 0.)
                mixed = values.get((key, 1), 0.)
                total = weight + activation + mixed
                if not all(math.isfinite(value) for value in (weight, activation, mixed, total)):
                    raise RuntimeError(f"joint statistics nonfinite signed projection for {key}")
                result[key] = dict(weight=weight, activation=activation, mixed=mixed, total=total)
        finally:
            self._release_projections()
        self._phase = 'complete'
        return result

    def finish_probe(self):
        raise RuntimeError("joint statistics requires observation and candidate projection seals")

    def __exit__(self, *_args):
        super().__exit__(*_args)
        self.modules.clear()
        self._release_observation_inputs()
        self._release_projections()
        self._phase = 'closed'


class JointBlockAttributionLease:
    """The #1962 sidecar's per-invocation contraction for ONE resident candidate.

    Consumes the same captured X/G rows the authoritative statistics lease
    replayed, contracts them per invocation against the candidate's rendered
    delta and the source weight, and accumulates the three signed components
    into the caller-owned capture blocks. A descriptive reconstruction with
    its own arithmetic scope — per-invocation contractions against the
    resident delta, while the authoritative total stays the statistics
    lease's accumulate-then-contract result. The row reports the residual
    between the two, gated against a stated denominator; nothing here ever
    reconciles the residual onto the price or holds a second candidate.
    """

    def __init__(self, *, name, source_weight, delta, spec, activation_max_abs,
                 projection_backend, blocks):
        if not isinstance(blocks, list) or not blocks or any(
                not isinstance(block, Mapping)
                or type(block.get("first_sequence")) is not int
                or block["first_sequence"] < 0
                or type(block.get("sequences")) is not int or block["sequences"] < 1
                for block in blocks):
            raise ValueError("joint block attribution needs caller-owned whole blocks")
        if (not isinstance(source_weight, torch.Tensor)
                or not isinstance(delta, torch.Tensor) or not delta.is_floating_point()
                or delta.shape != source_weight.shape
                or delta.device != source_weight.device):
            raise ValueError("joint block attribution candidate differs from its source")
        self.name = name
        self._weight_ref = source_weight.detach()
        self._delta_ref = delta.detach()
        self.spec = spec
        self.activation_max_abs = activation_max_abs
        if projection_backend is None:
            # The statistics leases resolve the default backend the same way.
            from .joint_projection_backend import prewarm_projection_backend
            projection_backend = prewarm_projection_backend(
                None, device=source_weight.device)
        self._product_sum = projection_backend.product_sum
        self._blocks = [dict(block) for block in blocks]
        self.components = [{"weight": 0.0, "activation": 0.0, "mixed": 0.0, "total": 0.0}
                           for _ in self._blocks]

    @property
    def blocks(self):
        return [dict(block) for block in self._blocks]

    @torch.no_grad()
    def observe_invocation(self, name, source_weight, x, gradient, capture_batch):
        """One captured invocation's signed contraction into its block."""
        if name != self.name:
            raise RuntimeError("joint block attribution observed a foreign target")
        if (source_weight.shape != self._weight_ref.shape
                or source_weight.device != self._weight_ref.device
                or source_weight.data_ptr() != self._weight_ref.data_ptr()):
            raise RuntimeError("joint block attribution source weight differs")
        if not isinstance(x, torch.Tensor) or not isinstance(gradient, torch.Tensor):
            raise TypeError("joint block attribution needs Tensor input/gradient")
        if type(capture_batch) is not int or not 0 <= capture_batch < len(self._blocks):
            raise RuntimeError("joint block attribution invocation outside its blocks")
        if (x.device != self._weight_ref.device or x.shape[-1] != self._weight_ref.shape[1]
                or gradient.shape[-1] != self._weight_ref.shape[0]
                or gradient.shape[:-1] != x.shape[:-1]):
            raise RuntimeError(f"joint block attribution geometry differs for {name}")
        x2 = x.reshape(-1, x.shape[-1]).float()
        g2 = gradient.reshape(-1, gradient.shape[-1]).float()
        gw = g2.T @ x2
        weight_value = float(self._product_sum(gw, self._delta_ref))
        activation_value = mixed_value = 0.0
        if self.spec.act_quant_changes_input:
            quantized = _activation_qdq(x, self.spec, self.activation_max_abs, name, fp32=True)
            if (not isinstance(quantized, torch.Tensor) or quantized.shape != x.shape
                    or quantized.device != x.device or quantized.dtype != (torch.float32 if self.spec.activation_contract else x.dtype)):
                raise RuntimeError(
                    f"joint block attribution QDQ changed residency/dtype/shape for {name}")
            dx = quantized.reshape_as(x2).float() - x2
            ga = g2.T @ dx
            activation_value = float(self._product_sum(ga, self._weight_ref.float()))
            mixed_value = float(self._product_sum(ga, self._delta_ref))
        block = self.components[capture_batch]
        block["weight"] += weight_value
        block["activation"] += activation_value
        block["mixed"] += mixed_value
        block["total"] += weight_value + activation_value + mixed_value


def normalize_sequence_attribution(config):
    """The #1962 opt-in selector, normalized once for callers and identity.

    ``None`` keeps every legacy path byte-identical. The normalized mapping is
    what the run identity binds, so a resume across an attribution boundary
    sees different identities instead of silently claiming the instrument.
    """
    if config is None:
        return None
    if not isinstance(config, Mapping):
        raise ValueError("sequence_attribution config must be a mapping or None")
    candidates = config.get("candidates", "all")
    if candidates == "all":
        normalized_candidates = "all"
    else:
        try:
            pairs = sorted((str(name), str(fmt)) for name, fmt in candidates)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "sequence_attribution candidates must be 'all' or a "
                "(qname, format) roster") from exc
        if not pairs or any(not name or not fmt for name, fmt in pairs):
            raise ValueError(
                "sequence_attribution candidates must be a nonempty (qname, format) roster")
        normalized_candidates = [list(pair) for pair in pairs]
    gate_relative = config.get("gate_relative", 1e-3)
    if (type(gate_relative) is not int and type(gate_relative) is not float) \
            or not 0.0 < float(gate_relative) < 1.0:
        raise ValueError("sequence_attribution gate_relative must be a fraction in (0, 1)")
    return {"candidates": normalized_candidates,
            "gate_relative": float(gate_relative)}


def sequence_attribution_candidates(normalized, render_formats):
    """Resolve an enabled selector against the caller's exact measured roster."""
    if normalized is None or normalized["candidates"] == "all":
        return None
    requested = {tuple(pair) for pair in normalized["candidates"]}
    unknown = requested - {(name, fmt) for name, formats in render_formats.items()
                           for fmt in formats}
    if unknown:
        raise ValueError(
            f"sequence_attribution candidate outside measured roster: {sorted(unknown)}")
    return requested


def sequence_attribution_run_identity(normalized):
    """The run-identity block for an enabled instrument, or None.

    Bound into the run identity — never the priced probe identity — so the
    normalized selector travels with the run while the currency's Fisher and
    probe fields stay untouched. Probe identity separately binds draw geometry.
    """
    if normalized is None:
        return None
    return {"schema": "prismaquant.joint_aura.sequence_attribution_run.v1",
            "selector": normalized,
            "selector_sha256": joint_aura_rows.joint_identity_sha256(normalized)}


def paired_candidate_difference(entry_a: Mapping, entry_b: Mapping) -> dict:
    """A minus B with common-probe covariance retained, conditional on calibration."""
    if not joint_aura_rows.validate_joint_aura_entry(entry_a) or not joint_aura_rows.validate_joint_aura_entry(entry_b):
        raise ValueError("paired joint AURA requires joint rows")
    joint_aura_rows.require_probe_alignment(entry_a, entry_b, where='paired candidate',
        message='paired joint AURA probe alignment mismatch')
    if joint_aura_rows.uses_sequence_aggregation(entry_a["joint_operator_identity"]):
        summary = _paired_assignment_moments([(entry_a, entry_b)], "additive")
    else:
        summary = paired_squared_probe_summary(entry_a["x2_per_probe"], entry_b["x2_per_probe"])
    return {**summary, "probe_ids": list(entry_a["probe_ids"]),
            "probe_identity_sha256": entry_a["probe_identity_sha256"],
            "uncertainty_scope": "probe_sampling_conditional_on_fixed_calibration",
            **(dev_stamp(timestamped=False) if dev_mode_enabled() else {})}


def paired_squared_probe_summary(squared_a, squared_b) -> dict:
    """Bare A-minus-B moments retaining common-probe covariance.

    Callers own sample alignment and source admission. This arithmetic does not
    publish a cost row, source identity, model-quality verdict or confidence
    interval. Validated rows and explicitly historical raw-sample diagnostics
    use the same operation order, including scaling after subtraction.
    """
    if (not isinstance(squared_a, (list, tuple)) or not isinstance(squared_b, (list, tuple))
            or len(squared_a) != len(squared_b) or len(squared_a) < 2):
        raise ValueError("paired squared probes require at least two aligned samples")
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not math.isfinite(value) or value < 0 for value in (*squared_a, *squared_b)):
        raise ValueError("paired squared probes require finite nonnegative scalars")
    values = [0.5 * (a - b) for a, b in zip(squared_a, squared_b)]
    n = len(values)
    mean = sum(values) / n
    try:
        variance = sum((value - mean)**2 for value in values) / (n - 1)
        stderr = math.sqrt(variance / n)
    except OverflowError as exc:
        raise ValueError("paired squared probe moments overflow") from exc
    if not math.isfinite(mean) or not math.isfinite(stderr):
        raise ValueError("paired squared probe moments must be finite")
    return {"mean_difference": mean, "paired_standard_error": stderr,
            "difference_per_probe": values}


def _validated_assignment(rows: Mapping, objective: str) -> dict:
    if objective not in ASSIGNMENT_OBJECTIVES:
        raise ValueError(f"unsupported joint AURA assignment objective: {objective!r}")
    if not isinstance(rows, Mapping) or not rows:
        raise ValueError("joint AURA assignment requires a nonempty unit roster")
    if any(not isinstance(name, str) or not name for name in rows):
        raise ValueError("joint AURA assignment requires named units")
    ordered = {name: rows[name] for name in sorted(rows)}
    reference = next(iter(ordered.values()))
    for name, row in joint_aura_rows.validated_assignment_rows(ordered):
        if row["joint_operator_identity"]["qname"] != name:
            raise ValueError(f"joint AURA assignment operator coordinate mismatch: {name}")
        if row is not reference:
            joint_aura_rows.require_probe_alignment(row, reference, where=f'assignment {name}',
                message='joint AURA assignment probe alignment mismatch')
    return ordered


def _assignment_metadata(rows: Mapping, objective: str) -> dict:
    reference = next(iter(rows.values()))
    identities = {name: row["joint_operator_identity_sha256"]
                  for name, row in rows.items()}
    return {
        "objective": objective, "cost_currency": joint_aura_rows.JOINT_CURRENCY,
        "probe_ids": list(reference["probe_ids"]),
        "probe_identity_sha256": reference["probe_identity_sha256"],
        "operator_identity_sha256_by_unit": identities,
        "assignment_identity_sha256": joint_aura_rows.joint_identity_sha256(identities),
        "uncertainty_scope": joint_aura_rows.PROBE_UNCERTAINTY_SCOPE,
        "measurement_status": "research",
        **(dev_stamp(timestamped=False) if dev_mode_enabled() else {}),
    }


def _quadratic_sample(sample, objective):
    return 0.5 * (math.fsum(x * x for x in sample) if objective == "additive"
                  else math.fsum(sample) ** 2)


def _sequence_samples(rows, price):
    columns = [joint_aura_rows.signed_sequence_probes(row["signed_per_probe"], row.get("sequence_attribution"))
               for row in rows]
    losses = [[price(sample) for sample in zip(*draw, strict=True)] for draw in zip(*columns, strict=True)]
    return [math.fsum(draw) for draw in losses], joint_aura_rows.row_uncertainty(losses)


def signed_probe_quadratic_summary(columns, *, objective: str = "additive") -> dict:
    """Quadratic moments of complete finite unit/probe columns, without pricing.

    This owns only arithmetic. Raw diagnostic callers must authenticate their
    measurements; assignment callers still require complete validated rows.
    """
    if objective not in ASSIGNMENT_OBJECTIVES:
        raise ValueError(f"unsupported joint AURA assignment objective: {objective!r}")
    columns = list(columns)
    if (not columns or len(columns[0]) < 2
            or any(len(column) != len(columns[0]) for column in columns)):
        raise ValueError("joint AURA requires complete aligned unit/probe columns")
    if any(not math.isfinite(value) for column in columns for value in column):
        raise ValueError("joint AURA requires finite signed unit/probe columns")
    values = [_quadratic_sample(sample, objective) for sample in zip(*columns)]
    mean, stderr = joint_aura_rows.sample_moments(values)
    return {"mean": mean, "standard_error": stderr, "per_probe": values}


def assignment_probe_summary(rows: Mapping, *, objective: str = "additive") -> dict:
    """Summarize one complete assignment on validated, common signed probes.

    The additive objective squares each unit's projection. The joint quadratic
    objective sums unit projections before squaring. Per-sequence rows apply
    the objective within each sequence and sum the results for each probe.
    """
    rows = _validated_assignment(rows, objective)
    if joint_aura_rows.uses_sequence_aggregation(next(iter(rows.values()))["joint_operator_identity"]):
        values, uncertainty = _sequence_samples(rows.values(), lambda sample: _quadratic_sample(sample, objective))
        mean, stderr = joint_aura_rows.sample_moments(values)
        moments = {"mean": mean, "standard_error": stderr, "per_probe": values, **uncertainty}
    else:
        moments = signed_probe_quadratic_summary(
            (row["signed_per_probe"] for row in rows.values()), objective=objective)
    return {"schema": "prismaquant.joint_aura.assignment_summary.v1",
            **_assignment_metadata(rows, objective),
            **moments}


def paired_assignment_difference(
    rows_a: Mapping, rows_b: Mapping, *, objective: str = "additive",
    attribution_groups: Mapping | None = None,
) -> dict:
    """A minus B, retaining common-probe covariance conditional on calibration.

    Both arms must name the complete same unit roster, including unchanged
    units (which still contribute cross terms to ``joint_quadratic``). Each
    candidate binds its own stored render/activation operator. Certified mode
    requires matching probe/source metadata; dev mode stamps differences and
    uses those samples unchanged. Numeric dimensions stay mandatory.
    """
    a, b = _validated_assignment(rows_a, objective), _validated_assignment(rows_b, objective)
    if a.keys() != b.keys():
        raise ValueError("paired joint AURA requires the same complete unit roster")
    pairs = []
    for name in a:
        left, right = a[name], b[name]
        operator_a, operator_b = left["joint_operator_identity"], right["joint_operator_identity"]
        joint_aura_rows.require_probe_alignment(left, right, where=f'paired assignment {name}',
            message='paired joint AURA assignment probe alignment mismatch')
        for field in ('shape', 'dtype', 'logical_bytes'):
            if operator_a['source_weight'][field] != operator_b['source_weight'][field]:
                raise ValueError(f'paired joint AURA source weight geometry mismatch: {name}')
        seal_check('source weight identity', operator_a['source_weight'], operator_b['source_weight'],
            where=f'paired assignment {name}',
            same=joint_aura_rows.joint_identity_sha256(operator_a['source_weight']) == joint_aura_rows.joint_identity_sha256(operator_b['source_weight']),
            refusal=lambda: ValueError(f'paired joint AURA source weight identity mismatch: {name}'))
        if operator_a['format'] == operator_b['format']:
            seal_check('operator identity', left['joint_operator_identity_sha256'],
                right['joint_operator_identity_sha256'], where=f'paired assignment {name}',
                refusal=lambda: ValueError(f'paired joint AURA changed operator identity for the same candidate: {name}'))
        pairs.append((left, right))
    moments = _paired_assignment_moments(pairs, objective)
    metadata_a, metadata_b = _assignment_metadata(a, objective), _assignment_metadata(b, objective)
    grouped = {}
    if attribution_groups is not None:
        if objective != "additive":
            raise ValueError("paired attribution groups require the additive allocator currency")
        for group, names in sorted(attribution_groups.items()):
            names = sorted(names)
            if not names or len(names) != len(set(names)) or any(name not in a for name in names):
                raise ValueError(f"paired attribution group has invalid unit roster: {group}")
            grouped[group] = {"members": names, **_paired_assignment_moments(
                [(a[name], b[name]) for name in names], objective)}
    return {
        "schema": "prismaquant.joint_aura.paired_assignment_difference.v1",
        "objective": objective, "cost_currency": joint_aura_rows.JOINT_CURRENCY,
        **moments, "probe_ids": metadata_a["probe_ids"],
        "probe_identity_sha256": metadata_a["probe_identity_sha256"],
        "assignment_a": metadata_a, "assignment_b": metadata_b,
        "uncertainty_scope": joint_aura_rows.PROBE_UNCERTAINTY_SCOPE, "measurement_status": "research",
        **({"group_differences": grouped} if attribution_groups is not None else {}),
        **(dev_stamp(timestamped=False) if dev_mode_enabled() else {}),
    }


def _paired_sample(sample, objective, *, squared=False):
    """Price aligned A, B unit pairs. Keep signed terms until the final sum."""
    if objective == "additive" and not squared:
        sample = tuple(x * x for x in sample)
    signed = (value if i % 2 == 0 else -value for i, value in enumerate(sample))
    if objective == "additive":
        return math.fsum(0.5 * value for value in signed)
    return 0.5 * math.fsum(signed) * math.fsum(sample)


def _paired_assignment_moments(pairs, objective):
    rows = [row for pair in pairs for row in pair]
    uncertainty = {}
    if joint_aura_rows.uses_sequence_aggregation(rows[0]["joint_operator_identity"]):
        values, uncertainty = _sequence_samples(rows, lambda sample: _paired_sample(sample, objective))
    else:
        key = "x2_per_probe" if objective == "additive" else "signed_per_probe"
        values = [_paired_sample(sample, objective, squared=True)
                  for sample in zip(*(row[key] for row in rows))]
    mean, stderr = joint_aura_rows.sample_moments(values)
    return {"mean_difference": mean, "paired_standard_error": stderr,
            "difference_per_probe": values, **uncertainty}
