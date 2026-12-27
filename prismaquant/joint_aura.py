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
)
from .nvfp4_activation_contract import _served_nvfp4_act_qdq_enabled
from prismaquant.memory_management import env_truthy
from prismaquant.routed_experts import PackedExpertProjection
from .digests import DIRECT_ASCII_SPACED_STRICT, DIRECT_ASCII_STRICT, bytes_sha256hex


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

        # A frozen projection of token-ID lookups still has a priced output cotangent.
        output.requires_grad_(True).register_hook(project)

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
