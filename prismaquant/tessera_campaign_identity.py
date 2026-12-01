"""The checkpoint identity of one campaign unit, and its static input scales.

These functions bind a resumed row to the producer inputs of this run. They
moved here from ``tessera_campaign`` so that ``tessera_joint_aura`` can use
them without importing the campaign driver. ``tessera_campaign`` imports them
back, so its callers keep the same names.
"""
from __future__ import annotations

from collections.abc import Mapping

from prismaquant import tessera_campaign_wire as campaign_wire
from prismaquant import tessera_cell_measurement as cell_measurement


def _bound_tensor_signature(tensor):
    """Track one versioned tensor during a caller-owned immutable lifetime."""
    try:
        version = tensor._version
    except RuntimeError as exc:
        raise ValueError("bound checkpoint identity requires a version-tracked tensor") from exc
    return (id(tensor), tensor.untyped_storage().data_ptr(), tensor.storage_offset(),
            tuple(tensor.shape), tuple(tensor.stride()), tensor.device, tensor.dtype, version)


class _BoundCheckpointUnitIdentity:
    """Actual producer inputs shared only across one unit's closed format roster.

    This owns identity records, never weights or a second tensor cache. Strong
    references and storage/version guards delimit the caller's immutable source
    and H lifetime; close before unloading, replacing or mutating either tensor.
    The ordinary producer API supplies the source/H/settings identity once. Its
    recipe remains Tessera's per-format wire_recipe, not a copied receipt field.
    """

    def __init__(self, anchors, *, source_weight, calibration_source,
                 projected_unit, static_scales, retain_source_receipt=True, run_host_hash=None):
        import copy
        from dataclasses import replace
        import torch
        from types import SimpleNamespace
        from .production_weight_cache import _cb_cache_tensor_identity

        anchors = tuple(anchors)
        names = {anchor.qname for anchor in anchors}
        formats = {anchor.format_name for anchor in anchors}
        if len(names) != 1 or not formats or len(formats) != len(anchors):
            raise ValueError("bound checkpoint identity requires one unit's unique closed anchor roster")
        self._closed = False
        self._name = next(iter(names))
        self._formats = frozenset(formats)
        self._weight = source_weight
        self._weight_signature = _bound_tensor_signature(source_weight)
        if not bool(torch.isfinite(source_weight).all()):
            raise ValueError("bound checkpoint identity source is nonfinite")
        # A representative H-bearing anchor supplies the common calibration
        # record; H-free members remove that record, as the ordinary API does.
        representative = max(anchors, key=lambda anchor: bool(anchor.hessian_applied))
        self._calibration = calibration_source if representative.hessian_applied else None
        self._hessian = None if self._calibration is None else self._calibration.hessians[self._name]
        self._hessian_signature = None if self._hessian is None else _bound_tensor_signature(self._hessian)
        if self._hessian is not None and not bool(torch.isfinite(self._hessian).all()):
            raise ValueError("bound checkpoint identity Hessian is nonfinite")
        self._projection = projected_unit
        self._projection_record = copy.deepcopy(projected_unit)
        self._settings = self._calibration_settings()
        if run_host_hash is not None:
            # Move tensors on the caller before the worker reads them.
            source_weight = source_weight.detach().cpu()
            if self._hessian is not None:
                calibration_source = replace(calibration_source,
                    hessians={self._name: self._hessian.detach().cpu()})

        def hash_inputs():
            template = _checkpoint_anchor_identity(representative,
                weights={self._name: source_weight},
                menus={self._name: [SimpleNamespace(format_name=fmt) for fmt in formats]},
                calibration_source=calibration_source, static_scales=static_scales,
                projected_units={} if projected_unit is None else {self._name: projected_unit},
                check_scoring_metadata=False)
            receipt = _cb_cache_tensor_identity(source_weight) if retain_source_receipt else None
            return template, receipt

        self._template, self._source_receipt = (hash_inputs() if run_host_hash is None
                                                else run_host_hash(hash_inputs))
        self._guard()
        # H-free rosters retain no H receipt.
        self._campaign_hessian = (None if self._template["calibration"] is None else
                                  copy.deepcopy(self._template["calibration"]["hessian"]))

    def _calibration_settings(self):
        """Snapshot producer settings without resealing the resident Hessian."""
        if self._calibration is None:
            return None
        import copy
        api = campaign_wire.require_checkpoint_identity_api()
        source = self._calibration
        # This is ActivationSource.config_block() minus its capture_sha256()
        # call. The producer receipt has already sealed H in `_template`; a
        # lifetime guard must compare the same scalar/provenance inputs without
        # synchronizing and hashing H a second time.
        return {
            "ldlq_sigma": source.ldlq_sigma,
            "ldlq_block": (source.ldlq_block if isinstance(source.ldlq_block, int)
                           else copy.deepcopy(dict(source.ldlq_block))),
            "refit_objective": (source.refit_objective if isinstance(source.refit_objective, str)
                                else copy.deepcopy(dict(source.refit_objective))),
            "refit_objective_trailing": (
                None if source.refit_objective_trailing is None
                else source.refit_objective_trailing
                if isinstance(source.refit_objective_trailing, str)
                else copy.deepcopy(dict(source.refit_objective_trailing))),
            "refit_reach_floor": bool(source.refit_reach_floor),
            "refit_gauss_seidel": (bool(source.refit_gauss_seidel)
                                   if isinstance(source.refit_gauss_seidel, bool)
                                   else copy.deepcopy(dict(source.refit_gauss_seidel))),
            "hessian": {key: source.provenance[key] for key in api.HESSIAN_IDENTITY},
        }

    def _guard(self):
        if self._closed:
            raise ValueError("bound checkpoint identity is closed")
        if _bound_tensor_signature(self._weight) != self._weight_signature:
            raise ValueError("bound checkpoint source tensor changed")
        if self._calibration is not None:
            if (self._calibration.hessians.get(self._name) is not self._hessian or
                    _bound_tensor_signature(self._hessian) != self._hessian_signature):
                raise ValueError("bound checkpoint Hessian tensor changed")
            if self._calibration_settings() != self._settings:
                raise ValueError("bound checkpoint calibration settings changed")
        if self._projection != self._projection_record:
            raise ValueError("bound checkpoint producer projection changed")

    def derive(self, *, source_weight, qname, format_name, grid, rung,
               activation, projected_unit, structure=None):
        import copy
        self._guard()
        if (source_weight is not self._weight or qname != self._name or
                format_name not in self._formats or projected_unit != self._projection_record or
                (activation is not None and activation is not self._calibration)):
            raise ValueError("inputs differ from bound checkpoint unit")
        result = copy.deepcopy(self._template)
        result["calibration"] = None if activation is None else result["calibration"]
        if activation is not None and result["calibration"] is None:
            raise ValueError("bound checkpoint unit has no H-bearing identity")
        # served_recipe is the owner encoding_input_identity/unit_input_identity
        # stamp (tessera#662): the research wire_recipe wherever no structure
        # moves it, the served wire of a routed stack where one does.  Its full
        # settings, including body/plane/reach, are resolved anew; the template
        # holds nothing else that depends on structure.
        from tessera.export import served_recipe
        recipe = (served_recipe(grid, rung) if structure is None
                  else served_recipe(grid, rung, structure))
        result["recipe"] = {"grid": grid.name, "q256": rung, **recipe.to_config()}
        return result

    def source_receipt(self, source_weight):
        import copy
        self._guard()
        if source_weight is not self._weight or self._source_receipt is None:
            raise ValueError("bound checkpoint unit has no source receipt")
        return copy.deepcopy(self._source_receipt)

    def replace_calibration_source(self, calibration_source):
        """Adopt the post-export resident owner without changing the receipt.

        The reference source authenticates the same resident H objects.  The
        equality and identity checks make that handoff explicit: a new source,
        H, or numerical setting cannot silently inherit the old receipt.
        """
        if self._calibration is None:
            # This unit has an H-free closed roster. Its campaign H receipt
            # was sealed at construction, while derive() never consults an
            # activation owner for this roster; the later shared reference
            # owner therefore needs no per-unit rebinding.
            return
        if calibration_source is None or calibration_source.hessians.get(self._name) is not self._hessian:
            raise ValueError("replacement calibration Hessian differs from bound checkpoint unit")
        old = self._calibration
        self._calibration = calibration_source
        try:
            if self._calibration_settings() != self._settings:
                raise ValueError("replacement calibration settings differ from bound checkpoint unit")
            self._guard()
        except BaseException:
            self._calibration = old
            raise

    def campaign_inputs(self):
        """The unchanged producer source/H fields for the run-level receipt."""
        import copy
        self._guard()
        calibration = self._template["calibration"]
        return {"source": copy.deepcopy(self._template["source"]),
                "hessian": copy.deepcopy(self._campaign_hessian)}

    def hessian_identity(self, hessian):
        """The sealed producer H receipt, for exactly the bound tensor object.

        ``None`` for an H-free roster, which retains no H receipt.  Anything
        but the guarded tensor is refused: the receipt is a digest of that
        object's bytes and of nothing else, so it may stand in for
        ``tensor_identity`` only where the caller holds the same object.
        """
        import copy
        self._guard()
        if self._campaign_hessian is None:
            return None
        if hessian is not self._hessian:
            raise ValueError("bound checkpoint unit holds no H receipt for that tensor")
        return copy.deepcopy(self._campaign_hessian)

    def observed_metadata_bytes(self):
        """Report CPython reachable metadata after construction; not admission."""
        import sys
        # The source maps, tensors, and menu strings pre-date this hold.  This
        # diagnostic counts only its newly retained graph and is intentionally
        # not an allocator promise: `getsizeof` is interpreter-specific.
        borrowed = {id(self._weight), id(self._hessian), id(self._calibration),
                    id(self._name), *(id(value) for value in self._formats)}
        seen = set()
        def size(value):
            marker = id(value)
            if marker in seen or marker in borrowed:
                return 0
            seen.add(marker)
            total = sys.getsizeof(value)
            if isinstance(value, dict):
                total += sum(size(k) + size(v) for k, v in value.items())
            elif isinstance(value, (tuple, list, frozenset, set)):
                total += sum(size(item) for item in value)
            return total
        return size(self) + size(self.__dict__)

    def close(self):
        self._closed = True
        self._weight = self._hessian = self._calibration = None
        self._template = self._source_receipt = self._campaign_hessian = self._projection = None

    def __enter__(self):
        self._guard()
        return self

    def __exit__(self, exc_type, _exc, _traceback):
        try:
            if exc_type is None:
                self._guard()
        finally:
            self.close()


def bind_checkpoint_unit_identity(anchors, *, source_weight, calibration_source,
                                  projected_unit, static_scales,
                                  retain_source_receipt=True, run_host_hash=None):
    """Bind actual inputs once; accepts no caller-supplied hash or receipt."""
    return _BoundCheckpointUnitIdentity(anchors, source_weight=source_weight,
        calibration_source=calibration_source, projected_unit=projected_unit,
        static_scales=static_scales, retain_source_receipt=retain_source_receipt,
        run_host_hash=run_host_hash)


def _checkpoint_anchor_identity(anchor, *, weights, menus, calibration_source,
                                static_scales, projected_units=None, bound_unit=None,
                                structure=None, check_scoring_metadata: bool = True, profile=None):
    """The resumed row's inputs, as this run's producer would stamp them.

    A unit in ``projected_units`` (``{qname: producer unit record}``) is a
    packed expert the producer projects; its receipt is sealed with the
    producer's ``unit_input_identity`` -- the same encoding inputs plus the
    projection record -- because that is the identity the exporter's
    ``--cached-expert-units`` intake recomputes from the source bytes.  A
    dense unit keeps ``encoding_input_identity``.

    ONE gate per resumed row, in the order the producer resolves the inputs:
    the unit is priced, the format is a Tessera rung on the current menu, the
    Hessian applicability is what ``rung_accepts_hessian`` says for that
    rung's wire, and the A-side contract on the row is what
    :func:`cell_measurement.measure_cell` stamps for that rung under this run's static
    scales (:func:`cell_measurement.require_resumable_cell`).  Only then is the producer's
    ``encoding_input_identity`` asked for, so the wire receipt is verified
    against a row already known to be a price of this run.

    ``structure`` is the unit's serving structure when the run declares one
    (#1502). It moves the stamped recipe to the wire that structure is served
    on, exactly as :meth:`cell_measurement.CellRecipe.prepare` moves the encode, and is passed to
    the producer's identity functions only when set, so a run that declares
    none stamps what it always stamped.
    """
    from .tessera_formats import parse_tessera_format_name

    if anchor.qname not in weights:
        raise RuntimeError(f"checkpoint anchor names an unknown unit: {anchor.qname!r}")
    parsed = parse_tessera_format_name(anchor.format_name)
    if parsed is None:
        raise RuntimeError(f"checkpoint anchor format is not Tessera: {anchor.format_name!r}")
    family, rung = parsed
    if (anchor.family, anchor.body_rate_q256) != (family.name, rung):
        raise RuntimeError("checkpoint anchor family/rung disagrees with its format")
    if anchor.format_name not in {entry.format_name for entry in menus[anchor.qname]}:
        raise RuntimeError(f"checkpoint anchor is outside the current menu: {anchor.format_name}")
    activation = cell_measurement.resume_cell_activation(
        anchor, calibration_source, static_scales, structure=structure,
        check_scoring_metadata=check_scoring_metadata, profile=profile)
    api = campaign_wire.require_checkpoint_identity_api()
    projected = (projected_units or {}).get(anchor.qname)
    if bound_unit is not None:
        if not isinstance(bound_unit, _BoundCheckpointUnitIdentity):
            raise ValueError("expected an actual bound checkpoint unit identity")
        return bound_unit.derive(source_weight=weights[anchor.qname], qname=anchor.qname,
            format_name=anchor.format_name, grid=family.payload_grid(), rung=int(rung),
            activation=activation, projected_unit=projected, structure=structure)
    structured = {} if structure is None else {"structure": structure}
    if projected is not None:
        return api.unit_input_identity(
            weights[anchor.qname], dict(projected), family.payload_grid(), int(rung),
            activation=activation, **structured,
        )
    return api.encoding_input_identity(
        weights[anchor.qname], anchor.qname, family.payload_grid(), int(rung),
        activation=activation, **structured,
    )


def _static_input_scales(max_abs: "Mapping[str, float]", *, profile=None):
    """Per-unit static NVFP4 ``input_global_scale``, fused-sibling unified.

    ``(scales, policy)``.  Everything here is the owned NVFP4 activation
    contract, reused rather than restated: the resolved default policy names
    the formula (``resolve_input_global_scale_policy``), the scalar is the
    F32-rounded value an exported tensor would carry
    (``input_global_scale_from_max_abs``), and fused siblings share one
    conservative calibration maximum (``unify_fused_sibling_max_abs``) --
    vLLM concatenates q/k/v and gate/up and applies ONE activation scale, and
    Tessera's exporter joins its members' scales for the same module, so a
    per-member scale would price an A side no fused module executes.

    A unit whose calibration never saw a row keeps no scale; a W4A4 anchor on
    it then refuses in :func:`cell_measurement.measure_cell` rather than pricing dynamically.
    """
    from .nvfp4_activation_contract import (
        input_global_scale_from_max_abs, resolve_input_global_scale_policy,
        unify_fused_sibling_max_abs,
    )

    policy = resolve_input_global_scale_policy()
    positive = {name: float(value) for name, value in max_abs.items()
                if float(value) > 0.0}
    unified = unify_fused_sibling_max_abs(
        positive, profile=profile, tolerate_profile_errors=True)
    return {
        name: input_global_scale_from_max_abs(value, policy=policy)
        for name, value in unified.items()
    }, policy
