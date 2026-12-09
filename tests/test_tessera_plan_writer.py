"""The serving plan is a PrismaQuant decision document (prismaquant #1587).

PrismaQuant's allocator chose the rates, so PrismaQuant writes the exporter's
plan itself, in the schema Tessera publishes (``tessera.serving_plan.v1``,
RobTand/tessera#687).  The model classification and the fused-scheme rule stay
Tessera's: the writer imports them from the Tessera package (never from
``experiments/``), so there is one statement of what a body Linear and a fused
scheme are.  The charged-bits sidecar is computed with PrismaQuant's own
``artifact_bpp`` -- in-tree now, with no ``--prismaquant`` tree to pass.

These tests drive the planning logic through a synthetic Tessera surface: the
same names the real package exports (``quantizable``, ``expert_stacks``,
``fused_module``, ``module_scheme_key`` ...), faked in-process so the decision
logic is testable on any pin.  The real-package import itself is covered by a
gated test that runs wherever ``tessera.export_serving`` is importable, and the
end-to-end export is covered by ``test_tessera_plan_bytes_equal.py``.
"""
import json
import re
from fractions import Fraction
from types import SimpleNamespace

import pytest

from prismaquant import tessera_plan_writer as writer

# -- the synthetic Tessera package surface ------------------------------------

QKV = ("model.layers.0.self_attn.q_proj.weight",
       "model.layers.0.self_attn.k_proj.weight",
       "model.layers.0.self_attn.v_proj.weight")
GATE_UP = ("model.layers.0.mlp.gate_proj.weight",
           "model.layers.0.mlp.up_proj.weight")
DENSE = {
    QKV[0]: (32, 32), QKV[1]: (8, 32), QKV[2]: (8, 32),
    "model.layers.0.self_attn.o_proj.weight": (32, 32),
    GATE_UP[0]: (64, 32), GATE_UP[1]: (64, 32),
    "model.layers.0.mlp.down_proj.weight": (32, 64),
    "model.layers.1.self_attn.o_proj.weight": (32, 32),
    "model.layers.1.mlp.down_proj.weight": (32, 64),
}
FUSED = {
    "model.layers.0.self_attn": QKV,
    "model.layers.0.mlp": GATE_UP,
}
STACK = "model.layers.2.mlp.experts"
STACK_TENSORS = {
    f"{STACK}.expert_0.{role}.weight": shape
    for role, shape in (("w1", (16, 32)), ("w3", (16, 32)), ("w2", (32, 16)))
}
ROUTER = "model.layers.2.mlp.gate"
ROSTER_IDENTITY = {"config_sha256": "c" * 64, "files": [], "tensors": {}}


def _surface(*, dense=None, routed=None, stacks=None, scheme=None):
    """A fake with the exact names the writer imports from the package."""
    dense = dict(DENSE) if dense is None else dense
    routed = dict(routed or {})
    stacks = stacks if stacks is not None else {}

    def fused_module(tensor, architecture=None, *, config=None, tensor_names=None):
        for module, members in FUSED.items():
            if tensor in members:
                return module, members
        return None

    def quantizable(model):
        return ([], dict(dense), {}, dict(routed))

    def expert_stacks(routed_shapes):
        # {stack: {expert: {projection: (name, shape)}}}, as the exporter returns.
        return {stack: {0: {name: (name, shape)
                             for name, shape in tensors.items()}}
                for stack, tensors in stacks.items()}

    _TesseraError = type("TesseraError", (Exception,), {})

    def units_from_plan(plan, shapes):
        # Like the real tessera.control.units_from_plan: every planned
        # tensor needs a shape, and a stack key has none, so the stacked
        # plan must refuse here exactly as it does on real Tessera.
        units = []
        for tensor in sorted(plan):
            if tensor not in shapes:
                raise _TesseraError(
                    f"{tensor} is planned but has no shape")
            value = plan[tensor]
            if isinstance(value, dict):
                units.append(SimpleNamespace(grid=value["grid"],
                                             q256=value["q256"]))
        return units

    return SimpleNamespace(
        MOE_ROUTER=re.compile(r"^.*\.mlp\.(?:gate|router)\.weight$"),
        MOE_SOURCE_UNPACKED="unpacked_per_expert",
        SERVING_PLAN_SCHEMA="tessera.serving_plan.v1",
        validate_serving_plan=lambda plan: None,
        TesseraError=_TesseraError,
        quantizable=quantizable,
        expert_stacks=expert_stacks,
        packed_expert_stacks=lambda packed: {},
        project_expert_plan=lambda *a, **k: {"stacks": {}},
        fused_module=fused_module,
        source_padding_rows=lambda module, members, config: {},
        body_layer=lambda tensor: int(tensor.split(".")[2]),
        family_for=lambda grid: {"E4M3": "TESSERA_E4M3",
                                 "E2M1x2": "TESSERA_NVFP4"}[grid],
        grid_for_name=lambda name: SimpleNamespace(name=name),
        module_scheme_key=lambda grid, q256, structure="dense": (
            scheme(grid) if scheme else (
                {"E4M3": "TESSERA_E4M3", "E2M1x2": "TESSERA_NVFP4"}[grid.name],
                grid.name, "WINDOW", "LUT")),
        units_from_plan=units_from_plan,
        uniform_control=lambda units, rule="nearest", assert_match=False:
            SimpleNamespace(grid="E4M3", q256=1024,
                            plan={"model.layers.0.mlp.down_proj.weight":
                                  {"grid": "E4M3", "q256": 1024}}),
        control_block=lambda control: {
            "schema": "tessera.uniform_control.v1",
            "control": {"grid": control.grid, "q256": control.q256,
                        "match": {"byte_matched": True, "control_bpp": 4.0,
                                  "candidate_bpp": 4.0, "relative_slack_ppm": 0.0,
                                  "fatter_arm": "neither"}}},
        selection_requirement=lambda units: {
            "requires_validation": len({(u.grid, u.q256) for u in units}) > 1,
            "distinct_rungs": sorted({(u.grid, u.q256) for u in units}),
            "mode_required": "validated-surrogate"},
        SOURCE_ROSTER_FIELDS=("config_sha256", "files", "tensors"),
        source_roster_identity=lambda model: ROSTER_IDENTITY,
    )


def _unit(tensor):
    return tensor[: -len(".weight")]


def _context(surface, config, tmp_path):
    return writer.model_plan_context(tmp_path, config, surface)


# -- planning: coverage, BF16 completion, per-role rungs ----------------------

def test_as_allocated_plans_exactly_the_allocation_and_completes_with_bf16(
        tmp_path):
    surface = _surface()
    config = {
        "model.layers.0.self_attn.q_proj": {"tessera_format": "TESSERA_E4M3_K1_R1024"},
        "model.layers.0.self_attn.k_proj": {"tessera_format": "TESSERA_E4M3_K1_R896"},
        "model.layers.0.self_attn.v_proj": {"tessera_format": "TESSERA_E4M3_K1_R768"},
        "model.layers.0.mlp.gate_proj": {"tessera_format": "TESSERA_E4M3_K1_R1024"},
        "model.layers.0.mlp.up_proj": {"tessera_format": "TESSERA_E4M3_K1_R896"},
        "model.layers.1.mlp.down_proj": "BF16",
    }
    shapes, members, layouts = writer.model_plan_context(tmp_path, config, surface)
    plan, provenance = writer.build_serving_plan(config, shapes, cover="as-allocated",
                                    allow_disagreement=False,
                                    control_rule="nearest", with_control=True,
                                    surface=surface)
    assert plan["model.layers.0.self_attn.q_proj.weight"] == {"grid": "E4M3", "q256": 1024}
    assert plan["model.layers.0.self_attn.k_proj.weight"] == {"grid": "E4M3", "q256": 896}
    assert plan["model.layers.0.self_attn.v_proj.weight"] == {"grid": "E4M3", "q256": 768}
    assert plan["model.layers.0.mlp.gate_proj.weight"] == {"grid": "E4M3", "q256": 1024}
    assert plan["model.layers.0.mlp.up_proj.weight"] == {"grid": "E4M3", "q256": 896}
    # differing rungs inside one fused module are NOT a disagreement (#37)
    assert provenance["fused_disagreements"] == []
    # every body Linear the allocation did not name is explicit BF16
    assert plan["model.layers.0.self_attn.o_proj.weight"] == "BF16"
    assert plan["model.layers.0.mlp.down_proj.weight"] == "BF16"
    assert plan["model.layers.1.self_attn.o_proj.weight"] == "BF16"
    assert plan["model.layers.1.mlp.down_proj.weight"] == "BF16"
    coverage = provenance["coverage"]
    assert coverage["mode"] == "as-allocated"
    assert coverage["planned_tessera_units"] == 5
    assert coverage["planned_bf16_units"] == 4
    assert coverage["unplanned_body_linears"] == 0


def test_fused_scheme_disagreement_refuses(tmp_path):
    surface = _surface()
    config = {
        "model.layers.0.self_attn.q_proj": {"tessera_format": "TESSERA_E4M3_K1_R1024"},
        "model.layers.0.self_attn.k_proj": {"tessera_format": "TESSERA_E2M1_K2_R896"},
        "model.layers.0.self_attn.v_proj": {"tessera_format": "TESSERA_E4M3_K1_R768"},
    }
    shapes, _members, _layouts = writer.model_plan_context(tmp_path, config, surface)
    with pytest.raises(SystemExit, match="do not share one scheme"):
        writer.build_serving_plan(config, shapes, cover="as-allocated", allow_disagreement=False,
                     control_rule="nearest", with_control=True, surface=surface)


def test_allow_fused_disagreement_demotes_the_whole_group_to_bf16(
        tmp_path):
    surface = _surface()
    config = {
        "model.layers.0.self_attn.q_proj": {"tessera_format": "TESSERA_E4M3_K1_R1024"},
        "model.layers.0.self_attn.k_proj": {"tessera_format": "TESSERA_E2M1_K2_R896"},
        "model.layers.0.self_attn.v_proj": {"tessera_format": "TESSERA_E4M3_K1_R768"},
        "model.layers.0.mlp.gate_proj": {"tessera_format": "TESSERA_E4M3_K1_R1024"},
        "model.layers.0.mlp.up_proj": {"tessera_format": "TESSERA_E4M3_K1_R1024"},
    }
    shapes, _m, _l = writer.model_plan_context(tmp_path, config, surface)
    plan, provenance = writer.build_serving_plan(config, shapes, cover="as-allocated",
                                    allow_disagreement=True,
                                    control_rule="nearest", with_control=True,
                                    surface=surface)
    for member in QKV:
        assert plan[member] == "BF16"
    disagreement = provenance["fused_disagreements"][0]
    assert disagreement["module"] == "model.layers.0.self_attn"
    assert disagreement["planned_as"] == "BF16"
    assert provenance["totals"]["demoted_to_bf16_params"] == sum(
        DENSE[m][0] * DENSE[m][1] for m in QKV)
    # the agreeing fused module is untouched
    assert plan["model.layers.0.mlp.gate_proj.weight"] == {"grid": "E4M3", "q256": 1024}


def test_partially_allocated_fused_module_is_a_disagreement(tmp_path):
    surface = _surface()
    config = {"model.layers.0.self_attn.q_proj":
              {"tessera_format": "TESSERA_E4M3_K1_R1024"}}
    shapes, _m, _l = writer.model_plan_context(tmp_path, config, surface)
    with pytest.raises(SystemExit, match="do not share one scheme"):
        writer.build_serving_plan(config, shapes, cover="as-allocated", allow_disagreement=False,
                     control_rule="nearest", with_control=True, surface=surface)


# -- refusals the inputs decide on their own ----------------------------------

def test_group_option_spelling_is_refused_by_name():
    config = {"model.layers.0.mlp.down_proj":
              {"tessera_format": "TESSERA_E4M3_K1_G3"}}
    with pytest.raises(SystemExit, match="whole-GROUP option"):
        writer.parse_entry("model.layers.0.mlp.down_proj",
                           config["model.layers.0.mlp.down_proj"])


def test_entry_refuses_family_that_disagrees_with_format():
    entry = {"tessera_format": "TESSERA_E4M3_K1_R1024", "tessera_family": "TESSERA_E2M1_K2"}
    before = dict(entry)
    with pytest.raises(writer.PlanError) as caught:
        writer.parse_entry("model.layers.0.linear", entry)
    assert str(caught.value) == (
        "model.layers.0.linear: tessera_family 'TESSERA_E2M1_K2' disagrees "
        "with tessera_format 'TESSERA_E4M3_K1_R1024'")
    assert entry == before


def test_non_tessera_quantized_choice_is_refused():
    surface = _surface()
    config = {"model.layers.0.mlp.down_proj": "AWQ"}
    with pytest.raises(SystemExit, match="non-Tessera QUANTISED choice"):
        writer.refuse_before_source(config, surface)


def test_immutable_router_must_remain_bf16():
    surface = _surface()
    config = {ROUTER: {"tessera_format": "TESSERA_E4M3_K1_R1024"}}
    with pytest.raises(SystemExit, match="must remain BF16"):
        writer.refuse_before_source(config, surface)


def test_allocation_unit_absent_from_the_model_refuses(tmp_path):
    surface = _surface()
    config = {"model.layers.9.mlp.up_proj":
              {"tessera_format": "TESSERA_E4M3_K1_R1024"}}
    shapes, members, layouts = writer.model_plan_context(tmp_path, config, surface)
    with pytest.raises(SystemExit,
                       match="absent from the producer's logical body projection"):
        writer.plan_from_assignment(config, shapes, members, layouts,
                                    model=tmp_path, cover="as-allocated",
                                    allow_disagreement=False,
                                    control_rule="nearest", with_control=True,
                                    surface=surface)


# -- broadcast-by-role --------------------------------------------------------

def test_broadcast_by_role_extrapolates_and_stamps(tmp_path):
    surface = _surface()
    config = {"model.layers.0.mlp.down_proj":
              {"tessera_format": "TESSERA_E4M3_K1_R1024"}}
    shapes, _m, _l = writer.model_plan_context(tmp_path, config, surface)
    plan, provenance = writer.build_serving_plan(config, shapes, cover="broadcast-by-role",
                                    allow_disagreement=False,
                                    control_rule="nearest", with_control=True,
                                    surface=surface)
    assert plan["model.layers.0.mlp.down_proj.weight"] == {"grid": "E4M3", "q256": 1024}
    assert plan["model.layers.1.mlp.down_proj.weight"] == {"grid": "E4M3", "q256": 1024}
    assert provenance["coverage"]["extrapolated"] is True
    assert provenance["coverage"]["broadcast_from_layer"] == 0


def test_broadcast_by_role_needs_a_single_layer():
    surface = _surface()
    config = {
        "model.layers.0.mlp.down_proj": {"tessera_format": "TESSERA_E4M3_K1_R1024"},
        "model.layers.1.mlp.down_proj": {"tessera_format": "TESSERA_E4M3_K1_R896"},
    }
    with pytest.raises(SystemExit, match="single-layer allocation"):
        writer.build_serving_plan(config, dict(DENSE),
                     cover="broadcast-by-role", allow_disagreement=False,
                     control_rule="nearest", with_control=True, surface=surface)


# -- routed expert stacks -----------------------------------------------------

def _stack_surface():
    return _surface(
        routed=STACK_TENSORS, stacks={STACK: STACK_TENSORS})


def test_a_routed_stack_is_planned_at_one_exact_rung(tmp_path):
    surface = _stack_surface()
    # a planned stack revalidates its geometry against the model config.
    (tmp_path / "config.json").write_text("{}")
    fmt = {"tessera_format": "TESSERA_E4M3_K1_R1024"}
    config = {
        "model.layers.0.self_attn.q_proj": fmt,
        "model.layers.0.self_attn.k_proj": fmt,
        "model.layers.0.self_attn.v_proj": fmt,
        **{f"{STACK}.expert_0.{role}": fmt
           for role in ("w1", "w3", "w2")},
    }
    shapes, members, layouts = writer.model_plan_context(tmp_path, config, surface)
    plan, provenance, _logical = writer.plan_from_assignment(
        config, shapes, members, layouts, model=tmp_path, cover="as-allocated",
        allow_disagreement=False, control_rule="nearest", with_control=True,
        surface=surface)
    assert plan[STACK] == {"grid": "E4M3", "q256": 1024,
                           "source_layout": "unpacked_per_expert"}
    for tensor in STACK_TENSORS:
        assert tensor not in plan
    assert provenance["expert_stacks"][STACK]["planned_as"] == {
        "grid": "E4M3", "q256": 1024, "source_layout": "unpacked_per_expert"}


def test_the_uniform_plan_reads_the_logical_leaves_not_the_stack(tmp_path):
    """Regression: --write-uniform-plan fed the stacked plan to
    units_from_plan, whose stack key has no shape.  Real Tessera raises
    ``<stack> is planned but has no shape`` there (PB 1dce79c2 step [3]);
    the double used to ignore shapes and hid it."""
    surface = _stack_surface()
    (tmp_path / "config.json").write_text("{}")
    fmt = {"tessera_format": "TESSERA_E4M3_K1_R1024"}
    config = {
        "model.layers.0.self_attn.q_proj": fmt,
        "model.layers.0.self_attn.k_proj": fmt,
        "model.layers.0.self_attn.v_proj": fmt,
        **{f"{STACK}.expert_0.{role}": fmt
           for role in ("w1", "w3", "w2")},
    }
    shapes, members, layouts = writer.model_plan_context(tmp_path, config, surface)
    plan, _provenance, logical = writer.plan_from_assignment(
        config, shapes, members, layouts, model=tmp_path, cover="as-allocated",
        allow_disagreement=False, control_rule="nearest", with_control=True,
        surface=surface)
    assert STACK in plan and STACK not in logical
    assert surface.units_from_plan(logical, shapes)
    with pytest.raises(surface.TesseraError, match="has no shape"):
        surface.units_from_plan(plan, shapes)


def test_the_plan_declares_its_schema_and_self_validates(tmp_path):
    surface = _surface()
    assert writer.PLAN_SCHEMA == surface.SERVING_PLAN_SCHEMA
    one = {"tessera_format": "TESSERA_E4M3_K1_R1024"}
    config = {
        "model.layers.0.self_attn.q_proj": one,
        "model.layers.0.self_attn.k_proj": one,
        "model.layers.0.self_attn.v_proj": one,
    }
    shapes, members, layouts = writer.model_plan_context(tmp_path, config, surface)
    plan, _provenance, _logical = writer.plan_from_assignment(
        config, shapes, members, layouts, model=tmp_path, cover="as-allocated",
        allow_disagreement=False, control_rule="nearest", with_control=False,
        surface=surface)
    assert plan["schema"] == "tessera.serving_plan.v1"

    def _refusing(plan):
        raise ValueError("has an invalid entry 'x': no such thing")
    surface.validate_serving_plan = _refusing
    with pytest.raises(SystemExit, match="the writer's own plan fails"):
        writer.plan_from_assignment(
            config, shapes, members, layouts, model=tmp_path, cover="as-allocated",
            allow_disagreement=False, control_rule="nearest", with_control=False,
            surface=surface)


def test_mixed_choices_inside_a_stack_refuse(tmp_path):
    surface = _stack_surface()
    config = {
        "model.layers.0.self_attn.q_proj": {"tessera_format": "TESSERA_E4M3_K1_R1024"},
        "model.layers.0.self_attn.k_proj": {"tessera_format": "TESSERA_E4M3_K1_R1024"},
        "model.layers.0.self_attn.v_proj": {"tessera_format": "TESSERA_E4M3_K1_R1024"},
        f"{STACK}.expert_0.w1": {"tessera_format": "TESSERA_E4M3_K1_R1024"},
        f"{STACK}.expert_0.w3": {"tessera_format": "TESSERA_E4M3_K1_R896"},
        f"{STACK}.expert_0.w2": {"tessera_format": "TESSERA_E4M3_K1_R1024"},
    }
    shapes, members, layouts = writer.model_plan_context(tmp_path, config, surface)
    with pytest.raises(SystemExit, match="one exact rung"):
        writer.plan_from_assignment(config, shapes, members, layouts,
                                    model=tmp_path, cover="as-allocated",
                                    allow_disagreement=False,
                                    control_rule="nearest", with_control=True,
                                    surface=surface)


def test_carried_projection_supplies_the_stack_membership(tmp_path):
    surface = _stack_surface()
    (tmp_path / "config.json").write_text("{}")
    packed_layout = "out_first_chunked"
    producer_stacks = {
        STACK: {"source_layout": packed_layout,
                "units": [{"tensor": name, "rows": shape[0], "cols": shape[1]}
                          for name, shape in STACK_TENSORS.items()]}}
    surface.project_expert_plan = lambda *a, **k: {"stacks": producer_stacks}
    fmt = {"tessera_format": "TESSERA_E4M3_K1_R1024"}
    config = {
        "model.layers.0.self_attn.q_proj": fmt,
        "model.layers.0.self_attn.k_proj": fmt,
        "model.layers.0.self_attn.v_proj": fmt,
        **{f"{STACK}.expert_0.{role}": fmt for role in ("w1", "w3", "w2")},
        "__prismaquant__": {
            "tessera_expert_projection": {
                "schema": "prismaquant.tessera_expert_projection.v1",
                "request": {"stacks": [STACK]},
                "producer": {
                    "schema": "tessera.expert_projection.v1",
                    "source": dict(ROSTER_IDENTITY),
                    "stacks": producer_stacks},
                "stacks": {
                    STACK: {
                        _unit(name): {"tensor": name,
                                      "rows": shape[0], "cols": shape[1]}
                        for name, shape in STACK_TENSORS.items()}}},
        },
    }
    shapes, members, layouts = writer.model_plan_context(tmp_path, config, surface)
    assert layouts[STACK] == packed_layout
    plan, provenance, _logical = writer.plan_from_assignment(
        config, shapes, members, layouts, model=tmp_path, cover="as-allocated",
        allow_disagreement=False, control_rule="nearest", with_control=True,
        surface=surface)
    assert plan[STACK]["source_layout"] == packed_layout


def test_carried_projection_disagreement_with_the_producer_refuses(
        tmp_path):
    surface = _stack_surface()
    (tmp_path / "config.json").write_text("{}")
    producer_stacks = {
        STACK: {"source_layout": "unpacked_per_expert",
                "units": [{"tensor": name, "rows": shape[0], "cols": shape[1]}
                          for name, shape in STACK_TENSORS.items()]}}
    surface.project_expert_plan = lambda *a, **k: {"stacks": producer_stacks}
    fmt = {"tessera_format": "TESSERA_E4M3_K1_R1024"}
    config = {
        "model.layers.0.self_attn.q_proj": fmt,
        "model.layers.0.self_attn.k_proj": fmt,
        "model.layers.0.self_attn.v_proj": fmt,
        f"{STACK}.expert_0.w1": fmt,
        "__prismaquant__": {
            "tessera_expert_projection": {
                "schema": "prismaquant.tessera_expert_projection.v1",
                "request": {"stacks": [STACK]},
                "producer": {
                    "schema": "tessera.expert_projection.v1",
                    "source": dict(ROSTER_IDENTITY),
                    "stacks": {"OTHER": {"units": []}}},
                "stacks": {}},
        },
    }
    with pytest.raises(SystemExit,
                       match="current source projection|stack binding"):
        writer.model_plan_context(tmp_path, config, surface)


# -- the charged-bits sidecar is PrismaQuant's own accounting -----------------

def test_the_sidecar_carries_prismaquant_wire_accounting(tmp_path):
    from prismaquant.tessera_formats import artifact_bpp
    surface = _surface()
    config = {
        "model.layers.0.self_attn.q_proj": {"tessera_format": "TESSERA_E4M3_K1_R1024"},
        "model.layers.0.self_attn.k_proj": {"tessera_format": "TESSERA_E4M3_K1_R896"},
        "model.layers.0.self_attn.v_proj": {"tessera_format": "TESSERA_E4M3_K1_R768"},
        "model.layers.0.mlp.gate_proj": {"tessera_format": "TESSERA_E4M3_K1_R1024"},
        "model.layers.0.mlp.up_proj": {"tessera_format": "TESSERA_E4M3_K1_R896"},
    }
    shapes, _m, _l = writer.model_plan_context(tmp_path, config, surface)
    plan, provenance = writer.build_serving_plan(config, shapes, cover="as-allocated",
                                    allow_disagreement=False,
                                    control_rule="nearest", with_control=True,
                                    surface=surface)
    units = {u["qname"]: u for u in provenance["units"]}
    expected = Fraction(artifact_bpp("TESSERA_E4M3_K1", 1024, shape=(32, 32))) * 32 * 32
    assert units["model.layers.0.self_attn.q_proj"]["prismaquant_charged_bits_exact"] == \
        [expected.numerator, expected.denominator]
    assert units["model.layers.0.self_attn.q_proj"]["prismaquant_charged_bpp"] == \
        float(expected / (32 * 32))
    assert provenance["totals"]["prismaquant_charged_bpp"] is not None


# -- the plan document and its provenance -------------------------------------

def test_the_plan_and_provenance_schemas_are_named(tmp_path):
    surface = _surface()
    fmt = {"tessera_format": "TESSERA_E4M3_K1_R1024"}
    config = {f"model.layers.0.self_attn.{role}_proj": fmt
              for role in ("q", "k", "v")}
    config.update({f"model.layers.0.mlp.{role}_proj": fmt
                   for role in ("gate", "up")})
    shapes, _m, _l = writer.model_plan_context(tmp_path, config, surface)
    plan, provenance = writer.build_serving_plan(config, shapes, cover="as-allocated",
                                    allow_disagreement=False,
                                    control_rule="nearest", with_control=True,
                                    surface=surface)
    assert provenance["schema"] == "prismaquant.tessera_plan.v1"
    assert provenance["plan_schema"] == "tessera.serving_plan.v1"
    assert provenance["uniform_control"]["built"] is True
    # one distinct (grid, rung) pair: no unvalidated selection sits in this plan.
    assert provenance["selection"]["requires_validation"] is False


def test_main_writes_the_plan_and_the_sidecar(tmp_path, monkeypatch):
    surface = _surface()
    monkeypatch.setattr(writer, "tessera_surface", lambda: surface)
    (tmp_path / "model").mkdir()
    assignment = tmp_path / "layer_config.json"
    fmt = {"tessera_format": "TESSERA_E4M3_K1_R1024"}
    assignment.write_text(json.dumps({
        **{f"model.layers.0.self_attn.{role}_proj": fmt for role in ("q", "k", "v")},
        **{f"model.layers.0.mlp.{role}_proj": fmt for role in ("gate", "up")},
        "model.layers.1.mlp.down_proj": "BF16"}))
    out = tmp_path / "plan.json"
    rc = writer.main([str(assignment), str(tmp_path / "model"), str(out)])
    assert rc == 0
    plan = json.loads(out.read_text())
    assert plan["model.layers.0.self_attn.q_proj.weight"] == {"grid": "E4M3", "q256": 1024}
    sidecar = json.loads(out.with_suffix(".json.provenance.json").read_text())
    assert sidecar["schema"] == "prismaquant.tessera_plan.v1"


# -- the Tessera surface itself ------------------------------------------------

def test_the_surface_imports_from_the_package_not_experiments():
    """``tessera_surface`` binds the package names; old pins refuse by name.

    On the 38e96012 pin the package does not carry ``tessera.export_serving``
    yet, so the writer must refuse with the pin requirement named
    (RobTand/tessera#687).  On a pin that packages it, the surface must bind
    the package's own objects.
    """
    try:
        import importlib
        module = importlib.import_module("tessera.export_serving")
        serving_plan = importlib.import_module("tessera.serving_plan")
    except ImportError:
        with pytest.raises(RuntimeError, match="tessera#687"):
            writer.tessera_surface()
        return
    surface = writer.tessera_surface()
    assert surface.quantizable is module.quantizable
    assert surface.module_scheme_key is serving_plan.module_scheme_key


@pytest.mark.parametrize("members", [QKV, GATE_UP])
def test_two_term_fused_members_share_one_activation(members):
    from prismaquant.activation_operators import FP8_T2

    config = {name.removesuffix(".weight"): "TESSERA_E4M3_K1_R1024" for name in members}
    options = dict(cover="as-allocated", allow_disagreement=True, surface=_surface(),
                   with_control=False)
    plan, provenance = writer.build_serving_plan(config, DENSE, **options)
    assert provenance["quant_method"] == "tessera"
    assert all(plan[name] == {"grid": "E4M3", "q256": 1024} for name in members)
    selected = {"tessera_format": "TESSERA_E4M3_K1_R1024", "activation_contract": FP8_T2}
    config[members[0].removesuffix(".weight")] = selected
    with pytest.raises(writer.PlanError, match="fused siblings must share one activation_contract"):
        writer.build_serving_plan(config, DENSE, **options)
    config = dict.fromkeys(config, selected)
    plan, provenance = writer.build_serving_plan(config, DENSE, **options)
    assert provenance["quant_method"] == "tessera_activation_v1"
    assert all(plan[name] == {"grid": "E4M3", "q256": 1024, "activation_contract": FP8_T2}
               for name in members)
    assert all(entry == "BF16" for name, entry in plan.items() if name not in members)


def test_two_term_routed_operator_belongs_to_the_stack():
    from prismaquant.activation_operators import NVFP4_T2

    names = tuple(STACK_TENSORS)
    layout = {STACK: "unpacked_per_expert"}
    modules = {name: {"grid": "E2M1x2", "q256": 896, "activation_contract": NVFP4_T2}
               for name in names}
    stacked = writer.stack_plan(modules, {STACK: names}, layout)
    assert stacked == {STACK: {**modules[names[0]], "source_layout": layout[STACK]}}
    assert writer.checkpoint_quant_method(stacked) == "tessera_activation_v1"
    modules[names[0]].pop("activation_contract")
    with pytest.raises(writer.PlanError, match="routed stack must share one activation_contract"):
        writer.stack_plan(modules, {STACK: names}, layout)


def test_residency_delta_counts_one_fused_scale_and_one_stack():
    from prismaquant.activation_operators import NVFP4_T2

    static = {"grid": "E2M1x2", "q256": 896}
    dynamic = {**static, "activation_contract": NVFP4_T2}
    plan = {**dict.fromkeys(QKV, dynamic), **dict.fromkeys(GATE_UP, static),
            STACK: dict(dynamic, source_layout="unpacked_per_expert")}
    report = writer.static_activation_residency(plan, {STACK: {"experts": 8}}, _surface())
    assert report == {"static_input_scale_bytes_per_rank": 4,
                      "resident_bytes_delta_from_legacy_per_rank": -108}


def test_glm_mla_operator_and_scale_count_use_checkpoint_config(tmp_path):
    from tessera.metadata import fused_module

    from prismaquant.activation_operators import NVFP4_T2, candidate_format

    surface = _surface()
    surface.fused_module = fused_module
    names = ["model.layers.0.self_attn." + leaf for leaf in ("q_a_proj", "kv_a_proj_with_mqa")]
    shapes = {name + ".weight": (64, 64) for name in names}
    (tmp_path / "config.json").write_text(json.dumps({
        "architectures": ["Glm5NextForConditionalGeneration"],
        "text_config": {"layer_types": ["deepseek_sparse_attention"], "q_lora_rank": 32},
    }))
    base = "TESSERA_E2M1_K2_R896"
    t2 = candidate_format(base, NVFP4_T2)
    args = dict(model=tmp_path, cover="as-allocated", allow_disagreement=False,
                surface=surface, with_control=False)
    with pytest.raises(writer.PlanError, match="fused_qkv_a_proj.*must share one activation_contract"):
        writer.plan_from_assignment(dict(zip(names, (base, t2))), shapes, {}, {}, **args)
    plan, evidence, _logical = writer.plan_from_assignment(
        dict.fromkeys(names, t2), shapes, {}, {}, **args)
    assert all(plan[tensor]["activation_contract"] == NVFP4_T2 for tensor in shapes)
    assert evidence["activation_residency"] == {
        "static_input_scale_bytes_per_rank": 0,
        "resident_bytes_delta_from_legacy_per_rank": -4,
    }


def test_uniform_rate_control_preserves_activation_and_refuses_another_grid():
    from prismaquant.activation_operators import FP8_T2

    tensor = "model.layers.0.mlp.down_proj.weight"
    selected = {tensor: {"grid": "E4M3", "q256": 1024, "activation_contract": FP8_T2}}
    uniform = {tensor: {"grid": "E4M3", "q256": 1152}}
    assert writer.uniform_activation_plan(selected, uniform) == {
        tensor: {"grid": "E4M3", "q256": 1152, "activation_contract": FP8_T2}}
    assert "activation_contract" not in uniform[tensor]
    with pytest.raises(writer.PlanError, match="uniform grid E2M1x2 cannot execute"):
        writer.uniform_activation_plan(selected, {tensor: {"grid": "E2M1x2", "q256": 896}})


def test_legacy_e2m1_k1_scale_is_counted_in_a_mixed_plan():
    from prismaquant.activation_operators import NVFP4_T2

    plan = {
        "model.layers.0.mlp.down_proj.weight": {"grid": "E2M1", "q256": 768},
        "model.layers.1.mlp.down_proj.weight": {
            "grid": "E2M1x2", "q256": 896, "activation_contract": NVFP4_T2},
    }
    assert writer.static_activation_residency(plan, {}, _surface()) == {
        "static_input_scale_bytes_per_rank": 4,
        "resident_bytes_delta_from_legacy_per_rank": -4,
    }


def test_mixed_family_control_grid_activation_and_routed_stack(tmp_path, monkeypatch):
    from prismaquant.activation_operators import FP8_T2, NVFP4_T2

    surface = _stack_surface()
    surface.units_from_plan = lambda plan, shapes: [
        SimpleNamespace(tensor=t, grid=v["grid"] if isinstance(v, dict) else "BF16",
                        q256=v["q256"] if isinstance(v, dict) else None, is_tessera=isinstance(v, dict))
        for t, v in sorted(plan.items())]

    def _ctrl(units, rule="nearest", assert_match=False, grid=None):
        grids = sorted({u.grid for u in units if u.is_tessera})
        if grid is None and len(grids) != 1:
            raise surface.TesseraError(f"spans {len(grids)} grids ({', '.join(grids)})")
        chosen = grid or grids[0]
        return SimpleNamespace(grid=chosen, q256=1088, plan={
            u.tensor: ({"grid": chosen, "q256": 1088} if u.is_tessera else "BF16") for u in units})

    surface.uniform_control = _ctrl
    monkeypatch.setattr(writer, "tessera_surface", lambda: surface)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}")
    e4m3 = {"tessera_format": "TESSERA_E4M3_K1_R1024", "activation_contract": FP8_T2}
    e2m1 = {"tessera_format": "TESSERA_E2M1_K2_R896", "activation_contract": NVFP4_T2}
    assignment = tmp_path / "layer_config.json"
    assignment.write_text(json.dumps({
        **{n.removesuffix(".weight"): e4m3 for n in QKV},
        **{n.removesuffix(".weight"): e2m1 for n in GATE_UP},
        **{f"{STACK}.expert_0.{r}": e2m1 for r in ("w1", "w3", "w2")},
        "model.layers.0.mlp.down_proj": "BF16"}))

    out_plain = tmp_path / "plain.json"
    assert writer.main([str(assignment), str(model_dir), str(out_plain)]) == 0
    assert json.loads(out_plain.with_suffix(".json.provenance.json").read_text())["uniform_control"]["built"] is False
    for idx, extra in enumerate((
        ["--control-grid", "E4M3", "--control-activation-contract", NVFP4_T2],
        ["--control-grid", "E4M3", "--control-activation-contract", NVFP4_T2, "--write-uniform-plan", str(tmp_path / "u.json")],
        ["--control-activation-contract", FP8_T2],
    )):
        bad_out = tmp_path / f"bad_{idx}.json"
        pytest.raises(writer.PlanError, writer.main, [str(assignment), str(model_dir), str(bad_out), *extra])
        assert not bad_out.exists() and not bad_out.with_suffix(".json.provenance.json").exists() and not (tmp_path / "u.json").exists()

    out_mixed, uniform_out = tmp_path / "mixed.json", tmp_path / "uniform.json"
    assert writer.main([str(assignment), str(model_dir), str(out_mixed), "--control-grid", "E4M3",
                        "--control-activation-contract", FP8_T2, "--write-uniform-plan", str(uniform_out)]) == 0
    sidecar = json.loads(out_mixed.with_suffix(".json.provenance.json").read_text())
    uniform_plan, expected = json.loads(uniform_out.read_text()), {"grid": "E4M3", "q256": 1088, "activation_contract": FP8_T2}
    assert sidecar["uniform_control"]["built"] is True and sidecar["uniform_control"]["control"]["grid"] == "E4M3"
    assert all(uniform_plan[t] == expected for t in (*QKV, *GATE_UP)) and uniform_plan[STACK] == {**expected, "source_layout": "unpacked_per_expert"}
    assert uniform_plan["model.layers.0.mlp.down_proj.weight"] == "BF16"


def test_padded_role_is_priced_at_its_wire_shape_over_source_params():
    """Round 6/7 item 8 / C: a GLM NoPE kv_a_proj_with_mqa of 60 x 256 encodes 64 x 256.

    The unit, the plan total and the uniform control all charge the wire;
    bpp stays over the 15,360 source parameters.  The match equals
    test_shipcard_uniform_control.PADDED_PLANNER_MATCH, the block fill-control
    and verify accept for the exported role.
    """
    pytest.importorskip("tessera.serving.dense_ownership")
    name = "model.layers.0.self_attn.kv_a_proj_with_mqa"
    glm = {"mla_use_nope": True, "qk_rope_head_dim": 4, "q_lora_rank": None}
    surface = writer.tessera_surface()
    assert writer.wire_shapes({name + ".weight": (60, 256)}, surface, config=glm) == {name + ".weight": (64, 256)}
    _plan, provenance = writer.build_serving_plan(
        {name: "TESSERA_E4M3_K1_R1024"}, {name + ".weight": (60, 256)}, cover="as-allocated",
        allow_disagreement=False, surface=surface, model_config=glm)
    match = provenance["uniform_control"]["control"]["match"]
    assert {key: match[key] for key in ("candidate_bits", "control_bits", "varying_params")} == {
        "candidate_bits": 197632, "control_bits": 197632, "varying_params": 15360}
    assert provenance["totals"]["prismaquant_charged_bits"] == 197632
    assert [unit["prismaquant_charged_bits"] for unit in provenance["units"]] == [197632]
    assert match["candidate_bpp"] == 197632 / 15360


# --- moved from test_tessera_plan_broadcast_shape_audit.py ----------------------------------

@pytest.mark.parametrize("prefix", ["model.layers", "model.language_model.layers"])
@pytest.mark.parametrize("target_columns", [64, 96], ids=["equal_shape", "unequal_shape"])
def test_broadcast_preserves_actual_priced_source_shape(tmp_path, prefix, target_columns):
    # torch loads here so the writer tests other modules import stay torch-free.
    import torch
    from safetensors.torch import save_file

    model = tmp_path / "model"
    model.mkdir()
    source = f"{prefix}.0.mlp.down_proj"
    target = f"{prefix}.1.mlp.down_proj"
    save_file({
        source + ".weight": torch.zeros((32, 64), dtype=torch.bfloat16),
        target + ".weight": torch.zeros((32, target_columns), dtype=torch.bfloat16),
    }, str(model / "model.safetensors"))
    (model / "config.json").write_text(json.dumps({
        "architectures": ["Glm5NextForConditionalGeneration"],
        "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
    }))
    assignment = tmp_path / "layer_config.json"
    assignment.write_text(json.dumps({source: {"tessera_format": "TESSERA_E4M3_K1_R1024"}}))
    output = tmp_path / "plan.json"
    argv = [str(assignment), str(model), str(output),
            "--cover", "broadcast-by-role", "--no-uniform-control"]

    if target_columns != 64:
        with pytest.raises(writer.PlanError, match="priced.*different rate"):
            writer.main(argv)
        assert not output.exists()
        return

    assert writer.main(argv) == 0
    plan = json.loads(output.read_text())
    assert plan == {
        "schema": "tessera.serving_plan.v1",
        source + ".weight": {"grid": "E4M3", "q256": 1024},
        target + ".weight": {"grid": "E4M3", "q256": 1024},
    }
    provenance = json.loads(output.with_suffix(".json.provenance.json").read_text())
    assert provenance["coverage"]["extrapolated"] is True
    assert provenance["coverage"]["broadcast_from_layer"] == 0
    assert provenance["coverage"]["unplanned_body_linears"] == 0
    assert {row["tensor"]: (row["rows"], row["columns"]) for row in provenance["units"]} == {
        source + ".weight": (32, 64), target + ".weight": (32, 64),
    }


@pytest.mark.parametrize("case", ["missing_source", "multiple_tessera_sources", "tessera_and_bf16_sources"])
def test_broadcast_refuses_unbound_or_ambiguous_priced_role(case):
    source = "model.language_model.layers.0.mlp.down_proj"
    other = "model.language_model.layers.0.mlp.shared_experts.down_proj"
    target = "model.language_model.layers.1.mlp.down_proj"
    shape = (32, 64)
    shapes = {name + ".weight": shape for name in (source, other, target)}
    choice = {"tessera_format": "TESSERA_E4M3_K1_R1024"}
    assignment = {source: choice}
    if case == "missing_source":
        del shapes[source + ".weight"]
        reason = "priced source.*has no model shape"
    else:
        assignment[other] = "BF16" if case == "tessera_and_bf16_sources" else dict(choice)
        reason = "ambiguous priced sources"

    with pytest.raises(writer.PlanError, match=reason):
        writer.build_serving_plan(
            assignment, shapes, cover="broadcast-by-role", allow_disagreement=False,
            surface=writer.tessera_surface(), with_control=False,
        )


def test_broadcast_keeps_unpriced_roles_bf16():
    source = "model.language_model.layers.0.mlp.down_proj"
    target = "model.language_model.layers.1.mlp.down_proj"
    unpriced = "model.language_model.layers.1.self_attn.o_proj.weight"
    shapes = {source + ".weight": (32, 64), target + ".weight": (32, 64), unpriced: (32, 32)}

    plan, provenance = writer.build_serving_plan(
        {source: {"tessera_format": "TESSERA_E4M3_K1_R1024"}}, shapes,
        cover="broadcast-by-role", allow_disagreement=False,
        surface=writer.tessera_surface(), with_control=False,
    )

    assert plan[unpriced] == "BF16"
    assert plan[source + ".weight"] == plan[target + ".weight"] == {"grid": "E4M3", "q256": 1024}
    assert provenance["coverage"]["extrapolated"] is True
    assert provenance["coverage"]["planned_bf16_units"] == 1
