"""Load the Tessera package APIs for planning and export."""
from types import SimpleNamespace


def tessera_surface() -> SimpleNamespace:
    """Share Tessera's classification and projection rules between planning and export.

    RobTand/tessera#687 published these exporter APIs. An older pin such as
    38e96012 lacks them, so the writer names the missing API and refuses the plan.
    """
    try:
        from tessera.control import (
            control_block, grid_for_name, selection_requirement,
            uniform_control, units_from_plan)
        from tessera.errors import TesseraError
        from tessera.export_serving import (
            MOE_ROUTER, MOE_SOURCE_UNPACKED, PACKED_EXPERT_ND, ROUTED_EXPERT_2D,
            body_layer, expert_stacks, fused_module, packed_expert_stacks,
            project_expert_plan, quantizable, source_padding_rows)
        from tessera.serving_parts import (
            SOURCE_ROSTER_FIELDS, source_roster_identity)
        from tessera.serving_plan import (
            SERVING_PLAN_SCHEMA, family_for, module_scheme_key,
            validate_serving_plan)
    except ImportError as exc:
        raise RuntimeError(
            "the Tessera pin packages no tessera.export_serving/"
            "tessera.serving_plan (RobTand/tessera#687): PrismaQuant writes "
            "the plan against the supported exporter only -- bump the "
            f"Tessera pin. (import failed: {exc})") from exc
    return SimpleNamespace(
        MOE_ROUTER=MOE_ROUTER, MOE_SOURCE_UNPACKED=MOE_SOURCE_UNPACKED,
        PACKED_EXPERT_ND=PACKED_EXPERT_ND, ROUTED_EXPERT_2D=ROUTED_EXPERT_2D,
        TesseraError=TesseraError,
        control_block=control_block, grid_for_name=grid_for_name,
        selection_requirement=selection_requirement,
        uniform_control=uniform_control, units_from_plan=units_from_plan,
        SERVING_PLAN_SCHEMA=SERVING_PLAN_SCHEMA,
        body_layer=body_layer, expert_stacks=expert_stacks,
        family_for=family_for, fused_module=fused_module,
        module_scheme_key=module_scheme_key,
        validate_serving_plan=validate_serving_plan,
        packed_expert_stacks=packed_expert_stacks,
        project_expert_plan=project_expert_plan, quantizable=quantizable,
        source_padding_rows=source_padding_rows,
        SOURCE_ROSTER_FIELDS=SOURCE_ROSTER_FIELDS,
        source_roster_identity=source_roster_identity)
