"""CPU fixtures for receipt-bound PACT proposals and replay."""
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path

from prismaquant.commingling_receipt import COMMINGLING_RECEIPT_SCHEMA, ComminglingScope, load_commingling_penalties
from prismaquant.digests import DIRECT_ASCII_STRICT, bytes_sha256hex, canonical_json_sha256
from prismaquant.fused_tuple_pruner import MeasuredTuplePrice, RoleAlternative, compose_enumerated_domain
from prismaquant.joint_aura_rows import joint_identity_sha256, make_joint_aura_entry
from prismaquant.joint_projection_contract import REFERENCE_IDENTITY
from prismaquant.measured_runtime_prices import RuntimeBinding
from prismaquant.pact_exact_v2 import PlacementRule, exact_column
from prismaquant.pact_quality_resolver import QualityScopeKey, ScopedSecondMomentResolver
from prismaquant.pact_v2_binder import (
    BlockOption, OperatorUse, PhysicalSchedule, PinnedFile, TraceEdge, WorkloadCaps, WorkloadSpec,
    bind_commingling_plan, decode_workload, solve_and_publish_v2,
)

BF, FP8, FP4 = "TESSERA_BF16_K1", "TESSERA_E4M3_K1", "TESSERA_E2M1_K2"
QWEN4_IMAGE = ("192.168.1.107:5000/prismaquant/spark-vllm-nccl230@sha256:"
               "8bcb14650818f5daccea56b97d8d25193f1d7ecd2d4acbd3b79fb9be39ae5799")
QWEN4_CODE = dict(tessera_commit="5d683aa93ccb31cc09e1e7908bdee747da97a115",
                 serving_source_sha256="b2be94c8c10a677d4e87a600f0b220d271a36a8fdb8fca4b5b768b6f45594f41")
QWEN4_ARCH = "Qwen4MoeForConditionalGeneration"
BF16_LAUNCH = ("tessera::fused_window_dense", "native_fused_window_dense_bf16")
QKVZ_UNITS = tuple("model.layers.1.linear_attn.in_proj_" + suffix for suffix in ("qkv", "z"))
QKVZ = QKVZ_UNITS[0] + "z"
D, P = "generation", "prompt"
PHASES = {D: dict(M=1, batch_size=1, context_length=2048), P: dict(M=2048, batch_size=1, context_length=2048)}
RATES = (512, 768, 1024, 1280, 1536)
CELLS = 1024 * 1024
WIDE = WorkloadCaps(3 * CELLS // 2, (10 * CELLS,), None, "1.2")
BLEND = WorkloadSpec("request", 3, ((1, 16), (2048, 1)))
# Each synthetic block takes 1/100 of the eager GB10 uniform schedule time. Its A/A residuals are test inputs.
TIMES = {BF: ("0.06723", "0.52687"), FP8: ("0.07745", "0.22902"), FP4: ("0.06164", "0.35791")}


# Two BF16 blocks take (16 * 2 * .06723 + 2 * .52687) / 3 ms per request.
CROSSING = Fraction(3_205_100, 3_000_000)


def pin(root, name, document):
    data = DIRECT_ASCII_STRICT.encoded(document) + b"\n"
    digest = bytes_sha256hex(data)
    path = root / f"{name}-{digest}.json"
    path.write_bytes(data)
    return PinnedFile(path, digest)


def dense_control_capture(operator, phase, lane, roles, observations):
    return dict(dense_controls=[dict(operator=operator, phase=phase, lane=lane, role_order=roles,
                observations=[dict(rungs=qs, ticks=ticks) for qs, ticks in observations])])


def pin_dense_controls(root, receipt, model, observations):
    operator = model["operator"]
    capture = dense_control_capture(operator, model["phase"], model["lane"],
                                   receipt["scope"]["operators"][operator]["role_order"], observations)
    ref = pin(root, "controls", capture)
    model["evidence"] = "controls"
    receipt["evidence"]["controls"] = dict(path=ref.path.name, byte_count=ref.path.stat().st_size, sha256=ref.sha256)


def price(ticks, *, hold=False):
    interval = [-6, 6] if hold else [ticks, ticks]
    return dict(estimate_ticks=ticks, interval_ticks=interval, aa_band_ticks=5, evidence="trials", aa_evidence="trials",
                status="hold" if hold else "resolved_nonzero" if ticks else "equivalent_zero",
                admitted_ticks=None if hold else ticks)


def receipt_fixture(root, *, ranks=1):
    source = pin(root, "trials", [0, 1, -1])
    scope = dict(checkpoint_kind="operator_fixture", checkpoint_sha256="1"*64, profile_sha256="2"*64,
                 runtime_image_digest="sha256:"+"3"*64, tessera_commit="4"*40, contract_sha256="5"*64,
                 kernel_build_sha256="6"*64, tessera_serve_mode="resident", tessera_e4m3_decode_once="1",
                 forward_compiled=False, execution_mode="eager", runtime_flags={}, tensor_parallel=ranks,
                 rank_ownership=[f"rank{r}" for r in range(ranks)], structure="dense", phases=PHASES,
                 operators={}, fixed_launches={p: [] for p in PHASES}, routing_trace_sha256=None, routing_histogram={},
                 timing_rule="slowest_rank", protocol_sha256="7"*64, workload_denominator="operator_step",
                 required_fused_strata=[])
    return dict(schema=COMMINGLING_RECEIPT_SCHEMA, scope=scope, ticks_per_ms=1_000_000, fused_models=[],
                evidence={"trials": dict(path=source.path.name, byte_count=source.path.stat().st_size, sha256=source.sha256)},
                site_rows=[], boundary_rows=[], checkpoint_rows=[], inventory_basis="decoded_copy_only", resident_inventory=[])


def op_row(family, module, roles, rungs, *, rank=0, alias="input"):
    return dict(rank=rank, modules=[module], family=family, structure="dense", quantizer=family,
                role_order=roles, role_rows=[1024]*len(roles), columns=1024, reference_rungs=rungs, alias=alias,
                launches={p: [f"{family}/kernel", f"{p}/decoder"] for p in PHASES})


def census_row(rank, backing, size, owners):
    return dict(rank=rank, backing=backing, byte_count=size,
                owners=[dict(operator=k, module=m, tensor=t) for k, m, t in owners], evidence="trials")


def register(receipt, key, op):
    receipt["scope"]["operators"][key] = op
    if op["family"] == FP8:
        rows = sum(op["role_rows"])
        for m in op["modules"]:
            for tensor, size in (("decoded.weight", rows*op["columns"]), ("decoded.scale", 4*rows)):
                receipt["resident_inventory"].append(census_row(op["rank"], f"{key}/{m}/{tensor}", size, [(key, m, tensor)]))


@dataclass
class Case:
    root: Path
    wire: dict
    schedule: PhysicalSchedule

    def inputs(self, *, wire=None, schedule=None, **overrides):
        wire = self.wire if wire is None else wire
        schedule_doc = asdict(schedule or self.schedule)
        if schedule_doc.get("fixed_owners") is None:
            schedule_doc.pop("fixed_owners", None)
        return dict(receipt=pin(self.root, "receipt", wire), expected_scope=wire["scope"],
                    schedule=pin(self.root, "menu", schedule_doc), workload=decode_workload(),
                    caps=WIDE, objective="decode_ms") | overrides

    def run(self, **kwargs):
        return solve_and_publish_v2(**self.inputs(**kwargs))

    def plan(self, spec):
        src = pin(self.root, "receipt", self.wire)
        prices = load_commingling_penalties(src.path, expected_sha256=src.sha256, expected_scope=self.wire["scope"])
        return bind_commingling_plan(prices, self.schedule, spec)


def member_prices(family, member, rungs, errors):
    weights = {"shape": [2, 2], "dtype": "torch.float32", "logical_bytes": 16}
    teacher = {"config": {}, "weight_map": {}, "shards": [{"sha256": "b" * 64}]}
    arithmetic = {"aggregation": "sum_signed_invocations_then_square",
                  "projection_backend": REFERENCE_IDENTITY, "projection_dtype": "torch.float32",
                  "delta_dtype": "torch.float32"}
    probe = {"schema": "prismaquant.joint_aura.probes.v2", "seed_base": 42, "n_probes": 2,
             "source_model": {**teacher, "schema": "prismaquant.streamed_model.identity.v1",
                              "content_sha256": canonical_json_sha256(teacher, where="test teacher")},
             "temperature": 1.0, "calibration_sha256": "c" * 64, "producer_source_sha256": "d" * 64,
             "calibration_shape": [1, 4], "token_scope": "all", "distribution": "rademacher",
             "normalization": "global_kl_fisher", "arithmetic": arithmetic}
    probe_sha = joint_identity_sha256(probe)
    rows = {}
    for rung, error in zip(rungs, errors, strict=True):
        operator = {"schema": "prismaquant.joint_aura.operator.v2", "qname": member, "format": f"{family}_R{rung}",
                    "source_weight": {**weights, "content_sha256": "a" * 64},
                    "rendered_weight": {**weights, "content_sha256": f"{rung:064x}"},
                    "activation": {"schema": "prismaquant.joint_aura.activation.v1",
                                   "quantizes_input": family != "TESSERA_BF16_K1",
                                   "activation_max_abs": 2.0, "input_global_scale": 1.0},
                    "arithmetic": arithmetic, "probe_identity_sha256": probe_sha}
        components = [dict(activation=0.0, weight=float(w) - 0.5, mixed=0.5, total=float(w)) for w in (error, 0)]
        rows[rung] = make_joint_aura_entry(operator_identity=operator, probe_identity=probe, signed_components=components)
    context = dict(family=family, served_structure="dense", served_recipe="physical fixture", layout="tight")
    scope = QualityScopeKey.from_validated_row(rows[rungs[0]], **context)
    return scope, ScopedSecondMomentResolver(scope, rows, anchor_contexts=dict.fromkeys(rungs, context), admitted_rungs=rungs)


def build_menu_case(tmp_path):
    wire = receipt_fixture(tmp_path)
    fused, single = [], []
    extensions = 0
    members = ("attn.q", "attn.k", "attn.out")
    errors = ((32, 16, 8, 4, 2), (2, 3, 4, 5, 6), (16, 8, 4, 3, 2))
    for family, multiplier in ((BF, 1), (FP8, 2), (FP4, 5)):
        rates = (896,) if family == FP4 else RATES
        resolved = {}
        family_ms = dict(zip(PHASES, TIMES[family]))
        for member, curve in zip(members, errors):
            scope, resolver = member_prices(family, member, rates, [n * multiplier / 512 for n in curve[:len(rates)]])
            for q in rates:
                fmt = f"{family}_R{q}"
                resolved[member, q] = resolver.resolve(member, fmt, scope)
                if member == members[-1]:
                    key = f"{family}/out/{q}"
                    register(wire, key, op_row(family, member, ("out",), (q,)))
                    size = CELLS * q // 2048
                    single.append(BlockOption.from_quality(resolver, scope, fmt, wire_bytes=size, phase_ms=family_ms,
                                  operators=(OperatorUse(key, member, (member,)),), resident_bytes=None, non_decoded_resident=(size,),
                                  scratch_peak=(0,), activation_peak=(0,)))

        losses, scale = exact_column(v.row["predicted_dloss"] for v in resolved.values())
        loss = dict(zip(resolved, losses))
        decoded = {BF: 0, FP4: 0, FP8: CELLS + 4096}[family]
        roles = {m: [RoleAlternative(m, f"{family}_R{q}", q, loss[m, q], CELLS*q//2048, (CELLS*q//2048 + decoded,),
                                     (0, 0), (), True) for q in rates] for m in members[:2]}
        bindings, uses = [], {}
        time, ms_scale = exact_column(TIMES[family])
        for qs in product(rates, repeat=2):
            fmts = {m: f"{family}_R{q}" for m, q in zip(roles, qs)}
            key = f"{family}/qk/{qs[0]}-{qs[1]}"
            register(wire, key, op_row(family, "attn.qk", ("q", "k"), qs))
            uses[tuple(sorted(fmts.items()))] = (OperatorUse(key, "attn.qk", tuple(roles)),)
            ids = {m: resolved[m, q].row["joint_operator_identity_sha256"] for m, q in zip(roles, qs)}
            binding = RuntimeBinding(fmts, ids, dict.fromkeys(roles, (1024, 1024)), "TSRFUSE1 per_member")
            size = CELLS * sum(qs) // 2048
            bindings.append(MeasuredTuplePrice(binding, size, (size + 2 * decoded,), time))
        result = compose_enumerated_domain("attn.qk", roles, bindings, phases=tuple(PHASES))
        assert result.status == "complete"
        extensions += result.attempted_extensions
        fused.extend(BlockOption.from_fused(c, phases=tuple(PHASES), loss_scale=scale, ticks_per_ms=ms_scale,
                     operators=uses[c.assignment], scratch_peak=(0,), activation_peak=(0,)) for c in result.tuples)
    families = tuple(TIMES)
    edge = TraceEdge("attn.qk->attn.out", 0, 1)
    for p in PHASES:
        for left, right in product(families, repeat=2):
            wire["boundary_rows"].append(dict(phase=p, edge=edge.edge_id, left=[f"{left}/kernel", f"{p}/decoder"],
                                             right=[f"{right}/kernel", f"{p}/decoder"], price=price(0)))
        for size in (1, 2):
            for active in combinations(families, size):
                wire["checkpoint_rows"].append(dict(phase=p, active_set=active, price=price(20_000 if size == 2 else 0)))
    return Case(tmp_path, wire, PhysicalSchedule(ComminglingScope.parse(wire["scope"]).digest(), "quantizable_wire",
                (tuple(fused), tuple(single)), dict.fromkeys(PHASES, (edge,)), 0, (0,), PlacementRule((0,)),
                tuple_extensions=extensions))


def family_set(point):
    return {fmt.rsplit("_R", 1)[0] for fmt in point["assignment"].values()}


def one_block(root, wire, option, **schedule_args):
    ranks = wire["scope"]["tensor_parallel"]
    schedule = PhysicalSchedule(ComminglingScope.parse(wire["scope"]).digest(), "quantizable_wire", ((option,),),
                                dict.fromkeys(wire["scope"]["phases"], ()), 0, (0,)*ranks, PlacementRule((0,)*ranks))
    return Case(root, wire, replace(schedule, **schedule_args))


def historical_frontier_inputs(tmp_path):
    wire = receipt_fixture(tmp_path)
    menu = []
    for loss, size, rung in ((0, 1, 1024), (1, 0, 512)):
        key = f"op-{rung}"
        register(wire, key, op_row(BF, "x", ("x",), (rung,)))
        menu.append(BlockOption({"x": BF+f"_R{rung}"}, loss, size, {D: 0}, (OperatorUse(key, "x", ("x",)),),
                                (0,), (0,), (0,)))
    wire["checkpoint_rows"] = [dict(phase=D, active_set=[BF], price=price(0))]
    return one_block(tmp_path, wire, menu[0], blocks=(tuple(menu),)).inputs(goal="frontier")
