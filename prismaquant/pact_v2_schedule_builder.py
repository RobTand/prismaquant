"""Build PACT v2 research inputs from an ordered trace and measured prices."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from itertools import chain, pairwise
from math import ceil, floor
from pathlib import Path

from .activation_operators import candidate_activation, resolve_activation_contract
from .commingling_receipt import (
    COMMINGLING_RECEIPT_SCHEMA, BoundaryRow, CheckpointRow, ComminglingReceipt, ComminglingScope,
    EvidenceRef, FusedAdditiveModel, LatencyPrice, RateBracketModel, ResidentInventoryRow, RoutedClassAdditiveModel,
    SiteKey, SiteRow, _latency_rows, _resident_inventory,
    classify_interval, load_commingling_penalties, parse_timing_models,
)
from .contract_checks import Contract
from .cost_stage_checkpoint import publish_new_bytes
from .digests import DIRECT_ASCII_STRICT, bytes_sha256hex
from .pact_v2_binder import (
    BlockOption, Number, OperatorUse, PinnedFile, _Inventory, _bind_option, _check_site_bindings, exact_column, parse_tessera_format_name,
)

from .pact_v2_mixed_domain import ComposedBlockMenu, mixed_wire_bytes

check = Contract(prefix="PACT builder: ")


def _candidate_pairs(value, *, where) -> tuple[tuple[str, str], ...]:
    check.require(isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)),
                  f"{where} must be a sequence")
    pairs = []
    for pair in value:
        check.require(isinstance(pair, Sequence) and not isinstance(pair, (str, bytes, bytearray)) and len(pair) == 2,
                      f"{where} entries must be [tag, format] pairs")
        tag, fmt = pair
        pairs.append((check.string(tag, where="candidate prefix"), check.string(fmt, where="candidate format")))
    return tuple(pairs)


def _validated_menu(value, *, where, allow_empty: bool = False) -> dict[str, str]:
    pairs = _candidate_pairs(value, where=where)
    check.require(allow_empty or pairs, f"{where} is empty or missing")
    menu = {fmt: tag for tag, fmt in pairs}
    check.require(len(menu) == len(pairs) == len(set(menu.values())), f"{where} has duplicate candidates")
    for fmt in menu:
        check.require(parse_tessera_format_name(fmt) is not None, f"invalid Tessera format {fmt!r}")
    return menu


@dataclass(frozen=True)
class BlockTopology:
    """Members follow the operator's role order. Each additional reader names its own module and members.

    Operator names in this descriptor, including site readers, are suffixes of a candidate's prefix.
    A site key gives the site, ordered reader suffixes and ordered quantizer aliases.
    One site description per phase binds the corresponding readers on each participating rank.
    """
    layer_index: int
    group_name: str
    module: str
    members: tuple[str, ...]
    input_alias: str
    operator_suffix: str
    sites: Mapping[str, tuple[SiteKey, ...]] = field(default_factory=dict)
    additional_readers: tuple[OperatorUse, ...] = ()
    candidate_formats: tuple[tuple[str, str], ...] | None = None

    def __post_init__(self):
        check.integer(self.layer_index, where="layer_index", minimum=0)
        check.string(self.group_name, where="group_name")
        check.string(self.input_alias, where="input_alias")
        for reader in self.readers:
            check.string(reader.module, where="module")
            check.string(reader.operator, where="operator_suffix")
            check.require(isinstance(reader.members, (list, tuple)) and reader.members, "empty or invalid members")
            for member in reader.members:
                check.string(member, where="member")
        if self.candidate_formats is not None:
            object.__setattr__(
                self, "candidate_formats", _candidate_pairs(self.candidate_formats, where="block candidate_formats")
            )

    @property
    def readers(self):
        return (OperatorUse(self.operator_suffix, self.module, self.members), *self.additional_readers)


@dataclass(frozen=True)
class EdgeTopology:
    edge_id: str
    left_block: int
    right_block: int
    multiplicity: int = 1


@dataclass(frozen=True)
class ModelTopology:
    blocks: tuple[BlockTopology, ...]
    edges: tuple[EdgeTopology, ...]
    fixed_wire: int | None = 0
    fixed_resident: tuple[int, ...] = (0,)
    fixed_families: tuple[str, ...] = ()
    fixed_wire_manifest: Mapping[str, str] = field(default_factory=dict)

    def trace_edges(self):
        edges = []
        for i, edge in enumerate(self.edges):
            for end in (edge.left_block, edge.right_block):
                check.integer(end, where="edge index", minimum=0, maximum=len(self.blocks) - 1)
            check.require((edge.left_block, edge.right_block) == (i, i + 1), "edges must follow physical block order")
            edges.append(dict(edge_id=check.string(edge.edge_id, where="edge_id"), left=i, right=i + 1,
                              multiplicity=check.integer(edge.multiplicity, where="multiplicity", minimum=1)))
        check.require(len(edges) == len(self.blocks) - 1, "incomplete physical trace")
        return edges

    @classmethod
    def from_json(cls, data):
        data = check.mapping(data, where="topology")

        def block(raw):
            fields = dict(check.mapping(raw, where="block"))
            fields["sites"] = check.mapping(fields.get("sites", {}), where="sites")
            fields["additional_readers"] = tuple(OperatorUse(**check.mapping(r, where="additional reader"))
                                                for r in fields.get("additional_readers", ()))
            return BlockTopology(**fields)

        return cls(**(data | {"blocks": tuple(map(block, data["blocks"])),
                              "edges": tuple(EdgeTopology(**check.mapping(e, where="edge")) for e in data["edges"])}))


def build_sequential_topology(layer_specs: Sequence[Sequence[BlockTopology]],
                              edge_class_fn: Callable[[BlockTopology, BlockTopology], str], **fixed) -> ModelTopology:
    """Join adjacent groups in the supplied execution order, including each pair across a layer boundary."""
    blocks = tuple(chain.from_iterable(layer_specs))
    edges = tuple(EdgeTopology(edge_class_fn(left, right), i, i + 1) for i, (left, right) in enumerate(pairwise(blocks)))
    return ModelTopology(blocks, edges, **fixed)


@dataclass(frozen=True)
class BuiltSchedule:
    schedule: dict
    raw_bytes: bytes
    sha256: str
    uniform_reference_stats: dict


def _price(value: Number, *, signed=False) -> Fraction:
    (ticks,), scale = exact_column((value,))
    check.require(signed or ticks >= 0, f"negative loss or timing {value!r}")
    return Fraction(ticks, scale)


def _price_entry(table, key, label):
    if key not in table:
        raise ValueError(f"missing {label} for {key!r}")
    return table[key]


def _rank_bytes(values, ranks, label):
    check.require(isinstance(values, (tuple, list)) and len(values) == ranks,
                  f"{label} must have tensor_parallel={ranks} entries")
    return tuple(check.integer(n, where=label, minimum=0) for n in values)


def _schedule_number(value: Fraction):
    return value.numerator if value.denominator == 1 else str(value)


class _MeasuredOptions:
    def __init__(self, receipt, b2_losses, wire_bytes, isolated_phase_ms, resident_bytes):
        self.receipt = receipt
        self.scope = receipt.scope
        self.full_census = receipt.inventory_basis == "resident_tensors"
        self.losses, self.wire, self.times, self.resident = b2_losses, wire_bytes, isolated_phase_ms, resident_bytes
        check.require(self.full_census or resident_bytes is not None, "decoded_copy_only requires explicit resident bytes")
        self.shards = defaultdict(lambda: defaultdict(dict))
        for key, op in self.scope.operators.items():
            for module in op.modules:
                self.shards[module][op.rank][op.format_scope] = key

    def census(self, owners):
        return self.receipt.resident_bytes_by_rank(phase=next(iter(self.scope.phases)), selected=owners,
                                                   decoded_only=not self.full_census)

    def frame_bytes(self, module, fmt):
        return check.integer(_price_entry(self.wire, (module, fmt), "wire bytes"), where="Tessera frame bytes", minimum=1)

    def fixed_frame_bytes(self, manifest, modules):
        """Join fixed quantizable modules to their attested formats, families, owners, and exact wire entries."""
        manifest = check.mapping(manifest, where="fixed_wire_manifest")
        check.require(manifest.keys().isdisjoint(modules), "fixed_wire_manifest overlaps a block module")
        total = 0
        families = set()
        owners = []
        for module, fmt in manifest.items():
            parsed = parse_tessera_format_name(fmt)
            ranks = self.shards.get(module)
            check.require(parsed and ranks, f"unattested fixed Tessera frame {module}/{fmt}")
            family, rung = parsed
            families.add(family.name)
            operator = resolve_activation_contract(family.name, candidate_activation(fmt))
            for choices in ranks.values():
                matches = [key for (name, rungs, activation), key in choices.items()
                           if name == family.name and activation == operator and rungs == (rung,) * len(rungs)]
                check.require(len(matches) == 1, f"unattested or ambiguous fixed Tessera frame {module}/{fmt}")
                owners.append((matches[0], module))
            total += self.frame_bytes(module, fmt)
        return total, families, owners

    def rank_operator(self, op, modules, rank):
        choices = {self.shards[m].get(rank, {}).get(op.format_scope) for m in modules}
        check.require(len(choices) == 1 and None not in choices, f"ambiguous or missing rank {rank} operator for {modules}")
        key = choices.pop()
        check.require(self.scope.operators[key].role_order == op.role_order, f"{key}: rank role order differs")
        return key

    def bindings(self, reader, key, fmt, alias):
        op = _price_entry(self.scope.operators, key, "operator")
        check.require(reader.module in op.modules and op.alias == alias, f"{key}: module or input alias differs from scope")
        check.require(len(reader.members) == len(op.role_order) and all(fmt == op.candidate(r) for r in op.reference_rungs),
                      f"{key}: format or role order width differs from scope")
        for rank in sorted(self.shards[reader.module]):
            yield OperatorUse(self.rank_operator(op, (reader.module,), rank), reader.module, reader.members)

    def site_keys(self, block, tag, groups):
        by_label = defaultdict(list)
        for reader in block.readers:
            by_label[f"{tag}/{reader.operator}"].append(reader.module)
        sites = {}
        for phase, entries in dict(block.sites).items():
            check.require(phase in self.scope.phases, f"unknown site phase {phase}")
            keys = [(site, tuple(f"{tag}/{s}" for s in suffixes), tuple(aliases)) for site, suffixes, aliases in entries]
            if len(keys) == 1 and len(groups) > 1:
                site, labels, aliases = keys[0]
                readers = [(k, _price_entry(self.scope.operators, k, "site reader")) for k in labels]
                inputs = {(op.rank, op.alias) for _, op in readers}
                check.require(len(inputs) == 1 and inputs <= groups.keys(), f"{phase}/{site}: mismatched site input")
                cursors = defaultdict(int)
                reader_modules = []
                for k, op in readers:
                    mods = by_label.get(k, [])
                    if cursors[k] < len(mods):
                        reader_modules.append((mods[cursors[k]],))
                        cursors[k] += 1
                    else:
                        reader_modules.append(op.modules)
                keys = [(site, tuple(self.rank_operator(op, mods, rank) for (_, op), mods in zip(readers, reader_modules)), aliases)
                        for rank, _ in sorted(groups)]
            sites[phase] = tuple(keys)
        return sites

    def isolated_times(self, keys, sites):
        times = {}
        rank = self.scope.operators[keys[0]].rank
        for phase, coordinates in self.scope.phases.items():
            readers = keys
            if sites.get(phase):
                local = [labels for _, labels, _ in sites[phase] if labels and
                         _price_entry(self.scope.operators, labels[0], "site reader").rank == rank]
                check.require(len(local) == 1, f"{phase}: expected one shared-input site on rank {rank}")
                readers = local[0]
            timings = [_price(_price_entry(self.times, (phase, k), "isolated phase timing")) for k in readers]
            check.require(not coordinates.single_token_decode or all(timings),
                          f"{phase}: isolated decode timing must be positive for every reader")
            times[phase] = _schedule_number(sum(timings, Fraction()))
        return times

    def option(self, block, tag, fmt):
        uses, timing_keys, groups = [], [], defaultdict(list)
        ranks = self.scope.tensor_parallel
        zero = (0,) * ranks
        extra = [0] * ranks
        wire = 0
        assignment = {m: fmt for reader in block.readers for m in reader.members}
        loss = Fraction()
        for member in assignment:
            prices = _price_entry(self.losses, member, "B2 unit")
            loss += _price(_price_entry(prices, fmt, f"B2 loss for {member}"))
        for reader in block.readers:
            key = f"{tag}/{reader.operator}"
            timing_keys.append(key)
            bindings = list(self.bindings(reader, key, fmt, block.input_alias))
            for use in bindings:
                op = self.scope.operators[use.operator]
                groups[op.rank, op.alias].append((use, op))
            uses.extend(bindings)
            cell = reader.module, fmt
            wire += self.frame_bytes(*cell)
            if self.resident is not None:
                declared = _rank_bytes(_price_entry(self.resident, cell, "resident bytes"), ranks, "resident bytes")
                captured = self.census((u.operator, u.module) for u in bindings)
                for rank, (n, c) in enumerate(zip(declared, captured)):
                    check.require(n == c if self.full_census else n >= c, f"{cell}: resident bytes differ from census")
                    extra[rank] += n - c
        for readers in groups.values():
            check.require([m for u, _ in readers for m in u.members] == list(assignment),
                          "input alias or member ownership differs across ranks")
        traces = {tuple((ops[0][1].launches[p], ops[-1][1].launches[p]) for p in self.scope.phases) for ops in groups.values()}
        check.require(len(traces) == 1, "rank traces have different boundary launches")
        sites = self.site_keys(block, tag, groups)
        captured = self.census((u.operator, u.module) for u in uses)
        resident = tuple(n + c for n, c in zip(extra, captured))
        option = BlockOption(assignment, _schedule_number(loss), wire, self.isolated_times(timing_keys, sites),
                             tuple(uses), resident, zero, zero, sites)
        _check_site_bindings(self.receipt, self.scope.phases, option, groups)
        return option


def build_physical_schedule(
    topology: ModelTopology, receipt: ComminglingReceipt, b2_losses: Mapping[str, Mapping[str, Number]],
    wire_bytes: Mapping[tuple[str, str], int], isolated_phase_ms: Mapping[tuple[str, str], Number],
    *, extra_block_options: Mapping[int, ComposedBlockMenu] | None = None,
    role_blob_bytes: Mapping[tuple[str, str], int] | None = None,
    dense_wire_roles: Mapping[str, Sequence[str | Sequence[str]]] | None = None,
    resident_bytes: Mapping[tuple[str, str], tuple[int, ...]] | None = None,
    candidate_formats: Sequence[tuple[str, str]] | None = None, byte_scope: str, expected_scope_digest: str | None = None,
) -> BuiltSchedule:
    """Price only the listed modules and members. Wire entries contain whole quantizable frame bytes.

    A block with no candidate_formats inherits the schedule-level menu.
    Uniform references use the formats that every block offers.
    The wire table must give the byte count of each frame in fixed_wire_manifest.
    Their sum must equal fixed_wire when the topology specifies a total.
    Each named reader supplies one measured invocation time under the receipt's timing rule, including for TP.
    All shards bind by rank, module, family and reference rungs. Charge wire once per module.
    With a site, sum its isolated reader times. The binder adds the signed site residual.
    Explicit resident totals include decoded backings. A full census can supply all resident totals.
    """
    scope, digest = receipt.scope, receipt.scope_digest
    check.require(expected_scope_digest is None or expected_scope_digest == digest, "scope digest mismatch")
    check.string(byte_scope, where="byte_scope")
    fixed = _rank_bytes(topology.fixed_resident, scope.tensor_parallel, "fixed_resident")
    if topology.fixed_wire is not None:
        check.integer(topology.fixed_wire, where="fixed_wire", minimum=0)
    check.require(isinstance(topology.fixed_families, (list, tuple)) and
                  set(topology.fixed_families) <= {op.family for op in scope.operators.values()}, "unknown fixed_families")
    check.require(topology.blocks, "empty block topology")
    default_menu = (
        None
        if candidate_formats is None
        else _validated_menu(candidate_formats, where="candidate_formats", allow_empty=True)
    )
    menus = []
    for i, block in enumerate(topology.blocks):
        where = f"block {i} candidate_formats"
        if block.candidate_formats is None:
            check.require(default_menu, f"{where} is empty or missing")
            menus.append(default_menu)
        else:
            menus.append(_validated_menu(block.candidate_formats, where=where))
    extras = extra_block_options or {}
    extra_formats = defaultdict(set)
    bracket_cells = set()
    for i, extra in extras.items():
        check.integer(i, where="extra option block", minimum=0, maximum=len(menus)-1)
        block = topology.blocks[i]
        owners = {(r.module, tuple(r.members)) for r in block.readers}
        members = {m for r in block.readers for m in r.members}
        seen = {tuple(sorted(dict.fromkeys(members, fmt).items())) for fmt in menus[i]}
        check.require(isinstance(extra, ComposedBlockMenu), "expected ComposedBlockMenu with tuple_extensions")
        for option in extra.options:
            assignment = tuple(sorted(option.assignment.items()))
            check.require(option.assignment.keys() == members and assignment not in seen,
                          "extra option has different members or duplicate assignment")
            seen.add(assignment)
            loss = Fraction()
            for member, fmt in assignment:
                extra_formats[member].add(fmt)
                loss += _price(_price_entry(b2_losses[member], fmt, "extra option B2 loss"))
            check.require(loss == _price(option.loss), "extra option differs from B2 loss")
            check.require({(u.module, tuple(u.members)) for u in option.operators} == owners and len(owners) == 1,
                          "extra option changes operator ownership")
            if option.time_source == "rate_bracket_v1":
                check.require(len(set(option.assignment.values())) == 1, "nonuniform rate bracket")
                cell = block.module, assignment[0][1]
                bracket_cells.add(cell)
                expected_wire = check.integer(_price_entry(wire_bytes, cell, "bracket wire bytes"),
                                              where="bracket wire bytes", minimum=1)
                check.require(option.wire_bytes == expected_wire, "bracket differs from catalog wire bytes")
            else:
                check.require(len(set(option.assignment.values())) > 1, "extra option requires a mixed assignment")
                for use in option.operators:
                    op = _price_entry(scope.operators, use.operator, "extra operator")
                    expected_wire = mixed_wire_bytes(op, use, option.assignment, role_blob_bytes,
                                                     (dense_wire_roles or {}).get(use.module))
                    check.require(option.wire_bytes == expected_wire, "mixed option differs from producer wire bytes")
                    if option.time_source == "measured_whole_tuple":
                        for phase in scope.phases:
                            measured = _price_entry(isolated_phase_ms, (phase, use.operator), "measured whole-tuple timing")
                            check.require(_price(_price_entry(option.phase_ms, phase, "phase time")) == _price(measured),
                                          "whole-tuple timing differs from measurement")
    readers = [(r, menu.keys()) for block, menu in zip(topology.blocks, menus) for r in block.readers]
    modules = {r.module for r, _ in readers}
    members = [m for r, _ in readers for m in r.members]
    check.require(len(modules) == len(readers), "duplicate block module")
    check.require(len(set(members)) == len(members), "duplicate B2 member")
    edges = topology.trace_edges()
    check.require(not (b2_losses.keys() - set(members)), "B2 unit outside quantizable topology")
    for reader, formats in readers:
        for member in reader.members:
            row = check.mapping(b2_losses.get(member, {}), where=f"B2 losses for {member!r}")
            check.require(row.keys() <= formats | extra_formats[member], f"B2 loss for {member!r} outside candidate formats")
    prices = _MeasuredOptions(receipt, b2_losses, wire_bytes, isolated_phase_ms, resident_bytes)
    fixed_wire, manifest_families, manifest_owners = prices.fixed_frame_bytes(topology.fixed_wire_manifest, modules)
    check.require(topology.fixed_wire is None or fixed_wire == topology.fixed_wire,
                  f"fixed_wire {topology.fixed_wire} differs from fixed_wire_manifest total {fixed_wire}")
    cells = {(reader.module, fmt) for reader, formats in readers for fmt in formats}
    check.require(not (wire_bytes.keys() - cells - bracket_cells - topology.fixed_wire_manifest.items()),
                  "wire bytes outside quantizable topology or candidate formats")
    if resident_bytes is not None:
        check.require(not (resident_bytes.keys() - cells), "resident bytes outside topology or candidate formats")
    unlisted_fixed = [(k, m) for k, op in scope.operators.items() for m in op.modules
                      if m not in modules and m not in topology.fixed_wire_manifest]
    fixed_owners = [*manifest_owners, *unlisted_fixed]
    fixed_owner_families = {scope.operators[k].family for k, _ in fixed_owners if scope.operators[k].family != "stock"}
    fixed_families = tuple(sorted(set(topology.fixed_families) | manifest_families | fixed_owner_families))
    fixed_capture = prices.census(fixed_owners) if fixed_owners else (0,) * len(fixed)
    check.require(all(n >= c for n, c in zip(fixed, fixed_capture)), "fixed resident bytes below census")
    priced = [{fmt: prices.option(block, tag, fmt) for fmt, tag in menu.items()}
              for block, menu in zip(topology.blocks, menus)]
    uniform = {}
    for fmt in priced[0]:
        if not all(fmt in menu for menu in priced):
            continue
        options = [menu[fmt] for menu in priced]
        if prices.full_census:
            selected = [(u.operator, u.module) for o in options for u in o.operators]
            captured = prices.census([*selected, *fixed_owners])
            resident = [n - c + s for n, c, s in zip(fixed, fixed_capture, captured)]
        else:
            resident = list(map(sum, zip(fixed, *(o.resident_bytes for o in options))))
        uniform[fmt] = dict(wire_bytes=fixed_wire + sum(o.wire_bytes for o in options),
                            resident_bytes=sum(resident), resident_by_rank=resident,
                            loss_b2=str(sum(Fraction(o.loss) for o in options)),
                            isolated_ms={p: str(sum(Fraction(o.phase_ms[p]) for o in options)) for p in scope.phases})
    tuple_extensions = sum(menu.tuple_extensions for menu in extras.values())
    blocks = [[asdict(option) for option in menu.values()] for menu in priced]
    if extras:
        inventory = _Inventory(receipt)
        rank_owners = defaultdict(set)
        for op in scope.operators.values():
            for module in op.modules:
                rank_owners[module].add((op.rank, module))
        for i, extra in extras.items():
            for option in sorted(extra.options, key=lambda o: sorted(o.assignment.items())):
                check.require(option.time_source != "isolated" and set(option.phase_ms) == scope.phases.keys(),
                              "extra option requires whole-operator phase prices")
                modeled = defaultdict(list)
                labels = tuple(scope.phases)
                _bind_option(receipt, labels, option, modeled, rank_owners, inventory, 0, (0,)*len(labels))
                if option.time_source == "rate_bracket_v1":
                    for use in option.operators:
                        for phase in labels:
                            model, = receipt.timing_models[phase, use.operator, option.time_source]
                            inventory.censuses[use.operator, use.module].verify_bracket_times(model, isolated_phase_ms)
                for phase, _, ticks in chain.from_iterable(modeled.values()):
                    check.require(_price(option.phase_ms[labels[phase]]) * receipt.ticks_per_ms == ticks,
                                  "extra option differs from timing model")
                blocks[i].append(asdict(option))
    schedule = dict(scope_digest=digest, byte_scope=byte_scope, blocks=blocks, edges=dict.fromkeys(scope.phases, edges),
                    fixed_wire=fixed_wire, fixed_resident=fixed, fixed_families=fixed_families,
                    placement={"fixed": (0,) * len(fixed)}, fixed_launches={p: {} for p in scope.phases}, tuple_extensions=tuple_extensions)
    if manifest_owners:
        schedule["fixed_owners"] = [[k, m] for k, m in sorted(fixed_owners)]
    raw = DIRECT_ASCII_STRICT.encoded(schedule)
    return BuiltSchedule(json.loads(raw), raw, bytes_sha256hex(raw), uniform)


def write_physical_schedule(built: BuiltSchedule, path: Path) -> PinnedFile:
    """Publish the schedule once. Reusing a path requires identical bytes."""
    path = Path(path)
    if not publish_new_bytes(path, built.raw_bytes):
        check.require(path.is_file() and not path.is_symlink() and path.read_bytes() == built.raw_bytes,
                      f"existing schedule differs at {path}")
    return PinnedFile(path, built.sha256)


@dataclass(frozen=True)
class BuiltReceipt:
    receipt: dict
    raw_bytes: bytes
    sha256: str


def _observed_interval_ms(mean_ms, ci95_ms, matched_aa_q95_ms):
    mean = _price(mean_ms, signed=True)
    check.require(ci95_ms is None or isinstance(ci95_ms, (tuple, list)) and len(ci95_ms) == 2, "invalid ci95_ms")
    interval = None if ci95_ms is None else tuple(_price(v, signed=True) for v in ci95_ms)
    band = None if matched_aa_q95_ms is None else _price(matched_aa_q95_ms)
    return mean, interval, band


def _timing_model_row(model):
    if not isinstance(model, (FusedAdditiveModel, RoutedClassAdditiveModel, RateBracketModel)):
        return model
    row = dict(vars(model), held_out=[asdict(t) for t in model.held_out])

    def controls(terms):
        return [asdict(terms[q]) for q in sorted(terms)]

    if isinstance(model, RateBracketModel):
        del row["expected_width"]
    elif isinstance(model, FusedAdditiveModel):
        row["role_deltas"] = [controls(terms) for terms in model.role_deltas]
    elif isinstance(model, RoutedClassAdditiveModel):
        for name in ("w13_deltas", "w2_deltas", "class_overhead_ticks"):
            row[name] = controls(row[name])
    return row


def assemble_commingling_receipt(*, scope, ticks_per_ms, evidence, inventory_basis, resident_inventory,
                                boundary_rows=(), site_rows=(), checkpoint_rows=(), fused_models=()) -> BuiltReceipt:
    """Assemble v1 rows without reading files. The loader verifies the evidence and census bytes.

    Each row has its v1 identity fields and an observation with mean_ms, ci95_ms, matched_aa_q95_ms,
    evidence and aa_evidence. A checkpoint observation may also contain a held_out summary in ms.
    Round CI endpoints outward and the matched band inward. Mixed checkpoints require an equivalent held-out interval.
    A missing interval or band is null. A failed held-out comparison withdraws the fitted interval.
    """
    parsed = ComminglingScope.parse(scope)
    check.integer(ticks_per_ms, where="ticks_per_ms", minimum=1)
    check.require(evidence, "receipt requires pinned evidence")
    evidence = {k: asdict(v) if isinstance(v, EvidenceRef) else v for k, v in evidence.items()}
    for name, spec in evidence.items():
        check.string(name, where="evidence name")
        ref = EvidenceRef(**spec)
        check.string(ref.path, where=f"{name}.path")
        check.sha256(ref.sha256, where=f"{name}.sha256")
        check.integer(ref.byte_count, where=f"{name}.byte_count", minimum=1)
    inventory = [asdict(r) if isinstance(r, ResidentInventoryRow) else r for r in resident_inventory]
    backings = _resident_inventory(inventory, parsed, inventory_basis, evidence)
    if inventory_basis == "resident_tensors":
        check.require("resident_tensors" in evidence, "missing census evidence")
        check.require(all(r.evidence == "resident_tensors" for r in backings),
                      "full census backings require resident_tensors evidence")

    fused_models = [_timing_model_row(m) for m in fused_models]
    models = parse_timing_models(fused_models, parsed, evidence)

    def rows(kind, observations):
        result = []
        for item in observations:
            identity = dict(item)
            observation = dict(identity.pop("observation"))
            source, aa_source = observation.pop("evidence"), observation.pop("aa_evidence")
            held_out = observation.pop("held_out", None)
            mean, interval, band = _observed_interval_ms(**observation)
            classify_interval(mean, interval, band)  # Validate the unrounded observations.
            estimate = round(mean * ticks_per_ms)
            bounds = None if interval is None else (floor(interval[0] * ticks_per_ms), ceil(interval[1] * ticks_per_ms))
            if held_out is not None:
                check.require(kind is CheckpointRow, "held_out requires a checkpoint observation")
                if classify_interval(*_observed_interval_ms(**held_out))[0] != "equivalent_zero":
                    bounds = None
            elif kind is CheckpointRow and len(identity["active_set"]) >= 2:
                bounds = None
            width = None if band is None else floor(band * ticks_per_ms)
            status, admitted = classify_interval(estimate, bounds, width)
            price = LatencyPrice(estimate, bounds, width, source, aa_source, status, admitted)
            if kind is CheckpointRow:
                identity["active_set"] = sorted(identity["active_set"])
            result.append(identity | {"price": asdict(price)})
        _latency_rows(kind, result, parsed, evidence, models)
        return sorted(result, key=DIRECT_ASCII_STRICT.encoded)

    doc = dict(schema=COMMINGLING_RECEIPT_SCHEMA, scope=scope, ticks_per_ms=ticks_per_ms, evidence=evidence,
               boundary_rows=rows(BoundaryRow, boundary_rows), site_rows=rows(SiteRow, site_rows),
               checkpoint_rows=rows(CheckpointRow, checkpoint_rows), fused_models=sorted(fused_models, key=DIRECT_ASCII_STRICT.encoded),
               inventory_basis=inventory_basis, resident_inventory=sorted(inventory, key=lambda r: (r["rank"], r["backing"])))
    raw = DIRECT_ASCII_STRICT.encoded(doc)
    return BuiltReceipt(json.loads(raw), raw, bytes_sha256hex(raw))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build a PACT v2 physical schedule.",
        epilog="The inputs object contains expected_scope, topology and the build_physical_schedule price tables. "
               "Encode two-part keys as nested JSON objects. Topology lists blocks and edges in execution order.")
    for name in ("inputs", "receipt"):
        parser.add_argument(f"--{name}", type=Path, required=True)
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        spec = dict(check.mapping(PinnedFile(args.inputs, args.inputs_sha256).read_json(), where="inputs"))
        receipt = load_commingling_penalties(args.receipt, expected_sha256=args.receipt_sha256,
                                             expected_scope=check.mapping(spec.pop("expected_scope"), where="expected_scope"))
        topology = ModelTopology.from_json(spec.pop("topology"))
        if spec.get("extra_block_options") is not None:
            menus = {}
            for key, value in check.mapping(spec["extra_block_options"], where="extra_block_options").items():
                index = int(key)
                check.require(str(index) == key, "invalid extra block index")
                fields = check.exact_mapping(value, keys={"options", "tuple_extensions"}, where="composed block menu")
                menus[index] = ComposedBlockMenu(tuple(map(BlockOption.from_json, fields["options"])),
                                                 fields["tuple_extensions"])
            spec["extra_block_options"] = menus
        for name in ("b2_losses", "wire_bytes", "isolated_phase_ms", "resident_bytes", "role_blob_bytes"):
            if name in ("resident_bytes", "role_blob_bytes") and spec.get(name) is None:
                continue
            table = check.mapping(spec[name], where=name)
            rows = {k: check.mapping(v, where=f"{name}.{k}") for k, v in table.items()}
            if name != "b2_losses":
                spec[name] = {(outer, inner): v for outer, row in rows.items() for inner, v in row.items()}
        built = build_physical_schedule(topology, receipt, **spec)
        print(write_physical_schedule(built, args.output).sha256)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
