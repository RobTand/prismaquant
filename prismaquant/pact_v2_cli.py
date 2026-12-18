"""Solve and replay PACT v2 research proposals from pinned receipt and workload files."""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import partial
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING

from .cost_stage_checkpoint import atomic_write_bytes, publish_new_bytes
from .digests import DIRECT_ASCII_STRICT, bytes_sha256hex, is_sha256hex
from .layer_config import LAYER_CONFIG_META_KEY, PACT_V2_ASSIGNMENT_SCHEMA
from .pact_exact_v2 import Limits, exact_column

if TYPE_CHECKING:
    from .pact_v2_binder import BalancedSelectionPolicy, PinnedFile, WorkloadCaps

SCHEMA = "prismaquant.pact_frontier.v2"
_FILE_FLAGS = {"receipt": "commingling-receipt", "schedule": "physical-schedule",
               "expected_scope": "expected-scope", "workload": "workload"}


def _nonnegative_fraction(token: str) -> Fraction:
    try:
        (ticks,), scale = exact_column((token,))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    if ticks < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative value")
    return Fraction(ticks, scale)


def sha256_pin(token: str) -> str:
    if not is_sha256hex(token):
        raise argparse.ArgumentTypeError("expected a lowercase SHA-256")
    return token


def _byte_cap(token: str) -> int:
    value = int(token)
    if value < 0:
        raise argparse.ArgumentTypeError("expected nonnegative bytes")
    return value


def _rank_caps(token: str) -> tuple[int, ...]:
    return tuple(_byte_cap(n) for n in token.split(","))


def proposal_bytes(assignment: dict, **metadata) -> bytes:
    if LAYER_CONFIG_META_KEY in assignment:
        raise ValueError(f"assignment uses the reserved name {LAYER_CONFIG_META_KEY}")
    return DIRECT_ASCII_STRICT.encoded({**assignment, LAYER_CONFIG_META_KEY: {
        **metadata, "research_only": True, "certifies_placement": False,
        "certifies_p95": False, "selection_status": "proposal"}})


@dataclass(frozen=True)
class PactV2Sweep:
    receipt: PinnedFile | None
    schedule: PinnedFile
    expected_scope: PinnedFile | None
    workload: PinnedFile
    caps: WorkloadCaps
    objective: str
    goal: str
    mode: str | None
    limits: Limits
    backend: str | None = None
    max_loss_rel: Fraction | None = None
    balanced_selection: BalancedSelectionPolicy | None = None

    @classmethod
    def from_args(cls, args):
        exl3 = getattr(args, "pact_lane", "tessera") == "exl3"
        if not exl3 and find_spec("tessera") is None:
            from .tessera_serving_pin_core import tessera_install_command

            raise ValueError(f"PACT solve and replay require Tessera. Run {tessera_install_command()}")
        from .pact_v2_binder import BalancedSelectionPolicy, PinnedFile, WorkloadCaps

        pins = {}
        for key, flag in _FILE_FLAGS.items():
            path, digest = getattr(args, key), getattr(args, key + "_sha256")
            if exl3 and key in ("receipt", "expected_scope"):
                if path is not None or digest is not None:
                    raise ValueError(f"EXL3 refuses --pact-{flag} and its pin")
                pins[key] = None
            elif path is None or digest is None:
                raise ValueError(f"missing --pact-{flag} or its pin")
            else:
                pins[key] = PinnedFile(path, digest)
        caps = WorkloadCaps(args.pact_wire_cap_bytes, args.pact_resident_cap_bytes,
                            args.pact_placement_cap_bytes, args.pact_latency_cap_ms)
        limits = Limits(max_states=args.pact_max_states, max_transitions=args.pact_max_transitions,
                        max_dominance_checks=args.pact_max_dominance_checks)
        if min(limits.max_states, limits.max_transitions, limits.max_dominance_checks) < 1:
            raise ValueError("PACT search limits require positive integers")
        loss, latency = args.pact_balanced_loss_weight, args.pact_balanced_latency_weight
        balanced = None
        if loss is not None or latency is not None:
            balanced = BalancedSelectionPolicy(1 if loss is None else loss, 1 if latency is None else latency,
                                               args.pact_max_loss_rel, args.pact_max_latency_rel)
        elif args.pact_max_latency_rel is not None:
            raise ValueError("--pact-max-latency-rel requires a balanced selection weight")
        return cls(**pins, caps=caps, objective=args.pact_objective, goal=args.pact_goal,
                   mode=args.pact_execution_mode, limits=limits, backend=args.pact_backend,
                   max_loss_rel=None if balanced else args.pact_max_loss_rel, balanced_selection=balanced)

    def solve_inputs(self):
        return dict(receipt=self.receipt, schedule=self.schedule,
                    expected_scope=self.expected_scope.read_json() if self.expected_scope else None,
                    **({"lane": "exl3"} if self.receipt is None else {}),
                    workload=self.workload, caps=self.caps, objective=self.objective, goal=self.goal,
                    mode=self.mode, limits=self.limits, max_loss_rel=self.max_loss_rel,
                    **({"balanced_selection": self.balanced_selection} if self.balanced_selection else {}),
                    **({"backend": self.backend} if self.backend else {}))


def _point_stamp(document: dict, point: dict) -> dict:
    return {key: document[key] for key in ("scope_digest", "receipt_sha256", "schedule_sha256",
                                           "workload_sha256", "workload_file_sha256", "time_claim")} | {
        "point_id": point["point_id"], "assignment_sha256": point["assignment_sha256"]}


def replay_proposal_bytes(document, point, frontier_sha256):
    stamp = dict(_point_stamp(document, point), schema="prismaquant.prefill_frontier.replay.v1",
                 frontier_sha256=frontier_sha256, selection_status=document["selection_status"],
                 certifies_p95=document["certifies_p95"])
    return proposal_bytes(point["assignment"], prefill_frontier_replay=stamp)


def run_pareto_v2(sweep: PactV2Sweep, *, assignments_dir: Path) -> dict:
    """Publish a sidecar for each point of a complete search."""
    from .pact_v2_binder import solve_and_publish_v2

    document = solve_and_publish_v2(**sweep.solve_inputs())
    if document["status"] == "complete":
        for point in document["points"]:
            data = proposal_bytes(point["assignment"], schema=PACT_V2_ASSIGNMENT_SCHEMA, **_point_stamp(document, point))
            path = assignments_dir / f"{bytes_sha256hex(data)}.json"
            if not publish_new_bytes(path, data) and (path.is_symlink() or not path.is_file() or path.read_bytes() != data):
                raise ValueError(f"existing proposal differs at {path}")
    return document


def replay_pareto_v2_frontier(sweep: PactV2Sweep, frontier: Path, output: Path, *, point_id: str | None = None,
                              assignment_sha256: str | None = None, frontier_sha256: str | None = None) -> None:
    from .pact_v2_binder import replay_pareto_v2

    if output.exists() or output.is_symlink():
        raise ValueError(f"replay refuses to overwrite {output}")
    raw = frontier.read_bytes()
    document = json.loads(raw)
    if not isinstance(document, dict) or document.get("schema") != SCHEMA or document.get("status") != "complete":
        raise ValueError("v2 replay requires a complete PACT v2 frontier")
    if point_id is None and assignment_sha256 is None:
        point_id = document["selected_point_id"]
        if point_id is None:
            raise ValueError("choose a v2 frontier point with --point-id or --assignment-sha256")
    matches = [p for p in document["points"] if (point_id is None or p["point_id"] == point_id)
               and (assignment_sha256 is None or p["assignment_sha256"] == assignment_sha256)]
    if len(matches) != 1:
        raise ValueError("the requested identifiers must match exactly one v2 point")
    point, = matches
    digest = frontier_sha256 if frontier_sha256 is not None else DIRECT_ASCII_STRICT.sha256(document)
    check = replay_pareto_v2(document, raw, digest, point_id=point["point_id"], **sweep.solve_inputs())
    if not publish_new_bytes(output, replay_proposal_bytes(document, point, check.frontier_sha256)):
        raise ValueError(f"replay refuses to overwrite {output}")


def build_parser(*, replay: bool = False) -> argparse.ArgumentParser:
    prog = "python -m prismaquant.pact_v2_cli"
    if replay:
        parser = argparse.ArgumentParser(prog=prog + " replay", description="Repeat the solve and write one research layer config.")
        parser.add_argument("--frontier", type=Path, required=True)
        parser.add_argument("--frontier-sha256", type=sha256_pin, help="Expected file SHA-256. Defaults to the canonical JSON digest.")
        parser.add_argument("--point-id")
        parser.add_argument("--assignment-sha256", type=sha256_pin)
        parser.add_argument("--layer-config", type=Path, required=True)
    else:
        parser = argparse.ArgumentParser(prog=prog, description="Write a PACT v2 frontier. Use replay to verify a point.")
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--assignments-dir", type=Path, help="Sidecar directory. Defaults to <output>.assignments.")
    for dest, name in _FILE_FLAGS.items():
        required = dest not in ("receipt", "expected_scope")
        parser.add_argument(f"--pact-{name}", dest=dest, type=Path, required=required, metavar="PATH")
        parser.add_argument(f"--pact-{name}-sha256", dest=dest + "_sha256", type=sha256_pin, required=required, metavar="SHA256")
    parser.add_argument("--pact-lane", choices=("tessera", "exl3"), default="tessera")
    parser.add_argument("--pact-objective", choices=("decode_ms", "prefill_ms", "workload_ms"), required=True)
    parser.add_argument("--pact-backend", choices=("rust",), default=None if replay else "rust",
                        help="Use the pinned pact-solve-rs engine for solve and replay.")
    parser.add_argument("--pact-goal", choices=("optimum", "frontier"), default="optimum")
    parser.add_argument("--pact-latency-cap-ms", type=_nonnegative_fraction, required=True)
    parser.add_argument("--pact-max-loss-rel", type=_nonnegative_fraction,
                        help="Limit loss relative to the lowest-loss frontier point. Select the fastest eligible point by default, "
                             "or apply the limit before scoring when balanced weights are set.")
    parser.add_argument("--pact-balanced-loss-weight", type=_nonnegative_fraction,
                        help="Positive weight for normalized loss in balanced frontier selection.")
    parser.add_argument("--pact-balanced-latency-weight", type=_nonnegative_fraction,
                        help="Positive weight for normalized workload latency in balanced frontier selection.")
    parser.add_argument("--pact-max-latency-rel", type=_nonnegative_fraction,
                        help="Maximum relative latency increase above the fastest point for balanced selection.")
    parser.add_argument("--pact-wire-cap-bytes", type=_byte_cap, required=True)
    parser.add_argument("--pact-resident-cap-bytes", type=_rank_caps, metavar="N[,N...]")
    parser.add_argument("--pact-placement-cap-bytes", type=_rank_caps, metavar="N[,N...]")
    parser.add_argument("--pact-execution-mode", choices=("eager", "compiled", "cuda_graph"))
    parser.add_argument("--pact-max-states", type=int, default=Limits.max_states)
    parser.add_argument("--pact-max-transitions", type=int, default=Limits.max_transitions)
    parser.add_argument("--pact-max-dominance-checks", type=int, default=Limits.max_dominance_checks)
    return parser


def main(argv: Sequence[str] | None = None, *, replay: bool = False) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["replay"]:
        replay = True
        argv.pop(0)
    if "--" in argv:
        argv.remove("--")
    parser = build_parser(replay=replay)
    args = parser.parse_args(argv)
    try:
        sweep = PactV2Sweep.from_args(args)
        if replay:
            replay_pareto_v2_frontier(sweep, args.frontier, args.layer_config, point_id=args.point_id,
                                      frontier_sha256=args.frontier_sha256, assignment_sha256=args.assignment_sha256)
            return 0
        directory = args.assignments_dir or args.output.with_name(args.output.name + ".assignments")
        document = run_pareto_v2(sweep, assignments_dir=directory)
        atomic_write_bytes(args.output, DIRECT_ASCII_STRICT.encoded(document))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))
    print(f"[pact-v2] {document['status']}, {len(document['points'])} proposals -> {args.output}", flush=True)
    return 0 if document["status"] == "complete" else 2


replay_main = partial(main, replay=True)


if __name__ == "__main__":
    sys.exit(main())
