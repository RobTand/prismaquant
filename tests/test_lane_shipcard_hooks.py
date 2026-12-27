"""Check plugin ownership of shipcard verifiers and fill commands (#1553)."""
from __future__ import annotations

from dataclasses import replace

import pytest

from prismaquant import lane_declarations, lane_spec, shipcard_cli, shipcard_slots


def shipcard_slot_verifiers():
    def replay(slot, record, *, card, model_dir):
        return [] if record["ranks"] == [0, 1] else [f"{slot}: incomplete ranks"]

    return {"route.census": replay, "route.trace": replay}


def shipcard_cli_commands(sub, *, shipcard, make_record):
    for name in ("census", "trace"):
        command = sub.add_parser("fill-route-" + name)
        command.add_argument("--rank", type=int, action="append", required=True)
        command.set_defaults(slot="route." + name, func=_check_ranks)


def _check_ranks(args):
    return int(bool(shipcard_slots.ship_slot(args.slot).replay({"ranks": args.rank})))


def _with_route_plugins(monkeypatch, *names):
    """Use test plugins for the optional commands. Only the sweep has a live route verifier."""
    specs = lane_declarations.declared_lane_specs()
    template = lane_declarations.load_lane_spec("pqx")
    plugins = tuple(replace(template, id=name, plugin=__name__) for name in names)
    monkeypatch.setattr(lane_spec, "lane_specs_in", lambda directory: specs + plugins)


def test_a_slot_with_two_owners_is_refused(monkeypatch):
    _with_route_plugins(monkeypatch, "first", "second")
    with pytest.raises(KeyError, match=r"route\.census.*'first'.*'second'"):
        shipcard_slots.lane_slot_verifiers()


def test_the_lane_registers_its_fill_commands(capsys, monkeypatch):
    _with_route_plugins(monkeypatch, "fourth")
    with pytest.raises(SystemExit) as exc:
        shipcard_cli.main(["--help"])
    assert exc.value.code == 0
    text = capsys.readouterr().out
    order = [text.index(name) for name in (
        "override-control", "fill-route-census", "fill-route-trace",
        "fill-route-sweep")]
    assert order == sorted(order), "the lane's commands keep their --help place"
    with pytest.raises(SystemExit) as exc:
        shipcard_cli.main(["fill-route-trace", "--help"])
    assert exc.value.code == 0
    assert shipcard_cli.main(["fill-route-census", "--rank", "0"]) == 1
    assert shipcard_cli.main(["fill-route-trace", "--rank", "0", "--rank", "1"]) == 0


def test_a_world_without_the_lane_has_no_lane_fill_commands(monkeypatch):
    monkeypatch.setattr(lane_spec, "lane_hooks", lambda name: ())
    with pytest.raises(SystemExit) as exc:
        shipcard_cli.main(["fill-route-census", "card.json", "--census", "c.json"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        shipcard_cli.main(["fill-route-sweep", "--help"])
    assert exc.value.code == 0


def test_a_rate_axis_family_must_name_its_control_schema():
    with pytest.raises(ValueError, match="uniform_control_schema"):
        lane_declarations.LaneFormatFamily.from_dict(
            {"id": "x", "name_prefix": "X_", "rate_axis": True}, lane="x")


def test_control_prices_the_declared_codebook_and_all_shapes():
    price = lane_spec.single_lane_hook("uniform_control_dominance")
    shapes = [(16, 16, 2), (32, 16, 1)]
    assert price("urtq1_cubic", 1024, shapes, expected_control_bits=748 * 8) is None
    assert price("mul1", 1024, shapes, expected_control_bits=3 * 8708 * 8) is None
    with pytest.raises(ValueError, match="rate"):
        price("mul1", 1152, shapes)
    with pytest.raises(ValueError, match="control manifest bits"):
        price("urtq1_cubic", 1024, shapes, expected_control_bits=747 * 8)
    with pytest.raises(ValueError, match="unsupported PQX control"):
        price("unknown", 1024, shapes)
    with pytest.raises(ValueError, match="empty control"):
        price("urtq1_cubic", 1024, [])
