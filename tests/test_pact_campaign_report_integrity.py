"""Replay small CPU campaigns with one test worker, at most two replay threads and 4 GiB of memory."""
from dataclasses import asdict
from unittest.mock import Mock

import pytest

from prismaquant import pact_campaign_package as package, pact_campaign_report as report
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, file_sha256hex
from prismaquant.pact_campaign_io import write
from prismaquant.pact_campaign_roles import block_format_key
from prismaquant.pact_v2_binder import BlockOption, OperatorUse
from tests.pact_v2_fixtures import BF, D, FP4, census_row, one_block, op_row, receipt_fixture

HEAD, EMB, NORM = "lm_head", "model.embed_tokens", "model.norm.weight"
LOW, HIGH = FP4 + "_R896", BF + "_R1024"
# A 512 by 256 E2M1x2 lookup at R896 retains the full L14 alphabet on each rank.
WHOLE, SHARD = 195_520, 164_800
TP1_MIN = WHOLE + 8 + 100


def test_adaptive_replay_keeps_fixed_formats_and_the_full_acquisition_domain():
    measured, fixed, pending = (BF + f"_R{q}" for q in (512, 768, 1024))
    inputs = dict(continuous=dict(adaptive={}), allowed_formats=[pending, fixed, measured])
    prices = dict(inputs=inputs, allowed_formats=[fixed, measured], adaptive_formats={"m": [measured]})
    realized = {measured, fixed}
    assert report._verified_variant_formats(prices, realized) == [fixed, measured]
    inputs.update(platform_tier="a16")
    assert report._verified_variant_formats(prices | dict(platform_tier="a16"), realized) == [fixed, measured]
    assert inputs["allowed_formats"] == [pending, fixed, measured]
    with pytest.raises(ValueError, match="tier"):
        report._verified_variant_formats(prices, realized)


@pytest.mark.parametrize("private", [80, 120])
def test_mixed_shard_owns_its_private_bytes_and_shares_the_lut(tmp_path, private):
    anchor, other = HIGH + "/m", HIGH + "/n"
    assignment = {"gate": HIGH, "up": BF + "_R1088"}
    tag = block_format_key(assignment)
    receipt = receipt_fixture(tmp_path)
    receipt["scope"]["operators"] = {anchor: op_row(BF, "m", list(assignment), [1024, 1024]),
                                     other: op_row(BF, "n", ["n"], [1024])}
    receipt["resident_inventory"] = [
        census_row(0, "floor", 10, [("stock", "fixed", "weight")]),
        census_row(0, "weights", 100, [(anchor, "m", "words")]),
        census_row(0, "lut", 7, [(anchor, "m", "lut"), (other, "n", "lut")]),
        census_row(0, "second", 40, [(other, "n", "words")])]
    option = BlockOption(assignment, 0, 1, {D: 1}, (OperatorUse(anchor, "m", tuple(assignment)),),
                         (private + 7,), (0,), (0,), time_source="lane_additive_fused_v1")
    prices = dict(input_directory=str(tmp_path), inputs=dict(receipt=write(tmp_path, "receipt", codec.encoded(receipt))),
                  stock=[["stock", "fixed"]], schedule=write(tmp_path, "schedule", codec.encoded(asdict(one_block(tmp_path, receipt, option).schedule))),
                  frames={tag + "/m": dict(reference_operators=[anchor], resident_by_rank=[private + 7]),
                          anchor: {}, other: {}})
    rows = report._resident_backings(prices, tmp_path / "prices", {("m", tag): "mixed", ("m", HIGH): "base",
                                                                   ("n", HIGH): "second"})
    for selected, expected in [({"base"}, 117), ({"mixed"}, private + 17), ({"mixed", "second"}, private + 57)]:
        assert sum(size for shards, size in rows if not shards or selected.intersection(shards)) == expected


@pytest.mark.parametrize("tp,ep", [(1, 1), (2, 1), (2, 2), (4, 8)])
def test_catalog_parallel_fit_and_launch(tp, ep):
    from prismaquant.pact_checkpoint_catalog import serve_command

    plan = dict(tensor_parallel=tp, expert_parallel=ep)
    fit = dict(tp_size=tp, ep_size=ep)
    assert report._catalog_parallelism(plan, {}, fit) == fit
    command = serve_command("local", [], **fit)
    expected = f"vllm serve local --dtype bfloat16 --tensor-parallel-size {tp}"
    assert command == expected + (" --enable-expert-parallel" if ep > 1 else "") + " --enforce-eager"
    if (tp, ep) == (1, 1):
        assert serve_command("local", []) == command
    for field in ("tp_size", "ep_size"):
        for invalid in (True, 0, -1, 1.0, "2", fit[field] + 1):
            with pytest.raises(ValueError, match=field):
                report._catalog_parallelism(plan, {}, fit | {field: invalid})
    with pytest.raises(ValueError, match="ep_size"):
        report._catalog_parallelism(plan, {"expert_parallel": ep + 1}, fit)
    with pytest.raises(ValueError, match="tp_size"):
        report._catalog_parallelism(plan, {}, {"ep_size": ep})
    with pytest.raises(ValueError, match="fit ranks"):
        report._catalog_parallelism(plan, {}, fit | {"ranks": [{"rank": 1}]})
    if ep > 1:
        with pytest.raises(ValueError, match="missing catalog ep_size"):
            report._catalog_parallelism(plan, {}, {"tp_size": tp})


@pytest.mark.parametrize("dimension", ["expert_parallel", "ep_size"])
def test_implicit_ep_one_rejects_distributed_topology_or_receipt(dimension):
    with pytest.raises(ValueError, match="ep_size"):
        report._catalog_parallelism({"tensor_parallel": 2}, {dimension: 2})


def test_asymmetric_rank_census_and_frontier_use_largest_rank(tmp_path):
    key = HIGH + "/m"
    receipt = receipt_fixture(tmp_path, ranks=2)
    receipt["scope"]["operators"] = {f"rank{r}/{key}": op_row(BF, "m", ["m"], [1024], rank=r) for r in range(2)}
    receipt["resident_inventory"] = [
        census_row(0, "floor", 15, [("stock", "fixed", "weight")]),
        census_row(1, "floor", 20, [("stock", "fixed", "weight")]),
        census_row(0, "body", 30, [("rank0/" + key, "m", "words")]),
        census_row(1, "body", 12, [("rank1/" + key, "m", "words")])]
    option = BlockOption({"m": HIGH}, 1, 123, {D: 1},
                         tuple(OperatorUse(f"rank{r}/{key}", "m", ("m",)) for r in range(2)), (30, 12), (0, 0), (0, 0))
    schedule = asdict(one_block(tmp_path, receipt, option, fixed_resident=(15, 20)).schedule)
    priced = dict(input_directory=str(tmp_path), inputs=dict(receipt=write(tmp_path, "receipt", codec.encoded(receipt))),
                  stock=[["stock", "fixed"]], schedule=write(tmp_path, "schedule", codec.encoded(schedule)),
                  frames={key: dict(container_bytes=123)}, members={"m": ["m"]}, fixed_frames={})
    rows = report._resident_backings(priced, tmp_path / "prices", {("m", HIGH): "body"})
    assert rows == [[[], [15, 20]], [["body"], [30, 12]]]
    menus = dict(blackwell=report._edition_prices(priced, schedule, "blackwell"))
    frontier = dict(loss_scale=1, points=[dict(assignment={"m": HIGH}, resident_by_rank=[45, 32], loss=1, wire_bytes=123)])
    variants = dict(blackwell=(priced, schedule, frontier, {}))
    scale, curves, vectors = report._catalog_curves(priced, variants, menus)
    assert (scale, curves) == (1, {"blackwell": [(45, 1, (HIGH,))]})
    assert list(vectors.values()) == [[45, 32]]


def test_table_staging_removes_only_its_own_failed_target(tmp_path, monkeypatch):
    import errno
    import fcntl

    source, target = tmp_path / "source", tmp_path / "target"
    source.write_bytes(b"rows")
    source.chmod(0o644)
    ref = dict(bytes=4, sha256=file_sha256hex(source))
    for error, refusal in ((errno.EOPNOTSUPP, ValueError), (errno.EXDEV, OSError)):
        monkeypatch.setattr(fcntl, "ioctl", Mock(side_effect=OSError(error, "no clone")))
        with pytest.raises(refusal, match="read-only" if refusal is ValueError else "no clone"):
            package._link_table(source, target, ref)
        assert not target.exists()
    target.write_bytes(b"other")
    with pytest.raises(FileExistsError):
        package._link_table(source, target, ref)
    assert target.read_bytes() == b"other"


def test_tp_only_producer_fit_takes_the_authenticated_ep_placement():
    """The producer fits the TP ranks only; the export binding authenticates the EP placement (TP2 x EP2)."""
    from prismaquant.pact_campaign_ranks import producer_fit, producer_parallelism

    plan = dict(tensor_parallel=2, expert_parallel=2, stacks={"m": dict(experts=4)}, engine_options={})
    frames = [{"frame": r} for r in range(4)]
    binding = dict(rank_frames=frames, parallelism=producer_parallelism(plan, frames))
    fit = dict(tp_size=2, mtp_draft_layers=0, ranks=[dict(rank=r) for r in range(2)])
    assert report._catalog_parallelism(plan, {}, producer_fit(fit, plan, binding)) == dict(tp_size=2, ep_size=2, world_size=4)
    with pytest.raises(ValueError, match="missing catalog ep_size"):
        report._catalog_parallelism(plan, {}, producer_fit(fit, plan))
    for forged in (dict(binding, rank_frames=frames[::-1]), dict(binding, parallelism=None)):
        with pytest.raises(ValueError, match="unauthenticated EP producer fit"):
            producer_fit(fit, plan, forged)
