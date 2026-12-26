"""Keep the research status of an allocator replay."""
import pytest

from prismaquant.layer_config import prefill_frontier_replay_claim


def test_the_one_claim_carries_every_research_standing():
    # A PACT stamp with no replay block is not an exportable config.
    with pytest.raises(ValueError, match="PACT hull config requires"):
        prefill_frontier_replay_claim({"candidate_generator": "lower_convex_hull_dichotomic"})
    # A measured-runtime single solve's own research stamp reaches the build.
    assert prefill_frontier_replay_claim(
        {"measured_runtime_search": {"research_only": True}}) == {"research_only": True}
    assert prefill_frontier_replay_claim({"measured_runtime_search": {}}) == {}
    assert prefill_frontier_replay_claim({}) == {}


def test_shape_prices_bind_the_runtime_verifiers_samples(tmp_path):
    import json
    from prismaquant import shape_runtime_prices as prices
    from prismaquant.digests import bytes_sha256hex
    from prismaquant.measured_runtime_prices import OperatorMeasurement

    receipt = tmp_path / "samples.json"
    receipt.write_bytes(b"[1, 3, 2]")
    context = prices.ShapeRuntimeContext("fixture@sha256:" + "1"*64, "2"*40, "3"*64,
                                         1, "sm_121", "eager", "resident", 1, (1,))
    lane = prices.KernelLane("projection", "fp8")
    key = prices.ShapeKey("dense", "128x256", "PQ_FP8", 1024, 1)
    measurement = OperatorMeasurement("cuda_events", (1, 3, 2), 2, receipt.name, bytes_sha256hex(receipt.read_bytes()))
    row = prices.ShapeRow(key, lane, measurement)
    table = prices.ShapeRuntimeTable("projection", context, (row,)).as_dict()
    assert table["schema"] == "prismaquant.shape_runtime_prices.v2"
    path = tmp_path / "prices.json"
    path.write_text(json.dumps(table))

    def verify(raw):
        return dict(context=context, lane=lane, structure="dense", rank_local_shape="128x256", family="PQ_FP8",
                    rate_q256=1024, m=1, activation_contract="", samples_ms=tuple(json.loads(raw)), warmup_iterations=2)

    with pytest.raises(prices.ShapeRuntimeError, match="runtime receipt verifier"):
        prices.load_shape_table(path)
    verified = prices.load_shape_table(path, verify_receipt=verify)
    assert verified.rows == (row,) and not verified.admitted
    table["rows"][0]["measurement"]["samples_ms"] = [1, 2, 3]
    path.write_text(json.dumps(table))
    with pytest.raises(prices.ShapeRuntimeError, match="samples differ"):
        prices.load_shape_table(path, verify_receipt=verify)
