"""Exercise the v1 receipt and the exact eager and graph GB10 inputs."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import pytest

from prismaquant.commingling_receipt import (
    COMMINGLING_RECEIPT_SCHEMA, ComminglingReceipt, ComminglingScope, _LAYOUT_COMMIT, exact_ms, load_commingling_penalties,
    verify_coverage,
)
from prismaquant.digests import DIRECT_ASCII_STRICT, bytes_sha256hex
from prismaquant.pact_campaign_receipt import paired_observation, slowest_rank_trials
import tools.build_commingling_receipt as gb10

LANE = ["native.apply", "fused"]
PREFILL = ["native.scaled_mm", "decoded"]
STOCK = ["stock.sample", "stock"]
FAMILY = "TESSERA_E4M3_K1"
PHASES = ("decode", "prefill")
PRICE = dict(estimate_ticks=4, interval_ticks=[3, 5], aa_band_ticks=2, status="resolved_nonzero",
             admitted_ticks=4, evidence="trials", aa_evidence="trials")


@pytest.mark.parametrize("compiled", [False, True])
def test_check_each_cuda_draw_before_taking_rank_maxima(compiled):
    phases = {"decode"} if compiled else set()
    fields = dict(graph_replays=1) if compiled else dict(joined={"b": 4}, left={"a": 2}, right={"b": 3})
    a = dict(fields, isolated={"a": 3, "b": 1}, whole=5.5)
    b = dict(fields, isolated={"a": 1, "b": 4}, whole=5)
    row = dict(phase="decode", rep=1, order=["a", "b"], A=a, B=b)
    other = row | dict(A=b, B=a)
    expected = dict(fields, isolated={"a": 3, "b": 4}, whole=5.5)
    assert slowest_rank_trials([[row], [other]], compiled_decode_phases=phases) == [row | dict(A=expected, B=expected)]
    for key, value in a.items():
        bad = value | {next(iter(value)): True} if isinstance(value, dict) else True
        with pytest.raises(ValueError, match="event draw"):
            slowest_rank_trials([[row], [other | {"B": a | {key: bad}}]], compiled_decode_phases=phases)
    with pytest.raises(ValueError, match="event draw"):
        slowest_rank_trials([[row | {"A": a | {"extra": 1}}]], compiled_decode_phases=phases)
    with pytest.raises(ValueError, match="trial order"):
        slowest_rank_trials([[row], [other | {"rep": True}]], compiled_decode_phases=phases)


def test_signed_residuals_exclude_booleans():
    assert paired_observation([(-1, 0)] * 8)["mean_ms"] == -1
    with pytest.raises(ValueError, match="paired trial population"):
        paired_observation([(-1, False)] * 8)


def write_doc(path, doc):
    raw = DIRECT_ASCII_STRICT.encoded(doc)
    path.write_bytes(raw)
    return bytes_sha256hex(raw)


def load(tmp, doc, **kwargs):
    path = tmp / "receipt.json"
    sha = write_doc(path, doc)
    kwargs.setdefault("expected_scope", doc["scope"])
    return load_commingling_penalties(path, expected_sha256=sha, **kwargs)


@pytest.fixture
def document(tmp_path):
    source = tmp_path / "trials"
    digest = write_doc(source, {"matched_aa_ticks": [-2, 0, 2], "trial_ticks": [3, 4, 5]})
    evidence = {"trials": dict(path=source.name, byte_count=source.stat().st_size, sha256=digest)}
    operator = dict(rank=0, modules=["layer.0.qk", "layer.1.qk"], family=FAMILY,
                    structure="dense", quantizer="fp8", role_order=["q", "k"], role_rows=[2, 1], columns=5,
                    reference_rungs=[100, 100], alias="norm_out", launches=dict(decode=LANE.copy(), prefill=PREFILL.copy()))
    scope = dict(checkpoint_kind="checkpoint", checkpoint_sha256="1"*64, profile_sha256="2"*64, runtime_image_digest="sha256:"+"3"*64,
                 tessera_commit="4"*40, contract_sha256="5"*64, kernel_build_sha256="6"*64,
                 tessera_serve_mode="resident", tessera_e4m3_decode_once="1", forward_compiled=False, execution_mode="eager", runtime_flags={},
                 tensor_parallel=1, rank_ownership=["gpu0"], structure="dense",
                 phases=dict(decode=dict(M=1, batch_size=1, context_length=2048),
                             prefill=dict(M=2048, batch_size=1, context_length=2048)), operators={"qk": operator},
                 fixed_launches={p: [STOCK] for p in PHASES}, routing_trace_sha256=None, routing_histogram={},
                 timing_rule="slowest_rank", protocol_sha256="7"*64,
                 workload_denominator="per_request_step", required_fused_strata=["center", "corners"])
    resident = [dict(rank=0, backing=f"{name}/{tensor}", owners=[dict(operator="qk", module=name, tensor=tensor)],
                     byte_count=size, evidence="trials") for name in operator["modules"]
                for tensor, size in (("decoded.weight", 15), ("decoded.scale", 12))]
    return dict(schema=COMMINGLING_RECEIPT_SCHEMA, scope=scope, ticks_per_ms=1000, evidence=evidence, fused_models=[],
                boundary_rows=[dict(phase="decode", edge="attention-exit", left=LANE, right=STOCK, price=deepcopy(PRICE))],
                site_rows=[dict(phase="decode", site="norm", readers=["qk", "qk"], aliases=["x", "x"], price=deepcopy(PRICE))],
                checkpoint_rows=[dict(phase="decode", active_set=[FAMILY], price=deepcopy(PRICE))],
                inventory_basis="decoded_copy_only", resident_inventory=resident)


@pytest.mark.parametrize("route,value", [
    ("runtime_image_digest", "sha256:"+"a"*64), ("tessera_commit", "a"*40), ("contract_sha256", "a"*64),
    ("checkpoint_kind", "operator_fixture"), ("checkpoint_sha256", "a"*64), ("profile_sha256", "a"*64), ("kernel_build_sha256", "a"*64),
    ("operators.qk.launches.decode.1", "other_decoder"), ("operators.qk.role_order", ["k", "q"]),
    ("tessera_e4m3_decode_once", "unset"), ("tessera_serve_mode", "streamed"), ("forward_compiled", True),
    ("structure", "routed_moe"), ("execution_mode", "cuda_graph"), ("phases.decode.M", 2),
    ("tensor_parallel", 2), ("operators.qk.alias", "other_input"), ("routing_histogram", {"expert": 1}),
    ("workload_denominator", "per_prompt_token"), ("rank_ownership", ["gpu1"]), ("protocol_sha256", "a"*64),
    ("timing_rule", "median_rank"), ("phases.prefill.batch_size", True), ("phases.prefill.context_length", 1024),
    ("runtime_flags", {"TESSERA_DENSE_FUSED": "0"}),
])
def test_single_field_scope_refusal(tmp_path, document, route, value):
    original = deepcopy(document["scope"])
    parts = route.split(".")
    current = document["scope"]
    for part in parts[:-1]:
        current = current[part]
    last = parts[-1]
    current[int(last) if last.isdigit() else last] = value
    with pytest.raises(ValueError, match="scope.*" + parts[-2 if last.isdigit() else -1]):
        load(tmp_path, document, expected_scope=original)


def test_scope_is_complete_and_source_hash_external(tmp_path, document):
    path = tmp_path / "receipt.json"
    digest = write_doc(path, document)
    partial = dict(document["scope"])
    del partial["tessera_commit"]
    with pytest.raises(ValueError, match="tessera_commit"):
        load_commingling_penalties(path, expected_sha256=digest, expected_scope=partial)
    with pytest.raises(TypeError, match="expected_scope"):
        load_commingling_penalties(path, expected_sha256=digest)
    with pytest.raises(ValueError, match="expected_scope"):
        load_commingling_penalties(path, expected_sha256=digest, expected_scope=None)
    with pytest.raises(TypeError, match="expected_scope"):
        ComminglingReceipt.parse(document, directory=tmp_path)
    with pytest.raises(ValueError, match="expected_scope"):
        ComminglingReceipt.parse(document, directory=tmp_path, expected_scope=None)
    with pytest.raises(ValueError, match="expected_sha256"):
        load_commingling_penalties(path, expected_sha256="a"*64, expected_scope=document["scope"])
    source = tmp_path / "trials"
    source.write_bytes(source.read_bytes().replace(b"3,4,5", b"4,4,5"))
    with pytest.raises(ValueError, match="evidence.sha256"):
        load(tmp_path, document)


def test_scope_digest_binds_typed_scope_and_excludes_tick_units(tmp_path, document):
    expected = ComminglingScope.parse(deepcopy(document["scope"]))
    digest = DIRECT_ASCII_STRICT.sha256(document["scope"])
    assert expected.digest() == digest
    for scale in (1, 10**18):
        document["ticks_per_ms"] = scale
        receipt = load(tmp_path, document, expected_scope=expected)
        assert (receipt.scope_digest, receipt.ticks_per_ms) == (digest, scale)
    other = replace(expected, timing_rule="median_rank")
    assert other.digest() != digest
    with pytest.raises(ValueError, match="scope.timing_rule"):
        load(tmp_path, document, expected_scope=other)
    document["ticks_per_ms"] = 0
    with pytest.raises(ValueError, match="ticks_per_ms"):
        load(tmp_path, document)


def test_phase_labels_must_name_distinct_coordinates(tmp_path, document):
    phases = document["scope"]["phases"]
    phases["prefill"] = dict(phases["decode"])
    with pytest.raises(ValueError, match="duplicate phase coordinates"):
        load(tmp_path, document)
    for coordinate in ("M", "batch_size", "context_length"):
        phases["prefill"] = dict(phases["decode"], **{coordinate: 2})
        parsed = load(tmp_path, document).scope.phases
        assert getattr(parsed["prefill"], coordinate) == 2 and parsed["prefill"] != parsed["decode"]


def test_loader_hashes_and_parses_one_read(tmp_path, document, monkeypatch):
    path = tmp_path / "receipt.json"
    digest = write_doc(path, document)
    original = Path.read_bytes
    def replace_after_read(self):
        data = original(self)
        if self == path:
            self.write_bytes(b'{}')
        return data
    monkeypatch.setattr(Path, "read_bytes", replace_after_read)
    result = load_commingling_penalties(path, expected_sha256=digest, expected_scope=document["scope"])
    assert result.scope.execution_mode == "eager"
    assert original(path) == b'{}'


def test_evidence_size_and_regular_file_refusals(tmp_path, document):
    ref = document["evidence"]["trials"]
    ref["byte_count"] += 1
    with pytest.raises(ValueError, match="evidence.byte_count mismatch"):
        load(tmp_path, document)
    os.mkfifo(tmp_path / "fifo")
    for path, reason in (("missing", "cannot read evidence"), (".", "regular file"), ("fifo", "regular file")):
        ref["path"] = path
        with pytest.raises(ValueError, match=reason):
            load(tmp_path, document)


def test_evidence_root_confines_parent_absolute_and_symlink_paths(tmp_path, document):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "link").symlink_to(tmp_path / "trials")
    for path in ("../trials", str(tmp_path / "trials"), "link"):
        document["evidence"]["trials"]["path"] = path
        with pytest.raises(ValueError, match="outside evidence_root"):
            load(bundle, document, evidence_root=bundle)
        assert load(bundle, document, evidence_root=tmp_path).evidence["trials"].path == path


@pytest.mark.parametrize("table", ["site_rows", "boundary_rows", "checkpoint_rows"])
@pytest.mark.parametrize("estimate,interval,status,admitted", [
    (-1, [-2, 2], "equivalent_zero", 0), (4, [3, 5], "resolved_nonzero", 4),
    (-4, [-5, -3], "resolved_nonzero", -4), (3, [2, 4], "hold", None),
    (-2, [-4, -1], "hold", None), (0, [-5, 5], "hold", None),
])
def test_interval_admission_and_contradictory_declaration(tmp_path, document, table, estimate, interval, status, admitted):
    price = document[table][0]["price"]
    price.update(estimate_ticks=estimate, interval_ticks=interval, status=status, admitted_ticks=admitted)
    actual = getattr(load(tmp_path, document), table)[0].price
    assert (actual.estimate_ticks, actual.status, actual.admitted_ticks) == (estimate, status, admitted)
    price["status"] = "hold" if status != "hold" else "equivalent_zero"
    with pytest.raises(ValueError, match="status contradicts"):
        load(tmp_path, document)


def test_decimal_tokens_do_not_round_through_binary64(tmp_path, document):
    price = document["boundary_rows"][0]["price"]
    point = 9007199254740993
    price.update(estimate_ticks=point, interval_ticks=[point, point], admitted_ticks=str(point))
    path = tmp_path / "receipt.json"
    raw = DIRECT_ASCII_STRICT.encoded(document).replace(b'9007199254740993,', b'9007199254740993.00000,')
    path.write_bytes(raw)
    receipt = load_commingling_penalties(path, expected_sha256=bytes_sha256hex(raw), expected_scope=document["scope"])
    assert receipt.boundary_rows[0].price.admitted_ticks == point
    for field, value, error in (("estimate_ticks", "9007199254740993.000000000001", "fractional ticks"),
                                ("admitted_ticks", point - 1, "admitted_ticks")):
        bad = deepcopy(document)
        bad["boundary_rows"][0]["price"][field] = value
        with pytest.raises(ValueError, match=error):
            load(tmp_path, bad)


@pytest.mark.parametrize("value", ["1e1000", "1e9999", "-1e-9999", "0e-9999", "1." + "0" * 1000 + "1"])
def test_exact_ms_refuses_extreme_exponents(value):
    with pytest.raises(ValueError, match="decimal exponent"):
        exact_ms(value)


@pytest.mark.parametrize("ms,expected_ticks", [
    ("123.456789", 123_456_789_000_000_000_000), ("0.000123456789012345", 123_456_789_012_345),
    ("1e12", 10**30), ("1e-12", 10**6),
])
def test_exact_ms_round_trips_in_whole_ticks(tmp_path, document, ms, expected_ticks):
    document["ticks_per_ms"] = 10**18
    ticks = exact_ms(ms) * document["ticks_per_ms"]
    assert ticks == expected_ticks
    document["site_rows"][0]["price"].update(estimate_ticks=ticks.numerator, admitted_ticks=ticks.numerator,
                                             interval_ticks=[ticks.numerator, ticks.numerator])
    receipt = load(tmp_path, document)
    assert receipt.site_rows[0].price.admitted_ticks == expected_ticks


@pytest.mark.parametrize("change,reason", [
    (dict(estimate_ticks=2), "invalid interval_ticks"), (dict(estimate_ticks=6), "invalid interval_ticks"),
    (dict(aa_band_ticks=-1), "negative A/A band"),
])
def test_invalid_price_interval_and_band(tmp_path, document, change, reason):
    document["site_rows"][0]["price"].update(change)
    with pytest.raises(ValueError, match=reason):
        load(tmp_path, document)


@pytest.mark.parametrize("table", ["site_rows", "boundary_rows", "checkpoint_rows"])
def test_duplicate_keys(tmp_path, document, table):
    document[table] *= 2
    with pytest.raises(ValueError, match="duplicate"):
        load(tmp_path, document)


def test_physical_edge_and_launch_direction_both_bind_price(tmp_path, document):
    row, = document["boundary_rows"]
    document["boundary_rows"].extend([dict(row, left=STOCK, right=LANE), dict(row, edge="closing")])
    doc = load(tmp_path, document)
    assert {r.key for r in doc.boundary_rows} == {("attention-exit", tuple(LANE), tuple(STOCK)),
                                                  ("attention-exit", tuple(STOCK), tuple(LANE)),
                                                  ("closing", tuple(LANE), tuple(STOCK))}


def test_edge_cannot_use_a_lane_from_the_other_phase(tmp_path, document):
    document["boundary_rows"][0]["left"] = PREFILL
    with pytest.raises(ValueError, match="left symbol/decoder outside phase decode"):
        load(tmp_path, document)


def test_active_set_must_use_families_in_scope(tmp_path, document):
    for family in ("unknown", "stock", "TESSERA_E4M3_K1_R1024"):
        document["checkpoint_rows"][0]["active_set"] = [family]
        with pytest.raises(ValueError, match="unknown active_set family"):
            load(tmp_path, document)


def test_format_name_cannot_replace_family_and_hide_decoded_bytes(tmp_path, document):
    fmt = "TESSERA_E4M3_K1_R1024"
    document["scope"]["operators"]["qk"]["family"] = fmt
    document["checkpoint_rows"][0]["active_set"] = [fmt]
    document["resident_inventory"].clear()
    with pytest.raises(ValueError, match=f"unknown operator family '{fmt}'"):
        load(tmp_path, document)


def test_site_alias_must_bind_one_input_and_quantizer(tmp_path, document):
    operators = document["scope"]["operators"]
    operators["other"] = dict(operators["qk"], modules=["layer.0.u"], family="TESSERA_BF16_K1", quantizer="bf16")
    site, = document["site_rows"]
    site["readers"][1] = "other"
    with pytest.raises(ValueError, match="crosses activation contracts"):
        load(tmp_path, document)
    site["aliases"][1] = "y"
    assert load(tmp_path, document).site_rows[0].aliases == ("x", "y")
    operators["other"]["alias"] = "other_input"
    with pytest.raises(ValueError, match="input alias"):
        load(tmp_path, document)


@pytest.mark.parametrize("raw,message", [
    (b'{"schema":"a","schema":"b"}', "duplicate JSON key schema"), (b'{"latency":NaN}', "NaN"),
    (b'{"latency":1e999999999999999999999999999}', "JSON decimal exponent"),
])
def test_invalid_json_keys_and_numeric_tokens(tmp_path, raw, message):
    path = tmp_path / "receipt.json"
    path.write_bytes(raw)
    with pytest.raises(ValueError, match=message):
        load_commingling_penalties(path, expected_sha256=bytes_sha256hex(raw), expected_scope={})


def test_reachable_closing_edge_and_phase_specific_holds(tmp_path, document):
    doc = load(tmp_path, document)
    edge, site = doc.boundary_rows[0].key, doc.site_rows[0].key
    reach = dict(reachable_edges={"decode": [edge], "prefill": []}, reachable_sites={"decode": [site], "prefill": []},
                 reachable_active_sets={"decode": [[FAMILY]], "prefill": []}, required_phases=PHASES)
    assert verify_coverage(doc, **reach).status == "complete"
    closing = ("closing/sample->embed", tuple(STOCK), tuple(LANE))
    reach["reachable_edges"]["decode"].append(closing)
    failure = verify_coverage(doc, **reach)
    assert failure.status == "coverage_error" and "closing/sample->embed" in failure.errors[0]
    reach["reachable_edges"]["decode"].remove(closing)
    for table in ("boundary_rows", "site_rows", "checkpoint_rows"):
        document[table][0]["price"].update(interval_ticks=[1, 4], status="hold", admitted_ticks=None)
    result = verify_coverage(load(tmp_path, document), **reach)
    assert result.status == "coverage_error"
    assert len(result.errors) == 3 and all("hold" in e for e in result.errors)
    assert verify_coverage(doc, **(reach | {"required_phases": ["absent"]})).status == "coverage_error"


def test_equivalent_zero_covers_only_declared_reachable_phases(tmp_path, document):
    for table in ("boundary_rows", "site_rows", "checkpoint_rows"):
        document[table][0]["price"].update(estimate_ticks=1, interval_ticks=[0, 2], status="equivalent_zero", admitted_ticks=0)
    receipt = load(tmp_path, document)
    reach = dict(reachable_edges={"decode": [receipt.boundary_rows[0].key], "prefill": []},
                 reachable_sites={"decode": [receipt.site_rows[0].key], "prefill": []},
                 reachable_active_sets={"decode": [[FAMILY]], "prefill": []})
    report = verify_coverage(receipt, **reach, required_phases=PHASES)
    assert (report.status, report.errors) == ("complete", ())
    for key, kind in (("reachable_edges", "edge"), ("reachable_sites", "site"), ("reachable_active_sets", "active_set")):
        incomplete = reach | {key: {"decode": reach[key]["decode"]}}
        report = verify_coverage(receipt, **incomplete, required_phases=PHASES)
        assert (report.status, report.errors) == ("coverage_error", (f"prefill: missing reachable {kind} list",))


@pytest.mark.parametrize("table", ["boundary_rows", "site_rows", "checkpoint_rows"])
def test_missing_reachable_price(tmp_path, document, table):
    original = load(tmp_path, document)
    document[table] = []
    report = verify_coverage(load(tmp_path, document), reachable_edges=[original.boundary_rows[0].key],
                             reachable_sites=[original.site_rows[0].key], reachable_active_sets=[[FAMILY]],
                             required_phases=["decode"])
    assert report.status == "coverage_error" and len(report.errors) == 1 and "missing" in report.errors[0]


def fused_model():
    def trial(stratum, q, interval, band):
        return dict(stratum=stratum, q=q, lane=LANE, observed_interval_ticks=interval,
                    aa_band_ticks=band, aa_evidence="trials")
    controls = [[dict(rung=q, delta_ticks=d, lane=LANE) for q, d in terms] for terms in
                (((100, 0), (110, 7), (130, 20)), ((100, 0), (120, -4), (140, 9)))]
    return dict(kind="lane_additive_fused_v1", operator="qk", phase="decode", lane=LANE,
                predicate="executed_lane_and_role_rungs_v1", reference_tuple=[100, 100], reference_ticks=100,
                covered_rungs=[[100, 110, 130], [100, 120, 140]], role_deltas=controls, evidence="trials",
                held_out=[trial("center", [110, 120], [101, 105], 2), trial("corners", [130, 140], [128, 130], 1)])


def test_validated_fused_model_refuses_extrapolation(tmp_path, document):
    document["fused_models"] = [fused_model()]
    from tests.pact_timing_fixtures import pin_dense_controls
    pin_dense_controls(tmp_path, document, document["fused_models"][0],
                       [([100,100],100), ([110,100],107), ([130,100],120), ([100,120],96), ([100,140],109)])
    document["fused_models"][0]["role_deltas"][1].reverse()
    model, = load(tmp_path, document).fused_models
    assert model.ticks_for([130, 120], lane=tuple(LANE)) == 116
    with pytest.raises(ValueError, match="outside covered_rungs"):
        model.ticks_for([130, 200], lane=tuple(LANE))
    with pytest.raises(ValueError, match="lane crossing"):
        model.ticks_for([100, 120], lane=tuple(PREFILL))


@pytest.mark.parametrize("change,message", [
    (lambda m: m["held_out"][0].update(observed_interval_ticks=[100, 105]), "exceeds"),
    (lambda m: m["held_out"].pop(), "stratum"),
    (lambda m: m["held_out"][0].update(q=[200, 120]), "outside covered_rungs"),
    (lambda m: m["held_out"][0].update(q=[100, 120]), "independent"),
    (lambda m: m["held_out"][0].update(lane=PREFILL), "lane crossing"),
    (lambda m: m["held_out"].append(dict(m["held_out"][0], q=[110, 140], observed_interval_ticks=[115, 116],
                                         aa_band_ticks=1)), "band differs within a stratum"),
    (lambda m: m["held_out"].append(m["held_out"][0]), "duplicate held-out tuple"),
    (lambda m: m["held_out"][0].update(aa_band_ticks=-1), "negative held-out A/A band"),
    (lambda m: m["role_deltas"][0][1].update(lane=PREFILL), "control lane crossing"),
    (lambda m: m["role_deltas"][0].pop(), "incomplete fused role controls"),
    (lambda m: m.update(predicate="any_lane"), "predicate"),
    (lambda m: m.update(reference_tuple=[110, 100]), "reference_tuple"),
    (lambda m: m["role_deltas"][0][0].update(delta_ticks=1), "reference delta"),
])
def test_fused_calibration_refusals(tmp_path, document, change, message):
    model = fused_model()
    change(model)
    document["fused_models"] = [model]
    with pytest.raises(ValueError, match=message):
        load(tmp_path, document)


def test_negative_fused_runtime_on_a_covered_tuple(tmp_path, document):
    model = fused_model()
    model["role_deltas"][0][2]["delta_ticks"] = -97
    model["held_out"][1]["observed_interval_ticks"] = [11, 13]
    document["fused_models"] = [model]
    # The controls and held-out times stay positive. Tuple (130, 120) predicts -1 tick.
    with pytest.raises(ValueError, match="negative runtime in the fused domain"):
        load(tmp_path, document)


def test_dense_decoded_allocations_persist_at_both_phases(tmp_path, document):
    operators = document["scope"]["operators"]
    operators["stock"] = dict(operators["qk"], family="stock", quantizer="bf16", launches={p: STOCK for p in PHASES})
    receipt = load(tmp_path, document)
    both = [("qk", "layer.0.qk"), ("qk", "layer.1.qk")]
    for phase, m, lane in (("decode", 1, LANE), ("prefill", 2048, PREFILL)):
        assert receipt.scope.phases[phase].M == m and receipt.scope.operators["qk"].launches[phase] == tuple(lane)
        assert receipt.resident_bytes_by_rank(phase=phase, selected=both[:1], decoded_only=True) == (27,)
        assert receipt.resident_bytes_by_rank(phase=phase, selected=both, decoded_only=True) == (54,)
        alternate = ("stock", "layer.1.qk")
        assert receipt.resident_bytes_by_rank(phase=phase, selected=[both[0], alternate], decoded_only=True) == (27,)
        with pytest.raises(ValueError, match="duplicate selected rank/module"):
            receipt.resident_bytes_by_rank(phase=phase, selected=[*both, alternate], decoded_only=True)
        with pytest.raises(ValueError, match="coverage_error"):
            receipt.resident_bytes_by_rank(phase=phase, selected=both)


@pytest.mark.parametrize("mode,decode_once,compiled", [
    ("resident", "0", False), ("resident", "0", True), ("resident", "unset", True),
    ("streamed", "0", False), ("streamed", "unset", False), ("streamed", "1", False),
    ("streamed", "0", True), ("streamed", "unset", True), ("streamed", "1", True),
])
def test_decoded_copies_forbidden_outside_their_serving_scope(tmp_path, document, mode, decode_once, compiled):
    document["scope"].update(tessera_serve_mode=mode, tessera_e4m3_decode_once=decode_once, forward_compiled=compiled)
    with pytest.raises(ValueError, match="decoded tensor outside dense resident E4M3 scope"):
        load(tmp_path, document)
    document["resident_inventory"].clear()
    receipt = load(tmp_path, document)
    assert receipt.resident_bytes_by_rank(phase="prefill", selected=[("qk", "layer.0.qk")], decoded_only=True) == (0,)


@pytest.mark.parametrize("decode_once,commit", [("1", "4"*40), ("1", _LAYOUT_COMMIT), ("unset", _LAYOUT_COMMIT)])
def test_eager_resident_forward_requires_decoded_copy(tmp_path, document, decode_once, commit):
    document["scope"].update(tessera_e4m3_decode_once=decode_once, tessera_commit=commit)
    receipt = load(tmp_path, document)
    assert receipt.resident_bytes_by_rank(phase="prefill", selected=[("qk", "layer.0.qk")], decoded_only=True) == (27,)
    document["resident_inventory"].clear()
    with pytest.raises(ValueError, match="missing.*decoded.weight"):
        load(tmp_path, document)


@pytest.mark.parametrize("commit", ["4"*40, "5d683aa93ccb31cc09e1e7908bdee747da97a115"])
def test_unset_decode_once_is_off_after_the_layout_commit(tmp_path, document, commit):
    document["scope"].update(tessera_e4m3_decode_once="unset", tessera_commit=commit)
    with pytest.raises(ValueError, match="decoded tensor outside dense resident E4M3 scope"):
        load(tmp_path, document)
    document["resident_inventory"].clear()
    receipt = load(tmp_path, document)
    assert receipt.resident_bytes_by_rank(phase="prefill", selected=[("qk", "layer.0.qk")], decoded_only=True) == (0,)


def test_resident_compiled_forward_refuses_explicit_decode_once_even_without_inventory(tmp_path, document):
    document["scope"]["forward_compiled"] = True
    document["resident_inventory"].clear()
    with pytest.raises(ValueError, match="decode_once conflicts with forward_compiled"):
        load(tmp_path, document)


@pytest.mark.parametrize("decode_once", ["unset", "0"])
def test_two_term_dense_e4m3_excludes_decoded_copy(tmp_path, document, decode_once):
    document["scope"].update(tessera_e4m3_decode_once=decode_once, tessera_commit=_LAYOUT_COMMIT)
    document["scope"]["operators"]["qk"]["activation_contract"] = "e4m3_per_row_unfloored_t2"
    with pytest.raises(ValueError, match="decoded tensor outside dense resident E4M3 scope"):
        load(tmp_path, document)
    document["resident_inventory"].clear()
    receipt = load(tmp_path, document)
    assert receipt.resident_bytes_by_rank(phase="prefill", selected=[("qk", "layer.0.qk")], decoded_only=True) == (0,)


@pytest.mark.parametrize("mode", ["resident", "streamed"])
def test_two_term_dense_e4m3_refuses_explicit_decode_once(tmp_path, document, mode):
    document["scope"]["tessera_serve_mode"] = mode
    document["scope"]["tessera_e4m3_decode_once"] = "1"
    document["scope"]["operators"]["qk"]["activation_contract"] = "e4m3_per_row_unfloored_t2"
    document["resident_inventory"].clear()
    with pytest.raises(ValueError, match="tessera_e4m3_decode_once=1 is unsupported for two-term dense E4M3"):
        load(tmp_path, document)


def test_mixed_one_term_and_two_term_dense_e4m3_scope_prices_only_one_term_decoded_copy(tmp_path, document):
    document["scope"].update(tessera_e4m3_decode_once="unset", tessera_commit=_LAYOUT_COMMIT)
    document["scope"]["operators"]["qk_t2"] = dict(
        document["scope"]["operators"]["qk"],
        modules=["layer.2.qk"],
        activation_contract="e4m3_per_row_unfloored_t2",
    )
    receipt = load(tmp_path, document)
    assert receipt.resident_bytes_by_rank(
        phase="prefill", selected=[("qk", "layer.0.qk"), ("qk_t2", "layer.2.qk")], decoded_only=True
    ) == (27,)
    document["resident_inventory"].append(
        dict(rank=0, backing="layer.2.qk/decoded.weight",
             owners=[dict(operator="qk_t2", module="layer.2.qk", tensor="decoded.weight")],
             byte_count=15, evidence="trials")
    )
    with pytest.raises(ValueError, match="decoded tensor outside dense resident E4M3 scope"):
        load(tmp_path, document)


@pytest.mark.parametrize("value", [True, False, "yes"])
def test_decode_once_refuses_invalid_wire_values(tmp_path, document, value):
    document["scope"]["tessera_e4m3_decode_once"] = value
    with pytest.raises(ValueError, match="invalid tessera_e4m3_decode_once"):
        load(tmp_path, document)


def test_forward_compiled_requires_a_boolean(tmp_path, document):
    document["scope"]["forward_compiled"] = 0
    with pytest.raises(ValueError, match="invalid forward_compiled"):
        load(tmp_path, document)
    del document["scope"]["forward_compiled"]
    with pytest.raises(ValueError, match="missing=.*forward_compiled"):
        load(tmp_path, document)


@pytest.mark.parametrize("change,message", [
    (lambda rows: rows[0].update(byte_count=0), "byte_count"), (lambda rows: rows[0].update(byte_count=14), "decoded.weight"),
    (lambda rows: rows[1].update(byte_count=3), "decoded.scale"), (lambda rows: rows.clear(), "missing.*decoded.weight"),
    (lambda rows: rows.pop(), "missing.*decoded.scale"), (lambda rows: rows.append(rows[0]), "duplicate resident backing"),
    (lambda rows: rows.append(dict(rows[0], byte_count=1)), "duplicate resident backing"),
    (lambda rows: rows[0]["owners"].extend(rows.pop(2)["owners"]), "private"),
])
def test_inventory_refusals(tmp_path, document, change, message):
    change(document["resident_inventory"])
    with pytest.raises(ValueError, match=message):
        load(tmp_path, document)


def test_shared_backing_counts_once_per_rank(tmp_path, document):
    document["inventory_basis"] = "resident_tensors"
    scope = document["scope"]
    scope.update(tensor_parallel=2, rank_ownership=["gpu0", "gpu1"])
    scope["operators"]["qk1"] = dict(scope["operators"]["qk"], rank=1, family="TESSERA_BF16_K1")
    for rank, key, size in [(0, "qk", 80), (1, "qk1", 120)]:
        owners = [dict(operator=key, module=name, tensor="lut") for name in ("layer.0.qk", "layer.1.qk")]
        document["resident_inventory"].append(dict(rank=rank, backing="lut", byte_count=size, owners=owners, evidence="trials"))
    for row in document["resident_inventory"]:
        row["evidence"] = "resident_tensors"
    backings = [{k: v for k, v in row.items() if k != "evidence"} for row in document["resident_inventory"]]
    census = dict(scope_sha256=DIRECT_ASCII_STRICT.sha256(scope), modules={k: op["modules"] for k, op in scope["operators"].items()},
                  backings=backings)
    path = tmp_path / "census.json"
    digest = write_doc(path, census)
    document["evidence"]["resident_tensors"] = dict(path=path.name, byte_count=path.stat().st_size, sha256=digest)
    selected = [(op, name) for op in ("qk", "qk1") for name in ("layer.0.qk", "layer.1.qk")]
    assert load(tmp_path, document).resident_bytes_by_rank(phase="decode", selected=selected) == (134, 120)
    document["resident_inventory"].pop()
    with pytest.raises(ValueError, match="backing mismatch"):
        load(tmp_path, document)


def test_decoded_layout_requires_a_census_before_full_placement(tmp_path, document):
    document["inventory_basis"] = "resident_tensors"
    with pytest.raises(ValueError, match="resident_tensors census"):
        load(tmp_path, document)


def test_formula_evidence_binds_the_exact_layout_commit(tmp_path, document):
    document["resident_inventory"][0]["evidence"] = "pinned_e4m3_prefill_layout@e89757b9"
    document["scope"]["tessera_commit"] = "e89757b9" + "0" * 32
    with pytest.raises(ValueError, match="pinned E4M3 layout"):
        load(tmp_path, document)


def test_routed_model_cannot_drop_decoded_bytes_for_its_dense_modules(tmp_path, document):
    document["scope"].update(structure="routed_moe", routing_trace_sha256="8"*64, routing_histogram={"e0": 1})
    document["resident_inventory"] = []
    with pytest.raises(ValueError, match="missing.*decoded.weight"):
        load(tmp_path, document)


def test_routed_trace_and_histogram_are_bound(tmp_path, document):
    scope = document["scope"]
    scope.update(structure="routed_moe", tessera_e4m3_decode_once="0", routing_trace_sha256="8"*64,
                 routing_histogram={"expert0": 10, "expert1": 6})
    document["resident_inventory"] = []
    assert load(tmp_path, document, expected_scope=scope).scope.routing_histogram["expert1"] == 6
    scope["routing_histogram"].clear()
    with pytest.raises(ValueError, match="routing_histogram"):
        load(tmp_path, document)
    scope.update(routing_histogram={"expert0": 1}, routing_trace_sha256=None)
    with pytest.raises(ValueError, match="routing_trace_sha256"):
        load(tmp_path, document)


@pytest.fixture
def gb10_inputs(tmp_path):
    # Bazel requests two cores and 4 GB. Each worker expands 1,037,016 bytes under its own tmp_path.
    with ZipFile(Path(__file__).parent / "fixtures/gb10_commingling.zip") as fixture:
        fixture.extractall(tmp_path)
    return tmp_path


@pytest.mark.parametrize("mode,status,residual", [
    ("eager", "eager", "0.026176259510474854"), ("graph", "cuda_graph", "-0.014740591589680376"),
])
def test_gb10_round_trip_with_original_bytes(gb10_inputs, mode, status, residual):
    source = gb10_inputs / mode
    output = source / "converted" / "penalties.json"
    digest = gb10.build_commingling_receipt(source / "results.json", source / "power.json", output)
    cli = Path(__file__).resolve().parents[1] / "tools/build_commingling_receipt.py"
    invocation = subprocess.run([sys.executable, "-I", str(cli), "--results", str(source / "results.json"),
                                 "--power", str(source / "power.json"), "--output", str(output)],
                                cwd=source, capture_output=True, text=True, check=True)
    assert invocation.stdout.strip() == digest
    expected = json.loads(output.read_bytes())["scope"]
    fixture = json.loads((source / "results.json").read_bytes())["fixture"]
    weights = {k: v["weight_sha256"] for k, v in fixture["weights"]["T4"].items()}
    expected.update(checkpoint_sha256=DIRECT_ASCII_STRICT.sha256(["Qwen3-0.6B", 0, weights]),
                    tessera_serve_mode="resident", forward_compiled=False, tessera_e4m3_decode_once="1", execution_mode=status)
    doc = load_commingling_penalties(output, expected_sha256=digest, expected_scope=expected, evidence_root=source)
    assert doc.scope.checkpoint_kind == "operator_fixture"
    assert doc.scope.execution_mode == status and len(doc.site_rows) == 24
    assert {k: v.path for k, v in doc.evidence.items()} == {k: str(source / f"{k}.json") for k in ("results", "power")}
    assert (doc.evidence["results"].byte_count, doc.evidence["power"].byte_count) == (
        (431811, 100017) if mode == "eager" else (405127, 100061))
    assert set(doc.scope.phases) == {"M1", "M8", "M512", "M2048"}
    row, = [r for r in doc.site_rows if r.phase == "M1" and r.readers == ("T4/mlp.gate_proj", "T8/mlp.up_proj")]
    assert doc.ticks_per_ms == 10**18 and Fraction(row.price.estimate_ticks, doc.ticks_per_ms) == Fraction(residual)
    assert {(r.readers[0].split("/")[0], r.readers[1].split("/")[0], r.aliases) for r in doc.site_rows if r.phase == "M1"} == {
        ("T4", "T4", ("left", "left")), ("T4", "T4", ("left", "right")), ("T8", "T8", ("left", "left")),
        ("T8", "T8", ("left", "right")), ("T4", "T8", ("left", "right")), ("T4", "T16", ("left", "identity")),
    }
    assert {(p.status, p.admitted_ticks, p.interval_ticks, p.aa_band_ticks, p.aa_evidence, p.evidence)
            for p in (r.price for r in doc.site_rows)} == {("hold", None, None, None, None, "results")}
    assert (doc.boundary_rows, doc.checkpoint_rows, doc.fused_models) == ((), (), ())
    report = verify_coverage(doc, reachable_sites=[row.key], reachable_edges=[], reachable_active_sets=[], required_phases=["M1"])
    assert report.status == "coverage_error" and "hold" in report.errors[0]
    assert verify_coverage(doc, reachable_sites=[], reachable_edges=[], reachable_active_sets=[], required_phases=doc.scope.phases).status == "complete"
    both = [(f"T8/mlp.{role}_proj", f"model.layers.0.mlp.{role}_proj") for role in ("gate", "up")]
    assert len(doc.resident_inventory) == 196
    assert {r.evidence for r in doc.resident_inventory} == {"pinned_e4m3_prefill_layout@e89757b9"}
    for phase in ("M1", "M2048"):
        assert doc.resident_bytes_by_rank(phase=phase, selected=both, decoded_only=True) == (6316032,)


def test_gb10_accepts_only_raw_matched_run_files(gb10_inputs, capsys):
    source = gb10_inputs / "eager"
    results, power, output = source / "results.json", source / "power.json", source / "receipt.json"
    with pytest.raises(ValueError, match="results/power pair"):
        gb10.build_commingling_receipt(results, gb10_inputs / "graph/power.json", output)
    assert not output.exists()
    digest = gb10.build_commingling_receipt(results, power, output)
    wire = json.loads(output.read_bytes())
    assert {k: v["path"] for k, v in wire["evidence"].items()} == {"results": "results.json", "power": "power.json"}
    assert {r["price"]["status"] for r in wire["site_rows"]} == {"hold"}
    with pytest.raises(SystemExit) as refusal:
        gb10.main(["--results", str(results), "--power", str(power), "--output", str(output), "--calibration", "intervals.json"])
    assert refusal.value.code == 2 and "unrecognized arguments: --calibration" in capsys.readouterr().err
    assert bytes_sha256hex(output.read_bytes()) == digest


@pytest.mark.parametrize("mutate,reason", [
    (lambda run: run["rows"]["M1/mixed_site_T4_T8"].update(mean_ms="0.00012345678901234567"), "whole ticks"),
    (lambda run: run["rows"]["M1/same_family_T8_T8_once"].update(quantizer_calls=2), "quantizer_calls disagree"),
    (lambda run: run["rows"]["M1/mixed_site_T4_T8"].update(quantizer_calls=1), "quantizer_calls disagree"),
    (lambda run: run["rows"]["M1/mixed_site_T4_T16"].update(quantizer_calls=2), "quantizer_calls disagree"),
    (lambda run: next(iter(run["fixture"]["weights"]["T4"].values())).update(weight_sha256="a"*64), "weight hashes differ"),
    (lambda run: next(iter(run["fixture"]["weights"]["T16"].values())).update(weight_sha256="a"*64), "weight hashes differ"),
    (lambda run: run["rows"]["M1/mixed_site_T4_T8"].pop("quantizer_calls"), "missing input field or row 'quantizer_calls'"),
])
def test_gb10_rejects_contradictory_or_missing_run_fields(gb10_inputs, monkeypatch, mutate, reason):
    source = gb10_inputs / "eager"
    results, power, output = source / "results.json", source / "power.json", source / "receipt.json"
    run = json.loads(results.read_bytes())
    mutate(run)
    # Bind the altered input pair so the builder checks its contents.
    monkeypatch.setitem(gb10._RUNS, "eager", (write_doc(results, run), bytes_sha256hex(power.read_bytes())))
    with pytest.raises(ValueError, match=reason):
        gb10.build_commingling_receipt(results, power, output)
    assert not output.exists()


def test_two_role_binary_holdout_and_three_role_uniform_refusal(document, tmp_path):
    op = document["scope"]["operators"]["qk"]
    model = fused_model()
    load_model = lambda: load(tmp_path, document).fused_models[0]
    model.update(covered_rungs=[[100, 110]] * 2, role_deltas=[model["role_deltas"][0][:2]] * 2)
    document["fused_models"] = [model]
    for t in model["held_out"]:
        t.update(q=[110, 110], observed_interval_ticks=[114, 114])
    from tests.pact_timing_fixtures import pin_dense_controls
    pin_dense_controls(tmp_path, document, model, [([100,100],100), ([110,100],107), ([100,110],107)])
    assert load_model().ticks_for([110, 110], lane=tuple(LANE)) == 114
    # Change the third role without changing the total decoded shape.
    op.update(role_order=["q", "k", "v"], role_rows=[1, 1, 1], reference_rungs=[100]*3)
    model.update(covered_rungs=[[100, 110, 130]]*3, reference_tuple=[100]*3,
                 role_deltas=[fused_model()["role_deltas"][0]]*3)
    for t in model["held_out"]:
        t.update(q=[110]*3, observed_interval_ticks=[121, 121])
    with pytest.raises(ValueError, match="independent"):
        load_model()


@pytest.mark.parametrize("bad", [640, 896, 1536, 2048, None])
def test_register_direct_bracket_rungs(bad, document):
    from tessera.metadata import FP8_T2
    from tessera.regdirect_launch import REGDIRECT_T2_PAIR
    from prismaquant.commingling_receipt import ComminglingScope, RateBracketModel

    scope = document["scope"]
    from prismaquant.tessera_serving_runtime_pin import load_tessera_serving_runtime_pin
    runtime = load_tessera_serving_runtime_pin()
    scope.update(tessera_commit=runtime.commit, contract_sha256=runtime.contract_sha256)
    scope.update(structure="routed_moe", routing_histogram={"0": 1}, routing_trace_sha256="1"*64,
                 required_fused_strata=["center"])
    op = scope["operators"]["qk"]
    op.update(structure="routed_moe", role_order=["0.gate_proj", "0.up_proj", "0.down_proj"],
              role_rows=[128]*3, columns=128, activation_contract=FP8_T2, reference_rungs=[512]*3,
              launches=dict.fromkeys(scope["phases"], REGDIRECT_T2_PAIR))
    qs = sorted({512, 768, 1024, 1280} | ({bad} if bad else set()))
    trial = dict(stratum="center", q=[768]*3, lane=REGDIRECT_T2_PAIR, observed_interval_ticks=[768]*2,
                 aa_band_ticks=0, aa_evidence="trials")
    row = dict(kind="rate_bracket_v1", predicate="executed_lane_and_rate_bracket_v1", operator="qk", phase="decode",
               lane=REGDIRECT_T2_PAIR, covered_rungs=qs, anchor_lo_q256=512, anchor_hi_q256=qs[-1],
               anchor_lo_ticks=512, anchor_hi_ticks=qs[-1], held_out=[trial], evidence="trials")
    parsed = ComminglingScope.parse(scope)
    if bad:
        with pytest.raises(ValueError, match="rung"):
            RateBracketModel.parse(row, parsed, document["evidence"])
    else:
        model = RateBracketModel.parse(row, parsed, document["evidence"])
        assert [model.ticks_for(q, lane=model.lane) for q in qs] == qs
        with pytest.raises(ValueError, match="held-out stratum"):
            RateBracketModel.parse(row | {"held_out": [trial | {"stratum": "undeclared"}]}, parsed, document["evidence"])
