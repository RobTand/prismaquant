"""Version dispatch belongs to the canonical producer, not a second reader grammar."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from _rung_allowability_producer import ExternalProducer
from prismaquant import rung_allowability as reader
from prismaquant.lane_eligibility import load_published_formats
from prismaquant.tessera_runtime_contract import contract_path

FIXTURE = Path(__file__).parent / "fixtures" / "rung_allowability"
FAMILY = "TESSERA_E4M3_K1"
TABLE_PATH = Path(FAMILY) / "fixture-t8" / "v0001.json"
TABLE_JSON = (FIXTURE / TABLE_PATH).read_bytes()
INDEX_JSON = (FIXTURE / "index.json").read_bytes()
BUILD = json.loads(TABLE_JSON)["kernel_build"]


@pytest.fixture(scope="module")
def formats():
    return load_published_formats(contract_path=contract_path())


@pytest.fixture
def publication(tmp_path, monkeypatch):
    producer = ExternalProducer(reuse_worker=True)
    monkeypatch.setattr(reader, "_producer_api", lambda: producer)
    return tmp_path


def _load(root, formats):
    return reader.load_rung_allowability(root, format_entry=formats[FAMILY], expected_kernel_build=BUILD)


def _versioned_table(formats, table_schema):
    table = json.loads(TABLE_JSON)
    table["schema"] = table_schema
    if table_schema.endswith(".v2"):
        entry = formats[FAMILY]
        recipe = copy.deepcopy(entry["allowable_rungs"]["wire"])
        for row in table["rungs"]:
            if row["measurement_status"] != "measured":
                row["measurements"] = []
                continue
            for measurement in row["measurements"]:
                geometry = measurement["geometry"]
                geometry.update(body_kind="window", decoder_kind="fused_window",
                    decoder_owner="tessera.routed_fused", execution_scope="raw_packed_window",
                    word_ring={"kind": "staged", "owner": "tessera.routed_fused"})
                geometry["shared_memory"]["kind"] = "used"
                geometry["register_pressure"]["compiler"] = "cuda_cuobjdump"
                geometry["recipe"] = copy.deepcopy(recipe)
            row["quality"]["scope"] = {"owner": "tessera.export.encode_linear",
                "format": FAMILY, "grid": entry["grid"],
                "arity": entry["allowable_rungs"]["code_arity"], "rung": row["rung"],
                "recipe": copy.deepcopy(recipe),
                "kernel_kinds": sorted({m["kernel_kind"] for m in row["measurements"]})}
    return table


def _versioned_publication(root, formats, table_schema="fleet.rung_allowability.v2"):
    table = _versioned_table(formats, table_schema)
    index = json.loads(INDEX_JSON)
    index["schema"] = "fleet.rung_allowability.index.v2"
    index["formats"][FAMILY]["kernel_builds"][BUILD["id"]]["versions"]["1"]["table_schema"] = table_schema
    (root / "index.json").write_text(json.dumps(index))
    path = root / TABLE_PATH
    path.parent.mkdir(parents=True)
    return path, table


@pytest.mark.parametrize("table_schema", ["fleet.rung_allowability.v1", "fleet.rung_allowability.v2"])
def test_versioned_index_dispatches_v1_and_v2_window_tables(publication, formats, table_schema):
    path, table = _versioned_publication(publication, formats, table_schema)
    path.write_text(json.dumps(table))
    admitted = _load(publication, formats)
    assert admitted.allows(1024)
    assert not admitted.allows(1025)
    assert not admitted.allows(1026)
    assert admitted.provenance()["schema"] == table_schema


@pytest.mark.parametrize("field", ["body_kind", "decoder_kind", "decoder_owner", "execution_scope", "word_ring"])
def test_v2_missing_body_and_execution_facts_refuse_through_producer(publication, formats, field):
    path, table = _versioned_publication(publication, formats)
    del table["rungs"][0]["measurements"][0]["geometry"][field]
    path.write_text(json.dumps(table))
    with pytest.raises(ValueError, match="schema|body|decoder|missing"):
        _load(publication, formats)


def test_v2_window_zero_width_remains_a_producer_refusal(publication, formats):
    path, table = _versioned_publication(publication, formats)
    table["rungs"][0]["measurements"][0]["geometry"]["decode_width"]["window_bits"] = 0
    path.write_text(json.dumps(table))
    with pytest.raises(ValueError, match="WINDOW|window|decode|schema"):
        _load(publication, formats)


def _native_tcq_publication(publication, formats):
    table = _versioned_table(formats, "fleet.rung_allowability.v2")
    family = "TESSERA_E2M1_K2"
    entry = copy.deepcopy(formats[family])
    step = entry["reader_rate_step_q256"]
    recipe = {"body": "tcq", "span": 2, "plane": "lut16", "window_bits": 0,
        "seed": 0, "sigma": None, "channel_sigma": None}
    entry["attested_wire"] = [{"q256": 896, **recipe}]
    table["format"] = family
    table["scope"].update(rung_min=896, rung_max=896, grid_step_q256=step)
    table["rungs"] = table["rungs"][:1]
    table["rungs"][0]["rung"] = 896
    geometry = table["rungs"][0]["measurements"][0]["geometry"]
    geometry.update(body_kind="tcq", decoder_kind="native_tcq",
        decoder_owner="tessera.kernel_a4", execution_scope="native_tcq_decode_gemm",
        word_ring={"kind": "none", "owner": "tessera.kernel_a4"})
    geometry["decode_width"] = {"window_bits": 0, "word_stages": None, "value_bits": 4,
        "arity": 2, "run_widths": [7], "memory": 6, "span": 2,
        "history_lookup_bits": 7, "label_lut_entries": 128,
        "block_m": 64, "block_n": 64, "block_k": 128, "mma_k": 64, "scale_group": 16}
    # Actual seven-plane native o_proj census retained by the corrected
    # producer fixture from cff24a0e7d05; not the former two-plane proxy.
    geometry["alignment"] = {"kind": "tcq_planes",
        "owner": "tessera.compact_prep.prepare_span2_compact", "slot_words": None,
        "plane_shapes": {"select": [528392], "label": [1048576], "point": [6291456],
            "nibbles": [524288], "lut_bytes": [16], "label_lut": [128], "code_nibbles": [256]},
        "plane_bytes": {"select": 528392, "label": 1048576, "point": 6291456,
            "nibbles": 524288, "lut_bytes": 16, "label_lut": 512, "code_nibbles": 256},
        "plane_element_bytes": {"select": 1, "label": 1, "point": 1, "nibbles": 1,
            "lut_bytes": 1, "label_lut": 4, "code_nibbles": 1}}
    geometry["shared_memory"] = {"kind": "used", "requested_bytes": 12800,
        "available_bytes": 101376, "fits": True}
    geometry["register_pressure"] = {"compiler": "triton_compiled_kernel", "REG": 196,
        "SPILLS": 0, "STACK": None, "LOCAL": None,
        "SHARED": geometry["shared_memory"]["requested_bytes"],
        "compiler_symbol": "_a4_span2_gemm_kernel"}
    geometry["recipe"] = copy.deepcopy(recipe)
    table["rungs"][0]["quality"]["scope"] = {"owner": "tessera.export.encode_linear",
        "format": family, "grid": entry["grid"], "arity": 2, "rung": 896,
        "recipe": copy.deepcopy(recipe), "kernel_kinds": ["dense"]}
    target = publication / family / BUILD["id"] / "v0001.json"
    target.parent.mkdir(parents=True)
    index = {"schema": "fleet.rung_allowability.index.v2", "formats": {family: {
        "kernel_builds": {BUILD["id"]: {"current_version": 1, "versions": {"1": {
            "path": str(target.relative_to(publication)), "table_schema": table["schema"],
            "table_status": table["table_status"]}}}}}}}
    (publication / "index.json").write_text(json.dumps(index))
    # This test-only TCQ rule and wire do not depend on the production pin.
    entry["allowable_rungs"] = {"rule": "window_rate_set", "code_arity": 2,
        "range_q256": [896, 896], "step_q256": step, "run_tables": [[7]],
        "excluded_run_tables": [], "excluded_q256": [],
        "wire": copy.deepcopy(recipe),
        "evidence": ["docs/measurements/fixture.json"]}
    return target, table, entry


def test_v2_native_tcq_uses_explicit_non_window_facts(publication, formats):
    path, table, entry = _native_tcq_publication(publication, formats)
    table["kernel_build"]["activation_contract"] = "e2m1_group16_ue4m3_static"
    path.write_text(json.dumps(table))
    admitted = reader.load_rung_allowability(
        publication, format_entry=entry, expected_kernel_build=table["kernel_build"])
    assert admitted.allows(896)
    assert admitted.provenance()["schema"] == "fleet.rung_allowability.v2"
    with pytest.raises(reader.RungAllowabilityError, match="v2 native_tcq"):
        reader.load_rung_allowability(
            publication, format_entry=formats["TESSERA_E2M1_K2"], expected_kernel_build=table["kernel_build"])
    # A v2 WINDOW table for E2M1 must match the complete allowable_rungs.wire (including seed),
    # and a legacy v1 table cannot establish the governed E2M1 wire.
    t4_entry = formats["TESSERA_E2M1_K2"]
    win_recipe = copy.deepcopy(t4_entry["allowable_rungs"]["wire"])
    v2_win = _versioned_table(formats, "fleet.rung_allowability.v2")
    v2_win["format"] = "TESSERA_E2M1_K2"
    v2_win["kernel_build"]["activation_contract"] = "e2m1_group16_ue4m3_static"
    v2_win["scope"].update(rung_min=896, rung_max=896, grid_step_q256=t4_entry["allowable_rungs"]["step_q256"])
    v2_win["rungs"] = v2_win["rungs"][:1]
    v2_win["rungs"][0]["rung"] = 896
    m0 = v2_win["rungs"][0]["measurements"][0]
    m0["geometry"]["decode_width"].update(value_bits=4, run_widths=[7], arity=2)
    m0["geometry"]["recipe"] = copy.deepcopy(win_recipe)
    v2_win["rungs"][0]["quality"]["scope"].update(
        format="TESSERA_E2M1_K2", grid=t4_entry["grid"], arity=2, rung=896, recipe=copy.deepcopy(win_recipe))
    path.write_text(json.dumps(v2_win))
    assert reader.load_rung_allowability(
        publication, format_entry=t4_entry, expected_kernel_build=v2_win["kernel_build"]).allows(896)
    for bad_field, bad_val in (("seed", 17), ("seed", False), ("seed", 0.0), ("span", True)):
        bad_rec = copy.deepcopy(v2_win)
        bad_rec["rungs"][0]["measurements"][0]["geometry"]["recipe"][bad_field] = bad_val
        bad_rec["rungs"][0]["quality"]["scope"]["recipe"][bad_field] = bad_val
        path.write_text(json.dumps(bad_rec))
        with pytest.raises(reader.RungAllowabilityError, match="does not match allowable_rungs.wire"):
            reader.load_rung_allowability(
                publication, format_entry=t4_entry, expected_kernel_build=bad_rec["kernel_build"])
    for bad_dw in ({"window_bits": 13}, {"value_bits": 8}, {"run_widths": [5]}):
        bad_geom = copy.deepcopy(v2_win)
        bad_geom["rungs"][0]["measurements"][0]["geometry"]["decode_width"].update(bad_dw)
        path.write_text(json.dumps(bad_geom))
        with pytest.raises(reader.RungAllowabilityError, match="decode_width|run_widths"):
            reader.load_rung_allowability(
                publication, format_entry=t4_entry, expected_kernel_build=bad_geom["kernel_build"])
    # v2 quality.scope.recipe carrying seed=False while measured recipe carries 0 must refuse.
    bad_q = copy.deepcopy(v2_win)
    bad_q["rungs"][0]["quality"]["scope"]["recipe"]["seed"] = False
    path.write_text(json.dumps(bad_q))
    with pytest.raises(reader.RungAllowabilityError, match="quality.scope.recipe"):
        reader.load_rung_allowability(
            publication, format_entry=t4_entry, expected_kernel_build=bad_q["kernel_build"])
    # Governed BF16 format derives value_bits=16 from the canonical grid and refuses value_bits=8.
    bf16_entry = copy.deepcopy(formats["TESSERA_E4M3_K1"])
    bf16_entry.update(family="TESSERA_BF16_K1", grid="BF16")
    bf16_tbl = _versioned_table(formats, "fleet.rung_allowability.v2")
    bf16_tbl["format"] = "TESSERA_BF16_K1"
    bf16_tbl["kernel_build"]["activation_contract"] = "bf16_unquantized"
    bf16_tbl["rungs"] = bf16_tbl["rungs"][:1]
    bf16_tbl["scope"].update(rung_min=1024, rung_max=1024)
    bf16_tbl["rungs"][0]["quality"]["scope"].update(format="TESSERA_BF16_K1", grid="BF16")
    bf16_dir = publication / "bf16"
    bf16_path = bf16_dir / "TESSERA_BF16_K1" / BUILD["id"] / "v0001.json"
    bf16_path.parent.mkdir(parents=True)
    (bf16_dir / "index.json").write_text(json.dumps({
        "schema": "fleet.rung_allowability.index.v2",
        "formats": {"TESSERA_BF16_K1": {"kernel_builds": {BUILD["id"]: {
            "current_version": 1, "versions": {"1": {
                "path": str(bf16_path.relative_to(bf16_dir)),
                "table_schema": "fleet.rung_allowability.v2",
                "table_status": bf16_tbl["table_status"],
            }}}}}},
    }))
    bf16_path.write_text(json.dumps(bf16_tbl))
    with pytest.raises(reader.RungAllowabilityError, match="value_bits"):
        reader.load_rung_allowability(bf16_dir, format_entry=bf16_entry, expected_kernel_build=bf16_tbl["kernel_build"])
    bf16_tbl["rungs"][0]["measurements"][0]["geometry"]["decode_width"]["value_bits"] = 16
    bf16_path.write_text(json.dumps(bf16_tbl))
    assert reader.load_rung_allowability(
        bf16_dir, format_entry=bf16_entry, expected_kernel_build=bf16_tbl["kernel_build"]).allows(1024)
    # Legacy v1 E4M3 refuses explicit arity=2 while preserving default arity=1 when omitted.
    v1_e4 = json.loads(TABLE_JSON)
    v1_e4["rungs"][0]["measurements"][0]["geometry"]["decode_width"]["arity"] = 2
    v1_e4_dir = publication / "v1_arity"
    v1_e4_dir.mkdir()
    v1_e4_path, _ = _versioned_publication(v1_e4_dir, formats, "fleet.rung_allowability.v1")
    v1_e4_path.write_text(json.dumps(v1_e4))
    with pytest.raises(reader.RungAllowabilityError, match="legacy v1 decode_width"):
        _load(v1_e4_dir, formats)
    # A producer-valid pending row with incomplete geometry must not block an independently measured rung.
    with_pending = copy.deepcopy(v2_win)
    with_pending["scope"]["rung_max"] = 897
    pending_m = copy.deepcopy(with_pending["rungs"][0]["measurements"][0])
    pending_m["measurement_status"] = "pending"
    pending_m["geometry"]["recipe"] = {"body": "unknown"}
    with_pending["rungs"].append(dict(
        with_pending["rungs"][0], rung=897, measurement_status="pending",
        supported=None, measurements=[pending_m], quality={}))
    path.write_text(json.dumps(with_pending))
    admitted_pending = reader.load_rung_allowability(
        publication, format_entry=t4_entry, expected_kernel_build=with_pending["kernel_build"])
    assert admitted_pending.allows(896) and not admitted_pending.allows(897)
    v1_t4 = json.loads(TABLE_JSON)
    v1_t4["format"] = "TESSERA_E2M1_K2"
    v1_t4["kernel_build"]["activation_contract"] = "e2m1_group16_ue4m3_static"
    v1_t4["scope"].update(rung_min=896, rung_max=896, grid_step_q256=t4_entry["allowable_rungs"]["step_q256"])
    v1_t4["rungs"] = v1_t4["rungs"][:1]
    v1_t4["rungs"][0]["rung"] = 896
    path.write_text(json.dumps(v1_t4))
    idx = json.loads((publication / "index.json").read_text())
    idx["formats"]["TESSERA_E2M1_K2"]["kernel_builds"][BUILD["id"]]["versions"]["1"]["table_schema"] = "fleet.rung_allowability.v1"
    (publication / "index.json").write_text(json.dumps(idx))
    with pytest.raises(reader.RungAllowabilityError, match="legacy v1 table"):
        reader.load_rung_allowability(
            publication, format_entry=t4_entry, expected_kernel_build=v1_t4["kernel_build"])


@pytest.mark.parametrize("plane", ["select", "label", "point", "nibbles", "lut_bytes",
                                  "label_lut", "code_nibbles"])
def test_v2_native_plane_census_is_owned_and_mandatory(publication, formats, plane):
    path, table, entry = _native_tcq_publication(publication, formats)
    alignment = table["rungs"][0]["measurements"][0]["geometry"]["alignment"]
    for field in ("plane_shapes", "plane_bytes", "plane_element_bytes"):
        del alignment[field][plane]
    path.write_text(json.dumps(table))
    with pytest.raises(ValueError, match="plane census|plane"):
        reader.load_rung_allowability(publication, format_entry=entry, expected_kernel_build=BUILD)


@pytest.mark.parametrize("mutation", ["bytes", "element_width"])
def test_v2_native_plane_bytes_are_refused_by_producer_when_inconsistent(publication, formats, mutation):
    path, table, entry = _native_tcq_publication(publication, formats)
    alignment = table["rungs"][0]["measurements"][0]["geometry"]["alignment"]
    if mutation == "bytes":
        alignment["plane_bytes"]["label_lut"] += 1
    else:
        alignment["plane_element_bytes"]["label_lut"] = 1
    path.write_text(json.dumps(table))
    with pytest.raises(ValueError, match="byte|width"):
        reader.load_rung_allowability(publication, format_entry=entry, expected_kernel_build=BUILD)


@pytest.mark.parametrize("mutation", ["missing", "format", "grid", "arity", "rung",
                                    "recipe", "structure"])
def test_v2_quality_scope_refusal_is_delegated_to_producer(publication, formats, mutation):
    path, table = _versioned_publication(publication, formats)
    quality = table["rungs"][0]["quality"]
    if mutation == "recipe":
        quality["scope"]["recipe"]["body"] = "tcq"
    elif mutation == "missing":
        del quality["scope"]
    else:
        field, value = {"format": ("format", "TESSERA_BF16_K1"), "grid": ("grid", "BF16"),
                        "arity": ("arity", 2), "rung": ("rung", 1025),
                        "structure": ("kernel_kinds", ["routed"])}[mutation]
        quality["scope"][field] = value
    path.write_text(json.dumps(table))
    with pytest.raises(ValueError, match="quality|recipe|scope|arity"):
        _load(publication, formats)


def test_v2_zero_width_point_is_explicit_not_a_positive_placeholder(publication, formats):
    _path, table, _entry = _native_tcq_publication(publication, formats)
    row = table["rungs"][0]
    row["rung"] = 128
    table["scope"].update(rung_min=128, rung_max=128)
    measurement = row["measurements"][0]
    identity = {"cell_id": "fixture:routed:gate_up:M1", "kernel_kind": "routed",
                "shape_id": "gate_up", "M": 1}
    measurement.update(identity)
    table["scope"]["required_cells"] = [identity]
    row["quality"]["scope"].update(rung=128, kernel_kinds=["routed"])
    geometry = measurement["geometry"]
    geometry["decode_width"]["run_widths"] = [1]
    geometry["alignment"]["plane_shapes"]["point"] = [0]
    geometry["alignment"]["plane_bytes"]["point"] = 0
    geometry["alignment"]["plane_shapes"]["code_nibbles"] = [4]
    geometry["alignment"]["plane_bytes"]["code_nibbles"] = 4
    api = reader._producer_api()
    api.validate_table(table)
    assert api.admit_rung(table, format=table["format"], kernel_build_id=BUILD["id"],
                          rung=128)["status"] == "allow"
    # Metadata-only owner control, not a new serving/reader-grid admission.
    geometry["decode_width"]["run_widths"] = [7]
    geometry["alignment"]["plane_shapes"]["code_nibbles"] = [256]
    geometry["alignment"]["plane_bytes"]["code_nibbles"] = 256
    with pytest.raises(ValueError, match="POINT|zero-width"):
        api.validate_table(table)


T4_FIXTURE = FIXTURE.parent / "rung_allowability_v3" / "t4_consumer"
T4 = "TESSERA_E2M1_K2"


@pytest.fixture
def t4_input(tmp_path, formats):
    import shutil
    shutil.copytree(T4_FIXTURE, tmp_path, dirs_exist_ok=True)
    table = json.loads((tmp_path / "table.json").read_text())
    # Contract v71+ publishes window_rate_set allowable_rungs on T4; strip it
    # here so these tests exercise the fallback native-TCQ reader-grid path.
    entry = {k: v for k, v in formats[T4].items() if k != "allowable_rungs"}
    return tmp_path, table, entry


def _load_t4(root, table, entry, **build_changes):
    (root / "table.json").write_text(json.dumps(table))
    return reader.load_rung_allowability(root, format_entry=entry,
        expected_kernel_build={**table["kernel_build"], **build_changes})


def _dense_tcq_scope(table):
    cell = next(m for m in table["rungs"][-1]["measurements"] if m["kernel_kind"] == "dense")
    return dict(kernel_kind="dense", rows=4096, columns=4096, m=1,
                activation_contract=table["kernel_build"]["activation_contract"],
                recipe=cell["geometry"]["recipe"])


def test_native_tcq_requires_matching_reader_step_and_build(t4_input):
    root, table, entry = t4_input
    assert "allowable_rungs" not in entry
    assert _load_t4(root, table, entry).allows(896, scope=_dense_tcq_scope(table))
    with pytest.raises(reader.RungAllowabilityError, match="kernel_build is stale"):
        _load_t4(root, table, entry, architecture="sm_120")
    table["scope"]["grid_step_q256"] = 2
    with pytest.raises(reader.RungAllowabilityError, match="table step differs"):
        _load_t4(root, table, entry)


@pytest.mark.parametrize("field,value,reason", [
    ("kind", "other", "v3 native TCQ"), ("grid", "E4M3", "v3 native TCQ"),
    ("allowable_rungs", None, "existing v11 allowable_rungs rule required"),
    ("reader_rate_range_q256", None, "valid published reader rate grid"),
    ("reader_rate_range_q256", [True, 1024], "valid published reader rate grid"),
    ("reader_rate_range_q256", [0, 1024], "valid published reader rate grid"),
    ("reader_rate_range_q256", [-5, 1024], "valid published reader rate grid"),
    ("reader_rate_range_q256", [896, 768], "valid published reader rate grid"),
    ("reader_rate_range_q256", [128, 768], "outside the published reader rate grid"),
    ("reader_rate_step_q256", None, "valid published reader rate grid"),
    ("reader_rate_step_q256", True, "valid published reader rate grid"),
    ("reader_rate_step_q256", 0, "valid published reader rate grid"),
])
def test_native_tcq_refuses_invalid_format_metadata(t4_input, field, value, reason):
    root, table, entry = t4_input
    changed = dict(entry)
    if value is None and field != "allowable_rungs":
        del changed[field]
    else:
        changed[field] = value
    with pytest.raises(reader.RungAllowabilityError, match=reason):
        _load_t4(root, table, changed)


@pytest.mark.parametrize("change,reason", [
    ("timing", "measured kernel time/path"), ("empty", "measured native TCQ geometry"),
    ("mixed", "measured native TCQ geometry"), ("wire", "measured native TCQ geometry"),
    ("schema", "v3 native TCQ table"),
])
def test_native_tcq_refuses_invalid_publication(t4_input, change, reason):
    from tessera import rung_allowability as producer
    root, table, entry = t4_input
    measurements = table["rungs"][0]["measurements"]
    if change == "timing":
        measurements[0]["kernel_time_us"] = None
    elif change == "schema":
        table["schema"] = "fleet.rung_allowability.v2"
        index = json.loads((root / "index.json").read_text())
        index["formats"][T4]["kernel_builds"][table["kernel_build"]["id"]]["versions"]["1"][
            "table_schema"] = table["schema"]
        (root / "index.json").write_text(json.dumps(index))
    else:
        if change == "empty":
            measurements.clear()
        elif change == "wire":
            measurements[0]["geometry"]["recipe"]["body"] = "window"
        else:
            window = json.loads((T4_FIXTURE.parent / "v3-whole.json").read_text())
            geometry = window["rungs"][0]["measurements"][0]["geometry"]
            geometry["decode_width"].update(run_widths=[7], arity=2, value_bits=4)
            measurements[0]["geometry"] = geometry
        table["geometry_classes"] = producer.measured_geometry_classes(table)
    with pytest.raises(ValueError, match=reason):
        _load_t4(root, table, entry)


def test_native_reader_grid_intersects_each_producer_verdict(t4_input):
    root, table, entry = t4_input
    row = table["rungs"][0]
    table["scope"]["rung_min"] = 895
    table["rungs"].insert(0, dict(row, rung=895, measurements=[]))
    scope = _dense_tcq_scope(table)
    assert _load_t4(root, table, entry).allows(896, scope=scope)
    owner = _load_t4(root, table, dict(entry, reader_rate_range_q256=[128, 895]))
    assert owner.refusal(896, scope=scope) == "outside the published reader rate grid"
    table["rungs"].pop(0)
    table["scope"].update(rung_min=896, grid_step_q256=2)
    with pytest.raises(reader.RungAllowabilityError, match="off the published reader rate grid"):
        _load_t4(root, table, dict(entry, reader_rate_range_q256=[129, 1024], reader_rate_step_q256=2))


def test_native_explicit_rule_takes_precedence(t4_input, formats):
    from tessera import rung_allowability as producer
    from prismaquant.lane_eligibility import LaneEligibilityError

    root, table, entry = t4_input
    # The live v75 T4 entry publishes a window allowable_rungs rule, which must
    # not bypass native-TCQ recipe scoping on a body="tcq" v3 table.
    live_owner = _load_t4(root, table, formats[T4])
    assert live_owner.allows(896, scope=_dense_tcq_scope(table))
    assert live_owner.refusal(896, scope={**_dense_tcq_scope(table), "recipe": None}) == "unmeasured_recipe_scope"
    # canonical_time must require exact-typed recipe match on supplied class_identity.
    dense_ident = next(c["identity"] for c in table["geometry_classes"] if c["identity"]["kernel_kind"] == "dense")
    assert live_owner.canonical_time(896, class_identity=dense_ident)["status"] == "measured"
    bad_ident = copy.deepcopy(dense_ident)
    bad_ident["recipe"]["seed"] = False
    bad_timing = live_owner.canonical_time(896, class_identity=bad_ident)
    assert bad_timing["status"] == "wait" and bad_timing["reason"] == "different_geometry_class"
    # Non-integer rungs (e.g. 896.0) are refused before cache lookup in both call orders.
    fresh_a = _load_t4(root, table, formats[T4])
    assert fresh_a.canonical_time(896, class_identity=dense_ident)["status"] == "measured"
    with pytest.raises(reader.RungAllowabilityError, match="positive integer rung"):
        fresh_a.canonical_time(896.0, class_identity=dense_ident)
    fresh_b = _load_t4(root, table, formats[T4])
    with pytest.raises(reader.RungAllowabilityError, match="positive integer rung"):
        fresh_b.canonical_time(896.0, class_identity=dense_ident)
    assert fresh_b.canonical_time(896, class_identity=dense_ident)["status"] == "measured"
    # Fallback native-TCQ refuses seed=False even when measurement, class, and request all carry False.
    bad_tcq = copy.deepcopy(table)
    for m in bad_tcq["rungs"][0]["measurements"]:
        m["geometry"]["recipe"]["seed"] = False
    bad_tcq["geometry_classes"] = producer.measured_geometry_classes(bad_tcq)
    with pytest.raises(reader.RungAllowabilityError, match="native_tcq recipe"):
        _load_t4(root, bad_tcq, formats[T4])
    # Pending v3 T4 rung with measured cells still validates quality.scope.recipe exact types.
    bad_t4_q = copy.deepcopy(table)
    bad_t4_q["rungs"][0]["quality"].update(
        measurement_status="measured",
        scope={
            "owner": "tessera.export.encode_linear", "format": T4, "grid": "E2M1x2",
            "rung": 896, "arity": 2, "kernel_kinds": ["dense", "routed"],
            "recipe": dict(table["rungs"][0]["measurements"][0]["geometry"]["recipe"], seed=False),
        },
    )
    with pytest.raises(reader.RungAllowabilityError, match="quality.scope.recipe"):
        _load_t4(root, bad_t4_q, formats[T4])
    # Quality-only measured row (0 perf cells) at native T4 R895 still validates quality.scope.recipe.
    q_only_t4 = copy.deepcopy(table)
    q_row = copy.deepcopy(q_only_t4["rungs"][0])
    q_row.update(rung=895, measurements=[])
    q_row["quality"].update(
        measurement_status="measured",
        scope={
            "owner": "tessera.export.encode_linear", "format": T4, "grid": "E2M1x2",
            "rung": 895, "arity": 2, "kernel_kinds": ["dense", "routed"],
            "recipe": dict(table["rungs"][0]["measurements"][0]["geometry"]["recipe"], seed=False),
        },
    )
    q_only_t4["scope"]["rung_min"] = 895
    q_only_t4["rungs"].insert(0, q_row)
    with pytest.raises(reader.RungAllowabilityError, match="quality.scope.recipe"):
        _load_t4(root, q_only_t4, formats[T4])
    # Deleting recipe or scope from a measured quality-only row must also refuse; valid recipe loads.
    q_only_t4_valid = copy.deepcopy(q_only_t4)
    q_only_t4_valid["rungs"][0]["quality"]["scope"]["recipe"] = copy.deepcopy(
        table["rungs"][0]["measurements"][0]["geometry"]["recipe"]
    )
    assert _load_t4(root, q_only_t4_valid, formats[T4]).format == T4
    q_only_t4_no_recipe = copy.deepcopy(q_only_t4_valid)
    del q_only_t4_no_recipe["rungs"][0]["quality"]["scope"]["recipe"]
    with pytest.raises(reader.RungAllowabilityError, match="quality.scope.recipe is required"):
        _load_t4(root, q_only_t4_no_recipe, formats[T4])
    q_only_t4_no_scope = copy.deepcopy(q_only_t4_valid)
    del q_only_t4_no_scope["rungs"][0]["quality"]["scope"]
    with pytest.raises(reader.RungAllowabilityError, match="quality.scope.recipe is required"):
        _load_t4(root, q_only_t4_no_scope, formats[T4])
    # typing.get_type_hints resolves _exact_json_equals cleanly.
    import typing
    assert typing.get_type_hints(reader._exact_json_equals)["return"] is bool
    # Every malformed window rule is still refused before deciding TCQ fallback.
    for bad in ({"step_q256": 0}, {"code_arity": 1}, {"run_tables": [[99]]}, {"wire": {}}):
        malformed = copy.deepcopy(formats[T4])
        malformed["allowable_rungs"].update(bad)
        with pytest.raises(LaneEligibilityError):
            _load_t4(root, table, malformed)
    # Mixing a WINDOW class into a native-TCQ table must refuse even with v75 window rules.
    mixed = copy.deepcopy(table)
    window = json.loads((T4_FIXTURE.parent / "v3-whole.json").read_text())
    geom = copy.deepcopy(window["rungs"][0]["measurements"][0]["geometry"])
    geom["decode_width"].update(run_widths=[7], arity=2, value_bits=4)
    mixed["rungs"][0]["measurements"][0]["geometry"] = geom
    mixed["geometry_classes"] = producer.measured_geometry_classes(mixed)
    with pytest.raises(reader.RungAllowabilityError, match="measured native TCQ geometry"):
        _load_t4(root, mixed, formats[T4])
    rule = {**formats[FAMILY]["allowable_rungs"], "code_arity": 2, "range_q256": [768, 896],
            "wire": _dense_tcq_scope(table)["recipe"], "run_tables": [[6]], "excluded_run_tables": [], "excluded_q256": []}
    # V83 stamps R768 as window. A TCQ rule cannot claim that stamp.
    with pytest.raises(LaneEligibilityError, match="wire differs from a covered census stamp"):
        _load_t4(root, table, dict(entry, allowable_rungs=rule))
    tcq_entry = dict(entry, allowable_rungs=rule, attested_wire=[{"q256": 768, **rule["wire"]}])
    owner = _load_t4(root, table, tcq_entry)
    assert owner.refusal(896, scope={"kernel_kind": "dense", "rows": 4096, "columns": 4096,
                                     "m": 1}) == "excluded by the published allowable_rungs rule"


def test_window_family_cannot_fall_back_to_reader_range(tmp_path, formats):
    from tessera import rung_allowability as producer

    entry = dict(formats[FAMILY])
    del entry["allowable_rungs"]
    table = json.loads((T4_FIXTURE.parent / "v3-whole.json").read_text())
    index = json.loads((T4_FIXTURE / "index.json").read_text())
    selected = index["formats"].pop(T4)["kernel_builds"].popitem()[1]
    selected["versions"]["1"]["table_status"] = table["table_status"]
    index["formats"][FAMILY] = {"kernel_builds": {table["kernel_build"]["id"]: selected}}
    (tmp_path / "index.json").write_text(json.dumps(index))
    with pytest.raises(reader.RungAllowabilityError, match="v3 native TCQ table required"):
        _load_t4(tmp_path, table, entry)
    for bad_body in (None, "unknown"):
        bad_win = copy.deepcopy(table)
        for row in bad_win["rungs"]:
            for m in row["measurements"]:
                m["geometry"]["recipe"]["body"] = bad_body
        bad_win["geometry_classes"] = producer.measured_geometry_classes(bad_win)
        with pytest.raises(reader.RungAllowabilityError, match="decoder_kind and recipe.body"):
            _load_t4(tmp_path, bad_win, formats[FAMILY])
    # v3 rejects seed=False in either the measured row or the requested candidate recipe.
    step1_table = copy.deepcopy(table)
    step1_table["scope"]["grid_step_q256"] = formats[FAMILY]["allowable_rungs"]["step_q256"]
    good_owner = _load_t4(tmp_path, step1_table, formats[FAMILY])
    valid_scope = {
        "kernel_kind": "dense", "rows": 4, "columns": 8, "m": 8,
        "activation_contract": "W8A8",
        "recipe": copy.deepcopy(formats[FAMILY]["allowable_rungs"]["wire"]),
    }
    assert good_owner.allows(1024, scope=valid_scope)
    bad_req = copy.deepcopy(valid_scope)
    bad_req["recipe"]["seed"] = False
    assert good_owner.refusal(1024, scope=bad_req) == "unmeasured_recipe_scope"
    bad_row = copy.deepcopy(step1_table)
    bad_row["rungs"][0]["measurements"][0]["geometry"]["recipe"]["seed"] = False
    with pytest.raises(reader.RungAllowabilityError, match="recipe"):
        _load_t4(tmp_path, bad_row, formats[FAMILY])
    # Pending v3 governed window rung with measured cells still validates quality.scope.recipe.
    bad_pending_q = copy.deepcopy(step1_table)
    bad_pending_q["rungs"][0]["measurement_status"] = "pending"
    bad_pending_q["rungs"][0]["quality"].update(
        measurement_status="measured",
        scope={
            "owner": "tessera.export.encode_linear", "format": FAMILY, "grid": "E4M3",
            "rung": 1024, "arity": 1, "kernel_kinds": ["dense", "routed"],
            "recipe": dict(formats[FAMILY]["allowable_rungs"]["wire"], seed=False),
        },
    )
    with pytest.raises(reader.RungAllowabilityError, match="quality.scope.recipe"):
        _load_t4(tmp_path, bad_pending_q, formats[FAMILY])
    # Empty governed T8 table (0 perf cells) still validates measured quality.scope.recipe.
    empty_q = copy.deepcopy(bad_pending_q)
    empty_q["rungs"][0]["measurements"] = []
    empty_q["geometry_classes"] = []
    with pytest.raises(reader.RungAllowabilityError, match="quality.scope.recipe"):
        _load_t4(tmp_path, empty_q, formats[FAMILY])
    empty_q_valid = copy.deepcopy(empty_q)
    empty_q_valid["rungs"][0]["quality"]["scope"]["recipe"] = copy.deepcopy(
        formats[FAMILY]["allowable_rungs"]["wire"]
    )
    assert _load_t4(tmp_path, empty_q_valid, formats[FAMILY]).format == FAMILY
    empty_q_no_recipe = copy.deepcopy(empty_q_valid)
    del empty_q_no_recipe["rungs"][0]["quality"]["scope"]["recipe"]
    with pytest.raises(reader.RungAllowabilityError, match="quality.scope.recipe is required"):
        _load_t4(tmp_path, empty_q_no_recipe, formats[FAMILY])
    empty_q_no_scope = copy.deepcopy(empty_q_valid)
    del empty_q_no_scope["rungs"][0]["quality"]["scope"]
    with pytest.raises(reader.RungAllowabilityError, match="quality.scope.recipe is required"):
        _load_t4(tmp_path, empty_q_no_scope, formats[FAMILY])
    # Two-class inherited timing: SPILLS=0 donors [896,897] (12 us) must not answer SPILLS=False at R900.
    timing = json.loads((T4_FIXTURE.parent / "v3-timing.json").read_text())
    timing["scope"]["rung_max"] = 900
    a, b, pend = timing["rungs"]
    p, q = copy.deepcopy(a), copy.deepcopy(b)
    p["rung"], q["rung"], pend["rung"] = 898, 899, 900
    timing["rungs"] = [a, b, p, q, pend]
    for row, flag in ((a, 0), (b, 0), (p, False), (q, False)):
        for m in row["measurements"]:
            m["geometry"]["register_pressure"]["SPILLS"] = flag
            if flag is False:
                m["kernel_time_us"] *= 3
                m["pass_times_us"] = [t * 3 for t in m["pass_times_us"]]
    timing["geometry_classes"] = producer.measured_geometry_classes(timing)
    timing_dir = tmp_path / "two_class_timing"
    timing_dir.mkdir()
    t_idx = {
        "schema": "fleet.rung_allowability.index.v2",
        "formats": {FAMILY: {"kernel_builds": {timing["kernel_build"]["id"]: {
            "current_version": 1, "versions": {"1": {
                "path": "table.json", "table_schema": timing["schema"],
                "table_status": timing["table_status"],
            }}}}}},
    }
    (timing_dir / "index.json").write_text(json.dumps(t_idx))
    t_owner = _load_t4(timing_dir, timing, formats[FAMILY])
    dense_classes = [g["identity"] for g in timing["geometry_classes"] if g["identity"]["kernel_kind"] == "dense"]
    cls_int = next(c for c in dense_classes if type(c["register_pressure"]["SPILLS"]) is int)
    cls_bool = next(c for c in dense_classes if c["register_pressure"]["SPILLS"] is False)
    res_int = t_owner.canonical_time(900, class_identity=cls_int)
    assert (res_int["status"], res_int["kernel_time_us"], res_int["anchors"]) == ("inherited", 12.0, [896, 897])
    res_bool = t_owner.canonical_time(900, class_identity=cls_bool)
    assert res_bool["status"] == "wait" and res_bool["reason"] == "different_geometry_class"


def test_canonical_time_cache_order_and_admission_rung_types(tmp_path, formats):
    # canonical_time must return the same result regardless of list vs tuple order on fresh tables.
    base_timing = json.loads((T4_FIXTURE.parent / "v3-timing.json").read_text())
    t_dir = tmp_path / "cache_order"
    t_dir.mkdir()
    t_idx = {
        "schema": "fleet.rung_allowability.index.v2",
        "formats": {FAMILY: {"kernel_builds": {base_timing["kernel_build"]["id"]: {
            "current_version": 1, "versions": {"1": {
                "path": "table.json", "table_schema": base_timing["schema"],
                "table_status": base_timing["table_status"],
            }}}}}},
    }
    (t_dir / "index.json").write_text(json.dumps(t_idx))
    base_owner = _load_t4(t_dir, base_timing, formats[FAMILY])
    meas_896 = next(
        m for m in base_timing["rungs"][0]["measurements"] if m["cell_id"] == "dense:c0:M8"
    )
    plain = base_owner.class_identity(896, meas_896)
    tup = copy.deepcopy(plain)
    tup["shape"] = tuple(tup["shape"])
    for rung, expected_status, expected_us in ((896, "measured", 10.0), (898, "inherited", 12.0)):
        for cell_id in (None, "dense:c0:M8"):
            for order in ((plain, tup), (tup, plain)):
                fresh = _load_t4(t_dir, copy.deepcopy(base_timing), formats[FAMILY])
                r1 = fresh.canonical_time(rung, cell_id=cell_id, class_identity=order[0])
                r2 = fresh.canonical_time(rung, cell_id=cell_id, class_identity=order[1])
                assert r1["status"] == r2["status"] == expected_status
                us1 = r1["measurement"]["kernel_time_us"] if expected_status == "measured" else r1["kernel_time_us"]
                us2 = r2["measurement"]["kernel_time_us"] if expected_status == "measured" else r2["kernel_time_us"]
                assert us1 == us2 == expected_us
    # Non-JSON, non-finite, non-string-key, or surrogate class_identity and bad cell_id refuse.
    for bad_cls in (
        {1: "x"}, {"x": float("nan")}, {"x": float("inf")}, {"x": object()},
        {"\ud800": "x"}, {"x": "\ud800"}, {"x": "\ud835\udec2"},
    ):
        with pytest.raises(reader.RungAllowabilityError):
            base_owner.canonical_time(896, cell_id="dense:c0:M8", class_identity=bad_cls)
    for bad_cid in (123, "\ud800"):
        with pytest.raises(reader.RungAllowabilityError):
            base_owner.canonical_time(896, cell_id=bad_cid)
    for bad_recipe in ({"plane": "\ud835\udec2"}, {"\ud800": 1}):
        with pytest.raises(reader.RungAllowabilityError, match="surrogate"):
            base_owner.refusal(896, scope={"recipe": bad_recipe})
    # Cyclic containers and huge integers must raise RungAllowabilityError (not RecursionError/bare ValueError).
    cyclic_dict: dict[str, object] = {}
    cyclic_dict["self"] = cyclic_dict
    cyclic_list: list[object] = []
    cyclic_list.append(cyclic_list)
    huge_int = {"seed": 10 ** 4500}
    for malformed in (cyclic_dict, {"items": cyclic_list}, huge_int):
        with pytest.raises(reader.RungAllowabilityError, match="JSON-serialisable"):
            base_owner.refusal(896, scope={"recipe": malformed})
        with pytest.raises(reader.RungAllowabilityError, match="JSON-serialisable"):
            base_owner.canonical_time(896, cell_id="dense:c0:M8", class_identity=malformed)
    # Non-cyclic shared sub-objects remain valid JSON-compatible structures.
    shared = [4, 8]
    dag_cls = dict(plain, shape=shared)
    dag_cls["shared_alias"] = shared
    assert base_owner.canonical_time(896, cell_id="dense:c0:M8", class_identity=dag_cls)["status"] == "wait"
    # Surrogate pair vs non-BMP Unicode scalar must never alias in canonical_time cache (either order).
    from tessera import rung_allowability as producer
    u_timing = copy.deepcopy(base_timing)
    for row in u_timing["rungs"]:
        for m in row["measurements"]:
            m["evidence"]["epilogue"] = "variant-\U0001d6c2"
    u_timing["geometry_classes"] = producer.measured_geometry_classes(u_timing)
    u_owner0 = _load_t4(t_dir, u_timing, formats[FAMILY])
    u_meas = next(m for m in u_timing["rungs"][0]["measurements"] if m["cell_id"] == "dense:c0:M8")
    scalar = u_owner0.class_identity(896, u_meas)
    pair = dict(scalar, epilogue="variant-\ud835\udec2")
    assert scalar != pair and json.dumps(scalar, sort_keys=True) == json.dumps(pair, sort_keys=True)
    for rung, expected_status, expected_us in ((896, "measured", 10.0), (898, "inherited", 12.0)):
        for first_is_scalar in (True, False):
            fresh = _load_t4(t_dir, copy.deepcopy(u_timing), formats[FAMILY])
            if first_is_scalar:
                res = fresh.canonical_time(rung, class_identity=scalar)
                assert res["status"] == expected_status
                got_us = res["measurement"]["kernel_time_us"] if expected_status == "measured" else res["kernel_time_us"]
                assert got_us == expected_us
                with pytest.raises(reader.RungAllowabilityError, match="surrogate"):
                    fresh.canonical_time(rung, class_identity=pair)
            else:
                with pytest.raises(reader.RungAllowabilityError, match="surrogate"):
                    fresh.canonical_time(rung, class_identity=pair)
                res = fresh.canonical_time(rung, class_identity=scalar)
                assert res["status"] == expected_status
                got_us = res["measurement"]["kernel_time_us"] if expected_status == "measured" else res["kernel_time_us"]
                assert got_us == expected_us
    # refusal/allows reject float, bool, zero, and negative rungs regardless of call order.
    for order in ((896, 896.0), (896.0, 896)):
        fresh = _load_t4(t_dir, copy.deepcopy(base_timing), formats[FAMILY])
        for candidate in order:
            if type(candidate) is int:
                assert fresh.allows(candidate) is True
                assert fresh.refusal(candidate) == ""
            else:
                with pytest.raises(reader.RungAllowabilityError, match="positive integer rung"):
                    fresh.allows(candidate)
                with pytest.raises(reader.RungAllowabilityError, match="positive integer rung"):
                    fresh.refusal(candidate)
    for bad_rung in (True, False, 0, -1, "896"):
        with pytest.raises(reader.RungAllowabilityError, match="positive integer rung"):
            base_owner.allows(bad_rung)
