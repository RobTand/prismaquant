"""The GLM MTP layer's rungs are chosen under a byte sub-budget (PQ #1346, M6 of #1271).

Layer 45 is priced on its own objective, the MTP head's self-KL, in a table
that the body's join refuses. The allocator's MTP path reads that table,
builds one rung per uniform group (the routed stack, the shared expert), and
hands the menu to the canon selector, ``mtp_rung_selection.select_rung``, with
the declared sub-budget as its memory gate. With no served acceptance points
the selector is degenerate and returns the lowest-E rung within the budget.

Rows here are synthetic but complete joint-AURA entries; these tests make no
serving-quality claim.
"""
from __future__ import annotations
import json
import pickle

import pytest

from prismaquant import joint_aura_rows

torch = pytest.importorskip("torch")

from prismaquant import format_registry as fr  # noqa: E402
from prismaquant import joint_aura as joint  # noqa: E402
from prismaquant import mtp_rung_selection as canon  # noqa: E402
from prismaquant.streamed_model_identity import STREAMED_MODEL_IDENTITY_SCHEMA  # noqa: E402
from prismaquant.glm_mtp import mtp_objective_identity, with_mtp_objective  # noqa: E402
from _rung_publication import FAMILY, _load, allowability_cli_args, publication  # noqa: E402

PREFIX = "model.language_model.layers.45.mlp."
ROUTED = tuple(f"{PREFIX}experts.{e}.{p}" for e in range(2) for p in ("gate_proj", "up_proj", "down_proj"))
SHARED = tuple(f"{PREFIX}shared_experts.{p}" for p in ("gate_proj", "up_proj", "down_proj"))
R1024, R832, E4M3_SHARED = "TESSERA_E4M3_K1_R1024", "TESSERA_E4M3_K1_R832", "TESSERA_E4M3_K1_R1024"
PARAMS = 64 * 128
WIRE_BYTES = {R1024: 4 * PARAMS // 8 + 16, R832: 13 * PARAMS // 32 + 16}


def _allocator_attestation_fixture(monkeypatch):
    """Control native attestation; real publication refusal still composes."""
    from dataclasses import replace
    from prismaquant import tessera_menu as menu

    original = menu.route_admission

    def admission(name, **scope):
        return replace(original(name, **scope),
                       route_status="unattested" if name == R832 else "backed",
                       source="synthetic_mtp_attestation")

    monkeypatch.setattr(menu, "route_admission", admission)
    monkeypatch.setattr(fr, "format_is_producer_eligible", lambda name, **_: name != R832)


def _probe(*, objective=True, seed_base=7000):
    source_content = {
        "config": {"fixture": "mtp selection"},
        "weight_map": {"fixture.weight": "fixture.safetensors"},
        "shards": [{"path": "/fixture/fixture.safetensors", "size": 1, "sha256": "a" * 64}],
    }
    source_model = {
        "schema": STREAMED_MODEL_IDENTITY_SCHEMA, "source": "synthetic",
        "resolved_commit": None, **source_content,
        "content_sha256": joint_aura_rows.joint_identity_sha256(source_content),
    }
    probe = {
        "schema": "prismaquant.joint_aura.probes.v2", "seed_base": seed_base,
        "n_probes": 4, "calibration_sha256": "c" * 64,
        "producer_source_sha256": "d" * 64, "source_model": source_model,
        "distribution": "rademacher", "normalization": "global_kl_fisher",
        "temperature": 1.0, "arithmetic": joint.arithmetic_identity(torch.float32),
    }
    if objective:
        probe = with_mtp_objective(probe, mtp_objective_identity(mtp_layer=45, sequence_length=512,
                                                                 n_sequences=512))
    return probe


def _row(name, fmt, signed, probe):
    operator = {
        "schema": "prismaquant.joint_aura.operator.v2", "qname": name,
        "format": fmt, "probe_identity_sha256": joint_aura_rows.joint_identity_sha256(probe),
        "source_weight": {"content_sha256": joint_aura_rows.joint_identity_sha256({"source": name}),
                          "shape": [64, 128], "dtype": "torch.bfloat16", "logical_bytes": 2 * PARAMS},
        "rendered_weight": {"content_sha256": joint_aura_rows.joint_identity_sha256({"render": name, "format": fmt}),
                            "shape": [64, 128], "dtype": "torch.float32", "logical_bytes": 4 * PARAMS},
        "activation": joint.activation_identity(fr.get_format("FP8_E4M3"), {}, name),
        "arithmetic": probe["arithmetic"],
    }
    return joint_aura_rows.make_joint_aura_entry(
        operator_identity=operator, probe_identity=probe,
        signed_components=[dict(weight=float(x), activation=0.0, mixed=0.0, total=float(x))
                           for x in signed])


def _payload(*, probe=None, drop=None):
    """Routed rows at two rates, shared rows at one Tessera rate; BF16 source."""
    probe = probe or _probe()
    costs, wire = {}, {}
    for name in ROUTED:
        costs[name] = {R1024: _row(name, R1024, [0.010, 0.012, 0.011, 0.009], probe),
                       R832: _row(name, R832, [0.030, 0.028, 0.031, 0.029], probe)}
        wire[name] = WIRE_BYTES.copy()
    for name in SHARED:
        costs[name] = {E4M3_SHARED: _row(name, E4M3_SHARED, [0.020, 0.021, 0.019, 0.020], probe)}
        wire[name] = {E4M3_SHARED: WIRE_BYTES[E4M3_SHARED]}
    if drop is not None:
        name, fmt = drop
        del costs[name][fmt]
        del wire[name][fmt]
    return {
        "schema": "prismaquant.glm_mtp_cost.v1",
        "mtp_layer": 45,
        "groups": {"routed": list(ROUTED), "shared": list(SHARED)},
        "params": {name: PARAMS for name in ROUTED + SHARED},
        "source_dtype": {name: "bfloat16" for name in ROUTED + SHARED},
        "costs": costs,
        "wire_bytes": wire,
    }


def _bytes(fmt_routed, fmt_shared):
    shared = 2 * PARAMS if fmt_shared == "BF16" else WIRE_BYTES[fmt_shared]
    return len(ROUTED) * WIRE_BYTES[fmt_routed] + len(SHARED) * shared


# A cost side that varies (about 5% of the cycle across the menu), so the
# degenerate branch is reached only for want of acceptance data.
CONSTANTS = {"t_ms": 40.0, "d0_ms": 6.0, "c_ms_per_bit": 0.2, "source": "fixture"}


def test_mtp_menu_uses_the_same_measured_rung_input(publication, monkeypatch):
    from prismaquant.glm_mtp_selection import select_mtp_rungs
    table = _load(publication)
    monkeypatch.setenv("PRISMAQUANT_TESSERA_MENU", "research")
    unit = ROUTED[0]
    names = [f"{FAMILY}_R{rate}" for rate in (1024, 1025, 1026, 1027)]
    payload = {"schema": "prismaquant.glm_mtp_cost.v1", "mtp_layer": 45,
        "groups": {"g": [unit]}, "params": {unit: PARAMS}, "source_dtype": {unit: "bfloat16"},
        "costs": {unit: {name: _row(unit, name, [1.0] * 4, _probe()) for name in names}},
        "wire_bytes": {unit: dict.fromkeys(names, 500)}}
    selected = select_mtp_rungs(payload, byte_budget=501, constants=CONSTANTS, formats=names,
        rung_allowability={FAMILY: table}, eligible=lambda _unit, _rung: True)
    assert selected["assignment"] == {unit: names[0]}
    assert selected["unattested_rungs"] == dict.fromkeys(names[1:], 1)


def test_group_product_menu_sums_rows_per_uniform_group():
    rows = {"a": {"X": (1.0, 10), "Y": (3.0, 4)}, "b": {"X": (2.0, 10), "Y": (5.0, 4)},
            "c": {"P": (0.5, 8)}}
    menu, incomplete = canon.group_product_menu({"g": ("a", "b"), "h": ("c",)}, rows,
                                                params={"a": 8, "b": 8, "c": 8})
    by_name = {r.name: r for r in menu}
    assert set(by_name) == {"g=X|h=P", "g=Y|h=P"}
    assert by_name["g=X|h=P"].E == pytest.approx(3.5)
    assert by_name["g=X|h=P"].resident_bytes == 28
    assert by_name["g=X|h=P"].bits == pytest.approx(8 * 28 / 24)
    assert by_name["g=Y|h=P"].E == pytest.approx(8.5)
    assert incomplete == {}


def test_a_rung_one_unit_lacks_is_not_offered_to_its_group():
    rows = {"a": {"X": (1.0, 10), "Y": (3.0, 4)}, "b": {"X": (2.0, 10)}}
    menu, incomplete = canon.group_product_menu({"g": ("a", "b")}, rows, params={"a": 8, "b": 8})
    assert [r.name for r in menu] == ["g=X"]
    assert incomplete == {"g": {"Y": ["b"]}}


def test_lowest_E_within_the_sub_budget_without_acceptance_points():
    from prismaquant.glm_mtp_selection import select_mtp_rungs

    full = _bytes(R1024, "BF16")
    result = select_mtp_rungs(_payload(), byte_budget=full, constants=CONSTANTS)
    assert result["rung"] == f"routed={R1024}|shared=BF16"
    assert result["resident_bytes"] == full
    assert result["selection"]["regime"] == "degenerate"
    assert result["selection"]["degenerate_reason"] == "insufficient_acceptance_data"
    assert {result["assignment"][n] for n in ROUTED} == {R1024}
    assert {result["assignment"][n] for n in SHARED} == {"BF16"}

    tight = _bytes(R1024, E4M3_SHARED)
    result = select_mtp_rungs(_payload(), byte_budget=tight, constants=CONSTANTS)
    assert result["rung"] == f"routed={R1024}|shared={E4M3_SHARED}"

    tighter = _bytes(R832, E4M3_SHARED)
    result = select_mtp_rungs(_payload(), byte_budget=tighter, constants=CONSTANTS)
    assert result["rung"] == f"routed={R832}|shared={E4M3_SHARED}"
    with pytest.raises(ValueError, match="no rung fits"):
        select_mtp_rungs(_payload(), byte_budget=tighter - 1, constants=CONSTANTS)


def test_fixed_group_formats_intersect_the_priced_eligible_menu():
    from prismaquant.glm_mtp_selection import select_mtp_rungs

    payload = _payload()
    bf16_wire = "TESSERA_BF16_K1_R1024"
    for name in ROUTED:
        payload["costs"][name][bf16_wire] = _row(
            name, bf16_wire, [0.040, 0.041, 0.039, 0.040],
            payload["costs"][name][R1024]["probe_identity"])
        payload["wire_bytes"][name][bf16_wire] = payload["wire_bytes"][name][R1024]
    budget = _bytes(R1024, "BF16")
    default = select_mtp_rungs(payload, byte_budget=budget, constants=CONSTANTS)
    assert default["rung_by_group"]["routed"] == R1024

    fixed = {"routed": bf16_wire, "shared": "BF16"}
    selected = select_mtp_rungs(payload, byte_budget=budget, constants=CONSTANTS,
                                fixed_formats=fixed)
    assert selected["rung_by_group"] == fixed
    assert selected["fixed_formats"] == fixed
    assert selected["E"] > default["E"]
    assert all(selected["assignment"][name] == "BF16" for name in SHARED)
    with pytest.raises(ValueError, match="unknown groups"):
        select_mtp_rungs(payload, byte_budget=budget, constants=CONSTANTS,
                         fixed_formats={"other": bf16_wire})
    with pytest.raises(ValueError, match="missing or ineligible"):
        select_mtp_rungs(payload, byte_budget=budget, constants=CONSTANTS,
                         fixed_formats={"routed": "TESSERA_E2M1_K2_R896"})
    with pytest.raises(ValueError, match="missing or ineligible"):
        select_mtp_rungs(payload, byte_budget=budget, constants=CONSTANTS,
                         fixed_formats=fixed, eligible=lambda _unit, rung: rung != bf16_wire)
    with pytest.raises(ValueError, match="no rung fits"):
        select_mtp_rungs(payload, byte_budget=budget - 1, constants=CONSTANTS,
                         fixed_formats=fixed)


def test_bf16_is_offered_only_for_a_bf16_source():
    from prismaquant.glm_mtp_selection import select_mtp_rungs

    payload = _payload()
    payload["source_dtype"][SHARED[0]] = "float8_e4m3fn"
    result = select_mtp_rungs(payload, byte_budget=10**12, constants=CONSTANTS)
    assert all("shared=BF16" not in row["name"] for row in result["selection"]["menu"])


def test_a_body_probe_identity_is_refused():
    from prismaquant.glm_mtp_selection import select_mtp_rungs

    with pytest.raises(ValueError, match="MTP objective"):
        select_mtp_rungs(_payload(probe=_probe(objective=False)), byte_budget=10**12,
                         constants=CONSTANTS)


@pytest.mark.parametrize("payload_schema", ["prismaquant.glm_mtp_cost.v1", None],
                         ids=["mtp-envelope", "generic-envelope"])
def test_body_admission_refuses_mtp_objective_with_body_provenance(payload_schema):
    """A homogeneous MTP table cannot become body pricing by relabelling it."""
    from prismaquant.cost_currency import CostCurrencyError, require_run_currency
    from prismaquant.glm_mtp import MTP_OBJECTIVE_SCHEMA
    from prismaquant.joint_aura_rows import JOINT_AURA_COST_CURRENCY

    provenance = {"cost_mode": "aura", "joint_activation": True,
                  "cost_currency": JOINT_AURA_COST_CURRENCY}
    payload = _payload()
    body = _payload(probe=_probe(objective=False))
    for table in (payload, body):
        table["provenance"] = dict(provenance)
        if payload_schema is None:
            table.pop("schema")
        else:
            table["schema"] = payload_schema

    # Same envelope, layer, formats and provenance: only the probe objective
    # differs. Rejecting an MTP envelope or layer number is not the rule.
    assert require_run_currency(body)["joint_aura_rows"] == sum(
        map(len, body["costs"].values()))
    identities = set()
    for rows in payload["costs"].values():
        for row in rows.values():
            assert joint_aura_rows.validate_joint_aura_entry(row)
            assert row["probe_identity"]["objective"]["schema"] == MTP_OBJECTIVE_SCHEMA
            identities.add(row["probe_identity_sha256"])
    assert len(identities) == 1  # No mixed-identity wall can satisfy this refusal.

    with pytest.raises(CostCurrencyError):
        require_run_currency(payload)


def test_mixed_probe_identities_are_refused():
    from prismaquant.glm_mtp_selection import select_mtp_rungs

    payload = _payload()
    other = _payload(probe=_probe(seed_base=7100))
    payload["costs"][ROUTED[0]][R1024] = other["costs"][ROUTED[0]][R1024]
    with pytest.raises(ValueError, match="one probe identity"):
        select_mtp_rungs(payload, byte_budget=10**12, constants=CONSTANTS)


def test_a_group_rung_missing_for_one_unit_is_recorded_and_not_offered():
    from prismaquant.glm_mtp_selection import select_mtp_rungs

    result = select_mtp_rungs(_payload(drop=(ROUTED[3], R832)), byte_budget=10**12,
                              constants=CONSTANTS)
    assert all(f"routed={R832}" not in row["name"] for row in result["selection"]["menu"])
    assert result["incomplete_rungs"] == {"routed": {R832: [ROUTED[3]]}}


def test_an_unattested_rung_is_left_off_the_menu_and_recorded():
    from prismaquant.glm_mtp_selection import select_mtp_rungs

    def eligible(unit, rung):
        return not (rung == R1024 and unit in ROUTED)

    result = select_mtp_rungs(_payload(), byte_budget=_bytes(R1024, "BF16"), constants=CONSTANTS,
                              eligible=eligible)
    assert result["rung"] == f"routed={R832}|shared=BF16"
    assert result["unattested_rungs"] == {R1024: len(ROUTED)}
    assert all(f"routed={R1024}" not in row["name"] for row in result["selection"]["menu"])


def _write_payload(tmp_path, payload):
    path = tmp_path / "mtp-cost.pkl"
    path.write_bytes(pickle.dumps(payload))
    constants = tmp_path / "serve-constants.json"
    constants.write_text(json.dumps(CONSTANTS))
    return path, constants


def test_allocator_stamps_the_mtp_selection_outside_body_bpp(tmp_path, monkeypatch, publication):
    from tests.test_allocator_output_pin_1304 import _stock_inputs

    from prismaquant import allocator

    _allocator_attestation_fixture(monkeypatch)
    argv = [*_stock_inputs(tmp_path), *allowability_cli_args(publication)]
    allocator.main(argv)
    body = json.loads((tmp_path / "layer_config.json").read_text())

    payload, constants = _write_payload(tmp_path, _payload())
    budget = _bytes(R1024, "BF16")
    out = tmp_path / "with-mtp.json"
    argv = [*argv[:argv.index("--layer-config")], "--layer-config", str(out),
            *argv[argv.index("--layer-config") + 2:],
            "--mtp-joint-cost", str(payload), "--mtp-byte-budget", str(budget),
            "--mtp-serve-constants", str(constants)]
    allocator.main(argv)
    got = json.loads(out.read_text())

    meta_key = allocator.LAYER_CONFIG_META_KEY
    record = got[meta_key]["mtp_selection"]
    assert record["rung"] == f"routed={R1024}|shared=BF16"
    assert record["byte_budget"] == budget
    assert record["resident_bytes"] == budget
    assert record["objective"] == "mtp_head_self_kl"
    assert record["unattested_rungs"] == {R832: len(ROUTED)}
    for name in ROUTED:
        assert got[name] == fr.get_format(R1024).autoround_config()
    for name in SHARED:
        assert got[name] == fr.get_format("BF16").autoround_config()
    body_names = {k for k in body if k != meta_key}
    assert body_names == {k for k in got if k != meta_key} - set(ROUTED) - set(SHARED)
    for field in ("assignment_payload_bits_total", "achieved_bits"):
        if field in body[meta_key]:
            assert got[meta_key][field] == body[meta_key][field]


@pytest.mark.parametrize("mtp_tp", [None, 1, 2])
def test_allocator_resolves_one_tp_world_for_body_and_mtp(tmp_path, monkeypatch, publication, mtp_tp):
    from prismaquant import allocator, glm_mtp_selection
    from tests.test_allocator_output_pin_1304 import _stock_inputs

    _allocator_attestation_fixture(monkeypatch)
    argv = [*_stock_inputs(tmp_path), *allowability_cli_args(publication)]
    cost_path = tmp_path / "cost.pkl"
    costs = pickle.loads(cost_path.read_bytes())
    costs["provenance"] = {"tp_degree": 2}
    cost_path.write_bytes(pickle.dumps(costs))
    payload, constants = _write_payload(tmp_path, _payload())
    argv += ["--mtp-joint-cost", str(payload), "--mtp-serve-constants", str(constants),
             "--mtp-byte-budget", str(_bytes(R1024, "BF16"))]
    if mtp_tp is not None:
        argv += ["--mtp-tensor-parallel", str(mtp_tp)]
    output = tmp_path / "layer_config.json"
    if mtp_tp == 1:
        with pytest.raises(ValueError, match="conflicting.*TP degrees"):
            allocator.main(argv)
        assert not output.exists()
        return

    select = glm_mtp_selection.select_mtp_rungs

    def observe(*args, **kwargs):
        assert kwargs["allowability_tensor_parallel"] == 2
        return select(*args, **kwargs)

    monkeypatch.setattr(glm_mtp_selection, "select_mtp_rungs", observe)
    allocator.main(argv)
    assert json.loads(output.read_text())["__prismaquant__"]["mtp_selection"]["rung"] == f"routed={R1024}|shared=BF16"


def test_allocator_refuses_an_mtp_name_the_body_assigned(tmp_path):
    from tests.test_allocator_output_pin_1304 import _stock_inputs

    from prismaquant import allocator

    argv = _stock_inputs(tmp_path)
    payload = _payload()
    clash = "model.layers.0.mlp.down_proj"
    payload["groups"]["shared"] = [*payload["groups"]["shared"], clash]
    payload["params"][clash] = PARAMS
    payload["source_dtype"][clash] = "bfloat16"
    probe = payload["costs"][SHARED[0]][E4M3_SHARED]["probe_identity"]
    payload["costs"][clash] = {E4M3_SHARED: _row(clash, E4M3_SHARED, [0.02, 0.02, 0.02, 0.02], probe)}
    payload["wire_bytes"][clash] = dict(payload["wire_bytes"][SHARED[0]])
    path, constants = _write_payload(tmp_path, payload)
    with pytest.raises(SystemExit, match="MTP"):
        allocator.main([*argv, "--mtp-joint-cost", str(path), "--mtp-byte-budget", str(10**12),
                        "--mtp-serve-constants", str(constants)])


# PQ #1409: one quantum prices one Tessera rate, so a layer whose attested
# rungs sit at two rates is priced by two runs. They merge into one payload.

def _part(payload, rungs, *, probe_sha=None):
    part = dict(payload)
    part["costs"] = {unit: {r: row for r, row in rows.items() if r in rungs}
                     for unit, rows in payload["costs"].items()}
    part["wire_bytes"] = {unit: {r: b for r, b in rows.items() if r in rungs}
                          for unit, rows in payload["wire_bytes"].items()}
    digest = probe_sha or next(row["probe_identity_sha256"] for rows in payload["costs"].values()
                               for row in rows.values())
    part["provenance"] = {"probe_identity_sha256": digest, "rungs": sorted(rungs)}
    return part


def test_merged_parts_select_what_the_whole_payload_selects():
    from prismaquant.glm_mtp_selection import MERGE_SCHEMA, merge_mtp_costs, select_mtp_rungs

    whole = _payload()
    merged = merge_mtp_costs([_part(whole, {R1024}), _part(whole, {R832})],
                             sources=[{"path": "a.pkl"}, {"path": "b.pkl"}])
    assert merged["costs"] == whole["costs"]
    assert merged["wire_bytes"] == whole["wire_bytes"]
    assert merged["provenance"]["schema"] == MERGE_SCHEMA
    assert [p["source"]["path"] for p in merged["provenance"]["parts"]] == ["a.pkl", "b.pkl"]
    assert merged["provenance"]["parts"][1]["rungs"] == [R832]

    def eligible(unit, rung):
        return not (rung == R1024 and unit in ROUTED)

    for budget in (_bytes(R1024, "BF16"), _bytes(R832, E4M3_SHARED)):
        for gate in (None, eligible):
            got = select_mtp_rungs(merged, byte_budget=budget, constants=CONSTANTS, eligible=gate)
            want = select_mtp_rungs(whole, byte_budget=budget, constants=CONSTANTS, eligible=gate)
            assert got == want


def test_the_merged_payload_loads_as_a_cost_file(tmp_path):
    from prismaquant.glm_mtp_selection import load_mtp_cost, merge_mtp_costs

    whole = _payload()
    path = tmp_path / "merged.pkl"
    path.write_bytes(pickle.dumps(merge_mtp_costs([_part(whole, {R1024}), _part(whole, {R832})])))
    assert load_mtp_cost(path).payload["costs"] == whole["costs"]


@pytest.mark.parametrize("field", ["mtp_layer", "groups", "params", "source_dtype"])
def test_parts_that_describe_different_layers_are_refused(field):
    from prismaquant.glm_mtp_selection import merge_mtp_costs

    whole = _payload()
    other = _part(whole, {R832})
    other[field] = {"mtp_layer": 46, "groups": {"routed": list(ROUTED)},
                    "params": {**whole["params"], ROUTED[0]: PARAMS + 1},
                    "source_dtype": {**whole["source_dtype"], ROUTED[0]: "float32"}}[field]
    with pytest.raises(ValueError, match=repr(field)):
        merge_mtp_costs([_part(whole, {R1024}), other])


def test_parts_on_different_probes_are_refused():
    from prismaquant.glm_mtp_selection import merge_mtp_costs

    whole = _payload()
    with pytest.raises(ValueError, match="one probe identity"):
        merge_mtp_costs([_part(whole, {R1024}), _part(whole, {R832}, probe_sha="e" * 64)])
    unnamed = _part(whole, {R832})
    del unnamed["provenance"]
    with pytest.raises(ValueError, match="one probe identity"):
        merge_mtp_costs([_part(whole, {R1024}), unnamed])


def test_a_rung_priced_twice_is_refused():
    from prismaquant.glm_mtp_selection import merge_mtp_costs

    whole = _payload()
    with pytest.raises(ValueError, match="more than one part"):
        merge_mtp_costs([_part(whole, {R1024, R832}), _part(whole, {R832})])


def test_parts_over_different_units_are_refused():
    from prismaquant.glm_mtp_selection import merge_mtp_costs

    whole = _payload()
    short = _part(whole, {R832})
    del short["costs"][ROUTED[0]]
    with pytest.raises(ValueError, match="different unit set"):
        merge_mtp_costs([_part(whole, {R1024}), short])


def test_a_single_part_is_not_a_merge():
    from prismaquant.glm_mtp_selection import merge_mtp_costs

    with pytest.raises(ValueError, match="at least two"):
        merge_mtp_costs([_part(_payload(), {R1024})])


def test_shared_probe_is_released_as_plain_data_after_mtp_selection():
    from prismaquant.glm_mtp_selection import _mtp_probe, select_mtp_rungs

    payload = _payload()
    assert len({id(row["probe_identity"]) for rows in payload["costs"].values()
                for row in rows.values()}) == 1
    _digest, probe = _mtp_probe(payload)
    assert type(probe) is dict
    select_mtp_rungs(payload, byte_budget=10**12, constants=CONSTANTS)
    assert {type(row["probe_identity"]) for rows in payload["costs"].values()
            for row in rows.values()} == {dict}


def test_invalid_second_source_probe_refuses_and_releases_first():
    from prismaquant.glm_mtp_selection import select_mtp_rungs

    payload = _payload()
    bad_probe = _probe()
    bad_row = _row(ROUTED[-1], R832, [0.03] * 4, bad_probe)
    bad_probe["source_model"]["content_sha256"] = "f" * 64
    bad_row["probe_identity_sha256"] = joint_aura_rows.joint_identity_sha256(bad_probe)
    bad_row["joint_operator_identity"]["probe_identity_sha256"] = bad_row[
        "probe_identity_sha256"]
    bad_row["joint_operator_identity_sha256"] = joint_aura_rows.joint_identity_sha256(
        bad_row["joint_operator_identity"])
    payload["costs"][ROUTED[-1]][R832] = bad_row
    with pytest.raises(RuntimeError, match="content_sha256"):
        select_mtp_rungs(payload, byte_budget=10**12, constants=CONSTANTS)
    assert {type(row["probe_identity"]) for rows in payload["costs"].values()
            for row in rows.values()} == {dict}
