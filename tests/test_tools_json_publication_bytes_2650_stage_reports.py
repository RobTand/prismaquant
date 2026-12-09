"""The stage report tools publish the same JSON bytes through bound profiles.

The literals come from the unedited tools. Stubs replace the heavy inputs of
each ``main``, so that the bytes do not depend on paths or times. CPU-only.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from prismaquant import io_spans, tessera_joint_aura as aura
from prismaquant.digests import JsonProfile
from tools import dispatch_stage_a_split as split
from tools import profile_stage_b_head as head
from tools import reselect_mtp_fixed as reselect

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from prismaquant.digests import bytes_sha256hex as sha  # noqa: E402
from tools import build_sensitivity_ablation_assignments as ablation  # noqa: E402
from tools import compare_joint_layer_gate as gate  # noqa: E402
from tools import make_uniform_assignment as uniform  # noqa: E402
from tools import band_serial_handoff_live_pair as pair  # noqa: E402
from tools import staged_exact_read_bench as bench  # noqa: E402

EDGE = {"text": "caf\u00e9 \u2603 \U0001f600", "ints": {10: "ten", 2: "two"}, "nan": float("nan"),
        "inf": float("inf"), "mixed": {"b": [1, 2.5, [], {}], "a": {}}, "nested": [[1, [2]], {"z": {}}]}
STAGE_A = (b'{\n  "inf": Infinity,\n  "ints": {\n    "2": "two",\n    "10": "ten"\n  },\n  "mismatches": 0,\n'
           b'  "mixed": {\n    "a": {},\n    "b": [\n      1,\n      2.5,\n      [],\n      {}\n    ]\n  },\n'
           b'  "nan": NaN,\n  "nested": [\n    [\n      1,\n      [\n        2\n      ]\n    ],\n'
           b'    {\n      "z": {}\n    }\n  ],\n  "text": "caf\\u00e9 \\u2603 \\ud83d\\ude00"\n}\n')
RESELECT = (b'{"E": NaN, "body_sha256": "b1425e8e14afbf5c4ab02bfcafae5fe88eb79dca7389127417f9820481bf56e7", '
            b'"mtp_cost_sha256": "cost-\\u00e9\\u2603", "output": "selected.json", "resident_bytes": 7, '
            b'"rung": "caf\\u00e9 \\u2603", "selected_mtp_wires": 1, "sha256": '
            b'"07bc94012cecce13e8e2abfdaa4cd76718bf7384ad87cc1c47385f01b8d7e471", '
            b'"whole_artifact_budget_bytes": 2, "whole_artifact_payload_bytes": 2, '
            b'"whole_artifact_reserve_bytes": 50}\n')
RESELECT_SHA = "07bc94012cecce13e8e2abfdaa4cd76718bf7384ad87cc1c47385f01b8d7e471"
HEAD = (b'STAGE_B_HEAD_PROFILE {"cpu_s": 0.5, "edge": {"inf": Infinity, "ints": {"2": "two", "10": "ten"}, '
        b'"mixed": {"a": {}, "b": [1, 2.5, [], {}]}, "nan": NaN, "nested": [[1, [2]], {"z": {}}], '
        b'"text": "caf\\u00e9 \\u2603 \\ud83d\\ude00"}, "host": "h\\u00f6st", "layer": 3, '
        b'"loadavg_after": [1.0, 0.5, 0.25], "loadavg_before": [0.5, 0.25, 0.125], '
        b'"local_journal_written": {"bytes": 0, "files": 0}, "marks": {"slice_s": 1}, "mode": "slice", '
        b'"nfs_ops_mnt_shared": {"READ": 5, "_bytes": 4}, "nfs_ops_total": 5, "peak_rss_kib": 5, '
        b'"proc_io": {"read": 15}, "quantum_sha256": '
        b'"35876f8ae64dee705748500171ce65c651a74c0d009c03317411a8769c0202b4", '
        b'"schema": "prismaquant.stage_b_head_profile.v1", "units": 2, "wall_s": 2.5}\n')
BAD_TYPE = "Object of type object is not JSON serializable"
# The second value mixes int and str keys. The sort of the keys refuses it.
BAD = ((object(), BAD_TYPE), ({1: "a", "b": 2}, "'<' not supported between instances of 'str' and 'int'"))


RESULT = {"marks": {"slice_s": 1}, "units": 2, "edge": EDGE}


@pytest.fixture
def spy(monkeypatch):
    calls = []
    real = JsonProfile.text

    def text(self, value):
        calls.append((self.name, value))
        return real(self, value)

    monkeypatch.setattr(JsonProfile, "text", text)
    return calls


def _stage_a(monkeypatch, report):
    monkeypatch.setattr(split, "load_round", lambda round_dir: {})
    monkeypatch.setattr(split, "compare_digests", lambda document, baseline: report)
    return split.main(["compare", "--round-dir", "r", "--baseline", "b"])


def test_stage_a_report_bytes_and_refusal(monkeypatch, capsysbinary):
    assert _stage_a(monkeypatch, {**EDGE, "mismatches": 0}) == 0
    assert capsysbinary.readouterr().out == STAGE_A
    assert _stage_a(monkeypatch, {**EDGE, "mismatches": 3}) == 4
    assert json.loads(capsysbinary.readouterr().out)["mismatches"] == 3
    for value, text in BAD:
        with pytest.raises(TypeError) as bad:
            _stage_a(monkeypatch, {"mismatches": 0, "bad": value})
        assert str(bad.value) == text and bad.value.__cause__ is None
        assert capsysbinary.readouterr().out == b""


def _reselect(tmp_path, monkeypatch, rung="caf\u00e9 \u2603"):
    monkeypatch.chdir(tmp_path)
    body = json.dumps({"__prismaquant__": {
        "target_profile": "tp", "assignment_payload_bits_total": 8.0,
        "tessera_serving_scope": {"target": "T", "by_unit": {}},
        "serving_lane_provenance": {"by_unit": {}, "activation_pricing_branches": {}}}}).encode()
    for name, text in (("body.json", body.decode()), ("fixed.json", "{}"), ("constants.json", "{}")):
        (tmp_path / name).write_text(text)
    record = {"assignment": {}, "resident_bytes": 7, "rung": rung, "E": EDGE["nan"]}
    stubs = {
        "load_mtp_cost": lambda path, expected_sha256: SimpleNamespace(
            payload={"groups": {}, "costs": {}}, sha256="cost-\u00e9\u2603"),
        "detect_profile": lambda model: "profile",
        "load_serving_profile": lambda name: SimpleNamespace(target_platform="sm121"),
        "serving_target_from_args": lambda args, target_platform: object(),
        "_mtp_scope_inputs": lambda *a, **k: ({}, {}),
        "_mtp_rung_attestation": lambda *a: None,
        "select_mtp_rungs": lambda *a, **k: dict(record),
        "allocation_rung_allowability": lambda args: None,
        "whole_artifact_budget_from_assignment_payload": lambda *a, **k: {
            "selection_tensor_payload_bytes": 100},
        "recursive_regular_file_bytes": lambda path: 150,
        "mtp_selection_rebased_bytes": lambda *a, **k: {"mtp_source_bytes": 1, "total_bytes": 2},
        "scope_provenance": lambda target, contexts, *, tp_degree: {"target": "T", "by_unit": {}},
        "selection_serving_lane_provenance": lambda *a, **k: {"by_unit": {}},
        "whole_artifact_budget_stamp": lambda **k: {},
        "backfill_mtp_selection_wires": lambda result, cost: {
            "__prismaquant__": {"mtp_selection": {"mtp_expert_wires": {"w": 1}}}, "t": "caf\u00e9"},
    }
    for name, stub in stubs.items():
        monkeypatch.setattr(reselect, name, stub)
    argv = ["reselect_mtp_fixed.py", "--body-layer-config", "body.json", "--expect-body-sha256",
            hashlib.sha256(body).hexdigest(), "--mtp-joint-cost", "cost.pkl", "--expect-cost-sha256", "0",
            "--mtp-byte-budget", "1", "--whole-artifact-budget-bytes", "2", "--observed-body-export", "e",
            "--new-metadata-allowance-bytes", "0", "--mtp-serve-constants", "constants.json",
            "--fixed-formats", "fixed.json", "--model", "m", "--target-profile", "tp",
            "--output", "selected.json", "--tessera-platform", "sm121", "--tessera-runtime-image", "i@sha256:" + "a" * 64,
            "--tessera-execution-mode", "eager", "--tessera-residency", "resident"]
    monkeypatch.setattr("sys.argv", argv)
    return tmp_path / "selected.json"


def test_reselect_summary_bytes_and_refusal(tmp_path, monkeypatch, capsysbinary):
    output = _reselect(tmp_path, monkeypatch)
    assert reselect.main() == 0
    assert capsysbinary.readouterr().out == RESELECT
    assert hashlib.sha256(output.read_bytes()).hexdigest() == RESELECT_SHA
    other = tmp_path / "other"
    other.mkdir()
    output = _reselect(other, monkeypatch, rung=object())
    with pytest.raises(TypeError) as bad:
        reselect.main()
    assert str(bad.value) == BAD_TYPE and bad.value.__cause__ is None
    assert hashlib.sha256(output.read_bytes()).hexdigest() == RESELECT_SHA
    assert capsysbinary.readouterr().out == b""


def _head(tmp_path, monkeypatch, result):
    quantum = tmp_path / "q.json"
    raw = json.dumps({"layer": 3, "campaign": {"prepared_path": "p", "prepared_sha256": "s"}}).encode()
    quantum.write_bytes(raw)

    def seq(*values):
        items = iter(values)
        return lambda *a, **k: next(items)

    monkeypatch.setattr(io_spans, "read_proc_io", seq({"read": 10}, {"read": 25}))
    monkeypatch.setattr(io_spans, "read_proc_status", lambda: {"VmHWM": 5120})
    monkeypatch.setattr(aura, "load_joint_anchor_plan", lambda *a, **k: {})
    monkeypatch.setattr(head, "mount_ops", seq({"_bytes": 5, "READ": 2}, {"_bytes": 9, "READ": 7}))
    monkeypatch.setattr(head, "slice_intake", lambda *a, **k: result)
    monkeypatch.setattr(head, "time", SimpleNamespace(monotonic=seq(1.0, 3.5), process_time=seq(0.5, 1.0)))
    monkeypatch.setattr(head.os, "getloadavg", seq((0.5, 0.25, 0.125), (1.0, 0.5, 0.25)))
    monkeypatch.setattr(head.os, "uname", lambda: SimpleNamespace(nodename="h\u00f6st"))
    return ["--mode", "slice", "--quantum", str(quantum), "--quantum-sha256",
                 hashlib.sha256(raw).hexdigest(), "--plan", "plan.json", "--plan-sha256", "p" * 8,
                 "--scratch", str(tmp_path / "scratch")]


def test_head_profile_line_bytes_and_refusal(tmp_path, monkeypatch, capsysbinary):
    argv = _head(tmp_path, monkeypatch, RESULT)
    prints = []
    monkeypatch.setattr(head, "print", lambda *a, **k: prints.append(k) or print(*a, **k), raising=False)
    assert head.main(argv) == 0
    assert capsysbinary.readouterr().out == HEAD
    assert prints == [{"flush": True}]
    for value, text in BAD:
        argv = _head(tmp_path, monkeypatch, {"bad": value})
        with pytest.raises(TypeError) as bad:
            head.main(argv)
        assert str(bad.value) == text and bad.value.__cause__ is None
        assert capsysbinary.readouterr().out == b""


def test_reselect_publication_refusal(tmp_path, monkeypatch, capsysbinary):
    output = _reselect(tmp_path, monkeypatch)
    select = reselect.select_mtp_rungs

    def race(*args, **kwargs):
        output.write_bytes(b"other")
        return select(*args, **kwargs)

    monkeypatch.setattr(reselect, "select_mtp_rungs", race)
    with pytest.raises(SystemExit) as refused:
        reselect.main()
    assert refused.value.code == 2 and refused.value.__cause__ is None
    captured = capsysbinary.readouterr()
    assert captured.out == b""
    assert captured.err.endswith(b"error: output already exists; refusing overwrite\n")
    assert output.read_bytes() == b"other"
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "body.json", "constants.json", "fixed.json", "selected.json"]


def test_stage_reports_profile_calls(tmp_path, monkeypatch, spy):
    report = {**EDGE, "mismatches": 0}
    _stage_a(monkeypatch, report)
    other = tmp_path / "r"
    other.mkdir()
    _reselect(other, monkeypatch)
    reselect.main()
    third = tmp_path / "h"
    third.mkdir()
    head.main(_head(third, monkeypatch, RESULT))
    summary = {**json.loads(RESELECT), "E": EDGE["nan"]}
    profile = {**json.loads(HEAD.split(b" ", 1)[1]), "edge": EDGE,
               "loadavg_before": (0.5, 0.25, 0.125), "loadavg_after": (1.0, 0.5, 0.25)}
    assert spy == [("direct-ascii-indent2-lax", report), ("direct-ascii-spaced-lax", summary),
                   ("direct-ascii-spaced-lax", profile)]


# --- moved from test_tools_json_publication_bytes_2650_assignments.py -----------------------
# The assignment tools publish the same JSON bytes through the bound profile.
#
# The literals below come from the unedited tools. Patches replace the model and
# the journals, so that each ``main`` runs on a CPU and the bytes do not depend on
# paths. Each run works in its own directory and uses relative paths.

ASSIGNMENT_NAME = "direct-ascii-indent2-lax"
ASSIGNMENT_EDGE = {"text": "caf\u00e9 \u2603 \U0001f600", "ints": {10: "ten", 2: "two"},
        "mixed": {"b": [1, 2.5, [], {}, None], "a": {}}, "nan": float("nan"),
        "inf": float("inf"), "nested": [[1, [2]], {"z": {"y": []}}]}
NAN = ASSIGNMENT_EDGE["nan"]
MIXED = {"a": "x", 1: "y"}
QNAMES = ["model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.caf\u00e9"]


def _ablation(monkeypatch, root, bad):
    (root / "out").mkdir(parents=True)
    monkeypatch.chdir(root)
    summary = {"formats": bad or ASSIGNMENT_EDGE, "predicted_dloss_saved": 0.0, "non_bf16_count": 2}
    monkeypatch.setattr(ablation, "load_assignment", lambda path: dict.fromkeys(QNAMES, "NVFP4"))
    monkeypatch.setattr(ablation, "_load_pickle_mapping", lambda path, key: {})
    monkeypatch.setattr(ablation, "_load_costs", lambda path: {})
    monkeypatch.setattr(ablation, "_bpp", lambda stats, assignment: 2.5)
    monkeypatch.setattr(ablation, "_summarize_names", lambda names, **kw: summary)
    ablation.main(["--base-assignment", "base-caf\u00e9.json", "--probe", "probe.pkl",
                   "--costs", "costs.pkl", "--output-dir", "out",
                   "--categories", "self_attn,caf\u00e9", "--top-groups-per-category", "0"])
    return {"overlay": Path("out/assignments/promote_all_self_attn_to_bf16.json"),
            "manifest": Path("out/manifest.json")}


def _uniform(monkeypatch, root, bad):
    (root / "out").mkdir(parents=True)
    monkeypatch.chdir(root)
    result = uniform.UniformAssignment(
        assignment={"a.q": "NVFP4", "b.caf\u00e9": "BF16"}, payload_bytes=8,
        excluded=bad or {"caf\u00e9": "tied (detail)"}, demoted_units=("u\u2603",),
        unit_count=float("inf"), params_by_format={"BF16": 4, "NVFP4": NAN})
    profile = SimpleNamespace(name="p\u00e9", lm_head_name=lambda: "lm_head",
                              build_model_graph=lambda model: None)
    monkeypatch.setattr("prismaquant.model_profiles.registry.detect_profile", lambda model: profile)
    monkeypatch.setattr("prismaquant.tied_embeddings.lm_head_is_tied_alias", lambda *a, **k: False)
    monkeypatch.setattr(uniform, "resolve_target_profile", lambda *a, **k: "vllm_packed_moe")
    monkeypatch.setattr(uniform, "_meta_skeleton", lambda path: None)
    monkeypatch.setattr(uniform, "_scan_source_dtype_manifest", lambda *a: {})
    monkeypatch.setattr(uniform, "build_uniform_assignment", lambda *a, **k: result)
    monkeypatch.setattr(uniform, "assert_assignment_legal", lambda *a, **k: None)
    monkeypatch.setattr(uniform, "layer_config_payload", lambda res, meta=None: ASSIGNMENT_EDGE)
    uniform.main(["--model", "model-caf\u00e9", "--format", "NVFP4", "--out", "out/layer_config.json",
                  "--report", "out/report.json"])
    return {"layer_config": Path("out/layer_config.json"), "report": Path("out/report.json")}


def _gate(monkeypatch, root, bad):
    (root / "out").mkdir(parents=True)
    monkeypatch.chdir(root)
    verdict = {"layer": 44, "verdict": "match", "matched": 1, "units_shared": 1, "units_single": 1,
               "units_quantum": 1, "pending": [], "differed": [], "differed_paths": bad or ASSIGNMENT_EDGE}
    monkeypatch.setattr(gate, "_journal_identity", lambda path: {"identity_sha256": "0" * 64, "units": {"u"}})
    monkeypatch.setattr(gate, "compare_layer", lambda *a, **k: verdict)
    gate.main(["--single-run", "single-caf\u00e9", "--quantum", "quantum", "--layers", "44",
               "--json", "out/gate.json"])
    return {"gate": Path("out/gate.json")}


RUNNERS = {"ablation": _ablation, "uniform": _uniform, "gate": _gate}
EXPECTED = {
    "overlay": (
        b'{\n  "model.layers.0.self_attn.caf\\u00e9": "BF16",\n  "model.layers.0.self_attn.q_proj": "BF16"\n}\n',
        "963ecb5d18c4fed7cdbdeba79d2bff64dff68892e88264412127c30552bc9951"),
    "manifest": (
        b'{\n  "base_assignment": "base-caf\\u00e9.json",\n  "base_bpp": 2.5,\n  "categories": [\n    "self_attn",\n    "caf\\u00e9"\n  ],\n  "costs": "costs.pkl",\n  "probe": "probe.pkl",\n  "top_groups_per_category": 0,\n  "variants": [\n    {\n      "bpp_after_promotion": 2.5,\n      "bpp_base": 2.5,\n      "bpp_delta": 0.0,\n      "category": "baseline",\n      "entry_count": 0,\n      "formats": {},\n      "kind": "baseline",\n      "label": "baseline",\n      "missing_cost_count": 0,\n      "missing_cost_sample": [],\n      "non_bf16_count": 0,\n      "params": 0,\n      "path": "out/assignments/baseline.json",\n      "predicted_dloss_saved": 0.0\n    },\n    {\n      "bpp_after_promotion": 2.5,\n      "bpp_base": 2.5,\n      "bpp_delta": 0.0,\n      "category": "self_attn",\n      "formats": {\n        "inf": Infinity,\n        "ints": {\n          "2": "two",\n          "10": "ten"\n        },\n        "mixed": {\n          "a": {},\n          "b": [\n            1,\n            2.5,\n            [],\n            {},\n            null\n          ]\n        },\n        "nan": NaN,\n        "nested": [\n          [\n            1,\n            [\n              2\n            ]\n          ],\n          {\n            "z": {\n              "y": []\n            }\n          }\n        ],\n        "text": "caf\\u00e9 \\u2603 \\ud83d\\ude00"\n      },\n      "kind": "category",\n      "label": "promote_all_self_attn_to_bf16",\n      "non_bf16_count": 2,\n      "path": "out/assignments/promote_all_self_attn_to_bf16.json",\n      "predicted_dloss_saved": 0.0\n    }\n  ]\n}\n',
        "beacdfef244119243ee424bd0303a4bd8221f39112b81aa5a845267fac484abd"),
    "layer_config": (
        b'{\n  "inf": Infinity,\n  "ints": {\n    "2": "two",\n    "10": "ten"\n  },\n  "mixed": {\n    "a": {},\n    "b": [\n      1,\n      2.5,\n      [],\n      {},\n      null\n    ]\n  },\n  "nan": NaN,\n  "nested": [\n    [\n      1,\n      [\n        2\n      ]\n    ],\n    {\n      "z": {\n        "y": []\n      }\n    }\n  ],\n  "text": "caf\\u00e9 \\u2603 \\ud83d\\ude00"\n}\n',
        "54b01efda01850eef78b7c90d82ad79646cab46e42a518d945c8dcec901ba220"),
    "report": (
        b'{\n  "achieved_bits": NaN,\n  "assigned": 2,\n  "demoted_units": [\n    "u\\u2603"\n  ],\n  "excluded": {\n    "caf\\u00e9": "tied (detail)"\n  },\n  "format_counts": {\n    "BF16": 1,\n    "NVFP4": 1\n  },\n  "meta": {\n    "achieved_bits": NaN,\n    "fallback_format": "BF16",\n    "generator": "tools/make_uniform_assignment.py",\n    "model_path": "model-caf\\u00e9",\n    "model_profile": "p\\u00e9",\n    "note": "single-format ISOLATION build (format_choice_4p5 \\u00a75 Stage 2 endpoint) \\u2014 not a shippable menu",\n    "schema": "prismaquant.layer_config_meta.v1",\n    "target_bits": NaN,\n    "target_profile": "vllm_packed_moe",\n    "target_profile_default": "vllm_packed_moe",\n    "target_profile_requested": null,\n    "uniform_format": "NVFP4"\n  },\n  "params_by_format": {\n    "BF16": 4,\n    "NVFP4": NaN\n  },\n  "unit_count": Infinity\n}\n',
        "b647b725e7c8aaac5cd46b42cb9d353482b6e54db21206d3d98a52e0aa2460c9"),
    "gate": (
        b'{\n  "all_match": true,\n  "layers": [\n    {\n      "differed": [],\n      "differed_paths": {\n        "inf": Infinity,\n        "ints": {\n          "2": "two",\n          "10": "ten"\n        },\n        "mixed": {\n          "a": {},\n          "b": [\n            1,\n            2.5,\n            [],\n            {},\n            null\n          ]\n        },\n        "nan": NaN,\n        "nested": [\n          [\n            1,\n            [\n              2\n            ]\n          ],\n          {\n            "z": {\n              "y": []\n            }\n          }\n        ],\n        "text": "caf\\u00e9 \\u2603 \\ud83d\\ude00"\n      },\n      "layer": 44,\n      "matched": 1,\n      "pending": [],\n      "units_quantum": 1,\n      "units_shared": 1,\n      "units_single": 1,\n      "verdict": "match"\n    }\n  ],\n  "quantum": "quantum",\n  "schema": "prismaquant.joint_layer_gate_comparison.v1",\n  "single_run": "single-caf\\u00e9"\n}\n',
        "b98310d1e75f3d3fb7f5ab6ad1245089ce90ecc6e8552d6c181cbcf9035fb9b1"),
}
MSG = "'<' not supported between instances of 'int' and 'str'"
REFUSALS = {"ablation": (MSG, ["baseline.json", "promote_all_self_attn_to_bf16.json"]),
            "uniform": (MSG, ["layer_config.json"]), "gate": (MSG, [])}


def test_assignments_bytes(tmp_path, monkeypatch):
    for label, run in RUNNERS.items():
        for key, path in run(monkeypatch, tmp_path / label, None).items():
            raw = path.read_bytes()
            assert raw == EXPECTED[key][0], repr(raw)
            assert sha(raw) == EXPECTED[key][1]


@pytest.mark.parametrize("label", sorted(RUNNERS))
def test_assignments_refusals(label, tmp_path, monkeypatch):
    with pytest.raises(TypeError) as err:
        RUNNERS[label](monkeypatch, tmp_path / label, MIXED)
    message, files = REFUSALS[label]
    assert str(err.value) == message and err.value.__cause__ is None
    assert sorted(p.name for p in Path("out").rglob("*") if p.is_file()) == files


def test_assignments_profile_calls(tmp_path, monkeypatch):
    calls = []
    real = JsonProfile.text

    def spy(self, value):
        calls.append((self.name, value))
        return real(self, value)

    monkeypatch.setattr(JsonProfile, "text", spy)
    seen = {}
    for label, run in RUNNERS.items():
        calls.clear()
        run(monkeypatch, tmp_path / label, None)
        seen[label] = list(calls)
    assert {label: [name for name, _ in rows] for label, rows in seen.items()} == {
        "ablation": [ASSIGNMENT_NAME] * 2, "uniform": [ASSIGNMENT_NAME] * 2, "gate": [ASSIGNMENT_NAME]}
    assert seen["ablation"][0][1] == dict.fromkeys(sorted(QNAMES), "BF16")
    bpp = {"bpp_base": 2.5, "bpp_after_promotion": 2.5, "bpp_delta": 0.0, "predicted_dloss_saved": 0.0}
    assert seen["ablation"][1][1] == {
        "base_assignment": "base-caf\u00e9.json", "probe": "probe.pkl", "costs": "costs.pkl",
        "base_bpp": 2.5, "categories": ["self_attn", "caf\u00e9"], "top_groups_per_category": 0,
        "variants": [
            {"label": "baseline", "kind": "baseline", "category": "baseline", **bpp,
             "path": "out/assignments/baseline.json", "entry_count": 0, "non_bf16_count": 0,
             "params": 0, "formats": {}, "missing_cost_count": 0, "missing_cost_sample": []},
            {"label": "promote_all_self_attn_to_bf16", "kind": "category", "category": "self_attn",
             **bpp, "path": "out/assignments/promote_all_self_attn_to_bf16.json",
             "formats": ASSIGNMENT_EDGE, "non_bf16_count": 2}]}
    assert seen["uniform"][0][1] is ASSIGNMENT_EDGE
    report = seen["uniform"][1][1]
    fresh = (report["achieved_bits"], report["meta"]["target_bits"], report["meta"]["achieved_bits"])
    assert all(bits != bits for bits in fresh), fresh
    meta = {"schema": "prismaquant.layer_config_meta.v1", "target_profile": "vllm_packed_moe",
            "target_profile_requested": None, "target_profile_default": "vllm_packed_moe",
            "target_bits": NAN, "achieved_bits": NAN, "uniform_format": "NVFP4",
            "fallback_format": "BF16", "generator": "tools/make_uniform_assignment.py",
            "model_path": "model-caf\u00e9", "model_profile": "p\u00e9",
            "note": "single-format ISOLATION build (format_choice_4p5 \u00a75 Stage 2 endpoint)"
                    " \u2014 not a shippable menu"}
    assert {**report, "achieved_bits": NAN,
            "meta": {**report["meta"], "target_bits": NAN, "achieved_bits": NAN}} == {
        "meta": meta, "unit_count": float("inf"), "assigned": 2,
        "format_counts": {"NVFP4": 1, "BF16": 1}, "params_by_format": {"BF16": 4, "NVFP4": NAN},
        "achieved_bits": NAN, "demoted_units": ["u\u2603"], "excluded": {"caf\u00e9": "tied (detail)"}}
    assert seen["gate"][0][1] == {
        "schema": "prismaquant.joint_layer_gate_comparison.v1", "single_run": "single-caf\u00e9",
        "quantum": "quantum", "all_match": True,
        "layers": [{"layer": 44, "verdict": "match", "matched": 1, "units_shared": 1,
                    "units_single": 1, "units_quantum": 1, "pending": [], "differed": [],
                    "differed_paths": ASSIGNMENT_EDGE}]}


# --- moved from test_tools_json_publication_bytes_2650_telemetry.py -------------------------
# Telemetry JSON lines: bytes from the unedited tools, and one profile call each.

TELEMETRY_EDGE = {"schema": "edge", "status": "edge-status", "text": "caf\u00e9 \u2603 \U0001f600 \"q\" \\ \n\t",
        "ints": {10: "ten", 2: "two", 1: "one"}, "mixed": {"b": 1, "a": [1, 2.5, [], {}, None, True], "": {}},
        "nan": float("nan"), "inf": float("inf"), "ninf": float("-inf"), "empty": {},
        "nested": [[1, [2]], {"z": {"y": []}}]}
BODY = (b'"empty": {}, "inf": Infinity, "ints": {"1": "one", "2": "two", "10": "ten"}, '
        b'"mixed": {"": {}, "a": [1, 2.5, [], {}, null, true], "b": 1}, "nan": NaN, '
        b'"nested": [[1, [2]], {"z": {"y": []}}], "ninf": -Infinity, ')
TEXT = b'"text": "caf\\u00e9 \\u2603 \\ud83d\\ude00 \\"q\\" \\\\ \\n\\t"'
DERIVE_BYTES = b'{' + BODY + b'"schema": "edge", "status": "edge-status", ' + TEXT + b'}\n'
CHILD_BYTES = (b'STAGED-EXACT-READ-BENCH {' + BODY + b'"pid": 4242, "schema": "edge", '
               b'"status": "edge-status", ' + TEXT + b', "tree": "/fake/tree"}\n')
DERIVE_SHA = "5739005435c3709b551a3d7e06c2352cdb55d7772677331194b95af33529cf77"
CHILD_SHA = "7496bb0f5c90260b16ba63add72b5bd369e8aa8ddda32dd591246eb27fc5af6c"
REFUSAL = (TypeError, "Object of type object is not JSON serializable", None)
TELEMETRY_NAME = "direct-ascii-spaced-lax"
DERIVE_ARGV = ["derive", "--root", "r", "--handoff", "h", "--handoff-sha256", "s"]


def _child_args():
    return SimpleNamespace(child="paths", slice="p", slice_sha256="s")


def test_telemetry_profile_calls(monkeypatch, capsysbinary):
    calls = []
    real = JsonProfile.text

    def spy(self, value):
        calls.append((self.name, value))
        return real(self, value)

    monkeypatch.setattr(JsonProfile, "text", spy)
    made = []

    def child(args, doc):
        made.append(dict(TELEMETRY_EDGE) if not made else {"x": object()})
        return made[-1]

    monkeypatch.setattr(pair, "derive", lambda root, handoff, sha: TELEMETRY_EDGE)
    monkeypatch.setitem(bench.CHILDREN, "paths", child)
    monkeypatch.setattr(bench, "load_slice", lambda path, sha: {})
    monkeypatch.setattr(bench, "os", SimpleNamespace(getpid=lambda: 4242))
    monkeypatch.setitem(sys.modules, "prismaquant", SimpleNamespace(__file__="/fake/tree/prismaquant/__init__.py"))

    assert pair.main(DERIVE_ARGV) == 0
    out = capsysbinary.readouterr().out
    assert (out, hashlib.sha256(out).hexdigest()) == (DERIVE_BYTES, DERIVE_SHA)
    assert len(calls) == 1 and calls[0][0] == TELEMETRY_NAME and calls[0][1] is TELEMETRY_EDGE

    calls.clear()
    assert bench.child_main(_child_args()) == 0
    out = capsysbinary.readouterr().out
    assert (out, hashlib.sha256(out).hexdigest()) == (CHILD_BYTES, CHILD_SHA)
    assert len(calls) == 1 and calls[0][0] == TELEMETRY_NAME and calls[0][1] is made[0]

    calls.clear()
    monkeypatch.setattr(pair, "derive", lambda root, handoff, sha: {"x": object()})
    with pytest.raises(TypeError) as err:
        pair.main(DERIVE_ARGV)
    assert (type(err.value), str(err.value), err.value.__cause__) == REFUSAL
    assert capsysbinary.readouterr().out == b""
    assert [name for name, _ in calls] == [TELEMETRY_NAME]

    calls.clear()
    with pytest.raises(TypeError) as err:
        bench.child_main(_child_args())
    assert (type(err.value), str(err.value), err.value.__cause__) == REFUSAL
    assert capsysbinary.readouterr().out == b""
    assert [name for name, _ in calls] == [TELEMETRY_NAME]
