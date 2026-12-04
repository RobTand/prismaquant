"""The byte-matched uniform control gate (#121, closing #117 / tessera#1).

An allocation over a rate axis is a claim: that choosing a rung per Linear
beats spending the same bytes everywhere.  Measured and served 2026-09-02, on
the artifact these numbers come from, that claim was FALSE by 2.00x while
every other check the pipeline owns passed.  These tests pin the refusal, the
one deliberate way past it, and the four ways the gate can be lied to.

The control block below is the 2026-09-02 receipt's own, verbatim from
RobTand/prismaquant#121 -- so the fixtures are a measurement, not a mock.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import pathlib

import pytest

pytestmark = pytest.mark.usefixtures("synthetic_graph_lane")

if not (pathlib.Path(__file__).resolve().parents[1] / "tools").is_dir():
    pytest.skip("requires a repo checkout (tools/ scripts)",
                allow_module_level=True)

from prismaquant.shipcard import (
    GOLD_SLOTS,
    REQUIRED_SLOTS,
    ROUTE_HISTOGRAM_SCHEMA,
    SHIPCARD_RESERVED_BYTES,
    UNIFORM_CONTROL_SLOT,
    WEIGHT_CONTENT_MANIFEST_SCHEMA,
    assert_weight_stat_attestation,
    open_checkpoint_snapshot,
    open_shipcard,
    compute_model_sha,
    fill_slot,
    load_shipcard,
    required_slots,
    snapshot_checkpoint_identity,
    uniform_control_summary,
    verify,
    verify_with_resolved_slots,
    write_shipcard,
)
from prismaquant.shipcard_slots import (
    UNIFORM_CONTROL_MANIFEST_BINDING_SCHEMA,
    checkpoint_digest_fields,
    expected_native_extension_status,
    _decode_manifest_gzip_b64,
    _encode_manifest_gzip_b64,
    _gunzip_manifest_bytes,
    _parse_serving_manifest_bytes,
    _performance_stack_fingerprint,
    _serve_manifest_fingerprint,
    make_gold_record,
    make_record,
    make_uniform_control_record,
    verify_gold_record,
)
from prismaquant.shipcard_cli import main as shipcard_cli
from prismaquant.tessera_shipcard import ROUTE_CENSUS_SLOT, make_route_census_record
from prismaquant import validate_quantized_model as vqm
from prismaquant.validate_quantized_model import (
    BOUNDARY_ENDPOINT,
    BOUNDARY_REQUEST_SCHEMA,
    BOUNDARY_RESPONSE_SCHEMA,
    DEFAULT_BOUNDARY_MAX_TOKENS,
    DEFAULT_BOUNDARY_REPS,
    DEFAULT_BOUNDARY_TEMPERATURE,
    DEFAULT_MAX_BOUNDARY_DEFECTS,
    DEFAULT_MAX_MEAN_NLL,
    DEFAULT_MAX_P99_NLL,
    DEFAULT_MAX_PPL,
    DEFAULT_MIN_GEN_LEN,
    DEFAULT_MIN_MTP_ACCEPT_P0,
)
from tools.publish_artifact import check_shipcard, main as publish_cli
from graph_lane_fixtures import synthetic_graph_lane

def _signed_serve_manifest(
    session_id: str = "cand-sess",
    *,
    extra: dict | None = None,
    **overrides,
) -> dict:
    manifest = {
        "schema": "prismaquant.serve_manifest/1",
        "image": "vllm-tessera@sha256:" + "d" * 64,
        "gpu_name": "GB10",
        "gpu_uuid": "gpu-0",
        "gpu_count": 1,
        "driver_version": "595.84",
        "compute_capability": "12.1",
        "gpu_compute_capabilities": ["12.1"],
        "package_versions": {"vllm": "0.19.0"},
        "vllm_compilation_provenance": {"source": "pinned"},
        "resident_extensions": ["tessera.so"],
        "residency_readable": True,
        "normalized_performance_argv": ["vllm", "serve", "<arm>"],
        "server_process_environment": {"values": {"OMP_NUM_THREADS": "1"}},
        "listener_binding": {
            "base_url": "http://127.0.0.1:8000",
            "launch_host": "127.0.0.1",
            "launch_port": "8000",
        },
        "serve_session_id": session_id,
    }
    if extra is not None:
        manifest["extra"] = extra
    manifest.update(overrides)
    manifest["native_extension_status"] = list(
        expected_native_extension_status(manifest["resident_extensions"]).values())
    manifest["performance_stack_fingerprint"] = _performance_stack_fingerprint(manifest)
    manifest["serve_fingerprint"] = _serve_manifest_fingerprint(manifest)
    return manifest


_CAND_SM = _signed_serve_manifest("cand-sess")
_CTRL_SM = _signed_serve_manifest("ctrl-sess")
_FAKE_FINGERPRINT = _CAND_SM["serve_fingerprint"]
_CONTROL_FINGERPRINT = _CTRL_SM["serve_fingerprint"]
_FAKE_COMMIT = "a" * 40
_CONTROL_SHA = "b" * 64


@pytest.fixture(autouse=True)
def _no_current_scoped_table(monkeypatch):
    """Stand the installed runtime down for this module's census scaffold.

    `_fill_census` closes `route.census` with a flat legacy receipt so that
    `_built` means every slot closed and the uniform-control gate is the one
    under test.  Flat rows are attestable only where no current scoped lane
    table exists to refuse them; since the pin moved to a table of that schema
    (v8) the installed contract refuses them by name
    (`tests/test_tessera_route_receipt.py`), so the scaffold runs here as on a
    box with no `tessera` installed -- the `ModuleNotFoundError` leg.

    `route.trace` (#575) reads the contract through its own loader, so it is
    stood in separately with the one family `_artifact` prices, and `_built`
    closes that slot with an agreeing trace (`_fill_trace`).
    """
    import prismaquant.tessera_route_receipt as receipt
    import prismaquant.tessera_route_trace_gate as trace_gate
    import prismaquant.tessera_shipcard as ts

    def _absent():
        raise ModuleNotFoundError("No module named 'tessera'", name="tessera")

    def _refuse_connection(*args, **kwargs):
        raise ConnectionRefusedError("fixture has no server")

    monkeypatch.setattr(vqm.urllib.request, "urlopen", _refuse_connection)
    monkeypatch.setattr(receipt, "_current_scoped_contract", _absent)
    monkeypatch.setattr(trace_gate, "load_trace_contract", lambda: (
        {"sm_121": {"TESSERA_BF16_K1": "bf16_unquantized"}},
        {"TESSERA_BF16_K1": {"family": "TESSERA_BF16_K1", "grid": "BF16"}}))
    monkeypatch.setattr(ts, "check_uniform_control_dominance", lambda *a, **k: None)

#: The receipt's own arms: allocated 0.3485 against the byte-matched uniform
#: 0.1746, 1.9959908361970216x, control 65.1 ppm the fatter arm.
_ALLOCATED_KL = 0.3485
_CONTROL_KL = 0.1746

_CONTROL_BLOCK = {
    "schema": "tessera.uniform_control.v1",
    "candidate_label": "allocated",
    "control": {
        "grid": "E4M3", "q256": 1006, "rule": "nearest",
        "searched_q256": [256, 2048], "legal_rungs": 1793,
        "bracket": {"below": {"q256": 1005, "bits": 1760116736},
                    "above": {"q256": 1006, "bits": 1761837056},
                    "quantum_bits": 1720320},
        "units": 196, "bf16_carried": 0,
        "dominated_by": None,
        "match": {
            "candidate_bits": 1761722368, "control_bits": 1761837056,
            "varying_params": 440401920,
            "candidate_bpp": 4.000260416666666,
            "control_bpp": 4.000520833333334,
            "slack_bits": 114688, "relative_slack_ppm": 65.09992839007877,
            "fatter_arm": "control", "control_is_no_larger": False,
            "max_relative_slack": [1, 1000], "byte_matched": True,
        },
    },
    "verdict": {
        "metric": "kl_vs_bf16", "measured": True,
        "candidate": _ALLOCATED_KL, "control": _CONTROL_KL,
        "candidate_over_control": _ALLOCATED_KL / _CONTROL_KL,
        "beat_control": False,
    },
}


def _block(*, candidate=_ALLOCATED_KL, control=_CONTROL_KL, measured=True):
    block = copy.deepcopy(_CONTROL_BLOCK)
    if not measured:
        block["verdict"] = {
            "metric": "kl_vs_bf16", "measured": False,
            "detail": "the control was built and priced; neither arm was served",
        }
        return block
    block["verdict"].update({
        "candidate": candidate,
        "control": control,
        "candidate_over_control": candidate / control,
        "beat_control": candidate < control,
    })
    return block


_TEACHER_SHA = "1" * 64
_CORPUS_SHA = "2" * 64


def _weight_sha(raw: bytes, filename: str = "model-00001-of-00001.safetensors") -> str:
    payload = {
        "schema": WEIGHT_CONTENT_MANIFEST_SCHEMA,
        "algorithm": "sha256",
        "files": {filename: {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}},
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


_DEFAULT_CAND_WSHA = _weight_sha(b"weights of exported")
_DEFAULT_CTRL_WSHA = _weight_sha(b"weights of control")


_DEFAULT_CAND_ROLES = [{"tensor": "model.layers.0.mlp.down_proj.weight", "rows": 107520, "cols": 4096, "grid": "E4M3", "q256": 1005, "wire_bytes": 220215296}]
_DEFAULT_CTRL_ROLES = [{**_DEFAULT_CAND_ROLES[0], "q256": 1006, "wire_bytes": 220229632}]


def _manifest_payload(roles):
    return json.dumps({"modules": {"model.layers.0.mlp": {"roles": roles}}, "totals": {"quantized_params": sum(r["rows"] * r["cols"] for r in roles)}}).encode()

def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()

def _write_manifest(model_dir, *, roles):
    raw = _manifest_payload(roles); (model_dir / "tessera_serving_manifest.json").write_bytes(raw)
    return _sha256(raw)

_DEFAULT_CTRL_RAW = _manifest_payload(_DEFAULT_CTRL_ROLES)
_DEFAULT_CAND_MSHA, _DEFAULT_CTRL_MSHA = _sha256(_manifest_payload(_DEFAULT_CAND_ROLES)), _sha256(_DEFAULT_CTRL_RAW)
_DEFAULT_CTRL_GZIP = _encode_manifest_gzip_b64(_DEFAULT_CTRL_RAW)


def _gold_metrics(
    candidate_kl,
    *,
    weight_sha=_DEFAULT_CAND_WSHA,
    manifest_sha=_DEFAULT_CAND_MSHA,
    serve_manifest=None,
):
    sm = copy.deepcopy(_CAND_SM if serve_manifest is None else serve_manifest)
    kl_metrics = {
        "kl_mean": candidate_kl,
        "kl_confident_mean": candidate_kl * 0.95,
        "n_positions": 4088,
        "n_samples": 8,
        "seqlen": 512,
        "score_positions": "all",
        "teacher_payload_sha256": _TEACHER_SHA,
        "corpus_sha256": _CORPUS_SHA,
        "serve_manifest": sm,
        "performance_stack_fingerprint": sm["performance_stack_fingerprint"],
    }
    if weight_sha is not None:
        kl_metrics["weight_content_sha256"] = weight_sha
    if manifest_sha is not None:
        kl_metrics["tessera_serving_manifest_sha256"] = manifest_sha
    return {
        "gold.kl": kl_metrics,
        "gold.ppl": {"ppl": 8.33, "mean_nll": 2.12, "n_tokens_scored": 8192},
    }

def _default_binding():
    return {
        "schema": UNIFORM_CONTROL_MANIFEST_BINDING_SCHEMA,
        "candidate_manifest_sha256": _DEFAULT_CAND_MSHA,
        "control_manifest_sha256": _DEFAULT_CTRL_MSHA,
        "candidate_weight_content_sha256": _DEFAULT_CAND_WSHA,
        "control_weight_content_sha256": _DEFAULT_CTRL_WSHA,
        "control_manifest_gzip_b64": _DEFAULT_CTRL_GZIP,
        "control_grid": "E4M3",
        "control_q256": 1006,
        "control_shape_multiset": [[107520, 4096, 1]],
        "control_dominated_by": None,
    }


def _control_arm(control_kl=_CONTROL_KL, **overrides):
    sm = copy.deepcopy(_CTRL_SM)
    arm = {
        "tool": "test",
        "model_sha": _CONTROL_SHA,
        "git_commit": _FAKE_COMMIT,
        "serve_fingerprint": sm["serve_fingerprint"],
        "spec_decode_detected": False,
        "metrics": {
            "kl_mean": control_kl,
            "kl_confident_mean": control_kl * 0.95,
            "n_positions": 4088,
            "n_samples": 8,
            "seqlen": 512,
            "score_positions": "all",
            "weight_content_sha256": _DEFAULT_CTRL_WSHA,
            "tessera_serving_manifest_sha256": _DEFAULT_CTRL_MSHA,
            "teacher_payload_sha256": _TEACHER_SHA,
            "corpus_sha256": _CORPUS_SHA,
            "serve_manifest": sm,
            "performance_stack_fingerprint": sm["performance_stack_fingerprint"],
        },
    }
    metrics = overrides.pop("metrics", None)
    arm.update(overrides)
    if metrics:
        arm["metrics"] = {**arm["metrics"], **metrics}
    return arm


def _artifact(tmp_path, *, name="exported", rate_axis=True, manifest_roles=None):
    model_dir = tmp_path / name
    model_dir.mkdir()
    template = (pathlib.Path(__file__).resolve().parents[1] / "licenses"
                / "PRISMAQUANT-WEIGHTS-LICENSE-1.0.md").read_text()
    (model_dir / "LICENSE").write_text(template.replace("<repository>", "test-artifact"))
    tldr = template[template.index("> **TL;DR.**"):].split("\n\n", 1)[0]
    (model_dir / "README.md").write_text(
        "---\nlicense: other\nlicense_name: prismaquant-weights-license-1.0\n"
        "license_link: https://huggingface.co/rdtand/test-artifact/blob/main/LICENSE\n"
        f"---\n\n# Test artifact\n\n{tldr}\n"
    )
    config = {"model_type": "qwen3"}
    if rate_axis:
        # One priced module, so `route.trace` (#575) has a price to compare
        # the agreeing trace `_fill_trace` writes against.
        config["quantization_config"] = {
            "quant_method": "tessera", "format": "mixed-precision",
            "config_groups": {"group_0": {
                "format": "TESSERA", "targets": ["model.layers.0.mlp.down_proj"],
                "scheme": {"family": "TESSERA_BF16", "grid": "BF16",
                           "structure": "dense"}}}}
    (model_dir / "config.json").write_text(json.dumps(config))
    # Distinct bytes per artifact: two directories with identical bytes ARE
    # one checkpoint, and the gate says so ("compared against itself").
    (model_dir / "model-00001-of-00001.safetensors").write_bytes(
        b"weights of " + name.encode())
    roles_to_write = _DEFAULT_CAND_ROLES if (manifest_roles is None and rate_axis) else manifest_roles
    if roles_to_write:
        _write_manifest(model_dir, roles=roles_to_write)
    # A rate-axis artifact is a Tessera-lane card: the lane union (not a
    # rate-axis special case) is what opens and requires its route.census
    # slot, so the card under test carries the lane a real tessera export
    # opens with (`lane_shipcard open --lane tessera`).
    build = {"achieved_bpp": {"value": 4.0}}
    if rate_axis:
        # A Tessera card carries its recipe's route histogram (#1377).
        build["route_histogram"] = {
            "schema": ROUTE_HISTOGRAM_SCHEMA, "units_total": 1,
            "route_status_counts": {"unattested": 1}, "activation_contracts": {}}
    open_shipcard(model_dir, build=build, lane="tessera" if rate_axis else None)
    return model_dir


#: What a real ship-gate verdict carries. Thresholds come from the
#: producer's own DEFAULT_* constants; the ledger's key set is derived from
#: the producer that owns it (see `_producer_check_names`), never restated
#: here, so a check the producer renames or adds moves this fixture with it.
_REFUSED_URL = "http://127.0.0.1:1"


def _producer_check_names() -> frozenset:
    """Read the check names from the producer's refused requests."""
    return frozenset({
        vqm.check_serve_ready(_REFUSED_URL).name,
        vqm.check_generation_sanity(
            _REFUSED_URL, "probe", DEFAULT_MIN_GEN_LEN).name,
        vqm.check_perplexity(
            _REFUSED_URL, "probe",
            DEFAULT_MAX_PPL, DEFAULT_MAX_P99_NLL, DEFAULT_MAX_MEAN_NLL).name,
        vqm.check_mtp_acceptance(_REFUSED_URL, DEFAULT_MIN_MTP_ACCEPT_P0).name,
        vqm.check_boundary_behavior(_REFUSED_URL, "probe").name,
    })


def _ship_gate_record(model_sha, *, source):
    ledger = {name: {"passed": True} for name in _producer_check_names()}
    if "perplexity" in ledger:
        ledger["perplexity"] = {
            "passed": True,
            "perplexity": 8.33,
            "mean_nll_per_tok": 2.12,
            "max_nll_per_tok": 4.50,
            "n_tokens": 8192,
            "spec_decode_detected": False,
        }
    if "boundary_behavior" in ledger:
        ledger["boundary_behavior"] = {
            "passed": True,
            "endpoint": BOUNDARY_ENDPOINT,
            "request_schema": BOUNDARY_REQUEST_SCHEMA,
            "response_schema": BOUNDARY_RESPONSE_SCHEMA,
            "n_prompts": 5,
            "reps": DEFAULT_BOUNDARY_REPS,
            "n_generations": 5 * DEFAULT_BOUNDARY_REPS,
            "n_defects": 0,
            "max_defects": DEFAULT_MAX_BOUNDARY_DEFECTS,
            "temperature": DEFAULT_BOUNDARY_TEMPERATURE,
            "max_tokens": DEFAULT_BOUNDARY_MAX_TOKENS,
            "defects_by_kind": {"zero_tag": 0, "think_stutter": 0,
                                "cap_truncation": 0},
            "failing_examples": [],
        }
    return make_record(
        slot="ship_gate", tool="validate_quantized_model.py", passed=True,
        model_sha=model_sha, metrics=ledger,
        detail="; ".join(f"{name}=pass" for name in sorted(ledger)),
        spec_decode_detected=False,
        git_commit=_FAKE_COMMIT,
        extra={
            "base_url": "http://127.0.0.1:8000",
            "served_model_name": "probe-artifact",
            "thresholds": {
                "max_ppl": DEFAULT_MAX_PPL,
                "max_mean_nll": DEFAULT_MAX_MEAN_NLL,
                "max_p99_nll": DEFAULT_MAX_P99_NLL,
                "min_gen_len": DEFAULT_MIN_GEN_LEN,
                "min_mtp_accept_p0": DEFAULT_MIN_MTP_ACCEPT_P0,
                "max_boundary_defects": DEFAULT_MAX_BOUNDARY_DEFECTS,
                "boundary_temperature": DEFAULT_BOUNDARY_TEMPERATURE,
                "boundary_max_tokens": DEFAULT_BOUNDARY_MAX_TOKENS,
                "boundary_reps": DEFAULT_BOUNDARY_REPS,
                "bos_token": None,
                "add_special_tokens": True,
            },
            "model_sha_source": source,
        },
    )


def _native_record(slot, model_sha):
    # What `validate_native_export._record_arm` files: the arm it ran
    # (`arm = "eager" if enforce_eager else "graph"`) with one greedy
    # decode as evidence.
    arm = slot.split(".", 1)[1]
    return make_record(
        slot=slot, tool="validate_native_export.py", passed=True,
        model_sha=model_sha,
        metrics={"arm": arm, "generated_chars": 128,
                 "enforce_eager": arm == "eager", "max_new_tokens": 16},
        detail=f"{arm} smoke", git_commit=_FAKE_COMMIT)


def _close_base_slots(model_dir, candidate_kl=_ALLOCATED_KL):
    from tests.graph_receipt_fixtures import graph_fixture

    path = model_dir / "shipcard.json"
    card = load_shipcard(path)
    sha, slots = card["model_sha"], card["slots"]
    assert set(REQUIRED_SLOTS) <= slots.keys()
    assert_weight_stat_attestation(card, model_dir)
    snap = snapshot_checkpoint_identity(model_dir, card=card)
    metrics = _gold_metrics(
        candidate_kl,
        weight_sha=snap["weight_content_sha256"],
        manifest_sha=snap["manifest_sha256"],
    )
    slots["ship_gate"] = _ship_gate_record(sha, source=str(model_dir))
    slots["native_export.graph"], _ = graph_fixture(model_dir, model_sha=sha)
    for slot in REQUIRED_SLOTS:
        if slot in {"ship_gate", "native_export.graph"}:
            continue
        if slot.startswith("native_export."):
            slots[slot] = _native_record(slot, sha)
            continue
        is_gold = slot in GOLD_SLOTS
        slots[slot] = make_record(
            slot=slot,
            tool="test",
            passed=True,
            model_sha=sha,
            spec_decode_detected=(False if is_gold else None),
            metrics=(metrics.get(slot) if is_gold else None),
            serve_fingerprint=(_FAKE_FINGERPRINT if is_gold else None),
            git_commit=(_FAKE_COMMIT if is_gold else None),
        )
    for slot in REQUIRED_SLOTS:
        slots[slot].update(checkpoint_digest_fields(snap))
    write_shipcard(path, card)
    return path


def _fill_control(path, model_dir, *, block, arm=None, key="kl_mean", binding=None):
    measured = isinstance(block.get("verdict"), dict) and block["verdict"].get("measured") is True
    record = make_uniform_control_record(
        tool="test",
        model_sha=compute_model_sha(model_dir),
        control_block=block,
        control_arm=arm if arm is not None else _control_arm(),
        gold_metric_key=key,
        git_commit=_FAKE_COMMIT,
        manifest_binding=binding if binding is not None else (_default_binding() if measured else None),
    )
    card = load_shipcard(path)
    card["slots"][UNIFORM_CONTROL_SLOT] = record
    write_shipcard(path, card)
    return record


def _fill_census(path, model_dir):
    """A passing route-census receipt, so `_built` means every slot closed.

    The substitute set is derived from the pinned contract answer, never
    typed; the native decoder is synthetic, which is honest here because the
    gate's rule is "refuse the derived substitute set", not "assert a native
    name this repository does not publish".
    """
    from prismaquant.tessera_route_receipt import (
        substitute_decoders_from_contract_answer,
    )
    from prismaquant.tessera_runtime_contract import TESSERA_DEV_PIN_ANSWER

    record = make_route_census_record(
        tool="test",
        model_sha=compute_model_sha(model_dir),
        priced_routes=["TESSERA_NVFP4"],
        route_records=[{"route": "TESSERA_NVFP4",
                        "decoder": "native_test_decoder", "count": 128}],
        substitute_decoders=substitute_decoders_from_contract_answer(
            TESSERA_DEV_PIN_ANSWER),
    )
    assert record["passed"] is True
    fill_slot(path, ROUTE_CENSUS_SLOT, record)
    return record


def _fill_trace(path, model_dir):
    """A qualifying route-trace receipt for the one module `_artifact` prices.

    `route.trace` (#575) is required of every Tessera card, so `_built` means
    every slot closed only once it is filled too. Since #509 only a trace that
    carries the producer's identity header AND names its modules can close it,
    so this fixture is the producer's shape (`identity_version: 1`, a real rank
    with `rank_source: "torch.distributed"`, a present null `rank_conflict`,
    the latched platform) and not the pre-#509 histogram-only document.
    """
    from prismaquant.tessera_shipcard import ROUTE_TRACE_SLOT, make_route_trace_record

    target = "model.layers.0.mlp.down_proj"
    trace = {
        "schema": "tessera.route_trace/1", "identity_version": 1,
        "rank": 0, "world_size": 1, "rank_source": "torch.distributed",
        "rank_conflict": None, "platform": "sm_121",
        "entries": [{
            "policy": "TESSERA_BF16:resident", "shape": "M1:N8:K8",
            "symbol": "torch.mm", "decoder": "torch_window",
            "contract": "bf16_unquantized", "kind": "dense",
            "launches": 1, "modules": 1, "module_names": [target],
            "unnamed_modules": 0, "dispatches_without_prefix": 0}]}
    record = make_route_trace_record(
        tool="test", model_sha=compute_model_sha(model_dir),
        traces=[("rank0", trace)], expected_ranks=1,
        config_json=(model_dir / "config.json").read_bytes().decode("utf-8"),
        build=load_shipcard(path).get("build"), platform="sm_121")
    assert record["passed"] is True
    fill_slot(path, ROUTE_TRACE_SLOT, record)
    return record


def _built(tmp_path, *, candidate=_ALLOCATED_KL, control=_CONTROL_KL,
           measured=True, arm=None, rate_axis=True, key="kl_mean"):
    """An artifact with every base slot closed and one control verdict."""
    model_dir = _artifact(tmp_path, rate_axis=rate_axis)
    path = _close_base_slots(model_dir, candidate_kl=candidate)
    _fill_control(
        path, model_dir,
        block=_block(candidate=candidate, control=control, measured=measured),
        arm=arm if arm is not None else _control_arm(control),
        key=key,
    )
    if rate_axis:
        _fill_census(path, model_dir)
        _fill_trace(path, model_dir)
    return model_dir, path


def _problems(model_dir, path):
    return verify(load_shipcard(path), model_dir=model_dir)


def _publish(model_dir, *extra):
    return publish_cli([
        str(model_dir), "--repo-id", "rdtand/test-artifact", "--dry-run",
        *extra,
    ])


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------
def test_an_allocation_that_beats_its_control_is_publishable(tmp_path):
    model_dir, path = _built(tmp_path, candidate=0.1500)

    assert _problems(model_dir, path) == []
    assert check_shipcard(model_dir, path)[1] == []
    assert _publish(model_dir) == 0

    summary = uniform_control_summary(load_shipcard(path), model_dir=model_dir)
    assert summary["beat_control"] is True
    assert summary["overridden"] is False


def test_a_losing_allocation_cannot_be_published(tmp_path):
    """The receipt's own arms: 0.3485 against 0.1746 at matched bytes."""
    model_dir, path = _built(tmp_path)

    problems = _problems(model_dir, path)
    assert any("LOST to its byte-matched uniform control" in p
               for p in problems), problems
    assert any("1.996x worse" in p for p in problems), problems

    # Not merely a field: publication itself refuses, and says so.
    assert check_shipcard(model_dir, path)[1] != []
    assert _publish(model_dir) == 1
    # ... and the refusal is forceable evidence, not a malformed card.
    assert check_shipcard(model_dir, path)[0] is not None


def test_a_hand_set_passed_flag_does_not_admit_a_losing_allocation(tmp_path):
    model_dir, path = _built(tmp_path)
    card = load_shipcard(path)
    card["slots"][UNIFORM_CONTROL_SLOT]["passed"] = True
    write_shipcard(path, card)

    problems = _problems(model_dir, path)
    assert any("LOST to its byte-matched uniform control" in p
               for p in problems), problems
    assert any("passed=True while its own KLs say" in p
               for p in problems), problems
    assert _publish(model_dir) == 1


def test_a_control_that_was_never_served_is_not_a_pass(tmp_path):
    model_dir, path = _built(tmp_path, measured=False)

    problems = _problems(model_dir, path)
    assert any("built and priced but never SERVED" in p
               for p in problems), problems
    assert any("Missing is not passing" in p for p in problems), problems
    assert _publish(model_dir) == 1


def test_a_rate_axis_artifact_with_no_control_refuses_rather_than_passing(
    tmp_path,
):
    model_dir = _artifact(tmp_path)
    path = _close_base_slots(model_dir)
    card = load_shipcard(path)
    card["slots"][UNIFORM_CONTROL_SLOT] = None
    write_shipcard(path, card)

    assert UNIFORM_CONTROL_SLOT in required_slots(card, model_dir=model_dir)
    assert f"{UNIFORM_CONTROL_SLOT}: UNFILLED" in _problems(model_dir, path)
    assert _publish(model_dir) == 1
    summary = uniform_control_summary(card, model_dir=model_dir)
    assert summary["applicable"] is True and summary["filled"] is False
    assert "NOT MEASURED" in summary["detail"]


def test_the_obligation_survives_erasing_either_half_of_its_evidence(tmp_path):
    """Nulling the card's build block or losing the config does not erase it."""
    model_dir = _artifact(tmp_path)
    card = load_shipcard(_close_base_slots(model_dir))

    card["build"] = {}
    assert UNIFORM_CONTROL_SLOT in required_slots(card, model_dir=model_dir)

    # ... and from the card alone, with no artifact to read.
    card["build"] = {"export_container": "tessera"}
    assert UNIFORM_CONTROL_SLOT in required_slots(card, model_dir=None)


def test_a_format_menu_artifact_owes_no_uniform_control(tmp_path):
    """No rung axis, no uniform rung: a gate no correct artifact can pass."""
    model_dir, path = _built(tmp_path, rate_axis=False, candidate=0.1500)
    card = load_shipcard(path)
    card["slots"].pop(UNIFORM_CONTROL_SLOT)
    write_shipcard(path, card)
    card = load_shipcard(path)

    assert required_slots(card, model_dir=model_dir) == REQUIRED_SLOTS
    assert _problems(model_dir, path) == []
    summary = uniform_control_summary(card, model_dir=model_dir)
    assert summary["applicable"] is False
    assert "no rate axis" in summary["detail"]


# ---------------------------------------------------------------------------
# The four ways to lie to it
# ---------------------------------------------------------------------------
def _write_tampered_block(tmp_path, block, *, candidate=0.1500):
    with pytest.raises(ValueError):
        make_uniform_control_record(tool="test", model_sha="0" * 64, control_block=block,
                                    control_arm=_control_arm(), gold_metric_key="kl_mean", manifest_binding=_default_binding())
    model_dir, path = _built(tmp_path, candidate=candidate)
    card = load_shipcard(path)
    card["slots"][UNIFORM_CONTROL_SLOT]["uniform_control"] = block
    write_shipcard(path, card)
    return model_dir, path


def test_arms_that_are_not_byte_matched_refuse(tmp_path):
    block = _block(candidate=0.1500)
    block["control"]["match"]["control_bits"] = 1800000000
    block["control"]["match"]["slack_bits"] = 1800000000 - 1761722368
    block["control"]["match"]["control_bpp"] = 1800000000 / 440401920
    model_dir, path = _write_tampered_block(tmp_path, block)

    problems = _problems(model_dir, path)
    assert any("NOT byte-matched" in p for p in problems), problems
    assert any("byte_matched=True but its own integers replay to False" in p
               for p in problems), problems
    assert _publish(model_dir) == 1


def test_a_block_cannot_widen_its_own_tolerance(tmp_path):
    block = _block(candidate=0.1500)
    match = block["control"]["match"]
    match["max_relative_slack"] = [1, 10]
    match["control_bits"] = 1780000000
    match["slack_bits"] = 1780000000 - 1761722368
    match["control_bpp"] = 1780000000 / 440401920
    model_dir, path = _write_tampered_block(tmp_path, block)

    problems = _problems(model_dir, path)
    assert any("widened its own tolerance" in p for p in problems), problems
    assert _publish(model_dir) == 1


def test_a_last_token_screen_cannot_close_this_slot(tmp_path):
    """The control arm replays the gold contract: `final` is triage only."""
    arm = _control_arm()
    arm["metrics"]["score_positions"] = "final"
    model_dir, path = _built(tmp_path, candidate=0.1500, arm=arm)

    problems = _problems(model_dir, path)
    assert any("last-token hook screen" in p for p in problems), problems
    assert _publish(model_dir) == 1


def test_the_candidate_arm_must_be_the_cards_own_gold_kl(tmp_path):
    """A block measured on some other allocation cannot be pasted on."""
    model_dir = _artifact(tmp_path)
    path = _close_base_slots(model_dir, candidate_kl=0.0151)
    _fill_control(path, model_dir, block=_block(candidate=0.1500))

    problems = _problems(model_dir, path)
    assert any("is not the card's own gold.kl" in p for p in problems), problems
    assert _publish(model_dir) == 1


def test_the_two_arms_must_share_one_measurement_contract(tmp_path):
    arm = _control_arm(metrics={"n_samples": 4, "n_positions": 2044})
    model_dir, path = _built(tmp_path, candidate=0.1500, arm=arm)

    problems = _problems(model_dir, path)
    assert any("did not run the same measurement contract" in p
               for p in problems), problems
    assert _publish(model_dir) == 1


def test_the_control_must_be_a_second_checkpoint(tmp_path):
    model_dir = _artifact(tmp_path)
    path = _close_base_slots(model_dir, candidate_kl=0.1500)
    arm = _control_arm(model_sha=compute_model_sha(model_dir))
    _fill_control(path, model_dir, block=_block(candidate=0.1500), arm=arm)

    problems = _problems(model_dir, path)
    assert any("compared against itself is not a control" in p
               for p in problems), problems


def test_a_dominated_control_is_a_handicapped_arm(tmp_path):
    block = _block(candidate=0.1500)
    block["control"]["dominated_by"] = 1010
    model_dir, path = _write_tampered_block(tmp_path, block)

    problems = _problems(model_dir, path)
    assert any("handicapped uniform arm" in p for p in problems), problems


def test_a_spec_decode_tainted_control_arm_refuses(tmp_path):
    arm = _control_arm(spec_decode_detected=True)
    model_dir, path = _built(tmp_path, candidate=0.1500, arm=arm)

    problems = _problems(model_dir, path)
    assert any("spec_decode_detected is TRUE" in p for p in problems), problems


@pytest.mark.parametrize("spec", [0, "", [], {}])
def test_a_falsy_non_boolean_control_arm_refuses(tmp_path, spec):
    model_dir, path = _built(
        tmp_path, candidate=0.1500, arm=_control_arm(spec_decode_detected=spec))
    problems = _problems(model_dir, path)
    assert any("control arm: spec_decode_detected" in p for p in problems), problems


def test_a_verdict_that_disagrees_with_its_own_two_kls_refuses(tmp_path):
    block = _block(candidate=0.1500)
    block["verdict"]["candidate_over_control"] = 0.5
    model_dir, path = _write_tampered_block(tmp_path, block)

    problems = _problems(model_dir, path)
    assert any("candidate_over_control=0.5 but" in p for p in problems), problems


def test_the_gate_is_on_kl_vs_bf16_and_nothing_else(tmp_path):
    block = _block(candidate=0.1500)
    block["verdict"]["metric"] = "weight_mse"
    model_dir, path = _write_tampered_block(tmp_path, block)

    problems = _problems(model_dir, path)
    assert any("this gate is on the serving metric" in p
               for p in problems), problems


# ---------------------------------------------------------------------------
# The override
# ---------------------------------------------------------------------------
def test_the_override_admits_a_measured_loss_and_stamps_the_card(tmp_path):
    model_dir, path = _built(tmp_path)
    assert _publish(model_dir) == 1

    assert shipcard_cli([
        "override-control", str(path),
        "--reason", "shipping the allocated arm to reproduce the receipt",
        "--authorized-by", "robert.tand@icloud.com",
        "--confirm-name", model_dir.name,
    ]) == 0

    card = load_shipcard(path)
    assert card["uniform_control_override"] is True
    history = card["uniform_control_override_history"]
    assert len(history) == 1
    assert history[0]["confirmed_artifact_name"] == model_dir.name
    assert history[0]["model_sha"] == card["model_sha"]
    assert history[0]["candidate_over_control"] == pytest.approx(
        _ALLOCATED_KL / _CONTROL_KL)

    assert _problems(model_dir, path) == []
    assert _publish(model_dir) == 0
    assert uniform_control_summary(card, model_dir=model_dir)["overridden"]


def test_the_override_requires_the_basename_retyped(tmp_path):
    model_dir, path = _built(tmp_path)

    assert shipcard_cli([
        "override-control", str(path),
        "--reason", "r", "--authorized-by", "a",
        "--confirm-name", "not-the-artifact",
    ]) == 1
    assert "uniform_control_override" not in load_shipcard(path)
    assert _publish(model_dir) == 1


def test_the_override_does_not_survive_a_remeasurement(tmp_path):
    model_dir, path = _built(tmp_path)
    shipcard_cli([
        "override-control", str(path),
        "--reason", "r", "--authorized-by", "a",
        "--confirm-name", model_dir.name,
    ])
    assert _problems(model_dir, path) == []

    # Re-serve both arms; the loss is now a different loss.
    card = load_shipcard(path)
    record = card["slots"][UNIFORM_CONTROL_SLOT]
    record["uniform_control"] = _block(candidate=0.3000)
    record["control_arm"] = _control_arm()
    for slot in ("gold.kl",):
        card["slots"][slot]["metrics"]["kl_mean"] = 0.3000
        card["slots"][slot]["metrics"]["kl_confident_mean"] = 0.3000 * 0.95
    write_shipcard(path, card)

    problems = _problems(model_dir, path)
    assert any("does not survive a re-measurement" in p
               for p in problems), problems
    assert _publish(model_dir) == 1


def test_the_override_cannot_be_used_to_skip_the_measurement(tmp_path):
    model_dir, path = _built(tmp_path, measured=False)

    assert shipcard_cli([
        "override-control", str(path),
        "--reason", "r", "--authorized-by", "a",
        "--confirm-name", model_dir.name,
    ]) == 2
    assert "uniform_control_override" not in load_shipcard(path)
    assert _publish(model_dir) == 1


def test_an_override_pasted_onto_an_unserved_record_still_refuses(tmp_path):
    """Bypassing the CLI does not bypass the rule it enforces."""
    model_dir, path = _built(tmp_path, measured=False)
    card = load_shipcard(path)
    card["slots"][UNIFORM_CONTROL_SLOT]["override"] = {
        "schema": "prismaquant.uniform_control_override/1",
        "reason": "r", "authorized_by": "a",
        "confirmed_artifact_name": model_dir.name,
        "model_sha": card["model_sha"],
        "candidate_over_control": _ALLOCATED_KL / _CONTROL_KL,
        "stamped_at": "2026-09-03T00:00:00Z",
    }
    write_shipcard(path, card)

    problems = _problems(model_dir, path)
    assert any("never SERVED" in p for p in problems), problems
    assert _publish(model_dir) == 1


def test_an_override_does_not_forgive_a_control_that_is_not_byte_matched(
    tmp_path,
):
    block = _block()
    block["control"]["match"]["control_bits"] = 1800000000
    block["control"]["match"]["slack_bits"] = 1800000000 - 1761722368
    block["control"]["match"]["control_bpp"] = 1800000000 / 440401920
    model_dir, path = _write_tampered_block(tmp_path, block, candidate=_ALLOCATED_KL)
    card = load_shipcard(path)
    card["slots"][UNIFORM_CONTROL_SLOT]["override"] = {
        "schema": "prismaquant.uniform_control_override/1",
        "reason": "r", "authorized_by": "a",
        "confirmed_artifact_name": model_dir.name,
        "model_sha": card["model_sha"],
        "candidate_over_control": _ALLOCATED_KL / _CONTROL_KL,
        "stamped_at": "2026-09-03T00:00:00Z",
    }
    write_shipcard(path, card)

    problems = _problems(model_dir, path)
    assert any("The override on this record does not apply" in p
               for p in problems), problems
    assert _publish(model_dir) == 1


def test_the_override_refuses_when_there_is_nothing_to_override(tmp_path):
    model_dir, path = _built(tmp_path, candidate=0.1500)
    assert shipcard_cli([
        "override-control", str(path),
        "--reason", "r", "--authorized-by", "a",
        "--confirm-name", model_dir.name,
    ]) == 2


def test_override_control_refuses_an_empty_slot_without_writes(tmp_path, capsys):
    model_dir = _artifact(tmp_path)
    before = {p.name: p.read_bytes() for p in model_dir.iterdir()}

    assert shipcard_cli([
        "override-control", str(model_dir / "shipcard.json"),
        "--reason", "r", "--authorized-by", "a",
        "--confirm-name", model_dir.name,
    ]) == 2

    out = capsys.readouterr()
    assert out.out == ""
    assert out.err == (
        "[shipcard] REFUSED: no uniform_control record to override; "
        "fill the slot first (fill-control)\n")
    after = {p.name: p.read_bytes() for p in model_dir.iterdir()}
    assert after.keys() == before.keys()
    assert after == before


# ---------------------------------------------------------------------------
# The fill path
# ---------------------------------------------------------------------------
def test_the_override_survives_the_directory_being_renamed(tmp_path):
    """The re-typed basename is a stamp-time ceremony, not a verify-time key.

    ``--force-unverified`` checks the re-typed name against the directory at
    the moment of typing and never again; the override must do the same,
    because the publisher verifies a *snapshot copy* under a randomised name
    and a downloaded artifact sits wherever the downloader put it.  What the
    override binds to at verify time is the card: model_sha and the forgiven
    ratio.  Before this test, publishing any overridden artifact refused with
    "override confirms 'exported' but the artifact directory is
    '.prismaquant-publish-snapshot-…'".
    """
    model_dir, path = _built(tmp_path)
    assert shipcard_cli([
        "override-control", str(path),
        "--reason", "r", "--authorized-by", "a",
        "--confirm-name", model_dir.name,
    ]) == 0
    moved = tmp_path / "somewhere-else"
    model_dir.rename(moved)
    assert _problems(moved, moved / "shipcard.json") == []
    assert _publish(moved) == 0


def test_fill_control_closes_the_slot_from_two_measurements(tmp_path):
    model_dir = _artifact(tmp_path)
    path = _close_base_slots(model_dir, candidate_kl=0.1500)
    control_dir = _artifact(tmp_path, name="control", manifest_roles=_DEFAULT_CTRL_ROLES)

    block_path = tmp_path / "control_block.json"
    block_path.write_text(json.dumps(_block(candidate=0.1500)))
    record_path = tmp_path / "control_kl.json"
    record_path.write_text(json.dumps({
        "model": str(control_dir),
        "model_sha": compute_model_sha(control_dir),
        "weight_content_sha256": _DEFAULT_CTRL_WSHA,
        "kl_mean": _CONTROL_KL,
        "kl_confident_mean": _CONTROL_KL * 0.95,
        "n_positions": 4088, "n_samples": 8, "seqlen": 512,
        "score_positions": "all",
        "serve_fingerprint": _CONTROL_FINGERPRINT,
        "performance_stack_fingerprint": _CTRL_SM["performance_stack_fingerprint"],
        "serve_manifest": copy.deepcopy(_CTRL_SM),
        "git_commit": _FAKE_COMMIT,
        "spec_decode_detected": False,
        "tessera_serving_manifest_sha256": _DEFAULT_CTRL_MSHA,
        "teacher_payload_sha256": _TEACHER_SHA,
        "corpus_sha256": _CORPUS_SHA,
    }))

    assert shipcard_cli([
        "fill-control", str(path),
        "--control-block", str(block_path),
        "--control-record", str(record_path),
        "--tool", "test",
    ]) == 0
    _fill_census(path, model_dir)
    _fill_trace(path, model_dir)
    assert _problems(model_dir, path) == []
    assert _publish(model_dir) == 0


@pytest.mark.parametrize("schema", ["prismaquant.gold_record/1", "prismaquant.glm_tr3_gold_record.v1"])
def test_fill_control_replays_registered_producer_records(tmp_path, schema):
    model_dir = _artifact(tmp_path)
    path = _close_base_slots(model_dir, candidate_kl=0.1500)
    control_dir = _artifact(tmp_path, name="control", manifest_roles=_DEFAULT_CTRL_ROLES)
    arm = make_record(
        slot="gold.kl", tool="test", passed=True,
        model_sha=compute_model_sha(control_dir),
        metrics={**_gold_metrics(
            _CONTROL_KL,
            weight_sha=_DEFAULT_CTRL_WSHA,
            manifest_sha=_DEFAULT_CTRL_MSHA,
            serve_manifest=_CTRL_SM,
        )["gold.kl"]},
        spec_decode_detected=False, serve_fingerprint=_CONTROL_FINGERPRINT,
        git_commit=_FAKE_COMMIT,
        extra={"measurement_schema": schema, "measured_model": str(control_dir)},
    )
    block = tmp_path / "control_block.json"
    block.write_text(json.dumps(_block(candidate=0.1500)))
    record = tmp_path / "control_record.json"
    record.write_text(json.dumps(arm))
    assert shipcard_cli([
        "fill-control", str(path), "--control-block", str(block),
        "--control-record", str(record), "--control-model-dir", str(control_dir),
    ]) == 0
    assert load_shipcard(path)["slots"][UNIFORM_CONTROL_SLOT]["control_arm"] == arm



def test_fill_control_refuses_an_unserved_block_without_the_flag(tmp_path):
    model_dir = _artifact(tmp_path)
    path = _close_base_slots(model_dir)
    control_dir = _artifact(tmp_path, name="control")
    block_path = tmp_path / "control_block.json"
    block_path.write_text(json.dumps(_block(measured=False)))
    record_path = tmp_path / "control_kl.json"
    record_path.write_text(json.dumps({"model": str(control_dir)}))

    assert shipcard_cli([
        "fill-control", str(path),
        "--control-block", str(block_path),
        "--control-record", str(record_path),
    ]) == 2
    assert load_shipcard(path)["slots"].get(UNIFORM_CONTROL_SLOT) is None


def test_ship_gate_ledger_follows_the_producer_not_a_roster(monkeypatch):
    """Issue #171: the fixture asks the producer for its check names.

    Simulate the producer renaming a check: the ledger this fixture builds
    must carry the producer's new name. A roster restated from today's five
    names keeps the old one, so the card it builds silently stops matching
    what the producer files.
    """
    import dataclasses

    from prismaquant import validate_quantized_model as vqm

    real = vqm.check_mtp_acceptance

    def renamed(base_url, min_p0):
        return dataclasses.replace(
            real(base_url, min_p0), name="mtp_acceptance_v2")

    monkeypatch.setattr(vqm, "check_mtp_acceptance", renamed)
    ledger = _ship_gate_record("0" * 64, source="test")["metrics"]
    assert "mtp_acceptance_v2" in ledger
    assert "mtp_acceptance" not in ledger

@pytest.mark.parametrize("damage", ["schema", "slot", "path", "spec", "metric"])
def test_generic_control_producer_refuses_invalid_evidence_without_writing(tmp_path, damage):
    from prismaquant.shipcard import GOLD_PRODUCER_RECORD_SCHEMA
    model_dir = _artifact(tmp_path)
    path = _close_base_slots(model_dir, candidate_kl=0.1500)
    control_dir = _artifact(tmp_path, name="control", manifest_roles=_DEFAULT_CTRL_ROLES)
    arm = make_record(
        slot="gold.kl", tool="test", passed=True,
        model_sha=compute_model_sha(control_dir),
        metrics={**_gold_metrics(
            _CONTROL_KL,
            weight_sha=_DEFAULT_CTRL_WSHA,
            manifest_sha=_DEFAULT_CTRL_MSHA,
            serve_manifest=_CTRL_SM,
        )["gold.kl"]},
        spec_decode_detected=False, serve_fingerprint=_CONTROL_FINGERPRINT,
        git_commit=_FAKE_COMMIT,
        extra={"measurement_schema": GOLD_PRODUCER_RECORD_SCHEMA,
               "measured_model": str(control_dir)},
    )
    if damage == "schema":
        arm["measurement_schema"] = "arbitrary.producer/1"
    elif damage == "slot":
        arm["slot"] = "gold.ppl"
    elif damage == "path":
        arm["measured_model"] = str(model_dir)
    elif damage == "spec":
        arm["spec_decode_detected"] = None
    else:
        arm["metrics"]["score_positions"] = "final"
    block = tmp_path / "control_block.json"
    block.write_text(json.dumps(_block(candidate=0.1500)))
    record = tmp_path / "control_record.json"
    record.write_text(json.dumps(arm))
    before = path.read_bytes()
    assert shipcard_cli([
        "fill-control", str(path), "--control-block", str(block),
        "--control-record", str(record), "--control-model-dir", str(control_dir),
    ]) == 2
    assert path.read_bytes() == before


def test_override_preserves_measurement_written_during_confirmation(tmp_path, monkeypatch):
    import prismaquant.shipcard_cli as cli

    model_dir, path = _built(tmp_path)
    slot = "native_export.graph"
    record = copy.deepcopy(load_shipcard(path)["slots"][slot])
    record["detail"] = "Acknowledged during override confirmation"

    def confirm(*args):
        fill_slot(path, slot, record)
        return model_dir.name

    monkeypatch.setattr(cli, "_confirm_artifact_name", confirm)
    assert shipcard_cli([
        "override-control", str(path), "--reason", "r", "--authorized-by", "a",
    ]) == 0
    stored = load_shipcard(path)
    assert stored["slots"][slot] == record
    assert stored["uniform_control_override"] is True


def test_override_rechecks_current_measurement_after_confirmation(tmp_path, monkeypatch):
    import prismaquant.shipcard_cli as cli

    model_dir, path = _built(tmp_path)

    def confirm(*args):
        _fill_control(path, model_dir, block=_block(measured=False))
        return model_dir.name

    monkeypatch.setattr(cli, "_confirm_artifact_name", confirm)
    assert shipcard_cli([
        "override-control", str(path), "--reason", "r", "--authorized-by", "a",
    ]) == 2
    stored = load_shipcard(path)
    assert not uniform_control_summary(stored, model_dir=model_dir)["measured"]
    assert "uniform_control_override" not in stored


def _verify_report_block(cand_dir, ctrl_dir, *, candidate=_ALLOCATED_KL, control=_CONTROL_KL, cand_bits=32768, ctrl_bits=32768, params=8192):
    slack, rel = ctrl_bits - cand_bits, abs(ctrl_bits - cand_bits) / cand_bits
    return {"schema": "tessera.uniform_control.v1", "candidate_label": "allocated", "candidate_checkpoint": str(cand_dir), "control_checkpoint": str(ctrl_dir),
            "match": {"candidate_bits": cand_bits, "control_bits": ctrl_bits, "varying_params": params, "candidate_bpp": cand_bits / params, "control_bpp": ctrl_bits / params, "slack_bits": slack, "relative_slack": rel, "relative_slack_ppm": rel * 1e6, "max_relative_slack": [0, 1], "byte_matched": True, "fatter_arm": "control" if slack > 0 else ("candidate" if slack < 0 else "neither"), "control_is_no_larger": ctrl_bits <= cand_bits},
            "verdict": {"metric": "kl_vs_bf16", "measured": True, "candidate": candidate, "control": control, "candidate_over_control": (candidate / control if control > 0 else None), "candidate_over_control_status": "finite", "beat_control": (candidate < control if control > 0 else False)}}

def _write_kl_json(path, model_dir, kl, *, fp=_CONTROL_FINGERPRINT, producer_tool=None, gold_tool=None, serve_manifest=None, **extra):
    sm = (
        copy.deepcopy(serve_manifest)
        if serve_manifest is not None
        else _signed_serve_manifest(
            f"sess-{fp[:12]}",
            extra={"producer_identity": {"measurement_tool": producer_tool}} if producer_tool else None,
        )
    )
    payload = {
        "model": str(model_dir), "kl_mean": kl, "kl_confident_mean": kl * 0.95, "n_positions": 4088, "n_samples": 8,
        "seqlen": 512, "score_positions": "all",
        "serve_fingerprint": sm["serve_fingerprint"],
        "performance_stack_fingerprint": sm["performance_stack_fingerprint"],
        "serve_manifest": sm,
        "git_commit": _FAKE_COMMIT,
        "spec_decode_detected": False, "teacher_payload_sha256": _TEACHER_SHA, "corpus_sha256": _CORPUS_SHA, **extra,
    }
    if gold_tool:
        payload["gold_producer_identity"] = {"measurement_tool": gold_tool, "git_commit": _FAKE_COMMIT}
    path.write_text(json.dumps(payload))


def _snap_id(snap):
    return {"model_sha": snap["model_sha"], "weight_content_sha256": snap["weight_content_sha256"],
            "tessera_serving_manifest_sha256": snap["manifest_sha256"]}


def test_verify_report_manifest_bound_win_loss_rename_and_zero_slack(tmp_path, monkeypatch, capsys):
    import prismaquant.tessera_shipcard as ts

    seen_dom = []
    monkeypatch.setattr(ts, "check_uniform_control_dominance",
                        lambda g, q, ms, *, expected_control_bits=None: (seen_dom.append((g, q, ms, expected_control_bits)), None)[1])
    cand_roles = [{"tensor": "l0.a.weight", "rows": 64, "cols": 64, "grid": "E4M3", "q256": 1024, "wire_bytes": 2048},
                  {"tensor": "l0.b.weight", "rows": 64, "cols": 64, "grid": "E2M1x2", "q256": 896, "wire_bytes": 2048}]
    cand_dir, ctrl_dir = _artifact(tmp_path, name="cand", manifest_roles=cand_roles), _artifact(tmp_path, name="ctrl", manifest_roles=[dict(r, grid="E4M3", q256=1088) for r in cand_roles])
    cand_id, ctrl_id = _snap_id(snapshot_checkpoint_identity(cand_dir)), _snap_id(snapshot_checkpoint_identity(ctrl_dir))
    assert cand_id["model_sha"] == compute_model_sha(cand_dir) and len(ctrl_id["weight_content_sha256"]) == 64
    path, cand_kl, ctrl_kl, block_path = _close_base_slots(cand_dir, candidate_kl=0.1500), tmp_path / "cand_a.json", tmp_path / "ctrl_b.json", tmp_path / "vr.json"
    contract = {"measurement_fidelity": {"vocab": "full"}, "corpus_sha256": "c" * 64}
    _write_kl_json(cand_kl, cand_dir, 0.1500, fp=_FAKE_FINGERPRINT, gold_tool="measure_served_gold", **cand_id, **contract)
    _write_kl_json(ctrl_kl, ctrl_dir, _CONTROL_KL, gold_tool="measure_served_gold", **ctrl_id, **contract)
    assert shipcard_cli(["fill", str(path), "--slot", "gold.kl", "--record", str(cand_kl)]) == 0
    ctrl_moved = tmp_path / "ctrl-renamed"
    ctrl_dir.rename(ctrl_moved)  # cryptographic model_sha + weight + manifest sha survive control rename
    block_path.write_text(json.dumps(_verify_report_block(cand_dir, ctrl_moved, candidate=0.1500)))
    assert shipcard_cli(["fill-control", str(path), "--control-block", str(block_path), "--control-record", str(ctrl_kl), "--control-model-dir", str(ctrl_moved)]) == 0
    stdout, card = capsys.readouterr().out, load_shipcard(path)
    rec, summary = card["slots"][UNIFORM_CONTROL_SLOT], uniform_control_summary(card, model_dir=cand_dir)
    assert card["slots"]["gold.kl"]["tool"] == rec["control_arm"]["tool"] == "measure_served_gold"
    assert card["slots"]["gold.kl"]["metrics"]["corpus_sha256"] == "c" * 64 and rec["control_arm"]["metrics"]["measurement_fidelity"] == {"vocab": "full"}
    assert rec["manifest_binding"]["control_grid"] == "E4M3" and rec["manifest_binding"]["control_q256"] == 1088 and seen_dom == [("E4M3", 1088, [[64, 64, 2]], 32768)]
    assert rec["detail"] == summary["detail"] and summary["detail"] in stdout and "BEAT" in summary["detail"] and "exact byte match" in summary["detail"]
    _fill_census(path, cand_dir); _fill_trace(path, cand_dir)
    assert _problems(cand_dir, path) == [] and _publish(cand_dir) == 0
    moved = tmp_path / "cand-renamed"
    cand_dir.rename(moved)
    assert _problems(moved, moved / "shipcard.json") == [] and _publish(moved) == 0
    _close_base_slots(moved, candidate_kl=_ALLOCATED_KL)
    _write_kl_json(cand_kl, moved, _ALLOCATED_KL, fp=_FAKE_FINGERPRINT, producer_tool="measure_vllm_full_kl", **cand_id)
    _write_kl_json(ctrl_kl, ctrl_moved, _CONTROL_KL, producer_tool="measure_vllm_full_kl", **ctrl_id)
    assert shipcard_cli(["fill", str(moved / "shipcard.json"), "--slot", "gold.kl", "--record", str(cand_kl)]) == 0
    block_path.write_text(json.dumps(_verify_report_block(moved, ctrl_moved)))
    assert shipcard_cli(["fill-control", str(moved / "shipcard.json"), "--control-block", str(block_path), "--control-record", str(ctrl_kl), "--control-model-dir", str(ctrl_moved)]) == 0
    _fill_census(moved / "shipcard.json", moved); _fill_trace(moved / "shipcard.json", moved)
    probs = _problems(moved, moved / "shipcard.json")
    assert any("LOST to its byte-matched uniform control" in p and str(ctrl_moved) in p for p in probs) and all("None RNone" not in p for p in probs)
    assert shipcard_cli(["override-control", str(moved / "shipcard.json"), "--reason", "ok", "--authorized-by", "r", "--confirm-name", moved.name]) == 0
    assert _problems(moved, moved / "shipcard.json") == []


def test_verify_report_refuses_non_uniform_dominated_rounding_and_tampering(tmp_path, monkeypatch, capsys):
    import prismaquant.tessera_shipcard as ts
    from prismaquant.shipcard_slots import _finite_float, uniform_control_detail

    dom_val = [None]
    monkeypatch.setattr(ts, "check_uniform_control_dominance", lambda *a, **k: dom_val[0])
    cand_roles = [{"tensor": "l0.a.weight", "rows": 64, "cols": 64, "grid": "E4M3", "q256": 1024, "wire_bytes": 2048},
                  {"tensor": "l0.b.weight", "rows": 64, "cols": 64, "grid": "E2M1x2", "q256": 896, "wire_bytes": 2048}]
    nonuni_roles = [{**cand_roles[0], "q256": 1088}, {**cand_roles[1], "grid": "E4M3"}]
    cand_dir, ctrl_dir = _artifact(tmp_path, name="cand2", manifest_roles=cand_roles), _artifact(tmp_path, name="ctrl2", manifest_roles=nonuni_roles)
    path, ctrl_kl, block_path = _close_base_slots(cand_dir, candidate_kl=0.1500), tmp_path / "c.json", tmp_path / "b.json"
    block_path.write_text(json.dumps(_verify_report_block(cand_dir, ctrl_dir, candidate=0.1500)))
    _write_kl_json(ctrl_kl, ctrl_dir, _CONTROL_KL, **_snap_id(snapshot_checkpoint_identity(ctrl_dir)))
    fill_cmd = ["fill-control", str(path), "--control-block", str(block_path), "--control-record", str(ctrl_kl), "--control-model-dir", str(ctrl_dir)]
    assert shipcard_cli(fill_cmd) == 2 and "NOT uniform" in capsys.readouterr().err
    _write_manifest(ctrl_dir, roles=[dict(r, grid="E4M3", q256=1088) for r in cand_roles])
    ctrl_id = _snap_id(snapshot_checkpoint_identity(ctrl_dir))
    # Unbound legacy receipt, mismatched path/model_sha/weight/manifest all refuse at fill-control; relabel refuses in make_gold_record.
    for m_dir, kw in ((ctrl_dir, {}), (tmp_path / "wrong-dir", {**ctrl_id, "model_sha": None}),
                      (ctrl_dir, {**ctrl_id, "model_sha": "0" * 64}),
                      (ctrl_dir, {**ctrl_id, "weight_content_sha256": "3" * 64}),
                      (ctrl_dir, {**ctrl_id, "tessera_serving_manifest_sha256": "1" * 64})):
        _write_kl_json(ctrl_kl, m_dir, _CONTROL_KL, **{k: v for k, v in kw.items() if v is not None})
        assert shipcard_cli(fill_cmd) == 2
    pytest.raises(ValueError, make_gold_record, {"model": str(ctrl_dir), "spec_decode_detected": False, "kl_mean": 0.1, "n_positions": 8, "score_positions": "all"}, slot="gold.kl", model_sha=compute_model_sha(cand_dir), record_path=ctrl_kl, model_dir=cand_dir)
    _write_kl_json(ctrl_kl, ctrl_dir, _CONTROL_KL, **ctrl_id)
    # Non-boolean measured string ("false") & rounding reversal refused at fill-control without writing.
    str_blk = _verify_report_block(cand_dir, ctrl_dir, candidate=0.1500); str_blk["verdict"]["measured"] = "false"
    block_path.write_text(json.dumps(str_blk))
    assert shipcard_cli(fill_cmd) == 2
    rev_blk = _verify_report_block(cand_dir, ctrl_dir, candidate=0.19999999995, control=0.20000000005)
    block_path.write_text(json.dumps(rev_blk))
    _close_base_slots(cand_dir, candidate_kl=0.2000000001)
    _write_kl_json(ctrl_kl, ctrl_dir, 0.2000000000, **ctrl_id)
    assert shipcard_cli(fill_cmd) == 2
    _close_base_slots(cand_dir, candidate_kl=0.1500)
    _write_kl_json(ctrl_kl, ctrl_dir, _CONTROL_KL, **ctrl_id)
    block_path.write_text(json.dumps(_verify_report_block(cand_dir, ctrl_dir, candidate=0.1500)))
    dom_val[0] = 1090
    assert shipcard_cli(fill_cmd) == 2
    dom_val[0] = None
    assert shipcard_cli([*fill_cmd, "--tool", "test"]) == 0
    _fill_census(path, cand_dir); _fill_trace(path, cand_dir)
    # Symlink directory must fail closed in verify (Finding 7).
    sym = tmp_path / "cand-link"; sym.symlink_to(cand_dir)
    assert verify(load_shipcard(path), model_dir=sym)
    for fn, needle in ((lambda *a, **k: (_ for _ in ()).throw(ModuleNotFoundError("No module named 'tessera'", name="tessera")), "without installed tessera"),
                       (lambda *a, **k: 1090, "handicapped uniform arm")):
        monkeypatch.setattr(ts, "check_uniform_control_dominance", fn)
        assert any(needle in p for p in _problems(cand_dir, path))
    monkeypatch.setattr(ts, "check_uniform_control_dominance", lambda *a, **k: None)

    base_card = load_shipcard(path)
    nonuni_b64 = _encode_manifest_gzip_b64(_manifest_payload(nonuni_roles))
    nonuni_sha = _sha256(_manifest_payload(nonuni_roles))
    for mutate, needle in (
        (lambda c: c["slots"][UNIFORM_CONTROL_SLOT]["manifest_binding"].pop("control_dominated_by"), "control_dominated_by"),
        (lambda c: c["slots"][UNIFORM_CONTROL_SLOT]["manifest_binding"].__setitem__("control_manifest_gzip_b64", nonuni_b64), "!= control_manifest_sha256"),
        (lambda c: (c["slots"][UNIFORM_CONTROL_SLOT]["manifest_binding"].update({"control_manifest_gzip_b64": nonuni_b64, "control_manifest_sha256": nonuni_sha}),
                    c["slots"][UNIFORM_CONTROL_SLOT]["control_arm"]["metrics"].__setitem__("tessera_serving_manifest_sha256", nonuni_sha)), "NOT uniform"),
        (lambda c: c["slots"][UNIFORM_CONTROL_SLOT]["control_arm"]["metrics"].pop("weight_content_sha256"), "carries no weight_content_sha256"),
        (lambda c: c["slots"][UNIFORM_CONTROL_SLOT]["control_arm"]["metrics"].pop("tessera_serving_manifest_sha256"), "carries no tessera_serving_manifest_sha256"),
        (lambda c: c["slots"]["gold.kl"]["metrics"].__setitem__("tessera_serving_manifest_sha256", "9" * 64), "tessera_serving_manifest_sha256"),
        (lambda c: c["slots"][UNIFORM_CONTROL_SLOT].pop("manifest_binding"), "carries no manifest_binding"),
        (lambda c: (c["slots"]["gold.kl"]["metrics"].__setitem__("kl_mean", 0.2000000001), c["slots"][UNIFORM_CONTROL_SLOT]["control_arm"]["metrics"].__setitem__("kl_mean", 0.2000000000),
                    c["slots"][UNIFORM_CONTROL_SLOT]["uniform_control"]["verdict"].update({"candidate": 0.19999999995, "control": 0.20000000005, "candidate_over_control": 0.19999999995 / 0.20000000005, "beat_control": True})), "disagree with authoritative gold"),
        (lambda c: c["slots"][UNIFORM_CONTROL_SLOT]["uniform_control"]["verdict"].__setitem__("measured", "false"), "JSON boolean"),
        (lambda c: c["slots"][UNIFORM_CONTROL_SLOT]["uniform_control"].__setitem__("match", c["slots"][UNIFORM_CONTROL_SLOT]["uniform_control"]["match"] | {"candidate_bpp": "bad"}), "candidate_bpp='bad'"),
        (lambda c: c["slots"][UNIFORM_CONTROL_SLOT].__setitem__("uniform_control", {"schema": "tessera.uniform_control.v1", "control": {"match": []}, "verdict": _block(candidate=0.1500)["verdict"]}), "'control.match' field is not an object"),
        (lambda c: c["slots"][UNIFORM_CONTROL_SLOT]["uniform_control"].update({**_block(candidate=0.1500), "candidate_checkpoint": str(cand_dir)}), "ambiguous"),
    ):
        c = copy.deepcopy(base_card); mutate(c)
        assert any(needle in p for p in verify(c, model_dir=cand_dir)), needle
    # Equal-length weight tamper on disk refuses verify (Finding 1); override refuses unresolved non-loss problems (Finding 6).
    tampered_dir = _artifact(tmp_path, name="cand3", manifest_roles=cand_roles)
    t_path = _close_base_slots(tampered_dir, candidate_kl=_ALLOCATED_KL)
    t_card = load_shipcard(t_path)
    t_card["slots"][UNIFORM_CONTROL_SLOT] = copy.deepcopy(base_card["slots"][UNIFORM_CONTROL_SLOT])
    t_card["slots"][UNIFORM_CONTROL_SLOT]["uniform_control"]["verdict"].update({"candidate": _ALLOCATED_KL, "candidate_over_control": _ALLOCATED_KL / _CONTROL_KL, "beat_control": False})
    t_card["slots"][UNIFORM_CONTROL_SLOT]["passed"] = False
    write_shipcard(t_path, t_card)
    assert shipcard_cli(["override-control", str(t_path), "--reason", "r", "--authorized-by", "a", "--confirm-name", tampered_dir.name]) == 2
    assert "uniform_control_override" not in load_shipcard(t_path)
    eq_dir = _artifact(tmp_path, name="eqtamper", manifest_roles=cand_roles)
    (eq_dir / "weight_content_manifest.json").unlink(missing_ok=True)
    eq_orig = (eq_dir / "model-00001-of-00001.safetensors").read_bytes()
    eq_card = copy.deepcopy(base_card)
    eq_card.pop("weight_stat_attestation", None)
    eq_wsha = _weight_sha(eq_orig)
    eq_card["model_sha"] = compute_model_sha(eq_dir)
    eq_card["slots"]["gold.kl"]["model_sha"] = eq_card["model_sha"]
    eq_card["slots"]["gold.kl"]["metrics"]["weight_content_sha256"] = eq_wsha
    eq_card["slots"][UNIFORM_CONTROL_SLOT]["manifest_binding"]["candidate_weight_content_sha256"] = eq_wsha
    (eq_dir / "model-00001-of-00001.safetensors").write_bytes(b"X" * len(eq_orig))
    assert any("weight_content_sha256" in p for p in verify(eq_card, model_dir=eq_dir, required=["uniform_control"]))
    # control_kl == 0 (unbounded / undefined) is a valid measured loss & overridable (Finding 10).
    for cand_v, status in ((0.14, "unbounded"), (0.0, "undefined")):
        _close_base_slots(cand_dir, candidate_kl=cand_v)
        _write_kl_json(ctrl_kl, ctrl_dir, 0.0, **ctrl_id)
        zblk = _verify_report_block(cand_dir, ctrl_dir, candidate=cand_v, control=0.0)
        zblk["verdict"].update({"candidate_over_control": None, "candidate_over_control_status": status, "beat_control": False})
        block_path.write_text(json.dumps(zblk))
        assert shipcard_cli([*fill_cmd, "--tool", "test"]) == 0
        _fill_census(path, cand_dir); _fill_trace(path, cand_dir)
        assert any("LOST to its byte-matched uniform control" in p and status in p for p in _problems(cand_dir, path))
        assert shipcard_cli(["override-control", str(path), "--reason", "z", "--authorized-by", "a", "--confirm-name", cand_dir.name]) == 0
        assert _problems(cand_dir, path) == []
    # Oversized KL integer in verify_gold_record must not raise OverflowError (Finding 12).
    huge_rec = copy.deepcopy(base_card["slots"]["gold.kl"]); huge_rec["metrics"]["kl_mean"] = 10 ** 400
    assert any("finite non-negative" in p for p in verify_gold_record("gold.kl", huge_rec))
    assert _finite_float(10 ** 400) is None
    big = _block(candidate=0.1500); big["control"]["match"]["control_bits"] = 10 ** 400
    assert "ppm (control arm fatter)" in uniform_control_detail(big)
    for kind in ("symlink", "fifo"):
        d = _artifact(tmp_path, name=kind, manifest_roles=False); target = d / "tessera_serving_manifest.json"
        target.symlink_to(ctrl_dir / "tessera_serving_manifest.json") if kind == "symlink" else os.mkfifo(target)
        block_path.write_text(json.dumps(_verify_report_block(cand_dir, d, candidate=0.1500)))
        assert shipcard_cli([*fill_cmd[:-1], str(d)]) == 2


def test_sliced_padded_dense_manifest_replay_and_real_dominance(tmp_path, monkeypatch):
    from prismaquant.shipcard_slots import _read_serving_manifest_summary, build_uniform_control_manifest_binding

    sliced_ctrl = [{"tensor": "l0.w.weight", "role": f"s{i}", "rows": 64, "cols": 256, "row_offset": i * 64, "source_rows": 128,
                    "padding_rows": 0, "grid": "E4M3", "q256": 1024, "wire_bytes": 24704} for i in (0, 1)]
    cand_dir, ctrl_dir = _artifact(tmp_path, name="sl-cand", manifest_roles=[dict(sliced_ctrl[0], q256=1023), dict(sliced_ctrl[1])]), _artifact(tmp_path, name="sl-ctrl", manifest_roles=sliced_ctrl)
    summary = _read_serving_manifest_summary(ctrl_dir, where="ctrl")
    assert summary["total_bits"] == 395264 and summary["total_params"] == 32768 and summary["shape_multiset"] == [[64, 256, 2]] and summary["tensor_shapes"] == {"l0.w.weight": (128, 256)}
    pad_role = {"tensor": "l0.p.weight", "rows": 64, "cols": 256, "row_offset": 0, "source_rows": 60, "padding_rows": 4, "grid": "E4M3", "q256": 1024, "wire_bytes": 24704}
    pad_dir = _artifact(tmp_path, name="pad", manifest_roles=[pad_role])
    pad_s = _read_serving_manifest_summary(pad_dir, where="pad")
    assert pad_s["encoded_params"] == 64 * 256 and pad_s["covered_source_params"] == 60 * 256 and pad_s["total_params"] == 60 * 256 and pad_s["tensor_shapes"] == {"l0.p.weight": (60, 256)}
    # Missing source_rows on padded role & logical data-shape mismatch (60 vs 64) refuse (Finding 9).
    pytest.raises(ValueError, _read_serving_manifest_summary, _artifact(tmp_path, name="bad-pad", manifest_roles=[{k: v for k, v in pad_role.items() if k != "source_rows"}]), where="bad-pad")
    unpad_dir = _artifact(tmp_path, name="unpad", manifest_roles=[{"tensor": "l0.p.weight", "rows": 64, "cols": 256, "grid": "E4M3", "q256": 1023, "wire_bytes": 24704}])
    pytest.raises(ValueError, build_uniform_control_manifest_binding, _verify_report_block(unpad_dir, pad_dir, cand_bits=197632, ctrl_bits=197632, params=16384),
                  model_dir=unpad_dir, control_model_dir=pad_dir,
                  candidate_weight_content_sha256=snapshot_checkpoint_identity(unpad_dir)["weight_content_sha256"],
                  control_weight_content_sha256=snapshot_checkpoint_identity(pad_dir)["weight_content_sha256"])
    pytest.raises(ValueError, _read_serving_manifest_summary, _artifact(tmp_path, name="bad-sl", manifest_roles=[dict(sliced_ctrl[0]), dict(sliced_ctrl[1], row_offset=32)]), where="bad")
    import importlib.util

    monkeypatch.undo()
    blk = _verify_report_block(cand_dir, ctrl_dir, cand_bits=395264, ctrl_bits=395264, params=32768)
    cw, rw = snapshot_checkpoint_identity(cand_dir)["weight_content_sha256"], snapshot_checkpoint_identity(ctrl_dir)["weight_content_sha256"]
    if importlib.util.find_spec("tessera") is None:
        pytest.raises(ValueError, build_uniform_control_manifest_binding, blk, model_dir=cand_dir, control_model_dir=ctrl_dir, candidate_weight_content_sha256=cw, control_weight_content_sha256=rw)
    else:
        bound = build_uniform_control_manifest_binding(blk, model_dir=cand_dir, control_model_dir=ctrl_dir, candidate_weight_content_sha256=cw, control_weight_content_sha256=rw)
        assert bound["control_shape_multiset"] == [[64, 256, 2]] and bound["control_dominated_by"] is None and bound["control_manifest_gzip_b64"]


def test_round5_serving_stack_parity_and_tamper_refusal(tmp_path):
    """Finding 4: candidate & control arms must run on the same validated serving stack & image."""
    model_dir, path = _built(tmp_path, candidate=0.1500)
    base = load_shipcard(path)
    assert verify(base, model_dir=model_dir) == []

    # Mismatched performance_stack_fingerprint (different serve argv)
    diff_sm = _signed_serve_manifest("ctrl-diff", normalized_performance_argv=["vllm", "serve", "<arm>", "--enforce-eager"])
    c = copy.deepcopy(base)
    c["slots"][UNIFORM_CONTROL_SLOT]["control_arm"]["serve_fingerprint"] = diff_sm["serve_fingerprint"]
    c["slots"][UNIFORM_CONTROL_SLOT]["control_arm"]["metrics"]["serve_manifest"] = diff_sm
    c["slots"][UNIFORM_CONTROL_SLOT]["control_arm"]["metrics"]["performance_stack_fingerprint"] = diff_sm["performance_stack_fingerprint"]
    assert any("serving stack mismatch" in p for p in verify(c, model_dir=model_dir))

    # Mismatched serving image
    img_sm = _signed_serve_manifest("ctrl-img", image="vllm-tessera@sha256:" + "9" * 64)
    c = copy.deepcopy(base)
    c["slots"][UNIFORM_CONTROL_SLOT]["control_arm"]["serve_fingerprint"] = img_sm["serve_fingerprint"]
    c["slots"][UNIFORM_CONTROL_SLOT]["control_arm"]["metrics"]["serve_manifest"] = img_sm
    c["slots"][UNIFORM_CONTROL_SLOT]["control_arm"]["metrics"]["performance_stack_fingerprint"] = img_sm["performance_stack_fingerprint"]
    probs = verify(c, model_dir=model_dir)
    assert any("serving image mismatch" in p for p in probs)

    # Tampered serve_manifest field (stale serve_fingerprint / performance_stack_fingerprint)
    c = copy.deepcopy(base)
    c["slots"][UNIFORM_CONTROL_SLOT]["control_arm"]["metrics"]["serve_manifest"]["gpu_name"] = "TAMPERED"
    probs = verify(c, model_dir=model_dir)
    assert any("stale or tampered" in p for p in probs)

    # Missing embedded serve_manifest
    c = copy.deepcopy(base)
    c["slots"]["gold.kl"]["metrics"].pop("serve_manifest")
    assert any("missing embedded serve_manifest" in p for p in verify(c, model_dir=model_dir))

    # Tampered native_extension_status disagrees with resident_extensions
    bad_ext = copy.deepcopy(_CTRL_SM)
    bad_ext["native_extension_status"] = [{"module_name_prefix": "unknown.ext", "resident": True}]
    bad_ext["serve_fingerprint"] = _serve_manifest_fingerprint(bad_ext)
    c = copy.deepcopy(base)
    c["slots"][UNIFORM_CONTROL_SLOT]["control_arm"]["serve_fingerprint"] = bad_ext["serve_fingerprint"]
    c["slots"][UNIFORM_CONTROL_SLOT]["control_arm"]["metrics"]["serve_manifest"] = bad_ext
    assert any("native_extension_status" in p for p in verify(c, model_dir=model_dir))


def test_round5_failed_candidate_gold_kl_refused_at_fill_and_override(tmp_path):
    """Finding 7: failed/invalid candidate gold.kl cannot enter fill-control or override-control."""
    cand_roles = [{"tensor": "l0.a.weight", "rows": 64, "cols": 64, "grid": "E4M3", "q256": 1024, "wire_bytes": 2048}]
    cand_dir = _artifact(tmp_path, name="f7-cand", manifest_roles=cand_roles)
    ctrl_dir = _artifact(tmp_path, name="f7-ctrl", manifest_roles=[dict(cand_roles[0], q256=1088)])
    path = _close_base_slots(cand_dir, candidate_kl=0.1500)
    cand_id = _snap_id(snapshot_checkpoint_identity(cand_dir))
    ctrl_id = _snap_id(snapshot_checkpoint_identity(ctrl_dir))
    cand_kl = tmp_path / "cand_kl.json"
    ctrl_kl = tmp_path / "ctrl_kl.json"
    block_path = tmp_path / "block.json"
    _write_kl_json(cand_kl, cand_dir, 0.1500, fp=_FAKE_FINGERPRINT, **cand_id)
    _write_kl_json(ctrl_kl, ctrl_dir, _CONTROL_KL, fp=_CONTROL_FINGERPRINT, **ctrl_id)
    block_path.write_text(json.dumps(_verify_report_block(cand_dir, ctrl_dir, candidate=0.1500, cand_bits=16384, ctrl_bits=16384, params=4096)))

    # Mark candidate gold.kl failed via `shipcard_cli fill --failed`
    assert shipcard_cli(["fill", str(path), "--slot", "gold.kl", "--record", str(cand_kl), "--failed"]) == 0
    assert load_shipcard(path)["slots"]["gold.kl"]["passed"] is False
    assert shipcard_cli([
        "fill-control", str(path), "--control-block", str(block_path),
        "--control-record", str(ctrl_kl), "--control-model-dir", str(ctrl_dir),
    ]) == 2
    assert load_shipcard(path)["slots"].get(UNIFORM_CONTROL_SLOT) is None

    # Now build a losing card, then flip gold.kl passed=False -> override-control and verify MUST refuse
    loss_root = tmp_path / "loss"
    loss_root.mkdir()
    loss_dir, loss_path = _built(loss_root)
    card = load_shipcard(loss_path)
    card["slots"]["gold.kl"]["passed"] = False
    write_shipcard(loss_path, card)
    assert any("candidate gold.kl did not pass" in p for p in _problems(loss_dir, loss_path))
    assert shipcard_cli([
        "override-control", str(loss_path), "--reason", "r",
        "--authorized-by", "a", "--confirm-name", loss_dir.name,
    ]) == 2
    assert "uniform_control_override" not in load_shipcard(loss_path)


#: The Tessera planner's match for a GLM NoPE ``kv_a_proj_with_mqa`` of 60 x 256
#: at E4M3 R1024 (pinned by test_tessera_plan_writer): wire bits of the padded
#: 64 x 256 encode, bpp over the 15,360 source parameters.
PADDED_PLANNER_MATCH = {"candidate_bits": 197632, "control_bits": 197632, "varying_params": 15360}


def test_round5_padded_dense_end_to_end_fill_and_verify(tmp_path):
    """Finding 8: padded 60->64 x 256 separates encoded_params (16384) from covered_source_params (15360).

    Round 6 item 8: ``PADDED_PLANNER_MATCH`` is the planner's own block for
    this role (test_tessera_plan_writer pins it), so the planner's numbers are
    the ones fill-control and verify accept.
    """
    planned = PADDED_PLANNER_MATCH
    tensor = "model.layers.0.self_attn.kv_a_proj_with_mqa.weight"
    cand_role = {"tensor": tensor, "rows": 64, "cols": 256, "row_offset": 0,
                 "source_rows": 60, "padding_rows": 4, "grid": "E4M3", "q256": 1023, "wire_bytes": 24704}
    ctrl_role = {**cand_role, "q256": 1024}
    cand_dir = _artifact(tmp_path, name="pad-cand", manifest_roles=[cand_role])
    ctrl_dir = _artifact(tmp_path, name="pad-ctrl", manifest_roles=[ctrl_role])
    path = _close_base_slots(cand_dir, candidate_kl=0.1400)
    cand_id = _snap_id(snapshot_checkpoint_identity(cand_dir))
    ctrl_id = _snap_id(snapshot_checkpoint_identity(ctrl_dir))
    cand_kl, ctrl_kl, block_path = tmp_path / "p_cand.json", tmp_path / "p_ctrl.json", tmp_path / "p_blk.json"
    _write_kl_json(cand_kl, cand_dir, 0.1400, fp=_FAKE_FINGERPRINT, gold_tool="measure_served_gold", **cand_id)
    _write_kl_json(ctrl_kl, ctrl_dir, _CONTROL_KL, fp=_CONTROL_FINGERPRINT, gold_tool="measure_served_gold", **ctrl_id)
    assert shipcard_cli(["fill", str(path), "--slot", "gold.kl", "--record", str(cand_kl)]) == 0

    # Wrong varying_params=16384 (encoded_params) must be refused; 15360 (source_rows*cols) passes!
    block_path.write_text(json.dumps(_verify_report_block(
        cand_dir, ctrl_dir, candidate=0.1400, cand_bits=197632, ctrl_bits=197632, params=64 * 256)))
    assert shipcard_cli([
        "fill-control", str(path), "--control-block", str(block_path),
        "--control-record", str(ctrl_kl), "--control-model-dir", str(ctrl_dir),
    ]) == 2

    block_path.write_text(json.dumps(_verify_report_block(
        cand_dir, ctrl_dir, candidate=0.1400, cand_bits=planned["candidate_bits"],
        ctrl_bits=planned["control_bits"], params=planned["varying_params"])))
    assert shipcard_cli([
        "fill-control", str(path), "--control-block", str(block_path),
        "--control-record", str(ctrl_kl), "--control-model-dir", str(ctrl_dir),
    ]) == 0
    _fill_census(path, cand_dir)
    _fill_trace(path, cand_dir)
    assert _problems(cand_dir, path) == []


def test_round6_30840_role_card_offloads_census_and_control_to_content_addressed_sidecars(tmp_path, monkeypatch):
    """A complete scoped MoE card (route.census v2 + uniform_control) at 30,840 roles fits 256 KiB."""
    import prismaquant.tessera_shipcard as ts
    from prismaquant import shipcard_rs

    n_roles = 30840
    cand_roles = [
        {"tensor": f"model.layers.{i // 256}.experts.e{i % 256}.w{i % 3}.weight",
         "role": f"r{i}", "rows": 64, "cols": 64, "grid": "E4M3",
         "q256": 1005 if i % 2 == 0 else 1007, "wire_bytes": 2048}
        for i in range(n_roles)
    ]
    cand_dir = _artifact(tmp_path, name="moe-cand", manifest_roles=cand_roles)
    ctrl_dir = _artifact(tmp_path, name="moe-ctrl", manifest_roles=[{**r, "q256": 1006} for r in cand_roles])
    sha_before = compute_model_sha(cand_dir)
    path = _close_base_slots(cand_dir, candidate_kl=0.1400)
    cand_id = _snap_id(snapshot_checkpoint_identity(cand_dir))
    ctrl_id = _snap_id(snapshot_checkpoint_identity(ctrl_dir))
    cand_kl, ctrl_kl, block_path = tmp_path / "m_cand.json", tmp_path / "m_ctrl.json", tmp_path / "m_blk.json"
    _write_kl_json(cand_kl, cand_dir, 0.1400, fp=_FAKE_FINGERPRINT, gold_tool="measure_served_gold", **cand_id)
    _write_kl_json(ctrl_kl, ctrl_dir, _CONTROL_KL, fp=_CONTROL_FINGERPRINT, gold_tool="measure_served_gold", **ctrl_id)
    assert shipcard_cli(["fill", str(path), "--slot", "gold.kl", "--record", str(cand_kl)]) == 0
    bits, params = n_roles * 2048 * 8, n_roles * 64 * 64
    block_path.write_text(json.dumps(_verify_report_block(
        cand_dir, ctrl_dir, candidate=0.1400, cand_bits=bits, ctrl_bits=bits, params=params)))
    assert shipcard_cli([
        "fill-control", str(path), "--control-block", str(block_path),
        "--control-record", str(ctrl_kl), "--control-model-dir", str(ctrl_dir),
    ]) == 0
    # The production v2 census embeds the whole serving manifest in its binding.
    # Its replay (check_scoped_route_receipt) is covered by
    # test_tessera_scoped_route_receipt.py; here it is a pure function of the
    # carried bytes, so the test sees exactly what the card and sidecar carry.
    seen = []

    def scoped(census, binding, *, build, model_dir=None):
        seen.append(len(binding["manifest_json"]))
        assert binding["manifest_json"] == (pathlib.Path(model_dir) / "tessera_serving_manifest.json").read_text()
        return {"served_routes": ["TESSERA_E4M3"], "served_decoders": ["native"], "n_records": n_roles,
                "detail": "scoped census agrees", "census_sha": _sha256(json.dumps(census, sort_keys=True).encode())}

    monkeypatch.setattr("prismaquant.tessera_route_receipt.check_scoped_route_receipt", scoped)
    census = {"schema": "fixture", "records": {f"m{i}": {"decoder": "native"} for i in range(n_roles)}}
    binding = {"layer_config_json": "{}", "config_json": (cand_dir / "config.json").read_text(),
               "manifest_json": (cand_dir / "tessera_serving_manifest.json").read_text()}
    fill_slot(path, ROUTE_CENSUS_SLOT, ts.make_route_census_record(
        tool="test", model_sha=sha_before, route_records=census, binding=binding,
        build=load_shipcard(path).get("build"), model_dir=cand_dir))
    _fill_trace(path, cand_dir)

    sidecars = sorted(p.name for p in cand_dir.iterdir() if p.name.endswith(".json.gz"))
    assert [name.split(".")[0] for name in sidecars] == ["route_census_manifest", "uniform_control_manifest"]
    assert path.stat().st_size <= SHIPCARD_RESERVED_BYTES
    assert compute_model_sha(cand_dir) == sha_before
    stored = load_shipcard(path)["slots"]
    assert {stored[s]["record_sidecar"]["name"] for s in (ROUTE_CENSUS_SLOT, UNIFORM_CONTROL_SLOT)} == set(sidecars)
    assert "route_census" not in stored[ROUTE_CENSUS_SLOT]
    assert "control_manifest_gzip_b64" not in stored[UNIFORM_CONTROL_SLOT]["manifest_binding"]
    assert _problems(cand_dir, path) == [] and seen
    if shipcard_rs.shipcard_engine() is not None:
        assert shipcard_rs.native_or_reference(
            shipcard_rs.shipcard_engine(), "identity", lambda: None,
            root=cand_dir, scopes=[[False, False, False]])[0] == sha_before

    moved = tmp_path / "moe-cand-moved"
    cand_dir.rename(moved)
    assert _problems(moved, moved / "shipcard.json") == []
    census_side = moved / sidecars[0]
    original = census_side.read_bytes()
    census_side.write_bytes(b"corrupt")
    assert any("do not match its SHA-256 name" in p for p in _problems(moved, moved / "shipcard.json"))
    census_side.unlink()
    assert any("missing record sidecar" in p for p in _problems(moved, moved / "shipcard.json"))
    census_side.symlink_to(tmp_path / "elsewhere.gz")
    (tmp_path / "elsewhere.gz").write_bytes(original)
    assert _problems(moved, moved / "shipcard.json")
    census_side.unlink()
    census_side.write_bytes(original)
    stray = moved / f"route_census_manifest.{'0' * 64}.json.gz"
    stray.write_bytes(original)
    assert any("unreferenced record sidecar" in p for p in _problems(moved, moved / "shipcard.json"))
    _fill_trace(moved / "shipcard.json", moved)  # any card write removes residue
    assert not stray.exists() and _problems(moved, moved / "shipcard.json") == []


def test_round6_card_and_sidecar_flip_in_one_rename(tmp_path, monkeypatch):
    """Item 10: at every step of a sidecar-bearing write the visible card names sidecars that exist."""
    import prismaquant.shipcard as sc
    import prismaquant.shipcard_slots as slots_mod

    model_dir, path = _built(tmp_path, candidate=0.1500)
    record = load_shipcard(path)["slots"][UNIFORM_CONTROL_SLOT]
    monkeypatch.setattr(slots_mod, "INLINE_RECORD_FIELDS_MAX_BYTES", 0)

    def sidecars():
        return {p.name for p in model_dir.iterdir() if slots_mod.is_record_sidecar_name(p.name)}

    def named():
        return {slots_mod.record_sidecar_name(r) for r in load_shipcard(path)["slots"].values()} - {None}

    observed = []
    real = sc._publish_card_bytes

    def publish(out, card, **kw):
        observed.append(named() <= sidecars())   # old card, new sidecar already in place
        result = real(out, card, **kw)
        observed.append(named() <= sidecars())   # new card, old sidecar not yet removed
        return result

    monkeypatch.setattr(sc, "_publish_card_bytes", publish)
    for detail in ("first", "second"):
        sc.fill_uniform_control_slot(path, build_record=lambda card, d=detail: {**record, "detail": d})
    assert observed == [True] * 4 and sidecars() == named() and len(named()) == 1
    before = sidecars()
    monkeypatch.setattr(sc, "_publish_card_bytes", lambda *a, **k: (_ for _ in ()).throw(OSError("crash")))
    with pytest.raises(OSError):
        sc.fill_uniform_control_slot(path, build_record=lambda card: {**record, "detail": "third"})
    assert sidecars() == before == named()
    assert _problems(model_dir, path) == []


def test_round5_snapshot_required_slots_single_stat_and_no_proc_fd(tmp_path, monkeypatch):
    """Findings 11, 12, and zero /proc/self/fd in shipcard.py / shipcard_slots.py."""
    import ast
    import prismaquant.shipcard as sc

    model_dir, path = _built(tmp_path, candidate=0.1500)
    card = load_shipcard(path)
    problems, resolved = verify_with_resolved_slots(card, model_dir=model_dir)
    assert problems == []
    assert UNIFORM_CONTROL_SLOT in resolved and set(REQUIRED_SLOTS) <= set(resolved)

    # Finding 12: _weight_content_sha256_from_dir_fd reuses signatures from assert_weight_stat_attestation
    dir_fd, _root_id = sc._open_artifact_directory(model_dir)
    try:
        sigs = assert_weight_stat_attestation(card, model_dir, _dir_fd=dir_fd, _return_signatures=True)
        assert isinstance(sigs, dict) and "model-00001-of-00001.safetensors" in sigs
        saw_return_flag = []
        orig_attest = sc.assert_weight_stat_attestation

        def spy_attest(*args, **kwargs):
            saw_return_flag.append(kwargs.get("_return_signatures"))
            return orig_attest(*args, **kwargs)

        monkeypatch.setattr(sc, "assert_weight_stat_attestation", spy_attest)
        wsha, wstats = sc._weight_content_sha256_from_dir_fd(
            dir_fd, model_dir, where=str(model_dir), card=card, require_weight_manifest=True
        )
        assert saw_return_flag == [True]
        assert wsha and wstats["model-00001-of-00001.safetensors"] == ("reg", sigs["model-00001-of-00001.safetensors"])
    finally:
        os.close(dir_fd)

    # Zero /proc/self/fd string literals in executable AST of shipcard.py and shipcard_slots.py
    import prismaquant.shipcard_slots as sc_slots

    for mod in (sc, sc_slots):
        src_path = pathlib.Path(mod.__file__)
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
                # Skip docstring expression node
                if (
                    node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)
                ):
                    node.body[0].value.value = ""
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert "/proc/self/fd" not in node.value, f"forbidden /proc/self/fd in {src_path.name}: {node.value!r}"
                assert "/proc/" not in node.value, f"forbidden /proc/ in {src_path.name}: {node.value!r}"


def test_round5_malformed_gzip_unhashable_rung_and_forged_detail(tmp_path):
    """Findings 13 & 14: corrupt zlib / bad rung types raise ValueError; forged verdict detail is ignored."""
    import base64
    from prismaquant.shipcard_slots import uniform_control_detail

    # Corrupt / truncated gzip -> ValueError (never raw zlib.error / EOFError / BadGzipFile)
    for bad_raw in (b"not-gzip", b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\x03\x01\xff"):
        with pytest.raises(ValueError):
            _gunzip_manifest_bytes(bad_raw, where="test")
        with pytest.raises(ValueError):
            _decode_manifest_gzip_b64(base64.b64encode(bad_raw).decode("ascii"), where="test")

    # Corrupt inline gzip in a card produces a clean verify problem, never an unhandled exception
    model_dir, path = _built(tmp_path, candidate=0.1500)
    card = load_shipcard(path)
    card["slots"][UNIFORM_CONTROL_SLOT]["manifest_binding"]["control_manifest_gzip_b64"] = (
        base64.b64encode(b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\x03\x01\xff").decode("ascii")
    )
    probs = verify(card, model_dir=model_dir)
    assert any("cannot gunzip" in p for p in probs), probs

    # Non-hashable / invalid grid or q256 raises ValueError (never TypeError: unhashable type)
    for bad_grid, bad_q256 in ((["E4M3"], 1024), ({"g": 1}, 1024), ("", 1024), ("E4M3", True), ("E4M3", ["1024"]), ("E4M3", 0)):
        raw = json.dumps({
            "modules": {"m": {"roles": [{"tensor": "w.weight", "rows": 64, "cols": 64,
                                         "grid": bad_grid, "q256": bad_q256, "wire_bytes": 2048}]}},
            "totals": {"quantized_params": 4096},
        }).encode()
        with pytest.raises(ValueError):
            _parse_serving_manifest_bytes(raw, where="test")

    # Finding 14: forged verdict["detail"] on a measured losing block is never trusted
    losing = _block(candidate=_ALLOCATED_KL, control=_CONTROL_KL)
    losing["verdict"]["detail"] = "FORGED BEAT control by 100x"
    detail = uniform_control_detail(losing)
    assert "FORGED" not in detail
    assert "DID NOT BEAT" in detail


def test_round6_unresolvable_lane_slots_and_foreign_gold_fail_closed(tmp_path, monkeypatch):
    """Items 1 and 4a: verify never drops to the base slots; fill never trusts the receipt's path."""
    import prismaquant.shipcard as sc

    model_dir, path = _built(tmp_path, candidate=0.1500)
    with monkeypatch.context() as m:
        m.setattr(sc, "lane_slot_verifiers", lambda: {})
        assert shipcard_cli(["verify", str(path)]) == 1
    other = _artifact(tmp_path, name="other")
    receipt = tmp_path / "foreign.json"
    _write_kl_json(receipt, other, 0.1, **_snap_id(snapshot_checkpoint_identity(other)))
    before = load_shipcard(path)["slots"]["gold.kl"]
    assert shipcard_cli(["fill", str(path), "--slot", "gold.kl", "--record", str(receipt)]) == 2
    assert shipcard_cli(["fill", str(path), "--slot", "gold.kl", "--record", str(receipt),
                         "--model-dir", str(other)]) == 2
    assert load_shipcard(path)["slots"]["gold.kl"] == before


def test_round6_replays_bind_every_content_digest_of_the_open_snapshot(tmp_path):
    """Items 4c and 5: gold, native, ship_gate and sweep records name the weights they measured."""
    from prismaquant.shipcard_slots import _checkpoint_digest_problems

    model_dir, path = _built(tmp_path, candidate=0.1500)
    card = load_shipcard(path)
    snap = snapshot_checkpoint_identity(model_dir, card=card)
    for slot in ("gold.kl", "native_export.eager", "native_export.graph", "ship_gate"):
        stripped = {k: v for k, v in card["slots"][slot].items() if k != "weight_content_sha256"}
        stripped["metrics"] = {k: v for k, v in stripped["metrics"].items() if k != "weight_content_sha256"}
        assert any("weight_content_sha256 None" in p for p in _checkpoint_digest_problems(slot, stripped, snap)), slot
        assert _checkpoint_digest_problems(slot, card["slots"][slot], snap) == []
        assert any("weight_content_sha256" in p for p in _checkpoint_digest_problems(
            slot, card["slots"][slot], {**snap, "weight_content_sha256": "0" * 64})), slot


def test_round6_arm_manifests_require_residency_and_every_pinned_extension_row():
    """Item 7: an unreadable residency or a partial extension table is not a serving stack."""
    from prismaquant.shipcard_slots import _replay_native_extension_status, _validate_arm_serve_manifest

    blind = _signed_serve_manifest("blind", residency_readable=False)
    problems = _validate_arm_serve_manifest("candidate", {"serve_fingerprint": blind["serve_fingerprint"],
                                                          "serve_manifest": blind})[2]
    assert any("residency_readable" in p for p in problems)
    assert _replay_native_extension_status(_CAND_SM) is None
    for rows in ([], _CAND_SM["native_extension_status"][1:], _CAND_SM["native_extension_status"] * 2):
        assert "not exactly the pinned runtime rows" in _replay_native_extension_status(
            {**_CAND_SM, "native_extension_status": rows})


def test_round6_snapshot_tracks_auxiliary_files_with_one_stat_per_shard(tmp_path, monkeypatch):
    """Items 11 and 13."""
    import prismaquant.shipcard as sc

    model_dir, path = _built(tmp_path, candidate=0.1500)
    card = load_shipcard(path)
    (model_dir / "tokenizer.json").write_text('{"v": 1}')
    with open_checkpoint_snapshot(model_dir, card=card) as snap:
        assert snap["check_unchanged"]() == []
        (model_dir / "tokenizer.json").write_text('{"v": 2}')
        (model_dir / "added.txt").write_text("x")
        drift = snap["check_unchanged"]()
    assert any("tokenizer.json" in p for p in drift) and any("added.txt" in p for p in drift)
    shard = "model-00001-of-00001.safetensors"
    fd, _ = sc._open_artifact_directory(model_dir)
    calls, real = [], os.stat
    monkeypatch.setattr(os, "stat", lambda p, *a, **k: (calls.append(p) if p == shard else None) or real(p, *a, **k))
    try:
        assert shard in sc.assert_weight_stat_attestation(card, model_dir, _dir_fd=fd, _return_signatures=True)
    finally:
        os.close(fd)
    assert calls == [shard]
