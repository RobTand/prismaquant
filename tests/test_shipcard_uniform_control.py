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
import json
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
    UNIFORM_CONTROL_SLOT,
    assert_weight_stat_attestation,
    open_shipcard,
    compute_model_sha,
    fill_slot,
    load_shipcard,
    required_slots,
    uniform_control_summary,
    verify,
    write_shipcard,
)
from prismaquant.shipcard_slots import make_record, make_uniform_control_record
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

_FAKE_FINGERPRINT = "f" * 64
_CONTROL_FINGERPRINT = "e" * 64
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

    def _absent():
        raise ModuleNotFoundError("No module named 'tessera'", name="tessera")

    def _refuse_connection(*args, **kwargs):
        raise ConnectionRefusedError("fixture has no server")

    monkeypatch.setattr(vqm.urllib.request, "urlopen", _refuse_connection)
    monkeypatch.setattr(receipt, "_current_scoped_contract", _absent)
    monkeypatch.setattr(trace_gate, "load_trace_contract", lambda: (
        {"sm_121": {"TESSERA_BF16_K1": "bf16_unquantized"}},
        {"TESSERA_BF16_K1": {"family": "TESSERA_BF16_K1", "grid": "BF16"}}))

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


def _gold_metrics(candidate_kl):
    return {
        "gold.kl": {
            "kl_mean": candidate_kl,
            "kl_confident_mean": candidate_kl * 0.95,
            "n_positions": 4088,
            "n_samples": 8,
            "seqlen": 512,
            "score_positions": "all",
        },
        "gold.ppl": {"ppl": 8.33, "mean_nll": 2.12, "n_tokens_scored": 8192},
    }


def _control_arm(control_kl=_CONTROL_KL, **overrides):
    arm = {
        "tool": "test",
        "model_sha": _CONTROL_SHA,
        "git_commit": _FAKE_COMMIT,
        "serve_fingerprint": _CONTROL_FINGERPRINT,
        "spec_decode_detected": False,
        "metrics": {
            "kl_mean": control_kl,
            "kl_confident_mean": control_kl * 0.95,
            "n_positions": 4088,
            "n_samples": 8,
            "seqlen": 512,
            "score_positions": "all",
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
    if manifest_roles is not None:
        _write_manifest(model_dir, roles=manifest_roles)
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
    metrics = _gold_metrics(candidate_kl)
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
    write_shipcard(path, card)
    return path


def _fill_control(path, model_dir, *, block, arm=None, key="kl_mean"):
    record = make_uniform_control_record(
        tool="test",
        model_sha=compute_model_sha(model_dir),
        control_block=block,
        control_arm=arm if arm is not None else _control_arm(),
        gold_metric_key=key,
        git_commit=_FAKE_COMMIT,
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
def test_arms_that_are_not_byte_matched_refuse(tmp_path):
    block = _block(candidate=0.1500)
    block["control"]["match"]["control_bits"] = 1800000000
    block["control"]["match"]["slack_bits"] = 1800000000 - 1761722368
    block["control"]["match"]["control_bpp"] = 1800000000 / 440401920
    model_dir = _artifact(tmp_path)
    path = _close_base_slots(model_dir, candidate_kl=0.1500)
    _fill_control(path, model_dir, block=block)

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
    model_dir = _artifact(tmp_path)
    path = _close_base_slots(model_dir, candidate_kl=0.1500)
    _fill_control(path, model_dir, block=block)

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
    model_dir = _artifact(tmp_path)
    path = _close_base_slots(model_dir, candidate_kl=0.1500)
    _fill_control(path, model_dir, block=block)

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
    model_dir = _artifact(tmp_path)
    path = _close_base_slots(model_dir, candidate_kl=0.1500)
    _fill_control(path, model_dir, block=block)

    problems = _problems(model_dir, path)
    assert any("candidate_over_control=0.5 but" in p for p in problems), problems


def test_the_gate_is_on_kl_vs_bf16_and_nothing_else(tmp_path):
    block = _block(candidate=0.1500)
    block["verdict"]["metric"] = "weight_mse"
    model_dir = _artifact(tmp_path)
    path = _close_base_slots(model_dir, candidate_kl=0.1500)
    _fill_control(path, model_dir, block=block)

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
    model_dir = _artifact(tmp_path)
    path = _close_base_slots(model_dir)
    _fill_control(path, model_dir, block=block)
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
    control_dir = _artifact(tmp_path, name="control")

    block_path = tmp_path / "control_block.json"
    block_path.write_text(json.dumps(_block(candidate=0.1500)))
    record_path = tmp_path / "control_kl.json"
    record_path.write_text(json.dumps({
        "model": str(control_dir),
        "kl_mean": _CONTROL_KL,
        "kl_confident_mean": _CONTROL_KL * 0.95,
        "n_positions": 4088, "n_samples": 8, "seqlen": 512,
        "score_positions": "all",
        "serve_fingerprint": _CONTROL_FINGERPRINT,
        "git_commit": _FAKE_COMMIT,
        "spec_decode_detected": False,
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
    control_dir = _artifact(tmp_path, name="control")
    arm = make_record(
        slot="gold.kl", tool="producer", passed=True,
        model_sha=compute_model_sha(control_dir),
        metrics=_gold_metrics(_CONTROL_KL)["gold.kl"],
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
    control_dir = _artifact(tmp_path, name="control")
    arm = make_record(
        slot="gold.kl", tool="test", passed=True,
        model_sha=compute_model_sha(control_dir),
        metrics=_gold_metrics(_CONTROL_KL)["gold.kl"],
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


def _write_manifest(model_dir, *, roles):
    params = sum(r.get("source_rows", r["rows"]) * r["cols"] for r in roles)
    (model_dir / "tessera_serving_manifest.json").write_text(json.dumps({
        "modules": {"model.layers.0.mlp": {"roles": roles}},
        "totals": {"quantized_params": params},
    }))


def _verify_report_block(
    cand_dir, ctrl_dir, *, candidate=_ALLOCATED_KL, control=_CONTROL_KL,
    cand_bits=32768, ctrl_bits=32768, params=8192, max_slack=(0, 1),
):
    slack, rel = ctrl_bits - cand_bits, abs(ctrl_bits - cand_bits) / cand_bits
    fatter = "control" if slack > 0 else ("candidate" if slack < 0 else "neither")
    return {
        "schema": "tessera.uniform_control.v1", "candidate_label": "allocated",
        "candidate_checkpoint": str(cand_dir), "control_checkpoint": str(ctrl_dir),
        "match": {"candidate_bits": cand_bits, "control_bits": ctrl_bits, "varying_params": params,
                  "candidate_bpp": cand_bits / params, "control_bpp": ctrl_bits / params,
                  "slack_bits": slack, "relative_slack": rel, "relative_slack_ppm": rel * 1e6,
                  "fatter_arm": fatter, "control_is_no_larger": ctrl_bits <= cand_bits,
                  "max_relative_slack": list(max_slack), "byte_matched": True},
        "verdict": {"metric": "kl_vs_bf16", "measured": True, "candidate": candidate,
                    "control": control, "candidate_over_control": candidate / control,
                    "candidate_over_control_status": "finite", "beat_control": candidate < control},
    }


def _write_kl_json(path, model_dir, kl, *, fp=_CONTROL_FINGERPRINT, producer_tool=None):
    payload = {"model": str(model_dir), "kl_mean": kl, "kl_confident_mean": kl * 0.95,
               "n_positions": 4088, "n_samples": 8, "seqlen": 512, "score_positions": "all",
               "serve_fingerprint": fp, "git_commit": _FAKE_COMMIT, "spec_decode_detected": False}
    if producer_tool:
        payload["serve_manifest"] = {"extra": {"producer_identity": {"measurement_tool": producer_tool}}}
    path.write_text(json.dumps(payload))


def test_verify_report_manifest_bound_win_loss_rename_and_zero_slack(tmp_path, monkeypatch, capsys):
    import prismaquant.tessera_shipcard as ts

    seen_dom = []
    monkeypatch.setattr(ts, "check_uniform_control_dominance",
                        lambda g, q, ms, *, expected_control_bits=None: (seen_dom.append((g, q, ms, expected_control_bits)), None)[1])
    cand_roles = [{"tensor": "l0.a.weight", "rows": 64, "cols": 64, "grid": "E4M3", "q256": 1024, "wire_bytes": 2048},
                  {"tensor": "l0.b.weight", "rows": 64, "cols": 64, "grid": "E2M1x2", "q256": 896, "wire_bytes": 2048}]
    cand_dir = _artifact(tmp_path, name="cand", manifest_roles=cand_roles)
    ctrl_dir = _artifact(tmp_path, name="ctrl", manifest_roles=[dict(r, grid="E4M3", q256=1088) for r in cand_roles])
    path = _close_base_slots(cand_dir, candidate_kl=0.1500)
    cand_kl, ctrl_kl, block_path = tmp_path / "cand_kl.json", tmp_path / "ctrl_kl.json", tmp_path / "vr.json"
    _write_kl_json(cand_kl, cand_dir, 0.1500, fp=_FAKE_FINGERPRINT, producer_tool="measure_vllm_full_kl")
    _write_kl_json(ctrl_kl, ctrl_dir, _CONTROL_KL, producer_tool="measure_vllm_full_kl")
    assert shipcard_cli(["fill", str(path), "--slot", "gold.kl", "--record", str(cand_kl)]) == 0
    block_path.write_text(json.dumps(_verify_report_block(cand_dir, ctrl_dir, candidate=0.1500)))
    assert shipcard_cli(["fill-control", str(path), "--control-block", str(block_path),
                         "--control-record", str(ctrl_kl), "--control-model-dir", str(ctrl_dir)]) == 0
    stdout = capsys.readouterr().out
    card = load_shipcard(path)
    rec, summary = card["slots"][UNIFORM_CONTROL_SLOT], uniform_control_summary(card, model_dir=cand_dir)
    assert rec["control_arm"]["tool"] == "measure_vllm_full_kl"
    assert rec["manifest_binding"]["control_grid"] == "E4M3" and rec["manifest_binding"]["control_q256"] == 1088
    assert seen_dom == [("E4M3", 1088, [[64, 64, 2]], 32768)]
    assert rec["detail"] == summary["detail"] and summary["detail"] in stdout
    assert "BEAT" in summary["detail"] and "exact byte match" in summary["detail"]
    assert "neither arm was served" not in summary["detail"]
    assert summary["control"] == {"grid": "E4M3", "q256": 1088, "candidate_bpp": 4.0,
                                  "control_bpp": 4.0, "relative_slack_ppm": 0.0, "byte_matched": True}
    _fill_census(path, cand_dir)
    _fill_trace(path, cand_dir)
    assert _problems(cand_dir, path) == [] and _publish(cand_dir) == 0

    moved = tmp_path / "cand-renamed"
    cand_dir.rename(moved)
    assert _problems(moved, moved / "shipcard.json") == [] and _publish(moved) == 0
    (moved / "tessera_serving_manifest.json").write_text('{"modules":{}}')
    assert any("carries no modules" in p for p in _problems(moved, moved / "shipcard.json"))

    # Losing verify --report refuses cleanly (no None RNone) and accepts override.
    _write_manifest(moved, roles=cand_roles)
    _close_base_slots(moved, candidate_kl=_ALLOCATED_KL)
    _write_kl_json(cand_kl, moved, _ALLOCATED_KL, fp=_FAKE_FINGERPRINT, producer_tool="measure_vllm_full_kl")
    assert shipcard_cli(["fill", str(moved / "shipcard.json"), "--slot", "gold.kl", "--record", str(cand_kl)]) == 0
    block_path.write_text(json.dumps(_verify_report_block(moved, ctrl_dir)))
    assert shipcard_cli(["fill-control", str(moved / "shipcard.json"), "--control-block", str(block_path),
                         "--control-record", str(ctrl_kl), "--control-model-dir", str(ctrl_dir)]) == 0
    _fill_census(moved / "shipcard.json", moved)
    _fill_trace(moved / "shipcard.json", moved)
    probs = _problems(moved, moved / "shipcard.json")
    assert any("LOST to its byte-matched uniform control" in p and str(ctrl_dir) in p for p in probs), probs
    assert all("None RNone" not in p for p in probs)
    assert shipcard_cli(["override-control", str(moved / "shipcard.json"), "--reason", "ok",
                         "--authorized-by", "r", "--confirm-name", moved.name]) == 0
    assert _problems(moved, moved / "shipcard.json") == []


def test_verify_report_refuses_non_uniform_dominated_malformed_and_tampered(tmp_path, monkeypatch):
    import prismaquant.tessera_shipcard as ts
    from prismaquant.shipcard_slots import uniform_control_detail

    dom_val = [None]
    monkeypatch.setattr(ts, "check_uniform_control_dominance", lambda *a, **k: dom_val[0])
    roles = [{"tensor": "l0.a.weight", "rows": 64, "cols": 64, "grid": "E4M3", "q256": 1088, "wire_bytes": 2048},
             {"tensor": "l0.b.weight", "rows": 64, "cols": 64, "grid": "E4M3", "q256": 896, "wire_bytes": 2048}]
    cand_dir = _artifact(tmp_path, name="cand2", manifest_roles=roles)
    ctrl_dir = _artifact(tmp_path, name="ctrl2", manifest_roles=roles)  # non-uniform: two distinct rungs
    path = _close_base_slots(cand_dir, candidate_kl=0.1500)
    ctrl_kl, block_path = tmp_path / "c.json", tmp_path / "b.json"
    _write_kl_json(ctrl_kl, ctrl_dir, _CONTROL_KL)
    block = _verify_report_block(cand_dir, ctrl_dir, candidate=0.1500)
    block_path.write_text(json.dumps(block))
    fill_cmd = ["fill-control", str(path), "--control-block", str(block_path),
                "--control-record", str(ctrl_kl), "--control-model-dir", str(ctrl_dir)]
    assert shipcard_cli(fill_cmd) == 2

    _write_manifest(ctrl_dir, roles=[dict(r, q256=1088) for r in roles])
    dom_val[0] = 1090
    assert shipcard_cli(fill_cmd) == 2  # dominated refused at fill
    dom_val[0] = None
    assert shipcard_cli([*fill_cmd, "--tool", "test"]) == 0
    _fill_census(path, cand_dir)
    _fill_trace(path, cand_dir)
    dom_val[0] = 1090
    assert any("handicapped uniform arm" in p for p in _problems(cand_dir, path))  # dominated replayed at verify
    dom_val[0] = None

    sym_dir = _artifact(tmp_path, name="sym")
    (sym_dir / "tessera_serving_manifest.json").symlink_to(ctrl_dir / "tessera_serving_manifest.json")
    block_path.write_text(json.dumps(_verify_report_block(cand_dir, sym_dir, candidate=0.1500)))
    assert shipcard_cli([*fill_cmd[:-1], str(sym_dir)]) == 2
    for bad_text in (
        '{"schema":"tessera.uniform_control.v1","a":1,"a":2}',
        json.dumps({"schema": "tessera.uniform_control.v1", "control": None, "verdict": block["verdict"]}),
        json.dumps({"schema": "tessera.uniform_control.v1", "match": [], "verdict": block["verdict"]}),
        json.dumps({**_block(candidate=0.1500), "match": block["match"]}),
    ):
        block_path.write_text(bad_text)
        assert shipcard_cli(fill_cmd) == 2

    overflow_blk = _block(candidate=1e308, control=1e-308)
    overflow_blk["verdict"].update({"candidate_over_control": None, "candidate_over_control_status": "overflow"})
    assert "infx" not in uniform_control_detail(overflow_blk) and "overflow" in uniform_control_detail(overflow_blk)
    with pytest.raises(ValueError, match="overflow"):
        make_uniform_control_record(tool="t", model_sha="0" * 64, control_block=overflow_blk,
                                    control_arm=_control_arm(), gold_metric_key="kl_mean")
    tampered = _block(candidate=0.1500)
    tampered["control"]["match"].update({"fatter_arm": "candidate", "relative_slack_ppm": 0.0})
    assert "65.1 ppm (control arm fatter)" in uniform_control_detail(tampered)
    card = load_shipcard(path)
    tampered["verdict"]["candidate_over_control_status"] = "overflow"
    card["slots"][UNIFORM_CONTROL_SLOT]["uniform_control"] = tampered
    write_shipcard(path, card)
    probs = _problems(cand_dir, path)
    assert all(any(k in p for p in probs) for k in ("fatter_arm=", "relative_slack_ppm=", "candidate_over_control_status="))
    card["slots"][UNIFORM_CONTROL_SLOT]["uniform_control"] = {**_block(candidate=0.1500), "match": block["match"]}
    write_shipcard(path, card)
    assert any("ambiguous" in p for p in _problems(cand_dir, path))
    s = uniform_control_summary(load_shipcard(path), model_dir=cand_dir)
    assert s["control"] is None and s["measured"] is None and "ambiguous" in s["detail"]
