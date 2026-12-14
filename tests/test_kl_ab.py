"""The serving attestations and comparator that refuses stack drift (R15).

§7.4's rule was prose: "A/B arms must have identical extension residency; deltas
under ~±20% across differing serving stacks are not evidence". These tests pin
the two halves of the mechanization: ``performance_stack_fingerprint`` ignores
which artifact/session was served so a legitimate A/B still compares, while
``serve_fingerprint`` remains a validated per-run artifact/session attestation.
The comparator refuses a cross-stack delta and downgrades it to an honest range
only when explicitly overridden.
"""
from __future__ import annotations

import json
import pathlib

import pytest

if not (pathlib.Path(__file__).resolve().parents[1] / "tools").is_dir():
    pytest.skip("requires a repo checkout (tools/ scripts)",
                allow_module_level=True)

from tools.kl_ab import CROSS_STACK_BAND, compare
from tools.kl_ab import main as kl_ab_cli
import tools.serve_fingerprint as serve_fingerprint
from tools.serve_fingerprint import (
    SUBSTRING_EXTENSION_PATTERN,
    collect_manifest,
    elide_argv_paths,
    fingerprint,
    find_in_process_server_pids,
    manifest_differences,
    performance_stack_fingerprint,
    resident_extensions,
    self_manifest,
)
from tools import kl_ab

BASE_MANIFEST = {
    "image": "vllm-node:latest",
    "gpu_name": "NVIDIA GB10",
    "driver_version": "595.42",
    "enforce_eager": True,
    "quantization": "compressed-tensors",
    "package_versions": {"vllm": "0.21.0", "torch": "2.11.0"},
    "resident_extensions": ["prismaquant/kernels/nvfp4_fused.so"],
    "residency_readable": True,
    "launch_flags": ["vllm", "serve", "<path>", "--enforce-eager"],
    # excluded from the fingerprint:
    "created": "2026-07-30T10:00:00",
    "launch_argv": ["vllm", "serve", "/dqruns/a/exported", "--enforce-eager"],
    "model": "/dqruns/a/exported",
    "processes": [{"pid": 1, "cmdline": "vllm serve"}],
}


def _result(value, *, manifest=None, metric="kl_confident_mean", model="/a"):
    payload = {"model": model, metric: value}
    if manifest is not None:
        signed = dict(manifest)
        signed["performance_stack_fingerprint"] = (
            performance_stack_fingerprint(signed)
        )
        signed["serve_fingerprint"] = fingerprint(signed)
        payload["serve_manifest"] = signed
        payload["serve_fingerprint"] = signed["serve_fingerprint"]
    return payload


# ---------------------------------------------------------------------------
# Fingerprint
# ---------------------------------------------------------------------------
def test_argv_paths_are_elided_so_an_ab_shares_a_fingerprint():
    argv = ["vllm", "serve", "/dqruns/arm-a/exported", "--max-model-len", "8192"]
    assert elide_argv_paths(argv) == [
        "vllm", "serve", "<path>", "--max-model-len", "8192"]

    arm_a = dict(BASE_MANIFEST)
    arm_b = dict(BASE_MANIFEST,
                 model="/dqruns/b/exported",
                 launch_argv=["vllm", "serve", "/dqruns/b/exported"],
                 created="2026-07-31T11:00:00",
                 processes=[{"pid": 7, "cmdline": "vllm serve"}])
    assert fingerprint(arm_a) == fingerprint(arm_b), (
        "two artifacts served the same way must share a fingerprint, or every "
        "A/B would refuse itself")


@pytest.mark.parametrize("key, value", [
    ("resident_extensions", []),                       # the ±17% mechanism
    ("enforce_eager", False),
    ("image", "vllm-node:2026-07-01"),
    ("quantization", None),
    ("package_versions", {"vllm": "0.22.0", "torch": "2.11.0"}),
    ("launch_flags", ["vllm", "serve", "<path>"]),
    ("gpu_name", "NVIDIA H100"),
])
def test_stack_changes_move_the_fingerprint(key, value):
    changed = dict(BASE_MANIFEST, **{key: value})
    assert fingerprint(changed) != fingerprint(BASE_MANIFEST)
    assert key in manifest_differences(BASE_MANIFEST, changed)


def test_extension_pattern_matches_the_tracked_sos():
    for path in (
        "/usr/lib/python3/site-packages/flashinfer/_kernels.so",
        "/usr/lib/python3/site-packages/causal_conv1d/_C.so",
        "/usr/lib/python3/site-packages/fla/ops/_triton.so",
        "/repo/prismaquant/kernels/nvfp4_fused.so",
    ):
        assert SUBSTRING_EXTENSION_PATTERN.search(path), path
    assert not SUBSTRING_EXTENSION_PATTERN.search("/usr/lib/libcudart.so.13")


def test_extension_pattern_does_not_match_free_fla_substrings():
    """The `fla` lane is the installed `fla` package directory, not three
    letters anywhere in the path: a bare `fla` alternative matches
    `libflac.so` and `conflate`, which can only false-refuse a comparable A/B
    when the spurious library is resident in one arm and not the other."""
    for path in (
        "/usr/lib/x86_64-linux-gnu/libflac.so.8",
        "/opt/conflate/x.so",
    ):
        assert not SUBSTRING_EXTENSION_PATTERN.search(path), path
    # The package directory still matches, and `flashinfer` still matches on
    # its own alternative rather than as a free substring of `fla`.
    assert SUBSTRING_EXTENSION_PATTERN.search(
        "/usr/lib/python3/site-packages/fla/ops/_triton.so")
    assert SUBSTRING_EXTENSION_PATTERN.search(
        "/usr/lib/python3/site-packages/flashinfer/_kernels.so")


def test_residency_mode_moves_the_performance_stack_fingerprint(monkeypatch):
    """`TESSERA_SERVE_MODE` is the plugin's one operator knob: a serve that
    omits it serves a different residency than the pin's receipts covered, so
    two serves of one artifact in different modes must not share a
    `performance_stack_fingerprint`. End to end through `collect_manifest`,
    so the allowlist projection is what is tested, not a literal."""
    import os

    kwargs = {"pids": [os.getpid()], "launch_argv": ["vllm", "serve", "/m"], "source": "in_process"}
    monkeypatch.setenv("TESSERA_SERVE_MODE", "resident")
    resident = collect_manifest(**kwargs)
    monkeypatch.setenv("TESSERA_SERVE_MODE", "streamed")
    streamed = collect_manifest(**kwargs)
    assert resident["server_process_environment"]["values"].get(
        "TESSERA_SERVE_MODE") == "resident"
    assert streamed["server_process_environment"]["values"].get(
        "TESSERA_SERVE_MODE") == "streamed"
    assert (resident["performance_stack_fingerprint"]
            != streamed["performance_stack_fingerprint"])


def test_self_manifest_reads_this_process(tmp_path):
    manifest = self_manifest(image="test-image")
    assert manifest["source"] == "in_process"
    assert manifest["image"] == "test-image"
    assert len(manifest["serve_fingerprint"]) == 64
    assert isinstance(manifest["resident_extensions"], list)
    # recomputing over the written manifest is stable (the fingerprint field
    # itself is excluded from its own input)
    round_tripped = json.loads(json.dumps(manifest))
    assert fingerprint(round_tripped) == manifest["serve_fingerprint"]


def test_in_process_manifest_discovers_only_its_vllm_descendants(monkeypatch):
    parents = {10: 1, 11: 10, 12: 10, 13: 12, 14: 999}
    monkeypatch.setattr(
        serve_fingerprint.os,
        "listdir",
        lambda path: [str(pid) for pid in parents],
    )
    monkeypatch.setattr(
        serve_fingerprint,
        "_process_parent_pid",
        lambda pid: parents[int(pid)],
    )
    monkeypatch.setattr(
        serve_fingerprint,
        "_looks_like_vllm_process",
        lambda pid, pattern="vllm": pid in {11, 13, 14},
    )

    assert find_in_process_server_pids(10) == [10, 11, 13]


def test_unreadable_maps_never_masquerade_as_nothing_resident():
    """Reading a root-owned container process's maps from the host is denied,
    and that denial looks exactly like an empty extension list."""
    assert resident_extensions([999999999]) == []

    blind = collect_manifest(pids=[999999999], source="in_process")
    seeing = collect_manifest(pids=[__import__("os").getpid()], source="in_process")
    assert blind["resident_extensions"] == []
    assert blind["residency_readable"] is False
    assert seeing["residency_readable"] is True
    assert fingerprint(blind) != fingerprint(
        dict(blind, residency_readable=True)), (
        "an unverified scan must not fingerprint as a verified empty one")


def test_extra_annotations_cannot_overwrite_observed_manifest_fields():
    with pytest.raises(ValueError, match="non-reserved"):
        collect_manifest(
            pids=[__import__("os").getpid()],
            launch_argv=["vllm", "serve", "/m"],
            source="in_process",
            extra={"image": "forged-image"},
        )


def test_namespaced_measurement_annotation_remains_supported():
    manifest = collect_manifest(
        pids=[__import__("os").getpid()],
        launch_argv=["vllm", "serve", "/m"],
        source="in_process",
        extra={"measurement_tool": "test-tool"},
    )
    assert manifest["measurement_tool"] == "test-tool"


# ---------------------------------------------------------------------------
# Comparator
# ---------------------------------------------------------------------------
def test_same_performance_stack_reports_a_delta():
    a = _result(0.0200, manifest=BASE_MANIFEST)
    b = _result(0.0100, manifest=BASE_MANIFEST)
    code, lines = compare(a, b, metric="kl_confident_mean")
    text = "\n".join(lines)
    assert code == 0
    assert "performance_stack_fingerprint" in text
    assert "(matched, validated)" in text
    assert "-50.00%" in text


def test_distinct_valid_serve_sessions_compare_on_the_performance_stack():
    arm_a = dict(
        BASE_MANIFEST,
        artifact_binding={"model_sha": "a" * 64},
        serve_session_id="1" * 64,
    )
    arm_b = dict(
        BASE_MANIFEST,
        artifact_binding={"model_sha": "b" * 64},
        serve_session_id="2" * 64,
    )
    a = _result(0.0200, manifest=arm_a, model="/arm-a")
    b = _result(0.0100, manifest=arm_b, model="/arm-b")
    assert (
        a["serve_manifest"]["performance_stack_fingerprint"]
        == b["serve_manifest"]["performance_stack_fingerprint"]
    )
    assert a["serve_fingerprint"] != b["serve_fingerprint"]

    code, lines = compare(a, b, metric="kl_confident_mean")
    text = "\n".join(lines)
    assert code == 0
    assert "(matched, validated)" in text
    assert text.count("validated per-run attestation") == 2
    assert "-50.00%" in text


def test_cross_fingerprint_refuses_without_the_flag():
    a = _result(0.01134, manifest=BASE_MANIFEST)
    b = _result(0.01328,
                manifest=dict(BASE_MANIFEST, resident_extensions=[]))
    code, lines = compare(a, b, metric="kl_confident_mean")
    text = "\n".join(lines)
    assert code == 3
    assert "REFUSED" in text
    assert "resident_extensions" in text
    assert "delta (" not in text, "a refusal must not quote a delta at all"
    assert "-14" not in text and "+17" not in text


def test_cross_fingerprint_downgrades_to_a_range_inside_the_band():
    """The dated 27B case: 0.01134 vs 0.01328 on residency alone."""
    a = _result(0.01134, manifest=BASE_MANIFEST)
    b = _result(0.01328,
                manifest=dict(BASE_MANIFEST, resident_extensions=[]))
    code, lines = compare(a, b, metric="kl_confident_mean",
                          allow_cross_fingerprint=True)
    text = "\n".join(lines)
    assert code == 0
    assert "CROSS-STACK RANGE (not a delta)" in text
    assert f"±{CROSS_STACK_BAND * 100:.0f}%" in text
    assert "NOT EVIDENCE" in text


def test_cross_fingerprint_outside_the_band_is_still_a_range():
    a = _result(0.0400, manifest=BASE_MANIFEST)
    b = _result(0.0100, manifest=dict(BASE_MANIFEST, image="other:latest"))
    code, lines = compare(a, b, metric="kl_confident_mean",
                          allow_cross_fingerprint=True)
    text = "\n".join(lines)
    assert code == 0
    assert "outside the ±20% band" in text
    assert "NOT EVIDENCE" not in text
    assert "image" in text


def test_legacy_json_without_a_fingerprint_compares_with_a_warning():
    a = _result(0.0200)
    b = _result(0.0100)
    code, lines = compare(a, b, metric="kl_confident_mean")
    text = "\n".join(lines)
    assert code == 0
    assert "legacy JSONs" in text
    assert "-50.00%" in text


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("performance_stack_fingerprint", "performance_stack_fingerprint is stale"),
        ("serve_fingerprint", "serve_fingerprint is stale"),
    ],
)
def test_stale_manifest_attestation_is_refused(field, message):
    a = _result(0.0200, manifest=BASE_MANIFEST)
    b = _result(0.0100, manifest=BASE_MANIFEST)
    a["serve_manifest"][field] = "0" * 64
    if field == "serve_fingerprint":
        a["serve_fingerprint"] = "0" * 64

    code, lines = compare(a, b, metric="kl_confident_mean")
    text = "\n".join(lines)
    assert code == 3
    assert "INVALID ATTESTATION" in text
    assert message in text
    assert "delta (" not in text


def test_attested_manifest_without_performance_fingerprint_is_refused():
    a = _result(0.0200, manifest=BASE_MANIFEST)
    b = _result(0.0100, manifest=BASE_MANIFEST)
    del a["serve_manifest"]["performance_stack_fingerprint"]

    code, lines = compare(a, b, metric="kl_confident_mean")
    text = "\n".join(lines)
    assert code == 3
    assert "no valid performance_stack_fingerprint" in text
    assert "delta (" not in text


def test_mixed_legacy_and_attested_results_are_refused():
    legacy = _result(0.0200)
    current = _result(0.0100, manifest=BASE_MANIFEST)
    code, lines = compare(legacy, current, metric="kl_confident_mean")
    text = "\n".join(lines)
    assert code == 3
    assert "one arm is an unattested legacy metric" in text
    assert "delta (" not in text


def test_spec_decode_taint_is_called_out():
    a = _result(0.02, manifest=BASE_MANIFEST)
    b = dict(_result(0.01, manifest=BASE_MANIFEST), spec_decode_detected=True)
    text = "\n".join(compare(a, b, metric="kl_confident_mean")[1])
    assert "DRAFT model's" in text


def test_differing_git_commit_is_noted_but_not_refused():
    a = dict(_result(0.02, manifest=BASE_MANIFEST), git_commit="a" * 40)
    b = dict(_result(0.01, manifest=BASE_MANIFEST), git_commit="b" * 40)
    code, lines = compare(a, b, metric="kl_confident_mean")
    assert code == 0
    assert any("different git_commit" in line for line in lines)


_UNOBSERVED = object()


def _readability(value):
    """BASE_MANIFEST with ``residency_readable`` set to ``value`` (omitted for _UNOBSERVED)."""
    manifest = {k: v for k, v in BASE_MANIFEST.items() if k != "residency_readable"}
    return manifest if value is _UNOBSERVED else dict(manifest, residency_readable=value)


def test_observed_residency_on_both_arms_compares():
    seen = _readability(True)
    code, lines = compare(_result(0.0200, manifest=seen), _result(0.0100, manifest=seen),
                          metric="kl_confident_mean")
    assert code == 0 and "(matched, validated)" in "\n".join(lines)


@pytest.mark.parametrize("entrypoint", ["strict", "cross", "cli"])
def test_unobserved_residency_on_both_arms_is_refused(tmp_path, capsys, entrypoint):
    """#6078: two host-side scans of root-owned servers both read ``[]`` and share a stack."""
    blind = dict(_readability(False), resident_extensions=[])
    a, b = _result(0.0200, manifest=blind), _result(0.0100, manifest=blind)
    assert (a["serve_manifest"]["performance_stack_fingerprint"]
            == b["serve_manifest"]["performance_stack_fingerprint"])
    if entrypoint == "cli":
        paths = [tmp_path / "a.json", tmp_path / "b.json"]
        for path, record in zip(paths, (a, b)):
            path.write_text(json.dumps(record))
        code = kl_ab_cli([str(path) for path in paths] + ["--allow-cross-fingerprint"])
        text = capsys.readouterr().out
    else:
        code, lines = compare(a, b, metric="kl_confident_mean",
                              allow_cross_fingerprint=entrypoint == "cross")
        text = "\n".join(lines)
    assert code == 3, text
    assert "INVALID ATTESTATION" in text and "residency_readable" in text, text
    assert "(matched, validated)" not in text and "delta (" not in text, text


@pytest.mark.parametrize("cross", [False, True], ids=["strict", "cross"])
@pytest.mark.parametrize("arms", ["one", "both"])
@pytest.mark.parametrize("value", [_UNOBSERVED, None, False, 1, "true"],
                         ids=["missing", "none", "false", "int", "string"])
def test_non_true_residency_is_refused(value, arms, cross):
    first = _readability(value if arms == "both" else True)
    code, lines = compare(_result(0.0200, manifest=first),
                          _result(0.0100, manifest=_readability(value)),
                          metric="kl_confident_mean", allow_cross_fingerprint=cross)
    text = "\n".join(lines)
    assert code == 3, text
    assert "INVALID ATTESTATION" in text and "residency_readable" in text, text
    for success in ("(matched, validated)", "delta (", "CROSS-STACK RANGE"):
        assert success not in text, text


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def test_cli_metric_autoselect_and_exit_codes(tmp_path, capsys):
    same = tmp_path / "a.json"
    other = tmp_path / "b.json"
    same.write_text(json.dumps(_result(4.10, manifest=BASE_MANIFEST,
                                       metric="ppl")))
    other.write_text(json.dumps(
        _result(4.05, manifest=dict(BASE_MANIFEST, image="other:latest"),
                metric="ppl")))

    assert kl_ab_cli([str(same), str(other)]) == 3
    assert "REFUSED" in capsys.readouterr().out

    assert kl_ab_cli([str(same), str(other), "--allow-cross-fingerprint"]) == 0
    out = capsys.readouterr().out
    assert "metric: ppl" in out
    assert "CROSS-STACK RANGE" in out


def test_comparison_cli_refuses_non_object_results_without_a_report(tmp_path, capsys):
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    for value in ([], None, "text"):
        first.write_text(json.dumps(value))
        second.write_text(json.dumps({"kl_mean": 0.1}))
        before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
        with pytest.raises(SystemExit) as exc:
            kl_ab_cli([str(first), str(second)])
        assert exc.value.code == f"{first}: not a result object"
        assert capsys.readouterr().out == ""
        assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_native_library_status_is_replayed_when_carried():
    """#6050: a carried native_library_status must equal the replay of resident_extensions."""
    status = serve_fingerprint.TESSERA_NATIVE_LIBRARIES[0]
    absent = [{**status, "resident": False}]
    good = dict(BASE_MANIFEST, native_library_status=absent)
    code, _ = compare(_result(0.0200, manifest=good), _result(0.0100, manifest=good),
                      metric="kl_confident_mean")
    assert code == 0
    # A manifest written before the pin kept abi_version and sha256 carries neither, and still replays.
    legacy = {k: v for k, v in absent[0].items() if k not in ("abi_version", "sha256")}
    assert status["abi_version"] == 3 and legacy.keys() | {"abi_version", "sha256"} == absent[0].keys()
    old = dict(BASE_MANIFEST, native_library_status=[legacy])
    assert compare(_result(0.0200, manifest=old), _result(0.0100, manifest=good), metric="kl_confident_mean")[0] == 0
    moved = {**status["sha256"], "x86_64": "0" * 64}
    for bad in ([{**status, "resident": True}], [], "absent", None,
                [{**status, "resident": 0}], [{**status, "resident": 0.0}],
                *([{**absent[0], "abi_version": value}] for value in (3.0, 4, True, "3", None)),
                *([{**absent[0], "sha256": value}] for value in (moved, {"aarch64": moved["aarch64"]}, {}, None)),
                [{**legacy, "abi_version": 3}], [{**legacy, "sha256": status["sha256"]}]):
        tampered = dict(BASE_MANIFEST, native_library_status=bad)
        code, lines = compare(_result(0.0200, manifest=tampered), _result(0.0100, manifest=good),
                              metric="kl_confident_mean")
        text = "\n".join(lines)
        assert code == 3 and "INVALID ATTESTATION" in text and "native_library_status" in text, bad
    # A one-sided missing library is named with its pinned substitute decoder.
    found = dict(BASE_MANIFEST, resident_extensions=["memfd:tessera-wire-rs.so"],
                 native_library_status=[{**status, "resident": True}])
    _, lines = compare(_result(0.0200, manifest=found), _result(0.0100, manifest=good),
                       metric="kl_confident_mean")
    text = "\n".join(lines)
    assert "is missing tessera-wire-rs.so" in text and "library -> substituted (python_reference)" in text
    for one in (1, 1.0):
        coerced = dict(found, native_library_status=[{**status, "resident": one}])
        code, lines = compare(_result(0.0200, manifest=coerced), _result(0.0100, manifest=good),
                              metric="kl_confident_mean")
        assert code == 3 and "INVALID ATTESTATION" in "\n".join(lines), one


@pytest.mark.parametrize("bad", ["null", "int", "float"])
def test_native_extension_status_tamper_is_refused(bad):
    """Neon R1 (#6059): an explicit null, or ``resident: 0``/``1``, is not the replayed block."""
    rows = serve_fingerprint.native_extension_status(BASE_MANIFEST["resident_extensions"])
    good = dict(BASE_MANIFEST, native_extension_status=rows)
    carried = None if bad == "null" else [
        {**row, "resident": (int if bad == "int" else float)(row["resident"])} for row in rows]
    tampered = dict(BASE_MANIFEST, native_extension_status=carried)
    assert compare(_result(0.0200, manifest=good), _result(0.0100, manifest=good),
                   metric="kl_confident_mean")[0] == 0
    code, lines = compare(_result(0.0200, manifest=tampered), _result(0.0100, manifest=good),
                          metric="kl_confident_mean")
    text = "\n".join(lines)
    assert code == 3 and "native_extension_status" in text


# Real compare/CLI finite-input admission, with actual fingerprint replay.
@pytest.fixture
def records():
    def arm(tag, metric, fingerprint):
        manifest = dict(
            schema="prismaquant.serve_manifest/1", artifact_binding={"model_sha": tag * 64},
            serve_session_id=tag * 64, image="vllm-node:latest", gpu_name="NVIDIA GB10",
            driver_version="595.42", enforce_eager=True, quantization="compressed-tensors",
            package_versions={"vllm": "0.21.0", "torch": "2.11.0"},
            resident_extensions=["prismaquant/kernels/nvfp4_fused.so"], residency_readable=True,
            launch_flags=["vllm", "serve", "<path>", "--enforce-eager"],
            created="2026-07-30T10:00:00", model="/dqruns/a/exported",
            launch_argv=["vllm", "serve", "/dqruns/a/exported", "--enforce-eager"],
            processes=[{"pid": 1, "cmdline": "vllm serve"}],
            performance_stack_fingerprint="46bdeda2cfd1c5a3e9a763dc1b8968b17532c3aaf2dcb5b83530caee89b95e27",
            serve_fingerprint=fingerprint,
        )
        contract = dict(
            schema="prismaquant.served_gold_calibration/1", corpus_path="/fixture/corpus.txt",
            corpus_sha256="62d51a1fd36f8eb32446ed41d6741ba8dba6532cdff86ab08b6d6c0c96deb6d5",
            corpus_bytes=39, add_special_tokens=False, n_tokens_requested=8, n_tokens_selected=8,
            tokenizer_files_sha256={"tokenizer.json": "feb41df1924224cc4be9ce9fb4900a0aece091c1c9c5fa51398a369979eb5e5f"},
            seqlen=4, n_windows=2, window_overlap=0,
            calib_ids_sha256="7fb9e1d1172d3b25cd376c7ab2964ba1b78362c90507c303c049e4b3950c1ba0",
        )
        return dict(
            schema="prismaquant.served_topk_kl/1", mode="student", score_positions="all",
            spec_decode_detected=False, seqlen=4, n_samples=2, n_positions=6, n_confident=6,
            prompt_top_k=2, vocab_size=2, student_tail_model="uniform_over_untabulated_vocabulary",
            confident_top1_probability=0.5, model=f"/artifact-{tag}", serve_manifest=manifest,
            serve_fingerprint=fingerprint, kl_confident_mean=metric, kl_mean=metric,
            calibration_contract=contract,
            calibration_contract_sha256="81f45aa61cdcbaf7f8cb93f2f80c87fc2777c4084d366b6c1ead09d7e3f28c9d",
            teacher_evidence=dict(
                schema="prismaquant.served_kl_teacher_arm/1", spec_decode_detected=False,
                prompt_top_k=2, n_positions=6,
                dump_sha256="738ed20f7e03f3eee52607474d631f8a652154686c840de7a7cbfacd677327bb",
            ),
        )

    return (arm("a", 0.02, "ca3791fe060791138bedc30e488a4aa39bf64d8ffbbce0c59cff71429ad3c6b3"),
            arm("b", 0.01, "c13e0faed8cb7150a8ddc56ff32338b9d228351492c25d616ed925e742cea650"))


@pytest.mark.parametrize("entrypoint", ["compare", "cli"])
@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")],
                         ids=["nan", "positive_infinity", "negative_infinity"])
def test_explicit_nonfinite_gold_metric_never_reports_a_successful_delta(
    tmp_path, capsys, records, entrypoint, invalid,
):
    a, b = records
    b["kl_confident_mean"] = invalid
    if entrypoint == "compare":
        code, lines = kl_ab.compare(a, b, metric="kl_confident_mean")
        text = "\n".join(lines)
    else:
        paths = [tmp_path / "a.json", tmp_path / "b.json"]
        for path, record in zip(paths, (a, b)):
            path.write_text(json.dumps(record, allow_nan=True))
        before = [path.read_bytes() for path in paths]
        code = kl_ab.main([*(str(path) for path in paths), "--metric", "kl_confident_mean"])
        text = capsys.readouterr().out
        assert [path.read_bytes() for path in paths] == before
    assert "INVALID ATTESTATION" not in text, text
    assert code == 3, text
    assert "delta (" not in text, text


def test_finite_zero_metric_remains_a_valid_comparison(records):
    a, b = records
    b["kl_confident_mean"] = 0.0
    code, lines = kl_ab.compare(a, b, metric="kl_confident_mean")
    assert code == 0, "\n".join(lines)
    assert "delta (" in "\n".join(lines)


def test_automatic_metric_selection_already_avoids_a_nonfinite_preferred_value(tmp_path, capsys, records):
    a, b = records
    b["kl_confident_mean"] = float("nan")
    paths = [tmp_path / "a.json", tmp_path / "b.json"]
    for path, record in zip(paths, (a, b)):
        path.write_text(json.dumps(record, allow_nan=True))
    assert kl_ab.main([*(str(path) for path in paths)]) == 0
    assert "metric: kl_mean" in capsys.readouterr().out
