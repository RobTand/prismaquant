"""Slice 2 of #1301: tool sorted-json calls use their byte-identical digests profiles."""
import ast
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from prismaquant import digests
from tools import dspark_memavailable_sampler as sampler
from tools import duplication_inventory as inventory
from tools import measure_wire_rehash_readers as rehash
from tools import vllm_prompt_smoke as smoke

ROOT = Path(__file__).resolve().parents[1]
# Each profile and the json.dumps keywords of the calls it replaced.
ORIGINAL_KWARGS = {
    "DIRECT_ASCII_LAX": {"separators": (",", ":")},
    "DIRECT_ASCII_STRICT": {"separators": (",", ":"), "allow_nan": False},
    "DIRECT_ASCII_SPACED_LAX": {},
    "DIRECT_ASCII_SPACED_STRICT": {"allow_nan": False},
    "DIRECT_ASCII_SPACED_LAX_DEFAULT_STR": {"default": str},
    "DIRECT_ASCII_INDENT1_LAX": {"indent": 1},
    "DIRECT_ASCII_INDENT2_LAX": {"indent": 2},
    "DIRECT_ASCII_INDENT2_STRICT": {"indent": 2, "allow_nan": False},
}
# Stems, not paths: a literal path would make each tool a library edge of this test.
MIGRATED = ("band_serial_handoff_live_pair", "build_glm_derivative_image", "capture_glm_routed_layers",
            "capture_glm_routing_replay", "check_stageb_a4_group_quantizer", "check_stageb_a4_quantizer",
            "derive_retained_window_budget", "device_envelope_probe", "dispatch_joint_quanta",
            "dspark_memavailable_sampler", "extract_layer8_native_metadata", "glm_mtp_capture",
            "measure_wire_rehash_readers", "vllm_prompt_smoke")


class Opaque:
    def __str__(self):
        return "opaque-\u00e9"


VALUES = {
    "nested-unicode": {"b": [1, {"z": None, "a": "caf\u00e9 \u2603 \U0001F600"}], "a": {"y": True, "x": 1.5}},
    "empty": [{}, [], ""],
    "surrogate": "\ud800",
    "nonfinite": {"nan": float("nan"), "inf": float("inf"), "-inf": float("-inf")},
    "custom-object": {"o": Opaque()},
    "mixed-keys": {1: "x", "a": 2},
}


def _outcome(encode, value):
    try:
        return encode(value)
    except (TypeError, ValueError) as error:
        return type(error), str(error)


@pytest.mark.parametrize("value", VALUES)
@pytest.mark.parametrize("profile", ORIGINAL_KWARGS)
def test_profile_matches_the_replaced_json_dumps(profile, value):
    want = _outcome(lambda v: json.dumps(v, sort_keys=True, **ORIGINAL_KWARGS[profile]), VALUES[value])
    assert _outcome(getattr(digests, profile).text, VALUES[value]) == want


def test_the_parity_cases_exercise_each_option():
    nonfinite, mixed, custom = VALUES["nonfinite"], VALUES["mixed-keys"], VALUES["custom-object"]
    assert digests.DIRECT_ASCII_LAX.text(nonfinite) == '{"-inf":-Infinity,"inf":Infinity,"nan":NaN}'
    for strict in ("DIRECT_ASCII_STRICT", "DIRECT_ASCII_SPACED_STRICT", "DIRECT_ASCII_INDENT2_STRICT"):
        with pytest.raises(ValueError, match="Out of range float values"):
            getattr(digests, strict).text(nonfinite)
    with pytest.raises(TypeError, match="not supported between instances"):
        digests.DIRECT_ASCII_SPACED_LAX.text(mixed)
    with pytest.raises(TypeError, match="not JSON serializable"):
        digests.DIRECT_ASCII_SPACED_LAX.text(custom)
    assert digests.DIRECT_ASCII_SPACED_LAX_DEFAULT_STR.text(custom) == '{"o": "opaque-\\u00e9"}'
    assert digests.DIRECT_ASCII_SPACED_LAX.text({"b": 1, "a": [2]}) == '{"a": [2], "b": 1}'
    assert digests.DIRECT_ASCII_INDENT1_LAX.text({"b": 1, "a": [2]}) == '{\n "a": [\n  2\n ],\n "b": 1\n}'
    assert digests.DIRECT_ASCII_INDENT2_LAX.text({"a": "\u00e9"}) == '{\n  "a": "\\u00e9"\n}'


def test_migrated_tools_keep_no_sorted_json_site():
    sites = set()
    for stem in MIGRATED:
        rel = f"tools/{stem}.py"
        sites |= inventory._digest_sites(rel, ast.parse((ROOT / rel).read_text(encoding="utf-8")))
    assert not {site for site in sites if site.startswith("sorted-json:")}
    assert {site for site in sites if "rehash" in site} == {
        "hashlib:tools/measure_wire_rehash_readers.py::_hash"}


def test_sampler_rows_and_error_record_keep_their_bytes(tmp_path, monkeypatch):
    monkeypatch.setattr(sampler, "_utc_now", lambda: "2026-12-09T00:00:00Z")
    monkeypatch.setattr(sampler, "_mem_available", lambda: 4096)
    ledger = tmp_path / "samples.jsonl"
    ledger.touch()
    sampler._append_sample(ledger, sequence=3, phase="ready")
    assert ledger.read_bytes() == (
        b'{"mem_available_bytes":4096,"observed_at":"2026-12-09T00:00:00Z","phase":"ready","sequence":3}\n')
    sampler._record_error(tmp_path, ValueError("bad \u00e9"))
    assert (tmp_path / "error.json").read_bytes() == (
        b'{\n  "detail": "bad \\u00e9",\n  "error_type": "ValueError",\n'
        b'  "observed_at": "2026-12-09T00:00:00Z",\n  "schema": "prismaquant.dspark_memory_sampler_error.v1"\n}\n')


def test_rehash_sweep_keeps_its_arm_line_and_report_bytes(tmp_path, monkeypatch, capsys):
    wire = next(rehash._candidates(tmp_path, "F", range(0, 1), 1))
    wire.write_bytes(b"\xe9" * 5)
    clock = iter((0.0, 2.0))
    monkeypatch.setattr(rehash, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    monkeypatch.setattr(rehash, "_proc_io", lambda: {"rchar": 0, "read_bytes": 0})
    monkeypatch.setattr(rehash, "_nfs_read", lambda mount: None)
    monkeypatch.setattr(rehash.os, "uname", lambda: SimpleNamespace(nodename="h\u00e9"))
    out = tmp_path / "report.json"
    assert rehash.main(["--wire-dir", str(tmp_path), "--format", "F", "--first-layer", "0",
                        "--last-layer", "0", "--experts", "1", "--readers", "1", "--out", str(out)]) == 0
    arm = (f'{{"bytes": 5, "files": 1, "first_file": "{wire.name}", "last_file": "{wire.name}", '
           '"mb_per_s": 0.0, "rchar_mb_per_s": 0.0, "read_bytes_mb_per_s": 0.0, "readers": 1, "seconds": 2.0}')
    assert capsys.readouterr().out == arm + "\n"
    assert out.read_text() == json.dumps({
        "arms": [json.loads(arm)], "block_bytes": 16 << 20, "format": "F", "host": "h\u00e9",
        "schema": "prismaquant.wire_rehash_reader_sweep.v1"}, indent=1, sort_keys=True) + "\n"
    assert '"host": "h\\u00e9"' in out.read_text()


def test_prompt_smoke_keeps_its_result_bytes(tmp_path, monkeypatch, capsys):
    class LLM:
        def __init__(self, **kwargs):
            pass

        def generate(self, prompts, sampling):
            return [SimpleNamespace(outputs=[SimpleNamespace(text=" Par\u00eds")])]

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=LLM, SamplingParams=lambda **kw: kw))
    monkeypatch.setattr(smoke, "time", SimpleNamespace(time=lambda: 1.0))
    out = tmp_path / "check" / "result.json"
    monkeypatch.setattr(sys, "argv", ["smoke", "--model", "/m", "--output-json", str(out)])
    assert smoke.main() == 0
    text = (
        '{\n  "distributed_executor_backend": null,\n  "dtype": "auto",\n  "generate_seconds": 0.0,\n'
        '  "init_seconds": 0.0,\n  "mode": "eager",\n  "model": "/m",\n  "outputs": [\n    " Par\\u00eds"\n  ],\n'
        '  "prompt": "The capital of France is",\n  "quantization": null,\n  "tensor_parallel_size": 1\n}')
    assert capsys.readouterr().out == text + "\n"
    assert out.read_text() == text + "\n"
