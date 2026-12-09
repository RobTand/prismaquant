"""One captured document supplies identity, lane facts and format facts."""
import hashlib
import json

import pytest

from prismaquant import tessera_runtime_contract as runtime
from prismaquant.lane_eligibility import load_eligibility_table, load_published_formats
from prismaquant.tessera_serving_runtime_pin import TesseraServingRuntimePinError
from pathlib import Path


def test_snapshot_facts_keep_the_captured_document_after_replacement(tmp_path):
    original = runtime.installed_runtime_snapshot()
    path = tmp_path / "runtime_contract.json"
    path.write_bytes(original.raw)
    captured = runtime.read_runtime_snapshot(path)
    changed = json.loads(original.raw)
    changed["lane_eligibility"] = None
    changed["formats"] = []
    replacement = json.dumps(changed).encode()
    path.write_bytes(replacement)

    assert captured.eligibility.cells == original.eligibility.cells
    assert captured.published_formats == original.published_formats
    assert captured.eligibility.contract_sha256 == hashlib.sha256(original.raw).hexdigest()
    current = runtime.read_runtime_snapshot(path)
    assert current.eligibility.present is False
    assert current.published_formats == {}
    assert current.eligibility.contract_sha256 == hashlib.sha256(replacement).hexdigest()


def test_file_adapters_preserve_explicit_version_labels_and_same_facts(tmp_path):
    snapshot = runtime.installed_runtime_snapshot()
    path = tmp_path / "runtime_contract.json"
    path.write_bytes(snapshot.raw)
    table = load_eligibility_table("fixture-version", contract_path=path)
    assert table.runtime_version == "fixture-version"
    assert table.runtime_commit == ""
    assert table.cells == snapshot.eligibility.cells
    assert table.contract_sha256 == snapshot.sha256
    assert load_published_formats(contract_path=path) == snapshot.published_formats


def test_exact_pin_checks_the_snapshot_even_after_the_file_is_restored(tmp_path):
    original = runtime.installed_runtime_snapshot()
    changed = json.loads(original.raw)
    changed["contract_version"] += 1
    path = tmp_path / "runtime_contract.json"
    path.write_text(json.dumps(changed))
    unreviewed = runtime.read_runtime_snapshot(path)
    path.write_bytes(original.raw)

    original.require_exact_pin()
    with pytest.raises(TesseraServingRuntimePinError):
        unreviewed.require_exact_pin()


def test_format_adapter_mutation_does_not_change_the_snapshot(tmp_path):
    original = runtime.installed_runtime_snapshot()
    path = tmp_path / "runtime_contract.json"
    path.write_bytes(original.raw)
    family = next(iter(original.published_formats))
    formats = load_published_formats(contract_path=path)
    formats[family]["family"] = "different"
    formats[family]["reader_rate_range_q256"][0] = 0
    assert runtime.read_runtime_snapshot(path).published_formats[family]["family"] == family
    assert runtime.read_runtime_snapshot(path).published_formats[family][
        "reader_rate_range_q256"] == original.published_formats[family]["reader_rate_range_q256"]


def test_snapshot_format_views_are_owned_by_the_query(tmp_path):
    original = runtime.installed_runtime_snapshot()
    path = tmp_path / "runtime_contract.json"
    path.write_bytes(original.raw)
    captured = runtime.read_runtime_snapshot(path)
    family = next(iter(captured.published_formats))
    view = captured.published_formats
    view[family]["reader_rate_range_q256"][0] = 0

    assert captured.published_formats[family]["reader_rate_range_q256"] == (
        original.published_formats[family]["reader_rate_range_q256"])


def test_missing_file_and_missing_table_remain_distinct(tmp_path):
    path = tmp_path / "runtime_contract.json"
    missing = load_eligibility_table(contract_path=path)
    assert missing.present is False
    assert missing.contract_sha256 == ""
    assert load_published_formats(contract_path=path) == {}
    path.write_text('{"formats": []}')
    absent = load_eligibility_table(contract_path=path)
    assert absent.present is False
    assert absent.contract_sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert "packages no 'lane_eligibility'" in absent.absent_reason


# --- moved from test_tessera_runtime_read.py ------------------------------------------------
# Contract facts and provenance must describe the same bytes.

def _contract_file(tmp_path):
    raw = runtime.contract_path().read_bytes()
    path = tmp_path / "runtime_contract.json"
    path.write_bytes(raw)
    return path, raw, json.loads(raw)


def test_development_reader_parses_the_bytes_it_hashed(monkeypatch, tmp_path):
    path, raw, payload = _contract_file(tmp_path)
    changed = {**payload, "contract_version": payload["contract_version"] + 1}
    changed_raw = json.dumps(changed).encode()
    original_read = Path.read_bytes

    def replace_after_read(self):
        captured = original_read(self)
        if self == path:
            self.write_bytes(changed_raw)
        return captured

    monkeypatch.setattr(runtime, "contract_path", lambda: path)
    monkeypatch.setenv(runtime.TESSERA_DEV_PIN_ENV, "identity-regression")
    monkeypatch.setattr(Path, "read_bytes", replace_after_read)
    parsed = runtime.load_tessera_contract()

    assert original_read(path) == changed_raw
    assert parsed.contract_version == payload["contract_version"]
    assert parsed.sha256 == hashlib.sha256(raw).hexdigest()


def test_development_reader_keeps_answer_equivalent_byte_drift(monkeypatch, tmp_path):
    path, raw, payload = _contract_file(tmp_path)
    changed = {**payload, "contract_version": payload["contract_version"] + 1}
    changed_raw = json.dumps(changed).encode()
    path.write_bytes(changed_raw)
    monkeypatch.setattr(runtime, "contract_path", lambda: path)
    monkeypatch.setenv(runtime.TESSERA_DEV_PIN_ENV, "prose-only-drift")

    parsed = runtime.load_tessera_contract()

    assert parsed.contract_version == changed["contract_version"]
    assert parsed.sha256 == hashlib.sha256(changed_raw).hexdigest()
    assert parsed.sha256 != hashlib.sha256(raw).hexdigest()
    assert runtime.contract_answer(parsed) == runtime.TESSERA_DEV_PIN_ANSWER
    assert parsed.identity()["bytes_are_the_reviewed_bytes"] is False


def test_declared_reader_refuses_replaced_bytes_after_a_cached_read(tmp_path):
    path, raw, payload = _contract_file(tmp_path)
    digest = hashlib.sha256(raw).hexdigest()
    first = runtime.read_tessera_contract(str(path), digest, "fixture")
    changed = {**payload, "contract_version": payload["contract_version"] + 1}
    changed_raw = json.dumps(changed).encode()
    path.write_bytes(changed_raw)

    with pytest.raises(runtime.TesseraContractError, match="declared digest"):
        runtime.read_tessera_contract(str(path), digest, "fixture")

    current = runtime.read_tessera_contract(
        str(path), hashlib.sha256(changed_raw).hexdigest(), "fixture")
    assert first.contract_version == payload["contract_version"]
    assert current.contract_version == changed["contract_version"]
    assert current.sha256 == hashlib.sha256(changed_raw).hexdigest()
