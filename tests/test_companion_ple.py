"""The universal release quantizes none of the PLE; a companion is an explicit, versioned opt-in (PQ #6197)."""
import json

import pytest

from prismaquant import companion_ple
from prismaquant.digests import DIRECT_ASCII_STRICT as codec
from prismaquant.companion_ple import CompanionPleRefused, manifest, parse_mode, verify_published, write_into

PLE = dict(shards=["ple-00002.safetensors", "ple-00001.safetensors"], resident_bytes=0, params=1_000)


def test_the_default_is_no_companion_and_writes_nothing(tmp_path):
    assert parse_mode(None) == companion_ple.DEFAULT_MODE == "none"
    assert manifest("none", PLE) is None
    assert write_into(tmp_path, None, PLE) == write_into(tmp_path, "none", PLE) == ()
    assert list(tmp_path.iterdir()) == []  # a default package is byte-identical


def test_main_keeps_zero_percent_of_the_ple_quantized():
    bf16 = {"a": dict(dtype="BF16", shape=[4, 8]), "b": dict(dtype="BF16", shape=[2])}
    assert companion_ple.quantized_fraction(bf16) == 0
    companion_ple.require_universal_ple(bf16)
    mixed = bf16 | {"c": dict(dtype="F8_E4M3", shape=[34])}
    assert companion_ple.quantized_fraction(mixed) == 0.5
    with pytest.raises(CompanionPleRefused, match="must be BF16"):
        companion_ple.require_universal_ple(mixed, " at ple-00001")


@pytest.mark.parametrize("empty", [dict(dtype="F8_E4M3", shape=[0, 64]), dict(dtype="F16", shape=[0])])
def test_a_zero_element_tensor_that_is_not_bf16_is_refused(empty):
    bf16 = {"a": dict(dtype="BF16", shape=[4, 8]), "z": dict(dtype="BF16", shape=[0, 64])}
    companion_ple.require_universal_ple(bf16)  # a zero-element BF16 tensor is universal
    companion_ple.require_universal_ple({"z": bf16["z"]})
    for headers in ({"e": empty}, bf16 | {"e": empty}):
        assert companion_ple.quantized_fraction(headers) == 0  # the element share does not see it
        with pytest.raises(CompanionPleRefused, match="must be BF16 in the universal release at ple-00001"):
            companion_ple.require_universal_ple(headers, " at ple-00001")


def test_the_companion_manifest_round_trips_and_states_zero_quantization(tmp_path):
    assert write_into(tmp_path, "host_pinned_bf16", PLE) == (companion_ple.FILENAME,)
    path = tmp_path / companion_ple.FILENAME
    record = json.loads(path.read_bytes())
    assert record == manifest("host_pinned_bf16", PLE)
    assert record["schema"] == "prismaquant.companion_ple.v1" and record["quantized_fraction"] == 0
    assert record["dtype"] == "BF16" and record["resident_bytes"] == 0 and record["params"] == 1_000
    assert record["shards"] == ["ple-00001.safetensors", "ple-00002.safetensors"]
    assert record["placement"] == dict(discrete_gpu=["pinned_host", "rdma_gather"], unified_memory="resident")
    assert path.read_bytes() == codec.encoded(record)
    verify_published(tmp_path, {companion_ple.FILENAME: {}}, PLE)
    verify_published(tmp_path, {}, PLE)  # nothing published, nothing to verify


def test_a_published_manifest_that_differs_from_its_catalog_is_refused(tmp_path):
    write_into(tmp_path, "host_pinned_bf16", PLE)
    path = tmp_path / companion_ple.FILENAME
    forged = dict(json.loads(path.read_bytes()), quantized_fraction=0.5)
    path.write_bytes(codec.encoded(forged))
    with pytest.raises(CompanionPleRefused, match="differs from the catalog"):
        verify_published(tmp_path, {companion_ple.FILENAME: {}}, PLE)
    path.write_bytes(b"not json")
    with pytest.raises(CompanionPleRefused, match="unreadable"):
        verify_published(tmp_path, {companion_ple.FILENAME: {}}, PLE)
    write_into(tmp_path, "host_pinned_bf16", PLE)
    with pytest.raises(CompanionPleRefused, match="differs from the catalog"):
        verify_published(tmp_path, {companion_ple.FILENAME: {}}, dict(PLE, params=2))


def test_a_compressed_companion_is_refused_until_the_pinned_runtime_publishes_its_route(tmp_path):
    with pytest.raises(CompanionPleRefused, match="pinned runtime contract publishes"):
        manifest("compressed_companion", PLE)
    with pytest.raises(CompanionPleRefused):
        write_into(tmp_path, "compressed_companion", PLE)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("bad", ["", "bf16", "host_pinned", "NONE", 1])
def test_an_unknown_mode_refuses(bad):
    with pytest.raises(CompanionPleRefused, match="companion_ple_mode"):
        parse_mode(bad)


@pytest.mark.parametrize("ple", [dict(shards=[], resident_bytes=0, params=0), dict(shards=["x"], resident_bytes=8, params=1)])
def test_a_companion_needs_a_host_ple_with_no_gpu_bytes(ple):
    with pytest.raises(CompanionPleRefused, match="0 B"):
        manifest("host_pinned_bf16", ple)


def test_native_table_fraction_and_roster_include_scale_siblings():
    native = {"x.weight": "F8_E4M3", "x.scale": "F8_E8M0"}
    rows = {"x.weight": dict(dtype="F8_E4M3", shape=[4, 64]), "x.scale": dict(dtype="F8_E8M0", shape=[4, 2])}
    companion_ple.require_universal_ple(rows, source_dtypes=native)
    assert companion_ple.quantized_fraction(rows, native) == 0
    for key, fraction in (("x.weight", 32 / 33), ("x.scale", 1 / 33)):
        changed = rows | {key: dict(rows[key], dtype="BF16")}
        assert companion_ple.quantized_fraction(changed, native) == fraction
        with pytest.raises(CompanionPleRefused, match="dtype"):
            companion_ple.require_universal_ple(changed, source_dtypes=native)
    with pytest.raises(CompanionPleRefused, match="roster"):
        companion_ple.require_universal_ple({"x.weight": rows["x.weight"]}, source_dtypes=native)
    with pytest.raises(CompanionPleRefused, match="BF16"):
        manifest("host_pinned_bf16", PLE | dict(payload_bytes=264))
