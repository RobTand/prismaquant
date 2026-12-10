"""The universal release quantizes none of the PLE; a companion is an explicit, versioned opt-in (PQ #6197)."""
import json

import pytest

from prismaquant import companion_ple
from prismaquant.digests import DIRECT_ASCII_STRICT as codec
from prismaquant.companion_ple import CompanionPleRefused, manifest, parse_mode, write_manifest
from prismaquant.pact_checkpoint_catalog import SENSITIVITY

PLE = dict(shards=["ple-00002.safetensors", "ple-00001.safetensors"], resident_bytes=0, params=1_000)


def catalog(root):
    path = root / "catalog" / SENSITIVITY
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dict(components=dict(ple=PLE))))


def test_the_default_is_no_companion_and_writes_nothing(tmp_path):
    assert parse_mode(None) == companion_ple.DEFAULT_MODE == "none"
    assert manifest("none", PLE) is None
    assert write_manifest(tmp_path, {}) is None
    assert write_manifest(tmp_path, dict(companion_ple_mode="none")) is None
    assert list(tmp_path.iterdir()) == []  # not even the catalog was read: a default export is byte-identical


def test_main_keeps_zero_percent_of_the_ple_quantized():
    bf16 = {"a": dict(dtype="BF16", shape=[4, 8]), "b": dict(dtype="BF16", shape=[2])}
    assert companion_ple.quantized_fraction(bf16) == 0
    companion_ple.require_universal_ple(bf16)
    mixed = bf16 | {"c": dict(dtype="F8_E4M3", shape=[34])}
    assert companion_ple.quantized_fraction(mixed) == 0.5
    with pytest.raises(CompanionPleRefused, match="must be BF16"):
        companion_ple.require_universal_ple(mixed, " at ple-00001")


def test_the_companion_manifest_round_trips_and_states_zero_quantization(tmp_path):
    catalog(tmp_path)
    path = write_manifest(tmp_path, dict(companion_ple_mode="host_pinned_bf16"))
    record = json.loads(path.read_bytes())
    assert record == manifest("host_pinned_bf16", PLE)
    assert record["schema"] == "prismaquant.companion_ple.v1" and record["quantized_fraction"] == 0
    assert record["dtype"] == "BF16" and record["resident_bytes"] == 0 and record["params"] == 1_000
    assert record["shards"] == ["ple-00001.safetensors", "ple-00002.safetensors"]
    assert record["placement"] == dict(discrete_gpu=["pinned_host", "rdma_gather"], unified_memory="resident")
    assert path.read_bytes() == codec.encoded(record)


def test_a_compressed_companion_is_refused_until_the_pinned_runtime_publishes_its_route(tmp_path):
    with pytest.raises(CompanionPleRefused, match="pinned runtime contract publishes"):
        manifest("compressed_companion", PLE)
    catalog(tmp_path)
    with pytest.raises(CompanionPleRefused):
        write_manifest(tmp_path, dict(companion_ple_mode="compressed_companion"))
    assert not (tmp_path / companion_ple.FILENAME).exists()


@pytest.mark.parametrize("bad", ["", "bf16", "host_pinned", "NONE", 1])
def test_an_unknown_mode_refuses(bad):
    with pytest.raises(CompanionPleRefused, match="companion_ple_mode"):
        parse_mode(bad)


@pytest.mark.parametrize("ple", [dict(shards=[], resident_bytes=0, params=0), dict(shards=["x"], resident_bytes=8, params=1)])
def test_a_companion_needs_a_host_ple_with_no_gpu_bytes(ple):
    with pytest.raises(CompanionPleRefused, match="0 B"):
        manifest("host_pinned_bf16", ple)
