"""EXL3 sidecar and strict boundary checks. Budget one CPU and 2 GiB per worker."""
from copy import deepcopy
from dataclasses import asdict, replace
import gzip
import json
import os
from pathlib import Path
import sys

import pytest
import torch
from safetensors.torch import load_file, save_file

from prismaquant import exl3_compile as compiler, exl3_encode as encoder, exl3_spec as ex
from prismaquant.exl3_cache import CacheKey, Exl3Cache
from prismaquant.pact_campaign_wire import _exl3_wire_key

try:
    from compression import zstd
except ImportError:
    try:
        import zstandard as zstd
    except ImportError:
        zstd = None

PLAIN = "quantization_config.json"
GZIP, ZSTD = PLAIN + ".gz", PLAIN + ".zst"
STRICT = CacheKey("m.experts.0.w2", 3, "mul1", "source", "draw", "1.7.4", 0.025, 7, "auto", "ieee_fp32")
SECOND = replace(STRICT, unit="m.experts.1.w2")
validate = ex.validate_strict_exllamav3_1_7
Malformed = ex.MalformedExl3CheckpointError


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(old)


@pytest.mark.parametrize("compression,name", [("none", PLAIN), ("gzip", GZIP), ("zstd", ZSTD)])
def test_bounded_metadata(tmp_path, compression, name):
    path = tmp_path / name
    payload = b'{"compat_profile":"extended","text":"\xc3\xa9"}' + b" " * 65536
    if compression == "zstd" and zstd is None:
        with pytest.raises(ImportError, match="zstd sidecar support"):
            ex.compress_exl3_sidecar(payload, compression)
        return
    raw = ex.compress_exl3_sidecar(payload, compression)
    path.write_bytes(raw)
    assert ex.find_exl3_sidecar(tmp_path) == path
    expected = {"compat_profile": "extended", "text": "é"}
    assert ex.read_exl3_metadata(path, max_bytes=len(payload)) == expected
    assert ex.read_exl3_sidecar(tmp_path) == expected
    for limit in (128, len(payload) - 1):
        with pytest.raises(ValueError, match="exceeds metadata limit"):
            ex.read_exl3_sidecar(tmp_path, max_bytes=limit)
    if compression == "none":
        assert raw == payload
    else:
        for bad in (raw[:-1], raw + b"junk", raw + raw[:5], b"broken"):
            path.write_bytes(bad)
            with pytest.raises(ValueError):
                ex.read_exl3_metadata(path)


def test_metadata_limits_and_json(tmp_path):
    assert ex.MAX_METADATA_BYTES == 256 * 1024 * 1024
    path = tmp_path / PLAIN
    path.write_bytes(b"{}")
    for limit in (True, 0, -1, 2.0, None):
        with pytest.raises(ValueError, match="max_bytes"):
            ex.read_exl3_metadata(path, max_bytes=limit)
    for raw in (b'{"a":{"b":1,"b":1}}', b'{"a":NaN}', b'{"a":Infinity}', b'{"a":-Infinity}',
                b'{"a":"\xff"}', b"[]", b"null", b"{"):
        path.write_bytes(raw)
        with pytest.raises(ValueError):
            ex.read_exl3_metadata(path)
    with pytest.raises(ValueError, match="metadata file"):
        ex.read_exl3_metadata(tmp_path / "other.gz")
    with pytest.raises(ValueError, match="sidecar_compression"):
        ex.compress_exl3_sidecar(b"{}", "zip")


def test_only_one_regular_sidecar(tmp_path):
    root = tmp_path / "release"
    root.mkdir()
    plain, other = root / PLAIN, root / GZIP
    with pytest.raises(ValueError, match="missing"):
        ex.read_exl3_sidecar(root)
    plain.write_bytes(b"{}")
    link = tmp_path / "link"
    link.symlink_to(root)
    with pytest.raises(ValueError):
        ex.read_exl3_sidecar(link)
    other.symlink_to(root / "absent")
    with pytest.raises(ValueError, match="multiple"):
        ex.find_exl3_sidecar(root)
    other.unlink()
    other.write_bytes(gzip.compress(b"{}"))
    with pytest.raises(ValueError, match="multiple"):
        ex.read_exl3_sidecar(root)
    other.unlink()
    for create in (lambda: other.symlink_to(plain), lambda: os.mkfifo(other), other.mkdir):
        create()
        with pytest.raises(ValueError):
            ex.read_exl3_metadata(other)
        if not other.is_dir():
            other.unlink()
    (tmp_path / PLAIN).symlink_to(plain)
    with pytest.raises(ValueError):
        ex.read_exl3_metadata(tmp_path / PLAIN)
    with pytest.raises(ValueError):
        ex.read_exl3_sidecar(tmp_path)


@pytest.mark.parametrize("data", [{}, {"compat_profile": ex.COMPAT_STRICT}, {"compat_profile": "other"}])
def test_compressed_profile_required(tmp_path, data):
    path = tmp_path / GZIP
    path.write_bytes(gzip.compress(json.dumps(data).encode()))
    assert ex.read_exl3_metadata(path) == data
    with pytest.raises(ValueError, match="extended"):
        ex.read_exl3_sidecar(tmp_path)


def test_compact_mixed_formats_and_typed_overrides():
    base = dict(quant_format="exl3", bits_per_weight=3, mul1_multiplier=2212286765,
                rotation=dict(kind="hadamard", block_size=128), compute_hint=dict(out_dtype="fp16"), flag=True)
    change = dict(bits_per_weight=3.0, flag=1, rotation=dict(block_size=64),
                  compute_hint=dict(out_dtype="bf16", decode_activation="auto"), logical_shape=[100, 123])
    other = dict(quant_format="exl3_ext", ka=2, period16_mask=0)
    native = dict(quant_format="fp8_e4m3", scale_strategy="channel")
    storage = dict(c=dict(base | change, rotation=dict(kind="hadamard", block_size=64)),
                   b=base, a=base, raw={}, d=other, e=native)
    original = deepcopy(storage)
    compact = ex.compact_leaf_storage(storage)
    assert compact == dict(leaf_defaults=base, leaf_overrides=dict(c=change, d=other, e=native, raw={"quant_format": None}))
    assert list(compact["leaf_overrides"]) == ["c", "d", "e", "raw"]
    assert ex.compact_leaf_storage(dict(reversed(storage.items()))) == compact
    expanded = ex.expand_leaf_storage(**compact, leaf_names=storage)
    assert json.dumps(expanded, sort_keys=True) == json.dumps(dict(storage, raw={"quant_format": None}), sort_keys=True)
    expanded["a"]["rotation"].clear()
    expanded["c"]["logical_shape"].clear()
    assert expanded["b"] == base and compact["leaf_overrides"]["c"] == change
    compact["leaf_defaults"]["compute_hint"].clear()
    assert storage == original


def test_defaults_use_intersections_and_reset_formats():
    rows = dict(a=dict(quant_format="exl3", rotation={}, bits_per_weight=4, stored_tensors={"a.trellis": {}}),
                b=dict(quant_format="exl3", bits_per_weight=3), c={}, d={"quant_format": None})
    compact = ex.compact_leaf_storage(rows, omit_stored_tensors=False)
    assert compact["leaf_defaults"] == dict(quant_format="exl3", bits_per_weight=3)
    assert ex.expand_leaf_storage(**compact, leaf_names=rows) == dict(rows, c={"quant_format": None})
    assert "stored_tensors" not in ex.compact_leaf_storage(rows)["leaf_overrides"]["a"]
    assert rows["a"]["stored_tensors"] == {"a.trellis": {}}
    raw = dict(a={}, b=dict(quant_format=None), c=dict(quant_format="exl3"))
    compact = ex.compact_leaf_storage(raw)
    assert compact["leaf_defaults"] == {} and ex.expand_leaf_storage(**compact, leaf_names=raw) == raw
    for fmt in (None, "fp8_e4m3", 1.0, True):
        override = {"quant_format": fmt}
        assert ex.expand_leaf_storage({"quant_format": 1, "bits_per_weight": 3}, {"a": override}, ["a"]) == {"a": override}


@pytest.mark.parametrize("leaf", ["", "ext", "a.ext", "__exl3_pad__.0", None, 1])
def test_reserved_leaves(leaf):
    with pytest.raises(ValueError):
        ex.compact_leaf_storage({leaf: {}})
    with pytest.raises(ValueError):
        ex.expand_leaf_storage({}, {}, [leaf])


def test_malformed_compact_records():
    for defaults, overrides in ((None, {}), ({"logical_shape": []}, {}), ({"stored_tensors": {}}, {}),
                                ({}, {"other": {}}), ({}, {"a": None}), ({}, None), ({}, [])):
        with pytest.raises(ValueError):
            ex.expand_leaf_storage(defaults, overrides, ["a"])
    with pytest.raises(ValueError):
        ex.expand_leaf_storage({}, {}, [])
    for bad in ({}, {"a": []}, None, []):
        with pytest.raises(ValueError):
            ex.compact_leaf_storage(bad)
    with pytest.raises(ValueError):
        ex.compact_leaf_storage({"a": {}}, omit_stored_tensors=1)


def _plain_leaf(profile):
    summary = dict(quant_method="exl3", codebook="mul1", format_version="1.0", compat_profile=profile, must_understand=[])
    stored, headers = {}, {}
    for key, shape, start, end in (("p.weight", [2, 2], 0, 8), ("p.bias", [2], 8, 12)):
        headers[key] = dict(shape=shape, dtype="F16", data_offsets=[start, end])
        stored[key] = dict(shape=shape, dtype="F16", n_bytes=end - start)
    shards = {"model.safetensors": dict(header_len=256, data_size=12, tensors=headers)}
    arch = dict(expected_leaves={"p": dict(in_f=2, out_f=2, has_bias=True)})
    return dict(quantization_config=summary), dict(summary, tensor_storage={"p": dict(stored_tensors=stored)}), shards, {}, arch


def test_profile_and_summary_boundaries():
    cfg, qcfg, *physical = _plain_leaf(ex.COMPAT_STRICT)
    summary = cfg["quantization_config"]
    assert validate(cfg, qcfg, *physical) == []
    assert validate({}, qcfg, *physical, allow_missing_config_qcfg=True) == []
    assert ex.SIDECAR_ONLY_KEYS == {"tensor_storage", "leaf_defaults", "leaf_overrides"}
    for key in ex.SIDECAR_ONLY_KEYS:
        with pytest.raises(Malformed, match="config.json"):
            validate(dict(quantization_config=summary | {key: {}}), qcfg, *physical, allow_missing_config_qcfg=True)
    for invalid, sidecar in (([], qcfg), (cfg, list(qcfg.items())), (dict(quantization_config=None), qcfg)):
        with pytest.raises(Malformed):
            validate(invalid, sidecar, *physical)
    extended = dict(summary, compat_profile="extended")
    for form in (dict(leaf_defaults={}), dict(tensor_storage={"p": {}})):
        with pytest.raises(Malformed):
            validate(cfg, summary | form, *physical)
        candidate = extended | deepcopy(form)
        assert validate(dict(quantization_config=extended), candidate, *physical)
        assert candidate == extended | form
    compact = ex.compact_leaf_storage(qcfg["tensor_storage"], omit_stored_tensors=False)
    assert validate(dict(quantization_config=extended), extended | compact, *physical) == ["leaf_defaults: extended sidecar"]


def test_only_one_leaf_form_and_no_repair_of_explicit_descriptors():
    cfg, qcfg, *physical = _plain_leaf("extended")
    summary = cfg["quantization_config"]
    for bad in (summary, dict(summary, leaf_overrides={}), dict(qcfg, leaf_defaults={}), dict(qcfg, leaf_overrides={}),
                dict(summary, leaf_defaults={}, leaf_overrides=None), dict(summary, tensor_storage=None),
                dict(summary, tensor_storage={}), dict(summary, tensor_storage={"p": []})):
        with pytest.raises(Malformed):
            validate(cfg, bad, *physical)
    leaf = qcfg["tensor_storage"]["p"]
    stored = leaf["stored_tensors"]
    for bad in (None, {}, [], {"p.bias": stored["p.bias"]}, stored | {"p.bias": None},
                stored | {"p.bias": dict(stored["p.bias"], n_bytes=8)}):
        leaf["stored_tensors"] = bad
        with pytest.raises(Malformed):
            validate(cfg, qcfg, *physical)
    physical[-1]["expected_leaves"]["missing"] = dict(shape=[2])
    with pytest.raises(Malformed, match="missing stored_tensors"):
        validate(cfg, dict(summary, leaf_defaults={}), *physical)


class RawCompiler:
    def compile(self, args, pool, keys, **options):
        out = Path(args["out_dir"])
        for i, (leaf, key) in enumerate(keys.items(), 1):
            data = {f"{leaf}.{k}": t for k, t in load_file(pool / key.path).items()}
            if i == 1:
                data["norm.weight"] = torch.ones(4, dtype=torch.float16)
            save_file(data, out / f"model-{i:05}-of-00002.safetensors")
        for name in (PLAIN, GZIP, ZSTD):
            (out / name).write_bytes(b"stale")


@pytest.fixture
def checkpoint(tmp_path):
    src, pool = tmp_path / "src", tmp_path / "pool"
    src.mkdir()
    (src / "config.json").write_text("{}")
    leaves = {k.unit: dict(in_f=128, out_f=128) for k in (STRICT, SECOND)}
    weights = {leaf + ".weight": torch.zeros(128, 128) for leaf in leaves}
    save_file(weights | {"norm.weight": torch.ones(4, dtype=torch.float16)}, src / "model.safetensors")
    leaves["norm.weight"] = dict(kind="tensor", shape=[4], dtype="F16")
    mixed_key = replace(SECOND, rate=2)
    cache = Exl3Cache(pool)
    for key in (STRICT, SECOND, mixed_key):
        cache.put_tensors(key, dict(trellis=torch.zeros(8, 8, key.rate * 16, dtype=torch.int16),
                                    suh=torch.ones(128, dtype=torch.float16), svh=torch.ones(128, dtype=torch.float16),
                                    mul1=torch.tensor(0x83DCD12D - 2**32, dtype=torch.int32)))

    def release(name="out", *, mixed=False, backend=None, **options):
        out, arch = tmp_path / name, dict(expected_leaves=leaves)
        allocation = {k.unit: {"cache_key": k} for k in (STRICT, mixed_key if mixed else SECOND)}
        receipt = compiler.compile_checkpoint(src, pool, allocation, out, arch_info=arch,
                                              backend=backend or RawCompiler(), **options)
        cfg = ex.read_exl3_metadata(out / "config.json")
        arch["index"] = ex.read_exl3_metadata(out / compiler.INDEX)
        shards, markers, _, _ = compiler.read_checkpoint_headers(out)
        sidecar = ex.read_exl3_sidecar(out)
        assert cfg["quantization_config"] == {k: v for k, v in sidecar.items() if k not in ex.SIDECAR_ONLY_KEYS}
        case = cfg, sidecar, shards, markers, arch
        assert validate(*case) == receipt["strict_violations"]
        return out, receipt, case

    return release


def test_strict_default_bytes(checkpoint):
    out, receipt, (_, sidecar, *_) = checkpoint()
    assert receipt["compat_profile"] == ex.COMPAT_STRICT and receipt["strict_violations"] == []
    assert ex.find_exl3_sidecar(out) == out / PLAIN
    expected = dict(quant_method="exl3", codebook="mul1", version="1.7.4", format_version="1.0", bits=3.25,
                    compat_profile="exllamav3-1.7-strict", out_scales="auto", must_understand=[],
                    shard_alignment=dict(header_align_bytes=4096, tensor_ordering="tiered_desc", pad_tensors=False))
    storage = {"norm.weight": dict(stored_tensors={"norm.weight": dict(dtype="torch.float16", shape=[4], n_bytes=8)})}
    for leaf in (STRICT.unit, SECOND.unit):
        stored = {f"{leaf}.{suffix}": dict(dtype="torch." + tag, shape=shape, n_bytes=size)
                  for suffix, tag, shape, size in (("trellis", "int16", [8, 8, 48], 6144), ("mul1", "int32", [], 4),
                                                   ("suh", "float16", [128], 256), ("svh", "float16", [128], 256))}
        storage[leaf] = dict(quant_format="exl3", bits_per_weight=3, mul1_multiplier=2212286765, stored_tensors=stored)
    expected["tensor_storage"] = storage
    assert sidecar == expected
    assert (out / PLAIN).read_bytes() == (json.dumps(expected, sort_keys=True, indent=2) + "\n").encode()


def test_compile_option_boundaries(checkpoint, tmp_path):
    for options in (dict(sidecar_compression="zip"), dict(sidecar_compression=None), dict(compact_leaves=1)):
        with pytest.raises(ValueError, match="sidecar_compression|compact_leaves"):
            checkpoint(backend=object(), **options)
    for options in (dict(sidecar_compression="gzip"), dict(compact_leaves=True)):
        with pytest.raises(ValueError, match="uncompressed tensor_storage"):
            checkpoint(backend=object(), strict_only=True, **options)
        with pytest.raises(ValueError, match="uncompressed tensor_storage"):
            checkpoint(**options)
        assert not (tmp_path / "out").exists()


def test_missing_zstd_fails_before_backend(checkpoint, tmp_path, monkeypatch):
    for name in ("compression.zstd", "compression", "zstandard"):
        monkeypatch.setitem(sys.modules, name, None)
    (tmp_path / ZSTD).write_bytes(b"data")
    with pytest.raises(ImportError, match="compression.zstd or zstandard"):
        ex.read_exl3_sidecar(tmp_path)
    with pytest.raises(ImportError, match="compression.zstd or zstandard"):
        checkpoint(backend=object(), sidecar_compression="zstd", mixed=True)
    with pytest.raises(ValueError, match="uncompressed tensor_storage"):
        checkpoint(backend=object(), sidecar_compression="zstd", strict_only=True)


@pytest.mark.parametrize("compression,name,compact", [
    ("none", PLAIN, True), ("gzip", GZIP, True), ("gzip", GZIP, False), ("zstd", ZSTD, True)])
def test_extended_release(checkpoint, compression, name, compact):
    options = dict(mixed=True, compact_leaves=compact, sidecar_compression=compression)
    if compression == "zstd" and zstd is None:
        with pytest.raises(ImportError, match="zstd sidecar support"):
            checkpoint(**options)
        return
    out, receipt, (cfg, sidecar, shards, markers, arch) = checkpoint(**options)
    assert receipt["compat_profile"] == "extended" and receipt["strict_violations"] == ["must_understand: per_expert_mixed_k"]
    assert set(receipt["files"]) & {PLAIN, GZIP, ZSTD} == {name}
    for file, doc in (("config.json", cfg), (compiler.INDEX, arch["index"])):
        assert (out / file).read_bytes() == (json.dumps(doc, sort_keys=True, indent=2) + "\n").encode()
    raw = (out / name).read_bytes()
    entry = receipt["files"][name]
    assert entry["bytes"] == len(raw)
    assert f"{entry['sha256']}  {name}" in (out / compiler.SUMS).read_text().splitlines()
    expected = json.dumps(sidecar, sort_keys=True, separators=(",", ":")).encode()
    if compression == "none":
        assert raw == expected + b"\n"
    elif compression == "gzip":
        assert raw[4:8] == bytes(4) and gzip.decompress(raw) == expected
        again, _, _ = checkpoint("again", **options)
        assert (again / name).read_bytes() == raw
        assert (again / compiler.SUMS).read_bytes() == (out / compiler.SUMS).read_bytes()
    else:
        assert zstd.decompress(raw) == expected
    if compact:
        assert "stored_tensors" not in expected.decode() and "tensor_storage" not in sidecar
        assert sidecar["leaf_defaults"] == dict(quant_format="exl3", bits_per_weight=2, mul1_multiplier=2212286765,
                                                compute_hint={"prefill_activation": "int8"})
        assert sidecar["leaf_overrides"] == {STRICT.unit: {"bits_per_weight": 3}, "norm.weight": {"quant_format": None}}
    else:
        assert "leaf_defaults" not in sidecar and "leaf_overrides" not in sidecar
        for meta in sidecar["tensor_storage"].values():
            assert meta.pop("stored_tensors")
        assert validate(cfg, sidecar, shards, markers, arch) == receipt["strict_violations"]
    index = arch["index"]["weight_map"]
    good, wrong = STRICT.unit + ".ext.trellis", STRICT.unit + ".trellis"
    tensors = shards[index[good]]["tensors"]
    tensors[wrong] = tensors.pop(good)
    index[wrong] = index.pop(good)
    with pytest.raises(Malformed, match=r"0\.w2\.ext\.trellis"):
        validate(cfg, sidecar, shards, markers, arch)


def _descriptor(**rotation):
    return ex.ExtendedEncodeDescriptor.from_params(3, quant_format="exl3_ext", rotation=rotation)


def test_hessian_key_only_uses_input_rotation():
    args = dict(seed=7, scaled_hessian=True)
    default = (0.025, 7, True, "ieee_fp32")
    for desc in (None, _descriptor(), _descriptor(sides="in_only")):
        assert encoder._factor_key(args, "ieee_fp32", desc) == default
    for rotation, expected in ((dict(sides="out_only"), ("none", 0, False)),
                               (dict(sides="none", kind="none", block_size=0), ("none", 0, False)),
                               (dict(block_size=64), ("hadamard", 64, True)),
                               (dict(kind="dct"), ("dct", 128, True))):
        assert encoder._factor_key(args, "tf32", _descriptor(**rotation)) == (0.025, 7, True, expected, "tf32")


@pytest.mark.parametrize("rotation", [dict(sides="out_only"), dict(block_size=64)])
def test_shared_hessian_refuses_different_inputs(rotation):
    class Backend:
        EXL3_EXTENDED_CAPABILITIES = frozenset({"custom_rotation"})

    args = dict(weight=torch.ones(2, 2), H_data={"H": torch.eye(2)}, devices=["cpu"])
    with pytest.raises(ValueError, match="share a Hessian.*input rotation"):
        encoder.encode_linear_batch([dict(args, descriptor=_descriptor(**rot)) for rot in ({}, rotation)], backend=Backend())


def test_strict_wire_key_binds_format_at_same_rate():
    assert _exl3_wire_key(STRICT.unit, "EXL3_K3", dict(cache_key=asdict(STRICT))) == STRICT
    extended = replace(STRICT, quant_format="exl3_ext")
    with pytest.raises(ValueError, match="different EXL3 cache key"):
        _exl3_wire_key(STRICT.unit, "EXL3_K3", dict(cache_key=asdict(extended)))
