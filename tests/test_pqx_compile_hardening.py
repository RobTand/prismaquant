"""Synthetic CPU checkpoints. Budget one core and 1 GiB per worker."""
from argparse import Namespace
from copy import deepcopy
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
from types import ModuleType

import pytest
import torch
from safetensors.torch import load_file, save_file

from prismaquant import pqx_compile as xc, pqx_pool as pool, pqx_spec as wire, pact_campaign_plan as planner
from prismaquant.digests import bytes_sha256hex

MODEL, CONFIG, ASSET = "model.safetensors", "config.json", "tokens.json"
LINEAR, EMBED, STACK = "net.layers.0.q_proj", "net.embed.weight", "net.layers.0.experts"
PAIR, DOWN = STACK + ".gate_up_proj", STACK + ".down_proj"
STRICT = ["EXL3_K2", "EXL3_K2P5", "EXL3_K3", "EXL3_K6"]
BAD_HASH = "0" * 64


@pytest.fixture(scope="module", autouse=True)
def one_core():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


@dataclass
class Scope:
    dense_layer_end: int = 0


def plan_for(root, cfg, menus, *, packed=False, half=True, components=None):
    profile = Namespace(name="generic", pact_layer_count=lambda _: 1, body_layer_prefix=lambda: "net.layers",
                        live_to_recipe_name=lambda k: k.removeprefix("net."), is_pinned_name=lambda _: False,
                        source_passthrough_prefixes=lambda: (), linear_leaves=lambda: (), release=lambda: None,
                        packed_expert_projection_names=lambda p: ("gate_proj", "up_proj") if p == "gate_up_proj" else (p,))
    structure = Namespace(id="generic", pact=Scope(), packed_experts=Namespace(param_names=("gate_up_proj", "down_proj")),
                          optional_components=components, file_backed_tables=None, scale_suffix=None,
                          unpacked_expert_projection_names=())
    spec = dict(candidate_formats=menus, q_half_bits=half) | ({"excluded_components": sorted(components)} if components else {})
    if packed:
        spec["packed_source_layout"] = "out_first_chunked"
    return planner._pqx_plan(spec, root, cfg, json.dumps(cfg).encode(), profile, structure,
                              Namespace(id="pqx", export_container="pqx"))[0]


@pytest.mark.parametrize("menu", ["dense", "routed_moe", "lm_head"])
@pytest.mark.parametrize("half", [False, True])
@pytest.mark.parametrize("fmt", ["EXL3_EXT_KA4_MAAAA", "EXL3_EXT_KA5_MAAAA", "EXL3_EXT_KA6_MAAAA",
                                 "EXL3_EXT_KA2_M000F", "EXL3_EXT_KA3_M0000"])
def test_strict_menus_reject_extended_before_header_read(tmp_path, menu, half, fmt):
    with pytest.raises(ValueError, match=f"strict PQX forbids extended format {fmt}"):
        plan_for(tmp_path, {}, {"dense": STRICT, menu: [fmt]}, half=half)


def expert_case(root, packed=True):
    cfg = dict(architectures=[], tie_word_embeddings=False, vocab_size=128, hidden_size=128,
               num_experts=2, moe_intermediate_size=128)
    shapes = {LINEAR + ".weight": (128, 128), EMBED: (5, 128), "lm_head.weight": (128, 128)}
    if packed:
        shapes.update({PAIR: (2, 256, 128), DOWN: (2, 128, 128)})
    else:
        shapes.update({f"{STACK}.{e}.{p}_proj.weight": (128, 128) for e in range(2) for p in ("gate", "up", "down")})
    save_file({k: torch.zeros(shape, dtype=torch.bfloat16) for k, shape in shapes.items()}, root / MODEL)
    (root / CONFIG).write_text(json.dumps(cfg))
    plan = plan_for(root, cfg, dict(dense=STRICT, routed_moe=STRICT, lm_head=STRICT), packed=packed)
    return plan, xc.read_checkpoint_headers(root)[0]


class Writer:
    def __init__(self, *, hidden=(), flip=None, leak=None, shard=MODEL):
        self.hidden, self.flip, self.leak = set(hidden), flip, leak
        self.shard = shard

    def compile(self, args, pool, keys, **options):
        self.args = args
        src, out = Path(args["in_dir"]), Path(args["out_dir"])
        hidden = self.hidden.union(*(args.get(k, ()) for k in ("excluded_keys", "replaced_ring_keys", "replaced_scale_keys")))
        data = {k: t for k, t in load_file(src / self.shard).items()
                if k not in hidden and k.removesuffix(".weight") not in keys}
        for leaf, key in keys.items():
            data.update({f"{leaf}.{k}": t for k, t in load_file(pool / key.path).items()})
        if self.leak:
            data[self.leak] = torch.ones(1)
        if self.flip:
            data[self.flip] = data[self.flip].clone()
            data[self.flip].reshape(-1).view(torch.uint8)[0] ^= 1
        save_file(data, out / MODEL)
        for name in (ASSET, "aux.json"):
            if (src / name).exists():
                (out / name).write_bytes((src / name).read_bytes())


def inputs(root, arch, rates):
    cache, allocation = root / "pool", {}
    for leaf, rate in rates.items():
        key = pool.CacheKey(leaf, rate, "mul1", "src", "draw", "1.7.4", 0.025, 7, "auto", "ieee_fp32")
        path = cache / key.path
        path.parent.mkdir(parents=True)
        data = dict(trellis=torch.zeros(8, 8, 16 * rate, dtype=torch.int16), suh=torch.ones(128, dtype=torch.float16),
                    svh=torch.ones(128, dtype=torch.float16), mul1=torch.tensor(0x83DCD12D - 2**32, dtype=torch.int32))
        save_file(data, path, metadata=dict(schema=pool.SCHEMA, key=key.text()))
        allocation[leaf] = dict(cache_key=key, size=path.stat().st_size)
    return dict(source_dir=root, pool=cache, allocation=allocation, arch_info=arch, output_dir=root / "out",
                backend=Writer(hidden=arch.get("packed_source_tensors", {})))


def refuses(case, match, error=ValueError, **options):
    with pytest.raises(error, match=match):
        xc.compile_checkpoint(**(case | options))
    assert not case["output_dir"].exists()


@pytest.mark.parametrize("packed", [True, False])
def test_strict_plan_to_physical_release(tmp_path, packed):
    plan, headers = expert_case(tmp_path, packed)
    assert plan["format_entries"] == {f: dict(grid="mul1", q256=q) for f, q in zip(STRICT, (512, 640, 768, 1536))}
    arch = xc.build_physical_owner_map(plan, headers)
    gate = f"{STACK}.1.gate_proj"
    assert arch["recipe_to_leaf"]["layers.0.q_proj"] == LINEAR
    assert arch["leaf_to_recipe"][gate] == "layers.0.experts.1.gate_proj"
    assert arch["expected_leaves"][gate]["moe_role"] == (STACK, 1, "gate_proj")
    assert arch["expected_leaves"][EMBED] == dict(kind="tensor", shape=[5, 128], dtype="BF16")
    assert arch["copied_source_keys"] == [EMBED] and arch["has_separate_lm_head"] and arch["gated"]
    owners = {PAIR: [f"{STACK}.{e}.{p}_proj" for e in (0, 1) for p in ("gate", "up")],
              DOWN: [f"{STACK}.{e}.down_proj" for e in (0, 1)]}
    assert arch["packed_source_tensors"] == (owners if packed else {})
    direct = [LINEAR, "lm_head"] + ([] if packed else owners[PAIR] + owners[DOWN])
    assert arch["direct_source_keys"] == sorted(n + ".weight" for n in direct)
    case = inputs(tmp_path, arch, dict.fromkeys(arch["leaf_to_recipe"], 2))
    if packed:
        refuses(case, "protected tensor", component_selection=text(keys=[PAIR]))
    receipt = xc.compile_checkpoint(**case)
    assert receipt["compat_profile"] == wire.COMPAT_STRICT
    assert {"component_selection", "ring_replacement"}.isdisjoint(receipt)
    tensors = load_file(case["output_dir"] / MODEL)
    assert gate + ".trellis" in tensors and EMBED in tensors and not tensors.keys() & owners.keys()


def test_checked_plan_ownership(tmp_path):
    plan, headers = expert_case(tmp_path)
    gate, up = "layers.0.experts.0.gate_proj", "layers.0.experts.0.up_proj"

    def reject(match, *, edit_plan=None, edit_header=None, **kwargs):
        p, h = deepcopy(plan), deepcopy(headers)
        if edit_plan:
            edit_plan(p)
        if edit_header:
            edit_header(h[MODEL]["tensors"])
        with pytest.raises(ValueError, match=match):
            xc.build_physical_owner_map(p, h, **kwargs)

    def missing(p):
        del p["expert_units"][up], p["units"][up]

    reject("coverage", edit_plan=missing)
    reject("duplicate packed slice", edit_plan=lambda p: p["expert_units"][up]["source_slice"].update(selector="first_half"))
    reject("plan units", edit_plan=lambda p: p["units"].update(orphan={}))
    reject("packed source slice", edit_header=lambda h: h.update({plan["expert_units"][gate]["tensor"]: h[EMBED]}))
    reject("packed source shape", edit_header=lambda h: h[PAIR].update(shape=[2, 128, 128]))
    reject("packed source slice", edit_plan=lambda p: p["expert_units"][gate]["source_slice"].update(transpose=True))
    reject("duplicate physical leaf", edit_plan=lambda p: p["expert_units"][up].update(tensor=p["expert_units"][gate]["tensor"]))
    reject("dimensions", edit_plan=lambda p: p["units"][up].update(in_features=True))
    reject("dimensions", edit_plan=lambda p: p["expert_units"][up].update(expert=False))
    reject("excluded_keys", excluded_keys={"missing"})
    reject("replaced_keys", replaced_keys={"missing"})
    reject("duplicate", replaced_keys=[EMBED, EMBED])
    reject("overlap", excluded_keys={EMBED}, replaced_keys={EMBED})
    reject("source tensor", excluded_keys={PAIR})
    reject("source tensor", replaced_keys={LINEAR + ".weight"})
    with pytest.raises(ValueError, match="duplicate source tensor"):
        xc.build_physical_owner_map(plan, headers | {"other": headers[MODEL]})
    headers[MODEL]["tensors"][LINEAR + ".bias"] = dict(shape=[128], dtype="F16")
    arch = xc.build_physical_owner_map(plan, headers, excluded_keys=[EMBED])
    assert arch["expected_leaves"][LINEAR]["has_bias"] and arch["copied_source_keys"] == []
    reject("bias", replaced_keys={LINEAR + ".bias"})


def base_case(tmp_path, *, rates=None, extra=None, leaves=None):
    root = tmp_path / "src"
    root.mkdir()
    rates = rates or {LINEAR: 2}
    (root / CONFIG).write_text(json.dumps(dict(architectures=[], aux_config={"width": 4}, text_config={"width": 128})))
    (root / ASSET).write_bytes(b"{}")
    data = {n + ".weight": torch.zeros(128, 128, dtype=torch.bfloat16) for n in rates}
    data[EMBED] = torch.ones(5, 128, dtype=torch.bfloat16)
    save_file(data | (extra or {}), root / MODEL)
    owners = {n: dict(in_f=128, out_f=128) for n in rates}
    owners[EMBED] = dict(kind="tensor", shape=[5, 128], dtype="BF16")
    return inputs(root, dict(expected_leaves=owners | (leaves or {})), rates)


def text(**group):
    return dict(mode="text", excluded_groups={"aux": group})


@pytest.fixture
def auxiliary(tmp_path):
    data = {"aux.block.weight": torch.ones(4, dtype=torch.float16), "aux.block.bias": torch.zeros(4, dtype=torch.float16),
            "extra": torch.zeros(2, dtype=torch.float32), "aux2.weight": torch.ones(2, dtype=torch.float32)}
    leaves = {"aux.block": dict(shape=[4], has_bias=True), "extra": dict(kind="tensor", shape=[2]),
              "aux2.weight": dict(kind="tensor", shape=[2])}
    case = base_case(tmp_path, extra=data, leaves=leaves)
    (case["source_dir"] / "aux.json").write_text("{}")
    return case


TEXT = text(keys=["extra"], prefixes=["aux"], config_keys=["aux_config"], asset_files=["aux.json"])
HIDDEN = ["aux.block.bias", "aux.block.weight", "extra"]


def test_text_selection_and_receipt(auxiliary):
    out = auxiliary["output_dir"]
    original = deepcopy(auxiliary["arch_info"])
    receipt = xc.compile_checkpoint(**auxiliary, component_selection=TEXT)
    assert receipt["component_selection"] == dict(mode="text", excluded_key_count=3, excluded_bytes=24,
        excluded_groups={"aux": dict(keys=HIDDEN, config_keys=["aux_config"], asset_files=["aux.json"])})
    assert auxiliary["backend"].args["excluded_keys"] == HIDDEN and auxiliary["arch_info"] == original
    tensors = load_file(out / MODEL)
    assert "aux2.weight" in tensors and not tensors.keys() & set(HIDDEN)
    cfg = json.loads((out / CONFIG).read_bytes())
    assert "aux_config" not in cfg and cfg["text_config"] == {"width": 128}
    assert (out / ASSET).read_bytes() == b"{}" and not (out / "aux.json").exists()
    assert set(wire.read_pqx_sidecar(out)["tensor_storage"]) == {LINEAR, EMBED, "aux2.weight"}


@pytest.mark.parametrize("selection,match", [
    (dict(TEXT, mode="full"), "mode"), (dict(TEXT, unknown=1), "component_selection"),
    (text(keys=["unknown"]), "unknown"), (text(keys=["extra", "extra"]), "duplicate"),
    (text(prefixes=["au"]), "unmatched"), (text(prefixes=[""]), "invalid"),
    (text(keys=[LINEAR + ".weight"]), "protected tensor"), (text(keys=["aux.block.bias"]), "partial"),
    (text(config_keys=["text_config"]), "protected"), (text(config_keys=["unknown"]), "missing"),
    (text(asset_files=["unknown"]), "missing"), (text(asset_files=["../aux.json"]), "invalid"),
    (text(asset_files=[CONFIG]), "invalid"), (text(asset_files=[MODEL]), "invalid"),
    (text(keys=[]), "invalid"), (text(unknown=["x"]), "invalid"),
    *[(dict(mode="text", excluded_groups=TEXT["excluded_groups"] | {"other": group}), "overlapping")
      for group in (dict(prefixes=["aux."]), dict(config_keys=["aux_config"]), dict(asset_files=["aux.json"]))],
])
def test_invalid_component_selection(auxiliary, selection, match):
    refuses(auxiliary, match, component_selection=selection)


def test_cannot_exclude_head(auxiliary):
    refuses(auxiliary, "protected tensor", component_selection=TEXT, head_leaf="aux.block")


def test_excluded_shard_reads_header_only_unless_pinned(tmp_path, monkeypatch):
    case = base_case(tmp_path)
    src, first = case["source_dir"], "model-00001-of-00002.safetensors"
    (src / MODEL).rename(src / first)
    second = src / "model-00002-of-00002.safetensors"
    save_file({"aux.data": torch.ones(16, dtype=torch.float32)}, second)
    case.update(component_selection=text(prefixes=["aux."]), backend=Writer(shard=first))
    refuses(case, "sha256 mismatch", source_sha256={second.name: BAD_HASH}, backend=object())
    length = int.from_bytes(second.read_bytes()[:8], "little")
    reads, pread = [], os.pread
    with second.open("rb") as file:
        def read(fd, n, pos):
            if os.path.sameopenfile(fd, file.fileno()):
                reads.append((n, pos))
            return pread(fd, n, pos)

        with monkeypatch.context() as patch:
            patch.setattr(os, "pread", read)
            receipt = xc.compile_checkpoint(**case)
    assert receipt["component_selection"]["excluded_bytes"] == 64
    assert reads == [(8, 0), (length, 8)]


@pytest.mark.parametrize("mtp,vision", [(True, False), (False, True)])
def test_auxiliary_backend_contract(auxiliary, mtp, vision):
    flags = dict(mtp_model=mtp, vision_model=vision)
    refuses(auxiliary, "text mode", component_selection=TEXT, **flags)
    with pytest.raises(ValueError, match="backend that constructs"):
        xc._Exllamav3Backend("1.7.4").compile({}, None, {}, **flags)


def test_default_backend_hides_selected_keys_and_pins_pool_reads(auxiliary, monkeypatch):
    class Variant:
        def __init__(self, main):
            self.main = main

        def has_tensor(self, k):
            return k in self.main

    def module(name, **values):
        mod = ModuleType(name)
        vars(mod).update(values)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    src = auxiliary["source_dir"]
    raw = load_file(src / MODEL)
    entry = auxiliary["allocation"][LINEAR]
    path = auxiliary["pool"] / entry["cache_key"].path
    entry["sha256"] = bytes_sha256hex(path.read_bytes())

    def compile_model(args, model, config, tokenizer):
        view = config.stc
        assert view.has_tensor(EMBED) and view.has_tensor(LINEAR + ".trellis")
        assert all(not view.has_tensor(k) and view.get_tensor(k, optional=True) is None for k in HIDDEN)
        flip_last_byte(path)
        view.get_tensor(LINEAR + ".trellis")

    loader = Namespace(from_directory=lambda _: Namespace(stc=raw))
    factory = Namespace(from_config=lambda _: None)
    module("exllamav3", Config=loader, Model=factory, Tokenizer=factory)
    module("exllamav3.version", __version__="1.7.4")
    module("exllamav3.conversion", compile=Namespace(compile_model=compile_model, create_quantization_config_json=None))
    module("exllamav3.loader")
    module("exllamav3.loader.safetensors", VariantSafetensorsCollection=Variant, convert_dtype=None)
    refuses(auxiliary, "sha256 mismatch", backend=None, component_selection=TEXT)


RING, TABLE, AUX = "net.ring", "net.ring.table", "net.ring.aux"


@pytest.fixture
def ring(tmp_path):
    raw = {TABLE: torch.ones(8, 16, dtype=torch.bfloat16), AUX: torch.zeros(2, dtype=torch.int64)}
    leaves = {RING: {"kind": "ple", "rows": 8, "dim": 16, "heads": 2, "layers": 1},
              TABLE: dict(kind="tensor", shape=[8, 16])}
    case = base_case(tmp_path, extra=raw, leaves=leaves)
    path = tmp_path / xc.SIDECAR
    data = {f"{RING}.shard_{i}.trellis": torch.full((4, 3), i, dtype=torch.int16) for i in (0, 1)}
    data.update({RING + ".head_bias": torch.zeros(2, 16, dtype=torch.float16),
                 RING + ".head_offsets": torch.zeros(2, dtype=torch.int64),
                 RING + ".head_vocab_sizes": torch.ones(2, dtype=torch.int64),
                 RING + ".layer_multipliers": torch.ones(1, dtype=torch.int64)})
    save_file(data, path, metadata=dict(format="exl3_ngram_trellis", version="1", codebook="mul1", K="2",
                                        rows="8", row_dim="16", shard_rows="4", source="raw"))
    return case, dict(path=path, leaf=RING, sha256=bytes_sha256hex(path.read_bytes()), replaced_keys=[TABLE, AUX], row_count=8)


@pytest.mark.parametrize("local", [False, True])
def test_verified_ring_sidecar_release(ring, local):
    case, spec = ring
    out, source = case["output_dir"], spec["path"]
    if local:
        (case["source_dir"] / xc.SIDECAR).write_bytes(source.read_bytes())
        del spec["path"]
    receipt = xc.compile_checkpoint(**case, ring_replacement=spec)
    assert case["backend"].args["replaced_ring_keys"] == [AUX, TABLE]
    assert TABLE in case["arch_info"]["expected_leaves"]
    size = (out / xc.SIDECAR).stat().st_size
    assert receipt["ring_replacement"] == dict(leaf=RING, source_sha256=spec["sha256"], replaced_keys=[AUX, TABLE],
                                               replaced_bytes=272, sidecar_bytes=size, fixed_bytes_delta=size - 272)
    index = json.loads((out / xc.INDEX).read_bytes())
    assert set(index["weight_map"].values()) == {MODEL}
    assert not any(k.startswith(RING) for k in index["weight_map"])
    headers, markers, _, _ = xc.read_checkpoint_headers(out)
    assert headers[xc.SIDECAR]["__metadata__"]["source"] == ""
    actual = load_file(out / xc.SIDECAR)
    assert all(torch.equal(actual[k], t) for k, t in load_file(source).items())
    arch = deepcopy(case["arch_info"])
    del arch["expected_leaves"][TABLE]
    cfg = json.loads((out / CONFIG).read_bytes())
    assert wire.validate_strict_exllamav3_1_7(cfg, wire.read_pqx_sidecar(out), headers, markers, dict(arch, index=index)) == []


@pytest.mark.parametrize("change,match", [
    (dict(sha256=BAD_HASH), "sha256 mismatch"), (dict(sha256="bad"), "sha256"),
    (dict(row_count=True), "row_count"), (dict(row_count=7), "row_count"),
    (dict(replaced_keys=[TABLE]), "double ownership"), (dict(replaced_keys=[AUX]), "double ownership"),
    (dict(replaced_keys=[TABLE, TABLE]), "duplicate"), (dict(replaced_keys=["missing"]), "unknown"),
    (dict(replaced_keys=[]), "empty"), (dict(replaced_keys=[LINEAR + ".weight"]), "protected"),
    (dict(leaf="other"), "ring leaf"), (dict(path=None), "cannot open"),
])
def test_invalid_ring_never_calls_backend(ring, change, match):
    case, spec = ring
    refuses(case, match, backend=object(), ring_replacement=spec | change)


def test_ring_contract_and_dual_ownership(ring):
    case, spec = ring
    missing = dict(spec)
    del missing["replaced_keys"]
    refuses(case, "ring_replacement", ring_replacement=missing)
    refuses(case, "protected", ring_replacement=spec, component_selection=text(keys=[TABLE]))
    refuses(case, "cannot disable", ring_replacement=spec, verify_payload_hashes=False)
    for leak in (TABLE, RING + ".head_bias"):
        refuses(case, "double ownership", RuntimeError, ring_replacement=spec, backend=Writer(leak=leak))
    (case["source_dir"] / xc.SIDECAR).write_bytes(spec["path"].read_bytes())
    refuses(case, "ambiguous", ring_replacement=spec, backend=object())
    refuses(case, "double ownership", backend=object())


def test_ring_header_must_match_leaf_and_rows(ring):
    case, spec = ring
    case["arch_info"]["expected_leaves"][RING]["rows"] = 9
    refuses(case, "row_count differs", backend=object(), ring_replacement=dict(spec, row_count=9))
    path = spec["path"]
    save_file({"foreign.weight": torch.ones(1)}, path)
    spec.update(sha256=bytes_sha256hex(path.read_bytes()), row_count=None)
    refuses(case, "outside", backend=object(), ring_replacement=spec)


def test_ring_bytes_cannot_change_during_compile(ring):
    case, spec = ring

    class ChangeRing(Writer):
        def compile(self, *args, **kwargs):
            flip_last_byte(spec["path"])
            super().compile(*args, **kwargs)

    refuses(case, "payload sha256 mismatch for net.ring", backend=ChangeRing(), ring_replacement=spec)


def flip_last_byte(path):
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(data)


def test_bounded_file_and_tensor_digests(tmp_path, monkeypatch):
    path = tmp_path / "spans"
    block = bytes(1 << 22) + b"1"
    header = {"tail": dict(dtype="U8", shape=[4], data_offsets=[len(block), len(block) + 4]),
              "body": dict(dtype="U8", shape=[len(block)], data_offsets=[0, len(block)])}
    blob = json.dumps(header).encode()
    raw = len(blob).to_bytes(8, "little") + blob + block + b"last"
    start = 8 + len(blob)
    path.write_bytes(raw)
    pread, reads = os.pread, []

    def record(fd, n, pos):
        reads.append((n, pos))
        return pread(fd, n, pos)

    with path.open("rb") as file:
        monkeypatch.setattr(os, "pread", record)
        fd = file.fileno()
        assert pool.hash_safetensors_fd(fd, len(raw), start, header, tensor_keys={"body"}) == (
            bytes_sha256hex(raw), {"body": bytes_sha256hex(block)})
        assert reads == [(8, 0), (len(blob), 8), (1 << 22, start), (1, start + (1 << 22)), (4, start + len(block)), (1, len(raw))]
        with pytest.raises(ValueError, match="offsets"):
            pool.hash_safetensors_fd(fd, len(raw), start, {"tail": header["tail"]})
        with pytest.raises(ValueError, match="grew"):
            pool.hash_safetensors_fd(fd, 4, 4, {})
        with pytest.raises(ValueError, match="truncated"):
            pool.hash_safetensors_fd(fd, len(raw) + 1, len(raw) + 1, {})


def test_reader_pins_and_payload_corruption(tmp_path):
    case = base_case(tmp_path)
    key = case["allocation"][LINEAR]["cache_key"]
    path = case["pool"] / key.path
    size = path.stat().st_size
    sha = bytes_sha256hex(path.read_bytes())
    reader = pool.PqxReader([tmp_path / "absent", case["pool"]])
    assert pool.PqxReader([]).entry_digests(key) is None
    pin = dict(path=key.path, size=size)
    assert reader.get(key, sha256=sha) == pin
    found, header = reader.tensor_header(key, size=size, sha256=sha)
    assert found == pin and header["trellis"]["shape"] == [8, 8, 32]
    assert reader.locate_header(key, sha256=sha) == (str(case["pool"].resolve()), pin, header)
    assert reader.read_tensors(key, sha256=sha)[1]["mul1"].item() == 0x83DCD12D - 2**32
    digest, parts = reader.entry_digests(key, size=size, sha256=sha)
    assert digest == sha and parts["trellis"] == bytes_sha256hex(bytes(4096))
    assert parts["mul1"] == bytes_sha256hex(bytes.fromhex("2dd1dc83"))
    with pytest.raises(ValueError, match="pinned size"):
        reader.entry_digests(key, size=size - 1)
    flip_last_byte(path)
    assert reader.get(key) == pin
    for read in (reader.get, reader.tensor_header, reader.locate_header, reader.read_tensors, reader.entry_digests):
        with pytest.raises(ValueError, match="invalid PQX sha256"):
            read(key, sha256="x" * 64)
        with pytest.raises(ValueError, match="sha256 mismatch"):
            read(key, sha256=sha)


@pytest.mark.parametrize("key", [EMBED, LINEAR + ".trellis", LINEAR + ".mul1", STACK + ".1.down_proj.trellis"])
def test_changed_backend_bytes_never_publish(tmp_path, key):
    mixed = key.startswith(STACK)
    rates = {STACK + ".0.down_proj": 2, STACK + ".1.down_proj": 3} if mixed else None
    case = base_case(tmp_path, rates=rates)
    if key.endswith(".mul1"):
        refuses(case, "mul1", wire.MalformedPqxCheckpointError, backend=Writer(flip=key))
    else:
        emitted = key.replace(".trellis", ".ext.trellis") if mixed else key
        refuses(case, "payload sha256 mismatch for " + emitted, backend=Writer(flip=key))


def test_release_file_must_match_hash_from_writer(tmp_path, monkeypatch):
    write = xc.write_aligned_shard

    def change_after_write(path, *args, **kwargs):
        result = write(path, *args, **kwargs)
        path.chmod(0o600)
        flip_last_byte(path)
        return result

    monkeypatch.setattr(xc, "write_aligned_shard", change_after_write)
    refuses(base_case(tmp_path), "model.safetensors: sha256 mismatch")


def test_compile_pins_and_unmodified_release(tmp_path):
    case = base_case(tmp_path)
    src = case["source_dir"]
    entry = case["allocation"][LINEAR]
    (src / xc.INDEX).write_text(json.dumps({"weight_map": {LINEAR + ".weight": MODEL, EMBED: MODEL}}))
    pins = {name: bytes_sha256hex((src / name).read_bytes()) for name in (MODEL, CONFIG, ASSET, xc.INDEX)}
    refuses(case, "cannot disable", source_sha256={}, verify_payload_hashes=False)
    refuses(case, "boolean", verify_payload_hashes=1)
    for bad in ([], {"../tokens.json": BAD_HASH}, {ASSET: "x"}, {"missing": BAD_HASH}):
        refuses(case, "source_sha256", source_sha256=bad)
    for name in pins:
        refuses(case, "sha256 mismatch", source_sha256=pins | {name: BAD_HASH})
    (src / "omitted").write_bytes(b"")
    refuses(case, "missing asset", source_sha256={"omitted": bytes_sha256hex(b"")})
    entry["sha256"] = None
    refuses(case, "allocation sha256")
    entry["sha256"] = BAD_HASH
    refuses(case, "cannot disable", verify_payload_hashes=False)
    refuses(case, "sha256 mismatch", backend=object())
    entry["sha256"] = bytes_sha256hex((case["pool"] / entry["cache_key"].path).read_bytes())
    receipt = xc.compile_checkpoint(**case, source_sha256=pins, verify_payload_hashes=True)
    out = case["output_dir"]
    assert receipt["files"][ASSET]["sha256"] == pins[ASSET]
    assert receipt["files"][MODEL]["sha256"] == bytes_sha256hex((out / MODEL).read_bytes())
    assert torch.equal(load_file(out / MODEL)[EMBED], torch.ones(5, 128, dtype=torch.bfloat16))


def test_unpinned_full_mode_preserves_release(tmp_path):
    case = base_case(tmp_path)
    default = xc.compile_checkpoint(**case)
    full = xc.compile_checkpoint(**(case | dict(output_dir=tmp_path / "full")), verify_payload_hashes=False,
                                 component_selection=dict(mode="full"))
    assert default["files"] == full["files"] and "component_selection" not in default
    assert full["component_selection"] == dict(mode="full", excluded_groups={}, excluded_key_count=0, excluded_bytes=0)


def test_nullable_rotation_and_hint_round_trip():
    common = dict(quant_format="exl3", rotation=dict(kind="hadamard", block_size=128),
                  compute_hint=dict(prefill_activation="int8", out_dtype="fp16"))
    rows = {"a": common, "b": common, "c": dict(common, rotation={"kind": "hadamard"}, compute_hint={"out_dtype": "fp16"}),
            "d": dict(common, rotation=None, compute_hint=None)}
    compact = wire.compact_leaf_storage(rows)
    assert compact["leaf_defaults"] == {"quant_format": "exl3"}
    assert wire.expand_leaf_storage(**compact, leaf_names=rows) == rows


def test_compressor_object_api(monkeypatch):
    class Compressor:
        def compress(self, payload):
            return b"frame" + payload

    monkeypatch.setitem(sys.modules, "compression", None)
    monkeypatch.setitem(sys.modules, "zstandard", Namespace(ZstdCompressor=Compressor))
    assert wire.compress_pqx_sidecar(b"data", "zstd") == b"framedata"


def _nested_cfg():
    return dict(
        architectures=[],
        model_type="generic",
        aux_config={"width": 4},
        text_config={
            "width": 128,
            "hidden_size": 128,
            "vocab_size": 32,
            "model_type": "generic_text",
            "aux_head": True,
            "aux_num_hidden_layers": 2,
            "a": {"c": 1, "keep": 2},
            "a-b": 3,
            "ab": 4,
            "sibling": {"nested": [1, 2]},
        },
        untouched={"flag": False},
    )


def test_nested_config_keys_and_overrides_in_compile(auxiliary):
    src, out = auxiliary["source_dir"], auxiliary["output_dir"]
    (src / CONFIG).write_text(json.dumps(_nested_cfg()))
    nested_override = {"enabled": False}
    selection = dict(
        mode="text",
        excluded_groups={
            "aux": dict(
                keys=["extra"],
                prefixes=["aux"],
                config_keys=["aux_config", "text_config.aux_head", "text_config.aux_num_hidden_layers",
                             "text_config.a.c", "text_config.ab"],
                asset_files=["aux.json"],
            ),
        },
        config_overrides={
            "language_model_only": True,
            "text_config.aux_state": nested_override,
            "text_config.width": 64,
        },
    )
    snapshot = deepcopy(selection)
    receipt = xc.compile_checkpoint(**auxiliary, component_selection=selection)
    nested_override["enabled"] = True
    assert selection["excluded_groups"] == snapshot["excluded_groups"]
    cfg = json.loads((out / CONFIG).read_bytes())
    assert cfg["language_model_only"] is True
    assert "aux_config" not in cfg and cfg["untouched"] == {"flag": False}
    text_cfg = cfg["text_config"]
    assert "aux_head" not in text_cfg and "aux_num_hidden_layers" not in text_cfg and "ab" not in text_cfg
    assert text_cfg["a"] == {"keep": 2} and text_cfg["a-b"] == 3 and text_cfg["sibling"] == {"nested": [1, 2]}
    assert text_cfg["aux_state"] == {"enabled": False} and text_cfg["width"] == 64
    assert text_cfg["hidden_size"] == 128 and text_cfg["vocab_size"] == 32
    assert receipt["component_selection"] == dict(
        mode="text",
        excluded_groups={"aux": dict(
            keys=HIDDEN,
            config_keys=["aux_config", "text_config.a.c", "text_config.ab", "text_config.aux_head",
                         "text_config.aux_num_hidden_layers"],
            asset_files=["aux.json"],
        )},
        excluded_key_count=3,
        excluded_bytes=24,
        config_overrides={
            "language_model_only": True,
            "text_config.aux_state": {"enabled": False},
            "text_config.width": 64,
        },
    )


def test_component_exclusions_deep_copies_edited_branch_without_mutation(tmp_path):
    source_cfg = _nested_cfg()
    original = deepcopy(source_cfg)
    selection = dict(
        mode="text",
        excluded_groups={"aux": dict(config_keys=["text_config.aux_head"])},
        config_overrides={"language_model_only": True, "text_config.aux_note": None},
    )
    updated, excluded, assets, ledger = xc._component_exclusions(selection, {}, source_cfg, tmp_path, False)
    assert excluded == set() and assets == set()
    assert source_cfg == original and "aux_head" in source_cfg["text_config"]
    assert updated is not source_cfg and updated["text_config"] is not source_cfg["text_config"]
    assert updated["text_config"]["sibling"] is not source_cfg["text_config"]["sibling"]
    updated["text_config"]["sibling"]["nested"].append(99)
    assert source_cfg["text_config"]["sibling"]["nested"] == [1, 2]
    assert updated["language_model_only"] is True and updated["text_config"]["aux_note"] is None
    assert ledger["config_overrides"] == {"language_model_only": True, "text_config.aux_note": None}


def test_component_selection_override_only_and_empty_override(tmp_path):
    case = base_case(tmp_path)
    (case["source_dir"] / CONFIG).write_text(json.dumps(_nested_cfg()))
    empty = xc.compile_checkpoint(**(case | dict(output_dir=tmp_path / "empty")),
                                  component_selection=dict(mode="text", config_overrides={}))
    assert "config_overrides" not in empty["component_selection"]
    only = xc.compile_checkpoint(**(case | dict(output_dir=tmp_path / "only")),
                                 component_selection=dict(mode="text", config_overrides={"language_model_only": True}))
    assert only["component_selection"]["config_overrides"] == {"language_model_only": True}
    assert json.loads((tmp_path / "only" / CONFIG).read_bytes())["language_model_only"] is True
    full_empty = xc.compile_checkpoint(**(case | dict(output_dir=tmp_path / "full")),
                                       component_selection=dict(mode="full", config_overrides={}))
    assert full_empty["component_selection"] == dict(mode="full", excluded_groups={}, excluded_key_count=0,
                                                     excluded_bytes=0)


@pytest.mark.parametrize("selection,match", [
    (dict(mode="full", config_overrides={"language_model_only": True}), "mode"),
    (dict(mode="text", config_overrides=[]), "config_overrides"),
    (dict(mode="text", config_overrides={"": True}), "invalid config key"),
    (dict(mode="text", config_overrides={1: True}), "invalid config key"),
    (dict(mode="text", config_overrides={"text_config..x": True}), "invalid config key"),
    (dict(mode="text", config_overrides={".x": True}), "invalid config key"),
    (dict(mode="text", config_overrides={"x.": True}), "invalid config key"),
    (text(config_keys=["text_config..aux_head"]), "invalid config key"),
    (text(config_keys=["text_config."]), "invalid config key"),
    (text(config_keys=[".aux_config"]), "invalid config key"),
    (text(config_keys=["text_config"]), "protected"),
    (text(config_keys=["text_config.hidden_size"]), "protected"),
    (text(config_keys=["text_config.vocab_size"]), "protected"),
    (text(config_keys=["text_config.model_type"]), "protected"),
    (text(config_keys=["quantization_config"]), "protected"),
    (text(config_keys=["text_config.missing"]), "missing"),
    (text(config_keys=["missing.child"]), "missing"),
    (text(config_keys=["text_config.width.child"]), "non-dict"),
    (text(config_keys=["text_config.a", "text_config.a-b", "text_config.a.c"]), "overlapping"),
    (dict(mode="text", excluded_groups={"g1": dict(config_keys=["text_config.a"]),
                                        "g2": dict(config_keys=["text_config.a.c"])}), "overlapping"),
    (dict(mode="text", config_overrides={"text_config": {"width": 64}}), "protected"),
    (dict(mode="text", config_overrides={"model_type": "x"}), "protected"),
    (dict(mode="text", config_overrides={"architectures": ["X"]}), "protected"),
    (dict(mode="text", config_overrides={"tie_word_embeddings": True}), "protected"),
    (dict(mode="text", config_overrides={"text_config.tie_word_embeddings": True}), "protected"),
    (dict(mode="text", config_overrides={"text_config.tie_embedding": True}), "protected"),
    (dict(mode="text", config_overrides={"text_config.hidden_size": 64}), "protected"),
    (dict(mode="text", config_overrides={"text_config.vocab_size": 16}), "protected"),
    (dict(mode="text", config_overrides={"text_config.model_type": "x"}), "protected"),
    (dict(mode="text", config_overrides={"quantization_config.bits": 4}), "protected"),
    (dict(mode="text", config_overrides={"text_config.quantization_config.bits": 4}), "protected"),
    (dict(mode="text", config_overrides={"_name_or_path": "x"}), "protected"),
    (dict(mode="text", config_overrides={"aux_nested": {"_name_or_path": "x"}}), "protected"),
    (dict(mode="text", config_overrides={"aux_nested": {"original_quantization_config": {}}}), "protected"),
    (dict(mode="text", config_overrides={"missing.child": True}), "missing"),
    (dict(mode="text", config_overrides={"text_config.missing.child": True}), "missing"),
    (dict(mode="text", config_overrides={"text_config.width.child": True}), "non-dict"),
    (dict(mode="text", config_overrides={"text_config.a": {}, "text_config.a-b": 1, "text_config.a.c": 2}), "overlapping"),
    (dict(mode="text", excluded_groups={"g": dict(config_keys=["text_config.aux_head"])},
          config_overrides={"text_config.aux_head": False}), "conflicting"),
    (dict(mode="text", excluded_groups={"g": dict(config_keys=["text_config.a"])},
          config_overrides={"text_config.a.c": 2}), "conflicting"),
    (dict(mode="text", excluded_groups={"g": dict(config_keys=["text_config.a.c"])},
          config_overrides={"text_config.a": {}}), "conflicting"),
    (dict(mode="text", config_overrides={"flag": float("nan")}), "non-finite"),
    (dict(mode="text", config_overrides={"flag": float("inf")}), "non-finite"),
    (dict(mode="text", config_overrides={"flag": (1, 2)}), "invalid config override value"),
    (dict(mode="text", config_overrides={"flag": {1: "a"}}), "invalid or protected"),
])
def test_invalid_nested_config_selection_fails_closed(tmp_path, selection, match):
    source_cfg = _nested_cfg()
    original = deepcopy(source_cfg)
    with pytest.raises(ValueError, match=match):
        xc._component_exclusions(selection, {}, source_cfg, tmp_path, False)
    assert source_cfg == original


def test_cyclic_config_override_fails_closed(tmp_path):
    cyc = {}
    cyc["self"] = cyc
    source_cfg = _nested_cfg()
    with pytest.raises(ValueError, match="cyclic"):
        xc._component_exclusions(dict(mode="text", config_overrides={"loop": cyc}), {}, source_cfg, tmp_path, False)


MX, F8, FIX = "net.layers.0.mx_proj", "net.layers.0.f8_proj", "net.layers.0.fix"
SIDE = {"mtp": ["net.mtp."], "vision": ["net.vision."]}
SIDE_KEYS = ["net.mtp.w.scale", "net.mtp.w.weight", "net.vision.x"]
SIDE_TEXT = dict(mode="text", excluded_groups={group: dict(prefixes=p) for group, p in SIDE.items()})


def fp8(rows, cols):
    return torch.zeros(rows, cols, dtype=torch.float8_e4m3fn)


def scaled_case(tmp_path, grid=(2, 4)):
    """Plan a block-FP8 linear with partial 32 x 32 blocks, then add a packed MXFP4 linear and its 1 x 32 scales."""
    root = tmp_path / "src"
    root.mkdir()
    cfg = dict(architectures=[], quantization_config=dict(weight_block_size=[32, 32]))
    (root / CONFIG).write_text(json.dumps(cfg))
    data = {F8 + ".weight": fp8(48, 100), F8 + ".scale": torch.ones(2, 4), FIX + ".weight": fp8(8, 32),
            FIX + ".scale": torch.ones(1, 1), EMBED: torch.ones(5, 128, dtype=torch.bfloat16),
            "net.mtp.w.weight": fp8(32, 32), "net.mtp.w.scale": torch.ones(1, 1), "net.vision.x": torch.ones(4)}
    save_file(data, root / MODEL)
    plan = plan_for(root, cfg, dict(dense=STRICT), components=SIDE)
    save_file(data | {F8 + ".scale": torch.ones(grid), MX + ".weight": torch.zeros(128, 64, dtype=torch.uint8),
                      MX + ".scale": torch.ones(128, 4, dtype=torch.uint8)}, root / MODEL)
    plan["source_keys"]["layers.0.mx_proj"], plan["source_scales"]["layers.0.mx_proj"] = MX + ".weight", MX + ".scale"
    plan["units"]["layers.0.mx_proj"] = dict(in_features=128, out_features=128)
    return plan, xc.read_checkpoint_headers(root)[0], root


def test_paired_scales_and_planned_exclusions_release(tmp_path):
    plan, headers, root = scaled_case(tmp_path)
    assert plan["source_scales"] == {"layers.0.f8_proj": F8 + ".scale", "layers.0.mx_proj": MX + ".scale"}
    with pytest.raises(ValueError, match="differ from the plan"):
        xc.build_physical_owner_map(plan, headers, excluded_keys=SIDE_KEYS[1:])
    arch = xc.build_physical_owner_map(plan, headers, excluded_keys=SIDE_KEYS)
    assert arch["paired_source_scales"] == {F8: F8 + ".scale", MX: MX + ".scale"}
    assert arch["excluded_source_keys"] == SIDE_KEYS and arch["copied_source_keys"] == [EMBED, FIX + ".scale", FIX + ".weight"]
    case = inputs(root, arch, {F8: 2, MX: 2})
    for selection in (None, text(prefixes=["net.mtp."]), text(keys=SIDE_KEYS[1:])):
        refuses(case, "exactly the plan", component_selection=selection)
    refuses(case, "strict PQX compile refuses", component_selection=SIDE_TEXT, strict_only=True)
    receipt = xc.compile_checkpoint(**case, component_selection=SIDE_TEXT)
    assert receipt["compat_profile"] == wire.COMPAT_EXTENDED and receipt["strict_violations"] == [FIX + ".weight: F8_E4M3"]
    assert receipt["paired_source_scales"] == dict(count=2, bytes=32 + 512)
    assert case["backend"].args["replaced_scale_keys"] == [F8 + ".scale", MX + ".scale"]
    tensors = load_file(case["output_dir"] / MODEL)
    assert {MX + ".trellis", FIX + ".scale", EMBED} <= tensors.keys()
    assert tensors.keys().isdisjoint([F8 + ".scale", F8 + ".weight", MX + ".scale", MX + ".weight", *SIDE_KEYS])


@pytest.mark.parametrize("edit,match", [
    (lambda p, h: p["source_scales"].pop("layers.0.mx_proj"), "direct source"),
    (lambda p, h: p["source_scales"].update({"layers.0.mx_proj": FIX + ".scale"}), "direct source"),
    (lambda p, h: p["source_scales"].update({"layers.0.mx_proj": F8 + ".scale"}), "source_scales"),
    (lambda p, h: p["source_scales"].update({"layers.0.mx_proj": "missing"}), "source_scales"),
    (lambda p, h: p["source_scales"].update({"layers.0.f8_proj": EMBED}), "direct source"),
    (lambda p, h: p["source_scales"].update({"layers.0.f8_proj": "net.mtp.w.scale"}), "source_scales"),
    (lambda p, h: h[MODEL]["tensors"].update({MX + ".scale_inv": h[MODEL]["tensors"][EMBED]}), "unclaimed source"),
    (lambda p, h: h[MODEL]["tensors"].update({"net.ghost.scale": dict(shape=[1, 1], dtype="F32")}), "orphan"),
    (lambda p, h: h[MODEL]["tensors"][FIX + ".weight"].update(dtype="BF16"), "orphan"),
    (lambda p, h: (p["source_scales"].pop("layers.0.f8_proj"), h[MODEL]["tensors"][F8 + ".weight"].update(dtype="F8_E4M3FNUZ")), "direct source"),
    (lambda p, h: h[MODEL]["tensors"].update({"net.vision.block.weight": dict(shape=[4], dtype="F32")}), "partial component exclusion"),
    (lambda p, h: p["excluded_source_bytes"].pop("net.mtp.w.scale"), "partial component exclusion"),
    (lambda p, h: p["excluded_source_bytes"].pop("net.mtp.w.weight"), "partial component exclusion"),
    (lambda p, h: p["excluded_source_bytes"].update({"net.vision.x": 9}), "excluded_source_bytes"),
])
def test_owner_map_refuses_unpaired_or_split_sources(tmp_path, edit, match):
    plan, headers, _ = scaled_case(tmp_path)
    edit(plan, headers)
    with pytest.raises(ValueError, match=match):
        xc.build_physical_owner_map(plan, headers)


def test_compile_refuses_unclaimed_or_stale_scales(tmp_path):
    plan, headers, root = scaled_case(tmp_path)
    arch = xc.build_physical_owner_map(plan, headers)
    case = inputs(root, arch, {F8: 2, MX: 2}) | dict(component_selection=SIDE_TEXT)
    refuses(case, "different tensor set", RuntimeError, backend=Writer(leak=F8 + ".scale"))
    refuses(case, "must be allocated", allocation={F8: case["allocation"][F8]})
    refuses(case, "reused paired", arch_info=dict(arch, paired_source_scales={F8: F8 + ".scale", MX: F8 + ".scale"}))
    refuses(case, "paired source scale", arch_info=dict(arch, paired_source_scales={MX: F8 + ".scale"}))
    refuses(case, "unclaimed source tensor net.layers.0.mx_proj.scale",
            arch_info=dict(arch, paired_source_scales={F8: F8 + ".scale"}))
    empty_arch = xc.build_physical_owner_map(deepcopy(plan) | dict(excluded_source_bytes={}), headers)
    assert empty_arch["excluded_source_keys"] == []
    refuses(case, "exactly the plan", backend=object(), arch_info=empty_arch, component_selection=text(keys=[FIX + ".scale"]))
    refuses(case, "unpaired scaled", backend=object(), component_selection=text(keys=[FIX + ".scale"]),
            arch_info={k: v for k, v in empty_arch.items() if k != "excluded_source_keys"})
    (bf_dir := tmp_path / "bf").mkdir()
    bf_case = base_case(bf_dir, extra={LINEAR + ".extra": torch.ones(4), LINEAR + ".scale": torch.ones(4, 4)})
    for bad in (LINEAR + ".extra", LINEAR + ".scale"):
        refuses(bf_case, "paired source scale", backend=object(),
                arch_info=dict(bf_case["arch_info"], paired_source_scales={LINEAR: bad}))
    save_file(load_file(root / MODEL) | {MX + ".scale": torch.ones(4, 128, dtype=torch.uint8)}, root / MODEL)
    refuses(case, "paired source scale", backend=object())
    save_file(load_file(root / MODEL) | {FIX + ".weight": torch.zeros(8, 32, dtype=torch.bfloat16), MX + ".scale": torch.ones(128, 4, dtype=torch.uint8)}, root / MODEL)
    refuses(case, "orphan", backend=object())
    fnuz = json.dumps({LINEAR + ".weight": dict(dtype="F8_E4M3FNUZ", shape=[128, 128], data_offsets=[0, 16384]), EMBED: dict(dtype="BF16", shape=[5, 128], data_offsets=[16384, 17664])}).encode()
    (bf_case["source_dir"] / MODEL).write_bytes(len(fnuz).to_bytes(8, "little") + fnuz + bytes(17664))
    refuses(bf_case, "direct source weight", backend=object())


@pytest.mark.parametrize("cfg,grid,match", [
    (dict(architectures=[], quantization_config=dict(weight_block_size=[32, 32])), (4, 2), "paired source scale"),
    (dict(architectures=[], weight_block_size=[32, 32]), (4, 2), "paired source scale"),
    (dict(architectures=[]), (2, 4), "paired source scale"),
    (dict(architectures=[], weight_block_size=[32, 32],
          text_config=dict(quantization_config=dict(weight_block_size=[64, 64]))), (2, 4), "conflicting weight_block_size"),
])
def test_compile_refuses_bad_fp8_block_declarations(tmp_path, cfg, grid, match):
    plan, headers, root = scaled_case(tmp_path, grid=grid)
    (root / CONFIG).write_text(json.dumps(cfg))
    refuses(inputs(root, xc.build_physical_owner_map(plan, headers), {F8: 2, MX: 2}), match,
            backend=object(), component_selection=SIDE_TEXT)


def test_routed_mxfp4_pairs_release_strict(tmp_path):
    cfg = dict(architectures=[], tie_word_embeddings=False, vocab_size=128, hidden_size=128, num_experts=2,
               moe_intermediate_size=128, expert_dtype="fp4")
    experts = [f"{STACK}.{e}.{p}_proj" for e in (0, 1) for p in ("gate", "up", "down")]
    data = {k: torch.zeros(128, 128, dtype=torch.bfloat16) for k in (LINEAR + ".weight", "lm_head.weight", EMBED)}
    for leaf in experts:
        data |= {leaf + ".weight": torch.zeros(128, 64, dtype=torch.int8 if ".1." in leaf else torch.uint8),
                 leaf + ".scale": torch.ones(128, 4, dtype=torch.uint8)}
    save_file(data, tmp_path / MODEL)
    (tmp_path / CONFIG).write_text(json.dumps(cfg))
    plan = plan_for(tmp_path, cfg, dict(dense=STRICT, routed_moe=STRICT, lm_head=STRICT))
    arch = xc.build_physical_owner_map(plan, xc.read_checkpoint_headers(tmp_path)[0])
    assert arch["paired_source_scales"] == {leaf: leaf + ".scale" for leaf in experts}
    case = inputs(tmp_path, arch, dict.fromkeys(arch["leaf_to_recipe"], 2))
    receipt = xc.compile_checkpoint(**case)
    assert receipt["compat_profile"] == wire.COMPAT_STRICT and receipt["paired_source_scales"] == dict(count=6, bytes=3072)
    tensors = load_file(case["output_dir"] / MODEL)
    assert all(leaf + ".trellis" in tensors and not {leaf + ".weight", leaf + ".scale"} & tensors.keys() for leaf in experts)


E1, E14 = "net.layers.1.engram.embed", "net.layers.14.engram.embed"


@pytest.fixture
def tables(tmp_path):
    raw, leaves, sidecars = {}, {}, {E1: ("ngram_embedding-l1.safetensors", 8), E14: ("ngram_embedding-l14.safetensors", 6)}
    for leaf, (name, rows) in sidecars.items():
        raw |= {leaf + ".weight": torch.ones(rows, 16, dtype=torch.bfloat16), leaf + ".scale": torch.ones(rows, 1)}
        leaves |= {leaf: dict(kind="mul1_ring", rows=rows, dim=16, sidecar=name),
                   leaf + ".weight": dict(kind="tensor", shape=[rows, 16]), leaf + ".scale": dict(kind="tensor", shape=[rows, 1])}
    case, specs = base_case(tmp_path, extra=raw, leaves=leaves), []
    for leaf, (name, rows) in sidecars.items():
        path = case["source_dir"] / name
        save_file({f"{leaf}.shard_{n}.trellis": torch.full((min(4, rows - 4 * n), 3), n, dtype=torch.int16)
                   for n in range(-(-rows // 4))}, path, metadata=dict(format="exl3_ngram_trellis", version="1",
                  codebook="mul1", K="2", rows=str(rows), row_dim="16", shard_rows="4", source="raw"))
        specs.append(dict(leaf=leaf, sidecar=name, path=path, sha256=bytes_sha256hex(path.read_bytes()), row_count=rows,
                          replaced_keys=[leaf + ".weight", leaf + ".scale"]))
    return case, specs


def test_dual_ring_tables_release(tables):
    case, specs = tables
    out, names = case["output_dir"], [s["sidecar"] for s in specs]
    refuses(case, "strict PQX compile refuses", ring_replacement=specs, strict_only=True)
    refuses(case, "double ownership", RuntimeError, ring_replacement=specs, backend=Writer(leak=E14 + ".scale"))
    refuses(case, "no ring_replacement", backend=object(), ring_replacement=specs[:1])
    refuses(case, "double ownership", backend=object())
    receipt = xc.compile_checkpoint(**case, ring_replacement=tuple(specs),
                                    source_sha256={s["sidecar"]: s["sha256"] for s in specs})
    assert receipt["compat_profile"] == wire.COMPAT_EXTENDED and "ring_replacement" not in receipt
    assert [(r["leaf"], r["sidecar"], r["source_sha256"], r["replaced_keys"]) for r in receipt["ring_replacements"]] == [
        (s["leaf"], s["sidecar"], s["sha256"], sorted(s["replaced_keys"])) for s in specs]
    index = json.loads((out / xc.INDEX).read_bytes())
    assert set(index["weight_map"].values()) == {MODEL} and not any(".engram." in k for k in index["weight_map"])
    headers, markers, _, _ = xc.read_checkpoint_headers(out)
    for name in names:
        assert headers[name]["__metadata__"]["source"] == ""
        assert all(torch.equal(load_file(out / name)[k], t) for k, t in load_file(case["source_dir"] / name).items())
    dropped = {k for s in specs for k in s["replaced_keys"]}
    leaves = {k: v for k, v in case["arch_info"]["expected_leaves"].items() if k not in dropped}
    arch = dict(case["arch_info"], expected_leaves=leaves, index=index)
    violations = wire.validate_strict_exllamav3_1_7(json.loads((out / CONFIG).read_bytes()), wire.read_pqx_sidecar(out),
                                                    headers, markers, arch)
    assert sorted(violations) == sorted(receipt["strict_violations"]) == sorted(
        f"{s['leaf']}: mul1_ring table in {s['sidecar']}" for s in specs)


@pytest.mark.parametrize("edit,match", [
    (lambda s: s.append(s[0]), "duplicate ring sidecar"),
    (lambda s: s[1].update(sidecar=s[0]["sidecar"]), "sidecar for"),
    (lambda s: s[1].update(sidecar="../ngram_embedding-l14.safetensors"), "sidecar for"),
    (lambda s: s[1]["replaced_keys"].append(E1 + ".scale"), "overlapping"),
    (lambda s: s[0]["replaced_keys"].append(EMBED), "exact source pair"),
    (lambda s: (s[0].update(replaced_keys=[E1 + ".weight", E14 + ".scale"]),
                s[1].update(replaced_keys=[E14 + ".weight", E1 + ".scale"])), "exact source pair"),
    (lambda s: s[0]["replaced_keys"].remove(E1 + ".scale"), "exact source pair"),
    (lambda s: s[1].update(row_count=7), "row_count"),
    (lambda s: flip_last_byte(s[1]["path"]), "sha256 mismatch"),
    (lambda s: s.clear(), "invalid ring_replacement"),
])
def test_dual_ring_refusals(tables, edit, match):
    case, specs = tables
    edit(specs)
    refuses(case, match, backend=object(), ring_replacement=specs)


def test_ring_ownership_and_exclusive_sidecar_enforcement(ring, tmp_path):
    case, spec = ring
    refuses(case, "outside", backend=object(), ring_replacement=dict(spec, replaced_keys=[TABLE, AUX, EMBED]))
    xc.compile_checkpoint(**case, ring_replacement=spec)
    out, ple_data = case["output_dir"], load_file(case["output_dir"] / xc.SIDECAR)
    meta = xc.read_checkpoint_headers(out)[0][xc.SIDECAR]["__metadata__"]
    split_src = tmp_path / "split_src"
    split_src.mkdir()
    for name in (CONFIG, ASSET, MODEL):
        (split_src / name).write_bytes((out / name).read_bytes())
    save_file({k: v for k, v in ple_data.items() if k != RING + ".head_bias"}, split_src / xc.SIDECAR, metadata=meta)
    save_file({RING + ".head_bias": ple_data[RING + ".head_bias"]},
              split_src / "ngram_embedding-extra.safetensors", metadata=meta)
    arch = deepcopy(case["arch_info"])
    del arch["expected_leaves"][TABLE]
    refuses(case | dict(source_dir=split_src, output_dir=tmp_path / "split_out", arch_info=arch),
            "exclusive ring leaf", backend=object())
    headers, markers, _, _ = xc.read_checkpoint_headers(split_src)
    out_cfg, out_qcfg, out_idx = (json.loads((out / CONFIG).read_bytes()), wire.read_pqx_sidecar(out),
                                  json.loads((out / xc.INDEX).read_bytes()))
    with pytest.raises(wire.MalformedPqxCheckpointError, match="sidecar"):
        wire.validate_strict_exllamav3_1_7(out_cfg, out_qcfg, headers, markers, dict(arch, index=out_idx))
    shared, meta2 = "ngram_embedding-shared.safetensors", dict(
        format="exl3_ngram_trellis", version="1", codebook="mul1", K="2", rows="4", row_dim="16", shard_rows="4", source="")
    (shared_dir := tmp_path / "shared").mkdir()
    c2 = base_case(shared_dir, leaves={
        E1: dict(kind="mul1_ring", rows=4, dim=16, sidecar=shared), E14: dict(kind="mul1_ring", rows=4, dim=16, sidecar=shared)})
    save_file({E1 + ".shard_0.trellis": torch.zeros(4, 3, dtype=torch.int16),
               E14 + ".shard_0.trellis": torch.zeros(4, 3, dtype=torch.int16)}, c2["source_dir"] / shared, metadata=meta2)
    refuses(c2, "one declared ring leaf", backend=object())
    (c2["source_dir"] / MODEL).write_bytes((out / MODEL).read_bytes())
    h2, m2, _, _ = xc.read_checkpoint_headers(c2["source_dir"])
    storage = {k: out_qcfg["tensor_storage"][k] for k in (LINEAR, EMBED)} | {
        leaf: dict(stored_tensors={leaf + ".shard_0.trellis": dict(shape=[4, 3], n_bytes=24, dtype="I16")}) for leaf in (E1, E14)}
    with pytest.raises(wire.MalformedPqxCheckpointError, match="sidecar"):
        wire.validate_strict_exllamav3_1_7(out_cfg, out_qcfg | dict(tensor_storage=storage), h2, m2,
                                           dict(c2["arch_info"], index=out_idx))


def test_ring_sidecar_names_and_e8m0_width():
    names = (xc.SIDECAR, "ngram_embedding-l1.safetensors", "ngram_embedding-..safetensors", "ngram_embedding-a/b.safetensors")
    assert [wire.is_ring_sidecar(n) for n in names] == [True, True, False, False]
    shard = dict(header_len=8, data_size=12, tensors={"s": dict(dtype="F8_E8M0", shape=[3, 4], data_offsets=[0, 12])})
    assert wire._physical({MODEL: shard}, None)[0] == {"s": ("F8_E8M0", [3, 4], 12)}
    assert "F8_E8M0" not in wire.STRICT_DTYPES
