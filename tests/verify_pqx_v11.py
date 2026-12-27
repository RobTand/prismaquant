"""Run explicitly against the pinned ABI 2 checkout. One process, two workers, 4 GiB."""
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pytest
import torch
from vllm_pqx import runtime_contract as rc
from vllm_pqx.spec import load_and_validate_checkpoint

from prismaquant import pqx_runtime as runtime, urtq_spec as wire
from prismaquant.pqx_schedule import PQX_BYTE_SCOPE, pqx_cohorts, pqx_schedule_info, validate_pqx_assignment
from tests import pqx_dsv41_fixtures as campaign
from tests.dag_fixtures.pqx_export import export, tensors_of
from tests.pqx_release_fixtures import K, Q, V, pinned_leaf, release, urtq

READER = Path(rc.__file__).resolve().parents[2] / "tests"
GOLD = json.loads((READER / "fixtures/urtq1/v11.json").read_bytes())
TOKEN = "urtq1_quarter_rates_v1"
POLICY = dict(compat_profile="extended", must_understand=[TOKEN, "per_expert_mixed_k"])


def test_runtime_pins(tmp_path, monkeypatch):
    assert runtime.contract_v2() is rc
    assert rc.URTQ1_RUNTIME_CONTRACT_V2["codebook_sha256"] == wire.BOOK_SHA256
    assert rc.URTQ1_RUNTIME_CONTRACT_V2["capability_token"] == wire.URTQ1_QUARTER_RATES_TOKEN
    with monkeypatch.context() as mp:
        mp.setitem(rc.URTQ1_RUNTIME_CONTRACT_V2, "abi_version", 1)
        with pytest.raises(ValueError, match="ABI 2"):
            runtime.contract_v2()
        with pytest.raises(ValueError, match="ABI 2"):
            runtime.census(torch.nn.Module(), rc=rc)
    copy = shutil.copytree(Path(rc.__file__).parent, tmp_path / "reader")
    monkeypatch.setattr(rc, "__file__", str(copy / "runtime_contract.py"))
    assert runtime.identity_v2() == runtime.PIN_V2
    (copy / "spec.py").write_text("")
    with pytest.raises(ValueError, match="package"):
        runtime.contract_v2()


@pytest.mark.parametrize("check", [runtime.census, runtime.resident_bytes_by_device, runtime.require_activation_precision_contract])
def test_census_requires_explicit_reader(check):
    args = () if check is runtime.require_activation_precision_contract else (torch.nn.Module(),)
    with pytest.raises(ValueError, match=runtime.PIN["commit"]):
        check(*args)
    with pytest.raises(ValueError, match="loaded reader"):
        check(*args, rc=object())


@pytest.mark.parametrize("rate", wire.QUARTER_RATES)
def test_live_census_with_lookups(rate):
    reader = runtime.contract_v2()
    units = {"embed": dict(structure="embed_tokens", in_features=256, out_features=64),
             "table": dict(structure="ple", in_features=48, out_features=4),
             Q: dict(structure="dense", in_features=32, out_features=16)}
    assignment = {"embed": "MUL1_RING_K4", "table": "MUL1_RING_K4", Q: wire.format_urtq_name(rate, allow_v11=True)}
    disk, (expected,) = validate_pqx_assignment(assignment, units, {}, True, 1, runtime="vllm-pqx", **POLICY)
    root = torch.nn.Module()
    root.register_buffer("embed", torch.zeros(64, 65, dtype=torch.int16))
    root.register_buffer("signs", torch.ones(256, dtype=torch.float16))
    root.register_buffer("table", torch.zeros(4, 13, dtype=torch.int16))
    root.proj = torch.nn.Module()
    root.proj.register_buffer("trellis", torch.zeros(2, 1, int(16 * rate), dtype=torch.int16))
    root.proj.register_buffer("su", torch.ones(32, dtype=torch.float16))
    root.proj.register_buffer("sv", torch.ones(16, dtype=torch.float16))
    root.register_buffer("alias", root.proj.su[:8])
    root.proj._pqx_routes = (("urtq1", "native"),)
    resident, routes = runtime.census(root, device="cpu", rc=reader)
    assert disk == expected + 4 and resident == expected
    assert runtime.resident_bytes_by_device(root, rc=reader) == {"cpu": expected}
    assert runtime.census(root, device="meta", rc=reader) == (0, routes)
    assert routes == {"urtq1": {"native": 1, "fallback": 0, "plain": 0}}
    runtime.require_census(resident, routes, expected, urtq_selected=True)
    with pytest.raises(ValueError, match="resident delta 1 B"):
        runtime.require_census(resident, routes, expected - 1, urtq_selected=True)
    activation = runtime.require_activation_precision_contract(rc=reader)
    assert activation["capability_token"] == "per_leaf_activation_precision_v2"
    assert activation["census_api"] == "vllm_pqx.ops.urtq1_activation_census"


@pytest.mark.parametrize("rate", wire.RATES_V11)
def test_wire(rate, monkeypatch):
    monkeypatch.syspath_prepend(str(READER))
    from _urtq1 import decode_k4

    q = wire.k4_of(rate)
    widths = rc.URTQ1_RUNTIME_CONTRACT_V2["schedules"][str(q)]
    words = ((np.arange(1, 8*q+1, dtype="<u4") * 0x9E3779B9) ^ 0x243F6A88).reshape(2, 2, 2*q)
    t = torch.from_numpy(words.view("<i2"))
    windows, z = wire.urtq_windows(t, rate), wire.urtq_decode(t, rate)
    for i, j in np.ndindex((2, 2)):
        tile, raw = decode_k4(words[i, j].tobytes(), widths)
        assert np.array_equal(raw, windows[i, j].numpy())
        assert tile.tobytes() == z[16*i:16*i+16, 16*j:16*j+16].numpy().tobytes()
    assert hashlib.sha256(wire.codeword_table().tobytes()).hexdigest() == GOLD["book"]
    if str(q) in GOLD["vectors"]:
        expected = GOLD["vectors"][str(q)]
        packed = bytes.fromhex(expected["encoded_hex"])
        ring = torch.from_numpy(np.frombuffer(packed, dtype="<i2").copy()).view(1, 1, -1)
        trace = wire.urtq_windows(ring, rate).numpy().astype("<u2")
        su = torch.tensor([(-1)**i * (i+1)/32 for i in range(32)], dtype=torch.float16)
        sv = torch.tensor([(48-i)/32 for i in range(32)], dtype=torch.float16)
        arrays = dict(raw=words[0, 0], multi_raw=words, tile_f16=z[:16, :16].numpy(), su=su.numpy(), sv=sv.numpy(),
                      multi_nk_f32=wire.render_urtq1(t, su, sv, rate).numpy(), trace_u16=trace,
                      target_f32=(((137*np.arange(256)+29) % 1021-510)/512).astype("<f4"),
                      roundtrip_f16=wire.urtq_decode(ring, rate).numpy(), encoded=ring.numpy())
        assert {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in arrays.items()} | dict(encoded_hex=ring.numpy().tobytes().hex()) == expected


@pytest.mark.parametrize("row", GOLD["resident"])
def test_prices(row):
    k, n, q, e = (row[key] for key in ("k", "n", "k4", "e"))
    rate = q/4 if q % 4 else q//4
    fmt = wire.format_urtq_name(rate, allow_v11=True)
    size = wire.urtq_linear_bytes(k, n, rate, allow_v11=True)
    assert size.trellis_bytes == row["trellis"] and size.resident_bytes == row["leaf"] == runtime.urtq_leaf_resident_k4(k, n, q, 0)
    assert size.disk_bytes == rc.urtq1_leaf_bytes_k4(k, n, q, wire=True)
    assert row["slot"] == sum(map(rc.aligned_slab_slot, (row["trellis"], 2*k, 2*n)))
    units = {f"L.experts.{i}.{p}_proj": dict(structure="routed_moe", in_features=k if p != "down" else n,
             out_features=n if p != "down" else k, moe_role=["L", i, p], rank=0) for i in range(e) for p in ("gate", "up", "down")}
    _, roles = pqx_cohorts(units, True, **POLICY)
    args = dict.fromkeys(units, fmt), units, roles, True, 1
    if wire.is_v11_quarter_rate(rate):
        with pytest.raises(ValueError, match=TOKEN):
            validate_pqx_assignment(*args, compat_profile="extended")
    assert validate_pqx_assignment(*args, runtime="vllm-pqx", include_moe_tables=True, **POLICY) == (size.disk_bytes*3*e, (row["moe"],))


@pytest.mark.parametrize("rate", wire.QUARTER_RATES)
def test_scope_and_bias(rate):
    q = wire.k4_of(rate)
    units = {Q: dict(structure="dense", in_features=64, out_features=32, has_bias=True, bias_dtype="FP32")}
    assignment = {Q: wire.format_urtq_name(rate, allow_v11=True)}
    resident = rc.urtq1_leaf_bytes_k4(64, 32, q, bias_itemsize=4)
    option = dict(assignment=assignment, wire_bytes=resident+4, resident_bytes=[resident])
    scope = dict(units=units, runtime="vllm-pqx", compat_profile="extended", must_understand=[TOKEN], max_buckets_per_layer=None)
    schedule = dict(scope, lane="pqx", byte_scope=PQX_BYTE_SCOPE, fixed={}, fixed_wire=0, fixed_resident=[0], blocks=[[option]])
    with pytest.raises(ValueError, match=TOKEN):
        pqx_schedule_info(dict(schedule, must_understand=[]))
    scope.update(runtime_contract_sha256=runtime.PIN["contract_sha256"], runtime_contract_v2_sha256=runtime.PIN_V2["contract_sha256"])
    assert pqx_schedule_info(schedule, verify_options=True).scope_digest == campaign.codec.sha256(scope)


def test_zstd_mixed_release(tmp_path):
    leaves = {Q: urtq(1), K: urtq(1.5), V: urtq(4),
              "model.skip": pinned_leaf(dict(quant_format="bf16"), {"weight": torch.ones(16, 32, dtype=torch.bfloat16)}, 512),
              "model.other": pinned_leaf(dict(quant_format="fp8_e4m3", scale_strategy="channel"),
                                         dict(weight=torch.ones(16, 32).to(torch.float8_e4m3fn), weight_scale=torch.ones(16, 1)), 512)}
    for i, rate in enumerate((*wire.QUARTER_RATES, 1, 1.5, 4)):
        for p in ("gate", "up", "down"):
            planes = urtq(4, *((16, 32) if p == "down" else (32, 16))).tensors
            planes["ext.trellis"] = planes["ext.trellis"][..., :4*wire.k4_of(rate)].contiguous()
            leaves[f"model.layers.0.mlp.experts.{i}.{p}_proj"] = pinned_leaf(wire.leaf_descriptor(rate, allow_v11=True), planes, 512)
    with pytest.raises(ValueError):
        release(tmp_path, leaves)
    out, cfg, side, shards, markers, _ = release(tmp_path, leaves, allow_v11=True, sidecar_compression="zstd")
    assert (out / "quantization_config.json.zst").is_file()
    ckpt = load_and_validate_checkpoint(out)
    assert TOKEN in ckpt.must_understand and TOKEN in wire.validate_pqx_1_1(cfg, side, shards, markers)
    with pytest.raises(ValueError):
        wire.validate_pqx_1_0(cfg, side, shards, markers)
    actual = tensors_of(out)
    for name, leaf in leaves.items():
        assert ckpt.leaves[name].bits_per_weight == leaf.descriptor.get("bits_per_weight")
        for suffix, plane in leaf.tensors.items():
            assert actual[f"{name}.{suffix}"][2] == plane.reshape(-1).view(torch.uint8).numpy().tobytes()


def test_solve_export(tmp_path, monkeypatch):
    from vllm_pqx import dsv41

    monkeypatch.setattr("prismaquant.pact_campaign_io.CONTAINER_MARKERS", ())
    monkeypatch.delenv("PACT_IMAGE_DIGEST", raising=False)
    rungs = [128, 192, 256, 320, 384, 448, 512]
    names = [wire.format_urtq_name(r/256 if r % 256 else r//256, allow_v11=True) for r in rungs]
    menus = dict(dense=[*campaign.MENU[-2:], campaign.FOUR], routed_moe=names, lm_head=[campaign.HEAD])
    with pytest.raises(ValueError, match=TOKEN):
        campaign.campaign(tmp_path / "off", candidate_formats=menus)
    _, docs = campaign.campaign(tmp_path, candidate_formats=menus, **POLICY)
    solved = campaign.solve(tmp_path, docs, tier_rungs=rungs, min_rung_q256=128, target_rungs=[128, 192, 320], uniform_rungs=[256])
    assert solved["runtime"] == runtime.PIN_V2
    out, record = export(tmp_path, "tier-128")
    assert record["delta_bytes"] == [0, 0]
    assert TOKEN in load_and_validate_checkpoint(out).must_understand
