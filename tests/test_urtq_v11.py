"""CPU checks for opt-in URTQ1 rates. One worker, less than 1 GiB."""
from dataclasses import asdict

import numpy as np
import pytest
import torch

from prismaquant import pqx_spec, urtq_encode_fast as enc, urtq_spec as wire
from prismaquant.pqx_pool import CacheKey
from prismaquant.urtq_lane import format_lane
from tests.pqx_release_fixtures import Q, pinned_leaf, release, urtq

CASES = {0.5: (2, "URTQ1_KA0_M5555", "1010"), 0.75: (3, "URTQ1_KA0_M7777", "1110"),
         1.25: (5, "URTQ1_KA1_M1111", "2111"), 1.75: (7, "URTQ1_KA1_M7777", "2221")}
TOKEN = "urtq1_quarter_rates_v1"


@pytest.mark.parametrize("rate", [True, False, 1.0, 0.6, 1.3, 2.25, 0.25, 7.5, "0.5", float("nan"),
                                  float("inf"), 0.7500000000000001, 1.7499999999999998])
def test_no_rounding(rate):
    with pytest.raises(ValueError):
        wire.k4_of(rate)


@pytest.mark.parametrize("rate", CASES)
def test_opt_in(rate):
    q, name, _ = CASES[rate]
    assert wire.k4_of(rate) == q and wire.format_urtq_name(rate, allow_v11=True) == name
    assert wire.parse_urtq_format_name(name, allow_v11=True) == rate
    assert format_lane(name, allow_v11=True) == ("URTQ1", "fp16_unquantized", 64*q)
    for fn in (wire.urtq_rate, wire.k2_of, wire.format_urtq_name, wire.leaf_descriptor):
        with pytest.raises(ValueError):
            fn(rate)
    with pytest.raises(ValueError):
        wire.parse_urtq_format_name(name)
    with pytest.raises(ValueError):
        wire.urtq_linear_bytes(16, 16, rate)
    with pytest.raises(ValueError):
        pqx_spec.resolve_extended_rate(rate)
    assert wire.collapse_reasons(2**-rate, 1, rate) == ()
    assert wire.collapse_reasons(1, 3, rate) == ("rel_frob", "max_row_rel_frob")


class RingBackend:
    """ABI 2 only. Select a reproducible ring per tile and read each window from bits."""
    def urtq_codeword_table(self, device):
        return torch.from_numpy(wire.codeword_table())

    def urtq_trellis_search_workspace_bytes_k4(self, tiles, *, k4):
        return tiles * k4 * 8

    def urtq_trellis_search_k4(self, x, gain, codes, values, work, *, k4, status):
        assert work.numel() == len(x) * k4 * 8 and not status.item()
        widths = list(map(int, CASES[k4/4][2])) * 64
        bits = np.resize((x.numpy() > 0), (len(x), k4 * 64))
        idx = (np.cumsum(widths)[:, None] + np.arange(-16, 0)) % (64 * k4)
        raw = np.packbits(bits[:, idx], axis=-1).view(">u2")[..., 0].astype("i8")
        codes.copy_(torch.from_numpy(raw))
        mixed = ((raw * 32 + raw // 2048) % 65536) ^ 0xA5C3
        values.copy_(wire.codeword_values(torch.from_numpy(np.where(widths, raw, mixed))))

    def urtq_pack_k4(self, codes, out, *, k4, status):
        widths = list(map(int, CASES[k4/4][2])) * 64
        for row, dest in zip(codes.numpy().view("<u2"), out, strict=True):
            bits = []
            for i, width in enumerate(widths):
                assert int(row[i]) >> width == int(row[i-1]) % (65536 >> width)
                bits.extend(int(row[i]) >> j & 1 for j in reversed(range(width)))
            dest.copy_(torch.from_numpy(np.packbits(bits).view(">u4").astype("<u4").view("<i2")))


@pytest.mark.parametrize("rate", CASES)
def test_encoder_pool_and_release(rate, tmp_path):
    q, name, _ = CASES[rate]
    ctx = enc.DeviceEncoderContext("cpu", RingBackend(), max_tiles=7, allow_v11=True)
    weight = torch.randn(32, 48, generator=torch.Generator().manual_seed(q))
    gram = torch.eye(48)
    factor = enc.factor_gram(gram, 160, is_moe_expert=True)
    with pytest.raises(ValueError, match="allow_v11"):
        enc.encode_urtq_batch(ctx, [weight], [factor], rate)
    batch, = enc.encode_urtq_batch(ctx, [weight], [factor], rate, allow_v11=True)
    opts = dict(sample_counts={Q: 160}, encode_rows=torch.tensor([[1, 2]]), fit_rows=torch.tensor([[3, 4]]),
                source_id="fixture", encoder_version="v2", moe_units=[Q])
    with pytest.raises(ValueError, match="allow_v11"):
        enc.encode_pool(ctx, {Q: weight}, {Q: gram}, [rate], **opts)
    pool = enc.encode_pool(ctx, {Q: weight}, {Q: gram}, [rate], **opts, allow_v11=True)
    key, encoded = pool[Q, name]
    assert name in key.path and CacheKey(**asdict(key)) == key
    t = encoded.tensors
    assert t["ext.trellis"].shape == (3, 2, 4*q)
    assert all(torch.equal(v, batch.tensors[k]) for k, v in t.items())
    render = wire.render_urtq1(t["ext.trellis"], t["su"], t["sv"], rate)
    assert torch.isfinite(render).all() and torch.count_nonzero(render)
    assert encoded.guard.reasons == enc.guard_render(weight, render, rate).reasons
    leaf = pinned_leaf(wire.leaf_descriptor(rate, encoded.scale_dtype, allow_v11=True), t, 1536)
    with pytest.raises(ValueError):
        release(tmp_path, {Q: leaf})
    _, cfg, side, shards, markers, _ = release(tmp_path, {Q: leaf}, allow_v11=True)
    assert TOKEN in wire.validate_pqx_1_1(cfg, side, shards, markers)
    with pytest.raises(ValueError):
        wire.validate_pqx_1_0(cfg, side, shards, markers)
    for field, value in (("format_version", "1.0"), ("compat_profile", "pqx-1.0"),
                         ("must_understand", ["urtq1", "custom_rotation"])):
        summary = cfg["quantization_config"] | {field: value}
        with pytest.raises(ValueError):
            wire.validate_pqx_1_1(dict(quantization_config=summary), side | summary, shards, markers)
    ctx.backend.urtq_pack_k4 = None
    with pytest.raises(ValueError, match="urtq_pack_k4"):
        enc.encode_urtq_linear(ctx, weight, factor, rate, allow_v11=True)


def test_effective_leaf_controls_version(tmp_path):
    with pytest.raises(ValueError):
        release(tmp_path, {Q: urtq(1)}, tokens=[TOKEN], allow_v11=True)
    _, cfg, side, shards, markers, _ = release(tmp_path, {Q: urtq(1)}, allow_v11=True)
    wire.validate_pqx_1_0(cfg, side, shards, markers)
    summary = cfg["quantization_config"] | wire.PQX_V11_SUMMARY
    summary["must_understand"] = [*summary["must_understand"], TOKEN]
    # An override removes the only quarter rate.
    side.update(summary, leaf_defaults=wire.leaf_descriptor(0.5, allow_v11=True),
                leaf_overrides={Q: dict(bits_per_weight=1), 'model.norm': dict(quant_format='bf16')})
    with pytest.raises(ValueError, match="effective"):
        wire.validate_pqx_1_1(dict(quantization_config=summary), side, shards, markers)


def test_inexact_decimal(tmp_path):
    path = tmp_path / "quantization_config.json"
    path.write_text('{"compat_profile":"pqx-1.1","leaf_defaults":{"bits_per_weight":0.50000000000000001}}')
    with pytest.raises(ValueError, match="inexact"):
        pqx_spec.read_pqx_sidecar(tmp_path)
