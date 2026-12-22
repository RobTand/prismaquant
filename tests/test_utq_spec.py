"""UTQ1 rate table, exact bytes, codeword book and reference render (T-BYTES-1..3, T-RENDER-1).

The oracles are independent of ``utq_spec``: measured body bytes of a 0.6B inventory, the frozen ABI byte examples,
a scalar ``struct`` evaluation of the cubic book, and the 14-rate encoder-contract reference fixtures pinned by SHA-256."""
import struct
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from prismaquant import utq_spec
from prismaquant.utq_lane import format_lane, trellis_lane
from prismaquant.digests import bytes_sha256hex
from prismaquant.exl3_lane import is_exl3_format_name
from prismaquant.format_registry import get_format
from prismaquant.pact_exact_v2 import CoverageError
from prismaquant.pact_v2_binder import validate_pqx_assignment

FIXTURES = Path(__file__).parent / "fixtures" / "utq1_reference"
# SHA-256 of model.safetensors and expected.npz from the reference fixture receipt, and the wire payload bytes of [16, 32].
REFERENCE = {
    "K1": (1, "b20350601700b862a8f688a5a01f416bd067cbea0caba2770bf7252586563294",
           "f7e53e9a3db5cf4c210058fa475db86e602d27384d6eda7c3dbde212cb0b0f2b", 164),
    "K1p5": (1.5, "730cc3671e4df0e69e5e9d7ba8498ecb9769354f7569a4c816077f5e5e991755",
             "181fcb8262bd98c38f841ad59816e574b1ee1dfdd7162530c34e6371848b0243", 196),
    "K2": (2, "f11f0498ffcdd63538cdaee26bc9415a0eb1d204bda8b1649ff7f4a41837b1e0",
           "b5feb2c34778eef8c452af73a62f53585846801745bb0ebf8c504e97677cdd30", 228),
    "K2p5": (2.5, "21524ff4c5fcac481932274cd85a5290304d7f3a24bb2869a421f946b52cc85f",
             "bb2bb3d376822132d4f98589f8eb92db4347d455f2a81b0e02896839720b2a38", 260),
    "K3": (3, "a11fefabfdba9cea4175e0d60f6454f9613121466b2c52eece934fa974a0822e",
           "fd9791a7146bc25b3b1379689f5f73805cad2cf9c0cc5152f69a8bb4feaa85af", 292),
    "K3p5": (3.5, "a039bb062a0089d2c937d7bf8a9960f0c06cc6b074160fd696d56a01d6155e59",
             "11420c7ecbcf5599fc61bc1370138a9ba96e3ec7904f866c6a85cd617a794eb6", 324),
    "K4": (4, "b637ca05a5607bda17493c99730fd2b6429d783978d5c665d31e1a23fb6e29ae",
           "48da359f062018cc4e7f94896bce48be475be1942c2eb0c1d8351b5a748fca36", 356),
    "K4p5": (4.5, "2fe4811ba3a59b7e2803810696506701685dbdfacb7b87e18f3785dd6f1e655f",
             "4aaf02fc9f25838a8ed5aa791008d0c7fee127ac46ce9afc16ee5928bc3a7df9", 388),
    "K5": (5, "493ec9e39483486ab9761a63f0888bd21ee6f5aa570fc2635b0cd0e643ec19b9",
           "aee7a70aff1b40688753e0f9a60e25d040da9614eaee03e8b50ed2d991d2b27a", 420),
    "K5p5": (5.5, "294dfdf6771f461c0ddc057524bb1af2a012bcd114ee99bee02a3ce2db137a3c",
             "015b32d644cec9201184750084d7be9dc16cf6353df5d141ae41d481ddc59346", 452),
    "K6": (6, "72f2587860ce04959f322389d6d81da84af5fa9a76b8cf6bd8cb25dc311bccaf",
           "d715ebee6882b0c3272718e714744df9ef489bfd3ad49c03480e9d02db7b348b", 484),
    "K6p5": (6.5, "fea9410b525ff3cc2798bf5fcdfc9dac80c95d4278fc8804afae012664a70079",
             "f0c3d792c7aeae89a04ed112e3d5b3868f8aae5183ef81a51efdbde1ec1e3467", 516),
    "K7": (7, "89989d1b9a6391b9816076c49f973a9c3107345a014eb79b953d7a0a438a11ae",
           "06e147aa569d6212a3c44c486e1e576da9b34e246d1b8eda8ebfaa7b54894e3d", 548),
    "K8": (8, "c24b5d217146840c867700232306bd84098ce52b30cb94fb6054147280de439c",
           "0b0eec2062479e502845d1e739c451ed64ea6f88a6091d57c7e6956c979e1edd", 612),
}
FROZEN = {1: (2, 16, "UTQ1_KA1_M0000"), 1.5: (3, 24, "UTQ1_KA1_MAAAA"), 2: (4, 32, "UTQ1_KA2_M0000"), 2.5: (5, 40, "UTQ1_KA2_MAAAA"), 3: (6, 48, "UTQ1_KA3_M0000"),
          3.5: (7, 56, "UTQ1_KA3_MAAAA"), 4: (8, 64, "UTQ1_KA4_M0000"), 4.5: (9, 72, "UTQ1_KA4_MAAAA"),
          5: (10, 80, "UTQ1_KA5_M0000"), 5.5: (11, 88, "UTQ1_KA5_MAAAA"), 6: (12, 96, "UTQ1_KA6_M0000"),
          6.5: (13, 104, "UTQ1_KA6_MAAAA"), 7: (14, 112, "UTQ1_KA7_M0000"), 8: (16, 128, "UTQ1_KA8_M0000")}


def test_rate_table_matches_the_frozen_abi():
    assert utq_spec.RATES == tuple(FROZEN)
    for rate, (k2, words, name) in FROZEN.items():
        assert (utq_spec.k2_of(rate), utq_spec.utq_rate(rate).words, utq_spec.format_utq_name(rate)) == (k2, words, name)
        assert utq_spec.parse_utq_format_name(name) == rate and not is_exl3_format_name(name)
        assert format_lane(name) == ("UTQ1", "fp16_unquantized", 256 * rate)
    for bad in (7.5, 0.5, 1.0, 1.25, 2.0, True, "4", 9):
        with pytest.raises(ValueError):
            utq_spec.utq_rate(bad)
    for bad in ("UTQ1_KA7_MAAAA", "UTQ1_KA0_MAAAA", "EXL3_EXT_KA4_M0000", "UTQ1_KA4_M0001"):
        with pytest.raises(ValueError):
            utq_spec.parse_utq_format_name(bad)


def test_lane_family_resolves_through_the_registry():
    spec = get_format("UTQ1_KA6_MAAAA")
    assert (spec.weight_bits, spec.family, spec.render_owner, spec.requires_production_render) == (6.5, "utq1", "utq1", True)
    assert spec.bits_for_shape_fn((48, 5120)) == 8 * 210_020
    assert trellis_lane("UTQ1_KA2_M0000").__name__.endswith("utq_lane")
    assert trellis_lane("EXL3_K3").__name__.endswith("exl3_lane") and trellis_lane("TESSERA_X") is None


def _qwen3_0p6b_body(rate):
    # 28 layers: q 1024->2048, k and v 1024->1024, o 2048->1024, gate and up 1024->3072, down 3072->1024.
    shapes = [(1024, 2048), (1024, 1024), (1024, 1024), (2048, 1024), (1024, 3072), (1024, 3072), (3072, 1024)]
    return 28 * sum(utq_spec.utq_linear_bytes(k, n, rate).disk_bytes for k, n in shapes)


@pytest.mark.parametrize("rate,body", [(1, 56_312_592), (1.5, 83_837_712), (2, 111_362_832), (2.5, 138_887_952), (3, 166_413_072), (3.5, 193_938_192),
                                       (4, 221_463_312)])
def test_body_bytes_reproduce_the_measured_band_inventory(rate, body):
    """T-BYTES-1: scales and markers alone are the measured 1,262,352 bytes."""
    assert _qwen3_0p6b_body(rate) == body
    assert body - 28 * 15_728_640 * rate // 8 == 1_262_352


def test_narrow_projection_bytes_match_the_abi_examples():
    """T-BYTES-2: 48 x 5120 at 4.5 is 148,580 wire bytes. The model orientation K=5120, N=48 has trellis [320, 3, T]."""
    assert utq_spec.utq_linear_bytes(48, 5120, 4.5).disk_bytes == 148_580
    layout = utq_spec.utq_linear_bytes(5120, 48, 4.5)
    assert (layout.trellis_shape, layout.disk_bytes, layout.resident_bytes) == ((320, 3, 72), 148_580, 148_576)
    assert utq_spec.utq_linear_bytes(5120, 48, 6).disk_bytes == 194_660
    assert utq_spec.utq_linear_bytes(5120, 48, 4, has_bias=True).resident_bytes == 133_216 + 96
    for k, n in ((5120, 24), (5128, 48), (0, 16)):
        with pytest.raises(utq_spec.UtqUnalignedShard, match="utq1_unaligned_shard"):
            utq_spec.utq_linear_bytes(k, n, 4)


def test_binder_refuses_an_unaligned_tensor_parallel_shard():
    """T-BYTES-3: a TP2 output split of N=48 leaves 24 rows per rank; TP1 is admitted."""
    unit = dict(structure="dense", in_features=5120, out_features=48, tp_axis="column")
    policy = dict(compat_profile="extended")
    assert validate_pqx_assignment({"p": "UTQ1_KA4_M0000"}, {"p": unit}, {}, True, 1, **policy) == (133_220, (133_216,))
    with pytest.raises(CoverageError, match="utq1_unaligned_shard"):
        validate_pqx_assignment({"p": "UTQ1_KA4_M0000"}, {"p": unit}, {}, True, 2, **policy)
    row = dict(unit, tp_axis="row")
    # Each rank holds K=2560: 2560 * 48 * 8 / 16 trellis bytes and 2 * (2560 + 48) scale bytes.
    assert validate_pqx_assignment({"p": "UTQ1_KA4_M0000"}, {"p": row}, {}, True, 2, **policy) == (
        133_220, (61_440 + 5_216,) * 2)
    with pytest.raises(ValueError, match="extended"):
        validate_pqx_assignment({"p": "UTQ1_KA4_M0000"}, {"p": unit}, {}, True, 1)


def _half(x):
    return struct.unpack("<e", struct.pack("<e", x))[0]


def _scalar_codeword(state):
    a, b = (struct.unpack("<e", v.to_bytes(2, "little"))[0] for v in (0x16EE, 0xC131))
    h = state * 0x83DCD12D % 2**32
    t = _half((1024 + sum(h >> 8 * j & 255 for j in range(4))) * a + b)
    return _half(t * _half(1 + t * t))


def test_codeword_book_matches_a_scalar_evaluation_and_the_pin():
    """T-RENDER-1, book half: all 65,536 states, compared bit by bit."""
    states = torch.arange(65536)
    book = utq_spec.codeword_values(states).numpy().view("<u2")
    scalar = np.frombuffer(struct.pack("<65536e", *map(_scalar_codeword, range(65536))), dtype="<u2")
    assert np.array_equal(book, scalar)
    assert bytes_sha256hex(utq_spec.codeword_table().tobytes()) == utq_spec.BOOK_SHA256


@pytest.mark.parametrize("key", list(REFERENCE))
def test_render_matches_the_reference_fixture_bit_for_bit(key):
    """T-RENDER-1, wire half: unscaled C and the FP32 weight oracle, including signed zeros."""
    rate, model_sha, expected_sha, payload = REFERENCE[key]
    model, expected = FIXTURES / key / "model.safetensors", FIXTURES / key / "expected.npz"
    assert (bytes_sha256hex(model.read_bytes()), bytes_sha256hex(expected.read_bytes())) == (model_sha, expected_sha)
    leaf, oracle = load_file(model), np.load(expected)
    assert leaf.keys() == {"proj.ext.trellis", "proj.su", "proj.sv", "proj.utq1"}
    assert leaf["proj.utq1"].numpy().tobytes() == b"UTQ1" and int(leaf["proj.utq1"]) == utq_spec.MARKER
    trellis, su, sv = leaf["proj.ext.trellis"], leaf["proj.su"], leaf["proj.sv"]
    assert utq_spec.utq_linear_bytes(16, 32, rate).disk_bytes == payload == sum(t.numel() * t.element_size()
                                                                                    for t in leaf.values())
    assert np.array_equal(utq_spec.utq_windows(trellis, rate).numpy(), oracle["windows"].astype(np.int64))
    assert utq_spec.utq_decode(trellis, rate).numpy().tobytes() == oracle["z"].tobytes()
    w = utq_spec.render_utq1(trellis, su, sv, rate)
    assert w.shape == (32, 16) and w.t().contiguous().numpy().tobytes() == oracle["weight_fp32"].tobytes()
    assert utq_spec.render_utq1(trellis, su.bfloat16(), sv.bfloat16(), rate).dtype == torch.float32


def test_stage1_binds_no_static_quantizer_for_an_utq1_menu_and_refuses_a_bad_name():
    """P1-01: the Stage 1 quantizer binding resolves every UTQ1 rate through its family hook."""
    from prismaquant.joint_served_activation import static_activation_contract_for
    from prismaquant.pact_campaign_probe import stage1_quantizers

    menu = {"l0.q_proj": {utq_spec.format_utq_name(r) for r in utq_spec.RATES}, "l0.o_proj": {"UTQ1_KA4_M0000"}}
    static, quantizers = stage1_quantizers(menu, {"l0.q_proj": "dense", "l0.o_proj": "dense"})
    assert set(quantizers) == set(menu) and static == {"l0.q_proj": set(), "l0.o_proj": set()}
    assert all(static_activation_contract_for(f) is None for f in menu["l0.q_proj"])
    with pytest.raises(ValueError, match="UTQ1"):
        static_activation_contract_for("UTQ1_KA7_MAAAA")
    with pytest.raises(ValueError):
        stage1_quantizers({"l0.q_proj": {"UTQ1_KA9_M0000"}}, {"l0.q_proj": "dense"})


def test_a_plain_owner_can_hold_the_gdn_auxiliary_pair_and_no_other_set():
    owner = "model.layers.0.linear_attn"

    def derive(*names, dtype="BF16"):
        tensors = {f"{owner}.{n}": dict(dtype=dtype, shape=[64]) for n in names}
        return utq_spec.derive_pqx_tokens(dict(tensor_storage={owner: dict(quant_format="bf16")}), {"s": dict(tensors=tensors)}, {})

    assert derive("A_log", "dt_bias") == ([], set())
    for names in (("A_log",), ("dt_bias",), ("A_log", "dt_bias", "extra"), ("A_log", "bias")):
        with pytest.raises(ValueError, match="plain tensor set"):
            derive(*names)
    with pytest.raises(ValueError, match="plain dtype"):
        derive("A_log", "dt_bias", dtype="I64")
