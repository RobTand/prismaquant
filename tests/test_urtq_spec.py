"""URTQ1 rate table, exact bytes, codeword book and reference render (T-BYTES-1..3, T-RENDER-1).

The oracles are independent of ``urtq_spec``: measured body bytes of a 0.6B inventory, the frozen ABI byte examples,
a scalar ``struct`` evaluation of the cubic book, and the 14-rate encoder-contract reference fixtures pinned by SHA-256."""
import struct
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from prismaquant import urtq_spec
from prismaquant.urtq_lane import format_lane, trellis_lane
from prismaquant.digests import bytes_sha256hex
from prismaquant.exl3_lane import is_exl3_format_name
from prismaquant.format_registry import get_format
from prismaquant.pact_exact_v2 import CoverageError
from prismaquant.pact_v2_binder import validate_pqx_assignment

FIXTURES = Path(__file__).parent / "fixtures" / "urtq1_reference"
# SHA-256 of model.safetensors and expected.npz from the reference fixture receipt, and the wire payload bytes of [16, 32].
REFERENCE = {
    "K1": (1, "cef732e369d96441ea9dcc6ef38d2dda15ee1c382da56efc59027f9117228493",
           "f7e53e9a3db5cf4c210058fa475db86e602d27384d6eda7c3dbde212cb0b0f2b", 164),
    "K1p5": (1.5, "328503a542517f14c719960fbdd2afef30722122d98f9c9783b6f4d5c1b20d1b",
             "181fcb8262bd98c38f841ad59816e574b1ee1dfdd7162530c34e6371848b0243", 196),
    "K2": (2, "2090abf6ce7778d46f40a1f3c6793f4a853fa2b3520e0cd0b698f5076695e3ad",
           "b5feb2c34778eef8c452af73a62f53585846801745bb0ebf8c504e97677cdd30", 228),
    "K2p5": (2.5, "a17e813af757a7b3571e31cb526d85a25adbb1d6e81e3776efc96b34a6c17897",
             "bb2bb3d376822132d4f98589f8eb92db4347d455f2a81b0e02896839720b2a38", 260),
    "K3": (3, "b87b3063b4c278ff0bff303aaf7be6524c42b8bf62d2f9e0c58aa2bd963191aa",
           "fd9791a7146bc25b3b1379689f5f73805cad2cf9c0cc5152f69a8bb4feaa85af", 292),
    "K3p5": (3.5, "cde58119e6ec215d2d9884d1e64ebab02e2c2b8689fcc06c1a1806f57909a4f8",
             "11420c7ecbcf5599fc61bc1370138a9ba96e3ec7904f866c6a85cd617a794eb6", 324),
    "K4": (4, "aea55dc5103f93d28a41d0fb0cf8ac64851530502c9a23e91f47371aa068bc83",
           "48da359f062018cc4e7f94896bce48be475be1942c2eb0c1d8351b5a748fca36", 356),
    "K4p5": (4.5, "5eb13986de8a46f0721873e72b0b2f5e16cda0addf67f294b8e7543a8537cbea",
             "4aaf02fc9f25838a8ed5aa791008d0c7fee127ac46ce9afc16ee5928bc3a7df9", 388),
    "K5": (5, "c02e5e2d0d9a4484bff17e2294c2806eabb8e6ad95240e7e7103c2cb32177752",
           "aee7a70aff1b40688753e0f9a60e25d040da9614eaee03e8b50ed2d991d2b27a", 420),
    "K5p5": (5.5, "6d543d6941b942405318d3b78066862c5acab771b57e6f6f46f1c6af5a5321ea",
             "015b32d644cec9201184750084d7be9dc16cf6353df5d141ae41d481ddc59346", 452),
    "K6": (6, "91b14466c6a78c0bf52e58ccebbfe3e30f14f67acd68f93140a3583fe47a999e",
           "d715ebee6882b0c3272718e714744df9ef489bfd3ad49c03480e9d02db7b348b", 484),
    "K6p5": (6.5, "4c17c7902732580c03bcae8a58cf485dd4944418c15b8ecbcb531a4bc04a10c2",
             "f0c3d792c7aeae89a04ed112e3d5b3868f8aae5183ef81a51efdbde1ec1e3467", 516),
    "K7": (7, "c2ad2fd29ac346cfc4540c8910ea0e13a4bc03a93e781e2f6669ddd61211872f",
           "06e147aa569d6212a3c44c486e1e576da9b34e246d1b8eda8ebfaa7b54894e3d", 548),
    "K8": (8, "ed08f77ce6ea5d9245dd5b2cc62b81514154146508b804e4184d4a99287e392d",
           "0b0eec2062479e502845d1e739c451ed64ea6f88a6091d57c7e6956c979e1edd", 612),
}
FROZEN = {1: (2, 16, "URTQ1_KA1_M0000"), 1.5: (3, 24, "URTQ1_KA1_MAAAA"), 2: (4, 32, "URTQ1_KA2_M0000"), 2.5: (5, 40, "URTQ1_KA2_MAAAA"), 3: (6, 48, "URTQ1_KA3_M0000"),
          3.5: (7, 56, "URTQ1_KA3_MAAAA"), 4: (8, 64, "URTQ1_KA4_M0000"), 4.5: (9, 72, "URTQ1_KA4_MAAAA"),
          5: (10, 80, "URTQ1_KA5_M0000"), 5.5: (11, 88, "URTQ1_KA5_MAAAA"), 6: (12, 96, "URTQ1_KA6_M0000"),
          6.5: (13, 104, "URTQ1_KA6_MAAAA"), 7: (14, 112, "URTQ1_KA7_M0000"), 8: (16, 128, "URTQ1_KA8_M0000")}


def test_rate_table_matches_the_frozen_abi():
    assert urtq_spec.RATES == tuple(FROZEN)
    for rate, (k2, words, name) in FROZEN.items():
        assert (urtq_spec.k2_of(rate), urtq_spec.urtq_rate(rate).words, urtq_spec.format_urtq_name(rate)) == (k2, words, name)
        assert urtq_spec.parse_urtq_format_name(name) == rate and not is_exl3_format_name(name)
        assert format_lane(name) == ("URTQ1", "fp16_unquantized", 256 * rate)
    for bad in (7.5, 0.5, 1.0, 1.25, 2.0, True, "4", 9):
        with pytest.raises(ValueError):
            urtq_spec.urtq_rate(bad)
    for bad in ("URTQ1_KA7_MAAAA", "URTQ1_KA0_MAAAA", "EXL3_EXT_KA4_M0000", "URTQ1_KA4_M0001"):
        with pytest.raises(ValueError):
            urtq_spec.parse_urtq_format_name(bad)


def test_lane_family_resolves_through_the_registry():
    spec = get_format("URTQ1_KA6_MAAAA")
    assert (spec.weight_bits, spec.family, spec.render_owner, spec.requires_production_render) == (6.5, "urtq1", "urtq1", True)
    assert spec.bits_for_shape_fn((48, 5120)) == 8 * 210_020
    assert trellis_lane("URTQ1_KA2_M0000").__name__.endswith("urtq_lane")
    assert trellis_lane("EXL3_K3").__name__.endswith("exl3_lane") and trellis_lane("TESSERA_X") is None


def _qwen3_0p6b_body(rate):
    # 28 layers: q 1024->2048, k and v 1024->1024, o 2048->1024, gate and up 1024->3072, down 3072->1024.
    shapes = [(1024, 2048), (1024, 1024), (1024, 1024), (2048, 1024), (1024, 3072), (1024, 3072), (3072, 1024)]
    return 28 * sum(urtq_spec.urtq_linear_bytes(k, n, rate).disk_bytes for k, n in shapes)


@pytest.mark.parametrize("rate,body", [(1, 56_312_592), (1.5, 83_837_712), (2, 111_362_832), (2.5, 138_887_952), (3, 166_413_072), (3.5, 193_938_192),
                                       (4, 221_463_312)])
def test_body_bytes_reproduce_the_measured_band_inventory(rate, body):
    """T-BYTES-1: scales and markers alone are the measured 1,262,352 bytes."""
    assert _qwen3_0p6b_body(rate) == body
    assert body - 28 * 15_728_640 * rate // 8 == 1_262_352


def test_narrow_projection_bytes_match_the_abi_examples():
    """T-BYTES-2: 48 x 5120 at 4.5 is 148,580 wire bytes. The model orientation K=5120, N=48 has trellis [320, 3, T]."""
    assert urtq_spec.urtq_linear_bytes(48, 5120, 4.5).disk_bytes == 148_580
    layout = urtq_spec.urtq_linear_bytes(5120, 48, 4.5)
    assert (layout.trellis_shape, layout.disk_bytes, layout.resident_bytes) == ((320, 3, 72), 148_580, 148_576)
    assert urtq_spec.urtq_linear_bytes(5120, 48, 6).disk_bytes == 194_660
    assert urtq_spec.urtq_linear_bytes(5120, 48, 4, has_bias=True).resident_bytes == 133_216 + 96
    for k, n in ((5120, 24), (5128, 48), (0, 16)):
        with pytest.raises(urtq_spec.UrtqUnalignedShard, match="urtq1_unaligned_shard"):
            urtq_spec.urtq_linear_bytes(k, n, 4)


def test_binder_refuses_an_unaligned_tensor_parallel_shard():
    """T-BYTES-3: a TP2 output split of N=48 leaves 24 rows per rank; TP1 is admitted."""
    unit = dict(structure="dense", in_features=5120, out_features=48, tp_axis="column")
    policy = dict(compat_profile="extended")
    assert validate_pqx_assignment({"p": "URTQ1_KA4_M0000"}, {"p": unit}, {}, True, 1, **policy) == (133_220, (133_216,))
    with pytest.raises(CoverageError, match="urtq1_unaligned_shard"):
        validate_pqx_assignment({"p": "URTQ1_KA4_M0000"}, {"p": unit}, {}, True, 2, **policy)
    row = dict(unit, tp_axis="row")
    # Each rank holds K=2560: 2560 * 48 * 8 / 16 trellis bytes and 2 * (2560 + 48) scale bytes.
    assert validate_pqx_assignment({"p": "URTQ1_KA4_M0000"}, {"p": row}, {}, True, 2, **policy) == (
        133_220, (61_440 + 5_216,) * 2)
    with pytest.raises(ValueError, match="extended"):
        validate_pqx_assignment({"p": "URTQ1_KA4_M0000"}, {"p": unit}, {}, True, 1)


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
    book = urtq_spec.codeword_values(states).numpy().view("<u2")
    scalar = np.frombuffer(struct.pack("<65536e", *map(_scalar_codeword, range(65536))), dtype="<u2")
    assert np.array_equal(book, scalar)
    assert bytes_sha256hex(urtq_spec.codeword_table().tobytes()) == urtq_spec.BOOK_SHA256


@pytest.mark.parametrize("key", list(REFERENCE))
def test_render_matches_the_reference_fixture_bit_for_bit(key):
    """T-RENDER-1, wire half: unscaled C and the FP32 weight oracle, including signed zeros."""
    rate, model_sha, expected_sha, payload = REFERENCE[key]
    model, expected = FIXTURES / key / "model.safetensors", FIXTURES / key / "expected.npz"
    assert (bytes_sha256hex(model.read_bytes()), bytes_sha256hex(expected.read_bytes())) == (model_sha, expected_sha)
    leaf, oracle = load_file(model), np.load(expected)
    assert leaf.keys() == {"proj.ext.trellis", "proj.su", "proj.sv", "proj.urtq1"}
    assert urtq_spec.URTQ1_MARKER == 0x31515455 and leaf["proj.urtq1"].numpy().tobytes() == urtq_spec.URTQ1_MARKER.to_bytes(4, "little") and int(leaf["proj.urtq1"]) == urtq_spec.URTQ1_MARKER
    trellis, su, sv = leaf["proj.ext.trellis"], leaf["proj.su"], leaf["proj.sv"]
    assert urtq_spec.urtq_linear_bytes(16, 32, rate).disk_bytes == payload == sum(t.numel() * t.element_size()
                                                                                    for t in leaf.values())
    assert np.array_equal(urtq_spec.urtq_windows(trellis, rate).numpy(), oracle["windows"].astype(np.int64))
    assert urtq_spec.urtq_decode(trellis, rate).numpy().tobytes() == oracle["z"].tobytes()
    w = urtq_spec.render_urtq1(trellis, su, sv, rate)
    assert w.shape == (32, 16) and w.t().contiguous().numpy().tobytes() == oracle["weight_fp32"].tobytes()
    assert urtq_spec.render_urtq1(trellis, su.bfloat16(), sv.bfloat16(), rate).dtype == torch.float32


def test_stage1_binds_no_static_quantizer_for_an_urtq1_menu_and_refuses_a_bad_name():
    """P1-01: the Stage 1 quantizer binding resolves every URTQ1 rate through its family hook."""
    from prismaquant.joint_served_activation import static_activation_contract_for
    from prismaquant.pact_campaign_probe import stage1_quantizers

    menu = {"l0.q_proj": {urtq_spec.format_urtq_name(r) for r in urtq_spec.RATES}, "l0.o_proj": {"URTQ1_KA4_M0000"}}
    static, quantizers = stage1_quantizers(menu, {"l0.q_proj": "dense", "l0.o_proj": "dense"})
    assert set(quantizers) == set(menu) and static == {"l0.q_proj": set(), "l0.o_proj": set()}
    assert all(static_activation_contract_for(f) is None for f in menu["l0.q_proj"])
    with pytest.raises(ValueError, match="URTQ1"):
        static_activation_contract_for("URTQ1_KA7_MAAAA")
    with pytest.raises(ValueError):
        stage1_quantizers({"l0.q_proj": {"URTQ1_KA9_M0000"}}, {"l0.q_proj": "dense"})


def test_a_plain_owner_can_hold_the_gdn_auxiliary_pair_and_no_other_set():
    owner = "model.layers.0.linear_attn"

    def derive(*names, dtype="BF16"):
        tensors = {f"{owner}.{n}": dict(dtype=dtype, shape=[64]) for n in names}
        return urtq_spec.derive_pqx_tokens(dict(tensor_storage={owner: dict(quant_format="bf16")}), {"s": dict(tensors=tensors)}, {})

    assert derive("A_log", "dt_bias") == ([], set())
    for names in (("A_log",), ("dt_bias",), ("A_log", "dt_bias", "extra"), ("A_log", "bias")):
        with pytest.raises(ValueError, match="plain tensor set"):
            derive(*names)
    with pytest.raises(ValueError, match="plain dtype"):
        derive("A_log", "dt_bias", dtype="I64")


def test_a16_only_leaves_reject_low_bit_activations():
    marker = urtq_spec.URTQ1_MARKER.to_bytes(4, "little")

    def _derive(leaf, extra_meta):
        desc = dict(urtq_spec.leaf_descriptor(4, "fp16"), **extra_meta)
        tensors = {
            f"{leaf}.ext.trellis": dict(dtype="I16", shape=[2, 1, 64]),
            f"{leaf}.su": dict(dtype="F16", shape=[32]),
            f"{leaf}.sv": dict(dtype="F16", shape=[16]),
            f"{leaf}.urtq1": dict(dtype="I32", shape=[]),
        }
        return urtq_spec.derive_pqx_tokens(
            dict(tensor_storage={leaf: desc}),
            {"s": dict(tensors=tensors)},
            {f"{leaf}.urtq1": marker},
        )

    a16_only = (
        "lm_head",
        "model.lm_head",
        "mtp.lm_head",
        "model.layers.0.mlp.experts.0.gate_proj",
        "experts.0.w2",
        *(f"layers.0.attn.wo_a.g{i}" for i in range(8)),
        "other.g127",
    )
    for leaf in a16_only:
        for bad_meta in (
            dict(activation_format="int8"),
            dict(activation_format="fp8_e4m3"),
            dict(activation_format="nvfp4"),
            dict(activation_format="iu4"),
            dict(activation_bits=8),
            dict(activation_bits=4),
        ):
            with pytest.raises(ValueError, match="A16 activations"):
                _derive(leaf, bad_meta)
        # Explicit A16 (bf16 / fp16 / 16) and omitted activation fields remain accepted.
        for ok_meta in ({}, dict(activation_format="bf16"), dict(activation_format="fp16"), dict(activation_bits=16)):
            req, codecs = _derive(leaf, ok_meta)
            assert req == ["custom_rotation", "urtq1"] and codecs == {"urtq1"}

    # Dense leaves (including shared_expert and dense MLP gate_proj) remain allowed to declare low-bit activations.
    for dense in ("model.layers.0.self_attn.q_proj", "model.layers.0.mlp.gate_proj", "model.layers.0.mlp.shared_expert.gate_proj",
                  "wo_a", "wo_a.g01", "wo_a.gate_proj", "wo_a.g1.weight"):
        req, _ = _derive(dense, dict(activation_format="int8"))
        assert urtq_spec.URTQ1_ACTIVATION_TOKEN in req
