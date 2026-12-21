"""ATGQ1 rate table, exact bytes, codeword book and reference render (T-BYTES-1..3, T-RENDER-1).

The oracles are independent of ``atgq_spec``: measured body bytes of a 0.6B inventory, the frozen ABI byte examples,
a scalar ``struct`` evaluation of the cubic book, and the 12-rate encoder-contract reference fixtures pinned by SHA-256."""
import struct
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

from prismaquant import atgq_spec
from prismaquant.atgq_lane import format_lane, trellis_lane
from prismaquant.digests import bytes_sha256hex
from prismaquant.exl3_lane import is_exl3_format_name
from prismaquant.format_registry import get_format
from prismaquant.pact_exact_v2 import CoverageError
from prismaquant.pact_v2_binder import validate_pqx_assignment

FIXTURES = Path(__file__).parent / "fixtures" / "atgq1_reference"
# SHA-256 of model.safetensors and expected.npz from the reference fixture receipt, and the wire payload bytes of [16, 32].
REFERENCE = {
    "K2": (2, "86007d22070c56def0e265a158551e3bb4325ae8b70f5e20778c488dcedf8fd6",
           "b5feb2c34778eef8c452af73a62f53585846801745bb0ebf8c504e97677cdd30", 228),
    "K2p5": (2.5, "25f19fc35cadfa07e2ea2b040bf5293d6753782537030ef91599bd78d96ed626",
             "bb2bb3d376822132d4f98589f8eb92db4347d455f2a81b0e02896839720b2a38", 260),
    "K3": (3, "4d8992756426c321fa2c1124e3c400e9e90b03eda72ad9c4772b4cd3ac2f86a8",
           "fd9791a7146bc25b3b1379689f5f73805cad2cf9c0cc5152f69a8bb4feaa85af", 292),
    "K3p5": (3.5, "55aa100534a2a1bdd0769e7949542956551bc52f883d0d7ddcf98d4f37b3f46c",
             "11420c7ecbcf5599fc61bc1370138a9ba96e3ec7904f866c6a85cd617a794eb6", 324),
    "K4": (4, "a546c87ff55e98b5cc6dae39011490fd87bf0a48ab56c81e51c4fc9a34353990",
           "48da359f062018cc4e7f94896bce48be475be1942c2eb0c1d8351b5a748fca36", 356),
    "K4p5": (4.5, "548e464f43b38c3704ab23f4dd9723fe7a2d51271fa2c27edbe4c9931fa6280a",
             "4aaf02fc9f25838a8ed5aa791008d0c7fee127ac46ce9afc16ee5928bc3a7df9", 388),
    "K5": (5, "7e8af3886b308c578feb7ba969667de2e149ea33ca861d25a6f69520a73432f3",
           "aee7a70aff1b40688753e0f9a60e25d040da9614eaee03e8b50ed2d991d2b27a", 420),
    "K5p5": (5.5, "0f41039fb69fdc5d6d9ccb719d83f343c72f512b01ddbe915df6e35fbdce5d61",
             "015b32d644cec9201184750084d7be9dc16cf6353df5d141ae41d481ddc59346", 452),
    "K6": (6, "3ad6a12b85c3bf0cca2b5ac3cb7f051be1697cbcf10492afc897372e27ed67ad",
           "d715ebee6882b0c3272718e714744df9ef489bfd3ad49c03480e9d02db7b348b", 484),
    "K6p5": (6.5, "695a1d4c8a2b8d40860141689f5b3df15d5e6e9cfeb5a3a55badc3db04847d52",
             "f0c3d792c7aeae89a04ed112e3d5b3868f8aae5183ef81a51efdbde1ec1e3467", 516),
    "K7": (7, "aaa3cf416866fe463d360b6e422cc03dd9d88c3dae0f89df5b4c64c53d9e9a89",
           "06e147aa569d6212a3c44c486e1e576da9b34e246d1b8eda8ebfaa7b54894e3d", 548),
    "K8": (8, "fec6850ef8ae51b4e171f613595be54735d7160656f110304097ffac566b1917",
           "0b0eec2062479e502845d1e739c451ed64ea6f88a6091d57c7e6956c979e1edd", 612),
}
FROZEN = {2: (4, 32, "ATGQ1_KA2_M0000"), 2.5: (5, 40, "ATGQ1_KA2_MAAAA"), 3: (6, 48, "ATGQ1_KA3_M0000"),
          3.5: (7, 56, "ATGQ1_KA3_MAAAA"), 4: (8, 64, "ATGQ1_KA4_M0000"), 4.5: (9, 72, "ATGQ1_KA4_MAAAA"),
          5: (10, 80, "ATGQ1_KA5_M0000"), 5.5: (11, 88, "ATGQ1_KA5_MAAAA"), 6: (12, 96, "ATGQ1_KA6_M0000"),
          6.5: (13, 104, "ATGQ1_KA6_MAAAA"), 7: (14, 112, "ATGQ1_KA7_M0000"), 8: (16, 128, "ATGQ1_KA8_M0000")}


def test_rate_table_matches_the_frozen_abi():
    assert atgq_spec.RATES == tuple(FROZEN)
    for rate, (k2, words, name) in FROZEN.items():
        assert (atgq_spec.k2_of(rate), atgq_spec.atgq_rate(rate).words, atgq_spec.format_atgq_name(rate)) == (k2, words, name)
        assert atgq_spec.parse_atgq_format_name(name) == rate and not is_exl3_format_name(name)
        assert format_lane(name) == ("ATGQ1", "fp16_unquantized", 256 * rate)
    for bad in (7.5, 1, 1.5, 2.0, True, "4", 9):
        with pytest.raises(ValueError):
            atgq_spec.atgq_rate(bad)
    for bad in ("ATGQ1_KA7_MAAAA", "EXL3_EXT_KA4_M0000", "ATGQ1_KA4_M0001"):
        with pytest.raises(ValueError):
            atgq_spec.parse_atgq_format_name(bad)


def test_lane_family_resolves_through_the_registry():
    spec = get_format("ATGQ1_KA6_MAAAA")
    assert (spec.weight_bits, spec.family, spec.render_owner, spec.requires_production_render) == (6.5, "atgq1", "atgq1", True)
    assert spec.bits_for_shape_fn((48, 5120)) == 8 * 210_020
    assert trellis_lane("ATGQ1_KA2_M0000").__name__.endswith("atgq_lane")
    assert trellis_lane("EXL3_K3").__name__.endswith("exl3_lane") and trellis_lane("TESSERA_X") is None


def _qwen3_0p6b_body(rate):
    # 28 layers: q 1024->2048, k and v 1024->1024, o 2048->1024, gate and up 1024->3072, down 3072->1024.
    shapes = [(1024, 2048), (1024, 1024), (1024, 1024), (2048, 1024), (1024, 3072), (1024, 3072), (3072, 1024)]
    return 28 * sum(atgq_spec.atgq_linear_bytes(k, n, rate).disk_bytes for k, n in shapes)


@pytest.mark.parametrize("rate,body", [(2, 111_362_832), (2.5, 138_887_952), (3, 166_413_072), (3.5, 193_938_192),
                                       (4, 221_463_312)])
def test_body_bytes_reproduce_the_measured_band_inventory(rate, body):
    """T-BYTES-1: scales and markers alone are the measured 1,262,352 bytes."""
    assert _qwen3_0p6b_body(rate) == body
    assert body - 28 * 15_728_640 * rate // 8 == 1_262_352


def test_narrow_projection_bytes_match_the_abi_examples():
    """T-BYTES-2: 48 x 5120 at 4.5 is 148,580 wire bytes. The model orientation K=5120, N=48 has trellis [320, 3, T]."""
    assert atgq_spec.atgq_linear_bytes(48, 5120, 4.5).disk_bytes == 148_580
    layout = atgq_spec.atgq_linear_bytes(5120, 48, 4.5)
    assert (layout.trellis_shape, layout.disk_bytes, layout.resident_bytes) == ((320, 3, 72), 148_580, 148_576)
    assert atgq_spec.atgq_linear_bytes(5120, 48, 6).disk_bytes == 194_660
    assert atgq_spec.atgq_linear_bytes(5120, 48, 4, has_bias=True).resident_bytes == 133_216 + 96
    for k, n in ((5120, 24), (5128, 48), (0, 16)):
        with pytest.raises(atgq_spec.AtgqUnalignedShard, match="atgq1_unaligned_shard"):
            atgq_spec.atgq_linear_bytes(k, n, 4)


def test_binder_refuses_an_unaligned_tensor_parallel_shard():
    """T-BYTES-3: a TP2 output split of N=48 leaves 24 rows per rank; TP1 is admitted."""
    unit = dict(structure="dense", in_features=5120, out_features=48, tp_axis="column")
    policy = dict(compat_profile="extended")
    assert validate_pqx_assignment({"p": "ATGQ1_KA4_M0000"}, {"p": unit}, {}, True, 1, **policy) == (133_220, (133_216,))
    with pytest.raises(CoverageError, match="atgq1_unaligned_shard"):
        validate_pqx_assignment({"p": "ATGQ1_KA4_M0000"}, {"p": unit}, {}, True, 2, **policy)
    row = dict(unit, tp_axis="row")
    # Each rank holds K=2560: 2560 * 48 * 8 / 16 trellis bytes and 2 * (2560 + 48) scale bytes.
    assert validate_pqx_assignment({"p": "ATGQ1_KA4_M0000"}, {"p": row}, {}, True, 2, **policy) == (
        133_220, (61_440 + 5_216,) * 2)
    with pytest.raises(ValueError, match="extended"):
        validate_pqx_assignment({"p": "ATGQ1_KA4_M0000"}, {"p": unit}, {}, True, 1)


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
    book = atgq_spec.codeword_values(states).numpy().view("<u2")
    scalar = np.frombuffer(struct.pack("<65536e", *map(_scalar_codeword, range(65536))), dtype="<u2")
    assert np.array_equal(book, scalar)
    assert bytes_sha256hex(atgq_spec.codeword_table().tobytes()) == atgq_spec.BOOK_SHA256


@pytest.mark.parametrize("key", list(REFERENCE))
def test_render_matches_the_reference_fixture_bit_for_bit(key):
    """T-RENDER-1, wire half: unscaled C and the FP32 weight oracle, including signed zeros."""
    rate, model_sha, expected_sha, payload = REFERENCE[key]
    model, expected = FIXTURES / key / "model.safetensors", FIXTURES / key / "expected.npz"
    assert (bytes_sha256hex(model.read_bytes()), bytes_sha256hex(expected.read_bytes())) == (model_sha, expected_sha)
    leaf, oracle = load_file(model), np.load(expected)
    assert leaf.keys() == {"proj.ext.trellis", "proj.su", "proj.sv", "proj.atgq1"}
    assert leaf["proj.atgq1"].numpy().tobytes() == b"ATG1" and int(leaf["proj.atgq1"]) == atgq_spec.MARKER
    trellis, su, sv = leaf["proj.ext.trellis"], leaf["proj.su"], leaf["proj.sv"]
    assert atgq_spec.atgq_linear_bytes(16, 32, rate).disk_bytes == payload == sum(t.numel() * t.element_size()
                                                                                    for t in leaf.values())
    assert np.array_equal(atgq_spec.atgq_windows(trellis, rate).numpy(), oracle["windows"].astype(np.int64))
    assert atgq_spec.atgq_decode(trellis, rate).numpy().tobytes() == oracle["z"].tobytes()
    w = atgq_spec.render_atgq1(trellis, su, sv, rate)
    assert w.shape == (32, 16) and w.t().contiguous().numpy().tobytes() == oracle["weight_fp32"].tobytes()
    assert atgq_spec.render_atgq1(trellis, su.bfloat16(), sv.bfloat16(), rate).dtype == torch.float32


def test_stage1_binds_no_static_quantizer_for_an_atgq1_menu_and_refuses_a_bad_name():
    """P1-01: the Stage 1 quantizer binding resolves every ATGQ1 rate through its family hook."""
    from prismaquant.joint_served_activation import static_activation_contract_for
    from prismaquant.pact_campaign_probe import stage1_quantizers

    menu = {"l0.q_proj": {atgq_spec.format_atgq_name(r) for r in atgq_spec.RATES}, "l0.o_proj": {"ATGQ1_KA4_M0000"}}
    static, quantizers = stage1_quantizers(menu, {"l0.q_proj": "dense", "l0.o_proj": "dense"})
    assert set(quantizers) == set(menu) and static == {"l0.q_proj": set(), "l0.o_proj": set()}
    assert all(static_activation_contract_for(f) is None for f in menu["l0.q_proj"])
    with pytest.raises(ValueError, match="ATGQ1"):
        static_activation_contract_for("ATGQ1_KA7_MAAAA")
    with pytest.raises(ValueError):
        stage1_quantizers({"l0.q_proj": {"ATGQ1_KA9_M0000"}}, {"l0.q_proj": "dense"})
