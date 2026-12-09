from __future__ import annotations

import json

import pytest

from prismaquant.layer_config import (
    canonicalize_assignment,
    canonicalize_format,
    load_assignment,
    strip_weight,
)
from prismaquant.production_recache import _load_assignment as recache_load_assignment
from prismaquant.validate_assignments_kl import load_assignment_json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


def test_canonicalize_format_accepts_supported_recipe_shapes():
    assert canonicalize_format("nvfp4") == "NVFP4"
    assert canonicalize_format("MXFP4") == "MXFP4"
    assert canonicalize_format("8") == "FP8_E4M3"
    assert canonicalize_format("fp8_dynamic") == "FP8_E4M3"
    assert canonicalize_format("fp8_e4m3") == "FP8_E4M3"
    assert canonicalize_format("fp8_e5m2") == "FP8_E5M2"
    assert canonicalize_format("mxfp8_e5m2") == "MXFP8_E5M2"
    assert canonicalize_format("bf16") == "BF16"
    assert canonicalize_format(4) == "NVFP4"
    assert canonicalize_format(8) == "FP8_E4M3"
    assert canonicalize_format(16) == "BF16"
    assert canonicalize_format({"data_type": "nv_fp", "bits": 4}) == "NVFP4"
    assert canonicalize_format({"data_type": "mx_fp", "bits": 4}) == "MXFP4"
    assert canonicalize_format({"data_type": "mx_fp", "bits": 8}) == "MXFP8_E4M3"
    assert (
        canonicalize_format({
            "data_type": "mx_fp",
            "bits": 8,
            "weight_element_dtype": "fp8_e5m2",
        })
        == "MXFP8_E5M2"
    )
    assert canonicalize_format({"data_type": "float", "bits": 16}) == "BF16"
    assert (
        canonicalize_format({"data_type": "fp8_e4m3", "bits": 8, "group_size": 0})
        == "FP8_E4M3"
    )
    assert (
        canonicalize_format({"data_type": "fp8_e4m3", "bits": 8, "group_size": 128})
        == "FP8_SOURCE"
    )


def test_canonicalize_format_rejects_unknown_formats():
    with pytest.raises(ValueError, match="unsupported"):
        canonicalize_format("not_a_real_format")
    with pytest.raises(ValueError, match="unsupported"):
        canonicalize_format({"data_type": "int", "bits": 3})


def test_canonicalize_assignment_strips_weight_suffix():
    assert strip_weight("model.layers.0.mlp.down_proj.weight") == (
        "model.layers.0.mlp.down_proj"
    )
    assert canonicalize_assignment(
        {
            "model.layers.0.mlp.down_proj.weight": "nvfp4",
            "model.layers.0.self_attn.o_proj": "bf16",
        }
    ) == {
        "model.layers.0.mlp.down_proj": "NVFP4",
        "model.layers.0.self_attn.o_proj": "BF16",
    }


@pytest.mark.parametrize("fmt", ["BF16", "FP8_E4M3"])
def test_canonicalize_assignment_refuses_duplicate_owners(fmt):
    with pytest.raises(ValueError, match="ambiguous aliases for layer"):
        canonicalize_assignment({"layer": "FP8_E4M3", "layer.weight": fmt})


def test_load_assignment_validates_and_is_shared_by_recache(tmp_path):
    path = tmp_path / "layer_config.json"
    path.write_text(
        json.dumps(
            {
                "layer.weight": {
                    "bits": 4,
                    "group_size": 16,
                    "data_type": "nv_fp",
                    "act_bits": 4,
                    "act_group_size": 16,
                    "act_data_type": "nv_fp",
                },
                "other": "bf16",
            }
        )
    )

    expected = {"layer": "NVFP4", "other": "BF16"}
    assert load_assignment(path) == expected
    assert recache_load_assignment(path) == expected


def test_assignment_loader_rejects_malformed_layer_config(tmp_path):
    path = tmp_path / "bad_layer_config.json"
    path.write_text(json.dumps({"layer": {"bits": 4}}))

    with pytest.raises(ValueError, match="data_type"):
        load_assignment(path)


def test_kl_assignment_loader_uses_shared_canonicalizer(tmp_path):
    base = {
        "model.layers.0.mlp.down_proj": "bf16",
        "model.layers.0.self_attn.o_proj": "nvfp4",
    }
    path = tmp_path / "solve_result.json"
    path.write_text(
        json.dumps(
            {
                "assignment": {
                    "model.layers.0.mlp.down_proj": {
                        "data_type": "fp8_e4m3",
                        "bits": 8,
                        "group_size": 0,
                    }
                }
            }
        )
    )

    assert load_assignment_json(path, base=base) == {
        "model.layers.0.mlp.down_proj": "FP8_E4M3",
        "model.layers.0.self_attn.o_proj": "NVFP4",
    }


def test_assignment_refuses_mxfp4_source_with_wrong_group_size(tmp_path):
    path = tmp_path / "layer_config.json"
    for group_size in (0, 16, 64):
        entry = {"data_type": "fp4_e2m1", "bits": 4, "group_size": group_size}
        path.write_text(json.dumps({"model.layers.0.mlp.down_proj": entry}))
        before, names = path.read_bytes(), sorted(tmp_path.iterdir())
        message = f"MXFP4_SOURCE is the OCP-MX group-of-32 passthrough; got group_size={group_size} in {entry!r}"
        with pytest.raises(ValueError) as error:
            load_assignment(path)
        assert str(error.value) == message
        assert path.read_bytes() == before
        assert sorted(tmp_path.iterdir()) == names


# Saved Tessera strings survive the shared reader in a fresh process.
_REPO = Path(__file__).resolve().parents[1]


_BOOTSTRAP = """import sys, types
from pathlib import Path
package = types.ModuleType('prismaquant')
package.__path__ = [str(Path(sys.argv[1]) / 'prismaquant')]
sys.modules['prismaquant'] = package
from prismaquant.layer_config import canonicalize_format, load_assignment
"""


class TesseraStringAssignmentTests(unittest.TestCase):
    def run_reader(self, code, *args):
        result = subprocess.run([sys.executable, '-c', _BOOTSTRAP + code,
                                 str(_REPO), *map(str, args)],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_string_matches_existing_dictionary_entry(self):
        self.run_reader("""name = 'TESSERA_E4M3_K1_R1024'
expected = canonicalize_format({'data_type': 'tessera', 'tessera_format': name})
assert canonicalize_format(name) == expected
assert canonicalize_format(name.lower()) == expected
assert 'torch' not in sys.modules and 'tessera' not in sys.modules
""")

    def test_fresh_reader_loads_campaign_assignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'assignment.json'
            path.write_text(json.dumps({
                'model.layers.13.feed_forward.experts.0.w1': 'TESSERA_E4M3_K1_R1024',
                'model.layers.0.feed_forward.w1': 'BF16'}))
            self.run_reader("""assignment = load_assignment(sys.argv[2])
assert assignment['model.layers.13.feed_forward.experts.0.w1'] == 'TESSERA_E4M3_K1_R1024'
assert assignment['model.layers.0.feed_forward.w1'] == 'BF16'
assert 'torch' not in sys.modules and 'tessera' not in sys.modules
""", path)

    def test_malformed_or_group_names_are_not_rungs(self):
        names = ['TESSERA_E4M3_K1_G1024', 'TESSERA_E4M3_K1_R1024_extra',
                 'prefix_TESSERA_E4M3_K1_R1024', 'TESSERA_E4M3_K1_R1024\n',
                 'TESSERA_E4M3_Kx_R1024']
        self.run_reader("""import json
for name in json.loads(sys.argv[2]):
    try:
        canonicalize_format(name)
    except ValueError:
        continue
    raise AssertionError('malformed rung accepted: ' + repr(name))
""", json.dumps(names))

    def test_malformed_dictionary_names_are_rejected(self):
        names = ['TESSERA_E4M3_K1_R1024\n', 'TESSERA_E4M3_K1_R1024_extra',
                 'TESSERA_E4M3_K1_G1024', 'tessera_e4m3_k1_r1024']
        self.run_reader("""import json
for name in json.loads(sys.argv[2]):
    try:
        canonicalize_format({'data_type': 'tessera', 'tessera_format': name})
    except ValueError:
        continue
    raise AssertionError('malformed dictionary rung accepted: ' + repr(name))
""", json.dumps(names))
