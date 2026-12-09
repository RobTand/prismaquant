"""Reject ambiguous legacy render destinations before cache resume/write."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from prismaquant.render_cache_paths import cache_weight_filename
from prismaquant import production_weight_cache as pwc
from pathlib import Path
import subprocess
import sys


COLLISIONS = [
    {"layer.a": ["BF16"], "layer_a": ["BF16"]},
    {"layer/a": ["BF16"], "layer__a": ["BF16"]},
    {"layer.a": ["FP8"], "layer_a": ["FP8_DYNAMIC"]},
]


def _identity(rendered):
    return pwc.build_production_cache_render_identity(
        render_scope="format-menu",
        requested_formats=sorted({fmt for fmts in rendered.values() for fmt in fmts}),
        levers={"gptq": False},
        mechanism_plan=[],
        calib_hash="1" * 64,
        eligible_qnames=rendered,
        render_formats_by_qname=rendered,
        max_act_rows=16,
    )


@pytest.mark.parametrize("rendered", COLLISIONS)
def test_new_identity_refuses_distinct_coordinates_with_one_destination(rendered):
    with pytest.raises(ValueError, match="rendered.*destination"):
        _identity(rendered)


@pytest.mark.parametrize("rendered", COLLISIONS)
def test_resumed_identity_refuses_distinct_coordinates_with_one_destination(rendered):
    identity = _identity({"safe": ["BF16"]})
    identity["rendered_pairs"] = sorted(
        f"{qname}|{fmt}" for qname, formats in rendered.items() for fmt in formats
    )
    with pytest.raises(ValueError, match="rendered.*destination"):
        pwc.validate_production_cache_render_identity(identity, where="resumed cache")


@pytest.mark.parametrize("rendered", [
    {"layer.a": ["BF16"], "layer_a": ["FP8_E4M3"]},
    {"layer/a": ["BF16"], "other": ["BF16"]},
    {"layer": ["FP8", "FP8_DYNAMIC", "FP8_E4M3"]},
    {"layer": ["BF16", "BF16"]},
    {"layer|part": ["BF16"], "other": ["BF16"]},
])
def test_unambiguous_identity_keeps_its_existing_fields(rendered):
    identity = _identity(rendered)
    assert pwc.validate_production_cache_render_identity(identity) == identity
    assert identity["rendered_pairs"] == sorted({
        f"{qname}|{fmt}" for qname, formats in rendered.items() for fmt in formats
    })


def test_disk_fill_refuses_alias_before_sidecar_or_shard_work(tmp_path, monkeypatch):
    model = nn.Module()
    model.layer = nn.Module()
    model.layer.a = nn.Linear(2, 2, bias=False)
    model.layer_a = nn.Linear(2, 2, bias=False)
    leaf = tmp_path / cache_weight_filename("layer.a", "FP8_E4M3")
    leaf.write_bytes(b"preexisting shard must not be consumed or changed")
    before = leaf.read_bytes()
    calls = []

    def unexpected(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("entered sidecar/shard work before refusing alias")

    monkeypatch.setattr(pwc, "_check_production_cache_render_identity", unexpected)
    with pytest.raises(ValueError, match="rendered.*destination"):
        pwc.fill_production_weight_cache(
            model,
            torch.zeros((1, 2), dtype=torch.long),
            ["layer.a", "layer_a"],
            formats=["FP8_E4M3"],
            levers={"gptq": False},
            cache_dir=tmp_path,
            recache_profile=SimpleNamespace(),
            progress=False,
        )
    assert calls == []
    assert leaf.read_bytes() == before
    assert list(tmp_path.iterdir()) == [leaf]


# --- Moved from tests/test_render_cache_paths.py (#6031). ---
# Metadata can resolve existing cache leaves without the numerical runtime.

def test_existing_cache_paths_and_collision_refusal_work_in_a_cold_process(tmp_path):
    child = '''
import sys
from pathlib import Path

class MetadataOnly:
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] in {'torch', 'transformers', 'triton', 'vllm', 'tools', 'experiments'} or name == 'prismaquant.production_weight_cache':
            raise AssertionError('cache metadata requested numerical owner: ' + name)

sys.meta_path.insert(0, MetadataOnly())
sys.path.insert(0, sys.argv[1])
from prismaquant.render_cache_paths import (
    cache_weight_filename, cache_weight_leaf, require_injective_cache_filenames,
)

root = Path(sys.argv[2])
legacy = root / 'model__layers_0_q_proj__INT4_W4A16_g128.pt'
legacy.write_bytes(b'existing render archive')
assert cache_weight_leaf('model/layers.0.q_proj') == 'model__layers_0_q_proj'
assert (root / cache_weight_filename('model/layers.0.q_proj', 'INT4_W4A16_g128')).read_bytes() == b'existing render archive'
assert cache_weight_filename(42, 'verbatim_fmt') == '42__verbatim_fmt.pt'
require_injective_cache_filenames([('a.b', 'BF16'), ('a_b', 'NVFP4')], where='metadata open')
try:
    require_injective_cache_filenames([('a.b', 'NVFP4'), ('a_b', 'NVFP4')], where='metadata open')
except ValueError as error:
    assert str(error).startswith('metadata open: coordinates ')
    assert "'a_b__NVFP4.pt'" in str(error)
else:
    raise AssertionError('colliding metadata roster was admitted')
assert not any(name.split('.')[0] in {'torch', 'transformers', 'triton', 'vllm'} for name in sys.modules)
print('COLD-CACHE-PATHS-OK')
'''
    checkout = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, '-I', '-S', '-c', child, str(checkout), str(tmp_path)],
        text=True, capture_output=True, cwd=tmp_path,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == 'COLD-CACHE-PATHS-OK'
