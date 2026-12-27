"""Authenticate selected tensors in a three-shard CPU checkpoint."""
import importlib.metadata
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from prismaquant import calibration_capture_cache as cc
from prismaquant.digests import file_sha256hex


def _source(tmp_path, calibration):
    root = tmp_path/'model'
    root.mkdir()
    (root/'config.json').write_text('{}')
    (root/'chat_template.jinja').write_text('immutable auxiliary')
    tensors = {'head.safetensors': {'lm_head.weight': torch.ones(2, 2)},
        'selected.safetensors': {'model.layers.0.a.weight': torch.arange(4.).reshape(2, 2),
                                 'model.layers.0.b.weight': torch.ones(2, 2)*3},
        'unused.safetensors': {'model.layers.1.a.weight': torch.ones(2, 2)*9}}
    mapping = {}
    for name, values in tensors.items():
        save_file(values, str(root/name))
        mapping.update(dict.fromkeys(values, name))
    (root/'model.safetensors.index.json').write_text(json.dumps({'weight_map': mapping}))
    version = importlib.metadata.version('transformers')
    contract = dict(schema='prismaquant.streaming_initialization.v1',
        scope='streamed_text_source_forward', status='completed', transformers_version=version,
        model_class='SyntheticSource', dtype='torch.bfloat16', layers_prefix='model.layers.',
        num_layers=2, persistent_tensors=4, derived_buffers=0,
        state_sha256='a'*64, source_map_sha256='b'*64)
    source = dict(files={name: cc.sha256(root/name) for name in tensors}, tensors=mapping,
        config_sha256=cc.sha256(root/'config.json'),
        auxiliary_sha256={'chat_template.jinja': cc.sha256(root/'chat_template.jinja')})
    census = dict(model=str(root), model_load_contract=contract,
        capture_runtime=dict(torch=torch.__version__, cuda=torch.version.cuda, transformers=version),
        attention_implementation='eager', nsamples=2, seqlen=2, seed=0, layer_stride=1,
        counts={'a':2}, max_abs={'a':3.}, unit_shapes={'a':[2,2]},
        anchor_groups={'u:a':['a']}, expert_projection={'producer': {'source':source}})
    census_path = tmp_path/'census.json'
    census_path.write_text(json.dumps(census))
    canonical = cc.capture_identity(census_path, calibration=calibration,
        max_act_rows=2, model_load_contract=contract, attention_implementation='eager')
    capture = cc.publish_capture(tmp_path/'capture', census_path=census_path, identity=canonical,
        acts={'a':torch.ones(2,2)}, hessians={'a':torch.eye(2)},
        counts=census['counts'], maxima=census['max_abs'])
    kwargs = dict(census_path=census_path, capture_path=capture['path'],
        expected_sha256=capture['sha256'], model=str(root), max_act_rows=2,
        attention_implementation='eager', calibration_parameters=dict(nsamples=2,seqlen=2,seed=0))
    return SimpleNamespace(root=root, census=census, canonical=canonical, kwargs=kwargs,
                           tensors=tensors, capture=capture)


@pytest.fixture
def complete_source(tmp_path):
    return _source(tmp_path, {"fit_ids_sha256": "draw"})


def check_selected_source(monkeypatch, tmp_path, *, reference_policy=None):
    """Read the head and first layer. Verify the bytes and the exact hash roster."""
    from prismaquant import layer_streaming
    from prismaquant.calibration_data import calibration_identity

    calibration = calibration_identity("one draw", [torch.tensor([[0, 1]]), torch.tensor([[1, 0]])],
                                       fit_tokens=2, nsamples=2, seqlen=2, seed=0)
    f = _source(tmp_path, calibration)
    manifest = Path(f.capture["path"])
    before = manifest.read_bytes()
    hashed, identities = [], []
    digest, identity = cc.sha256, cc.capture_identity

    def count(path, **kwargs):
        path = Path(path)
        if path.suffix == ".safetensors":
            hashed.append((path.name, path.stat().st_size))
        return digest(path, **kwargs)

    def record(*args, **kwargs):
        result = identity(*args, **kwargs)
        identities.append(result)
        return result

    monkeypatch.setattr(cc, "sha256", count)
    monkeypatch.setattr(cc, "capture_identity", record)
    with cc.authenticate_selected_capture_source(**f.kwargs) as owner:
        shards, keys = layer_streaming._build_weight_map(str(f.root), source_authentication=owner)
        for prefix, shard in (("lm_head.", "head.safetensors"),
                              ("model.layers.0.", "selected.safetensors")):
            actual = layer_streaming._read_layer_to_device(
                prefix, shards, keys, torch.float32, torch.device("cpu"), source_authentication=owner)
            torch.testing.assert_close(actual, f.tensors[shard], rtol=0, atol=0)
            del actual
    if reference_policy is not None:
        (_, hessians, counts, _), _ = cc.prefetch_capture(
            manifest, expected_sha256=f.capture["sha256"], expected_identity=f.canonical,
            census=f.census, names=["a"], device="cpu")
        descriptor = cc.canonical_hessian_reference_descriptor(
            hessians=hessians, counts=counts, canonical_capture=f.capture,
            census_path=f.kwargs["census_path"], load_policy=reference_policy,
            provenance=dict(f.canonical["calibration"], hessian_role="fit"))
        cache = tmp_path / "cache"
        cache.mkdir()
        cc.write_hessian_reference(cache / "hessian_capture.references.json", descriptor)
    assert identities and all(value == f.canonical for value in identities)
    assert file_sha256hex(manifest) == f.capture["sha256"]
    assert manifest.read_bytes() == before
    assert sorted(hashed) == [(name, (f.root / name).stat().st_size)
                              for name in ("head.safetensors", "selected.safetensors")]
    return f
