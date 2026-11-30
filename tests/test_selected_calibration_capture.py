"""Selected fresh captures retain full-draw H and publish only their explicit scope."""
from importlib.metadata import version
import json

import pytest
import torch

from prismaquant import tessera_calibration_cache as cc


def selected_identity(path, census, names):
    return cc.capture_identity(
        path, calibration={'fit_ids_sha256': 'draw'}, max_act_rows=2,
        model_load_contract=census['model_load_contract'],
        attention_implementation='eager', unit_names=names)


@pytest.fixture(scope="module")
def capture(tmp_path_factory):
    root = tmp_path_factory.mktemp("selected-census")
    source = root / "source"
    source.mkdir()
    (source / "config.json").write_text("{}")
    (source / "model.safetensors").write_bytes(b"bounded source fixture")
    transformers = version("transformers")
    census = dict(model=str(source), counts={'a': 5, 'b': 7}, max_abs={'a': 4., 'b': 8.},
                  unit_shapes={'a': [3, 2], 'b': [3, 2]}, layer_stride=1,
                  anchor_groups={'u:a': ['a'], 'u:b': ['b']}, attention_implementation='eager',
                  model_load_contract=dict(schema='prismaquant.pretrained_initialization.v1',
                      scope='checkpoint_missing_state', status='completed', transformers_version=transformers),
                  capture_runtime=dict(torch=torch.__version__, cuda=torch.version.cuda, transformers=transformers))
    path = root / "census.json"
    path.write_text(json.dumps(census))
    return path, census, {'a': torch.tensor([[1., 2.], [3., 4.]])}, {'a': torch.eye(2) * 13}


def test_fresh_selected_capture_roundtrips_full_h_and_counts_without_other_units(capture, tmp_path):
    path, census, acts, hessians = capture
    identity = selected_identity(path, census, ['a'])
    root = tmp_path / 'selected-fresh'
    writer = cc.CaptureWriter(root, census_path=path, identity=identity)
    writer.write(acts={'a': acts['a']}, hessians={'a': hessians['a']},
                 counts={'a': census['counts']['a']}, maxima={'a': census['max_abs']['a']})
    record = writer.finish(model_load_contract=identity['model_load_contract'])
    manifest = cc.require_capture_contract(record['path'], expected_sha256=record['sha256'])
    assert set(manifest['entries']) == {'a'}
    assert not (root / 'inputs/b.pt').exists()
    values, _receipt = cc.prefetch_capture(record['path'], expected_identity=identity,
        census=census, names=['a'], device='cpu', expected_sha256=record['sha256'])
    assert torch.equal(values[0]['a'], acts['a'])
    assert torch.equal(values[1]['a'], hessians['a'])
    assert values[2] == {'a': 5}  # Count describes full H, not the two retained X rows.
    assert values[3] == {'a': 4.0}


@pytest.mark.parametrize('names', [[], ['unknown']])
def test_selected_capture_refuses_empty_or_unknown_scope(capture, names):
    path, census, _, _ = capture
    with pytest.raises(ValueError, match='capture.*(unit|scope)'):
        selected_identity(path, census, names)


def test_selected_capture_still_refuses_a_missing_requested_unit(capture, tmp_path):
    path, census, acts, hessians = capture
    identity = selected_identity(path, census, ['a', 'b'])
    writer = cc.CaptureWriter(tmp_path / 'incomplete-selected', census_path=path, identity=identity)
    writer.write(acts={'a': acts['a']}, hessians={'a': hessians['a']},
                 counts={'a': census['counts']['a']}, maxima={'a': census['max_abs']['a']})
    with pytest.raises(RuntimeError):
        writer.finish(model_load_contract=identity['model_load_contract'])


def test_reducing_implicit_full_capture_scope_is_not_a_selected_capture(capture, tmp_path):
    path, census, _, _ = capture
    partial = selected_identity(path, census, None)
    partial['units'].pop('b')
    with pytest.raises(RuntimeError):
        cc.CaptureWriter(tmp_path / 'unannounced-partial', census_path=path, identity=partial)
