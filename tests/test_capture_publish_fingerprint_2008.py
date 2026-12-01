"""PQ #2008: direct publication must retain the serialized entry's stat fence.

This is an explicit capture operation, not immutable-provider qualification.
Only metadata-observable drift is exercised; no same-signature byte-tamper or
atomic multi-file snapshot guarantee is asserted.
"""
from importlib.metadata import version
import json
import os
from pathlib import Path

import pytest
import torch

from prismaquant import tessera_calibration_cache as cc
from prismaquant.file_identity import file_stat_signature


def test_publish_refuses_drift_between_entry_write_and_seal(tmp_path, monkeypatch):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'config.json').write_text('{}')
    (source / 'model.safetensors').write_bytes(b'bounded source fixture')
    transformers = version('transformers')
    load = dict(schema='prismaquant.pretrained_initialization.v1',
                scope='checkpoint_missing_state', status='completed',
                transformers_version=transformers)
    census = dict(model=str(source), counts={'a': 5, 'b': 7}, max_abs={'a': 4., 'b': 8.},
                  unit_shapes={'a': [3, 2], 'b': [3, 2]}, layer_stride=1,
                  anchor_groups={'u:a': ['a'], 'u:b': ['b']}, model_load_contract=load,
                  attention_implementation='eager',
                  capture_runtime=dict(torch=torch.__version__, cuda=torch.version.cuda,
                                       transformers=transformers))
    census_path = tmp_path / 'census.json'
    census_path.write_text(json.dumps(census))
    identity = cc.capture_identity(census_path, calibration={'fit_ids_sha256': 'draw'},
                                   max_act_rows=2, model_load_contract=load,
                                   attention_implementation='eager')
    acts = {'a': torch.tensor([[1., 2.], [3., 4.]]), 'b': torch.ones(2, 2)}
    hessians = {'a': torch.eye(2) * 13, 'b': torch.eye(2) * 25}

    root = (tmp_path / 'direct-publish').resolve()
    reads = []
    original_hash, original_load = cc.sha256, torch.load

    def hash_spy(path, **kwargs):
        if root in Path(path).resolve().parents:
            reads.append(('sha256', Path(path).name))
        return original_hash(path, **kwargs)

    def load_spy(path, *args, **kwargs):
        if isinstance(path, (str, os.PathLike)) and root in Path(path).resolve().parents:
            reads.append(('load', Path(path).name))
        return original_load(path, *args, **kwargs)

    monkeypatch.setattr(cc, 'sha256', hash_spy)
    monkeypatch.setattr(torch, 'load', load_spy)
    original_write = cc._write_capture_entry
    changed = []

    def write_then_drift(*args, **kwargs):
        # Use the real serializer/digest/fingerprint owner. Deterministically
        # change metadata at its handoff to the publisher, after the write-time
        # fingerprint exists but before the publisher can seal this entry.
        path, record, fingerprint = original_write(*args, **kwargs)
        if not changed:
            before = path.stat()
            os.utime(path, ns=(before.st_atime_ns,
                               before.st_mtime_ns + 1_000_000_000))
            assert file_stat_signature(path.stat()) != file_stat_signature(before)
            changed.append(path)
        return path, record, fingerprint

    monkeypatch.setattr(cc, '_write_capture_entry', write_then_drift)
    with pytest.raises(RuntimeError, match='changed since its writer'):
        cc.publish_capture(root, census_path=census_path, identity=identity,
                           acts=acts, hessians=hessians,
                           counts=census['counts'], maxima=census['max_abs'])

    assert changed
    assert reads == []  # Refuse by stat fence, not a payload hash/load reread.
    assert not (Path(root) / 'capture_manifest.json').exists()
