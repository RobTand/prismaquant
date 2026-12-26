"""Extracted fixtures from tests/test_joint_qualification_windows.py (auto-split to avoid test-to-test imports)."""

from contextlib import contextmanager
from dataclasses import asdict
import hashlib
from types import SimpleNamespace
import weakref
import torch
from prismaquant import tessera_joint_aura as bridge


def policy(**changes):
    return dict(schema='prismaquant.joint_anchor_qualification.v1',
                max_capture_resident_bytes=128, max_load_buffer_bytes=10000,
                workspace_reserve_bytes=10000, **changes)


def fixture(tmp_path, monkeypatch, *, fail_cell=False, fail_unit=None,
            layer_of=(0, 0)):
    """A two-unit joint preparation.

    ``layer_of`` says which layer each unit belongs to, in unit order, so a
    case can put a fully-qualified unit in an earlier layer than one still to
    qualify. The default keeps both units in layer 0, which is what the
    single-layer cases below hold.
    """
    from prismaquant import tessera_calibration_cache as cc, tessera_campaign_identity as tc
    from prismaquant import tessera_hessian as th, joint_aura
    from prismaquant.tessera_campaign_table import CampaignAnchor
    names = [f'model.layers.{layer}.{suffix}'
             for layer, suffix in zip(layer_of, ('a', 'b'))]
    assert len(names) == len(set(names)), 'layer_of must name two distinct units'
    formats = ['TESSERA_E4M3_K1_R1024', 'TESSERA_E4M3_K1_R768']
    modules = {name: torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16) for name in names}
    cells = {}
    for name in names:
        for fmt in formats:
            path = tmp_path / (name + fmt + '.pt')
            torch.save(modules[name].weight.detach(), path)
            wire = tmp_path / (name + fmt + '.wire')
            blob = (name + fmt).encode()
            wire.write_bytes(blob)
            cells[name, fmt] = dict(render=str(path), render_origin='encoded',
                                    wire=str(wire), record={'blob_bytes': len(blob),
                                    'blob_sha256': hashlib.sha256(blob).hexdigest()},
                                    anchor=asdict(CampaignAnchor(
                                        qname=name, family='TESSERA_E4M3_K1',
                                        format_name=fmt, body_rate_q256=int(fmt.rsplit('R', 1)[1]),
                                        dloss=0.0, dloss_stderr=0.0, memory_bytes=32,
                                        bits_per_param=16.0, activation_contract='fp8_per_token_dynamic',
                                        activation_quantized=True, wire_bytes=len(blob), seconds=0.0,
                                        hessian_applied=True)))
    capture_path = tmp_path / 'capture.json'
    capture_path.write_text('{}')
    capture = dict(path=str(capture_path), sha256=hashlib.sha256(capture_path.read_bytes()).hexdigest())
    from prismaquant.perturbed_x_cache import activation_cache_filename
    capture_entries = {}
    (tmp_path / 'inputs').mkdir()
    for name in names:
        filename = activation_cache_filename(name)
        entry = tmp_path / 'inputs' / filename
        entry.write_bytes(('canonical-X-and-H:' + name).encode())
        capture_entries[name] = {'path': 'inputs/' + filename,
                                 'sha256': hashlib.sha256(entry.read_bytes()).hexdigest()}
    expected = dict(max_act_rows=4, calibration={'draw': 'same'}, units=names)
    data = SimpleNamespace(payload={'provenance': {'calibration_cache': capture,
             'hessian': {'calibration_identity': expected['calibration']}}},
        inputs={'census': {'path': 'census'}}, census={'model_load_contract': {},
            'attention_implementation': 'eager', 'unit_shapes': {name: [4, 4] for name in names},
            'counts': {name: 4 for name in names}},
        manifest={'identity': {'calibration': expected['calibration']},
                  'identity_sha256': 'j' * 64},
        cells=cells, formats_by_qname={name: formats for name in names})
    events, live, observed = [], [], []
    context = SimpleNamespace(schedule_prefetch=lambda depth: None,
        install=lambda layer, **kw: events.append(('install', layer)),
        unload=lambda layer: events.append(('unload', layer)),
        settle_prefetched_layers=lambda indices: events.append(('settled', tuple(indices))))
    runner = SimpleNamespace(model=torch.nn.Module(), context=context,
        num_layers=max(layer_of) + 1, prefetch_lookahead=1,
        source_layers=tuple(range(max(layer_of) + 1)),
        require_prefetched_residency=True, profile=object(), device='cpu',
        layer_index_for_qname=lambda name: layer_of[names.index(name)])
    monkeypatch.setattr(bridge, '_bound', lambda record, label: tmp_path / 'capture.json')
    monkeypatch.setattr(cc, 'require_capture_contract', lambda *args, **kw:
                        {'identity': expected, 'entries': capture_entries})
    monkeypatch.setattr(cc, 'open_capture_metadata', lambda *args, **kw: object())
    monkeypatch.setattr(cc, 'capture_identity', lambda *args, **kw: expected)
    monkeypatch.setattr(bridge, 'calibrated_maxima', lambda *args: ({}, {}))
    monkeypatch.setattr(bridge, '_live_targets', lambda *args: modules)
    def prefetch(*args, names, release_file_pages=False, **kwargs):
        assert len(names) == 1 and release_file_pages
        assert all(ref() is None for ref in live), 'previous unit capture still owned'
        name, = names
        x, h = torch.ones(4, 4), torch.eye(4)
        live.extend((weakref.ref(x), weakref.ref(h)))
        events.append(('capture', name))
        return ({name: x}, {name: h}, {}, {}), {}
    monkeypatch.setattr(cc, 'prefetch_capture', prefetch)
    monkeypatch.setattr(th, 'activation_source', lambda h, identity: SimpleNamespace(hessians=h))
    @contextmanager
    def bound(anchors, **kwargs):
        observed.append(('bind', tuple(anchor.format_name for anchor in anchors)))
        yield object()
    monkeypatch.setattr(tc, 'bind_checkpoint_unit_identity', bound)
    monkeypatch.setattr(joint_aura, 'activation_identity', lambda *args: {'input_global_scale': None})
    def verify(cell, source, rendered, **kwargs):
        assert torch.equal(source, rendered)
        assert kwargs['calibration_source'].hessians
        observed.append(('verify', cell['anchor']['qname'], cell['anchor']['format_name']))
        if fail_cell or cell['anchor']['qname'] == fail_unit:
            raise RuntimeError('intentional verification failure')
        return {'source_weight': {'sha256': 's' * 64},
                'rendered_weight': {'sha256': 'r' * 64},
                'encoding_identity_sha256': 'e' * 64,
                'render_file_sha256': cell['render_file_sha256'],
                'wire_sha256': cell['record']['blob_sha256'],
                'render_origin': cell['render_origin'],
                'render_comparison':
                    bridge.RENDER_COMPARISON_BY_ORIGIN[cell['render_origin']]}
    monkeypatch.setattr(bridge, 'verify_anchor_render', verify)
    return runner, data, capture, events, live, observed
