"""The #204 Hessian-identity gate over a table joined from two reference files.

``joint_catalog_extension.attach_candidate_overlay`` (PQ #985) admits overlay
rows whose ``capture_sha256`` is the seal of a different
``hessian_capture.references.json`` than the panel's, provided both files bind
one canonical capture and census and commit equal per-unit H. The joined
GLM-5.3 table (``joint-allocation.pkl`` d490a96d) carries exactly that shape:
197,990 rows under the panel's seal and 36,288 overlay rows under another.
``assert_uniform_hessian_identity`` compared the seals and refused it before the
allocator solved anything (RobTand/prismaquant#1270). A differing seal is now
accepted only when every other part of the identity is uniform and each
secondary row's unit carries the same H content in both reference files.
"""
import copy
from importlib.metadata import version
import json
import pickle
import shutil

import pytest

from prismaquant.tessera_menu import assert_uniform_hessian_identity

PANEL_FMT = 'TESSERA_E4M3_K1_R1024'
ADDED_FMT = 'TESSERA_E2M1_K2_R896'
UNITS = ['model.layers.0.mlp.experts.0.down_proj', 'model.layers.0.mlp.experts.1.down_proj']
_EXTRA_DENSE = 'model.layers.0.mlp.shared_expert.down_proj'
KWARG = 'ldl,ldl_block,refit_gauss_seidel,refit_metric,refit_reach_floor'
TRIPLE = dict(text_sha256='a' * 64, fit_ids_sha256='b' * 64, fit_tokens=4096)


@pytest.fixture(scope='module')
def canonical_capture(tmp_path_factory):
    return _canonical_capture(tmp_path_factory.mktemp('joined-hessian'))


def _canonical_capture(root):
    import torch
    from prismaquant import tessera_calibration_cache as cc

    names = [*UNITS, _EXTRA_DENSE]
    model = root/'source'
    model.mkdir(parents=True)
    (model/'config.json').write_text('{}')
    (model/'model.safetensors').write_bytes(b'fixture')
    transformers = version('transformers')
    load = dict(schema='prismaquant.pretrained_initialization.v1',
                scope='checkpoint_missing_state', status='completed',
                transformers_version=transformers)
    counts = dict.fromkeys(names, 5)
    maxima = dict.fromkeys(names, 4.0)
    census = root/'census.json'
    census.write_text(json.dumps(dict(
        model=str(model), counts=counts, max_abs=maxima, layer_stride=1,
        unit_shapes={name: [3, 2] for name in names},
        anchor_groups={'u:'+name: [name] for name in names},
        model_load_contract=load, attention_implementation='eager',
        capture_runtime=dict(torch=torch.__version__, cuda=torch.version.cuda,
                             transformers=transformers))))
    calibration = dict(TRIPLE, model=str(model), seqlen=8, source='fixture')
    hessians = {name: torch.eye(2)*(3+i) for i, name in enumerate(names)}
    identity = cc.capture_identity(census, calibration=calibration, max_act_rows=2,
                                   model_load_contract=load, attention_implementation='eager')
    record = cc.publish_capture(root/'capture', census_path=census, identity=identity,
        acts={name: torch.ones(2, 2) for name in names}, hessians=hessians,
        counts=counts, maxima=maxima)
    return record, census, calibration, hessians, counts


def _workspace_hessian(root, canonical, units, *, census_copy=False, override=None):
    from prismaquant import tessera_calibration_cache as cc, tessera_campaign as tc

    record, census, calibration, hessians, counts = canonical
    root.mkdir()
    if census_copy:
        census = shutil.copyfile(census, root/'census.json')
    policy = dict(schema='tessera.hessian_reference_load.v1', max_metadata_bytes=1024**2,
                  max_file_bytes=1024**2, max_hessian_bytes=1024**2)
    path, _, digest = tc.write_export_inputs(root,
        hessians={**{name: hessians[name] for name in units}, **(override or {})},
        hessian_rows=counts, hessian_identity=calibration, static_scales={},
        static_scale_policy='fixture',
        hessian_reference=dict(canonical_capture=record, census_path=census, load_policy=policy))
    binding = cc.hessian_reference_binding(record['sha256'], cc.sha256(census))
    row = dict(TRIPLE, supplied=True, capture_sha256=digest, reference_binding=binding)
    return row, dict(row, capture_path=str(path))


def _joined(tmp_path, *, override=None, canonical=None):
    """A panel over every unit and an overlay over the routed units, from one capture."""
    shared = _canonical_capture(tmp_path/'canonical') if canonical is None else canonical
    panel_row, panel = _workspace_hessian(tmp_path/'panel', shared, [*UNITS, _EXTRA_DENSE])
    overlay_row, overlay = _workspace_hessian(tmp_path/'overlay', shared, UNITS, census_copy=True,
                                              override=override)
    assert panel_row['capture_sha256'] != overlay_row['capture_sha256']

    def row(identity):
        return {'hessian_identity': dict(copy.deepcopy(identity), kwarg=KWARG)}

    costs = {name: {PANEL_FMT: row(panel_row), ADDED_FMT: row(overlay_row)} for name in UNITS}
    costs[_EXTRA_DENSE] = {PANEL_FMT: row(panel_row)}
    references = {'primary': panel['capture_sha256'],
                  'captures': {panel['capture_sha256']: panel,
                               overlay['capture_sha256']: overlay}}
    return costs, references, panel, overlay


def test_two_captures_with_equal_unit_content_are_accepted(tmp_path, canonical_capture):
    from prismaquant.tessera_menu import project_hessian_identity
    costs, references, panel, overlay = _joined(tmp_path, canonical=canonical_capture)
    identity = assert_uniform_hessian_identity(costs, references=references)
    # Export binds the table's own capture; the overlay rows are named per row.
    assert identity['capture_sha256'] == panel['capture_sha256']
    assert identity['reference_binding'] == panel['reference_binding']
    assert identity['row_capture_sha256'] == {
        name: {ADDED_FMT: overlay['capture_sha256']} for name in UNITS}
    assert identity['captures'] == {panel['capture_sha256']: 3, overlay['capture_sha256']: 2}
    assert identity['stamped_rows'] == 5
    # Selection projects the row map onto the chosen units only.
    chosen = {UNITS[0]: ADDED_FMT, UNITS[1]: PANEL_FMT, _EXTRA_DENSE: PANEL_FMT, 'lm_head': 'BF16'}
    stamp = project_hessian_identity(identity, chosen)
    assert 'row_capture_sha256' not in stamp and 'captures' not in stamp
    assert stamp['unit_capture_sha256'] == {UNITS[0]: overlay['capture_sha256']}
    assert stamp['capture_sha256'] == panel['capture_sha256']


def test_two_captures_without_reference_files_are_refused(tmp_path, canonical_capture):
    costs, _references, _panel, overlay = _joined(tmp_path, canonical=canonical_capture)
    with pytest.raises(ValueError, match='mixes Hessian identities') as error:
        assert_uniform_hessian_identity(costs)
    assert 'no reference file' in str(error.value)
    references = copy.deepcopy(_references)
    del references['captures'][overlay['capture_sha256']]
    with pytest.raises(ValueError, match='no reference file'):
        assert_uniform_hessian_identity(costs, references=references)


def test_one_unit_with_different_content_is_refused_by_name(tmp_path, canonical_capture):
    import torch
    shared_h = torch.eye(2)*3  # UNITS[0]'s committed H in the canonical fixture
    costs, references, _panel, _overlay = _joined(
        tmp_path, override={UNITS[0]: shared_h*7}, canonical=canonical_capture)
    with pytest.raises(ValueError, match='Hessian content differs') as error:
        assert_uniform_hessian_identity(costs, references=references)
    assert f'{UNITS[0]}[{ADDED_FMT}]' in str(error.value)
    assert UNITS[1] not in str(error.value)


@pytest.mark.parametrize('change', ['triple', 'kwarg', 'reference_binding'])
def test_a_different_draw_kwarg_or_binding_is_still_refused(tmp_path, change, canonical_capture):
    costs, references, _panel, _overlay = _joined(tmp_path, canonical=canonical_capture)
    ident = costs[UNITS[0]][ADDED_FMT]['hessian_identity']
    if change == 'triple':
        ident['fit_ids_sha256'] = 'f'*64
    elif change == 'kwarg':
        ident['kwarg'] = 'ldl'
    else:
        ident['reference_binding'] = dict(ident['reference_binding'], census_sha256='0'*64)
    with pytest.raises(ValueError, match='mixes Hessian identities'):
        assert_uniform_hessian_identity(costs, references=references)


def test_a_secondary_unit_absent_from_the_primary_file_is_refused(tmp_path, canonical_capture):
    costs, references, _panel, overlay = _joined(tmp_path, canonical=canonical_capture)
    costs['model.layers.9.mlp.experts.0.down_proj'] = {
        ADDED_FMT: copy.deepcopy(costs[UNITS[0]][ADDED_FMT])}
    with pytest.raises(ValueError, match='commits no Hessian'):
        assert_uniform_hessian_identity(costs, references=references)


def test_a_single_capture_return_is_unchanged(tmp_path, canonical_capture):
    from prismaquant.tessera_menu import project_hessian_identity
    costs, references, _panel, _overlay = _joined(tmp_path, canonical=canonical_capture)
    for rows in costs.values():
        rows.pop(ADDED_FMT, None)
    plain = assert_uniform_hessian_identity(costs)
    assert assert_uniform_hessian_identity(costs, references=references) == plain
    assert 'row_capture_sha256' not in plain and 'captures' not in plain
    assert project_hessian_identity(plain, {UNITS[0]: PANEL_FMT}) == plain


def _bind(path, payload):
    import hashlib
    raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    path.write_bytes(raw)
    return {'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest()}


def test_references_resolve_through_the_bound_catalog_extension_chain(tmp_path, canonical_capture):
    """joint table -> catalog extension -> extended plan -> overlay catalog -> overlay cost."""
    from prismaquant.joint_catalog_extension import hessian_references
    _costs, _references, panel, overlay = _joined(tmp_path, canonical=canonical_capture)
    cost = _bind(tmp_path/'overlay-cost.pkl', pickle.dumps({'provenance': {'hessian': overlay}}))
    catalog = _bind(tmp_path/'catalog.json', {'cost': cost})
    plan = _bind(tmp_path/'plan.json', {'inputs': {'candidate_overlay': catalog}})
    extension = _bind(tmp_path/'extension.json', {'inputs': {'extended_plan': plan}})
    payload = {'provenance': {'hessian': panel, 'catalog_extension': extension}}
    resolved = hessian_references(payload)
    assert resolved['primary'] == panel['capture_sha256']
    assert resolved['captures'] == {panel['capture_sha256']: panel,
                                    overlay['capture_sha256']: overlay}
    # A table with no extension names only its own capture.
    assert hessian_references({'provenance': {'hessian': panel}})['captures'] == {
        panel['capture_sha256']: panel}
    # The chain is hash-bound: a rewritten overlay cost is refused, never read.
    (tmp_path/'overlay-cost.pkl').write_bytes(pickle.dumps({'provenance': {'hessian': panel}}))
    with pytest.raises(ValueError, match='owned bytes'):
        hessian_references(payload)


@pytest.mark.parametrize('change', [None, 'unselected', 'primary_value', 'not_hex'])
def test_export_binds_rebound_units_to_the_primary_reference(tmp_path, change, canonical_capture):
    """Export reads one reference file; the per-unit seal map must be well formed."""
    from prismaquant import tessera_export_lane as export
    _costs, _references, panel, overlay = _joined(tmp_path, canonical=canonical_capture)
    assignment = tmp_path / 'layer_config.json'
    payload = {name: dict(data_type='tessera', bits=4, tessera_format=PANEL_FMT) for name in UNITS}
    block = dict(TRIPLE, supplied=True, capture_sha256=panel['capture_sha256'],
                 reference_binding=panel['reference_binding'],
                 unit_capture_sha256={UNITS[0]: overlay['capture_sha256']})
    payload['__prismaquant__'] = {
        'tessera_hessian': block,
        'tessera_activation_static_scales': {
            'schema': export.PRICED_STATIC_SCALES_SCHEMA, 'units': {},
            'input_global_scale_policy': 'legacy_6_over_calibration_amax.v1',
        },
    }
    if change == 'unselected':
        block['unit_capture_sha256'][_EXTRA_DENSE] = overlay['capture_sha256']
    elif change == 'primary_value':
        block['unit_capture_sha256'][UNITS[0]] = panel['capture_sha256']
    elif change == 'not_hex':
        block['unit_capture_sha256'][UNITS[0]] = 'overlay'
    assignment.write_text(json.dumps(payload))
    if change is None:
        report = export.require_priced_export_inputs(assignment, hessian_path=panel['capture_path'])
        assert report['hessian_capture_sha256'] == panel['capture_sha256']
        assert report['hessian_unit_capture_sha256'] == {UNITS[0]: overlay['capture_sha256']}
        return
    expected = {'unselected': 'does not select', 'primary_value': "another capture's",
                'not_hex': "another capture's"}[change]
    with pytest.raises(export.TesseraExportLaneError, match=expected):
        export.require_priced_export_inputs(assignment, hessian_path=panel['capture_path'])


# Joined Hessian admission and live AURA readers preserve source identity (#1273).
@pytest.fixture(scope='module')
def joined(tmp_path_factory, canonical_capture):
    return _joined(tmp_path_factory.mktemp('joined-hessian'), canonical=canonical_capture)


def test_admission_accepts_two_content_equal_captures(joined):
    from prismaquant.joint_catalog_extension import admitted_hessian_capture_seals

    costs, references, panel, overlay = joined
    admitted = admitted_hessian_capture_seals(costs, references=references)
    # Only the mapped non-primary seal is admitted; panel rows pass against
    # the provenance by equality, so the primary needs no admission.
    assert admitted == frozenset({overlay["capture_sha256"]})
    assert panel["capture_sha256"] not in admitted


def test_admission_admits_nothing_on_a_single_seal_table(joined):
    from prismaquant.joint_catalog_extension import admitted_hessian_capture_seals

    costs, _references, _panel, _overlay = joined
    single = {name: {fmt: row for fmt, row in rows.items() if fmt != ADDED_FMT}
              for name, rows in costs.items()}
    assert admitted_hessian_capture_seals(single) == frozenset()


def test_admission_refuses_mixed_content(tmp_path, canonical_capture):
    import torch
    from prismaquant.joint_catalog_extension import admitted_hessian_capture_seals

    shared_h = torch.eye(2) * 3
    costs, references, _panel, _overlay = _joined(
        tmp_path, override={UNITS[0]: shared_h * 7}, canonical=canonical_capture)
    with pytest.raises(ValueError, match="mixes Hessian identities"):
        admitted_hessian_capture_seals(costs, references=references)


def test_aura_verifier_admits_overlay_seal(joined):
    from prismaquant.tessera_joint_aura import _verify_measured_hessian_identity as verify

    costs, references, panel, _overlay = joined
    from prismaquant.joint_catalog_extension import admitted_hessian_capture_seals

    name = UNITS[0]
    admitted = admitted_hessian_capture_seals(
        {name: costs[name]}, references=references)
    row = {"hessian_identity": dict(costs[name][ADDED_FMT]["hessian_identity"],
                                    applied=False)}  # anchor carries False
    anchor = {"hessian_applied": False}
    provenance = dict(panel, capture_sha256=panel["capture_sha256"])
    verify(name, row, anchor, provenance, admitted)


def test_aura_verifier_refuses_mixed_content_with_original_text(tmp_path, canonical_capture):
    import torch

    from prismaquant.tessera_joint_aura import _verify_measured_hessian_identity as verify
    shared_h = torch.eye(2) * 3
    costs, references, panel, _overlay = _joined(
        tmp_path, override={UNITS[0]: shared_h * 7}, canonical=canonical_capture)
    name = UNITS[0]
    row = {"hessian_identity": dict(costs[name][ADDED_FMT]["hessian_identity"],
                                    applied=False)}  # anchor carries False
    anchor = {"hessian_applied": False}
    provenance = dict(panel, capture_sha256=panel["capture_sha256"])
    with pytest.raises(ValueError, match=r"measured H capture_sha256"):
        verify(name, row, anchor, provenance, frozenset())


def test_aura_verifier_refuses_single_seal_mismatch_with_original_text():
    from prismaquant.tessera_joint_aura import _verify_measured_hessian_identity as verify

    row = {"hessian_identity": {
        "applied": False, "supplied": True, "capture_sha256": "0" * 64,
        "text_sha256": "1" * 64, "fit_ids_sha256": "2" * 64, "fit_tokens": 8}}
    provenance = {"supplied": True, "capture_sha256": "f" * 64,
                  "text_sha256": "1" * 64, "fit_ids_sha256": "2" * 64,
                  "fit_tokens": 8}
    with pytest.raises(ValueError, match=r"measured H capture_sha256"):
        verify("u", row, {"hessian_applied": False}, provenance, frozenset())


def _workspaces(tmp_path, units, *, override=None):
    from tests.test_joint_catalog_extension import (
        _canonical_capture,
        _workspace_hessian,
    )

    shared = _canonical_capture(tmp_path / "canonical", units)
    panel_row, panel = _workspace_hessian(tmp_path / "panel", shared, units)
    overlay_row, overlay = _workspace_hessian(
        tmp_path / "overlay", shared, units[1:], census_copy=True,
        override=override)
    assert panel_row["capture_sha256"] != overlay_row["capture_sha256"]
    cost = _bind(tmp_path / "overlay-cost.pkl",
                 pickle.dumps({"provenance": {"hessian": overlay}}))
    catalog = _bind(tmp_path / "catalog.json", {"cost": cost})
    plan = _bind(tmp_path / "plan.json", {"inputs": {"candidate_overlay": catalog}})
    extension = _bind(tmp_path / "extension.json",
                      {"inputs": {"extended_plan": plan}})
    return panel_row, panel, overlay_row, overlay, extension


def test_aura_accepts_joined_table_end_to_end(tmp_path):
    from prismaquant import tessera_joint_aura as bridge
    from tests.test_tessera_joint_aura import bind, fixture

    config, names, fmt, _payload, _states = fixture(tmp_path)
    panel_row, panel, overlay_row, overlay, extension = _workspaces(
        tmp_path, names)
    cost_path = tmp_path / "merged" / "cost.pkl"
    data = pickle.loads(cost_path.read_bytes())
    data["costs"][names[0]][fmt]["hessian_identity"] = dict(
        panel_row, applied=False)
    data["costs"][names[1]][fmt]["hessian_identity"] = dict(
        overlay_row, applied=False)
    data["provenance"]["hessian"] = dict(panel)  # with capture_path: references open it
    data["provenance"]["catalog_extension"] = extension
    cost_path.write_bytes(pickle.dumps(data))
    config["merged_cost"] = bind(cost_path)
    out = bridge.load_measured_anchor_input(config, verify_payloads=False)
    assert sorted(out.formats_by_qname) == sorted(names)


def test_aura_refuses_mixed_content_end_to_end_with_original_text(tmp_path):
    import torch

    from prismaquant import tessera_joint_aura as bridge
    from tests.test_tessera_joint_aura import bind, fixture

    config, names, fmt, _payload, _states = fixture(tmp_path)
    shared_h = torch.eye(2) * 3
    panel_row, panel, overlay_row, overlay, extension = _workspaces(
        tmp_path, names, override={names[1]: shared_h * 7})
    cost_path = tmp_path / "merged" / "cost.pkl"
    data = pickle.loads(cost_path.read_bytes())
    data["costs"][names[0]][fmt]["hessian_identity"] = dict(
        panel_row, applied=False)
    data["costs"][names[1]][fmt]["hessian_identity"] = dict(
        overlay_row, applied=False)
    data["provenance"]["hessian"] = dict(panel)  # with capture_path: references open it
    data["provenance"]["catalog_extension"] = extension
    cost_path.write_bytes(pickle.dumps(data))
    config["merged_cost"] = bind(cost_path)
    with pytest.raises(Exception, match=r"measured H capture_sha256"):
        bridge.load_measured_anchor_input(config, verify_payloads=False)
