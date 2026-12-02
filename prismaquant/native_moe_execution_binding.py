"""Whole packed MoE execution receipts before final distortion rows exist."""
import copy
from .joint_aura import require_native_source_execution
from prismaquant.joint_aura_rows import joint_identity_sha256

from .native_panel_binding import (
    MOE_EXECUTION_PANEL_SCHEMA as RAW_PANEL_SCHEMA, member_execution_identity,
)






def freeze_execution_panel(inputs,preflight,*,source_sha256):
    from . import native_moe_panel as owner
    from .native_execution_contract import require_panel_match,require_panel_digest,operator_route_identity
    require_panel_digest(source_sha256,'source model')
    if inputs.get('schema')!=owner.INPUT_SCHEMA or preflight.get('schema')!='tessera.native_moe_preflight.v1':
        raise ValueError('whole MoE execution requires prepared inputs and native preflight')
    if preflight.get('status')!='untimed_preparation':
        raise ValueError('whole MoE preflight must precede timing')
    members=owner._member_roster(inputs['unit'],inputs['members'],inputs['shape'])
    owner._calibration_and_capture(inputs['calibration'],inputs['routing_capture'],
        unit=inputs['unit'],shape=inputs['shape'],routing=inputs['routing'])
    require_panel_match(inputs['routing_capture_sha256'],joint_identity_sha256(inputs['routing_capture']),'routing capture')
    from .native_execution_contract import require_reference_quantizer
    reference=require_reference_quantizer(inputs,members[0]['activation'])
    operator=preflight['operator']
    require_panel_match(operator['members'],[owner._native_member_identity(m) for m in members],'native members')
    for key in ('shape','routing','profile_role_order','routing_capture_sha256','serving_config_sha256'):
        require_panel_match(operator[key],inputs[key],'native '+key)
    for key in ('native_tensors','scheme','config'):
        require_panel_match((operator if key=='config' else preflight)[key+'_sha256'],joint_identity_sha256(operator[key]),key+' digest')
    require_panel_match(preflight['runtime_sha256'],joint_identity_sha256(preflight['runtime']),'runtime digest')
    require_panel_match(preflight['runtime']['image'],inputs['runtime_image'],'runtime image')
    require_panel_match(preflight['runtime']['execution'],inputs['execution'],'runtime execution')
    owner._workspace_identity(preflight['workspace'])
    require_panel_match(preflight['workspace_sha256'],joint_identity_sha256(preflight['workspace']),'workspace digest')
    route=operator['declared_route'];owner.validate_compact_native_route(inputs,route)
    execution=require_native_source_execution(inputs['routing_capture'].get('source_execution'),unit=inputs['unit'])
    phases={}
    for phase in owner.PHASES:
        expected=inputs['phases'][phase]
        owner._transport_identity(expected)
        require_panel_match(operator['phases'][phase]['transport'],expected['transport'],phase+' transport')
        for key in ('input','topk_ids','topk_weights'):
            require_panel_match(expected[key],inputs['routing_capture']['phases'][phase][key],phase+' capture '+key)
        phases[phase]={**expected,'expected_route':route}
    binding={'member_formats':{m['unit']:m['format'] for m in members},
        'member_execution_identity_sha256':{m['unit']:joint_identity_sha256(member_execution_identity(m)) for m in members},
        'member_shapes':{m['unit']:owner.rank_local_member_shape(inputs['shape'],m['role']) for m in members},
        'operator_route':operator_route_identity(route)}
    return copy.deepcopy({'schema':RAW_PANEL_SCHEMA, **({'source_acquisition':inputs['source_acquisition']} if 'source_acquisition' in inputs else {}),**({'reference_served_quantizer':reference} if reference is not None else {}),'unit':inputs['unit'],'format':inputs['format'],
        'shape':inputs['shape'],'members':members,'profile_role_order':inputs['profile_role_order'],
        'routing':inputs['routing'],'routing_capture_sha256':inputs['routing_capture_sha256'],
        'source_sha256':source_sha256,'calibration_sha256':inputs['calibration']['calibration_sha256'],
        'source_execution':execution,'source_execution_qualification_sha256':None,'probe_scope':None,
        'runtime_binding':binding,'execution':inputs['execution'],'runtime':preflight['runtime'],
        'native_tensors_sha256':preflight['native_tensors_sha256'],'scheme_sha256':preflight['scheme_sha256'],
        'config_sha256':operator['config_sha256'],'serving_config_sha256':inputs['serving_config_sha256'],
        'workspace':preflight['workspace'],'workspace_sha256':preflight['workspace_sha256'],
        'numerics':inputs['numerics'],'phases':phases})
