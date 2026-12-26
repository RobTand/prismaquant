"""Shared synthetic plan and phase-record fixtures for quality prefill record tests."""
import hashlib
import json

from prismaquant import quality_prefill_contract as scientific
from prismaquant import quality_prefill_records as prefill

EVIDENCE = b'synthetic test evidence, not a scientific measurement'
EVIDENCE_SHA256 = hashlib.sha256(EVIDENCE).hexdigest()


def payload():
    return dict(schema=scientific.TASK_PAYLOAD_SCHEMA, serving_unit='layer.0/up+gate',
                members=['layer.0/up', 'layer.0/gate'], family='e4m3', rate=832,
                context_id='prefill-2048', currency=scientific.JOINT_CURRENCY)


def resolved_manifest():
    """Build a complete synthetic plan for the Flux tests."""
    a, b, c, commit = 'a' * 64, 'b' * 64, 'c' * 64, 'd' * 40

    def ref(name, digest=a):
        return dict(path=f'/mnt/shared/qp/{name}.json', sha256=digest)

    def refs(*names):
        return {name: ref(name) for name in names}

    return dict(
        schema=scientific.MANIFEST_SCHEMA, experiment_id='glm53-quality-prefill-01',
        source=dict(model_content_sha256=a, config_sha256=b, tokenizer_sha256=c,
                    profile='glm53_flash', tensor_map_sha256=a, source_closure_sha256=b,
                    dependency_commits=[dict(name='prismaquant', commit=commit)]),
        producer_reader=dict(producer_commit=commit, producer_source_sha256=a, reader_pin=ref('reader-pin'),
                             packaged_contract_sha256=b, recipe_resolver_version='v1.2'),
        data=dict(calibration_id='glm-canonical-512x512', calibration_content_sha256=a,
                  capture_sha256=b, census_sha256=c, hessian_sha256=a,
                  source_execution_selectors=ref('selectors'),
                  development_dataset=ref('dev', b), confirmation_dataset=ref('confirm', c)),
        population=refs('inventory', 'eligibility_ledger', 'pilot_roster', 'confirmation_roster',
                        'prior_exposure_ledger'),
        menu=refs('legal_roster', 'recipe_partitions', 'activation_route_map', 'immutable_region_roster',
                  'control_assignments'),
        screen=dict(**refs('aqua_settings', 'transfer_forms', 'audit_draws'),
                    coverage_quotas=dict.fromkeys(scientific.COVERAGE_TYPES, 0),
                    uncertainty_rule=dict(name='bootstrap', version='v1'),
                    refinement_policy=dict(name='declared_rounds', version='v1', max_rounds=1)),
        quality=dict(joint_probe_count=8, joint_probe_seed=0, probe_identity_sha256=a,
                     calibration_normalization='global_token_count', execution_microbatch=1,
                     arithmetic='fp32', cache_settings=ref('cache'), source_residency='resident'),
        runtime=dict(gpu_identity=dict(name='NVIDIA GB10', uuid='GPU-0000', compute_capability=[12, 1]),
                     image_digest='sha256:' + a, library_manifest_sha256=b, numerical_policy='fp32_reference',
                     workload_manifests=[dict(workload_id='prefill-2048', prompt_tokens=2048,
                         batch_size=1, concurrency=1, tensor_parallel=1, graph_mode='eager',
                         chunked_prefill=False, manifest_sha256=a)],
                     timing_policy=dict(warmup_iterations=3, measured_iterations=10, clock='cuda_event'),
                     resource_policy=dict(partition_producer='pq420_producer',
                         independent_recomputation='pq420_consumer', energy_attribution='netdata_plus_nvml')),
        allocation=dict(byte_budgets=[100_000_000_000], prefill_budget_sweep=[2048, 32768],
                        device_constraints=ref('device'), solver_limits=dict(max_seconds=600, max_states=1000000),
                        tie_policy='lowest_bytes'),
        validation=dict(**refs('baselines', 'quality_thresholds', 'performance_thresholds'),
                        development_selection_rule=dict(name='empirical_knee', version='v1'),
                        confirmation_protocol=dict(name='untouched_confirmation', version='v1')),
        execution=dict(phases={spec.phase: dict(
            task_roster=dict(**ref('roster-' + spec.phase), bytes=1),
            dependencies=list(spec.dependencies), work_limit=1, cost_limit=1) for spec in scientific.PHASE_DAG},
            setup_cost_reference=ref('setup-cost'),
            native_policy=dict(dispatch='explicit-roster-v1', progress='local-log-v1'),
            retry_policy=dict(max_attempts=2), withdrawal_policy='release_after_cleanup'))


def work_estimates(value, evidence_path):
    binding = dict(path=str(evidence_path), bytes=len(EVIDENCE), sha256=EVIDENCE_SHA256)
    entry = dict(command_sha256=scientific.canonical_sha256(value['command']),
                 runtime_sha256=scientific.canonical_sha256(value['runtime']), children=[])
    tasks = {t['task_id']: t for t in value['tasks']}
    for child in value['children']:
        entry['children'].append(dict(child_id=child['child_id'],
            resources_sha256=scientific.canonical_sha256(child['resources']),
            setup_seconds=0.25, setup_evidence=binding.copy(), tasks=[dict(
                task_id=task, payload_sha256=scientific.canonical_sha256(tasks[task]['payload']),
                estimated_seconds=0.5, estimate_evidence=binding.copy())
                for task in child['task_ids']]))
    return dict(schema=scientific.WORK_ESTIMATES_SCHEMA, phases={value['phase_id']: entry})


def roster(size=3, *, width=2, phase='phase/A'):
    content = {'bytes': 1, 'sha256': hashlib.sha256(b'x').hexdigest()}
    runtime = dict(schema='prismaquant.flux_result_runtime.v5',
        python=dict(path='/runtime/python', **content, version='fixture',
                    implementation='cpython', cache_tag='fixture', flags=[1]),
        dependencies={}, stdlib={'/runtime/stdlib': ['os.py']},
        imports={'sys': dict(origin='built-in', locations=[], loader='fixture', cached=None)},
        libraries=['/runtime/lib.so'], files={name: dict(content) for name in
        ['/runtime/python', '/runtime/stdlib/os.py', '/runtime/lib.so']})
    tasks = [dict(task_id=f'task/{i}', output_id=f'out/{i}', payload=payload())
             for i in range(size)]
    return dict(schema=prefill.ROSTER_SCHEMA, phase_id=phase,
        plan_context_sha256='a' * 64,
        command=dict(interpreter='/runtime/python', module='experiments.producer'),
        runtime=runtime,
        inputs={'calibration': dict(path='/inputs/calibration', bytes=3,
                                   sha256=hashlib.sha256(b'abc').hexdigest())},
        tasks=tasks, children=[dict(child_id=f'child/{i}',
            task_ids=[t['task_id'] for t in tasks[i:i + width]],
            resources=dict(cores=1, memory_gib=2, gpus=0, walltime_s=60, placement='portable'),
            staged_input=None) for i in range(0, size, width)])


def admission_fixture(tmp_path, *, size=3, width=2):
    phase = scientific.PHASE_DAG[0].phase
    value = roster(size, width=width, phase=phase)
    evidence_path = tmp_path / 'synthetic-timing-evidence.txt'
    evidence_path.write_bytes(EVIDENCE)
    estimates = work_estimates(value, evidence_path)
    manifest = resolved_manifest()
    manifest['execution']['phases'][phase].update(work_limit=size, cost_limit=2)
    estimates_path = tmp_path / 'work-estimates.json'
    def publish_estimates():
        raw = json.dumps(estimates, allow_nan=False).encode()
        estimates_path.write_bytes(raw)
        manifest['execution']['setup_cost_reference'] = dict(path=str(estimates_path),
            sha256=hashlib.sha256(raw).hexdigest())
    publish_estimates()
    return manifest, phase, value, estimates, publish_estimates


def measurement(task=None):
    return dict(schema=scientific.MEASUREMENT_SCHEMA, payload=task or payload(),
                units='dloss', measurement_status='measured', value=0.125,
                artifacts=[dict(path='/owned/value.json', bytes=2,
                                sha256=hashlib.sha256(b'42').hexdigest())])


def freeze_plan(tmp_path, manifest, value):
    value['plan_context_sha256'] = prefill._plan_context_sha256(manifest)
    roster_binding = prefill.write_phase_roster(value, tmp_path / 'roster.json')
    manifest['execution']['phases'][value['phase_id']]['task_roster'] = roster_binding
    manifest = scientific.freeze_manifest(manifest)
    manifest_binding = prefill._publish_document(manifest, tmp_path / 'manifest.json', 16 << 20)
    return manifest, manifest_binding, roster_binding


def envelope_fixture(tmp_path, *, staged=None):
    manifest, phase, value, _, _ = admission_fixture(tmp_path)
    value['children'][0]['staged_input'] = staged
    manifest, manifest_binding, roster_binding = freeze_plan(tmp_path, manifest, value)
    envelope = dict(schema=prefill.ENVELOPE_SCHEMA, phase_id=phase,
        plan_identity_sha256=manifest['identity_sha256'], manifest=manifest_binding,
        roster=roster_binding, child_id='child/0', tasks=value['tasks'][:2],
        phase_record_dir=str(tmp_path),
        result_path=str(tmp_path / 'results.json'))
    return manifest, value, envelope


def phase_records_fixture(tmp_path, *, staged=None):
    manifest, roster_value, original = envelope_fixture(tmp_path, staged=staged)
    root = tmp_path / 'phase'
    root.mkdir()
    children = []
    for index, (child, tasks) in enumerate(zip(roster_value['children'],
                                             [roster_value['tasks'][:2], roster_value['tasks'][2:]])):
        envelope = dict(original, phase_record_dir=str(root), child_id=child['child_id'],
                        tasks=tasks, result_path=str(root / f'results-{index:04d}.json'))
        binding = prefill._publish_document(envelope, root / f'envelope-{index:04d}.json', 1 << 20)
        children.append(dict(child_id=child['child_id'], task_ids=child['task_ids'],
                             envelope=binding, record_dir=str(root / f'native-{index:04d}')))
    submission = dict(schema=prefill.SUBMISSION_SCHEMA, phase_id=original['phase_id'],
        plan_identity_sha256=manifest['identity_sha256'], roster_sha256=original['roster']['sha256'],
        afterok=[], children=children)
    filename = root / 'submission.json'
    filename.write_bytes(scientific.canonical_json_bytes(submission) + b'\n')
    return original['manifest'], original['phase_id'], root, submission
