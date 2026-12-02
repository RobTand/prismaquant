"""The cutover's required checks join their own remote, hosted and graph outcomes."""
import json
import os
from pathlib import Path
import subprocess

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def required_gate_steps():
    jobs = yaml.safe_load((ROOT / '.github/workflows/gate.yml').read_text())['jobs']
    return [next(step for step in jobs['gate']['steps']
                 if step.get('name') == 'Require complete cutover evidence')]


@pytest.mark.parametrize('trusted,remote_result,remote_verdict,passes', [
    ('true', 'success', 'pass', True),
    ('true', 'success', 'skipped', True),
    ('true', 'success', 'fail', False),
    ('true', 'success', '', False),
    ('true', 'failure', 'pass', False),
    ('true', 'cancelled', 'pass', False),
    ('true', 'skipped', '', False),
    ('true', '', '', False),
    ('false', 'skipped', '', True),
    ('false', 'failure', '', False),
    ('false', 'success', 'pass', False),
])
def test_required_checks_accept_only_the_expected_remote_or_fork_verdict(
        tmp_path, trusted, remote_result, remote_verdict, passes):
    for step in required_gate_steps():
        result = subprocess.run(['bash', '-e', '-o', 'pipefail', '-c', step['run']],
            cwd=tmp_path, capture_output=True, text=True, env={
                'PATH': os.defpath, 'TRUSTED': trusted,
                'REMOTE_RESULT': remote_result, 'REMOTE_VERDICT': remote_verdict,
                'HOSTED_RESULT': 'success', 'HOSTED_VERDICT': 'pass',
                'GRAPH_RESULT': 'success', 'GRAPH_VERDICT': 'pass'})
        assert (result.returncode == 0) is passes, result.stdout + result.stderr


@pytest.mark.parametrize('changed,value', [
    ('HOSTED_RESULT', 'failure'), ('HOSTED_RESULT', 'cancelled'),
    ('HOSTED_RESULT', 'skipped'), ('HOSTED_RESULT', ''),
    ('HOSTED_VERDICT', 'fail'), ('HOSTED_VERDICT', ''),
    ('GRAPH_RESULT', 'failure'), ('GRAPH_RESULT', 'skipped'),
    ('GRAPH_RESULT', ''), ('GRAPH_VERDICT', 'fail'), ('GRAPH_VERDICT', ''),
    ('TRUSTED', ''), ('TRUSTED', 'unexpected'),
])
def test_required_checks_refuse_missing_or_failed_sibling_evidence(tmp_path, changed, value):
    environment = {'PATH': os.defpath, 'TRUSTED': 'true',
                   'REMOTE_RESULT': 'success', 'REMOTE_VERDICT': 'pass',
                   'HOSTED_RESULT': 'success', 'HOSTED_VERDICT': 'pass',
                   'GRAPH_RESULT': 'success', 'GRAPH_VERDICT': 'pass'}
    environment[changed] = value
    for step in required_gate_steps():
        result = subprocess.run(['bash', '-e', '-o', 'pipefail', '-c', step['run']],
            cwd=tmp_path, capture_output=True, text=True, env=environment)
        assert result.returncode != 0, result.stdout + result.stderr


def test_shared_hosted_lane_is_used_by_pr_and_both_postmerge_architectures():
    gate = yaml.safe_load((ROOT / '.github/workflows/gate.yml').read_text())
    ci = yaml.safe_load((ROOT / '.github/workflows/ci.yml').read_text())
    hosted = './.github/workflows/bazel-hosted.yml'
    pr = [job for job in gate['jobs'].values() if job.get('uses') == hosted]
    main = [job for job in ci['jobs'].values() if job.get('uses') == hosted]
    assert len(pr) == 1 and pr[0]['with']['architecture'] == 'amd64'
    assert {job['with']['architecture'] for job in main} == {'amd64', 'arm64'}
    assert all(job['with']['mode'] == 'main' for job in main)
    assert all(job['with']['mode'] == 'pr' for job in pr)


def cancel_workflow():
    path = ROOT / '.github/workflows/cancel-closed-gate.yml'
    assert path.is_file(), 'Missing cancel-closed-gate.yml workflow'
    return yaml.safe_load(path.read_text())


def test_closed_pr_cancellation_has_only_same_repo_access():
    workflow = cancel_workflow()
    assert workflow['on'] == {'pull_request': {'types': ['closed']}}
    assert workflow['permissions'] == {'actions': 'write'}
    assert set(workflow['jobs']) == {'cancel'}
    job = workflow['jobs']['cancel']
    assert set(job) == {'if', 'runs-on', 'timeout-minutes', 'steps'}
    assert job['if'] == 'github.event.pull_request.head.repo.full_name == github.repository'
    assert job['runs-on'] == 'ubuntu-24.04'
    assert job['timeout-minutes'] == 5
    step, = job['steps']
    assert set(step) == {'name', 'env', 'shell', 'run'}
    assert step['env'] == {
        'GH_TOKEN': '${{ github.token }}',
        'HEAD_BRANCH': '${{ github.event.pull_request.head.ref }}',
        'HEAD_SHA': '${{ github.event.pull_request.head.sha }}',
        'PR_NUMBER': '${{ github.event.pull_request.number }}',
        'CLOSED_AT': '${{ github.event.pull_request.closed_at }}',
    }
    assert step['shell'] == 'python'
    assert '${{' not in step['run']


@pytest.mark.parametrize('first_cancel_status', [409, 403])
def test_closed_pr_cancellation_selects_its_active_runs(monkeypatch, first_cancel_status):
    script = cancel_workflow()['jobs']['cancel']['steps'][0]['run']
    repo = 'owner/repo'
    branch = 'mergify/merge-queue/draft'
    sha = 'a' * 40
    closed_at = '2026-12-02T08:32:00Z'
    for key, value in {'GITHUB_REPOSITORY': repo, 'HEAD_BRANCH': branch, 'HEAD_SHA': sha,
                       'PR_NUMBER': '42', 'CLOSED_AT': closed_at}.items():
        monkeypatch.setenv(key, value)
    matching = dict(event='pull_request', head_branch=branch, head_sha=sha,
                    head_repository={'full_name': repo}, status='in_progress',
                    created_at='2026-12-02T08:30:00Z', pull_requests=[{'number': 42}])
    pages = [
        {'workflow_runs': [
            dict(matching, id=1, status='pending', pull_requests=[]),
            dict(matching, id=2, pull_requests=[{'number': 43}]),
            dict(matching, id=3, status='completed'),
            dict(matching, id=4, head_repository={'full_name': 'fork/repo'}),
            dict(matching, id=5, created_at='2026-12-02T08:33:00Z'),
            dict(matching, id=6, head_branch='other'),
        ]},
        {'workflow_runs': [
            dict(matching, id=7, status='queued', created_at=closed_at),
            dict(matching, id=8, head_sha='b' * 40),
            dict(matching, id=9, event='push'),
            dict(matching, id=10, head_repository=None),
            dict(matching, id=11, pull_requests=[{'number': 43}, {'number': 42}]),
        ]},
    ]
    actions = f'repos/{repo}/actions'
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        if command[3] == 'GET':
            assert kwargs['check'] is True
            return subprocess.CompletedProcess(command, 0, stdout=json.dumps(pages))
        status = first_cancel_status if command[-1] == f'{actions}/runs/1/cancel' else 202
        return subprocess.CompletedProcess(command, int(status != 202), stdout=f'HTTP/2.0 {status}\n')

    monkeypatch.setattr(subprocess, 'run', fake_run)
    if first_cancel_status == 403:
        with pytest.raises(SystemExit, match=r'Could not cancel gate runs \[1\]'):
            exec(script, {})
    else:
        exec(script, {})
    assert commands == [
        ['gh', 'api', '--method', 'GET', f'{actions}/workflows/gate.yml/runs', '--paginate', '--slurp',
         '-f', 'event=pull_request', '-f', f'branch={branch}', '-f', f'head_sha={sha}', '-F', 'per_page=100'],
        *(['gh', 'api', '--include', '--method', 'POST', f'{actions}/runs/{run_id}/cancel']
          for run_id in (1, 7, 11)),
    ]
