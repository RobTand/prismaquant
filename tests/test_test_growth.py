"""A PR above the test-growth limit needs a reason; a queue draft counts each PR alone."""
import importlib.util
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('pq_test_growth', ROOT / 'tools/ci/test_growth.py')
growth = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(growth)
QUEUE_SUBJECTS = [('mergify', 'Merge of PR 99'), ('legacy', 'Merge of #99')]


def git(*arguments):
    return subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@example.invalid', *arguments],
                          capture_output=True, text=True, check=True).stdout.strip()


def init_repo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    git('init', '-q', '-b', 'main')
    git('commit', '-q', '--allow-empty', '-m', 'base')
    return git('rev-parse', 'HEAD')


def pr(base, name, lines, message=None):
    git('checkout', '-q', '-b', name, base)
    path = Path('tests') / f'test_{name}.py'
    path.parent.mkdir(exist_ok=True)
    path.write_text('x = 1\n' * lines)
    git('add', '-A')
    git('commit', '-q', '-m', message or name)
    return name


def draft(base, prefix, branches):
    git('checkout', '-q', '--detach', base)
    for number, branch in enumerate(branches, 1):
        git('merge', '-q', '--no-ff', '-m', f'{prefix}{number}', branch)


def refusal(name, lines):
    return f'{name} adds {lines} net lines to tests/*.py (limit {growth.LIMIT}); add a "Test-lines: <reason>" trailer'


def test_mergify_counts_small_prs_separately(tmp_path, monkeypatch):
    base = init_repo(tmp_path, monkeypatch)
    branches = [pr(base, 'one', 150), pr(base, 'two', 150), pr(base, 'three', 4)]
    draft(base, 'Merge of PR ', branches)
    assert growth.refusals(base) == []


def test_only_the_pr_above_the_limit_needs_a_reason(tmp_path, monkeypatch):
    base = init_repo(tmp_path, monkeypatch)
    small = pr(base, 'small', growth.LIMIT)
    large = pr(base, 'large', growth.LIMIT + 1)
    said = pr(base, 'said', growth.LIMIT + 1, 'said\n\nTest-lines: one fixture table per format')
    assert growth.refusals(base, large) == [refusal('this PR', growth.LIMIT + 1)]
    assert growth.refusals(base, said) == []
    for prefix in ('Merge of #', 'Merge of PR '):
        draft(base, prefix, [small, large, said])
        assert growth.refusals(base) == [refusal(f'{prefix}2', growth.LIMIT + 1)]


def test_single_parent_with_a_queue_subject_counts_as_one_pr(tmp_path, monkeypatch):
    base = init_repo(tmp_path, monkeypatch)
    for branch, subject in QUEUE_SUBJECTS:
        pr(base, branch, growth.LIMIT + 1, subject)
        assert growth.refusals(base) == [refusal('this PR', growth.LIMIT + 1)]


def test_ordinary_commit_and_queue_merge_count_as_one_pr(tmp_path, monkeypatch):
    base = init_repo(tmp_path, monkeypatch)
    side = pr(base, 'side', 1)
    for branch, subject in QUEUE_SUBJECTS:
        pr(base, branch, growth.LIMIT)
        git('merge', '-q', '--no-ff', '-m', subject, side)
        assert growth.refusals(base) == [refusal('this PR', growth.LIMIT + 1)]
