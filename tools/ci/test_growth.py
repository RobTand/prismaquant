#!/usr/bin/env python3
"""Refuse a PR that adds more than LIMIT net lines to tests/*.py unless one of its commits says why.

Usage: test_growth.py BASE [HEAD]. A queue draft holds one first-parent "Merge of #N" commit per PR; each is
counted alone. Any other range is one PR. The reason is a commit trailer: "Test-lines: <why the tests must grow>".
LIMIT: the PQ+T lead's number (2026-11-17). Over the 250 merges of 2026-10-18..11-17, 17 were above it and held
77 % of the net test growth.
"""
import os
from pathlib import Path
import re
import subprocess
import sys

LIMIT = 250


def git_output(*arguments):
    return subprocess.run(['git', *arguments], capture_output=True, text=True, check=True).stdout


def net_test_lines(base, head):
    rows = git_output('diff', '--numstat', base, head, '--', 'tests/*.py').splitlines()
    return sum(int(added) - int(removed) for added, removed, _ in (row.split('\t') for row in rows) if added != '-')


def queue_merges(base, head):
    """Cache immutable first-parent history. Count test lines against the current Git attributes every time."""
    directory = os.environ.get('GRAPH_IMPACT_CACHE')
    entry = None
    if directory and all(re.fullmatch(r'[0-9a-f]{40,64}', rev) for rev in (base, head)):
        grafts = Path(git_output('rev-parse', '--git-path', 'info/grafts').strip())
        if (git_output('rev-parse', '--is-shallow-repository').strip() == 'false'
                and not grafts.exists() and not git_output('replace', '-l') and not os.environ.get('GIT_GRAFT_FILE')):
            git_output('rev-parse', base + '^{commit}', head + '^{commit}')
            checker = git_output('hash-object', '--no-filters', __file__).strip()
            key = f'{base}-{head}-{checker}'
            # Both names are Git object IDs. The record checks the complete IDs and checker.
            entry = Path(directory) / (head[:32] + base[:32])
            # The common case has no queue merge. A partial or misplaced record misses.
            try:
                if entry.read_text(encoding='ascii') == key:
                    return []
            except (OSError, ValueError):
                pass
    history = git_output('log', '--first-parent', '--format=%H %s', f'{base}..{head}')
    drafts = [(line[:40], line[41:]) for line in history.splitlines() if re.fullmatch(r'Merge of #\d+', line[41:])]
    if entry is not None and not drafts:
        try:
            entry.write_text(key, encoding='ascii')
        except OSError:
            pass
    return drafts


def refusals(base, head='HEAD'):
    drafts = queue_merges(base, head)
    # (what the PR brought, its own commits, its name)
    prs = [((f'{merge}^1', merge), f'{merge}^1..{merge}^2', name) for merge, name in drafts] or [
        ((base, head), f'{base}..{head}', 'this PR')]
    return [f'{name} adds {lines} net lines to tests/*.py (limit {LIMIT}); add a "Test-lines: <reason>" trailer'
            for change, commits, name in prs if (lines := net_test_lines(*change)) > LIMIT
            and not re.search(r'(?m)^Test-lines: \S', git_output('log', '--format=%B', commits))]


if __name__ == '__main__':
    found = refusals(*sys.argv[1:])
    print('\n'.join(found) or f'test growth: every PR within {LIMIT} net lines or explained')
    sys.exit(bool(found))
