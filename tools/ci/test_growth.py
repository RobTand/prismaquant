#!/usr/bin/env python3
"""Refuse a PR that adds more than LIMIT net lines to tests/*.py unless one of its commits says why.

Run test_growth.py BASE [HEAD]. Each first-parent commit in a queue draft is a two-parent merge
titled "Merge of PR N" or "Merge of #N". Count each draft PR alone. Count any other range as one
PR, from its merge-base with BASE, so a change on BASE after the branch point is not its own.
Use the commit trailer "Test-lines: <why the tests must grow>".
LIMIT: the PQ+T lead's number (2026-11-17). Over the 250 merges of 2026-10-18..11-17, 17 were above it and held
77 % of the net test growth.
"""
import re
import subprocess
import sys

LIMIT = 250


def git_output(*arguments):
    return subprocess.run(['git', *arguments], capture_output=True, text=True, check=True).stdout


def net_test_lines(base, head):
    rows = git_output('diff', '--numstat', base, head, '--', 'tests/*.py').splitlines()
    return sum(int(added) - int(removed) for added, removed, _ in (row.split('\t') for row in rows) if added != '-')


def refusals(base, head='HEAD'):
    span = f'{base}..{head}'
    history = git_output('log', '--first-parent', '--format=%H%x00%P%x00%s', span)
    records = [line.split('\0', 2) for line in history.splitlines()]
    # (what the PR brought, its own commits, its name)
    if records and all(len(row) == 3 and len(row[1].split()) == 2
                       and re.fullmatch(r'Merge of (?:PR |#)\d+', row[2]) for row in records):
        prs = [((f'{sha}^1', sha), f'{sha}^1..{sha}^2', subject) for sha, _, subject in records]
    else:
        prs = [((git_output('merge-base', base, head).strip(), head), span, 'this PR')]
    return [f'{name} adds {lines} net lines to tests/*.py (limit {LIMIT}); add a "Test-lines: <reason>" trailer'
            for change, commits, name in prs if (lines := net_test_lines(*change)) > LIMIT
            and not re.search(r'(?m)^Test-lines: \S', git_output('log', '--format=%B', commits))]


if __name__ == '__main__':
    found = refusals(*sys.argv[1:])
    print('\n'.join(found) or f'test growth: every PR within {LIMIT} net lines or explained')
    sys.exit(bool(found))
