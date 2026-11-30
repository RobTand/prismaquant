#!/usr/bin/env python3
"""Fail CI when a derived Bazel input is stale, naming the files and the one fix."""
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
FIX = 'tools/bazel/generate.sh'
BUILD_FILES = 'tools/bazel/build_files.py'


def commands():
    """Every derived-input check. tools/ci/static_checks.sh runs them in the gate and before the queue label."""
    return [
        [sys.executable, 'tools/bazel/requirements.py', '--check'],
        [sys.executable, BUILD_FILES, '--check'],
    ]


def check_generated(*, root=ROOT, build_check=None):
    failures = []
    for command in commands():
        if build_check is not None and command[1] == BUILD_FILES:
            try:
                build_check()
            except SystemExit as error:
                failures.append(f'$ {shlex.join(command)}\n{error}\n')
        else:
            result = subprocess.run(command, cwd=root, capture_output=True, text=True)
            if result.returncode:
                failures.append(f'$ {shlex.join(command)}\n{result.stdout}{result.stderr}')
    if failures:
        raise RuntimeError('Generated Bazel inputs are stale:\n' + '\n'.join(failures)
                           + f'\nFix them all with: {FIX}')


if __name__ == '__main__':
    try:
        check_generated()
    except RuntimeError as error:
        sys.exit(str(error))
