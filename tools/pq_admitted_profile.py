"""Admission-local ownership of an observer and one unchanged workload.

The fleet invokes this entrypoint only after admission. No PB submission,
placement, Docker invocation, affinity rewrite or workload signal occurs here.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


from tools.pq_profile_artifact import (  # noqa: F401
    PROFILE_LOCAL_ROOT, profile_row_parts, profiled_row_command,
    profiled_workload_parts, profile_local_destination, profile_digests,
)


def run_observed(command, observer_command, observations: Path, *, target_out,
                 ready_timeout=60, observer_exit_timeout=540):
    observations = Path(observations)
    if observations.exists():
        raise FileExistsError('refusing stale observer output directory')
    observer = subprocess.Popen(observer_command)
    workload = None
    try:
        deadline = time.monotonic() + ready_timeout
        ready = observations / 'ready.json'
        while True:
            if observer.poll() is not None:
                raise RuntimeError('observer failed before workload readiness')
            if ready.is_file():
                record = json.loads(ready.read_text())
                if record.get('target_out') != target_out:
                    raise RuntimeError('observer readiness names a different target')
                break
            if time.monotonic() >= deadline:
                raise RuntimeError('observer readiness timeout; workload not started')
            time.sleep(0.1)
        workload = subprocess.Popen(command)
        row_rc = workload.wait()
        (observations / 'workload_done').write_text(str(row_rc))
        observer_error = None
        try:
            observer_rc = observer.wait(timeout=observer_exit_timeout)
        except (subprocess.TimeoutExpired, OSError) as error:
            observer_rc = None
            observer_error = str(error)
        qualified = row_rc == 0 and observer_rc == 0 and observer_error is None
        with (observations / 'observer_result.json').open('x') as handle:
            profile_digests.INSERTION_ASCII_SPACED_LAX.dump({
                'schema': 'prismaquant.profile_observer_result.v1', 'workload_returncode': row_rc,
                'returncode': observer_rc, 'error': observer_error, 'qualified': qualified}, handle)
        # Qualification failure cannot turn the original failed row into some
        # unrelated exception exit. Cleanup still joins/stops our observer only.
        if row_rc:
            return row_rc
        if not qualified:
            raise RuntimeError(f'observer failed with status {observer_rc}; '
                               f'profile not qualified: {observer_error}')
        return row_rc
    finally:
        # Own observer only. The workload is never signalled or retried here.
        if observer.poll() is None:
            observer.terminate()
            observer.wait(timeout=30)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--launch', required=True, help='Frozen JSON argv/env row descriptor')
    parser.add_argument('--observations', required=True)
    parser.add_argument('--profile-local', required=True)
    parser.add_argument('--profiler-executable', default='py-spy',
                        help='Pinned executable visible at the same path inside the container')
    parser.add_argument('--row-s', type=int, default=900)
    args = parser.parse_args(argv)
    row = json.loads(Path(args.launch).read_text())
    command = row['argv']
    if (not isinstance(command, list) or not command or
            any(not isinstance(part, str) for part in command)):
        raise RuntimeError('launch must carry a nonempty string argv')
    boundary, inner = profile_row_parts(command)
    spec = json.loads(command[command.index('--spec', 3, boundary) + 1]) if boundary else {}
    if 'namespace_binding' in spec or 'namespace_profile' in spec:
        from tools.pact_campaign_namespace import (
            namespace_profile_record, require_namespace_publication)
        profile = namespace_profile_record(spec)
        if profile is None or 'namespace_binding' not in spec:
            raise RuntimeError('namespace profiling must be prepared before binding and publication')
        require_namespace_publication(row)
        expected = (profile['observations'], profile['profile_local'], profile['profiler']['path'], profile['row_s'])
        if (args.observations, args.profile_local, args.profiler_executable, args.row_s) != expected:
            raise RuntimeError('namespace profile launch arguments differ from sealed instrumentation')
        local = Path(args.profile_local)
        if local.exists() or local.is_symlink():
            raise FileExistsError('refusing stale namespace profile-local output directory')
        target = command[-1]
        child_profile = Path(profile['observations']) / 'child-profile.speedscope'
        observed_command = command
    else:
        from prismaquant.campaign_container_spec import pact_container_stage
        target = inner[-1] if pact_container_stage(spec, inner) else inner[inner.index('--out') + 1]
        child_profile = Path(args.observations).resolve() / 'child-profile.speedscope'
        observed_command = profiled_row_command(command, destination=child_profile,
                                                profiler_executable=args.profiler_executable)
    observer = [sys.executable, '-u', '-m', 'tools.pq_row_profile_observer',
                '--out', args.observations, '--target-out', target,
                '--profile-local', args.profile_local, '--wait-s', '60',
                '--profiler-executable', args.profiler_executable,
                '--child-profile', str(child_profile),
                '--row-s', str(args.row_s)]
    return run_observed(observed_command, observer, Path(args.observations), target_out=target,
                        observer_exit_timeout=120)


if __name__ == '__main__':
    raise SystemExit(main())
