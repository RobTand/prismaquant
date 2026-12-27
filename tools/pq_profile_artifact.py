"""Build profiling commands and expose their artifact helpers."""
from pathlib import Path

from tools.pq_profile_records import (
    PROFILE_LOCAL_ROOT, bytes_sha256hex, canonical_json_bytes, canonical_json_sha256, file_sha256hex,
    finish_profile_status, load_profile_source, profile_digest_owner, profile_digests,
    publish_profile, read_workload_status, validate_netdata_window, validate_workload_samples,
    workload_status_path,
)


NAMESPACE_LAUNCHER = "tools.pact_campaign_container"
PACT_CONTAINER_MODULES = ("prismaquant.pact_campaign_container", NAMESPACE_LAUNCHER)


def profile_row_parts(command):
    """Locate the existing row boundary without changing command operands."""
    boundary = 0
    if '-m' in command:
        module = command.index('-m') + 1
        if module < len(command) and command[module] in PACT_CONTAINER_MODULES:
            boundary = command.index('--', module) + 1
    inner = command[boundary:]
    if not inner or not Path(inner[0]).name.startswith('python'):
        raise ValueError('profiling requires the original Python row argv')
    return boundary, inner


def profiled_row_command(command, *, destination, profiler_executable):
    """Keep container ownership and original argv; profile its same-UID child."""
    boundary, inner = profile_row_parts(command)
    return [*command[:boundary], inner[0], '-u', '-m', 'tools.pq_profile_child',
            '--profiler-executable', profiler_executable, '--out', str(destination),
            '--', *inner]


def profiled_workload_parts(command, *, destination, profiler_executable):
    """Accept only the exact existing canonical child wrapper; keep full argv."""
    boundary, inner = profile_row_parts(command)
    if len(inner) < 10 or inner[8] != '--':
        raise RuntimeError('namespace profile requires the canonical child wrapper')
    original = [*command[:boundary], *inner[9:]]
    if command != profiled_row_command(original, destination=destination,
                                       profiler_executable=profiler_executable):
        raise RuntimeError('namespace profile wrapper differs from its declaration')
    return boundary + 9


def profile_local_destination(request_key):
    """Same existing host-local policy; namespace owns one deterministic child."""
    return PROFILE_LOCAL_ROOT / request_key
