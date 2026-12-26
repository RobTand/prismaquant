"""Native Flux CPU executor with stock slot resources and runtime instance evidence.

Callers own campaign scheduling, pinned numerical runtimes and scientific
input/output gates. Finite immutable staged inputs are admitted through the
versioned binding. Native publication and pilot authority remain unqualified.
"""

from __future__ import annotations

from contextlib import closing
from dataclasses import InitVar, asdict, dataclass, replace
import json
import math
import os
from pathlib import Path
import re
import select
import socket
import subprocess
import tempfile
import time
from typing import Literal
from .digests import DIRECT_ASCII_SPACED_LAX, DIRECT_UTF8_LAX, bytes_sha256hex


_SHARED_ROOT = Path('/mnt/shared')
_INSTANCE = Path('/mnt/shared/flux-migration/INSTANCE')
_URI_RESOLVER = '/mnt/shared/flux-migration/flux-uri.sh'
_PROFILE = 'pq.flux.stock-slot.v4'
_PREVIOUS_PROFILE = 'pq.flux.stock-slot.v3'
# Authenticate old saved argv without keeping a runnable copy of the old wrapper.
_PREVIOUS_PAYLOAD = '21cb767a1d9a7798c724061fac23b6100f483b9e1d294f567d81980150e6b8cb'
_PREVIOUS_CELESTIA = '911d685606ca524fb09014d2a346307ff8b87bf26c2f9dc70cb70666a2376ab7'
_LEGACY_PROFILE = 'pq.flux.fv1-model.perf-memory.v2'
_THREADS = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'TORCH_NUM_THREADS')
_PROPERTIES = frozenset(('x86_64', 'aarch64', 'gb10', 'unified-memory'))
_HOSTS = {'dl380g10': ('/home/rob/tl-gates/flux-validation', 'xfs'),
          'sparky': ('/tmp/flux-vanilla', 'ext4'), 'sparklina': ('/tmp/flux-vanilla', 'ext4')}
# These hosts run only jobs that name them. Another such host states its scratch in FluxResources, so its saved
# launch is complete. _HOSTS stays fixed: each saved payload holds that table.
_NAMED_HOSTS = {'celestia': ('/tmp', 'tmpfs')}
_F58_ALPHABET = '123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'
Status = Literal['succeeded', 'failed', 'canceled', 'dependency-failed', 'running', 'unknown']
_FAILURES = frozenset(('failed', 'canceled', 'dependency-failed'))


@dataclass(frozen=True)
class FluxResources:
    cores: int
    memory_gib: int
    gpus: int
    walltime_s: int
    placement: str = 'portable'
    nodes: InitVar[int] = 1
    scratch: InitVar[tuple[str, str] | None] = None
    #: Hold the host's GPU lock during the job. Only a new named host with one GPU share asks for it.
    gpu_lock: InitVar[bool] = False

    def __post_init__(self, nodes, scratch, gpu_lock):
        object.__setattr__(self, 'nodes', nodes)
        if type(gpu_lock) is not bool or gpu_lock and (scratch is None or not self.gpus):
            raise ValueError('gpu_lock belongs to a GPU job of one new named host')
        object.__setattr__(self, 'gpu_lock', gpu_lock)
        if scratch is not None:
            scratch, host = tuple(scratch), re.fullmatch(r'host:([A-Za-z0-9][A-Za-z0-9.-]*)', self.placement)
            if (host is None or host[1] in _HOSTS or host[1] in _NAMED_HOSTS or nodes != 1 or len(scratch) != 2 or not _canonical_root(scratch[0])
                    or not re.fullmatch('[a-z0-9]+', scratch[1])):
                raise ValueError('scratch belongs to one new named host: a canonical root and its filesystem')
        object.__setattr__(self, 'scratch', scratch)
        for name, low in (('cores', 1), ('memory_gib', 1),
                          ('gpus', 0), ('walltime_s', 1), ('nodes', 1)):
            value = getattr(self, name)
            if type(value) is not int or value < low:
                raise ValueError(f'{name} must be an integer >= {low}')
        if nodes > 1:
            kind, _, names = self.placement.partition(':')
            hosts = names.split(',')
            if (kind not in ('host', 'hosts') or len(hosts) != nodes or len(set(hosts)) != nodes
                    or not set(hosts) <= _HOSTS.keys()):
                raise ValueError('multiple nodes require a distinct known host per node')
            object.__setattr__(self, 'placement', 'host:' + names)
        elif scratch is None and self.placement not in {
                'portable', *_PROPERTIES, *(f'host:{h}' for h in (*_NAMED_HOSTS, *_HOSTS))}:
            raise ValueError('unsupported placement; host placement requires caller data/runtime justification')

    def launch_fields(self):
        # Keep the original one-node wire format, including callers that use asdict.
        return (asdict(self) | ({'nodes': self.nodes} if self.nodes > 1 else {})
                | ({'scratch': list(self.scratch)} if self.scratch else {}) | ({'gpu_lock': True} if self.gpu_lock else {}))


@dataclass(frozen=True)
class FluxSubmission:
    job_id: str
    record_dir: Path
    launch_sha256: str


@dataclass(frozen=True)
class ExecutionResult:
    status: Status
    job_id: str
    record_dir: Path
    payload_exit: int | None = None
    query_error: str | None = None


class SubmissionUnknown(RuntimeError):
    """Submission may exist. Retain the directory and reconcile; never retry it."""


def _json_bytes(value):
    return DIRECT_UTF8_LAX.encoded(value) + b'\n'


def _publish_flux_json(path, value):
    data = _json_bytes(value)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('xb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _client_environment():
    """Read the fleet-owned client prefix lazily, without shell evaluation."""
    try:
        instance = _INSTANCE.read_text()
    except (OSError, UnicodeError) as exc:
        raise ValueError('Flux INSTANCE is missing or unreadable') from exc
    match = re.fullmatch(r'(/(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+) ([A-Za-z0-9][A-Za-z0-9_.-]*)\n?', instance)
    if match is None or any(part in {'.', '..'} for part in Path(match[1]).parts):
        raise ValueError('Flux INSTANCE must contain one absolute PREFIX and RUN line')
    prefix = match[1]
    return {'PATH': f'{prefix}/install/bin:{prefix}/deps/bin:/usr/bin:/bin',
            'HOME': '/home/rob',
            'LD_LIBRARY_PATH': f'{prefix}/install/lib:{prefix}/deps/lib'}


def _instance_uri():
    """Use explicit coordinator intent, otherwise the fleet's host resolver."""
    uri = os.environ.get('FLUX_URI')
    if uri:
        if any(character.isspace() or character == '\0' for character in uri):
            raise ValueError('coordinator FLUX_URI must name the intended Flux instance')
        return uri
    try:
        result = subprocess.run([_URI_RESOLVER], capture_output=True, text=True,
                                env={'PATH': '/usr/bin:/bin'}, timeout=5, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(f'FLUX_URI is unset or empty; fleet URI resolver is unavailable: {_URI_RESOLVER}; tried both sources') from exc
    if result.returncode or re.fullmatch(r'local:///[^\s\x00]+\n?', result.stdout) is None:
        raise ValueError(f'FLUX_URI is unset or empty; fleet URI resolver failed or returned an invalid URI: {_URI_RESOLVER}; tried both sources')
    return result.stdout.removesuffix('\n')


def _flux_run(args, *, timeout=30, uri=None):
    # Never inherit CLI plugins, job KVS namespaces, credentials, or PB context.
    environment = _client_environment()
    cli = environment['PATH'].split(':', 1)[0] + '/flux'
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        result = subprocess.run([cli, *args], stdout=stdout, stderr=stderr,
                                env={**environment, 'FLUX_URI': _instance_uri() if uri is None else uri}, timeout=timeout, check=False)
        for stream in (stdout, stderr):
            if stream.tell() > 16 << 20:
                raise ValueError('native query output exceeds evidence bound')
            stream.seek(0)
        return subprocess.CompletedProcess(result.args, result.returncode,
                                           stdout.read().decode(), stderr.read().decode())


def _checked(args, *, uri=None):
    result = _flux_run(args, uri=uri)
    if result.returncode:
        raise RuntimeError(f'Flux query failed: {args[0]} {args[1] if len(args) > 1 else ""}')
    return result.stdout


def _instance_ranks(model):
    if model['version'] != 1 or not model['execution']['R_lite']:
        raise ValueError('live Flux R has no ranks')
    ranks = set()
    for row in model['execution']['R_lite']:
        members = _allocation_ids(row['rank'])
        if ranks & members:
            raise ValueError('live Flux R repeats ranks')
        ranks.update(members)
    return ranks


def allocation_hosts(execution, *, uri=None):
    """Keep Flux task order when expanding an RFC 29 hostlist."""
    nodelist = execution.get('nodelist')
    if not isinstance(nodelist, list) or not nodelist or any(
            not isinstance(hosts, str) or not hosts for hosts in nodelist):
        raise ValueError('live Flux R requires a nonempty nodelist')
    names = ','.join(nodelist)
    if uri is not None or '[' in names or ']' in names:
        return _checked(['hostlist', '--expand', names], uri=uri).split()
    return names.split(',')


def _eligible_ranks(model, resources, uri):
    _instance_ranks(model)
    ranks = sorted(_rank_rows(model['execution']))  # The nodelist has rank order. R_lite can join equal ranks.
    hosts = allocation_hosts(model['execution'], uri=uri)
    if len(hosts) != len(ranks) or len(set(hosts)) != len(hosts):
        raise ValueError('live Flux R host/rank mapping is ambiguous')
    placement = resources.placement
    if placement.startswith('host:'):
        return {rank for rank, host in zip(ranks, hosts) if host in placement[5:].split(',')}
    supported = {rank for rank, host in zip(ranks, hosts) if host in _HOSTS}
    if placement == 'portable':
        return supported
    members = model['execution'].get('properties', {}).get(placement)
    return set() if members is None else _allocation_ids(members) & supported


def _rank_rows(execution):
    """``{rank: its R_lite row}``. RFC 20 joins equal ranks into one row, such as ``1-2,5``."""
    return {rank: row for row in execution['R_lite'] for rank in _allocation_ids(row['rank'])}


def scheduled_gpu_shares(host):
    """The GPU shares that the live scheduler holds for one host."""
    uri = _instance_uri()
    execution = _native_document(_checked(['kvs', 'get', 'resource.R'], uri=uri))['execution']
    by_rank = _rank_rows(execution)
    shares = dict(zip(allocation_hosts(execution, uri=uri), (by_rank[r] for r in sorted(by_rank)), strict=True))
    if host not in shares:
        raise ValueError(f'{host} is not in the live Flux R')
    gpus = shares[host]['children'].get('gpu')
    return len(_allocation_ids(gpus)) if gpus else 0


def _profile_identity(resources=None):
    """Observe identity; enforce placement health only for a concrete job."""
    uri = _instance_uri()
    start = _checked(['getattr', 'broker.starttime'], uri=uri).strip()
    config_raw = _checked(['config', 'get'], uri=uri)
    model_raw = _checked(['kvs', 'get', 'resource.R'], uri=uri)
    config, model = _native_document(config_raw), _native_document(model_raw)
    if not isinstance(config, dict) or not start:
        raise ValueError('missing live Flux config or broker identity')
    ranks = _instance_ranks(model)
    eligible = None if resources is None else _eligible_ranks(model, resources, uri)
    online_raw = _checked(['resource', 'status', '-s', 'online', '-n', '-o', '{ranks}'], uri=uri).strip()
    online = _allocation_ids(online_raw) if online_raw else set()
    if not online <= ranks:
        raise ValueError('online ranks differ from live Flux R')
    if eligible is not None and not eligible & online:
        raise ValueError('no eligible rank in live Flux R is online')
    if eligible is not None and len(eligible & online) < resources.nodes:
        raise ValueError('too few eligible ranks in live Flux R are online')
    overlay = _checked(['overlay', 'status', '--no-pretty', '--color=never'], uri=uri)
    states = {}
    for line in overlay.splitlines():
        match = re.fullmatch(r'([0-9]+) \S+: (.+)', line)
        if match is None or int(match[1]) in states:
            raise ValueError('ambiguous live Flux broker overlay')
        states[int(match[1])] = match[2]
    if _checked(['getattr', 'broker.starttime'], uri=uri).strip() != start:
        raise ValueError('Flux instance changed during preflight')
    return {'profile': _PROFILE, 'config_sha256': bytes_sha256hex(config_raw.encode()),
            'r_sha256': bytes_sha256hex(model_raw.encode()), 'uri': uri, 'broker_starttime': start,
            'rank_health': [{'rank': rank, 'eligible': None if eligible is None else rank in eligible,
                             'online': rank in online, 'overlay': states.get(rank)}
                            for rank in sorted(ranks)]}


def _source_git(checkout, *args):
    result = subprocess.run(['git', '-C', str(checkout), *args], capture_output=True, text=True,
                            check=True, env={'PATH': '/usr/bin:/bin', 'HOME': '/home/rob',
                                             'GIT_OPTIONAL_LOCKS': '0'}, timeout=30)
    return result.stdout.strip()


def _source_identity(checkout):
    if Path(_source_git(checkout, 'rev-parse', '--show-toplevel')).resolve() != checkout:
        raise ValueError('checkout must be the source root')
    commit = _source_git(checkout, 'rev-parse', '--verify', 'HEAD^{commit}')
    if not re.fullmatch('[0-9a-f]{40}', commit):
        raise ValueError('source must resolve to a full commit')
    if _source_git(checkout, 'status', '--porcelain', '--untracked-files=all', '--ignored'):
        raise ValueError('source checkout must be clean, including ignored files')
    if _source_git(checkout, 'branch', '--show-current'):
        raise ValueError('source checkout must be detached at its immutable commit')
    if any(line.startswith('160000 ') for line in _source_git(checkout, 'ls-files', '--stage').splitlines()):
        raise ValueError('submodule source identity is not supported by this profile')
    return {'checkout': str(checkout), 'commit': commit,
            'tree': _source_git(checkout, 'rev-parse', 'HEAD^{tree}')}


def _job_id(value):
    job_id_number(value)
    return 'f' + value[1:] if value.startswith('ƒ') else value


def job_id_number(value):
    """The native numeric identity shared by Unicode/ASCII f58 and decimal IDs."""
    if not isinstance(value, str) or not re.fullmatch(r'(?:[1-9][0-9]*|[fƒ][1-9A-HJ-NP-Za-km-z]+)', value):
        raise ValueError('expected a saved native Flux job ID')
    number = int(value) if value[0] not in 'fƒ' else 0
    if value[0] in 'fƒ':
        for digit in value[1:]:
            number = number * 58 + _F58_ALPHABET.index(digit)
    if not 0 < number < 2**64:
        raise ValueError('native job ID exceeds uint64 or is zero')
    return number


def job_unit_name(job_id):
    """The qualified sdexec unit's canonical ASCII f58 job identity."""
    number, encoded = job_id_number(job_id), ''
    while number:
        number, digit = divmod(number, 58)
        encoded = _F58_ALPHABET[digit] + encoded
    return f'shell-f{encoded}:sys.service'


#: The Stage B spill declaration of a row: its root with its byte ceiling, and the scratch tier list beside them.
_SPILL_ENV = ('PRISMAQUANT_STAGE_B_SPILL_ROOT', 'PRISMAQUANT_STAGE_B_SPILL_MAX_BYTES')
_SCRATCH_TIERS_ENV = 'PRISMAQUANT_SCRATCH_TIERS'
_TIER_KEYS = frozenset(('path', 'bytes_per_second', 'max_bytes', 'rdma', 'hca'))


def _canonical_root(path):
    return (isinstance(path, str) and path.isprintable() and path == path.strip() and path.startswith('/')
            and not path.startswith('//') and os.path.normpath(path) == path != '/')


def _scratch_tier(tier, several):
    """Whether a declared tier has the form that its readers accept (``declared_scratch_tiers``, the launcher)."""
    rate, ceiling, hca = tier.get('bytes_per_second', 0), tier.get('max_bytes', 1), tier.get('hca', 'h')
    return (set(tier) <= _TIER_KEYS and _canonical_root(tier.get('path'))
            and type(rate) in (int, float) and (0 < rate < math.inf or not several and rate == 0)
            and type(ceiling) is int and ceiling > 0 and type(tier.get('rdma', False)) is bool
            and ('max_bytes' in tier or not tier.get('rdma'))
            and isinstance(hca, str) and hca.isprintable() and hca == hca.strip() != '')


def _spill_environment(supplied):
    """The Stage B spill settings of a row, checked for form only: the campaign launcher checks their binds.

    A root comes with its ceiling, and the tier list comes with both. Flux expands ``$`` and ``{{`` in a value,
    so a value with either would not reach the job as it was checked.
    """
    from .contract_checks import strict_json_loads
    spill = {key: supplied[key] for key in (*_SPILL_ENV, _SCRATCH_TIERS_ENV) if key in supplied}
    try:
        tiers = strict_json_loads(spill.get(_SCRATCH_TIERS_ENV, '[]'), duplicate=ValueError, constant=ValueError)
        ok = not spill or (
            all(value.isprintable() and '$' not in value and '{{' not in value for value in spill.values())
            and _canonical_root(spill[_SPILL_ENV[0]]) and re.fullmatch('[1-9][0-9]*', spill[_SPILL_ENV[1]])
            and isinstance(tiers, list)
            and all(isinstance(tier, dict) and _scratch_tier(tier, len(tiers) > 1) for tier in tiers))
    except (ValueError, TypeError, KeyError, AttributeError):
        ok = False
    if not ok:
        raise ValueError('malformed Stage B spill environment setting')
    return spill


def _environment(record_dir, supplied):
    supplied = {} if supplied is None else supplied
    spill = _spill_environment(supplied)
    environment = {'PATH': '/usr/bin:/bin', 'HOME': '/home/rob',
                   'OUT': str(record_dir), 'FLUX_F58_FORCE_ASCII': '1',
                   'PYTHONDONTWRITEBYTECODE': '1', **dict.fromkeys(_THREADS, '1')}
    # No general application environment passthrough. Add a versioned setting
    # here only when its owning contract has migrated and can be validated.
    for key, value in supplied.items():
        if key == 'XDG_RUNTIME_DIR' and value == '/run/user/1000':
            environment[key] = value
        elif key not in spill and (key not in environment or value != environment[key]):
            raise ValueError('unsupported environment setting; credentials and PB context are forbidden')
    return environment | spill


def validate_job(*, checkout: Path, resources: FluxResources, environment=None, staged_input=None):
    """Preflight a whole caller stage before its first native submission."""
    if not isinstance(resources, FluxResources):
        raise TypeError('resources must be FluxResources')
    source = _source_identity(Path(checkout).resolve())
    _environment(Path('/mnt/shared/preflight-only'), environment)
    if staged_input is not None:
        from .staged_launch import validate_binding
        validate_binding(staged_input, placement=resources.placement)
    _profile_identity(resources)
    return source


def _shape(resources):
    prefix = 'slot' if resources.nodes == 1 else f'node={resources.nodes}/socket/numanode/slot'
    return (f'{prefix}/[core={resources.cores};memory={resources.memory_gib}'
            + (f';gpu={resources.gpus}]' if resources.gpus else ']'))


def _payload(roots):
    return r'''
import ctypes, json, os, pathlib, shutil, signal, socket, subprocess, sys, time
out = pathlib.Path(os.environ['OUT'])
expected_commit, memory_gib, command = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
def git(*args):
    return subprocess.check_output(['/usr/bin/git', *args], text=True).strip()
if git('rev-parse', 'HEAD') != expected_commit or git('status', '--porcelain', '--untracked-files=all', '--ignored') or git('branch', '--show-current'):
    raise RuntimeError('source checkout changed after submission')
host = socket.gethostname().split('.')[0]
''' + roots + r'''
fallback_root, expected_fs = roots[host]
provided_root = os.environ.get('FLUX_SCRATCH')
root = fallback_root if provided_root is None else provided_root
if not root.startswith('/') or os.path.normpath(root) != root or root == '/':
    raise RuntimeError('invalid scratch root')
actual_fs = subprocess.check_output(['/usr/bin/findmnt', '-n', '-o', 'FSTYPE', '-T', root], text=True).strip()
if actual_fs != expected_fs:
    raise RuntimeError('unqualified scratch filesystem')
os.environ['FLUX_SCRATCH'] = root
# Native f58 spellings are equivalent; scientific paths require ASCII.
os.environ['FLUX_JOB_ID'] = os.environ['FLUX_JOB_ID'].replace('ƒ', 'f', 1)
scratch = pathlib.Path(root) / os.environ['FLUX_JOB_ID']
child = received = deadline = None
forwarded = False
def stop(signum, frame):
    global received, deadline, forwarded
    received = signum
    deadline = deadline or time.monotonic() + 4.7
    if child is not None and not forwarded:
        try:
            os.killpg(child.pid, signum)
            forwarded = True
        except ProcessLookupError:
            pass

def reap_group():
    if child is None:
        return True
    end = deadline or time.monotonic() + 4.7
    for sig, until in ((0 if forwarded else signal.SIGTERM, end - 0.5), (signal.SIGKILL, end)):
        try:
            os.killpg(child.pid, sig)
        except ProcessLookupError:
            pass
        while True:
            if child.poll() is not None:
                try:
                    while os.waitpid(-child.pid, os.WNOHANG)[0]:
                        pass
                except ChildProcessError:
                    pass
                try:
                    os.killpg(child.pid, 0)
                except ProcessLookupError:
                    return True
            if time.monotonic() >= until:
                break
            time.sleep(0.02)
    return False

def publish_scratch():
    temporary = out / 'scratch.json.tmp'
    data = json.dumps(observation)
    try:
        if temporary.write_text(data) != len(data):
            raise OSError('short scratch receipt write')
        temporary.replace(out / 'scratch.json')
    finally:
        temporary.unlink(missing_ok=True)

for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGALRM, signal.SIGUSR1):
    signal.signal(sig, stop)
scratch.mkdir(mode=0o700)
observation = None
try:
    os.environ['TMPDIR'] = str(scratch)
    observation = {'schema': 'pq.flux.scratch.v1',
        'job_id': os.environ['FLUX_JOB_ID'], 'host': host, 'path': str(scratch),
        'root_source': 'instance' if provided_root is not None else 'host-table',
        'filesystem': actual_fs,
        'wrapper_pid': os.getpid(), 'affinity': sorted(os.sched_getaffinity(0))}
    publish_scratch()
    if received is None:
        # Linux PR_SET_CHILD_SUBREAPER makes orphaned workers waitable by this wrapper.
        if ctypes.CDLL(None).prctl(36, 1, 0, 0, 0):
            raise OSError('cannot adopt payload workers')
        child = subprocess.Popen(command, start_new_session=True)
        observation['child_pid'] = child.pid
        publish_scratch()
        while received is None:
            try:
                code = child.wait(timeout=0.5)
                break
            except subprocess.TimeoutExpired:
                pass
    if received is not None:
        code = 128 + received
finally:
    process_group_empty = False
    try:
        process_group_empty = reap_group()
        container = out / 'container.json'
        if process_group_empty and (not container.exists() or json.loads(container.read_text())['removed'] is True):
            shutil.rmtree(scratch)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f'Unresolved scratch cleanup at {scratch}: {exc}', file=sys.stderr)
    removed = not scratch.exists()
    (out / 'cleanup.json').write_text(json.dumps({'schema': 'pq.flux.cleanup.v1',
        'job_id': os.environ['FLUX_JOB_ID'], 'path': str(scratch), 'removed': removed,
        'process_group': child.pid if child else None, 'process_group_empty': process_group_empty,
        'signal': received}))
    if observation is not None:
        observation['memory_gib'] = memory_gib
        observation['memory_peak_bytes'] = None
        try:
            cgroup = pathlib.Path('/proc/self/cgroup').read_text().splitlines()
            unit_path = next(line.split(':', 2)[2] for line in cgroup if line.startswith('0::'))
            peak = int((pathlib.Path('/sys/fs/cgroup') / unit_path.lstrip('/') / 'memory.peak').read_text())
            if peak < 0:
                raise ValueError('negative memory peak')
            observation['memory_peak_bytes'] = peak
        except (OSError, ValueError, StopIteration, IndexError) as exc:
            observation['memory_peak_error'] = type(exc).__name__
        try:
            publish_scratch()
        except OSError:
            pass
sys.exit(128 - code if code < 0 else code or int(not (process_group_empty and removed)))
'''


# Saved launches authenticate the exact Python payload, including this host table.
_PAYLOAD = _payload(f"roots = {_HOSTS!r}")


def _native_arguments(argv, source, resources, record_dir, dependencies, environment, staged_input,
                      *, profile=_PROFILE):
    if profile in (_PROFILE, _PREVIOUS_PROFILE):
        shape = _shape(resources)
    elif profile == _LEGACY_PROFILE:
        shape = f'node/slot/[core={resources.cores}/perf=1;memory={resources.memory_gib}]'
    else:
        raise ValueError('unsupported saved Flux profile')
    command = list(argv)
    if staged_input is not None:
        command = ['/usr/bin/python3', '-s', '-m', 'prismaquant.staged_launch',
                   DIRECT_ASCII_SPACED_LAX.text(staged_input), *command]
    args = ['submit', '--env=-*', *(f'--env={key}={value}' for key, value in sorted(environment.items())),
            f'--resources-shape={shape}', f'--time-limit={resources.walltime_s}s',
            f'--cwd={source["checkout"]}', '--input=/dev/null', f'--output={record_dir}/stdout',
            f'--error={record_dir}/stderr', f'--job-name=pq-{record_dir.name}']
    placement = resources.placement
    if profile == _PROFILE and not placement.startswith('host:'):
        hosts = 'host:' + ','.join(_HOSTS)
        args.append('--requires=' + (hosts if placement == 'portable' else f'{hosts} & {placement}'))
    elif placement != 'portable':
        args.append(f'--requires={placement}')
    args.extend(f'--dependency=afterok:{value}' for value in dependencies)
    payload = _PAYLOAD
    if resources.nodes > 1:
        if profile != _PROFILE:
            raise ValueError('multi-host jobs require the current Flux profile')
        payload = _payload(f"roots = {_HOSTS!r}\nout = out / host\nout.mkdir()\n"
                           "os.environ['PACT_CONTAINER_RECORD_DIR'] = str(out)")
    host = placement.removeprefix('host:')
    if scratch := resources.scratch or _NAMED_HOSTS.get(host):
        payload = _payload(f"roots = {({host: scratch})!r}")
        if resources.gpus and (resources.gpu_lock or resources.scratch is None):
            command = ['/usr/bin/flock', '--no-fork', f'/tmp/{host}_gpu.lock', *command]
    args.extend(['/usr/bin/python3', '-s', '-c', payload, source['commit'], str(resources.memory_gib), *command])
    return args


def submit_job(argv, *, checkout: Path, resources: FluxResources, record_dir: Path,
               afterok=(), environment=None, staged_input=None) -> FluxSubmission:
    """Submit once. Existing records and lost acknowledgements require reconciliation.

    ``afterok`` contains saved producers or native ID strings. A saved producer
    must come from the instance of this launch. ``host:NAME`` is reserved for
    a caller's justified data-owner/runtime dependency. Only CPU validation is
    qualified in profile v4. The coordinator supplies ``FLUX_URI`` or uses the
    fleet resolver. Unsupported input/output safety settings refuse.
    """
    if isinstance(argv, (str, bytes)):
        raise ValueError('argv must be a sequence, not a shell string')
    argv = tuple(argv)
    if not argv or any(not isinstance(a, str) or '\0' in a for a in argv):
        raise ValueError('argv must be a nonempty sequence of strings without NUL')
    if not isinstance(resources, FluxResources):
        raise TypeError('resources must be FluxResources')
    afterok = tuple(afterok)  # The validation and the launch both read it.
    checkout, record_dir = Path(checkout).resolve(), Path(record_dir).resolve()
    if not record_dir.is_relative_to(_SHARED_ROOT) or record_dir.is_relative_to(checkout):
        raise ValueError('records require a separate shared directory outside the source checkout')
    dependencies = _producer_ids(afterok)
    if len({job_id_number(value) for value in dependencies}) != len(dependencies):
        raise ValueError('duplicate dependency ID')
    env = _environment(record_dir, environment)
    if staged_input is not None:
        from .staged_launch import validate_binding
        validate_binding(staged_input, placement=resources.placement)
    source, profile = _source_identity(checkout), _profile_identity(resources)
    _producer_ids(afterok, profile)
    args = _native_arguments(argv, {**source, 'checkout': str(checkout)}, resources,
                             record_dir, dependencies, env, staged_input)
    intent = {'schema': 'pq.flux.launch.v1', 'source': source, 'profile': profile,
              'resources': resources.launch_fields(), 'afterok': dependencies, 'argv': list(argv),
              'native_argv': args, 'record_dir': str(record_dir),
              'qualification': 'cpu-executor-only; finite-staged-v1; publication/pilots unqualified'}
    if staged_input is not None:
        intent['staged_input'] = staged_input
    record_dir.mkdir(parents=True, exist_ok=False)
    _publish_flux_json(record_dir / 'launch.json', intent)
    launch_sha = bytes_sha256hex(_json_bytes(intent))
    # Publish unknown durably BEFORE handing the intent to Flux. A crash at
    # any subsequent point must not make this directory eligible for retry.
    receipt = {'schema': 'pq.flux.submission.v1', 'launch_sha256': launch_sha,
               'state': 'unknown', 'job_id': None, 'profile': profile}
    _publish_flux_json(record_dir / 'submission.json', receipt)
    try:
        result = _flux_run(args, uri=profile['uri'])
        for name, raw in (('stdout', result.stdout), ('stderr', result.stderr)):
            try:
                (record_dir / f'submit.{name}').write_text(raw)
            except OSError:
                pass
        if result.returncode:
            raise SubmissionUnknown('native submission returned an error')
        job_id = _job_id(result.stdout.strip())
    except (OSError, subprocess.SubprocessError, ValueError, SubmissionUnknown) as exc:
        raise SubmissionUnknown(f'submission unknown in {record_dir}; do not resubmit') from exc
    receipt.update(state='submitted', job_id=job_id)
    recovery_written = False
    try:
        # The acknowledged ID is recoverable even if the ordinary receipt,
        # diagnostics or human-readable jobid cannot subsequently be saved.
        _publish_flux_json(record_dir / 'submitted-job.json', receipt)
        recovery_written = True
        _publish_flux_json(record_dir / 'submission.json', receipt)
        (record_dir / 'jobid').write_text(job_id + '\n')
    except OSError as exc:
        recovery = ('load submitted-job.json to reconcile' if recovery_written else
                    'job id is only in this exception' +
                    (' and submit.stdout' if (record_dir / 'submit.stdout').is_file() else ''))
        raise SubmissionUnknown(
            f'submitted as {job_id} in {record_dir}; receipt publication failed; '
            f'{recovery}, do not resubmit') from exc
    return FluxSubmission(job_id, record_dir, launch_sha)


def load_submission(record_dir: Path) -> FluxSubmission:
    """Reconnect to a saved ID only; never submit or infer a producer by name."""
    return _read_submission(record_dir)[0]


def _native_document(raw):
    from .contract_checks import strict_json_loads
    def invalid(key):
        return ValueError(f'invalid native receipt JSON: {key}')
    return strict_json_loads(raw, duplicate=invalid, constant=invalid)


def _read_submission(record_dir):
    record_dir = Path(record_dir).resolve()
    from .staged_manifest import read_document
    raw, _ = read_document(record_dir / 'launch.json', 16 << 20)
    receipt_raw, _ = read_document(record_dir / 'submission.json', 1 << 20)
    intent = _native_document(raw)
    receipt = _native_document(receipt_raw)
    launch_sha = bytes_sha256hex(raw)
    if (not isinstance(intent, dict) or not isinstance(receipt, dict) or
            intent.get('schema') != 'pq.flux.launch.v1' or
            receipt.get('schema') != 'pq.flux.submission.v1' or
            receipt.get('launch_sha256') != launch_sha or intent.get('record_dir') != str(record_dir)):
        raise ValueError('invalid or modified Flux launch/submission receipt')
    recovery = record_dir / 'submitted-job.json'
    if recovery.exists():
        acknowledged = _native_document(read_document(recovery, 1 << 20)[0])
        if (not isinstance(acknowledged, dict) or
                acknowledged.get('schema') != 'pq.flux.submission.v1' or
                acknowledged.get('launch_sha256') != launch_sha or
                acknowledged.get('profile') != intent.get('profile') or
                acknowledged.get('state') != 'submitted' or
                not acknowledged.get('job_id')):
            raise ValueError('invalid acknowledged Flux job receipt')
        if receipt.get('state') == 'submitted' and receipt != acknowledged:
            raise ValueError('conflicting acknowledged Flux job receipt')
        if receipt.get('state') == 'unknown':
            if receipt.get('job_id') is not None or receipt.get('launch_sha256') != launch_sha:
                raise ValueError('invalid unknown Flux receipt')
            receipt = acknowledged
    if receipt.get('state') != 'submitted' or not receipt.get('job_id'):
        raise SubmissionUnknown(f'submission unknown in {record_dir}; reconcile, do not resubmit')
    return FluxSubmission(_job_id(receipt['job_id']), record_dir, launch_sha), intent


def _saved_launch(submission):
    saved, launch = _read_submission(submission.record_dir)
    if (saved.record_dir != submission.record_dir or saved.launch_sha256 != submission.launch_sha256
            or job_id_number(saved.job_id) != job_id_number(submission.job_id)):
        raise ValueError('submission does not match saved launch and ID')
    return launch


def _producer_ids(afterok, profile=None):
    """The native IDs of the producers. Another Flux instance can reuse an ID.

    With the ``profile`` of a consumer, each saved producer must have the same instance URI and broker start value.
    """
    ids = []
    for producer in afterok:
        if profile is not None and isinstance(producer, FluxSubmission):
            held = _saved_launch(producer)['profile']
            if any(held[key] != profile[key] for key in ('uri', 'broker_starttime')):
                raise RuntimeError(f'Flux instance changed; producer {producer.job_id} in {producer.record_dir} belongs to '
                                   'another instance than its consumer')
        ids.append(_job_id(producer.job_id if isinstance(producer, FluxSubmission) else producer))
    return ids


def _validate_submission(submission):
    intent = _saved_launch(submission)
    if intent.get('staged_input') is not None:
        from .staged_launch import validate_binding
        validate_binding(intent['staged_input'], placement=intent['resources']['placement'])
    if intent['profile']['broker_starttime'] != _checked(
            ['getattr', 'broker.starttime'], uri=intent['profile']['uri']).strip():
        raise RuntimeError('Flux instance changed; saved job identity cannot be assumed')
    return intent


def validate_dependency(submission: FluxSubmission):
    """Require a saved producer ID from the current standing instance."""
    launch = _validate_submission(submission)
    if launch['profile']['uri'] != _instance_uri():
        raise RuntimeError('saved dependency belongs to another Flux instance')


def validate_launch(submission: FluxSubmission, *, argv, source, resources,
                    afterok=(), environment=None, staged_input=None):
    """Bind application intent to every saved execution setting on resume/merge."""
    launch = _saved_launch(submission)
    if launch.get('staged_input') != staged_input:
        raise ValueError('saved staged-input binding differs from application intent')
    if staged_input is not None:
        from .staged_launch import validate_binding
        validate_binding(staged_input, placement=resources.placement)
    env = _environment(submission.record_dir, environment)
    dependencies = _producer_ids(afterok, launch['profile'])
    if [job_id_number(value) for value in launch['afterok']] != [job_id_number(value) for value in dependencies]:
        raise ValueError('saved dependencies differ from application intent')
    expected = _native_arguments(argv, source,
                                 resources, submission.record_dir,
                                 launch['afterok'], env, staged_input, profile=launch['profile']['profile'])
    profile = launch['profile']['profile']
    if profile in (_PREVIOUS_PROFILE, _LEGACY_PROFILE):
        index = expected.index('-c') + 1
        if len(launch['native_argv']) <= index or not isinstance(launch['native_argv'][index], str):
            raise ValueError('missing saved Flux wrapper')
        saved = launch['native_argv'][index]
        previous = _PREVIOUS_CELESTIA if resources.placement == 'host:celestia' else _PREVIOUS_PAYLOAD
        if bytes_sha256hex(saved.encode()) == previous:
            expected[index] = saved
        elif profile == _PREVIOUS_PROFILE:
            raise ValueError('saved execution differs from previous Flux wrapper')
    if (launch['argv'] != list(argv) or launch['source'] != source
            or launch['resources'] != resources.launch_fields()
            or launch['native_argv'] != expected):
        raise ValueError('saved execution differs from application intent')
    return launch


def verify_native_launch(submission: FluxSubmission, *, max_evidence_bytes, **intent):
    """Bind independent launch intent to the original actual native jobspec.

    Native environments are compared in memory and never included in errors.
    This queries the known ID only; it neither discovers nor submits jobs.
    """
    from .staged_manifest import read_document, decode_document, publish_staged_json
    launch = validate_launch(submission, **intent)
    if _validate_submission(submission) != launch:
        raise ValueError('saved launch changed during native verification')
    args = launch['native_argv']
    uri = launch['profile']['uri']
    expected = decode_document(_checked([args[0], '--dry-run', *args[1:]], uri=uri))
    actual_raw = _checked(['job', 'info', '--original', submission.job_id, 'jobspec'], uri=uri)
    if len(actual_raw.encode()) > max_evidence_bytes:
        raise ValueError('original native jobspec exceeds evidence bound')
    actual = decode_document(actual_raw)
    if actual != expected:
        raise ValueError('original native jobspec differs from selected launch intent')
    retained = submission.record_dir / 'original-jobspec.json'
    try:
        publish_staged_json(retained, actual)
    except FileExistsError:
        raw, _ = read_document(retained, max_evidence_bytes)
        if decode_document(raw) != actual:
            raise ValueError('retained original jobspec changed')
    return launch


def _allocation_ids(value):
    if not isinstance(value, str) or not re.fullmatch(r'[0-9]+(?:-[0-9]+)?(?:,[0-9]+(?:-[0-9]+)?)*', value):
        raise ValueError('invalid native allocation ID set')
    result = set()
    for item in value.split(','):
        ends = [int(part) for part in item.split('-')]
        low, high = ends[0], ends[-1]
        if not 0 <= low <= high < 4096:
            raise ValueError('native allocation ID set exceeds bound')
        members = set(range(low, high + 1))
        if result & members:
            raise ValueError('native allocation repeats IDs')
        result.update(members)
    return result


def _require_allocation(allocation, resources, ranks):
    """Bind admitted counts and physical CPU identity without reading core class."""
    execution = allocation['execution']
    local = socket.gethostname().split('.')[0]
    hosts = allocation_hosts(execution)
    if (len(hosts) != resources.nodes or local not in hosts or len(set(hosts)) != len(hosts)
            or resources.nodes > 1 and set(hosts) != set(resources.placement[5:].split(','))):
        raise ValueError('current native allocation host/rank differs')
    if resources.nodes > 1 and (os.environ.get('FLUX_JOB_NNODES') != str(resources.nodes)
                                or os.environ.get('FLUX_TASK_RANK') != str(hosts.index(local))):
        raise ValueError('Flux task rank differs from the live hostlist')
    allocated = _instance_ranks(allocation)
    if len(allocated) != len(hosts) or not allocated <= ranks:
        raise ValueError('current native allocation rank differs')
    nodes = [node['metadata'] for node in allocation['scheduling']['graph']['nodes']]
    counts = dict(core=resources.cores, memory=resources.memory_gib, gpu=resources.gpus)
    if any(n['rank'] not in allocated for n in nodes if n['type'] in counts):
        raise ValueError('current native resource leaves span ranks')
    rows = sorted(((rank, row) for row in execution['R_lite'] for rank in _allocation_ids(row['rank'])),
                  key=lambda item: item[0])
    for host, (rank, row) in zip(hosts, rows, strict=True):
        leaves = {kind: [n for n in nodes if n['type'] == kind and n['rank'] == rank] for kind in counts}
        if any(len(leaves[k]) != count for k, count in counts.items()):
            raise ValueError('current native allocation differs from admitted resources')
        core_ids = {node['id'] for node in leaves['core']}
        pus = set().union(*(_allocation_ids(node['properties']['os-pus']) for node in leaves['core']))
        if (len(core_ids) != resources.cores or core_ids != _allocation_ids(row['children']['core'])
                or host == local and pus != set(os.sched_getaffinity(0))):
            raise ValueError('current native allocation/affinity differs')


def verify_current_job(*, job_id, record_dir, source):
    """Authenticate current admission before using saved resource claims.

    A missing submit acknowledgement refuses. No receipt race permits trusting
    unverified launch fields, adopting another job or submitting a replacement.
    """
    from .staged_manifest import decode_document, publish_staged_json, read_document
    saved, launch = _read_submission(record_dir)
    if job_id_number(saved.job_id) != job_id_number(job_id) or source != launch['source']:
        raise ValueError('current native job/source differs from saved submission')
    xdg = {'XDG_RUNTIME_DIR': '/run/user/1000'} if '--env=XDG_RUNTIME_DIR=/run/user/1000' in launch['native_argv'] else {}
    settings = xdg | _spill_environment(os.environ)  # the worker's own spill settings must be the saved ones
    resources = FluxResources(**launch['resources'])
    validate_launch(saved, argv=launch['argv'], source=source, resources=resources,
                    afterok=launch['afterok'], environment=settings, staged_input=launch.get('staged_input'))
    uri = _instance_uri()
    events = [_native_document(line) for line in
              _checked(['job', 'eventlog', '--format=json', saved.job_id], uri=uri).splitlines()]
    if not events or any(not isinstance(event, dict) or not isinstance(event.get('name'), str)
                         for event in events):
        raise ValueError('current native execution events unavailable')
    names = {event['name'] for event in events}
    if 'start' not in names or names.intersection(('finish', 'clean')):
        raise ValueError('current native job is not executing')
    scope = '/' + job_unit_name(saved.job_id)
    if not any(line.split(':', 2)[-1].endswith(scope)
               for line in Path('/proc/self/cgroup').read_text().splitlines()):
        raise ValueError('current native process scope differs from selected job')
    allocation = decode_document(_checked(['job', 'info', saved.job_id, 'R'], uri=uri))
    ranks = _instance_ranks(decode_document(_checked(['kvs', 'get', 'resource.R'], uri=uri)))
    _require_allocation(allocation, resources, ranks)
    retained = saved.record_dir / 'active-allocation.json'
    try:
        publish_staged_json(retained, allocation)
    except FileExistsError:
        if decode_document(read_document(retained, 16 << 20)[0]) != allocation:
            raise ValueError('retained active allocation changed')
    return saved, launch


def _query(submission, name, args, errors, *, required=True, timeout=30, preserve=False):
    try:
        result = _flux_run(args, timeout=timeout, uri=_saved_launch(submission)['profile']['uri'])
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        errors.append(f'{name}: {type(exc).__name__}')
        return None
    out = submission.record_dir
    # A bound terminal failure keeps its original native proof. Reconnection
    # still queries fresh facts, retaining its latest response separately.
    retained = name + '.recollection' if preserve else name
    try:
        (out / f'{retained}.json').write_text(result.stdout)
        (out / f'{retained}.stderr').write_text(result.stderr)
        (out / f'{retained}.returncode').write_text(str(result.returncode) + '\n')
    except OSError as exc:
        errors.append(f'{name}: persistence {type(exc).__name__}')
    if required and result.returncode:
        errors.append(f'{name}: query exit {result.returncode}')
        return None
    return result


def ordered_map(fn, items, *, workers=8):
    """Apply ``fn`` on at most ``workers`` threads. Yield the results, or raise the first error, in input order."""
    items = list(items)
    if min(workers, len(items)) <= 1:
        yield from map(fn, items)
        return
    from .io_engine import ordered_io_windows
    windows = ordered_io_windows(items, lambda pool, item: pool.submit(fn, item).result, min(workers, len(items)))
    with closing(windows):
        yield from (value for _, value in windows)


_LIVE_STATES = frozenset(('DEPEND', 'PRIORITY', 'SCHED', 'RUN', 'CLEANUP'))


def job_states(submissions):
    """The native state of each saved job, from one bulk read per Flux instance. A state is a hint, never a verdict.

    An absent job has no fresh evidence: its record is unreadable, or the read failed. It can still run.
    """
    instances, found = {}, {}
    for submission in submissions:
        try:
            profile = _saved_launch(submission)['profile']
            instances.setdefault((profile['uri'], profile['broker_starttime']), {})[job_id_number(submission.job_id)] = submission
        except (OSError, ValueError, KeyError, TypeError, RuntimeError):
            continue
    for (uri, start), jobs in instances.items():
        try:
            rows = _checked(['jobs', '--no-header', '--format={id.dec} {state}', *map(str, jobs)], uri=uri).split()
            # Check the instance after the read. A replaced instance can reuse these IDs.
            if _checked(['getattr', 'broker.starttime'], uri=uri).strip() != start:
                continue
            states = dict(zip(map(int, rows[::2]), rows[1::2], strict=True))
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            continue
        found.update((jobs[number], state) for number, state in states.items() if number in jobs)
    return found


def live_jobs(submissions):
    """The saved jobs whose full evidence can wait, because one bulk read shows them as not finished.

    A job with a staged input or a retained failure is absent, because only collect_job checks those.
    """
    plain = []
    for submission in submissions:
        try:
            if _saved_launch(submission).get('staged_input') is None and _previous_failure(submission) is None:
                plain.append(submission)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError):
            continue
    return {job for job, state in job_states(plain).items() if state in _LIVE_STATES}


def _reap(processes):
    """End the watchers within one shared bound per signal, so that a stuck client cannot hold the caller."""
    for end, bound in (('terminate', 5), ('kill', 1)):
        for process in processes:
            getattr(process, end)()
        deadline, stuck = time.monotonic() + bound, []
        for process in processes:
            try:
                process.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                stuck.append(process)
        processes = stuck


def wait_any(submissions, timeout, *, watchers=32):
    """Wait at most ``timeout`` seconds for a ``clean`` event. True means that one job ended, and nothing more.

    The event is a hint. The caller must collect again, also after False: a watcher can fail, and jobs beyond
    ``watchers`` are not watched. Flux replays a past event, so a job that ended before this call wakes it at once.
    """
    environment = _client_environment()
    cli = environment['PATH'].split(':', 1)[0] + '/flux'
    read, write = os.pipe()
    processes, deadline, output = [], time.monotonic() + timeout, b''
    try:
        try:
            for submission in list(submissions)[:watchers]:
                uri = _saved_launch(submission)['profile']['uri']
                # The CLI's own limit ends a watcher that lost this process.
                processes.append(subprocess.Popen(
                    [cli, 'job', 'wait-event', '--format=json', f'--timeout={timeout + 5}s', submission.job_id, 'clean'],
                    stdin=subprocess.DEVNULL, stdout=write, stderr=subprocess.DEVNULL, env={**environment, 'FLUX_URI': uri}))
        finally:
            os.close(write)
        while True:
            ready, _, _ = select.select([read], [], [], max(0, deadline - time.monotonic()))
            chunk = os.read(read, 4096) if ready else b''
            if not chunk:
                return False  # The bound expired, or every watcher ended without an event.
            output = (output + chunk)[-8192:]
            if re.search(rb'"name": ?"clean"', output):  # Any other output is not an event.
                return True
    finally:
        os.close(read)
        _reap(processes)


def _execution_errors(result, errors):
    if not errors:
        return result
    return replace(result, status=result.status if result.status in _FAILURES else 'unknown',
                   query_error='; '.join([*([result.query_error] if result.query_error else []), *errors]))


def _persist_execution(submission, result, filename='result.json'):
    try:
        _publish_flux_json(submission.record_dir / filename,
            {'schema': 'pq.flux.result.v1', **asdict(result), 'record_dir': str(result.record_dir),
             'launch_sha256': submission.launch_sha256})
    except OSError as exc:
        result = _execution_errors(result, [f'{filename}: persistence {type(exc).__name__}'])
    return result


def _previous_failure(submission):
    """Retain only a locally bound failure observation, never cached success."""
    from .staged_manifest import read_document
    _saved_launch(submission)
    path = submission.record_dir / 'result.json'
    if not path.exists():
        return None
    previous = _native_document(read_document(path, 1 << 20)[0])
    if not isinstance(previous, dict):
        raise ValueError('invalid prior native result')
    if (previous.get('schema') == 'pq.flux.result.v1'
            and previous.get('launch_sha256') == submission.launch_sha256
            and previous.get('record_dir') == str(submission.record_dir)
            and job_id_number(previous['job_id']) == job_id_number(submission.job_id)
            and previous.get('status') in _FAILURES
            and (previous.get('payload_exit') is None or type(previous['payload_exit']) is int)
            and (previous.get('query_error') is None or isinstance(previous['query_error'], str))):
        return ExecutionResult(previous['status'], submission.job_id, submission.record_dir,
                               previous['payload_exit'], previous['query_error'])
    return None


def collect_job(submission: FluxSubmission, *, wait: bool = True) -> ExecutionResult:
    """Collect native facts. Query failures are unknown, never payload failures.

    A negative payload_exit is a POSIX signal. R and redirected log paths are
    retained even for failure; absence before allocation/start is recorded.
    SIGKILL/node loss can prevent scratch cleanup and need owner reconciliation.
    """
    errors, cleanup_errors, events, payload_exit, status = [], [], [], None, 'unknown'
    previous = None
    try:
        previous = _previous_failure(submission)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        errors.append(f'previous observation: {type(exc).__name__}')
    identity_ok = False
    try:
        launch = _validate_submission(submission)
        identity_ok = True
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        errors.append(f'identity: {type(exc).__name__}: {exc}')
    if identity_ok:
        if wait:
            _query(submission, 'wait', ['job', 'wait-event', submission.job_id, 'clean'], errors,
                   timeout=None, preserve=previous is not None)
        raw = _query(submission, 'eventlog', ['job', 'eventlog', '--format=json', submission.job_id], errors,
                     preserve=previous is not None)
        if raw is not None:
            try:
                events = [_native_document(line) for line in raw.stdout.splitlines()]
                if not events or any(not isinstance(e, dict) or not isinstance(e.get('name'), str) for e in events):
                    raise ValueError('missing event names')
            except (ValueError, TypeError):
                errors.append('eventlog: invalid JSON/events')
                events = []
        names = {event['name'] for event in events}
        finishes = [event for event in events if event['name'] == 'finish']
        waitstatus = None
        if len(finishes) > 1:
            errors.append('eventlog: multiple finish events')
        elif finishes:
            try:
                value = finishes[0]['context']['status']
                if type(value) is not int or not 0 <= value <= 0xffff:
                    raise ValueError('invalid waitstatus')
                payload_exit = os.waitstatus_to_exitcode(value)
                waitstatus = value
            except (KeyError, ValueError, TypeError):
                errors.append('eventlog: invalid payload waitstatus')
        allocated = 'alloc' in names
        raw_r = _query(submission, 'R', ['job', 'info', submission.job_id, 'R'], errors, required=allocated,
                       preserve=previous is not None)
        if allocated and raw_r is not None:
            try:
                _instance_ranks(_native_document(raw_r.stdout))
            except (ValueError, KeyError, TypeError):
                errors.append('R: invalid allocation JSON')
        if 'clean' in names:
            raw_status = _query(submission, 'status', ['job', 'status', '--json', '--exception-exit-code=125',
                                                       submission.job_id], errors, required=False,
                                preserve=previous is not None)
            try:
                native = _native_document(raw_status.stdout) if raw_status is not None else None
                if (not isinstance(native, dict) or type(native.get('id')) is not int or
                        native['id'] != job_id_number(submission.job_id) or
                        type(native.get('exception_occurred')) is not bool or
                        type(native.get('result')) is not int or native['result'] not in (1, 2, 4, 8)):
                    raise ValueError('missing native result')
                if native['result'] != 1 and raw_status.returncode == 0:
                    raise ValueError('native result/query exit disagreement')
                reported = native.get('waitstatus')
                if reported is not None and finishes and (type(reported) is not int or reported != waitstatus):
                    errors.append('eventlog: waitstatus conflicts with native status')
                exceptions = [e.get('context', {}) for e in events if e['name'] == 'exception']
                if any(e.get('type') == 'dependency' for e in exceptions):
                    status = 'dependency-failed'
                elif native['result'] == 4:
                    status = 'canceled'
                elif (native['result'] == 1 and waitstatus == 0 and raw_status.returncode == 0
                      and native['exception_occurred'] is False
                      and not any(e.get('severity') == 0 for e in exceptions)):
                    if {'alloc', 'start'} <= names:
                        status = 'succeeded'
                    else:
                        errors.append('eventlog: success requires alloc and start')
                elif (native['result'] in (2, 8) or
                      (native['exception_occurred'] and raw_status.returncode != 0)):
                    status = 'failed'
                else:
                    errors.append('status: inconsistent native result')
            except (ValueError, TypeError, KeyError):
                errors.append('status: invalid/missing native result JSON')
        elif events:
            status = 'running'
        if 'start' in names and 'clean' in names:
            try:
                from .staged_manifest import read_document
                resources = FluxResources(**launch['resources'])
                hosts = resources.placement[5:].split(',') if resources.nodes > 1 else ['']
                containers = False
                if resources.nodes > 1:
                    handles = ('container.json', 'container.cid')
                    if any((submission.record_dir / name).exists() for name in handles):
                        raise ValueError('shared container handle in a multi-node job')
                    containers = any((submission.record_dir / host / name).exists() for host in hosts for name in handles)
                for host in hosts:
                    directory = submission.record_dir / host
                    scratch = _native_document(read_document(directory / 'scratch.json', 1 << 20)[0])
                    cleanup = _native_document(read_document(directory / 'cleanup.json', 1 << 20)[0])
                    if (host and scratch['host'] != host or
                            job_id_number(scratch['job_id']) != job_id_number(submission.job_id) or
                            job_id_number(cleanup['job_id']) != job_id_number(submission.job_id) or
                            cleanup['path'] != scratch['path'] or cleanup['removed'] is not True or
                            cleanup['process_group_empty'] is not True):
                        raise ValueError('scratch cleanup unverified')
                    if containers:
                        record = _native_document(read_document(directory / 'container.json', 1 << 20)[0])
                        if (job_id_number(record['job_id']) != job_id_number(submission.job_id)
                                or record['launch_sha256'] != submission.launch_sha256
                                or record['cidfile'] != str(directory / 'container.cid') or record['removed'] is not True):
                            raise ValueError('container cleanup unverified')
            except (OSError, ValueError, KeyError, TypeError):
                cleanup_errors.append('scratch: cleanup unverified; reconcile owned descendants and path')
    for name in ('stdout', 'stderr'):
        if not (submission.record_dir / name).exists():
            try:
                (submission.record_dir / f'{name}.missing').write_text('No redirected payload stream observed.\n')
            except OSError as exc:
                errors.append(f'{name}: persistence {type(exc).__name__}')
    result = ExecutionResult(status, submission.job_id, submission.record_dir, payload_exit)
    if previous is not None:
        if status not in _FAILURES:
            errors.append('fresh native failure observation unavailable; retained failure is historical')
        if status in _FAILURES and (status, payload_exit) != (previous.status, previous.payload_exit):
            errors.append('native failure observations conflict; reconcile retained evidence')
        result = previous
    return _persist_execution(submission, _execution_errors(result, [*errors, *cleanup_errors]))


def job_timeline(submission: FluxSubmission):
    """The first UTC time of each native event, the host and the memory peak, from the evidence that collect_job retained.

    This is telemetry: absent or damaged evidence gives fewer facts, never a verdict.
    """
    times, facts = {}, {}
    try:
        for line in (submission.record_dir / 'eventlog.json').read_text().splitlines():
            event = _native_document(line)
            if type(event.get('timestamp')) in (int, float):
                times.setdefault(event['name'], event['timestamp'])
    except (OSError, ValueError, KeyError, AttributeError):
        pass
    try:
        scratch = _native_document((submission.record_dir / 'scratch.json').read_text())
        facts = {'host': scratch['host'], 'memory_peak_bytes': scratch.get('memory_peak_bytes')}
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return {'native': times, **facts}


def require_stopped_job(submission: FluxSubmission, *, expected_launch):
    """Authenticate a known launch and fresh terminal facts before mutation."""
    verify_native_launch(submission, max_evidence_bytes=64 << 20,
        **{**expected_launch, 'resources': FluxResources(**expected_launch['resources'])})
    execution = collect_job(submission, wait=False)
    if execution.status not in {'succeeded', *_FAILURES} or execution.query_error:
        raise RuntimeError('native producer scope is not verified stopped')
    return execution


def cancel_job(submission: FluxSubmission) -> ExecutionResult:
    """Cancel the saved native ID and collect its actual terminal verdict."""
    try:
        _validate_submission(submission)
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        result = ExecutionResult('unknown', submission.job_id, submission.record_dir)
        try:
            result = _previous_failure(submission) or result
        except (OSError, ValueError, KeyError, TypeError, RuntimeError):
            pass
        result = _execution_errors(result, [f'cancel identity: {type(exc).__name__}: {exc}'])
        return _persist_execution(submission, result, 'cancel-result.json')
    errors = []
    _query(submission, 'cancel', ['cancel', submission.job_id], errors)
    result = collect_job(submission)
    if errors:
        result = _persist_execution(submission, _execution_errors(result, errors), 'cancel-result.json')
    return result
