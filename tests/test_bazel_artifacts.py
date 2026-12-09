"""Remote cutover children never receive credentials; uploads require a full scan."""
from __future__ import annotations

import errno
import hashlib
import io
import json
import os
import platform
import subprocess
import tarfile
import tempfile
from pathlib import Path

import pytest

from tools.ci import bazel_artifacts as artifacts

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def isolated_runtime_home(tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path / 'runner-home'))
    monkeypatch.setenv('PYTHONDONTWRITEBYTECODE', '')


@pytest.fixture
def controlled_scan_runtime(monkeypatch):
    """Isolate runtime admission; native 3.14 behavior has its own explicit step."""
    monkeypatch.setattr(artifacts, 'scan_runtime_available', lambda: True)


def test_children_get_only_the_declared_nonsecret_environment():
    source = {'PATH': '/usr/bin', 'HOME': '/private/home', 'TMPDIR': '/private/tmp',
              'LANG': 'C.UTF-8', 'BUILDBUDDY_API_KEY': 'bb-sentinel',
              'MERGIFY_TOKEN': 'mergify-sentinel', 'OTHER_API_KEY': 'other-sentinel',
              'GITHUB_TOKEN': 'github-sentinel', 'UNRELATED_SECRET': 'unrelated-sentinel',
              'LD_PRELOAD': '/untrusted/loader', 'PYTHONPATH': '/untrusted/modules',
              'PYTHONDONTWRITEBYTECODE': ''}
    assert artifacts.child_environment(source) == {
        'PATH': '/usr/bin', 'HOME': '/private/home', 'TMPDIR': '/private/tmp',
        'LANG': 'C.UTF-8', 'PYTHONDONTWRITEBYTECODE': '1'}
    assert source['BUILDBUDDY_API_KEY'] == 'bb-sentinel'


def test_an_absent_required_key_refuses_an_upload(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv('PQ_TEST_SCAN_KEY', raising=False)
    (tmp_path / 'result.json').write_text('{}')
    assert artifacts.scan_upload(tmp_path, ['PQ_TEST_SCAN_KEY']) == 75
    assert 'PQ_TEST_SCAN_KEY' in capsys.readouterr().out


def test_an_empty_required_key_refuses_an_upload(tmp_path, monkeypatch):
    monkeypatch.setenv('PQ_TEST_SCAN_KEY', '')
    assert artifacts.scan_upload(tmp_path, ['PQ_TEST_SCAN_KEY']) == 75


def test_the_exact_upload_directory_is_scanned(tmp_path, monkeypatch, controlled_scan_runtime):
    monkeypatch.setenv('PQ_TEST_SCAN_KEY', 'only-the-upload-sentinel')
    private = tmp_path / 'private'
    upload = tmp_path / 'upload'
    private.mkdir()
    upload.mkdir()
    (private / 'raw-diagnostics').write_text(os.environ['PQ_TEST_SCAN_KEY'])
    (upload / 'result.json').write_text('{}')
    assert artifacts.scan_upload(upload, ['PQ_TEST_SCAN_KEY']) == 0
    (upload / 'nested').mkdir()
    (upload / 'nested' / 'leak.txt').write_text(os.environ['PQ_TEST_SCAN_KEY'])
    assert artifacts.scan_upload(upload, ['PQ_TEST_SCAN_KEY']) == 1


def test_encoded_leaks_fail_without_printing_the_sentinel(tmp_path, monkeypatch, capsys, controlled_scan_runtime):
    import base64
    monkeypatch.setenv('PQ_TEST_SCAN_KEY', 'encoded-upload-sentinel')
    encoded = base64.b64encode(os.environ['PQ_TEST_SCAN_KEY'].encode()).decode()
    (tmp_path / 'result.json').write_text(encoded)
    assert artifacts.scan_upload(tmp_path, ['PQ_TEST_SCAN_KEY']) == 1
    output = capsys.readouterr().out
    assert 'secret detected' in output
    assert os.environ['PQ_TEST_SCAN_KEY'] not in output
    assert encoded not in output


def test_missing_upload_directory_cannot_pass_scan(tmp_path, monkeypatch):
    monkeypatch.setenv('PQ_TEST_SCAN_KEY', 'scan-sentinel')
    assert artifacts.scan_upload(tmp_path / 'absent', ['PQ_TEST_SCAN_KEY']) == 75


@pytest.mark.parametrize('name,payload', [
    ('execution_log.binpb.zst', b'\x28\xb5\x2f\xfd'),
    ('diagnostics.zip', b'PK\x03\x04'),
    ('diagnostics.xz', b'\xfd7zXZ\x00'),
    ('diagnostics.bz2', b'BZh9'),
    ('renamed.json', b'PK\x03\x04'),
])
def test_upload_set_refuses_diagnostics_and_disguised_binary(tmp_path, monkeypatch, name, payload, controlled_scan_runtime):
    monkeypatch.setenv('PQ_TEST_SCAN_KEY', 'upload-format-sentinel')
    (tmp_path / 'gate-result.json').write_text('{}')
    (tmp_path / name).write_bytes(payload)
    assert artifacts.scan_upload(tmp_path, ['PQ_TEST_SCAN_KEY']) == 75
    # Rejected evidence remains private; callers must not publish this directory.
    assert (tmp_path / name).read_bytes() == payload


def test_zero_exit_with_not_scanned_diagnostics_refuses_upload(tmp_path, monkeypatch, capsys, controlled_scan_runtime):
    monkeypatch.setenv('PQ_TEST_SCAN_KEY', 'incomplete-scan-sentinel')
    (tmp_path / 'gate-result.json').write_text('{}')
    def partial_scan(argv):
        print('private/path: future format: not scanned')
        return 0
    monkeypatch.setattr(artifacts.scanner, 'main', partial_scan)
    assert artifacts.scan_upload(tmp_path, ['PQ_TEST_SCAN_KEY']) == 75
    assert 'private/path' not in capsys.readouterr().out


def test_scan_requires_python_314_even_for_plain_receipts(tmp_path, monkeypatch):
    import sys
    monkeypatch.setenv('PQ_TEST_SCAN_KEY', 'runtime-scan-sentinel')
    (tmp_path / 'gate-result.json').write_text('{}')
    monkeypatch.setattr(sys, 'version_info', (3, 12, 0))
    assert artifacts.scan_upload(tmp_path, ['PQ_TEST_SCAN_KEY']) == 75


def test_scanner_core_remains_byte_identical_to_pr_a():
    assert hashlib.sha256((ROOT / 'tools/ci/check_no_secret_leak.py').read_bytes()).hexdigest() == 'a7c88079f0b2558d24d68f7eef2d0824a9b32def42db49c733dc7a905f136eb2'


@pytest.mark.parametrize('machine', ['x86_64', 'aarch64'])
def test_scanner_bootstrap_uses_verified_python_without_pip(runtime_archive, monkeypatch, capsys, machine):
    payload, digest = runtime_archive
    monkeypatch.setattr(platform, 'machine', lambda: machine)
    monkeypatch.setitem(artifacts.PYTHON_RUNTIME_PINS, machine, artifacts.PYTHON_RUNTIME_PINS['x86_64'])
    monkeypatch.setenv('BUILDBUDDY_API_KEY', 'bootstrap-private-sentinel')
    calls = []
    def fetch(url):
        calls.append(url)
        assert f'{machine}-unknown-linux-gnu-install_only_stripped.tar.gz' in url
        assert 'bootstrap-private-sentinel' not in url
        return payload
    def forbidden_child(*args, **kwargs):
        pytest.fail('runtime bootstrap must not launch a pip or installer child')
    monkeypatch.setattr('subprocess.run', forbidden_child)
    def replace_interpreter(executable, argv):
        assert 'Scanner runtime verified: pinned Python 3.14.0' in capsys.readouterr().out
        assert f'cpython-3.14-v1-{machine}-{digest}' in Path(executable).parts
        assert Path(executable).read_bytes() == b'fixture!'
        assert argv == [executable, '-B', *artifacts.sys.argv]
        assert os.environ['BUILDBUDDY_API_KEY'] == 'bootstrap-private-sentinel'
        assert os.environ['PYTHONDONTWRITEBYTECODE'] == '1'
        raise SystemExit(0)
    with pytest.raises(SystemExit, match='0'):
        artifacts.require_scan_python(fetch=fetch, execute=replace_interpreter)
    assert len(calls) == 1


def test_scanner_bootstrap_is_a_noop_on_python314(monkeypatch):
    monkeypatch.setattr(artifacts.sys, 'version_info', (3, 14, 0))
    def forbidden_bootstrap(*args, **kwargs):
        pytest.fail('Python 3.14 must not bootstrap again')
    artifacts.require_scan_python(fetch=forbidden_bootstrap, execute=forbidden_bootstrap)


@pytest.mark.parametrize('failure', ['download', 'integrity', 'extract', 'executable', 'platform'])
def test_scanner_bootstrap_refuses_unverified_runtime_without_private_diagnostics(
        monkeypatch, capsys, failure):
    monkeypatch.setattr(artifacts.sys, 'version_info', (3, 12, 0))
    monkeypatch.setattr(platform, 'system', lambda: 'Linux')
    monkeypatch.setattr(platform, 'machine', lambda: 'unknown' if failure == 'platform' else 'x86_64')
    payload = b'not-a-runtime-archive'
    if failure == 'executable':
        archive = io.BytesIO()
        with tarfile.open(fileobj=archive, mode='w:gz'):
            pass
        payload = archive.getvalue()
    if failure in ('extract', 'executable'):
        monkeypatch.setitem(artifacts.PYTHON_RUNTIME_PINS, 'x86_64', (artifacts.bytes_sha256hex(payload), ''))
    if failure == 'integrity':
        monkeypatch.setattr(tarfile, 'open', lambda *args, **kwargs: pytest.fail('Unverified archive was opened.'))
    def fetch(url):
        if failure == 'download':
            raise OSError('private-path-and-query')
        return payload
    def forbidden_exec(*args):
        pytest.fail('unverified runtime must never execute')
    with pytest.raises(RuntimeError, match='Python 3.14') as error:
        artifacts.require_scan_python(fetch=fetch, execute=forbidden_exec)
    assert 'private-path-and-query' not in str(error.value)
    output = capsys.readouterr()
    assert failure in output.err
    assert 'private-path-and-query' not in output.err + output.out


@pytest.mark.parametrize('role', ['planner', 'shard', 'merger', 'post-merge'])
def test_cli_refusal_names_a_fixed_phase_without_exception_values(tmp_path, monkeypatch, capsys, role):
    from tools.ci import bazel_gate, bazel_selection, remote_gate
    upload = tmp_path / 'upload'
    monkeypatch.setenv('BUILDBUDDY_ARTIFACTS_DIRECTORY', str(upload))
    def unavailable_runtime():
        raise RuntimeError('private-path-token-and-query')
    monkeypatch.setattr(bazel_gate.artifacts, 'require_scan_python', unavailable_runtime)
    mode = 'main' if role == 'post-merge' else 'pr'
    if role == 'planner':
        code = bazel_selection.main(['plan', '--mode', mode, '--base', 'b' * 40,
            '--head', 'a' * 40, '--branch', 'runtime-proof'])
    elif role == 'shard':
        code = bazel_gate.main(['shard'])
    else:
        code = remote_gate.main([mode, '--base', 'b' * 40, '--head', 'a' * 40,
            '--branch', 'runtime-proof', '--output', str(upload)])
    assert code == 75 and list(upload.iterdir()) == []
    output = capsys.readouterr()
    category = ' category=runtime;' if role == 'shard' else ''
    assert 'refused at scanner-runtime;' + category + ' upload refused' in output.err
    assert 'private-path-token-and-query' not in output.err + output.out


@pytest.fixture(scope='module')
def runtime_archive_bytes():
    # Match the observed 34,580,370-byte archive transfer and truncated shape.
    source = io.BytesIO()
    with tarfile.open(fileobj=source, mode='w:gz') as bundle:
        for name, mode, data in [('bin/python3.14', 0o755, b'fixture!'), ('lib/scanner.py', 0o644, b'# scanner\n')]:
            item = tarfile.TarInfo(f'python/{name}')
            item.size, item.mode = len(data), mode
            bundle.addfile(item, io.BytesIO(data))
        link = tarfile.TarInfo('python/bin/python3')
        link.type, link.linkname = tarfile.SYMTYPE, 'python3.14'
        bundle.addfile(link)
    raw = source.getvalue().ljust(34580370, b'\0')
    archive_digest = hashlib.sha256(raw).hexdigest()
    entries = {
        'python': ['dir'], 'python/bin': ['dir'], 'python/lib': ['dir'],
        'python/bin/python3.14': ['file', 0o755, hashlib.sha256(b'fixture!').hexdigest()],
        'python/bin/python3': ['link', 'python3.14'],
        'python/lib/scanner.py': ['file', 0o644, hashlib.sha256(b'# scanner\n').hexdigest()],
    }
    manifest = json.dumps({'archive_sha256': archive_digest, 'entries': entries},
                          sort_keys=True, separators=(',', ':')).encode()
    return raw, (archive_digest, hashlib.sha256(manifest).hexdigest())


@pytest.fixture
def runtime_archive(monkeypatch, runtime_archive_bytes):
    raw, pin = runtime_archive_bytes
    monkeypatch.setattr(artifacts.sys, 'version_info', (3, 12, 0))
    monkeypatch.setattr(platform, 'system', lambda: 'Linux')
    monkeypatch.setattr(platform, 'machine', lambda: 'x86_64')
    monkeypatch.setattr(artifacts, 'PYTHON_RUNTIME_PINS', {'x86_64': pin})
    return raw, pin[0]


def test_warm_bootstrap_reuses_extracted_runtime(runtime_archive, monkeypatch):
    raw, _ = runtime_archive
    paths = []

    def execute(path, argv):
        assert Path(path).read_bytes() == b'fixture!'
        paths.append(path)
        raise SystemExit(0)

    def refuse_extract(*args, **kwargs):
        pytest.fail('Warm scanner bootstrap extracted the archive again.')

    with pytest.raises(SystemExit):
        artifacts.require_scan_python(fetch=lambda url: raw, execute=execute)
    monkeypatch.setattr(tarfile.TarFile, 'extractall', refuse_extract)
    with pytest.raises(SystemExit):
        artifacts.require_scan_python(fetch=lambda url: pytest.fail('Unexpected download.'), execute=execute)
    assert paths == [paths[0], paths[0]]


def bootstrap_fixture(fetch):
    def execute(path, argv):
        executable = Path(path)
        assert executable.read_bytes() == b'fixture!'
        assert os.access(executable, os.X_OK)
        assert executable.with_name('python3').readlink() == Path('python3.14')
        library = executable.parents[1] / 'lib/scanner.py'
        assert library.is_file()
        assert library.read_bytes() == b'# scanner\n'
        assert library.stat().st_mode & 0o777 == 0o644
        raise SystemExit(executable)

    with pytest.raises(SystemExit) as done:
        artifacts.require_scan_python(fetch=fetch, execute=execute)
    return done.value.code


def test_planner_child_keeps_the_extracted_runtime_warm(runtime_archive, monkeypatch):
    raw, _ = runtime_archive
    runtime = bootstrap_fixture(lambda url: raw)
    library = runtime.parents[1] / 'lib'
    subprocess.run([artifacts.sys.executable, '-c',
                    'import sys; sys.path.insert(0, sys.argv[1]); import scanner; '
                    'assert scanner.__file__ == sys.argv[1] + "/scanner.py"', str(library)],
                   env=artifacts.child_environment(), check=True)
    assert not list(runtime.parents[2].rglob('__pycache__'))

    def forbidden(*args, **kwargs):
        pytest.fail('Planner child made the runtime cache cold.')

    monkeypatch.setattr(tarfile.TarFile, 'extractall', forbidden)
    assert bootstrap_fixture(forbidden) == runtime
    for directory, _, _ in os.walk(runtime.parents[2]):
        assert Path(directory).stat().st_mode & 0o777 == 0o500


@pytest.mark.parametrize('warm', [False, True])
@pytest.mark.parametrize('upload_inside_cache', [False, True])
def test_runtime_cache_refuses_upload_overlap(runtime_archive, monkeypatch, warm, upload_inside_cache):
    raw, _ = runtime_archive
    if warm:
        bootstrap_fixture(lambda url: raw)
    home = Path.home()
    upload = home / '.cache/prismaquant/scan-runtime/upload' if upload_inside_cache else home
    upload.mkdir(parents=True, exist_ok=True)
    sentinel = upload / 'result.json'
    sentinel.write_bytes(b'{}\n')
    before = set(upload.rglob('*'))
    monkeypatch.setenv('BUILDBUDDY_ARTIFACTS_DIRECTORY', str(upload))

    def forbidden(*args):
        pytest.fail('The overlapping cache must remain unused.')

    with pytest.raises(RuntimeError, match='upload refused'):
        artifacts.require_scan_python(fetch=forbidden, execute=forbidden)
    assert set(upload.rglob('*')) == before
    assert sentinel.read_bytes() == b'{}\n'


@pytest.mark.parametrize('damage', [
    'truncated', 'missing', 'extra', 'link', 'mode', 'no-exec', 'root-link',
    'fifo', 'hard-link', 'group-write', 'directory-write',
])
def test_bootstrap_rebuilds_damaged_runtime(runtime_archive, tmp_path, damage):
    raw, digest = runtime_archive
    executable = bootstrap_fixture(lambda url: raw)
    install = executable.parents[2]
    library = install / 'python/lib/scanner.py'
    extra = library.with_name('sitecustomize.py')
    preserved = tmp_path / 'preserved'
    directory = executable.parent if damage == 'link' else library.parent
    directory.chmod(0o700)
    if damage == 'truncated':
        library.write_bytes(b'#')
    elif damage == 'missing':
        library.unlink()
    elif damage == 'extra':
        extra.write_bytes(b'# extra file\n')
    elif damage == 'link':
        link = executable.with_name('python3')
        link.unlink()
        link.symlink_to('../lib/scanner.py')
    elif damage == 'mode':
        library.chmod(0o600)
    elif damage == 'no-exec':
        executable.chmod(0o644)
    elif damage == 'root-link':
        directory.chmod(0o500)
        install.chmod(0o700)
        install.rename(preserved)
        preserved.chmod(0o500)
        install.symlink_to(preserved, target_is_directory=True)
    elif damage == 'fifo':
        library.unlink()
        os.mkfifo(library)
    elif damage == 'hard-link':
        os.link(library, preserved)
    elif damage == 'group-write':
        library.chmod(0o664)
    if damage != 'root-link':
        directory.chmod(0o520 if damage == 'directory-write' else 0o500)

    assert bootstrap_fixture(lambda url: pytest.fail('The verified archive must be reused.')) == executable
    assert not install.is_symlink()
    assert not extra.exists()
    assert {part.name for part in install.parent.iterdir()} == {install.name, digest + '.tar.gz'}
    if damage == 'root-link':
        assert (preserved / 'python/lib/scanner.py').read_bytes() == b'# scanner\n'
        assert preserved.stat().st_mode & 0o777 == 0o500
    if damage == 'hard-link':
        assert preserved.read_bytes() == b'# scanner\n'
        assert preserved.stat().st_nlink == 1


@pytest.mark.parametrize('legacy_mode', [0o775, 0o2770])
def test_bootstrap_repairs_owned_cache_and_cleans_stale_stage(runtime_archive, legacy_mode):
    raw, _ = runtime_archive
    cache = Path.home() / '.cache/prismaquant/scan-runtime'
    stale = cache / '.runtime-interrupted' / 'tree'
    stale.mkdir(parents=True)
    (stale / 'partial').write_text('discarded')
    stale.chmod(0o500)
    stale.parent.chmod(0o500)
    cache.chmod(legacy_mode)

    assert cache in bootstrap_fixture(lambda url: raw).parents
    assert cache.stat().st_mode & 0o7777 == 0o700
    assert not stale.parent.exists()


@pytest.mark.parametrize('unsafe', ['foreign-uid', 'symlink', 'archive-fifo'])
def test_bootstrap_refuses_unsafe_cache_paths(runtime_archive, tmp_path, monkeypatch, capsys, unsafe):
    _, digest = runtime_archive
    cache = Path.home() / '.cache/prismaquant/scan-runtime'
    cache.parent.mkdir(parents=True)
    target = tmp_path / 'target' if unsafe == 'symlink' else cache
    target.mkdir()
    target.chmod(0o750)
    if unsafe == 'foreign-uid':
        monkeypatch.setattr(artifacts.os, 'getuid', lambda: target.stat().st_uid + 1)
    elif unsafe == 'symlink':
        cache.symlink_to(target, target_is_directory=True)
    else:
        os.mkfifo(cache / (digest + '.tar.gz'))
    before = set(target.iterdir())

    def forbidden(*args):
        pytest.fail('An unsafe cache path must prevent downloads and execution.')

    with pytest.raises(RuntimeError, match='upload refused'):
        artifacts.require_scan_python(fetch=forbidden, execute=forbidden)
    phase = 'download' if unsafe == 'archive-fifo' else 'cache'
    assert f'bootstrap refused at {phase}\n' in capsys.readouterr().err
    assert set(target.iterdir()) == before
    if unsafe != 'archive-fifo':
        assert target.stat().st_mode & 0o777 == 0o750


@pytest.mark.parametrize('fault,failures,passes,attempts', [
    ('truncated', 1, True, 2), ('truncated', 2, True, 3),
    ('truncated', 3, False, 3), ('deadline', 1, False, 1),
    ('nontruncation', 1, False, 1),
])
def test_runtime_archive_truncation_guard_at_bootstrap_boundary(
        runtime_archive, tmp_path, monkeypatch, capsys, fault, failures, passes, attempts):
    import http.client
    from types import SimpleNamespace
    raw, digest = runtime_archive
    upload = tmp_path / 'upload'
    upload.mkdir()
    monkeypatch.setenv('BUILDBUDDY_ARTIFACTS_DIRECTORY', str(upload))
    monkeypatch.setenv('BUILDBUDDY_API_KEY', 'private-bootstrap-sentinel')
    state = SimpleNamespace(calls=0, elapsed=0., sleeps=[], executions=0)

    def sleep(seconds):
        state.sleeps.append(seconds)
        state.elapsed += seconds

    monkeypatch.setattr(artifacts, 'time', SimpleNamespace(
        monotonic=lambda: state.elapsed, sleep=sleep), raising=False)

    class Response(io.BytesIO):
        headers = {'Content-Length': str(len(raw))}

        def read1(self, *args):
            return self.read(*args)

        def read(self, *args):
            if state.calls <= failures:
                if fault == 'nontruncation':
                    raise ConnectionResetError('private-bootstrap-sentinel')
                if fault == 'deadline':
                    state.elapsed = 120.
                raise http.client.IncompleteRead(raw[:31522816], 3057554)
            return super().read(*args)

    def download(url, timeout):
        state.calls += 1
        assert 'private-bootstrap-sentinel' not in url
        assert 0 < timeout <= 120
        return Response(raw)

    def execute(executable, argv):
        state.executions += 1
        assert Path(executable).read_bytes() == b'fixture!'
        raise SystemExit(0)

    monkeypatch.setattr(artifacts, 'open_runtime_url', download)
    if passes:
        with pytest.raises(SystemExit) as done:
            artifacts.require_scan_python(execute=execute)
        assert done.value.code == 0
    else:
        with pytest.raises(RuntimeError, match='Python 3.14'):
            artifacts.require_scan_python(execute=execute)
    assert state.calls == attempts
    assert state.executions == int(passes)
    assert state.elapsed <= 120
    assert len(state.sleeps) == (attempts - 1 if fault == 'truncated' else 0)
    assert list(upload.iterdir()) == []
    captured = capsys.readouterr()
    assert 'private-bootstrap-sentinel' not in captured.out + captured.err
    assert 'IncompleteRead(' not in captured.out + captured.err
    if not passes and fault != 'nontruncation':
        assert captured.err == (f'Scanner runtime bootstrap refused at download; '
                                f'category=incomplete-read; attempts={attempts}\n')


@pytest.mark.parametrize('machine', ['x86_64', 'aarch64'])
def test_runtime_archive_cache_verifies_every_hit_and_refetches_corruption(
        runtime_archive, monkeypatch, machine):
    raw, digest = runtime_archive
    monkeypatch.setattr(platform, 'machine', lambda: machine)
    monkeypatch.setitem(artifacts.PYTHON_RUNTIME_PINS, machine, artifacts.PYTHON_RUNTIME_PINS['x86_64'])
    calls = []

    def fetch(url):
        calls.append(url)
        return raw

    def execute(path, argv):
        assert Path(path).read_bytes() == b'fixture!'
        # Extracted executable corruption must not become a trusted cache hit.
        Path(path).write_bytes(b'changed!')
        raise SystemExit(0)

    for _ in range(2):
        with pytest.raises(SystemExit):
            artifacts.require_scan_python(fetch=fetch, execute=execute)
    assert len(calls) == 1
    cache = list((Path.home() / '.cache/prismaquant/scan-runtime').glob('*.tar.gz'))
    assert len(cache) == 1
    assert cache[0].name == digest + '.tar.gz'
    assert cache[0].read_bytes() == raw
    cache[0].write_bytes(b'corrupt cache')
    with pytest.raises(SystemExit):
        artifacts.require_scan_python(fetch=fetch, execute=execute)
    assert len(calls) == 2
    assert cache[0].read_bytes() == raw


def test_runtime_concurrent_workers_publish_only_one_complete_tree(
        runtime_archive, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    raw, digest = runtime_archive
    start = Barrier(2)
    cache = Path.home() / '.cache/prismaquant/scan-runtime'
    install = cache / f'cpython-3.14-v1-x86_64-{digest}'
    archive = cache / (digest + '.tar.gz')
    flock = artifacts.fcntl.flock
    extractall = tarfile.TarFile.extractall
    staged = []
    downloads = []

    def lock(fd, operation):
        start.wait(timeout=15)
        flock(fd, operation)

    def extract(bundle, path, **kwargs):
        assert archive.read_bytes() == raw
        assert Path(path).parent == install.parent
        extractall(bundle, path, **kwargs)
        assert (Path(path) / 'python/lib/scanner.py').read_bytes() == b'# scanner\n'
        assert not install.exists()
        staged.append(path)

    def fetch(url):
        downloads.append(url)
        return raw

    monkeypatch.setattr(artifacts.fcntl, 'flock', lock)
    monkeypatch.setattr(tarfile.TarFile, 'extractall', extract)
    with ThreadPoolExecutor(max_workers=2) as pool:
        workers = [pool.submit(bootstrap_fixture, fetch) for _ in range(2)]
        assert [worker.result(timeout=20) for worker in workers] == [install / 'python/bin/python3.14'] * 2
    assert len(staged) == 1
    assert len(downloads) == 1
    assert set(cache.iterdir()) == {archive, install}


def test_runtime_slow_drip_refuses_within_original_wall_deadline(
        runtime_archive, monkeypatch, tmp_path, capsys):
    import threading
    import time
    from http.server import BaseHTTPRequestHandler, HTTPServer
    raw, digest = runtime_archive
    stop = threading.Event()
    requests = []

    class SlowDrip(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            self.send_response(200)
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            start, sent = time.monotonic(), 0  # Each read is fast; the body takes longer than the 2 s wall.
            try:
                while time.monotonic() - start < 6:
                    self.wfile.write(raw[sent:sent + 1])
                    self.wfile.flush()
                    sent += 1
                    if stop.wait(0.25):
                        return
                self.wfile.write(raw[sent:])
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *_):
            pass

    server = HTTPServer(('127.0.0.1', 0), SlowDrip)
    thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.01}, daemon=True)
    thread.start()
    url = f'http://127.0.0.1:{server.server_port}/pinned-runtime'
    started = time.monotonic()
    try:
        with pytest.raises(artifacts.RuntimeDownloadError):
            artifacts.download_runtime_archive(url, None, wall=2)
    finally:
        elapsed = time.monotonic() - started
        stop.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    assert not thread.is_alive()
    assert 1 <= elapsed <= 3.5
    assert artifacts.download_runtime_archive.__defaults__ == (120,)  # production keeps the 120 s wall
    assert requests == ['/pinned-runtime']
    assert not list((Path.home() / '.cache').rglob('*.tar.gz'))
    assert not (tmp_path / 'upload').exists()
    assert capsys.readouterr() == ('', '')


def test_runtime_proxy_connect_refreshes_budget_before_tls_handshake(
        monkeypatch, capsys):
    import ssl
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from types import SimpleNamespace
    state = SimpleNamespace(elapsed=0., handshakes=0)
    monkeypatch.setattr(artifacts, 'time', SimpleNamespace(
        monotonic=lambda: state.elapsed, sleep=lambda _: None))

    class Proxy(BaseHTTPRequestHandler):
        def do_CONNECT(self):
            self.wfile.write(b'HTTP/1.0 200 Connection established\r\n\r\n')
            self.wfile.flush()

        def log_message(self, *_):
            pass

    server = HTTPServer(('127.0.0.1', 0), Proxy)
    thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.01}, daemon=True)
    thread.start()
    readinto = artifacts.RuntimeDeadlineReader.readinto

    def delayed_headers(reader, buffer):
        received = readinto(reader, buffer)
        if received:
            state.elapsed = 119.
        return received

    def stalled_tls(context, sock, **kwargs):
        state.handshakes += 1
        assert 0 < sock.gettimeout() <= 1, 'TLS inherited a stale CONNECT timeout'
        raise TimeoutError('private-handshake-sentinel')

    monkeypatch.setattr(artifacts.RuntimeDeadlineReader, 'readinto', delayed_headers)
    monkeypatch.setattr(ssl.SSLContext, 'wrap_socket', stalled_tls)
    monkeypatch.setattr(artifacts.urllib.request, 'getproxies', lambda: {
        'https': f'http://127.0.0.1:{server.server_port}'})
    monkeypatch.setattr(artifacts.urllib.request, 'proxy_bypass', lambda host: False)
    try:
        with pytest.raises((artifacts.RuntimeDownloadError, OSError)):
            artifacts.download_runtime_archive('https://runtime.example/pinned', None)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    assert not thread.is_alive()
    assert state.handshakes == 1
    captured = capsys.readouterr()
    assert not captured.out and not captured.err


def _other_filesystem_dir(tmp_path, monkeypatch):
    """A writable directory on a different st_dev than tmp_path, else an explicit skip."""
    candidates = ['/dev/shm', '/tmp', tempfile.gettempdir()]
    for candidate in candidates:
        if os.path.isdir(candidate) and os.access(candidate, os.W_OK) \
                and os.stat(candidate).st_dev != os.stat(tmp_path).st_dev:
            other = Path(tempfile.mkdtemp(prefix='pq-other-fs-', dir=candidate))
            monkeypatch.setenv('TMPDIR', str(other))
            monkeypatch.setattr(tempfile, 'tempdir', None)
            return other
    pytest.skip(f'SECOND FILESYSTEM UNAVAILABLE: no writable dir distinct from {tmp_path} among {candidates}')


def test_publish_json_survives_tmpdir_on_another_filesystem(tmp_path, monkeypatch, controlled_scan_runtime):
    monkeypatch.setenv('PQ_TEST_SCAN_KEY', 'cross-fs-sentinel')
    other = _other_filesystem_dir(tmp_path, monkeypatch)
    upload = tmp_path / 'upload'
    upload.mkdir()
    assert os.stat(other).st_dev != os.stat(upload).st_dev
    print(f'distinct st_dev executed: TMPDIR={other} dev={os.stat(other).st_dev} upload dev={os.stat(upload).st_dev}')
    try:
        artifacts.publish_json(upload, {'result.json': b'{"verdict":"pass"}'}, ['PQ_TEST_SCAN_KEY'])
        assert [p.name for p in upload.iterdir()] == ['result.json']
        assert [p.name for p in tmp_path.iterdir() if p.name.startswith('.pq-private-upload-')] == []
    finally:
        for child in other.iterdir():
            child.rmdir() if child.is_dir() else child.unlink()
        other.rmdir()


@pytest.fixture
def staging_probe(tmp_path, monkeypatch):
    seen = []
    upload = tmp_path / 'uploads' / 'upload'
    upload.mkdir(parents=True)
    monkeypatch.setenv('TMPDIR', str(tmp_path / 'elsewhere'))
    monkeypatch.setattr(tempfile, 'tempdir', None)

    def scan(directory, required):
        seen.append(Path(directory))
        return 1 if Path(directory) == upload else 0
    return upload, seen, scan


def test_staging_is_beside_upload_on_its_device_never_inside_or_under_tmpdir(staging_probe, monkeypatch):
    upload, seen, scan = staging_probe
    monkeypatch.setattr(artifacts, 'scan_upload', lambda d, r: (seen.append(Path(d)), 0)[1])
    artifacts.publish_json(upload, {'a.json': b'{}'}, [])
    staged = seen[0]
    assert staged.parent == upload.parent and staged != upload and upload not in staged.parents
    assert 'elsewhere' not in staged.parts and staged.name.startswith('.pq-private-upload-')
    assert not staged.exists() and [p.name for p in upload.iterdir()] == ['a.json']


def test_exdev_and_scan_refusal_leave_upload_empty_and_clean_up_stage(staging_probe, monkeypatch):
    upload, seen, scan = staging_probe
    monkeypatch.setattr(artifacts, 'scan_upload', scan)
    def exdev(self, target):
        raise OSError(errno.EXDEV, 'Invalid cross-device link')
    monkeypatch.setattr(Path, 'replace', exdev)
    with pytest.raises(OSError):
        artifacts.publish_json(upload, {'a.json': b'{}'}, [])
    assert list(upload.iterdir()) == [] and not seen[0].exists()
    monkeypatch.undo()
    monkeypatch.setattr(artifacts, 'scan_upload', lambda d, r: 75)
    with pytest.raises(RuntimeError, match='scan refused'):
        artifacts.publish_json(upload, {'a.json': b'{}'}, [])
    assert list(upload.iterdir()) == [] and [p.name for p in upload.parent.iterdir()] == ['upload']


def test_staging_on_a_different_device_than_upload_is_refused(staging_probe, monkeypatch):
    upload, seen, scan = staging_probe
    original = Path.stat
    def stat(self, *a, **k):
        r = original(self, *a, **k)
        if self.name.startswith('.pq-private-upload-'):
            return os.stat_result((r.st_mode, r.st_ino, r.st_dev + 1, *tuple(r)[3:]))
        return r
    monkeypatch.setattr(Path, 'stat', stat)
    monkeypatch.setattr(artifacts, 'scan_upload', lambda d, r: 0)
    with pytest.raises(RuntimeError, match='upload filesystem'):
        artifacts.publish_json(upload, {'a.json': b'{}'}, [])
    assert list(upload.iterdir()) == []
