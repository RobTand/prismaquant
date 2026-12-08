"""Credential isolation and required scans for the remote gate's upload boundary."""
from __future__ import annotations

import contextlib
import fcntl
import importlib.util
import io
import http.client
import json
import os
import platform
import shutil
import sys
import socket
import stat
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from prismaquant.digests import DIRECT_ASCII_STRICT, bytes_sha256hex, file_sha256hex

CHILD_ENVIRONMENT = {'PATH', 'HOME', 'TMPDIR', 'TMP', 'TEMP', 'LANG', 'LC_ALL',
                     'BAZELISK_HOME', 'JAVA_HOME'}
SCANNER_SPEC = importlib.util.spec_from_file_location(
    'pq_cutover_secret_scanner', Path(__file__).with_name('check_no_secret_leak.py'))
scanner = importlib.util.module_from_spec(SCANNER_SPEC)
SCANNER_SPEC.loader.exec_module(scanner)


API = 'https://app.buildbuddy.io/api/v1/'
REFUSAL_DETAIL = 'plan-refusal.json'
PYTHON_RUNTIME_RELEASE = '20251014'
PYTHON_RUNTIME_EXECUTABLE = 'python/bin/python3.14'
# Archive SHA-256 and manifest SHA-256 after extraction with tarfile's data filter.
PYTHON_RUNTIME_PINS = {
    'x86_64': ('493c477b4a88bb1ea2f6c6f57fa0e88ffbe55d9e7b1405c4699f2d41c04eb154',
               '50b0a19ef53268a0e4afd7a54a11403606e70f756b02339e071e9cf323c044f4'),
    'aarch64': ('7dbb43b742c040835a277318355fb359b41e509dbf4fbb614da38005a9290e16',
                '4e96737a751963e54339832538e83111e00a9a7dd61ae7df86337d0be00824ce'),
}


class RemoteError(RuntimeError):
    """Remote evidence is unavailable or does not establish success."""


class BuildBuddy:
    def __init__(self, key, api=API):
        if not key:
            raise RemoteError('BUILDBUDDY_API_KEY is unavailable')
        self.key, self.api = key, api

    def call(self, method, body, *, raw=False, timeout=120):
        # BuildBuddy serves these on its RPC service, not on the public API.
        base = ('https://app.buildbuddy.io/rpc/BuildBuddyService/'
                if method in ('GetExecution', 'CancelExecutions') else self.api)
        request = urllib.request.Request(
            base + method, data=json.dumps(body).encode(),
            headers={'x-buildbuddy-api-key': self.key, 'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read() if raw else json.load(response)
        except (urllib.error.URLError, TimeoutError, ValueError):
            raise RemoteError(f'BuildBuddy {method} request failed') from None


def child_environment(environ=None):
    environ = os.environ if environ is None else environ
    child = {name: value for name, value in environ.items() if name in CHILD_ENVIRONMENT}
    child['PYTHONDONTWRITEBYTECODE'] = '1'
    return child


class RuntimeDownloadError(RuntimeError):
    """Fixed bootstrap diagnostics, never a partial response or exception text."""

    def __init__(self, category, attempts):
        super().__init__('scanner runtime download unavailable')
        self.category, self.attempts = category, attempts


def runtime_remaining(deadline, sock=None):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError('runtime download deadline exhausted')
    if sock is not None:
        sock.settimeout(remaining)
    return remaining


class RuntimeDeadlineReader(io.RawIOBase):
    """Bound every socket read, including headers and slow-drip body chunks."""

    def __init__(self, raw, sock, deadline):
        self.raw, self.sock, self.deadline = raw, sock, deadline

    def readable(self):
        return True

    def readinto(self, buffer):
        runtime_remaining(self.deadline, self.sock)
        return self.raw.readinto(buffer)

    def close(self):
        try:
            self.raw.close()
        finally:
            super().close()


class RuntimeResponseSocket:
    def __init__(self, sock, deadline):
        self.sock, self.deadline = sock, deadline

    def makefile(self, mode):
        raw = self.sock.makefile(mode, buffering=0)
        return io.BufferedReader(RuntimeDeadlineReader(raw, self.sock, self.deadline))


def open_runtime_url(url, deadline):
    """Keep urllib redirects/TLS while sharing one deadline across operations."""
    def connect(address, timeout=None, source_address=None):
        # getaddrinfo is synchronous; a hung resolver remains a documented risk.
        addresses = socket.getaddrinfo(*address, 0, socket.SOCK_STREAM)
        error = None
        for family, kind, protocol, _, destination in addresses:
            sock = socket.socket(family, kind, protocol)
            try:
                runtime_remaining(deadline, sock)
                if source_address:
                    sock.bind(source_address)
                sock.connect(destination)
                runtime_remaining(deadline, sock)
                return sock
            except OSError as failure:
                sock.close()
                error = failure
        if error is not None:
            raise error
        raise OSError('runtime download has no address')

    def connection_type(base):
        class Connection(base):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self._create_connection = connect
                self.response_class = lambda sock, *a, **kw: http.client.HTTPResponse(
                    RuntimeResponseSocket(sock, deadline), *a, **kw)

            def connect(self):
                super().connect()
                runtime_remaining(deadline, self.sock)

            def _tunnel(self):
                super()._tunnel()
                runtime_remaining(deadline, self.sock)

            def send(self, data):
                if self.sock is None:
                    self.connect()
                runtime_remaining(deadline, self.sock)
                super().send(data)
        return Connection

    class HTTP(urllib.request.HTTPHandler):
        def http_open(self, request):
            return self.do_open(connection_type(http.client.HTTPConnection), request)

    class HTTPS(urllib.request.HTTPSHandler):
        def https_open(self, request):
            return self.do_open(connection_type(http.client.HTTPSConnection), request,
                                context=self._context)

    opener = urllib.request.build_opener(HTTP(), HTTPS())
    return opener.open(url, timeout=runtime_remaining(deadline))


def download_runtime_archive(url, fetch, wall=120):
    deadline = time.monotonic() + wall
    for attempt in range(1, 4):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeDownloadError('deadline', attempt - 1)
        try:
            if fetch is None:
                with open_runtime_url(url, deadline) as response:
                    length = response.headers.get('Content-Length')
                    expected = int(length) if length is not None else None
                    chunks, received = [], 0
                    while True:
                        runtime_remaining(deadline)
                        chunk = response.read1(65536)
                        if not chunk:
                            break
                        chunks.append(chunk)
                        received += len(chunk)
                    if expected is not None and received < expected:
                        raise http.client.IncompleteRead(b'', expected - received)
                    content = b''.join(chunks)
            else:
                content = fetch(url)
        except TimeoutError:
            raise RuntimeDownloadError('deadline', attempt) from None
        except http.client.IncompleteRead:
            backoff = attempt * 0.1
            if attempt < 3 and deadline - time.monotonic() > backoff:
                time.sleep(backoff)
                if time.monotonic() < deadline:
                    continue
            raise RuntimeDownloadError('incomplete-read', attempt) from None
        if time.monotonic() >= deadline:
            raise RuntimeDownloadError('deadline', attempt)
        return content


def set_runtime_directory_modes(tree, mode):
    directories = [tree]
    while directories:
        directory = directories.pop()
        os.chmod(directory, mode, follow_symlinks=False)
        with os.scandir(directory) as entries:
            directories.extend(entry.path for entry in entries if entry.is_dir(follow_symlinks=False))


def remove_runtime_scratch(scratch):
    if scratch.is_symlink() or not scratch.is_dir():
        scratch.unlink(missing_ok=True)
        return
    set_runtime_directory_modes(scratch, 0o700)
    shutil.rmtree(scratch)


@contextlib.contextmanager
def locked_runtime_cache():
    cache = Path.home() / '.cache/prismaquant/scan-runtime'
    if directory := os.environ.get('BUILDBUDDY_ARTIFACTS_DIRECTORY'):
        root, upload = cache.resolve(), Path(directory).resolve()
        if root.is_relative_to(upload) or upload.is_relative_to(root):
            raise RuntimeError('runtime cache overlaps uploads')
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(cache, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        if info.st_uid != os.getuid():
            raise RuntimeError('unsafe runtime cache owner')
        fcntl.flock(fd, fcntl.LOCK_EX)
        if info.st_mode & 0o7022:
            os.fchmod(fd, 0o700)
        for scratch in cache.glob('.runtime-*'):
            if scratch.name.startswith('.runtime-tree-') or (not scratch.is_symlink() and scratch.is_dir()):
                remove_runtime_scratch(scratch)
        yield cache
    finally:
        os.close(fd)


def runtime_archive(scratch, url, digest, fetch):
    """Return only digest-verified archive bytes."""
    archive = scratch.parent / (digest + '.tar.gz')
    try:
        with os.fdopen(os.open(archive, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise RuntimeError('unsafe runtime archive type')
            content = stream.read()
    except FileNotFoundError:
        content = None
    if content is not None and bytes_sha256hex(content) == digest:
        return content
    content = download_runtime_archive(url, fetch)
    if bytes_sha256hex(content) != digest:
        raise ValueError('runtime checksum mismatch')
    staged = scratch / 'archive.tar.gz'
    with staged.open('xb') as stream:
        os.fchmod(stream.fileno(), 0o600)
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    staged.replace(archive)
    return content


def runtime_tree_digest(tree, archive_digest, *, directory_mode=0o500):
    """Hash every path, file mode, file content and symlink target in the tree."""
    entries = {}
    uid = os.getuid()
    try:
        root = tree.lstat()
        if not stat.S_ISDIR(root.st_mode) or root.st_uid != uid or stat.S_IMODE(root.st_mode) != directory_mode:
            return None
        for path in tree.rglob('*'):
            info = path.lstat()
            mode = info.st_mode
            if info.st_uid != uid:
                return None
            if stat.S_ISLNK(mode):
                entry = ['link', os.readlink(path)]
            elif stat.S_ISDIR(mode) and stat.S_IMODE(mode) == directory_mode:
                entry = ['dir']
            elif stat.S_ISREG(mode) and not mode & 0o7022 and info.st_nlink == 1:
                entry = ['file', stat.S_IMODE(mode), file_sha256hex(path)]
            else:
                return None
            entries[path.relative_to(tree).as_posix()] = entry
    except OSError:
        return None
    return DIRECT_ASCII_STRICT.sha256({'archive_sha256': archive_digest, 'entries': entries})


def require_scan_python(*, fetch=None, execute=None):
    """Verify a standalone runtime without pip, then replace the keyed parent."""
    if sys.version_info[:2] == (3, 14):
        print('Scanner runtime active: Python 3.14', flush=True)
        return
    execute = os.execv if execute is None else execute
    phase = 'platform'
    try:
        machine = platform.machine()
        if platform.system() != 'Linux' or machine not in PYTHON_RUNTIME_PINS:
            raise ValueError('unsupported bootstrap platform')
        digest, tree_digest = PYTHON_RUNTIME_PINS[machine]
        url = ('https://github.com/astral-sh/python-build-standalone/releases/download/'
               + PYTHON_RUNTIME_RELEASE + '/cpython-3.14.0%2B' + PYTHON_RUNTIME_RELEASE
               + '-' + machine + '-unknown-linux-gnu-install_only_stripped.tar.gz')
        phase = 'cache'
        with locked_runtime_cache() as cache:
            install = cache / f'cpython-3.14-v1-{machine}-{digest}'
            python = str(install / PYTHON_RUNTIME_EXECUTABLE)
            if runtime_tree_digest(install, digest) != tree_digest or not os.access(python, os.X_OK):
                phase = 'download'
                stage = Path(tempfile.mkdtemp(dir=cache, prefix='.runtime-tree-'))
                rejected = stage.with_name(stage.name + '-rejected')
                try:
                    content = runtime_archive(stage, url, digest, fetch)
                    phase = 'extract'
                    with tarfile.open(fileobj=io.BytesIO(content), mode='r:gz') as archive:
                        archive.extractall(stage, filter='data')
                    set_runtime_directory_modes(stage, 0o700)
                    phase = 'executable'
                    executable = stage / PYTHON_RUNTIME_EXECUTABLE
                    if not executable.is_file() or not os.access(executable, os.X_OK):
                        raise ValueError('runtime executable unavailable')
                    phase = 'integrity'
                    if runtime_tree_digest(stage, digest, directory_mode=0o700) != tree_digest:
                        raise ValueError('runtime tree checksum mismatch')
                    phase = 'publish'
                    set_runtime_directory_modes(stage, 0o500)
                    with contextlib.suppress(FileNotFoundError):
                        install.rename(rejected)
                    stage.replace(install)
                finally:
                    remove_runtime_scratch(stage)
                    remove_runtime_scratch(rejected)
            phase = 'exec'
            os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
            print('Scanner runtime verified: pinned Python 3.14.0', flush=True)
            execute(python, [python, '-B', *sys.argv])
            raise RuntimeError('runtime replacement returned')
    except (OSError, ValueError, TypeError, tarfile.TarError, RuntimeError,
            http.client.HTTPException) as error:
        detail = ''
        if isinstance(error, RuntimeDownloadError):
            detail = f'; category={error.category}; attempts={error.attempts}'
        elif isinstance(error, ValueError) and phase == 'download':
            phase = 'integrity'
        print('Scanner runtime bootstrap refused at ' + phase + detail, file=sys.stderr)
        raise RuntimeError('Python 3.14 scanner bootstrap failed; upload refused') from None


def scan_runtime_available():
    """The upload boundary requires the real 3.14 stdlib decoder."""
    return sys.version_info[:2] == (3, 14) and scanner.zstd is not None


def scan_upload(directory, required):
    """The credential stays in this process; the scanner never receives its value in argv."""
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        for name in missing:
            print(f'{name}: required key unavailable; upload refused')
        return 75
    if not required or not Path(directory).is_dir():
        print('Upload directory or required scan keys unavailable; upload refused')
        return 75
    # The caller publishes JSON receipts only. All raw diagnostics stay private.
    if not scan_runtime_available():
        print('Python 3.14 with compression.zstd required; upload refused')
        return 75
    arguments = [word for name in required for word in ('--env', name)]
    diagnostics = io.StringIO()
    try:
        with contextlib.redirect_stdout(diagnostics), contextlib.redirect_stderr(diagnostics):
            code = scanner.main([*arguments, str(directory)])
        if 'not scanned' in diagnostics.getvalue().lower():
            print('Incomplete artifact scan; upload refused')
            return 75
        if code:
            print('Artifact secret detected; upload refused' if code == 1
                  else 'Artifact scan failed; upload refused')
            return 1 if code == 1 else 75
        for path in Path(directory).rglob('*'):
            if path.is_symlink():
                raise ValueError('linked artifact')
            if path.is_dir():
                continue
            if path.suffix != '.json':
                raise ValueError('unsupported artifact format')
            json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError, RuntimeError):
        print('Artifact unavailable or unsupported; upload refused')
        return 75
    return 0


def publish_json(upload, documents, required):
    """Scan private JSON bytes before publishing the exact upload set."""
    upload = Path(upload)
    if upload.is_symlink() or list(upload.iterdir()):
        raise RuntimeError('upload directory is not empty')
    with tempfile.TemporaryDirectory(prefix='.pq-private-upload-', dir=upload.parent) as directory:
        staged = Path(directory)
        if staged.stat().st_dev != upload.stat().st_dev:
            raise RuntimeError('staging directory is not on the upload filesystem')
        for name, content in documents.items():
            (staged / name).write_bytes(content)
        if scan_upload(staged, required):
            raise RuntimeError('artifact scan refused upload')
        if list(upload.iterdir()):
            raise RuntimeError('unexpected file in upload directory')
        for name in documents:
            (staged / name).replace(upload / name)
        if scan_upload(upload, required):
            raise RuntimeError('final artifact scan refused upload')
