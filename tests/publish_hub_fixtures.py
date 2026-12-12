"""Offline Hub transport for publisher tests."""
import contextlib
import dataclasses
import hashlib
import io
import pathlib
import types

from tools import publish_artifact as publisher


@dataclasses.dataclass
class _FakeUploadInfo:
    sha256: bytes
    size: int
    sample: bytes


class _FakeAdd:
    def __init__(self, path_in_repo, path_or_fileobj):
        self.path_in_repo = path_in_repo
        self.path_or_fileobj = path_or_fileobj
        if isinstance(path_or_fileobj, bytes):
            data = path_or_fileobj
        else:  # pragma: no cover - production creates file-backed ops via stub
            with self.as_file() as handle:
                data = handle.read()
        self.upload_info = _FakeUploadInfo(
            sha256=hashlib.sha256(data).digest(),
            size=len(data),
            sample=data[:512],
        )
        self._upload_mode = None
        self._should_ignore = None
        self._remote_oid = None
        self._is_uploaded = False

    @contextlib.contextmanager
    def as_file(self):
        if isinstance(self.path_or_fileobj, bytes):
            yield io.BytesIO(self.path_or_fileobj)
            return
        if isinstance(self.path_or_fileobj, (str, pathlib.Path)):
            # Production hands large files over as the frozen view's link
            # path (the Xet transport cannot read a Python file object).
            with open(self.path_or_fileobj, "rb") as handle:
                yield handle
            return
        previous = self.path_or_fileobj.tell()
        self.path_or_fileobj.seek(0)
        try:
            yield self.path_or_fileobj
        finally:
            self.path_or_fileobj.seek(previous)


@dataclasses.dataclass
class _FakeDelete:
    path_in_repo: str
    is_folder: bool = False


class _ConflictError(RuntimeError):
    def __init__(self):
        super().__init__("parent commit conflict: remote head changed")
        self.response = types.SimpleNamespace(status_code=409)


@dataclasses.dataclass
class _FakeHubState:
    remote: dict[str, bytes]
    mutate_after_freeze: object = None
    mutate_before_commit: object = None
    conflict: bool = False
    parent: str = "a" * 40
    commit: str = "b" * 40
    repo_info_calls: int = 0
    parent_list_calls: int = 0
    preupload_calls: list[dict] = dataclasses.field(default_factory=list)
    create_calls: list[dict] = dataclasses.field(default_factory=list)
    revisions: tuple[str, ...] = ("main",)
    branches: list[str] = dataclasses.field(default_factory=list)
    uploaded_lfs: dict[str, bytes] = dataclasses.field(default_factory=dict)
    gated: object = False
    accept_gate_setting: bool = True
    gate_error: Exception | None = None
    gate_read_error: Exception | None = None
    gate_updates: list[dict] = dataclasses.field(default_factory=list)
    events: list[str] = dataclasses.field(default_factory=list)


def _read_all(handle):
    chunks = []
    while True:
        chunk = handle.read(1024 * 1024)
        if not chunk:
            break
        chunks.append(chunk)
    return b"".join(chunks)


def _install_fake_hub(monkeypatch, state: _FakeHubState):
    class FakeApi:
        def create_branch(self, *, repo_id, repo_type, branch, exist_ok):
            assert repo_type == "model" and exist_ok
            state.branches.append(branch)

        def repo_info(self, **kwargs):
            state.repo_info_calls += 1
            state.events.append("repo_info")
            if state.gate_updates and state.gate_read_error is not None:
                raise state.gate_read_error
            if state.mutate_after_freeze is not None:
                callback = state.mutate_after_freeze
                state.mutate_after_freeze = None
                callback()
            return types.SimpleNamespace(sha=state.parent, private=False, gated=state.gated)

        def update_repo_settings(self, **kwargs):
            state.events.append("gate")
            state.gate_updates.append(dict(kwargs))
            if state.gate_error is not None:
                raise state.gate_error
            if state.accept_gate_setting:
                state.gated = kwargs["gated"]

        def list_repo_files(self, **kwargs):
            revision = kwargs["revision"]
            if revision == state.parent:
                state.parent_list_calls += 1
            return sorted(state.remote)

        def preupload_lfs_files(self, **kwargs):
            state.events.append("preupload")
            state.preupload_calls.append(dict(kwargs))
            assert kwargs["revision"] == state.parent
            assert kwargs["gitignore_content"] == ""
            for operation in kwargs["additions"]:
                operation._should_ignore = False
                operation._remote_oid = "already-present"
                # File-backed operations model LFS; byte-backed operations
                # model ordinary Git blobs. Both are captured exactly.
                if isinstance(operation.path_or_fileobj, bytes):
                    operation._upload_mode = "regular"
                    continue
                operation._upload_mode = "lfs"
                # Bytes are captured AT UPLOAD TIME, before create_commit --
                # exactly like the real LFS/Xet transports. The fake hub does
                # not verify declared digests here: detecting divergence is
                # the publisher's post-commit replay's job, which these tests
                # exercise.
                with operation.as_file() as handle:
                    data = _read_all(handle)
                state.uploaded_lfs[operation.path_in_repo] = data
                operation._is_uploaded = True

        def create_commit(self, **kwargs):
            state.events.append("commit")
            state.create_calls.append(dict(kwargs))
            assert kwargs["revision"] == state.revisions[len(state.create_calls) - 1]
            assert kwargs["parent_commit"] == state.parent
            if state.mutate_before_commit is not None:
                callback = state.mutate_before_commit
                state.mutate_before_commit = None
                callback()
            if state.conflict:
                raise _ConflictError()
            for operation in kwargs["operations"]:
                if isinstance(operation, _FakeDelete):
                    state.remote.pop(operation.path_in_repo, None)
                    continue
                if operation._upload_mode == "lfs":
                    data = state.uploaded_lfs[operation.path_in_repo]
                else:
                    with operation.as_file() as handle:
                        data = _read_all(handle)
                state.remote[operation.path_in_repo] = data
            return types.SimpleNamespace(
                oid=state.commit,
                commit_url=f"https://hub.test/commit/{state.commit}",
            )

    monkeypatch.setattr(
        publisher,
        "_load_hub_bindings",
        lambda: publisher._HubBindings(
            api_type=FakeApi,
            add_type=_FakeAdd,
            delete_type=_FakeDelete,
        ),
    )
