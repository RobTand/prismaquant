"""Ancestry-scoped evidence for in-process vLLM gold measurements."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import errno
from functools import partial
import json
import os
from pathlib import Path

import pytest

from prismaquant.file_identity import descriptor_mount_id
import tools.serve_fingerprint as serve_fingerprint


@pytest.mark.parametrize("argv,name,expected", [
    (["python3", "measure_boundary_control.py", "--image", "eugr/spark-vllm@sha256:abc"], "python3", False),
    (["python3", "client.py", "--model", "/models/vllm-test"], "python3", False),
    (["bash", "-lc", "vllm serve /model"], "bash", False),
    (["python3", "/usr/local/bin/vllm", "serve", "/model"], "python3", True),
    (["vllm", "serve", "/model"], "vllm", True),
    (["python3", "-m", "vllm.entrypoints.openai.api_server"], "python3", True),
    (["VLLM::EngineCore"], "VLLM::EngineCor", True),
    (["python3", "-c", "multiprocessing.spawn"], "VLLM::Worker_TP0", True),
])
def test_server_discovery_uses_process_identity_not_payload_substrings(monkeypatch, argv, name, expected):
    monkeypatch.setattr(serve_fingerprint, "_read_cmdline", lambda _pid: argv)
    monkeypatch.setattr(serve_fingerprint, "_read_process_name", lambda _pid: name)
    assert serve_fingerprint._looks_like_vllm_process(123) is expected


def test_server_discovery_keeps_descendants_with_generic_process_titles(monkeypatch):
    parent = {27: 1, 28: 27, 29: 28, 30: 1}
    argv = {27: ["/venv/bin/python3", "/venv/bin/vllm", "serve", "/fixture"],
            28: ["/venv/bin/python3", "-c", "worker"], 29: ["helper"], 30: ["helper"]}
    monkeypatch.setattr(serve_fingerprint, "_proc_pids", lambda **_: sorted(parent))
    monkeypatch.setattr(serve_fingerprint, "_read_process_ppid", lambda pid, **_: parent[pid])
    monkeypatch.setattr(serve_fingerprint, "_read_cmdline", argv.__getitem__)
    monkeypatch.setattr(serve_fingerprint, "_read_process_name", lambda pid: Path(argv[pid][0]).name)
    assert serve_fingerprint.find_server_pids() == [27, 28, 29]


@pytest.mark.parametrize("defect", ["extra listener", "unreadable ipv4", "unreadable ipv6",
                                   "incomplete ipv4", "incomplete ipv6"])
def test_strict_listener_session_requires_both_complete_tables(proc_mount_table, monkeypatch, defect):
    base_url = "http://127.0.0.1:8000"
    host = {"boot_id": "test-boot"}
    process = {"pid": 27, "pid_namespace": "test-pid-ns", "identity_sha256": "a" * 64}
    manifest = {"host_identity": host, "processes": [process], "listener_binding": {
        "base_url": base_url, "launch_host": "127.0.0.1", "launch_port": 8000,
        "listeners": [{"port": 8000, "address": "127.0.0.1", "socket_inode": "10"}],
    }}
    manifest["serve_session_id"] = serve_fingerprint.serve_session_fingerprint(manifest)
    monkeypatch.setattr(serve_fingerprint, "_host_boot_id", lambda: host["boot_id"])
    monkeypatch.setattr(serve_fingerprint, "process_identities", lambda *args, **kw: [process])
    proc, write = proc_mount_table
    net = _write_tcp_tables(proc, pid=os.getpid() + 10_000_000)
    ns = net.parent / "ns"
    ns.mkdir()
    (ns / "pid").symlink_to(process["pid_namespace"])
    monkeypatch.setattr(serve_fingerprint, "_admitted_procfs", partial(
        serve_fingerprint._admitted_procfs, proc, mountinfo_path=write(),
    ))
    assert serve_fingerprint.verify_live_listener_session(
        manifest, base_url=base_url, require_complete_listener_set=True) is None
    if defect == "extra listener":
        with (net / "tcp").open("a") as table:
            table.write(_TCP_ROW + "11\n")
        reason = "listener set"
    else:
        path = net / ("tcp6" if defect.endswith("ipv6") else "tcp")
        if defect.startswith("unreadable"):
            path.unlink()
        else:
            with path.open("a") as table:
                table.write("0: truncated\n")
        reason = "required TCP table is unreadable or incomplete"
    assert reason in serve_fingerprint.verify_live_listener_session(
        manifest, base_url=base_url, require_complete_listener_set=True)


def test_stable_fingerprint_excludes_phase_but_binds_runtime_stack_fields():
    pre = {
        "attestation_phase": "pre",
        "created": "2026-08-13T00:00:00Z",
        "resident_extensions": ["prismaquant/kernels/nvfp4_fused.so"],
        "package_versions": {"vllm": "0.10.2"},
        "image": "vllm-node:latest",
        "vllm_compilation_provenance": {
            "torch_compile_wrapper": "unwrapped",
        },
    }
    pre["serve_fingerprint"] = serve_fingerprint.fingerprint(pre)
    post = deepcopy(pre)
    post["attestation_phase"] = "post"
    post["created"] = "2026-08-13T00:02:00Z"
    post["serve_fingerprint"] = serve_fingerprint.fingerprint(post)
    assert post["serve_fingerprint"] == pre["serve_fingerprint"]

    mutations = []
    resident = deepcopy(post)
    resident["resident_extensions"].append("unexpected_extension.so")
    mutations.append(resident)
    package = deepcopy(post)
    package["package_versions"]["vllm"] = "0.10.3"
    mutations.append(package)
    image = deepcopy(post)
    image["image"] = "vllm-node:2026-07-01"
    mutations.append(image)
    compilation = deepcopy(post)
    compilation["vllm_compilation_provenance"]["torch_compile_wrapper"] = (
        "wrapped"
    )
    mutations.append(compilation)
    for mutated in mutations:
        mutated["serve_fingerprint"] = serve_fingerprint.fingerprint(mutated)
        assert mutated["serve_fingerprint"] != pre["serve_fingerprint"]


def test_server_environment_allowlist_is_path_vars_plus_the_pinned_residency_knob():
    """Two interpreter-path variables that must be ABSENT, one serving runtime
    knob whose VALUE is recorded, and the collective fabric's three.

    The first two prove the serving process resolved its imports from the
    installed distribution rather than a working-directory shadow, which is
    what the fingerprint is for. The third is the Tessera plugin's one
    operator knob: a serve that omits it serves a different residency than the
    pin's receipts covered, so its value rides the performance-stack
    fingerprint. The name is the pin's
    (`prismaquant/tessera_runtime/tessera_serving_runtime_pin.json`), not this
    file's opinion -- a serving-lane env belongs to another runtime.

    The last three are NCCL's fabric selectors. They joined the allowlist when
    the gold runners learned multi-node topology: two arms of one A/B that
    crossed different fabrics -- sockets on one, RoCE on the other -- otherwise
    produced the SAME performance-stack fingerprint, so `tools/kl_ab.py`
    compared them as matched and printed a delta. Because
    `server_environment_snapshot` records only names that are actually SET, a
    single-box run that sets none of them projects exactly as it did before,
    and every receipt written before this change still replays its own stored
    fingerprint.
    """
    import json
    from pathlib import Path

    pin = json.loads((
        Path(__file__).resolve().parents[1] / "prismaquant" / "tessera_runtime"
        / "tessera_serving_runtime_pin.json"
    ).read_text(encoding="utf-8"))

    assert serve_fingerprint.SERVER_ENV_ALLOWLIST == (
        "PYTHONPATH",
        "PYTHONSAFEPATH",
        pin["serving_residency_env"],
        "NCCL_IB_DISABLE",
        "NCCL_SOCKET_IFNAME",
        "NCCL_IB_HCA",
    )


def test_an_unset_fabric_projects_exactly_as_before_the_fabric_names_joined(
    monkeypatch,
):
    """Backward compatibility as a property, checked on a real process.

    The allowlist grew, but the projection records only names that are SET. A
    process with no NCCL variables must therefore produce the same `values`
    mapping under the new allowlist as under the old three-name one --
    otherwise every existing single-box receipt would stop comparing against a
    new one. Setting one of them must then move it, or the names would be
    recorded without being able to distinguish anything.
    """
    import os

    for name in serve_fingerprint.NCCL_FABRIC_ENV:
        monkeypatch.delenv(name, raising=False)
    pids = [os.getpid()]

    before = serve_fingerprint.server_environment_snapshot(
        pids, names=("PYTHONPATH", "PYTHONSAFEPATH", "TESSERA_SERVE_MODE"))
    unset = serve_fingerprint.server_environment_snapshot(
        pids, names=serve_fingerprint.SERVER_ENV_ALLOWLIST)
    assert before["values"] == unset["values"]

    monkeypatch.setenv("NCCL_IB_DISABLE", "1")
    sockets = serve_fingerprint.server_environment_snapshot(
        pids, names=serve_fingerprint.SERVER_ENV_ALLOWLIST)
    assert sockets["values"] != unset["values"]
    assert sockets["values"]["NCCL_IB_DISABLE"] == "1"


def _write_status(root: Path, pid: int, text: str) -> None:
    directory = root / str(pid)
    directory.mkdir()
    (directory / "status").write_text(text, encoding="utf-8")
    parent = next(line.split(":", 1)[1].strip() for line in text.splitlines() if line.startswith("PPid:"))
    (directory / "stat").write_text(f"{pid} (fixture) S {parent} " + "0 " * 18)


_TCP_HEADER = "sl local_address rem_address st tx_queue rx_queue tr tm->when retrnsmt uid timeout inode\n"
_TCP_ROW = "0: 0100007F:1F40 00000000:0000 0A 00000000:00000000 00:00000000 00000000 1000 0 "


def _write_tcp_tables(proc, *, pid=None):
    pid = os.getpid() if pid is None else pid
    (proc / "self").unlink()
    (proc / "self").symlink_to(str(pid))
    if not (proc / str(pid)).exists():
        _write_status(proc, pid, "PPid: 1\n")
        (proc / str(pid) / "fd").mkdir()
    net = proc / str(pid) / "net"
    net.mkdir()
    (net / "tcp").write_text(_TCP_HEADER + _TCP_ROW + "10\n", encoding="ascii")
    (net / "tcp6").write_text(_TCP_HEADER, encoding="ascii")
    return net


@pytest.fixture
def proc_mount_table(tmp_path):
    proc = tmp_path / "proc"
    proc.mkdir()
    (proc / "self").symlink_to("101")
    fd = os.open(proc, os.O_RDONLY | os.O_DIRECTORY)
    try:
        mount_id = descriptor_mount_id(fd)
    finally:
        os.close(fd)
    table = tmp_path / "mountinfo"

    def write(options="", *, filesystem="proc", root="/"):
        table.write_text(f"{mount_id} 1 0:1 {root} {proc} rw - {filesystem} proc rw{options}\n"
                         f"{mount_id + 1} 1 0:5 net:[42] /run/docker/netns/default rw - nsfs nsfs rw\n")
        return table

    return proc, write


@pytest.mark.parametrize(("entry", "mount_delta"), [
    (None, None), ("cmdline", 1), ("cmdline", None), ("environ", 1), ("environ", None),
])
def test_live_manifest_reads_verified_launch_and_environment(proc_mount_table, monkeypatch, entry, mount_delta):
    proc, write = proc_mount_table
    net = _write_tcp_tables(proc, pid=os.getpid() + 10_000_000)
    local = net.parent
    (local / "comm").write_text("validator\n")
    (local / "cmdline").write_bytes(b"python\0validator.py\0")
    (local / "ns").mkdir()
    (local / "ns/pid").symlink_to("pid:[fixture]")
    argv = ["vllm", "serve", "/fixture-model", "--served-model-name", "fixture", "--host", "127.0.0.1"]
    for pid, parent, command in ((27, 1, argv), (28, 27, ["worker"])):
        _write_status(proc, pid, f"PPid: {parent}\n")
        directory = proc / str(pid)
        (directory / "comm").write_text(command[0] + "\n")
        (directory / "cmdline").write_bytes(os.fsencode("\0".join(command) + "\0"))
        (directory / "environ").write_bytes(b"TESSERA_SERVE_MODE=resident\0UNLISTED=value\0")
        (directory / "exe").symlink_to("/usr/bin/vllm")
        (directory / "ns").mkdir()
        (directory / "ns/pid").symlink_to("pid:[fixture]")
        (directory / "fd").mkdir()
    (proc / "27/fd/3").symlink_to("socket:[10]")
    covered = (proc / ("27" if entry == "cmdline" else "28") / entry).stat() if entry else None
    reads = 0

    def read_mount_id(fd):
        nonlocal reads
        actual = descriptor_mount_id(fd)
        if covered is not None and os.path.samestat(os.fstat(fd), covered):
            reads += 1
            if entry == "environ" or reads == 2:
                return None if mount_delta is None else actual + mount_delta
        return actual

    base_url = "http://127.0.0.1:8000"
    raw_models = json.dumps({"object": "list", "data": [{
        "id": "fixture", "object": "model", "owned_by": "vllm", "root": "/fixture-model",
        "parent": None, "max_model_len": 2048, "created": 1,
    }]}).encode()
    monkeypatch.setattr(serve_fingerprint, "_admitted_procfs", partial(
        serve_fingerprint._admitted_procfs, proc, mountinfo_path=write(), read_mount_id=read_mount_id,
    ))
    monkeypatch.setattr(serve_fingerprint, "_host_boot_id", lambda: "fixture")
    monkeypatch.setattr(serve_fingerprint, "residency_scan", lambda pids: ([], pids, []))
    monkeypatch.setattr(serve_fingerprint, "gpu_identity", lambda: {})
    monkeypatch.setattr(serve_fingerprint, "package_versions", lambda: {})
    monkeypatch.setattr(serve_fingerprint, "_fetch_models_endpoint_bytes", lambda url: (url + "/v1/models", raw_models))
    monkeypatch.setattr(serve_fingerprint, "_read_cmdline", lambda _: pytest.fail("unverified command read"))
    monkeypatch.setattr(serve_fingerprint, "_read_process_environment",
                        lambda _: pytest.fail("unverified environment read"))

    if entry:
        with pytest.raises(ValueError, match=f"procfs mount ID .* for {entry}$"):
            serve_fingerprint.collect_manifest(base_url=base_url)
        reads = 0
        with pytest.raises(ValueError, match=f"procfs mount ID .* for {entry}$"):
            serve_fingerprint.collect_manifest(pids=[27, 28], launch_argv=argv)
    else:
        for manifest in (
            serve_fingerprint.collect_manifest(base_url=base_url),
            serve_fingerprint.collect_manifest(pids=[27, 28], launch_argv=argv),
        ):
            process, worker = manifest["processes"]
            assert manifest["launch_argv"] == process["argv"] == argv
            assert [process["pid"], worker["pid"]] == [27, 28]
            assert manifest["host_identity"]["pid_namespace"] == "pid:[fixture]"
            environment = manifest["server_process_environment"]
            assert environment["readable_pids"] == [27, 28]
            assert environment["consistent"] is True
            assert manifest["pq_env"] == environment["values"] == {"TESSERA_SERVE_MODE": "resident"}
        with pytest.raises(ValueError, match="complete auto-discovered vLLM process set"):
            serve_fingerprint.collect_manifest(pids=[os.getpid()], launch_argv=argv)
        with pytest.raises(ValueError, match="launch argv differs"):
            serve_fingerprint.collect_manifest(pids=[27, 28], launch_argv=["vllm", "serve", "/forged"])


@pytest.mark.parametrize("options", ["", ",hidepid=0", ",hidepid=off", ",hidepid=1", ",hidepid=2",
                                     ",hidepid=4", ",hidepid=invisible", ",hidepid=ptraceable",
                                     ",hidepid=unknown", ",subset=pid"])
def test_listener_census_requires_unfiltered_procfs(proc_mount_table, monkeypatch, options):
    proc, write = proc_mount_table
    row = {"port": 8000, "address": "127.0.0.1", "socket_inode": "10"}
    listener = {"launch_port": 8000, "listeners": [{**row, "pids": [101]}]}
    monkeypatch.setattr(serve_fingerprint, "_tcp_listen_rows", lambda **_: [row])
    _write_status(proc, 101, "PPid:\t1\n")
    owner = proc / "101/fd"
    owner.mkdir()
    descriptor = owner / "3"
    descriptor.symlink_to("socket:[10]")
    owner_stat = owner.stat()
    scandir = os.scandir
    scanned_owner_fd = False

    @contextmanager
    def scan_owner(directory):
        nonlocal scanned_owner_fd
        is_owner = isinstance(directory, int) and os.path.samestat(os.fstat(directory), owner_stat)
        if is_owner:
            scanned_owner_fd = True
        try:
            with scandir(directory) as entries:
                yield entries
        finally:
            if is_owner and descriptor.is_symlink():
                descriptor.unlink()

    monkeypatch.setattr(os, "scandir", scan_owner)
    table = write(options)
    if options in {"", ",hidepid=0", ",hidepid=off"}:
        assert serve_fingerprint.live_listener_process_tree(listener, proc_root=proc, mountinfo_path=table) == (
            {"listeners": [row]}, {101}, [101], {1: [101]},
        )
        assert scanned_owner_fd
    else:
        with pytest.raises(ValueError, match="procfs visibility is restricted"):
            serve_fingerprint.live_listener_process_tree(listener, proc_root=proc, mountinfo_path=table)


def test_listener_census_refuses_unverified_proc_mount(proc_mount_table):
    proc, write = proc_mount_table
    table = write(filesystem="ext4")
    for contents in (table.read_text(), write(root="/1/task").read_text(), ""):
        table.write_text(contents)
        with pytest.raises(ValueError, match="cannot verify procfs mount"):
            serve_fingerprint.live_listener_process_tree({}, proc_root=proc, mountinfo_path=table)


@pytest.mark.parametrize("covered", ["102", "102/fd", "102/status", "102/stat"])
@pytest.mark.parametrize("missing_id", [False, True])
def test_listener_census_refuses_unverified_entries(proc_mount_table, monkeypatch, covered, missing_id):
    proc, write = proc_mount_table
    row = {"port": 8000, "address": "127.0.0.1", "socket_inode": "10"}
    listener = {"launch_port": 8000, "listeners": [{**row, "pids": [101]}]}
    monkeypatch.setattr(serve_fingerprint, "_tcp_listen_rows", lambda **_: [row])
    for pid, ppid in ((101, 1), (102, 101)):
        _write_status(proc, pid, f"PPid:\t{ppid}\n")
        (proc / str(pid) / "fd").mkdir()
    (proc / "101/fd/3").symlink_to("socket:[10]")
    table = write()
    assert serve_fingerprint.live_listener_process_tree(listener, proc_root=proc, mountinfo_path=table)[2] == [101, 102]

    covered_stat = (proc / covered).stat()

    def mount_id(fd):
        actual = descriptor_mount_id(fd)
        if os.path.samestat(os.fstat(fd), covered_stat):
            return None if missing_id else actual + 1
        return actual

    with pytest.raises(ValueError, match="mount ID"):
        serve_fingerprint.live_listener_process_tree(
            listener, proc_root=proc, mountinfo_path=table, read_mount_id=mount_id,
        )


@pytest.mark.parametrize("entry", ["net", "tcp", "tcp6"])
@pytest.mark.parametrize("missing_id", [False, True])
@pytest.mark.parametrize("pass_number", [1, 2], ids=["initial", "final"])
def test_listener_census_checks_tcp_mounts_on_both_reads(proc_mount_table, entry, missing_id, pass_number):
    proc, write = proc_mount_table
    net = _write_tcp_tables(proc)
    owner = os.getpid()
    (net.parent / "fd/3").symlink_to("socket:[10]")
    listener = {"launch_port": 8000, "listeners": [{"port": 8000, "socket_inode": "10", "pids": [owner]}]}
    table = write()
    observed = serve_fingerprint.live_listener_process_tree(listener, proc_root=proc, mountinfo_path=table)
    assert observed[:3] == (
        {"listeners": [{"family": "ipv4", "address": "127.0.0.1", "port": 8000, "socket_inode": "10"}]},
        {owner}, [owner],
    )
    covered = (net if entry == "net" else net / entry).stat()
    reads = 0

    def read_mount_id(fd):
        nonlocal reads
        actual = descriptor_mount_id(fd)
        if os.path.samestat(os.fstat(fd), covered):
            reads += 1
            if reads == pass_number:
                return None if missing_id else actual + 1
        return actual

    with pytest.raises(ValueError, match=f"mount ID .* for {entry}$"):
        serve_fingerprint.live_listener_process_tree(
            listener, proc_root=proc, mountinfo_path=table, read_mount_id=read_mount_id,
        )
    assert reads == pass_number


def test_descendant_census_is_transitive_and_ppid_fail_closed(tmp_path):
    _write_status(tmp_path, 100, "Name:\tparent\nPPid:\t1\n")
    _write_status(tmp_path, 101, "Name:\thelper\nPPid:\t100\n")
    _write_status(tmp_path, 102, "Name:\tengine\nPPid:\t101\n")
    _write_status(tmp_path, 103, "Name:\tunrelated-vllm\nPPid:\t1\n")
    _write_status(tmp_path, 104, "Name:\tmalformed\nPPid:\tnot-a-pid\n")
    _write_status(tmp_path, 105, "PPid:\t100\nPPid:\t1\n")
    _write_status(tmp_path, 106, "Name:\tself-cycle\nPPid:\t106\n")

    assert serve_fingerprint.descendant_process_pids(
        100, proc_root=tmp_path
    ) == [101, 102]


@pytest.mark.parametrize(("failure", "error"), [
    ("directory", PermissionError(errno.EACCES, "directory denied")),
    ("descriptor", PermissionError(errno.EACCES, "descriptor denied")),
    ("descriptor", OSError(errno.EIO, "descriptor read failed")),
    ("descriptor", FileNotFoundError(errno.ENOENT, "descriptor vanished")),
    ("ancestry", PermissionError(errno.EACCES, "ancestry denied")),
    ("exited", FileNotFoundError(errno.ENOENT, "process exited")),
    ("exited", ProcessLookupError(errno.ESRCH, "process exited")),
])
def test_listener_census_refuses_unobserved_live_processes(proc_mount_table, monkeypatch, failure, error):
    tmp_path, write = proc_mount_table
    mountinfo = write()
    row = {"port": 8000, "address": "127.0.0.1", "socket_inode": "10"}
    listener = {"launch_port": 8000, "listeners": [{**row, "pids": [101]}]}
    monkeypatch.setattr(serve_fingerprint, "_tcp_listen_rows", lambda **_: [row])
    _write_status(tmp_path, 101, "PPid:\t1\n")
    owner_fd = tmp_path / "101/fd"
    owner_fd.mkdir()
    (owner_fd / "3").symlink_to("socket:[10]")
    expected = ({"listeners": [row]}, {101}, [101], {1: [101]})
    assert serve_fingerprint.live_listener_process_tree(listener, proc_root=tmp_path, mountinfo_path=mountinfo) == expected

    _write_status(tmp_path, 102, "PPid:\t101\n")
    process = tmp_path / "102"
    fd = process / "fd"
    fd.mkdir()
    if failure != "ancestry":
        (fd / "3").symlink_to("socket:[10]")

    scandir, readlink, open_entry = os.scandir, os.readlink, os.open
    process_stat, fd_stat = process.stat(), fd.stat()

    def scan_pid(directory):
        if isinstance(directory, int) and os.path.samestat(os.fstat(directory), fd_stat):
            if failure == "exited":
                (fd / "3").unlink()
                fd.rmdir()
                (process / "status").unlink()
                (process / "stat").unlink()
                process.rmdir()
            if failure in {"directory", "exited"}:
                raise error
        return scandir(directory)

    def read_descriptor(path, *, dir_fd=None):
        if (failure == "descriptor" and path == "3" and dir_fd is not None
                and os.path.samestat(os.fstat(dir_fd), fd_stat)):
            raise error
        return readlink(path, dir_fd=dir_fd)

    def open_status(path, *args, dir_fd=None, **kwargs):
        if (failure == "ancestry" and path == "status" and dir_fd is not None
                and os.path.samestat(os.fstat(dir_fd), process_stat)):
            raise error
        return open_entry(path, *args, dir_fd=dir_fd, **kwargs)

    monkeypatch.setattr(os, "scandir", scan_pid)
    monkeypatch.setattr(os, "readlink", read_descriptor)
    monkeypatch.setattr(os, "open", open_status)
    if failure == "exited":
        assert serve_fingerprint.live_listener_process_tree(listener, proc_root=tmp_path, mountinfo_path=mountinfo) == expected
    else:
        with pytest.raises(ValueError, match=r"unreadable .*102"):
            serve_fingerprint.live_listener_process_tree(listener, proc_root=tmp_path, mountinfo_path=mountinfo)


def test_self_manifest_censuses_parent_and_all_descendants_only(monkeypatch):
    parent = os.getpid()
    helper = 8_100_001
    engine = 8_100_002
    unrelated_engine = 8_100_003
    parents = {
        parent: 1,
        helper: parent,
        engine: helper,
        unrelated_engine: 1,
    }
    argv = {
        helper: ["python", "multiprocessing-helper"],
        engine: ["VLLM::EngineCore"],
        unrelated_engine: ["VLLM::EngineCore"],
    }
    queried_cmdlines: list[int] = []
    inspected: dict[str, list[int]] = {}

    monkeypatch.setattr(
        serve_fingerprint,
        "_proc_pids",
        lambda *, proc_root="/proc": sorted(parents),
    )
    monkeypatch.setattr(
        serve_fingerprint,
        "_read_process_ppid",
        lambda pid, **_: parents.get(pid),
    )

    def read_cmdline(pid):
        queried_cmdlines.append(int(pid))
        return argv.get(int(pid), ["python", "measurement.py"])

    def scan_maps(pids):
        inspected["maps"] = list(pids)
        return ["prismaquant/kernels/nvfp4_fused.so"], list(pids), []

    def scan_environment(pids, names=serve_fingerprint.SERVER_ENV_ALLOWLIST):
        inspected["environment"] = list(pids)
        rows = [
            {"pid": pid, "values": {}, "sha256": "a" * 64}
            for pid in pids
        ]
        return {
            "schema": "prismaquant.server_process_environment/1",
            "allowlist": sorted(set(names)),
            "readable_pids": list(pids),
            "unreadable_pids": [],
            "consistent": True,
            "values": {},
            "processes": rows,
        }

    def identities(pids, *, boot_id):
        inspected["identities"] = list(pids)
        return [
            {
                "pid": pid,
                "argv": argv.get(pid, ["python", "measurement.py"]),
                "cmdline": "test",
                "start_time_ticks": pid,
                "pid_namespace": "pid:[1]",
                "executable": "/usr/bin/python",
                "identity_sha256": f"{pid:064x}",
            }
            for pid in pids
        ]

    def listeners(pids):
        inspected["listeners"] = list(pids)
        return {
            "schema": "prismaquant.server_tcp_listeners/1",
            "tables_readable": True,
            "unreadable_pids": [],
            "listeners": [],
        }

    monkeypatch.setattr(serve_fingerprint, "_read_cmdline", read_cmdline)
    monkeypatch.setattr(serve_fingerprint, "residency_scan", scan_maps)
    monkeypatch.setattr(
        serve_fingerprint, "server_environment_snapshot", scan_environment
    )
    monkeypatch.setattr(serve_fingerprint, "process_identities", identities)
    monkeypatch.setattr(serve_fingerprint, "process_tcp_listeners", listeners)
    monkeypatch.setattr(
        serve_fingerprint,
        "host_identity",
        lambda: {
            "hostname": "test-host",
            "boot_id": "boot",
            "machine_id_sha256": "b" * 64,
            "pid_namespace": "pid:[1]",
        },
    )
    monkeypatch.setattr(
        serve_fingerprint,
        "gpu_identity",
        lambda: {
            "gpu_name": "NVIDIA GB10",
            "gpu_uuid": "GPU-test",
            "driver_version": "test",
            "gpu_count": 1,
        },
    )
    monkeypatch.setattr(serve_fingerprint, "package_versions", lambda: {})

    manifest = serve_fingerprint.self_manifest(
        require_engine_descendant=True
    )

    expected = [parent, helper, engine]
    assert manifest["measurement_parent_pid"] == parent
    assert manifest["engine_descendant_pids"] == [engine]
    assert [row["pid"] for row in manifest["processes"]] == expected
    assert inspected == {
        "maps": expected,
        "identities": expected,
        "environment": expected,
        "listeners": expected,
    }
    assert unrelated_engine not in queried_cmdlines
    assert unrelated_engine not in expected


def test_required_engine_descendant_fails_closed(monkeypatch):
    parent = os.getpid()
    child = 8_200_001
    monkeypatch.setattr(
        serve_fingerprint,
        "_proc_pids",
        lambda *, proc_root="/proc": [parent, child],
    )
    monkeypatch.setattr(
        serve_fingerprint,
        "_read_process_ppid",
        lambda pid, **_: {parent: 1, child: parent}.get(pid),
    )
    monkeypatch.setattr(
        serve_fingerprint,
        "_read_cmdline",
        lambda pid: ["python", "ordinary-worker.py"],
    )
    monkeypatch.setattr(
        serve_fingerprint,
        "collect_manifest",
        lambda **kwargs: pytest.fail("missing engine must fail before collection"),
    )

    with pytest.raises(ValueError, match="no live EngineCore/VLLM engine"):
        serve_fingerprint.self_manifest(require_engine_descendant=True)


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["VLLM::EngineCore"], True),
        (["python", "-m", "vllm.v1.engine.core"], True),
        (["VLLM", "engine"], True),
        (["vllm", "serve", "/model"], False),
        (["python", "unrelated-worker.py"], False),
    ],
)
def test_engine_witness_requires_engine_argv(argv, expected):
    assert serve_fingerprint.argv_identifies_vllm_engine(argv) is expected


def test_normalize_performance_argv_masks_only_arm_identity():
    """Ported from the archived pq87 paired-validation test: the arms differ only in model identity."""
    placeholder = serve_fingerprint._ARM_MODEL_PLACEHOLDER
    control = ["vllm", "serve", "/models/control", "--served-model-name", "control", "--max-num-seqs", "1",
               "--kv-cache-memory-bytes", str(1 << 30)]
    candidate = ["vllm", "serve", "/models/candidate", "--served-model-name=candidate", "--max-num-seqs", "1",
                 "--kv-cache-memory-bytes", str(1 << 30)]
    assert serve_fingerprint.normalize_performance_argv(control) == [
        "vllm", "serve", placeholder, "--served-model-name", placeholder, "--max-num-seqs", "1",
        "--kv-cache-memory-bytes", str(1 << 30)]
    assert serve_fingerprint.normalize_performance_argv(candidate)[:3] == ["vllm", "serve", placeholder]
    assert serve_fingerprint.normalize_performance_argv(candidate)[3] == "--served-model-name=" + placeholder
    # Round 6 item 7: where a run writes its report is not part of its stack.
    reports = [["scorer", "--model", "/m", "--output", f"/run/{arm}.json",
                f"--meta-output=/run/{arm}-meta.json", "--qualify-then-score", f"/run/{arm}.q.json"]
               for arm in ("candidate", "control")]
    assert len({tuple(serve_fingerprint.normalize_performance_argv(argv)) for argv in reports}) == 1
    assert "--qualify-then-score" in serve_fingerprint.normalize_performance_argv(reports[0])
    # a performance flag that differs is not masked
    changed = [*candidate[:-1], "2"]
    assert serve_fingerprint.normalize_performance_argv(changed) != serve_fingerprint.normalize_performance_argv(candidate)
