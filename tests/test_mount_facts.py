import os

import pytest

from prismaquant import mount_facts
from prismaquant.mount_facts import find_mount


@pytest.mark.parametrize("kind", ["mounts", "mountinfo"])
def test_topmost_containing_mount_owns_options(tmp_path, kind):
    table = tmp_path / kind
    if kind == "mountinfo":
        rows = (
            r"1 0 0:1 / / rw - ext4 /dev/root rw",
            r"2 1 0:2 / /stage/staged rw - autofs systemd-1 rw",
            r"3 2 0:3 / /stage/staged rw - nfs4 host:/export rw,timeo=600,retrans=2,nconnect=8",
            r"4 1 0:4 / /stage/staged/local\040disk rw - tmpfs tmpfs rw,size=100k",
        )
    else:
        rows = (
            r"/dev/root / ext4 rw 0 0",
            r"systemd-1 /stage/staged autofs rw 0 0",
            r"host:/export /stage/staged nfs4 rw,timeo=600,retrans=2,nconnect=8 0 0",
            r"tmpfs /stage/staged/local\040disk tmpfs rw,size=100k 0 0",
        )
    table.write_text("\n".join(rows))
    mounted = find_mount("/stage/staged/model/weights", table=table)
    assert mounted.point == "/stage/staged"
    assert mounted.filesystem == "nfs4"
    assert mounted.options["timeo"] == "600"
    assert mounted.options["nconnect"] == "8"
    assert find_mount("/stage/staged/local disk/a", table=table).filesystem == "tmpfs"
    assert find_mount("/stage/staged-other/a", table=table).filesystem == "ext4"


def test_later_parent_mount_cannot_replace_deeper_mount(tmp_path):
    table = tmp_path / "mountinfo"
    table.write_bytes(
        b"2 3 0:2 / /stage/staged rw - nfs4 host:/export rw,timeo=600,nconnect=8\n"
        b"1 0 0:1 / / rw - ext4 /dev/root rw\n"
        b"3 1 0:3 / /stage rw - tmpfs tmpfs rw,size=100k\n"
    )
    before = table.read_bytes()
    mounted = find_mount("/stage/staged/model/weights", table=table)
    assert mounted.point == "/stage/staged"
    assert mounted.filesystem == "nfs4"
    assert mounted.options == {"rw": "", "timeo": "600", "nconnect": "8"}
    assert table.read_bytes() == before


def test_missing_or_malformed_mount_table_has_no_facts(tmp_path):
    table = tmp_path / "mountinfo"
    assert find_mount("/a", table=table) is None
    table.write_text("1 2 -\n1 2 3 4 - nfs4\n")
    assert find_mount("/a", table=table) is None


def test_mountinfo_preserves_non_ascii_space_and_escaped_path_bytes(tmp_path):
    table = tmp_path / "mountinfo"
    point = os.fsdecode(b"/model\xc2\xa0\xff \t\n\\")
    encoded = b"/model\xc2\xa0\xff" + br"\040\011\012\134"
    table.write_bytes(b"1 0 0:1 / / rw - ext4 /dev/root rw\n"
                      b"2 1 0:2 / " + encoded + b" ro - squashfs /dev/loop0 ro\n"
                      b"3 2 0:3 / " + encoded + b"/nested\xc2\xa0mount rw - tmpfs tmpfs rw\n")
    mount = find_mount(point, table=table)
    assert mount.point == point
    assert mount.filesystem == "squashfs"
    assert mount.has_nested_mounts
    assert find_mount(point + "/nested\u00a0mount/entry", table=table).filesystem == "tmpfs"


@pytest.mark.parametrize("unverified", ["root", "pid", "mountinfo"])
@pytest.mark.parametrize("failure", ["magic", "mount ID", "missing ID"])
def test_live_mountinfo_requires_verified_descriptors(tmp_path, monkeypatch, unverified, failure):
    proc = tmp_path / "proc"
    pid = proc / str(os.getpid())
    pid.mkdir(parents=True)
    (proc / "self").symlink_to(pid.name)
    table = pid / "mountinfo"
    table.write_bytes(b"50 1 8:1 / /stage ro - squashfs /dev/sda ro\n")
    covered = {"root": proc, "pid": pid, "mountinfo": table}[unverified].stat()
    monkeypatch.setattr(mount_facts, "_filesystem_magic", lambda fd: 0x9FA0)
    assert find_mount("/stage/model", proc_root=proc, mount_id=50) is None
    assert find_mount("/stage/model", proc_root=proc, mount_id=50, read_mount_id=lambda _: 100).filesystem == "squashfs"
    if failure == "magic":
        monkeypatch.setattr(mount_facts, "_filesystem_magic", lambda fd: (
            0xEF53 if os.path.samestat(os.fstat(fd), covered) else 0x9FA0
        ))

    def read_mount_id(fd):
        if failure != "magic" and os.path.samestat(os.fstat(fd), covered):
            return None if failure == "missing ID" else 101
        return 100

    assert find_mount("/stage/model", proc_root=proc, table=table, mount_id=50, read_mount_id=read_mount_id) is None


def test_live_mountinfo_parses_the_descriptor_it_verified(tmp_path, monkeypatch):
    proc = tmp_path / "proc"
    pid = proc / str(os.getpid() + 10_000_000)
    pid.mkdir(parents=True)
    (proc / "self").symlink_to(pid.name)
    decoy = proc / str(os.getpid())
    decoy.mkdir()
    (decoy / "mountinfo").write_bytes(b"50 1 8:1 / /stage ro - squashfs /dev/sda ro\n")
    table = pid / "mountinfo"
    table.write_bytes(b"50 1 8:1 / /stage ro - squashfs /dev/sda ro\n"
                      b"51 50 8:2 / /stage/model/nested rw - ext4 /dev/sdb rw\n")
    original = table.stat()

    def mount_id_after_path_replacement(fd):
        if os.path.samestat(os.fstat(fd), original):
            table.rename(pid / "original")
            table.write_bytes(b"50 1 8:1 / /stage ro - squashfs /dev/sda ro\n")
        return 100

    monkeypatch.setattr(mount_facts, "_filesystem_magic", lambda fd: 0x9FA0)
    assert find_mount("/stage/model", proc_root=proc, mount_id=50,
                      read_mount_id=mount_id_after_path_replacement).has_nested_mounts
    assert b"nested" not in table.read_bytes()


@pytest.mark.parametrize("target", [None, "file", "worker", "../123", "0", "0123", "123"])
def test_live_mountinfo_refuses_invalid_self(tmp_path, monkeypatch, target):
    proc = tmp_path / "proc"
    for name in {str(os.getpid()), "123", "worker", "0", "0123"}:
        directory = proc / name
        directory.mkdir(parents=True)
        (directory / "mountinfo").write_bytes(b"50 1 8:1 / /stage ro - squashfs /dev/sda ro\n")
    (tmp_path / "123").symlink_to(proc / "123")
    link = proc / "self"
    if target == "file":
        link.write_text("123")
    elif target is not None:
        link.symlink_to(target)
    monkeypatch.setattr(mount_facts, "_filesystem_magic", lambda fd: 0x9FA0)

    def read_mount_id(fd):
        return 101 if target == "123" and os.path.samestat(os.fstat(fd), link.lstat()) else 100

    assert find_mount("/stage/model", proc_root=proc, mount_id=50, read_mount_id=read_mount_id) is None


def test_descriptor_mount_id_requires_statx_mnt_id_mask(tmp_path, monkeypatch):
    import ctypes
    from types import SimpleNamespace

    fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        assert mount_facts.descriptor_mount_id(fd) > 0

        def fake_statx(got_fd, path, flags, mask, buf):
            assert got_fd == fd and path == b"" and flags == 0x1000 and mask == 0x1000
            buf._obj.stx_mask = returned_mask
            buf._obj.stx_mnt_id = 50
            return 0

        monkeypatch.setattr(ctypes, "CDLL", lambda *a, **kw: SimpleNamespace(statx=fake_statx))
        returned_mask = 0x1000
        assert mount_facts.descriptor_mount_id(fd) == 50
        returned_mask = 0
        with pytest.raises(ValueError, match="statx did not return a mount ID"):
            mount_facts.descriptor_mount_id(fd)
    finally:
        os.close(fd)
