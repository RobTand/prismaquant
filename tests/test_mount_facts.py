import os

import pytest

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
