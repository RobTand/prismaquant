"""PQ #1361 (#1301 part 2): file, bytes and text digest sites keep their bytes.

Each site below hashed a file, a byte string or a text with its own copy of
one recipe. Each now binds or calls its owner in ``prismaquant.digests``. The
outcomes of the pre-move code on every input here (the returned digest, or the
exception type, ``str()`` and chained cause) are frozen in
``fixtures/digest_profiles_1301_files.json`` (``tests/golden_table.py``). Each
call goes through the site's live name: ``streamed_model_identity._file_sha256``
is ``cost_streaming._file_sha256`` after its move, and two retired aliases of
the owner are called as ``digests.file_sha256hex`` with the arguments each one
bound: ``lane_eligibility._sha256`` with the default block size, and
``sample_parallel_probe._sha256_file`` with 1 MiB.

File inputs straddle each block size a site reads with (1, 4, 8 and 16 MiB,
and ``hashlib.file_digest``'s 256 KiB buffer). ``str`` paths are checked only
for sites whose old signature took them.

The pytest dispatch surface is grouped per input (PQ #2349): one node per
input iterates the original ordered site lists and makes every original call
-- same Path or ``str`` argument, same extra keywords, same call order -- so
each frozen outcome keeps its own fixture row under the node's own call
ordinal. Fewer dispatch nodes, not fewer asserted outcomes.
"""
from __future__ import annotations

import importlib
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import Mock

import pytest

from prismaquant import digests
from tests.golden_table import GoldenTable, outcome

GOLDEN = GoldenTable("digest_profiles_1301_files")

_KIB = 1024
_MIB = 1024 * 1024
_SIZES = sorted({0, 1, *(edge + delta for edge in (256 * _KIB, _MIB, 4 * _MIB, 8 * _MIB, 16 * _MIB)
                          for delta in (-1, 0, 1))})


def _site(ref):
    module, _, name = ref.rpartition(".")
    return getattr(importlib.import_module(module), name)


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    root = tmp_path_factory.mktemp("digest_files")
    pattern = bytes(range(256))
    for size in _SIZES:
        (root / f"b{size}").write_bytes((pattern * (size // 256 + 1))[:size])
    (root / "directory").mkdir()
    os.symlink(root / f"b{_MIB}", root / "link")
    return root


#: ``(site, takes_str, extra keyword arguments)``.
FILE_SITES = [
    ("prismaquant.anchored_cost._sha256_file", False, {}),
    ('prismaquant.streamed_model_identity._file_sha256', False, {}),
    ("prismaquant.joint_adjoint_band._sha256_file", True, {}),
    ("prismaquant.joint_projection_backend._sha", True, {}),
    ("prismaquant.joint_quanta_join._sha_file", False, {"where": "w"}),
    ("prismaquant.digests.file_sha256hex", False, {}),
    ("prismaquant.native_receipt_table.file_sha256", True, {}),
    ("prismaquant.production_cache_stripes._sha256", False, {}),
    ("prismaquant.digests.file_sha256hex", True, {"block_size": 1024 * 1024}),
    ("prismaquant.stage_a_chain_split._file_sha256", True, {}),
    ("prismaquant.tessera_joint_aura._sha", True, {}),
    ("prismaquant.tessera_legal_domain._file_digest", True, {}),
    ("prismaquant.tessera_materialization._sha", True, {}),
    ("prismaquant.union_production_cache._file_sha256", False, {}),
    ("tools.measure_vllm_full_kl._file_sha256", True, {}),
    # #2635's private helper was removed by 60060a69c0; its callers use this binding.
    ("prismaquant.shipcard.file_sha256hex", True, {}),
]
_FILE_INPUTS = [f"b{size}" for size in _SIZES] + ["missing", "directory", "link"]


@pytest.mark.parametrize("name", _FILE_INPUTS)
def test_file_digest_site(files, name):
    path = files / name
    for ref, takes_str, kwargs in FILE_SITES:  # original site order
        site = _site(ref)
        GOLDEN.call(lambda: site(path, **kwargs), tmp=files)
        if takes_str:
            GOLDEN.call(lambda: site(str(path), **kwargs), tmp=files)


def _original_shipcard_file_sha256(path):
    # refresh_2540 shipcard blob acf1b46ab0802eada0512a22b78828bd9420bd8a.
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@pytest.mark.parametrize("name", _FILE_INPUTS)
def test_shipcard_successors_match_the_original_file_recipe(files, name):
    from prismaquant import shipcard

    file_path = files / name
    original = outcome(lambda: _original_shipcard_file_sha256(file_path), tmp=files)
    wrapped = original if "returned" in original else {"returned": "None"}
    for path in (file_path, str(file_path)):
        assert outcome(lambda: shipcard.file_sha256hex(path), tmp=files) == original
        assert outcome(lambda: shipcard.file_sha256(path), tmp=files) == wrapped


BYTES_SITES = [
    "prismaquant.emu_forward_kl._sha256",
    "tools.assemble_t4_overlay.sha",
    "tools.build_t4_overlay_catalog.sha",
    "tools.extract_layer8_native_metadata.sha",
]
_BYTES_INPUTS = {
    "empty": b"",
    "ascii": b"abc",
    "high": bytes(range(256)),
    "bytearray": bytearray(b"\x00\xff"),
    "memoryview": memoryview(b"view"),
    "text": "not bytes",
    "none": None,
}


@pytest.mark.parametrize("name", list(_BYTES_INPUTS))
def test_bytes_digest_site(name):
    for ref in BYTES_SITES:  # original site order
        site = _site(ref)
        GOLDEN.call(lambda: site(_BYTES_INPUTS[name]))


_TEXT_INPUTS = {
    "empty": "",
    "ascii": "abc",
    "non_ascii": "café \U0001f600",
    "surrogate": "a\ud800",
    "number": 12,
    "none": None,
}


@pytest.mark.parametrize("name", list(_TEXT_INPUTS))
def test_text_digest_site(name):
    site = _site("prismaquant.tessera_hessian.text_sha256")
    GOLDEN.call(lambda: site(_TEXT_INPUTS[name]))


@pytest.mark.parametrize("name", list(_TEXT_INPUTS))
def test_unit_path_site(name):
    site = _site("prismaquant.cost_stage_checkpoint.unit_path")
    GOLDEN.call(lambda: site(Path("/root"), _TEXT_INPUTS[name]))


# --- the owners ---------------------------------------------------------------

_EMPTY = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
_ABC = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_each_profile_pins_its_digest(tmp_path):
    assert digests.bytes_sha256hex(b"") == _EMPTY
    assert digests.bytes_sha256hex(memoryview(b"abc")) == _ABC
    assert digests.text_sha256hex("abc") == _ABC
    path = tmp_path / "abc"
    path.write_bytes(b"abc")
    for block_size in (1, 2, 3, digests.FILE_BLOCK_BYTES):
        assert digests.file_sha256hex(path, block_size=block_size) == _ABC
        assert digests.file_sha256hex(str(path), block_size=block_size) == _ABC


def test_transition_package_rows_match_the_shared_owner(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "tests/fixtures/digest_profiles_1301_files.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    packages = [cases for site, cases in rows.items() if site.endswith("::_package_digest@40:13")]
    assert len(packages) == 1 and packages[0], "The table must have one set of package digest rows."

    def digest(entries):
        profile = digests.LengthFramedSourceSha256()
        for name, payload in sorted(entries, key=lambda entry: Path(entry[0])):
            profile.update(name, bytes(payload) if isinstance(payload, list) else payload)
        return profile.hexdigest()

    for case, row in packages[0].items():
        recording = Mock(wraps=hashlib.sha256())
        with monkeypatch.context() as patch:
            patch.setattr(hashlib, "sha256", lambda: recording)
            actual = outcome(lambda: digest(row["entries"]))
        assert actual == row["outcome"], case
        if "frame_hex" in row:
            frame = b"".join(call.args[0] for call in recording.update.call_args_list)
            assert frame.hex() == row["frame_hex"], case


class _IndexZero:
    """An integer-index-like zero, the spelling ``read`` itself coerces."""

    def __index__(self) -> int:
        return 0


def test_file_sha256hex_refuses_zero_read_count(tmp_path):
    # A zero read count never advances, so the unguarded owner returned the
    # empty-input digest for any file (PQ #2344). The refusal is
    # content-independent -- an empty file must refuse too, not pass by
    # coincidence -- and covers every zero spelling ``read`` coerces.
    for name, payload in (("empty", b""), ("abc", b"abc")):
        path = tmp_path / name
        path.write_bytes(payload)
        for size in (0, False, _IndexZero()):
            with pytest.raises(ValueError, match="block_size"):
                digests.file_sha256hex(path, block_size=size)
            with pytest.raises(ValueError, match="block_size"):
                digests.file_sha256hex(str(path), block_size=size)


def test_file_sha256hex_keeps_read_all_and_type_refusals(tmp_path):
    path = tmp_path / "abc"
    path.write_bytes(b"abc")
    assert digests.file_sha256hex(path, block_size=-1) == _ABC
    assert digests.file_sha256hex(path, block_size=None) == _ABC
    with pytest.raises(TypeError):
        digests.file_sha256hex(path, block_size=0.0)
