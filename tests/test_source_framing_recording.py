"""Characterize both spies against factories frozen from f4d9fa1d3c16."""
from __future__ import annotations

from contextlib import nullcontext
from importlib import import_module
import inspect

import pytest

from prismaquant import digests
from prismaquant import aura_provenance as cache
import test_pwc_source_framing_1764 as pwc_framing
import hashlib
import struct
from prismaquant import joint_aura_retained_budget_transition, joint_aura_run_transition, joint_aura_source_transition
from prismaquant import joint_aura_transition_base
from source_framing_recording import record_source_frames


# Moved from test_source_framing_1752 (PQ #6031).
# Byte identity and owner routing for the length-framed source recipe (#1752).
MODULES = tuple(module.__name__ for module in (
    joint_aura_source_transition, joint_aura_run_transition, joint_aura_retained_budget_transition))
# Frozen from the literal legacy recipe by an admitted fixture-generation action.
GOLDEN = (
    ((), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
    ((("", b""),), "15ec7bf0b50732b49f8228e07d24365338f9e3ab994b00af08e5a3bffe55fd8b"),
    ((("a", b"bc"),), "e7ab503819a08f424da9ba8421b745917f2f82f92b7e6a09ecce37d61289b827"),
    ((("ab", b"c"),), "2cfe02211ae98daa5145daefc9c3f6f87bd1c4d9231fdd7b7bc98aea18fb7215"),
    ((("nested/é.py", b"\x00\xff\r\n"), ("a", b"tail")),
     "2b2541143f63fc56d5fd5074fdd5b68c737fd52973d92df95217daebf3204c48"),
    ((("a", b"tail"), ("nested/é.py", b"\x00\xff\r\n")),
     "696aabeeef18a3c8afc6b32b28e85c8e827705eaabb39864da119f95e6ff67cb"),
    ((("same", b"one"), ("same", b"two")),
     "fb515c75a1352e81a6ba3247d21312d9f2b8b2bbbda8638fe9d2345e3d7aa5b6"),
)


def _legacy(entries):
    digest = hashlib.sha256()
    for name, payload in entries:
        encoded = name.encode()
        digest.update(struct.pack(">I", len(encoded)))
        digest.update(encoded)
        digest.update(struct.pack(">Q", len(payload)))
        digest.update(payload)
    return digest.hexdigest()


@pytest.mark.parametrize("entries,expected", GOLDEN)
def test_profile_golden_table(entries, expected):
    profile = digests.LengthFramedSourceSha256()
    for name, payload in entries:
        profile.update(name, payload)
    assert profile.hexdigest() == expected == _legacy(entries)
    assert profile.hexdigest() == expected  # observing a digest does not finish it


def test_profile_streams_and_preserves_utf8_refusal():
    profile = digests.LengthFramedSourceSha256()
    profile.update("first", b"\x00\xff")
    first = profile.hexdigest()
    assert first == _legacy((("first", b"\x00\xff"),))
    profile.update("second", b"\r\n")
    assert profile.hexdigest() == _legacy((("first", b"\x00\xff"), ("second", b"\r\n")))
    assert profile.hexdigest() != first
    with pytest.raises(UnicodeEncodeError):
        profile.update("\ud800", b"untouched")
    assert profile.hexdigest() == _legacy((("first", b"\x00\xff"), ("second", b"\r\n")))


def _fixture(module, tmp_path, monkeypatch, payload):
    root = tmp_path / "package"
    root.mkdir()
    label = module.__name__.rsplit(".", 1)[-1] + ".py"
    data = {
        label: b"transition bytes\x00\r\n",
        "source.py": b"new-normalize\r\nnew-version\x00\xff",
        "nested/é.bin": payload,
    }
    for name, raw in data.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    for name in ("__pycache__/ignored.py", "nested/ignored.pyc", "ignored.pyo"):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"must not be hashed")
    monkeypatch.setattr(module, "_SOURCE_REWRITES", {
        "source.py": [("old-normalize", "new-normalize"), ("old-version", "new-version")],
    })
    if hasattr(module, "_NEW_FILES"):
        monkeypatch.setattr(module, "_NEW_FILES", {label})
    if hasattr(module, "dev_mode_enabled"):
        monkeypatch.setattr(module, "dev_mode_enabled", lambda: False)
    current = sorted(data.items())
    original = [(name, raw.replace(b"new-version", b"old-version").replace(
        b"new-normalize", b"old-normalize")) for name, raw in current if name != label]
    monkeypatch.setattr(module, "_CONTRACT", {"source_sha256": _legacy(original)})
    return root, label, current, original


def _spy(module, monkeypatch):
    class RecordingProfile:
        def update(self, name, payload):
            self._record(name, payload)

    return record_source_frames(module, monkeypatch, RecordingProfile)


@pytest.mark.parametrize("module_name", MODULES)
@pytest.mark.parametrize("payload", (b"", b"\x00\xff\r\nUTF-8:\xc3\xa9"))
def test_source_proof_routes(module_name, payload, tmp_path, monkeypatch):
    module = import_module(module_name)
    root, label, current, original = _fixture(module, tmp_path, monkeypatch, payload)
    batches = _spy(joint_aura_transition_base, monkeypatch)
    actual = module.source_proof(root)
    assert actual == {
        "producer_source_sha256": _legacy(current),
        "reconstructed_source_sha256": _legacy(original),
        "transition_module_sha256": hashlib.sha256((root / label).read_bytes()).hexdigest(),
    }
    assert batches == [current, original]


@pytest.mark.parametrize("module_name", MODULES)
@pytest.mark.parametrize("fault,message", (
    ("missing", "unapproved or missing source hunk in source.py"),
    ("duplicate", "unapproved or missing source hunk in source.py"),
    ("incomplete", "incomplete source proof"),
    ("contract", "unapproved producer package change"),
))
def test_source_proof_refusals(module_name, fault, message, tmp_path, monkeypatch):
    module = import_module(module_name)
    root, _, _, _ = _fixture(module, tmp_path, monkeypatch, b"payload")
    if fault == "missing":
        (root / "source.py").write_bytes(b"no approved hunk")
    elif fault == "duplicate":
        (root / "source.py").write_bytes(b"new-normalize new-normalize new-version")
    elif fault == "incomplete":
        (root / "source.py").unlink()
    else:
        monkeypatch.setattr(module, "_CONTRACT", {"source_sha256": "0" * 64})
    with pytest.raises(ValueError, match=message):
        module.source_proof(root)


def test_run_dev_mode_records_actual_tree_without_reconstruction(tmp_path, monkeypatch):
    module = import_module(MODULES[1])
    root, label, current, _ = _fixture(module, tmp_path, monkeypatch, b"payload")
    monkeypatch.setattr(module, "dev_mode_enabled", lambda: True)
    monkeypatch.setattr(module, "_SOURCE_REWRITES", {"absent.py": [("old", "new")]})
    monkeypatch.setattr(module, "_CONTRACT", {"source_sha256": "0" * 64})
    warnings = []
    monkeypatch.setattr(module, "dev_warning", warnings.append)
    batches = _spy(module, monkeypatch)
    digest = _legacy(current)
    assert module.source_proof(root) == {
        "producer_source_sha256": digest,
        "reconstructed_source_sha256": digest,
        "transition_module_sha256": hashlib.sha256((root / label).read_bytes()).hexdigest(),
        "dev_uncertified": True,
    }
    assert batches == [current]
    assert len(warnings) == 1 and digest in warnings[0]


def test_actual_execution_records_clean_fixture_git_and_source_proof(tmp_path, monkeypatch):
    import subprocess

    module = import_module(MODULES[0])
    package, label, current, original = _fixture(module, tmp_path, monkeypatch, b"owned-payload")
    root = tmp_path / module.__package__
    package.rename(root)
    monkeypatch.setattr(module, "__file__", str(root / label))
    monkeypatch.delenv("PRISMAQUANT_IDENTITY_GIT_COMMIT", raising=False)

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    git("init", "-q")
    git("add", "-f", ".")
    git("-c", "user.name=Source fixture", "-c", "user.email=source@example.invalid",
        "commit", "-qm", "fixture")
    commit = git("rev-parse", "HEAD")
    assert git("status", "--porcelain", "--untracked-files=all") == ""
    before = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    assert module._actual_execution() == {
        "git_commit": commit,
        "producer_source_sha256": _legacy(current),
        "reconstructed_source_sha256": _legacy(original),
        "transition_module_sha256": hashlib.sha256(before[root / label]).hexdigest(),
    }
    assert {path: path.read_bytes() for path in before} == before
    assert git("status", "--porcelain", "--untracked-files=all") == ""
    assert git("rev-parse", "HEAD") == commit


def _frozen_source_spy(module, monkeypatch):
    batches = []

    class RecordingProfile:
        def __init__(self):
            self.owner = digests.LengthFramedSourceSha256()
            self.rows = []
            batches.append(self.rows)

        def update(self, name, payload):
            self.rows.append((name, payload))
            self.owner.update(name, payload)

        def hexdigest(self):
            return self.owner.hexdigest()

    monkeypatch.setattr(module, "LengthFramedSourceSha256", RecordingProfile, raising=False)
    return batches


def _frozen_pwc_spy(monkeypatch):
    batches = []

    class RecordingProfile:
        def __init__(self):
            self.owner = digests.LengthFramedSourceSha256()
            self.rows = []
            batches.append(self.rows)

        def update(self, name, raw):
            self.rows.append((name, raw))
            self.owner.update(name, raw)

        def hexdigest(self):
            return self.owner.hexdigest()

    monkeypatch.setattr(cache, "LengthFramedSourceSha256", RecordingProfile, raising=False)
    return batches


@pytest.fixture(params=[
    (module_name, version)
    for module_name in (*MODULES, cache.__name__)
    for version in ("frozen", "shared")
])
def recording_case(request):
    module_name, version = request.param
    module = import_module(module_name)
    if module is cache:
        factory = _frozen_pwc_spy if version == "frozen" else pwc_framing._spy

        def install(patch):
            return factory(patch)

        keyword = "raw"
    else:
        factory = _frozen_source_spy if version == "frozen" else _spy

        def install(patch):
            return factory(module, patch)

        keyword = "payload"
    return module, install, keyword


def test_recording_grouping_identity_order_and_returns(recording_case, monkeypatch):
    module, install, keyword = recording_case
    owners = []
    result = object()
    update_result = object()

    class Owner:
        def __init__(self):
            assert len(batches) == len(owners)
            self.index = len(owners)
            self.received = []
            owners.append(self)

        def update(self, name, payload):
            recorded = batches[self.index][-1]
            assert recorded[0] is name
            assert recorded[1] is payload
            self.received.append(recorded)
            return update_result

        def hexdigest(self):
            return result

    batches = install(monkeypatch)
    monkeypatch.setattr(digests, "LengthFramedSourceSha256", Owner)
    first = module.LengthFramedSourceSha256()
    second = module.LengthFramedSourceSha256()
    assert batches == [[], []]
    assert batches[0] is first.rows and batches[1] is second.rows
    assert first.rows is not second.rows
    assert first.owner is owners[0] and second.owner is owners[1]
    name = object()
    payload = bytearray(b"\x00\xff\r\n")
    other_name = object()
    other_payload = memoryview(b"other")
    assert first.update(name, payload) is None
    assert second.update(name=other_name, **{keyword: other_payload}) is None
    assert first.update(name, payload) is None
    assert batches == [owners[0].received, owners[1].received]
    assert len(batches[0]) == 2 and len(batches[1]) == 1
    assert first.hexdigest() is result
    assert first.hexdigest() is result
    assert second.hexdigest() is result
    assert len(batches[0]) == 2 and len(batches[1]) == 1


@pytest.mark.parametrize("stage", ("constructor", "update", "hexdigest"))
def test_recording_preserves_delegate_failure(recording_case, monkeypatch, stage):
    module, install, _ = recording_case
    failure = RuntimeError(f"synthetic {stage} refusal")
    name = object()
    payload = object()
    calls = []

    class Owner:
        def __init__(self):
            calls.append("constructor")
            if stage == "constructor":
                assert batches == []
                raise failure

        def update(self, actual_name, actual_payload):
            calls.append("update")
            assert batches[0][-1][0] is actual_name is name
            assert batches[0][-1][1] is actual_payload is payload
            raise failure

        def hexdigest(self):
            calls.append("hexdigest")
            raise failure

    batches = install(monkeypatch)
    monkeypatch.setattr(digests, "LengthFramedSourceSha256", Owner)
    with pytest.raises(RuntimeError, match=f"^synthetic {stage} refusal$") as error:
        profile = module.LengthFramedSourceSha256()
        if stage == "update":
            profile.update(name, payload)
        elif stage == "hexdigest":
            profile.hexdigest()
    assert error.value is failure
    assert type(error.value) is RuntimeError
    assert calls == (["constructor"] if stage == "constructor" else ["constructor", stage])
    assert batches == ([] if stage == "constructor" else
                       [[(name, payload)]] if stage == "update" else [[]])


def test_recording_keeps_local_update_keyword_signature(recording_case, monkeypatch):
    module, install, keyword = recording_case
    batches = install(monkeypatch)
    profile = module.LengthFramedSourceSha256()
    assert str(inspect.signature(type(profile).update)) == f"(self, name, {keyword})"
    assert str(inspect.signature(profile.update)) == f"(name, {keyword})"
    wrong_keyword = "raw" if keyword == "payload" else "payload"
    with pytest.raises(TypeError) as error:
        profile.update(name="name", **{wrong_keyword: b"bytes"})
    message = str(error.value).replace("_frozen_source_spy", "_spy").replace(
        "_frozen_pwc_spy", "_spy")
    assert message == ("_spy.<locals>.RecordingProfile.update() got an unexpected "
                       f"keyword argument '{wrong_keyword}'")
    assert batches == [[]]
    assert profile.update(name="name", **{keyword: b"bytes"}) is None
    assert batches == [[("name", b"bytes")]]


@pytest.mark.parametrize("present", (False, True))
@pytest.mark.parametrize("refuse", (False, True))
def test_recording_restores_patched_target(recording_case, monkeypatch, present, refuse):
    module, install, _ = recording_case
    original = object()
    if present:
        monkeypatch.setattr(module, "LengthFramedSourceSha256", original, raising=False)
    else:
        monkeypatch.delattr(module, "LengthFramedSourceSha256", raising=False)
    outcome = pytest.raises(RuntimeError, match="^caller refusal$") if refuse else nullcontext()
    with outcome:
        with pytest.MonkeyPatch.context() as patch:
            first_batches = install(patch)
            first_type = module.LengthFramedSourceSha256
            first = first_type()
            second_batches = install(patch)
            second_type = module.LengthFramedSourceSha256
            second = second_type()
            assert first_type is not second_type
            assert first_batches is not second_batches
            assert first_batches == [[]] and second_batches == [[]]
            assert first_batches[0] is first.rows
            assert second_batches[0] is second.rows
            if refuse:
                raise RuntimeError("caller refusal")
    if present:
        assert module.LengthFramedSourceSha256 is original
    else:
        assert not hasattr(module, "LengthFramedSourceSha256")


def test_recording_preserves_real_utf8_refusal(recording_case, monkeypatch):
    module, install, _ = recording_case
    batches = install(monkeypatch)
    profile = module.LengthFramedSourceSha256()
    expected = digests.LengthFramedSourceSha256()
    name = "\ud800"
    payload = b"untouched"
    with pytest.raises(UnicodeEncodeError) as direct_error:
        expected.update(name, payload)
    with pytest.raises(UnicodeEncodeError) as recorded_error:
        profile.update(name, payload)
    assert str(recorded_error.value) == str(direct_error.value)
    assert batches == [[(name, payload)]]
    assert profile.hexdigest() == expected.hexdigest()
