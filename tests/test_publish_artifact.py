"""Publication is the blocking point (R16, ruled 2026-07-30).

The tests exercise both refusal policy and the two publication races that a
plain folder upload cannot close: local path/content mutation after verification
and a concurrent remote-head update after stale-file enumeration.
"""
from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import io
import json
import pathlib
import types

import pytest

pytestmark = pytest.mark.usefixtures("synthetic_graph_lane")

if not (pathlib.Path(__file__).resolve().parents[1] / "tools").is_dir():
    pytest.skip(
        "requires a repo checkout (tools/ scripts)",
        allow_module_level=True,
    )

from prismaquant.shipcard import (
    GOLD_SLOTS,
    REQUIRED_SLOTS,
    assert_weight_stat_attestation,
    open_shipcard,
    compute_model_sha,
    fill_slot,
    load_shipcard,
    snapshot_checkpoint_identity,
    write_shipcard,
)
from prismaquant.shipcard_slots import _snapshot_digests, make_record
import tools.publish_artifact as publisher
from tools.publish_artifact import main as publish_cli
from prismaquant.validate_quantized_model import (
    BOUNDARY_ENDPOINT,
    BOUNDARY_REQUEST_SCHEMA,
    BOUNDARY_RESPONSE_SCHEMA,
    DEFAULT_BOUNDARY_MAX_TOKENS,
    DEFAULT_BOUNDARY_REPS,
    DEFAULT_BOUNDARY_TEMPERATURE,
    DEFAULT_MAX_BOUNDARY_DEFECTS,
)
from graph_lane_fixtures import synthetic_graph_lane


def _license_card(model_dir):
    template = (pathlib.Path(__file__).resolve().parents[1] / "licenses"
                / "PRISMAQUANT-WEIGHTS-LICENSE-1.0.md").read_text()
    (model_dir / "LICENSE").write_text(template.replace("<repository>", "test-artifact"))
    tldr = template[template.index("> **TL;DR.**"):].split("\n\n", 1)[0]
    (model_dir / "README.md").write_text(
        "---\nlicense: other\nlicense_name: prismaquant-weights-license-1.0\n"
        "license_link: https://huggingface.co/rdtand/test-artifact/blob/main/LICENSE\n"
        f"---\n\n# Test artifact\n\n{tldr}\n"
    )


def _artifact(tmp_path, name="exported", *, build=None):
    model_dir = tmp_path / name
    model_dir.mkdir()
    _license_card(model_dir)
    (model_dir / "config.json").write_text('{"model_type": "qwen3"}')
    (model_dir / "model-00001-of-00001.safetensors").write_bytes(b"weights")
    open_shipcard(model_dir, build={"achieved_bpp": {"value": 4.75}, **(build or {})})
    return model_dir


_FAKE_FINGERPRINT = "f" * 64
_FAKE_COMMIT = "a" * 40

#: A gold record's generic evidence (finite metric, serve fingerprint, producer
#: commit, position count, score_positions=all) is required on EVERY lane, so
#: the publish fixtures must close the gold slots with records that look like
#: real measurements.
_GOLD_METRICS = {
    "gold.kl": {
        "kl_mean": 0.0151,
        "kl_confident_mean": 0.0143,
        "n_positions": 4088,
        "n_samples": 8,
        "seqlen": 512,
        "score_positions": "all",
    },
    "gold.ppl": {"ppl": 8.33, "mean_nll": 2.12, "n_tokens_scored": 8192},
}


def _producer_report():
    """Get the check names and default thresholds from the ship-gate producer."""
    from prismaquant import validate_quantized_model as vqm

    def serve(request, **kwargs):
        if isinstance(request, str) and request.endswith("/health"):
            return contextlib.nullcontext(types.SimpleNamespace(status=200))
        raise ConnectionRefusedError(request)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(vqm.urllib.request, "urlopen", serve)
        return vqm.run_validation("http://fixture.invalid", "probe")


def _ship_gate_record(model_sha, *, source, passed=True):
    report = _producer_report()
    ledger = {check.name: {"passed": True} for check in report.checks}
    if "perplexity" in ledger:
        ledger["perplexity"] = {
            "passed": True,
            "perplexity": 8.33,
            "mean_nll_per_tok": 2.12,
            "max_nll_per_tok": 4.50,
            "n_tokens": 8192,
            "spec_decode_detected": False,
        }
    if "boundary_behavior" in ledger:
        ledger["boundary_behavior"] = {
            "passed": True,
            "endpoint": BOUNDARY_ENDPOINT,
            "request_schema": BOUNDARY_REQUEST_SCHEMA,
            "response_schema": BOUNDARY_RESPONSE_SCHEMA,
            "n_prompts": 5,
            "reps": DEFAULT_BOUNDARY_REPS,
            "n_generations": 5 * DEFAULT_BOUNDARY_REPS,
            "n_defects": 0,
            "max_defects": DEFAULT_MAX_BOUNDARY_DEFECTS,
            "temperature": DEFAULT_BOUNDARY_TEMPERATURE,
            "max_tokens": DEFAULT_BOUNDARY_MAX_TOKENS,
            "defects_by_kind": {"zero_tag": 0, "think_stutter": 0,
                                "cap_truncation": 0},
            "failing_examples": [],
        }
    return make_record(
        slot="ship_gate", tool="validate_quantized_model.py", passed=passed,
        model_sha=model_sha, metrics=ledger,
        detail="; ".join(f"{name}=pass" for name in sorted(ledger)),
        spec_decode_detected=False,
        git_commit=_FAKE_COMMIT,
        extra={
            "base_url": "http://127.0.0.1:8000",
            "served_model_name": "probe-artifact",
            "thresholds": report.thresholds,
            "model_sha_source": source,
        },
    )


def _native_record(slot, model_sha, *, passed=True):
    # What `validate_native_export._record_arm` files: the arm it ran
    # (`arm = "eager" if enforce_eager else "graph"`) with one greedy
    # decode as evidence; a failed smoke generates nothing
    # (`_run_arm`: `passed = produced > 0`).
    arm = slot.split(".", 1)[1]
    return make_record(
        slot=slot, tool="validate_native_export.py", passed=passed,
        model_sha=model_sha,
        metrics={"arm": arm, "generated_chars": 128 if passed else 0,
                 "enforce_eager": arm == "eager", "max_new_tokens": 16},
        detail=f"{arm} smoke", git_commit=_FAKE_COMMIT)


def _close_all_slots(model_dir, *, passed=True, spec=False):
    path = model_dir / "shipcard.json"
    card = load_shipcard(path)
    slots = card["slots"]
    assert set(REQUIRED_SLOTS) <= slots.keys()
    if card.get("weight_stat_attestation") is not None:
        assert_weight_stat_attestation(card, model_dir)
    sha = compute_model_sha(model_dir)
    for slot in REQUIRED_SLOTS:
        if slot == "ship_gate":
            record = _ship_gate_record(sha, source=str(model_dir), passed=passed)
        elif slot == "native_export.graph":
            from tests.graph_receipt_fixtures import graph_fixture

            record, _ = graph_fixture(model_dir, model_sha=sha)
            record["passed"] = passed
        elif slot.startswith("native_export."):
            record = _native_record(slot, sha, passed=passed)
        else:
            is_gold = slot in GOLD_SLOTS
            record = make_record(
                slot=slot, tool="test", passed=passed, model_sha=sha,
                spec_decode_detected=(spec if is_gold else None),
                metrics=(_GOLD_METRICS.get(slot) if is_gold else None),
                serve_fingerprint=(_FAKE_FINGERPRINT if is_gold else None),
                git_commit=(_FAKE_COMMIT if is_gold else None),
            )
        if slot in GOLD_SLOTS:
            record.update(_snapshot_digests(snapshot_checkpoint_identity(model_dir, card=card)))
        slots[slot] = record
        card["updated"] = record["filled_at"]
    return write_shipcard(path, card)


def _argv(model_dir, *extra):
    return [
        str(model_dir),
        "--repo-id",
        "rdtand/test-artifact",
        "--dry-run",
        *extra,
    ]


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
            assert kwargs["revision"] == "main"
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


def test_verified_card_dry_run_freezes_and_prints_no_raw_command(tmp_path, capsys):
    model_dir = _artifact(tmp_path)
    _close_all_slots(model_dir)

    assert publish_cli(_argv(model_dir)) == 0
    captured = capsys.readouterr()
    assert "frozen snapshot VERIFIED" in captured.out
    assert "--dry-run complete" in captured.out
    assert "hf upload" not in captured.out + captured.err
    assert "forced_unverified" not in load_shipcard(model_dir / "shipcard.json")


def test_unfilled_card_refuses_and_prints_no_upload_command(tmp_path, capsys):
    model_dir = _artifact(tmp_path)

    assert publish_cli(_argv(model_dir)) == 1
    captured = capsys.readouterr()
    assert "REFUSED" in captured.err
    for slot in REQUIRED_SLOTS:
        assert f"{slot}: UNFILLED" in captured.err
    assert "hf upload" not in captured.out + captured.err


def test_failed_slot_refuses_naming_the_slot(tmp_path, capsys):
    model_dir = _artifact(tmp_path)
    _close_all_slots(model_dir, passed=False)

    assert publish_cli(_argv(model_dir)) == 1
    assert "ship_gate: FAILED" in capsys.readouterr().err


def test_spec_decode_tainted_gold_refuses(tmp_path, capsys):
    model_dir = _artifact(tmp_path)
    _close_all_slots(model_dir, spec=True)

    assert publish_cli(_argv(model_dir)) == 1
    assert "spec_decode_detected is TRUE" in capsys.readouterr().err


def test_missing_shipcard_refuses(tmp_path, capsys):
    model_dir = _artifact(tmp_path)
    (model_dir / "shipcard.json").unlink()

    assert publish_cli(_argv(model_dir)) == 2
    err = capsys.readouterr().err
    assert "canonical shipcard" in err
    assert "hf upload" not in err


@pytest.mark.parametrize(
    "malformed",
    ["{not-json", "[]", "{}", '{"slots": {}}'],
)
def test_malformed_canonical_shipcard_is_not_force_overrideable(
    tmp_path, capsys, malformed,
):
    model_dir = _artifact(tmp_path)
    (model_dir / "shipcard.json").write_text(malformed)

    assert publish_cli(_argv(
        model_dir,
        "--force-unverified",
        "--confirm-name",
        model_dir.name,
    )) == 2
    captured = capsys.readouterr()
    assert "malformed" in captured.err
    assert "never overrideable" in captured.err
    assert "frozen snapshot" not in captured.out + captured.err


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda card: card.__setitem__("schema", "prismaquant.shipcard/evil"),
        lambda card: card.__setitem__("model_sha", None),
        lambda card: card["slots"].pop("ship_gate"),
        lambda card: card["slots"].__setitem__("ship_gate", []),
    ],
)
def test_structurally_corrupt_shipcard_is_not_force_overrideable(
    tmp_path, capsys, corrupt,
):
    model_dir = _artifact(tmp_path)
    path = model_dir / "shipcard.json"
    card = load_shipcard(path)
    corrupt(card)
    write_shipcard(path, card)

    assert publish_cli(_argv(
        model_dir,
        "--force-unverified",
        "--confirm-name",
        model_dir.name,
    )) == 2
    captured = capsys.readouterr()
    assert "malformed" in captured.err
    assert "frozen snapshot" not in captured.out + captured.err


def test_force_unverified_requires_the_basename_retyped(tmp_path, capsys):
    model_dir = _artifact(tmp_path, name="ornith-35b-exported")

    assert publish_cli(_argv(
        model_dir,
        "--force-unverified",
        "--confirm-name",
        "exported",
    )) == 2
    captured = capsys.readouterr()
    assert "REFUSED" in captured.err
    assert "hf upload" not in captured.out + captured.err
    assert "forced_unverified" not in load_shipcard(model_dir / "shipcard.json")


def test_force_unverified_stamps_the_frozen_card_and_proceeds(tmp_path, capsys):
    model_dir = _artifact(tmp_path, name="ornith-35b-exported")

    assert publish_cli(_argv(
        model_dir,
        "--force-unverified",
        "--confirm-name",
        "ornith-35b-exported",
    )) == 0
    captured = capsys.readouterr()
    assert "recorded override" in captured.err
    assert "--dry-run complete" in captured.out
    assert "hf upload" not in captured.out + captured.err

    card = load_shipcard(model_dir / "shipcard.json")
    assert card["forced_unverified"] is True
    history = card["forced_unverified_history"]
    assert len(history) == 1
    assert history[0]["repo_id"] == "rdtand/test-artifact"
    assert history[0]["unfilled_slots"] == list(REQUIRED_SLOTS)
    assert any("UNFILLED" in problem for problem in history[0]["problems"])
    assert history[0]["model_sha"] == compute_model_sha(model_dir)


def test_research_stamped_card_is_refused_and_only_force_overrides(
    tmp_path, capsys,
):
    """Issue #1586 (research half): research standing is not releasable.

    ``build_shipcard`` stamps ``build.research_only: True`` from
    ``prefill_frontier_replay_claim`` (prefill-frontier replay assignments).
    Every slot on the card below is closed and verified; publication must
    still refuse until the assignment is promoted out of research, and the
    only sanctioned path past the refusal is the recorded
    ``--force-unverified`` override.
    """
    model_dir = _artifact(tmp_path, name="research-exported", build={
        "research_only": True,
        "certifies_placement": False,
        "prefill_frontier_replay": {
            "schema": "prismaquant.prefill_frontier.replay.v1",
            "frontier_digest": "0" * 64,
        },
    })
    _close_all_slots(model_dir)

    assert publish_cli(_argv(model_dir)) == 1
    captured = capsys.readouterr()
    assert "build.research_only" in captured.err
    assert "prefill_frontier_replay_claim" in captured.err
    assert "nothing was uploaded" in captured.err
    assert "hf upload" not in captured.out + captured.err
    assert "forced_unverified" not in load_shipcard(model_dir / "shipcard.json")

    assert publish_cli(_argv(
        model_dir,
        "--force-unverified",
        "--confirm-name",
        "research-exported",
    )) == 0
    card = load_shipcard(model_dir / "shipcard.json")
    assert card["forced_unverified"] is True
    assert any(
        "build.research_only" in problem
        for problem in card["forced_unverified_history"][0]["problems"]
    )


def test_external_or_symlinked_shipcard_is_never_publication_authority(
    tmp_path, capsys,
):
    model_dir = _artifact(tmp_path)
    canonical = _close_all_slots(model_dir)
    external = tmp_path / "external-shipcard.json"
    external.write_bytes(canonical.read_bytes())

    assert publish_cli(_argv(
        model_dir,
        "--shipcard",
        str(external),
        "--force-unverified",
        "--confirm-name",
        model_dir.name,
    )) == 2
    assert "canonical in-tree" in capsys.readouterr().err

    canonical.unlink()
    canonical.symlink_to(external)
    assert publish_cli(_argv(
        model_dir,
        "--force-unverified",
        "--confirm-name",
        model_dir.name,
    )) == 2
    assert "must not be a symlink" in capsys.readouterr().err


def test_nonregular_canonical_shipcard_is_never_publication_authority(
    tmp_path, capsys,
):
    model_dir = _artifact(tmp_path)
    canonical = model_dir / "shipcard.json"
    canonical.unlink()
    canonical.mkdir()

    assert publish_cli(_argv(
        model_dir,
        "--force-unverified",
        "--confirm-name",
        model_dir.name,
    )) == 2
    assert "not a regular file" in capsys.readouterr().err


@pytest.mark.parametrize(
    "extra, message",
    [
        (("--allow-patterns", "*.safetensors"), "complete artifact"),
        (("--allow-patterns",), "complete artifact"),
        (("--ignore-patterns", "shipcard.json"), "complete artifact"),
        (("--ignore-patterns",), "complete artifact"),
        (("--path-in-repo", "nested/model"), "repository root"),
    ],
)
def test_model_publish_rejects_subsets_and_non_root_paths(
    tmp_path, capsys, extra, message,
):
    model_dir = _artifact(tmp_path)
    _close_all_slots(model_dir)

    assert publish_cli(_argv(model_dir, *extra)) == 2
    captured = capsys.readouterr()
    assert message in captured.err
    assert "frozen snapshot" not in captured.out + captured.err


def test_missing_hub_refuses_without_raw_cli_fallback(tmp_path, capsys, monkeypatch):
    model_dir = _artifact(tmp_path)
    _close_all_slots(model_dir)

    def unavailable():
        raise ImportError("not installed")

    monkeypatch.setattr(publisher, "_load_hub_bindings", unavailable)
    assert publish_cli([
        str(model_dir),
        "--repo-id",
        "rdtand/test-artifact",
    ]) == 2
    captured = capsys.readouterr()
    assert "rerun this publisher" in captured.err
    assert "hf upload" not in captured.out + captured.err


def test_frozen_snapshot_survives_original_path_and_symlink_swaps(
    tmp_path, capsys, monkeypatch,
):
    model_dir = _artifact(tmp_path)
    _close_all_slots(model_dir)
    original_config = (model_dir / "config.json").read_bytes()
    original_weights = (
        model_dir / "model-00001-of-00001.safetensors"
    ).read_bytes()
    original_shipcard = (model_dir / "shipcard.json").read_bytes()
    evil_config = tmp_path / "evil-config.json"
    evil_config.write_bytes(b'{"model_type":"evil"}')
    evil_weights = tmp_path / "evil.safetensors"
    evil_weights.write_bytes(b"EVIL!!!")
    evil_shipcard = tmp_path / "evil-shipcard.json"
    evil_shipcard.write_bytes(b'{"slots":{}}')

    def swap_original_paths():
        config = model_dir / "config.json"
        weights = model_dir / "model-00001-of-00001.safetensors"
        shipcard = model_dir / "shipcard.json"
        config.unlink()
        config.symlink_to(evil_config)
        weights.unlink()
        weights.symlink_to(evil_weights)
        shipcard.unlink()
        shipcard.symlink_to(evil_shipcard)

    # Force even the tiny fixture through the held-fd/block-verified path.
    monkeypatch.setattr(publisher, "SNAPSHOT_INLINE_BYTES", 4)
    state = _FakeHubState(
        remote={
            ".gitattributes": b"hub-managed",
            "config.json": b"remote-stale-config",
            "stale.bin": b"stale",
        },
        mutate_after_freeze=swap_original_paths,
    )
    _install_fake_hub(monkeypatch, state)

    assert publish_cli([
        str(model_dir),
        "--repo-id",
        "rdtand/test-artifact",
    ]) == 0
    assert state.remote["config.json"] == original_config
    assert state.remote["model-00001-of-00001.safetensors"] == original_weights
    assert state.remote["shipcard.json"] == original_shipcard
    assert state.remote[".gitattributes"] == b"hub-managed"
    assert "stale.bin" not in state.remote
    assert set(state.remote) == {
        ".gitattributes",
        "config.json",
        "model-00001-of-00001.safetensors",
        "weight_content_manifest.json",
        "shipcard.json",
        "LICENSE",
        "README.md",
    }
    assert state.create_calls[0]["parent_commit"] == state.parent
    assert state.create_calls[0]["revision"] == "main"
    assert "stale_deleted=1" in capsys.readouterr().out


def test_in_place_mutation_after_freeze_is_detected_after_commit(
    tmp_path, capsys, monkeypatch,
):
    """Same-inode mutation across the upload window fails the publish loudly.

    The Xet transport consumes paths, not the streaming verified reader, so a
    same-inode mutation after freeze IS uploaded; the publisher's post-commit
    replay of the declared digests across its held descriptors detects it and
    refuses to report success (the commit exists and the operator is told to
    inspect before announcing)."""
    model_dir = _artifact(tmp_path)
    _close_all_slots(model_dir)
    weight = model_dir / "model-00001-of-00001.safetensors"

    def mutate_same_inode():
        weight.write_bytes(b"EVIL!!!")

    monkeypatch.setattr(publisher, "SNAPSHOT_INLINE_BYTES", 4)
    state = _FakeHubState(
        remote={".gitattributes": b"hub-managed"},
        mutate_after_freeze=mutate_same_inode,
    )
    _install_fake_hub(monkeypatch, state)

    assert publish_cli([
        str(model_dir),
        "--repo-id",
        "rdtand/test-artifact",
    ]) == 1
    assert len(state.create_calls) == 1
    err = capsys.readouterr().err
    assert "post-commit re-verification" in err
    assert "inspect the repository" in err


def test_in_place_mutation_after_preupload_cannot_change_committed_bytes(
    tmp_path, monkeypatch,
):
    model_dir = _artifact(tmp_path)
    _close_all_slots(model_dir)
    weight = model_dir / "model-00001-of-00001.safetensors"
    original_weight = weight.read_bytes()

    monkeypatch.setattr(publisher, "SNAPSHOT_INLINE_BYTES", 4)
    state = _FakeHubState(
        remote={".gitattributes": b"hub-managed"},
        mutate_before_commit=lambda: weight.write_bytes(b"EVIL!!!"),
    )
    _install_fake_hub(monkeypatch, state)

    # The upload captured the frozen bytes before the mutation, so the
    # committed object is unchanged -- and the post-commit digest replay
    # still fails the run loudly because the local inode diverged during
    # the publish window (fail-safe: never report clean success over a
    # mid-publish mutation, even a harmless-to-the-commit one).
    assert publish_cli([
        str(model_dir),
        "--repo-id",
        "rdtand/test-artifact",
    ]) == 1
    assert state.remote[weight.name] == original_weight


def test_remote_head_conflict_refuses_without_retrying_or_leaving_stale_success(
    tmp_path, capsys, monkeypatch,
):
    model_dir = _artifact(tmp_path)
    _close_all_slots(model_dir)
    state = _FakeHubState(
        remote={".gitattributes": b"hub-managed", "stale.bin": b"stale"},
        conflict=True,
    )
    _install_fake_hub(monkeypatch, state)

    assert publish_cli([
        str(model_dir),
        "--repo-id",
        "rdtand/test-artifact",
    ]) == 1
    captured = capsys.readouterr()
    assert "parent_commit CAS" in captured.err
    assert "Rerun this publisher from the beginning" in captured.err
    assert state.repo_info_calls == 2  # parent resolution plus gate read-back
    assert state.parent_list_calls == 1
    assert len(state.preupload_calls) == 1
    assert len(state.create_calls) == 1
    # The fake conflict occurs before applying any operation.
    assert "stale.bin" in state.remote


def test_identical_additions_still_force_one_parent_cas_commit(
    tmp_path, monkeypatch,
):
    model_dir = _artifact(tmp_path)
    _close_all_slots(model_dir)
    state = _FakeHubState(remote={
        ".gitattributes": b"hub-managed",
        **{path.name: path.read_bytes() for path in model_dir.iterdir()},
    })
    _install_fake_hub(monkeypatch, state)

    assert publish_cli([
        str(model_dir),
        "--repo-id",
        "rdtand/test-artifact",
    ]) == 0
    assert len(state.create_calls) == 1
    assert state.create_calls[0]["parent_commit"] == state.parent
    add_operations = [
        operation
        for operation in state.create_calls[0]["operations"]
        if isinstance(operation, _FakeAdd)
    ]
    assert add_operations
    assert all(operation._remote_oid is None for operation in add_operations)


def test_installed_hub_operation_reads_the_frozen_descriptor_exactly(
    tmp_path, monkeypatch,
):
    pytest.importorskip("huggingface_hub")
    model_dir = _artifact(tmp_path)
    _close_all_slots(model_dir)
    monkeypatch.setattr(publisher, "SNAPSHOT_INLINE_BYTES", 4)
    shipcard_sha = hashlib.sha256(
        (model_dir / "shipcard.json").read_bytes()
    ).hexdigest()

    with publisher._freeze_artifact(
        model_dir,
        expected_shipcard_sha256=shipcard_sha,
    ) as snapshot:
        bindings = publisher._load_hub_bindings()
        additions = publisher._make_additions(
            snapshot,
            prefix="",
            bindings=bindings,
        )
        assert len(additions) == len(snapshot.entries)
        for entry, operation in zip(snapshot.entries, additions, strict=True):
            assert operation.upload_info.size == entry.size
            assert operation.upload_info.sha256.hex() == entry.sha256
            with operation.as_file() as handle:
                observed = _read_all(handle)
            assert hashlib.sha256(observed).hexdigest() == entry.sha256


def test_verification_is_a_library_call_and_upload_folder_is_absent():
    src = (
        pathlib.Path(__file__).resolve().parents[1]
        / "tools"
        / "publish_artifact.py"
    ).read_text()
    assert "from prismaquant.shipcard import" in src
    assert "subprocess" not in src
    assert "from huggingface_hub import upload_folder" not in src
    assert "parent_commit=parent_commit" in src
    assert "gitignore_content=\"\"" in src
    main_src = src[src.index("def main("):]
    assert main_src.index("check_shipcard(artifact_dir") < main_src.index(
        "_load_hub_bindings()"
    )


def test_json_round_trip_of_a_forced_card(tmp_path):
    model_dir = _artifact(tmp_path, name="forced")
    publish_cli(_argv(
        model_dir,
        "--force-unverified",
        "--confirm-name",
        "forced",
    ))
    raw = json.loads((model_dir / "shipcard.json").read_text())
    assert raw["forced_unverified"] is True


def test_ship_gate_ledger_follows_the_producer_not_a_roster(monkeypatch):
    """Issue #171: the fixture asks the producer for its check names.

    Simulate the producer renaming a check: the ledger this fixture builds
    must carry the producer's new name. A roster restated from today's five
    names keeps the old one, so the card it builds silently stops matching
    what the producer files.
    """
    import dataclasses

    from prismaquant import validate_quantized_model as vqm

    real = vqm.check_mtp_acceptance

    def renamed(base_url, min_p0):
        return dataclasses.replace(
            real(base_url, min_p0), name="mtp_acceptance_v2")

    monkeypatch.setattr(vqm, "check_mtp_acceptance", renamed)
    ledger = _ship_gate_record("0" * 64, source="test")["metrics"]
    assert "mtp_acceptance_v2" in ledger
    assert "mtp_acceptance" not in ledger


def test_force_stamp_preserves_measurement_written_during_confirmation(tmp_path, monkeypatch):
    model_dir = _artifact(tmp_path)
    path = model_dir / "shipcard.json"
    slot = "native_export.eager"
    record = make_record(
        slot=slot, tool="persistence audit", passed=False,
        model_sha=load_shipcard(path)["model_sha"],
        metrics={"arm": "eager", "enforce_eager": True},
        detail="Recorded refusal; no serve performed",
    )

    def confirm(*args):
        fill_slot(path, slot, record)
        return True

    monkeypatch.setattr(publisher, "_confirm_forced", confirm)
    assert publish_cli(_argv(model_dir, "--force-unverified")) == 0

    stored = load_shipcard(path)
    assert stored["slots"][slot] == record
    assert slot not in stored["forced_unverified_history"][-1]["unfilled_slots"]


def test_force_stamp_rechecks_structural_refusal_after_confirmation(tmp_path, monkeypatch):
    model_dir = _artifact(tmp_path)
    path = model_dir / "shipcard.json"

    def confirm(*args):
        card = load_shipcard(path)
        card["slots"].pop("ship_gate")
        write_shipcard(path, card)
        return True

    monkeypatch.setattr(publisher, "_confirm_forced", confirm)
    assert publish_cli(_argv(model_dir, "--force-unverified")) == 2
    stored = load_shipcard(path)
    assert "ship_gate" not in stored["slots"]
    assert "forced_unverified" not in stored


def test_frozen_large_tessera_manifest_sidecar_and_gguf_verify_via_held_fds(
    tmp_path, monkeypatch,
):
    """Finding 10: publisher verifies >SNAPSHOT_INLINE_BYTES manifests, sidecars, and GGUF via held FDs."""
    import prismaquant.tessera_route_receipt as receipt
    import prismaquant.tessera_route_trace_gate as trace_gate
    import prismaquant.tessera_shipcard as ts
    from prismaquant.shipcard import (
        ROUTE_HISTOGRAM_SCHEMA,
        UNIFORM_CONTROL_SLOT,
        snapshot_checkpoint_identity,
    )
    from prismaquant.shipcard_slots import (
        UNIFORM_CONTROL_MANIFEST_BINDING_SCHEMA,
        _encode_manifest_gzip_b64,
        _performance_stack_fingerprint,
        _serve_manifest_fingerprint,
        make_uniform_control_record,
    )
    from prismaquant.tessera_runtime_contract import TESSERA_DEV_PIN_ANSWER
    from prismaquant.tessera_shipcard import (
        ROUTE_CENSUS_SLOT,
        ROUTE_TRACE_SLOT,
        make_route_census_record,
        make_route_trace_record,
    )

    monkeypatch.setattr(
        receipt,
        "_current_scoped_contract",
        lambda: (_ for _ in ()).throw(ModuleNotFoundError("No module named 'tessera'", name="tessera")),
    )
    monkeypatch.setattr(
        trace_gate,
        "load_trace_contract",
        lambda: (
            {"sm_121": {"TESSERA_BF16_K1": "bf16_unquantized"}},
            {"TESSERA_BF16_K1": {"family": "TESSERA_BF16_K1", "grid": "BF16"}},
        ),
    )
    monkeypatch.setattr(ts, "check_uniform_control_dominance", lambda *a, **k: None)

    def _signed_sm(session_id: str) -> dict:
        manifest = {
            "schema": "prismaquant.serve_manifest/1",
            "image": "vllm-tessera@sha256:" + "d" * 64,
            "gpu_name": "GB10",
            "gpu_uuid": "gpu-0",
            "gpu_count": 1,
            "driver_version": "595.84",
            "compute_capability": "12.1",
            "gpu_compute_capabilities": ["12.1"],
            "package_versions": {"vllm": "0.19.0"},
            "vllm_compilation_provenance": {"source": "pinned"},
            "resident_extensions": ["tessera.so"],
            "residency_readable": True,
            "normalized_performance_argv": ["vllm", "serve", "<arm>"],
            "server_process_environment": {"values": {"OMP_NUM_THREADS": "1"}},
            "listener_binding": {
                "base_url": "http://127.0.0.1:8000",
                "launch_host": "127.0.0.1",
                "launch_port": "8000",
            },
            "serve_session_id": session_id,
        }
        from prismaquant.shipcard_slots import expected_native_extension_status

        manifest["native_extension_status"] = list(
            expected_native_extension_status(manifest["resident_extensions"]).values())
        manifest["performance_stack_fingerprint"] = _performance_stack_fingerprint(manifest)
        manifest["serve_fingerprint"] = _serve_manifest_fingerprint(manifest)
        return manifest

    # (a) Tessera artifact with >SNAPSHOT_INLINE_BYTES manifest + sidecar
    model_dir = tmp_path / "tessera-frozen"
    model_dir.mkdir()
    _license_card(model_dir)
    config = {
        "model_type": "qwen3",
        "quantization_config": {
            "quant_method": "tessera",
            "format": "mixed-precision",
            "config_groups": {
                "group_0": {
                    "format": "TESSERA",
                    "targets": ["model.layers.0.mlp.down_proj"],
                    "scheme": {"family": "TESSERA_BF16", "grid": "BF16", "structure": "dense"},
                }
            },
        },
    }
    (model_dir / "config.json").write_text(json.dumps(config))
    (model_dir / "model-00001-of-00001.safetensors").write_bytes(b"cand-weights-bytes")
    cand_roles = [{"tensor": "model.layers.0.mlp.down_proj.weight", "rows": 64, "cols": 64,
                   "grid": "E4M3", "q256": 1005, "wire_bytes": 2048}]
    ctrl_roles = [{**cand_roles[0], "q256": 1006, "wire_bytes": 2048}]
    cand_raw = json.dumps({"modules": {"model.layers.0.mlp": {"roles": cand_roles}},
                           "totals": {"quantized_params": 4096}}).encode()
    ctrl_raw = json.dumps({"modules": {"model.layers.0.mlp": {"roles": ctrl_roles}},
                           "totals": {"quantized_params": 4096}}).encode()
    (model_dir / "tessera_serving_manifest.json").write_bytes(cand_raw)

    open_shipcard(
        model_dir,
        build={
            "achieved_bpp": {"value": 4.0},
            "route_histogram": {
                "schema": ROUTE_HISTOGRAM_SCHEMA,
                "units_total": 1,
                "route_status_counts": {"unattested": 1},
                "activation_contracts": {},
            },
        },
        lane="tessera",
    )
    _close_all_slots(model_dir)
    card_path = model_dir / "shipcard.json"
    card = load_shipcard(card_path)
    snap = snapshot_checkpoint_identity(model_dir, card=card)
    cand_sm = _signed_sm("cand-sess")
    ctrl_sm = _signed_sm("ctrl-sess")
    card["slots"]["gold.kl"]["serve_fingerprint"] = cand_sm["serve_fingerprint"]
    card["slots"]["gold.kl"]["metrics"].update({
        "kl_mean": 0.15,
        "kl_confident_mean": 0.14,
        "weight_content_sha256": snap["weight_content_sha256"],
        "tessera_serving_manifest_sha256": snap["manifest_sha256"],
        "teacher_payload_sha256": "1" * 64,
        "corpus_sha256": "2" * 64,
        "serve_manifest": cand_sm,
        "performance_stack_fingerprint": cand_sm["performance_stack_fingerprint"],
    })
    ctrl_wsha = hashlib.sha256(b"ctrl-weights").hexdigest()
    ctrl_msha = hashlib.sha256(ctrl_raw).hexdigest()
    control_block = {
        "schema": "tessera.uniform_control.v1",
        "candidate_label": "allocated",
        "match": {
            "candidate_bits": 16384,
            "control_bits": 16384,
            "varying_params": 4096,
            "candidate_bpp": 4.0,
            "control_bpp": 4.0,
            "slack_bits": 0,
            "relative_slack_ppm": 0.0,
            "fatter_arm": "neither",
            "max_relative_slack": [1, 1000],
            "byte_matched": True,
        },
        "candidate_checkpoint": str(model_dir),
        "control_checkpoint": str(tmp_path / "ctrl"),
        "verdict": {
            "metric": "kl_vs_bf16",
            "measured": True,
            "candidate": 0.15,
            "control": 0.20,
            "candidate_over_control": 0.75,
            "beat_control": True,
        },
    }
    control_arm = {
        "tool": "test",
        "model_sha": "b" * 64,
        "git_commit": _FAKE_COMMIT,
        "serve_fingerprint": ctrl_sm["serve_fingerprint"],
        "spec_decode_detected": False,
        "metrics": {
            "kl_mean": 0.20,
            "kl_confident_mean": 0.19,
            "n_positions": 4088,
            "n_samples": 8,
            "seqlen": 512,
            "score_positions": "all",
            "weight_content_sha256": ctrl_wsha,
            "tessera_serving_manifest_sha256": ctrl_msha,
            "teacher_payload_sha256": "1" * 64,
            "corpus_sha256": "2" * 64,
            "serve_manifest": ctrl_sm,
            "performance_stack_fingerprint": ctrl_sm["performance_stack_fingerprint"],
        },
    }
    binding = {
        "schema": UNIFORM_CONTROL_MANIFEST_BINDING_SCHEMA,
        "candidate_manifest_sha256": snap["manifest_sha256"],
        "control_manifest_sha256": ctrl_msha,
        "candidate_weight_content_sha256": snap["weight_content_sha256"],
        "control_weight_content_sha256": ctrl_wsha,
        "control_manifest_gzip_b64": _encode_manifest_gzip_b64(ctrl_raw),
        "control_grid": "E4M3",
        "control_q256": 1006,
        "control_shape_multiset": [[64, 64, 1]],
        "control_dominated_by": None,
    }
    card["slots"][UNIFORM_CONTROL_SLOT] = make_uniform_control_record(
        tool="test",
        model_sha=card["model_sha"],
        control_block=control_block,
        control_arm=control_arm,
        gold_metric_key="kl_mean",
        git_commit=_FAKE_COMMIT,
        manifest_binding=binding,
    )
    card["slots"][ROUTE_CENSUS_SLOT] = make_route_census_record(
        make_record=make_record,
        tool="test",
        model_sha=card["model_sha"],
        priced_routes=["TESSERA_NVFP4"],
        route_records=[{"route": "TESSERA_NVFP4", "decoder": "native_test_decoder", "count": 128}],
        substitute_decoders=receipt.substitute_decoders_from_contract_answer(TESSERA_DEV_PIN_ANSWER),
    )
    trace = {
        "schema": "tessera.route_trace/1", "identity_version": 1,
        "rank": 0, "world_size": 1, "rank_source": "torch.distributed",
        "rank_conflict": None, "platform": "sm_121",
        "entries": [{
            "policy": "TESSERA_BF16:resident", "shape": "M1:N8:K8",
            "symbol": "torch.mm", "decoder": "torch_window",
            "contract": "bf16_unquantized", "kind": "dense",
            "launches": 1, "modules": 1, "module_names": ["model.layers.0.mlp.down_proj"],
            "unnamed_modules": 0, "dispatches_without_prefix": 0,
        }],
    }
    card["slots"][ROUTE_TRACE_SLOT] = make_route_trace_record(
        make_record=make_record,
        tool="test", model_sha=card["model_sha"],
        traces=[("rank0", trace)], expected_ranks=1,
        config_json=(model_dir / "config.json").read_text(),
        build=card.get("build"), platform="sm_121",
    )
    write_shipcard(card_path, card)

    # Force every file (>4 B) through held-FD frozen entries (no inlining).
    monkeypatch.setattr(publisher, "SNAPSHOT_INLINE_BYTES", 4)
    assert publish_cli(_argv(model_dir)) == 0

    # (b) Frozen GGUF artifact (no .safetensors) with >SNAPSHOT_INLINE_BYTES weights.
    gguf_dir = tmp_path / "gguf-frozen"
    gguf_dir.mkdir()
    _license_card(gguf_dir)
    (gguf_dir / "config.json").write_text('{"model_type": "qwen3"}')
    (gguf_dir / "model-q4.gguf").write_bytes(b"GGUF-binary-weight-payload")
    open_shipcard(gguf_dir, build={"achieved_bpp": {"value": 4.5}})
    _close_all_slots(gguf_dir)
    assert publish_cli(_argv(gguf_dir)) == 0


def test_census_stage_refusal_closes_each_held_descriptor_once(tmp_path, monkeypatch):
    import os

    model_dir = _artifact(tmp_path)
    stage = model_dir / ("shipcard.route-census-" + "a" * 64 + ".json.tmp-writer")
    stage.write_bytes(b"unfinished census")
    owner = tmp_path / "new-owner"
    owner.write_bytes(b"new owner")
    reopened = []
    close = publisher._FrozenEntry.close
    with owner.open("rb") as source:
        def transfer(entry):
            fd = entry.fd
            close(entry)
            if fd is not None:
                os.dup2(source.fileno(), fd)
                reopened.append(fd)

        monkeypatch.setattr(publisher, "SNAPSHOT_INLINE_BYTES", 1)
        monkeypatch.setattr(publisher._FrozenEntry, "close", transfer)
        card_sha = hashlib.sha256((model_dir / "shipcard.json").read_bytes()).hexdigest()
        try:
            with pytest.raises(publisher.FrozenSnapshotError, match="incomplete route census evidence stage"):
                publisher._freeze_artifact(model_dir, expected_shipcard_sha256=card_sha)
            assert reopened
            assert all(os.pread(fd, 9, 0) == b"new owner" for fd in reopened)
        finally:
            for fd in reopened:
                with contextlib.suppress(OSError):
                    os.close(fd)
