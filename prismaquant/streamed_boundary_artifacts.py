"""Exact activation boundaries and their produced-output lifecycle."""
from __future__ import annotations

from sys import modules as _modules
from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
import dataclasses
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import stat
import time
from typing import Any

from prismaquant.dev_mode import seal_check
from .digests import bytes_sha256hex, indent2_json_file_bytes


_this = _modules[__name__]


def __getattr__(name):
    if name != "torch":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import torch
    return globals().setdefault(name, torch)


def __dir__():
    return sorted(globals().keys() | {"torch"})


@dataclass
class StreamedForwardBoundaries:
    """One exact source-model forward, cut at decoder-layer boundaries."""

    input_ids: _this.torch.Tensor
    position_ids: _this.torch.Tensor
    position_embeddings: object
    attention_mask: object
    # Explicit artifact mode stores ExactActivationReference receipts here;
    # all legacy callers continue to receive their original CPU tensors.
    activations_cpu: list[Any]
    shared_pass_state: object


@dataclass(frozen=True)
class ProducedFileReference:
    """One small file an owner wrote as a produced-output group member.

    The fields the produced-output spool reads from a writer reference
    (``path``, ``name``, ``file_bytes``, ``sha256``). It is not an exact
    entry: it has no tensor identity and no durable-progress coordinate.
    """

    path: str
    name: str
    file_bytes: int
    sha256: str
    writer_file_identity: tuple | None = dataclasses.field(default=None, compare=False, repr=False)


BOUNDARY_STORAGE_SCHEMA = "prismaquant.aura.boundary_storage.v1"
LAYER_MAJOR_BOUNDARY_STORAGE_SCHEMA = "prismaquant.aura.boundary_storage.v2"


def check_boundary_storage(config):
    """Validate the explicit exact-artifact policy without touching storage.

    Returns the policy unchanged (``None`` for none). The directory is not
    resolved, so no path component is stat'ed: a caller that only admits the
    policy, before its readset is bound, uses this (PQ #1024).
    """
    if config is None:
        return None
    fields = {"schema", "directory", "max_resident_bytes", "max_auxiliary_bytes",
              "max_artifact_bytes", "prefetch_batches"}
    if not isinstance(config, dict):
        raise ValueError("exact boundary storage requires a complete versioned policy")
    if config.get("schema") == LAYER_MAJOR_BOUNDARY_STORAGE_SCHEMA:
        fields.add("capture_order")
        if config.get("capture_order") != "layer_major":
            raise ValueError("exact boundary storage v2 requires layer_major capture_order")
    elif config.get("schema") != BOUNDARY_STORAGE_SCHEMA:
        raise ValueError("exact boundary storage requires a known policy schema")
    if set(config) != fields:
        raise ValueError("exact boundary storage requires a complete closed policy")
    for key in fields - {"schema", "directory", "capture_order"}:
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f"exact boundary storage requires positive {key}")
    if not isinstance(config["directory"], str) or not config["directory"].strip():
        raise ValueError("exact boundary storage requires an artifact directory")
    return config


#: The boundary storage policy fields that fix how the stored entries are laid
#: out and grouped: the schema, the capture order, and the read window that
#: keys every published group (``_produced_group_key`` divides the batch index
#: by it). A reader of the generation depends on them, so a resume under other
#: values refuses in both modes (PQ #1147). The byte ceilings
#: (``max_resident_bytes``, ``max_auxiliary_bytes``, ``max_artifact_bytes``)
#: bound one run's own memory and disk and are run seals; the relaunch's guards
#: enforce its own values either way.
BOUNDARY_STORAGE_LAYOUT_FIELDS = ("schema", "capture_order", "prefetch_batches")


def boundary_storage_layout_differs(recorded, running) -> bool:
    """True when two boundary storage policies lay out stored entries differently.

    That is, when their field sets differ or any of
    ``BOUNDARY_STORAGE_LAYOUT_FIELDS`` differs. A policy that differs only in
    its byte ceilings lays the entries out the same way.
    """

    if not isinstance(recorded, dict) or not isinstance(running, dict):
        return recorded != running
    if set(recorded) != set(running):
        return True
    return any(recorded.get(name) != running.get(name)
               for name in BOUNDARY_STORAGE_LAYOUT_FIELDS)


def normalize_boundary_storage(config):
    """The checked policy with its directory resolved.

    Resolving stats every component of the directory path; callers that
    only need the admission check use :func:`check_boundary_storage`.
    """
    config = check_boundary_storage(config)
    if config is None:
        return None
    return {**config, "directory": str(Path(config["directory"]).resolve())}


from .chain_range_split import (  # noqa: F401 -- shared range-split leaf
    BOUNDARY_PARTITION_RANGE_SCHEMA,
    plan_boundary_partition_ranges,
    verify_boundary_partition_coverage,
)


def _checked_owner_label(label):
    """An owner label is a plain file name: ``owners/<label>.json``."""
    if type(label) is not str or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", label):
        raise RuntimeError(f"an owner label is a plain file name, not {label!r}")
    return label


def _state_tensors(value):
    """Closed source-metadata grammar: opaque tensor owners must refuse."""
    from collections.abc import Mapping
    torch = _this.torch
    if isinstance(value, torch.Tensor):
        if value.is_meta or value.layout != torch.strided:
            raise TypeError("exact boundary storage cannot account this state tensor")
        yield value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from _state_tensors(key)
            yield from _state_tensors(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _state_tensors(item)
    elif value is not None and type(value) not in (str, bool, int, float, complex):
        raise TypeError(f"exact boundary storage cannot account opaque state {type(value).__name__}")


def _state_storage_bytes(values):
    storages = {}
    for tensor in _state_tensors(values):
        storage = tensor.untyped_storage()
        key = (str(tensor.device), storage.data_ptr(), storage.nbytes())
        storages[key] = storage.nbytes()
    return sum(storages.values())


class StreamedBoundaryArtifacts:
    """Own exact-boundary receipts and generations, never a second tensor cache.

    Tensor writing, page release and each bounded resident window are delegated
    to the existing activation artifact owner in ``perturbed_x_cache``. Working
    generations are deliberately not checkpoint inputs: an interrupted cost
    resume recaptures into a fresh generation, as the legacy producer already
    does. Only completed signed cost shards are resumable measurement state.
    """

    def __init__(self, config, *, observe_wait=nullcontext):
        self.config = normalize_boundary_storage(config)
        self.observe_wait = observe_wait
        self.identity = {key: value for key, value in self.config.items() if key != "directory"}
        self.session = None
        self.directory = None
        self._readonly = False
        self._published = False
        self._entry_directory_identity = None
        self._references = {}
        self._slots = {}
        self._forward_inputs = {}
        self._resumed = False
        self._owner_label = None
        self._owner_fields = {}
        self._active_window = None
        self._check_memory = None
        self._progress = None
        self._n_probes = 0
        self._batches = None
        self._cotangents = None
        self._status = "unused"
        self._scratch = None
        self.telemetry = {"resident_tensor_bytes": 0, "peak_resident_tensor_bytes": 0,
            "peak_auxiliary_bytes": 0, "peak_shared_cotangent_reservation_bytes": 0,
            "live_artifact_bytes": 0, "peak_artifact_bytes": 0,
            "written_tensor_bytes": 0, "read_tensor_bytes": 0,
            "written_entries": 0, "retired_entries": 0, "prefetch_windows": 0,
            "hot_read_misses": 0}

    def __enter__(self):
        return self

    def bind(self, identity, *, n_probes, check_memory=None, published=False,
             owner_label=None):
        """Start one generation; ``published`` keeps its entries on exit.

        ``owner_label`` (a forward split prep, PQ #738) mints the generation
        for a split round's owners: ``generation.json`` is written once at
        ``running`` and never again by this owner, whose own status goes to
        ``owners/<owner_label>.json``. The quanta then rebind the generation,
        and the run stays unfinished until its chain completes.

        A working generation (the single run's) is deliberately disposable:
        closing it retires every entry, because only completed cost shards
        are resumable state. A **published** generation (the distributed
        campaign's adjoint capture, contract §3.3) hands its entries to a
        sealed receipt instead: they outlive this owner for the layer quanta
        to read back, so closing it must not unlink them. The caller owns
        deliberate retirements either way.
        """
        import uuid
        from .cost_stage_checkpoint import canonical_json_sha256
        if self.session is not None:
            raise RuntimeError("exact boundary generation is already bound")
        self._n_probes = n_probes
        self._check_memory = check_memory
        self._published = bool(published)
        self.session = {"generation": uuid.uuid4().hex,
            "run_identity_sha256": canonical_json_sha256(identity, where="exact boundary source")}
        self.directory = Path(self.config["directory"]) / self.session["generation"]
        self.directory.mkdir(parents=True, exist_ok=False)
        self._status = "running"
        self._publish_status()
        if owner_label is not None:
            if not self._published:
                raise RuntimeError("only a published generation has several owners")
            self._owner_label = _checked_owner_label(owner_label)
            # The owners that rebind this generation write into it.
            (self.directory / "entries").mkdir(exist_ok=True)
            self._publish_status()

    def inspect_published_session(self, session, *, identity, pending=False,
                                  owner_label=None, owner_fields=None):
        """Read this existing generation without attaching, rebinding or writing it."""
        from .cost_stage_checkpoint import canonical_json, canonical_json_sha256
        from .schemas import strict_json_loads

        if not isinstance(session, dict) or set(session) != {"generation", "run_identity_sha256"}:
            raise RuntimeError("a chain resume names no exact boundary session")
        session = canonical_json(dict(session), where="resumed exact boundary session")
        if canonical_json_sha256(identity, where="exact boundary source") != session["run_identity_sha256"]:
            raise RuntimeError("the relaunch's bind identity is not the one the resumed session sealed")
        directory = Path(self.config["directory"]) / str(session["generation"])
        status_path = directory / "generation.json"

        def read_status(path):
            raw = path.read_bytes()
            if not pending:
                return json.loads(raw)
            return strict_json_loads(raw,
                duplicate=lambda key: RuntimeError(f"session duplicate key {key}"),
                constant=lambda key: RuntimeError(f"session invalid constant {key}"))

        try:
            status = read_status(status_path)
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"the resumed generation has no readable status file at {status_path}") from exc
        if status.get("session") != session:
            raise RuntimeError(f"{status_path} names another session than the chain resume")
        policy_refusal = RuntimeError(f"{status_path} was written under another boundary storage policy")
        if boundary_storage_layout_differs(status.get("policy"), self.identity):
            raise policy_refusal
        if pending:
            if status.get("policy") != self.identity:
                raise policy_refusal
        else:
            seal_check("boundary storage policy", status.get("policy"), self.identity,
                       where=str(status_path), refusal=policy_refusal)
        if status.get("status") not in (("running",) if pending else ("running", "failed")):
            raise RuntimeError(f"the resumed generation's status is {status.get('status')!r}; "
                               "only an interrupted run (running or failed) resumes")
        entries = directory / "entries"
        if not entries.is_dir():
            raise RuntimeError(f"the resumed generation has no entries at {directory}")
        if pending and any(entries.iterdir()):
            raise RuntimeError("diagnostic pending generation already contains source entries")
        if owner_label is not None:
            label = _checked_owner_label(owner_label)
            owner_status = read_status(directory / "owners" / (label + ".json"))
            if (owner_status.get("session") != session or owner_status.get("status") != "complete"
                    or owner_status.get("policy") != self.identity
                    or owner_status.get("owner") != {"label": label, **(owner_fields or {})}):
                raise RuntimeError("diagnostic session was not issued by its actual metadata owner")
        return session, directory

    def rebind(self, session, *, identity, n_probes, check_memory=None,
               owner_label=None):
        """Adopt this run's own published generation again (PQ #1001).

        A chain resume is the same run relaunched: it keeps the original
        session byte for byte, so the checkpoints it seals after the resume
        carry the generation every checkpoint before it carries, and bands
        from both sides form one set. ``bind`` would mint a new generation;
        this reopens the one ``session`` names instead, and refuses unless
        that generation's own status file names the same session and says
        the run did not finish (``running`` after a kill, ``failed`` after
        an exception). A ``complete`` generation has a receipt, an
        ``attached`` one is read-only, and a ``retained`` one is still owned
        by owned IO that never joined.

        ``identity`` is the bind identity the relaunch recomputed; it must
        hash to the session's ``run_identity_sha256``, as it did at ``bind``.
        The status refuses in both modes, and so does a storage policy that
        lays the entries out differently (``BOUNDARY_STORAGE_LAYOUT_FIELDS``).
        A policy that differs only in its byte
        ceilings is a run seal (PQ #1147): certified mode refuses, and dev
        mode prints a ``[DEV-MODE]`` line and reopens the generation under
        this owner's own ceilings.

        The rebound owner holds no entries yet. What the resumed chain reads
        is borrowed through :meth:`authorize_resume_inputs`.

        ``owner_label`` (a chain split quantum, PQ #738) makes this owner one
        of several of the generation: its status is written to
        ``owners/<owner_label>.json`` beside ``generation.json``, which this
        owner never rewrites.
        """
        if self.session is not None:
            raise RuntimeError("exact boundary generation is already bound")
        session, directory = self.inspect_published_session(session, identity=identity)
        if owner_label is not None:
            self._owner_label = _checked_owner_label(owner_label)
        self._n_probes = n_probes
        self._check_memory = check_memory
        self._published = True
        self._resumed = True
        self.session = session
        self.directory = directory
        self._status = "running"
        self._publish_status()

    def attach(self, session, *, n_probes):
        """Read-only bind to a published generation's exact entries."""
        if self.session is not None:
            raise RuntimeError("exact boundary generation is already bound")
        generation = str(session["generation"])
        directory = Path(self.config["directory"]) / generation
        if not (directory / "entries").is_dir():
            raise RuntimeError(
                f"attached exact boundary generation has no entries at {directory}")
        self._n_probes = int(n_probes)
        self.session = {"generation": generation,
            "run_identity_sha256": str(session["run_identity_sha256"])}
        self.directory = directory
        self._readonly = True
        self._status = "attached"

    def authorize_forward_inputs(self, references):
        """Borrow already authenticated recovery inputs without taking ownership."""
        if self._readonly or self._status != "running" or self._forward_inputs:
            raise RuntimeError("forward input authority requires a fresh writable owner")
        for reference in references:
            identity = json.loads(reference.metadata_json)["identity"]
            if identity["kind"] != "boundary" or identity["slot"] in self._slots:
                raise RuntimeError("forward recovery repeats an occupied boundary slot")
            self._forward_inputs[reference] = identity
            self._references[reference.name] = reference
            self._slots[identity["slot"]] = reference
            self.telemetry["live_artifact_bytes"] += reference.file_bytes
        if self.telemetry["live_artifact_bytes"] > self.config["max_artifact_bytes"]:
            raise RuntimeError("recovered boundaries exceed artifact budget")
        self.telemetry["peak_artifact_bytes"] = max(
            self.telemetry["peak_artifact_bytes"], self.telemetry["live_artifact_bytes"])

    def status_path(self):
        """The file this owner's status is written to.

        ``generation.json`` for the generation's one owner; a chain split
        quantum's own ``owners/<label>.json`` (PQ #738).
        """
        if self.directory is None:
            return None
        if self._owner_label is not None:
            return self.directory / "owners" / f"{self._owner_label}.json"
        return self.directory / "generation.json"

    def stamp_owner(self, **fields):
        """Add fields to a split owner's status file and write it now.

        The producer binding a later prep reads for its containment check
        is stamped here once the owner's produced output is bound.
        """
        if self._owner_label is None:
            raise RuntimeError("only a split owner stamps its own status file")
        self._owner_fields.update(fields)
        self._publish_status()

    def _publish_status(self):
        if self.directory is None or self._readonly:
            return
        from .cost_stage_checkpoint import atomic_write_bytes
        data = {"schema": self.config["schema"], "session": self.session,
                "policy": self.identity, "status": self._status,
                "working_artifacts_reusable": False, "telemetry": self.telemetry}
        if self._owner_label is not None:
            data["owner"] = {"label": self._owner_label, **self._owner_fields}
        with self.observe_wait("boundary-publication"):
            path = self.status_path()
            path.parent.mkdir(exist_ok=True)
            atomic_write_bytes(path, indent2_json_file_bytes(data))

    def _reserve(self, delta):
        value = self.telemetry["resident_tensor_bytes"] + delta
        if value < 0 or value > self.config["max_resident_bytes"]:
            raise RuntimeError("exact boundary tensor residency budget exceeded")
        if delta > 0 and self._check_memory is not None:
            self._check_memory("exact activation allocation")
        self.telemetry["resident_tensor_bytes"] = value
        self.telemetry["peak_resident_tensor_bytes"] = max(
            value, self.telemetry["peak_resident_tensor_bytes"])

    @staticmethod
    def _auxiliary_owners(batches, cotangents):
        metadata = [(batch.input_ids, batch.position_ids, batch.position_embeddings,
                     batch.attention_mask, batch.shared_pass_state) for batch in batches]
        accumulators = [cotangent.resident_tensors() for row in cotangents for cotangent in row]
        return metadata, accumulators

    def actual_auxiliary_bytes(self, batches, *, cotangents=(), extra=()):
        """Count live backing storages, distinct from the future shared reservation."""
        metadata, accumulators = self._auxiliary_owners(batches, cotangents)
        return _state_storage_bytes((metadata, accumulators, extra))

    def _auxiliary_accounted_bytes(self, batches, *, cotangents=(), extra=(),
                                   shared_extra=(), transient_bytes=0):
        """One shared auxiliary accounting for checks and transient holds.

        Retained metadata plus the larger of actual accumulator storage and
        the per-probe promised shared reservation, plus transient held
        bytes. Both ``check_auxiliary`` and transient-hold admission read
        this one calculation over watched-owner state, so a hold can never
        consume headroom already promised to shared adjoints. Point-in-time
        per-call extras belong to their own ``check_auxiliary`` admission.
        """
        metadata, actual_accumulators = self._auxiliary_owners(batches, cotangents)
        shared = [batch.shared_pass_state for batch in batches] + [shared_extra]
        reserved_shared = self._n_probes * sum(
            tensor.numel() * max(4, tensor.element_size())
            for tensor in _state_tensors(shared)
            if tensor.is_floating_point() or tensor.is_complex())
        actual_shared = _state_storage_bytes(actual_accumulators)
        return (_state_storage_bytes((metadata, extra))
                + max(actual_shared, reserved_shared) + transient_bytes,
                reserved_shared)

    def check_auxiliary(self, batches, *, cotangents=(), extra=(), shared_extra=()):
        """Bound retained metadata plus all potential per-probe shared adjoints."""
        total, reserved_shared = self._auxiliary_accounted_bytes(
            batches, cotangents=cotangents, extra=extra,
            shared_extra=shared_extra, transient_bytes=0)
        if total > self.config["max_auxiliary_bytes"]:
            raise RuntimeError("exact boundary auxiliary/shared-state residency budget exceeded")
        self.telemetry["peak_auxiliary_bytes"] = max(total, self.telemetry["peak_auxiliary_bytes"])
        self.telemetry["peak_shared_cotangent_reservation_bytes"] = max(
            reserved_shared, self.telemetry["peak_shared_cotangent_reservation_bytes"])
        if self._check_memory is not None:
            self._check_memory("exact boundary auxiliary state")

    def watch_auxiliary(self, batches, cotangents):
        """Register existing owners for deterministic end-of-call cleanup."""
        self._batches = batches
        self._cotangents = cotangents

    def watch_progress(self, reporter):
        """Report each entry to the optional reporter only after verified publication."""
        self._progress = reporter

    def _entry_identity(self, reference):
        from .perturbed_x_cache import ExactActivationReference
        if not isinstance(reference, ExactActivationReference) or (
                not self._readonly
                and self._references.get(reference.name) != reference):
            raise RuntimeError("exact boundary reference is stale or belongs to another generation")
        identity = json.loads(reference.metadata_json)["identity"]
        foreign = self._forward_inputs.get(reference) == identity
        if (identity["session"] != self.session and not foreign) or (
                not self._readonly and self._slots.get(identity["slot"]) != reference):
            raise RuntimeError("exact boundary reference has a stale generation")
        return identity

    def write(self, tensor, *, batch_index, boundary_index, probe_index=None, previous=None):
        from .perturbed_x_cache import write_exact_activation_cache_entry
        if self._status != "running":
            raise RuntimeError("exact boundary generation is not running")
        kind = "boundary" if probe_index is None else "cotangent"
        coordinates = {"batch": batch_index, "boundary": boundary_index, "probe": probe_index}
        if any(type(v) is not int or v < 0 for v in (batch_index, boundary_index)):
            raise ValueError("exact boundary coordinates must be nonnegative integers")
        if probe_index is not None and (type(probe_index) is not int or not 0 <= probe_index < self._n_probes):
            raise ValueError("exact cotangent probe coordinate is outside the run")
        slot = f"boundary-{batch_index}-{boundary_index}" if probe_index is None else f"cotangent-{probe_index}-{batch_index}"
        if previous is not None:
            old = self._entry_identity(previous)
            if (kind != "cotangent" or old["slot"] != slot
                    or old["coordinates"]["boundary"] != boundary_index + 1):
                raise RuntimeError("exact cotangent rollover changed its original coordinates")
        elif slot in self._slots:
            raise RuntimeError("exact boundary slot already exists")
        nbytes = tensor.numel() * tensor.element_size()
        file_limit = nbytes + 65536
        remaining = self.checkpoint_remaining_bytes()
        if file_limit > remaining:
            raise RuntimeError(
                "exact boundary artifact budget exceeded: "
                f"entry needs {file_limit} bytes, {remaining} remain of "
                f"{self.config['max_artifact_bytes']}")
        name = f"{slot}-at-{boundary_index}"
        identity = {"session": self.session, "slot": slot, "kind": kind, "coordinates": coordinates}
        write_directory = self.directory / "entries"
        if self._entry_directory_identity is None:
            from .staged_manifest import open_directory
            descriptor = open_directory(str(write_directory.absolute()), create=True)
            try:
                info = os.fstat(descriptor)
                self._entry_directory_identity = (info.st_dev, info.st_ino)
            finally:
                os.close(descriptor)
        write_identity = self._entry_directory_identity
        self._reserve(nbytes)
        torch = _this.torch
        try:
            with (self.observe_wait("boundary-write"),
                  torch.profiler.record_function("aura.exact_activation.write")):
                reference = write_exact_activation_cache_entry(write_directory, name, tensor,
                    identity=identity, max_tensor_bytes=nbytes, max_file_bytes=file_limit,
                    preallocate=False, durable=True, directory_identity=write_identity,
                    sync_directory=self._published)
        finally:
            self._reserve(-nbytes)
        self._references[name] = reference
        self._slots[slot] = reference
        self.telemetry["written_entries"] += 1
        self.telemetry["written_tensor_bytes"] += nbytes
        self.telemetry["live_artifact_bytes"] += reference.file_bytes
        self.telemetry["peak_artifact_bytes"] = max(
            self.telemetry["live_artifact_bytes"], self.telemetry["peak_artifact_bytes"])
        if previous is not None:
            self._retire(previous)
        if self._progress is not None:
            self._progress.entry(layer=boundary_index, partition=batch_index, kind=kind)
        if self._check_memory is not None:
            self._check_memory("exact activation publication")
        return reference

    def write_produced_files(self, files, *, kind, boundary_index):
        """Write small files into the generation directory atomically."""
        del kind, boundary_index
        from .cost_stage_checkpoint import atomic_write_bytes
        if self._status != "running":
            raise RuntimeError("exact boundary generation is not running")
        files = [(str(name), bytes(payload)) for name, payload in files]
        names = [name for name, _ in files]
        if not files or len(set(names)) != len(names) or any(
                not name or "/" in name or name.startswith(".")
                or name.endswith(".tmp") or name == "generation.json"
                for name in names):
            raise ValueError("produced files need distinct bare names")
        if any(not payload for _, payload in files):
            raise ValueError("a produced file cannot be empty")
        references = [
            ProducedFileReference(
                path=str(self.directory / name), name=name,
                file_bytes=len(payload),
                sha256=bytes_sha256hex(payload))
            for name, payload in files]
        total = sum(ref.file_bytes for ref in references)
        remaining = self.checkpoint_remaining_bytes()
        if total > remaining:
            raise RuntimeError(
                "exact boundary artifact budget exceeded: produced files need "
                f"{total} bytes, {remaining} remain of "
                f"{self.config['max_artifact_bytes']}")
        for (name, payload) in files:
            atomic_write_bytes(self.directory / name, payload)
        self._count_produced_files(total)
        return references

    def _count_produced_files(self, nbytes):
        self.telemetry["live_artifact_bytes"] += nbytes
        self.telemetry["peak_artifact_bytes"] = max(
            self.telemetry["live_artifact_bytes"],
            self.telemetry["peak_artifact_bytes"])

    def _retire(self, reference, *, missing_ok=False):
        if self._references.get(reference.name) != reference:
            raise RuntimeError("exact boundary retirement has a stale reference")
        if reference in self._forward_inputs:
            del self._references[reference.name]
            del self._forward_inputs[reference]
            self.telemetry["live_artifact_bytes"] -= reference.file_bytes
            self.telemetry["retired_entries"] += 1
            return
        Path(reference.path).unlink(missing_ok=missing_ok)
        del self._references[reference.name]
        self.telemetry["retired_entries"] += 1
        self.telemetry["live_artifact_bytes"] -= reference.file_bytes

    def retire(self, reference):
        if self._readonly:
            raise RuntimeError(
                "an attached read-only generation cannot retire entries")
        identity = self._entry_identity(reference)
        self._retire(reference)
        del self._slots[identity["slot"]]

    # ------------------------------------------------------------------
    # Checkpoint artifact budget: strided-checkpoint files counted in the
    # same max_artifact_bytes ceiling as ordinary boundary/cotangent files.
    #
    # The stage-A checkpoint writer serializes outside this owner's entry
    # directory, so write()'s pre-write check never sees those bytes. The
    # contract here is reserve-before-write: the writer computes its exact
    # file plan (tensor envelopes, serialized shared-state payloads,
    # manifest envelope, in-progress temp overlap), this owner admits the
    # whole envelope against live ordinary bytes plus live checkpoint bytes
    # plus every active/retained envelope, and only then does the writer
    # create its directory. A post-write register call could not enforce
    # the ceiling, so anything that does not fit refuses with its counts
    # before a single file lands.
    #
    # Single-owner serial writer: stage A checkpoints one boundary at a
    # time on its owning thread. At most one reservation is active; a
    # second concurrent reservation refuses rather than racing. No locks.
    # ------------------------------------------------------------------

    def checkpoint_remaining_bytes(self):
        return max(0, self.config["max_artifact_bytes"] - self.telemetry["live_artifact_bytes"])

    @contextmanager
    def prefetch(self, references):
        from .perturbed_x_cache import prefetch_exact_activation_cache_entries
        from contextlib import ExitStack
        if self._active_window is not None:
            raise RuntimeError("exact boundary windows may not overlap")
        references = tuple(references)
        for reference in references:
            self._entry_identity(reference)
        foreign = tuple(ref for ref in references if ref in self._forward_inputs)
        with ExitStack() as stack:
            if foreign:
                with self.observe_wait("boundary-read"):
                    await_forward_inputs(foreign)
            torch = _this.torch
            with self.observe_wait("boundary-read"):
                with torch.profiler.record_function("aura.exact_activation.prefetch"):
                    if self._scratch is None:
                        from .perturbed_x_cache import EntryReadScratch
                        self._scratch = EntryReadScratch()
                    context = prefetch_exact_activation_cache_entries(references, durable=False,
                        expected_session=self.session, max_tensor_bytes=self.config["max_resident_bytes"],
                        residency_check=self._reserve, scratch=self._scratch, local_paths={},
                        session_for_reference=(lambda ref: self._entry_identity(ref)["session"])
                            if self._forward_inputs else None)
                    window = stack.enter_context(context)
            self._active_window = window
            self.telemetry["prefetch_windows"] += 1
            self.telemetry["read_tensor_bytes"] += sum(ref.tensor_bytes for ref in references)
            try:
                yield window
            finally:
                self._active_window = None

    def get(self, window, reference):
        self._entry_identity(reference)
        if window is not self._active_window:
            raise RuntimeError("exact boundary lookup has no active resident window")
        try:
            return window.get(reference)
        except RuntimeError:
            self.telemetry["hot_read_misses"] += 1
            raise

    def __exit__(self, exc_type, exc, traceback):
        self._status = "failed" if exc_type is not None else (
            "attached" if self._readonly else ("complete" if self.session else "unused"))
        cleanup_error = None
        try:
            if self._active_window is not None or self.telemetry["resident_tensor_bytes"]:
                raise RuntimeError("exact boundary generation closed with a live window")
            if self._published:
                self._references.clear()
                self._slots.clear()
            else:
                for reference in list(self._references.values()):
                    self._retire(reference, missing_ok=True)
                self._slots.clear()
        except BaseException as error:
            self._status = "failed"
            cleanup_error = error
            if exc is not None:
                exc.add_note(f"boundary lifecycle cleanup also failed: {error!r}")
        finally:
            if self._scratch is not None:
                self._scratch.release()
            for batch in self._batches or ():
                batch.activations_cpu.clear()
                batch.input_ids = batch.position_ids = None
                batch.position_embeddings = batch.attention_mask = batch.shared_pass_state = None
            for row in self._cotangents or ():
                for cotangent in row:
                    cotangent.release_resident_state()
                row.clear()
            if self._batches is not None:
                self._batches.clear()
            if self._cotangents is not None:
                self._cotangents.clear()
            self._batches = self._cotangents = None
            self._check_memory = None
            try:
                self._publish_status()
            except BaseException as error:
                if exc is not None:
                    exc.add_note(f"generation status publication also failed: {error!r}")
                elif cleanup_error is None:
                    cleanup_error = error
                else:
                    cleanup_error.add_note(f"generation status publication also failed: {error!r}")
        if cleanup_error is not None and exc is None:
            raise cleanup_error
        return False

    def receipt(self):
        path = self.status_path()
        return {"policy": self.identity, "session": self.session, "status": self._status,
                "generation_manifest": str(path) if path is not None else None,
                "working_artifacts_reusable": False, "telemetry": dict(self.telemetry)}


def _boundary_window_references(batches, boundary_index, incoming, indices):
    """What one window of ``prefetched_boundary_batches`` reads, in order."""

    references = [batches[index].activations_cpu[boundary_index] for index in indices]
    if incoming is not None:
        references.extend(incoming[index] for index in indices)
    return references


def await_forward_inputs(references):
    """Require immutable declared coverage; native warm dependencies precede us."""
    from .staged_tier_policy import policy_is_active
    if not references or not policy_is_active():
        return
    from .residency_map import residency_resolver
    from .staged_lease import LeaseRefused
    resolver = residency_resolver()
    if resolver is None:
        raise LeaseRefused("forward-recovery-input-map-absent", kind="availability")
    for ref in references:
        if resolver.staged_read(ref.path, expected_sha256=ref.sha256) is None:
            raise LeaseRefused("forward-recovery-input-unpublished", kind="availability")


@contextmanager
def prefetched_boundary_batches(storage, batches, boundary_index, incoming=None,
                                then=None, window_end=None):
    """Preserve original batch order while leasing exact tensors in windows."""
    del then

    def iterate():
        size = len(batches) if storage is None else storage.config["prefetch_batches"]
        for start in range(0, len(batches), size):
            indices = range(start, min(start + size, len(batches)))
            if storage is None:
                for index in indices:
                    yield index, batches[index], batches[index].activations_cpu[boundary_index], (
                        None if incoming is None else incoming[index])
                if window_end is not None:
                    window_end()
            else:
                references = _boundary_window_references(
                    batches, boundary_index, incoming, indices)
                with storage.prefetch(references) as window:
                    for index in indices:
                        yield index, batches[index], storage.get(window, batches[index].activations_cpu[boundary_index]), (
                            None if incoming is None else storage.get(window, incoming[index]))
                    if window_end is not None:
                        window_end()

    iterator = iterate()
    try:
        yield iterator
    finally:
        iterator.close()


#: What a selected-source consumer may use of its source runner (PQ #1316).
SELECTED_SOURCE_MEMBERS = ("source_layers", "num_layers", "layer_index_for_qname",
                           "selected_weight_specs", "snapshot_selected_weights",
                           "shutdown", "context")


__all__ = [name for name in __dir__() if not name.startswith("_")]
