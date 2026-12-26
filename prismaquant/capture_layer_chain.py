"""Streamed calibration capture as retryable layer-chain quanta (PQ #1885).

The streamed capture visits every source layer once, in order, and writes
each layer's units through :class:`~prismaquant.tessera_calibration_cache.CaptureWriter`.
On a large model that is one long row: an interruption can require replaying
the traversal. Newly written entries are sealed without readback. This module cuts the
same traversal at layer boundaries into PrismaBuild rows that run one after
another, each retryable on its own:

* **A prep row, run once.** It computes the capture's traversal identity
  (everything but the source digests, PQ #1896) without reading a payload,
  records the stat fingerprint of every source file, mints the boundary
  generation the quanta share, and seals the prep record
  (``<capture>/chain/prep.json``): the identity, the layer ranges, the
  calibration batch count, the boundary storage policy and session, and the
  source fingerprints. It runs no forward and hashes no source payload.
* **Quanta, one per layer range ``[a, b)``, in order.** Each rebinds the
  generation as its own owner (``owners/capture-AAA-BBB.json``) and reads its
  source through a recording
  :class:`~prismaquant.tessera_calibration_cache.CaptureSourceAuthentication`
  bound to the prep: every file it consumes (the head shards and its own
  layers' shards, plus the small metadata files) is hashed once through the
  held descriptor its tensors are then read through, before its first tensor
  reaches the capture, and held to the prep's stat fingerprint. A census
  that declares producer digests is compared there. Nothing it does not read
  is hashed, and no stat or path record stands in for a digest; the prep's
    fingerprints refuse in certified mode; dev mode stamps their drift. It starts
    from boundary ``a`` (the predecessor's
  hidden states, read through the generation's verified windows) and runs
  ``[a, b)`` with the unchanged capture visitor, so its units are written by
  the same writer and journal as a monolithic capture's, each hashed as it
  is written. It writes boundary ``b`` for its successor and records its
  fragment: the boundary ``b`` entries, its selected initialization witness,
  each unit's record with the stat fingerprint taken when it was written,
  and the source digests it recorded. A quantum never deletes its input
  boundary. Each read window of boundary ``b`` is sealed as it is written
  (``capture-AAA-BBB.boundary-samples-S-E.json``). A successor that starts while
  its predecessor still runs waits for those seals, reads the windows as any
  successor does, and records its own fragment only when the completed
  predecessor's boundary is the one it read. If it fails before that, its units
  leave the capture: they came from a boundary nobody vouched for.
* **One attempt at a time.** An attempt claims its range with a new file
  (``capture-AAA-BBB.claim.json``) before it removes or writes anything, touches
  the claim while it runs, and removes it when it ends. A killed attempt's claim
  stays until the dispatcher, which has the job's native ending, retires it
  (:func:`retire_range`).
* **One join.** It requires the prep's ranges to tile the source layers and
  every owner to be complete, merges the selected witnesses into the full
  traversal's initialization contract and holds it to the census contract,
  and unions the quanta's recorded source digests: two quanta that read one
  file and recorded different digests refuse. It hashes only the files no
  quantum read (MTP sidecars, tokenizer assets), binds the complete roster
  into the sealed identity, and publishes the manifest from the units'
  records: each entry is held to the fingerprint its writer took, and no
  entry is read. Then it retires the interior boundaries.

The capture written this way is the monolith's, entry for entry: the same
identity, the same journal, the same per-unit files and the same manifest.
Each owner hashes a consumed file once through its held descriptor (Refs #1896).
Head shards and shards spanning ranges can recur across quanta; physical tensor
rereads also remain possible when the kernel reclaims retained clean pages.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import time

from .cost_stage_checkpoint import (
    atomic_write_bytes,
    canonical_json,
    canonical_json_sha256,
    publish_new_bytes,
)
from .digests import bytes_sha256hex, canonical_json_bytes, indent2_json_file_bytes
from .qnames import DOTTED_LAYER_QNAME

#: v2 (PQ #1896): the prep seals the traversal identity, which binds no
#: source digests; the join binds the digests the quanta recorded. A v1 prep
#: (whose identity the prep had hashed) is refused, never resumed.
PREP_SCHEMA = "prismaquant.capture_layer_chain.prep.v2"
#: v2: every range after the first records the digest of the boundary it read.
#: A v1 fragment has none, and the join takes its boundary on the owner's word.
FRAGMENT_SCHEMA = "prismaquant.capture_layer_chain.fragment.v2"
LEGACY_FRAGMENT_SCHEMA = "prismaquant.capture_layer_chain.fragment.v1"
JOIN_SCHEMA = "prismaquant.capture_layer_chain.join.v1"
BOUNDARY_RANGE_SCHEMA = "prismaquant.capture_layer_chain.boundary_range.v1"
CLAIM_SCHEMA = "prismaquant.capture_layer_chain.claim.v1"
BIND_SCHEMA = "prismaquant.capture_layer_chain.bind.v1"
PREP_OWNER_LABEL = "capture-prep"
ROLES = ("prep", "quantum", "join")
#: A running attempt touches its claim every ``CLAIM_BEAT_S``. A reader that sees no
#: touch for ``RANGE_STALL_S`` on its own clock takes the writer for dead.
RANGE_STALL_S, RANGE_POLL_S, CLAIM_BEAT_S = 300.0, 2.0, 20.0


class CaptureChainRefused(RuntimeError):
    """The capture chain cannot run or join without losing or corrupting bytes."""


# -- layout --------------------------------------------------------------------

def chain_root(capture_root) -> Path:
    return Path(capture_root) / "chain"


def prep_path(capture_root) -> Path:
    return chain_root(capture_root) / "prep.json"


def join_path(capture_root) -> Path:
    return chain_root(capture_root) / "join.json"


def range_label(start: int, stop: int) -> str:
    return f"capture-{start:03d}-{stop:03d}"


def capture_fragment_path(capture_root, start: int, stop: int) -> Path:
    return chain_root(capture_root) / f"{range_label(start, stop)}.fragment.json"


fragment_path = capture_fragment_path


def boundary_range_path(capture_root, layers, samples) -> Path:
    from .stage_a_chain_split import range_name
    return chain_root(capture_root) / f"{range_label(*layers)}.boundary-{range_name(*samples)}.json"


def range_claim_path(capture_root, start: int, stop: int) -> Path:
    return chain_root(capture_root) / f"{range_label(start, stop)}.claim.json"


def capture_generation_directory(prep) -> Path:
    return Path(prep["boundary_storage"]["directory"]) / str(prep["session"]["generation"])


generation_directory = capture_generation_directory


def capture_owner_status_path(prep, start: int, stop: int) -> Path:
    return generation_directory(prep) / "owners" / f"{range_label(start, stop)}.json"


owner_status_path = capture_owner_status_path


# -- layer ranges --------------------------------------------------------------

_RANGE = re.compile(r"(\d+):(\d+)")


def parse_layer_range(text) -> tuple[int, int]:
    """``A:B`` with ``0 <= A < B``: the source layers ``[A, B)``."""
    match = _RANGE.fullmatch(str(text).strip())
    if match is None:
        raise CaptureChainRefused(f"a capture layer range is A:B, not {text!r}")
    start, stop = int(match[1]), int(match[2])
    if not 0 <= start < stop:
        raise CaptureChainRefused(f"a capture layer range needs 0 <= A < B, not {text!r}")
    return start, stop


def parse_layer_ranges(text) -> list[tuple[int, int]]:
    """``A:B,B:C,...`` in order; tiling is :func:`require_layer_tiling`'s."""
    parts = [part for part in str(text).split(",") if part.strip()]
    if not parts:
        raise CaptureChainRefused("a capture chain names at least one layer range")
    return [parse_layer_range(part) for part in parts]


def require_layer_tiling(ranges, *, num_layers=None) -> list[tuple[int, int]]:
    """Refuse ranges that do not cover ``[0, num_layers)`` exactly once, in order.

    A gap would leave a layer's units uncaptured; an overlap would let two
    quanta write one unit and two boundaries claim one layer.
    """
    pairs = []
    for pair in ranges:
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                or any(type(value) is not int for value in pair)):
            raise CaptureChainRefused(f"a capture layer range is two integers, not {pair!r}")
        pairs.append((pair[0], pair[1]))
    if not pairs:
        raise CaptureChainRefused("a capture chain names at least one layer range")
    expected = 0
    for start, stop in pairs:
        if start < expected:
            raise CaptureChainRefused(f"capture layer range {start}:{stop} overlaps its predecessor")
        if start > expected:
            raise CaptureChainRefused(f"capture layer ranges leave layers {expected}:{start} uncovered")
        if stop <= start:
            raise CaptureChainRefused(f"capture layer range {start}:{stop} is empty")
        expected = stop
    if num_layers is not None and expected != num_layers:
        raise CaptureChainRefused(
            f"capture layer ranges cover {expected} layers; the source has {num_layers}")
    return pairs


# -- source fingerprints -------------------------------------------------------

def source_fingerprints(source_root) -> dict:
    """The stat fingerprint of every file a capture identity hashes."""
    from .streamed_model_identity import _streamed_identity_stat_fingerprint
    from .tessera_calibration_cache import capture_source_files
    return {path.name: _streamed_identity_stat_fingerprint(path)
            for path in capture_source_files(source_root)}


def require_source_fingerprints(recorded, source_root, *, where) -> None:
    """Compare recorded prep/source metadata, never authenticate payload bytes.

    Each quantum records digests from its own reads under same-descriptor
    integrity checks. D32 prep-vs-running stat or roster drift stamps and
    continues; certified mode retains the original refusal.
    """
    from .streamed_model_identity import stat_fingerprint_reusable
    from .dev_mode import seal_check
    live = source_fingerprints(source_root)
    seal_check('capture prep source roster', set(recorded), set(live), where=where,
        refusal=lambda: CaptureChainRefused(f'{where}: the source file roster changed since the prep'))
    changed = sorted(name for name, value in live.items()
                     if name not in recorded or not stat_fingerprint_reusable(value, recorded[name]))
    seal_check('capture prep source stat', recorded, live, where=where, same=not changed,
        refusal=lambda: CaptureChainRefused(
            f'{where}: source files changed since the prep hashed them: {changed[:8]}'))


# -- the prep record -----------------------------------------------------------

def bind_identity(identity, ranges, n_batches) -> dict:
    """What the boundary generation's session seals."""
    return {"schema": BIND_SCHEMA,
            "capture_identity_sha256": canonical_json_sha256(identity, where="capture identity"),
            "ranges": [list(pair) for pair in ranges], "n_batches": int(n_batches)}


def _seal_capture_document(body, *, where, field):
    body = canonical_json(body, where=where)
    return {**body, field: canonical_json_sha256(body, where=where)}


_seal = _seal_capture_document


def _read_capture_document(path, *, schema, field, what):
    """A document of ``schema`` (one, or a tuple of accepted ones) that seals its own content."""
    schemas = (schema,) if isinstance(schema, str) else schema
    try:
        document = json.loads(Path(path).read_bytes())
    except (OSError, ValueError) as exc:
        raise CaptureChainRefused(f"no readable {what} at {path}") from exc
    if not isinstance(document, dict) or document.get("schema") not in schemas:
        raise CaptureChainRefused(f"{path} is not a {schemas[0]} document")
    body = {key: value for key, value in document.items() if key != field}
    if canonical_json_sha256(body, where=what) != document.get(field):
        raise CaptureChainRefused(f"{path} does not seal its own content")
    return document


_read_sealed = _read_capture_document


def read_prep(capture_root) -> dict:
    """The prep record, its own seal checked."""
    return _read_sealed(prep_path(capture_root), schema=PREP_SCHEMA,
                        field="prep_sha256", what="capture chain prep")


def authenticate_quantum_source(capture_root, *, census_path, model, resource_check=None,
                                release_read_pages=False):
    """The quantum's recording source owner, bound to the prep (PQ #1896).

    Header inspection may open any shard. A payload read hashes its shard
    once, through the held descriptor its tensors are then read through, and
    the owner records the digest; every file it opens must still be the object
    the prep stat. The join binds what the quanta recorded.
    """
    from .tessera_calibration_cache import record_capture_source
    prep = read_prep(capture_root)
    census = json.loads(Path(census_path).read_text())
    if census.get("model") != str(model) or prep["source_root"] != str(model):
        raise CaptureChainRefused("the quantum's model is not the source the census and the prep name")
    return record_capture_source(census_path, model=model, binding_sha256=prep["prep_sha256"],
        fingerprints=prep["source_fingerprints"], resource_check=resource_check,
        release_read_pages=release_read_pages)


def prepare_capture_chain(capture_root, *, census_path, ranges, n_batches, boundary_storage, identity):
    """The prep row: seal the traversal identity, the ranges and the source's stat once.

    ``identity`` is called once, between two fingerprint passes over the
    source; both passes must agree. It returns the traversal identity, which
    binds no source digests: the quanta record those from their own reads
    and the join binds them (PQ #1896), so the prep reads no payload. Refuses
    when the chain is already prepped.
    """
    from .streamed_boundary_artifacts import StreamedBoundaryArtifacts
    ranges = require_layer_tiling(ranges)
    if type(n_batches) is not int or n_batches < 1:
        raise CaptureChainRefused("a capture chain needs at least one calibration batch")
    root = Path(capture_root).resolve()
    if prep_path(root).exists():
        raise CaptureChainRefused(f"{prep_path(root)} exists: a capture chain is prepped once")
    source_root = str(json.loads(Path(census_path).read_text())["model"])
    before = source_fingerprints(source_root)
    captured = identity()
    if source_fingerprints(source_root) != before:
        raise CaptureChainRefused("the source changed while the prep sealed it")
    if "source_files" in captured:
        raise CaptureChainRefused(
            "a capture chain prep seals the traversal identity; its quanta record the source")
    session_identity = bind_identity(captured, ranges, n_batches)
    storage = StreamedBoundaryArtifacts(boundary_storage)
    with storage:
        storage.bind(session_identity, n_probes=0, published=True, owner_label=PREP_OWNER_LABEL)
        document = _seal({"schema": PREP_SCHEMA, "identity": captured,
                          "ranges": [list(pair) for pair in ranges], "n_batches": n_batches,
                          "boundary_storage": storage.config, "session": storage.session,
                          "bind_identity": session_identity, "source_root": source_root,
                          "source_fingerprints": before},
                         where="capture chain prep", field="prep_sha256")
        path = prep_path(root)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = indent2_json_file_bytes(document)
        if not publish_new_bytes(path, payload):
            raise CaptureChainRefused(f"{path} exists: a capture chain is prepped once")
    return {"path": str(path), "sha256": bytes_sha256hex(payload), "document": document}


prepare = prepare_capture_chain


# -- fragments and owners ------------------------------------------------------

def _owner_status(prep, start, stop):
    path = owner_status_path(prep, start, stop)
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise CaptureChainRefused(f"unreadable owner status at {path}") from exc


def require_owner_complete(prep, start, stop) -> None:
    status = _owner_status(prep, start, stop)
    if (status is None or status.get("session") != prep["session"]
            or status.get("status") != "complete"):
        state = None if status is None else status.get("status")
        raise CaptureChainRefused(
            f"capture layers {start}:{stop} have owner status {state!r}, not a complete "
            "owner of this chain's generation")


def read_fragment(capture_root, prep, start, stop) -> dict:
    """One quantum's fragment, sealed and bound to this prep."""
    document = _read_sealed(fragment_path(capture_root, start, stop),
                            schema=(FRAGMENT_SCHEMA, LEGACY_FRAGMENT_SCHEMA),
                            field="fragment_sha256", what="capture chain fragment")
    if (document.get("prep_sha256") != prep["prep_sha256"]
            or document.get("layers") != [start, stop]
            or document.get("session") != prep["session"]
            or document.get("n_batches") != prep["n_batches"]):
        raise CaptureChainRefused(
            f"{fragment_path(capture_root, start, stop)} is not layers {start}:{stop} of this chain")
    return document


def boundary_ranges(prep) -> list[list[int]]:
    """The batch ranges a boundary is sealed in: the generation's read windows."""
    from .stage_a_chain_split import even_ranges
    size = prep["boundary_storage"]["prefetch_batches"]
    return even_ranges(prep["n_batches"], size, -(-prep["n_batches"] // size))


def sealed_range(capture_root, prep, layers, samples):
    """One sealed window of the boundary ``layers`` writes, or ``None`` before its seal."""
    path = boundary_range_path(capture_root, layers, samples)
    if not path.exists():
        return None
    document = _read_sealed(path, schema=BOUNDARY_RANGE_SCHEMA, field="range_sha256",
                            what="capture chain boundary range")
    if ([document.get(key) for key in ("prep_sha256", "session", "layers", "samples")]
            != [prep["prep_sha256"], prep["session"], list(layers), list(samples)]):
        raise CaptureChainRefused(f"{path} is not a range of this chain's boundary {layers[1]}")
    _boundary_references(prep, document["boundary"], layer=layers[1], samples=samples)
    return document


def remove_boundary_ranges(capture_root, prep, layers) -> None:
    """Drop a range owner's window seals: before it writes again, or after the join."""
    for samples in boundary_ranges(prep):
        boundary_range_path(capture_root, layers, samples).unlink(missing_ok=True)


AMBIGUOUS_LAYER = -1


def _unit_layer(name):
    """The layer a unit's name places it in, ``None`` without one, ``AMBIGUOUS_LAYER`` with two."""
    first = DOTTED_LAYER_QNAME.search(name)
    if first is None:
        return None
    return AMBIGUOUS_LAYER if DOTTED_LAYER_QNAME.search(name, first.start() + 1) else int(first.group(1))


def discard_range_units(capture_root, prep, layers) -> None:
    """Take a range's units out of the capture: the journal entry first, then its file."""
    from .cost_stage_checkpoint import unit_path
    from .exact_activation_contract import activation_cache_filename
    root = Path(capture_root)
    last = list(layers) == list(prep["ranges"][-1])  # it owns the units without a layer, such as the head
    for name in prep["identity"].get("units", {}):
        layer = _unit_layer(name)
        if last if layer is None else layers[0] <= layer < layers[1]:
            unit_path(root / "journal", name).unlink(missing_ok=True)
            (root / "inputs" / activation_cache_filename(name)).unlink(missing_ok=True)


def retire_range(capture_root, prep, layers, *, units) -> None:
    """Withdraw one range's ended attempt, so that a fresh one can own the range.

    For the dispatcher alone: it holds the native proof that the attempt's job
    ended, whatever its owner status says. The claim goes last. ``units`` also
    withdraws the units, which a serial retry instead recomputes and compares.
    """
    remove_boundary_ranges(capture_root, prep, layers)
    fragment_path(capture_root, *layers).unlink(missing_ok=True)
    owner_status_path(prep, *layers).unlink(missing_ok=True)
    if units:
        discard_range_units(capture_root, prep, layers)
    range_claim_path(capture_root, *layers).unlink(missing_ok=True)


def _boundary_references(prep, records, *, layer, samples) -> list:
    """The references of boundary ``layer`` for batches ``samples``: each batch once, in order, at its own path."""
    from .exact_activation_contract import activation_cache_filename
    from .joint_adjoint_checkpoints import reference_from_record
    start, stop = samples
    entries = generation_directory(prep) / "entries"
    if not isinstance(records, list) or len(records) != stop - start:
        raise CaptureChainRefused(f"boundary {layer} does not hold batches {start}:{stop}")
    references = [reference_from_record(record) for record in records]
    for batch, reference in enumerate(references, start):
        slot = f"boundary-{batch}-{layer}"
        name = f"{slot}-at-{layer}"
        if reference.name != name or json.loads(reference.metadata_json)["identity"] != {
                "session": prep["session"], "slot": slot, "kind": "boundary",
                "coordinates": {"batch": batch, "boundary": layer, "probe": None}}:
            raise CaptureChainRefused(f"boundary {layer} entry {batch} is not this chain's")
        if Path(reference.path) != entries / activation_cache_filename(name):
            raise CaptureChainRefused(f"{reference.path} is outside the chain's boundary generation")
    return references


class _BoundaryFrontier:
    """The hidden states at boundary ``layer``, read in the generation's windows.

    Each window is one verified prefetch of ``prefetch_batches`` entries; a
    tensor handed out stays valid after its window closes, because the
    reader copies every tensor out of its scratch buffer.
    """

    def __init__(self, storage, references, *, layer):
        self.storage = storage
        self.references = tuple(references)
        self.layer = layer

    def hidden_batches(self):
        size = self.storage.config["prefetch_batches"]
        for first in range(0, len(self.references), size):
            window_references = self.references[first:first + size]
            with self.storage.prefetch(window_references) as window:
                for reference in window_references:
                    yield self.storage.get(window, reference)


def quantum_range_requires_units(identity: Mapping, start: int, stop: int, *,
                                 terminal_names=(), last=False) -> bool:
    """Whether layers ``[start, stop)`` hold units this capture must record.

    A **full-scope** capture (no declared unit scope) tiles every source
    layer, so every range must verify units. A selected capture's quanta
    still tile every source layer, but a range none of its declared units
    live in verifies an empty unit map and that is its complete record --
    only when every declared unit has one owner. The final quantum owns
    declared terminal units. Other units must name exactly one decoder layer.
    """
    selected = identity.get("unit_scope") == "selected"
    requires = bool(not selected and identity.get("units"))
    for name in identity.get("units", {}):
        if name in terminal_names:
            requires |= last
            continue
        first = DOTTED_LAYER_QNAME.search(name)
        # Components can share a separator: .layers.0.layers.1. has two.
        second = None if first is None else DOTTED_LAYER_QNAME.search(name, first.start() + 1)
        if first is None or second is not None:
            if selected:
                raise CaptureChainRefused(
                    f"selected unit {name!r} names no unambiguous decoder layer; "
                    "the chain cannot tell which quantum records it")
            requires = True
            continue
        if start <= int(first.group(1)) < stop:
            requires = True
    return requires


def require_prep_identity(prep, identity, *, n_batches, label):
    """One comparability rule for fresh traversal and completed-result adoption."""
    recorded = prep["identity"]
    if (not isinstance(identity, dict) or identity.keys() != recorded.keys()
            or any(value != identity[key] for key, value in recorded.items()
                   if key != "capture_runtime")):
        raise CaptureChainRefused("this quantum's capture identity differs from the prep's")
    if n_batches != prep["n_batches"]:
        raise CaptureChainRefused(
            f"this quantum draws {n_batches} calibration batches; the prep sealed {prep['n_batches']}")
    from .dev_mode import seal_check
    seal_check("capture quantum runtime", recorded.get("capture_runtime"),
               identity.get("capture_runtime"), where=label,
               refusal=lambda: CaptureChainRefused(
                   "this quantum's capture runtime differs from the prep's"))
    return recorded


class ChainQuantum:
    """One layer range's owner of the chain's boundary generation.

    Construction checks everything a quantum can check before its forward:
    the sealed prep, its own range in the prep's tiling of this source, its
    own owner not already complete, its predecessor's owner complete with a
    fragment (or running, with its boundary's first window sealed), no live
    attempt on its range, the source files' stat fences, and that its runner
    reads through a recording descriptor owner bound to this prep.
    """

    def __init__(self, capture_root, layers, *, num_layers, source_authentication, recompute=False):
        self.root = Path(capture_root).resolve()
        self.prep = read_prep(self.root)
        if (not getattr(source_authentication, "is_recording", False) or
                getattr(source_authentication, "manifest_sha256", None) != self.prep["prep_sha256"]):
            raise CaptureChainRefused(
                "a capture chain quantum reads its source through the prep's recording owner")
        self.source_authentication = source_authentication
        self.start, self.stop = (int(value) for value in layers)
        self.num_layers = int(num_layers)
        ranges = require_layer_tiling([tuple(pair) for pair in self.prep["ranges"]],
                                      num_layers=self.num_layers)
        if (self.start, self.stop) not in ranges:
            raise CaptureChainRefused(
                f"capture layers {self.start}:{self.stop} are not a range of this chain")
        self.label = range_label(self.start, self.stop)
        self.recompute = recompute
        self.claim = range_claim_path(self.root, self.start, self.stop)
        self._require_unclaimed(self.claim.exists())
        self._require_incomplete()
        self.inputs = self.upstream = None
        index = ranges.index((self.start, self.stop))
        if index:
            before = ranges[index - 1]
            # A pipelined failure takes its units back, so each unit's range must be plain from its name.
            if (self.upstream_status(before) == "running" and range_claim_path(self.root, *before).exists()
                    and AMBIGUOUS_LAYER not in map(_unit_layer, self.prep["identity"].get("units", {}))
                    and sealed_range(self.root, self.prep, before, boundary_ranges(self.prep)[0]) is not None):
                self.upstream = before
            else:
                require_owner_complete(self.prep, *before)
                records = read_fragment(self.root, self.prep, *before)["boundary"]
                self.inputs = _boundary_references(self.prep, records, layer=self.start,
                                                   samples=(0, self.prep["n_batches"]))
        require_source_fingerprints(self.prep["source_fingerprints"], self.prep["source_root"],
                                    where=f"capture layers {self.start}:{self.stop}")
        self.storage = None
        self.outputs = []

    def _require_unclaimed(self, claimed):
        if claimed:
            raise CaptureChainRefused(
                f"capture layers {self.start}:{self.stop} have a live attempt ({self.claim}); after a kill, "
                "the dispatcher's --retry retires it on the job's native ending")

    def _require_incomplete(self):
        status = _owner_status(self.prep, self.start, self.stop)
        if status is not None and status.get("status") == "complete" and not self.recompute:
            raise CaptureChainRefused(
                f"capture layers {self.start}:{self.stop} are already complete; a quantum runs once")

    @contextmanager
    def _claimed(self):
        """Hold this range alone. A no-replace link decides between two attempts, on NFS too."""
        from .io_spans import PeriodicSampler
        body = canonical_json_bytes({"schema": CLAIM_SCHEMA, "prep_sha256": self.prep["prep_sha256"],
                                     "layers": [self.start, self.stop], "host": os.uname().nodename,
                                     "pid": os.getpid()}, where="capture range claim")
        self._require_unclaimed(not publish_new_bytes(self.claim, body + b"\n"))

        def beat():
            try:
                os.utime(self.claim)
            except FileNotFoundError:
                return False
            except OSError:
                pass  # a stalled file system: the next beat tries again

        try:
            self._require_incomplete()  # another attempt can have run since construction
            with PeriodicSampler(beat, interval_s=CLAIM_BEAT_S, name="capture-claim"):
                yield
        finally:
            self.claim.unlink(missing_ok=True)

    def upstream_status(self, layers):
        status = _owner_status(self.prep, *layers)
        return (status or {}).get("status") if (status or {}).get("session") == self.prep["session"] else None

    def _upstream_beat(self):
        try:
            return range_claim_path(self.root, *self.upstream).stat().st_mtime_ns
        except OSError:
            return None

    def await_upstream(self, ready):
        """``ready()`` once it is not ``None``; refuses a predecessor that failed, or whose claim went still."""
        seen, deadline = self._upstream_beat(), time.monotonic() + RANGE_STALL_S
        while True:
            # The status first: a writer that completes after this read has sealed everything before the next.
            status = self.upstream_status(self.upstream)
            value = ready()
            if value is not None:
                return value
            if (beat := self._upstream_beat()) != seen:
                seen, deadline = beat, time.monotonic() + RANGE_STALL_S
            if status != "running" or time.monotonic() >= deadline:
                raise CaptureChainRefused(
                    f"capture layers {self.start}:{self.stop} read a boundary that layers "
                    f"{self.upstream[0]}:{self.upstream[1]} never finished (owner status {status!r})")
            time.sleep(RANGE_POLL_S)

    def _sealed_inputs(self) -> list:
        """The running predecessor's whole boundary, each window from its seal or from the completed fragment."""
        def window(samples):
            found = sealed_range(self.root, self.prep, self.upstream, samples)
            if found is not None:
                return found["boundary"]
            if self.upstream_status(self.upstream) == "complete":
                return read_fragment(self.root, self.prep, *self.upstream)["boundary"][samples[0]:samples[1]]
            return None

        records = [record for samples in boundary_ranges(self.prep)
                   for record in self.await_upstream(lambda samples=samples: window(samples))]
        return _boundary_references(self.prep, records, layer=self.start, samples=(0, self.prep["n_batches"]))

    @property
    def last(self) -> bool:
        return self.stop == self.num_layers

    def require_identity(self, identity, *, n_batches) -> dict:
        return require_prep_identity(self.prep, identity, n_batches=n_batches,
                                     label=range_label(self.start, self.stop))

    def _remove_stale_outputs(self):
        """A failed attempt's boundary ``stop`` entries: this owner's, never its input."""
        if self.last:
            return
        remove_boundary_ranges(self.root, self.prep, (self.start, self.stop))
        from .perturbed_x_cache import activation_cache_filename
        entries = generation_directory(self.prep) / "entries"
        for batch in range(self.prep["n_batches"]):
            path = entries / activation_cache_filename(f"boundary-{batch}-{self.stop}-at-{self.stop}")
            for candidate in (path, path.with_suffix(".pt.tmp")):
                candidate.unlink(missing_ok=True)

    @contextmanager
    def owner(self):
        """Own the generation for this range; the status is ``complete`` on a clean exit.

        A pipelined range first waits for its predecessor's window seals. Its
        inputs then pass the same budget, readiness and read path as a serial one's.
        """
        from .streamed_boundary_artifacts import StreamedBoundaryArtifacts
        with self._claimed():
            # Before the status says ``running``: a reader must not find this attempt beside an old seal.
            self._remove_stale_outputs()
            try:
                with StreamedBoundaryArtifacts(self.prep["boundary_storage"]) as storage:
                    storage.rebind(self.prep["session"], identity=self.prep["bind_identity"],
                                   n_probes=0, owner_label=self.label)
                    if self.upstream is not None:
                        self.inputs = self._sealed_inputs()
                    if self.inputs is not None:
                        storage.authorize_forward_inputs(self.inputs)
                    self.storage = storage
                    try:
                        yield self
                    finally:
                        self.storage = None
            except BaseException:
                if self.upstream is not None:
                    discard_range_units(self.root, self.prep, (self.start, self.stop))
                raise

    def frontier(self):
        """The traversal's start, or ``None`` for the range that starts at layer 0."""
        if self.inputs is None:
            return None
        return _BoundaryFrontier(self.storage, self.inputs, layer=self.start)

    def boundary_consumer(self):
        """Write boundary ``stop`` for the successor, in batch order; none for the last range.

        Each read window is sealed once its last entry is durable, so one owner
        publishes each range of the boundary, and publishes it once.
        """
        if self.last:
            return None
        from .joint_adjoint_checkpoints import exact_entry_record
        ends = {stop: (start, stop) for start, stop in boundary_ranges(self.prep)}

        def consume(index, hidden):
            if index != len(self.outputs):
                raise CaptureChainRefused("capture chain boundary batches arrived out of order")
            self.outputs.append(self.storage.write(hidden, batch_index=index,
                                                   boundary_index=self.stop))
            if index + 1 not in ends:
                return
            start, stop = ends[index + 1]
            layers = (self.start, self.stop)
            document = _seal({"schema": BOUNDARY_RANGE_SCHEMA, "prep_sha256": self.prep["prep_sha256"],
                              "session": self.prep["session"], "layers": list(layers), "samples": [start, stop],
                              "boundary": [exact_entry_record(reference) for reference in self.outputs[start:stop]]},
                             where="capture chain boundary range", field="range_sha256")
            path = boundary_range_path(self.root, layers, (start, stop))
            if not publish_new_bytes(path, canonical_json_bytes(document, where="boundary range") + b"\n"):
                raise CaptureChainRefused(f"{path} exists: one owner seals a boundary range, once")
        return consume

    def complete(self, *, witness, verified, capture_binding=None, terminal_names=()) -> Path:
        """Record this range's fragment; call inside :meth:`owner`."""
        from .joint_adjoint_checkpoints import exact_entry_record
        if self.storage is None:
            raise CaptureChainRefused("a quantum records its fragment while it owns the generation")
        if len(self.outputs) != (0 if self.last else self.prep["n_batches"]):
            raise CaptureChainRefused(
                f"capture layers {self.start}:{self.stop} wrote {len(self.outputs)} boundary "
                f"entries for {self.prep['n_batches']} batches")
        if witness.get("observed_layers") != list(range(self.start, self.stop)):
            raise CaptureChainRefused("a quantum's witness names other layers than its range")
        if not verified and quantum_range_requires_units(
                self.prep["identity"], self.start, self.stop, terminal_names=terminal_names, last=self.last):
            raise CaptureChainRefused(f"capture layers {self.start}:{self.stop} verified no unit")
        payload = {"schema": FRAGMENT_SCHEMA, "prep_sha256": self.prep["prep_sha256"],
                          "session": self.prep["session"], "layers": [self.start, self.stop],
                          "num_layers": self.num_layers, "n_batches": self.prep["n_batches"],
                          "boundary": None if self.last else
                              [exact_entry_record(reference) for reference in self.outputs],
                          "witness": witness, "units": verified,
                   "source_authentication": self.source_authentication.receipt()}
        if self.inputs is not None:
            read = [exact_entry_record(reference) for reference in self.inputs]
            if self.upstream is not None:
                self.await_upstream(lambda: self.upstream_status(self.upstream) == "complete" or None)
                if read != read_fragment(self.root, self.prep, *self.upstream)["boundary"]:
                    raise CaptureChainRefused(
                        f"capture layers {self.start}:{self.stop} read another boundary {self.start} than the "
                        "one its completed predecessor recorded")
            payload["input_boundary_sha256"] = _boundary_sha256(read)
        if capture_binding is not None:
            payload["capture_binding"] = capture_binding
        document = _seal(payload, where="capture chain fragment", field="fragment_sha256")
        path = fragment_path(self.root, self.start, self.stop)
        atomic_write_bytes(path, canonical_json_bytes(document, where="capture chain fragment") + b"\n")
        return path


# -- the join ------------------------------------------------------------------

def _boundary_sha256(records) -> str:
    return canonical_json_sha256(records, where="capture chain boundary")


def require_boundary_chain(prep, fragments) -> None:
    """Every interior boundary holds each batch once at its own path, and its reader read these entries."""
    for before, after in zip(fragments, fragments[1:]):
        _boundary_references(prep, before["boundary"], layer=before["layers"][1],
                             samples=(0, prep["n_batches"]))
        if (after.get("input_boundary_sha256") != _boundary_sha256(before["boundary"])
                and not (after["schema"] == LEGACY_FRAGMENT_SCHEMA and "input_boundary_sha256" not in after)):
            raise CaptureChainRefused(
                f"capture layers {range_label(*after['layers'])} read another boundary than "
                f"{range_label(*before['layers'])} recorded")


def recorded_source_digests(prep, fragments) -> dict:
    """The union of the source digests the quanta recorded, ``{file name: sha256}``.

    Each quantum hashed what it read through the held descriptor it read it
    through (PQ #1896). Two quanta that read one file and recorded different
    digests read different bytes under one capture, and the join refuses.
    """
    from .tessera_calibration_cache import RECORDING_RECEIPT_SCHEMA
    recorded, reader = {}, {}
    for fragment in fragments:
        receipt = fragment.get("source_authentication")
        label = range_label(*fragment["layers"])
        if (not isinstance(receipt, dict) or receipt.get("schema") != RECORDING_RECEIPT_SCHEMA
                or receipt.get("binding_sha256") != prep["prep_sha256"]
                or not isinstance(receipt.get("verified_files"), list)):
            raise CaptureChainRefused(f"capture layers {label} recorded no source receipt of this prep")
        for row in receipt["verified_files"]:
            name, digest = row.get("name"), row.get("sha256")
            if recorded.setdefault(name, digest) != digest:
                raise CaptureChainRefused(
                    f"{name}: capture quanta {reader[name]} and {label} read different source bytes")
            reader.setdefault(name, label)
    return recorded


def join(capture_root, *, census_path) -> dict:
    """Publish the complete capture from the quanta's records.

    Reads no entry: each is held to the stat fingerprint its writer took. The
    source digests the quanta recorded are unioned and bound; only the files
    no quantum read are hashed (PQ #1896). The interior boundaries are retired
    only after the manifest is published, so a failed join leaves every input
    of a retry.
    """

    from .streaming_model import merge_selected_initialization_witnesses
    from .tessera_calibration_cache import (
        CaptureWriter, record_capture_source, require_capture_initialization_contract, sha256)
    root = Path(capture_root).resolve()
    prep = read_prep(root)
    identity = prep["identity"]
    if sha256(census_path) != identity["census_sha256"]:
        raise CaptureChainRefused("the join's census is not the one the prep sealed")
    ranges = require_layer_tiling(prep["ranges"])
    for start, stop in ranges:
        require_owner_complete(prep, start, stop)
    fragments = [read_fragment(root, prep, start, stop) for start, stop in ranges]
    counts = {fragment["num_layers"] for fragment in fragments}
    if len(counts) != 1:
        raise CaptureChainRefused("the quanta ran over sources of different depth")
    require_layer_tiling(ranges, num_layers=counts.pop())
    require_boundary_chain(prep, fragments)
    require_source_fingerprints(prep["source_fingerprints"], prep["source_root"],
                                where="capture chain join")
    merged = merge_selected_initialization_witnesses(
        [fragment["witness"] for fragment in fragments])
    try:
        require_capture_initialization_contract(identity["model_load_contract"], merged)
    except RuntimeError as error:
        raise CaptureChainRefused(str(error)) from error
    verified = {}
    for fragment in fragments:
        repeated = sorted(set(verified) & set(fragment["units"]))
        if repeated:
            raise CaptureChainRefused(f"two quanta verified one unit: {repeated[:8]}")
        verified.update(fragment["units"])
    if set(verified) != set(identity["units"]):
        missing = sorted(set(identity["units"]) - set(verified))
        raise CaptureChainRefused(f"the quanta verified no record for {missing[:8]}")
    recorded = recorded_source_digests(prep, fragments)
    # The join reads no payload a quantum read: it binds their digests to the
    # objects the prep stat, and hashes only what no quantum consumed.
    with record_capture_source(census_path, model=prep["source_root"],
                               binding_sha256=prep["prep_sha256"],
                               fingerprints=prep["source_fingerprints"],
                               release_read_pages=True) as source:
        source.adopt_recorded_digests(recorded)
        source_receipt = source.authenticate_complete_source()
        source_files = source.recorded_source_files()
    writer = CaptureWriter(root, census_path=census_path, identity=identity)
    receipt = writer.finish(model_load_contract=merged, verified=verified,
                            source_files=source_files)
    retired = retire_interior_boundaries(prep, fragments[:-1])
    for layers in ranges[:-1]:
        remove_boundary_ranges(root, prep, layers)
    document = {"schema": JOIN_SCHEMA, "prep_sha256": prep["prep_sha256"],
                "manifest": receipt, "source_authentication": source_receipt,
                "retired_boundary_entries": retired}
    atomic_write_bytes(join_path(root), indent2_json_file_bytes(document))
    return document


def retire_interior_boundaries(prep, fragments) -> int:
    """Unlink the boundary entries the quanta passed along; the join's alone.

    The generation's owners never unlink a published generation's entries,
    so the join removes them. ``require_boundary_chain`` held every record to
    its exact path in the generation before the manifest was published.
    Missing files are a retried join's.
    """
    retired = 0
    for fragment in fragments:
        for record in fragment["boundary"]:
            path = Path(record["path"])
            if path.exists():
                path.unlink()
                retired += 1
    return retired
