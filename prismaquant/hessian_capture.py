"""Read bounded Hessian captures. Authenticate each mapped tensor before release."""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import ExitStack, closing, contextmanager
import copy
import json
import math
import os
from pathlib import Path, PurePosixPath
import stat
import struct
import threading
from types import MappingProxyType

from .contract_checks import unique_json_object
from .digests import DIRECT_ASCII_SPACED_LAX_DEFAULT_STR, IncrementalSha256, is_sha256hex
from .file_identity import file_stat_signature
from .tensor_digests import CAPTURE_ALGORITHM, capture_tensor_identity, zero_float32_square_digest

CANONICAL_CAPTURE_SCHEMA = "prismaquant.calibration_cache.v2"
CANONICAL_CAPTURE_SOURCE = "campaign_prefix_f32_v1"
CANONICAL_CAPTURE = (CANONICAL_CAPTURE_SCHEMA, CANONICAL_CAPTURE_SOURCE)
HESSIAN_IDENTITY = "prismaquant.hessian_capture.v1"
HESSIAN_IDENTITY_FIELDS = ("text_sha256", "fit_tokens", "fit_ids_sha256")
CAPTURE_CONTEXT_FIELDS = ("model", "seqlen", "source")
REFERENCE_SCHEMA = "prismaquant.hessian_capture.references.v1"
LOAD_SCHEMA = "prismaquant.hessian_reference_load.v1"
BINDING_SCHEMA = "prismaquant.canonical_hessian_binding.v1"
COLLECTION_SCHEMA = "prismaquant.hessian_capture.collection.v1"
COLLECTION_BINDING_SCHEMA = "prismaquant.canonical_hessian_collection_binding.v1"
CONSUMPTION_RECEIPT_SCHEMA = "prismaquant.hessian_reference_consumption.v1"
COLLECTION_CONSUMPTION_RECEIPT_SCHEMA = "prismaquant.hessian_collection_consumption.v1"
RESIDENT_DEVICES = frozenset({"cpu", "cuda"})
MAX_METADATA_BYTES = 134_217_728
READ_BYTES = 8 << 20


class CaptureValidationError(ValueError):
    """A capture does not match the supplied evidence."""


def normalize_canonical_capture(value):
    if value is None:
        return None
    if not isinstance(value, (tuple, list)) or tuple(value) != CANONICAL_CAPTURE:
        raise CaptureValidationError("unsupported canonical capture schema or storage source")
    return CANONICAL_CAPTURE


def _hc_positive(value):
    return type(value) is int and value > 0


def _hc_nonnegative(value):
    return type(value) is int and value >= 0


def _hc_zero_max_abs(value):
    if type(value) is int:
        return value == 0
    return (type(value) is float and
            (struct.unpack('>Q', struct.pack('>d', value))[0] & 0x7FFFFFFFFFFFFFFF) == 0)


class _RoundedZero(float):
    """A nonzero census number that decoded to zero."""


def _hc_census_float(token):
    value = float(token)
    if _hc_zero_max_abs(value) and any(digit in '123456789' for digit in token.lower().partition('e')[0]):
        return _RoundedZero(value)
    return value


def _hc_require_hessian_values(name, H, count, source):
    import torch

    if count == 0:
        if H.resolve_neg().view(torch.int32).any():
            raise CaptureValidationError(f'{name}: {source} Hessian must contain only +0.0 at zero count')
    else:
        low, high = torch.aminmax(H)
        if not (math.isfinite(float(low)) and math.isfinite(float(high))):
            raise CaptureValidationError(f'{name}: {source} Hessian is nonfinite')


_hc_pairs = unique_json_object(lambda key: CaptureValidationError(f"duplicate Hessian reference JSON key: {key}"))


class _HeldFile:
    """A verified regular object whose pathname must keep naming it."""
    def __init__(self, path, *, cap):
        self.path = Path(path)
        self.fd = None
        if not self.path.is_absolute() or self.path.resolve() != self.path:
            raise CaptureValidationError('Hessian reference paths must be absolute and nonsymlink')
        try:
            # A replaced FIFO must reach fstat rather than wait for a writer.
            # O_NONBLOCK does not change regular-file reads; the same held
            # descriptor must still pass the regular-file and size checks.
            self.fd = os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            self.stat = os.fstat(self.fd)
            if not stat.S_ISREG(self.stat.st_mode) or not 0 < self.stat.st_size <= cap:
                raise CaptureValidationError('Hessian reference file exceeds its regular-file byte bound')
            self.check()
        except BaseException:
            self.close()
            raise

    def check(self):
        if self.fd is None:
            raise CaptureValidationError('Hessian reference owner is closed')
        if any(file_stat_signature(value) != file_stat_signature(self.stat) for value in
               (os.fstat(self.fd), self.path.lstat())):
            raise CaptureValidationError(f'Hessian reference source changed or was replaced: {self.path}')

    def read(self, *, expected=None, keep=False):
        digest = IncrementalSha256()
        pieces = [] if keep else None
        offset = 0
        while offset < self.stat.st_size:
            self.check()
            block = os.pread(self.fd, min(READ_BYTES, self.stat.st_size-offset), offset)
            if not block:
                raise CaptureValidationError('Hessian reference source ended during its verified read')
            digest.update(block)
            if keep:
                pieces.append(block)
            offset += len(block)
            # This is read-only input, with no dirty pages to fsync.
            os.posix_fadvise(self.fd, 0, offset, os.POSIX_FADV_DONTNEED)
        self.check()
        actual = digest.hexdigest()
        if expected is not None and actual != expected:
            raise CaptureValidationError(f'Hessian reference file checksum mismatch: {self.path}')
        return (b''.join(pieces) if keep else None), actual

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


def _hc_archive_step(name, step):
    """Report errors from archive reads as capture validation failures."""
    try:
        return step()
    except CaptureValidationError:
        raise
    except Exception as error:
        raise CaptureValidationError(f'{name}: canonical H source does not load: {error}') from error


class _ReaderGate:
    """Close waits for readers. Restore their counts even after an interrupt."""
    def __init__(self, owner):
        self.owner, self.closed = owner, False
        self.lock = threading.RLock()
        self._idle = threading.Condition(self.lock)
        self._readers = {}  # thread ident -> open reader windows

    @contextmanager
    def reading(self, held):
        tid, before = threading.get_ident(), None
        try:
            with self.lock:
                if self.closed:
                    raise CaptureValidationError(f'{self.owner} is closed')
                before = self._readers.get(tid, 0)
                self._readers[tid] = before + 1
            for item in held:
                item.check()
            yield
        finally:
            # An interrupt anywhere in the release must not strand close():
            # retry until the count is restored and waiters are woken, then
            # raise it.  The restore is unconditional, so a repeated pass
            # completes a partial one.
            interrupted = None
            while True:
                try:
                    with self._idle:
                        if before is not None:
                            self._readers[tid] = before
                            if not before:
                                del self._readers[tid]
                            self._idle.notify_all()
                    break
                except BaseException as exc:
                    interrupted = interrupted or exc
            if interrupted is not None:
                raise interrupted

    def reading_here(self):
        """Whether this thread has a reader window open on this gate."""
        with self.lock:
            return bool(self._readers.get(threading.get_ident()))

    @contextmanager
    def closing(self):
        """Refuse new readers, wait for open ones, then run the body under ``lock``."""
        with self._idle:
            # This thread's own reader window would wait for itself forever.
            if self.reading_here():
                raise RuntimeError(f'cannot close the {self.owner} from inside its own reader window')
            self.closed = True
            self._idle.wait_for(lambda: not self._readers)
            yield


def normalize_reference_binding(value):
    if isinstance(value, Mapping) and value.get('schema') == COLLECTION_BINDING_SCHEMA:
        if (set(value) != {'schema', 'collection_document_sha256', 'references'} or
                not is_sha256hex(value['collection_document_sha256']) or
                not isinstance(value['references'], list) or len(value['references']) < 2):
            raise CaptureValidationError('Hessian collection binding requires its exact document and references')
        names = []
        for child in value['references']:
            if (not isinstance(child, Mapping) or set(child) != {'path', 'sha256', 'binding'} or
                    not isinstance(child['path'], str) or not Path(child['path']).is_absolute() or
                    Path(child['path']).resolve() != Path(child['path']) or
                    not is_sha256hex(child['sha256'])):
                raise CaptureValidationError('Hessian collection binding has an invalid child')
            if (not isinstance(child['binding'], Mapping) or
                    child['binding'].get('schema') != BINDING_SCHEMA):
                raise CaptureValidationError('Hessian collection child binding is not canonical v1')
            normalize_reference_binding(child['binding'])
            names.append(child['path'])
        if names != sorted(set(names)):
            raise CaptureValidationError('Hessian collection binding children must be distinct and sorted')
        return copy.deepcopy(dict(value))
    if (not isinstance(value, Mapping) or set(value) !=
            {'schema', 'canonical_capture_sha256', 'census_sha256'} or
            value.get('schema') != BINDING_SCHEMA or
            not all(is_sha256hex(value.get(key)) for key in ('canonical_capture_sha256', 'census_sha256'))):
        raise CaptureValidationError('canonical Hessian binding requires exact manifest and census SHA-256 values')
    return dict(value)


def normalize_reference_load_policy(policy):
    if (not isinstance(policy, dict) or set(policy) !=
            {'schema', 'max_metadata_bytes', 'max_file_bytes', 'max_hessian_bytes'} or
            policy['schema'] != LOAD_SCHEMA or
            not all(_hc_positive(policy[k]) for k in policy if k != 'schema') or
            policy['max_metadata_bytes'] > MAX_METADATA_BYTES or
            policy['max_hessian_bytes'] > policy['max_file_bytes']):
        raise ValueError('Hessian reference load policy has invalid byte bounds')
    return dict(policy)


def v1_seal_header(identity: dict) -> bytes:
    return DIRECT_ASCII_SPACED_LAX_DEFAULT_STR.encoded(
        {"schema": HESSIAN_IDENTITY, "identity": identity})


def capture_sha256_from_units(provenance, units):
    """The existing v1 seal, given already bound per-unit tensor commitments."""
    identity = {field: provenance.get(field) for field in (*HESSIAN_IDENTITY_FIELDS, *CAPTURE_CONTEXT_FIELDS)}
    digest = IncrementalSha256()
    digest.update(v1_seal_header(identity))
    for name in sorted(units):
        value = units[name]
        if not isinstance(name, str) or not name or not is_sha256hex(value):
            raise CaptureValidationError('Hessian capture commitments require named SHA-256 values')
        digest.update(b'\0'+name.encode()+b'\0')
        digest.update(value.encode())
    return digest.hexdigest()


class ReferenceHessians(Mapping):
    """Hold the reference, manifest and census. Map one payload per disk lookup."""
    def __init__(self, path, *, canonical_capture=None, verify_digests=False):
        self._gate = _ReaderGate('Hessian reference owner')
        self._held = []
        self._verify_digests = verify_digests
        self._verified = set()
        self._identity_unit = self._identity_file = None
        self._resident = None
        self._resident_was_bound = False
        self._resident_observed = set()
        self._resident_finite = set()
        self._committed_served = set()
        self._reads = self._read_bytes = self._peak_file = self._peak_h = 0
        self._live_payloads = 0
        try:
            self._canonical_capture = normalize_canonical_capture(canonical_capture)
            self._document, self.document_sha256 = self._metadata(path, MAX_METADATA_BYTES)
            p = self._document
            if not isinstance(p, dict) or set(p) != {
                    'schema', 'canonical_capture', 'census', 'provenance', 'counts',
                    'hessians', 'capture_sha256', 'rows', 'load_policy'} or p['schema'] != REFERENCE_SCHEMA:
                raise CaptureValidationError('unsupported or non-closed Hessian reference capture')
            policy = normalize_reference_load_policy(p['load_policy'])
            if self._held[0].stat.st_size > policy['max_metadata_bytes']:
                raise CaptureValidationError('Hessian reference metadata exceeds its byte bound')
            self._policy = policy
            for key in ('canonical_capture', 'census'):
                if not isinstance(p[key], dict) or set(p[key]) != {'path', 'sha256'} or not is_sha256hex(p[key]['sha256']):
                    raise CaptureValidationError('Hessian reference must bind its canonical manifest and census')
            self._canonical, _ = self._metadata(p['canonical_capture']['path'],
                policy['max_metadata_bytes'], p['canonical_capture']['sha256'])
            self._census, _ = self._metadata(p['census']['path'],
                policy['max_metadata_bytes'], p['census']['sha256'], parse_float=_hc_census_float)
            self._validate()
        except BaseException:
            self.close()
            raise

    def _metadata(self, path, cap, expected=None, *, parse_float=None):
        owned = _HeldFile(path, cap=cap)
        self._held.append(owned)
        raw, digest = owned.read(expected=expected, keep=True)
        try:
            return json.loads(raw, object_pairs_hook=_hc_pairs, parse_float=parse_float), digest
        except (ValueError, UnicodeError) as error:
            raise CaptureValidationError(f'invalid Hessian reference metadata: {error}') from error

    def _validate(self):
        p, canonical, census = self._document, self._canonical, self._census
        identity = canonical.get('identity') or {}
        units, entries = identity.get('units'), canonical.get('entries')
        if self._canonical_capture is None:
            raise CaptureValidationError('Hessian references require canonical_capture=(schema, source)')
        schema, source = self._canonical_capture
        if (canonical.get('schema') != schema or canonical.get('status') != 'complete' or
                identity.get('schema') != schema or
                identity.get('storage_source') != source or
                identity.get('census_sha256') != p['census']['sha256'] or
                not isinstance(units, dict) or not units or not isinstance(entries, dict) or
                set(entries) != set(units) or census.get('unit_shapes') != units or
                not _hc_positive(identity.get('max_act_rows'))):
            raise CaptureValidationError('Hessian references require one complete canonical capture and its exact census')
        counts, census_counts, max_abs = p['counts'], census.get('counts'), census.get('max_abs')
        if (not isinstance(counts, dict) or counts != census_counts or
                set(counts) != set(units) or
                not all(_hc_nonnegative(n) for table in (counts, census_counts) for n in table.values()) or
                not isinstance(max_abs, dict) or set(max_abs) != set(units)):
            raise CaptureValidationError('Hessian reference counts/roster differ from the canonical census')
        for name, count in counts.items():
            if count == 0 and not _hc_zero_max_abs(max_abs[name]):
                raise CaptureValidationError(f'{name}: census max_abs must be zero at zero count')
        provenance = p['provenance']
        if (not isinstance(provenance, dict) or provenance.get('hessian_role') != 'fit' or
                {k:v for k,v in provenance.items() if k != 'hessian_role'} != identity.get('calibration')):
            raise CaptureValidationError('Hessian reference provenance differs from the fit canonical capture')
        hessians = p['hessians']
        if not isinstance(hessians, dict) or not hessians or not set(hessians) <= set(units):
            raise CaptureValidationError('Hessian reference has a missing or foreign unit roster')
        root = Path(p['canonical_capture']['path']).parent
        paths = set()
        for name, item in hessians.items():
            if (not isinstance(item, dict) or set(item) != {'algorithm', 'dtype', 'shape', 'sha256'} or
                    item['algorithm'] != CAPTURE_ALGORITHM or
                    item['dtype'] != 'torch.float32' or not is_sha256hex(item['sha256'])):
                raise CaptureValidationError(f'{name}: unsupported Hessian tensor commitment')
            shape = units[name]
            if (not isinstance(shape, list) or len(shape) != 2 or not all(_hc_positive(v) for v in shape) or
                    item['shape'] != [shape[1], shape[1]] or
                    4*shape[1]**2 > self._policy['max_hessian_bytes']):
                raise CaptureValidationError(f'{name}: Hessian geometry exceeds the declared byte bound')
            entry = entries[name]
            relative = PurePosixPath(entry.get('path', ''))
            if (set(entry) != {'path', 'sha256'} or not is_sha256hex(entry['sha256']) or
                    relative.is_absolute() or len(relative.parts) != 2 or relative.parts[0] != 'inputs' or
                    '..' in relative.parts or str(relative) != entry['path'] or
                    not str(relative).endswith('.pt')):
                raise CaptureValidationError(f'{name}: noncanonical Hessian source reference')
            path = root/str(relative)
            if path in paths:
                raise CaptureValidationError('two Hessian units name one canonical source file')
            paths.add(path)
            if counts[name] == 0:
                with closing(_HeldFile(path, cap=self._policy['max_file_bytes'])) as source_file:
                    if 4*shape[1]**2 > source_file.stat.st_size:
                        raise CaptureValidationError(f'{name}: zero-count Hessian width exceeds its canonical file size')
        commitments = {name: item['sha256'] for name,item in hessians.items()}
        if not is_sha256hex(p['capture_sha256']) or capture_sha256_from_units(provenance, commitments) != p['capture_sha256']:
            raise CaptureValidationError('Hessian reference commitments disagree with the capture seal')
        rows = p['rows']
        seen = set()
        if not isinstance(rows, list) or not rows:
            raise CaptureValidationError('Hessian reference requires its priced row commitment proofs')
        for row in rows:
            if (not isinstance(row, dict) or set(row) != {'units', 'capture_sha256'} or
                    not isinstance(row['units'], list) or not row['units'] or
                    any(not isinstance(n, str) for n in row['units']) or
                    row['units'] != sorted(set(row['units'])) or
                    not set(row['units']) <= set(commitments) or seen & set(row['units'])):
                raise CaptureValidationError('Hessian reference rows have duplicate, foreign or malformed coverage')
            if capture_sha256_from_units(provenance, {n:commitments[n] for n in row['units']}) != row['capture_sha256']:
                raise CaptureValidationError('Hessian reference row commitments disagree with their priced seal')
            seen.update(row['units'])
        if seen != set(commitments):
            raise CaptureValidationError('Hessian reference row proofs do not cover the exact committed roster')

    def require_current(self):
        with self._gate.reading(self._held):
            pass

    @property
    def descriptor(self):
        self.require_current()
        return copy.deepcopy(self._document)

    @property
    def provenance(self):
        self.require_current()
        return dict(self._document['provenance'])

    @property
    def counts(self):
        self.require_current()
        return dict(self._document['counts'])

    def canonical_manifest(self):
        self.require_current()
        return copy.deepcopy(self._canonical)

    def require_census(self, census):
        self.require_current()
        if census != self._census:
            raise CaptureValidationError('Hessian reference census differs from the supplied campaign census')

    def binding(self):
        self.require_current()
        return dict(schema=BINDING_SCHEMA,
                    canonical_capture_sha256=self._document['canonical_capture']['sha256'],
                    census_sha256=self._document['census']['sha256'])

    def bind_resident(self, mapping):
        """Bind the caller's tensors once. Keep the original commitments and census."""
        with self._gate.lock:
            self.require_current()
            if self._resident_was_bound:
                raise CaptureValidationError(
                    'Hessian reference owner is already bound to resident tensors: '
                    'rebinding would leave one document with two answers about what '
                    'it serves. Build a fresh owner over the reference')
            if not isinstance(mapping, Mapping):
                raise CaptureValidationError(
                    'resident Hessians must be a mapping of unit name to tensor')
            committed = self._document['hessians']
            resident = dict(mapping)
            if set(resident) != set(committed):
                gained = sorted(set(resident) - set(committed))
                lost = sorted(set(committed) - set(resident))
                raise CaptureValidationError(
                    f'resident Hessians do not name the committed roster: gained '
                    f'{gained}, lost {lost}. An owner serves exactly the units its '
                    f'document commits, so a roster that differs would either price '
                    f'a unit nothing covers or leave a committed one unservable')
            for name in sorted(resident):
                self._require_resident_shape(name, resident[name], committed[name],
                                             'offered for binding')
            self._resident = resident
            self._resident_was_bound = True
            self._identity_unit = self._identity_file = None

    def _require_resident_shape(self, name, H, expected, when):
        """Check ownership and geometry at bind time and again on access."""
        import torch

        if not isinstance(H, torch.Tensor):
            raise CaptureValidationError(f'{name}: resident Hessian is not a tensor ({when})')
        if H.device.type not in RESIDENT_DEVICES:
            raise CaptureValidationError(
                f'{name}: a resident Hessian lives on {H.device.type} ({when}), and '
                f'this owner serves {sorted(RESIDENT_DEVICES)}. A fake or unbacked '
                f'device has no bytes to check and none to encode')
        if (H.dtype != torch.float32 or list(H.shape) != expected['shape'] or
                not H.is_contiguous()):
            raise CaptureValidationError(
                f'{name}: resident Hessian geometry or precision is not what its '
                f'commitment describes ({when})')
        if H.storage_offset() != 0 or 4*H.numel() != H.untyped_storage().nbytes():
            raise CaptureValidationError(
                f'{name}: resident Hessian must own its storage exactly ({when}): a '
                f"view pins a buffer wider than the unit, and the owner's declared "
                f'byte bound would then understate what the run holds')

    def _resident_unit(self, name, expected):
        """Check zero bits on every zero-count read. The consumer hashes resident data."""
        H = self._resident[name]
        self._require_resident_shape(name, H, expected, 'served')
        count = self._document['counts'][name]
        if count == 0 or name not in self._resident_finite:
            _hc_require_hessian_values(name, H, count, 'resident')
            self._resident_finite.add(name)
        self.require_current()
        self._resident_observed.add(name)
        return H

    def committed_units(self):
        self.require_current()
        return {name: self._checked_commitment(name)['sha256'] for name in self._document['hessians']}

    def _checked_commitment(self, name):
        item = self._document['hessians'][name]
        if self._document['counts'][name] == 0:
            columns = self._canonical['identity']['units'][name][1]
            if item['sha256'] != zero_float32_square_digest(columns):
                raise CaptureValidationError(f'{name}: zero-count Hessian commitment must describe an all-+0.0 tensor')
        return item

    def commitment(self, name):
        """Return a copy of the sealed identity without a payload read."""
        with self._gate.reading(self._held), self._gate.lock:
            item = self._checked_commitment(name)
            self._committed_served.add(name)
        return dict(item, shape=list(item['shape']))

    def verified_identity(self, name):
        """Verify disk bytes once per active unit. Hash resident bytes on each request."""
        with self._gate.lock:
            self.require_current()
            if self._resident is None:
                if self._identity_unit == name and self._identity_file is not None:
                    path, stamp = self._identity_file
                    self._identity_unit = None
                    if file_stat_signature(path.lstat()) == stamp:
                        self._identity_unit = name
                if self._identity_unit != name:
                    self[name]
                self._identity_file = None
                item = self._document['hessians'][name]
                return dict(item, shape=list(item['shape']))
            H = self[name]
        return capture_tensor_identity(H)

    def resident_mapping(self):
        """Expose the bound tensors for prefetch without recording consumption."""
        with self._gate.lock:
            if self._gate.closed or self._resident is None:
                return None
            return MappingProxyType(self._resident)

    def require_provenance(self, provenance):
        self.require_current()
        if {k:v for k,v in provenance.items() if k != 'path'} != self._document['provenance']:
            raise CaptureValidationError('Hessian reference provenance moved from its canonical commitment')

    def __iter__(self):
        self.require_current()
        return iter(self._document['hessians'])

    def __len__(self):
        self.require_current()
        return len(self._document['hessians'])

    def __contains__(self, name):
        self.require_current()
        return name in self._document['hessians']

    def __getitem__(self, name):
        return self._read_and_verify(name)[0]

    def _read_and_verify(self, name):
        """Return ``(H, verified_sha256)`` where ``verified_sha256`` is populated
        only for a freshly read, newly cloned, SHA-256-verified disk payload that
        has not been exposed to any external caller."""
        import torch
        with self._gate.lock:
            self._identity_unit = self._identity_file = None
            self.require_current()
            expected = self._document['hessians'][name]
            count = self._document['counts'][name]
            resident = self._resident is not None
            if resident and (count > 0 or name in self._verified):
                return self._resident_unit(name, expected), None
            entry = self._canonical['entries'][name]
            path = Path(self._document['canonical_capture']['path']).parent/entry['path']
            held = _hc_archive_step(name, lambda: _HeldFile(path, cap=self._policy['max_file_bytes']))
            payload = H = X = tensor = None
            try:
                if self._verify_digests:
                    _hc_archive_step(name, lambda: held.read(expected=entry['sha256']))
                self._live_payloads = 1
                # Torch maps the held object, never a second pathname.
                payload = _hc_archive_step(name, lambda: torch.load(
                    f'/proc/self/fd/{held.fd}', map_location='cpu', weights_only=True, mmap=True))
                if not isinstance(payload, dict) or set(payload) != {
                        'inputs', 'hessian', 'name', 'source', 'count', 'max_abs'}:
                    raise CaptureValidationError(f'{name}: canonical H source has unexpected owners')
                H, X = payload['hessian'], payload['inputs']
                columns = expected['shape'][0]
                rows = min(count, self._canonical['identity']['max_act_rows'])
                # Every field is typed before it is compared: a tensor or a bool
                # must never reach ``==`` or ``float``.
                if (type(payload['name']) is not str or payload['name'] != name or
                        type(payload['source']) is not str or payload['source'] != self._canonical_capture[1] or
                        type(payload['count']) is not int or payload['count'] != count):
                    raise CaptureValidationError(f'{name}: canonical H source metadata differs from census')
                max_abs = payload['max_abs']
                valid_max_abs = type(max_abs) in (int, float) and (
                    _hc_zero_max_abs(max_abs) if count == 0 else
                    max_abs == self._census['max_abs'][name] and math.isfinite(max_abs))
                if not valid_max_abs:
                    raise CaptureValidationError(f'{name}: canonical H source max_abs differs from census or is invalid')
                # Plain dense CPU tensors with no grad: a graph on H would keep
                # the mapped source alive through the clone (#3166).
                for tensor, shape in ((H, [columns,columns]), (X,[rows,columns])):
                    if (type(tensor) is not torch.Tensor or tensor.layout is not torch.strided or
                            tensor.is_nested or tensor.device.type != 'cpu' or tensor.requires_grad or
                            tensor.dtype != torch.float32 or
                            list(tensor.shape) != shape or not tensor.is_contiguous() or
                            tensor.storage_offset()*4+tensor.numel()*4 > tensor.untyped_storage().nbytes()):
                        raise CaptureValidationError(f'{name}: canonical H source tensor kind, geometry or precision changed')
                storages = {t.untyped_storage().data_ptr():t.untyped_storage().nbytes() for t in (H,X)}
                if sum(storages.values()) > 4*(columns**2+rows*columns):
                    raise CaptureValidationError(f'{name}: canonical H source storage exceeds its geometry')
                # Detach the returned H from the source mapping before page release.
                result = H.detach().clone()
                if capture_tensor_identity(result) != expected:
                    raise CaptureValidationError(f'{name}: consumed Hessian tensor differs from its commitment')
                _hc_require_hessian_values(name, result, count, 'consumed')
                _hc_archive_step(name, held.check)
                self.require_current()
                # Drop the mapping, then its pages.  A refusal skips the advice,
                # so an advice failure can never hide one.
                payload = H = X = tensor = None
                os.posix_fadvise(held.fd, 0, 0, os.POSIX_FADV_DONTNEED)
                self._verified.add(name)
                self._reads += 1
                self._read_bytes += held.stat.st_size
                self._peak_file = max(self._peak_file, held.stat.st_size)
                self._peak_h = max(self._peak_h, result.numel()*result.element_size())
                if resident:
                    return self._resident_unit(name, expected), None
            finally:
                payload = H = X = tensor = None
                self._live_payloads = 0
                held.close()
            self._identity_file = path, file_stat_signature(held.stat)
            self._identity_unit = name
            return result, expected['sha256']

    def receipt(self):
        """Count disk verification, resident observation and metadata access separately."""
        with self._gate.lock:
            return dict(schema=CONSUMPTION_RECEIPT_SCHEMA,
                committed_units=len(self._document['hessians']), verified_units=sorted(self._verified),
                committed_units_served=sorted(self._committed_served),
                loaded_entries=self._reads, source_read_bytes=self._read_bytes,
                peak_file_bytes=self._peak_file, peak_hessian_bytes=self._peak_h,
                live_payloads=self._live_payloads, closed=self._gate.closed,
                verify_digests=self._verify_digests, resident_bound=self._resident_was_bound,
                resident_units_observed=sorted(self._resident_observed))

    def close(self):
        with self._gate.closing(), ExitStack() as stack:
            self._resident = None
            self._identity_unit = self._identity_file = None
            for held in reversed(self._held):  # every descriptor closes even if one raises
                stack.callback(held.close)

    def __enter__(self):
        self.require_current()
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        self.close()


class ReferenceHessianCollection(Mapping):
    """Own the child descriptors and serve their disjoint sets of units."""

    def __init__(self, path, *, canonical_capture=None, verify_digests=False):
        self._gate = _ReaderGate('Hessian reference collection')
        self._held = None
        self._children = []
        self._bindings = []
        self._owners = {}
        try:
            self._held = _HeldFile(path, cap=MAX_METADATA_BYTES)
            raw, self.document_sha256 = self._held.read(keep=True)
            document = json.loads(raw, object_pairs_hook=_hc_pairs)
            if (not isinstance(document, dict) or set(document) !=
                    {'schema', 'references', 'units', 'capture_sha256'} or
                    document['schema'] != COLLECTION_SCHEMA or
                    not isinstance(document['references'], list) or
                    len(document['references']) < 2 or
                    not isinstance(document['units'], list) or
                    not all(isinstance(name, str) and name for name in document['units']) or
                    document['units'] != sorted(set(document['units'])) or
                    not document['units'] or not is_sha256hex(document['capture_sha256'])):
                raise CaptureValidationError('unsupported or non-closed Hessian reference collection')
            self._document = document
            names = []
            provenance = None
            for reference in document['references']:
                if (not isinstance(reference, dict) or set(reference) != {'path', 'sha256'} or
                        not isinstance(reference['path'], str) or not is_sha256hex(reference['sha256'])):
                    raise CaptureValidationError('Hessian collection requires exact child path/SHA-256 bindings')
                names.append(reference['path'])
                child = ReferenceHessians(reference['path'], canonical_capture=canonical_capture,
                                          verify_digests=verify_digests)
                self._children.append(child)
                if child.document_sha256 != reference['sha256']:
                    raise CaptureValidationError(f"Hessian collection child checksum differs: {reference['path']}")
                self._bindings.append(child.binding())
                if provenance is None:
                    provenance = child.provenance
                elif child.provenance != provenance:
                    raise CaptureValidationError(f"Hessian collection child calibration differs: {reference['path']}")
                overlap = set(child) & set(self._owners)
                if overlap:
                    raise CaptureValidationError(f'Hessian collection overlaps on unit {sorted(overlap)[0]}')
                self._owners.update({name: child for name in child})
            if names != sorted(set(names)):
                raise CaptureValidationError('Hessian collection child paths must be distinct and sorted')
            if document['units'] != sorted(self._owners):
                raise CaptureValidationError('Hessian collection unit roster omits or invents a committed unit')
            commitments = self.committed_units()
            if capture_sha256_from_units(provenance, commitments) != document['capture_sha256']:
                raise CaptureValidationError('Hessian collection capture seal differs from its children')
            self._provenance = provenance
            self._capture_sha256 = document['capture_sha256']
        except BaseException:
            self.close()
            raise

    def require_current(self):
        # The window spans the children: close() must not close one mid-check.
        with self._gate.reading([self._held]):
            for child in self._children:
                child.require_current()

    @property
    def provenance(self):
        self.require_current()
        return dict(self._provenance)

    def require_provenance(self, provenance):
        if {key: value for key, value in provenance.items() if key != 'path'} != self.provenance:
            raise CaptureValidationError('Hessian collection provenance moved from its references')

    def _read_and_verify(self, name):
        return self._owners[name]._read_and_verify(name)

    def committed_units(self):
        self.require_current()
        return {name: digest for child in self._children
                for name, digest in child.committed_units().items()}

    def binding(self):
        self.require_current()
        return dict(schema=COLLECTION_BINDING_SCHEMA,
                    collection_document_sha256=self.document_sha256,
                    references=[dict(path=reference['path'], sha256=reference['sha256'],
                                     binding=copy.deepcopy(binding))
                                for reference, binding in zip(self._document['references'], self._bindings)])

    def bind_resident(self, mapping):
        self.require_current()
        if not isinstance(mapping, Mapping) or set(mapping) != set(self._owners):
            raise CaptureValidationError('resident Hessians do not name the collection roster')
        try:
            for child in self._children:
                child.bind_resident({name: mapping[name] for name in child})
        except BaseException:
            self.close()
            raise

    def resident_mapping(self):
        self.require_current()
        parts = [child.resident_mapping() for child in self._children]
        if any(part is None for part in parts):
            return None
        return MappingProxyType({name: value for part in parts for name, value in part.items()})

    def commitment(self, name):
        self.require_current()
        return self._owners[name].commitment(name)

    def verified_identity(self, name):
        self.require_current()
        return self._owners[name].verified_identity(name)

    def __getitem__(self, name):
        self.require_current()
        return self._owners[name][name]

    def __iter__(self):
        self.require_current()
        return iter(self._owners)

    def __len__(self):
        self.require_current()
        return len(self._owners)

    def __contains__(self, name):
        self.require_current()
        return name in self._owners

    def receipt(self):
        receipts = [child.receipt() for child in self._children]
        return dict(schema=COLLECTION_CONSUMPTION_RECEIPT_SCHEMA,
                    committed_units=len(self._owners),
                    committed_units_served=sorted({name for item in receipts
                                                   for name in item['committed_units_served']}),
                    verified_units=sorted({name for item in receipts
                                           for name in item['verified_units']}),
                    references=[dict(path=reference['path'], sha256=reference['sha256'],
                                     binding=copy.deepcopy(binding),
                                     **item)
                                for reference, binding, item in zip(
                                    self._document['references'], self._bindings, receipts)],
                    closed=self._gate.closed)

    def close(self):
        # Refuse before anything closes: a reader window this thread holds on
        # the collection or on a child would otherwise wait for itself.
        if any(gate.reading_here() for gate in (self._gate, *(child._gate for child in self._children))):
            raise RuntimeError('cannot close the Hessian reference collection from inside its own reader window')
        # Every child closes even if the document or another child raises.
        # Children close outside the gate, after its readers drained.
        with ExitStack() as stack:
            for child in reversed(self._children):  # callbacks run last-in first-out
                stack.callback(child.close)
            with self._gate.closing():
                if self._held is not None:
                    self._held.close()

    def __enter__(self):
        self.require_current()
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        self.close()


REFERENCE_OWNER_TYPES = (ReferenceHessians, ReferenceHessianCollection)


def capture_sha256_from_hessians(hessians: Mapping, provenance: Mapping) -> str:
    if isinstance(hessians, REFERENCE_OWNER_TYPES):
        hessians.require_provenance(provenance)
        units = hessians.committed_units()
    else:
        units = {name: capture_tensor_identity(hessians[name])["sha256"] for name in sorted(hessians)}
    return capture_sha256_from_units(provenance, units)


hessian_capture_sha256 = capture_sha256_from_hessians
