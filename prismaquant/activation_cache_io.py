"""Read, verify, write and release activation cache entries."""
from __future__ import annotations

from collections import OrderedDict
import io
import math
import os
from pathlib import Path
import pickle
import pickletools
import re
import stat
import struct
import zipfile

import torch

from .digests import DIRECT_ASCII_LAX, IncrementalSha256
from .exact_activation_contract import (
    VERIFIED_ACTIVATION_LOAD_SCHEMA, activation_cache_filename, normalize_verified_activation_load,
)
from .file_identity import file_stat_signature
from .io_buffers import MemoryViewReader


def _aligned_buffer(nbytes, block, pinned):
    """A uint8 tensor of ``nbytes`` whose address is a multiple of ``block``.

    It asks one ``block`` over ``nbytes`` and starts on the first grid
    address in it, whatever alignment the allocator returned: on a GB10 the
    pinned allocator returns small blocks off the 4 KiB grid (at a 0xa00
    offset, PQ #1348).
    """
    raw = torch.empty(nbytes + block, dtype=torch.uint8, pin_memory=pinned)
    return raw.narrow(0, (-raw.data_ptr()) % block, nbytes)


class SerializedEntryDigest:
    """Hash a serializer's output while it is written, never on a second pass.

    Torch's buffer writer only calls ``write`` and ``flush`` and never seeks,
    so the bytes hashed here are exactly the bytes the temporary file receives
    and the atomic rename publishes. The durable fence still fsyncs the real
    descriptor, which this sink does not own.
    """

    def __init__(self, *, max_bytes=None):
        self.max_bytes = max_bytes
        self.file_identity = None
        self._hash = IncrementalSha256()
        self._handle = None
        self.bytes = 0

    def sink(self, handle):
        self._handle = handle
        return self

    def write(self, data):
        view = memoryview(data).cast("B")
        try:
            if self.max_bytes is not None and self.bytes + view.nbytes > self.max_bytes:
                raise RuntimeError("serialized entry exceeds its preallocated ceiling")
            self._hash.update(view)
            self.bytes += view.nbytes
            return self._handle.write(view)
        finally:
            view.release()

    def flush(self):
        self._handle.flush()

    def hexdigest(self):
        return self._hash.hexdigest()


def write_activation_cache_entry(cache_dir, name, inputs, *, source="perturbed_x",
                                 durable=False, sync_directory=True, serialized_digest=None,
                                 preallocate_bytes=None, directory_fd=None, writer_identities=None, **metadata):
    """Atomically store already-selected rows without changing their precision."""
    import os
    path = Path(cache_dir) / activation_cache_filename(name)
    if directory_fd is None:
        path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pt.tmp")
    handle = (temporary.open("xb" if preallocate_bytes is not None else "wb")
              if directory_fd is None else os.fdopen(os.open(temporary.name,
                  os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                  0o600, dir_fd=directory_fd), 'wb'))
    from .file_identity import capture_writer_identity
    with handle, capture_writer_identity(handle, (temporary, path), writer_identities,
                                         directory_fd=directory_fd):
        if serialized_digest is not None:
            created = os.fstat(handle.fileno())
            serialized_digest.file_identity = (created.st_dev, created.st_ino)
        if preallocate_bytes is not None:
            if type(preallocate_bytes) is not int or preallocate_bytes <= 0:
                raise ValueError("preallocated entry ceiling must be positive")
            if serialized_digest is None or serialized_digest.max_bytes != preallocate_bytes:
                raise ValueError("preallocation requires the matching bounded digest sink")
            os.posix_fallocate(handle.fileno(), 0, preallocate_bytes)
        torch.save({**metadata, "inputs": inputs.contiguous(), "name": name,
                    "source": source},
                   handle if serialized_digest is None else serialized_digest.sink(handle))
        if preallocate_bytes is not None:
            handle.flush()
            handle.truncate(serialized_digest.bytes)
        if durable:
            handle.flush()
            os.fsync(handle.fileno())
        if directory_fd is not None:
            handle.flush()
            os.link(temporary.name, path.name, src_dir_fd=directory_fd,
                    dst_dir_fd=directory_fd, follow_symlinks=False)
            os.unlink(temporary.name, dir_fd=directory_fd)
            if durable and sync_directory:
                os.fsync(directory_fd)
            if serialized_digest is not None:
                serialized_digest.writer_file_identity = file_stat_signature(os.fstat(handle.fileno()))
            return path
    if preallocate_bytes is None:
        os.replace(temporary, path)
    else:
        # Publish this precommit inode without overwriting an unexpected
        # destination created after the initial existence check.
        os.link(temporary, path, follow_symlinks=False)
        temporary.unlink()
    if durable and sync_directory:
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    return path


def _preflight_torch_zip_directory(source, *, metadata_cap, label):
    """Bound directory objects before ZipFile creates any ZipInfo instances.

    Reuse zipfile's fixed-size EOCD/ZIP64 reader, then walk fixed-size central
    headers without decoding names or allocating a roster. ZipFile ignores the
    EOCD entry count when building its roster, so both count and extent matter.
    """
    source.seek(0, os.SEEK_END)
    file_bytes = source.tell()
    end = zipfile._EndRecData(source)
    if end is None:
        raise RuntimeError(f'{label} has no accountable ZIP directory')
    count = end[zipfile._ECD_ENTRIES_TOTAL]
    size = end[zipfile._ECD_SIZE]
    offset = end[zipfile._ECD_OFFSET]
    if (end[zipfile._ECD_DISK_NUMBER] != 0 or end[zipfile._ECD_DISK_START] != 0 or
            count != end[zipfile._ECD_ENTRIES_THIS_DISK] or count <= 0 or
            count*4096 + size*16 > metadata_cap//2):
        raise RuntimeError(f'{label} ZIP directory exceeds metadata scratch budget')
    # Canonical Torch files are not concatenated archives. Validate the actual
    # footer chain instead of relying on private _ECD_LOCATION semantics:
    # patched Python 3.12 reports ZIP64 EOCD there, older versions report EOCD32.
    position = offset
    directory_end = offset+size
    if position < 0 or size < 0 or directory_end > file_bytes:
        raise RuntimeError(f'{label} has an invalid ZIP directory extent')
    footer_position = directory_end
    source.seek(footer_position)
    if end[zipfile._ECD_SIGNATURE] == zipfile.stringEndArchive64:
        data = source.read(zipfile.sizeEndCentDir64)
        if len(data) != zipfile.sizeEndCentDir64:
            raise RuntimeError(f'{label} has a truncated ZIP64 footer')
        record = struct.unpack(zipfile.structEndArchive64, data)
        if (record[0] != zipfile.stringEndArchive64 or record[1]+12 != zipfile.sizeEndCentDir64 or
                tuple(record[6:]) != (count, count, size, offset)):
            raise RuntimeError(f'{label} requires a canonical fixed-size ZIP64 footer')
        locator = source.read(zipfile.sizeEndCentDir64Locator)
        if len(locator) != zipfile.sizeEndCentDir64Locator or struct.unpack(
                zipfile.structEndArchive64Locator, locator) != (
                    zipfile.stringEndArchive64Locator, 0, directory_end, 1):
            raise RuntimeError(f'{label} has an invalid ZIP64 locator')
        footer_position += zipfile.sizeEndCentDir64 + zipfile.sizeEndCentDir64Locator
    source.seek(footer_position)
    footer = source.read(zipfile.sizeEndCentDir)
    if (len(footer) != zipfile.sizeEndCentDir or not footer.startswith(zipfile.stringEndArchive) or
            footer_position+zipfile.sizeEndCentDir+len(end[zipfile._ECD_COMMENT]) != file_bytes):
        raise RuntimeError(f'{label} requires a canonical non-concatenated ZIP directory')
    stop, observed = position+size, 0
    while position < stop:
        source.seek(position)
        header = source.read(zipfile.sizeCentralDir)
        if len(header) != zipfile.sizeCentralDir:
            raise RuntimeError(f'{label} has a truncated ZIP directory')
        values = struct.unpack(zipfile.structCentralDir, header)
        if values[zipfile._CD_SIGNATURE] != zipfile.stringCentralDir:
            raise RuntimeError(f'{label} has an invalid ZIP directory header')
        observed += 1
        if observed > count or observed*4096 + size*16 > metadata_cap//2:
            raise RuntimeError(f'{label} ZIP directory exceeds metadata scratch budget')
        position += zipfile.sizeCentralDir + sum(values[index] for index in (
            zipfile._CD_FILENAME_LENGTH, zipfile._CD_EXTRA_FIELD_LENGTH, zipfile._CD_COMMENT_LENGTH))
    if position != stop or observed != count:
        raise RuntimeError(f'{label} ZIP directory count or extent disagrees')
    source.seek(0)


def _preflight_pickle_opcodes(raw, *, metadata_cap, label):
    """Bound the C unpickler's memo/frame allocations and disable extensions."""
    max_memo = metadata_cap//512
    memo_operations = 0
    last = None
    try:
        for opcode, argument, position in pickletools.genops(raw):
            last = (opcode.name, position)
            if opcode.name in ('EXT1', 'EXT2', 'EXT4', 'INST', 'OBJ', 'NEWOBJ',
                               'NEWOBJ_EX', 'BUILD'):
                raise RuntimeError(f'{label} has an opaque or extension pickle opcode')
            if opcode.name in ('PUT', 'BINPUT', 'LONG_BINPUT', 'GET', 'BINGET', 'LONG_BINGET'):
                if type(argument) is not int or not 0 <= argument < max_memo:
                    raise RuntimeError(f'{label} pickle memo exceeds scratch budget')
            if opcode.name in ('PUT', 'BINPUT', 'LONG_BINPUT', 'MEMOIZE'):
                memo_operations += 1
                if memo_operations > max_memo:
                    raise RuntimeError(f'{label} pickle memo exceeds scratch budget')
            if opcode.name == 'FRAME' and not 0 <= argument <= len(raw):
                raise RuntimeError(f'{label} pickle frame exceeds bounded metadata')
        if last != ('STOP', len(raw)-1):
            raise RuntimeError(f'{label} has trailing or incomplete pickle metadata')
    except (ValueError, OverflowError) as exc:
        raise RuntimeError(f'{label} has unaccountable pickle opcodes') from exc


def _preflight_torch_pickle_storage(archive, *, records, pickle_name, label, metadata_cap):
    """Check every declared storage size without constructing a Torch object.

    Older Torch stages CPU storage even for map_location='meta'. Only a closed
    set of tensor reconstruction markers is accepted here; those callbacks are
    inert. ZIP sizes and pickle sizes must agree before either Torch pass.
    """
    # Archive metadata was admitted before this bounded read. Inspect opcodes
    # before constructing the C Unpickler: find_class alone does not guard its
    # sparse memo allocation or cached extension registry.
    raw = archive.read(pickle_name)
    _preflight_pickle_opcodes(raw, metadata_cap=metadata_cap, label=label)
    element_bytes = {'ByteStorage': 1, 'CharStorage': 1, 'BoolStorage': 1,
        'ShortStorage': 2, 'HalfStorage': 2, 'BFloat16Storage': 2,
        'IntStorage': 4, 'FloatStorage': 4, 'LongStorage': 8,
        'DoubleStorage': 8, 'ComplexFloatStorage': 8, 'ComplexDoubleStorage': 16,
        'UntypedStorage': 1}
    storage_types = {}
    def tensor_marker(*args):
        if (len(args) < 4 or type(args[0]) is not tuple or len(args[0]) != 3 or
                args[0][0] != 'storage' or type(args[0][1]) is not str or args[0][1] not in records or
                type(args[0][2]) is not int or args[0][2] not in (1, 2, 4, 8, 16) or
                type(args[1]) is not int or args[1] < 0 or
                type(args[2]) is not tuple or type(args[3]) is not tuple or
                len(args[2]) != len(args[3]) or len(args[2]) > 64 or
                any(type(value) is not int or value < 0 for value in (*args[2], *args[3]))):
            raise RuntimeError(f'{label} has unaccountable pickle tensor geometry')
        size = args[0][2]
        if len(args) > 6 and type(args[6]) is tuple and args[6][0] == 'dtype':
            sizes = dict(float16=2, float32=4, float64=8, bfloat16=2, int8=1,
                         uint8=1, int16=2, int32=4, int64=8, bool=1, complex64=8, complex128=16)
            size = sizes[args[6][1]]
        extent = (0 if any(value == 0 for value in args[2]) else
                  args[1]+1+sum((dim-1)*stride for dim, stride in zip(args[2], args[3])))
        if extent*size > records[args[0][1]]:
            raise RuntimeError(f'{label} pickle tensor geometry exceeds its declared backing storage')
        return None
    class StoragePreflight(pickle.Unpickler):
        def find_class(self, module, name):
            if module in ('torch', 'torch.storage') and name in element_bytes:
                return ('storage_type', element_bytes[name])
            if module == 'torch._utils' and name in (
                    '_rebuild_tensor', '_rebuild_tensor_v2', '_rebuild_tensor_v3'):
                return tensor_marker
            if module == 'collections' and name == 'OrderedDict':
                return OrderedDict
            # v3 carries dtype separately; no callable Torch global escapes.
            if module == 'torch' and name in ('float16', 'float32', 'float64',
                    'bfloat16', 'int8', 'uint8', 'int16', 'int32', 'int64', 'bool',
                    'complex64', 'complex128'):
                return ('dtype', name)
            raise RuntimeError(f'{label} has an opaque pickle global: {module}.{name}')

        def persistent_load(self, value):
            if (type(value) is not tuple or len(value) != 5 or value[0] != 'storage' or
                    type(value[1]) is not tuple or len(value[1]) != 2 or value[1][0] != 'storage_type' or
                    type(value[1][1]) is not int or value[1][1] not in (1, 2, 4, 8, 16) or
                    type(value[2]) is not str or value[2] not in records or value[3] != 'cpu' or
                    type(value[4]) is not int or value[4] < 0 or
                    value[4]*value[1][1] != records[value[2]]):
                raise RuntimeError(f'{label} declared pickle storage disagrees with bounded ZIP storage')
            if storage_types.setdefault(value[2], value[1][1]) != value[1][1]:
                raise RuntimeError(f'{label} pickle storage aliases disagree on element size')
            return ('storage', value[2], value[1][1])
    try:
        StoragePreflight(io.BytesIO(raw)).load()
    except (pickle.UnpicklingError, TypeError, ValueError, AttributeError, EOFError) as exc:
        raise RuntimeError(f'{label} has unaccountable pickle storage metadata') from exc


def torch_archive_storage_bytes(source, *, label='PWC window', metadata_cap=None,
                                max_storage_bytes=None):
    """Inspect ordinary uncompressed Torch storage records without loading them."""
    try:
        if metadata_cap is not None:
            _preflight_torch_zip_directory(source, metadata_cap=metadata_cap, label=label)
        with zipfile.ZipFile(source) as archive:
            entries = archive.infolist()
            names = [entry.filename for entry in entries]
            roots = {name.split('/')[0] for name in names}
            if (len(roots) != 1 or len(set(names)) != len(names)
                    or not any(name.endswith('/data.pkl') for name in names)
                    or any(entry.compress_type != zipfile.ZIP_STORED or entry.flag_bits & 1
                           or entry.file_size != entry.compress_size for entry in entries)):
                raise RuntimeError(f'{label} requires an uncompressed Torch archive')
            storage = [entry for entry in entries
                       if re.fullmatch(r'[^/]+/data/[0-9]+', entry.filename)]
            if metadata_cap is not None:
                # Price Python/ZIP/pickle metadata separately from tensor storage.
                # The bounded source adapter also refuses oversized directory reads
                # before ZipFile can construct an unbounded member list.
                metadata_bytes = sum(entry.file_size for entry in entries if entry not in storage)
                bound = sum(4096 + 8*len(name.encode()) for name in names) + 64*metadata_bytes
                if bound > metadata_cap // 2:
                    raise RuntimeError(f'{label} archive metadata exceeds scratch budget')
            total = sum(entry.file_size for entry in storage)
            if max_storage_bytes is not None:
                if total > max_storage_bytes:
                    raise RuntimeError(f'{label} archive backing storage exceeds its budget')
                _preflight_torch_pickle_storage(archive,
                    records={entry.filename.rsplit('/', 1)[1]: entry.file_size for entry in storage},
                    pickle_name=next(name for name in names if name.endswith('/data.pkl')),
                    label=label, metadata_cap=metadata_cap)
            return total
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        raise RuntimeError(f'{label} has an unaccountable Torch archive') from exc


def _advise_activation_descriptor(descriptor, path, expected_stat, *, offset=0,
                                  length=0, durable=False):
    expected = file_stat_signature(expected_stat)
    actual = os.fstat(descriptor)
    if not stat.S_ISREG(actual.st_mode) or file_stat_signature(actual) != expected:
        raise RuntimeError('capture entry changed before page advice')
    if durable:
        os.fsync(descriptor)
    if (file_stat_signature(os.fstat(descriptor)) != expected or
            file_stat_signature(os.stat(path, follow_symlinks=False)) != expected):
        raise RuntimeError('capture entry changed while completing durability')
    os.posix_fadvise(descriptor, offset, length, os.POSIX_FADV_DONTNEED)


def release_activation_cache_file_pages(path, *, expected_stat, durable=True):
    """Advise a verified unchanged file extent at a reader/writer boundary.

    Readers check completed-entry hashes first. A serializer may also pause
    after a synchronous tensor record and advise its stable visible prefix;
    the same inode, size and timestamp checks and durability fence apply.
    The artifact and tensor owners remain intact, and final publication still
    requires the complete seal. Advice is not proof of physical release; the
    caller's guard remains final.

    Completed-entry readers may pass ``durable=False`` after writer file
    and directory fsyncs. Provisional output spools may also skip this fence.
    With ``durable=False``, pages still dirty or under writeback stay cached.
    """
    flags = os.O_RDONLY | os.O_NOFOLLOW
    descriptor = os.open(path, flags)
    try:
        _advise_activation_descriptor(descriptor, path, expected_stat,
                                      durable=durable)
    finally:
        os.close(descriptor)


def bounded_cpu_float32_isfinite(tensor, *, max_scratch_bytes):
    """Validate a resident canonical tensor with two scalar reduction outputs.

    The qualified CPU aminmax kernel propagates NaNs, preserves infinities and
    uses vector accumulators plus one scalar pair per native thread. Contiguity
    is required before the kernel's contiguous() call can create a hidden copy.
    Torch tensor allocation is eight bytes; conservatively charge reduction
    pairs and Python/Tensor metadata within M. Native thread-pool bookkeeping
    remains runtime overhead, independently covered by the physical guard.
    """
    if (not isinstance(tensor, torch.Tensor) or tensor.device.type != 'cpu' or
            tensor.dtype != torch.float32 or tensor.layout != torch.strided or
            not tensor.is_contiguous() or tensor.requires_grad):
        raise RuntimeError('bounded finite reduction requires contiguous CPU float32 storage')
    # The pinned CPU parallel_reduce uses SmallVector<pair<float,float>,64>.
    # This overprices its pair payload and reserves independent scalar metadata.
    reduction_bytes = 1024 + 16*max(64, torch.get_num_threads())
    if type(max_scratch_bytes) is not int or reduction_bytes > max_scratch_bytes//2:
        raise RuntimeError('bounded finite reduction exceeds metadata scratch budget')
    if tensor.numel() == 0:
        return True  # Match isfinite(empty).all() without invoking empty aminmax.
    minimum, maximum = torch.aminmax(tensor)
    return math.isfinite(minimum.item()) and math.isfinite(maximum.item())


def _verified_payload_storage(payload, *, max_storage_bytes, device, max_nodes):
    """Charge complete backing storage and refuse opaque or oversized metadata."""
    pending, visited, storages = [payload], set(), {}
    while pending:
        value = pending.pop()
        identity = id(value)
        if identity in visited:
            continue
        visited.add(identity)
        if len(visited) > max_nodes:
            raise RuntimeError('verified activation payload exceeds metadata scratch budget')
        if isinstance(value, torch.Tensor):
            if (value.device.type != device or value.layout != torch.strided or value.is_quantized
                    or value.requires_grad or value.numel()*value.element_size() > max_storage_bytes):
                raise RuntimeError('verified activation payload has unaccountable tensor geometry/type')
            storage = value.untyped_storage()
            storages[storage._cdata] = storage.nbytes()
            if (storage.nbytes() > max_storage_bytes or
                    (device != 'meta' and sum(storages.values()) > max_storage_bytes)):
                raise RuntimeError('verified activation backing storage exceeds its budget')
        elif type(value) in (dict, OrderedDict):
            pending.extend(value.keys())
            pending.extend(value.values())
        elif type(value) in (tuple, list):
            pending.extend(value)
        elif value is not None and type(value) not in (str, int, float, bool, bytes):
            raise RuntimeError('verified activation payload has an opaque metadata owner')
    # Torch's meta restore does not preserve storage aliases (data_ptr is 0).
    # ZIP records already bound aggregate bytes; meta checks each geometry, and
    # the CPU pass checks the exact unique backing-storage aggregate.
    return max(storages.values(), default=0) if device == 'meta' else sum(storages.values())


def _acquire_bulk_window(path, expected_sha256, *, resolver=None):
    """Strict-policy pinned window for a whole-file bulk input.

    Returns the unentered ``(window, key, staged, resolver)``. Raises
    ``LeaseRefused`` before any pool payload byte when unmapped, unfenced,
    or unpermitted. The caller enters the window and opens keys,
    reads through held descriptors, verifies content against
    ``expected_sha256``, re-checks the declared file's binding, and exits
    the window (close-then-release) on every path. The immutable manifest
    cannot gain an entry later, so a miss refuses at once.

    ``resolver`` defaults to the process's input-map resolver, which is
    what every sealed input, every read-only attached generation and every
    foreign generation uses -- unchanged. A caller reading its OWN
    produced batch passes that batch's explicitly namespaced resolver
    instead; the input map is never swapped out from under anyone.
    """
    from .residency_map import residency_resolver
    from .staged_lease import LeaseRefused, acquire_entry_window
    if resolver is None:
        resolver = residency_resolver()
    if resolver is None:
        raise LeaseRefused("readset-not-staged", kind="availability")
    staged = resolver.staged_read(path, expected_sha256=expected_sha256)
    if staged is None:
        raise LeaseRefused("staged-not-serving", kind="availability")
    # acquire_entry_window records its own acquire refusal; the LeaseRefused
    # propagates with kind intact (never converted into a pool read).
    window, key = acquire_entry_window(resolver, path, staged)
    return window, key, staged, resolver


def _acquire_open_bulk_window(path, expected_sha256, *, resolver=None):
    """Acquire and open one immutable window; availability refusals are final."""
    from .staged_lease import LeaseRefused
    window, key, staged, lease_resolver = _acquire_bulk_window(
        path, expected_sha256, resolver=resolver)
    try:
        fd, serving, tier = _enter_and_open_window(
            lease_resolver, window, key, path, record_refusal=False)
    except LeaseRefused as refusal:
        lease_resolver.record_fallback(path, str(refusal))
        raise
    return window, key, staged, lease_resolver, fd, serving, tier


def _enter_and_open_window(resolver, window, key, path, *, record_refusal=True):
    """Enter exactly once, then open one pinned key with the SDK serving
    record; exit the window on any failure so no pin leaks. The caller
    owns the entered window from here (reads, then close-then-release).
    ``record_refusal=False`` leaves the fallback record to a caller that
    may retry (:func:`_acquire_open_bulk_window`)."""
    from .staged_lease import LeaseRefused
    try:
        window.__enter__()
    except LeaseRefused as refusal:
        if record_refusal:
            resolver.record_fallback(path, str(refusal))
        raise
    try:
        fd, serving = window.open(key)
    except LeaseRefused as refusal:
        resolver.record_fallback(path, str(refusal))
        try:
            window.__exit__(None, None, None)
        except (LeaseRefused, RuntimeError):
            pass
        raise
    tier = "stage"
    resolver.record_serving_tier(
        path, tier, pin_id=str(serving.get("pin_id") or ""),
        range_ref=str(serving.get("range_ref") or ""))
    return fd, serving, tier


def _record_served_bytes(resolver, path, tier, nbytes):
    """Count one verified read's bytes against the tier that served it.

    ``tier`` is ``stage`` for a staged read, or ``None`` for a read of the
    declared file, which is counted as pool bytes. Called only after the bytes are verified, so a refused read
    counts nothing. With no resolver there is nothing to count (PQ #1026).
    """
    if resolver is None:
        return
    if tier is None:
        resolver.record_pool_read(path, nbytes)
    else:
        resolver.record_stage_read(path, nbytes)


def load_verified_activation_cache_entry(path, *, expected_sha256, policy,
                                         max_storage_bytes, validate=None,
                                         expected_stat=None, resource_check=None,
                                         release_file_pages=False):
    """Hash and deserialize one admitted byte buffer, released before return.

    The metadata pass uses meta tensors to reject malformed storage/geometry
    before a real CPU reconstruction. Torch may stage one archive storage on
    CPU during that pass; the same S cap covers it. Neither pass rereads the
    source file, and no CUDA transfer is performed by this owner.

    Under the active allowed-tier policy the payload bytes come from the
    staged source (RAM first, declared SSD only) while every declared-file
    identity fence still runs on the declared file; the post-read digest
    against the exact receipt is what admits the bytes.
    """
    policy = normalize_verified_activation_load(policy)
    if policy is None or type(max_storage_bytes) is not int or max_storage_bytes <= 0:
        raise ValueError('verified activation load requires explicit buffer and storage budgets')
    if not isinstance(expected_sha256, str) or re.fullmatch('[0-9a-f]{64}', expected_sha256) is None:
        raise ValueError('verified activation load requires an exact SHA256 receipt')
    path = Path(path)
    before = path.lstat()
    signature = file_stat_signature(before)
    if not stat.S_ISREG(before.st_mode):
        raise RuntimeError('verified activation load requires a regular nonsymlink file')
    if expected_stat is not None and file_stat_signature(expected_stat) != signature:
        raise RuntimeError('verified activation file changed before loading')
    if before.st_size <= 0 or before.st_size > policy['max_buffer_bytes']:
        raise RuntimeError('verified activation file exceeds serialized buffer budget')
    scratch = policy['max_scratch_bytes']
    from .staged_tier_policy import policy_is_active
    strict = policy_is_active()
    source, source_before = path, before
    source_signature = signature
    source_offset = 0
    window = None
    tier = None
    if strict:
        window, key, _staged, lease_resolver, descriptor, serving, tier = (
            _acquire_open_bulk_window(path, expected_sha256))
        source_signature = file_stat_signature(os.fstat(descriptor))
        source, source_before = Path(window.stage_path(key) or path), os.fstat(descriptor)
        source_offset = _staged.get('object_offset', 0)
    else:
        # The declared file: pool bytes when a map is bound (PQ #1026).
        from .residency_map import residency_resolver
        lease_resolver = residency_resolver()
    def check(label, reserve_bytes=0):
        if resource_check is not None:
            resource_check(label + ':' + path.name, reserve_bytes=reserve_bytes)
    def unchanged(descriptor):
        if (file_stat_signature(os.fstat(descriptor)) != source_signature or
                file_stat_signature(path.lstat()) != signature):
            raise RuntimeError('verified activation file changed during loading')
    if window is None:
        descriptor = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    raw = reader = value = payload = None
    try:
        unchanged(descriptor)
        # Buffered file I/O can retain all source contents in the kernel even
        # when advice is requested. Price that full F separately from private F
        # and metadata M; page rounding/bookkeeping remain in the guard margin.
        source_page_cache_bytes = before.st_size
        check('before_verified_capture_buffer',
              before.st_size + source_page_cache_bytes + max_storage_bytes + scratch)
        if release_file_pages:
            # Complete durability once, then advise only verified consumed ranges.
            os.fsync(descriptor)
            unchanged(descriptor)
        raw = bytearray(before.st_size)
        digest = IncrementalSha256()
        consumed = advised = 0
        # These are views of the already admitted F allocation, not M-sized
        # owned scratch copies. Every bounded read retains guard/stat/advice.
        block_bytes = 16*1024**2
        with os.fdopen(descriptor, 'rb', buffering=0, closefd=False) as handle:
            handle.seek(source_offset)
            while consumed < len(raw):
                check('before_verified_capture_read',
                      source_page_cache_bytes + max_storage_bytes + scratch)
                view = memoryview(raw)[consumed:min(len(raw), consumed+block_bytes)]
                try:
                    size = handle.readinto(view)
                    if not size:
                        raise RuntimeError('verified activation file was truncated')
                    digest.update(view[:size])
                finally:
                    view.release()
                consumed += size
                unchanged(descriptor)
                if release_file_pages:
                    page = os.sysconf('SC_PAGE_SIZE')
                    end = consumed // page * page
                    if end > advised:
                        _advise_activation_descriptor(descriptor, source, source_before,
                                                      offset=advised, length=end-advised)
                        advised = end
            if source_offset == 0 and source_before.st_size == before.st_size and handle.read(1):
                raise RuntimeError('verified activation file grew during loading')
        unchanged(descriptor)
        if digest.hexdigest() != expected_sha256:
            raise RuntimeError('verified activation file checksum mismatch')
        reader = MemoryViewReader(raw, max_copy_bytes=min(scratch//8, 128*1024))
        archive_storage = torch_archive_storage_bytes(reader, label='verified activation load',
                                                      metadata_cap=scratch,
                                                      max_storage_bytes=max_storage_bytes)
        if archive_storage > max_storage_bytes:
            raise RuntimeError('verified activation archive backing storage exceeds its budget')
        for device in ('meta', 'cpu'):
            check('before_verified_capture_decode',
                  source_page_cache_bytes + max_storage_bytes + scratch)
            reader.seek(0)
            value = torch.load(reader, map_location=device, weights_only=True)
            observed = _verified_payload_storage(value, max_storage_bytes=max_storage_bytes,
                device=device, max_nodes=scratch//512)
            if observed > archive_storage:
                raise RuntimeError('verified activation tensor storage exceeds its archive records')
            if validate is not None:
                validate(value, check_finite=device == 'cpu')
            if device == 'cpu':
                payload = value
            value = None
        unchanged(descriptor)
        if release_file_pages:
            _advise_activation_descriptor(descriptor, source, source_before)
    except BaseException:
        value = payload = None
        raise
    finally:
        if reader is not None:
            reader.close()
        raw = reader = None
        if window is not None:
            # The held descriptor closes and the exact ref releases here,
            # after the owned buffer is fully read and verified above.
            window.__exit__(None, None, None)
        else:
            os.close(descriptor)
    _record_served_bytes(lease_resolver, path, tier, consumed)
    try:
        check('after_verified_capture_buffer_release')
    except BaseException:
        payload = None
        raise
    execution = dict(schema=VERIFIED_ACTIVATION_LOAD_SCHEMA, policy=policy,
        artifact_sha256=expected_sha256, file_bytes=before.st_size,
        storage_cap_bytes=max_storage_bytes, archive_storage_bytes=archive_storage,
        source_page_cache_reserve_bytes=source_page_cache_bytes,
        file_signature=signature, source_read_bytes=consumed, live_buffer_bytes=0)
    execution['identity_sha256'] = DIRECT_ASCII_LAX.sha256(
        {key: execution[key] for key in ('schema', 'policy', 'artifact_sha256', 'file_bytes',
                                         'storage_cap_bytes')})
    return payload, execution
