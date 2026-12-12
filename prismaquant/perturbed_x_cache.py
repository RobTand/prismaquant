"""Build activation caches under a perturbed allocation.

The regular probe cache captures BF16 model inputs. Perturbed-X iterations need
the same cache shape after upstream layers have already run with the current
allocation's weight and activation quantization. This module installs one
forward_pre_hook per quantized module: it snapshots the original input first,
then returns the activation-quantized input for the actual forward. Weights are
RTN-quantized just for that module call and restored in the forward hook.
"""
from __future__ import annotations

import hashlib
import math
import json
import os
import re
import sys
import threading
from collections import OrderedDict, defaultdict
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait as wait_futures
from contextlib import contextmanager, nullcontext
from functools import partial
from dataclasses import dataclass, field, replace as _dataclass_replace
from pathlib import Path
from typing import Iterator, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from prismaquant import format_registry as fr
from prismaquant.build_rtn_cache import iter_quantizable_tensors
from prismaquant.memory_management import (
    enforce_gpu_memory_budget,
    env_int,
    env_truthy as _env_truthy,
    model_device as _model_device,
    pinned_allocation_bytes,
    register_budget_evictor,
)
from .nvfp4_activation_contract import (
    _served_nvfp4_act_qdq_enabled,
    input_global_scale_from_max_abs,
    require_matching_served_quantizer,
    require_matching_input_global_scale,
)
from .io_buffers import MemoryViewReader
from .activation_cache_io import (
    SerializedEntryDigest, _acquire_bulk_window, _acquire_open_bulk_window, _aligned_buffer,
    _enter_and_open_window, _record_served_bytes, bounded_cpu_float32_isfinite,
    load_verified_activation_cache_entry, release_activation_cache_file_pages,
    torch_archive_storage_bytes, write_activation_cache_entry,
)
from .digests import DIRECT_ASCII_STRICT
from .file_identity import file_stat_signature
from .mount_facts import MOUNTINFO_PATH as MOUNTINFO, descriptor_mount_id, find_mount
from .recipe_names import recipe_owner_name
from .tensor_digests import tensor_hash_update as _tensor_hash_update

_SHARED_FROZEN_WEIGHT_FORMAT_CACHE: OrderedDict[
    tuple[str, str, int, str, str],
    torch.Tensor,
] = OrderedDict()


# Clamping inputs to the calibrated max(|activations|) before per-group
# RTN matches the export's act-clip behavior.  Without this, dynamic
# per-group RTN sets scales from the raw input's local max, so outliers
# dominate and any pre-scaling is mathematically a no-op
# (Q(x/s)*s == Q(x) under purely dynamic Q — codex round-3 caught this).


def _activation_max_abs_lookup(
    activation_max_abs: dict,
    param_name: str | None,
) -> float | None:
    """Resolve ``param_name`` against ``activation_max_abs`` with the same
    alias-fallbacks as ``ProductionWeightCache.get`` so cache hits and
    activation-clip lookups stay consistent."""
    if param_name is None or not activation_max_abs:
        return None
    candidates = [param_name]
    if param_name.endswith(".weight"):
        candidates.append(param_name[:-len(".weight")])
    if param_name.startswith("model.language_model."):
        candidates.append("model." + param_name[len("model.language_model."):])
    for cand in candidates:
        v = activation_max_abs.get(cand)
        if v is not None:
            return v
    return None


def _maybe_clip_activations(
    x: "torch.Tensor",
    activation_max_abs: dict,
    param_name: str | None) -> "torch.Tensor":
    """Clamp activations to ±max_abs when a calibrated value is known.

    ``activation_max_abs`` is the dict from
    ``ProductionWeightCache.activation_max_abs`` (calibrated max(|x|)
    per fused-sibling group).  Returns ``x`` unchanged when:

      * no entry is registered for ``param_name`` (or its aliases),
      * the registered value is non-positive, or
      * ``PRISMAQUANT_PROD_ACT_SCALES`` is explicitly disabled.
    """
    max_abs = _activation_max_abs_lookup(activation_max_abs, param_name)
    if max_abs is None or max_abs <= 0:
        return x
    if not _env_truthy("PRISMAQUANT_PROD_ACT_SCALES", default=True):
        return x
    return x.clamp(-float(max_abs), float(max_abs))



def _activation_qdq(
    x: torch.Tensor,
    act_spec,
    activation_max_abs: dict,
    param_name: str | None,
    priced_input_global_scales: Mapping[str, float] | None = None,
    *, fp32: bool = False,
) -> torch.Tensor:
    """Shared activation quantize-dequantize for the emulation hooks.

    Which quantizer a spec serves is the SPEC's answer
    (``FormatSpec.static_activation_contract``), never a compare of its name
    against ``"NVFP4"`` -- a Tessera rung routed through the same kernel has
    the same contract and a different name (#205).

    * No static contract (FP8/MX dynamic W8A8, or an A16 row that reached
      the hook): act-clip to the calibrated max_abs, then the row's own
      dynamic quantizer.
    * Static contract, ``measured_as_served`` (Tessera W4A4): the served
      oracle at the unit's G -- NO clamp (serving does not clamp; the static
      scale itself clips blocks above the calibration amax) -- and a refusal
      by name when the unit has no calibrated maximum.
    * Static contract, screen default (stock NVFP4): the historical clip +
      dynamic RTN, or the served oracle when
      ``PRISMAQUANT_NVFP4_ACT_EMULATE_SERVED_SCALES=1`` and the maximum is
      known.

    ``priced_input_global_scales`` is the G each unit's cached render score was
    priced at (``ProductionWeightCache`` ``render_scores`` provenance, via
    ``production_cache_priced_input_global_scales``).  When one is known it is
    compared against the G this hook is about to apply, and a disagreement
    refuses by name: measuring an assignment whose costs were priced under one
    activation-scale policy through a hook quantizing under another compares
    two different quantizers (#227).  Absent -- no production cache, or a cache
    with no served rows -- there is nothing to disagree with and the hook is
    unchanged."""
    if getattr(act_spec, "activation_contract", None) is not None:
        qdq = act_spec.activation_quantize_dequantize(x)
        return qdq if fp32 else qdq.to(x.dtype)
    from .joint_served_activation import format_activation_maxima
    activation_max_abs = format_activation_maxima(activation_max_abs, act_spec)
    contract = getattr(act_spec, "static_activation_contract", None)
    if contract is not None:
        max_abs = _activation_max_abs_lookup(activation_max_abs, param_name)
        if contract.measured_as_served:
            g = contract.require_input_global_scale(
                max_abs, qname=param_name, consumer="assignment-KL hook")
            g = require_matching_input_global_scale(
                _activation_max_abs_lookup(
                    priced_input_global_scales or {}, param_name),
                g,
                qname=param_name,
                consumer="assignment-KL hook",
            )
            return contract.quantize_dequantize(x, g)
        if (
            _served_nvfp4_act_qdq_enabled()
            and x.shape[-1] % int(contract.group_size) == 0
            and max_abs is not None and max_abs > 0
        ):
            g = contract.input_global_scale_from_max_abs(float(max_abs))
            return contract.quantize_dequantize(x, g)
    x = _maybe_clip_activations(x, activation_max_abs, param_name)
    return act_spec.activation_quantize_dequantize(x)



def _packed_activation_qdq_is_row_local(spec) -> bool:
    """Only proven row-local QDQ may combine expert batches.

    Static served contracts use a fixed unit scale and independent row groups.
    The listed dynamic quantizers reduce columns within each row. Unknown
    quantizers may reduce over the batch and must use the eager reference.
    """
    contract = getattr(spec, "static_activation_contract", None)
    if getattr(spec, "activation_contract", None) is not None:
        # Grouped MM uses low-precision inputs. T2 needs FP32 accumulation.
        return False
    if contract is not None and contract.measured_as_served:
        return True
    quantize = spec.activation_quantize_dequantize
    return any(quantize is fr.get_format(name).activation_quantize_dequantize
               for name in ("NVFP4", "MXFP4", "MXFP8_E4M3", "MXFP8_E5M2",
                            "MXFP8_UE8M0_G32", "FP8_E4M3", "FP8_E5M2"))


from .exact_activation_contract import (
    EXACT_ACTIVATION_SCHEMA, ExactActivationReference, activation_cache_filename,
    VERIFIED_ACTIVATION_LOAD_SCHEMA, normalize_verified_activation_load,
)

# The block hashlib.file_digest read these entries in before the digest was
# folded into the load (its _bufsize default, pinned by the read-amplification
# tests). Keeping that block keeps the kernel's readahead overlapping the next
# block with the hash of the current one; one whole-file read does not.
_ENTRY_READ_BLOCK_BYTES = 2**18


_exact_activation_json = DIRECT_ASCII_STRICT.text


def _activation_file_signature(path):
    import stat
    value = Path(path).lstat()
    if not stat.S_ISREG(value.st_mode):
        raise RuntimeError("exact activation entry is not a regular file")
    return file_stat_signature(value)


def _is_compact_host_tensor(tensor, nbytes):
    """Whether ``tensor`` is exactly one standard-strided host storage.

    Such a tensor serializes to the bytes its compact copy would: the same
    storage bytes, offset 0, and the strides ``contiguous_format`` gives,
    including on size-1 dimensions, where ``is_contiguous`` ignores them.
    """
    if (tensor.device.type != "cpu" or tensor.storage_offset() != 0
            or tensor.is_conj() or tensor.is_neg()
            or tensor.untyped_storage().nbytes() != nbytes):
        return False
    expected = 1
    for size, stride in zip(reversed(tensor.shape), reversed(tensor.stride())):
        if stride != expected:
            return False
        expected *= size
    return True


def write_exact_activation_cache_entry(cache_dir, name, inputs, *, identity,
                                       max_tensor_bytes, max_file_bytes,
                                       release_file_pages=True, preallocate=False,
                                       durable=True, directory_identity=None, writer_identities=None):
    """Extend the ordinary atomic writer with an exact tensor/identity receipt.

    The caller reserves the one compact CPU copy before entering. No dtype,
    row selection or shape change is allowed. Compact copying also prevents a
    narrow view from serializing its entire source backing storage. A tensor
    that already is one compact host storage (``_is_compact_host_tensor``)
    is serialized as it is: the copy would be the same bytes
    (RobTand/prismaquant#1162).

    ``durable`` fsyncs the file and its directory before the entry is
    returned. Only a writer whose file is never the only copy of committed
    work may pass False: the produced-output spool (PQ #1225), whose every
    reader checks the size and the sha256 of every byte against the
    reference this returns, and whose work counts as committed only once
    the IO owner has verified and published the durable destination copy.
    """
    if not isinstance(inputs, torch.Tensor) or inputs.layout != torch.strided or inputs.is_meta:
        raise TypeError("exact activation entry requires a materialized strided Tensor")
    nbytes = inputs.numel() * inputs.element_size()
    if not 0 < nbytes <= max_tensor_bytes:
        raise RuntimeError("exact activation entry exceeds tensor residency budget")
    metadata = {"schema": EXACT_ACTIVATION_SCHEMA, "identity": identity,
                "shape": list(inputs.shape), "dtype": str(inputs.dtype), "tensor_bytes": nbytes}
    encoded = _exact_activation_json(metadata)
    path = Path(cache_dir) / activation_cache_filename(name)
    from .staged_manifest import open_directory
    directory = open_directory(str(path.parent.absolute()), create=directory_identity is None)
    compact = None
    digest = None
    try:
        observed = os.fstat(directory)
        if directory_identity is not None and (observed.st_dev, observed.st_ino) != tuple(directory_identity):
            raise RuntimeError('exact activation writer directory changed')
        for candidate in (path, path.with_suffix('.pt.tmp')):
            try:
                os.stat(candidate.name, dir_fd=directory, follow_symlinks=False)
            except FileNotFoundError:
                continue
            raise RuntimeError('exact activation entry already exists')
        compact = (inputs.detach() if _is_compact_host_tensor(inputs, nbytes)
                   else inputs.detach().to(device="cpu", copy=True,
                                           memory_format=torch.contiguous_format))
        digest = SerializedEntryDigest(max_bytes=max_file_bytes if preallocate else None)
        path = write_activation_cache_entry(cache_dir, name, compact,
            source="exact_activation", durable=durable, exact=metadata,
            serialized_digest=digest,
            preallocate_bytes=max_file_bytes if preallocate else None, directory_fd=directory,
            writer_identities=writer_identities)
        del compact
        compact = None
        published_stat = path.lstat()
        signature = _activation_file_signature(path)
        if signature != digest.writer_file_identity:
            raise RuntimeError('exact activation writer inode changed during publication')
        if signature[2] > max_file_bytes:
            raise RuntimeError("exact activation entry exceeds file budget")
        if signature[2] != digest.bytes:
            raise RuntimeError("exact activation entry differs from its serialized bytes")
        if _activation_file_signature(path) != signature:
            raise RuntimeError("exact activation entry changed during publication")
        if release_file_pages:
            release_activation_cache_file_pages(path, expected_stat=published_stat,
                                                durable=durable)
        return ExactActivationReference(str(path), name, encoded, tuple(inputs.shape),
            str(inputs.dtype), nbytes, signature[2], digest.hexdigest(), signature)
    except BaseException as error:
        try:
            for candidate in (path, path.with_suffix(".pt.tmp")):
                owned = getattr(digest, 'file_identity', None)
                try:
                    current = os.stat(candidate.name, dir_fd=directory, follow_symlinks=False)
                except FileNotFoundError:
                    continue
                if owned == (current.st_dev, current.st_ino):
                    os.unlink(candidate.name, dir_fd=directory)
        except BaseException as cleanup:
            error.add_note('exact writer cleanup also failed: ' + repr(cleanup))
        raise
    finally:
        compact = None
        os.close(directory)


class ExactCotangentScratch:
    """Job-local fixed tensor slots; reads own their bytes, never mmap views.

    This disposable arithmetic workspace is not a checkpoint or an input
    cache. Its owner replays immutable checkpoint entries after interruption.
    Allocation is real disk space.

    The file holds no page cache: the cgroup charges cached file bytes to
    the job, and a plane of 2,048 16 MiB slots is far larger than its
    resident budget. When every slot is a whole number of the file's
    direct-I/O blocks (``statx`` ``STATX_DIOALIGN``), which a Stage B plane
    is, slots are written and read with ``O_DIRECT`` (PQ #1152): the device
    reads from and writes into the tensor's own memory, or one reused
    aligned buffer when its address is off the grid, and a write that
    returns has reached the device. Otherwise every write is synced and
    every completed I/O drops the file's pages, one slot at a time. Nothing
    is durable either way: a slot is published once its write returns and
    the file dies with the process.

    ``read_into`` reads a slot into a tensor its caller holds instead of a
    fresh one, and a write keeps no reference to its source, so a caller
    that stages rows in one held host buffer allocates nothing per slot
    (PQ #1246).

    A second thread may read slots while the pass writes others (the
    streamed handoff writer, PQ #1251). ``preadv`` and ``pwritev`` take
    explicit offsets, so distinct slots never share a file position. The
    one shared buffer is the bounce buffer: a lock serializes its users, and
    a reader that must not wait behind the pass reads into
    :meth:`aligned_buffer` with ``bounce=False``, which refuses rather than
    bounce. :meth:`seal` makes a slot write-once, and :meth:`close` waits,
    bounded, for reads in flight.
    """

    #: How long :meth:`close` waits for a read in flight on another thread.
    CLOSE_READER_WAIT_S = 60.0

    @staticmethod
    def _require_scratch_root(root, rdma=False):
        """A local disk; with ``rdma``, only an NFS mount over RDMA."""
        root = Path(root)
        if not root.is_absolute() or not root.is_dir() or root.is_symlink():
            raise ValueError("cotangent scratch requires an existing absolute local directory")
        resolved = root.resolve(strict=True)
        fstype, options, mount_id = _mount(resolved)
        if _nfs_over_rdma(fstype, options) if rdma else fstype in {'ext4', 'xfs', 'btrfs', 'zfs'}:
            _ACCEPTED_ROOT.mount = resolved, mount_id
            return resolved
        raise ValueError("cotangent scratch requires local disk, or for a tier declared rdma an NFS mount over "
                         "RDMA (other NFS, tmpfs and overlay refused)")

    def __init__(self, records, *, directory, max_bytes, max_tensor_bytes=None, rdma=False):
        if type(max_bytes) is not int or max_bytes <= 0:
            raise ValueError("cotangent scratch requires a positive byte ceiling")
        if max_tensor_bytes is None:
            max_tensor_bytes = max_bytes
        if type(max_tensor_bytes) is not int or max_tensor_bytes <= 0:
            raise ValueError("cotangent scratch requires a positive resident tensor ceiling")
        self._file = None
        self._slots = {}
        self._written = set()
        self._sealed = set()
        self._bounce_lock = threading.Lock()
        # Serializes leaving O_DIRECT; each call reads ``_direct`` once and keeps that snapshot.
        self._mode_lock = threading.Lock()
        self._readers = threading.Condition()
        self._reading = 0
        self.tensor_bytes = 0
        self.max_slot_bytes = 0
        for entry in records:
            name = entry['name']
            if not re.fullmatch(r'cotangent-[0-9]+-[0-9]+', name):
                raise ValueError("cotangent scratch entry has invalid coordinates")
            key = tuple(int(part) for part in name.split('-')[1:])
            if key in self._slots:
                raise ValueError("cotangent scratch repeats coordinates")
            shape = tuple(entry['shape'])
            if not shape or any(type(dim) is not int or dim <= 0 for dim in shape):
                raise ValueError("cotangent scratch entry has invalid shape")
            dtype = getattr(torch, str(entry['dtype']).removeprefix('torch.'), None)
            if not isinstance(dtype, torch.dtype):
                raise ValueError("cotangent scratch entry has invalid dtype")
            size = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
            if type(entry['tensor_bytes']) is not int or size != entry['tensor_bytes']:
                raise ValueError("cotangent scratch entry byte size differs")
            if size > max_tensor_bytes:
                raise RuntimeError("cotangent scratch slot exceeds resident tensor ceiling")
            self._slots[key] = (self.tensor_bytes, size, shape, dtype)
            self.tensor_bytes += size
            self.max_slot_bytes = max(self.max_slot_bytes, size)
        if not self._slots or self.tensor_bytes > max_bytes:
            raise RuntimeError("cotangent scratch exceeds its sealed disk byte ceiling")
        self._file = _scratch_file('pq-cotangent-', self._require_scratch_root(directory, rdma))
        self._direct = None
        self._bounce = None
        try:
            os.posix_fallocate(self._file.fileno(), 0, self.tensor_bytes)
            os.fdatasync(self._file.fileno())
            self._drop_pages()
            self._direct = self._direct_grid()
        except BaseException:
            self.close()
            raise

    def _direct_grid(self):
        """Switch the file to ``O_DIRECT`` when every slot is on its grid.

        Returns ``(memory, offset)`` alignment, or ``None`` to keep the
        buffered path: a file system without direct I/O, one that refuses
        ``O_DIRECT`` (``EINVAL``), or a slot size that is not a whole number
        of its offset blocks.
        """
        import fcntl
        fd = self._file.fileno()
        try:
            memory, offset = _direct_io_alignment(fd)
            if any(size % offset for _start, size, _shape, _dtype in self._slots.values()):
                return None
            fcntl.fcntl(fd, fcntl.F_SETFL, fcntl.fcntl(fd, fcntl.F_GETFL) | os.O_DIRECT)
        except (OSError, RuntimeError):
            return None
        return memory, offset

    @property
    def io_mode(self):
        """``direct`` or ``buffered``: the path the next call takes."""
        return "buffered" if self._direct is None else "direct"

    def _buffered(self, error):
        """Leave ``O_DIRECT`` when the file system refuses an aligned call (``EINVAL``)."""
        import errno
        import fcntl
        if error.errno != errno.EINVAL:
            raise error
        with self._mode_lock:
            if self._direct is not None:
                fd = self._file.fileno()
                fcntl.fcntl(fd, fcntl.F_SETFL, fcntl.fcntl(fd, fcntl.F_GETFL) & ~os.O_DIRECT)
                self._direct = None
                print("[cotangent-scratch] an aligned call was refused (EINVAL): buffered I/O from here",
                      file=sys.stderr, flush=True)

    def _drop_pages(self, fd=None):
        os.posix_fadvise(self._file.fileno() if fd is None else fd, 0, 0,
                         os.POSIX_FADV_DONTNEED)

    def _on_grid(self, tensor, direct=None):
        direct = self._direct if direct is None else direct
        return direct is None or tensor.data_ptr() % direct[0] == 0

    def _device_buffer(self, tensor, size, direct):
        """A view the device may fill or drain: the tensor's own bytes when
        its address is on the memory grid, else the reused bounce buffer.

        The caller holds ``_bounce_lock`` whenever the tensor is off the
        grid: the bounce buffer is one buffer for every thread."""
        import mmap
        if tensor.data_ptr() % direct[0] == 0:
            return memoryview(tensor.view(torch.uint8).reshape(-1).numpy()), False
        if self._bounce is None:
            # Page-aligned, which is on any memory grid a device reports.
            self._bounce = mmap.mmap(-1, max(self.max_slot_bytes, mmap.PAGESIZE))
        return memoryview(self._bounce)[:size], True

    def _memory_grid(self):
        import mmap

        direct = self._direct
        return mmap.PAGESIZE if direct is None else max(int(direct[0]), 1)

    def aligned_buffer(self, key, pinned=False):
        """A CPU tensor of the slot's shape and dtype on the direct-I/O grid.

        ``read_into(key, buffer, bounce=False)`` then reads straight into
        it. The bytes of a read are the same whichever buffer takes them.
        """
        _offset, size, shape, dtype = self._slots[key]
        return _aligned_buffer(size, self._memory_grid(), pinned).view(dtype).view(shape)

    def aligned_buffer_bytes(self, key, pinned=False):
        """Host bytes that one ``aligned_buffer(key, pinned)`` holds: its charge."""
        request = self._slots[key][1] + self._memory_grid()
        return pinned_allocation_bytes(request) if pinned else request

    def seal(self, keys):
        """Make each written slot write-once: a later write to it refuses.

        The streamed handoff writer (PQ #1251) reads a slot once its final
        pass stored it; a second store would change bytes it may be
        reading.
        """
        keys = list(keys)
        missing = [key for key in keys if key not in self._written]
        if missing:
            raise RuntimeError(
                f"cotangent scratch cannot seal a slot it does not hold: {missing[0]!r}")
        self._sealed.update(keys)

    def _direct_io(self, call, view, offset, size, what, fd, direct):
        done = 0
        while done < size:
            with view[done:] as rest:  # released on a raise too: a traceback must not pin the bounce buffer
                moved = call(fd, [rest], offset + done)
            if moved <= 0 or moved % direct[1]:
                raise RuntimeError(f"cotangent scratch short direct {what}")  # a resumed call starts off the grid
            done += moved

    def __len__(self):
        return len(self._slots)

    def __iter__(self):
        return iter(self._slots)

    def slot_layout(self, key):
        """``(shape, dtype, nbytes)`` of the slot at ``key``; reads nothing."""
        _offset, size, shape, dtype = self._slots[key]
        return shape, dtype, size

    def __getitem__(self, key):
        if self._file is None or key not in self._written:
            raise RuntimeError("cotangent scratch slot is not ready")
        _offset, _size, shape, dtype = self._slots[key]
        return self.read_into(key, torch.empty(shape, dtype=dtype, device='cpu'))

    def read_into(self, key, out, *, bounce=True):
        """Read the slot at ``key`` into ``out`` and return ``out``.

        ``out`` is a contiguous CPU tensor of the slot's shape and dtype,
        such as rows of a buffer its caller holds across reads (PQ #1246),
        so a read allocates nothing. The device fills it in place when its
        address is on the direct-I/O memory grid, and the reused bounce
        buffer stages it otherwise. ``__getitem__`` reads a fresh tensor
        this way, so the bytes are the same. ``bounce=False`` refuses a
        target off the grid instead of taking the shared bounce buffer.
        """
        with self._readers:
            if self._file is None or key not in self._written:
                raise RuntimeError("cotangent scratch slot is not ready")
            # The descriptor, taken once: a read that outlives close's wait
            # keeps reading the file close left open for it (PQ #1263).
            fd = self._file.fileno()
            self._reading += 1
        try:
            return self._read_slot(key, out, bounce=bounce, fd=fd)
        finally:
            with self._readers:
                self._reading -= 1
                self._readers.notify_all()

    def _read_slot(self, key, out, *, bounce, fd):
        offset, size, shape, dtype = self._slots[key]
        if (out.device.type != 'cpu' or out.dtype != dtype
                or tuple(out.shape) != shape or not out.is_contiguous()):
            raise ValueError("cotangent scratch read target differs from its slot")
        direct = self._direct
        if direct is not None:
            on_grid = self._on_grid(out, direct)
            if not on_grid and not bounce:
                raise RuntimeError(
                    "cotangent scratch read target is off the direct-I/O grid and "
                    "the caller refused the shared bounce buffer")
            try:
                with (nullcontext() if on_grid else self._bounce_lock):
                    view, bounced = self._device_buffer(out, size, direct)
                    try:
                        self._direct_io(os.preadv, view, offset, size, "read", fd, direct)
                        if bounced:
                            target = memoryview(out.view(torch.uint8).reshape(-1).numpy())
                            try:
                                target[:] = view
                            finally:
                                target.release()
                    finally:
                        view.release()
                return out
            except OSError as error:
                self._buffered(error)
        view = memoryview(out.view(torch.uint8).reshape(-1).numpy())
        try:
            done = 0
            while done < size:
                got = os.preadv(fd, [view[done:]], offset + done)
                if got <= 0:
                    raise RuntimeError("cotangent scratch slot is truncated")
                done += got
            self._drop_pages(fd)
        finally:
            view.release()
        return out

    def __setitem__(self, key, tensor):
        if self._file is None:
            raise RuntimeError("cotangent scratch is closed")
        if key in self._sealed:
            raise RuntimeError(
                f"cotangent scratch slot {key!r} is sealed: a final pass stored it "
                "already, and its streamed handoff may be reading it")
        offset, size, shape, dtype = self._slots[key]
        if (tensor.device.type != 'cpu' or tensor.dtype != dtype
                or tuple(tensor.shape) != shape):
            raise ValueError("cotangent scratch rollover changed shape/dtype")
        self._written.discard(key)
        # At most one slot-sized compaction, as in the exact-entry writer.
        compact = tensor.detach().contiguous()
        direct = self._direct
        if direct is not None:
            try:
                with (nullcontext() if self._on_grid(compact, direct) else self._bounce_lock):
                    view, bounced = self._device_buffer(compact, size, direct)
                    try:
                        if bounced:
                            source = memoryview(compact.view(torch.uint8).reshape(-1).numpy())
                            try:
                                view[:] = source
                            finally:
                                source.release()
                        self._direct_io(os.pwritev, view, offset, size, "write",
                                        self._file.fileno(), direct)
                        self._written.add(key)
                    finally:
                        view.release()
                return
            except OSError as error:
                self._buffered(error)
        view = memoryview(compact.view(torch.uint8).reshape(-1).numpy())
        try:
            done = 0
            while done < size:
                put = os.pwritev(self._file.fileno(), [view[done:]], offset + done)
                if put <= 0:
                    raise RuntimeError("cotangent scratch short write")
                done += put
            os.fdatasync(self._file.fileno())
            self._drop_pages()
            self._written.add(key)
        finally:
            view.release()

    def close(self):
        """Close the file once no read on another thread is in flight.

        The streamed handoff writer joins before its storage closes this
        scratch (PQ #1251), so the wait is a guard, bounded by
        ``CLOSE_READER_WAIT_S``. A read still running after it keeps the file
        open: closing its descriptor could hand the number to another file
        under that read. It never raises, since it runs in its owner's
        ``finally``, where a new exception would replace the real one.
        """
        with self._readers:
            self._readers.wait_for(lambda: self._reading == 0,
                                   timeout=self.CLOSE_READER_WAIT_S)
            reading = self._reading
            file, self._file = self._file, None
        if reading:
            # Held, so the descriptor outlives the read that is using it.
            self._open_under_read = file
            print(f"[cotangent-scratch] {reading} read(s) still in flight after "
                  f"{self.CLOSE_READER_WAIT_S:.0f} s; the scratch file stays open "
                  "until the process exits", file=sys.stderr, flush=True)
            return
        if file is not None:
            file.close()
        if self._bounce is not None:
            self._bounce.close()
            self._bounce = None
        self._written.clear()
        self._sealed.clear()


class SpillGridRefused(RuntimeError):
    """The live direct-I/O grid is coarser than the grid a ceiling was sealed on."""


class StageBSpillScratch:
    """One job-local spill file for Stage B's one-pass replay (PQ #994).

    The replay writes each probe's bf16 Linear inputs and output gradients
    here once, then accumulates every retained window from it. Like
    ``ExactCotangentScratch`` it is a disposable arithmetic workspace, not a
    checkpoint: a resumed quantum recaptures it.

    The file is created unlinked (``O_TMPFILE`` where the filesystem has
    it), so it has no name that could outlive the process: closing the
    descriptor, or the process dying for any reason, returns the space.
    There is therefore never an orphan to sweep. The whole geometry bound is
    allocated up front with ``posix_fallocate``, so a disk too small for
    the layer refuses before any GPU work instead of partway through it.

    All I/O is direct (``O_DIRECT``, PQ #1060): the device reads from and
    writes into the caller's pinned buffers, with no page cache in between.
    The buffered path cost a kernel copy out of CUDA-pinned memory (3.7 GB/s
    on a GB10, a fifth of the pageable rate), a journal commit and a cache
    flush per ``fdatasync``, and a writeback burst of a whole arena at once.
    Direct I/O needs every file offset and length to be a multiple of
    ``block`` and every buffer address to be aligned to it, which the
    kernel reports per file (``statx`` ``STATX_DIOALIGN``); the caller lays
    its buffers and the file out on that grid. Each system call carries at
    most ``call_bytes``, which bounds the requests one call puts in flight.
    """

    #: Local block filesystems only. ZFS is refused as well as NFS, tmpfs
    #: and overlay: the spill must never land on the ZFS pool, whose ARC
    #: read tier synchronous scratch writes would evict.
    FILESYSTEMS = frozenset({'ext4', 'xfs', 'btrfs'})
    SHARED_ROOT = Path('/mnt/shared')

    @classmethod
    def require_local_root(cls, root, rdma=False):
        """Resolve ``root`` to a local block-filesystem directory, or refuse.

        With ``rdma`` (a scratch tier declared ``rdma``) the root is an NFS
        mount over RDMA instead, such as a RAM disk on another host, and it
        may be under ``/mnt/shared``. ZFS is refused in both cases.
        """
        root = Path(root)
        if not root.is_absolute():
            raise ValueError("Stage B spill root must be an absolute path")
        for candidate in (root, root.resolve()):
            if not rdma and (candidate == cls.SHARED_ROOT or cls.SHARED_ROOT in candidate.parents):
                raise ValueError("Stage B spill root must not be under /mnt/shared")
        if not root.is_dir() or root.is_symlink():
            raise ValueError("Stage B spill root must be an existing local directory")
        resolved = root.resolve(strict=True)
        fstype, options, mount_id = _mount(resolved)
        if not (_nfs_over_rdma(fstype, options) if rdma else fstype in cls.FILESYSTEMS):
            raise ValueError(
                "Stage B spill root must be on a local ext4/xfs/btrfs disk, or for "
                f"a tier declared rdma on an NFS mount over RDMA (found {fstype or 'no mount'}; "
                "other NFS, ZFS, tmpfs and overlay are refused)")
        _ACCEPTED_ROOT.mount = resolved, mount_id
        return resolved

    @staticmethod
    def reservation_bytes(nbytes, *, parts, part_padding, block):
        """The file bytes ``__init__`` reserves on a ``block`` grid.

        ``nbytes`` of payload, then ``parts * (part_padding + block)`` of slot
        padding, rounded up to the grid. This is the one sizing rule for the
        spill: the scratch reserves it, and the record builder seals it as the
        row's ceiling and PrismaBuild demand
        (``joint_replay_spill.spill_reservation_bytes``).
        """
        for label, value in (("payload", nbytes), ("parts", parts),
                             ("part padding", part_padding)):
            if type(value) is not int or value < 0:
                raise ValueError(f"Stage B spill {label} must be a nonnegative integer")
        if type(block) is not int or block <= 0 or block & (block - 1):
            raise ValueError("Stage B spill grid must be a power of two")
        capacity = nbytes + parts * (part_padding + block)
        return capacity + (-capacity % block)

    def __init__(self, *, directory, max_bytes, nbytes, parts=0, part_padding=0,
                 alignment=1, max_block=None, rdma=False):
        """Reserve ``nbytes`` of payload plus the padding ``parts`` slots may need.

        ``block`` is the grid every offset, length and buffer address must
        sit on: the kernel's direct-I/O alignment, raised to the filesystem
        block and to ``alignment`` (a power of two) when the caller needs a
        coarser one. ext4 serializes a direct write whose ends are not on a
        filesystem block: it takes the inode lock exclusively, waits for all
        direct I/O in flight and zeroes the partial blocks. Each of at most
        ``parts`` slots starts on a ``block`` boundary, is placed fewer than
        ``part_padding`` bytes into it, and ends on the next boundary, so the
        file reserves ``parts * (part_padding + block)`` bytes beyond the
        payload (:meth:`reservation_bytes`). The ceiling covers the whole
        reservation.

        ``max_block`` is the grid a sealed ceiling was sized on. A coarser
        live grid refuses with :class:`SpillGridRefused` before the file is
        allocated: its reservation would exceed the sealed one.
        """
        self._file = None
        if type(max_bytes) is not int or max_bytes <= 0:
            raise ValueError("Stage B spill requires a positive byte ceiling")
        if type(nbytes) is not int or nbytes <= 0:
            raise ValueError("Stage B spill geometry bound must be a positive byte count")
        if type(parts) is not int or parts < 0 or type(part_padding) is not int \
                or part_padding < 0:
            raise ValueError("Stage B spill slot bound must be nonnegative integers")
        if type(alignment) is not int or alignment <= 0 or alignment & (alignment - 1):
            raise ValueError("Stage B spill alignment must be a power of two")
        if max_block is not None and (type(max_block) is not int or max_block <= 0
                                      or max_block & (max_block - 1)):
            raise ValueError("Stage B spill sealed grid must be a power of two")
        if nbytes > max_bytes:
            # The payload alone is over: refuse before a file exists.
            raise RuntimeError(
                f"Stage B spill needs at least {nbytes} bytes for this layer but "
                f"its ceiling is {max_bytes}")
        root = self.require_local_root(directory, rdma=True) if rdma else self.require_local_root(directory)
        self.root = root
        self.allocated = 0
        self._file = _scratch_file('pq-stage-b-spill-', root)
        try:
            fd = self._file.fileno()
            filesystem = os.fstatvfs(fd).f_bsize
            if filesystem <= 0 or filesystem & (filesystem - 1):
                raise RuntimeError(
                    f"Stage B spill filesystem block {filesystem} is not a power of two")
            self.block = max(_direct_io_block(fd), filesystem, alignment)
            if max_block is not None and self.block > max_block:
                raise SpillGridRefused(
                    f"Stage B spill direct-I/O grid is {self.block} bytes on {root}, "
                    f"coarser than the {max_block}-byte grid its ceiling was "
                    "sealed on")
            capacity = self.reservation_bytes(
                nbytes, parts=parts, part_padding=part_padding, block=self.block)
            if capacity > max_bytes:
                raise RuntimeError(
                    f"Stage B spill needs {capacity} bytes for this layer "
                    f"({nbytes} of payload and slot padding for {parts} parts at "
                    f"{self.block}-byte direct-I/O alignment) but its ceiling is "
                    f"{max_bytes}")
            self.capacity = capacity
            import fcntl
            fcntl.fcntl(fd, fcntl.F_SETFL, fcntl.fcntl(fd, fcntl.F_GETFL) | os.O_DIRECT)
            os.posix_fallocate(fd, 0, capacity)
        except BaseException:
            self.close()
            raise

    def allocate(self, nbytes):
        """Reserve the next ``nbytes`` of the file; refuse past the bound."""
        if self._file is None:
            raise RuntimeError("Stage B spill is closed")
        if type(nbytes) is not int or nbytes < 0 or nbytes % self.block:
            raise ValueError("Stage B spill allocation must be a nonnegative multiple "
                             f"of its {self.block}-byte direct-I/O block")
        offset = self.allocated
        if offset + nbytes > self.capacity:
            raise RuntimeError(
                "Stage B spill exceeded its geometry bound: a target saw more "
                "rows than one invocation per sample over the declared tokens")
        self.allocated = offset + nbytes
        return offset

    def _aligned(self, offset, views, what):
        views = [view for view in views if len(view)]
        total = sum(len(view) for view in views)
        if offset < 0 or offset + total > self.allocated:
            raise RuntimeError(f"Stage B spill {what} is outside its allocation")
        if offset % self.block or any(len(view) % self.block for view in views):
            raise RuntimeError(
                f"Stage B spill {what} is not on its {self.block}-byte direct-I/O grid")
        return views, total

    def write(self, offset, views, *, call_bytes):
        """Write ``views`` back to back at ``offset``, ``call_bytes`` per call.

        Returns the number of system calls made.
        """
        fd = self._file.fileno()
        views, _total = self._aligned(offset, views, "write")
        calls = 0
        for batch in _direct_batches(views, call_bytes, self.block):
            done, size = 0, sum(len(view) for view in batch)
            while done < size:
                try:
                    put = os.pwritev(fd, _iov_tail(batch, done), offset + done)
                except OSError as exc:
                    raise _direct_io_error(exc, "write", self.block) from exc
                if put <= 0 or put % self.block:
                    # A resumed direct write would start off the grid.
                    raise RuntimeError("Stage B spill short direct write")
                done += put
            offset += size
            calls += 1
        return calls

    def read_into(self, offset, views):
        """Fill ``views`` from the file at ``offset`` in one call; return the bytes."""
        fd = self._file.fileno()
        views, total = self._aligned(offset, views, "read")
        done = 0
        while done < total:
            try:
                got = os.preadv(fd, _iov_tail(views, done), offset + done)
            except OSError as exc:
                raise _direct_io_error(exc, "read", self.block) from exc
            if got <= 0 or got % self.block:
                raise RuntimeError("Stage B spill short direct read")
            done += got
        return total

    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None


def _direct_io_block(fd):
    """The file's direct-I/O alignment, from ``statx(STATX_DIOALIGN)``.

    The larger of the offset and the memory alignment: one grid serves
    file offsets, lengths and buffer addresses. A file that reports no
    direct-I/O support, or a kernel without ``STATX_DIOALIGN``, is refused.
    """
    block = max(_direct_io_alignment(fd))
    if block & (block - 1):
        raise RuntimeError(f"Stage B spill direct-I/O alignment {block} is not a power of two")
    return block


def _mount(resolved):
    """``(fstype, options, mount ID)`` of the mount that the open directory ``resolved`` is on.

    The mount table entry is the one with the descriptor's mount ID. A path
    name is not enough: it also matches an older mount that a later mount
    hides, while a file made in the directory lands on the later one. With
    no mount ID, or no single entry that has it and holds the path, the
    answer is empty and the caller refuses.
    """
    mount_id = None
    try:
        fd = os.open(resolved, os.O_RDONLY | os.O_DIRECTORY)
        try:
            mount_id = descriptor_mount_id(fd)
            facts = find_mount(resolved, table=MOUNTINFO, mount_id=mount_id, read_mount_id=descriptor_mount_id)
        finally:
            os.close(fd)
    except (OSError, ValueError):
        facts = None
    return ('', {}, None) if facts is None else (facts.filesystem, facts.options, mount_id)


#: ``.mount``: the ``(root, mount ID)`` of the scratch root that this thread accepted last. Each thread has its own,
#: so the check of one thread cannot answer for the file of another.
_ACCEPTED_ROOT = threading.local()


def _scratch_file(prefix, root):
    """A new unnamed file in ``root``, refused unless it is on the mount that the check of ``root`` read.

    The check closes the directory before the file exists. A mount or a link that changes in between puts the
    file on another file system, and the file's own mount ID shows it. A refused file is closed with nothing
    allocated, and it has no name to remove. The accepted root is used one time. A root that the checks above
    did not accept in this thread has no mount ID to hold the file to: only a test that replaces a check
    makes one.
    """
    import tempfile
    accepted, _ACCEPTED_ROOT.mount = getattr(_ACCEPTED_ROOT, "mount", None), None
    file = tempfile.TemporaryFile(prefix=prefix, dir=root)
    try:
        if accepted is not None and accepted[0] == root and descriptor_mount_id(file.fileno()) != accepted[1]:
            raise ValueError(f"scratch root {root} is not on the mount that its check read; a file there is refused")
    except BaseException:
        file.close()
        raise
    return file


def _nfs_over_rdma(fstype, options):
    return fstype in {'nfs', 'nfs4'} and options.get('proto') == 'rdma'


def declared_scratch_tiers(declared):
    """The declared scratch directories, checked, fastest first.

    Two or more tiers each declare a positive ``bytes_per_second``: an undeclared rate would keep the listed
    order, whatever the hardware.
    """
    for d in declared:
        if set(d) - {"path", "bytes_per_second", "max_bytes", "rdma", "hca"} or (d.get("rdma") and "max_bytes" not in d):
            raise ValueError(f"invalid scratch tier {d}: an rdma tier declares max_bytes")
        if len(declared) > 1 and not d.get("bytes_per_second", 0) > 0:
            raise ValueError(f"invalid scratch tier {d}: each of several tiers declares a positive bytes_per_second")
    return sorted(declared, key=lambda tier: -tier.get("bytes_per_second", 0))


def _direct_io_alignment(fd):
    """``(memory, offset)``: the file's direct-I/O alignments from ``statx``.

    ``memory`` is what a buffer address must be a multiple of; ``offset`` is
    what file offsets and lengths must be multiples of. Refuses as
    :func:`_direct_io_block` does.
    """
    import errno
    from .file_identity import descriptor_statx

    statx_dioalign = 0x2000
    try:
        raw = descriptor_statx(fd, statx_dioalign)
    except OSError as exc:
        if exc.errno == errno.ENOSYS:
            raise RuntimeError("Stage B spill needs statx(STATX_DIOALIGN) for direct I/O") from exc
        raise
    mask = int.from_bytes(raw[:4], 'little')
    memory = int.from_bytes(raw[152:156], 'little')
    offset = int.from_bytes(raw[156:160], 'little')
    if not mask & statx_dioalign or not memory or not offset:
        raise RuntimeError("Stage B spill root does not support direct I/O "
                           "(statx reports no STATX_DIOALIGN)")
    return memory, offset


def _direct_io_error(exc, what, block):
    import errno
    if exc.errno == errno.EINVAL:
        return RuntimeError(
            f"Stage B spill direct-I/O {what} refused (EINVAL): a buffer address, "
            f"offset or length is off the {block}-byte grid, or the filesystem "
            "declined O_DIRECT")
    return exc


def _direct_batches(views, call_bytes, block):
    """Group block-aligned ``views`` into calls of at most ``call_bytes``.

    A view longer than a call is cut on block boundaries. A call also holds
    at most ``IOV_MAX`` vectors.
    """
    limit = os.sysconf('SC_IOV_MAX') if 'SC_IOV_MAX' in os.sysconf_names else 1024
    step = max(block, call_bytes - call_bytes % block)
    batch, size = [], 0
    for view in views:
        for start in range(0, len(view), step):
            piece = view[start:start + step]
            if batch and (size + len(piece) > step or len(batch) == limit):
                yield batch
                batch, size = [], 0
            batch.append(piece)
            size += len(piece)
    if batch:
        yield batch


def _iov_tail(views, skip):
    """The unwritten remainder of ``views`` after ``skip`` bytes."""
    out = []
    for view in views:
        if skip >= len(view):
            skip -= len(view)
            continue
        out.append(view[skip:] if skip else view)
        skip = 0
    return out


class EntryReadScratch:
    """One reusable read buffer for exact activation entries.

    The window owner holds one, so the buffer is allocated once for a
    generation rather than once per window: measured over one window, that is
    a Python-heap peak of 14 kB instead of 270 kB and no 16 MiB allocate/free
    per window (RobTand/prismaquant#735). Its wall-clock effect was not
    separable from pass-order effects in that bench, and none is claimed.
    It hands out the bytearray, never a view, so a live export can never make
    the next grow fail.
    """

    def __init__(self):
        self._buffer = bytearray()
        # Concurrent readers (PQ #1142) borrow one buffer each. The first is
        # this scratch's own, so a serial read uses exactly the buffer
        # :meth:`buffer` returns; each further reader that ever ran at once
        # adds one more, kept for the next window like the first.
        self._lock = threading.Lock()
        self._idle = None
        self._extra = []

    def buffer(self, size):
        if len(self._buffer) < size:
            self._buffer = bytearray(size)
        return self._buffer

    @contextmanager
    def lend(self):
        """One buffer for one of several concurrent readers.

        Yields an object with :meth:`buffer`, held by one reader until it
        returns it. The scratch never holds more buffers than the most
        readers that ran at once, which the exact-entry read pool bounds.
        Reusing a buffer is safe because ``torch.load`` copies every tensor
        out of it before the reader returns it.
        """
        with self._lock:
            if self._idle is None:
                self._idle = [self]
            if self._idle:
                slot = self._idle.pop()
            else:
                slot = EntryReadScratch()
                self._extra.append(slot)
        try:
            yield slot
        finally:
            with self._lock:
                if self._idle is not None:
                    self._idle.append(slot)

    def release(self):
        self._buffer = bytearray()
        with self._lock:
            for slot in self._extra:
                slot.release()
            self._extra = []
            self._idle = None


class _ExactActivationPrefetch:
    """One borrowed, closed resident window; lookups never perform I/O."""

    def __init__(self):
        self._tensors = {}
        self.active = False

    def get(self, reference):
        if not self.active or reference not in self._tensors:
            raise RuntimeError("exact activation window is not ready for this entry")
        return self._tensors[reference]


_EXACT_READ_POOL = None
_EXACT_READ_POOL_THREADS = 0
_EXACT_READ_POOL_LOCK = threading.Lock()


def exact_read_threads() -> int:
    """How many entries of one exact read window are read at once.

    The streamed-layer read knob, ``PRISMAQUANT_LAYER_READ_THREADS``
    (:func:`~prismaquant.layer_streaming.layer_read_threads`), so a run
    declares its read concurrency once. 1 restores the serial read.
    """
    from .layer_streaming import layer_read_threads
    return layer_read_threads()


def _exact_read_pool(threads):
    """The shared pool that reads exact entries, or ``None`` for one thread.

    Its own pool, not the layer-read pool: a caller that already reads
    several windows at once (a read-ahead thread, a plane comparison) waits
    on these workers, and a worker of one pool that waits on work queued to
    the same pool can deadlock it once every worker is waiting. Nothing
    running on this pool submits to it.
    """
    global _EXACT_READ_POOL, _EXACT_READ_POOL_THREADS
    if threads <= 1:
        return None
    with _EXACT_READ_POOL_LOCK:
        if _EXACT_READ_POOL is None or _EXACT_READ_POOL_THREADS != threads:
            if _EXACT_READ_POOL is not None:
                _EXACT_READ_POOL.shutdown(wait=False)
            _EXACT_READ_POOL = ThreadPoolExecutor(
                max_workers=threads, thread_name_prefix="exactread")
            _EXACT_READ_POOL_THREADS = threads
        return _EXACT_READ_POOL


_NOT_STARTED = object()


def _run_in_order(pool, calls):
    """Run ``calls`` on ``pool``; their results, in call order.

    Every call has returned before this does, on success and on failure,
    so no worker still reads a pinned descriptor once the caller releases
    its lease. A failure raises the exception of the lowest-indexed call
    that failed, and calls after a failure that have not started yet never
    start: the refusal a serial loop raises, whichever worker finished
    first. With no pool, or one call, the calls run here in order.
    """
    if pool is None or len(calls) < 2:
        return [call() for call in calls]
    # The lowest index that has failed so far. A worker checks it before it
    # starts a call, so a call queued after a failure never starts, even
    # when the pool picks it up before this thread sees the failure. Calls
    # below that index still run: a serial loop would have run them first.
    first_failure = [len(calls)]
    lock = threading.Lock()

    def guarded(index, call):
        with lock:
            if index > first_failure[0]:
                return _NOT_STARTED
        try:
            return call()
        except BaseException:
            with lock:
                first_failure[0] = min(first_failure[0], index)
            raise

    futures = [pool.submit(guarded, index, call) for index, call in enumerate(calls)]
    try:
        remaining = set(futures)
        while remaining:
            done, remaining = wait_futures(remaining, return_when=FIRST_EXCEPTION)
            failed = [index for index, future in enumerate(futures)
                      if future in done and not future.cancelled()
                      and future.exception() is not None]
            if failed:
                for future in futures[min(failed) + 1:]:
                    future.cancel()
    except BaseException:
        for future in futures:
            future.cancel()
        raise
    finally:
        wait_futures(futures)
    for future in futures:
        # A cancelled call follows a failed one, which raises first.
        if not future.cancelled() and future.exception() is not None:
            raise future.exception()
    return [future.result() for future in futures]


def _declared_entry_resolver(resolver, ref):
    """The resolver ``ref`` resolves through, or ``None`` when none is bound.

    The same choice :func:`_strict_lease_groups` makes, for the non-strict
    read of the declared file: its bytes are counted as pool bytes on this
    resolver, so a run's tier counters sum to every byte it read.
    """
    from .residency_map import residency_resolver
    entry_resolver = resolver(ref) if callable(resolver) else resolver
    return entry_resolver if entry_resolver is not None else residency_resolver()


def _strict_lease_groups(references, resolver):
    """``[(entry resolver, [(ref, staged entry), ...]), ...]`` in read order.

    One group per resolver object: every entry of a group is vouched in one
    material namespace, which is what one lease window may pin. A window
    that spans a boundary plane and incoming cotangent planes of different
    produced batches is therefore one group per batch. The staged entry is
    looked up here exactly as the single-entry path looks it up, and a miss
    refuses the same way, before anything is pinned.

    No mover or landing record can change this bound manifest, so a miss
    refuses at once.
    """
    from .residency_map import residency_resolver
    from .staged_lease import LeaseRefused
    looked = []
    for ref in references:
        entry_resolver = resolver(ref) if callable(resolver) else resolver
        if entry_resolver is None:
            entry_resolver = residency_resolver()
        if entry_resolver is None:
            raise LeaseRefused("readset-not-staged", kind="availability")
        staged = entry_resolver.staged_read(Path(ref.path), expected_sha256=ref.sha256)
        if staged is None:
            raise LeaseRefused("staged-not-serving", kind="availability")
        looked.append((ref, entry_resolver, staged))
    groups: dict[int, tuple[object, list]] = {}
    for ref, entry_resolver, staged in looked:
        groups.setdefault(id(entry_resolver), (entry_resolver, []))[1].append((ref, staged))
    return list(groups.values())


def _exact_entry_prechecks(ref, *, expected_session, session_for_reference, path=None):
    """The declared-file fences every read runs first: ``(path, stat, signature)``.

    ``path`` is the file the read opens when it is not ``ref.path``: the
    owner's local copy of its own entry (PQ #1110). The session is always
    bound through ``ref``, the reference the owner recorded. A copy of it
    re-pointed at the local file is a reference the owner never recorded,
    so an owner that checks sessions itself (a resumed or forward-recovered
    run) refuses it as stale.
    """
    metadata = json.loads(ref.metadata_json)
    bound_session = (expected_session if session_for_reference is None
                     else session_for_reference(ref))
    if (metadata.get("schema") != EXACT_ACTIVATION_SCHEMA
            or metadata.get("identity", {}).get("session") != bound_session):
        raise RuntimeError("exact activation reference has a different session identity")
    path = Path(ref.path if path is None else path)
    prefetched_stat = path.lstat()
    signature = _activation_file_signature(path)
    if signature[2] != ref.file_bytes:
        raise RuntimeError("exact activation entry size changed")
    return path, prefetched_stat, signature


def _read_exact_entry(ref, *, path, signature, source, source_before, lease_fd,
                      owned, release_file_pages, source_offset=0, durable=True):
    """Read, hash and deserialize one entry; returns its verified tensor.

    ``lease_fd`` is the pinned descriptor under the strict policy (read, not
    closed, here) or ``None`` to open ``source``. The declared file's
    signature is re-checked after the hash and after the load.
    """
    raw = owned.buffer(ref.file_bytes)
    running = hashlib.sha256()
    consumed = 0
    opener = (source.open("rb", buffering=0) if lease_fd is None
              else os.fdopen(lease_fd, "rb", buffering=0, closefd=False))
    with opener as handle:
        handle.seek(source_offset)
        while consumed < ref.file_bytes:
            view = memoryview(raw)[consumed:min(
                ref.file_bytes, consumed + _ENTRY_READ_BLOCK_BYTES)]
            try:
                size = handle.readinto(view)
                if not size:
                    raise RuntimeError("exact activation entry size changed")
                running.update(view[:size])
            finally:
                view.release()
            consumed += size
        if source_offset == 0 and source_before.st_size == ref.file_bytes and handle.read(1):
            raise RuntimeError("exact activation entry size changed")
    if running.hexdigest() != ref.sha256 or _activation_file_signature(path) != signature:
        raise RuntimeError("exact activation entry checksum changed")
    body = memoryview(raw)[:ref.file_bytes]
    reader = MemoryViewReader(body, max_copy_bytes=ref.file_bytes)
    try:
        payload = torch.load(reader, map_location="cpu", weights_only=True)
    finally:
        reader.close()
        body.release()
    tensor = payload.get("inputs") if isinstance(payload, dict) else None
    if (not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided
            or set(payload) != {"inputs", "name", "source", "exact"}
            or payload["name"] != ref.name or payload["source"] != "exact_activation"
            or _exact_activation_json(payload["exact"]) != ref.metadata_json
            or tuple(tensor.shape) != ref.shape or str(tensor.dtype) != ref.dtype
            or tensor.numel() * tensor.element_size() != ref.tensor_bytes
            or tensor.untyped_storage().nbytes() != ref.tensor_bytes
            or not tensor.is_contiguous() or tensor.requires_grad):
        raise RuntimeError("exact activation entry tensor/metadata differs from its receipt")
    if _activation_file_signature(path) != signature:
        raise RuntimeError("exact activation entry changed during prefetch")
    if release_file_pages:
        release_activation_cache_file_pages(source, expected_stat=source_before, durable=durable)
    return tensor


@contextmanager
def prefetch_exact_activation_cache_entries(references, *, max_tensor_bytes,
                                            expected_session, residency_check=None,
                                            release_file_pages=True, scratch=None,
                                            resolver=None, session_for_reference=None,
                                            local_paths=None, durable=True):
    """Read/verify the entire bounded window before exposing any tensor.

    Pass ``durable=False`` only after writer file and directory fsyncs.
    Local reads keep their fsync, including direct-produced entries.
    ``residency_check`` reserves/releases these tensors in its aggregate owner.

    ``resolver`` names which staged reader context this window resolves
    through. ``None`` -- every existing caller -- is the process input map,
    resolved exactly as before. An owner reading back its own produced
    batch passes that batch's namespaced context, or a callable answering
    one per reference when the window spans two batches; nothing else about
    the read changes, and every identity fence below still runs on the
    declared file.

    Under the strict tier policy the window is leased per material
    namespace, not per entry (PQ #997): the entries each resolver vouches
    share one pinned lease window per tier, opened key by key and released
    once after the group is verified. A refused batched lease re-reads that
    group one entry at a time, exactly as before. Every entry's staged row
    and session fence are checked before the window pins anything, so an
    unstaged entry refuses (``staged-not-serving``) before any entry of the
    window is read, where the per-entry reader had already read the ones
    before it. The refusal and its kind are unchanged.

    ``local_paths`` maps a reference the calling owner wrote on THIS box to
    the local file its produced-output spool still holds (PQ #1110). That
    entry is read from the local file, never through a staged tier and
    never from the pool, so the strict policy's pool refusal does not apply
    to it; every other fence is the same, run on the local file: the
    session identity, the size, the sha256 of every byte read, and the
    name, metadata, shape, dtype and storage size of the loaded tensor
    against the reference the owner recorded. The window keys the tensor
    by that reference, so the caller cannot tell which copy served it.

    Strict reads check the immutable staged manifest once before pinning.
    Missing coverage refuses before any canonical payload read.

    The entries are read :func:`exact_read_threads` at a time (PQ #1142),
    each on its own buffer from ``scratch``, and each through every fence
    above before the window is exposed. Leases are entered and released on
    the calling thread, and a lease is released only after every read under
    it has returned. A refusal is the one the serial read raises: the
    first failing entry in window order, with its kind unchanged.
    """
    from .staged_lease import EXACT_LEASE_COUNTERS, enter_group_lease

    references = tuple(references)
    if any(not isinstance(ref, ExactActivationReference) for ref in references):
        raise TypeError("exact activation prefetch requires immutable references")
    if len(set(references)) != len(references):
        raise ValueError("exact activation window repeats an entry")
    nbytes = sum(ref.tensor_bytes for ref in references)
    if nbytes > max_tensor_bytes:
        raise RuntimeError("exact activation prefetch exceeds tensor residency budget")
    window = _ExactActivationPrefetch()
    reserved = False
    owned = None
    live_windows: list = []
    from .staged_tier_policy import policy_is_active
    strict = policy_is_active()
    prechecks = dict(expected_session=expected_session,
                     session_for_reference=session_for_reference)
    local_paths = dict(local_paths or {})
    if any(ref not in references for ref in local_paths):
        raise ValueError("a local exact entry is not in the window it is read for")
    pool = _exact_read_pool(exact_read_threads())

    def read_local(ref):
        """The owner's own copy on this box: the same fences, on that file."""
        path, prefetched_stat, signature = _exact_entry_prechecks(
            ref, path=local_paths[ref], **prechecks)
        local = _dataclass_replace(ref, path=str(path))
        with owned.lend() as buffer:
            window._tensors[ref] = _read_exact_entry(
                local, path=path, signature=signature, source=path,
                source_before=prefetched_stat, lease_fd=None, owned=buffer,
                release_file_pages=release_file_pages)

    def read_single(ref, lease_resolver=None):
        """The single-entry read: its own window, released after verifying."""
        path, prefetched_stat, signature = _exact_entry_prechecks(ref, **prechecks)
        source, source_before = path, prefetched_stat
        lease_window = lease_fd = None
        if strict:
            lease_window, lease_key, _staged, lease_resolver = (
                _acquire_bulk_window(path, ref.sha256, resolver=lease_resolver))
            live_windows.append(lease_window)
            try:
                lease_fd, _serving, tier = _enter_and_open_window(
                    lease_resolver, lease_window, lease_key, path)
            except BaseException:
                # ``_enter_and_open_window`` already exited the window on
                # every failure it raises, so leaving it in the live list
                # makes the cleanup below exit it a SECOND time -- and a
                # released manager refuses re-exit, which replaces the
                # real refusal with "LeaseWindow re-exit is refused" and
                # hides why the read failed.
                live_windows.remove(lease_window)
                raise
            source = Path(lease_window.stage_path(lease_key) or path)
            source_before = os.fstat(lease_fd)
            EXACT_LEASE_COUNTERS["entries_single"] += 1
        else:
            # The declared file itself: pool bytes, counted on the resolver
            # this entry would be staged through, when one is bound.
            tier = None
            lease_resolver = _declared_entry_resolver(resolver, ref)
        with owned.lend() as buffer:
            window._tensors[ref] = _read_exact_entry(
                ref, path=path, signature=signature, source=source,
                source_before=source_before, lease_fd=lease_fd, owned=buffer,
                release_file_pages=release_file_pages, durable=durable,
                source_offset=0 if lease_window is None else _staged.get('object_offset', 0))
        _record_served_bytes(lease_resolver, path, tier, ref.file_bytes)
        if lease_window is not None:
            # Entry verified: descriptor closed, exact ref released
            # before the next entry acquires.
            lease_window.__exit__(None, None, None)
            live_windows.remove(lease_window)

    def read_leased(entry_resolver, assignments, ref, path, signature):
        """One entry of a group, opened and read under the group's pin."""
        from .staged_lease import LeaseRefused
        lease_window, key = assignments[ref]
        try:
            lease_fd, serving = lease_window.open(key)
        except LeaseRefused as refusal:
            entry_resolver.record_fallback(path, str(refusal))
            raise
        tier = "stage"
        entry_resolver.record_serving_tier(
            path, tier,
            pin_id=str(serving.get("pin_id") or ""),
            range_ref=str(serving.get("range_ref") or ""))
        try:
            with owned.lend() as buffer:
                window._tensors[ref] = _read_exact_entry(
                    ref, path=path, signature=signature,
                    source=Path(lease_window.stage_path(key) or path),
                    source_before=os.fstat(lease_fd), lease_fd=lease_fd,
                    owned=buffer, release_file_pages=release_file_pages, durable=durable,
                    source_offset=lease_window.entries[key].get('object_offset', 0))
                lease_window.check_fd(lease_fd)
        finally:
            lease_window.close_fd(lease_fd)
        _record_served_bytes(entry_resolver, path, tier, ref.file_bytes)

    def read_group(entry_resolver, members):
        """One material namespace's entries under shared lease windows.

        The fences before the pin, and the entries under it, run on the
        exact-read pool; the pin is entered and released here, on the
        calling thread, and only after every entry's read has returned.
        """
        checked = _run_in_order(pool, [partial(_exact_entry_prechecks, ref, **prechecks)
                                       for ref, _ in members])
        assignments = (enter_group_lease(entry_resolver, members, live_windows)
                       if len(members) > 1 else None)
        if assignments is None:
            for ref, _staged in members:
                read_single(ref, entry_resolver)
            return
        _run_in_order(pool, [
            partial(read_leased, entry_resolver, assignments, ref, path, signature)
            for (ref, _staged), (path, _prefetched_stat, signature) in zip(members, checked)])
        # Every entry verified: each window closes its descriptors (already
        # closed) and releases its one ref.
        for lease_window in {id(w): w for w, _key in assignments.values()}.values():
            lease_window.__exit__(None, None, None)
            live_windows.remove(lease_window)

    try:
        if residency_check is not None:
            residency_check(nbytes)
            reserved = True
        # Each entry is hashed as it fills this buffer and deserialized from
        # it, so it is read once instead of once to hash and once to load. The
        # buffer holds one entry, not the window; a caller that owns an
        # EntryReadScratch keeps it across windows.
        owned = EntryReadScratch() if scratch is None else scratch
        _run_in_order(pool, [partial(read_local, ref)
                             for ref in references if ref in local_paths])
        staged = tuple(ref for ref in references if ref not in local_paths)
        if strict:
            for entry_resolver, members in _strict_lease_groups(
                    staged, resolver):
                read_group(entry_resolver, members)
        else:
            _run_in_order(pool, [partial(read_single, ref) for ref in staged])
        if scratch is None:
            owned.release()
        window.active = True
        yield window
    finally:
        window.active = False
        window._tensors.clear()
        owned = None
        while live_windows:
            # Error paths must not strand pins: close descriptors and
            # release exact refs, first failure raised last.
            live_windows.pop().__exit__(None, None, None)
        if reserved:
            residency_check(-nbytes)


def calibration_data_hash(calibration_data) -> str:
    """Stable content hash used to seed shared row subsampling."""
    h = hashlib.blake2b(digest_size=16)
    if isinstance(calibration_data, torch.Tensor):
        _tensor_hash_update(h, calibration_data)
        return h.hexdigest()
    if isinstance(calibration_data, Mapping):
        for key in sorted(calibration_data):
            h.update(str(key).encode())
            value = calibration_data[key]
            if isinstance(value, torch.Tensor):
                _tensor_hash_update(h, value)
            else:
                h.update(repr(value).encode())
        return h.hexdigest()
    for sample in calibration_data:
        if isinstance(sample, torch.Tensor):
            _tensor_hash_update(h, sample)
        elif isinstance(sample, Mapping):
            for key in sorted(sample):
                h.update(str(key).encode())
                value = sample[key]
                if isinstance(value, torch.Tensor):
                    _tensor_hash_update(h, value)
                else:
                    h.update(repr(value).encode())
        else:
            h.update(repr(sample).encode())
    return h.hexdigest()


def _seed_from(cal_hash: str, group_key: str) -> int:
    digest = hashlib.blake2b(
        f"{cal_hash}:{group_key}".encode(),
        digest_size=8,
    ).digest()
    return int.from_bytes(digest, "little") & ((1 << 63) - 1)


def fused_subsample_group(name: str, profile=None) -> str:
    """Return the deterministic row-subsample group for a recipe name."""
    if profile is not None:
        try:
            group = profile.fused_sibling_group(name)
            if group is not None:
                return str(group)
        except Exception:
            pass
    bare = name[:-7] if name.endswith(".weight") else name
    parent, _, leaf = bare.rpartition(".")
    if leaf in {"q_proj", "k_proj", "v_proj"}:
        return f"{parent.rsplit('.', 1)[0]}.qkv"
    if leaf in {"gate_proj", "up_proj"}:
        return f"{parent.rsplit('.', 1)[0]}.gate_up"
    if leaf in {"in_proj_qkv", "in_proj_z"}:
        return f"{parent.rsplit('.', 1)[0]}.in_proj_qkvz"
    if leaf in {"in_proj_a", "in_proj_b"}:
        return f"{parent.rsplit('.', 1)[0]}.in_proj_ab"
    return bare


class SharedRowSubsampler:
    """Deterministic, sibling-coherent row sampling for activation capture.

    Fused siblings (q/k/v, gate/up) must snapshot the SAME rows so their
    caches stay row-aligned for joint solvers.  ``batch_priorities``
    returns the per-row random reservoir priorities for one capture
    batch, keyed by the fused-sibling *group* and the batch index —
    every sibling observing the same batch therefore draws identical
    priorities, and the reservoir's keep/replace decisions match
    row-for-row across the whole calibration stream (the cross-batch
    analogue of the historical shared per-call ``randperm``).

    Seeding follows the existing convention: ``_seed_from(cal_hash, key)``
    so a fixed calibration set reproduces the same sample run-to-run."""

    def __init__(self, input_rows: int, cal_hash: str, profile=None):
        self.input_rows = int(input_rows)
        self.cal_hash = cal_hash
        self.profile = profile

    def batch_priorities(
        self,
        name: str,
        batch_index: int,
        n_rows: int,
    ) -> torch.Tensor:
        """Random priorities for the ``batch_index``-th capture of ``name``.

        Regenerated deterministically per (group, batch) instead of cached:
        zero retained state, and siblings that consume the same batch at
        different times still agree exactly."""
        group = fused_subsample_group(name, self.profile)
        g = torch.Generator(device="cpu")
        g.manual_seed(
            _seed_from(self.cal_hash, f"{group}#batch{int(batch_index)}")
        )
        return torch.rand(int(n_rows), generator=g, dtype=torch.float32)


@dataclass
class _ParamPlan:
    name: str
    attr: str
    spec: fr.FormatSpec


@dataclass
class _ModulePlan:
    module: nn.Module
    params: list[_ParamPlan] = field(default_factory=list)
    active_originals: list[tuple[torch.nn.Parameter, torch.Tensor]] = field(
        default_factory=list
    )
    act_spec: fr.FormatSpec | None = None
    act_conflict: bool = False

    @property
    def cache_names(self) -> list[str]:
        return [p.name for p in self.params]


def _module_input_member_name(plan: _ModulePlan, x: torch.Tensor) -> str | None:
    """Pick the plan member whose calibrated scale describes ``x``.

    Dense Linears have one ``weight`` param — trivially it. A packed-MoE
    experts module carries one plan with SEVERAL per-projection params
    (``gate_up_proj`` + ``down_proj``); their calibrated ``max_abs`` were
    measured on DIFFERENT tensors (module input vs routed post-SwiGLU
    intermediates), and this hook only ever sees the module input, so the
    clip scale must come from the projection that consumes it. Select
    structurally: the param whose in-dim (last weight axis, [E, out, in])
    equals ``x``'s feature dim. Falling back to ``params[0]`` (the old
    behavior) made the clip depend on assignment-dict ordering.
    """
    member_name = next(
        (p.name for p in plan.params if p.attr == "weight"), None)
    if member_name is not None or not plan.params:
        return member_name
    in_dim = int(x.size(-1))
    matches = []
    for p in plan.params:
        tensor = getattr(plan.module, p.attr, None)
        shape = getattr(tensor, "shape", None)
        if shape is not None and len(shape) >= 1 and int(shape[-1]) == in_dim:
            matches.append(p)
    if not matches:
        return plan.params[0].name
    if len(matches) > 1:
        # Degenerate square case (intermediate == hidden): the shape test
        # cannot separate the projections, so break the tie by role — the
        # down projection (down_proj / w2) consumes the internal
        # intermediate, never the module input.
        non_down = [
            p for p in matches
            if p.attr.rsplit(".", 1)[-1] not in ("down_proj", "w2")
        ]
        if non_down:
            return non_down[0].name
    return matches[0].name


def build_quantizable_map(
    model: nn.Module,
    profile=None,
) -> dict[str, tuple[nn.Module, str]]:
    """Map recipe/probe names to live module parameters."""
    out: dict[str, tuple[nn.Module, str]] = {}
    for full_name, mod, attr in iter_quantizable_tensors(model, profile):
        names = {full_name}
        if full_name.endswith(".weight"):
            names.add(full_name[:-7])
        if profile is not None:
            qname = (
                full_name[:-7]
                if attr == "weight" and full_name.endswith(".weight")
                else full_name
            )
            try:
                recipe_name = profile.live_to_recipe_name(qname)
            except Exception:
                recipe_name = qname
            names.add(recipe_name)
            if attr == "weight":
                names.add(f"{recipe_name}.{attr}")
        for name in list(names):
            if name.startswith("model."):
                suffix = name[len("model."):]
                names.add(f"model.language_model.{suffix}")
        for name in names:
            out[name] = (mod, attr)
    return out


def _build_module_plans(
    model: nn.Module,
    assignment: Mapping[str, str],
    profile=None) -> tuple[list[_ModulePlan], list[str], list[dict]]:
    quant_map = build_quantizable_map(model, profile=profile)
    by_module: dict[int, _ModulePlan] = {}
    missing: list[str] = []
    for name, fmt in assignment.items():
        target = quant_map.get(name)
        if target is None:
            missing.append(name)
            continue
        mod, attr = target
        spec = fr.get_format(fmt)
        plan = by_module.setdefault(id(mod), _ModulePlan(module=mod))
        plan.params.append(_ParamPlan(name=name, attr=attr, spec=spec))

    skipped: list[dict] = []
    for plan in by_module.values():
        low_act = {
            p.spec.name: p.spec
            for p in plan.params
            if p.spec.act_quant_changes_input
        }
        if len(low_act) == 1:
            plan.act_spec = next(iter(low_act.values()))
        elif len(low_act) > 1:
            plan.act_conflict = True
            skipped.append(
                {
                    "module": type(plan.module).__name__,
                    "weights": sorted(plan.cache_names),
                    "formats": sorted(low_act),
                }
            )
    return list(by_module.values()), missing, skipped


def _first_tensor_location(args, kwargs):
    if args:
        for idx, value in enumerate(args):
            if isinstance(value, torch.Tensor):
                return "args", idx, value
    if kwargs:
        for key in ("hidden_states", "inputs_embeds", "input"):
            value = kwargs.get(key)
            if isinstance(value, torch.Tensor):
                return "kwargs", key, value
        for key, value in kwargs.items():
            if isinstance(value, torch.Tensor):
                return "kwargs", key, value
    return None, None, None


def _replace_tensor_input(args, kwargs, where, key, value):
    if where == "args":
        args_list = list(args)
        args_list[int(key)] = value
        return tuple(args_list), kwargs
    if where == "kwargs":
        kwargs = dict(kwargs or {})
        kwargs[key] = value
        return args, kwargs
    return args, kwargs


def _render_score_record_priced_scale(
    record: Mapping[str, object],
    *,
    key: str,
    where: str,
) -> tuple[str, float, float, str | None, object] | None:
    """``(qname, priced_G, max_abs, priced_policy)`` for a served-contract row.

    ``None`` for a row that carries no static G -- one scored under a dynamic
    quantizer (FP8/MX), or scored without activations.  Nothing about those
    rows depends on the input-global-scale policy, so nothing about them is
    invalidated by a change to it.

    A row that carries a G but no maximum to have derived it from is neither:
    it is an inconsistent record, and it fails closed here rather than being
    admitted as "nothing to check".
    """
    priced = record.get("input_global_scale")
    if priced is None:
        return None
    qname = str(record.get("qname") or key)
    max_abs = record.get("activation_max_abs")
    try:
        priced_value = float(priced)  # type: ignore[arg-type]
        max_abs_value = float(max_abs)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise RuntimeError(
            f"{where}: render score {key!r} records "
            f"input_global_scale={priced!r} with activation_max_abs="
            f"{max_abs!r}; refusing to reuse a cost whose static scale cannot "
            "be checked against the current policy"
        ) from None
    if (
        not math.isfinite(priced_value) or priced_value <= 0.0
        or not math.isfinite(max_abs_value) or max_abs_value <= 0.0
    ):
        raise RuntimeError(
            f"{where}: render score {key!r} records a non-positive static "
            f"activation scale (input_global_scale={priced!r}, "
            f"activation_max_abs={max_abs!r}); refusing to reuse it"
        )
    policy = record.get("input_global_scale_policy")
    return (
        qname,
        priced_value,
        max_abs_value,
        None if policy is None else str(policy),
        record.get("served_quantizer"),
    )


def _render_score_read_contract(record: Mapping[str, object]):
    """The contract a retained render score was priced through, or ``None``.

    A row's arithmetic is the CONTRACT's -- an explicit binding on the contract
    beats the process's -- so a reader that compared every retained cost against
    the process binding alone would refuse a row that was correctly stamped for
    a contract-bound build.  The record names its format, and the registry is
    the one owner of which contract that format carries, so the read resolves
    the same object the write priced through rather than a second expectation.

    ``None`` covers a legacy static-G record with no format name or a resolved
    format with no static contract. A named format that cannot resolve, or a
    contract that cannot be read, refuses rather than falling back to the
    process binding.
    """
    fmt = record.get("format")
    if not isinstance(fmt, str) or not fmt:
        # The one narrowed legacy case, and it is a property of the record's
        # shape rather than of a failed lookup: ``_render_score_record`` has
        # always stamped ``format``, so a static-G record without one was not
        # written by this writer.  It carries no format to resolve, so the
        # caller's process binding is the only expectation available.
        return None
    try:
        spec = fr.get_format(fr.canonical_format_name(fmt))
    except Exception as exc:
        # FAIL CLOSED.  A format this tree cannot resolve -- a missing package,
        # a corrupt registry row, a name whose render lane is gone -- is not
        # evidence that the row was priced under the process's arithmetic.
        # Reinterpreting a static-G cost under the global binding is exactly how
        # a model-priced cost would be admitted as registered-operator pricing.
        raise RuntimeError(
            f"render score record names format {fmt!r}, which this tree cannot "
            f"resolve ({type(exc).__name__}: {exc}); a static-G cost cannot be "
            "checked against the arithmetic that priced it, so it is refused "
            "rather than reinterpreted under another binding"
        ) from exc
    try:
        return getattr(spec, "static_activation_contract", None)
    except Exception as exc:
        raise RuntimeError(
            f"render score record names format {fmt!r} whose activation "
            f"contract cannot be read ({type(exc).__name__}: {exc}); refusing "
            "to reinterpret a static-G cost under another binding"
        ) from exc


def _check_resumed_render_score_policies(
    records: Mapping[str, Mapping[str, object]],
    *,
    policy: str,
    where: str,
) -> int:
    """Refuse retained activation-aware costs priced under another policy.

    The resume loop admits a shard as rendered by file presence and keeps its
    existing score by ``qname|FMT`` key, so without this a cache filled under
    ``PRISMAQUANT_NVFP4_INPUT_GSCALE_FP8_RANGE=0`` (G = 6/amax) silently
    contributes its old costs to a run that quantizes activations at
    ``448*6/amax`` -- the same weights, the same maximum, a different served
    A-side, and therefore a different cost (#227).

    The check is the recorded G against the G this policy derives from the
    SAME recorded maximum, so it holds for records written before the policy
    stamp existed as well as after; the stamp only lets the refusal name the
    two policies.  Returns how many rows carried a static G.
    """

    checked = 0
    for key in sorted(records):
        record = records[key]
        if not isinstance(record, Mapping):
            continue
        priced = _render_score_record_priced_scale(
            record, key=key, where=where)
        if priced is None:
            continue
        qname, priced_value, max_abs_value, priced_policy, priced_quantizer = priced
        checked += 1
        # The second axis of the same question: the cost must have been priced
        # by the arithmetic this run is bound to.  Weight-only and dynamically
        # scored rows never reach here (``priced is None`` above), which is what
        # keeps their caches reusable.
        require_matching_served_quantizer(
            priced_quantizer, qname=qname, consumer=where,
            contract=_render_score_read_contract(record))
        require_matching_input_global_scale(
            priced_value,
            input_global_scale_from_max_abs(max_abs_value, policy=policy),
            qname=qname,
            consumer=where,
            priced_policy=priced_policy,
            applied_policy=policy,
        )
    return checked


def production_cache_priced_input_global_scales(
    cache, *, profile=None, where: str = "ProductionWeightCache",
) -> dict[str, float]:
    """The static G each unit's retained render score was priced at.

    The measurement side of #227: an assignment-KL hook derives its own G from
    the cache's calibrated maximum and the CURRENT policy, and must compare it
    against the G the cost it is measuring against was priced at.  Read from
    the cache's own ``render_scores`` provenance, never from the environment.

    Rows without a static G (dynamic quantizers) contribute nothing.  Two rows
    for one unit disagreeing is the very defect this guards -- G is a function
    of the unit's maximum and one policy -- so it refuses by name rather than
    picking one.
    """
    metadata = cache.metadata if isinstance(
        getattr(cache, "metadata", None), Mapping) else {}
    section = metadata.get("render_scores")
    records = section.get("records") if isinstance(section, Mapping) else None
    if not isinstance(records, Mapping):
        return {}
    priced_scales: dict[str, float] = {}
    for key in sorted(records):
        record = records[key]
        if not isinstance(record, Mapping):
            continue
        priced = _render_score_record_priced_scale(
            record, key=str(key), where=where)
        if priced is None:
            continue
        qname, priced_value, _max_abs, _policy, priced_quantizer = priced
        qname = recipe_owner_name(qname, profile)
        # The measurement side of the same refusal: a KL hook about to measure
        # against these costs reads them through here, so the arithmetic check
        # belongs on this path too, not only on resume.
        require_matching_served_quantizer(
            priced_quantizer, qname=qname, consumer=where,
            contract=_render_score_read_contract(record))
        previous = priced_scales.get(qname)
        if previous is not None and previous != priced_value:
            raise RuntimeError(
                f"{where}: {qname!r} has render scores priced at two static "
                f"activation scales ({previous!r} and {priced_value!r}); the "
                "cache mixes input-global-scale policies and cannot be "
                "measured against"
            )
        priced_scales[qname] = priced_value
    return priced_scales


class PerturbedActivationCache:
    def __init__(
        self,
        model: nn.Module,
        assignment: Mapping[str, str],
        cache_dir: str | Path,
        *,
        input_rows: int = 256,
        cal_hash: str,
        profile=None,
        production_weight_cache=None,
        include_activation_quant: bool = True,
        capture_inputs: bool = True,
    ):
        self.model = model
        self.cache_dir = Path(cache_dir)
        self.input_rows = int(input_rows)
        self.include_activation_quant = bool(include_activation_quant)
        self.capture_inputs = bool(capture_inputs)
        self.subsampler = SharedRowSubsampler(input_rows, cal_hash, profile)
        self.plans, self.missing, self.skipped = _build_module_plans(
            model, assignment, profile=profile
        )
        self._production_weight_cache = production_weight_cache
        # MED-3: per-Linear calibrated max(|activations|), unified across
        # fused-sibling groups.  Used by the activation-quant hook to
        # clamp activations to ±max_abs before per-group RTN, matching
        # the export's act-clip behavior.  See production_weight_cache.py
        # for the convention note (we store max_abs directly; the export's
        # vLLM-facing metadata is derived via
        # native_render_codec.nvfp4_input_global_scale_from_max_abs).
        self._activation_scales = ({} if production_weight_cache is None
                                   else production_weight_cache.recipe_activation_max_abs(profile))
        # #227: the maximum above says what the unit's activations reach; it
        # does NOT say which input-global-scale policy the cache's costs were
        # priced under, and the same maximum prices G=6/amax or G=448*6/amax.
        # The cache's own render-score provenance does say, so carry the G each
        # unit was priced at and let the hook refuse by name when the G it
        # would apply is a different one.
        self._priced_input_global_scales: dict[str, float] = {}
        if production_weight_cache is not None:
            self._priced_input_global_scales = (
                production_cache_priced_input_global_scales(
                    production_weight_cache,
                    profile=profile,
                    where="assignment-KL hooks",
                )
            )
        # Bounded uniform row reservoirs (M8): per name, at most
        # `input_rows` CPU rows + their float32 priorities, plus a batch
        # counter that keys the shared per-batch priorities.
        self._snap_rows: dict[str, torch.Tensor] = {}
        self._snap_priorities: dict[str, torch.Tensor] = {}
        self._snap_batches: dict[str, int] = defaultdict(int)
        self.max_abs: dict[str, float] = {}
        self._handles = []
        self._frozen_weight_cache: OrderedDict[
            tuple[int, str], torch.Tensor
        ] | None = None
        self._frozen_weight_format_cache: OrderedDict[
            tuple[str, str, int, str, str], torch.Tensor
        ] = (
            _SHARED_FROZEN_WEIGHT_FORMAT_CACHE
            if _env_truthy("PRISMAQUANT_SHARED_WEIGHT_FORMAT_CACHE")
            else OrderedDict()
        )
        self._fused_forward_originals: list[tuple[nn.Module, object]] = []
        self._fused_nvfp4_weight_cache: OrderedDict[
            tuple[str, str, str, int],
            tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        ] = OrderedDict()
        self._materialized_frozen_weight_depth = 0
        self._frozen_weight_cache_evictions = 0
        self._frozen_weight_cache_eviction_reported = False
        register_budget_evictor(self)

    @property
    def installed(self) -> bool:
        return bool(self._handles)

    def install(self) -> None:
        for plan in self.plans:
            if self._try_install_nvfp4_fused_forward(plan):
                continue
            self._install_two_term_linear(plan)
            self._install_packed_expert_activation_quant(plan)
            self._handles.append(
                plan.module.register_forward_pre_hook(
                    self._make_pre_hook(plan),
                    with_kwargs=True,
                )
            )
            self._handles.append(
                plan.module.register_forward_hook(
                    self._make_post_hook(plan),
                    with_kwargs=True, always_call=True)
            )

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        for module, original_forward in reversed(self._fused_forward_originals):
            module.forward = original_forward
        self._fused_forward_originals.clear()
        for plan in self.plans:
            self._restore_plan(plan)

    def _find_param_plan(self, name: str) -> tuple[_ModulePlan, _ParamPlan]:
        for plan in self.plans:
            for param_plan in plan.params:
                if param_plan.name == name:
                    return plan, param_plan
        raise KeyError(f"no quantized parameter named {name!r}")

    def _quantized_weight_for(
        self,
        plan: _ModulePlan,
        param_plan: _ParamPlan,
        spec: fr.FormatSpec,
    ) -> torch.Tensor | None:
        param = getattr(plan.module, param_plan.attr)
        if not isinstance(param, torch.nn.Parameter) or param.is_meta:
            return None
        fmt = fr.canonical_format_name(spec.name)
        # Include production-cache identity in the key so a SHARED
        # frozen_weight_format_cache that's seen multiple instances
        # (with/without production cache, or different production
        # caches) doesn't return stale entries.  Same-instance reuse
        # across polish trials still hits because id() is stable.
        prod_id = (
            id(self._production_weight_cache)
            if self._production_weight_cache is not None else 0
        )
        cache_key = (
            param_plan.name,
            fmt,
            int(param.data_ptr()),
            str(param.device),
            str(param.dtype),
            prod_id,
        )
        q = self._frozen_weight_format_cache.get(cache_key)
        if q is None:
            enforce_gpu_memory_budget(
                [self],
                device=param.device if param.device.type == "cuda" else None,
                reason="frozen weight cache fill",
            )
            production = (
                self._production_weight_cache.get(
                    param_plan.name, fmt, expected_shape=param.shape,
                )
                if self._production_weight_cache is not None
                else None
            )
            if production is not None:
                q = production.to(
                    device=param.device,
                    dtype=param.dtype,
                ).contiguous()
            else:
                if (
                    self._production_weight_cache is not None
                    and fmt != "BF16"
                    and _env_truthy(
                        "PRISMAQUANT_STRICT_PRODUCTION_CACHE",
                        default=True,
                    )
                ):
                    raise RuntimeError(
                        f"production_weight_cache miss for "
                        f"({param_plan.name!r}, {fmt!r}); set "
                        f"PRISMAQUANT_STRICT_PRODUCTION_CACHE=0 to fall back "
                        f"to RTN, or rebuild the cache to cover this Linear."
                    )
                if fr.requires_production_render(fmt):
                    raise RuntimeError(
                        f"production_weight_cache is required for "
                        f"{fr.format_owner_label(fmt)} "
                        f"({param_plan.name!r}, {fmt!r}); the registry "
                        "render is a weights-only reconstruction, not the "
                        "decoded wire and not the H-aware encode that ships"
                    )
                original = param.data.detach().clone()
                q = spec.quantize_dequantize(original).to(
                    device=param.device,
                    dtype=param.dtype).contiguous()
            # cache_key now includes production-cache identity, so we
            # can safely populate the shared cache regardless of
            # production-active state.  Different production caches
            # (or no cache) get distinct keys; no cross-contamination.
            if self._frozen_weight_cache_max_entries() > 0:
                self._frozen_weight_format_cache[cache_key] = q
                self._evict_frozen_weight_format_cache_to_limit()
            enforce_gpu_memory_budget(
                [self],
                device=param.device if param.device.type == "cuda" else None,
                reason="frozen weight cache fill")
        else:
            self._frozen_weight_format_cache.move_to_end(cache_key)
        return q

    def build_frozen_weight_cache(self) -> dict[tuple[int, str], torch.Tensor]:
        cache: OrderedDict[tuple[int, str], torch.Tensor] = OrderedDict()
        for plan in self.plans:
            seen_attrs: set[str] = set()
            for param_plan in plan.params:
                if param_plan.attr in seen_attrs:
                    continue
                seen_attrs.add(param_plan.attr)
                q = self._quantized_weight_for(plan, param_plan, param_plan.spec)
                if q is None:
                    continue
                cache[(id(plan.module), param_plan.attr)] = q
        self._frozen_weight_cache = cache
        return cache

    @contextmanager
    def frozen_weight_cache(self) -> Iterator["PerturbedActivationCache"]:
        previous = self._frozen_weight_cache
        self.build_frozen_weight_cache()
        try:
            yield self
        finally:
            self._frozen_weight_cache = previous
            self._emit_frozen_weight_cache_evictions()

    @contextmanager
    def materialized_frozen_weights(self) -> Iterator["PerturbedActivationCache"]:
        """Apply the active frozen weights to modules for whole-forward reuse."""
        if self._frozen_weight_cache is None:
            raise RuntimeError("frozen weight cache is not active")
        if self._materialized_frozen_weight_depth > 0:
            self._materialized_frozen_weight_depth += 1
            try:
                yield self
            finally:
                self._materialized_frozen_weight_depth -= 1
            return

        originals: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
        seen_keys: set[tuple[int, str]] = set()
        self._materialized_frozen_weight_depth = 1
        try:
            for plan in self.plans:
                for param_plan in plan.params:
                    cache_key = (id(plan.module), param_plan.attr)
                    if cache_key in seen_keys:
                        continue
                    seen_keys.add(cache_key)
                    param = getattr(plan.module, param_plan.attr)
                    if not isinstance(param, torch.nn.Parameter) or param.is_meta:
                        continue
                    q = self._frozen_weight_cache.get(cache_key)
                    if q is None:
                        continue
                    self._frozen_weight_cache.move_to_end(cache_key)
                    originals.append((param, param.data.detach().clone()))
                    param.data.copy_(q.to(device=param.device, dtype=param.dtype))
            yield self
        finally:
            for param, original in reversed(originals):
                param.data.copy_(original.to(device=param.device, dtype=param.dtype))
            self._materialized_frozen_weight_depth = 0

    def set_frozen_weight_format(self, name: str, fmt: str) -> None:
        if self._frozen_weight_cache is None:
            raise RuntimeError("frozen weight cache is not active")
        plan, param_plan = self._find_param_plan(name)
        spec = fr.get_format(fmt)
        q = self._quantized_weight_for(plan, param_plan, spec)
        if q is None:
            return
        self._frozen_weight_cache[(id(plan.module), param_plan.attr)] = q
        self._frozen_weight_cache.move_to_end((id(plan.module), param_plan.attr))
        param_plan.spec = spec

    @contextmanager
    def temporary_frozen_weight_format(
        self,
        name: str,
        fmt: str,
    ) -> Iterator["PerturbedActivationCache"]:
        with self.override({name: fmt}):
            yield self

    @contextmanager
    def override(
        self,
        assignment_delta: Mapping[str, str],
    ) -> Iterator["PerturbedActivationCache"]:
        if self._frozen_weight_cache is None:
            raise RuntimeError("frozen weight cache is not active")
        previous: list[
            tuple[tuple[int, str], torch.Tensor | None, _ParamPlan, fr.FormatSpec]
        ] = []
        for name, fmt in assignment_delta.items():
            plan, param_plan = self._find_param_plan(name)
            cache_key = (id(plan.module), param_plan.attr)
            previous.append(
                (
                    cache_key,
                    self._frozen_weight_cache.get(cache_key),
                    param_plan,
                    param_plan.spec,
                )
            )
            self.set_frozen_weight_format(name, fmt)
        try:
            yield self
        finally:
            for cache_key, previous_q, param_plan, previous_spec in reversed(previous):
                if previous_q is None:
                    self._frozen_weight_cache.pop(cache_key, None)
                else:
                    self._frozen_weight_cache[cache_key] = previous_q
                    self._frozen_weight_cache.move_to_end(cache_key)
                param_plan.spec = previous_spec

    def _capture(self, plan: _ModulePlan, x: torch.Tensor) -> None:
        if not self.capture_inputs:
            return
        flat = x.detach().reshape(-1, x.size(-1))
        for name in plan.cache_names:
            mx = float(flat.abs().max().item())
            if mx > self.max_abs.get(name, 0.0):
                self.max_abs[name] = mx
            if self.input_rows <= 0:
                continue
            self._reservoir_update(name, flat)

    def _reservoir_update(self, name: str, flat: torch.Tensor) -> None:
        """Fold one capture batch into ``name``'s bounded uniform reservoir.

        M8 fix: the old path kept the FIRST ``input_rows`` rows of the
        calibration stream (``need = input_rows - rows_got``; all later
        batches skipped), so with default sizes the entire perturbed-X
        second moment came from calibration document #1.  This is the
        same priority-reservoir scheme as
        ``activation_sampling.update_priority_reservoir`` — uniform
        without replacement over ALL rows seen, storage bounded at
        ``input_rows`` — with two deltas that matter here:

          * priorities come from ``SharedRowSubsampler.batch_priorities``
            (keyed by fused-sibling group + batch index), so gate/up and
            q/k/v siblings keep IDENTICAL row sets across the whole
            stream, not just within one call;
          * only surviving rows are copied device→CPU
            (``update_priority_reservoir`` concatenates the full incoming
            batch onto the CPU reservoir first, which would move every
            calibration activation over the bus per module per batch).
        """
        limit = self.input_rows
        batch_index = self._snap_batches[name]
        self._snap_batches[name] = batch_index + 1
        new_pri = self.subsampler.batch_priorities(
            name, batch_index, int(flat.size(0))
        )
        cur_rows = self._snap_rows.get(name)
        cur_pri = self._snap_priorities.get(name)
        n_cur = 0 if cur_rows is None else int(cur_rows.size(0))
        merged_pri = (
            new_pri if n_cur == 0 else torch.cat([cur_pri, new_pri], dim=0)
        )
        if int(merged_pri.numel()) <= limit:
            incoming = flat.to("cpu")
            if incoming is flat:
                # `.to("cpu")` is a no-op for CPU inputs; clone so the
                # reservoir never aliases live activation storage.
                incoming = incoming.clone()
            self._snap_rows[name] = (
                incoming
                if cur_rows is None
                else torch.cat([cur_rows, incoming], dim=0)
            )
            self._snap_priorities[name] = merged_pri
            return
        keep = torch.topk(merged_pri, k=limit, largest=True, sorted=False).indices
        # Ascending order keeps retained rows in stream order and makes
        # the old-rows/new-rows concatenation below line up with the
        # reordered priorities (old indices < n_cur <= new indices).
        keep = torch.sort(keep).values
        keep_old = keep[keep < n_cur]
        keep_new = keep[keep >= n_cur] - n_cur
        parts: list[torch.Tensor] = []
        if keep_old.numel():
            parts.append(cur_rows.index_select(0, keep_old))
        if keep_new.numel():
            parts.append(
                flat.index_select(0, keep_new.to(flat.device)).to("cpu")
            )
        self._snap_rows[name] = (
            parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
        )
        self._snap_priorities[name] = merged_pri.index_select(0, keep)

    def _apply_weight_quant(self, plan: _ModulePlan) -> None:
        plan.active_originals.clear()
        if self._materialized_frozen_weight_depth > 0:
            return
        if _env_truthy("PRISMAQUANT_EXTERNAL_WEIGHT_MANAGEMENT", default=False):
            # Caller (e.g. WeightSession) has installed the desired weights
            # directly on model.params; we just observe + activation-
            # quantize, no clone/restore.  Saves ~50 MB clone per module
            # on the hot path and lets polish on big models avoid the
            # cumulative-clone OOM.
            return
        seen_attrs: set[str] = set()
        for param_plan in plan.params:
            if param_plan.attr in seen_attrs:
                continue
            seen_attrs.add(param_plan.attr)
            param = getattr(plan.module, param_plan.attr)
            if not isinstance(param, torch.nn.Parameter) or param.is_meta:
                continue
            original = param.data.detach().clone()
            q = None
            if self._frozen_weight_cache is not None:
                cache_key = (id(plan.module), param_plan.attr)
                q = self._frozen_weight_cache.get(cache_key)
                if q is not None:
                    self._frozen_weight_cache.move_to_end(cache_key)
            if q is None and _env_truthy("PRISMAQUANT_SHARED_WEIGHT_FORMAT_CACHE"):
                q = self._quantized_weight_for(plan, param_plan, param_plan.spec)
            if q is None and self._production_weight_cache is not None:
                fmt_canon = fr.canonical_format_name(param_plan.spec.name)
                production = self._production_weight_cache.get(
                    param_plan.name, fmt_canon, expected_shape=param.shape,
                )
                if production is not None:
                    q = production.to(
                        device=param.device, dtype=param.dtype,
                    ).contiguous()
                elif (
                    fmt_canon != "BF16"
                    and _env_truthy(
                        "PRISMAQUANT_STRICT_PRODUCTION_CACHE",
                        default=True,
                )
                ):
                    raise RuntimeError(
                        f"production_weight_cache miss for "
                        f"({param_plan.name!r}, {fmt_canon!r}); set "
                        f"PRISMAQUANT_STRICT_PRODUCTION_CACHE=0 to allow "
                        f"RTN fallback."
                    )
            if q is None:
                fmt_canon = fr.canonical_format_name(param_plan.spec.name)
                if fr.requires_production_render(fmt_canon):
                    raise RuntimeError(
                        f"production_weight_cache is required for "
                        f"{fr.format_owner_label(fmt_canon)} "
                        f"({param_plan.name!r}, {fmt_canon!r}); the registry "
                        "render is a weights-only reconstruction, not the "
                        "decoded wire and not the H-aware encode that ships"
                    )
                q = param_plan.spec.quantize_dequantize(original)
            if q is None:
                continue
            param.data.copy_(q.to(device=param.device, dtype=param.dtype))
            plan.active_originals.append((param, original))

    def _active_activation_spec(self, plan: _ModulePlan) -> fr.FormatSpec | None:
        if not self.include_activation_quant:
            return None
        low_act = {
            p.spec.name: p.spec
            for p in plan.params
            if p.spec.act_quant_changes_input
        }
        if len(low_act) == 1:
            return next(iter(low_act.values()))
        return None

    def _served_measurement_units(self) -> list[tuple[str, object]]:
        """``(name, contract)`` for every member the hook prices as served.

        One enumeration for both preflights below, so "which units does this
        cache measure as served, and under whose contract" cannot be answered
        two ways.  The contract travels with the name because the G rule is
        the SPEC's, never a name comparison (#205).
        """
        if not self.include_activation_quant:
            return []
        units: list[tuple[str, object]] = []
        for plan in self.plans:
            members = self._packed_act_plan(plan)
            if members is None:
                act_spec = self._active_activation_spec(plan)
                contract = getattr(act_spec, "static_activation_contract", None)
                if contract is None or not contract.measured_as_served:
                    continue
                # The name the hook looks the scale up under: the dense
                # ``weight`` member (``_module_input_member_name``), else
                # every member -- without an input tensor the structural
                # tie-break cannot run, and refusing one name too many is
                # the safe side.
                weight = next(
                    (p.name for p in plan.params if p.attr == "weight"), None)
                names = [weight] if weight is not None else plan.cache_names
                units.extend((name, contract) for name in names)
            else:
                units.extend(
                    (m.name, m.spec.static_activation_contract)
                    for m in members
                    if getattr(m.spec.static_activation_contract,
                               "measured_as_served", False)
                )
        return units

    def served_activation_scale_gaps(self) -> list[str]:
        """Names this cache would have to REFUSE in the hook, listed up front.

        A member whose spec is measured under the served static-scale
        contract (``FormatSpec.static_activation_contract.measured_as_served``,
        a Tessera W4A4 rung) needs its calibrated maximum in this cache's
        scale identity (``activation_max_abs`` from the production cache);
        ``_activation_qdq`` refuses it by name otherwise.  Consumers that
        measure (``kl_measurement.measure_assignment_kl``) ask this before the
        first forward so the refusal names every unit at once instead of the
        first hook the model happens to reach.  Capture-only builders, which
        run before any maximum exists, are not asked.
        """
        gaps: set[str] = set()
        for name, _contract in self._served_measurement_units():
            value = _activation_max_abs_lookup(self._activation_scales, name)
            if value is None or float(value) <= 0.0:
                gaps.add(name)
        return sorted(gaps)

    def served_activation_policy_conflicts(self) -> list[str]:
        """Names whose cached cost was priced at a different static G (#227).

        The sibling of :meth:`served_activation_scale_gaps`: that one asks
        whether a unit HAS a calibrated maximum, which stays true across a
        change of input-global-scale policy; this one asks whether the G that
        maximum now derives is the G the unit's retained render score was
        priced at.  Asked before the first forward for the same reason -- the
        refusal names every affected unit rather than the first one the model
        reaches -- and answered from the cache's own score provenance, never
        from the environment.
        """
        conflicts: set[str] = set()
        if not self._priced_input_global_scales:
            return []
        for name, contract in self._served_measurement_units():
            priced = _activation_max_abs_lookup(
                self._priced_input_global_scales, name)
            max_abs = _activation_max_abs_lookup(self._activation_scales, name)
            if priced is None or max_abs is None or float(max_abs) <= 0.0:
                continue
            applied = contract.input_global_scale_from_max_abs(float(max_abs))
            if float(priced) != float(applied):
                conflicts.add(name)
        return sorted(conflicts)

    def _nvfp4_fused_param_plan(self, plan: _ModulePlan) -> _ParamPlan | None:
        if not _env_truthy("PRISMAQUANT_FUSED_KERNEL_NVFP4"):
            return None
        # When a production cache is active, the fused fast path's
        # `nvfp4_pack_weight` re-computes per-group scales locally and
        # ignores the cache's joint NVFP4 sibling globals — so the
        # packed FP4 codes diverge from what the export would produce.
        # Refuse to use the fast path in that mode unless the user
        # explicitly opts in via PRISMAQUANT_FUSED_KERNEL_OVER_PROD_CACHE.
        if (
            self._production_weight_cache is not None
            and not _env_truthy("PRISMAQUANT_FUSED_KERNEL_OVER_PROD_CACHE")
        ):
            return None
        if type(plan.module) is not nn.Linear or len(plan.params) != 1:
            return None
        param_plan = plan.params[0]
        if param_plan.attr != "weight":
            return None
        if fr.canonical_format_name(param_plan.spec.name) != "NVFP4":
            return None
        act_spec = self._active_activation_spec(plan)
        if act_spec is None or fr.canonical_format_name(act_spec.name) != "NVFP4":
            return None
        return param_plan

    def _try_install_nvfp4_fused_forward(self, plan: _ModulePlan) -> bool:
        param_plan = self._nvfp4_fused_param_plan(plan)
        if param_plan is None:
            return False
        try:
            from prismaquant.kernels.nvfp4_fused import nvfp4_fused_aw_matmul  # noqa: F401
        except Exception:
            return False

        module = plan.module
        original_forward = module.forward

        def _forward(x, *args, **kwargs):
            if args or kwargs or not isinstance(x, torch.Tensor):
                return original_forward(x, *args, **kwargs)
            return self._nvfp4_fused_linear_forward(plan, param_plan, x)

        module.forward = _forward
        self._fused_forward_originals.append((module, original_forward))
        return True

    def _weight_for_reference_forward(
        self,
        plan: _ModulePlan,
        param_plan: _ParamPlan,
    ) -> torch.Tensor:
        param = getattr(plan.module, param_plan.attr)
        if not isinstance(param, torch.nn.Parameter) or param.is_meta:
            return param
        q = None
        if self._frozen_weight_cache is not None:
            cache_key = (id(plan.module), param_plan.attr)
            q = self._frozen_weight_cache.get(cache_key)
            if q is not None:
                self._frozen_weight_cache.move_to_end(cache_key)
        if q is None:
            q = self._quantized_weight_for(plan, param_plan, param_plan.spec)
        if q is None:
            return param
        return q.to(device=param.device, dtype=param.dtype)

    def _install_two_term_linear(self, plan: _ModulePlan) -> None:
        module = plan.module
        if not self.include_activation_quant or not isinstance(module, nn.Linear):
            return
        forward = module.forward
        subclass = type(module) is not nn.Linear
        if subclass:
            # Call the subclass implementation directly while functional_call
            # supplies FP32 parameters. The cache hooks run on the outer call.
            class LinearForward(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.linear = module

                def forward(self, *args, **kwargs):
                    return forward(*args, **kwargs)

            reference = LinearForward()

        def two_term_forward(*args, **kwargs):
            spec = self._active_activation_spec(plan)
            if getattr(spec, "activation_contract", None) is None:
                return forward(*args, **kwargs)
            where, key, x = _first_tensor_location(args, kwargs)
            if not isinstance(x, torch.Tensor):
                return forward(*args, **kwargs)
            name = _module_input_member_name(plan, x)
            if not subclass:
                return self._activation_linear(F.linear, x, module.weight, module.bias, spec, name)
            qdq = _activation_qdq(
                x, spec, self._activation_scales, name, self._priced_input_global_scales, fp32=True)
            args, kwargs = _replace_tensor_input(args, kwargs, where, key, qdq)
            parameters = {name: p.float() for name, p in reference.named_parameters()
                          if p.is_floating_point()}
            with torch.autocast(device_type=x.device.type, enabled=False):
                return torch.func.functional_call(reference, parameters, args, kwargs).to(x.dtype)

        module.forward = two_term_forward
        self._fused_forward_originals.append((module, forward))

    def _activation_linear(self, linear, x, weight, bias, spec, name):
        qdq = _activation_qdq(
            x, spec, self._activation_scales, name, self._priced_input_global_scales, fp32=True)
        if getattr(spec, "activation_contract", None) is not None:
            with torch.autocast(device_type=x.device.type, enabled=False):
                return linear(qdq, weight.float(), None if bias is None else bias.float()).to(x.dtype)
        return linear(qdq, weight, bias)

    def _reference_linear_forward(
        self,
        plan: _ModulePlan,
        param_plan: _ParamPlan,
        x: torch.Tensor,
    ) -> torch.Tensor:
        spec = self._active_activation_spec(plan)
        weight = self._weight_for_reference_forward(plan, param_plan)
        if spec is not None:
            return self._activation_linear(F.linear, x, weight, plan.module.bias, spec, param_plan.name)
        return F.linear(x, weight, plan.module.bias)

    def _packed_nvfp4_weight_for(
        self,
        plan: _ModulePlan,
        param_plan: _ParamPlan) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        param = getattr(plan.module, param_plan.attr)
        if not isinstance(param, torch.nn.Parameter) or param.is_meta:
            raise RuntimeError("cannot pack a missing or meta Linear weight")
        cache_key = (
            param_plan.name,
            str(param.device),
            str(param.dtype),
            int(param.data_ptr()),
        )
        packed = self._fused_nvfp4_weight_cache.get(cache_key)
        if packed is None:
            from prismaquant.kernels.nvfp4_fused import nvfp4_pack_weight
            from prismaquant.native_render_levers import NativeRenderLevers

            enforce_gpu_memory_budget(
                [self],
                device=param.device if param.device.type == "cuda" else None,
                reason="NVFP4 packed weight cache fill",
            )
            # HIGH: prefer the production cache's GPTQ + scale_sweep
            # weight when present.  Without this, the fused NVFP4 fast
            # path packs the raw BF16 param and bypasses the entire
            # production cache (silently runs RTN-equivalent weights
            # through the kernel).  Strict mode raises on miss so the
            # fast path matches the slow-path miss semantics.
            source = param.detach()
            if self._production_weight_cache is not None:
                w_dq = self._production_weight_cache.get(
                    param_plan.name, "NVFP4",
                )
                if w_dq is not None:
                    source = w_dq.to(
                        device=param.device, dtype=param.dtype).contiguous()
                elif _env_truthy(
                    "PRISMAQUANT_STRICT_PRODUCTION_CACHE",
                    default=True):
                    raise RuntimeError(
                        f"production_weight_cache miss for "
                        f"({param_plan.name!r}, 'NVFP4') on the fused "
                        f"NVFP4 fast path; set "
                        f"PRISMAQUANT_STRICT_PRODUCTION_CACHE=0 to allow "
                        f"raw-weight fallback or rebuild the cache."
                    )
            # The opt-in fused fast path packs under the process's native
            # numerical controls, as it always has; it is not an export.
            packed = nvfp4_pack_weight(
                source, levers=NativeRenderLevers.resolve())
            self._fused_nvfp4_weight_cache[cache_key] = packed
            self._fused_nvfp4_weight_cache.move_to_end(cache_key)
            enforce_gpu_memory_budget(
                [self],
                device=param.device if param.device.type == "cuda" else None,
                reason="NVFP4 packed weight cache fill")
        else:
            self._fused_nvfp4_weight_cache.move_to_end(cache_key)
        return packed

    def _frozen_weight_cache_max_entries(self) -> int:
        return env_int("PRISMAQUANT_FROZEN_WEIGHT_CACHE_MAX_ENTRIES", 400)

    def _evict_frozen_weight_format_cache_to_limit(self) -> None:
        max_entries = self._frozen_weight_cache_max_entries()
        if max_entries <= 0:
            evicted = len(self._frozen_weight_format_cache)
            self._frozen_weight_format_cache.clear()
            self._frozen_weight_cache_evictions += evicted
            return
        while len(self._frozen_weight_format_cache) > max_entries:
            self._frozen_weight_format_cache.popitem(last=False)
            self._frozen_weight_cache_evictions += 1

    def evict_oldest_for_memory_budget(self) -> bool:
        if self._frozen_weight_format_cache:
            self._frozen_weight_format_cache.popitem(last=False)
            self._frozen_weight_cache_evictions += 1
            return True
        if self._fused_nvfp4_weight_cache:
            self._fused_nvfp4_weight_cache.popitem(last=False)
            return True
        if self._frozen_weight_cache:
            self._frozen_weight_cache.popitem(last=False)
            self._frozen_weight_cache_evictions += 1
            return True
        return False

    def _emit_frozen_weight_cache_evictions(self) -> None:
        if (
            self._frozen_weight_cache_evictions <= 0
            or self._frozen_weight_cache_eviction_reported
        ):
            return
        self._frozen_weight_cache_eviction_reported = True
        print(
            "[frozen-weight-cache] evicted "
            f"{self._frozen_weight_cache_evictions} entries "
            f"(max_entries={self._frozen_weight_cache_max_entries()})",
            file=sys.stderr,
            flush=True,
        )

    def _nvfp4_fused_linear_forward(
        self,
        plan: _ModulePlan,
        param_plan: _ParamPlan,
        x: torch.Tensor) -> torch.Tensor:
        self._capture(plan, x)
        x_runtime = x
        act_spec = self._active_activation_spec(plan)
        fused_active = (
            fr.canonical_format_name(param_plan.spec.name) == "NVFP4"
            and act_spec is not None
            and fr.canonical_format_name(act_spec.name) == "NVFP4"
            and x_runtime.is_cuda
            and x_runtime.shape[-1] % 16 == 0
        )
        if not fused_active:
            return self._reference_linear_forward(plan, param_plan, x)

        from prismaquant.kernels.nvfp4_fused import nvfp4_fused_aw_matmul

        w_packed, w_scales, w_global_scale = self._packed_nvfp4_weight_for(
            plan, param_plan
        )
        flat_x = x_runtime.reshape(-1, x_runtime.shape[-1])
        # MED-3: act-clip the activation to the calibrated max_abs before
        # the fused kernel's internal per-group RTN.  Same rationale as
        # ``_reference_linear_forward``: pre-scale + post-multiply
        # cancels under dynamic per-group RTN, but clipping forces
        # outliers to the calibrated range so per-group scales are
        # bounded — matching production's act-clip semantics.
        flat_x = _maybe_clip_activations(
            flat_x, self._activation_scales, param_plan.name,
        )
        out = nvfp4_fused_aw_matmul(flat_x, w_packed, w_scales, w_global_scale)
        out = out.reshape(*x_runtime.shape[:-1], plan.module.out_features)
        if plan.module.bias is not None:
            out = out + plan.module.bias.to(device=out.device, dtype=out.dtype)
        return out

    def _restore_plan(self, plan: _ModulePlan) -> None:
        if _env_truthy("PRISMAQUANT_EXTERNAL_WEIGHT_MANAGEMENT", default=False):
            # Mirror of _apply_weight_quant's bypass — WeightSession
            # owns weight transitions, so there's nothing to restore.
            return
        for param, original in reversed(plan.active_originals):
            param.data.copy_(original.to(device=param.device, dtype=param.dtype))
        plan.active_originals.clear()

    def _packed_act_plan(
        self, plan: _ModulePlan, *, active_only: bool = True,
    ) -> list[_ParamPlan] | None:
        """The packed projection params, restricted to active QDQ by default.

        A packed-experts module owns several 3-D projection parameters and is
        not an ``nn.Linear``, so the module-level pre-hook can only ever see
        ONE of their inputs -- the module input, which is gate_up's. down_proj
        consumes the post-SwiGLU intermediate produced INSIDE the forward, and
        no hook on the module boundary can reach it.

        That is not a cosmetic gap. vLLM's ``CompressedTensorsW4A4Nvfp4MoEMethod``
        registers BOTH ``w13_input_global_scale`` and ``w2_input_global_scale``:
        the served runtime quantizes both activations. A gate that emulates only
        one of them measures a cheaper model than the one that ships, on the
        half of the MoE FLOPs it left alone -- and it is the selecting gate, so
        the error goes straight into which assignment is chosen.
        """
        if not self.include_activation_quant or len(plan.params) < 2:
            return None
        if isinstance(plan.module, nn.Linear):
            return None
        members = [
            p for p in plan.params
            if (not active_only or getattr(p.spec, "act_quant_changes_input", False))
            and getattr(getattr(plan.module, p.attr, None), "ndim", 0) == 3
        ]
        return members or None

    def _install_packed_expert_activation_quant(self, plan: _ModulePlan) -> None:
        """Quantize both packed projection inputs with their own scales.

        Row-local QDQ runs once on each sorted grouped-matmul input. A
        batch-dependent or unknown quantizer uses the per-expert eager
        reference. The module pre-hook skips these plans to avoid double QDQ.
        A hooked batched_mm call uses grouped_mm. Its unhooked reference
        keeps batched_mm.
        Grouped dispatch refuses unless QDQ runs exactly once per active projection.
        """
        if self._packed_act_plan(plan, active_only=False) is None:
            return
        from prismaquant.sensitivity_probe import _packed_expert_slice_index

        module = plan.module
        original_forward = module.forward
        owner = self
        def _forward(*args, **kwargs):
            members = owner._packed_act_plan(plan)
            if members is None:
                return original_forward(*args, **kwargs)
            row_local = all(_packed_activation_qdq_is_row_local(member.spec)
                            for member in members)
            targets: dict[int, _ParamPlan] = {}
            params: dict[int, torch.Tensor] = {}
            for member in members:
                param = getattr(module, member.attr, None)
                if not isinstance(param, torch.Tensor) or param.ndim != 3:
                    continue
                targets[id(param)] = member
                params[id(param)] = param
            if not targets:
                return original_forward(*args, **kwargs)
            orig_linear = F.linear

            def _intercepting_linear(input, weight, bias=None):
                base = weight._base if weight._is_view() else weight
                member = targets.get(id(base))
                if member is not None and isinstance(input, torch.Tensor):
                    if _packed_expert_slice_index(
                            weight, params[id(base)]) is not None:
                        return owner._activation_linear(
                            orig_linear, input, weight, bias, member.spec, member.name)
                return orig_linear(input, weight, bias)

            original_grouped = getattr(F, "grouped_mm", None)
            config = getattr(module, "config", None)
            implementation = getattr(config, "_experts_implementation", None)
            use_grouped = (row_local and original_grouped is not None
                           and implementation in ("batched_mm", "grouped_mm"))
            grouped_calls = dict.fromkeys(targets, 0)

            def _intercepting_grouped(input, weight, *, offs=None, **kwargs):
                base = weight._base if weight._is_view() else weight
                member = targets.get(id(base))
                if member is not None:
                    if not row_local:
                        raise RuntimeError("batch-dependent packed QDQ requires the eager reference")
                    parameter = params[id(base)]
                    expected = parameter.transpose(-2, -1)
                    if (weight.shape != expected.shape or weight.stride() != expected.stride()
                            or weight.storage_offset() != expected.storage_offset()
                            or input.ndim != 2 or input.shape[1] != parameter.shape[2]
                            or not isinstance(offs, torch.Tensor) or offs.ndim != 1
                            or len(offs) != parameter.shape[0]
                            or offs.dtype not in (torch.int32, torch.int64)):
                        raise RuntimeError("packed activation QDQ grouped geometry differs")
                    input = _activation_qdq(
                        input, member.spec, owner._activation_scales,
                        member.name, owner._priced_input_global_scales)
                    grouped_calls[id(base)] += 1
                return original_grouped(input, weight, offs=offs, **kwargs)

            try:
                F.linear = _intercepting_linear
                if original_grouped is not None:
                    F.grouped_mm = _intercepting_grouped
                if implementation is not None:
                    config._experts_implementation = "grouped_mm" if use_grouped else "eager"
                result = original_forward(*args, **kwargs)
                if use_grouped:
                    for parameter_id, count in grouped_calls.items():
                        if count != 1:
                            raise RuntimeError(
                                "packed activation QDQ grouped dispatch must quantize "
                                f"{targets[parameter_id].name} exactly once; saw {count} calls")
                return result
            finally:
                F.linear = orig_linear
                if original_grouped is not None:
                    F.grouped_mm = original_grouped
                if implementation is not None:
                    config._experts_implementation = implementation

        module.forward = _forward
        self._fused_forward_originals.append((module, original_forward))

    def _make_pre_hook(self, plan: _ModulePlan):
        def _pre_hook(_module, args, kwargs):
            where, key, x = _first_tensor_location(args, kwargs)
            if isinstance(x, torch.Tensor):
                self._capture(plan, x)
                member_name = _module_input_member_name(plan, x)
                x_runtime = x
                act_spec = self._active_activation_spec(plan)
                if self._packed_act_plan(plan) is not None:
                    # Handled per projection inside the forward, where
                    # down_proj's input is reachable and each projection gets
                    # its own calibrated scale. Quantizing here too would put
                    # gate_up's input through the quantizer twice.
                    act_spec = None
                if (act_spec is not None and
                        not (isinstance(plan.module, nn.Linear)
                             and getattr(act_spec, "activation_contract", None) is not None)):
                    # MED-3: act-clip to the calibrated max_abs before the
                    # quantizer, so outliers don't dominate per-group
                    # scales.  See ``_maybe_clip_activations`` for the
                    # math; pre-scale + post-multiply was a no-op (codex
                    # round-3 caught Q(x/s)*s == Q(x)).
                    x_runtime = _activation_qdq(
                        x_runtime, act_spec, self._activation_scales,
                        member_name, self._priced_input_global_scales,
                    )
                if x_runtime is not x:
                    args, kwargs = _replace_tensor_input(
                        args, kwargs, where, key, x_runtime,
                    )
            self._apply_weight_quant(plan)
            return args, kwargs

        return _pre_hook

    def _make_post_hook(self, plan: _ModulePlan):
        def _post_hook(_module, _args, _kwargs, output):
            self._restore_plan(plan)
            return output

        return _post_hook

    def finalize(self) -> dict:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        written: list[str] = []
        for name, rows in self._snap_rows.items():
            if rows is None or rows.size(0) == 0:
                continue
            x = rows[:self.input_rows].to(torch.bfloat16).contiguous()
            write_activation_cache_entry(self.cache_dir, name, x)
            written.append(name)
        return {
            "cache_dir": str(self.cache_dir),
            "written": sorted(written),
            "missing": sorted(self.missing),
            "skipped_activation_quant": self.skipped,
        }


def _to_device(value, device: torch.device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    return value


def iter_calibration_forwards(
    calibration_data,
    device: torch.device,
    *,
    microbatch_size: int = 1,
):
    """Yield (args, kwargs) for one forward pass per calibration microbatch.

    ``microbatch_size`` controls how many calibration rows are stacked into
    each forward — default 1 preserves the historical one-sample-at-a-time
    behaviour every existing caller relies on.  Callers that want to amortize
    Python and kernel launch overhead can request a larger microbatch; the
    yielded batch dim becomes ``min(microbatch_size, remaining_rows)``.
    """
    if isinstance(calibration_data, torch.Tensor):
        n = int(calibration_data.size(0))
        m = max(1, int(microbatch_size))
        for i in range(0, n, m):
            yield (calibration_data[i:i + m].to(device),), {}
        return
    if isinstance(calibration_data, Mapping):
        yield (), {k: _to_device(v, device) for k, v in calibration_data.items()}
        return
    for sample in calibration_data:
        if isinstance(sample, torch.Tensor):
            yield (sample.to(device),), {}
        elif isinstance(sample, Mapping):
            yield (), {k: _to_device(v, device) for k, v in sample.items()}
        elif isinstance(sample, tuple):
            yield tuple(_to_device(v, device) for v in sample), {}
        else:
            yield (sample,), {}


@torch.no_grad()
def capture_perturbed_activation_cache(
    model: nn.Module,
    assignment: Mapping[str, str],
    calibration_data,
    cache_dir: str | Path,
    *,
    input_rows: int = 256,
    profile=None,
    cal_hash: str | None = None,
) -> dict:
    """Run calibration forwards and write an ActivationIndex-compatible cache."""
    cal_hash = cal_hash or calibration_data_hash(calibration_data)
    builder = PerturbedActivationCache(
        model,
        assignment,
        cache_dir,
        input_rows=input_rows,
        cal_hash=cal_hash,
        profile=profile,
    )
    device = _model_device(model)
    builder.install()
    try:
        # PRISMAQUANT_L2_CUDA_GRAPHS is intentionally not applied here.
        # These forwards must execute Python hooks on every batch to snapshot
        # perturbed-X activations; CUDA graph replay would skip those hooks and
        # silently under-fill the activation cache.
        for args, kwargs in iter_calibration_forwards(calibration_data, device):
            model(*args, **kwargs)
    finally:
        builder.remove()
    manifest = builder.finalize()
    manifest["calibration_hash"] = cal_hash
    manifest["input_rows"] = int(input_rows)
    with open(Path(cache_dir) / "perturbed_x_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def stage_text_only_under_work_root(model_path: str, work_root: str | Path) -> str:
    """Text-only staging equivalent to sensitivity_probe, but never under /tmp.

    Thin wrapper around `sensitivity_probe._stage_text_only_impl` (issue
    #210: one home for the default strip-key list and the staging steps,
    shared with `sensitivity_probe.stage_text_only`). This name and
    signature stay so no caller moves; only the staging root differs
    (an explicit, caller-owned `work_root`, never /tmp, with no `atexit`
    registration).
    """
    from .sensitivity_probe import _stage_text_only_impl
    return _stage_text_only_impl(model_path, staging_root=work_root)


def load_text_model_under_work_root(
    model_path: str,
    *,
    device: str,
    dtype: torch.dtype,
    work_root: str | Path,
    device_map: str | None = None,
) -> nn.Module:
    from prismaquant.model_runtime import initialize_model_runtime
    initialize_model_runtime()
    from transformers import AutoModelForCausalLM
    from prismaquant.streamed_model_identity import (
        resolve_source_checkpoint_path, source_model_decode_contract,
    )

    from prismaquant.model_profiles import detect_profile

    source_root = resolve_source_checkpoint_path(model_path)
    profile = detect_profile(str(source_root))
    if profile.file_backed_embedding or source_model_decode_contract(source_root) is not None:
        from prismaquant.memory_management import CaptureMemoryGuard
        from prismaquant.streaming_model import load_resident_source_model

        if device_map not in (None, "cuda", device):
            raise ValueError(
                f"source loading requires a resident device, not "
                f"device_map={device_map!r}"
            )
        target = torch.device(device)
        return load_resident_source_model(
            str(source_root), device=target, dtype=dtype,
            offload_folder=str(Path(work_root) / "resident-source-offload"),
            resource_check=CaptureMemoryGuard(target).check,
        ).eval()

    staged = stage_text_only_under_work_root(str(source_root), work_root)
    load_device_map = device_map if device_map is not None else device
    load_kwargs = {
        "torch_dtype": dtype,
        "device_map": load_device_map,
        "low_cpu_mem_usage": False,
        "trust_remote_code": profile.trust_remote_code,
    }
    try:
        model = AutoModelForCausalLM.from_pretrained(staged, **load_kwargs)
    except ValueError as exc:
        if "requires `accelerate`" not in str(exc) and "requires accelerate" not in str(exc):
            raise
        load_kwargs.pop("device_map", None)
        model = AutoModelForCausalLM.from_pretrained(staged, **load_kwargs)
        model.to(torch.device(device))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model
