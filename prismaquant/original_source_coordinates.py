"""The original source's closed publisher roster and its strict control reads.

The leaf of :mod:`prismaquant.source_generation`: the owner of original source
material (``tessera_calibration_cache.CaptureSourceAuthentication``) projects
its whole-file coordinates here without importing the authority layer above.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from functools import partial
from pathlib import Path
from types import MappingProxyType
import re

from .digests import DIRECT_ASCII_SPACED_STRICT, is_sha256hex
from .schemas import Contract, strict_json_loads
from .stage_inputs import read_bound, require_source_identity, same

_contract = Contract(RuntimeError, 'original generation: ')
_require = _contract.require
#: A correctness join: two things that must agree to be comparable. It refuses in every mode.
_same = partial(same, contract=_contract)

_GIT_OBJECT_ID = re.compile(r'[0-9a-f]{40}\Z')


def _snapshot(value):
    """An independent JSON mapping, never a mutable adopted control object."""
    return json.loads(DIRECT_ASCII_SPACED_STRICT.text(value))


def _exact(value, keys, label):
    return _contract.exact_mapping(value, keys=frozenset(keys), where=label)


def _control(record, label):
    # These are small authority/control inputs, not model payloads. A caller
    # must bind their digests independently in the enclosing reviewed action.
    _contract.exact_mapping(record, keys=frozenset({'path', 'sha256'}), where=label)
    _contract.absolute_posix_path(record['path'], where=f'{label} path')
    _contract.sha256(record['sha256'], where=f'{label} SHA256')
    _require(Path(record['path']).stat().st_size <= 16 * 1024**2, f'{label} control input too large')
    raw = read_bound(record, label)
    _require(0 < len(raw) <= 16 * 1024**2, f'{label} control input too large or empty')
    try:
        value = strict_json_loads(raw,
            duplicate=lambda key: RuntimeError(f'{label}: duplicate key {key}'),
            constant=lambda name: RuntimeError(f'{label}: invalid constant {name}'))
    except (ValueError, UnicodeError) as exc:
        raise RuntimeError(f'{label}: invalid strict JSON') from exc
    return raw, value


@dataclass(frozen=True)
class OriginalCoordinate:
    path: str
    size: int
    sha256: str
    git_blob: str | None


def original_generation_coordinates(*, publisher_input, publisher_id, publisher_revision,
                                    readset_input, source_paths, producer_source, resource_check):
    """Closed native HF sibling roster projected into immutable whole-file entries.

    A Git auxiliary's SHA256 comes from the separately bound readset; delivered
    bytes must ALSO authenticate to the publisher's native Git blob ID before
    bootstrap. LFS SHA256 and lengths are independently publisher-derived.
    """
    _publisher_raw, publisher = _control(publisher_input, 'publisher authority')
    _contract.string(publisher_id, where='explicit publisher ID')
    _contract.string(publisher_revision, where='full publisher revision', pattern=_GIT_OBJECT_ID)
    _require(isinstance(publisher, dict) and publisher.get('id') == publisher_id and
             publisher.get('sha') == publisher_revision, 'publisher/revision authority mismatch')
    siblings = publisher.get('siblings')
    _require(isinstance(siblings, list) and siblings, 'closed publisher roster missing')
    native = {}
    for row in siblings:
        _require(isinstance(row, dict), 'invalid publisher coordinate')
        name, size = row.get('rfilename'), row.get('size')
        _contract.string(name, where='publisher coordinate')
        _require(isinstance(name, str) and name not in ('', '.', '..') and
                 Path(name).name == name and '/' not in name and '\\' not in name and
                 name not in native and type(size) is int and size > 0,
                 'unsupported or duplicate publisher coordinate')
        lfs = row.get('lfs')
        if lfs is not None:
            _require(isinstance(lfs, dict) and lfs.get('size') == size and
                     is_sha256hex(lfs.get('sha256')), f'{name}: invalid publisher LFS authority')
        _contract.string(row.get('blobId'), where=f'{name}: native Git blob authority',
                         pattern=_GIT_OBJECT_ID)
        native[name] = row
    _require(isinstance(source_paths, dict) and set(source_paths) == set(native),
             'source mapping must cover exactly the closed publisher roster')
    for name, path in source_paths.items():
        _contract.absolute_posix_path(path, where=f'{name}: physical mapping')
    _require(len(set(source_paths.values())) == len(source_paths),
             'source mapping repeats a physical file')
    from .io_engine import SealedBuffer
    from .memory_management import reserve_allocation
    from .staged_launch import read_contract_document

    raw, _readset_document = _control(readset_input, 'original material readset')
    reserve_allocation(resource_check, 'before_original_generation_control', cpu_bytes=len(raw))
    control = SealedBuffer(len(raw))
    try:
        control.fill_bytes(raw)
        _require(control.seal() == readset_input['sha256'], 'readset control binding changed')
        control.require_sealed()
        with control.readonly() as view:
            readset = read_contract_document(bytes(view))
    finally:
        control.close()
    entries = {(row['path'], row['offset']): row for row in readset['entries']}
    _same(set(entries), {(path, 0) for path in source_paths.values()},
          'original whole-file readset exact publisher roster')
    coordinates = {}
    for name, row in native.items():
        path = source_paths[name]
        _contract.absolute_posix_path(path, where=f'{name}: physical mapping')
        entry = entries.get((path, 0))
        _require(entry is not None and entry['bytes'] == row['size'] and
                 is_sha256hex(entry['sha256']), f'{name}: complete whole-file readset binding required')
        lfs = row.get('lfs')
        _require(lfs is None or entry['sha256'] == lfs['sha256'],
                 f'{name}: readset differs from publisher LFS digest')
        coordinates[name] = OriginalCoordinate(path, row['size'], entry['sha256'],
                                               None if lfs is not None else row['blobId'])
    producer = require_source_identity(producer_source)
    weights = {name for name in native if name.endswith('.safetensors')}
    _require(weights and set(producer['files']) == weights,
             'complete producer weight roster differs from publisher')
    _require(not (set(producer['files']) & set(producer['auxiliary_sha256'])),
             'producer weight/auxiliary identity overlaps')
    declared = {**producer['files'], **producer['auxiliary_sha256'],
                'config.json': producer['config_sha256']}
    _require(set(declared) == set(native), 'complete producer auxiliary roster differs from publisher')
    for name, digest in declared.items():
        _contract.sha256(digest, where=f'{name}: producer SHA256')
    _require('config.json' in native and 'model.safetensors.index.json' in native,
             'whole-file lane requires config and complete checkpoint index')
    for name, digest in declared.items():
        _require(name in coordinates and coordinates[name].sha256 == digest,
                 f'{name}: publisher/readset differs from census producer')
    return MappingProxyType(coordinates), dict(producer['tensors'])
