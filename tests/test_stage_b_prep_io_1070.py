"""The Stage B preparation's declared reads and its write path (PQ #1070).

``tools/prepare_extended_joint_quanta.py`` and ``tools/regenerate_joint_quanta.py``
run as a native preparation phase with a declared read manifest and an
immutable write-only output declaration over the metadata root. These tests
exercise the generator's scientific and IO behavior:

* the read manifest ``tools/stage_b_preparation_submission.py`` writes for a
  generator run names every file that run opens for reading (an audit hook
  records the opens, so a read the manifest misses is a failure, not a guess);
* the manifest's pieces: the parent's head phase, one entry per
  ``(path, offset)`` and the safetensors header ranges. The scientific v2
  manifest format remains unqualified by the native staged reader;
* the template's shape and ceiling;
* ``publish_files`` without a publication writes exactly as the tools did
  before, and ``--produced-output`` is the only way to bind one.

The produced-output tests at the end drive the same generator through the actual
application publication owner, under an immutable native declaration; every
generated file, descriptor, prewrite and application manifest is real. Its offline launch/terminal seam is explicit;
the separate native proof establishes actual selected execution authority.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import struct
import sys
from pathlib import Path
from descriptor_observers import observe_read_opens

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _entry in (ROOT, ROOT / "tools"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

from prismaquant import joint_layer_quanta as jl  # noqa: E402
from prismaquant import stage_b_prep_io as io  # noqa: E402
from prismaquant.layer_streaming import streaming_source_plan  # noqa: E402
from test_stageb_readset_source_coverage import PREFIX, _cli_fixture  # noqa: E402
from test_quantum_executable_readset import _exec_argv  # noqa: E402
from prismaquant import native_results  # noqa: E402
from prismaquant.stage_a_produced_output import (  # noqa: E402
    publish_document, read_bound_document)
from produced_native_fixtures import selected_publications  # noqa: E402
from tools import (  # noqa: E402
    regenerate_joint_quanta as regen, stage_b_preparation_submission as submission)


# -- the generator-run fixture ----------------------------------------------

def prep_fixture(tmp_path):
    """``_cli_fixture`` with every parent entry a present file under ``tmp_path``.

    The fixture's head entry names ``/fixture/model/shard-h.pt``, which no
    manifest over ``tmp_path`` can declare; it becomes a real 100-byte file.
    Returns ``(campaign, receipt_path, spans)``.
    """
    campaign, receipt_path, spans = _cli_fixture(tmp_path)
    head = tmp_path / "model" / "head.bin"
    head.write_bytes(b"\x01" * 100)
    parent = json.loads(campaign["parent_path"].read_text())
    assert parent["entries"][0]["bytes"] == 100
    parent["entries"][0]["path"] = str(head)
    campaign["parent_path"].write_text(json.dumps(parent))
    campaign["parent_sha"] = hashlib.sha256(
        campaign["parent_path"].read_bytes()).hexdigest()
    return campaign, receipt_path, spans


def generator_args(tmp_path, campaign, receipt_path, metadata_root):
    """The generator's argv as the preparation runs it, minus the head walk.

    ``--head-slices`` needs the plan's real head inputs, which this fixture
    does not carry; the head walk's reads are the parent's head phase, which
    the manifest declares whole (``head_phase_entries``).
    """
    return _exec_argv(tmp_path, campaign) + [
        "--metadata-root", str(metadata_root),
        "--adjoint-receipt", str(receipt_path),
        "--executable-readsets", "--source-layers-prefix", PREFIX]


def submission_args(tmp_path, campaign, receipt_path, metadata_root, out):
    return ["regenerate", *generator_args(tmp_path, campaign, receipt_path, metadata_root),
            "--out", str(out), "--mount-prefix", str(tmp_path)]


def write_submission(tmp_path, campaign, receipt_path, metadata_root, **kwargs):
    """Run the submission tool; ``(submission, manifest, template)``."""
    import stage_b_preparation_submission as sub

    out = tmp_path / "submission"
    assert sub.main(submission_args(tmp_path, campaign, receipt_path,
                                    metadata_root, out, **kwargs)) == 0
    submission = json.loads((out / "submission.json").read_text())
    manifest = json.loads(gzip.decompress((out / "read-manifest.json.gz").read_bytes()))
    template = json.loads((out / "template.json").read_text())
    return submission, manifest, template


@pytest.fixture(scope="module")
def prepared_inputs(tmp_path_factory):
    root = tmp_path_factory.mktemp("stage-b-preparation")
    return root, *prep_fixture(root)


@pytest.fixture(scope="module")
def prepared_submission(prepared_inputs):
    root, campaign, receipt_path, _ = prepared_inputs
    return write_submission(root, campaign, receipt_path, root / "metadata-generation")


# -- read coverage, measured -------------------------------------------------

_RECORDING: list | None = None


def _audit(event, args):
    if _RECORDING is None or event != "open":
        return
    path, mode, flags = (tuple(args) + (None, None, None))[:3]
    if not isinstance(path, (str, bytes, os.PathLike)):
        return
    if isinstance(mode, str):
        reads = "r" in mode or "+" in mode
    else:
        access = (flags or 0) & os.O_ACCMODE
        reads = access in (os.O_RDONLY, os.O_RDWR)
    if reads:
        _RECORDING.append(os.fsdecode(path))


sys.addaudithook(_audit)


def _recorded_reads(call):
    global _RECORDING
    _RECORDING = []
    try:
        with observe_read_opens(_RECORDING):
            result = call()
    finally:
        seen, _RECORDING = _RECORDING, None
    return result, seen


def test_the_manifest_declares_every_file_the_generator_opens(prepared_inputs, prepared_submission):
    import regenerate_joint_quanta as regen

    root, campaign, receipt_path, _spans = prepared_inputs
    metadata = root / "metadata-generation"
    submission, manifest, _template = prepared_submission
    declared = {entry["path"] for entry in manifest["entries"]}
    assert submission["reads"] == {"entries": manifest["entry_count"],
                                   "bytes": manifest["total_bytes"]}

    code, opened = _recorded_reads(lambda: regen.main(
        generator_args(root, campaign, receipt_path, metadata)))
    assert code == 0
    assert (metadata / "records" / "records.json").is_file()
    inputs = set()
    for raw in opened:
        path = Path(os.path.normpath(os.path.abspath(raw)))
        if not path.is_relative_to(root) or path.is_dir():
            continue
        # The run's own outputs, read back to check what it just published.
        if path.is_relative_to(metadata):
            continue
        inputs.add(str(path))
    assert inputs, "the audit hook recorded no input read"
    undeclared = sorted(inputs - declared)
    assert not undeclared, f"read but not in the data manifest: {undeclared}"


def test_the_manifest_carries_the_header_ranges_the_generator_reads(prepared_inputs, prepared_submission):
    _, campaign, _, _ = prepared_inputs
    _submission, manifest, _template = prepared_submission
    plan = json.loads(campaign["plan_path"].read_text())
    reads = streaming_source_plan(plan["model"], layers_prefix=PREFIX,
                                  layers=range(4))["header_reads"]
    by_key = {(e["path"], e["offset"]): e["bytes"] for e in manifest["entries"]}
    for path, offset, size in reads:
        # A whole-file entry at the same offset covers the range too.
        assert by_key.get((str(path), offset), -1) >= size, path


# -- the manifest's pieces ---------------------------------------------------

def _parent(entries, head_bytes):
    return {"entries": entries, "annotations": {"phases": [
        {"name": "head", "bytes": head_bytes},
        {"name": "layer-0", "bytes": 10}]}}


def test_head_phase_entries_are_the_head_and_only_the_head():
    entries = [{"path": "/mnt/shared/a", "offset": 0, "bytes": 4, "sha256": "x"},
               {"path": "/mnt/shared/b", "offset": 0, "bytes": 6, "sha256": None},
               {"path": "/mnt/shared/c", "offset": 0, "bytes": 10, "sha256": None}]
    head = io.head_phase_entries(_parent(entries, 10))
    assert [e["path"] for e in head] == ["/mnt/shared/a", "/mnt/shared/b"]
    assert head[0]["sha256"] == "x"
    with pytest.raises(ValueError, match="entry boundary"):
        io.head_phase_entries(_parent(entries, 7))
    with pytest.raises(ValueError, match="no leading head phase"):
        io.head_phase_entries({"entries": entries, "annotations": {"phases": []}})


def test_read_entries_keep_one_row_per_path_and_offset(tmp_path):
    whole = tmp_path / "shard.safetensors"
    whole.write_bytes(b"\x00" * 64)
    other = tmp_path / "other.json"
    other.write_bytes(b"{}")
    entries = io.preparation_read_entries(
        head=[{"path": str(other), "offset": 0, "bytes": 2}],
        files=[whole, other],
        ranges=[(str(whole), 0, 16), (str(whole), 32, 8)])
    keys = [(e["path"], e["offset"], e["bytes"]) for e in entries]
    assert keys == [(str(other), 0, 2), (str(whole), 0, 64), (str(whole), 32, 8)]
    empty = tmp_path / "empty"
    empty.write_bytes(b"")
    with pytest.raises(ValueError, match="empty file"):
        io.preparation_read_entries(head=[], files=[empty])


def test_whole_preparation_read_replaces_the_short_head_digest_without_reordering(tmp_path):
    path = tmp_path / "source.bin"
    path.write_bytes(b"abcdef")
    head = [{"path": str(path), "offset": 0, "bytes": 2,
             "sha256": hashlib.sha256(b"ab").hexdigest()},
            {"path": str(path), "offset": 4, "bytes": 2,
             "sha256": hashlib.sha256(b"ef").hexdigest()}]
    before = [row.copy() for row in head]
    entries = io.preparation_read_entries(head=head, files=[path])
    assert entries == [
        {"path": str(path), "offset": 0, "bytes": 6,
         "sha256": hashlib.sha256(b"abcdef").hexdigest()},
        before[1],
    ]
    entries[1]["bytes"] = 99
    assert head == before
    assert path.read_bytes() == b"abcdef"


def test_the_read_manifest_keeps_one_phase_without_widening_native_read_gates(tmp_path):

    rows = [{"path": f"/mnt/shared/fixture/{name}", "offset": 0, "bytes": size,
             "sha256": None} for name, size in (("a", 3), ("b", 5))]
    manifest = io.preparation_read_manifest(
        rows, produced_by={"tool": "test"}, annotations={"k": 1})
    assert manifest["read_plan"]["phases"] == [
        {"name": io.PREPARATION_READ_PHASE, "entry_indices": [0, 1],
         "bytes": 8, "cumulative_bytes": 8}]
    from prismaquant.staged_launch import read_contract_document
    with pytest.raises(ValueError, match="schema is unqualified"):
        read_contract_document(jl.seal_manifest_bytes(manifest))
    assert len(jl.seal_manifest_bytes(manifest)) < io.DATA_MANIFEST_MAX_BYTES
    with pytest.raises(ValueError, match="outside /mnt/shared"):
        io.preparation_read_manifest(
            [{"path": "/elsewhere/a", "offset": 0, "bytes": 1, "sha256": None}],
            produced_by={}, annotations={})


def test_source_plan_header_reads_name_the_index_and_each_header(prepared_inputs):
    _, campaign, _receipt, spans = prepared_inputs
    model = json.loads(campaign["plan_path"].read_text())["model"]
    plan = streaming_source_plan(model, layers_prefix=PREFIX, layers=range(4))
    reads = plan["header_reads"]
    index = Path(model) / "model.safetensors.index.json"
    assert reads[0] == (str(index), 0, index.stat().st_size)
    shards = {str(path): (offset, size) for path, offset, size in reads[1:]}
    assert shards == {
        str(Path(model) / f"layer-{n}.safetensors"): (
            0, 8 + struct.unpack(
                "<Q", (Path(model) / f"layer-{n}.safetensors").read_bytes()[:8])[0])
        for n in range(4)}
    # The spans the generator completes readsets from are the plan's.
    assert plan["layer_spans"] == spans


# -- the template ------------------------------------------------------------

def test_the_template_is_write_only_with_a_zero_window(tmp_path):
    template = io.build_preparation_template(
        metadata_root=tmp_path / "m",
        payload_max_bytes=io.preparation_payload_ceiling(3))
    assert template["write_only"] is True
    assert template["output_prefix"] == str(tmp_path / "m")
    assert template["slot"] == io.PREPARATION_SLOT
    assert template["spool"] is None
    maxima = template["durable_maxima"]
    assert maxima["payload_max_bytes"] == maxima["temp_max_bytes"] == (
        (3 * io.PREPARATION_FILES_PER_QUANTUM + io.PREPARATION_CONTROL_FILES)
        * io.DATA_MANIFEST_MAX_BYTES)
    assert maxima["checkpoint_max_bytes"] == 0
    other = io.build_preparation_template(
        metadata_root=tmp_path / "n",
        payload_max_bytes=maxima["payload_max_bytes"])
    assert template["template_id"] == io.PREPARATION_TEMPLATE_PREFIX
    assert other["output_prefix"] != template["output_prefix"]
    assert io.preparation_payload_ceiling(3, indexes=4) == (
        maxima["payload_max_bytes"] + 3 * io.DATA_MANIFEST_MAX_BYTES)
    with pytest.raises(ValueError):
        io.preparation_payload_ceiling(0)


def test_the_submission_directory_stays_outside_the_metadata_root(prepared_inputs):
    import stage_b_preparation_submission as sub

    root, campaign, receipt_path, _spans = prepared_inputs
    metadata = root / "refused-metadata-generation"
    assert sub.main(submission_args(root, campaign, receipt_path, metadata,
                                    metadata / "submission")) == 3
    assert not metadata.exists()


# -- the write path without a publication ------------------------------------

def test_publish_files_without_a_publication_writes_as_before(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "sub" / "b.json"
    b.parent.mkdir()
    assert io.publish_files(None, "k", [(a, b"A", "a"), (b, b"B", "b")]) == [a, b]
    assert a.read_bytes() == b"A" and b.read_bytes() == b"B"
    # Present with the same bytes: left alone, not this call's.
    c = tmp_path / "c.json"
    assert io.publish_files(None, "k", [(a, b"A", "a"), (c, b"C", "c")]) == [c]
    # A differing file refuses before anything is written.
    d = tmp_path / "d.json"
    with pytest.raises(ValueError, match="differing bytes"):
        io.publish_files(None, "k", [(d, b"D", "d"), (a, b"other", "a")])
    assert not d.exists()
    with pytest.raises(ValueError, match="cannot be empty"):
        io.publish_files(None, "k", [(d, b"", "d")])
    with pytest.raises(ValueError, match="twice with different bytes"):
        io.publish_files(None, "k", [(d, b"1", "d"), (d, b"2", "d")])
    assert not d.exists()


def test_publication_refuses_different_bytes_from_a_competing_writer(tmp_path, monkeypatch):
    path = tmp_path / "record.json"
    real_link = os.link
    def competing_link(source, destination):
        Path(destination).write_bytes(b"competing")
        return real_link(source, destination)
    monkeypatch.setattr(os, "link", competing_link)
    with pytest.raises(ValueError) as exc:
        io.publish_files(None, "records", [(path, b"requested", "record")])
    assert str(exc.value) == f"refusing to overwrite differing bytes at {path}: a re-seal is a new reviewed directory, never an edit"
    assert path.read_bytes() == b"competing"
    assert list(tmp_path.iterdir()) == [path]


def test_only_the_flag_binds_a_publication(tmp_path):
    root = tmp_path / "m"
    action = {"FLUX_JOB_ID": "123"}
    # Ambient executor context never authenticates native publication.
    assert io.bind_preparation_publication(root, required=False) is None
    with pytest.raises(io.PreparationPublicationRefused, match="native preparation declaration unavailable"):
        io.bind_preparation_publication(root, required=True)
    with pytest.raises(io.PreparationPublicationRefused, match="explicit metadata root required"):
        io.bind_preparation_publication(None, required=True)


def test_the_generator_refuses_the_flag_outside_an_action_before_writing(
        tmp_path, monkeypatch, capsys):
    import regenerate_joint_quanta as regen

    monkeypatch.delenv("FLUX_JOB_ID", raising=False)
    io.reset_preparation_publications_for_tests()
    metadata = tmp_path / "metadata-generation"
    # Unavailable inputs prove the owning boundary refuses before source
    # preparation as well as before output. No PB fixture is needed to ask
    # for a contract native execution cannot authenticate.
    argv = []
    for flag in ('--plan', '--prepared', '--parent-manifest', '--derivation'):
        argv += [flag, str(tmp_path / 'unavailable-input')]
        if flag != '--derivation':
            argv += [flag + '-sha256', 'a' * 64]
    assert regen.main(argv + ['--metadata-root', str(metadata), '--produced-output']) == 3
    assert 'native preparation declaration unavailable' in capsys.readouterr().err
    assert not metadata.exists() or not any(
        path.is_file() for path in metadata.rglob("*"))


# -- actual generator metadata publication (produced output) ------------------

def _json_file(root, name, data):
    path = root / name
    raw = json.dumps(data).encode()
    path.write_bytes(raw)
    return str(path), hashlib.sha256(raw).hexdigest()


def _source_checkpoint(root, layers):
    root.mkdir()
    weight_map = {}
    for layer in layers:
        prefix = f'model.language_model.layers.{layer}.'
        tensors = [(prefix + 'norm.weight', 32), (prefix + 'mlp.weight', 8192)]
        if layer == 0:
            tensors.insert(0, ('model.language_model.embed_tokens.weight', 4096))
        if layer == 3:
            tensors.insert(0, ('model.language_model.layers.2.extra.weight', 16))
            tensors += [('model.language_model.norm.weight', 64), ('lm_head.weight', 4096)]
        shard = f'layer-{layer}.safetensors'
        header, offset = {}, 0
        for name, size in tensors:
            header[name] = {'dtype': 'U8', 'shape': [size], 'data_offsets': [offset, offset + size]}
            weight_map[name] = shard
            offset += size
        raw = json.dumps(header).encode()
        (root / shard).write_bytes(struct.pack('<Q', len(raw)) + raw + bytes(offset))
    _json_file(root, 'model.safetensors.index.json', {'weight_map': weight_map})


@pytest.fixture(scope='module')
def generator_inputs(tmp_path_factory):
    import torch
    from prepared_input_fixtures import LAYERS, _execution, _production_pkl, _render_files
    from prismaquant.joint_adjoint_checkpoints import exact_entry_record, write_adjoint_checkpoint
    from prismaquant.joint_layer_quanta import ADJOINT_CAPTURE_SCHEMA
    from prismaquant.perturbed_x_cache import write_exact_activation_cache_entry

    root = tmp_path_factory.mktemp('stage-b-inputs')
    model, calib = root / 'model', root / 'calib.pt'
    _source_checkpoint(model, LAYERS)
    calib.write_bytes(bytes(512))
    head = model / 'head.bin'
    head.write_bytes(b'\x01' * 100)
    files = _render_files(root)
    cache = _production_pkl(root, files)
    plan, plan_sha = _json_file(root, 'plan.json', {
        'output_root': str(root / 'campaign'), 'model': str(model),
        'distributed_campaign': {}, 'execution': _execution(),
        'calibration_input': {'path': str(calib), 'sha256': 'a' * 64}})
    prepared, prepared_sha = _json_file(root, 'prepared.json', {
        'formats_by_qname': {name: [fmt] for name, fmt in files},
        'production_cache': {'path': str(cache), 'sha256': hashlib.sha256(cache.read_bytes()).hexdigest()}})
    entries = [{'path': str(head), 'offset': 0, 'bytes': 100, 'sha256': None}]
    phases = [{'name': 'head', 'bytes': 100, 'cumulative_bytes': 100}]
    scope = {'fixture': 'exec-cli'}
    for layer in LAYERS:
        entries.append({'path': str(model / f'layer-{layer}.safetensors'),
                        'offset': 0, 'bytes': 200, 'sha256': None})
        phases.append({'name': f'layer-{layer}', 'bytes': 200, 'cumulative_bytes': 300 + 200 * layer})
    parent, parent_sha = _json_file(root, 'parent.json', {
        'schema': 'prismaquant.prismabuild.data_manifest.v1', 'produced_by': {'plan': plan},
        'mount_prefix': '/mnt/shared', 'entries': entries, 'entry_count': len(entries),
        'total_bytes': phases[-1]['cumulative_bytes'],
        'annotations': {'campaign_scope': scope, 'layers': LAYERS, 'phases': phases,
                        'argv': ['python3', '-m', 'prismaquant.joint_adjoint_capture',
                                 '--prepared', prepared, '--prepared-sha256', prepared_sha]}})
    derivation, _ = _json_file(root, 'derivation.json', {'chunk_target_bytes': 200,
        'stride': 2, 'ram_window_gib': 160, 'max_resident_consumers': 2})
    partition, _ = _json_file(root, 'partition.json', {'windows_by_layer': dict.fromkeys(LAYERS, 2)})
    adjoint = root / 'adjoint-space'
    entry_dir = adjoint / 'entries'
    entry_dir.mkdir(parents=True)
    session = {'generation': 'fixture-gen-862', 'run_identity_sha256': 'cd' * 32}
    batches = range(3)
    zeros = torch.zeros(2, 4)
    boundaries = {}
    for layer in LAYERS:
        boundaries[str(layer)] = []
        for batch in batches:
            slot = f'boundary-{batch}-{layer}'
            ref = write_exact_activation_cache_entry(
                entry_dir, f'{slot}-at-{layer}', zeros,
                identity={'session': session, 'slot': slot, 'kind': 'boundary',
                          'coordinates': {'batch': batch, 'boundary': layer, 'probe': None}},
                max_tensor_bytes=1 << 20, max_file_bytes=1 << 20)
            boundaries[str(layer)].append(exact_entry_record(ref))
    keys = [(probe, batch) for probe in range(2) for batch in batches]
    checkpoints = [write_adjoint_checkpoint(
        adjoint, boundary=layer, session=dict(session, kind='adjoint_checkpoint'),
        cotangents=dict.fromkeys(keys, zeros),
        shared_adjoint={key: {'scale': 1.0} for key in keys},
        shared_pass={batch: {'mask': [0, 1]} for batch in batches}) for layer in (2, 4)]
    receipt, _ = _json_file(adjoint, 'adjoint-capture.json', {
        'schema': ADJOINT_CAPTURE_SCHEMA, 'status': 'complete', 'checkpoints': checkpoints,
        'run_identity': {'plan_sha256': plan_sha, 'prepared_sha256': prepared_sha,
                         'campaign_scope': scope},
        'stride': {'value': 2, 'source': None, 'boundaries': [4, 2], 'max_chain_layers': 1},
        'boundary_storage': {'session': session, 'directory': str(entry_dir),
                             'policy': {'prefetch_batches': 2}}, 'boundary_entries': boundaries})
    return root, ('--plan', plan, '--plan-sha256', plan_sha, '--prepared', prepared,
                  '--prepared-sha256', prepared_sha, '--parent-manifest', parent,
                  '--parent-manifest-sha256', parent_sha, '--derivation', derivation,
                  '--partition', partition, '--adjoint-receipt', receipt,
                  '--executable-readsets', '--source-layers-prefix', 'model.layers.')


@pytest.fixture
def generator_run(tmp_path, monkeypatch, generator_inputs):
    root, inputs = generator_inputs
    metadata = tmp_path / 'metadata-generation'
    out = tmp_path / 'submission'
    argv = [*inputs, '--metadata-root', str(metadata)]
    assert submission.main(['regenerate', *argv, '--out', str(out), '--mount-prefix', str(root)]) == 0
    declaration = json.loads((out / 'template.json').read_bytes())
    return metadata, [*argv, '--produced-output'], admitted_owner(tmp_path, declaration, monkeypatch)


def admitted_owner(tmp_path, declaration, monkeypatch):
    binding = publish_document(tmp_path / 'declaration.json', declaration)
    record = tmp_path / 'record'; record.mkdir()
    producer = {'schema': 'prismaquant.flux_result_producer.v1', 'job_id': '123',
        'record_dir': str(record), 'launch_sha256': 'a' * 64,
        'argv': ['fixture', '--produced-declaration', binding['path'],
            '--produced-declaration-sha256', binding['sha256']]}
    monkeypatch.setattr(native_results, 'execution_context', lambda: producer)
    register = selected_publications(monkeypatch)
    # The only terminal publication seam. Scientific metadata below is real.
    from prismaquant.stage_a_produced_output import BoundaryProducedPublication
    monkeypatch.setattr(BoundaryProducedPublication, 'finalize', lambda pub, *a, **k: register(pub))
    return producer


def _files_under(root):
    return {str(path): path.read_bytes() for path in root.rglob('*') if path.is_file()}


def test_the_generator_commits_every_file_it_writes(generator_run):
    metadata, argv, producer = generator_run
    io.reset_preparation_publications_for_tests()
    try:
        assert regen.main(argv) == 0
        publication = io._BOUND[producer['launch_sha256']]
        assert [batch['kind'] for batch in publication.batches] == ['manifests', 'records']
        index_path = Path(producer['record_dir']) / 'produced' / 'index.json'
        assert index_path.is_file()
        entries = [entry for batch in publication.batches
            for entry in read_bound_document(batch['ref'])['entries']]
        written = _files_under(metadata)
        assert written and {entry['path'] for entry in entries} == set(written)
        for entry in entries:
            raw = written[entry['path']]
            assert entry['bytes'] == len(raw)
            assert entry['sha256'] == hashlib.sha256(raw).hexdigest()
        before = list(publication.batches)
        assert regen.main(argv) == 0
        assert publication.batches == before and _files_under(metadata) == written
    finally:
        io.reset_preparation_publications_for_tests()


def test_composed_generator_defers_finalization_until_launch_recipe(generator_run):
    from prismaquant.stage_a_produced_output import decode_produced_document
    metadata, argv, producer = generator_run
    io.reset_preparation_publications_for_tests()
    try:
        assert regen.main(argv, finalize_publication=False) == 0
        publication = io._BOUND[producer['launch_sha256']]
        index_path = Path(producer['record_dir']) / 'produced' / 'index.json'
        assert not index_path.exists()
        generated = _files_under(metadata)
        assert generated and (metadata / 'records' / 'records.json').is_file()
        launch = metadata / 'launch.json'
        payload = b'{"known": "enclosing preparation launch"}\n'
        assert io.publish_files(publication, 'launch', [(launch, payload, 'launch')]) == [launch]
        publication.finalize(Path(producer['record_dir']) / 'produced-result.json')
        index = decode_produced_document(index_path.read_bytes())
        assert index['groups'] == [publication.publication._groups[key]
                                  for key in sorted(publication.publication._groups)]
        entries = [entry for binding in index['groups']
                   for entry in read_bound_document(binding)['entries']]
        expected = {**generated, str(launch): payload}
        assert {entry['path'] for entry in entries} == set(expected)
        for entry in entries:
            raw = expected[entry['path']]
            assert Path(entry['path']).read_bytes() == raw
            assert entry['sha256'] == hashlib.sha256(raw).hexdigest()
            assert entry['bytes'] == len(raw)
    finally:
        io.reset_preparation_publications_for_tests()


def test_a_bound_publication_refuses_before_writing(tmp_path, monkeypatch):
    metadata = tmp_path / 'metadata'
    declaration = io.build_preparation_template(metadata_root=metadata,
        payload_max_bytes=io.preparation_payload_ceiling(1))
    admitted_owner(tmp_path, declaration, monkeypatch)
    io.reset_preparation_publications_for_tests()
    try:
        with pytest.raises(io.PreparationPublicationRefused, match='metadata root differs'):
            io.bind_preparation_publication(tmp_path / 'elsewhere', required=True)
        publication = io.bind_preparation_publication(metadata, required=True)
        assert io.bind_preparation_publication(metadata, required=True) is publication
        outside = tmp_path / 'outside.json'
        with pytest.raises(io.PreparationPublicationRefused, match="outside the template"):
            io.publish_files(publication, 'stray', [(outside, b'known bytes', 'stray')])
        assert not outside.exists()
        metadata.mkdir()
        inside = metadata / 'a.json'
        assert io.publish_files(publication, 'one', [(inside, b'independent A', 'a')]) == [inside]
        assert inside.read_bytes() == b'independent A'
        with pytest.raises(io.PreparationPublicationRefused, match='once per launch'):
            io.publish_files(publication, 'one', [(metadata / 'b.json', b'independent B', 'b')])
        assert not (metadata / 'b.json').exists()
    finally:
        io.reset_preparation_publications_for_tests()


@pytest.mark.parametrize('replace', [False, True])
def test_preparation_retains_first_writer_identity_until_commit(tmp_path, monkeypatch, replace):
    from prismaquant import cost_stage_checkpoint as writer
    from prismaquant.stage_a_produced_output import BoundaryProducedPublicationFailed
    metadata = tmp_path / 'metadata'
    declaration = io.build_preparation_template(metadata_root=metadata,
        payload_max_bytes=io.preparation_payload_ceiling(1))
    admitted_owner(tmp_path, declaration, monkeypatch)
    io.reset_preparation_publications_for_tests()
    actual = writer.publish_new_bytes
    saved = metadata / 'first-original'
    def publish(path, payload, **kwargs):
        result = actual(path, payload, **kwargs)
        if replace and path.name == 'first.json':
            path.rename(saved)
            path.write_bytes(payload)
        return result
    monkeypatch.setattr(writer, 'publish_new_bytes', publish)
    files = [(metadata / 'first.json', b'independent metadata one', 'first'),
             (metadata / 'second.json', b'independent metadata two', 'second')]
    try:
        publication = io.bind_preparation_publication(metadata, required=True)
        if replace:
            with pytest.raises(BoundaryProducedPublicationFailed, match='writer destination identity changed'):
                io.publish_files(publication, 'known', files)
            assert saved.read_bytes() == files[0][0].read_bytes() == files[0][1]
            assert not publication.publication._groups
        else:
            assert io.publish_files(publication, 'known', files) == [path for path, _, _ in files]
            rows = read_bound_document(publication.batches[0]['ref'])['entries']
            assert [Path(row['path']).read_bytes() for row in rows] == [raw for _, raw, _ in files]
            assert [row['sha256'] for row in rows] == [hashlib.sha256(raw).hexdigest() for _, raw, _ in files]
    finally:
        io.reset_preparation_publications_for_tests()


@pytest.mark.parametrize('replacement', ['directory', 'symlink'])
def test_preparation_parent_replacement_precedes_second_write(tmp_path, monkeypatch, replacement):
    from prismaquant import cost_stage_checkpoint as writer
    metadata = tmp_path / 'metadata'
    declaration = io.build_preparation_template(metadata_root=metadata,
        payload_max_bytes=io.preparation_payload_ceiling(1))
    admitted_owner(tmp_path, declaration, monkeypatch)
    io.reset_preparation_publications_for_tests()
    original, foreign = tmp_path / 'original', tmp_path / 'foreign'
    foreign.mkdir()
    (foreign / 'sentinel').write_bytes(b'foreign bytes')
    actual = writer.publish_new_bytes
    before = {}
    def publish(path, payload, **kwargs):
        result = actual(path, payload, **kwargs)
        if path.name == 'first.json':
            metadata.rename(original)
            if replacement == 'directory':
                metadata.mkdir()
                (metadata / 'sentinel').write_bytes(b'replacement bytes')
            else:
                metadata.symlink_to(foreign, target_is_directory=True)
            before.update(original=_files_under(original), foreign=_files_under(foreign), replaced=_files_under(metadata))
        return result
    monkeypatch.setattr(writer, 'publish_new_bytes', publish)
    try:
        publication = io.bind_preparation_publication(metadata, required=True)
        with pytest.raises((OSError, ValueError, RuntimeError)):
            io.publish_files(publication, 'known', [(metadata / 'first.json', b'first', 'first'),
                                                   (metadata / 'second.json', b'second', 'second')])
        assert not publication.publication._groups and before
        assert _files_under(original) == before['original']
        assert _files_under(foreign) == before['foreign']
        assert _files_under(metadata) == before['replaced']
    finally:
        io.reset_preparation_publications_for_tests()
