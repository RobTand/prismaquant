from __future__ import annotations

import fcntl
import multiprocessing
from pathlib import Path

import pytest

from prismaquant import cost_stage_checkpoint, shipcard
from prismaquant.shipcard_slots import make_record
import json
from prismaquant.shipcard import allocator_achieved_bpp, build_shipcard, load_shipcard, open_shipcard, verify
import struct
from prismaquant.shipcard import fill_slot


@pytest.fixture
def artifact(tmp_path):
    artifact = tmp_path / "exported"
    artifact.mkdir()
    (artifact / "config.json").write_text('{"model_type": "qwen3"}')
    (artifact / "model-00001-of-00001.safetensors").write_bytes(b"weights")
    return artifact


def _slot_record(card, slot):
    arm = slot.split(".")[-1]
    return make_record(
        slot=slot, tool="shipcard persistence audit", passed=False,
        metrics={"arm": arm, "enforce_eager": arm == "eager"},
        model_sha=card["model_sha"], detail="Recorded refusal; no serve performed",
    )


def _writer(path, operation, role, record, first_ready, second_boundary,
            release_first, release_second, results):
    target = Path(path)
    publication_name = "_publish_shipcard" if hasattr(shipcard, "_publish_shipcard") else "write_shipcard"
    real_write, real_load, real_flock = (
        getattr(shipcard, publication_name), shipcard.load_shipcard, fcntl.flock,
    )

    def write_card(destination, card, *args):
        if Path(destination) == target:
            ready, release = ((first_ready, release_first) if role == "first"
                              else (second_boundary, release_second))
            ready.set()
            if not release.wait(timeout=30):
                raise RuntimeError(f"{role} writer was not released")
        return real_write(destination, card, *args)

    def load_card(source):
        card = real_load(source)
        if role == "second" and Path(source) == target:
            second_boundary.set()
        return card

    def acquire_lock(descriptor, operation):
        if role == "second" and operation & fcntl.LOCK_EX:
            second_boundary.set()
        return real_flock(descriptor, operation)

    setattr(shipcard, publication_name, write_card)
    shipcard.load_shipcard = load_card
    fcntl.flock = acquire_lock
    try:
        if operation == "fill":
            slot = "native_export.eager" if role == "first" else "native_export.graph"
            value = shipcard.fill_slot(target, slot, record)
        else:
            value = shipcard.open_shipcard(target.parent, build={"writer": role})
        results.put((role, "accepted", value))
    except ValueError as exc:
        results.put((role, "refused", str(exc)))
    except BaseException as exc:
        results.put((role, "error", repr(exc)))
        raise


def _race(path, operation, records):
    context = multiprocessing.get_context("spawn")
    first_ready, second_boundary = context.Event(), context.Event()
    release_first, release_second = context.Event(), context.Event()
    results = {role: context.Queue() for role in ("first", "second")}
    workers = [context.Process(
        target=_writer,
        args=(path, operation, role, records.get(role), first_ready, second_boundary,
              release_first, release_second, results[role]),
    ) for role in ("first", "second")]
    try:
        workers[0].start()
        assert first_ready.wait(timeout=30), "first writer did not reach publication"
        workers[1].start()
        assert second_boundary.wait(timeout=30), "second writer reached no read/lock boundary"
        release_first.set()
        first = results["first"].get(timeout=30)
        assert first[:2] == ("first", "accepted"), first
        release_second.set()
        second = results["second"].get(timeout=30)
        assert second[0] == "second", second
        for worker in workers:
            worker.join(timeout=10)
            assert not worker.is_alive(), "shipcard writer did not finish"
            assert worker.exitcode == 0
        return first, second
    finally:
        release_first.set()
        release_second.set()
        for worker in workers:
            if worker.pid is None:
                continue
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=5)
            if worker.is_alive():
                worker.kill()
                worker.join(timeout=5)
            worker.close()
        for channel in results.values():
            channel.close()
            channel.join_thread()


def test_concurrent_slot_fills_preserve_both_acknowledged_records(artifact):
    card = shipcard.open_shipcard(artifact)
    path = artifact / shipcard.SHIPCARD_FILENAME
    shipcard.ensure_optional_slot(path, "native_export.graph")
    records = {role: _slot_record(card, slot) for role, slot in (
        ("first", "native_export.eager"), ("second", "native_export.graph"),
    )}

    first, second = _race(path, "fill", records)

    assert first[1] == second[1] == "accepted"
    stored = shipcard.load_shipcard(path)
    assert stored["slots"]["native_export.eager"] == records["first"]
    assert stored["slots"]["native_export.graph"] == records["second"]


def test_concurrent_initial_open_refuses_a_second_default_writer(artifact):
    path = artifact / shipcard.SHIPCARD_FILENAME

    first, second = _race(path, "open", {})

    assert first[1] == "accepted"
    assert second[1] == "refused", second
    assert "already exists" in second[2]
    assert shipcard.load_shipcard(path)["build"]["writer"] == "first"


def test_sequential_fills_preserve_identity_and_reserved_bytes(artifact):
    card = shipcard.open_shipcard(artifact)
    path = artifact / shipcard.SHIPCARD_FILENAME
    original_files = {entry.name for entry in artifact.iterdir()}
    original_sha = shipcard.compute_model_sha(artifact)
    original_bytes = shipcard.artifact_bytes(artifact)
    shipcard.ensure_optional_slot(path, "native_export.graph")
    for slot in ("native_export.eager", "native_export.graph"):
        record = _slot_record(card, slot)
        shipcard.fill_slot(path, slot, record)
        assert shipcard.load_shipcard(path)["slots"][slot] == record
    assert {entry.name for entry in artifact.iterdir()} == original_files
    assert shipcard.compute_model_sha(artifact) == original_sha
    assert shipcard.artifact_bytes(artifact) == original_bytes
    assert path.stat().st_size == shipcard.SHIPCARD_RESERVED_BYTES


def test_existing_card_refuses_default_open_and_allows_explicit_overwrite(artifact):
    shipcard.open_shipcard(artifact, build={"writer": "original"})
    path = artifact / shipcard.SHIPCARD_FILENAME
    before = path.read_bytes()
    with pytest.raises(ValueError, match="already exists"):
        shipcard.open_shipcard(artifact, build={"writer": "replacement"})
    assert path.read_bytes() == before
    shipcard.open_shipcard(artifact, build={"writer": "replacement"}, overwrite=True)
    assert shipcard.load_shipcard(path)["build"]["writer"] == "replacement"


@pytest.mark.parametrize("failure", ["file_fsync", "replace"])
def test_failed_publication_preserves_card_and_file_roster(artifact, monkeypatch, failure):
    card = shipcard.open_shipcard(artifact)
    path = artifact / shipcard.SHIPCARD_FILENAME
    before = path.read_bytes()
    before_files = {entry.name for entry in artifact.iterdir()}
    before_sha = shipcard.compute_model_sha(artifact)
    record = _slot_record(card, "native_export.eager")

    def fail(*args, **kwargs):
        raise OSError("injected publication failure")

    with monkeypatch.context() as patch:
        patch.setattr(cost_stage_checkpoint.os,
                      "fsync" if failure == "file_fsync" else "replace", fail)
        with pytest.raises(OSError, match="injected publication failure"):
            shipcard.fill_slot(path, "native_export.eager", record)

    assert path.read_bytes() == before
    assert {entry.name for entry in artifact.iterdir()} == before_files
    assert shipcard.compute_model_sha(artifact) == before_sha
    shipcard.fill_slot(path, "native_export.eager", record)
    assert shipcard.load_shipcard(path)["slots"]["native_export.eager"] == record


def test_readers_observe_complete_old_or_new_card_at_publication(artifact, monkeypatch):
    import os
    import stat

    old = shipcard.open_shipcard(artifact)
    path = artifact / shipcard.SHIPCARD_FILENAME
    record = _slot_record(old, "native_export.eager")
    real_replace, real_fsync = os.replace, os.fsync
    sequence = []

    def fsync(descriptor):
        sequence.append("directory_fsync" if stat.S_ISDIR(os.fstat(descriptor).st_mode)
                        else "file_fsync")
        return real_fsync(descriptor)

    def replace(source, destination):
        assert Path(destination) == path
        assert shipcard.load_shipcard(path) == old
        assert sequence == ["file_fsync"]
        real_replace(source, destination)
        assert shipcard.load_shipcard(path)["slots"]["native_export.eager"] == record
        sequence.append("replace")

    monkeypatch.setattr(cost_stage_checkpoint.os, "fsync", fsync)
    monkeypatch.setattr(cost_stage_checkpoint.os, "replace", replace)
    acknowledged = shipcard.fill_slot(path, "native_export.eager", record)

    assert sequence == ["file_fsync", "replace", "directory_fsync"]
    assert shipcard.load_shipcard(path) == acknowledged
    assert path.stat().st_size == shipcard.SHIPCARD_RESERVED_BYTES


def test_failed_mutation_does_not_publish_partial_state(artifact):
    shipcard.open_shipcard(artifact)
    path = artifact / shipcard.SHIPCARD_FILENAME
    before = path.read_bytes()

    def refuse(card):
        card["build"]["unacknowledged"] = True
        raise ValueError("refused mutation")

    with pytest.raises(ValueError, match="refused mutation"):
        shipcard.update_shipcard(path, refuse)
    assert path.read_bytes() == before


def test_optional_slot_noop_preserves_existing_bytes_and_inode(artifact):
    shipcard.open_shipcard(artifact)
    path = artifact / shipcard.SHIPCARD_FILENAME
    slot = next(iter(shipcard.OPTIONAL_SLOTS))
    shipcard.ensure_optional_slot(path, slot)
    before, inode = path.read_bytes(), path.stat().st_ino

    assert slot in shipcard.ensure_optional_slot(path, slot)["slots"]
    assert path.read_bytes() == before
    assert path.stat().st_ino == inode


def test_directory_fsync_failure_reports_error_after_complete_replacement(artifact, monkeypatch):
    import os
    import stat

    card = shipcard.open_shipcard(artifact)
    path = artifact / shipcard.SHIPCARD_FILENAME
    before_files = {entry.name for entry in artifact.iterdir()}
    record = _slot_record(card, "native_export.eager")
    real_fsync = os.fsync

    def fsync(descriptor):
        if stat.S_ISDIR(os.fstat(descriptor).st_mode):
            raise OSError("directory durability not acknowledged")
        return real_fsync(descriptor)

    with monkeypatch.context() as patch:
        patch.setattr(cost_stage_checkpoint.os, "fsync", fsync)
        with pytest.raises(OSError, match="durability not acknowledged"):
            shipcard.fill_slot(path, "native_export.eager", record)

    assert shipcard.load_shipcard(path)["slots"]["native_export.eager"] == record
    assert {entry.name for entry in artifact.iterdir()} == before_files
    shipcard.fill_slot(path, "native_export.eager", record)
    assert path.stat().st_size == shipcard.SHIPCARD_RESERVED_BYTES


def _pause_staged_writer(path, record, staged, release):
    real_replace = cost_stage_checkpoint.os.replace

    def replace(source, destination):
        if Path(destination) == Path(path):
            staged.set()
            if not release.wait(timeout=30):
                raise RuntimeError("staged writer was not released")
        return real_replace(source, destination)

    cost_stage_checkpoint.os.replace = replace
    shipcard.fill_slot(path, "native_export.eager", record)


def test_staging_and_killed_writer_refuse_identity_until_explicit_repair(artifact):
    old = shipcard.open_shipcard(artifact)
    path = artifact / shipcard.SHIPCARD_FILENAME
    expected_sha = shipcard.compute_model_sha(artifact)
    record = _slot_record(old, "native_export.eager")
    context = multiprocessing.get_context("spawn")
    staged, release = context.Event(), context.Event()
    worker = context.Process(target=_pause_staged_writer,
                             args=(path, record, staged, release))
    try:
        worker.start()
        assert staged.wait(timeout=30), "writer did not stage complete card bytes"
        stages = list(artifact.glob("shipcard.json.tmp*"))
        assert len(stages) == 1
        assert shipcard.load_shipcard(path) == old
        with pytest.raises(ValueError, match="shipcard publication incomplete") as active:
            shipcard.compute_model_sha(artifact)
        assert str(stages[0]) in str(active.value)

        worker.kill()
        worker.join(timeout=10)
        assert not worker.is_alive() and worker.exitcode != 0
        assert shipcard.load_shipcard(path) == old
        with pytest.raises(ValueError, match="shipcard publication incomplete"):
            shipcard.compute_model_sha(artifact)
        with pytest.raises(ValueError, match="shipcard publication incomplete"):
            shipcard.fill_slot(path, "native_export.eager", record)
        assert stages[0].is_file(), "ambiguous residue must not be deleted automatically"

        stages[0].unlink()
        assert shipcard.compute_model_sha(artifact) == expected_sha
        shipcard.fill_slot(path, "native_export.eager", record)
        assert shipcard.load_shipcard(path)["slots"]["native_export.eager"] == record
        assert shipcard.compute_model_sha(artifact) == expected_sha
        assert not list(artifact.glob("shipcard.json.tmp*"))
    finally:
        if worker.pid is not None:
            if worker.is_alive():
                worker.kill()
            worker.join(timeout=10)
            worker.close()


@pytest.mark.parametrize("relative", [
    "runtime.tmp", "shipcard.json.tmp-model-input", "nested/shipcard.json.tmphost123",
])
def test_other_auxiliary_paths_remain_content_bound(artifact, relative):
    shipcard.open_shipcard(artifact)
    before = shipcard.compute_model_sha(artifact)
    auxiliary = artifact / relative
    auxiliary.parent.mkdir(parents=True, exist_ok=True)
    auxiliary.write_bytes(b"runtime input remains bound")
    assert shipcard.compute_model_sha(artifact) != before


# Moved from test_shipcard_claimed_rate_audit (PQ #6031).
@pytest.mark.parametrize('value', [-1.0, float('nan'), float('inf'), True])
def test_invalid_bpp_cannot_pass_build_replay(value):
    card = {'build': {'achieved_bpp': {
        'value': value,
        'source': 'layer_config.json:achieved_bits',
        'cross_check': {'verdict': 'not_applicable'},
    }}}
    problems = verify(card, required=[])
    assert any('bpp' in problem.lower() for problem in problems), problems


@pytest.mark.parametrize('value', [4.75, None])
def test_valid_or_absent_bpp_remains_accepted(value):
    assert verify({'build': {'achieved_bpp': {'value': value}}}, required=[]) == []


@pytest.mark.parametrize('value', [-1.0, 'NaN', 'Infinity', True])
def test_invalid_bpp_is_refused_at_recipe_intake(tmp_path, value):
    recipe = tmp_path / 'layer_config.json'
    recipe.write_text(json.dumps({
        'model.layers.0.mlp.up_proj': {'bits': 4},
        '__prismaquant__': {'achieved_bits': value},
    }))
    with pytest.raises(ValueError):
        allocator_achieved_bpp(recipe)


@pytest.mark.parametrize('value', [4.75, None])
def test_recipe_intake_keeps_valid_or_absent_bpp(tmp_path, value):
    recipe = tmp_path / 'layer_config.json'
    recipe.write_text(json.dumps({
        'model.layers.0.mlp.up_proj': {'bits': 4},
        '__prismaquant__': {'achieved_bits': value},
    }))
    result = allocator_achieved_bpp(recipe)
    assert result['value'] == value
    assert result['cross_check']['verdict'] == 'not_applicable'


INVALID_RATES = [0, -1.0, float('nan'), float('inf'), float('-inf'), True, False,
                 '4.75', 'NaN', 'Infinity', [], {}]


@pytest.mark.parametrize('value', INVALID_RATES)
@pytest.mark.parametrize('source', ['allocator', 'selected', 'knee'])
def test_all_rate_claim_sources_refuse_invalid_numbers(tmp_path, source, value):
    recipe = tmp_path / 'layer_config.json'
    metadata = {}
    if source == 'allocator':
        metadata['achieved_bits'] = value
    elif source == 'selected':
        metadata.update(selected_by='validated-surrogate', selected_achieved_bits=value,
                        achieved_bits=4.75)
    else:
        (tmp_path / 'pareto.knees.json').write_text(json.dumps({
            'primary': 'log_error', 'log_error': {'achieved_bits': value},
        }))
    recipe.write_text(json.dumps({
        'model.layers.0.mlp.up_proj': {'bits': 4}, '__prismaquant__': metadata,
    }))
    with pytest.raises(ValueError, match='bpp'):
        allocator_achieved_bpp(recipe)


@pytest.mark.parametrize('value', INVALID_RATES)
@pytest.mark.parametrize('constructor', [build_shipcard, open_shipcard])
def test_build_intake_refuses_invalid_rate_before_writing(tmp_path, value, constructor):
    root = tmp_path / 'artifact'
    root.mkdir()
    (root / 'config.json').write_text(json.dumps({'model_type': 'fixture'}))
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    with pytest.raises(ValueError, match='bpp'):
        constructor(root, build={'achieved_bpp': {'value': value}})
    assert {p.name: p.read_bytes() for p in root.iterdir()} == before


@pytest.fixture(scope='module')
def saved_card(tmp_path_factory):
    return json.dumps(open_shipcard(tmp_path_factory.mktemp('artifact')))


@pytest.mark.parametrize('value', INVALID_RATES)
def test_saved_build_refuses_invalid_rate_on_replay(tmp_path, saved_card, value):
    card = json.loads(saved_card)
    card['build']['achieved_bpp'] = {'value': value, 'cross_check': {'verdict': 'not_applicable'}}
    path = tmp_path / 'replayed.json'
    path.write_text(json.dumps(card))
    assert any('bpp' in problem.lower() for problem in verify(load_shipcard(path), required=[]))


@pytest.mark.parametrize('value', [4, 4.75, None])
@pytest.mark.parametrize('source', ['allocator', 'selected', 'knee'])
def test_rate_sources_preserve_valid_or_absent_claims(tmp_path, source, value):
    recipe = tmp_path / 'layer_config.json'
    metadata = {}
    if source == 'allocator':
        metadata['achieved_bits'] = value
    elif source == 'selected':
        metadata.update(selected_by='validated-surrogate', selected_achieved_bits=value,
                        achieved_bits=-1.0)
    else:
        (tmp_path / 'pareto.knees.json').write_text(json.dumps({
            'log_error': {'achieved_bits': value},
        }))
    recipe.write_text(json.dumps({'__prismaquant__': metadata}))
    claim = allocator_achieved_bpp(recipe)
    assert claim['value'] == value
    assert claim['cross_check']['verdict'] == 'not_applicable'


@pytest.mark.parametrize("head", [False, True])
@pytest.mark.parametrize("with_population", [False, True])
def test_counted_shipcard_requires_positive_integer_denominator(tmp_path, head, with_population):
    scope = "body_and_head_assignment_tensor_payload" if head else "body_assignment_tensor_payload"
    claim = {"value": 4.75, "scope": scope,
             "quantizable_params": 512 if head else 256}
    build = {"achieved_bpp": claim}
    if with_population:
        build["quantizable_population"] = {"body": {"params": 256}, "head": {"params": 256, "mode": "selectable"}}
    card = open_shipcard(tmp_path, build=build)
    assert verify(card, required=[]) == []
    for bad in (-1, 0, True, 256.0, "256"):
        tampered = build | {"achieved_bpp": claim | {"quantizable_params": bad}}
        with pytest.raises(ValueError, match="quantizable_params must be a positive integer"):
            open_shipcard(tmp_path, build=tampered)
        assert any("quantizable_params must be a positive integer" in problem
                   for problem in verify(card | {"build": tampered}, required=[]))
        if with_population:
            population = build["quantizable_population"]
            for part in ("body", "head"):
                bad_population = population | {part: population[part] | {"params": bad}}
                tampered = build | {"quantizable_population": bad_population}
                with pytest.raises(ValueError, match="invalid quantizable population counts"):
                    open_shipcard(tmp_path, build=tampered)
                assert "invalid quantizable population counts" in verify(
                    card | {"build": tampered}, required=[])


# Moved from test_shipcard_external_path_audit (PQ #6031).
def _model(tmp_path):
    root = tmp_path / 'model'
    root.mkdir()
    (root / 'config.json').write_text(json.dumps({'model_type': 'qwen3'}))
    header = json.dumps({
        'weight': {'dtype': 'F32', 'shape': [1], 'data_offsets': [0, 4]},
    }).encode()
    header += b' ' * (-len(header) % 8)
    (root / 'model.safetensors').write_bytes(
        struct.pack('<Q', len(header)) + header + struct.pack('<f', 1.0)
    )
    return root


@pytest.mark.parametrize('external', [False, True], ids=['canonical-control', 'external-red'])
def test_fill_uses_the_model_that_open_shipcard_attested(tmp_path, external):
    root = _model(tmp_path)
    path = tmp_path / 'records' / 'shipcard.json' if external else root / 'shipcard.json'
    card = open_shipcard(root, shipcard_path=path)
    record = {
        'slot': 'native_export.eager',
        'model_sha': card['model_sha'],
        'passed': False,
        'detail': 'Persistence fixture. No serve ran.',
    }
    fill_slot(path, 'native_export.eager', record)
    assert load_shipcard(path)['slots']['native_export.eager'] == record


def test_external_card_checks_its_artifact_when_parent_is_another_artifact(tmp_path):
    root = _model(tmp_path)
    records = tmp_path / 'records'
    records.mkdir()
    other = _model(records)
    path = other / 'shipcard.json'
    card = open_shipcard(root, shipcard_path=path)
    record = {'model_sha': card['model_sha'], 'passed': False}
    fill_slot(path, 'native_export.eager', record)
    assert load_shipcard(path)['slots']['native_export.eager'] == record


def test_historical_external_card_uses_its_bound_artifact(tmp_path):
    from prismaquant.shipcard import write_shipcard

    root = _model(tmp_path)
    path = tmp_path / 'records' / 'shipcard.json'
    card = open_shipcard(root, shipcard_path=path)
    card.pop('external_artifact', None)
    write_shipcard(path, card)
    record = {'model_sha': card['model_sha'], 'passed': False}
    fill_slot(path, 'native_export.eager', record)
    assert load_shipcard(path)['slots']['native_export.eager'] == record


@pytest.mark.parametrize('change', ['weights', 'config', 'model_dir'])
def test_external_card_refuses_changed_or_wrong_artifact(tmp_path, change):
    from prismaquant.shipcard import write_shipcard

    root = _model(tmp_path)
    path = tmp_path / 'records' / 'shipcard.json'
    card = open_shipcard(root, shipcard_path=path)
    if change == 'weights':
        weights = root / 'model.safetensors'
        raw = weights.read_bytes()
        weights.write_bytes(raw[:-4] + struct.pack('<f', 2.0))
    elif change == 'config':
        (root / 'config.json').write_text(json.dumps({'model_type': 'changed'}))
    else:
        other_parent = tmp_path / 'other'
        other_parent.mkdir()
        other = _model(other_parent)
        (other / 'config.json').write_text(json.dumps({'model_type': 'other'}))
        open_shipcard(other)
        card['model_dir'] = str(other)
        write_shipcard(path, card)
    before = path.read_bytes()
    with pytest.raises(ValueError):
        fill_slot(path, 'native_export.eager', {'model_sha': card['model_sha'], 'passed': False})
    assert path.read_bytes() == before
    assert load_shipcard(path)['slots']['native_export.eager'] is None


def test_copied_canonical_card_checks_the_copy(tmp_path):
    import shutil

    root = _model(tmp_path)
    card = open_shipcard(root)
    copied = tmp_path / 'copied'
    shutil.copytree(root, copied)
    weights = root / 'model.safetensors'
    raw = weights.read_bytes()
    weights.write_bytes(raw[:-4] + struct.pack('<f', 2.0))
    record = {'model_sha': card['model_sha'], 'passed': False}
    fill_slot(copied / 'shipcard.json', 'native_export.eager', record)
    assert load_shipcard(copied / 'shipcard.json')['slots']['native_export.eager'] == record
