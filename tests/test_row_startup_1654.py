"""Verify that a row reads each projected source weight on its reader (PQ #1654)."""
from __future__ import annotations

from importlib.metadata import version
import json
from pathlib import Path
from shutil import copytree
from types import SimpleNamespace

import pytest
import torch

from prismaquant import tessera_cell_measurement as cell_measurement

COLUMNS, OUTPUT_FEATURES, ROWS = 256, 8, 4
UNITS = ("model.layers.0.a", "model.layers.0.b", "model.layers.1.c")
LOAD_POLICY = dict(schema="prismaquant.verified_activation_load.v1",
                   max_buffer_bytes=1 << 20, max_scratch_bytes=1 << 20)


@pytest.fixture(scope="module")
def capture(tmp_path_factory):
    from safetensors.torch import save_file
    from prismaquant import tessera_calibration_cache as cc, tessera_campaign as campaign
    from prismaquant.model_profiles import DefaultProfile

    root = tmp_path_factory.mktemp("row-capture")
    source = root / "source"
    source.mkdir()
    (source / "config.json").write_text("{}")
    save_file({name + ".weight": weight for name, weight in REAL.items()},
              str(source / "model.safetensors"))
    args = SimpleNamespace(model=str(source), nsamples=32, seqlen=512, seed=0, layer_stride=1)
    calibration = campaign.th.calibration_identity("one draw", [torch.ones(1, 256, dtype=torch.long)],
        fit_tokens=ROWS, source="wikitext-2-raw-v1/train", split_role="calibration",
        model=args.model, seed=args.seed, nsamples=args.nsamples, seqlen=args.seqlen, fit_tokens_min=ROWS)
    runtime = dict(torch=torch.__version__, cuda=torch.version.cuda, transformers=version("transformers"))
    contract = dict(schema="prismaquant.streaming_initialization.v1", status="completed",
        scope="streamed_text_source_forward", transformers_version=runtime["transformers"],
        model_class="SyntheticSource", dtype="torch.bfloat16", layers_prefix="model.layers.",
        num_layers=2, persistent_tensors=3, derived_buffers=0,
        state_sha256="a" * 64, source_map_sha256="b" * 64)
    census = campaign.calibration_census(dict.fromkeys(UNITS, ROWS), dict(zip(UNITS, (3., 5., 7.))),
        args=args, groups=campaign.resolve_anchor_groups(UNITS, profile=DefaultProfile(), expert_members={}),
        dense_targets=UNITS, expert_targets=[], shapes={name: weight.shape for name, weight in REAL.items()},
        identity=calibration, model_load_contract=contract, attention_implementation="eager",
        capture_runtime=runtime)
    census_path = root / "census.json"
    census_path.write_text(json.dumps(census))
    canonical = cc.capture_identity(census_path, calibration=calibration, max_act_rows=ROWS,
        model_load_contract=contract, attention_implementation="eager")
    rng = torch.Generator().manual_seed(640)
    acts = {name: torch.randn(ROWS, COLUMNS, generator=rng) for name in UNITS}
    hessians = {name: rows.T @ rows + torch.eye(COLUMNS) for name, rows in acts.items()}
    manifest = Path(cc.publish_capture(root / "capture", census_path=census_path, identity=canonical,
        acts=acts, hessians=hessians, counts=census["counts"], maxima=census["max_abs"])["path"])
    return dict(manifest=manifest, capture=manifest.parent, census=census, canonical=canonical,
                calibration=calibration)


@pytest.fixture
def writable_capture(tmp_path, capture):
    root = tmp_path / "capture"
    copytree(capture["capture"], root)
    return {**capture, "capture": root, "manifest": root / capture["manifest"].name}


def _source_shard(tmp_path, tensor):
    from safetensors.torch import save_file

    root = tmp_path / "source"
    root.mkdir()
    save_file({"t": tensor}, str(root / "shard.safetensors"))
    return root, {"tensors": {"t": "shard.safetensors"}}, {"source_tensor": "t", "rows": 2, "cols": 8}


@pytest.mark.parametrize("release", [False, True])
def test_the_per_unit_check_is_the_serial_checks_comparison(tmp_path, release):
    from prismaquant import tessera_campaign as campaign

    tensor = torch.arange(16, dtype=torch.float32).reshape(2, 8).to(torch.bfloat16)
    root, source, unit = _source_shard(tmp_path, tensor)
    assert campaign._check_projected_unit(
        "u", unit, live=tensor.clone(), model_path=root, source=source,
        release_source_pages=release) is None
    changed = tensor.clone()
    changed[1, 3] += 1
    mismatch = campaign._check_projected_unit(
        "u", unit, live=changed, model_path=root, source=source,
        release_source_pages=release)
    assert mismatch.startswith("u (live (2, 8) torch.bfloat16 vs source t")
    with pytest.raises(RuntimeError) as serial:
        campaign._checked_projected_units({"s": {"u": unit}}, weights={"u": changed},
                                          model_path=root, source=source,
                                          release_source_pages=release)
    # The stream head's refusal names the unit exactly as the serial pass does.
    assert str(serial.value) == campaign.PROJECTED_BYTES_REFUSAL.format(units=mismatch)
    other_dtype = tensor.to(torch.float32)
    assert campaign._check_projected_unit(
        "u", unit, live=other_dtype, model_path=root, source=source) is not None


def test_the_stream_head_binds_the_projection_without_the_serial_pass(
        tmp_path, monkeypatch):
    from prismaquant import tessera_campaign as campaign
    from prismaquant import tessera_expert_projection as tep

    unit = {"source_tensor": "t", "rows": 2, "cols": 8}
    bound = {"s0": {"u1": dict(unit), "u2": dict(unit)}, "s1": {"u3": dict(unit)}}
    monkeypatch.setattr(tep, "bind_expert_projection", lambda producer, declared: bound)
    serial = []
    monkeypatch.setattr(campaign, "_checked_projected_units",
                        lambda *a, **k: serial.append(k.get("measured")) or {})
    population = SimpleNamespace(declared={"s0": ["u1", "u2"], "s1": ["u3"]})
    projection = {"schema": "carried", "producer": {"source": {"tensors": {}}}}
    kwargs = dict(weights={}, menus={}, model_path=str(tmp_path), cache_dir=tmp_path,
                  measured={"u1", "u3"}, projection=projection)
    carried, records = campaign._project_expert_population(population, check_units=False,
                                                           **kwargs)
    assert serial == []
    assert records == {"u1": unit, "u3": unit}
    assert carried == projection
    # The records are the unit set the serial pass would have read.
    assert records == campaign._measured_projected_units(bound, {"u1", "u3"})
    campaign._project_expert_population(population, **kwargs)
    assert serial == [{"u1", "u3"}]


def test_the_stream_heads_read_is_the_serial_checks_source_tensor(tmp_path):
    """What a stream-head reader prices is the tensor the serial check compares
    a snapshot against, so a snapshot that passed that check is these bytes."""
    from prismaquant import tessera_campaign as campaign
    from prismaquant.tessera_expert_projection import source_unit_weight

    tensor = torch.arange(16, dtype=torch.float32).reshape(2, 8).to(torch.bfloat16)
    root, source, unit = _source_shard(tmp_path, tensor)
    for release in (False, True):
        weight, done = campaign._read_projected_unit(
            "u", unit, model_path=root, source=source, release_source_pages=release)
        done()
        # Advising the pages away leaves the returned tensor intact: it is a copy.
        assert weight.dtype == tensor.dtype and torch.equal(weight, tensor)
        assert torch.equal(weight, source_unit_weight(root, source, unit))
        assert weight.is_contiguous() and weight.device.type == "cpu"
    # A snapshot view the serial check accepts is equal to that read.
    assert campaign._check_projected_unit("u", unit, live=tensor.clone(), model_path=root,
                                          source=source) is None


REAL = dict(zip(UNITS, (torch.full((OUTPUT_FEATURES, COLUMNS), float(i + 1),
                                   dtype=torch.bfloat16)
                        for i in range(len(UNITS)))))


def _loading_stream(state, weights, load_unit, *, bind=None, threads=2, batch_size=1):
    from prismaquant import tessera_calibration_cache as cc
    from prismaquant.tessera_row_stream import RowStream

    manifest = state["manifest"]
    return RowStream(capture_path=manifest, expected_sha256=cc.sha256(manifest),
                     expected_identity=state["canonical"], census=state["census"],
                     names=UNITS, policy=LOAD_POLICY, weights=weights,
                     hessian_identity=state["calibration"],
                     bind=bind or (lambda name, *, weight, **_tensors: (None, dict(
                         weight=bytes(weight.view(torch.uint16).numpy()).hex()))),
                     threads=threads, batch_size=batch_size, device="cpu", memo_capacity=1,
                     load_unit=load_unit)


def _placeholders(names):
    return {name: (torch.empty(REAL[name].shape, dtype=REAL[name].dtype, device="meta")
                   if name in names else REAL[name].clone()) for name in UNITS}


def test_a_placeholder_unit_is_read_once_on_a_reader_and_installed(monkeypatch, capture):
    import threading

    from prismaquant import tessera_calibration_cache as cc

    streamed = set(UNITS[1:])
    weights = _placeholders(streamed)
    events, consumer = [], threading.get_ident()
    original_entry = cc._verified_capture_entry

    def entry(path, name, **kwargs):
        events.append(("entry", name))
        return original_entry(path, name, **kwargs)

    def load(name):
        assert threading.get_ident() != consumer, "the source read ran on the consumer thread"
        assert name in streamed
        events.append(("load", name))
        return REAL[name].clone()

    monkeypatch.setattr(cc, "_verified_capture_entry", entry)
    stream = _loading_stream(capture, weights, load)
    stream.plan([[UNITS[1]], [UNITS[0]], [UNITS[2]], [UNITS[1]]])
    stream.admit(0)
    assert events.index(("load", UNITS[1])) < events.index(("entry", UNITS[1]))
    # Installed by the consumer before the encoder can ask for it.
    assert not weights[UNITS[1]].is_meta and torch.equal(weights[UNITS[1]], REAL[UNITS[1]])
    for index in (1, 2, 3):
        # Batch 3 is not adjacent to batch 0, so it re-reads the entry, and
        # never the source weight again.
        stream.admit(index)
    stream.finish()
    assert [event for event in events if event[0] == "load"] == [
        ("load", name) for name in sorted(streamed)]
    assert stream.stats["rereads"] == 1
    assert all(not value.is_meta and torch.equal(value, REAL[name])
               for name, value in weights.items())
    record = stream.execution_record()
    assert record["source_weight_reads"] == 2 and record["source_weight_read_seconds"] >= 0


def test_row_reread_refuses_a_replaced_capture_file(writable_capture):
    state = writable_capture
    weights = _placeholders(set())
    stream = _loading_stream(state, weights, None)
    unit = UNITS[0]
    try:
        stream.plan([[unit], [UNITS[1]], [UNITS[2]], [unit]])
        stream.admit(0)
        stream.admit(1)
        manifest = json.loads(state["manifest"].read_text())
        artifact = state["manifest"].parent / manifest["entries"][unit]["path"]
        replacement = artifact.with_suffix(".replacement")
        replacement.write_bytes(artifact.read_bytes())
        replacement.replace(artifact)
        before = {path: path.read_bytes() for path in state["capture"].rglob("*") if path.is_file()}
        stream.admit(2)
        with pytest.raises(RuntimeError) as error:
            stream.admit(3)
        assert str(error.value) == (
            f"{unit}: a second read of the capture entry disagrees with the first "
            "read's receipts, so the unit's inputs changed during this run")
        assert {path: path.read_bytes() for path in state["capture"].rglob("*") if path.is_file()} == before
        assert all(torch.equal(weight, REAL[name]) for name, weight in weights.items())
    finally:
        stream.close()


def test_placeholder_units_bind_the_receipts_of_the_snapshot_they_replace(capture):
    """The A/B at the row stream: one arm snapshots every weight, the other
    streams two of them; both bind the same bytes into the same receipts and
    leave the encoder the same tensors (PQ #1654)."""
    from prismaquant import tessera_campaign as campaign

    def bind(name, *, weight, inputs, hessian, source):
        return campaign._stream_unit_identity(
            name, weight=weight, inputs=inputs, hessian=hessian, source=source,
            menu=[], projected_unit=None, static_scales={})

    arms = {}
    for arm, streamed in (("snapshot", set()), ("stream", set(UNITS[1:]))):
        weights = _placeholders(streamed)
        stream = _loading_stream(capture, weights, lambda name: REAL[name].clone(), bind=bind)
        stream.plan([[name] for name in UNITS])
        for index in range(len(UNITS)):
            stream.admit(index)
        stream.finish()
        arms[arm] = (stream.unit_identities(), stream.load_execution(), weights)
    assert arms["snapshot"][0] == arms["stream"][0]
    assert arms["snapshot"][1] == arms["stream"][1]
    for name in UNITS:
        left, right = arms["snapshot"][2][name], arms["stream"][2][name]
        assert left.dtype == right.dtype and left.stride() == right.stride()
        assert torch.equal(left.view(torch.uint16), right.view(torch.uint16))


@pytest.mark.parametrize("wrong", ["shape", "dtype", "meta"])
def test_a_source_read_that_is_not_the_planned_tensor_is_refused(capture, wrong):
    weights = _placeholders({UNITS[0]})
    real = REAL[UNITS[0]]
    bad = {"shape": real[:OUTPUT_FEATURES // 2].clone(), "dtype": real.to(torch.float32),
           "meta": torch.empty(real.shape, dtype=real.dtype, device="meta")}[wrong]
    stream = _loading_stream(capture, weights, lambda _name: bad)
    stream.plan([[UNITS[0]]])
    with pytest.raises(RuntimeError, match="not the planned host tensor"):
        stream.admit(0)
    assert weights[UNITS[0]].is_meta
    stream.close()


def test_a_placeholder_without_a_reader_is_refused(capture):
    with pytest.raises(ValueError, match="require a load_unit reader"):
        _loading_stream(capture, _placeholders({UNITS[2]}), None)


def test_the_reader_reserves_a_placeholders_source_bytes(capture):
    weights = _placeholders({UNITS[2]})
    stream = _loading_stream(capture, weights, lambda name: REAL[name].clone())
    nbytes = REAL[UNITS[2]].numel() * REAL[UNITS[2]].element_size()
    assert stream.reader_reserve_bytes(UNITS[2]) == stream.reader_reserve_bytes(UNITS[0]) + nbytes
    stream.plan([[UNITS[2]]])
    stream.admit(0)
    # Once installed, a re-read reserves the entry only.
    assert stream.reader_reserve_bytes(UNITS[2]) == stream.reader_reserve_bytes(UNITS[0])
    stream.close()


def test_placeholders_batch_as_the_host_weights_they_stand_for():
    pending = [(name, "TESSERA_E4M3_K1", rung) for name in UNITS for rung in (1024, 2048)]
    host = {name: REAL[name] for name in UNITS}
    meta = _placeholders(set(UNITS))
    mixed = _placeholders({UNITS[1]})
    for batch_size in (1, 2, 4):
        expected = cell_measurement.compatible_batches(pending, weights=host, batch_size=batch_size)
        assert cell_measurement.compatible_batches(pending, weights=meta, batch_size=batch_size) == expected
        assert cell_measurement.compatible_batches(pending, weights=mixed, batch_size=batch_size) == expected


def test_the_preflight_lstats_on_the_io_engine_and_fails_in_name_order(monkeypatch, writable_capture):
    from prismaquant import io_engine
    from prismaquant import tessera_calibration_cache as cc

    state = writable_capture
    manifest = json.loads(state["manifest"].read_text())
    root, entries = state["manifest"].parent, manifest["entries"]
    submitted = []
    original = io_engine.ENGINE.submit

    def submit(fn, *args):
        submitted.append(fn)
        return original(fn, *args)

    monkeypatch.setattr(io_engine.ENGINE, "submit", submit)

    def preflight(entries):
        return cc.preflight_verified_capture_entries(
            root, entries, names=UNITS, policy=LOAD_POLICY, census=state["census"],
            max_rows=state["canonical"]["max_act_rows"])

    sizes = [(root / entries[name]["path"]).lstat().st_size for name in UNITS]
    result = preflight(entries)
    assert result["max_file_bytes"] == max(sizes)
    # Every stat went out on the engine before the first check read one.
    assert len(submitted) == len(UNITS)
    # Two failures: the earlier unit's is raised, as the serial loop raised it.
    broken = json.loads(json.dumps(entries))
    broken[UNITS[1]]["path"] = "elsewhere.pt"
    (root / entries[UNITS[2]]["path"]).unlink()
    with pytest.raises(RuntimeError, match=f"{UNITS[1]}: noncanonical"):
        preflight(broken)
    with pytest.raises(FileNotFoundError):
        preflight(entries)


class _Runner:
    """``selected_weight_specs`` and ``snapshot_selected_weights`` over REAL."""

    def __init__(self):
        self.snapshots = []
        self.context = SimpleNamespace(weight_ckpt={name + ".weight": "shard" for name in UNITS})

    def selected_weight_specs(self, names):
        return {name: (tuple(REAL[name].shape), REAL[name].dtype,
                       REAL[name].numel() * REAL[name].element_size()) for name in names}

    def snapshot_selected_weights(self, names, **options):
        self.snapshots.append((list(names), options))
        return ({name: REAL[name].clone() for name in names},
                dict(schema="prismaquant.selected_source_weights.v1", units=sorted(names),
                     layers=[dict(layer=0, units=sorted(names), source="prefetched")],
                     resident_bytes=0, source_forward_count=0,
                     packed_parent_storage_retained=False,
                     source_snapshot_policy="selected-tensors-v1",
                     source_tensor_keys=[name + ".weight" for name in sorted(names)],
                     nonbody_materialized=False))


def _resources(budget=None, keys=None):
    return dict(selected_source_weight_bytes=(sum(
        value.numel() * value.element_size() for value in REAL.values())
        if budget is None else budget),
        source_tensor_keys=keys if keys is not None else sorted(
            name + ".weight" for name in UNITS))


def test_projected_units_are_placeholders_and_dense_units_are_snapshotted():
    from prismaquant import tessera_campaign as campaign
    from prismaquant.model_profiles import DefaultProfile

    runner = _Runner()
    weights, record = campaign._streamed_source_weights(
        runner, profile=DefaultProfile(), dense_targets=[UNITS[0]],
        expert_targets=UNITS[1:], resources=_resources(),
        snapshot_policy="selected-tensors-v1")
    assert [names for names, _options in runner.snapshots] == [[UNITS[0]]]
    options = runner.snapshots[0][1]
    assert options["host"] is True and options["expected_source_keys"] == (UNITS[0] + ".weight",)
    assert torch.equal(weights[UNITS[0]], REAL[UNITS[0]])
    for name in UNITS[1:]:
        assert weights[name].is_meta
        assert (weights[name].shape, weights[name].dtype) == (REAL[name].shape, REAL[name].dtype)
    assert record["units"] == sorted(UNITS)
    assert record["resident_bytes"] == _resources()["selected_source_weight_bytes"]
    assert record["source_tensor_keys"] == [UNITS[0] + ".weight"]
    assert record["streamed_source_units"] == sorted(UNITS[1:])
    assert record["streamed_source_policy"] == campaign.STREAMED_SOURCE_POLICY
    assert record["source_forward_count"] == 0


def test_an_all_projected_row_installs_no_layer():
    from prismaquant import tessera_campaign as campaign
    from prismaquant.model_profiles import DefaultProfile

    runner = _Runner()
    weights, record = campaign._streamed_source_weights(
        runner, profile=DefaultProfile(), dense_targets=[], expert_targets=list(UNITS),
        resources=_resources(), snapshot_policy="selected-tensors-v1")
    assert runner.snapshots == []
    assert all(value.is_meta for value in weights.values())
    assert record["layers"] == [] and record["source_tensor_keys"] == []


def test_the_stream_heads_weights_keep_the_snapshots_refusals():
    from prismaquant import tessera_campaign as campaign
    from prismaquant.model_profiles import DefaultProfile

    with pytest.raises(RuntimeError, match="exceed their resident byte budget"):
        campaign._streamed_source_weights(
            _Runner(), profile=DefaultProfile(), dense_targets=[], expert_targets=list(UNITS),
            resources=_resources(budget=1), snapshot_policy="selected-tensors-v1")
    with pytest.raises(RuntimeError, match="differ from the admitted plan"):
        campaign._streamed_source_weights(
            _Runner(), profile=DefaultProfile(), dense_targets=[UNITS[0]],
            expert_targets=UNITS[1:], resources=_resources(keys=[UNITS[1] + ".weight"]),
            snapshot_policy="selected-tensors-v1")


def test_a_streamed_unit_needs_a_rostered_admitted_producer_tensor():
    from prismaquant import tessera_campaign as campaign

    units = {name: {"source_tensor": name + ".weight"} for name in UNITS}
    source = {"tensors": {name + ".weight": "shard" for name in UNITS}}
    admitted = [name + ".weight" for name in UNITS]
    campaign._require_streamed_projection(UNITS, units, source, admitted)
    campaign._require_streamed_projection(UNITS, units, source, None)
    with pytest.raises(RuntimeError, match="no producer projection: " + UNITS[2]):
        campaign._require_streamed_projection(UNITS, {n: units[n] for n in UNITS[:2]},
                                              source, admitted)
    with pytest.raises(RuntimeError, match="not in the producer's roster"):
        campaign._require_streamed_projection(UNITS, units, {"tensors": {}}, admitted)
    with pytest.raises(RuntimeError, match="not admitted source keys: " + UNITS[0]):
        campaign._require_streamed_projection(UNITS, units, source, admitted[1:])
