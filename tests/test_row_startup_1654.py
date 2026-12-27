"""Verify that a row reads each projected source weight on its reader (PQ #1654)."""
from __future__ import annotations

from importlib.metadata import version
import json
from pathlib import Path
from shutil import copytree
from types import SimpleNamespace

import pytest
import torch


COLUMNS, OUTPUT_FEATURES, ROWS = 256, 8, 4
UNITS = ("model.layers.0.a", "model.layers.0.b", "model.layers.1.c")
LOAD_POLICY = dict(schema="prismaquant.verified_activation_load.v1",
                   max_buffer_bytes=1 << 20, max_scratch_bytes=1 << 20)


@pytest.fixture(scope="module")
def capture(tmp_path_factory):
    from safetensors.torch import save_file
    from prismaquant import calibration_capture_cache as cc
    from prismaquant.calibration_census import calibration_census, resolve_capture_groups
    from prismaquant.calibration_data import calibration_identity
    from prismaquant.model_profiles import DefaultProfile

    root = tmp_path_factory.mktemp("row-capture")
    source = root / "source"
    source.mkdir()
    (source / "config.json").write_text("{}")
    save_file({name + ".weight": weight for name, weight in REAL.items()},
              str(source / "model.safetensors"))
    args = SimpleNamespace(model=str(source), nsamples=32, seqlen=512, seed=0, layer_stride=1)
    calibration = calibration_identity("one draw", [torch.ones(1, 256, dtype=torch.long)],
        fit_tokens=ROWS, source="wikitext-2-raw-v1/train", split_role="calibration",
        model=args.model, seed=args.seed, nsamples=args.nsamples, seqlen=args.seqlen, fit_tokens_min=ROWS)
    runtime = dict(torch=torch.__version__, cuda=torch.version.cuda, transformers=version("transformers"))
    contract = dict(schema="prismaquant.streaming_initialization.v1", status="completed",
        scope="streamed_text_source_forward", transformers_version=runtime["transformers"],
        model_class="SyntheticSource", dtype="torch.bfloat16", layers_prefix="model.layers.",
        num_layers=2, persistent_tensors=3, derived_buffers=0,
        state_sha256="a" * 64, source_map_sha256="b" * 64)
    census = calibration_census(dict.fromkeys(UNITS, ROWS), dict(zip(UNITS, (3., 5., 7.))),
        args=args, groups=resolve_capture_groups(UNITS, profile=DefaultProfile(), expert_members={}),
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
    from prismaquant import expert_projection as projection

    tensor = torch.arange(16, dtype=torch.float32).reshape(2, 8).to(torch.bfloat16)
    root, source, unit = _source_shard(tmp_path, tensor)
    assert projection._check_projected_unit(
        "u", unit, live=tensor.clone(), model_path=root, source=source,
        release_source_pages=release) is None
    changed = tensor.clone()
    changed[1, 3] += 1
    mismatch = projection._check_projected_unit(
        "u", unit, live=changed, model_path=root, source=source,
        release_source_pages=release)
    assert mismatch.startswith("u (live (2, 8) torch.bfloat16 vs source t")
    with pytest.raises(RuntimeError) as serial:
        projection.checked_projected_units({"s": {"u": unit}}, weights={"u": changed},
                                          model_path=root, source=source,
                                          release_source_pages=release)
    # The stream head's refusal names the unit exactly as the serial pass does.
    assert str(serial.value) == projection.PROJECTED_BYTES_REFUSAL.format(units=mismatch)
    other_dtype = tensor.to(torch.float32)
    assert projection._check_projected_unit(
        "u", unit, live=other_dtype, model_path=root, source=source) is not None


def test_capture_binds_the_whole_projection_and_checks_only_selected_units(tmp_path):
    from safetensors.torch import save_file
    from prismaquant.expert_projection import ExpertProjectionError, project_capture_experts

    stack = "model.layers.0.experts"
    declared = {f"{stack}.{i}.w1": (2, 8) for i in range(3)}
    population = SimpleNamespace(declared={stack: declared})
    weights = {name: torch.full(shape, i, dtype=torch.bfloat16)
               for i, (name, shape) in enumerate(declared.items())}
    (tmp_path / "config.json").write_text("{}")
    save_file({name + ".weight": value for name, value in weights.items()}, tmp_path / "model.safetensors")
    del weights[f"{stack}.1.w1"]
    kwargs = dict(weights=weights, model_path=tmp_path, measured=set(weights))
    projection, records = project_capture_experts(population, **kwargs)
    assert projection["stacks"][stack].keys() == declared.keys()
    assert records == {name: projection["stacks"][stack][name] for name in weights}
    assert project_capture_experts(population, projection=projection, **kwargs) == (projection, records)
    del projection["stacks"][stack][f"{stack}.1.w1"]
    with pytest.raises(ExpertProjectionError, match="does not declare"):
        project_capture_experts(population, projection=projection, **kwargs)


def test_the_stream_heads_read_is_the_serial_checks_source_tensor(tmp_path):
    """What a stream-head reader prices is the tensor the serial check compares
    a snapshot against, so a snapshot that passed that check is these bytes."""
    from prismaquant import expert_projection as projection
    from prismaquant.expert_projection import source_unit_weight

    tensor = torch.arange(16, dtype=torch.float32).reshape(2, 8).to(torch.bfloat16)
    root, source, unit = _source_shard(tmp_path, tensor)
    for release in (False, True):
        weight, done = projection._read_projected_unit(
            "u", unit, model_path=root, source=source, release_source_pages=release)
        done()
        # Advising the pages away leaves the returned tensor intact: it is a copy.
        assert weight.dtype == tensor.dtype and torch.equal(weight, tensor)
        assert torch.equal(weight, source_unit_weight(root, source, unit))
        assert weight.is_contiguous() and weight.device.type == "cpu"
    # A snapshot view the serial check accepts is equal to that read.
    assert projection._check_projected_unit("u", unit, live=tensor.clone(), model_path=root,
                                          source=source) is None


REAL = dict(zip(UNITS, (torch.full((OUTPUT_FEATURES, COLUMNS), float(i + 1),
                                   dtype=torch.bfloat16)
                        for i in range(len(UNITS)))))


def test_the_preflight_lstats_on_the_io_engine_and_fails_in_name_order(monkeypatch, writable_capture):
    from prismaquant import io_engine
    from prismaquant import calibration_capture_cache as cc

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
