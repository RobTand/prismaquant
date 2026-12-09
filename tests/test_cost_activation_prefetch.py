"""Measured activation-chunk budgets and shared-engine lifetime (#1294)."""
from __future__ import annotations

from shutil import copyfile

import pytest
import torch
from torch import nn

from prismaquant import format_registry as fr
from prismaquant import io_engine
from prismaquant import measure_quant_cost as mqc


NAMES = ("a", "b", "c")


@pytest.fixture(scope="module")
def activation_dir(tmp_path_factory):
    directory = tmp_path_factory.mktemp("activations")
    for name, rows in zip(NAMES, (1, 17, 5), strict=True):
        path = directory / f"{name}.pt"
        torch.save({"inputs": torch.arange(rows * 64).reshape(rows, 64).float() / 100,
                    "row_indices": torch.arange(rows)}, path)
        path.chmod(0o444)
    return directory


@pytest.fixture
def cache(activation_dir):
    return mqc.ActivationIndex(activation_dir, NAMES)


def _chunks(names):
    return [[(name, None)] for name in names]


def test_budget_is_derived_from_measured_adjacent_chunks(cache, monkeypatch):
    captured = {}

    def capture(entries, budget):
        captured.update(entries=entries, budget=budget)
        return captured

    monkeypatch.setattr(io_engine, "read_stream", capture)
    assert mqc._activation_chunk_stream(cache, _chunks(NAMES)) is captured
    sizes = [(cache.cache_dir / f"{name}.pt").stat().st_size for name in NAMES]
    budget = captured["budget"]
    assert [entry.size for entry in captured["entries"]] == sizes
    assert budget.buffer_bytes == max(sizes)
    assert budget.capacity_bytes == max(sizes[0] + sizes[1], sizes[1] + sizes[2])
    assert budget.headroom_bytes(sizes[0]) == budget.capacity_bytes - sizes[0]
    assert budget.headroom_bytes(budget.capacity_bytes + 1) == 0
    # Changing the actual chunk, not a global byte/depth constant, changes the cap.
    mqc._activation_chunk_stream(cache, [[(name, None) for name in NAMES]])
    assert captured["budget"].capacity_bytes == sum(sizes)


def test_stream_is_byte_identical_and_legacy_load_policy_is_unchanged(cache, monkeypatch):
    expected = [cache.load_with_row_indices(name) for name in NAMES]
    original_load = torch.load
    kwargs_seen = []

    def load(*args, **kwargs):
        kwargs_seen.append(kwargs)
        return original_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", load)
    with mqc._activation_chunk_stream(cache, _chunks(NAMES)) as stream:
        for i, want in enumerate(expected):
            got = stream.take(i)[0].value[0]
            for a, b in zip(got, want, strict=True):
                assert isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)
                assert torch.equal(a, b)
            del got
            stream.release()
    assert len(kwargs_seen) == len(NAMES)
    assert all(kwargs == {"map_location": "cpu", "weights_only": False}
               for kwargs in kwargs_seen)
    assert stream._closed


def test_underpriced_retained_storage_refuses_delivery():
    class Underpriced:
        def prefetch_bytes(self, name):
            return 1

        def load_with_row_indices(self, name):
            return torch.ones(64), None

    with mqc._activation_chunk_stream(Underpriced(), _chunks(["a"])) as stream:
        with pytest.raises(io_engine.EntryError, match="beyond its 1-byte charge"):
            stream.take(0)


def test_storage_measure_counts_views_once():
    value = torch.arange(10)
    assert mqc._activation_chunk_bytes([(value[:2], value[2:])]) == 80


def _model():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        return nn.ModuleDict({name: nn.Linear(64, 32, bias=False) for name in NAMES})


def test_prefetch_does_not_change_cost_rows(cache, monkeypatch):
    model = _model()
    specs = [fr.get_format("BF16"), fr.get_format("INT8_W8A16")]
    monkeypatch.setenv("PRISMAQUANT_COST_PREFETCH_ACT", "0")
    sync = mqc.measure_batched_gpu(
        model, cache, set(NAMES), specs, "cpu", torch.float32, chunk_size=1,
    )
    monkeypatch.delenv("PRISMAQUANT_COST_PREFETCH_ACT")
    async_rows = mqc.measure_batched_gpu(
        model, cache, set(NAMES), specs, "cpu", torch.float32, chunk_size=1,
    )
    assert async_rows == sync


def test_measurement_failure_closes_read_ahead(cache, monkeypatch):
    created = []
    original_stream = io_engine.read_stream

    def create(*args, **kwargs):
        stream = original_stream(*args, **kwargs)
        created.append(stream)
        return stream

    def fail(*args, **kwargs):
        raise RuntimeError("deliberate measurement failure")

    monkeypatch.setattr(io_engine, "read_stream", create)
    monkeypatch.setattr(mqc, "_batched_quantize", fail)
    monkeypatch.setattr(mqc, "_COST_FAIL_FAST", True)
    monkeypatch.setenv("PRISMAQUANT_COST_PREFETCH_ACT", "1")
    with pytest.raises(RuntimeError, match="deliberate measurement failure"):
        mqc.measure_batched_gpu(
            _model(), cache, set(NAMES), [fr.get_format("BF16")],
            "cpu", torch.float32, chunk_size=1,
        )
    assert created and all(stream._closed for stream in created)


def test_activation_prefetch_refuses_an_empty_file(activation_dir, tmp_path):
    path = tmp_path / "a.pt"
    copyfile(activation_dir / path.name, path)
    cache = mqc.ActivationIndex(tmp_path, ["a"])
    size = cache.prefetch_bytes("a")
    assert size == path.stat().st_size
    assert size > 0
    path.write_bytes(b"")
    with pytest.raises(ValueError) as exc:
        cache.prefetch_bytes("a")
    assert str(exc.value) == "a: activation prefetch needs a nonempty file"


# --- moved from test_cost_activation_row_usage.py -------------------------------------
# Row usage and failure behaviour of the batched cost measurement.
#
# Two defects are pinned here.
#
# ROW TRUNCATION. ``measure_batched_gpu`` used to truncate every Linear in a
# chunk to ``min(rows)`` over the chunk's members. On a MoE layer that minimum is
# set by the single least-routed expert, so from DSv4-Flash layer 3 onward every
# one of the 768 expert Linears had its ``output_mse`` computed from ONE token
# row while up to 63 cached rows were thrown away. Each Linear now gets its own
# rows, via one BMM per distinct row count (no padding, no waste).
#
# FAIL-OPEN ERRORS. A measurement exception used to be swallowed into a silent
# per-chunk ``{"error": ...}``, turning up to ``chunk_size`` priced rows into
# holes the allocator reads as "format not offered here". It now aborts.

class _FakeActIndex:
    """Minimal ActivationIndex stand-in with per-name row counts."""

    def __init__(self, rows_by_name: dict[str, int], in_f: int, seed: int = 5):
        g = torch.Generator().manual_seed(seed)
        self._acts = {
            n: torch.randn(r, in_f, generator=g)
            for n, r in rows_by_name.items()
        }

    def __contains__(self, name):
        return name in self._acts

    def __len__(self):
        return len(self._acts)

    def load(self, name):
        return self._acts[name]

    def prefetch_bytes(self, name):
        a = self._acts[name]
        return a.numel() * a.element_size() + a.shape[0] * 8

    def load_with_row_indices(self, name):
        a = self._acts[name]
        return a, torch.arange(a.shape[0])


def _row_model(n: int, out_f: int, in_f: int, seed: int = 3):
    g = torch.Generator().manual_seed(seed)
    mod = nn.Module()
    for i in range(n):
        lin = nn.Linear(in_f, out_f, bias=False)
        with torch.no_grad():
            lin.weight.copy_(torch.randn(out_f, in_f, generator=g) * 0.05)
        mod.add_module(f"lin{i}", lin)
    return mod


def _names(n):
    return [f"lin{i}" for i in range(n)]


def _measure(rows_by_name, in_f=64, out_f=32, fmt="INT8_W8A16", chunk_size=256):
    n = len(rows_by_name)
    model = _row_model(n, out_f, in_f)
    acts = _FakeActIndex(rows_by_name, in_f)
    spec = fr.get_format(fmt)
    return mqc.measure_batched_gpu(
        model, acts, set(rows_by_name), [spec], "cpu", torch.float32,
        chunk_size=chunk_size)


def test_ragged_rows_do_not_truncate_to_the_chunk_minimum():
    """The one-row Linear must not drag the 64-row Linears down to 1 row."""
    rows = {"lin0": 64, "lin1": 64, "lin2": 1, "lin3": 17}
    got = _measure(rows)
    for i, r in enumerate([64, 64, 1, 17]):
        assert got[f"lin{i}"]["INT8_W8A16"]["n_activation_rows"] == r


def test_well_covered_rows_match_a_homogeneous_chunk():
    """A 64-row Linear is scored identically whether or not a 1-row Linear
    shares its chunk. Under the old chunk-min truncation it was not."""
    in_f, out_f = 64, 32
    homogeneous = _measure({"lin0": 64, "lin1": 64}, in_f, out_f)
    ragged = _measure({"lin0": 64, "lin1": 64, "lin2": 1}, in_f, out_f)
    for k in ("output_mse", "rel_output_mse", "weight_mse"):
        assert homogeneous["lin0"]["INT8_W8A16"][k] == ragged["lin0"]["INT8_W8A16"][k], k


def test_sparse_experts_keep_their_honest_estimate():
    """A genuinely 1-row Linear still reports a 1-row estimate — the defect
    was artificial truncation, not the existence of sparse rows."""
    got = _measure({"lin0": 1, "lin1": 64})
    assert got["lin0"]["INT8_W8A16"]["n_activation_rows"] == 1
    assert got["lin1"]["INT8_W8A16"]["n_activation_rows"] == 64


def test_row_cap_env_is_respected(monkeypatch):
    monkeypatch.setattr(mqc, "_ACT_ROW_CAP", 8)
    got = _measure({"lin0": 64, "lin1": 3})
    assert got["lin0"]["INT8_W8A16"]["n_activation_rows"] == 8
    assert got["lin1"]["INT8_W8A16"]["n_activation_rows"] == 3


def test_uniform_rows_retain_their_reported_activation_count():
    """All six equal-size inputs retain their 64-row usage metadata."""
    got = _measure({f"lin{i}": 64 for i in range(6)})
    assert {v["INT8_W8A16"]["n_activation_rows"] for v in got.values()} == {64}


def test_measurement_failure_aborts_the_shard(monkeypatch):
    """Fail loud: an exception must not become a silent per-chunk error row."""
    monkeypatch.setattr(mqc, "_COST_FAIL_FAST", True)

    def boom(*a, **kw):
        raise RuntimeError("synthetic OOM")

    monkeypatch.setattr(mqc, "_batched_quantize", boom)
    with pytest.raises(RuntimeError, match="synthetic OOM"):
        _measure({"lin0": 8, "lin1": 8})


def test_measurement_failure_stamps_refusable_rows_when_not_fail_fast(
        monkeypatch):
    """With the escape hatch set, rows carry the flag the merge gate refuses."""
    monkeypatch.setattr(mqc, "_COST_FAIL_FAST", False)

    def boom(*a, **kw):
        raise RuntimeError("synthetic OOM")

    monkeypatch.setattr(mqc, "_batched_quantize", boom)
    got = _measure({"lin0": 8, "lin1": 8})
    for n in ("lin0", "lin1"):
        assert got[n]["INT8_W8A16"]["cost_measurement_failed"] is True
        assert "synthetic OOM" in got[n]["INT8_W8A16"]["error"]


def test_n_activation_rows_takes_the_minimum_across_draws():
    bucket: dict = {}
    mqc._accumulate_result(bucket, "x", "F", 1.0, 1.0, 1.0,
                           n_activation_rows=64)
    mqc._accumulate_result(bucket, "x", "F", 1.0, 1.0, 1.0,
                           n_activation_rows=3)
    out = mqc._finalize_results(bucket)
    assert out["x"]["F"]["n_activation_rows"] == 3
