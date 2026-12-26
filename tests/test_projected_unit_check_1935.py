"""The projected-unit tensor check compares on the device, one sync per pass (PQ #1935).

``checked_projected_units`` read each unit's source tensor and copied the
live view to the host (``.cpu()``) to compare it there: one device sync and
one pageable allocation per unit, thousands per GLM-5.3 layer, with the GPU
idle at ~15 W. It now stages the source bytes to the live tensor's device and
reads every unit's verdict with one sync. Shape, dtype and tensor-value
mismatches refuse with ``PROJECTED_BYTES_REFUSAL``, naming each unit.
The retained host equality semantics accept opposite signed zeros and
reject matching NaNs; this is not bitwise equality.

``_reference_check_unit`` and ``_reference_checked_units`` retain the old
comparison logic from ``the campaign`` at f5869e0c, with
renamed local calls and updated documentation.
"""
from __future__ import annotations

import pytest
import torch
from safetensors.torch import save_file

from cuda_sync_sites import sync_sites
from prismaquant import expert_projection as projection
from prismaquant.expert_projection import (
    PROJECTED_BYTES_REFUSAL, _measured_projected_units, _read_projected_unit)


def _reference_check_unit(name, unit, *, live, model_path, source,
                          release_source_pages=False, source_authentication=None):
    """Read one unit's source tensor and compare its shape, dtype and values.

    Returns ``None`` when the two are equal, else the mismatch description the
    refusal names. The bytes read are the shard the producer hashed, through
    the owner the snapshot read it with. With ``release_source_pages`` the
    unit's own consumed span is advised as soon as it compares equal. Nothing
    here reserves memory: the serial caller reserves around it.
    """
    weight, release = _read_projected_unit(
        name, unit, model_path=model_path, source=source,
        release_source_pages=release_source_pages,
        source_authentication=source_authentication)
    live = live.detach().cpu()
    if live.dtype != weight.dtype or not torch.equal(live, weight):
        return (f"{name} (live {tuple(live.shape)} {live.dtype} vs source "
                f"{unit['source_tensor']} {tuple(weight.shape)} {weight.dtype})")
    del weight, live
    release()
    return None


def _reference_checked_units(bound, *, weights, model_path, source,
                             measured=None, resource_check=None,
                             release_source_pages=False, source_authentication=None) -> dict[str, dict]:
    """The producer's unit records for the units this run prices, bytes checked.

    Each unit's source tensor is read from the shard the producer hashed and
    compared byte-for-byte with the live view this run prices, so the exporter
    cannot encode bytes this table did not price (PrismaQuant #183).  Only the
    ``measured`` units are read: a shard cannot check a tensor it never loaded,
    and claiming it had would be the assertion the check exists to replace.

    This is the serial pass the load-all head and the census run. The stream
    head snapshots no projected unit, so it has nothing to compare: its readers
    price the source tensor itself (``_read_projected_unit``, PQ #1654).
    """
    projected: dict[str, dict] = {}
    mismatched: list[str] = []
    for name, unit in _measured_projected_units(bound, measured).items():
        if resource_check is not None:
            resource_check(f'before_source_projection_check:{name}')
        mismatch = _reference_check_unit(
            name, unit, live=weights[name], model_path=model_path, source=source,
            release_source_pages=release_source_pages,
            source_authentication=source_authentication)
        if mismatch is None:
            projected[name] = unit
        else:
            mismatched.append(mismatch)
        if resource_check is not None:
            resource_check(f'after_source_projection_check:{name}')
    if mismatched:
        raise RuntimeError(PROJECTED_BYTES_REFUSAL.format(units=", ".join(mismatched)))
    return projected


ROWS, COLS = 4, 8
DEVICES = ('cpu', 'cuda') if torch.cuda.is_available() else ('cpu',)


def _source(root, count, *, write=True):
    """``count`` units in two shards, and live views equal to them."""
    gen = torch.Generator().manual_seed(1935)
    tensors = {f"t{i}": torch.randn(ROWS, COLS, generator=gen).bfloat16() for i in range(count)}
    files = {name: f"shard{i % 2}.safetensors" for i, name in enumerate(tensors)}
    if write:
        for shard in ("shard0.safetensors", "shard1.safetensors"):
            save_file({name: t for name, t in tensors.items() if files[name] == shard}, str(root / shard))
    bound = {"s0": {}, "s1": {}}
    for i, name in enumerate(tensors):
        bound[f"s{i % 2}"][f"u{i}"] = {"source_tensor": name, "rows": ROWS, "cols": COLS}
    source = {"tensors": files}
    live = {f"u{i}": t for i, t in enumerate(tensors.values())}
    return root, source, bound, live


@pytest.fixture(scope="module")
def six_unit_shards(tmp_path_factory):
    root = tmp_path_factory.mktemp("projected")
    _source(root, 6)
    return root


def _flip_one_byte(tensor, row, col):
    tensor.view(torch.int16)[row, col] ^= 1


def _description(name, tensor_name, live, dtype=torch.bfloat16, shape=(ROWS, COLS)):
    return (f"{name} (live {tuple(live.shape)} {live.dtype} vs source "
            f"{tensor_name} {shape} {dtype})")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("release", [False, True])
def test_equal_units_pass_and_return_their_records(six_unit_shards, device, release):
    root, source, bound, live = _source(six_unit_shards, 6, write=False)
    weights = {name: t.to(device) for name, t in live.items()}
    got = projection.checked_projected_units(bound, weights=weights, model_path=root,
                                            source=source, release_source_pages=release)
    assert got == _measured_projected_units(bound)
    assert got == _reference_checked_units(bound, weights=weights, model_path=root,
                                           source=source, release_source_pages=release)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("release", [False, True])
def test_a_one_byte_mismatch_refuses_and_names_the_unit(six_unit_shards, device, release):
    root, source, bound, live = _source(six_unit_shards, 6, write=False)
    _flip_one_byte(live["u3"], 2, 5)
    weights = {name: t.to(device) for name, t in live.items()}
    kwargs = dict(weights=weights, model_path=root, source=source,
                  release_source_pages=release)
    with pytest.raises(RuntimeError) as new:
        projection.checked_projected_units(bound, **kwargs)
    assert str(new.value) == PROJECTED_BYTES_REFUSAL.format(
        units=_description("u3", "t3", weights["u3"]))
    with pytest.raises(RuntimeError) as old:
        _reference_checked_units(bound, **kwargs)
    assert str(new.value) == str(old.value)


@pytest.mark.parametrize("device", DEVICES)
def test_every_mismatch_is_named_in_check_order(tmp_path, device):
    """Two byte flips, a dtype change and a shape change, refused together."""
    root, source, bound, live = _source(tmp_path, 8)
    _flip_one_byte(live["u1"], 0, 0)
    _flip_one_byte(live["u6"], 3, 7)
    live["u2"] = live["u2"].to(torch.float32)
    live["u4"] = live["u4"][:2]
    weights = {name: t.to(device) for name, t in live.items()}
    kwargs = dict(weights=weights, model_path=root, source=source)
    with pytest.raises(RuntimeError) as new:
        projection.checked_projected_units(bound, **kwargs)
    with pytest.raises(RuntimeError) as old:
        _reference_checked_units(bound, **kwargs)
    assert str(new.value) == str(old.value)
    # s0 holds the even units and s1 the odd ones; the check reads s0 first.
    text = str(new.value)
    assert "u2 (live (4, 8) torch.float32" in text
    assert "u4 (live (2, 8) torch.bfloat16" in text
    assert text.index("u2 (") < text.index("u4 (") < text.index("u6 (") < text.index("u1 (")


def test_the_single_unit_check_keeps_its_contract(tmp_path):
    root, source, bound, live = _source(tmp_path, 2)
    unit = bound["s0"]["u0"]
    assert projection._check_projected_unit("u0", unit, live=live["u0"], model_path=root,
                                          source=source) is None
    _flip_one_byte(live["u0"], 1, 1)
    assert projection._check_projected_unit(
        "u0", unit, live=live["u0"], model_path=root, source=source) == _reference_check_unit(
        "u0", unit, live=live["u0"], model_path=root, source=source)


@pytest.mark.parametrize("device", DEVICES)
def test_the_mismatch_test_bites_when_the_comparison_is_stubbed(six_unit_shards, device, monkeypatch):
    """Mutate the comparison, not the fixture: with it stubbed, nothing refuses."""
    root, source, bound, live = _source(six_unit_shards, 6, write=False)
    _flip_one_byte(live["u3"], 2, 5)
    weights = {name: t.to(device) for name, t in live.items()}
    kwargs = dict(weights=weights, model_path=root, source=source)
    with pytest.raises(RuntimeError):
        projection.checked_projected_units(bound, **kwargs)
    monkeypatch.setattr(projection, "_device_differs",
                        lambda live, staged: torch.zeros((), dtype=torch.bool, device=live.device))
    monkeypatch.setattr(projection, "_host_differs", lambda live, weight: False)
    assert projection.checked_projected_units(bound, **kwargs) == _measured_projected_units(bound)


@pytest.mark.skipif('cuda' not in DEVICES, reason="counts CUDA host syncs")
def test_the_check_syncs_once_per_pass_not_once_per_unit(tmp_path):
    count = 48
    root, source, bound, live = _source(tmp_path, count)
    weights = {name: t.cuda() for name, t in live.items()}
    kwargs = dict(weights=weights, model_path=root, source=source)
    projection.checked_projected_units(bound, **kwargs)  # warm the pinned staging cache
    old = sync_sites(lambda: _reference_checked_units(bound, **kwargs))
    assert len(old) >= count, old  # the instrument sees the per-unit loop
    new = sync_sites(lambda: projection.checked_projected_units(bound, **kwargs))
    assert len(new) <= 1, new


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32,
    torch.float64, torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8, torch.bool])
def test_device_comparison_preserves_equal_semantics(monkeypatch, device, dtype):
    source = torch.tensor([[0, 1], [2, 0]], dtype=dtype)
    unit = dict(source_tensor="source", rows=2, cols=2)
    monkeypatch.setattr(projection, "_read_projected_unit", lambda *a, **kw: (source, lambda: None))
    monkeypatch.setitem(globals(), "_read_projected_unit", lambda *a, **kw: (source, lambda: None))
    live = source.to(device).clone()
    kwargs = dict(live=live, model_path="unused", source={})
    assert projection._check_projected_unit("unit", unit, **kwargs) is None
    live[0, 0] = 1
    assert projection._check_projected_unit("unit", unit, **kwargs) == _reference_check_unit("unit", unit, **kwargs)


@pytest.mark.parametrize("device", DEVICES)
def test_nan_and_signed_zero_keep_the_host_verdict(monkeypatch, device):
    unit = dict(source_tensor="source", rows=1, cols=2)
    for source, live in [
        (torch.tensor([[0., -0.]]), torch.tensor([[-0., 0.]])),
        (torch.tensor([[float("nan"), 0.]]), torch.tensor([[float("nan"), 0.]]))]:
        monkeypatch.setattr(projection, "_read_projected_unit", lambda *a, **kw: (source, lambda: None))
        monkeypatch.setitem(globals(), "_read_projected_unit", lambda *a, **kw: (source, lambda: None))
        kwargs = dict(live=live.to(device), model_path="unused", source={})
        assert projection._check_projected_unit("unit", unit, **kwargs) == _reference_check_unit("unit", unit, **kwargs)


def test_authentication_owner_and_release_are_forwarded(monkeypatch):
    owner = object()
    source = torch.ones(2, 3)
    observed, released = [], []
    def read(name, unit, **kwargs):
        observed.append(kwargs)
        return source, lambda: released.append(name)
    monkeypatch.setattr(projection, "_read_projected_unit", read)
    unit = dict(source_tensor="source", rows=2, cols=3)
    assert projection._check_projected_unit("unit", unit, live=source.clone(),
        model_path="unused", source={}, source_authentication=owner,
        release_source_pages=True) is None
    assert observed[0]["source_authentication"] is owner
    assert observed[0]["release_source_pages"] is True
    assert released == ["unit"]


@pytest.mark.skipif('cuda' not in DEVICES, reason="requires CUDA pinned-copy lifetime")
def test_async_copy_owns_source_before_release_and_allocator_reuse(monkeypatch):
    # Every callback immediately overwrites its source storage. Nondefault
    # stream execution plus pinned-allocation reuse exercises copy ownership,
    # rather than merely waiting before checking a tiny fixture.
    count = 32
    original = {f"u{i}": torch.full((128, 256), i, dtype=torch.float32) for i in range(count)}
    live = {name: value.cuda() for name, value in original.items()}
    released = []
    owner = object()
    def read(name, unit, **kwargs):
        assert kwargs["source_authentication"] is owner
        weight = original[name]
        def release():
            weight.fill_(-1000)
            released.append(name)
        return weight, release
    monkeypatch.setattr(projection, "_read_projected_unit", read)
    bound = {"stack": {name: dict(source_tensor=name, rows=128, cols=256) for name in original}}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        checks = [projection._start_projected_unit_check(name, unit, live=live[name],
            model_path="unused", source={}, release_source_pages=True,
            source_authentication=owner) for name, unit in projection._measured_projected_units(bound).items()]
        for _ in range(64):
            recycled = torch.empty((128, 256), dtype=torch.float32, pin_memory=True)
            recycled.fill_(-2000)
        assert projection._settle_projected_unit_checks(checks) == [None] * count
    assert sorted(released) == sorted(original)
    assert all(check.flag is None for check in checks)
