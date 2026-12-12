import json
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytest

from prismaquant import format_registry as fr
from prismaquant.perturbed_x_cache import (
    PerturbedActivationCache,
    activation_cache_filename,
    capture_perturbed_activation_cache,
    stage_text_only_under_work_root,
)
from prismaquant.model_profiles.qwen3_5 import Qwen3_5Profile
from prismaquant.production_weight_cache import ProductionWeightCache


@pytest.fixture(autouse=True)
def _eager_cpu_kernels():
    with torch.compiler.set_stance("force_eager"):
        yield


class _TwoLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(64, 64, bias=False)
        self.fc2 = nn.Linear(64, 64, bias=False)

    def forward(self, x):
        return self.fc2(self.fc1(x))


def _load_cache(cache_dir: Path, name: str) -> torch.Tensor:
    blob = torch.load(
        cache_dir / activation_cache_filename(name),
        map_location="cpu",
        weights_only=False,
    )
    return blob["inputs"].to(torch.float32)


def test_perturbed_cache_captures_then_quantizes_for_forward(tmp_path):
    torch.manual_seed(0)
    model = _TwoLinear().eval()
    x = torch.randn(2, 64, dtype=torch.float32)
    fc1_w = model.fc1.weight.detach().clone()

    manifest = capture_perturbed_activation_cache(
        model,
        {"fc1": "NVFP4", "fc2": "BF16"},
        x,
        tmp_path,
        input_rows=8,
    )

    nvfp4 = fr.get_format("NVFP4")
    expected_fc2_input = F.linear(
        nvfp4.activation_quantize_dequantize(x),
        nvfp4.quantize_dequantize(fc1_w),
    )
    torch.testing.assert_close(_load_cache(tmp_path, "fc1"), x, rtol=0.01, atol=0.01)
    torch.testing.assert_close(
        _load_cache(tmp_path, "fc2"),
        expected_fc2_input,
        rtol=0.01,
        atol=0.01,
    )
    torch.testing.assert_close(model.fc1.weight, fc1_w)
    assert manifest["written"] == ["fc1", "fc2"]


class _SiblingInputModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(64, 64, bias=False)
        self.self_attn.k_proj = nn.Linear(64, 64, bias=False)

    def forward(self, x):
        return self.self_attn.q_proj(x) + self.self_attn.k_proj(x)


class _QwenLiveNameModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList([nn.Module()])
        layer = self.model.language_model.layers[0]
        layer.mlp = nn.Module()
        layer.mlp.gate_proj = nn.Linear(64, 64, bias=False)

    def forward(self, x):
        return self.model.language_model.layers[0].mlp.gate_proj(x)


def test_perturbed_cache_shares_row_subsample_for_fused_siblings(tmp_path):
    model = _SiblingInputModel().eval()
    x = torch.arange(320, dtype=torch.float32).reshape(1, 5, 64)

    capture_perturbed_activation_cache(
        model,
        {"self_attn.q_proj": "BF16", "self_attn.k_proj": "BF16"},
        x,
        tmp_path,
        input_rows=2,
        cal_hash="fixed",
    )

    q_rows = _load_cache(tmp_path, "self_attn.q_proj")
    k_rows = _load_cache(tmp_path, "self_attn.k_proj")
    assert q_rows.shape == (2, 64)
    torch.testing.assert_close(q_rows, k_rows)


def test_perturbed_cache_uses_profile_live_to_recipe_names(tmp_path):
    model = _QwenLiveNameModel().eval()
    x = torch.randn(2, 64)

    manifest = capture_perturbed_activation_cache(
        model,
        {"model.layers.0.mlp.gate_proj": "BF16"},
        x,
        tmp_path,
        input_rows=4,
        profile=Qwen3_5Profile(),
    )

    assert manifest["missing"] == []
    assert manifest["written"] == ["model.layers.0.mlp.gate_proj"]
    torch.testing.assert_close(
        _load_cache(tmp_path, "model.layers.0.mlp.gate_proj"),
        x,
        rtol=0.01,
        atol=0.01,
    )


def test_perturbed_cache_can_skip_activation_quant_for_probe(tmp_path, monkeypatch):
    spec = fr.FormatSpec(
        name="ZERO_ACT_TEST",
        weight_bits=8,
        group_size=0,
        scale_bits=0,
        scale_dtype_name="none",
        weight_element_dtype="test",
        act_bits=4,
        quantize_dequantize=lambda w: w.clone(),
        activation_quantize_dequantize=lambda x: torch.zeros_like(x),
    )
    monkeypatch.setitem(fr.REGISTRY, spec.name, spec)
    model = nn.Sequential(nn.Linear(64, 64, bias=False)).eval()
    with torch.no_grad():
        model[0].weight.copy_(torch.eye(64))
    x = torch.randn(2, 64)

    with_act = PerturbedActivationCache(
        model,
        {"0": spec.name},
        tmp_path / "with_act",
        input_rows=0,
        cal_hash="test",
        include_activation_quant=True,
    )
    with_act.install()
    try:
        torch.testing.assert_close(model(x), torch.zeros_like(x))
    finally:
        with_act.remove()

    without_act = PerturbedActivationCache(
        model,
        {"0": spec.name},
        tmp_path / "without_act",
        input_rows=0,
        cal_hash="test",
        include_activation_quant=False,
    )
    without_act.install()
    try:
        torch.testing.assert_close(model(x), x)
    finally:
        without_act.remove()


def test_perturbed_cache_production_cache_miss_is_strict_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv("PRISMAQUANT_STRICT_PRODUCTION_CACHE", raising=False)
    model = nn.Sequential(nn.Linear(64, 64, bias=False)).eval()
    cache = PerturbedActivationCache(
        model,
        {"0": "NVFP4"},
        tmp_path,
        input_rows=0,
        cal_hash="test",
        production_weight_cache=ProductionWeightCache({}, levers={}),
    )

    cache.install()
    try:
        with pytest.raises(RuntimeError, match="production_weight_cache miss"):
            model(torch.randn(1, 64))
    finally:
        cache.remove()


def test_perturbed_cache_strict_miss_escape_allows_rtn(tmp_path, monkeypatch):
    monkeypatch.setenv("PRISMAQUANT_STRICT_PRODUCTION_CACHE", "0")
    model = nn.Sequential(nn.Linear(64, 64, bias=False)).eval()
    cache = PerturbedActivationCache(
        model,
        {"0": "NVFP4"},
        tmp_path,
        input_rows=0,
        cal_hash="test",
        production_weight_cache=ProductionWeightCache({}, levers={}),
    )

    cache.install()
    try:
        out = model(torch.randn(1, 64))
    finally:
        cache.remove()

    assert out.shape == (1, 64)


@pytest.mark.parametrize("has_cache", [False, True])
def test_frozen_tessera_weights_require_production_render_with_rtn_escape(
    tmp_path, monkeypatch, has_cache,
):
    monkeypatch.setenv("PRISMAQUANT_STRICT_PRODUCTION_CACHE", "0")
    model = nn.Sequential(nn.Linear(256, 256, bias=False)).eval()
    cache = PerturbedActivationCache(
        model,
        {"0": "TESSERA_E4M3_K1_R1024"},
        tmp_path,
        input_rows=0,
        cal_hash="test",
        include_activation_quant=False,
        production_weight_cache=(
            ProductionWeightCache({}, levers={}) if has_cache else None
        ),
    )

    with pytest.raises(RuntimeError, match="Tessera.*weights-only"):
        cache.build_frozen_weight_cache()


def test_perturbed_cache_refuses_a_retired_codebook_rung(
    tmp_path, monkeypatch,
):
    # The retired codebook lane, archived 2026-09-25, #1304: the refusal is
    # raised wherever the cache first resolves the name, never skipped.
    monkeypatch.setenv("PRISMAQUANT_STRICT_PRODUCTION_CACHE", "0")
    model = nn.Sequential(nn.Linear(256, 256, bias=False)).eval()
    cache = None
    try:
        with pytest.raises(fr.RetiredFormatError, match="gridbook_lane"):
            cache = PerturbedActivationCache(
                model,
                {"0": "NVFP4_CB_K16"},
                tmp_path,
                input_rows=0,
                cal_hash="test",
                production_weight_cache=ProductionWeightCache({}, levers={}),
            )
            cache.install()
            model(torch.randn(1, 256))
    finally:
        if cache is not None:
            cache.remove()


def test_perturbed_cache_can_disable_capture_for_inplace_replay(tmp_path):
    model = nn.Sequential(nn.Linear(64, 64, bias=False)).eval()
    x = torch.randn(2, 64)
    cache = PerturbedActivationCache(
        model,
        {"0": "BF16"},
        tmp_path,
        input_rows=8,
        cal_hash="test",
        capture_inputs=False,
    )

    cache.install()
    try:
        _ = model(x)
    finally:
        cache.remove()

    assert cache.max_abs == {}
    assert cache.finalize()["written"] == []


class _OneLinear(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.fc = nn.Linear(width, width, bias=False)

    def forward(self, x):
        return self.fc(x)


def _batches_with_markers(n_batches, rows_per_batch, width):
    """Calibration batches whose rows carry (batch_idx, row_idx) markers
    in features 0/1 so a loaded cache row can be attributed."""
    batches = []
    for b in range(n_batches):
        t = torch.randn(rows_per_batch, width)
        t[:, 0] = float(b)
        t[:, 1] = torch.arange(rows_per_batch, dtype=torch.float32)
        batches.append(t)
    return batches


def test_perturbed_cache_samples_uniformly_across_batches(tmp_path):
    """M8 regression: the capture must NOT keep the first input_rows rows
    of the stream ({limit, 0, 0, 0} per batch); a seeded priority
    reservoir keeps ~limit/n_batches rows from every batch."""
    torch.manual_seed(0)
    model = _OneLinear().eval()
    n_batches, rows_per_batch, limit = 4, 256, 128
    batches = _batches_with_markers(n_batches, rows_per_batch, 64)

    capture_perturbed_activation_cache(
        model,
        {"fc": "BF16"},
        batches,
        tmp_path,
        input_rows=limit,
        cal_hash="fixed-uniformity",
    )

    rows = _load_cache(tmp_path, "fc")
    assert rows.shape[0] == limit
    counts = [int((rows[:, 0] == float(b)).sum()) for b in range(n_batches)]
    assert sum(counts) == limit
    # Expected 32/batch; binomial sd ~4.9. ±5 sigma bounds — deterministic
    # under the fixed cal_hash, and {128, 0, 0, 0} fails loudly.
    for b, c in enumerate(counts):
        assert 8 <= c <= 56, f"batch {b} kept {c} rows: {counts}"


def test_perturbed_cache_reservoir_is_deterministic_under_cal_hash(tmp_path):
    model = _OneLinear().eval()
    batches = _batches_with_markers(4, 64, 64)
    for run in ("a", "b"):
        capture_perturbed_activation_cache(
            model,
            {"fc": "BF16"},
            batches,
            tmp_path / run,
            input_rows=32,
            cal_hash="fixed-repro",
        )
    torch.testing.assert_close(
        _load_cache(tmp_path / "a", "fc"),
        _load_cache(tmp_path / "b", "fc"),
    )


def test_perturbed_cache_siblings_share_rows_across_whole_stream(tmp_path):
    """Fused siblings must keep IDENTICAL row sets even when the reservoir
    replaces rows across many batches (not just within one call)."""
    model = _SiblingInputModel().eval()
    batches = _batches_with_markers(4, 64, 64)

    capture_perturbed_activation_cache(
        model,
        {"self_attn.q_proj": "BF16", "self_attn.k_proj": "BF16"},
        batches,
        tmp_path,
        input_rows=32,
        cal_hash="fixed-siblings",
    )

    q_rows = _load_cache(tmp_path, "self_attn.q_proj")
    k_rows = _load_cache(tmp_path, "self_attn.k_proj")
    assert q_rows.shape == (32, 64)
    torch.testing.assert_close(q_rows, k_rows)
    # And the shared sample must actually span multiple batches.
    assert len(set(q_rows[:, 0].tolist())) >= 2


def test_perturbed_cache_input_rows_zero_still_tracks_max_abs(tmp_path):
    model = _OneLinear().eval()
    cache = PerturbedActivationCache(
        model,
        {"fc": "BF16"},
        tmp_path,
        input_rows=0,
        cal_hash="test",
    )
    cache.install()
    try:
        _ = model(torch.full((2, 64), 3.0))
    finally:
        cache.remove()

    assert cache.max_abs["fc"] == pytest.approx(3.0)
    assert cache.finalize()["written"] == []


def test_stage_text_only_uses_work_root_for_tempdir(tmp_path):
    src = tmp_path / "model"
    src.mkdir()
    (src / "model.safetensors").write_bytes(b"placeholder")
    with open(src / "config.json", "w") as f:
        json.dump(
            {
                "vision_config": {},
                "text_config": {"hidden_size": 8, "model_type": "toy_text"},
                "architectures": ["ToyForConditionalGeneration"],
            },
            f,
        )
    work_root = tmp_path / "work"

    staged = Path(stage_text_only_under_work_root(str(src), work_root))

    assert staged.parent == work_root
    with open(staged / "config.json") as f:
        cfg = json.load(f)
    assert "vision_config" not in cfg
    assert cfg["hidden_size"] == 8
    assert cfg["architectures"] == ["ToyForCausalLM"]


def test_materialized_frozen_weights_restore_after_nested_failure(tmp_path):
    from collections import OrderedDict

    model = nn.Sequential(nn.Linear(32, 32, bias=False))
    original = model[0].weight.detach().clone()
    cache = PerturbedActivationCache(model, {"0": "BF16"}, tmp_path, input_rows=0, cal_hash="test")
    with pytest.raises(RuntimeError, match="frozen weight cache is not active"):
        with cache.materialized_frozen_weights():
            pass
    cache._frozen_weight_cache = OrderedDict({(id(model[0]), "weight"): torch.zeros_like(original)})
    with pytest.raises(ValueError, match="body failed"):
        with cache.materialized_frozen_weights():
            assert torch.count_nonzero(model[0].weight) == 0
            with cache.materialized_frozen_weights():
                assert cache._materialized_frozen_weight_depth == 2
            assert torch.count_nonzero(model[0].weight) == 0
            raise ValueError("body failed")
    assert torch.equal(model[0].weight, original)
    assert cache._materialized_frozen_weight_depth == 0


# ---- Stage B spill on an RDMA tier (FABLE-2 T7) ------------------------------------------------------------

def _mounted(monkeypatch, directory, point, fstype, options="rw", hidden=""):
    """A mount table where the open ``directory`` is on the mount ``point``; ``hidden`` rows are older mounts."""
    from prismaquant import perturbed_x_cache
    table = directory / "mountinfo"
    table.write_text(f"1 0 8:1 / / rw - ext4 /dev/root rw\n{hidden}60 1 0:60 / {point} rw,relatime - {fstype} host:/src {options}\n")
    # The lookup before the R1 fix read the table as text; the name stays so that this file also runs on that code.
    monkeypatch.setattr(perturbed_x_cache, "_mountinfo", table.read_text, raising=False)
    monkeypatch.setattr(perturbed_x_cache, "MOUNTINFO", table, raising=False)
    monkeypatch.setattr(perturbed_x_cache, "descriptor_mount_id", raising=False,
                        value=lambda fd: 60 if os.path.samestat(os.fstat(fd), os.stat(directory)) else 1)


@pytest.mark.parametrize("fstype, options, rdma, accepted", [
    ("nfs4", "rw,vers=4.2,proto=rdma,nconnect=16", True, True), ("nfs", "rw,proto=rdma", True, True),
    ("nfs4", "rw,vers=4.2,proto=tcp", True, False), ("zfs", "rw,proto=rdma", True, False),
    ("ext4", "rw", True, False),  # a tier declared rdma is only an NFS mount over RDMA
    ("nfs4", "rw,vers=4.2,proto=rdma", False, False), ("zfs", "rw", False, False), ("ext4", "rw", False, True),
])
def test_stage_b_spill_root_accepts_nfs_over_rdma_only_for_a_tier_declared_rdma(
        tmp_path, monkeypatch, fstype, options, rdma, accepted):
    from prismaquant.perturbed_x_cache import StageBSpillScratch
    _mounted(monkeypatch, tmp_path, tmp_path, fstype, options)
    if accepted:
        assert StageBSpillScratch.require_local_root(tmp_path, rdma=rdma) == (tmp_path.resolve(), 60)
    else:
        with pytest.raises(ValueError, match="local ext4/xfs/btrfs disk, or for a tier declared rdma"):
            StageBSpillScratch.require_local_root(tmp_path, rdma=rdma)


def test_stage_b_spill_root_under_the_shared_mount_needs_rdma(tmp_path, monkeypatch):
    from prismaquant.perturbed_x_cache import StageBSpillScratch
    shared = tmp_path / "shared"
    spill = shared / "ram" / "spill"
    spill.mkdir(parents=True)
    monkeypatch.setattr(StageBSpillScratch, "SHARED_ROOT", shared)
    _mounted(monkeypatch, spill, shared / "ram", "nfs4", "rw,proto=rdma")
    with pytest.raises(ValueError, match="must not be under /mnt/shared"):
        StageBSpillScratch.require_local_root(spill)
    assert StageBSpillScratch.require_local_root(spill, rdma=True) == (spill.resolve(), 60)
    _mounted(monkeypatch, spill, shared / "ram", "zfs")  # the ZFS pool stays refused, declared rdma or not
    with pytest.raises(ValueError, match="found zfs"):
        StageBSpillScratch.require_local_root(spill, rdma=True)


def test_a_hidden_rdma_mount_is_not_the_mount_of_a_directory_on_the_mount_over_it(tmp_path, monkeypatch):
    # Astra R1 P1-2: the longest mount point that holds the path was the older NFS-over-RDMA mount at shared/ram.
    # A later ext4 mount at shared hides it, and a file made in shared/ram/spill lands on ext4.
    import errno
    from prismaquant import perturbed_x_cache
    from prismaquant.perturbed_x_cache import ExactCotangentScratch, StageBSpillScratch
    shared = tmp_path / "shared"
    spill = shared / "ram" / "spill"
    spill.mkdir(parents=True)
    _mounted(monkeypatch, spill, shared, "ext4", hidden=f"50 1 0:50 / {shared}/ram rw - nfs4 host:/ram rw,proto=rdma\n")
    with pytest.raises(ValueError, match="found ext4"):
        StageBSpillScratch.require_local_root(spill, rdma=True)
    with pytest.raises(ValueError, match="an NFS mount over RDMA"):
        ExactCotangentScratch._require_scratch_root(spill, rdma=True)
    assert StageBSpillScratch.require_local_root(spill) == (spill.resolve(), 60)  # the directory is on the local mount
    # No mount table entry with the descriptor's mount ID, or no mount ID from the kernel: refused, never guessed.
    monkeypatch.setattr(perturbed_x_cache, "descriptor_mount_id", lambda fd: 77)
    for rdma in (False, True):
        with pytest.raises(ValueError, match="found no mount"):
            StageBSpillScratch.require_local_root(spill, rdma=rdma)
    def no_mount_id(fd):
        raise OSError(errno.ENOSYS, "statx")
    monkeypatch.setattr(perturbed_x_cache, "descriptor_mount_id", no_mount_id)
    with pytest.raises(ValueError, match="found no mount"):
        StageBSpillScratch.require_local_root(spill)


def test_a_scratch_file_off_the_checked_mount_of_its_root_is_closed_before_it_is_allocated(tmp_path, monkeypatch):
    # #6312 item 7: the check of a root closes its directory. A mount that changes before the file is made puts the
    # file on another file system. Here the directory is on mount 60 and each other descriptor is on mount 1.
    import tempfile
    from prismaquant import perturbed_x_cache
    from prismaquant.perturbed_x_cache import ExactCotangentScratch, StageBSpillScratch
    _mounted(monkeypatch, tmp_path, tmp_path, "ext4")
    made, real = [], tempfile.TemporaryFile
    monkeypatch.setattr(tempfile, "TemporaryFile", lambda **where: made.append(real(**where)) or made[-1])
    records = [dict(name="cotangent-0-0", dtype="float32", shape=[4], tensor_bytes=16)]
    with monkeypatch.context() as patch:
        patch.setattr(os, "posix_fallocate", lambda *args: pytest.fail("a refused file was allocated"))
        for store in (lambda: ExactCotangentScratch(records, directory=tmp_path, max_bytes=16),
                      lambda: StageBSpillScratch(directory=tmp_path, max_bytes=1 << 20, nbytes=4096)):
            with pytest.raises(ValueError, match="is not on the mount that its check read"):
                store()
    assert len(made) == 2 and all(file.closed for file in made)
    assert [entry.name for entry in tmp_path.iterdir()] == ["mountinfo"]  # a refused file leaves no name
    monkeypatch.setattr(perturbed_x_cache, "descriptor_mount_id", lambda fd: 60)  # the file is on the checked mount
    ExactCotangentScratch(records, directory=tmp_path, max_bytes=16).close()
    assert len(made) == 3


def test_a_scratch_root_with_no_mount_id_from_its_check_has_no_file(tmp_path, monkeypatch):
    # #6312: the mount ID was thread state that the file read. A root that reached the file without it, from a
    # replaced check or from another thread, got a file that nothing held to a mount.
    import tempfile
    from prismaquant.perturbed_x_cache import StageBSpillScratch
    monkeypatch.setattr(tempfile, "TemporaryFile", lambda **where: pytest.fail("a root with no mount ID got a file"))
    for unchecked in (tmp_path, (tmp_path, None)):
        monkeypatch.setattr(StageBSpillScratch, "require_local_root", classmethod(lambda cls, root: unchecked))
        with pytest.raises((TypeError, ValueError)):
            StageBSpillScratch(directory=tmp_path, max_bytes=1 << 20, nbytes=4096)
