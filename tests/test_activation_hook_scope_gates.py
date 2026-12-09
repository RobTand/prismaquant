"""Gates that read ``metadata["activation_hook_scope"]`` (#147).

#130 stamped the hooked enumeration's sha256, its size, the rendered count
and a ``render_narrowed`` flag because ``render_scope`` alone cannot tell a
stripe from a whole build. The stamp was written and never read -- provenance
nothing consumes is not a gate. These tests pin the consumers (the render-cost consumer went with
``COST_MODE=production-render-score``, #3448):

1. ``union_production_cache`` refuses shards whose hook digests disagree
   (equal digests is the rule: each stripe hooks the whole enumeration and
   renders its slice, so binding per-shard digests into the identity would
   refuse every striped union);
2. the export fingerprint records which enumeration the shipped bytes were
   rendered against.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import pytest
import torch

from prismaquant.cost_stage_checkpoint import canonical_json_sha256
from prismaquant.streamed_model_identity import STREAMED_MODEL_IDENTITY_SCHEMA
from prismaquant.production_weight_cache import (
    ACTIVATION_HOOK_SCOPE_SCHEMA,
    ProductionWeightCache,
)
from prismaquant import union_production_cache as union
import torch.nn as nn
from prismaquant.production_weight_cache import _LinearActivationCollector, update_priority_reservoir


CODE_IDENTITY = {
    "git_commit": "1" * 40,
    "producer_source_sha256": "2" * 64,
}

HOOK_A = "aa" * 32
HOOK_B = "bb" * 32


def _hook_scope(digest: str, *, hooked: int = 2, rendered: int = 1) -> dict:
    return {
        "schema": ACTIVATION_HOOK_SCOPE_SCHEMA,
        "hooked_qnames_sha256": digest,
        "hooked_qnames": hooked,
        "rendered_qnames": rendered,
        "render_narrowed": rendered != hooked,
    }


def _source_identity() -> dict:
    value_bearing = {
        "config": {"model_type": "test", "hidden_size": 4},
        "weight_map": {
            "model.a.weight": "model.safetensors",
            "model.b.weight": "model.safetensors",
        },
        "shards": [{
            "path": "/source/model.safetensors",
            "size": 128,
            "sha256": "3" * 64,
        }],
        "checkpoint_weight_map": {
            "model.a.weight": "model.safetensors",
            "model.b.weight": "model.safetensors",
        },
    }
    return {
        "schema": STREAMED_MODEL_IDENTITY_SCHEMA,
        "source": "/source",
        "resolved_commit": "source-commit",
        "content_sha256": canonical_json_sha256(
            value_bearing, where="test source identity"
        ),
        **value_bearing,
    }


def _metadata(entries, assignment, *, extra=None) -> tuple[dict, dict]:
    levers = {"gptq": True, "joint_scale_opt": True}
    records = {
        f"{qname}|{fmt}": {
            "schema": "test.render_score.v1",
            "qname": qname,
            "format": fmt,
            "render_format": fmt,
            "score": 1.0,
        }
        for (qname, fmt) in sorted(entries)
    }
    metadata = {
        "render_scope": "assignment",
        "render_retention": "materialized",
        "requested_formats": sorted({
            fmt for fmt in assignment.values() if fmt != "BF16"
        }),
        "requested_entries": len(entries),
        "streaming": True,
        "calib_hash": "4" * 32,
        "format_plan_identity_sha256": "5" * 64,
        "render_mechanism_order": [{
            "name": "gptq",
            "operation": "gptq",
            "scope": "linear",
            "gate_metric": "output_mse",
        }],
        "render_scores": {
            "schema": "prismaquant.production_render_scores.v1",
            "entries": len(records),
            "records": records,
        },
    }
    metadata.update(extra or {})
    return metadata, levers


def _make_shard(
    root: Path,
    *,
    shard_id: str,
    entries: dict,
    assignment: dict,
    hook_scope: dict,
) -> Path:
    bundle = root / shard_id
    weights = bundle / "weights"
    weights.mkdir(parents=True)
    cache_weights = {}
    activation_max_abs = {}
    for index, ((qname, fmt), tensor) in enumerate(sorted(entries.items())):
        filename = f"render-{index}.pt"
        torch.save(tensor, weights / filename)
        cache_weights[(qname, fmt)] = filename
        activation_max_abs[qname] = float(index + 2)
    metadata, levers = _metadata(
        entries, assignment, extra={"activation_hook_scope": hook_scope}
    )
    cache = ProductionWeightCache(
        weights=cache_weights,
        levers=levers,
        activation_max_abs=activation_max_abs,
        failed={},
        cache_dir="weights",
        metadata=metadata,
    )
    cache_path = bundle / "cache.pkl"
    with cache_path.open("wb") as handle:
        pickle.dump(cache, handle, protocol=pickle.HIGHEST_PROTOCOL)
    manifest = bundle / "shard_manifest.json"
    union.create_shard_manifest(
        cache_path=cache_path,
        cache_dir=weights,
        manifest_path=manifest,
        shard_id=shard_id,
        source_model_identity=_source_identity(),
        settings={"schema": "test.settings.v1", "max_act_rows": 512},
        code_identity=CODE_IDENTITY,
        assignment=assignment,
    )
    return manifest


@pytest.fixture(autouse=True)
def _stable_current_code(monkeypatch):
    monkeypatch.setattr(
        union, "_current_code_identity", lambda: dict(CODE_IDENTITY)
    )


ASSIGNMENT = {"model.a": "NVFP4", "model.b": "FP8_E4M3"}


def test_union_refuses_shards_with_disagreeing_hook_digests(tmp_path):
    """Consumer 1: two renderings must not union into one bundle."""
    shard_a = _make_shard(
        tmp_path,
        shard_id="a",
        entries={("model.a", "NVFP4"): torch.arange(8, dtype=torch.bfloat16)},
        assignment=ASSIGNMENT,
        hook_scope=_hook_scope(HOOK_A),
    )
    shard_b = _make_shard(
        tmp_path,
        shard_id="b",
        entries={("model.b", "FP8_E4M3"): torch.arange(6, dtype=torch.bfloat16)},
        assignment=ASSIGNMENT,
        hook_scope=_hook_scope(HOOK_B),
    )
    with pytest.raises(ValueError, match="hook digests differ"):
        union.union_shard_manifests(
            [shard_a, shard_b],
            assignment=ASSIGNMENT,
            output_bundle=tmp_path / "union",
        )


def test_union_accepts_stripes_sharing_one_hook_digest(tmp_path):
    """Equal digests are the pass condition; the merged scope sums the slices.

    Per-shard digests must NOT be bound into the render identity: that would
    refuse every striped union and amount to fixing #130 by disabling
    striping. The shards below render different slice sizes (1 and 2 qnames),
    so exact-equality of the whole scope dict would refuse them; the merged
    scope keeps the shared digest and reports the union's rendered count, so
    a full-coverage union reads ``render_narrowed=False`` exactly like the
    unstriped build it reproduces.
    """
    assignment = {
        "model.a": "NVFP4",
        "model.b": "FP8_E4M3",
        "model.c": "NVFP4",
    }
    shard_a = _make_shard(
        tmp_path,
        shard_id="a",
        entries={("model.a", "NVFP4"): torch.arange(8, dtype=torch.bfloat16)},
        assignment=assignment,
        hook_scope=_hook_scope(HOOK_A, hooked=3, rendered=1),
    )
    shard_b = _make_shard(
        tmp_path,
        shard_id="b",
        entries={
            ("model.b", "FP8_E4M3"): torch.arange(6, dtype=torch.bfloat16),
            ("model.c", "NVFP4"): torch.arange(6, dtype=torch.bfloat16),
        },
        assignment=assignment,
        hook_scope=_hook_scope(HOOK_A, hooked=3, rendered=2),
    )
    output = tmp_path / "union"
    union.union_shard_manifests(
        [shard_a, shard_b], assignment=assignment, output_bundle=output
    )
    _, cache = union.verify_union_manifest(
        output / "union_manifest.json", assignment=assignment
    )
    scope = cache.metadata.get("activation_hook_scope")
    assert scope is not None, "union dropped the activation hook scope"
    assert scope["schema"] == ACTIVATION_HOOK_SCOPE_SCHEMA
    assert scope["hooked_qnames_sha256"] == HOOK_A
    assert scope["hooked_qnames"] == 3
    assert scope["rendered_qnames"] == 3, (
        f"merged scope reports rendered={scope['rendered_qnames']} for a "
        "3-qname union; a shard's slice count leaked into the bundle"
    )
    assert scope["render_narrowed"] is False


def test_export_fingerprint_records_which_enumeration_it_ships():
    """Consumer 3: a shipped artifact names the enumeration its bytes saw."""
    from prismaquant.export_native_compressed import (
        _production_cache_fingerprint,
    )

    cache = ProductionWeightCache(
        weights={("model.a", "NVFP4"): torch.arange(4, dtype=torch.float32)},
        levers={"gptq": True},
        metadata={"activation_hook_scope": _hook_scope(HOOK_A, rendered=1)},
    )
    fingerprint = _production_cache_fingerprint(
        cache, [("model.a", "NVFP4")]
    )
    scope = fingerprint.get("activation_hook_scope")
    assert scope is not None, "export fingerprint dropped the hook scope"
    assert scope["hooked_qnames_sha256"] == HOOK_A


def test_the_uncalled_cache_gates_stay_deleted():
    from prismaquant import production_weight_cache as pwc
    retired = {"assert_same_activation_hook_scope", "require_stored_candidate_render_score", "_WindowLeaseRef"}
    assert not retired & set(vars(pwc))


# --- moved from test_activation_reservoir_row_identity.py -----------------------------
# The activation reservoir must sample the same rows however much a run stores.
#
# One ``torch.Generator`` feeds every hooked Linear's priority reservoir, so the
# slice of the random stream a given Linear receives is a function of how many
# rows every *earlier* hook consumed. If priorities are drawn only for the
# Linears a run happens to STORE, then a run that stores a subset keeps
# different rows than a full run -- and the rendered bytes follow the rows.
#
# ``fill_production_weight_cache`` hooks the full ``eligible_qnames``
# enumeration but stores only ``qnames_needing_activation``, which is
# resume-dependent. So this invariant is what makes a ``--resume`` build
# reproduce a fresh build, and it is a precondition for any per-unit split of a
# render. This docstring described the intended behaviour before the code had it:
# the hook set was the render-narrowed ``qname_set`` until #130/#135 restored the
# full enumeration -- see ``tests/test_striped_render_row_identity.py``.
#
# Salvaged from PR #104 (``tests/test_unit_sharding.py``
# ``test_stored_subset_keeps_the_full_runs_rows``); the sharding machinery that
# PR carried is superseded by ``production_cache_stripes`` +
# ``union_production_cache``, but this invariant is not.

class _ResAttn(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x):
        return self.o_proj(self.q_proj(x))


class _ResModel(nn.Module):
    def __init__(self, hidden=64, layers=4):
        super().__init__()
        self.layers = nn.ModuleList([_ResAttn(hidden) for _ in range(layers)])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


def _collect(model, names, store):
    collector = _LinearActivationCollector(
        model, set(names), max_rows=16, store_qnames=store
    )
    collector.install()
    try:
        with torch.no_grad():
            for _ in range(3):
                model(torch.randn(1, 40, 64))
    finally:
        collector.remove()
    return collector.collected()


def test_stored_subset_keeps_the_full_runs_rows():
    """A run that STORES a subset must sample the same rows as the full run."""
    model = _ResModel().eval()
    names = [
        name for name, mod in model.named_modules()
        if isinstance(mod, nn.Linear)
    ]
    assert len(names) == 8
    subset = set(names[4:])

    torch.manual_seed(0)
    full = _collect(model, names, set(names))
    torch.manual_seed(0)
    partial = _collect(model, names, subset)

    assert set(partial) == subset
    for name in sorted(subset):
        assert torch.equal(full[name], partial[name]), (
            f"{name} sampled different rows when only a subset was stored"
        )


def test_empty_activation_rows_keep_the_existing_reservoir_and_random_stream():
    rows = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    priorities = torch.tensor([0.2, 0.8])
    incoming = torch.empty((0, 2))
    generator = torch.Generator().manual_seed(17)
    before = generator.get_state()

    result_rows, result_priorities = update_priority_reservoir(
        rows, priorities, incoming, max_rows=2, generator=generator
    )
    assert result_rows is rows
    assert result_priorities is priorities
    assert rows.tolist() == [[1.0, 2.0], [3.0, 4.0]]
    assert torch.equal(priorities, torch.tensor([0.2, 0.8]))
    assert incoming.shape == (0, 2)
    assert torch.equal(generator.get_state(), before)
