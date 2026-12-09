"""A packed-MoE expert append must leave the cache's render identity exact.

``fill_packed_expert_cache_entries`` pushes 3-D ``(experts_qname.pn, fmt)``
keys straight into ``cache.weights``.  ``union_production_cache`` treats three
counters as invariants of a materialized cache and refuses the exact union at
its first subcommand when any of them goes stale:

  * ``requested_entries`` must equal the number of scored candidates;
  * each ``render_scores`` record must resolve to a materialized weight.
    Each materialized weight must have at least one score.
  * one ``render_gates`` record per non-MTP cache key (``_merge_render_gates``
    plus the merged-coverage check in ``union_shard_manifests``).

Every packed expert is scored honestly (per-expert render scores summed into
the one record the cache key owns) and every packed entry carries a truthful
gate record: an EMPTY trace, because no progressive-gate mechanism runs on the
packed path, plus the per-expert GPTQ-vs-RTN do-no-harm counts the render did
measure.

Both directions are asserted.  A test that only proves the union PASSES says
nothing about whether the gate can still fire, so each invariant is also
broken on purpose and the specific refusal is pinned.
"""
from __future__ import annotations

import pickle
import shutil
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import pytest
import torch

from prismaquant import union_production_cache as union
from prismaquant.production_weight_cache import (
    ProductionWeightCache,
    fill_packed_expert_cache_entries,
)
from prismaquant.render_cache_paths import cache_weight_filename

from test_packed_expert_cross_domain_gate import ASSIGNMENT, TinyLM
from test_union_production_cache import CODE_IDENTITY, _source_identity


DENSE_QNAME = "model.dense"
DENSE_FMT = "NVFP4"
CALIB_HASH = "4" * 32
FULL_ASSIGNMENT = {DENSE_QNAME: DENSE_FMT, **ASSIGNMENT}
SETTINGS = {
    "schema": "test.union_settings.v1",
    "max_act_rows": 512,
    "dtype": "bf16",
}


@pytest.fixture(autouse=True)
def _stable_current_code(monkeypatch):
    monkeypatch.setattr(
        union, "_current_code_identity", lambda: dict(CODE_IDENTITY)
    )


def _base_metadata() -> dict:
    """Metadata as the non-streaming dense fill leaves it for a shard with no
    dense keys: an empty-but-present ``render_gates`` scope (the union demands
    the key on every shard once any shard has it) and zeroed counters."""
    return {
        "render_scope": "assignment",
        "render_retention": "materialized",
        "requested_formats": [DENSE_FMT],
        "requested_entries": 0,
        "streaming": False,
        "calib_hash": CALIB_HASH,
        "format_plan_identity_sha256": "5" * 64,
        "render_mechanism_order": [{
            "name": "gptq",
            "operation": "gptq",
            "scope": "linear",
            "gate_metric": "output_mse",
        }],
        "render_scores": {
            "schema": "prismaquant.production_render_scores.v1",
            "entries": 0,
            "records": {},
        },
        "render_gates": {
            "enabled": True,
            "entries": 0,
            "mechanisms": {},
            "records": [],
        },
    }


def _packed_only_cache(cache_dir: Path) -> ProductionWeightCache:
    cache_dir.mkdir(parents=True, exist_ok=True)
    return ProductionWeightCache(
        weights={},
        levers={"gptq": True},
        activation_max_abs={},
        failed={},
        cache_dir=str(cache_dir),
        metadata=_base_metadata(),
    )


def _dense_cache(cache_dir: Path) -> ProductionWeightCache:
    """A one-dense-entry cache shaped exactly as the non-streaming fill leaves
    it: score record, gate record with a real mechanism trace, and the three
    counters agreeing with a single cache key."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    fname = cache_weight_filename(DENSE_QNAME, DENSE_FMT)
    torch.save(torch.arange(8, dtype=torch.bfloat16), cache_dir / fname)
    metadata = {
        "render_scope": "assignment",
        "render_retention": "materialized",
        "requested_formats": [DENSE_FMT],
        "requested_entries": 1,
        "streaming": False,
        "calib_hash": CALIB_HASH,
        "format_plan_identity_sha256": "5" * 64,
        "render_mechanism_order": [{
            "name": "gptq",
            "operation": "gptq",
            "scope": "linear",
            "gate_metric": "output_mse",
        }],
        "render_scores": {
            "schema": "prismaquant.production_render_scores.v1",
            "entries": 1,
            "records": {
                f"{DENSE_QNAME}|{DENSE_FMT}": {
                    "qname": DENSE_QNAME,
                    "format": DENSE_FMT,
                    "render_format": DENSE_FMT,
                    "metric": "output_mse",
                    "score": 1.0,
                },
            },
        },
        "render_gates": {
            "enabled": True,
            "entries": 1,
            "mechanisms": {
                "gptq": {
                    "accepted": 1,
                    "rejected": 0,
                    "reasons": {"improved": 1},
                    "package_accepted": 0,
                },
            },
            "records": [{
                "qname": DENSE_QNAME,
                "format": DENSE_FMT,
                "render_format": DENSE_FMT,
                "trace": [{
                    "mechanism": "gptq",
                    "accepted": True,
                    "reason": "improved",
                }],
            }],
        },
    }
    return ProductionWeightCache(
        weights={(DENSE_QNAME, DENSE_FMT): fname},
        levers={"gptq": True},
        activation_max_abs={DENSE_QNAME: 3.0},
        failed={},
        cache_dir=str(cache_dir),
        metadata=metadata,
    )


def _fill_packed(cache: ProductionWeightCache, cache_dir: Path, seed: int = 11):
    torch.manual_seed(seed)
    model = TinyLM().eval()
    calib = torch.randint(0, 32, (2, 64))
    return fill_packed_expert_cache_entries(
        cache,
        model,
        calib,
        render_assignment=ASSIGNMENT,
        levers={"gptq": True},
        profile=None,
        module_token_budget=4096,
        eval_rows_per_expert=8,
        cache_dir=cache_dir,
        progress=False,
    )


def _write_manifest(
    bundle: Path,
    cache: ProductionWeightCache,
    cache_dir: Path,
    *,
    shard_id: str = "sparky",
    assignment=FULL_ASSIGNMENT,
) -> Path:
    cache_path = bundle / "cache.pkl"
    with cache_path.open("wb") as handle:
        pickle.dump(cache, handle, protocol=pickle.HIGHEST_PROTOCOL)
    manifest_path = bundle / "shard_manifest.json"
    union.create_shard_manifest(
        cache_path=cache_path,
        cache_dir=cache_dir,
        manifest_path=manifest_path,
        shard_id=shard_id,
        source_model_identity=_source_identity(),
        settings=SETTINGS,
        code_identity=CODE_IDENTITY,
        assignment=assignment,
    )
    return manifest_path


def _packed_shard(
    tmp_path: Path,
    *,
    fills: int = 1,
    name: str = "shard",
    dense: bool = True,
) -> tuple[Path, Path, ProductionWeightCache]:
    bundle = tmp_path / name
    cache_dir = bundle / "weights"
    cache = _dense_cache(cache_dir) if dense else _packed_only_cache(cache_dir)
    for _ in range(fills):
        _fill_packed(cache, cache_dir)
    return bundle, cache_dir, cache


def _dense_shard(tmp_path: Path, *, name: str = "dense-shard") -> Path:
    """The sibling stripe of an exact union: dense keys only."""
    bundle = tmp_path / name
    cache_dir = bundle / "weights"
    cache = _dense_cache(cache_dir)
    return _write_manifest(bundle, cache, cache_dir, shard_id="sparky")


# ---------------------------------------------------------------------------
# PASS direction
# ---------------------------------------------------------------------------

def test_packed_append_keeps_the_exact_union_manifest_valid(tmp_path):
    bundle, cache_dir, cache = _packed_shard(tmp_path)

    assert len(cache) == 1 + len(ASSIGNMENT)
    metadata = cache.metadata
    assert metadata["requested_entries"] == len(cache)
    assert metadata["render_scores"]["entries"] == len(cache)
    assert metadata["render_gates"]["entries"] == len(cache)
    # The dense records survive the packed append untouched.
    assert (
        metadata["render_scores"]["records"][f"{DENSE_QNAME}|{DENSE_FMT}"][
            "score"
        ] == 1.0
    )
    assert metadata["render_gates"]["mechanisms"]["gptq"]["accepted"] == 1
    # Every packed entry is scored, and the gate record is the truthful
    # "nothing progressive ran" form rather than a synthesized trace step.
    for qname in ASSIGNMENT:
        record = metadata["render_scores"]["records"][f"{qname}|NVFP4"]
        assert record["packed_experts"] == 2
        assert record["experts_scored_with_activations"] == 2
        assert record["metric"] == "output_mse"
        assert record["score"] > 0.0
    packed_gates = [
        row for row in metadata["render_gates"]["records"]
        if row["qname"] in ASSIGNMENT
    ]
    assert len(packed_gates) == len(ASSIGNMENT)
    for row in packed_gates:
        assert row["trace"] == []
        assert row["progressive_gate"] == "not-run"
        assert row["mechanism"] == "batched_gptq_fixed_damp"
        assert row["expert_do_no_harm"]["n_experts"] == 2
    assert set(metadata["packed_expert_coverage"]) == set(ASSIGNMENT)

    _write_manifest(bundle, cache, cache_dir)


def test_packed_shard_unions_with_a_dense_sibling(tmp_path):
    bundle, cache_dir, cache = _packed_shard(
        tmp_path, name="packed-shard", dense=False,
    )
    assert len(cache) == len(ASSIGNMENT)
    packed_manifest = _write_manifest(
        bundle, cache, cache_dir, shard_id="sparklina",
    )
    dense_manifest = _dense_shard(tmp_path)

    output = tmp_path / "union"
    union.union_shard_manifests(
        [dense_manifest, packed_manifest],
        assignment=FULL_ASSIGNMENT,
        output_bundle=output,
    )
    payload, merged = union.verify_union_manifest(
        output / "union_manifest.json", assignment=FULL_ASSIGNMENT
    )
    expected = 1 + len(ASSIGNMENT)
    assert payload["entries"] == expected
    assert merged.metadata["requested_entries"] == expected
    assert merged.metadata["render_scores"]["entries"] == expected
    assert merged.metadata["render_gates"]["entries"] == expected
    assert set(merged.metadata["packed_expert_coverage"]) == set(ASSIGNMENT)


def test_repeated_packed_fill_stays_exact(tmp_path):
    """The M4 lazy gap-fill calls this in a loop over frontier points with
    overlapping assignments. Records are replaced by key, never appended, and
    the counters are recomputed rather than incremented."""
    bundle, cache_dir, cache = _packed_shard(tmp_path, fills=3)

    metadata = cache.metadata
    assert len(cache) == 1 + len(ASSIGNMENT)
    assert metadata["requested_entries"] == len(cache)
    assert metadata["render_scores"]["entries"] == len(cache)
    assert metadata["render_gates"]["entries"] == len(cache)
    pairs = [
        (row["qname"], row["format"])
        for row in metadata["render_gates"]["records"]
    ]
    assert len(pairs) == len(set(pairs))

    _write_manifest(bundle, cache, cache_dir)


# ---------------------------------------------------------------------------
# REFUSE direction — the same gates must still fire when the metadata lies
# ---------------------------------------------------------------------------

def test_manifest_refuses_a_dropped_packed_render_score(tmp_path):
    bundle, cache_dir, cache = _packed_shard(tmp_path)
    victim = f"{sorted(ASSIGNMENT)[0]}|NVFP4"
    records = dict(cache.metadata["render_scores"]["records"])
    assert records.pop(victim, None) is not None
    cache.metadata["render_scores"] = {
        **cache.metadata["render_scores"],
        "entries": len(records),
        "records": records,
    }

    with pytest.raises(ValueError, match="render-score coverage differs from stored weights"):
        _write_manifest(bundle, cache, cache_dir)


def test_manifest_refuses_a_stale_requested_entries_counter(tmp_path):
    bundle, cache_dir, cache = _packed_shard(tmp_path)
    cache.metadata["requested_entries"] = 1  # the pre-packed dense count

    with pytest.raises(
        ValueError, match="requested_entries differs from scored candidates"
    ):
        _write_manifest(bundle, cache, cache_dir)


def test_union_refuses_a_dropped_packed_render_gate(tmp_path):
    bundle, cache_dir, cache = _packed_shard(
        tmp_path, name="packed-shard", dense=False,
    )
    dense_manifest = _dense_shard(tmp_path)

    gates = dict(cache.metadata["render_gates"])
    records = [
        row for row in gates["records"] if row["qname"] not in ASSIGNMENT
    ]
    assert len(records) < len(gates["records"])
    gates["records"] = records
    gates["entries"] = len(records)
    cache.metadata["render_gates"] = gates
    tampered = _write_manifest(
        bundle, cache, cache_dir, shard_id="sparklina",
    )

    with pytest.raises(ValueError, match="render_gates coverage differs"):
        union.union_shard_manifests(
            [dense_manifest, tampered],
            assignment=FULL_ASSIGNMENT,
            output_bundle=tmp_path / "union-bad",
        )


# ---------------------------------------------------------------------------
# #2231: the packed fill's in-scope open refuses a colliding expert full-name
# pair at the directory open -- before the append sidecar is read, before any
# shard is probed or written -- naming both qnames and the shared filename.
# ---------------------------------------------------------------------------


def test_packed_fill_refuses_a_colliding_expert_pair_before_any_write(
    tmp_path,
):
    # A second packed-experts container named ``mlp_experts`` aliases the
    # leaf of ``mlp.experts``: both full names mangle to
    # ``mlp_experts_gate_up_proj``. The refusal fires at the in-scope open,
    # before any activation is collected or written.
    torch.manual_seed(11)
    model = TinyLM().eval()
    model.mlp_experts = TinyLM().mlp.experts
    calib = torch.randint(0, 32, (2, 64))
    cache_dir = tmp_path / "weights"
    cache = _packed_only_cache(cache_dir)
    colliding = {**ASSIGNMENT, "mlp_experts.gate_up_proj": "NVFP4"}

    with pytest.raises(ValueError) as exc_info:
        fill_packed_expert_cache_entries(
            cache,
            model,
            calib,
            render_assignment=colliding,
            levers={"gptq": True},
            profile=None,
            module_token_budget=4096,
            eval_rows_per_expert=8,
            cache_dir=cache_dir,
            progress=False,
        )

    message = str(exc_info.value)
    assert "mlp.experts.gate_up_proj" in message
    assert "mlp_experts.gate_up_proj" in message
    assert "mlp_experts_gate_up_proj__NVFP4.pt" in message
    # No sidecar and no shard landed in the append directory.
    assert not any(cache_dir.iterdir())


def _tessera_packed_lm():
    from test_packed_expert_cross_domain_gate import TinyPackedExperts

    torch.manual_seed(11)
    model = TinyLM().eval()
    model.mlp.experts = TinyPackedExperts(intermediate_size=256)
    return model


@pytest.fixture(scope="module")
def first_packed_fill(tmp_path_factory):
    """One real TESSERA_E4M3_K1_R1024 fill per lever set; each test gets its own copy and the RNG state it left."""
    filled = {}

    def clone(weights, levers, **kwargs):
        key = repr((levers, kwargs))
        if key not in filled:
            src = tmp_path_factory.mktemp("packed-fill") / "weights"
            cache = _packed_only_cache(src)
            lm = _tessera_packed_lm()
            before = {k: v.clone() for k, v in lm.state_dict().items()}
            assert "mlp.experts.down_proj" in fill_packed_expert_cache_entries(
                cache, lm, torch.arange(32).reshape(2, 16),
                render_assignment={"mlp.experts.down_proj": "TESSERA_E4M3_K1_R1024"}, levers=levers,
                profile=None, cache_dir=src, progress=False, **kwargs)
            after = lm.state_dict()
            assert before.keys() == after.keys() and all(torch.equal(before[k], after[k]) for k in before)
            assert not any(m._forward_hooks or m._forward_pre_hooks for m in lm.modules())
            assert not [k for k in vars(cache) if k.startswith("_recipe_cache_")], vars(cache).keys()
            print("VERIFY packed vars", sorted(vars(cache)), flush=True)
            filled[key] = src, pickle.dumps(cache), torch.get_rng_state()
        src, blob, state = filled[key]
        shutil.copytree(src, weights)
        cache, model = pickle.loads(blob), _tessera_packed_lm()
        cache.cache_dir = str(weights)
        assert str(src) not in repr(vars(cache)) and str(src).encode() not in pickle.dumps(cache), repr(vars(cache))
        print("VERIFY packed clone ok", key, flush=True)
        torch.set_rng_state(state)
        return cache, model
    return clone


@pytest.mark.parametrize("replaced,resident", [(False, False), (True, False), (False, True), (True, True)],
                         ids=["intact", "replaced-shard", "resident", "replaced-resident-shard"])
def test_packed_retry_keeps_both_candidate_scores_for_one_weight(tmp_path, first_packed_fill, replaced, resident):
    from prismaquant.activation_operators import FP8_T2, candidate_format

    weights = tmp_path / "weights"
    cache, model = first_packed_fill(weights, {"gptq": False, "tessera_weights_only": True}, eval_rows_per_expert=8)
    rows = torch.arange(32).reshape(2, 16)
    name = "mlp.experts.down_proj"
    base = "TESSERA_E4M3_K1_R1024"
    t2 = candidate_format(base, FP8_T2)

    def fill(fmt):
        return fill_packed_expert_cache_entries(
            cache, model, rows, render_assignment={name: fmt},
            levers={"gptq": False, "tessera_weights_only": True}, profile=None,
            eval_rows_per_expert=8, cache_dir=weights, progress=False)

    path = weights / cache.weights[name, base]
    if resident:
        loaded = cache.get(name, base)
        assert isinstance(loaded, torch.Tensor) and cache.weights[name, base] is loaded
    if replaced:
        torch.save(torch.zeros_like(torch.load(path, weights_only=True)), path)
        if not resident:
            cache = _packed_only_cache(weights)
        with pytest.raises(ValueError, match="render score.*shard SHA-256"):
            fill(t2)
        return
    before = path.read_bytes()
    # The missing dense score still owns its request slot.
    dense = _dense_cache(weights)
    cache.weights.update(dense.weights)
    cache.metadata["requested_entries"] += 1
    assert not cache.failed
    assert not fill(t2)
    assert cache.metadata["requested_entries"] == 3
    del cache.weights[DENSE_QNAME, DENSE_FMT]
    cache.metadata["requested_entries"] -= 1

    t2_key = f"{name}|{t2}"
    scores = cache.metadata["render_scores"]
    t2_score = scores["records"].pop(t2_key)
    assert t2_score["shard_sha256"] == sha256(before).hexdigest()
    scores["entries"] = 1
    # Repair T2 in its existing slot while retaining the score for T1.
    assert not fill(t2)
    assert cache.metadata["requested_entries"] == 2
    assert cache.metadata["render_scores"]["records"][t2_key] == t2_score
    # Older packed metadata used the candidate name for the weight gate.
    cache.metadata["render_gates"]["records"][0]["format"] = t2
    cache.metadata["requested_entries"] = len(cache.weights)
    assert not fill(t2)
    assert path.read_bytes() == before
    assert set(cache.weights) == {(name, base)}
    assert cache.metadata["requested_entries"] == 2
    scores = cache.metadata["render_scores"]["records"]
    assert set(scores) == {f"{name}|{fmt}" for fmt in (base, t2)}
    assert scores[f"{name}|{t2}"] == t2_score
    assert t2_score["render_format"] == base
    assert [(r["qname"], r["format"]) for r in cache.metadata["render_gates"]["records"]] == [(name, base)]


@pytest.mark.parametrize("replaced", [False, True], ids=["intact", "replaced-shard"])
def test_packed_retry_verifies_backing_after_enabling_lru(tmp_path, first_packed_fill, replaced):
    from prismaquant.activation_operators import FP8_T2, candidate_format

    bundle = tmp_path / "packed"
    weights = bundle / "weights"
    levers = {"gptq": True, "tessera_weights_only": True}
    original, model = first_packed_fill(weights, levers)
    rows = torch.arange(32).reshape(2, 16)
    qname = "mlp.experts.down_proj"
    base = "TESSERA_E4M3_K1_R1024"
    t2 = candidate_format(base, FP8_T2)

    def fill(cache, fmt):
        return fill_packed_expert_cache_entries(cache, model, rows,
            render_assignment={qname: fmt}, levers=levers, profile=None,
            cache_dir=weights, progress=False)

    retry = _packed_only_cache(weights)
    retry.weights.update(original.weights)
    retry.levers.update(levers)
    shard = weights / retry.weights[qname, base]
    digest = sha256(shard.read_bytes()).hexdigest()
    loaded = retry.get(qname, base)
    retry.enable_lru(loaded.numel() * loaded.element_size())
    assert retry.weights[qname, base] is loaded

    if replaced:
        torch.save(torch.zeros_like(loaded), shard)
        with pytest.raises(ValueError, match="render score.*shard SHA-256"):
            fill(retry, t2)
        return

    assert not fill(retry, t2)
    assert retry.metadata["render_scores"]["records"][f"{qname}|{t2}"]["shard_sha256"] == digest
    assert retry.compact_for_pickle() == 1
    assignment = {DENSE_QNAME: DENSE_FMT, qname: t2}
    retry.metadata["requested_formats"] = sorted(set(assignment.values()))
    packed = _write_manifest(bundle, retry, weights, shard_id="packed", assignment=assignment)
    sibling = tmp_path / "dense"
    dense = _dense_cache(sibling / "weights")
    dense.levers.update(levers)
    dense.metadata["requested_formats"] = retry.metadata["requested_formats"]
    dense_manifest = _write_manifest(sibling, dense, sibling / "weights", assignment=assignment)
    output = tmp_path / "union"
    union.union_shard_manifests([dense_manifest, packed], assignment=assignment, output_bundle=output)
    _, merged = union.verify_union_manifest(output / "union_manifest.json", assignment=assignment)
    assert merged.metadata["render_scores"]["records"][f"{qname}|{t2}"]["shard_sha256"] == digest


@pytest.mark.parametrize("legacy_t2_shards,dense_pending", [(0, False), (0, True), (1, False), (2, False)],
                         ids=["packed-only", "with-dense-pending", "legacy-t2-only", "legacy-two-repairs"])
def test_packed_retry_repairs_a_reserved_score(tmp_path, legacy_t2_shards, dense_pending):
    from prismaquant.activation_operators import FP8_T2, candidate_format
    from test_packed_expert_cross_domain_gate import TinyPackedExperts

    class TwinLM(TinyLM):
        def __init__(self):
            super().__init__()
            self.second = TinyLM()

        def forward(self, input_ids, use_cache=False):
            return super().forward(input_ids, use_cache) + self.second(input_ids, use_cache)

    bundle = tmp_path / "packed"
    weights = bundle / "weights"
    cache = _packed_only_cache(weights)
    torch.manual_seed(11)
    model = (TwinLM() if legacy_t2_shards == 2 else TinyLM()).eval()
    rows = torch.arange(32).reshape(2, 16)
    qnames = ["mlp.experts.down_proj"]
    if legacy_t2_shards == 2:
        model.second.mlp.experts = TinyPackedExperts(intermediate_size=256)
        qnames.append("second.mlp.experts.down_proj")
    fmt = "NVFP4"
    if legacy_t2_shards:
        model.mlp.experts = TinyPackedExperts(intermediate_size=256)
        cache.levers["tessera_weights_only"] = True
        fmt = candidate_format("TESSERA_E4M3_K1_R1024", FP8_T2)
    base = fmt.partition("@")[0]
    assignment = {DENSE_QNAME: DENSE_FMT, **dict.fromkeys(qnames, fmt)}
    cache.metadata["requested_formats"] = sorted(set(assignment.values()))
    kwargs = dict(render_assignment=assignment, levers=cache.levers, profile=None,
                  cache_dir=weights, progress=False)

    assert set(fill_packed_expert_cache_entries(cache, model, rows, **kwargs)) == set(qnames)
    scores = cache.metadata["render_scores"]
    original = deepcopy(scores["records"])
    scores.update(entries=0, records={})
    (weights / "render_scores.json").unlink()
    if legacy_t2_shards:
        del cache._packed_requested_candidates
    if dense_pending:
        cache.metadata["requested_entries"] += 1
    assert set(cache.weights) == {(qname, base) for qname in qnames}
    assert cache.metadata["requested_entries"] == len(qnames) + dense_pending
    for qname in qnames:
        shard = weights / cache.weights[qname, base]
        before = shard.read_bytes()
        score_key = f"{qname}|{fmt}"
        assert original[score_key]["shard_sha256"] == sha256(before).hexdigest()
        assert not fill_packed_expert_cache_entries(cache, model, rows, include_qnames=[qname], **kwargs)
        assert cache.metadata["requested_entries"] == len(qnames) + dense_pending
        assert cache.metadata["render_scores"]["records"][score_key] == original[score_key]
        assert shard.read_bytes() == before
        cache = pickle.loads(pickle.dumps(cache))
    if dense_pending:
        with pytest.raises(ValueError, match="requested_entries differs from scored candidates"):
            _write_manifest(bundle, cache, weights, shard_id="packed", assignment=assignment)
        return

    packed = _write_manifest(bundle, cache, weights, shard_id="packed", assignment=assignment)
    sibling = tmp_path / "dense"
    dense = _dense_cache(sibling / "weights")
    dense.levers = dict(cache.levers)
    dense.metadata["requested_formats"] = cache.metadata["requested_formats"]
    dense_manifest = _write_manifest(sibling, dense, sibling / "weights", assignment=assignment)
    output = tmp_path / "union"
    union.union_shard_manifests([dense_manifest, packed], assignment=assignment, output_bundle=output)
    _, merged = union.verify_union_manifest(output / "union_manifest.json", assignment=assignment)
    assert merged.metadata["requested_entries"] == len(qnames) + 1
    assert {key: merged.metadata["render_scores"]["records"][key] for key in original} == original


def test_packed_retry_reuses_int4_score(tmp_path, monkeypatch):
    from test_packed_expert_cross_domain_gate import TinyPackedExperts

    weights = tmp_path / "weights"
    cache = _packed_only_cache(weights)
    torch.manual_seed(11)
    model = TinyLM().eval()
    model.mlp.experts = TinyPackedExperts(intermediate_size=128)
    rows = torch.arange(32).reshape(2, 16)
    qname = "mlp.experts.down_proj"

    def fill(fmt):
        return fill_packed_expert_cache_entries(cache, model, rows,
            render_assignment={qname: fmt}, levers=cache.levers,
            profile=None, cache_dir=weights, progress=False)

    assert qname in fill("INT4_W4A16_g128")
    original = deepcopy(cache.metadata["render_scores"])

    def forbid(*args, **kwargs):
        pytest.fail("retry recaptured activations for an unchanged INT4 shard")

    monkeypatch.setattr(model, "forward", forbid)
    assert not fill("INT4_W4A16_G128")
    assert cache.metadata["render_scores"] == original
    assert cache.metadata["requested_entries"] == 1


def test_resident_dense_then_packed_retry_keeps_disk_scores(tmp_path, monkeypatch):
    import json

    from prismaquant import production_weight_cache as pwc
    from prismaquant.activation_operators import FP8_T2, candidate_format
    from prismaquant.perturbed_x_cache import calibration_data_hash
    from test_packed_expert_cross_domain_gate import TinyPackedExperts

    class MixedLM(TinyLM):
        def __init__(self):
            super().__init__()
            self.mlp.experts = TinyPackedExperts(intermediate_size=256)
            self.left = torch.nn.Linear(16, 64, bias=False)
            self.right = torch.nn.Linear(64, 16, bias=False)

        def forward(self, input_ids, use_cache=False):
            x = self.embed(input_ids).reshape(-1, 16)
            x = self.right(self.left(x))
            _, weights, indices = self.mlp.gate(x)
            return self.mlp.experts(x, indices, weights)

    torch.manual_seed(11)
    model = MixedLM().eval()
    rows = torch.arange(32).reshape(2, 16)
    names = ("left", "right")
    packed_names = sorted(ASSIGNMENT)
    shared_name = "mlp.experts.down_proj"
    base = "TESSERA_E4M3_K1_R1024"
    t2 = candidate_format(base, FP8_T2)
    formats = ("FP8_E4M3", "NVFP4", base)
    assignment = dict.fromkeys(packed_names, formats[1]) | dict.fromkeys(names, formats[0])
    assignment[shared_name] = base
    manifests = []
    for dense_name, packed_name in zip(names, packed_names, strict=True):
        bundle = tmp_path / dense_name
        weights = bundle / "weights"
        dense_kwargs = dict(qnames=names, formats=formats, render_qnames=[dense_name],
                            render_assignment=assignment, cache_dir=weights, progress=False,
                            levers={"gptq": True, "tessera_weights_only": True})
        packed_kwargs = dict(render_assignment=assignment, include_qnames=[packed_name],
                             profile=None, cache_dir=weights, progress=False)
        cache = pwc.fill_production_weight_cache(model, rows, **dense_kwargs)
        dense_key = (dense_name, formats[0])
        assert cache.failed == {} and set(cache.weights) == {dense_key}
        assert packed_name in fill_packed_expert_cache_entries(
            cache, model, rows, levers=cache.levers, **packed_kwargs)
        if packed_name == shared_name:
            t2_kwargs = dict(packed_kwargs, render_assignment={shared_name: t2})
            assert not fill_packed_expert_cache_entries(cache, model, rows, levers=cache.levers, **t2_kwargs)
        sidecar = weights / "render_scores.json"
        original = json.loads(sidecar.read_text())["records"]

        def forbid(*args, **kwargs):
            pytest.fail("resident retry recaptured activations or rescored a packed weight")

        retry = pwc.fill_production_weight_cache(model, rows, **dense_kwargs)
        assert retry.metadata["requested_entries"] == 1
        assert set(retry.metadata["render_scores"]["records"]) == {"|".join(dense_key)}
        assert json.loads(sidecar.read_text())["records"] == original
        with monkeypatch.context() as patch:
            patch.setattr(model, "forward", forbid)
            patch.setattr(pwc, "_packed_expert_render_score_record", forbid)
            assert not fill_packed_expert_cache_entries(
                retry, model, rows, levers=retry.levers, **packed_kwargs)
            assignment_retry = deepcopy(retry)
            if packed_name == shared_name:
                assert not fill_packed_expert_cache_entries(retry, model, rows, levers=retry.levers, **t2_kwargs)
                assert retry.weights == assignment_retry.weights
                assert retry.metadata["requested_entries"] == 3
        assert retry.metadata["render_scores"]["records"] == original
        retry = assignment_retry
        assert retry.metadata["requested_entries"] == 2
        assert json.loads(sidecar.read_text())["records"] == original
        retry.metadata["calib_hash"] = calibration_data_hash(rows)
        manifests.append(_write_manifest(bundle, retry, weights, shard_id=dense_name, assignment=assignment))

    output = tmp_path / "union"
    union.union_shard_manifests(manifests, assignment=assignment, output_bundle=output)
    _, merged = union.verify_union_manifest(output / "union_manifest.json", assignment=assignment)
    assert set(merged.weights) == set(assignment.items())
    assert merged.metadata["requested_entries"] == 4


@pytest.mark.parametrize("boundary", ["retry", "union"])
def test_packed_score_refuses_replaced_shard(tmp_path, boundary):
    weights = tmp_path / "weights"
    cache = _packed_only_cache(weights)
    _fill_packed(cache, weights)
    key = ("mlp.experts.down_proj", "NVFP4")
    shard = weights / cache.weights[key]
    weight = torch.load(shard, weights_only=True)
    torch.save(torch.zeros_like(weight), shard)

    with pytest.raises(ValueError, match="render score.*shard SHA-256"):
        if boundary == "retry":
            _fill_packed(_packed_only_cache(weights), weights)
        else:
            _write_manifest(tmp_path, cache, weights, assignment=ASSIGNMENT)
