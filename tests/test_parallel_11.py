"""Validation work packages keep serial results on 1, 2 and N replicas, in any completion order."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import random
import sys
from tempfile import TemporaryDirectory
from threading import Event, Lock
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from prismaquant import quality_stage as qs
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, file_sha256hex
from tests.test_exl3_eval import Fake, SNAP, arm as exl3_arm  # noqa: F401
from tests.test_g3_v2 import configuration as g3_configuration  # noqa: F401
from tests.test_validate_native_graph import native_graph, protected_tmp  # noqa: F401
from tests.test_validation_production_cache_identity_audit import _Model, _Tokenizer, _install_local_inputs


def owner(name="r0", world=1, ranks=None, **evidence):
    return {"id": name, "world_size": world, "ranks": list(range(world)) if ranks is None else ranks, **evidence}


def reverse_pool(fn, jobs):
    """Run every job on its own thread. Job k returns only after job k+1 has returned."""
    jobs = list(jobs)
    done = [Event() for _ in jobs] + [Event()]
    done[-1].set()

    def run(i):
        try:
            return fn(jobs[i])
        finally:
            assert done[i + 1].wait(60)
            done[i].set()

    with ThreadPoolExecutor(len(jobs)) as pool:
        return [future.result() for future in as_completed([pool.submit(run, i) for i in range(len(jobs))])]


# --- the shared primitive ------------------------------------------------------------------------------------


def test_partition_is_exact_ordered_and_never_splits_a_group():
    rng = random.Random(11)
    for _ in range(200):
        n, count, group = rng.randrange(40), rng.randrange(1, 9), rng.randrange(1, 5)
        shards = qs.shard_ids(range(n), count, group=group)
        assert len(shards) == count and [i for shard in shards for i in shard] == list(range(n))
        assert all(shard[0] % group == 0 for shard in shards if shard)
        sizes = [math.ceil(len(shard) / group) for shard in shards]
        assert max(sizes) - min(sizes) <= 1
    for bad in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="positive"):
            qs.shard_ids(range(4), bad)
    with pytest.raises(ValueError, match="no units"):
        qs.take_shard(range(2), (2, 3))
    assert qs.parse_shard("1/3") == (1, 3)
    for bad in ("3/3", "-1/2", "1"):
        with pytest.raises(ValueError):
            qs.parse_shard(bad)


@pytest.mark.parametrize("count", [1, 2, 7])
@pytest.mark.parametrize("map_fn", [map, reverse_pool, qs.concurrent_map])
def test_map_replicas_returns_population_order(count, map_fn):
    values = np.random.default_rng(11).lognormal(size=7).tolist()
    replicas = [(owner(f"r{k}"), k) for k in range(count)]
    seen, lock = {}, Lock()

    def score(handle, ids):
        with lock:
            seen[handle] = ids
        return [values[i] for i in ids]

    assert qs.map_replicas(range(7), "b", replicas, score, map_fn=map_fn) == values
    assert sorted(i for ids in seen.values() for i in ids) == list(range(7)) and len(seen) == count


def test_join_refuses_missing_duplicate_unknown_stale_and_partial_shards():
    def shard(units, binding="b", who=None):
        return qs.shard_record(binding, who or owner(f"r{units}"), [(i, i * 0.5) for i in units])

    good = [shard([2, 3]), shard([0, 1])]
    assert qs.join_shards(range(4), "b", good) == [0., .5, 1., 1.5]
    for shards, error in (
        (good[:1], "omit 2 units"), ([], "omit 4 units"), (good + [shard([3], who=owner("late"))], "two validation shards"),
        (good + [shard([4])], "unknown unit"), ([good[0], shard([0, 1], binding="old")], "different measurement"),
        ([shard([0, 1], who=owner("x", device="a")), shard([2, 3], who=owner("x", device="b"))], "two different records"),
    ):
        with pytest.raises(ValueError, match=error):
            qs.join_shards(range(4), "b", shards)
    # True == 1 and 1.0 == 1 in Python. Neither is a unit ID.
    for alias in (True, 1.0):
        with pytest.raises(ValueError, match="unknown unit"):
            qs.join_shards(range(2), "b", [qs.shard_record("b", owner(), [(0, 0.), (alias, 0.)])])
    # One rank of a TP2 collective is not a replica.
    for ranks in ([0], [1], [1, 0], [0, 0], [False, True]):
        with pytest.raises(ValueError, match="complete replica"):
            qs.shard_record("b", owner(world=2, ranks=ranks), [])
        with pytest.raises(ValueError, match="complete replica"):
            qs.join_shards(range(2), "b", [dict(shard([0, 1]), replica=owner(world=2, ranks=ranks))])
    with pytest.raises(ValueError, match="own identity"):
        qs.map_replicas(range(2), "b", [(owner("x"), 0), (owner("x"), 1)], lambda h, ids: ids)
    with pytest.raises(ValueError):  # A replica that loses a window cannot shorten its shard.
        qs.map_replicas(range(4), "b", [(owner(), 0)], lambda h, ids: ids[:-1])


def test_replica_refuses_a_rank_of_a_collective(monkeypatch):
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    here = qs.replica(device="cpu")
    assert here["id"].split(":")[1] == str(os.getpid()) and here["device"] == "cpu" and qs.replica()["id"] == here["id"]
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(ValueError, match="rank of a collective"):
        qs.replica("named")
    assert qs.replica("served", world_size=2, ranks=[0, 1])["world_size"] == 2  # The caller saw both ranks answer.
    with pytest.raises(ValueError, match="complete replica"):
        qs.replica("served", world_size=2, ranks=[1])


def test_shard_files_detect_damage_and_are_never_replaced(tmp_path):
    path = tmp_path / "s.json"
    record = qs.shard_record({"a": 1}, owner(), [(0, 0.1 + 0.2), ("w", None)])
    ref = qs.write_shard(path, record)
    raw = path.read_bytes()
    assert ref["sha256"] == hashlib.sha256(raw).hexdigest() and qs.read_shard(raw) == record
    with pytest.raises(ValueError, match="already exists"):
        qs.write_shard(path, record)
    with pytest.raises(ValueError):
        qs.read_shard(raw[:-5])
    changed = json.loads(raw)
    changed["units"][0][1] += 2 ** -50
    for bad in (changed, dict(json.loads(raw), schema="old"), dict(json.loads(raw), extra=1)):
        with pytest.raises(ValueError):
            qs.read_shard(codec.encoded(bad))
    for value in (float("nan"), float("inf")):
        with pytest.raises(ValueError):
            qs.shard_record("b", owner(), [(0, value)])
    assert path.read_bytes() == raw


# --- assignment and repeat jobs ------------------------------------------------------------------------------


def _kl_runs(parts, repeats, sequences, nll=True):
    rng = np.random.default_rng(1106)
    return [dict(kl=float(np.mean(kl)), kl_per_sample=kl, nll_per_sample=rng.normal(2, .1, sequences).tolist() if nll else [],
                 replay={"mode": "hooks"}, prefetch=None, teacher_record_sha256=str(job % repeats))
            for job in range(parts * repeats) for kl in [rng.lognormal(-3, 1.5, sequences).tolist()]]


def _kl_shards(runs, parts, repeats, sequences, count):
    document = dict(calibration=dict(kl_scope="full_sequence", measurement_purpose="selection"), assignment_materialization="hooks")
    part = dict(row={"label": "a"}, bpp=dict(bpp=5., scope="body", quantizable_entries=1, excluded_entries=0, quantizable_params=0),
                extra={}, read_gb_per_token=None)
    binding = dict(document=document, parts=[dict(part, row={"label": str(a)}) for a in range(parts)], kl_ucb_z=1.,
                   sequences=[sequences] * repeats)
    return [qs.read_shard(codec.encoded(qs.shard_record(binding, owner(f"r{k}", source_prefetch=None), [(j, runs[j]) for j in ids])))
            for k, ids in enumerate(qs.shard_ids(range(parts * repeats), count))]


@pytest.mark.parametrize("nll", [True, False])
def test_kl_percentiles_use_the_complete_population_for_every_shard_count(nll):
    from prismaquant.select_validated_frontier import tail_eta_auto
    from prismaquant.validate_assignments_kl import _kl_repeat_summary, join_kl_shards

    parts, repeats, sequences = 2, 4, 9
    runs = _kl_runs(parts, repeats, sequences, nll)
    expected = []
    for a in range(parts):
        own = runs[a * repeats:(a + 1) * repeats]
        kl, nlls = [r["kl_per_sample"] for r in own], [r["nll_per_sample"] for r in own]
        expected.append(_kl_repeat_summary([r["kl"] for r in own], ucb_z=1., kl_per_sample=sum(kl, []), nll_per_sample=sum(nlls, []),
                                           kl_per_sample_repeats=kl, nll_per_sample_repeats=nlls))
    for count in (1, 2, 3, 8):
        shards = _kl_shards(runs, parts, repeats, sequences, count)
        random.Random(count).shuffle(shards)
        rows = join_kl_shards(shards)["results"]
        for a, (row, want) in enumerate(zip(rows, expected, strict=True)):
            assert row["label"] == str(a) and {k: row[k] for k in want} == want
            pooled = [v for r in runs[a * repeats:(a + 1) * repeats] for v in r["kl_per_sample"]]
            assert row["kl_max"] == max(pooled) and row["kl_p99"] == pytest.approx(np.quantile(pooled, .99), rel=1e-12)
            assert row["kl_p99"] != np.mean([np.quantile(r["kl_per_sample"], .99) for r in runs[a * repeats:(a + 1) * repeats]])
            assert tail_eta_auto(row, "kl_p99") == tail_eta_auto(want, "kl_p99") and tail_eta_auto(row, "kl_p99")[1] == "derived"
            # Without token NLL the series stays absent, with a slack of zero and its reason.
            assert ("nll_p99_repeats" in row) is nll and (nll or tail_eta_auto(row, "nll_p99") == (0., "absent"))


def test_kl_join_refuses_short_series_and_mixed_teacher_records():
    from prismaquant.validate_assignments_kl import join_kl_shards

    for change, error in ((lambda r: r["kl_per_sample"].pop(), "incomplete sequence"), (lambda r: r["nll_per_sample"].pop(), "incomplete sequence"),
                          (lambda r: r.update(teacher_record_sha256="other"), "different teacher records")):
        runs = _kl_runs(2, 2, 4)
        change(runs[3])
        with pytest.raises(ValueError, match=error):
            join_kl_shards(_kl_shards(runs, 2, 2, 4, 2))
    shards = _kl_shards(_kl_runs(2, 2, 4), 2, 2, 4, 2)
    for bad in ([], shards[:1], shards + shards[:1]):
        with pytest.raises(ValueError):
            join_kl_shards(bad)


@pytest.fixture
def kl_cli(tmp_path, monkeypatch):
    from safetensors.torch import save_file
    from transformers import AutoTokenizer
    from prismaquant import validate_assignments_kl as kl
    from prismaquant.production_weight_cache import ProductionWeightCache
    from prismaquant.streamed_model_identity import build_source_model_binding

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding.from_pretrained(torch.randn(8, 32, generator=torch.Generator().manual_seed(1)))
            self.body = torch.nn.Linear(32, 32, bias=False)
            self.body.weight = torch.nn.Parameter(torch.randn(32, 32, generator=torch.Generator().manual_seed(2)))

        def get_input_embeddings(self):
            return self.emb

        get_output_embeddings = get_input_embeddings

        def forward(self, tokens):
            return SimpleNamespace(logits=self.body(self.emb(tokens)) @ self.emb.weight.T)

    root = tmp_path / "model"
    root.mkdir()
    (root / "config.json").write_text('{"model_type":"qwen3","tie_word_embeddings":true}')
    with torch.random.fork_rng(devices=[]):
        model = Model().bfloat16()
    save_file(model.state_dict(), root / "model.safetensors")
    (tmp_path / "base.json").write_text('{"body":"BF16","lm_head":"BF16"}')
    (tmp_path / "fp8.json").write_text('{"body":"FP8_E4M3"}')
    (tmp_path / "probe.pkl").write_bytes(pickle.dumps({"stats": {
        "body": {"n_params": 1024, "in_features": 32, "out_features": 32}, "lm_head": {"n_params": 256, "in_features": 32, "out_features": 8}}}))
    torch.save(model.body.weight.data * 1.25, tmp_path / "body.pt")
    cache = ProductionWeightCache(weights={("body", "FP8_E4M3"): "body.pt"}, levers={}, cache_dir=str(tmp_path),
                                  metadata={"source_binding": build_source_model_binding(root, dtype=torch.bfloat16)})
    (tmp_path / "cache.pkl").write_bytes(pickle.dumps(cache))
    draw = tuple(torch.randint(0, 8, (3, 6), generator=torch.Generator().manual_seed(seed)) for seed in range(3))
    monkeypatch.setattr(kl, "require_cuda_hot_path", lambda *args: torch.device("cpu"))
    monkeypatch.setattr(kl, "stage_multimodal", lambda *args, **kwargs: (str(root), None))
    monkeypatch.setattr(kl, "load_bound_causal_lm", lambda *args, **kwargs: (
        deepcopy(model), {"missing_keys": [], "mismatched_keys": [], "error_msgs": []}))
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *args, **kwargs: object())
    monkeypatch.setattr(kl.calibration_data, "load_validation_calibration", lambda *args: kl.calibration_data.CalibrationDraw(draw))
    with TemporaryDirectory(dir="/var/tmp") as work:
        def run(mode, output, *extra):
            arguments = ["--model", str(root), "--base-assignment", str(tmp_path / "base.json"), "--probe", str(tmp_path / "probe.pkl"),
                         "--assignment", str(tmp_path / "fp8.json"), "--output", str(output), "--work-dir", work,
                         "--formats", "FP8_E4M3,BF16", "--local-files-only", "--source-prefetch", "off", "--calib-repeats", "3",
                         "--n-calib-samples", "3", "--calib-seqlen", "6", "--kl-scope", "full_sequence"]
            arguments += (["--assignment", str(tmp_path / "base.json")] if mode == "hooks" else
                          ["--production-weight-cache", str(tmp_path / "cache.pkl"), "--assignment-materialization", "inplace",
                           "--production-cache-prefetch", "off"])
            return kl.main([*arguments, *extra])
        yield kl, run, tmp_path


def _without_host_facts(document):
    document = deepcopy(document)
    document.pop("source_prefetch")
    for row in document["results"]:
        for run in row["replay"]["repeats"]:
            run.pop("materialized", None)
    return document


@pytest.mark.parametrize("mode,counts", [("hooks", (1, 2, 6)), ("inplace", (1, 2, 3))])
def test_kl_shards_reproduce_the_serial_document(kl_cli, mode, counts):
    kl, run, root = kl_cli
    assert run(mode, root / "serial.json") == 0
    serial = json.loads((root / "serial.json").read_text())
    assert serial["results"][0]["kl_max"] > 0 and len(serial["results"][0]["kl_p99_repeats"]) == 3
    for count in counts:
        paths = [root / f"{count}-{k}.json" for k in range(count)]
        for k in reversed(range(count)):
            assert run(mode, paths[k], "--shard", f"{k}/{count}", "--teacher-records", str(root / "teacher")) == 0
        joined = root / f"joined-{count}.json"
        assert kl.main(["join", "--output", str(joined), *map(str, reversed(paths))]) == 0
        assert _without_host_facts(json.loads(joined.read_text())) == _without_host_facts(serial)
        if mode == "inplace":  # Each replica installs the assignment on its own first repeat, not only on repeat 0.
            for path in paths:
                first, *rest = [run["replay"]["materialized"] for _, run in qs.read_shard(path.read_bytes())["units"]]
                assert first["copied"] == 1 and all(row["skipped"] for row in rest)
        if count > 1:
            with pytest.raises(ValueError, match="omit"):
                kl.main(["join", "--output", str(root / "no.json"), *map(str, paths[1:])])
            assert not (root / "no.json").exists()
    assert len(list((root / "teacher").iterdir())) == 3  # One pinned record set for each draw.
    with pytest.raises(SystemExit):
        run(mode, root / "x.json", "--shard", "0/2")


class _Teacher:
    def __init__(self, scale=1.):
        self.scale, self.calls = scale, 0

    def __call__(self, batch):
        self.calls += 1
        return SimpleNamespace(logits=self.scale * batch.float()[..., None] * torch.arange(5.))


def test_spilled_references_are_ordered_bounded_and_authenticated(tmp_path, monkeypatch):
    from prismaquant import validate_assignments_kl as kl

    ids = torch.randint(0, 9, (6, 4), generator=torch.Generator().manual_seed(11))
    want = [torch.log_softmax(_Teacher()(row[None]).logits, -1) for row in ids]
    refs = kl._SpilledRefLogProbs(_Teacher(), ids, "cpu", kl_scope="full_sequence", out_dir=tmp_path / "a")
    for order in (range(6), reversed(range(6)), (3, 3, 0, 5)):
        for i in order:
            assert torch.equal(refs[i], want[i]) and len(refs._reads.pending) <= 1
    refs.close()
    path = refs._files[2][0]
    raw = path.read_bytes()
    path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    assert torch.equal(refs[1], want[1])  # The damaged record is read ahead. It fails only on its own use.
    with pytest.raises(ValueError, match="differs from its digest"):
        refs[2]
    refs.close()
    last = kl._SpilledRefLogProbs(_Teacher(), ids, "cpu", kl_scope="last_token", out_dir=tmp_path / "b")
    assert torch.equal(last[5], want[5][:, -1:])
    save = torch.save

    def full_disk(value, target):
        if target.name == "ref_0004.pt":
            raise OSError("no space")
        save(value, target)

    monkeypatch.setattr(kl.torch, "save", full_disk)
    with pytest.raises(OSError, match="no space"):  # The constructor joins each save, so no install can follow.
        kl._SpilledRefLogProbs(_Teacher(), ids, "cpu", kl_scope="full_sequence", out_dir=tmp_path / "c")


def test_shared_teacher_records_have_one_winner_and_one_identity(tmp_path, monkeypatch):
    from prismaquant import validate_assignments_kl as kl

    ids, binding = torch.arange(6).reshape(2, 3), {"calib_hash": "h", "kl_scope": "full_sequence"}

    def shared(model, bound=binding, tokens=ids):
        return kl._SpilledRefLogProbs.shared(tmp_path / "t", bound, model, tokens, "cpu", kl_scope="full_sequence")

    rename, slow = os.rename, _Teacher(2.)
    winners = []

    def lose(source, target):
        monkeypatch.setattr(kl.os, "rename", rename)
        winners.append(shared(_Teacher()))  # Another replica publishes first.
        rename(source, target)

    monkeypatch.setattr(kl.os, "rename", lose)
    loser = shared(slow)
    assert slow.calls == 2 and loser.record_sha256 == winners[0].record_sha256
    assert torch.equal(loser[1], torch.log_softmax(_Teacher()(ids[1:]).logits, -1))
    idle = _Teacher()
    assert shared(idle).record_sha256 == loser.record_sha256 and idle.calls == 0
    assert [p.name[0] for p in (tmp_path / "t").iterdir()] != ["."] and len(list((tmp_path / "t").iterdir())) == 1
    with pytest.raises(ValueError, match="different draw"):
        shared(idle, tokens=ids[:1])
    assert shared(_Teacher(), dict(binding, calib_hash="other")).record_sha256 != loser.record_sha256


def test_in_place_replicas_cannot_share_a_process(monkeypatch):
    from prismaquant import validate_assignments_kl as kl

    name = "PRISMAQUANT_EXTERNAL_WEIGHT_MANAGEMENT"
    monkeypatch.delenv(name, raising=False)
    with kl._external_weight_management():
        with ThreadPoolExecutor(1) as pool, pytest.raises(RuntimeError, match="separate processes"):
            pool.submit(kl._external_weight_management().__enter__).result()
        assert os.environ[name] == "1"
    assert name not in os.environ
    with kl._external_weight_management():
        pass


# --- windows, questions and hashes ---------------------------------------------------------------------------


def _dataset(name, config, *, split, cache_dir):
    rng = random.Random(11)
    if "mmlu" in name:
        # The two equal choices of a question give a tie at the letter level only by chance; the answers vary.
        return [{"question": f"q{i} {rng.random()}", "choices": ["x", "y", "z"], "answer": i % 3, "subject": f"s{i % 4}"} for i in range(11)]
    return [{"text": "".join(rng.choice("abcdefgh") for _ in range(400))}]


def _metrics(model, tmp_path, run=None):
    from prismaquant import validation_harness as vh

    common = dict(model=model, tokenizer=_Tokenizer(), load_dataset=_dataset, cache_dir=tmp_path, device=torch.device("cpu"), progress=False, run=run)
    return [vh._wikitext_ppl(n_tokens=103, max_window_tokens=17, **common), vh._mmlu_accuracy(n_questions=7, **common),
            vh._end_kl(assignment={"proj": "INT8_W8A16"}, calib_seqlen=8, calib_n_samples=5, calib_split="test", calib_seed=42,
                       cal_hash="h", **common)]


@pytest.mark.parametrize("count", [1, 2, 5])
def test_harness_metrics_match_serial_on_replicas(count, tmp_path, monkeypatch):
    from prismaquant.validation_harness import replica_run

    monkeypatch.setenv("PRISMAQUANT_VALIDATION_CUDA_GRAPHS", "0")
    with torch.random.fork_rng(devices=[]):
        model = _Model().eval()
    with torch.no_grad():
        serial = _metrics(model, tmp_path)
    assert serial[2] > 0 and 0 < serial[1] < 1
    replicas = [(owner(f"r{k}"), deepcopy(model)) for k in range(count)]
    assert _metrics(None, tmp_path, replica_run(replicas, reverse_pool)) == serial


@pytest.fixture
def harness(tmp_path, monkeypatch):
    from safetensors.torch import save_file
    from prismaquant import validation_harness as vh

    with torch.random.fork_rng(devices=[]):
        model = _Model().eval()
    root = tmp_path / "source"
    root.mkdir()
    save_file(model.state_dict(), root / "model.safetensors")
    (root / "config.json").write_text(json.dumps(vars(model.config)))
    _install_local_inputs(monkeypatch, model, _Tokenizer())
    sys.modules["datasets"].load_dataset = _dataset

    def validate(assignment={"proj": "INT8_W8A16"}, **changed):
        options = dict(cache_dir=tmp_path / "cache", device="cpu", dtype="fp32", n_wikitext_tokens=103, n_mmlu_questions=7,
                       calib_seqlen=8, calib_n_samples=5, progress=False)
        result = vh.validate_artifact(str(root), assignment, **{**options, **changed})
        result.pop("eval_seconds", None)
        return result

    monkeypatch.setenv("PRISMAQUANT_VALIDATION_WIKITEXT_STRIDE", "17")
    return validate, root


def test_harness_shards_join_to_the_serial_record(harness, monkeypatch):
    validate, root = harness
    serial = validate()
    for count in (1, 2, 6):  # The sixth part has no end-KL sample.
        shards = [qs.read_shard(codec.encoded(validate(shard=(k, count)))) for k in reversed(range(count))]
        assert validate(shards=shards) == serial
        if count > 1:
            with pytest.raises(ValueError, match="omit"):
                validate(shards=shards[1:])
            with pytest.raises(ValueError, match="two validation shards"):
                validate(shards=[*shards, shards[0]])
        with pytest.raises(ValueError, match="do not match"):
            validate(shards=shards, calib_seed=43)
    assert validate({"proj": "BF16"}, shards=[validate({"proj": "BF16"}, shard=(0, 1))])["end_kl"] == 0.
    skipped = validate(shards=[validate(shard=(0, 1), n_mmlu_questions=0)], n_mmlu_questions=0)
    assert math.isnan(skipped["ppl_mmlu_acc"]) and skipped["ppl_wikitext"] == serial["ppl_wikitext"]
    (root / "extra").write_text("changed")
    with pytest.raises(ValueError, match="do not match"):  # The shards measured other model bytes.
        validate(shards=shards)


def test_model_digest_equals_the_sorted_serial_stream(tmp_path, monkeypatch):
    from prismaquant import validation_harness as vh

    monkeypatch.setattr(vh, "_HASH_CHUNK_BYTES", 64)
    rng, expected = random.Random(11), hashlib.sha256()
    for name, size in (("b/z", 1000), ("a.bin", 64), ("b.bin", 0), ("a/x", 63), ("c", 129), ("b/a/q", 640)):
        (tmp_path / "m" / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "m" / name).write_bytes(rng.randbytes(size))
    for child in sorted(p for p in (tmp_path / "m").rglob("*") if p.is_file()):
        expected.update(child.relative_to(tmp_path / "m").as_posix().encode() + b"\0" + child.read_bytes())
    assert vh._sha256_model_reference(str(tmp_path / "m")) == (expected.hexdigest(), "local_content")
    # Each even read ends after the read behind it. The digest order does not change.
    read, positions, ended, lock = vh._read_chunk, {}, {}, Lock()

    def late(path, start, size, total):
        with lock:
            position = positions.setdefault((path, start), len(positions))
            ended.setdefault(position, Event())
            follower = ended.setdefault(position + 1, Event())
        try:
            if position % 2 == 0 and position < 4:
                assert follower.wait(60)
            return read(path, start, size, total)
        finally:
            ended[position].set()

    monkeypatch.setattr(vh, "_read_chunk", late)
    assert vh._sha256_model_reference(str(tmp_path / "m"))[0] == expected.hexdigest()
    monkeypatch.setattr(vh, "_read_chunk", read)
    one = tmp_path / "m/b/z"
    assert vh._sha256_model_reference(str(one)) == (hashlib.sha256(one.read_bytes()).hexdigest(), "local_content")
    assert vh._sha256_model_reference("org/name") == (hashlib.sha256(b"hf:org/name").hexdigest(), "remote_identifier")
    for size in (936, 1001):  # A file that shrinks or grows during the stream is refused.
        chunks = vh._file_chunks(one)
        one.write_bytes(bytes(size))
        with pytest.raises(ValueError, match="changed while hashing"):
            vh._hash_chunks(chunks)
        one.write_bytes(bytes(1000))


def test_emulated_kl_shards_join_to_the_serial_result(tmp_path, monkeypatch):
    from prismaquant import emu_forward_kl as emu, model_runtime

    class Config(SimpleNamespace):
        def to_json_string(self, **kwargs):
            return json.dumps(vars(self))

    with torch.random.fork_rng(devices=[]):
        model = _Model().eval()
    model.config = Config(max_position_embeddings=128)
    model.proj.weight.data.add_(torch.randn(8, 128, generator=torch.Generator().manual_seed(3)))
    original = model.proj.weight.data.clone()
    tokenizer = SimpleNamespace(bos_token_id=1, encode=lambda text, **kwargs: [ord(c) % 8 for c in text])
    import transformers
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: model)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: tokenizer)
    monkeypatch.setattr(model_runtime, "initialize_model_runtime", lambda: None)
    text = tmp_path / "text"
    text.write_text("".join(random.Random(11).choice("abcdefgh") for _ in range(90)))

    def measure(shard=None):
        return emu.measure_emulated_kl("m", {"proj": "FP8_E4M3"}, str(text), device="cpu", seqlen=16, shard=shard)

    serial = measure()
    assert serial["kl_all"] > 0 and 0 < serial["n_confident"] < serial["n_positions"] and serial["provenance"]["activation_operations"]["proj"]
    for count in (1, 2, 6):
        paths = [tmp_path / f"{count}-{k}" for k in range(count)]
        for k, path in enumerate(paths):
            qs.write_shard(path, measure((k, count)))
        assert emu.main(["join", "--output", str(tmp_path / "out"), *map(str, reversed(paths))]) == 0
        assert json.loads((tmp_path / "out").read_text()) == serial
    with pytest.raises(ValueError, match="omit"):
        emu.join_emulated_kl([measure((1, 2))])
    with pytest.raises(ValueError, match="no units"):
        measure((6, 7))
    assert torch.equal(model.proj.weight.data, original)


def test_g3_shards_join_below_one_gate(g3_configuration, tmp_path, capsys):  # noqa: F811
    from prismaquant.g3_v2 import main

    g3_configuration["criteria"] = [{"metric": "max_kl", "op": "le", "threshold": 1.}]
    config = tmp_path / "config.json"
    config.write_text(json.dumps(g3_configuration))

    def run(output, *extra):
        code = main(["--config", str(config), "--output", str(tmp_path / output / "result.json"), *map(str, extra)])
        return code, json.loads((tmp_path / output / "result.json").read_bytes())

    def facts(result):
        result = deepcopy(result)
        return [Path(row.pop("path")).name for row in result["artifacts"]], result

    code, serial = run("serial")
    assert code == 0 and serial["gate"]["status"] == "passed"
    for count in (1, 2):
        shards = [run(f"{count}-{k}", "--shard", f"{k}/{count}") for k in range(count)]
        assert all(code == 0 and record["schema"] == qs.SHARD_SCHEMA and "gate" not in record for code, record in shards)
        paths = [tmp_path / f"{count}-{k}" / "result.json" for k in reversed(range(count))]
        code, joined = run(f"joined-{count}", "--join", *paths)
        assert code == 0 and facts(joined) == facts(serial)
    for name, bad in (("missing", paths[:1]), ("twice", [*paths, paths[0]])):
        code, result = run(name, "--join", *bad)
        assert code == 1 and result["measurement"]["status"] == "failed" and result["gate"]["status"] == "not_evaluated"
    paths[0].write_bytes(paths[0].read_bytes().replace(b'"w1"', b'"w0"', 1))
    assert "digest differs" in run("damaged", "--join", *paths)[1]["measurement"]["error"]


def test_exl3_shards_keep_each_device_census(exl3_arm, tmp_path):  # noqa: F811
    from prismaquant import exl3_eval as ev

    def run(shard=None, extra=False):
        fake = Fake(tmp_path)
        fake.extra = extra
        return ev.exl3_eval(**dict(exl3_arm, backend=fake.rt), shard=shard)

    serial = run()
    shards = [qs.read_shard(codec.encoded(run((k, 2)))) for k in (1, 0)]
    joined = ev.join_exl3(shards)
    assert len(joined.pop("replica_reconciliations")) == 2 and joined == serial
    ev._validate(joined)
    leaky = run((0, 2), extra=True)
    unowned = qs.shard_record(leaky["binding"], dict(leaky["replica"], id="other process"), leaky["units"])
    for bad, error in ((shards[:1], "omit"), ([*shards, shards[0]], "two validation shards"), ([], "no EXL3"),
                       ([shards[0], unowned], "unreconciled")):
        with pytest.raises(ValueError, match=error):
            ev.join_exl3(bad)


# --- served endpoints ----------------------------------------------------------------------------------------


@pytest.fixture
def servers(monkeypatch):
    from prismaquant import validate_quantized_model as vqm

    state = SimpleNamespace(log=[], busy=set(), lock=Lock(), fail=set(), metrics={})

    def post(url, payload):
        server = url.split("/v1/")[0]
        with state.lock:
            assert server not in state.busy, "a server got two requests at one time"
            state.busy.add(server)
            prompt = payload.get("prompt") or payload["messages"][0]["content"]
            state.log.append((server, prompt))
            attempt = sum(row == (server, prompt) for row in state.log)
        try:
            if prompt in state.fail:
                raise RuntimeError("down " + prompt[:9])
            if "messages" in payload:
                clean = (hash_of(prompt) + attempt) % 3
                return {"choices": [{"message": {"content": "x</think>y" if clean else prompt[:20]}, "finish_reason": "stop"}]}
            if payload.get("echo"):
                return {"choices": [{"logprobs": {"token_logprobs": [None] + [-(hash_of(prompt + str(i)) % 97) / 31 for i in range(9)]}}]}
            return {"choices": [{"text": prompt * 3}]}
        finally:
            with state.lock:
                state.busy.remove(server)

    monkeypatch.setattr(vqm, "_post_json", post)
    monkeypatch.setattr(vqm, "_get_text", lambda url, **kw: state.metrics.get(url.removesuffix("/metrics"), ""))
    monkeypatch.setattr(vqm, "_health_ok", lambda url: True)
    return vqm, state


def hash_of(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big")


URLS = [f"http://127.0.0.1:{8000 + k}" for k in range(12)]


@pytest.mark.parametrize("count", [2, 5, 12])
def test_endpoint_checks_match_serial_and_keep_repetitions_on_one_server(servers, count):
    vqm, state = servers

    def checks(**fan_out):
        state.log.clear()
        return [vqm.check_generation_sanity(URLS[0], "m", 5, **fan_out), vqm.check_perplexity(URLS[0], "m", 99, 99, 99, **fan_out),
                vqm.check_boundary_behavior(URLS[0], "m", 0, reps=5, **fan_out)]

    serial = checks()
    assert serial[2].metrics["n_defects"] > 5  # More than the example limit: the kept examples are the first five.
    fan_out = dict(replicas=URLS[1:count], map_fn=reverse_pool)
    assert checks(**fan_out) == serial
    homes = {}
    for server, prompt in state.log:
        homes.setdefault(prompt, set()).add(server)
    assert all(len(homes[prompt]) == 1 for prompt in vqm.BOUNDARY_PROMPTS) and len({s for s, _ in state.log}) > 1
    # Two failed prompts on different servers: the report names the one that the serial run reaches first.
    state.fail = {vqm.EVAL_PROMPTS[1], vqm.EVAL_PROMPTS[-1], vqm.GEN_PROMPTS[0], vqm.GEN_PROMPTS[-1], vqm.BOUNDARY_PROMPTS[-1]}
    broken = checks()
    assert not any(check.passed for check in broken) and checks(**fan_out) == broken
    state.fail = set()
    state.metrics[URLS[count - 1]] = "vllm:spec_decode_num_drafts_total 0"
    assert checks(**fan_out)[1].metrics["spec_decode_detected"] is True


def test_endpoint_replicas_need_one_verified_checkpoint(servers):
    vqm, state = servers

    def verify(value, after=None):
        values = iter([value, after or value])
        return lambda **kw: {"model_sha": next(values)}

    def run(first, *others):
        return vqm.run_validation(URLS[0] + "/v1", "m", max_boundary_defects=99, max_ppl=99, max_mean_nll=99, max_p99_nll=99,
                                  verify_checkpoint=first, replicas=others, map_fn=qs.concurrent_map)

    report = run(verify("a"), (URLS[1] + "/v1", verify("a")))
    assert report.passed and report.replica_urls == URLS[1:2] and report.checkpoint_identity == {"model_sha": "a"}
    assert run(verify("a")).checks == report.checks
    for replicas, error in (([verify("a"), (URLS[1], verify("b"))], "different checkpoints"),
                            ([verify("a"), (URLS[1], verify("a", "b"))], "changed during"),
                            ([verify("a"), (URLS[1], None)], "live checkpoint verifier"), ([None, (URLS[1], None)], "live checkpoint"),
                            ([verify("a"), (URLS[0], verify("a"))], "its own server")):
        with pytest.raises(ValueError, match=error):
            run(*replicas)


def test_endpoint_cli_refuses_two_ports_of_one_server(servers, native_graph, tmp_path, capsys):  # noqa: F811
    from prismaquant.checkpoint_identity import checkpoint_identity_from_snapshot
    from prismaquant.shipcard import load_shipcard

    vqm, state = servers
    _, args, model, *_ = native_graph
    for name, pids in (("a", [1, 2]), ("b", [3, 4]), ("shared", [2, 5])):
        (tmp_path / name).write_text(json.dumps({"processes": [{"pid": pid} for pid in pids]}))

    def run(*replicas):
        return vqm.main(["--base-url", URLS[0], "--model-name", "m", "--artifact-dir", str(model), "--shipcard", args.shipcard,
                         "--serve-manifest", str(tmp_path / "a"), "--max-boundary-defects", "99", "--max-ppl", "99", "--max-mean-nll", "99",
                         "--max-p99-nll", "99", *replicas],
                        verify_checkpoint=lambda manifest, **kw: checkpoint_identity_from_snapshot(kw["checkpoint_snapshot"]))

    assert run("--replica", f"{URLS[1]}={tmp_path / 'shared'}") == 1 and "not independent replicas" in capsys.readouterr().err
    assert not state.log and load_shipcard(args.shipcard)["slots"]["ship_gate"] is None
    assert run("--replica", f"{URLS[1]}={tmp_path / 'b'}") == 0
    slot = load_shipcard(args.shipcard)["slots"]["ship_gate"]
    assert slot["passed"] and slot["replica_urls"] == URLS[1:2] and len({server for server, _ in state.log}) == 2
    with pytest.raises(SystemExit):
        vqm.main(["--model-name", "m", "--replica", f"{URLS[1]}=x"])


# --- eager and graph arms ------------------------------------------------------------------------------------


@pytest.fixture
def native_arms(native_graph, monkeypatch, tmp_path):  # noqa: F811
    native, args, model, *_ = native_graph
    names = iter(f"group-{k}" for k in range(99))
    monkeypatch.setattr(qs, "replica", lambda **kw: owner(next(names), **kw))

    def run(*extra):
        monkeypatch.setattr(sys, "argv", ["validate", "--model", str(model), "--shipcard", args.shipcard, "--no-flashinfer-upgrade",
                                          *map(str, extra)])
        return native.main()

    def arm(name, output, *extra):
        graph = ["--no-enforce-eager", "--graph-receipt", args.graph_receipt, "--compilation-config", args.compilation_config]
        return run("--verdict-out", tmp_path / output, *(graph if name == "graph" else ()), *extra)

    return native, model, args.shipcard, run, arm, tmp_path


SLOTS = ("native_export.eager", "native_export.graph")


def test_native_arms_publish_together_after_both_verdicts(native_arms, monkeypatch):
    from prismaquant import shipcard

    native, model, card, run, arm, root = native_arms
    assert arm("graph", "graph") == 0 and arm("eager", "eager") == 0  # Any completion order.
    assert all(shipcard.load_shipcard(card)["slots"][slot] is None for slot in SLOTS)
    publish, writes = shipcard._publish_shipcard, []
    monkeypatch.setattr(shipcard, "_publish_shipcard", lambda out, doc, **kw: writes.append(doc) or publish(out, doc, **kw))
    assert run("--join-verdicts", root / "graph", root / "eager") == 0
    slots = shipcard.load_shipcard(card)["slots"]
    assert len(writes) == 1 and all(slots[slot]["passed"] for slot in SLOTS)
    assert len({slots[slot]["weight_content_sha256"] for slot in SLOTS}) == 1
    # A missing or repeated arm clears both old verdicts.
    assert run("--join-verdicts", root / "eager", root / "eager") == 1
    assert all(shipcard.load_shipcard(card)["slots"][slot] is None for slot in SLOTS)


@pytest.mark.parametrize("case", ["request", "weights", "damaged", "process", "failed", "overwrite"])
def test_native_join_refuses_or_records_a_bad_arm(native_arms, monkeypatch, capsys, case):
    from prismaquant.shipcard import load_shipcard

    native, model, card, run, arm, root = native_arms
    if case == "process":
        monkeypatch.setattr(qs, "replica", lambda **kw: owner("same", **kw))
    assert arm("eager", "eager") == 0
    if case == "overwrite":
        raw = (root / "eager").read_bytes()
        assert arm("eager", "eager") == 1 and (root / "eager").read_bytes() == raw
        return
    if case == "weights":
        (model / "model.safetensors").write_bytes(b"other native weights")
    if case == "failed":
        monkeypatch.setattr(sys.modules["vllm"].LLM, "generate", lambda *a: [])
        assert arm("graph", "graph") == 1
    else:
        arm("graph", "graph", *(["--prompt", "other"] if case == "request" else ()))
    if case == "damaged":
        path = root / "eager"
        path.write_bytes(path.read_bytes().replace(b'"passed":true', b'"passed":null', 1))
    paths = [root / name for name in ("eager", "graph")]
    if case == "weights" and not paths[1].exists():
        paths[1] = paths[0]
    capsys.readouterr()
    assert run("--join-verdicts", *paths) == 1
    slots = load_shipcard(card)["slots"]
    if case == "failed":  # A complete pair of verdicts is recorded, also when one arm failed.
        assert [slots[slot]["passed"] for slot in SLOTS] == [True, False]
    else:
        assert all(slots[slot] is None for slot in SLOTS) and "REFUSED" in capsys.readouterr().err


# --- Stage 4 teacher and served arms -------------------------------------------------------------------------


def _files(path, names):
    return {name: (path / name).read_bytes() for name in names}


def _pins(*paths):
    return [dict(path=str(path), sha256=file_sha256hex(path)) for path in paths]


def test_streamed_teacher_windows_from_replicas_equal_the_serial_teacher(tmp_path, monkeypatch):
    from safetensors.torch import save
    from prismaquant import pact_campaign_gold as gold
    from prismaquant.pact_campaign_io import read_pin, write
    from tests.pact_v2_fixtures import BF, op_row, receipt_fixture
    from tests.test_pact_campaign_gold_streamed import _teacher_checkpoint

    root = tmp_path
    source, plan, inputs = _teacher_checkpoint(root, monkeypatch)
    plan["reference_impl_files"] = {f"reference-{i}.py": write(source, f"reference-{i}.py", b"x")["sha256"] for i in range(5)}
    ids = torch.randint(3, 32, (3, 18), generator=torch.Generator().manual_seed(11))
    mask = torch.zeros_like(ids, dtype=torch.bool)
    mask[0, 9:], mask[2, 1:] = True, True
    gate = write(root, "ids", save(dict(input_ids=ids, completion_mask=mask)))
    plan_pin = write(root, "plan", codec.encoded(plan))
    spec = dict(inputs, gate_ids=gate, kind="teacher", arm="teacher", plan_inputs=plan_pin, teacher_reference_mode="streamed_native")
    gold.streamed_teacher_arm(spec, root, root / "serial", device="cpu")
    names = ["arm.json", "teacher_logits.json", *(f"window-{i}.npy" for i in range(3))]
    serial = _files(root / "serial", names)
    for count in (1, 2, 3):
        outputs = [root / f"{count}-{k}" for k in range(count)]
        for k in reversed(range(count)):
            gold.streamed_teacher_arm(dict(spec, shard=dict(index=k, count=count, replica=f"host{k}")), root, outputs[k], device="cpu")
            assert not (outputs[k] / "arm.json").exists() and not (outputs[k] / "teacher_logits.json").exists()
        shards = _pins(*(path for output in reversed(outputs) for path in sorted(output.glob("window-*.json"))))
        assert len(shards) == 3
        gold.join_arm(spec, root, root / f"joined-{count}", shards)
        assert _files(root / f"joined-{count}", names) == serial
    refused = root / "refused"
    for bad, error in ((shards[1:], "omit 1 units"), ([*shards, shards[0]], "two validation shards"), ([], "shards")):
        with pytest.raises(ValueError, match=error):
            gold.join_arm(spec, root, refused, bad)
    with pytest.raises(ValueError, match="different measurement"):
        gold.join_arm(dict(spec, arm="other"), root, refused, shards)
    with pytest.raises(ValueError, match="complete gate"):
        gold.join_arm(dict(spec, shard={}), root, refused, shards)
    assert not refused.exists()
    window = outputs[1] / "window-1.npy"
    raw = window.read_bytes()
    window.unlink()  # The serial and joined trees hold links to the first inode.
    window.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(ValueError, match="teacher window digest differs for window 1"):
        gold.join_arm(spec, root, refused, shards)
    assert not (refused / "arm.json").exists() and _files(root / "serial", names) == serial
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(ValueError, match="rank of a collective"):
        gold.streamed_teacher_arm(dict(spec, shard=dict(index=0, count=2, replica="rank0")), root, root / "rank", device="cpu")
    # A shard keeps whole sequence batches, because a batch of another size rounds differently.
    shard = lambda k: dict(shard=dict(index=k, count=2, replica="r"))  # noqa: E731
    assert [gold._shard_windows(shard(k), 5, 2) for k in (0, 1)] == [[0, 1, 2, 3], [4]]
    for bad in (dict(index=2, count=2, replica="r"), dict(index=True, count=2, replica="r"), dict(index=0, count=2), None):
        with pytest.raises(ValueError, match="invalid gate shard"):
            gold._shard_windows(dict(shard=bad), 5)
    assert read_pin(root / "joined-3", json.loads(serial["arm.json"])["teacher_logits"])["gate_ids_sha256"] == gate["sha256"]


def test_served_arm_shards_pass_one_whole_population_gate(tmp_path, monkeypatch):
    from prismaquant import pact_campaign_gold as gold
    from prismaquant.commingling_receipt import ComminglingScope
    from prismaquant.pact_campaign_io import read_pin, write
    from prismaquant.pact_campaign_report import file_ref
    from prismaquant.pact_campaign_roles import modeled_roles_digest
    from tests.pact_v2_fixtures import P
    from tests.test_pact_checkpoint_catalog import FORMATS, _json, _minor9_prices

    def put(name, doc):
        return write(tmp_path, name, codec.encoded(doc))

    inputs, modules, census = _minor9_prices(tmp_path, 1)
    scope, plan = ComminglingScope.parse(read_pin(tmp_path, inputs["scope"])), read_pin(tmp_path, inputs["plan_inputs"])
    label, prices = FORMATS[2] + "/proj", _json(tmp_path / "prices/prices.json")
    del prices["stored_frames"]
    frame = prices["frames"][label]
    frame.update(reference_operators=[label], launches={label: census["operators"][label]["launches"]},
                 roles_sha256=modeled_roles_digest(modules["proj"]["roles"]))
    point = dict(point_id="one", assignment=dict(proj=FORMATS[2]), resident_by_rank=[108], wire_bytes=frame["container_bytes"])
    frontier = dict(points=[point], scope_digest=scope.digest(), phase_labels=[P], workload=dict(phases=[[2, 1]]),
                    schedule_sha256=prices["schedule"]["sha256"], caps=dict(resident=[108]))
    gate, windows = file_ref(tmp_path / "gate"), []
    for i, row in enumerate(([.92] + [.01] * 8, [.1] * 8 + [.2])):
        np.save(tmp_path / f"window-{i}.npy", np.log([row]))
        windows.append(dict(path=f"window-{i}.npy", sha256=file_sha256hex(tmp_path / f"window-{i}.npy"), byte_count=200, dtype="float64", shape=[1, 9]))
    state = dict(bound=dict(scope_digest=scope.digest(), model_sha256=scope.checkpoint_sha256), identity={}, binding={},
                 mode="resident_vllm", runtime=census["runtime"])
    spec = dict(**inputs, kind="pact", arm="body", case="case", point_id="one", checkpoint=str(tmp_path), gate_ids=gate,
                source_files=file_ref(tmp_path / "source"), prices=put("modeled", prices), export_binding=file_ref(tmp_path / "export_binding.json"),
                frontier=put("frontier", frontier), proposal=put("proposal", {"__prismaquant__": {"prefill_frontier_replay": point}}))
    # The teacher publishes each window record before its index exists.
    records = [gold._publish_shard(tmp_path, f"window-{i}.json", dict(kind="teacher"), state, owner("teacher"), [(i, dict(window=windows[i]))])
               for i in (0, 1)]
    monkeypatch.setattr(gold, "cell_attests_launch", lambda *a, **kw: True)
    monkeypatch.setattr("prismaquant.pact_campaign_control.require_spark_host", lambda: None)
    generated = SimpleNamespace(token_ids=[0], logprobs=[{0: SimpleNamespace(logprob=-np.log(9))}])
    ranks = [0]

    def forward(*args, **kwargs):
        return [dict(rank=0, records=census["launch_records"][P])], [SimpleNamespace(outputs=[generated])]

    def call(method, **kwargs):
        if method == "logits":
            logits = torch.zeros(2, 9)
            logits[0, int(kwargs["tokens"][0] == 5)] = 1
            probe = SimpleNamespace(rank=ranks[0], hidden=logits, score_logits=lambda x: (x, dict(records={}, fallback_dispatches=0)))
            return [gold.score_window(probe, **kwargs)]
        return [dict(extensions=census["native_extensions"], inventory=census)[method]]

    def serve(output, **changed):
        gold.served_arm(spec | changed, tmp_path, tmp_path / output, plan, modules, point["assignment"], census["runtime"], call, forward,
                        [dict(proj=label)], file_ref(tmp_path / "manifest"), scope, {}, contract_raw=(tmp_path / "contract").read_bytes())
        return tmp_path / output

    shards = []
    for k in (1, 0):  # Each student starts from the record of its own window only.
        output = serve(f"shard-{k}", shard=dict(index=k, count=2, replica=f"tp{k}"), teacher_windows=[records[k]])
        assert sorted(p.name for p in output.iterdir()) == ["shard.json"]
        shards += _pins(output / "shard.json")
    index = put("teacher", gold._teacher_document(state, gate["sha256"], windows))
    whole = spec | dict(teacher_logits=index)
    names = ["arm.json", "served_validation.json", "assignment.json", "resident.json"]
    serial = _files(serve("serial", teacher_logits=index), names)
    one = _pins(serve("one", shard=dict(index=0, count=1, replica="tp"), teacher_logits=index) / "shard.json")
    for name, parts in (("two", shards), ("again", shards[::-1]), ("single", one)):
        gold.join_arm(whole, tmp_path, tmp_path / name, parts)
        assert _files(tmp_path / name, names) == serial
    metrics = json.loads(serial["arm.json"])["metrics"]
    assert metrics["kl_max"] == max(metrics["kl_per_sample"]) and len(set(metrics["kl_per_sample"])) == 2
    refused = tmp_path / "refused"

    def refuse(parts, error, **changed):
        with pytest.raises(ValueError, match=error):
            gold.join_arm(whole | changed, tmp_path, refused, parts)
        assert not (refused / "arm.json").exists() and not (refused / "served_validation.json").exists()

    refuse(shards[:1], "omit 1 units")
    refuse([*shards, *one], "two validation shards")
    refuse(shards, "different measurement", case="other")
    refuse([dict(shards[0], sha256="0" * 64), shards[1]], "SHA-256 mismatch")
    other = gold._teacher_document(state, gate["sha256"], [windows[0], dict(windows[1], sha256="0" * 64)])
    refuse(shards, "another teacher window", teacher_logits=put("other", other))

    def forge(name, **replica):
        record = qs.read_shard((tmp_path / "shard-1/shard.json").read_bytes())
        body = qs.shard_record(record["binding"], dict(record["replica"], **replica), record["units"])
        return [_pins(tmp_path / name)[0] for _ in [qs.write_shard(tmp_path / name, body)]]

    # Two ranks of a TP2 collective cannot stand for the TP1 replica of this plan.
    refuse([*forge("collective", world_size=2, ranks=[0, 1]), shards[1]], "complete TP/EP replica")
    with pytest.raises(ValueError, match="complete replica"):
        forge("rank", world_size=2, ranks=[1])
    ranks[0] = 1
    with pytest.raises(ValueError):
        serve("rank1", shard=dict(index=0, count=2, replica="rank1"), teacher_windows=[records[0]])
    ranks[0] = 0
    with pytest.raises(ValueError, match="unknown unit"):  # The record of its own window did not arrive.
        serve("early", shard=dict(index=1, count=2, replica="tp"), teacher_windows=[records[0]])
    with pytest.raises(ValueError, match="only a gate shard"):
        serve("whole", teacher_windows=records)


def test_teacher_window_write_failure_stops_the_window(tmp_path, monkeypatch):
    from prismaquant import pact_campaign_gold as gold

    x = torch.randn(70, 5, generator=torch.Generator().manual_seed(11))
    probe = lambda: SimpleNamespace(rank=0, hidden=x, score_logits=lambda rows: (rows, {}))  # noqa: E731
    value = gold.score_window(probe(), [1] * 70, tmp_path / "a.npy", None)
    assert value["window"]["sha256"] == file_sha256hex(tmp_path / "a.npy")
    assert np.array_equal(np.load(tmp_path / "a.npy"), x[:-1].numpy())
    opened = gold._open_window
    for limit in (1, 3, 6):  # The header, a middle chunk and the last chunk.
        def broken(path, mode, limit=limit):
            stream = opened(path, mode)
            write, count = stream.write, []

            def fail(raw):
                count.append(1)
                if len(count) == limit:
                    raise OSError("disk full")
                return write(raw)

            stream.write = fail
            return stream

        monkeypatch.setattr(gold, "_open_window", broken)
        with pytest.raises(OSError, match="disk full"):
            gold.score_window(probe(), [1] * 70, tmp_path / f"{limit}.npy", None)


def _score_in_child(path):
    from prismaquant import pact_campaign_gold as gold

    probe = SimpleNamespace(rank=0, hidden=torch.ones(40, 5), score_logits=lambda rows: (rows, {}))
    gold.score_window(probe, [1] * 40, path, None)


def test_a_forked_rank_worker_can_write_a_teacher_window(tmp_path):
    """The parent used the shared IO pool before the engine forked rank zero. No thread of that pool runs in the child."""
    from multiprocessing import get_context
    from prismaquant.io_engine import ENGINE

    assert ENGINE.submit(int, 7).result() == 7
    child = get_context("fork").Process(target=_score_in_child, args=(tmp_path / "w.npy",))
    child.start()
    child.join(60)
    if stuck := child.is_alive():
        child.kill()
        child.join()
    assert not stuck and child.exitcode == 0 and np.array_equal(np.load(tmp_path / "w.npy"), np.ones((39, 5)))
