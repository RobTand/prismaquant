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
from tempfile import TemporaryDirectory, mkdtemp
from threading import Event, Lock
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from prismaquant import quality_stage as qs
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, file_sha256hex
from tests.dag_fixtures.exl3_eval import Fake, SNAP, arm as exl3_arm  # noqa: F401
from tests.dag_fixtures.g3_v2 import configuration as g3_configuration  # noqa: F401
from tests.dag_fixtures.validate_native_graph import native_graph, protected_tmp  # noqa: F401
from tests.dag_fixtures.validation_production_cache_identity_audit import _Model, _Tokenizer, _install_local_inputs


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


def test_join_authenticates_records_in_memory_and_compares_json_types():
    """The Python entry checks the same envelope as the file reader. False is not 0, and True and 1.0 are not 1."""
    binding = dict(seed=0, sharded=[1], image="I")

    def shard(unit, bound=binding):
        return qs.shard_record(bound, owner(f"r{unit}"), [(unit, unit)])

    assert qs.join_shards(range(2), binding, [shard(1), shard(0)]) == [0, 1]
    unit, schema, digest, extra = (shard(1) for _ in range(4))
    unit["units"][0][1] = 999
    schema["schema"], digest["sha256"], extra["more"] = "old", "0" * 64, 1
    for forged in (unit, schema, digest, extra, "text"):
        with pytest.raises(ValueError, match="validation shard"):
            qs.join_shards(range(2), binding, [shard(0), forged])
    for alias in (dict(seed=False), dict(sharded=[True]), dict(sharded=[1.0]), dict(seed=0.0)):
        with pytest.raises(ValueError, match="different measurement"):
            qs.join_shards(range(2), binding, [shard(0), shard(1, binding | alias)])


def test_shard_indices_are_checked_in_every_python_entry():
    from prismaquant.validation_harness import _MetricShard

    for bad in ((-1, 2), (True, 2), (False, 1), (2, 2), (0, 0), (0, True), (0., 1), (0,), 1):
        for entry in (lambda: qs.take_shard(range(4), bad), lambda: _MetricShard(bad)):
            with pytest.raises(ValueError, match="invalid shard"):
                entry()
    assert qs.take_shard(range(4), (1, 2)) == [2, 3] and _MetricShard((1, 2)).shard == (1, 2)


def test_outputs_follow_no_symlink_and_shard_files_take_an_external_pin(tmp_path):
    record = qs.shard_record("b", owner(), [(0, 1)])
    pin = qs.write_shard(tmp_path / "s", record)
    (tmp_path / "real").mkdir()
    (tmp_path / "alias").symlink_to(tmp_path / "real")
    with pytest.raises((ValueError, OSError)):
        qs.write_shard(tmp_path / "alias/s", record)
    assert not list((tmp_path / "real").iterdir())
    (tmp_path / "out").symlink_to(tmp_path / "s")
    with pytest.raises(ValueError, match="already exists"):  # A joined output cannot replace one of its inputs.
        qs.publish_new(tmp_path / "out", b"joined")
    loaded = qs.load_shard(f"{pin['path']}@{pin['sha256']}")
    assert qs.load_shard(tmp_path / "s") == loaded == record
    loaded.update(qs.shard_record("b", owner(), [(0, 2)]))
    with pytest.raises(ValueError, match="external pin"):
        qs.join_shards([0], "b", [loaded])
    (tmp_path / "s").write_bytes(codec.encoded(qs.shard_record("b", owner(), [(0, 2)])))  # It has a valid digest of its own.
    assert qs.load_shard(tmp_path / "s")["units"] == [[0, 2]]
    with pytest.raises(ValueError, match="external pin"):
        qs.load_shard(f"{pin['path']}@{pin['sha256']}")


def test_runtime_identity_names_code_image_and_device_type(monkeypatch):
    import importlib.metadata

    monkeypatch.setattr(qs.platform, "machine", lambda: "aarch64")
    versions = {"transformers": "5.16.1", "tessera-quant": "1.89.0", "compressed-tensors": "0.13.0"}
    monkeypatch.setattr(importlib.metadata, "version", versions.__getitem__)
    here = qs.runtime_identity("cpu", commit="a" * 40)
    assert (here["cpu_arch"], here["transformers"], here["tessera"], here["compressed_tensors"]) == (
        "aarch64", "5.16.1", "1.89.0", "0.13.0")
    versions["transformers"] = "4.57.5"
    changed = qs.runtime_identity("cpu", commit="a" * 40)
    with pytest.raises(ValueError, match="different measurement"):
        qs.join_shards([0], here, [qs.shard_record(changed, owner(), [(0, 1)])])
    assert here["git_commit"] == "a" * 40 and here["torch"] == torch.__version__ and here["device"] == "cpu"
    assert len(here["package_sha256"]) == 64 and here["device_name"] is None
    monkeypatch.setenv("PACT_IMAGE_DIGEST", "sha256:" + "b" * 64)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "GB10")
    names = [qs.runtime_identity(device) for device in ("cuda:0", "cuda:1")]
    assert names[0] == names[1] and names[0]["device_name"] == "GB10" and names[0]["image"].endswith("b" * 64)


def reseal(path, change, target=None):
    """Edit a shard file and renew its own digest, as a writer of the shard directory can."""
    record = qs.read_shard(path.read_bytes())
    change(record)
    (target or path).write_bytes(codec.encoded(qs.shard_record(record["binding"], record["replica"], record["units"])))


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
    return [dict(kl=sum(kl) / len(kl), kl_per_sample=kl, nll_per_sample=rng.normal(2, .1, sequences).tolist() if nll else [],
                 replay={"mode": "hooks"}, prefetch=None, teacher_record_sha256=codec.sha256(job % repeats))
            for job in range(parts * repeats) for kl in [rng.lognormal(-3, 1.5, sequences).tolist()]]


def _kl_shards(runs, parts, repeats, sequences, count, scope="full_sequence"):
    document = dict(calibration=dict(kl_scope=scope, measurement_purpose="selection"), assignment_materialization="hooks")
    part = dict(row={"label": "a"}, bpp=dict(bpp=5., scope="body", quantizable_entries=1, excluded_entries=0, quantizable_params=0),
                extra={}, read_gb_per_token=None)
    binding = dict(document=document, parts=[dict(part, row={"label": str(a)}) for a in range(parts)], kl_ucb_z=1.,
                   sequences=[sequences] * repeats, measurement=dict(dtype="torch.bfloat16"))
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
        shards = _kl_shards(runs, parts, repeats, sequences, count, "full_sequence" if nll else "last_token")
        shards.append(qs.shard_record(shards[0]["binding"], owner("idle", source_prefetch="unused"), []))  # It got no job.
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
                          (lambda r: r.update(nll_per_sample=[]), "incomplete sequence"), (lambda r: r["kl_per_sample"].__setitem__(0, True), "incomplete"),
                          (lambda r: r.update(kl=0.), "mean differs from its sequence rows"),
                          (lambda r: r.update(teacher_record_sha256="0" * 64), "different teacher records")):
        runs = _kl_runs(2, 2, 4)
        change(runs[3])
        with pytest.raises(ValueError, match=error):
            join_kl_shards(_kl_shards(runs, 2, 2, 4, 2))
    runs = _kl_runs(2, 2, 4)
    for name in (None, "0"):  # The jobs agree, but they name no teacher.
        with pytest.raises(ValueError, match="or name none"):
            join_kl_shards(_kl_shards([dict(r, teacher_record_sha256=name) for r in runs], 2, 2, 4, 2))
    with pytest.raises(ValueError, match="incomplete sequence"):  # The last token has no next-token label.
        join_kl_shards(_kl_shards(runs, 2, 2, 4, 2, "last_token"))
    assert join_kl_shards(_kl_shards(runs, 2, 2, 4, 2))["teacher_record_sha256"] == [codec.sha256(0), codec.sha256(1)]
    shards = _kl_shards(runs, 2, 2, 4, 2)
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
        def run(mode, output, *extra, keep_work=True):
            arguments = ["--model", str(root), "--base-assignment", str(tmp_path / "base.json"), "--probe", str(tmp_path / "probe.pkl"),
                         "--assignment", str(tmp_path / "fp8.json"), "--output", str(output), *(["--work-dir", work] if keep_work else []),
                         "--formats", "FP8_E4M3,BF16", "--local-files-only", "--source-prefetch", "off", "--calib-repeats", "3",
                         "--n-calib-samples", "3", "--calib-seqlen", "6", "--kl-scope", "full_sequence"]
            arguments += (["--assignment", str(tmp_path / "base.json")] if mode == "hooks" else
                          ["--production-weight-cache", str(tmp_path / "cache.pkl"), "--assignment-materialization", "inplace",
                           "--production-cache-prefetch", "off"])
            return kl.main([*arguments, *extra])
        yield kl, run, tmp_path


def _pinned_files(paths):
    """Read the file digest and the producer digest independently. Pin alternate files."""
    inputs, expected = [], {}
    for i, path in enumerate(paths):
        raw = path.read_bytes()
        pin = hashlib.sha256(raw).hexdigest() if i % 2 == 0 else None
        inputs.append(f"{path}@{pin}" if pin else str(path))
        expected[json.loads(raw)["sha256"]] = pin
    return inputs, [dict(record_sha256=k, external_pin=expected[k]) for k in sorted(expected)]


def _without_host_facts(document):
    document = deepcopy(document)
    for name in ("source_prefetch", "measurement", "teacher_record_sha256"):
        document.pop(name, None)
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
        inputs, expected = _pinned_files(reversed(paths))
        assert kl.main(["join", "--output", str(joined), *inputs]) == 0
        document = json.loads(joined.read_text())
        assert document["measurement"]["shards"] == expected
        assert _without_host_facts(document) == _without_host_facts(serial)
        assert set(document["teacher_record_sha256"]) == {file_sha256hex(path) for path in (root / "teacher").glob("*/refs.json")}
        assert document["measurement"]["dtype"] == "torch.bfloat16" and document["measurement"]["runtime"]["torch"] == torch.__version__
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


def test_teacher_index_needs_one_canonical_file_for_each_sequence(tmp_path, monkeypatch):
    from prismaquant import validate_assignments_kl as kl

    ids, binding = torch.tensor([[1, 2, 3], [3, 2, 1]]), {"calib_hash": "h"}

    def shared(**changed):
        return kl._SpilledRefLogProbs.shared(tmp_path / "t", binding, _Teacher(), ids, "cpu", **{"kl_scope": "full_sequence", **changed})

    with pytest.raises(ValueError, match="pinned teacher record set does not exist"):
        shared(expected_sha256="0" * 64)
    refs = shared()
    first, digest = refs[0], refs.record_sha256
    refs.close()
    assert shared(expected_sha256=digest).record_sha256 == digest
    with pytest.raises(ValueError, match="external pin"):
        shared(expected_sha256="0" * 64)
    with pytest.raises(ValueError, match="canonical file"):  # Another scope has another shape.
        shared(kl_scope="last_token")
    target, = (tmp_path / "t").iterdir()
    raw = (target / "refs.json").read_bytes()
    record = json.loads(raw)
    (name, sha), other = record["files"]
    outside = tmp_path / "outside.pt"
    outside.write_bytes((target / name).read_bytes())
    for change in (dict(files=[other, other]), dict(files=[["../../outside.pt", sha], other]), dict(files=[[str(outside), sha], other]),
                   dict(files=[[name, None], other]), dict(shape=[1, 3, 0]), dict(shape=[2, 3, 5]), dict(shape=[True, 3, 5]), dict(bytes=1)):
        (target / "refs.json").write_text(json.dumps(record | change))
        with pytest.raises(ValueError, match="canonical file"):
            shared()
    (target / "refs.json").write_bytes(raw.replace(b'{"binding"', b'{"bytes":1,"binding"', 1))
    with pytest.raises(ValueError, match="duplicate teacher record key"):
        shared()
    (target / "refs.json").write_bytes(raw)
    (target / name).unlink()
    (target / name).symlink_to(outside)
    with pytest.raises(OSError):
        shared()[0]
    (target / name).unlink()
    torch.save(first[..., :4].clone(), target / name)
    record["files"][0][1] = file_sha256hex(target / name)
    (target / "refs.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="another shape or dtype"):
        shared()[0]
    (target / name).unlink()
    (target / name).write_bytes(outside.read_bytes())
    (target / "refs.json").write_bytes(raw)
    refs, hashed = shared(), kl.bytes_sha256hex

    def change_after(data):
        digest = hashed(data)
        (target / name).write_bytes(b"changed after the digest")
        return digest

    monkeypatch.setattr(kl, "bytes_sha256hex", change_after)
    assert torch.equal(refs._load(0), first)  # It decodes the bytes that it hashed.
    monkeypatch.setattr(kl, "bytes_sha256hex", hashed)
    with pytest.raises(ValueError, match="differs from its digest"):
        refs._load(0)
    refs.close()


def _teacher_args(root, part, *extra):
    return ["--shard", part, "--teacher-records", str(root / "teacher"), *extra]


def test_damaged_teacher_records_stop_before_the_one_way_install(kl_cli, monkeypatch):
    kl, run, root = kl_cli
    install, calls = kl._materialize_assignment_inplace, []
    monkeypatch.setattr(kl, "_materialize_assignment_inplace", lambda *a, **kw: calls.append(1) or install(*a, **kw))
    assert run("inplace", root / "good", *_teacher_args(root, "1/3")) == 0 and calls == [1]
    record, = (root / "teacher").glob("*/ref_0002.pt")
    record.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="differs from its digest"):
        run("inplace", root / "bad", *_teacher_args(root, "1/3"))
    assert calls == [1] and not (root / "bad").exists()


def test_teacher_pins_reach_the_record_set_of_their_repeat(kl_cli):
    kl, run, root = kl_cli
    assert run("hooks", root / "a", *_teacher_args(root, "0/2")) == 0
    pins = [run["teacher_record_sha256"] for _, run in qs.load_shard(root / "a")["units"]]
    good = [f"--teacher-record-pin={i}={pin}" for i, pin in enumerate(pins)]
    assert run("hooks", root / "b", *_teacher_args(root, "1/2", *good)) == 0
    with pytest.raises(ValueError, match="external pin"):
        run("hooks", root / "c", *_teacher_args(root, "1/2", f"--teacher-record-pin=1={pins[0]}"))
    with pytest.raises(ValueError, match="unknown repeats"):
        run("hooks", root / "c", *_teacher_args(root, "1/2", f"--teacher-record-pin=7={pins[0]}"))
    for bad in ("0=short", "x=" + pins[0]):
        with pytest.raises(SystemExit):
            run("hooks", root / "c", *_teacher_args(root, "1/2", f"--teacher-record-pin={bad}"))


@pytest.mark.parametrize("case", ["checkpoint", "dtype", "frozen", "commit", "device"])
def test_kl_join_refuses_repeats_of_other_bytes_dtype_or_runtime(kl_cli, monkeypatch, case):
    """The path and the options agree. Only the recorded facts show that the second shard measured something else."""
    from safetensors.torch import load_file, save_file

    kl, run, root = kl_cli
    monkeypatch.setenv("PRISMAQUANT_ASSIGNMENT_KL_FROZEN_WEIGHT_CACHE", "1")  # The option below changes it for the process.
    assert run("inplace" if case == "commit" else "hooks", root / "0", *_teacher_args(root, "0/2")) == 0
    extra = []
    if case == "checkpoint":
        weights = root / "model/model.safetensors"
        tensors = load_file(weights)
        save_file(tensors | {"body.weight": tensors["body.weight"] * 0.5}, weights)
    elif case == "dtype":
        extra = ["--dtype", "fp32"]
        load = kl.load_bound_causal_lm

        def load_fp32(*args, **kwargs):
            model, info = load(*args, **kwargs)

            def forward(tokens):
                x = model.body(model.emb(tokens).to(model.body.weight))
                return SimpleNamespace(logits=x @ model.emb.weight.to(x).T)

            model.forward = forward
            return model, info

        monkeypatch.setattr(kl, "load_bound_causal_lm", load_fp32)
    elif case == "frozen":
        extra = ["--disable-frozen-weight-cache"]
    elif case == "commit":
        monkeypatch.setattr(kl, "_git_provenance", lambda: {"commit": "f" * 40, "dirty": False})
    else:
        real = kl.runtime_identity
        monkeypatch.setattr(kl, "runtime_identity", lambda *a, **kw: real(*a, **kw) | {"device_name": "another GPU"})
    sets = set((root / "teacher").iterdir())
    assert run("inplace" if case == "commit" else "hooks", root / "1", *_teacher_args(root, "1/2", *extra)) == 0
    # A teacher of other code, dtype or source is a new record set. The old one is never read.
    fresh = {file_sha256hex(path / "refs.json") for path in set((root / "teacher").iterdir()) - sets}
    assert {row["teacher_record_sha256"] for _, row in qs.load_shard(root / "1")["units"]} <= fresh
    with pytest.raises(ValueError, match="different measurement"):
        kl.main(["join", "--output", str(root / "joined"), str(root / "0"), str(root / "1")])
    assert not (root / "joined").exists()


def test_teacher_reads_end_before_the_work_directory_goes(kl_cli, monkeypatch):
    kl, run, root = kl_cli
    monkeypatch.setenv("TMPDIR", str(root))
    events, started, release = [], Event(), Event()
    load, close, rmtree = kl._SpilledRefLogProbs._load, kl._SpilledRefLogProbs.close, kl.shutil.rmtree

    def slow_load(self, i):
        if i == 1:
            started.set()
            assert release.wait(60)
        value = load(self, i)
        events.append(("loaded", i))
        return value

    def releasing_close(self):
        release.set()
        close(self)

    def fail(model, assignment, ids, refs, **kwargs):
        refs[0]
        assert started.wait(60)  # The read of the next record runs now.
        raise RuntimeError("measurement stopped")

    monkeypatch.setattr(kl._SpilledRefLogProbs, "_load", slow_load)
    monkeypatch.setattr(kl._SpilledRefLogProbs, "close", releasing_close)
    monkeypatch.setattr(kl.shutil, "rmtree", lambda path, *a, **kw: events.append(("removed", Path(path).name[:23])) or rmtree(path, *a, **kw))
    monkeypatch.setattr(kl, "measure_assignment_kl", fail)
    with pytest.raises(RuntimeError, match="measurement stopped"):
        run("hooks", root / "out", keep_work=False)
    assert events[:3] == [("loaded", 0), ("loaded", 1), ("removed", "prismaquant_validate_kl")]


def test_one_run_owns_the_weight_install_from_start_to_end(kl_cli, monkeypatch):
    kl, run, root = kl_cli
    install, measure, copies, held = kl._materialize_assignment_inplace, kl._measure_inplace_assignment_kl, [], []

    def other_thread():
        with ThreadPoolExecutor(1) as pool, pytest.raises(RuntimeError, match="separate processes"):
            pool.submit(kl._external_weight_management().__enter__).result()
        return True

    def spy(*args, **kwargs):
        before, value = other_thread(), measure(*args, **kwargs)
        held.append((before, other_thread()))  # The run keeps it after the hooks of this repeat are gone.
        return value

    monkeypatch.setattr(kl, "_materialize_assignment_inplace", lambda *a, **kw: copies.append(1) or install(*a, **kw))
    monkeypatch.setattr(kl, "_measure_inplace_assignment_kl", spy)
    with kl._external_weight_management(), pytest.raises(RuntimeError, match="separate processes"):
        run("inplace", root / "second")
    with kl._external_weight_management(), ThreadPoolExecutor(1) as pool, pytest.raises(RuntimeError, match="separate processes"):
        pool.submit(measure, None, {}, None, None).result()  # The direct call also refuses before it touches the model.
    assert not copies and not (root / "second").exists()
    assert run("inplace", root / "first") == 0 and copies == [1] and held == [(True, True)] * 3
    with kl._external_weight_management():
        pass


def test_an_in_place_run_does_not_change_a_concurrent_hooks_job(kl_cli, monkeypatch):
    kl, run, root = kl_cli
    monkeypatch.delenv("PRISMAQUANT_EXTERNAL_WEIGHT_MANAGEMENT", raising=False)

    def hooks(name):
        assert run("hooks", root / name, *_teacher_args(root, "0/6")) == 0
        return qs.load_shard(root / name)["units"][0][1]["kl_per_sample"]

    alone, during = hooks("alone"), []
    measure = kl._InstalledWeightHooks.install

    def install(self):
        assert "PRISMAQUANT_EXTERNAL_WEIGHT_MANAGEMENT" not in os.environ
        measure(self)
        if not during:
            with ThreadPoolExecutor(1) as pool:
                during.append(pool.submit(hooks, "during").result())

    monkeypatch.setattr(kl._InstalledWeightHooks, "install", install)
    assert run("inplace", root / "inplace") == 0
    assert during == [alone] and alone[0] > 0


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
        if "shards" in changed:
            assert result["eval_meta"].pop("shards") == [
                dict(record_sha256=d, external_pin=None) for d in sorted(r["sha256"] for r in changed["shards"])]
        for name in ("shard_runtime", "shard_execution") if "shards" in changed else ():
            assert result["eval_meta"].pop(name) == changed["shards"][0]["binding"][name.removeprefix("shard_")]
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
    with pytest.raises(ValueError, match="not both"):
        validate(shard=(0, 1), shards=shards)
    (root / "extra").write_text("changed")
    with pytest.raises(ValueError, match="do not match"):  # The shards measured other model bytes.
        validate(shards=shards)


def _resealed(records, change):
    out = []
    for record in deepcopy(records):
        change(record)
        out.append(qs.shard_record(record["binding"], record["replica"], record["units"]))
    return out


def test_harness_join_needs_the_requested_metrics_counts_and_rows(harness, monkeypatch):
    validate, root = harness
    shards = [validate(shard=(k, 2)) for k in range(2)]

    def without_end_kl(record):
        record["binding"]["metrics"].pop("end_kl")
        record["units"] = [row for row in record["units"] if not row[0].startswith("end_kl:")]

    # A missing end KL of an active assignment is never a measured zero.
    with pytest.raises(ValueError, match="not the requested"):
        validate(shards=_resealed(shards, without_end_kl))

    def shorter(name):
        def change(record):
            count = record["binding"]["metrics"][name]["count"] = record["binding"]["metrics"][name]["count"] - 1
            record["units"] = [row for row in record["units"] if row[0] != f"{name}:{count}"]
        return change

    for name in ("ppl_wikitext", "ppl_mmlu_acc", "end_kl"):
        with pytest.raises(ValueError, match=f"units of {name}"):
            validate(shards=_resealed(shards, shorter(name)))

    def row(name, value):
        def change(record):
            for unit in record["units"]:
                if unit[0] == f"{name}:0":
                    unit[1] = value
        return change

    for name, value in (("ppl_wikitext", [1., 0]), ("ppl_wikitext", [1., 15]), ("ppl_wikitext", [1, 16]), ("ppl_mmlu_acc", True),
                        ("ppl_mmlu_acc", 2), ("end_kl", 0), ("end_kl", None)):
        with pytest.raises(ValueError, match="invalid row"):
            validate(shards=_resealed(shards, row(name, value)))
    with pytest.raises(ValueError, match="no actual dtype"):
        validate(shards=_resealed(shards, lambda record: record["binding"].update(execution={})))
    monkeypatch.setenv("PRISMAQUANT_VALIDATION_SKIP_END_KL", "1")
    skipped = [validate(shard=(k, 2)) for k in range(2)]
    assert math.isnan(validate(shards=skipped)["end_kl"])

    def forged_end_kl(record):
        record["binding"]["metrics"]["end_kl"] = dict(corpus="x", count=5)
        record["units"] += [[f"end_kl:{i}", 9.5] for i in range(5)] if record["units"][0][0] == "ppl_wikitext:0" else []

    with pytest.raises(ValueError, match="not the requested"):
        validate(shards=_resealed(skipped, forged_end_kl))


def test_harness_join_refuses_other_renders_dtypes_and_devices(harness, monkeypatch, tmp_path):
    from prismaquant.production_weight_cache import ProductionWeightCache
    from prismaquant.streamed_model_identity import build_source_model_binding

    validate, root = harness
    plain = [validate(shard=(k, 2)) for k in range(2)]
    torch.save(torch.zeros(8, 128), tmp_path / "proj.pt")
    cache = ProductionWeightCache(weights={("proj", "INT8_W8A16"): "proj.pt"}, levers={}, cache_dir=str(tmp_path),
                                  metadata={"source_binding": build_source_model_binding(root, dtype=torch.float32)})
    (tmp_path / "render.pkl").write_bytes(pickle.dumps(cache))
    monkeypatch.setenv("PRISMAQUANT_VALIDATION_PROD_CACHE", str(tmp_path / "render.pkl"))
    rendered = [validate(shard=(k, 2)) for k in range(2)]
    assert validate(shards=rendered)["end_kl"] == validate()["end_kl"] != validate(shards=plain)["end_kl"]
    assert plain[0]["binding"]["execution"] == {"dtype": "torch.float32", "production_cache": None}
    torch.save(torch.ones(8, 128), tmp_path / "proj.pt")  # The index names the same file with other bytes.
    other = validate(shard=(1, 2))
    device = _resealed(plain[1:], lambda r: r["binding"]["runtime"].update(device="cuda", device_name="GB10"))
    dtype = _resealed(plain[1:], lambda r: r["binding"]["execution"].update(dtype="torch.bfloat16"))
    commit = _resealed(plain[1:], lambda r: r["binding"]["runtime"].update(git_commit="f" * 40))
    for pair in ([plain[0], rendered[1]], [rendered[0], other], [plain[0], *device], [plain[0], *dtype], [plain[0], *commit]):
        with pytest.raises(ValueError, match="different measurement"):
            validate(shards=pair)


def test_harness_join_reports_the_replica_device_and_time(harness):
    from prismaquant import validation_harness as vh

    validate, root = harness
    shards = _resealed([validate(shard=(k, 2)) for k in range(2)], lambda r: (
        r["binding"]["runtime"].update(device="cuda"), r["units"][-1].__setitem__(1, 2.5)))
    result = vh.validate_artifact(str(root), {"proj": "INT8_W8A16"}, cache_dir=root.parent / "cache", device="cpu", dtype="fp32",
                                  n_wikitext_tokens=103, n_mmlu_questions=7, calib_seqlen=8, calib_n_samples=5, progress=False, shards=shards)
    assert result["eval_meta"]["device"] == "cuda" and result["eval_seconds"] == 5.


def test_validation_graph_registry_serializes_threads_and_separates_devices(monkeypatch):
    """CPU fakes. Two threads replay at one time: a second entry into the registry waits for the first one."""
    from prismaquant import kl_measurement as km, validation_harness as vh

    inside, overlaps, entered, second = [], [], Event(), Event()

    class Graph:
        def replay(self):
            inside.append(1)
            overlaps.append(len(inside))
            entered.set()
            assert second.wait(60)  # The other thread is at the registry now.
            inside.pop()

    monkeypatch.setattr(vh, "_VALIDATION_CUDA_GRAPH_REGISTRY", {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(km, "enforce_gpu_memory_budget", lambda *a, **kw: None)
    monkeypatch.setattr(km, "_copy_static_tree", lambda *a: True)
    monkeypatch.setattr(km, "_clone_cuda_graph_output", lambda value: value)
    captures = []
    monkeypatch.setattr(km.CUDAGraphRegistry, "_capture", lambda self, fn, args, kwargs, device, **kw: (
        captures.append(str(device)), km._CUDAGraphEntry(Graph(), (), {}, fn(*args)))[1])
    models = [SimpleNamespace(parameters=lambda device=device: iter([SimpleNamespace(device=torch.device(device))])) for device in ("cuda:0", "cuda:1")]
    run = lambda model: vh._validation_cuda_graph_run("label", model, lambda: "output")  # noqa: E731
    assert [run(model) for model in models] == ["output"] * 2 and captures == ["cuda:0", "cuda:1"]
    assert sorted(vh._VALIDATION_CUDA_GRAPH_REGISTRY) == ["cuda:0", "cuda:1"]
    acquire = km._CUDA_GRAPH_LOCK

    class Lock:
        def __enter__(self):
            if entered.is_set():
                second.set()
            return acquire.__enter__()

        def __exit__(self, *exc):
            return acquire.__exit__(*exc)

    monkeypatch.setattr(km, "_CUDA_GRAPH_LOCK", Lock())
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(run, models[0])
        assert entered.wait(60)
        assert pool.submit(run, models[0]).result(60) == first.result(60) == "output"
    assert overlaps == [1, 1]


def test_wikitext_empties_the_cache_of_its_own_device(monkeypatch, tmp_path):
    from prismaquant import validation_harness as vh

    current, emptied = [0], []

    class On:
        def __init__(self, device):
            self.index = torch.device(device).index

        def __enter__(self):
            self.before, current[0] = current[0], self.index

        def __exit__(self, *exc):
            current[0] = self.before

    monkeypatch.setattr(torch.cuda, "device", On)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(current[0]))
    monkeypatch.setattr(vh, "_validation_cuda_graph_run", lambda *a, **kw: torch.tensor(1.))
    monkeypatch.setattr(torch.Tensor, "to", lambda self, *a, **kw: self)
    model = SimpleNamespace(parameters=lambda: iter([SimpleNamespace(device=torch.device("cuda:1"))]), config=None)
    vh._wikitext_ppl(model=None, tokenizer=_Tokenizer(), load_dataset=_dataset, cache_dir=tmp_path, device=torch.device("cpu"),
                     n_tokens=40, max_window_tokens=20, progress=False, run=vh.replica_run([(owner(), model)]))
    assert emptied == [1, 1] and current == [0]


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

    def late(file, start, size):
        with lock:
            position = positions.setdefault((file.path, start), len(positions))
            ended.setdefault(position, Event())
            follower = ended.setdefault(position + 1, Event())
        try:
            if position % 2 == 0 and position < 4:
                assert follower.wait(60)
            return read(file, start, size)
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


def test_model_digest_reads_one_open_file(tmp_path, monkeypatch):
    from prismaquant import validation_harness as vh

    monkeypatch.setattr(vh, "_HASH_CHUNK_BYTES", 4)
    path, read = tmp_path / "m", vh._read_chunk

    def after_first(change):
        """Run ``change`` between the first read and every later one."""
        done = Event()

        def chunk(file, start, size):
            if start:
                assert done.wait(60)
                return read(file, start, size)
            raw = read(file, start, size)
            change()
            done.set()
            return raw

        monkeypatch.setattr(vh, "_read_chunk", chunk)

    def replace():
        (tmp_path / "next").write_bytes(b"12345678")
        os.replace(tmp_path / "next", path)

    path.write_bytes(b"abcdefgh")
    after_first(replace)
    with pytest.raises(ValueError, match="changed while hashing"):  # Not the digest of abcd5678.
        vh._sha256_model_reference(str(path))
    monkeypatch.setattr(vh, "_read_chunk", read)
    for before, after in ((b"", b"x"), (b"abcd", b"abcde"), (b"abcdef", b"abcd"), (b"abcd", b"")):
        path.write_bytes(before)
        chunks = vh._file_chunks(path)
        path.write_bytes(after)
        with pytest.raises(ValueError, match="changed while hashing"):
            vh._hash_chunks(chunks)
        assert all(file.stream.closed for file in chunks if isinstance(file, vh._HashedFile))
    # A hub snapshot names its files by symlinks. Its digest is the digest of the same tree with plain files.
    for name in ("plain", "hub"):
        (tmp_path / name).mkdir()
    (tmp_path / "blob").write_bytes(b"0123456789")
    (tmp_path / "plain/w").write_bytes(b"0123456789")
    (tmp_path / "hub/w").symlink_to(tmp_path / "blob")
    assert vh._sha256_model_reference(str(tmp_path / "hub")) == vh._sha256_model_reference(str(tmp_path / "plain"))


def _hash_in_child(path, pipe):
    from prismaquant.validation_harness import _sha256_model_reference

    pipe.send(_sha256_model_reference(str(path))[0])


def test_a_forked_process_can_hash_a_model(tmp_path):
    from multiprocessing import get_context
    from prismaquant.io_engine import ENGINE

    assert ENGINE.submit(int, 7).result() == 7
    (tmp_path / "m").write_bytes(b"ab")
    context = get_context("fork")
    parent, pipe = context.Pipe(False)
    child = context.Process(target=_hash_in_child, args=(tmp_path / "m", pipe))
    child.start()
    child.join(60)
    if stuck := child.is_alive():
        child.kill()
        child.join()
    assert not stuck and child.exitcode == 0 and parent.recv() == hashlib.sha256(b"ab").hexdigest()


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
    measurements = set()
    for count in (1, 2, 6):
        paths = [tmp_path / f"{count}-{k}" for k in range(count)]
        for k, path in enumerate(paths):
            qs.write_shard(path, measure((k, count)))
        inputs, expected = _pinned_files(reversed(paths))
        assert emu.main(["join", "--output", str(tmp_path / f"out-{count}"), *inputs]) == 0
        joined = json.loads((tmp_path / f"out-{count}").read_text())
        assert joined["provenance"].pop("shards") == expected
        measurements.add(json.dumps(joined, indent=2).encode())
        ordered = emu.join_emulated_kl([qs.load_shard(path) for path in reversed(inputs)])
        assert (tmp_path / f"out-{count}").read_bytes() == json.dumps(ordered, indent=2).encode()
        assert joined["provenance"].pop("runtime")["torch"] == torch.__version__ and joined == serial
    assert len(measurements) == 1
    raw = paths[0].read_bytes()
    (tmp_path / "alias").symlink_to(paths[0])
    for output in (paths[0], tmp_path / "alias"):
        with pytest.raises(ValueError, match="already exists"):
            emu.main(["join", "--output", str(output), *map(str, paths)])
    assert paths[0].read_bytes() == raw
    with pytest.raises(ValueError, match="omit"):
        emu.join_emulated_kl([measure((1, 2))])
    with pytest.raises(ValueError, match="no units"):
        measure((6, 7))
    assert torch.equal(model.proj.weight.data, original)


def test_emulated_kl_join_checks_every_chunk_row_and_orders_its_evidence():
    from prismaquant import emu_forward_kl as emu

    sizes, rows, acc = (5, 6, 2), [], emu._KLAccumulator()
    for i, n in enumerate(sizes):
        teacher, student = (torch.log_softmax(torch.tensor([row]) * torch.ones(n, 2), -1) for row in ([9., 0.], [float(i), 2.]))
        rows.append(acc.row(teacher, student))
        acc.add(teacher, student)
    binding = dict(chunks=3, positions=list(sizes), missing=[], counts={}, provenance={}, runtime={"device": "cpu"})

    def join(rows, order=(2, 0, 1), bound=binding):
        records = [qs.shard_record(bound, owner(str(i), fallbacks={f"f{i}": 1}, operations={f"op{9 - i}": ["b", "a"], "x": [str(i)]}), [(i, row)])
                   for i, row in enumerate(rows)]
        return emu.join_emulated_kl([records[i] for i in order])

    whole = join(rows)
    assert {k: whole[k] for k in acc.result()} == acc.result() and whole["n_positions"] == 13
    assert json.dumps(whole) == json.dumps(join(rows, (0, 1, 2))) and list(whole["provenance"]["activation_operations"]) == ["op7", "op8", "op9", "x"]
    good = rows[1]
    for bad in ({}, {k: v for k, v in good.items() if k != "n"}, good | {"more": 1}, good | {"n": 5}, good | {"n_conf": 7}, good | {"agree_conf": 7},
                good | {"agree_all": 7}, good | {"n": True}, good | {"kl_sum": 1}, good | {"n_conf": 0, "agree_conf": 0}):
        with pytest.raises(ValueError, match="differs from its chunk"):
            join([rows[0], bad, rows[2]])
    with pytest.raises(ValueError, match="no runtime"):
        join(rows, bound={k: v for k, v in binding.items() if k != "runtime"})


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
        assert sorted(row["record_sha256"] for row in joined["identity"].pop("shards")) == sorted(
            record["sha256"] for _, record in shards)
        assert code == 0 and facts(joined) == facts(serial)
    pins = [f"{path}@{file_sha256hex(path)}" for path in paths]
    code, joined = run("pinned", "--join", *pins)
    assert code == 0 and all(row["external_pin"] for row in joined["identity"]["shards"])
    assert "external pin" in run("wrong-pin", "--join", pins[0], f"{paths[1]}@{'0' * 64}")[1]["measurement"]["error"]
    for name, bad in (("missing", paths[:1]), ("twice", [*paths, paths[0]])):
        code, result = run(name, "--join", *bad)
        assert code == 1 and result["measurement"]["status"] == "failed" and result["gate"]["status"] == "not_evaluated"
    paths[0].write_bytes(paths[0].read_bytes().replace(b'"w1"', b'"w0"', 1))
    assert "digest differs" in run("damaged", "--join", *paths)[1]["measurement"]["error"]


def test_g3_join_repeats_the_retained_comparison(g3_configuration, tmp_path, capsys):  # noqa: F811
    from prismaquant import g3_v2 as g3

    g3_configuration["criteria"] = [{"metric": "max_kl", "op": "le", "threshold": 0.}]
    config = tmp_path / "config.json"
    config.write_text(json.dumps(g3_configuration))

    def run(name, *extra):
        output = tmp_path / name / "result.json"
        code = g3.main(["--config", str(config), "--output", str(output), *map(str, extra)])
        return code, json.loads(output.read_bytes())

    paths = [tmp_path / str(k) / "result.json" for k in (1, 0)]
    assert [run(str(k), "--shard", f"{k}/2")[0] for k in (1, 0)] == [0, 0]
    code, failed = run("failed", "--join", *paths)
    assert code == 1 and failed["gate"]["status"] == "failed" and failed["measurement"]["metrics"]["max_kl"] > 0
    raws = [path.read_bytes() for path in paths]
    for path in paths:
        reseal(path, lambda record: record["units"][0][1].update(kl=[0.] * 4))
    code, forged = run("forged", "--join", *paths)
    assert code == 1 and "differ from the comparison of the current arrays" in forged["measurement"]["error"]
    reseal(paths[0], lambda record: record["units"][0][1].update(kl=[0.] * 3))
    assert "incomplete window" in run("short", "--join", *paths)[1]["measurement"]["error"]
    for path, raw in zip(paths, raws):
        path.write_bytes(raw)
    for name in ("candidate-0.npy", "teacher-1.npy"):  # The same shape with other bytes.
        kept = (tmp_path / name).read_bytes()
        np.save(tmp_path / name, np.ones((4, 7), dtype="f"))
        code, stale = run("stale-" + name, "--join", *paths)
        assert code == 1 and "checksum differs" in stale["measurement"]["error"]
        (tmp_path / name).write_bytes(kept)
    for shards in ([], [qs.shard_record({"execution": {"backend": "streamed"}}, owner(), [])]):
        with pytest.raises(ValueError, match="configured candidate backend"):
            g3.join_g3(g3_configuration, tmp_path / "x", shards)
    # A failed part reports its error and leaves its path free for the retry.
    output = tmp_path / "part/shard.json"
    assert g3.main(["--config", str(config), "--output", str(output), "--shard", "63/64"]) == 1 and not output.exists()
    assert "no units" in capsys.readouterr().err
    assert g3.main(["--config", str(config), "--output", str(output), "--shard", "0/1"]) == 0


def test_g3_streamed_join_checks_the_current_wires_and_orders_the_evidence(g3_configuration, tmp_path):  # noqa: F811
    from prismaquant import g3_v2 as g3

    rows = g3.measure_g3(g3_configuration, tmp_path / "r", shard=(0, 1))["units"]
    (tmp_path / "wire").write_bytes(b"wire")
    config = dict(g3_configuration, candidate=dict(
        backend="streamed", model=str(tmp_path), max_resident_bytes=1, source_prefetch="off", source_prefetch_max_bytes=1, assignments=[
            dict(qname="q", format="F", render=dict(kind="exl3", wire=dict(path=str(tmp_path / "wire"), sha256=file_sha256hex(tmp_path / "wire"))))]))
    prepare = g3.prepare_g3
    g3_prepared = prepare(g3_configuration, verify=True)
    checked = []

    def prepared(config, *, verify=False, **kwargs):
        checked.append(verify)
        return (*g3_prepared[:-1], None)

    execution = {"backend": "streamed", "layers": [0]}
    shards = [qs.shard_record(g3._shard_binding(config, execution), owner(f"r{i}", source_prefetch={"replica": i}), [rows[i]]) for i in (1, 0)]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(g3, "prepare_g3", prepared)
        for name, order in (("a", shards), ("b", shards[::-1])):
            facts = g3.join_g3(config, tmp_path / name, order)
            assert facts["identity"]["execution"]["source_prefetch"] == [{"replica": 0}, {"replica": 1}] and checked[-1] is True
        other = qs.shard_record(dict(shards[1]["binding"], runtime=dict(shards[1]["binding"]["runtime"], device_name="other")), owner("x"), [rows[0]])
        with pytest.raises(ValueError, match="different measurement"):
            g3.join_g3(config, tmp_path / "c", [shards[0], other])
        (tmp_path / "wire").write_bytes(b"WIRE")
        with pytest.raises(ValueError, match="wire"):
            g3.join_g3(config, tmp_path / "c", shards)


def test_exl3_shards_keep_each_device_census(exl3_arm, tmp_path):  # noqa: F811
    from prismaquant import exl3_eval as ev

    def run(shard=None, extra=False):
        fake = Fake(tmp_path)
        fake.extra = extra
        return ev.exl3_eval(**dict(exl3_arm, backend=fake.rt), shard=shard)

    serial = run()
    shards = [qs.read_shard(codec.encoded(run((k, 2)))) for k in (1, 0)]
    for i, shard in enumerate(shards):
        qs.write_shard(tmp_path / f"part{i}", shard)
    inputs, expected = _pinned_files([tmp_path / "part0", tmp_path / "part1"])
    joined = ev.join_exl3([qs.load_shard(path) for path in inputs])
    assert joined.pop("shards") == expected
    assert joined.pop("shard_runtime")["torch"] == torch.__version__
    assert len(joined.pop("replica_reconciliations")) == 2 and joined == serial
    second = deepcopy(shards[0])  # The census of part 1 differs, and its replica finishes first.
    second["replica"]["id"] = "second"
    second["replica"]["resident_reconciliation"]["weight_cpu_bytes"] += 1
    second = qs.shard_record(second["binding"], second["replica"], second["units"])
    both = ev.join_exl3([second, shards[1]])
    assert both == ev.join_exl3([shards[1], second]) and [row["replica"] for row in both["replica_reconciliations"]][1] == "second"
    assert both["resident_reconciliation"] == shards[1]["replica"]["resident_reconciliation"]
    other = qs.shard_record(dict(second["binding"], runtime={"device_name": "other"}), second["replica"], second["units"])
    with pytest.raises(ValueError, match="different measurement"):
        ev.join_exl3([shards[1], other])
    with pytest.raises(ValueError, match="no units"):
        ev.join_exl3([*shards, qs.shard_record(shards[0]["binding"], owner("idle", resident_reconciliation={}), [])])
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
    with pytest.raises(SystemExit):
        run("--replica", URLS[1])
    assert "URL=MANIFEST" in capsys.readouterr().err


def test_replica_processes_are_named_by_host_namespace_and_pid():
    from prismaquant.validate_quantized_model import _require_independent_servers as check

    def server(url="http://127.0.0.1:8000", *, pids=(1, 7), namespace=None, **facts):
        return url, dict(processes=[dict(pid=pid, **({"pid_namespace": namespace} if namespace else {})) for pid in pids], **facts)

    boot = lambda name: dict(host_identity=dict(boot_id=name))  # noqa: E731
    # Each container has its own PID 1: on two hosts, and in two PID namespaces of one host.
    for first, second in (
        (server(hostname="sparky"), server(hostname="sparklina")), (server(**boot("a")), server(**boot("b"))),
        (server(namespace="pid:[1]", hostname="c1", **boot("a")), server(namespace="pid:[2]", hostname="c2", **boot("a"))),
        (server("http://sparky:8000"), server("http://sparklina:8000")),
    ):
        check([first, second])
    # Two names of one server stay one server, also when its containers have two hostnames.
    for first, second in (
        (server(hostname="sparky"), server("http://sparky:8001", hostname="sparky", pids=(7,))),
        (server(namespace="pid:[1]", hostname="c1", **boot("a")), server(namespace="pid:[1]", hostname="c2", **boot("a"))),
        (server(), server()), (server(hostname="a"), server(hostname="b", pids=())),
    ):
        with pytest.raises(ValueError, match="not independent replicas"):
            check([first, second])


def test_replicas_need_one_serving_contract():
    from prismaquant.validate_quantized_model import _require_independent_servers as check

    def server(name, port, *flags, **facts):
        return "http://127.0.0.1", dict(hostname=name, processes=[{"pid": 1}], image="I", launch_flags=[
            "vllm", "serve", "<path>", "--host", "0.0.0.0", f"--port={port}", "--seed", "0", *flags], **facts)

    check([server("a", 8000), server("b", 8001)])
    for other in (server("b", 8001, "--kv-cache-dtype", "fp8"), server("b", 8001, gpu_name="other"),
                  server("b", 8001, package_versions={"vllm": "0"}), server("b", 8001, pq_env={"TESSERA_SERVE_MODE": "x"})):
        with pytest.raises(ValueError, match="serving contracts"):
            check([server("a", 8000), other])


def test_draft_acceptance_pools_all_servers(servers):
    vqm, state = servers

    def serve(*counts):
        state.metrics.clear()
        for url, (drafts, accepted) in zip(URLS, counts):
            state.metrics[url] = (f"vllm:spec_decode_num_drafts_total {drafts}\n"
                                  f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{position="0"}} {accepted}')
        return vqm.check_mtp_acceptance(URLS[0], 0.6, replicas=URLS[1:len(counts)])

    passed = serve((100, 59), (100, 81), (0, 0))  # One server alone is below the limit. An idle server adds no draft.
    assert passed.passed and passed.metrics["accept_rate_p0"] == .7 and passed.metrics["drafts"] == 200
    assert [row["drafts"] for row in passed.metrics["servers"]] == [100, 100, 0]
    failed = serve((100, 90), (900, 500))  # The primary server passes alone. The pool does not.
    assert not failed.passed and failed.metrics["accepted_p0"] == 590
    assert "skipping" in serve((0, 0), (0, 0)).detail
    alone = vqm.check_mtp_acceptance(URLS[0], 0.6)
    assert alone.metrics == {"drafts": 0.}
    state.metrics.clear()
    state.metrics[URLS[0]] = "vllm:spec_decode_num_drafts_total 10\nvllm:spec_decode_num_accepted_tokens_per_pos_total{position=\"0\"} 7"
    assert vqm.check_mtp_acceptance(URLS[0], 0.6).metrics == {"drafts": 10., "accepted_p0": 7., "accept_rate_p0": .7}


# --- eager and graph arms ------------------------------------------------------------------------------------


@pytest.fixture
def native_arms(native_graph, monkeypatch, tmp_path):  # noqa: F811
    from prismaquant import replica_shards

    native, args, model, *_ = native_graph
    names = iter(f"group-{k}" for k in range(99))
    monkeypatch.setattr(replica_shards, "replica", lambda **kw: owner(next(names), **kw))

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


def _slots(card):
    from prismaquant.shipcard import load_shipcard

    return [load_shipcard(card)["slots"][slot] for slot in SLOTS]


def _edit_verdict(path, target=None, **metrics):
    """Edit the metrics of a verdict and of its slot record, then renew the digest."""
    def change(record):
        for part in (record["units"][0][1], record["units"][0][1]["slot_record"]):
            part["metrics"].update(metrics)
    reseal(path, change, target)


def test_native_slots_keep_the_facts_of_their_own_arm(native_arms, monkeypatch):
    from prismaquant import shipcard, shipcard_slots

    native, model, card, run, arm, root = native_arms
    real = shipcard.git_provenance
    clock = iter(f"2026-12-26T0{k}:00:00+0000" for k in range(1, 9))
    monkeypatch.setattr(shipcard_slots.time, "strftime", lambda *a: next(clock))
    monkeypatch.setattr(shipcard, "git_provenance", lambda *a, **kw: {**real(*a, **kw), "commit": "a" * 40})
    assert arm("eager", "eager") == 0 and arm("graph", "graph") == 0
    monkeypatch.setattr(shipcard, "git_provenance", lambda *a, **kw: {**real(*a, **kw), "commit": "b" * 40})
    pins = [f"{root / name}@{file_sha256hex(root / name)}" for name in ("eager", "graph")]
    assert run("--join-verdicts", *pins, "--prompt", "The capital of France is", "--tensor-parallel-size", "1") == 0
    slots = _slots(card)
    expected = sorted([dict(record_sha256=json.loads((root / arm).read_bytes())["sha256"],
                            external_pin=file_sha256hex(root / arm)) for arm in ("eager", "graph")],
                      key=lambda item: item["record_sha256"])
    assert all(slot["shards"] == expected for slot in slots)
    assert [slot["git_commit"] for slot in slots] == ["a" * 40] * 2
    assert [slot["filled_at"][:13] for slot in slots] == ["2026-12-26T01", "2026-12-26T02"]
    binding = qs.load_shard(root / "eager")["binding"]
    assert binding["packages"]["torch"] == torch.__version__.partition("+")[0] or binding["packages"]["torch"] == torch.__version__
    assert binding["runtime"]["git_commit"] == "a" * 40 and "flashinfer_version" in binding["request"]
    publish, writes = shipcard._publish_shipcard, []
    monkeypatch.setattr(shipcard, "_publish_shipcard", lambda out, doc, **kw: writes.append([doc["slots"][s] for s in SLOTS]) or publish(out, doc, **kw))
    assert arm("eager", "eager2") == 0  # A new split run voids both old verdicts, in one write.
    assert writes == [[None, None]] and _slots(card) == [None, None]
    writes.clear()
    assert run("--join-verdicts", root / "eager2", root / "graph") == 1  # Two commits.
    assert not writes and run("--join-verdicts", root / "eager", root / "graph") == 0
    assert len(writes) == 1 and all(writes[0])


def test_native_join_replaces_a_filled_card_in_one_write(native_arms, monkeypatch):
    from prismaquant import shipcard

    native, model, card, run, arm, root = native_arms
    assert arm("eager", "eager") == 0 and arm("graph", "graph") == 0 and run("--join-verdicts", root / "eager", root / "graph") == 0
    publish, writes = shipcard._publish_shipcard, []

    def record(out, doc, **kwargs):
        writes.append([slot and slot["passed"] for slot in (doc["slots"][name] for name in SLOTS)])
        return publish(out, doc, **kwargs)

    monkeypatch.setattr(shipcard, "_publish_shipcard", record)
    reseal(root / "eager", lambda r: r["units"][0][1]["slot_record"].update(filled_at="later"), root / "again")
    assert run("--join-verdicts", root / "again", root / "graph") == 0 and writes == [[True, True]]
    assert run("--join-verdicts", root / "eager", root / "missing") == 1 and writes == [[True, True], [None, None]]


@pytest.mark.parametrize("case", ["relabelled", "two-units", "string", "no-text", "receipt", "option", "graph-option", "pin", "flashinfer",
                                  "tokenizer", "overrides", "slot", "forged-pass", "prompt"])
def test_native_join_checks_the_observation_of_each_arm(native_arms, monkeypatch, capsys, case):
    native, model, card, run, arm, root = native_arms
    assert arm("eager", "eager", *(["--flashinfer-version", "0.1.0"] if case == "flashinfer" else ())) == 0
    if case == "forged-pass":
        monkeypatch.setattr(sys.modules["vllm"].LLM, "generate", lambda *a: [])
    assert arm("graph", "graph", *(["--flashinfer-version", "9.9.9"] if case == "flashinfer" else ())) == (case == "forged-pass")
    eager, graph, options = root / "eager", root / "graph", []
    first, second = qs.load_shard(eager), qs.load_shard(graph)
    pin = file_sha256hex(eager)
    if case == "relabelled":  # Only an eager engine ran.
        verdict = first["units"][0][1]
        for part in (verdict, verdict["slot_record"]):
            part["metrics"]["arm"] = "graph"
        verdict["slot_record"]["slot"] = SLOTS[1]
        graph = root / "relabelled"
        graph.write_bytes(codec.encoded(qs.shard_record(first["binding"], owner("extra"), [("graph", verdict)])))
    elif case == "two-units":
        eager.write_bytes(codec.encoded(qs.shard_record(first["binding"], first["replica"], first["units"] + second["units"])))
        graph.write_bytes(codec.encoded(qs.shard_record(first["binding"], second["replica"], [])))
    elif case == "string":
        reseal(eager, lambda r: r["units"][0][1].update(passed="false"))
    elif case == "no-text":
        _edit_verdict(eager, generated_chars=0)
    elif case == "receipt":
        Path(second["units"][0][1]["metrics"]["graph_receipt_path"]).write_bytes(b"changed")
    elif case == "option":
        options = ["--prompt", "not measured", "--tensor-parallel-size", "7"]
    elif case == "graph-option":
        options = ["--compilation-config", "{}"]
    elif case == "pin":
        reseal(eager, lambda r: r["units"][0][1]["slot_record"].update(filled_at="later"))
        eager = f"{eager}@{pin}"
    elif case == "tokenizer":
        for path, tree in ((eager, "1"), (graph, "2")):
            reseal(path, lambda r: r["binding"]["request"].update(tokenizer="/tokenizer"))
            _edit_verdict(path, engine_overrides={"tokenizer": {"path": "/tokenizer", "tree_sha256": tree * 64}})
    elif case == "overrides":
        _edit_verdict(eager, engine_overrides={"moe_backend": "triton"})
    elif case == "slot":
        reseal(eager, lambda r: r["units"][0][1]["slot_record"].update(git_commit="b" * 40))
    elif case == "forged-pass":
        reseal(graph, lambda r: (r["units"][0][1].update(passed=True), r["units"][0][1]["slot_record"].update(passed=True)))
    elif case == "prompt":
        observed = second["units"][0][1]["metrics"]["graph_smoke_observation"]
        _edit_verdict(graph, graph_smoke_observation=observed | {"generation": observed["generation"] | {"prompt": "other"}})
    capsys.readouterr()
    if case == "graph-option":
        with pytest.raises(SystemExit):
            run("--join-verdicts", eager, graph, *options)
    else:
        assert run("--join-verdicts", eager, graph, *options) == 1 and "REFUSED" in capsys.readouterr().err
    assert _slots(card) == [None, None]


def test_native_join_changes_only_the_card_of_its_own_artifact(native_arms, monkeypatch):
    import shutil
    from prismaquant import shipcard

    native, model, card, run, arm, root = native_arms
    assert arm("eager", "eager") == 0 and arm("graph", "graph") == 0
    paths = [root / name for name in ("eager", "graph")]
    assert run("--join-verdicts", *paths) == 0
    raw = Path(card).read_bytes()
    tampered = model.parent / "tampered"  # Its card still names the first artifact.
    shutil.copytree(model, tampered)
    (tampered / "config.json").write_text('{"model_type":"qwen3","changed":true}')
    kept = (tampered / "shipcard.json").read_bytes()
    for at, target in ((model, tampered / "shipcard.json"), (tampered, tampered / "shipcard.json"), (tampered, card)):
        with pytest.raises(ValueError):
            native.join_arm_verdicts(paths, at, target)
        assert (tampered / "shipcard.json").read_bytes() == kept and Path(card).read_bytes() == raw
    # Correct verdicts of another artifact do not clear this card.
    other = model.parent / "other"
    other.mkdir()
    (other / "config.json").write_text('{"model_type":"qwen3"}')
    (other / "model.safetensors").write_bytes(b"other native weights")
    shipcard.write_shipcard(other / "shipcard.json", shipcard.open_shipcard(other, build={"achieved_bpp": {"value": 4.75}}))
    shipcard.fill_slot(other / "shipcard.json", SLOTS[0], dict(passed=True))
    kept = (other / "shipcard.json").read_bytes()
    with pytest.raises(ValueError, match="other artifact bytes"):
        native.join_arm_verdicts(paths, other, other / "shipcard.json")
    assert (other / "shipcard.json").read_bytes() == kept
    # The artifact changes after the first hash and before the write.
    update = shipcard.update_shipcard

    def late(path, mutate, **kwargs):
        (model / "model.safetensors").write_bytes(b"tiny BROKEN weights")
        return update(path, mutate, **kwargs)

    monkeypatch.setattr(shipcard, "update_shipcard", late)
    with pytest.raises(ValueError, match="changed"):
        native.join_arm_verdicts(paths, model, card)
    assert Path(card).read_bytes() == raw


@pytest.mark.parametrize("case", ["request", "weights", "damaged", "process", "failed", "overwrite"])
def test_native_join_refuses_or_records_a_bad_arm(native_arms, monkeypatch, capsys, case):
    from prismaquant.shipcard import load_shipcard

    native, model, card, run, arm, root = native_arms
    if case == "process":
        from prismaquant import replica_shards

        monkeypatch.setattr(replica_shards, "replica", lambda **kw: owner("same", **kw))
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
    from tests.dag_fixtures.pact_campaign_gold_streamed import _teacher_checkpoint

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
    with pytest.raises(FileExistsError):  # A second run cannot change a window that a student can read.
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
    window.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))  # In place: the joined tree shares no inode with a shard.
    assert _files(root / "joined-3", names) == serial
    with pytest.raises(ValueError, match="teacher window digest differs for window 1"):
        gold.join_arm(spec, root, refused, shards)
    assert not refused.exists() and not list(root.glob(".refused-*"))
    window.write_bytes(raw)
    gold.join_arm(spec, root, refused, shards)  # The repaired set can use the same output.
    assert _files(refused, names) == serial
    (root / "alias").symlink_to(refused)
    with pytest.raises((ValueError, OSError)):
        gold.join_arm(spec, root, root / "alias", shards)
    moved = tmp_path / "moved"

    def other(name, change):
        record = qs.load_shard(shards[0]["path"])
        change(record["binding"]["state"])
        (moved / name).parent.mkdir(exist_ok=True)
        (moved / name).write_bytes(codec.encoded(qs.shard_record(record["binding"], record["replica"], record["units"])))
        return _pins(moved / name)[0]

    for name, change in (("runtime", lambda s: s["producer"].update(device_name="another GPU")), ("commit", lambda s: s["producer"].update(git_commit="f" * 40))):
        with pytest.raises(ValueError, match="different measurement"):
            gold.join_arm(spec, root, root / "x", [other(name, change), *shards[1:]])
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
    from tests.dag_fixtures.pact_checkpoint_catalog import FORMATS, _json, _minor9_prices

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
                 mode="resident_vllm", runtime=census["runtime"], gate_ids_sha256=gate["sha256"])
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

    manifest = "tessera_serving_manifest.json"

    def serve(output, **changed):
        # The producer keeps the manifest in each output and records a relative pin.
        ref = write(tmp_path, f"{output}/{manifest}", (tmp_path / "manifest").read_bytes())
        gold.served_arm(spec | changed, tmp_path, tmp_path / output, plan, modules, point["assignment"], census["runtime"], call, forward,
                        [dict(proj=label)], dict(ref, path=manifest), scope, {}, contract_raw=(tmp_path / "contract").read_bytes())
        return tmp_path / output

    shards = []
    for k in (1, 0):  # Each student starts from the record of its own window only.
        output = serve(f"shard-{k}", shard=dict(index=k, count=2, replica=f"tp{k}"), teacher_windows=[records[k]])
        assert sorted(p.name for p in output.iterdir()) == ["shard.json", manifest]
        shards += _pins(output / "shard.json")
    index = put("teacher", gold._teacher_document(state, gate["sha256"], windows))
    whole = spec | dict(teacher_logits=index)
    names = ["arm.json", "served_validation.json", "assignment.json", "resident.json", manifest]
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
        assert not refused.exists()

    refuse(shards[:1], "omit 1 units")
    refuse([*shards, *one], "two validation shards")
    refuse(shards, "different measurement", case="other")
    refuse([dict(shards[0], sha256="0" * 64), shards[1]], "SHA-256 mismatch")
    other = gold._teacher_document(state, gate["sha256"], [windows[0], dict(windows[1], sha256="0" * 64)])
    refuse(shards, "another teacher window", teacher_logits=put("other", other))

    def forge(name, rows=None, **replica):
        record = qs.read_shard((tmp_path / "shard-1/shard.json").read_bytes())
        for _, row in record["units"]:
            row.update(rows or {})
        write(tmp_path, f"{name}/{manifest}", (tmp_path / "manifest").read_bytes())
        body = qs.shard_record(record["binding"], dict(record["replica"], **replica), record["units"])
        return [_pins(tmp_path / name / "s")[0] for _ in [qs.write_shard(tmp_path / name / "s", body)]]

    refuse([*forge("fallback", {"fallback": 5}), shards[1]], "fallback dispatches")
    refuse([*forge("boolean", {"fallback": False}), shards[1]], "invalid dispatch count")
    refuse([*forge("no-backings", backings=[]), shards[1]], "different resident backings")
    refuse([*forge("replay", graph_replay_ms=1.), shards[1]], "CUDA graph replay")
    empty = qs.read_shard((tmp_path / "shard-1/shard.json").read_bytes())
    write(tmp_path, "empty", codec.encoded(qs.shard_record(empty["binding"], dict(empty["replica"], id="idle"), [])))
    refuse([*shards, *_pins(tmp_path / "empty")], "no units")
    kept = (tmp_path / "shard-0" / manifest).read_bytes()
    (tmp_path / "shard-0" / manifest).write_bytes(kept + b" ")
    refuse(shards, "SHA-256 mismatch")
    (tmp_path / "shard-0" / manifest).write_bytes(kept)
    foreign = gold._publish_shard(tmp_path, "foreign.json", dict(kind="teacher"), dict(state, gate_ids_sha256="d" * 64), owner("teacher"),
                                  [(1, dict(window=windows[1]))])
    with pytest.raises(ValueError, match="belong to another gate"):
        serve("foreign", shard=dict(index=1, count=2, replica="tp"), teacher_windows=[foreign])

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


def test_full_replay_needs_a_graph_replay_of_every_replica(tmp_path, monkeypatch):
    """Only the join gate runs: the campaign readers are fakes, and the finish function records what it gets."""
    from prismaquant import pact_campaign_gold as gold

    scope = SimpleNamespace(graph_mode="full_replay", digest=lambda: "d", checkpoint_sha256="m")
    spec, finished = dict(kind="pact", gate_ids=dict(sha256="g"), teacher_logits={}, plan_inputs={}), []
    state = dict(mode="resident_vllm", binding={}, bound=gold._teacher_binding(spec, scope, "m"), runtime={}, artifact=dict(manifest=dict(path="m", sha256="")))
    monkeypatch.setattr(gold, "read_pin", lambda base, ref: dict(windows=["w", "w"]) if ref is spec["teacher_logits"] else {})
    monkeypatch.setattr(gold, "stage4_scope", lambda *a: scope)
    monkeypatch.setattr(gold, "_stage4_gate", lambda *a: ((torch.zeros(2, 3), None), {}, None, {}, None, scope, "m"))
    monkeypatch.setattr(gold, "serving_ranks", lambda *a: (1, 1))
    monkeypatch.setattr(gold, "teacher_index", lambda *a, **kw: None)
    monkeypatch.setattr(gold, "_finish_student", lambda *a, **kw: finished.append(a[-1]))
    monkeypatch.setattr("prismaquant.pact_campaign_io.pinned_bytes", lambda base, ref: ref["raw"] if "raw" in ref else b"manifest")

    def join(*replays):
        gold.join_arm(spec, tmp_path, tmp_path / "out", [dict(path=f"s{i}/x", sha256="", raw=codec.encoded(qs.shard_record(
            gold._gold_shard_binding(spec, state), owner(f"r{i}", backings=["b"], graph_replay_ms=ms), [(i, dict(teacher_window="w"))])))
            for i, ms in enumerate(replays)])

    join(2., 3)
    assert finished == [3]
    for bad in ((2., None), (2., 0.), (2., -1), (2., True), (None, None)):
        with pytest.raises(ValueError, match="CUDA graph replay"):
            join(*bad)


def test_the_selection_reads_a_joined_arm(tmp_path, monkeypatch):
    """The mixed campaign fixture runs the real selector. Here each student arm comes from two gate shards."""
    from prismaquant import pact_campaign_gold as gold
    from prismaquant.pact_campaign_io import read_pin
    from tests.dag_fixtures import pact_campaign_mixed as mixed

    serve, joined = gold.served_arm, []

    def split(spec, base, output, *args, **kwargs):
        if spec["kind"] == "teacher":
            return serve(spec, base, output, *args, **kwargs)
        # The fixture calls the arm directly. A campaign request also pins the plan and the Stage 2 scope.
        prices = read_pin(base, spec["prices"])
        plan, receipt = prices["inputs"]["plan_inputs"], read_pin(base, spec["receipt"])
        (base / "joined-scope").write_bytes(codec.encoded(receipt["scope"]))
        spec = spec | dict(plan_inputs=dict(plan, path=str(Path(prices["input_directory"], plan["path"]))), scope=_pins(base / "joined-scope")[0])
        parts = []
        for k in (1, 0):
            part = Path(mkdtemp(dir=base))
            (part / "manifest.json").write_bytes((output / "manifest.json").read_bytes())
            serve(dict(spec, shard=dict(index=k, count=2, replica=f"tp{k}")), base, part, *args, **kwargs)
            parts += _pins(part / "shard.json")
        fresh = output.with_name(f"{output.name}-joined")
        gold.join_arm(spec, base, fresh, parts)
        read_pin(fresh, json.loads((fresh / "arm.json").read_bytes())["artifact"]["manifest"])
        output.rename(output.with_name(f"{output.name}-export"))  # The selector finds only what the join published.
        fresh.rename(output)
        joined.append(output)

    monkeypatch.setattr(gold, "served_arm", split)
    mixed.run_qwen4_campaign_prices_two_anchor_arms_and_replays(tmp_path, monkeypatch, True)
    assert [path.name for path in joined] == ["gold-uniform", "gold-pact"]


def test_a_teacher_window_is_written_once_and_through_no_symlink(tmp_path):
    from prismaquant import pact_campaign_gold as gold

    probe = lambda n: SimpleNamespace(rank=0, hidden=torch.full((20, 5), float(n)), score_logits=lambda rows: (rows, {}))  # noqa: E731
    value = gold.score_window(probe(1), [0] * 20, tmp_path / "w.npy", None)
    (tmp_path / "kept").write_bytes(b"kept")
    (tmp_path / "link.npy").symlink_to(tmp_path / "kept")
    for name in ("w.npy", "link.npy"):
        with pytest.raises(FileExistsError):
            gold.score_window(probe(2), [0] * 20, tmp_path / name, None)
    assert file_sha256hex(tmp_path / "w.npy") == value["window"]["sha256"] and (tmp_path / "kept").read_bytes() == b"kept"
    # A CPU engine can use one output buffer again. The write that runs behind it has its own copy.
    buffer = torch.empty(16, 5)

    def reuse(rows):
        out = buffer[:len(rows)]
        out.copy_(rows)
        return out, {}

    hidden = torch.arange(70 * 5.).reshape(70, 5)
    gold.score_window(SimpleNamespace(rank=0, hidden=hidden, score_logits=reuse), [0] * 70, tmp_path / "b.npy", None)
    assert np.array_equal(np.load(tmp_path / "b.npy"), hidden[:-1].numpy())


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
