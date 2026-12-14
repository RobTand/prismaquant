"""Stage 4 CPU contracts. One math thread, one read worker and a 4 GiB capture budget per test."""
from dataclasses import replace
from statistics import mean
from threading import Event, current_thread
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save

from prismaquant import pact_campaign_gold as gold, pact_campaign_probe as probe
from prismaquant.commingling_receipt import ComminglingScope
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, file_sha256hex
from prismaquant.pact_campaign_io import campaign_json, read_pin, write
from tests.pact_v2_fixtures import BF, QWEN4_IMAGE, op_row, receipt_fixture

STREAMED = gold.TEACHER_REFERENCE_STREAMED


def _probe(logits, score=lambda x: (x, {})):
    return SimpleNamespace(rank=0, hidden=logits, score_logits=score)


def _runtime(scope):
    return dict(tp=scope.tensor_parallel, contract_sha256=scope.contract_sha256, image_digest=scope.runtime_image_digest,
                tessera_commit=scope.tessera_commit, execution_mode=scope.execution_mode, flags=scope.runtime_flags,
                decode_once=scope.tessera_e4m3_decode_once)


def test_native_stream_matches_full_causal_lm_and_binds_the_receipt(tmp_path, monkeypatch):
    from tests.test_native_teacher_auth_5926 import _qwen4_campaign
    from prismaquant.model_profiles import profile_from_model

    env = _qwen4_campaign(tmp_path, monkeypatch, with_replica=True)
    monkeypatch.setattr(probe, "campaign_capture_guard", lambda device: env.guard)
    root = env.base
    ids = torch.randint(3, 32, (2, 18), generator=torch.Generator().manual_seed(6404))
    gate = write(root, "ids", save(dict(input_ids=ids)))
    files = {f"reference-{i}.py": write(env.source, f"reference-{i}.py", str(i).encode())["sha256"] for i in range(5)}
    plan = dict(env.plan, tensor_parallel=1, reference_impl_files=files)
    plan_pin = write(root, "plan", codec.encoded(plan))
    receipt = receipt_fixture(root)
    protocol = write(root, "protocol", b"{}")
    receipt["evidence"].update(protocol=protocol, gate_ids=gate)
    receipt["scope"].update(profile_sha256=plan_pin["sha256"], protocol_sha256=protocol["sha256"],
        checkpoint_sha256=codec.sha256(read_pin(root, env.spec["source_files"])),
        runtime_flags={"engine_options": codec.text(dict(dtype="bfloat16"))},
        operators={"proj": op_row(BF, "proj", ["proj"], [1024])})
    spec = dict(env.spec, gate_ids=gate, kind="teacher", arm="teacher", plan_inputs=plan_pin,
                scope=write(root, "scope", codec.encoded(receipt["scope"])),
                receipt=write(root, "receipt", codec.encoded(receipt)))
    scope = gold.stage4_scope(spec, root)
    resident, streamed = tmp_path / "resident", tmp_path / "streamed"
    resident.mkdir()
    profile_from_model(env.ref).prepare_teacher_model(env.ref)
    with torch.no_grad():
        full = [env.ref(input_ids=row[None], use_cache=False).logits[0] for row in ids]
    expected = [dict(token=int(x[-1].argmax()), logp=float(x[-1].float().log_softmax(-1).max())) for x in full]
    samples, logits = iter(expected), iter(full)

    def forward(*args, **kwargs):
        draw = next(samples)
        sample = SimpleNamespace(token_ids=[draw["token"]], logprobs=[{draw["token"]: SimpleNamespace(logprob=draw["logp"])}])
        return [], [SimpleNamespace(outputs=[sample])]

    def call(action, **kwargs):
        return [gold.score_window(_probe(next(logits)), **kwargs)]

    gold.served_arm(spec, root, resident, plan, {}, {}, _runtime(scope), call, forward, [], None, scope, {}, contract_raw=None)
    native = dict(spec, teacher_reference_mode=STREAMED)
    gold.streamed_teacher_arm(native, root, streamed, device="cpu")
    a, b = [campaign_json((p / "arm.json").read_bytes()) for p in (resident, streamed)]
    legacy, index = read_pin(resident, a["teacher_logits"]), read_pin(streamed, b["teacher_logits"])
    assert "reference_mode" not in legacy and "teacher_reference_mode" not in a
    assert index["reference_mode"] == b["teacher_reference_mode"] == b["metrics"]["teacher_reference_mode"] == STREAMED
    assert index["reference_impl_sha256"] == codec.sha256(files)
    assert index["row_binding_sha256"] == codec.sha256(env.binding)
    assert index["stage2_receipt_sha256"] == spec["receipt"]["sha256"]
    assert index["windows"] == legacy["windows"] and b["metrics"]["greedy"] == expected
    assert a["metrics"]["nll_per_sample"] == b["metrics"]["nll_per_sample"]
    for row, tokens, record in zip(full, ids.tolist(), index["windows"], strict=True):
        src, dest = (p / record["path"] for p in (resident, streamed))
        assert src.read_bytes() == dest.read_bytes() and file_sha256hex(dest) == record["sha256"]
        assert torch.equal(torch.from_numpy(np.load(dest)).view(row.dtype), row[:-1])
        def kl(path, student):
            return gold.score_window(_probe(student), tokens, None, dict(record, path=path))["kl"]
        assert kl(src, row) == kl(dest, row) == 0.
        assert kl(src, -row) == kl(dest, -row) > 0.

    def verify(doc, request=native):
        gold.teacher_index(doc, scope, gate["sha256"], ids.tolist(), plan=plan, spec=request)

    verify(index)
    verify(legacy, spec)
    verify(dict(legacy, reference_mode="resident_vllm"), spec)
    for doc, request in ((index, spec), (legacy, native), (dict(index, reference_mode="unknown"), spec)):
        with pytest.raises(ValueError, match="reference mode"):
            verify(doc, request)
    for key in ("reference_mode", "reference_impl_sha256", "row_binding_sha256", "config_sha256", "model_sha256",
                "scope_digest", "model", "model_dtype", "index_sha256", "gate_ids_sha256", "experts_implementation",
                "stage2_receipt_sha256", "sequence_batch"):
        for changed in (index | {key: "0"*64}, {k: v for k, v in index.items() if k != key}):
            with pytest.raises(ValueError):
                verify(changed)
    with pytest.raises(ValueError, match="window metadata"):
        verify(dict(index, windows=index["windows"][::-1]))
    with pytest.raises(ValueError, match="reference mode"):
        gold.streamed_teacher_arm(spec, root, tmp_path / "implicit", device="cpu")
    with pytest.raises(ValueError, match="gate windows"):
        gold.streamed_teacher_arm(dict(native, gate_ids=write(root, "swap", save(dict(input_ids=ids.flip(0))))),
                                  root, tmp_path / "bad-gate", device="cpu")
    ref = env.source / "reference-3.py"
    ref.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        gold.streamed_teacher_arm(native, root, tmp_path / "changed", device="cpu")
    ref.unlink()
    with pytest.raises(FileNotFoundError):
        gold.streamed_teacher_arm(native, root, tmp_path / "missing", device="cpu")


@pytest.mark.parametrize("case", ["ok", "probe", "short", "digest", "truncated", "extra", "corrupt", "missing"])
def test_ordered_one_chunk_lookahead_joins_before_close(tmp_path, monkeypatch, case):
    x = torch.randn(36, 37, generator=torch.Generator().manual_seed(6404))
    tokens, path = list(range(36)), tmp_path / "window.npy"
    window = gold.score_window(_probe(x), tokens, path, None)["window"]
    assert window["sha256"] == file_sha256hex(path)
    if case == "digest":
        window["sha256"] = "0"*64
    if case == "truncated":
        path.write_bytes(path.read_bytes()[:-1])
    if case == "corrupt":
        raw = path.read_bytes()
        path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    if case == "missing":
        path.unlink()
    reads, workers, opened, dispatch = [], set(), [], []
    scoring, verified = Event(), Event()
    open_window, update = gold._open_window, gold.IncrementalSha256.update

    def track(*args):
        stream = open_window(*args)
        opened.append(stream)
        read = stream.readinto

        def readinto(raw):
            workers.add(current_thread())
            if reads:
                assert scoring.wait(30)
            reads.append(raw.nbytes)
            count = read(raw)
            return count - int(case == "short" and len(reads) == 2)

        stream.readinto = readinto
        return stream

    def hashed(owner, raw):
        update(owner, raw)
        if len(reads) == 2:
            verified.set()

    def score(batch):
        dispatch.append(len(batch))
        if len(dispatch) == 1:
            scoring.set()
            if case != "short":
                assert verified.wait(30)
                assert reads == [16*37*4]*2
        if len(dispatch) == 2 and case == "probe":
            raise RuntimeError("probe interrupted")
        if case == "extra" and len(dispatch) == 4:
            with path.open("ab") as stream:
                stream.write(b"x")
        return batch, dict(rows=len(batch))

    monkeypatch.setattr(gold, "_open_window", track)
    monkeypatch.setattr(gold.IncrementalSha256, "update", hashed)
    student = -x
    def run():
        return gold.score_window(_probe(student, score), tokens, None, dict(window, path=path))

    if case == "ok":
        actual = run()
        lp, ref = student[:-1].double().log_softmax(-1), x[:-1].double().log_softmax(-1)
        assert actual["nll"] == mean((-lp[range(35), tokens[1:]]).tolist())
        assert actual["kl"] == mean((ref.exp() * (ref-lp)).sum(-1).tolist())
        assert actual["dispatch"] == [dict(rows=n) for n in [16, 16, 3, 1]]
        assert reads == [16*37*4, 16*37*4, 3*37*4]
    elif case == "missing":
        with pytest.raises(FileNotFoundError):
            run()
        return
    else:
        error = {"probe": "probe interrupted", "short": "short teacher window", "truncated": "byte count"}
        with pytest.raises(RuntimeError if case == "probe" else ValueError, match=error.get(case, "teacher window digest")):
            run()
    assert len(opened) == 1 and opened[0].closed
    if case != "truncated":
        worker, = workers
        assert worker is not current_thread() and not worker.is_alive()


@pytest.mark.parametrize(("tp", "ep"), [(1, 1), (2, 1), (1, 2), (2, 2)])
def test_world_rank_ownership_and_dispatch(tmp_path, tp, ep):
    world = tp * ep
    fmt = BF + "_R1024"
    labels = gold.dispatch_labels({"proj": fmt}, tp, expert_parallel=ep)
    names = [f"{fmt}/proj", f"rank1/{fmt}/proj", f"rank2/{fmt}/proj", f"rank3/{fmt}/proj"][:world]
    assert labels == [dict(proj=k) for k in names]
    raw = receipt_fixture(tmp_path, ranks=world)["scope"]
    raw["operators"] = {k: op_row(BF, "proj", ["proj"], [1024], rank=r) for r, k in enumerate(names)}
    legacy = replace(ComminglingScope.parse(raw), tensor_parallel=tp)
    scope = SimpleNamespace(**(vars(legacy) | dict(expert_parallel=ep)))
    plan = dict(tensor_parallel=tp, expert_parallel=ep)
    assert gold._expert_parallel(legacy, plan) == gold._expert_parallel(scope, plan) == ep
    runtime = _runtime(scope)
    assert gold.matches_serving_scope(runtime, scope) == (ep == 1)
    assert gold.matches_serving_scope(dict(runtime, ep=ep), scope)
    assert not gold.matches_serving_scope(dict(runtime, ep=3-ep), scope)
    for wrong in (3-ep, True, 0, 1.0):
        with pytest.raises(ValueError, match="expert parallel"):
            gold._expert_parallel(scope, dict(plan, expert_parallel=wrong))
    if ep == 2:
        with pytest.raises(ValueError, match="expert parallel"):
            gold._expert_parallel(replace(legacy, rank_ownership=legacy.rank_ownership[:tp]), plan)
        with pytest.raises(ValueError, match="operators"):
            gold._expert_parallel(replace(legacy, operators={names[0]: legacy.operators[names[0]]}), plan)
    module = dict(format=fmt, contract="bf16_unquantized", roles=[dict(q256=1024)], member_order=["proj"])
    export = gold.campaign_export_metadata(scope, image=QWEN4_IMAGE, platform="sm_121", modules={"proj": module},
                                           assignment={"proj": fmt}, manifest={})["tessera_serving_scope"]
    assert export.get("tp_degree", 1) == tp
    if ep == 1:
        assert "ep_degree" not in export and "world_size" not in export
    else:
        assert (export["ep_degree"], export["world_size"]) == (ep, world)
    phase = "prompt"
    coords = {phase: dict(windows=[0], context_length=2048)}
    rec = dict(symbol="kernel", decoder="native", contract=module["contract"], platform="sm_121")
    launch = ["kernel", "native", module["contract"], "sm_121"]
    launches = {(k, phase): launch for k in names}
    rows = []
    for r, name in enumerate(names):
        backing = dict(rank=r, backing="weight", byte_count=100+r, owners=[dict(module="proj", operator=name)])
        rows.append(dict(rank=r, tp_rank=r%tp, ep_rank=r//tp, records={"proj": rec}, backings=[backing],
                         resident_cuda_bytes=100+r, dispatch=[dict(records={}, fallback_dispatches=0)]*2))

    def workload(batch):
        return gold.run_workload([phase], coords, [[0]*2048], scope, {"proj": module}, labels, launches,
                                 lambda *a, **k: (batch, None))[0][phase]["ranks"]

    def inventory(batch):
        return gold._resident_inventory(batch, scope, labels, plan, {})[0]

    def chunks(batch):
        return gold.kl_dispatch_counts(batch, None, 2, scope, launches, image=QWEN4_IMAGE, table=None)

    assert workload(rows) == [{name: launch} for name in names]
    assert inventory(rows) == list(range(100, 100+world))
    assert chunks(rows) == (0, 0)
    for validate in (workload, inventory, chunks):
        with pytest.raises(ValueError, match="incomplete"):
            validate(rows[:-1])
        for field in ("rank", "tp_rank", "ep_rank"):
            with pytest.raises(ValueError, match=field):
                validate([*rows[:-1], rows[-1] | {field: 9}])
    with pytest.raises(ValueError, match="resident bytes"):
        inventory([*rows[:-1], dict(rows[-1], resident_cuda_bytes=1)])
    with pytest.raises(ValueError, match="rank"):
        inventory([*rows[:-1], dict(rows[-1], backings=[dict(backing, rank=9)])])
