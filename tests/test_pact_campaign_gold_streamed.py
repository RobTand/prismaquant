"""Stage 4 CPU contracts. One math thread, one read worker and a 4 GiB capture budget per test."""
from dataclasses import replace
import os
from statistics import mean
from threading import Event, current_thread
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save, save_file

from prismaquant import pact_campaign_gold as gold, pact_campaign_probe as probe
from prismaquant.commingling_receipt import ComminglingScope
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, file_sha256hex
from prismaquant.pact_campaign_io import campaign_json, read_pin, write
from tests.pact_v2_fixtures import BF, QWEN4_IMAGE, op_row, receipt_fixture

STREAMED = gold.TEACHER_REFERENCE_STREAMED


def _probe(logits, score=lambda x: (x, {})):
    return SimpleNamespace(rank=0, hidden=logits, score_logits=score)


def _runtime(scope):
    from prismaquant.pqx_runtime import PIN

    return dict(tp=scope.tensor_parallel, contract_sha256=scope.contract_sha256, image_digest=scope.runtime_image_digest,
                pqx_commit=PIN["commit"], execution_mode=scope.execution_mode, flags=dict(scope.runtime_flags),
                serve_mode=scope.serve_mode, serving_source_sha256=scope.serving_source_sha256)


def _teacher_receipt(root, inputs, gate, plan_pin):
    receipt = receipt_fixture(root)
    protocol = write(root, "protocol", b"{}")
    receipt["evidence"].update(protocol=protocol, gate_ids=gate)
    receipt["scope"].update(profile_sha256=plan_pin["sha256"], protocol_sha256=protocol["sha256"],
        checkpoint_sha256=codec.sha256(read_pin(root, inputs["source_files"])),
        runtime_flags={"engine_options": codec.text(dict(dtype="bfloat16"))},
        operators={"proj": op_row(BF, "proj", ["proj"], [1024])})
    scope = receipt["scope"]
    census = dict(scope_sha256=ComminglingScope.parse(scope).digest(), modules={"proj": ["proj"]}, backings=[])
    receipt["inventory_basis"] = "resident_tensors"
    receipt["evidence"]["resident_tensors"] = write(root, "census", codec.encoded(census))
    return receipt


def _teacher_checkpoint(root, monkeypatch):
    from prismaquant.model_runtime import genuine_weight_initialization, initialize_model_runtime
    from prismaquant.ngram_source import verify_replica
    from prismaquant.pact_campaign_io import INDEX
    from tests.native_source_contract_fixtures import producer_cpu_guard

    initialize_model_runtime()
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM

    config = Qwen4ExpTextConfig(
        vocab_size=32, hidden_size=16, num_hidden_layers=2, hc_count=2, hc_lowrank=4,
        moe_intermediate_size=16, shared_expert_intermediate_size=16, num_attention_heads=2,
        num_key_value_heads=1, head_dim=8, linear_conv_kernel_dim=4, linear_key_head_dim=8,
        linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=2,
        num_experts=2, num_experts_per_tok=1, layer_types=["linear_attention", "full_attention"],
        indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=8, indexer_budget=4,
        indexer_compress_ratio=2, ple_layer_ids=[1], ngram_size=2, heads_per_ngram=2,
        ngram_vocab_size_base=11, make_ngram_vocab_size_divisible_by=2, eos_token_id=2,
        rope_parameters=dict(rope_type="default", rope_theta=10000.0, mrope_section=[1, 1, 2]),
        attn_implementation="eager", experts_implementation="eager")
    config.architectures = ["Qwen4ExpForCausalLM"]
    with torch.random.fork_rng(devices=[]), genuine_weight_initialization():
        torch.manual_seed(6404)
        model = Qwen4ExpForCausalLM(config).eval().bfloat16()
    source, replica = root / "source", root / "replica"
    cfg = write(source, "config.json", codec.encoded(config.to_dict()))
    weights = model.state_dict()
    rows, = (name for name in weights if name.endswith("ngram_embedding.weight"))
    row_map = {rows: "rows.safetensors"}
    write(replica, "ngram.index.json", codec.encoded(dict(weight_map=row_map)))
    save_file({rows: weights.pop(rows)}, source / "rows.safetensors")
    save_file(weights, source / "body.safetensors")
    table = dict.fromkeys(weights, "body.safetensors") | row_map
    index = write(source, INDEX, codec.encoded(dict(weight_map=table)))
    shards = {name: file_sha256hex(source / name) for name in set(table.values())}
    row_pin = write(replica, "rows.safetensors", (source / "rows.safetensors").read_bytes())
    binding = verify_replica(source, replica)
    write(replica, "row-binding.json", codec.encoded(binding))
    shared = dict(files={row_pin["path"]: dict(source=str(replica / row_pin["path"]), sha256=row_pin["sha256"])},
                  weight_map=row_map, row_binding=binding)
    guard = producer_cpu_guard(root, monkeypatch)
    monkeypatch.setattr(probe, "campaign_capture_guard", lambda device: guard)
    monkeypatch.setattr(os, "statvfs", lambda _: SimpleNamespace(f_flag=os.ST_RDONLY))
    plan = dict(model=str(source), index_sha256=index["sha256"], config_sha256=cfg["sha256"],
                tensor_parallel=1, shared_files=shared)
    spec = dict(source_digest_cache=str(root / "cache"), source_files=write(root, "files", codec.encoded(shards)))
    return source, plan, spec


def test_native_stream_matches_full_causal_lm_and_binds_the_receipt(tmp_path, monkeypatch):
    from prismaquant.row_embedding import RowEmbedding

    root = tmp_path
    source, plan, inputs = _teacher_checkpoint(root, monkeypatch)
    ids = torch.randint(3, 32, (2, 18), generator=torch.Generator().manual_seed(6404))
    gate = write(root, "ids", save(dict(input_ids=ids.int())))
    files = {f"reference-{i}.py": write(source, f"reference-{i}.py", str(i).encode())["sha256"] for i in range(5)}
    plan["reference_impl_files"] = files
    plan_pin = write(root, "plan", codec.encoded(plan))
    receipt = _teacher_receipt(root, inputs, gate, plan_pin)
    spec = dict(inputs, gate_ids=gate, kind="teacher", arm="teacher", plan_inputs=plan_pin,
                scope=write(root, "scope", codec.encoded(receipt["scope"])),
                receipt=write(root, "receipt", codec.encoded(receipt)))
    scope = gold.stage4_scope(spec, root)
    resident, streamed = tmp_path / "resident", tmp_path / "streamed"
    resident.mkdir()
    # Reload both paths from the checkpoint so strict FP32 slots and rotary buffers follow the loader policy.
    model, _, _ = probe.native_teacher(plan, spec, root, resident, device="cpu",
                                       resource_check=probe.campaign_capture_guard("cpu").check)
    model.config._experts_implementation = "eager"
    try:
        with torch.no_grad():
            full = [model(input_ids=row[None], use_cache=False).logits[0] for row in ids]
    finally:
        for module in model.modules():
            if isinstance(module, RowEmbedding):
                module.close()
    expected = [dict(token=int(p.argmax()), logp=float(p.max())) for p in (x[-1].float().log_softmax(-1) for x in full)]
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
    assert index["row_binding_sha256"] == codec.sha256(plan["shared_files"]["row_binding"])
    assert index["stage2_receipt_sha256"] == spec["receipt"]["sha256"]
    assert index["windows"] == legacy["windows"] and b["metrics"]["greedy"] == expected
    assert a["metrics"]["nll_per_sample"] == b["metrics"]["nll_per_sample"]
    for row, tokens, record in zip(full, ids.tolist(), index["windows"], strict=True):
        src, dest = (p / record["path"] for p in (resident, streamed))
        assert src.read_bytes() == dest.read_bytes() and file_sha256hex(dest) == record["sha256"]
        assert torch.equal(torch.from_numpy(np.load(dest)).view(row.dtype), row[:-1])

        def kl(path, student):
            ref = dict(record, path=path)
            if path == dest:
                ref["reference_mode"] = STREAMED
            scored = gold.score_window(_probe(student), tokens, None, ref)
            assert scored.get("teacher_window_sha256") == (record["sha256"] if path == dest else None)
            return scored["kl"]

        assert kl(src, row) == kl(dest, row) == 0.
        assert kl(src, -row) == kl(dest, -row) > 0.

    def verify(doc, request=native, plan=plan):
        gold.teacher_index(doc, scope, gate["sha256"], ids.tolist(), plan=plan, spec=request)

    verify(index)
    verify(legacy, spec)
    verify(dict(legacy, reference_mode="resident_vllm"), spec)
    prices = write(root, "prices", codec.encoded(dict(scope_digest=scope.digest())))
    for request, path, ref in ((spec, streamed, b["teacher_logits"]), (native, resident, a["teacher_logits"])):
        student = dict(request, kind="uniform", prices=prices, teacher_logits=dict(ref, path=str(path / ref["path"])))
        with pytest.raises(ValueError, match="reference mode"):
            gold.served_arm(student, root, tmp_path / "refused", plan, {}, {}, _runtime(scope),
                            None, None, [], None, scope, {}, contract_raw=None)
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
    for field, wrong in (("byte_count", 0), ("sha256", None), ("shape", [17., 32]), ("dtype", "float32")):
        changed = index["windows"][0] | {field: wrong}
        with pytest.raises(ValueError, match="window metadata"):
            verify(dict(index, windows=[changed, index["windows"][1]]))
    with pytest.raises(ValueError, match="reference mode"):
        gold.streamed_teacher_arm(spec, root, tmp_path / "implicit", device="cpu")
    with pytest.raises(ValueError, match="gate windows"):
        gold.streamed_teacher_arm(dict(native, gate_ids=write(root, "swap", save(dict(input_ids=ids.flip(0))))),
                                  root, tmp_path / "bad-gate", device="cpu")
    ref = source / "reference-3.py"
    ref.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        gold.streamed_teacher_arm(native, root, tmp_path / "changed", device="cpu")
    ref.unlink()
    with pytest.raises(FileNotFoundError):
        gold.streamed_teacher_arm(native, root, tmp_path / "missing", device="cpu")
    ref.write_bytes(b"3")

    # A plan-bound teacher runs before Stage 2: it names no scope or receipt. Each student binds it to its own scope.
    early = {k: v for k, v in spec.items() if k not in ("scope", "receipt")}
    for half in ("scope", "receipt"):
        with pytest.raises(ValueError, match="both or neither"):
            gold.streamed_teacher_arm(early | {half: spec[half], "teacher_reference_mode": STREAMED}, root,
                                      tmp_path / f"half-{half}", device="cpu")
    gold.streamed_teacher_arm(early | {"teacher_reference_mode": STREAMED}, root, tmp_path / "early-streamed", device="cpu")
    samples, logits = iter(expected), iter(full)
    with pytest.raises(ValueError, match="only a plan-bound teacher"):
        gold.served_arm(early, root, tmp_path / "scoped", plan, {}, {}, _runtime(scope), call, forward, [], None, scope, {},
                        contract_raw=None)
    (tmp_path / "early-resident").mkdir()
    gold.served_arm(early, root, tmp_path / "early-resident", plan, {}, {}, _runtime(scope), call, forward, [], None, None,
                    {}, contract_raw=None)
    bound = {}
    for path in (tmp_path / "early-streamed", tmp_path / "early-resident"):
        arm = campaign_json((path / "arm.json").read_bytes())
        doc = read_pin(path, arm["teacher_logits"])
        assert not {"scope_digest", "stage2_scope_digest", "stage2_receipt_sha256"} & (arm.keys() | doc.keys())
        assert doc["plan_inputs_sha256"] == arm["plan_inputs_sha256"] == plan_pin["sha256"] == scope.profile_sha256
        assert doc["model_sha256"] == arm["model_sha256"] == scope.checkpoint_sha256
        assert doc["windows"] == legacy["windows"]  # The same bytes as the coupled teacher.
        bound[path.name] = doc
    streamed_doc, resident_doc = bound["early-streamed"], bound["early-resident"]
    assert resident_doc["runtime"] == _runtime(scope) and "runtime" not in streamed_doc
    verify(streamed_doc)
    verify(streamed_doc, dict(early, teacher_reference_mode=STREAMED))
    with pytest.raises(ValueError, match="identity"):
        verify(index, dict(early, teacher_reference_mode=STREAMED))
    for bad in (None, [], "abc", 123, False):
        for doc in (index, streamed_doc):
            with pytest.raises(ValueError, match="receipt"):
                verify(doc, dict(native, receipt=bad))
            with pytest.raises(ValueError, match="shared_files"):
                verify(doc, plan=dict(plan, shared_files=bad))
        for key in ("shared_files", "experts", "text_config"):
            with pytest.raises(ValueError, match=key):
                gold._streamed_identity(plan | {key: bad}, None)
        with pytest.raises(ValueError, match="plan"):
            gold._streamed_identity(bad, None)
        with pytest.raises(ValueError, match="runtime"):
            verify(dict(index, runtime=bad))
        if bad is not None:
            with pytest.raises(ValueError, match="plan"):
                verify(index, plan=bad)
            with pytest.raises(ValueError, match="spec"):
                verify(index, bad)
    verify(resident_doc, spec)
    for doc, request in ((streamed_doc, native), (resident_doc, spec)):
        for changed in (doc | {"plan_inputs_sha256": "0"*64}, doc | {"model_sha256": "0"*64},
                        doc | {"scope_digest": scope.digest()}, doc | {"stage2_receipt_sha256": spec["receipt"]["sha256"]},
                        doc | {"fit_trace_sha256": "0"*64}, {k: v for k, v in doc.items() if k != "plan_inputs_sha256"}):
            with pytest.raises(ValueError):
                verify(changed, request)
    for runtime in ({k: v for k, v in resident_doc["runtime"].items() if k != "flags"} | {"flags": {}},
                    resident_doc["runtime"] | {"tp": 2}, None):
        with pytest.raises(ValueError, match="runtime differs"):
            verify(resident_doc | {"runtime": runtime}, spec)
    with pytest.raises(ValueError):
        verify(streamed_doc | {"config_sha256": "0"*64})

    # Selection checks each teacher arm with its own index (verify_teacher): coupled or plan-bound, resident or streamed.
    teachers = {p: campaign_json((tmp_path / p / "arm.json").read_bytes())
                for p in ("resident", "streamed", "early-streamed", "early-resident")}

    def check(name, arm=None, protocol={}, index=None):
        arm = arm or teachers[name]
        gold.verify_teacher(arm, index or read_pin(tmp_path / name, arm["teacher_logits"]), scope, gate["sha256"],
                            ids.tolist(), plan=plan, spec=spec, protocol=protocol)

    for name in teachers:
        check(name)
    for name in ("streamed", "early-streamed"):
        runtime = teachers[name]["runtime"]
        for key in ("config_sha256", "index_sha256", "experts_implementation", "row_binding_sha256",
                    "reference_impl_sha256", "model", "sequence_batch"):
            for changed in (runtime | {key: "0"*64}, {k: v for k, v in runtime.items() if k != key}):
                with pytest.raises(ValueError, match="teacher runtime differs"):
                    check(name, teachers[name] | {"runtime": changed})
    for name in ("resident", "early-resident"):  # The built extension bank of the Stage 2 protocol.
        with pytest.raises(ValueError, match="teacher runtime differs"):
            check(name, protocol={"built_extensions_sha256": "b"*64})
    for name, other in (("resident", "early-resident"), ("early-resident", "resident"), ("early-streamed", "streamed")):
        with pytest.raises(ValueError, match="teacher or Stage 2 scope differs"):
            check(name, index=read_pin(tmp_path / other, teachers[other]["teacher_logits"]))


@pytest.mark.parametrize("admit", [True, False, None], ids=["cached", "refused", "plain"])
def test_int32_gate_rounds_greedy_ties_and_reuses_head(tmp_path, monkeypatch, admit):
    from contextlib import nullcontext
    from unittest.mock import Mock
    from transformers import AutoConfig, AutoModelForCausalLM
    from prismaquant.model_runtime import initialize_model_runtime

    initialize_model_runtime()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(6411)
        if admit is None:
            head = torch.nn.Linear(2, 2, bias=False)
        else:
            config = AutoConfig.for_model("deepseek_v41_text", vocab_size=2, hidden_size=2, num_hidden_layers=0)
            head = AutoModelForCausalLM.from_config(config).lm_head.bfloat16()
            monkeypatch.setattr(head, "fp32_weight_cache", Mock(wraps=head.fp32_weight_cache))
            monkeypatch.setattr(head.weight, "float", Mock(wraps=head.weight.float))
    last = torch.tensor([0., 2.**-30], dtype=torch.float32)
    with torch.no_grad():
        head.weight.copy_(last[:, None])
    sample = last.log_softmax(-1)
    assert last.argmax() == 1 and sample[0] == sample[1] and sample.argmax() == 0
    ids = torch.arange(36, dtype=torch.int32).reshape(2, 18) % 2
    scored = gold.score_window(_probe(last.expand(18, -1)), ids[0].tolist(), tmp_path / "ref.npy", None)
    assert (scored["token"], scored["logp"]) == (0, float(sample[0]))

    class Decoder(torch.nn.Module):
        config = SimpleNamespace(vocab_size=2)
        model = SimpleNamespace(layers=[torch.nn.Identity()])

        def forward(self, input_ids, use_cache):
            # one_hot requires long indices, including on the separate last-token pass.
            x = torch.nn.functional.one_hot(input_ids, 2).float()
            return SimpleNamespace(logits=self.head(self.model.layers[0](x)))

    model = Decoder()
    model.head = head
    profile = SimpleNamespace(live_to_recipe_name=str, live_output_head_name=lambda: "head")
    fits = Mock(return_value=admit, separates_cpu_and_device_reservations=True)
    monkeypatch.setattr(probe, "campaign_capture_guard", lambda device: SimpleNamespace(reservation_probe=lambda: fits))
    monkeypatch.setattr(probe, "capture_teacher", lambda *a, **kw: nullcontext((model, profile, lambda *a: nullcontext())))
    cfg = write(tmp_path, "config.json", b'{"vocab_size":2}')
    plan = dict(model=str(tmp_path), config_sha256=cfg["sha256"], index_sha256=None, tensor_parallel=1)
    spec = dict(kind="teacher", arm="teacher", teacher_reference_mode=STREAMED,
                plan_inputs=write(tmp_path, "plan", codec.encoded(plan)),
                source_files=write(tmp_path, "files", codec.encoded({"config.json": cfg["sha256"]})),
                gate_ids=write(tmp_path, "gate", save(dict(input_ids=ids))))
    gold.streamed_teacher_arm(spec, tmp_path, tmp_path, device="cpu")
    metrics = campaign_json((tmp_path / "arm.json").read_bytes())["metrics"]
    assert metrics["greedy"] == [dict(token=0, logp=float(sample[0]))] * 2
    for i in range(2):
        assert (tmp_path / f"window-{i}.npy").read_bytes() == (tmp_path / "ref.npy").read_bytes()
    if admit is None:
        fits.assert_not_called()
    else:
        head.fp32_weight_cache.assert_called_once()
        fits.assert_called_once_with("streamed teacher head cast", reserve_bytes=0, reserve_device_bytes=16)
        assert head._cached_fp32_weight is None
        assert head.weight.float.call_count == (1 if admit else 8)  # Two draws and two sets of 16, 1, 1 rows.


def test_resident_and_streamed_teachers_score_the_same_completion_targets(tmp_path, monkeypatch):
    """#6450: a completion-masked gate scores the same completion targets in both teacher reference modes. Window 1
    is prompt only: it counts as a window and has no per-window value."""
    from math import exp, fsum, isclose

    root = tmp_path
    source, plan, inputs = _teacher_checkpoint(root, monkeypatch)
    plan["reference_impl_files"] = {f"reference-{i}.py": write(source, f"reference-{i}.py", str(i).encode())["sha256"]
                                    for i in range(5)}
    ids = torch.randint(3, 32, (3, 18), generator=torch.Generator().manual_seed(6450))
    mask = torch.zeros_like(ids, dtype=torch.bool)
    mask[0, 9:], mask[2, 1:] = True, True
    gate = write(root, "ids", save(dict(input_ids=ids, completion_mask=mask)))
    plan_pin = write(root, "plan", codec.encoded(plan))
    receipt = _teacher_receipt(root, inputs, gate, plan_pin)
    spec = dict(inputs, gate_ids=gate, kind="teacher", arm="teacher", plan_inputs=plan_pin,
                scope=write(root, "scope", codec.encoded(receipt["scope"])),
                receipt=write(root, "receipt", codec.encoded(receipt)))
    scope = gold.stage4_scope(spec, root)
    from prismaquant.row_embedding import RowEmbedding

    (root / "resident").mkdir()
    model, _, _ = probe.native_teacher(plan, spec, root, root / "resident", device="cpu",
                                       resource_check=probe.campaign_capture_guard("cpu").check)
    model.config._experts_implementation = "eager"
    try:
        with torch.no_grad():
            full = [model(input_ids=row[None], use_cache=False).logits[0] for row in ids]
    finally:
        for module in model.modules():
            if isinstance(module, RowEmbedding):
                module.close()
    logits, seen = iter(full), []

    def forward(*args, **kwargs):
        last = full[len(seen)][-1].float().log_softmax(-1)
        seen.append(1)
        token = int(last.argmax())
        sample = SimpleNamespace(token_ids=[token], logprobs=[{token: SimpleNamespace(logprob=float(last[token]))}])
        return [], [SimpleNamespace(outputs=[sample])]

    def call(action, **kwargs):
        assert kwargs["completion_mask"] == mask[len(seen) - 1].tolist()
        return [gold.score_window(SimpleNamespace(rank=0, hidden=next(logits), score_logits=lambda x: (x, {})), **kwargs)]

    gold.served_arm(spec, root, root / "resident", plan, {}, {}, _runtime(scope), call, forward, [], None, scope, {},
                    contract_raw=None)
    gold.streamed_teacher_arm(dict(spec, teacher_reference_mode=gold.TEACHER_REFERENCE_STREAMED), root,
                              root / "streamed", device="cpu")
    a, b = (campaign_json((root / name / "arm.json").read_bytes())["metrics"] for name in ("resident", "streamed"))
    nll = [[-float(x[t].double().log_softmax(-1)[row[t + 1]]) for t in range(17) if m[t + 1]]
           for x, row, m in zip(full, ids.tolist(), mask.tolist())]
    nll = [n for n in nll if n]
    assert a["eval_window_count"] == b["eval_window_count"] == 3 and a["eval_mask_scope"] == b["eval_mask_scope"] == "completion"
    assert a["completion_tokens_per_sample"] == b["completion_tokens_per_sample"] == [9, 0, 17]
    assert a["scored_window_count"] == b["scored_window_count"] == 2 and a["prompt_token_count"] == b["prompt_token_count"] == 51 - 26
    for metrics in (a, b):
        assert isclose(metrics["ppl"], exp(fsum(map(fsum, nll)) / 26), rel_tol=1e-12)
        assert all(isclose(x, fsum(n) / len(n), rel_tol=1e-12) for x, n in zip(metrics["nll_per_sample"], nll, strict=True))
    assert a["nll_per_sample"] == b["nll_per_sample"] and a["all_token_ppl"] == b["all_token_ppl"]
    index = read_pin(root / "resident", campaign_json((root / "resident" / "arm.json").read_bytes())["teacher_logits"])
    assert all(w["shape"] == [17, full[0].shape[-1]] for w in index["windows"])
    one = mask.clone()
    one[1:] = False
    with pytest.raises(ValueError, match="completion targets in two windows"):
        gold.streamed_teacher_arm(dict(spec, gate_ids=write(root, "one", save(dict(input_ids=ids, completion_mask=one))),
                                       teacher_reference_mode=gold.TEACHER_REFERENCE_STREAMED),
                                  root, root / "refused", device="cpu")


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


@pytest.mark.parametrize("tp", [1, 2])
def test_gold_requires_independent_lookup_storage_on_each_ep_replica(tp):
    world, owner = 2 * tp, "model.embed_tokens"
    size = 128 * 64 * 2 // tp
    embedding = dict(owner=owner, runtime_module=owner, shape=[128, 64], formats=["BF16"],
                     resident_bytes_by_rank={"BF16": [size] * tp})
    plan = dict(tensor_parallel=tp, expert_parallel=2, embedding=embedding)
    scope = SimpleNamespace(tensor_parallel=world, rank_ownership=range(world),
                            operators={r: SimpleNamespace(rank=r) for r in range(world)})
    labels = [{} for _ in range(world)]

    def inventory(rows, plan=plan, modules=None):
        return gold._gold_inventory(rows, scope, labels, plan, {owner: "BF16"}, modules=modules)

    rows = []
    for rank in range(world):
        stock = f"rank{rank}/stock" if rank else "stock"
        body = dict(rank=rank, backing="body", byte_count=8, owners=[dict(operator=stock, module="norm")])
        lookup = dict(rank=rank, backing="lookup", byte_count=size, owners=[dict(operator=stock, module=owner)])
        rows.append(dict(rank=rank, tp_rank=rank % tp, ep_rank=rank // tp, resident_cuda_bytes=size + 8,
                         backings=[body, lookup]))
    assert inventory(rows) == ([size + 8] * world, [b for row in rows for b in row["backings"]])
    for rank, row in enumerate(rows):
        body, lookup = row["backings"]
        for backings, error in (
            ([body], "embedding resident bytes"),
            ([body, dict(lookup, byte_count=size - 2)], "embedding resident bytes"),
            ([body, dict(lookup, owners=lookup["owners"] + body["owners"])], "shared embedding"),
            ([body, lookup, lookup], "invalid resident backing"),
            ([body, rows[(rank + tp) % world]["backings"][1]], "wrong rank"),
        ):
            changed = dict(row, backings=backings, resident_cuda_bytes=sum(b["byte_count"] for b in backings))
            with pytest.raises(ValueError, match=error):
                inventory([*rows[:rank], changed, *rows[rank + 1:]])
    for bad in (None, [], "abc", 123, False):
        with pytest.raises(ValueError, match="embedding"):
            inventory(rows, dict(plan, embedding=bad))
        with pytest.raises(ValueError, match="module"):
            inventory(rows, modules={owner: bad})
        with pytest.raises(ValueError, match="owner"):
            inventory([*rows[:-1], dict(rows[-1], backings=[body, dict(lookup, owners=[bad])])])


@pytest.mark.parametrize(("tp", "ep"), [(1, 1), (2, 1), (1, 2), (2, 2)])
def test_world_rank_ownership_and_dispatch(tmp_path, tp, ep):
    world = tp * ep
    fmt = BF + "_R1024"
    labels = gold.dispatch_labels({"proj": fmt}, tp, expert_parallel=ep)
    names = [f"{fmt}/proj", f"rank1/{fmt}/proj", f"rank2/{fmt}/proj", f"rank3/{fmt}/proj"][:world]
    assert labels == [dict(proj=k) for k in names]
    raw = receipt_fixture(tmp_path, ranks=world)["scope"]
    raw["operators"] = {k: op_row(BF, "proj", ["proj"], [1024], rank=r) for r, k in enumerate(names)}
    # The Stage 2 receipt records the storage owner count tp * ep as tensor_parallel.
    scope = ComminglingScope.parse(raw)
    assert scope.tensor_parallel == len(scope.rank_ownership) == world
    plan = dict(tensor_parallel=tp, expert_parallel=ep)
    assert gold.serving_ranks(scope, plan) == gold.serving_ranks(None, plan) == (tp, ep)
    runtime = dict(_runtime(scope), tp=tp, ep=ep)
    assert gold.matches_serving_scope(runtime, scope) and gold.matches_serving_scope(runtime, scope, plan)
    assert gold.matches_serving_scope(dict(runtime, ep=1), scope) == (ep == 1)
    assert not gold.matches_serving_scope(dict(runtime, ep=3-ep), scope)
    # The same world with the other split: only the plan and the runtime tell TP2/EP1 from TP1/EP2.
    assert gold.matches_serving_scope(runtime, scope, dict(tensor_parallel=ep, expert_parallel=tp)) == (tp == ep)
    for wrong in (3-ep, True, 0, 1.0):
        with pytest.raises(ValueError, match="expert parallel"):
            gold.serving_ranks(scope, dict(plan, expert_parallel=wrong))
    if ep == 2:
        with pytest.raises(ValueError, match="Stage 2 world"):
            gold.serving_ranks(replace(scope, rank_ownership=scope.rank_ownership[:tp]), plan)
        with pytest.raises(ValueError, match="operators"):
            gold.serving_ranks(replace(scope, operators={names[0]: scope.operators[names[0]]}), plan)
    module = dict(format=fmt, contract="bf16_unquantized", roles=[dict(q256=1024)], member_order=["proj"])
    export = gold.campaign_export_metadata(scope, plan=plan, image=QWEN4_IMAGE, platform="sm_121", modules={"proj": module},
                                           assignment={"proj": fmt}, manifest={})["serving_scope"]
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
                                 lambda *a, **k: (batch, None), plan=plan)[0][phase]["ranks"]

    def inventory(batch):
        return gold._gold_inventory(batch, scope, labels, plan, {})[0]

    def chunks(batch):
        return gold.kl_dispatch_counts(batch, None, 2, scope, launches, plan=plan, image=QWEN4_IMAGE, table=None)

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
    if ep == 2:
        with pytest.raises(ValueError, match="rank"):
            inventory([{k: v for k, v in row.items() if k != "rank"} for row in rows])
        with pytest.raises(ValueError, match="operator"):
            inventory([*rows[:-1], dict(rows[-1], backings=[dict(backing, owners=[dict(module="proj", operator=names[0])])])])
    head = "proj", dict(module, family=BF, local_shape=(1024, 1024))
    record = dict(rec, shape="M1:N1024:K1024", policy=BF+":resident", kind="dense", state="served", reason=None)
    dispatch = [dict(records={"proj": record}, fallback_dispatches=0)]*2
    qualified = {(k, p): launch for k in names for p in scope.phases}
    assert gold.kl_dispatch_counts([dict(row, dispatch=dispatch) for row in rows], head, 2, scope, qualified, plan=plan,
                                   image=QWEN4_IMAGE, table=None) == (2*world, 0)
