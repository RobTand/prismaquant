"""On-policy calibration / held-out evaluation traces (#6196): banks, packing, disjointness, stage wiring."""
import copy
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load, save

from prismaquant import on_policy_traces as traces
from prismaquant.digests import bytes_sha256hex
from prismaquant.on_policy_prompts import DOMAINS, NGRAM_N, prompt_bank, prompt_ngrams, prompt_pack_sha256, prompt_text
from prismaquant.on_policy_sampling import ChatSampler, CompletionsSampler, Request, Sampling
from prismaquant.on_policy_traces import TraceConfig, TraceDisjointnessError, generate_pair, generate_trace, verify_disjoint
from prismaquant.tensor_digests import token_ids_int32_sha256


class FakeModel:
    model_id = "fake-0"
    tokenizer_sha256 = "1" * 64

    def render(self, messages, tools, template_kwargs):
        text = " ".join(m["content"] for m in messages) + "".join(t["function"]["name"] for t in tools)
        return [1] + [ord(c) % 251 + 2 for c in text] + [2]

    def decode(self, ids):
        return " ".join(map(str, ids))


class FakeSampler:
    def complete(self, request, sampling, seed):
        return [(seed * 31 + k * 17 + sum(request.prompt_ids)) % 500 + 3 for k in range(30)] + [2]


CONFIG = TraceConfig(seq_len=64, target_tokens=640, sampling=Sampling(0.7, 0.95, 32, 5))


def _pair(tmp_path):
    out = tmp_path / "pair"
    pins = generate_pair(FakeModel(), FakeSampler(), CONFIG, out, backend="fake", eval_target_tokens=256)
    return out, pins


def _manifests(tmp_path):
    out, _ = _pair(tmp_path)
    (cal, cal_ids), (held, held_ids) = (traces.load_trace(out / s) for s in ("calibration", "held_out_eval"))
    return cal, held, cal_ids, held_ids


def test_banks_cover_five_domains_and_share_nothing():
    cal, held = prompt_bank("calibration"), prompt_bank("held_out_eval")
    assert {p["domain"] for p in cal} == {p["domain"] for p in held} == set(DOMAINS)
    assert len({p["prompt_id"] for p in cal} | {p["prompt_id"] for p in held}) == len(cal) + len(held)
    assert {prompt_text(p) for p in cal}.isdisjoint({prompt_text(p) for p in held})
    cal_grams = set().union(*(prompt_ngrams(prompt_text(p)) for p in cal))
    assert all(cal_grams.isdisjoint(prompt_ngrams(prompt_text(p))) for p in held)
    tool_names = lambda bank: {t["function"]["name"] for p in bank for t in p["tools"]}
    assert tool_names(cal) and tool_names(cal).isdisjoint(tool_names(held))
    assert prompt_pack_sha256(prompt_bank("calibration")) == prompt_pack_sha256(cal) != prompt_pack_sha256(held)
    assert {p["domain"]: p["template_kwargs"] for p in cal}["reasoning"] == {"enable_thinking": True}


def test_trace_packs_full_rows_with_pact_identity():
    trace = generate_trace(FakeModel(), FakeSampler(), "calibration", CONFIG, backend="fake")
    m = trace.manifest
    assert list(trace.ids.shape) == [10, 64] and trace.ids.dtype == torch.int64
    assert sum(m["domain_tokens"].values()) == 640 and set(m["domain_tokens"]) == set(DOMAINS)
    assert m["packed_ids_sha256"] == token_ids_int32_sha256(trace.ids) == trace.calibration["fit_ids_sha256"]
    assert trace.calibration["fit_tokens"] == 640 and len(m["row_sha256"]) == 10 and m["dropped_tokens"] >= 0
    assert m["split_role"] == "calibration" and m["sampling"]["seed"] == 5 and m["tokenizer_sha256"] == "1" * 64
    assert m["prompt_pack"]["sha256"] == prompt_pack_sha256(m["prompt_pack"]["prompts"])
    again = generate_trace(FakeModel(), FakeSampler(), "calibration", CONFIG, backend="fake")
    assert again.manifest == m and torch.equal(again.ids, trace.ids)
    other = generate_trace(FakeModel(), FakeSampler(), "calibration",
                           TraceConfig(64, 640, Sampling(0.7, 0.95, 32, 6)), backend="fake")
    assert other.manifest["packed_ids_sha256"] != m["packed_ids_sha256"]


def test_pair_files_are_exactly_pact_inputs(tmp_path):
    out, pins = _pair(tmp_path)
    for split, key in (("calibration", "fit"), ("held_out_eval", "gate")):
        raw = (out / split / "ids.safetensors").read_bytes()
        assert bytes_sha256hex(raw) == pins[split]["ids"]["sha256"]
        assert set(load(raw)) == {"input_ids"}
    contract = json.loads((out / "source_token_spans.json").read_bytes())
    assert contract.keys() == {"fit", "gate"}
    assert contract["fit"]["ids_sha256"] == pins["calibration"]["ids"]["sha256"]
    manifest, ids = traces.load_trace(out / "calibration")
    assert manifest["ids_file_sha256"] == pins["calibration"]["ids"]["sha256"] and ids.shape[0] == manifest["rows"]
    assert json.loads((out / "calibration" / "calibration.json").read_bytes())["fit_ids_sha256"] == manifest["packed_ids_sha256"]
    assert traces.main(["verify", str(out)]) == 0


def test_pair_spans_satisfy_the_pact_span_check(tmp_path):
    from prismaquant.pact_campaign_receipt import check_source_spans

    out, _ = _pair(tmp_path)
    contract = json.loads((out / "source_token_spans.json").read_bytes())
    populations = {k: load((out / s / "ids.safetensors").read_bytes())["input_ids"]
                   for k, s in (("fit", "calibration"), ("gate", "held_out_eval"))}
    check_source_spans(populations, {k: v["rows"] for k, v in contract.items()})
    assert load((out / "calibration" / "ids.safetensors").read_bytes()) and json.loads(
        __import__("safetensors").safe_open(str(out / "calibration" / "ids.safetensors"), "pt").metadata()["source_token_spans"]
    ) == contract["fit"]["rows"]


def test_generation_refuses_colliding_banks(monkeypatch, tmp_path):
    monkeypatch.setattr(traces, "prompt_bank", lambda split: prompt_bank("calibration"))
    with pytest.raises(TraceDisjointnessError) as raised:
        generate_pair(FakeModel(), FakeSampler(), CONFIG, tmp_path / "bad", backend="fake")
    assert raised.value.field == "prompt_pack"
    assert not (tmp_path / "bad").exists()


def _retag(manifest, **fields):
    manifest = copy.deepcopy(manifest)
    manifest.update(fields)
    return manifest


def _repack(manifest, edit):
    manifest = copy.deepcopy(manifest)
    edit(manifest["prompt_pack"]["prompts"])
    manifest["prompt_pack"]["sha256"] = prompt_pack_sha256(manifest["prompt_pack"]["prompts"])
    return manifest


def test_disjoint_pair_passes(tmp_path):
    cal, held, cal_ids, held_ids = _manifests(tmp_path)
    verify_disjoint(cal, held, calibration_ids=cal_ids, held_out_ids=held_ids)


@pytest.mark.parametrize("case", [
    "split_missing", "split_swapped", "split_identical", "model_id", "tokenizer_sha256", "pack_sha_tampered",
    "pack_shared", "ngram_n", "prompt_id", "prompt_text", "prompt_ngram", "row_overlap", "ids_not_manifest"])
def test_every_overlap_refuses_naming_its_field(tmp_path, case):
    cal, held, cal_ids, held_ids = _manifests(tmp_path)
    ids = {}
    if case == "split_missing":
        held = {k: v for k, v in held.items() if k != "split_role"}
        field = "held_out.split_role"
    elif case == "split_swapped":
        cal, held = held, cal
        field = "calibration.split_role"
    elif case == "split_identical":
        held = _retag(held, split_role="calibration")
        field = "held_out.split_role"
    elif case in ("model_id", "tokenizer_sha256"):
        held = _retag(held, **{case: "other" if case == "model_id" else "2" * 64})
        field = case
    elif case == "pack_sha_tampered":
        held = _retag(held, prompt_pack=dict(held["prompt_pack"], sha256="3" * 64))
        field = "held_out.prompt_pack.sha256"
    elif case == "pack_shared":
        held = _retag(held, prompt_pack=copy.deepcopy(cal["prompt_pack"]))
        field = "prompt_pack"
    elif case == "ngram_n":
        held = _retag(held, prompt_pack=dict(held["prompt_pack"], ngram_n=NGRAM_N + 1))
        field = "prompt_pack.ngram_n"
    elif case == "prompt_id":
        cal_id = cal["prompt_pack"]["prompts"][0]["prompt_id"]
        held = _repack(held, lambda prompts: prompts[0].update(prompt_id=cal_id))
        field = "prompt_id"
    elif case == "prompt_text":
        content = cal["prompt_pack"]["prompts"][0]["messages"][0]["content"].upper() + "  "
        held = _repack(held, lambda prompts: prompts[0].update(messages=[{"role": "user", "content": content}], tools=[]))
        field = "prompt_text"
    elif case == "prompt_ngram":
        words = cal["prompt_pack"]["prompts"][0]["messages"][0]["content"].split()[:NGRAM_N]
        content = "Unrelated opening. " + " ".join(words) + " and an unrelated ending."
        held = _repack(held, lambda prompts: prompts[0].update(messages=[{"role": "user", "content": content}], tools=[]))
        field = "prompt_ngram"
    elif case == "row_overlap":
        held = _retag(held, row_sha256=[cal["row_sha256"][0]] + held["row_sha256"][1:])
        field = "row_sha256"
    else:
        ids = dict(calibration_ids=cal_ids, held_out_ids=held_ids.flip(0))
        field = "row_sha256"
    with pytest.raises(TraceDisjointnessError) as raised:
        verify_disjoint(cal, held, **ids)
    assert raised.value.field == field and field in str(raised.value)


class _Server:
    def __init__(self, answer):
        self.answer, self.calls = answer, []

    def __call__(self, path, payload):
        self.calls.append((path, payload))
        return self.answer


REQUEST = Request((5, 6, 7), ({"role": "user", "content": "hi"},), (), {"enable_thinking": True})
GOOD = {"choices": [{"token_ids": [11, 12, 2], "text": "x", "prompt_token_ids": [5, 6, 7]}],
        "usage": {"completion_tokens": 3}}


def test_completions_sampler_sends_prompt_ids_and_returns_sampled_ids():
    server = _Server(GOOD)
    assert CompletionsSampler(server, "m").complete(REQUEST, Sampling(0.5, 0.9, 16, 1), 9) == [11, 12, 2]
    (path, payload), = server.calls
    assert path == "/v1/completions" and payload["prompt"] == [5, 6, 7] and payload["seed"] == 9
    assert payload["return_token_ids"] is True and payload["skip_special_tokens"] is False


@pytest.mark.parametrize("answer", [
    {"choices": [{"text": "only text"}], "usage": {"completion_tokens": 3}},
    {"choices": [{"token_ids": [11, 12, 2]}], "usage": {"completion_tokens": 4}},
    {"choices": [{"token_ids": [11, 12, 2], "prompt_token_ids": [5, 6, 8]}], "usage": {"completion_tokens": 3}}])
def test_completions_sampler_refuses_unfaithful_answers(answer):
    with pytest.raises(ValueError, match="on-policy sampling"):
        CompletionsSampler(_Server(answer), "m").complete(REQUEST, Sampling(), 0)


def test_chat_sampler_needs_the_servers_rendering_to_equal_ours():
    server = _Server(GOOD)
    assert ChatSampler(server, "m").complete(REQUEST, Sampling(), 0) == [11, 12, 2]
    assert server.calls[0][0] == "/v1/chat/completions" and server.calls[0][1]["chat_template_kwargs"] == {"enable_thinking": True}
    for answer in (dict(GOOD, choices=[dict(GOOD["choices"][0], prompt_token_ids=[5, 6, 9])]),
                   dict(GOOD, choices=[{"token_ids": [11, 12, 2]}])):
        with pytest.raises(ValueError, match="on-policy sampling"):
            ChatSampler(_Server(answer), "m").complete(REQUEST, Sampling(), 0)


def test_tokenizer_side_loads_no_weights_and_records_the_generation_config(tmp_path, monkeypatch):
    import sys

    from prismaquant import on_policy_sampling

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "tokenizer.json").write_bytes(b"{}")
    config = json.dumps({"top_k": 20, "top_p": 0.95, "temperature": 0.6}).encode()
    (model_dir / "generation_config.json").write_bytes(config)

    class Boom:
        @staticmethod
        def from_pretrained(*a, **k):
            raise AssertionError("weights were loaded")

    stub = SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda d: object()), AutoModelForCausalLM=Boom)
    monkeypatch.setitem(sys.modules, "transformers", stub)
    side = on_policy_sampling.HfTokenizer(model_dir)
    assert side.generation_config == {"sha256": bytes_sha256hex(config), "extras": {"top_k": 20}}
    assert side.model_id == "model" and len(side.tokenizer_sha256) == 64
    with pytest.raises(AssertionError, match="weights were loaded"):
        on_policy_sampling.HfModel(model_dir)


def test_manifest_records_the_generation_config():
    class Configured(FakeModel):
        generation_config = {"sha256": "5" * 64, "extras": {"top_k": 20}}

    manifest = generate_trace(Configured(), FakeSampler(), "calibration", CONFIG, backend="fake").manifest
    assert manifest["sampling"]["generation_config"] == {"sha256": "5" * 64, "extras": {"top_k": 20}}
    assert generate_trace(FakeModel(), FakeSampler(), "calibration", CONFIG, backend="fake").manifest["sampling"]["generation_config"] is None


def test_sampling_refuses_greedy_and_bad_seed():
    for args in ((0.0,), (0.7, 0.0), (0.7, 0.9, 0), (0.7, 0.9, 8, 1.5)):
        with pytest.raises(ValueError):
            Sampling(*args)


# -- stage wiring ---------------------------------------------------------------------------------------------------


def _spec_for(tmp_path, out, pins, *, gate_split="held_out_eval"):
    """A PACT spec fragment pinning the pair under ``out`` (``tmp_path`` is the pin base)."""
    def pin(record, split):
        return {"path": f"pair/{split}/{record['path']}", "sha256": record["sha256"]}
    return dict(
        fit_ids=pin(pins["calibration"]["ids"], "calibration"), gate_ids=pin(pins[gate_split]["ids"], gate_split),
        calibration=pin(pins["calibration"]["calibration"], "calibration"),
        fit_trace=pin(pins["calibration"]["manifest"], "calibration"),
        gate_trace=pin(pins[gate_split]["manifest"], gate_split))


def test_spec_without_traces_is_untouched(tmp_path):
    from prismaquant.pact_campaign_io import require_trace_pair

    assert require_trace_pair({"fit_ids": {}, "gate_ids": {}}, tmp_path) is None


def test_one_trace_without_the_other_refuses(tmp_path):
    from prismaquant.pact_campaign_io import require_trace_pair

    with pytest.raises(TraceDisjointnessError) as raised:
        require_trace_pair({"fit_trace": {}}, tmp_path)
    assert raised.value.field == "spec"


def test_require_trace_pair_binds_files_calibration_and_overlap(tmp_path):
    from prismaquant.pact_campaign_io import require_trace_pair

    out, pins = _pair(tmp_path)
    spec = _spec_for(tmp_path, out, pins)
    fit = load((out / "calibration" / "ids.safetensors").read_bytes())["input_ids"]
    gate = load((out / "held_out_eval" / "ids.safetensors").read_bytes())["input_ids"]
    calibration = json.loads((out / "calibration" / "calibration.json").read_bytes())
    fit_m, gate_m = require_trace_pair(spec, tmp_path, fit=fit, gate=gate, calibration=calibration)
    assert (fit_m["split_role"], gate_m["split_role"]) == ("calibration", "held_out_eval")
    with pytest.raises(TraceDisjointnessError) as raised:
        require_trace_pair(dict(spec, gate_ids=spec["fit_ids"]), tmp_path, gate=gate)
    assert raised.value.field == "gate_ids"
    with pytest.raises(TraceDisjointnessError) as raised:
        require_trace_pair(dict(spec, fit_ids=spec["gate_ids"]), tmp_path, fit=fit)
    assert raised.value.field == "fit_ids"
    with pytest.raises(TraceDisjointnessError) as raised:
        require_trace_pair(spec, tmp_path, calibration=dict(calibration, text_sha256="4" * 64))
    assert raised.value.field == "calibration"
    with pytest.raises(TraceDisjointnessError) as raised:
        require_trace_pair(spec, tmp_path, fit=fit.flip(0))
    assert raised.value.field == "row_sha256"
    swapped = dict(spec, fit_trace=spec["gate_trace"], gate_trace=spec["fit_trace"])
    with pytest.raises(TraceDisjointnessError) as raised:
        require_trace_pair(swapped, tmp_path)
    assert raised.value.field == "calibration.split_role"


def _text_gate_spec(tmp_path, out, pins):
    """The dual-eval Stage 0/1 spec: on-policy ``fit_ids``, a standard-text ``gate_ids``, both traces named."""
    raw = save({"input_ids": torch.arange(2 * 64, dtype=torch.int64).reshape(2, 64) % 97 + 400})
    (out / "text_gate.safetensors").write_bytes(raw)
    return dict(_spec_for(tmp_path, out, pins),
                gate_ids={"path": "pair/text_gate.safetensors", "sha256": bytes_sha256hex(raw)})


def test_dual_eval_spec_keeps_a_text_gate_at_stage_0_and_1(tmp_path):
    from prismaquant.pact_campaign_io import campaign_fit_draw
    from prismaquant.pact_campaign_probe import stage1_fit_draw

    out, pins = _pair(tmp_path)
    spec = _text_gate_spec(tmp_path, out, pins)
    spec["source_files"] = {"path": "pair/source_token_spans.json", "sha256": pins["source_token_spans"]["sha256"]}
    plan = dict(config_sha256="a" * 64, index_sha256=None, stacks={})
    assert campaign_fit_draw(plan, spec, tmp_path)[0].shape == (10, 64)
    assert stage1_fit_draw(spec, tmp_path, "cpu").shape == (10, 64)


def test_stage0_fit_draw_verifies_traces(tmp_path):
    from prismaquant.pact_campaign_io import campaign_fit_draw

    out, pins = _pair(tmp_path)
    spec = _spec_for(tmp_path, out, pins)
    spec["source_files"] = {"path": "pair/source_token_spans.json", "sha256": pins["source_token_spans"]["sha256"]}
    plan = dict(config_sha256="a" * 64, index_sha256=None, stacks={})
    fit, calibration = campaign_fit_draw(plan, spec, tmp_path)
    assert fit.shape == (10, 64) and calibration["fit_ids_sha256"] == token_ids_int32_sha256(fit)
    # The same spec without trace keys is the unchanged v87 path.
    plain = {k: v for k, v in spec.items() if k not in ("fit_trace", "gate_trace")}
    assert torch.equal(campaign_fit_draw(plan, plain, tmp_path)[0], fit)
    # A calibration trace that is also the gate refuses at Stage 0.
    overlapped = dict(spec, gate_trace=spec["fit_trace"])
    with pytest.raises(TraceDisjointnessError):
        campaign_fit_draw(plan, overlapped, tmp_path)


def test_stage1_fit_draw_verifies_traces(tmp_path):
    from prismaquant.pact_campaign_probe import stage1_fit_draw

    out, pins = _pair(tmp_path)
    spec = _spec_for(tmp_path, out, pins)
    fit = stage1_fit_draw(spec, tmp_path, "cpu")
    assert fit.dtype == torch.int64 and fit.shape == (10, 64)
    with pytest.raises(TraceDisjointnessError):
        stage1_fit_draw(dict(spec, gate_trace=spec["fit_trace"]), tmp_path, "cpu")


def test_stage4_gold_verifies_traces_before_scoring(tmp_path):
    from prismaquant.pact_campaign_gold import served_arm

    out, pins = _pair(tmp_path)
    spec = dict(_spec_for(tmp_path, out, pins), kind="teacher")
    del spec["fit_ids"]  # a gold spec pins only its gate tokens
    scope = SimpleNamespace(tessera_serve_mode="resident", tensor_parallel=1, runtime_flags={}, contract_sha256="c",
                            runtime_image_digest="i", tessera_commit="t", serving_source_sha256="s",
                            execution_mode="eager", graph_mode="none", forward_compiled=False, tessera_e4m3_decode_once=False)
    runtime = dict(contract_sha256="c", tp=1, image_digest="i", tessera_commit="t", serving_source_sha256="s",
                   execution_mode="eager", graph_mode="none", forward_compiled=False, decode_once=False, flags={})
    call = lambda *a, **k: pytest.fail("scoring must not start")
    args = dict(plan={"tensor_parallel": 1}, modules={}, assignment={}, runtime=runtime, call=call, forward=call,
                labels=[], manifest_ref=None, scope=scope, scales=None, contract_raw=b"")
    with pytest.raises(TraceDisjointnessError) as raised:
        served_arm(dict(spec, fit_trace=spec["gate_trace"]), tmp_path, tmp_path / "o", **args)
    assert raised.value.field == "calibration.split_role"


def _arm(kl, gate, teacher):
    return {"metrics": dict(gate_ids_sha256=gate * 64, teacher_logits_sha256=teacher * 64, kl_per_sample=kl)}


def test_dual_report_joins_two_gates_per_arm():
    text = {"a": _arm([0.1, 0.3], "1", "2"), "b": _arm([0.2, 0.2], "1", "2")}
    policy = {"a": _arm([0.2, 0.4], "3", "4"), "b": _arm([0.1, 0.1], "3", "4")}
    report = traces.dual_kl_report(text, policy)
    assert report["schema"] == traces.DUAL_SCHEMA
    assert report["gates"]["text"]["gate_ids_sha256"] == "1" * 64 and report["gates"]["on_policy"]["gate_ids_sha256"] == "3" * 64
    assert report["arms"]["a"]["text"]["kl_mean"] == pytest.approx(0.2)
    assert report["arms"]["a"]["on_policy_minus_text_kl_mean"] == pytest.approx(0.1)
    assert report["arms"]["b"]["on_policy_minus_text_kl_mean"] == pytest.approx(-0.1)
    assert {"kl_p95", "kl_p99", "kl_max", "windows"} <= report["arms"]["a"]["on_policy"].keys()
    for bad_text, bad_policy in ((text, {"a": policy["a"]}), (text, text), ({"a": _arm([1], "1", "2"), "b": _arm([1], "9", "2")}, policy)):
        with pytest.raises(ValueError):
            traces.dual_kl_report(bad_text, bad_policy)
