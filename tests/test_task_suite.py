"""A task run must declare its backend, sample policy and tokenizer."""
import builtins
import copy
import json
from pathlib import Path
import sys

import pytest

from prismaquant.quality_replay import OFFLINE_WITNESS_LIMITATION, verify_task_result
from prismaquant.quality_stage import artifact, evaluate_criteria, verify_result
from prismaquant.task_suite import measure_tasks, preflight_tasks, task_metrics, validate_config
from served_task_fixtures import (
    LoopbackCompletionsServer,
    canonical_json_bytes,
    install_lm_eval_task_shim,
    make_serving_artifact_and_witness,
    make_serving_task_config,
    make_serving_task_result,
    write_witness_files,
)


def config():
    return {"schema": "prismaquant.task_suite/1", "backend": {"name": "hf", "pretrained": "/model",
        "tokenizer": "/model", "device": "cpu", "dtype": "float32", "batch_size": 1,
        "max_length": 128, "trust_remote_code": False}, "tasks": ["arc_easy"],
        "sampling": {"limit": 1, "num_fewshot": 0, "random_seed": 0, "numpy_seed": 0,
                     "torch_seed": 0, "fewshot_seed": 0}, "criteria": []}


def serving_config():
    return {
        "schema": "prismaquant.task_suite/1",
        "backend": {
            "name": "local-completions",
            "pretrained": "/model",
            "base_url": "http://127.0.0.1:8158/v1/completions",
            "served_alias": "tiny-tessera",
            "tokenizer": "/tokenizer",
            "tokenizer_backend": "huggingface",
            "tokenized_requests": False,
            "batch_size": 1,
            "max_length": 128,
            "trust_remote_code": False,
            "capabilities": {
                "prompt_echo": True,
                "token_logprobs": True,
                "loglikelihood_rolling": False,
                "generate_until": True,
            },
            "witness": {
                "publication": {"path": "/witness.json", "sha256": "a" * 64},
                "expected": {"path": "/expected.json", "sha256": "b" * 64},
            },
        },
        "tasks": ["arc_easy"],
        "sampling": {
            "limit": 1,
            "num_fewshot": 0,
            "random_seed": 0,
            "numpy_seed": 0,
            "torch_seed": 0,
            "fewshot_seed": 0,
        },
        "criteria": [],
    }


def test_task_inputs_are_explicit():
    assert validate_config(config())["backend"]["name"] == "hf"
    assert validate_config(serving_config())["backend"]["name"] == "local-completions"


@pytest.mark.parametrize("name", ["vllm", "openai-completions", "local-chat-completions", ""])
def test_unknown_backend_refuses_fail_closed(name):
    payload = serving_config()
    payload["backend"]["name"] = name
    with pytest.raises(ValueError, match="unsupported task backend"):
        validate_config(payload)


@pytest.mark.parametrize("field", ["tokenizer", "device", "dtype", "pretrained", "batch_size"])
def test_backend_refuses_missing_fields(field):
    c = config()
    del c["backend"][field]
    with pytest.raises(ValueError):
        validate_config(c)


@pytest.mark.parametrize("field", [
    "pretrained", "base_url", "served_alias", "tokenizer",
    "batch_size", "max_length", "trust_remote_code", "capabilities", "witness",
])
def test_serving_backend_refuses_missing_fields(field):
    c = serving_config()
    del c["backend"][field]
    with pytest.raises(ValueError):
        validate_config(c)


def test_serving_backend_refuses_unknown_fields_and_bad_options():
    c = serving_config()
    c["backend"]["unexpected_option"] = 1
    with pytest.raises(ValueError, match="unknown fields"):
        validate_config(c)
    c = serving_config()
    c["backend"]["tokenizer_backend"] = "remote"
    with pytest.raises(ValueError, match="tokenizer_backend"):
        validate_config(c)


@pytest.mark.parametrize("bad_url", [
    "http://127.0.0.1:8158",
    "http://127.0.0.1/v1/completions",
    "ftp://127.0.0.1:8158/v1/completions",
    "http://user:pass@127.0.0.1:8158/v1/completions",
    "http://127.0.0.1:8158/v1/completions?x=1",
])
def test_serving_backend_refuses_malformed_base_url(bad_url):
    c = serving_config()
    c["backend"]["base_url"] = bad_url
    with pytest.raises(ValueError, match="base_url"):
        validate_config(c)


@pytest.mark.parametrize("bad_witness", [
    {"served_alias": "tiny-tessera"},
    {"size": 123},
    {"launch_argv": ["vllm", "serve", "/model"]},
    {"input_manifest": {"model.safetensors": "a" * 64}},
    {"publication": {"path": "/w.json", "sha256": "not-hex"}, "expected": {"path": "/e.json", "sha256": "b" * 64}},
])
def test_serving_backend_refuses_weak_or_malformed_witness_blocks(bad_witness):
    c = serving_config()
    c["backend"]["witness"] = bad_witness
    with pytest.raises(ValueError, match="witness"):
        validate_config(c)


def test_task_config_refuses_non_boolean_remote_code_permission():
    for builder in (config, serving_config):
        for value in ["false", "true", 0, 1, None]:
            payload = builder()
            payload["backend"]["trust_remote_code"] = value
            before = repr(payload)
            with pytest.raises(ValueError, match="^trust_remote_code must be explicit Boolean$"):
                validate_config(payload)
            assert repr(payload) == before


def test_serving_capabilities_require_explicit_booleans():
    for value in ["true", 1, 0, None]:
        payload = serving_config()
        payload["backend"]["capabilities"]["prompt_echo"] = value
        with pytest.raises(ValueError, match="capabilities"):
            validate_config(payload)


@pytest.mark.parametrize("field", ["limit", "num_fewshot", "torch_seed", "fewshot_seed"])
def test_sample_policy_refuses_missing_fields(field):
    c = config()
    del c["sampling"][field]
    with pytest.raises(ValueError):
        validate_config(c)


def test_task_metrics_ignore_errors_not_metrics():
    assert task_metrics({"results": {"arc_easy": {"acc,none": 0.5, "acc_stderr,none": 0.1,
                                                  "alias": "ARC"}}}) == {"arc_easy/acc,none": 0.5}


def test_empty_task_population_refuses():
    with pytest.raises(ValueError):
        task_metrics({"results": {}})


def test_task_population_metadata_is_not_a_metric():
    values = {"name": "small_cpu_facts", "alias": "Facts", "sample_len": 2,
              "sample_count": {"acc,none": 2}, "acc,none": 0.5}
    assert task_metrics({"results": {"small_cpu_facts": values}}) == {"small_cpu_facts/acc,none": 0.5}
    del values["acc,none"]
    with pytest.raises(ValueError, match="no measured metric"):
        task_metrics({"results": {"small_cpu_facts": values}})


def test_serving_backend_runs_loopback_protocol_on_tessera_without_hf_loader_and_replays_offline(
    tmp_path, monkeypatch,
):
    from lm_eval.models.openai_completions import LocalCompletionsAPI
    from prismaquant import quality_replay, task_suite

    def refuse_hf(*args, **kwargs):
        raise AssertionError("local-completions backend must never invoke HF reader on Tessera bytes")

    monkeypatch.setattr(task_suite, "require_hf_reader", refuse_hf)
    monkeypatch.setattr(quality_replay, "require_hf_reader", refuse_hf)
    task_specs = {
        "mc_task": {"output_type": "multiple_choice"},
        "roll_task": {"output_type": "loglikelihood_rolling"},
        "gen_task": {"output_type": "generate_until"},
    }
    recorded = install_lm_eval_task_shim(monkeypatch, task_specs=task_specs)

    with LoopbackCompletionsServer(generated_text="a") as server:
        bundle = make_serving_artifact_and_witness(
            tmp_path, endpoint=server.origin, served_alias="tessera-alias", tessera_quant=True,
        )
        cfg = make_serving_task_config(
            bundle,
            base_url=server.base_url,
            tasks=["mc_task", "roll_task", "gen_task"],
            criteria=[
                {"metric": "mc_task/acc,none", "op": "ge", "threshold": 0.5},
                {"metric": "gen_task/exact_match,none", "op": "ge", "threshold": 0.5},
            ],
        )

        preflight = preflight_tasks(cfg)
        assert preflight["identity"]["backend"]["lm-eval"] == "0.4.12"
        assert preflight["identity"]["backend_name"] == "local-completions"
        assert preflight["identity"]["serving_witness"]["current_endpoint_verified"] is False
        assert preflight["identity"]["serving_witness"]["proof_scope"] == "recorded_runtime_byte_binding"
        assert preflight["identity"]["required_operations"]["operations"] == [
            "generate_until", "loglikelihood", "loglikelihood_rolling",
        ]
        assert server.requests == []

        output = tmp_path / "served_result.json"
        facts = measure_tasks(cfg, output)
        assert recorded["hf_imports"] == []
        assert len(recorded["local_completions_kwargs"]) == 1
        assert len(recorded["local_completions_models"]) == 1
        assert isinstance(recorded["local_completions_models"][0], LocalCompletionsAPI)
        client_kwargs = recorded["local_completions_kwargs"][0]
        assert client_kwargs["model"] == "tessera-alias"
        assert "pretrained" not in client_kwargs
        assert client_kwargs["base_url"] == server.base_url
        assert client_kwargs["tokenizer"] == str(bundle["tokenizer_dir"])
        assert client_kwargs["tokenizer_backend"] == "huggingface"
        assert any(req["body"].get("echo") is True and req["body"].get("logprobs") == 1 for req in server.requests)
        assert any(req["body"].get("echo") is None and req["body"].get("model") == "tessera-alias"
                   for req in server.requests)

        metrics = facts.pop("metrics")
        assert metrics["mc_task/acc,none"] == 1.0
        assert metrics["gen_task/exact_match,none"] == 1.0
        assert facts["identity"]["backend"]["lm-eval"] == "0.4.12"
        assert len(facts["artifacts"]) == 2
        assert OFFLINE_WITNESS_LIMITATION in facts["limitations"]
        result = {
            "schema": "prismaquant.quality_stage/1",
            "stage": "task_suite",
            "configuration": {"schema": cfg["schema"], "sha256": "c" * 64, "path": str(tmp_path / "cfg.json")},
            "measurement": {"status": "succeeded", "metric_kind": "task_metrics", "metrics": metrics, "error": None},
            "gate": evaluate_criteria(metrics, cfg["criteria"]),
            **facts,
        }

    # Server is stopped; saved-result replay MUST succeed 100% offline.
    gate = verify_result(result, cfg, config_sha256="c" * 64)
    assert gate["status"] == "passed"
    assert result["identity"]["serving_witness"]["current_endpoint_verified"] is False
    assert result["identity"]["serving_witness"]["verification_mode"] == "offline"


@pytest.mark.parametrize("tokenized_requests", [False, True])
def test_real_local_completions_api_loglikelihood_generate_until_and_guard_refusals(
    tmp_path, tokenized_requests,
):
    from lm_eval.api.instance import Instance
    from lm_eval.models.openai_completions import LocalCompletionsAPI
    from prismaquant.task_suite import _build_local_completions_lm

    assert LocalCompletionsAPI.__module__ == "lm_eval.models.openai_completions"
    assert Instance.__module__ == "lm_eval.api.instance"

    with LoopbackCompletionsServer(generated_text="a") as server:
        bundle = make_serving_artifact_and_witness(
            tmp_path / f"ok_{int(tokenized_requests)}",
            endpoint=server.origin,
            served_alias="tessera-real-api",
            tessera_quant=True,
        )
        cfg = make_serving_task_config(
            bundle,
            base_url=server.base_url,
            extra_backend={"tokenized_requests": tokenized_requests, "max_retries": 1},
        )
        lm = _build_local_completions_lm(cfg)
        assert isinstance(lm, LocalCompletionsAPI)

        ll_res = lm.loglikelihood(
            [
                Instance("loglikelihood", {}, ("q", " a"), 0),
                Instance("loglikelihood", {}, ("q", " b"), 1),
            ],
            disable_tqdm=True,
        )
        assert ll_res == [(pytest.approx(-0.1), True), (pytest.approx(-2.0), False)]

        roll_res = lm.loglikelihood_rolling(
            [Instance("loglikelihood_rolling", {}, ("q a c",), 0)],
            disable_tqdm=True,
        )
        assert roll_res == [pytest.approx(-4.1)]

        gen_res = lm.generate_until(
            [Instance("generate_until", {}, ("q", {"until": ["\n"], "max_gen_toks": 4}), 0)],
            disable_tqdm=True,
        )
        assert gen_res == ["a"]

        echo_reqs = [req["body"] for req in server.requests if req["body"].get("echo") is True]
        gen_reqs = [req["body"] for req in server.requests if req["body"].get("echo") is None]
        assert len(echo_reqs) == 3
        assert len(gen_reqs) == 1
        assert all(req["model"] == "tessera-real-api" and req["logprobs"] == 1 for req in echo_reqs)
        assert gen_reqs[0]["model"] == "tessera-real-api"
        assert gen_reqs[0]["max_tokens"] == 4
        if tokenized_requests:
            assert isinstance(echo_reqs[0]["prompt"], list) and isinstance(echo_reqs[0]["prompt"][0], list)
        else:
            assert isinstance(echo_reqs[0]["prompt"], str)

    for idx, (server_kwargs, pattern) in enumerate((
        ({"honor_echo": False}, "did not echo prompt and continuation token logprobs"),
        ({"include_logprobs": False}, "did not return token logprobs"),
        ({"include_top_logprobs": False}, "missing top_logprobs"),
    )):
        with LoopbackCompletionsServer(**server_kwargs) as bad_server:
            bundle = make_serving_artifact_and_witness(
                tmp_path / f"bad_{int(tokenized_requests)}_{idx}",
                endpoint=bad_server.origin,
                served_alias="tessera-real-api",
                tessera_quant=True,
            )
            cfg = make_serving_task_config(
                bundle,
                base_url=bad_server.base_url,
                extra_backend={"tokenized_requests": tokenized_requests, "max_retries": 1},
            )
            lm = _build_local_completions_lm(cfg)
            with pytest.raises(ValueError, match=pattern):
                lm.loglikelihood(
                    [Instance("loglikelihood", {}, ("q", " a"), 0)],
                    disable_tqdm=True,
                )


def test_serving_backend_refuses_pin_json_disagreeing_with_constants_without_preloaded_pin_module(
    tmp_path, monkeypatch,
):
    import prismaquant

    bundle = make_serving_artifact_and_witness(tmp_path, tessera_quant=True)
    cfg = make_serving_task_config(bundle)
    result, _ = make_serving_task_result(tmp_path, cfg)

    pin_path = (
        Path(prismaquant.__file__).resolve().parent
        / "tessera_runtime"
        / "tessera_serving_runtime_pin.json"
    )
    tampered = json.loads(pin_path.read_text(encoding="utf-8"))
    # Keep contract_sha256 matching the installed Tessera contract while making
    # the tracked pin JSON disagree with tessera_serving_runtime_pin.py constants.
    if tampered["schema"].endswith(".v3"):
        tampered["serving_commit"] = "0" * 40
    else:
        tampered["commit"] = "0" * 40
    tampered["version"] = "9.9.9"
    tampered_text = json.dumps(tampered)
    tampered_bytes = tampered_text.encode("utf-8")

    orig_read_text = Path.read_text
    orig_read_bytes = Path.read_bytes

    def fake_read_text(self, *args, **kwargs):
        if self.name == "tessera_serving_runtime_pin.json":
            return tampered_text
        return orig_read_text(self, *args, **kwargs)

    def fake_read_bytes(self, *args, **kwargs):
        if self.name == "tessera_serving_runtime_pin.json":
            return tampered_bytes
        return orig_read_bytes(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fake_read_text)
    monkeypatch.setattr(Path, "read_bytes", fake_read_bytes)

    def _run_without_preloaded_pin(action, *, forbid_lm_eval=False):
        was_loaded_pin = "prismaquant.tessera_serving_runtime_pin" in sys.modules
        was_loaded_core = "prismaquant.tessera_serving_pin_core" in sys.modules
        with monkeypatch.context() as ctx:
            for mod_name, attr_name in (
                ("prismaquant.tessera_serving_runtime_pin", "tessera_serving_runtime_pin"),
                ("prismaquant.tessera_serving_pin_core", "tessera_serving_pin_core"),
            ):
                ctx.delitem(sys.modules, mod_name, raising=False)
                ctx.delattr(prismaquant, attr_name, raising=False)
            assert "prismaquant.tessera_serving_runtime_pin" not in sys.modules
            assert "prismaquant.tessera_serving_pin_core" not in sys.modules
            if forbid_lm_eval:
                original_import = builtins.__import__

                def refuse_lm_eval(name, *args, **kwargs):
                    if name == "lm_eval" or name.startswith("lm_eval."):
                        raise AssertionError("pin mismatch must refuse before importing lm_eval")
                    return original_import(name, *args, **kwargs)

                ctx.setattr(builtins, "__import__", refuse_lm_eval)
            try:
                with pytest.raises(ValueError, match="constants disagree") as exc_info:
                    action()
                assert type(exc_info.value).__name__ == "TesseraServingRuntimePinError"
                assert "prismaquant.tessera_serving_pin_core" in sys.modules
            finally:
                for mod_name, attr_name, was_loaded in (
                    ("prismaquant.tessera_serving_runtime_pin", "tessera_serving_runtime_pin", was_loaded_pin),
                    ("prismaquant.tessera_serving_pin_core", "tessera_serving_pin_core", was_loaded_core),
                ):
                    loaded = sys.modules.get(mod_name)
                    if loaded is not None and hasattr(loaded, "_load_tracked_pin"):
                        loaded._load_tracked_pin.cache_clear()
                    if not was_loaded:
                        sys.modules.pop(mod_name, None)
                        if hasattr(prismaquant, attr_name):
                            delattr(prismaquant, attr_name)

    _run_without_preloaded_pin(lambda: preflight_tasks(cfg), forbid_lm_eval=True)
    _run_without_preloaded_pin(lambda: measure_tasks(cfg, tmp_path / "out.json"), forbid_lm_eval=True)
    for dev in ("0", "1"):
        monkeypatch.setenv("PRISMAQUANT_DEV_MODE", dev)
        _run_without_preloaded_pin(lambda: verify_task_result(copy.deepcopy(result), cfg))
        _run_without_preloaded_pin(lambda: verify_result(copy.deepcopy(result), cfg, config_sha256="a" * 64))


@pytest.mark.parametrize(("damage", "pattern"), [
    ("missing_witness", "No such file|regular file"),
    ("tampered_witness_bytes", "owned bytes identity mismatch"),
    ("tampered_expected_bytes", "expected facts owned bytes identity mismatch"),
    ("alias_only_witness", "receipt fields differ"),
    ("size_only_witness", "loaded source fields differ"),
    ("launch_argv_only_witness", "receipt fields differ"),
    ("input_manifest_only_witness", "receipt fields differ"),
    ("endpoint_mismatch", "base_url differs from witness expected endpoint"),
    ("alias_mismatch", "served_alias differs from witness expected served_alias"),
    ("attempt_mismatch", "expected attempt differs"),
    ("rank_mismatch", "receipt ranks differ from expected ranks"),
    ("artifact_weight_tamper", "artifact file bytes differ from loaded source"),
    ("tokenizer_tamper", "tokenizer file bytes differ from server observations"),
])
def test_serving_backend_refuses_bad_witness_before_lm_eval(tmp_path, monkeypatch, damage, pattern):
    bundle = make_serving_artifact_and_witness(tmp_path, tessera_quant=True)
    cfg = make_serving_task_config(bundle)
    witness = copy.deepcopy(bundle["witness"])
    expected = copy.deepcopy(bundle["expected"])

    if damage == "missing_witness":
        Path(bundle["publication"]["path"]).unlink()
    elif damage == "tampered_witness_bytes":
        Path(bundle["publication"]["path"]).write_bytes(b'{"tampered":true}\n')
    elif damage == "tampered_expected_bytes":
        Path(bundle["expected_binding"]["path"]).write_bytes(b'{"tampered":true}\n')
    elif damage == "alias_only_witness":
        pub, exp = write_witness_files(bundle["witness_root"], {"served_alias": expected["served_alias"]}, expected)
        cfg["backend"]["witness"] = {"publication": pub, "expected": exp}
    elif damage == "size_only_witness":
        del witness["artifacts"][0]["models"][0]["files"]["model.safetensors"]["sha256"]
        pub, exp = write_witness_files(bundle["witness_root"], witness, expected)
        cfg["backend"]["witness"] = {"publication": pub, "expected": exp}
    elif damage == "launch_argv_only_witness":
        pub, exp = write_witness_files(
            bundle["witness_root"],
            {"launch_argv": ["vllm", "serve", str(bundle["artifact_dir"])]},
            expected,
        )
        cfg["backend"]["witness"] = {"publication": pub, "expected": exp}
    elif damage == "input_manifest_only_witness":
        pub, exp = write_witness_files(
            bundle["witness_root"],
            {"input_manifest": expected["artifacts"]},
            expected,
        )
        cfg["backend"]["witness"] = {"publication": pub, "expected": exp}
    elif damage == "endpoint_mismatch":
        cfg["backend"]["base_url"] = "http://127.0.0.1:9999/v1/completions"
    elif damage == "alias_mismatch":
        cfg["backend"]["served_alias"] = "other-alias"
    elif damage == "attempt_mismatch":
        expected["attempt_id"] = "listener/boot/99/100"
        pub, exp = write_witness_files(bundle["witness_root"], witness, expected)
        cfg["backend"]["witness"] = {"publication": pub, "expected": exp}
    elif damage == "rank_mismatch":
        expected["ranks"] = [0]
        pub, exp = write_witness_files(bundle["witness_root"], witness, expected)
        cfg["backend"]["witness"] = {"publication": pub, "expected": exp}
    elif damage == "artifact_weight_tamper":
        shard = bundle["artifact_dir"] / "model.safetensors"
        shard.write_bytes(shard.read_bytes()[:-6] + b"zzzzzz")
    elif damage == "tokenizer_tamper":
        tok_path = bundle["tokenizer_dir"] / "tokenizer.json"
        tok_doc = json.loads(tok_path.read_text())
        tok_doc["model"]["vocab"]["extra_tok"] = 99
        tok_path.write_bytes(canonical_json_bytes(tok_doc))

    original_import = builtins.__import__

    def refuse_lm_eval(name, *args, **kwargs):
        if name == "lm_eval" or name.startswith("lm_eval."):
            raise AssertionError("bad witness must refuse before importing lm_eval")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", refuse_lm_eval)
    with pytest.raises((ValueError, OSError), match=pattern):
        preflight_tasks(cfg)
    with pytest.raises((ValueError, OSError), match=pattern):
        measure_tasks(cfg, tmp_path / "out.json")


@pytest.mark.parametrize(("task_spec", "disabled_cap", "pattern"), [
    ({"mc": {"output_type": "multiple_choice"}}, "prompt_echo", "prompt_echo"),
    ({"ll": {"output_type": "loglikelihood"}}, "token_logprobs", "token_logprobs"),
    ({"roll": {"output_type": "loglikelihood_rolling"}}, "loglikelihood_rolling", "loglikelihood_rolling"),
    ({"gen": {"output_type": "generate_until"}}, "generate_until", "generate_until"),
    ({"grp": {"group_members": {"child": {"output_type": "loglikelihood_rolling"}}}},
     "loglikelihood_rolling", "loglikelihood_rolling"),
    ({"unknown": {"output_type": "generate_until_multi_round"}}, None, "does not support output_type"),
])
def test_serving_backend_refuses_unsupported_task_capabilities_before_http(
    tmp_path, monkeypatch, task_spec, disabled_cap, pattern,
):
    install_lm_eval_task_shim(monkeypatch, task_specs=task_spec)
    with LoopbackCompletionsServer() as server:
        bundle = make_serving_artifact_and_witness(tmp_path, endpoint=server.origin)
        caps = {
            "prompt_echo": True,
            "token_logprobs": True,
            "loglikelihood_rolling": True,
            "generate_until": True,
        }
        if disabled_cap is not None:
            caps[disabled_cap] = False
        cfg = make_serving_task_config(
            bundle, base_url=server.base_url, tasks=list(task_spec), capabilities=caps, criteria=[],
        )
        with pytest.raises(ValueError, match=pattern):
            preflight_tasks(cfg)
        with pytest.raises(ValueError, match=pattern):
            measure_tasks(cfg, tmp_path / "out.json")
        assert server.requests == []


@pytest.mark.parametrize(("server_kwargs", "pattern"), [
    ({"honor_echo": False}, "did not echo prompt and continuation token logprobs"),
    ({"include_logprobs": False}, "did not return token logprobs"),
    ({"include_top_logprobs": False}, "missing top_logprobs"),
])
def test_serving_backend_never_fabricates_loglikelihood_when_server_omits_echo_or_logprobs(
    tmp_path, monkeypatch, server_kwargs, pattern,
):
    install_lm_eval_task_shim(monkeypatch, task_specs={"mc": {"output_type": "multiple_choice"}})
    with LoopbackCompletionsServer(**server_kwargs) as server:
        bundle = make_serving_artifact_and_witness(tmp_path, endpoint=server.origin)
        cfg = make_serving_task_config(
            bundle, base_url=server.base_url, tasks=["mc"], criteria=[],
            extra_backend={"max_retries": 1},
        )
        with pytest.raises(ValueError, match=pattern):
            measure_tasks(cfg, tmp_path / "out.json")


@pytest.mark.parametrize("dev", [False, True])
@pytest.mark.parametrize("damage", [
    "corrupt_raw",
    "altered_metrics",
    "altered_counts",
    "altered_seed",
    "altered_fewshot",
    "altered_task_configs",
    "altered_task_versions",
    "missing_witness_artifact",
    "corrupt_witness_bytes",
    "forged_live_claim",
    "attempt_mismatch",
    "rank_mismatch",
    "endpoint_mismatch",
    "alias_mismatch",
    "cross_backend_hf_config",
])
def test_serving_offline_replay_refuses_corrupt_math_and_witness_in_both_modes(
    tmp_path, monkeypatch, dev, damage,
):
    monkeypatch.setenv("PRISMAQUANT_DEV_MODE", "0")
    bundle = make_serving_artifact_and_witness(tmp_path, tessera_quant=True)
    cfg = make_serving_task_config(bundle)
    result, raw_path = make_serving_task_result(tmp_path, cfg)
    monkeypatch.setenv("PRISMAQUANT_DEV_MODE", "1" if dev else "0")

    if damage == "corrupt_raw":
        raw_path.write_bytes(b"corrupt")
    elif damage == "altered_metrics":
        raw = json.loads(raw_path.read_text())
        raw["results"]["facts"]["acc,none"] = 0.0
        raw_path.write_text(json.dumps(raw))
        result["artifacts"][0] = artifact(raw_path)
    elif damage == "altered_counts":
        raw = json.loads(raw_path.read_text())
        raw["n-samples"]["facts"]["effective"] = 2
        raw_path.write_text(json.dumps(raw))
        result["artifacts"][0] = artifact(raw_path)
    elif damage == "altered_seed":
        raw = json.loads(raw_path.read_text())
        raw["config"]["torch_seed"] = 9
        raw_path.write_text(json.dumps(raw))
        result["artifacts"][0] = artifact(raw_path)
    elif damage == "altered_fewshot":
        raw = json.loads(raw_path.read_text())
        raw["n-shot"]["facts"] = 2
        raw_path.write_text(json.dumps(raw))
        result["artifacts"][0] = artifact(raw_path)
    elif damage == "altered_task_configs":
        result["identity"]["task_configs"]["facts"]["output_type"] = "generate_until"
    elif damage == "altered_task_versions":
        result["identity"]["task_versions"]["facts"] = "tampered"
    elif damage == "missing_witness_artifact":
        result["artifacts"] = [result["artifacts"][0]]
    elif damage == "corrupt_witness_bytes":
        Path(bundle["publication"]["path"]).write_bytes(b'{"corrupt":true}\n')
    elif damage == "forged_live_claim":
        result["identity"]["serving_witness"]["current_endpoint_verified"] = True
    elif damage == "attempt_mismatch":
        expected = copy.deepcopy(bundle["expected"])
        expected["attempt_id"] = "listener/boot/99/100"
        _, exp = write_witness_files(bundle["witness_root"], bundle["witness"], expected)
        cfg["backend"]["witness"]["expected"] = exp
    elif damage == "rank_mismatch":
        expected = copy.deepcopy(bundle["expected"])
        expected["ranks"] = [0]
        _, exp = write_witness_files(bundle["witness_root"], bundle["witness"], expected)
        cfg["backend"]["witness"]["expected"] = exp
    elif damage == "endpoint_mismatch":
        cfg["backend"]["base_url"] = "http://127.0.0.1:9999/v1/completions"
    elif damage == "alias_mismatch":
        cfg["backend"]["served_alias"] = "wrong-alias"
    elif damage == "cross_backend_hf_config":
        cfg = {
            **cfg,
            "backend": {
                "name": "hf",
                "pretrained": str(bundle["artifact_dir"]),
                "tokenizer": str(bundle["tokenizer_dir"]),
                "device": "cpu",
                "dtype": "float32",
                "batch_size": 1,
                "max_length": 64,
                "trust_remote_code": False,
            },
        }

    with pytest.raises((ValueError, OSError)):
        verify_result(result, cfg, config_sha256="a" * 64)


@pytest.mark.parametrize("kind", ["config", "weight", "tokenizer"])
def test_serving_replay_d32_certified_refuses_and_dev_stamps_without_rehash(
    tmp_path, monkeypatch, capsys, kind,
):
    from prismaquant import streamed_model_identity
    from tessera import endpoint_witness

    monkeypatch.setenv("PRISMAQUANT_DEV_MODE", "0")
    bundle = make_serving_artifact_and_witness(tmp_path, tessera_quant=True)
    cfg = make_serving_task_config(bundle)
    result, _ = make_serving_task_result(tmp_path, cfg)

    if kind == "config":
        cfg_path = bundle["artifact_dir"] / "config.json"
        doc = json.loads(cfg_path.read_text())
        doc["hidden_size"] = 16
        cfg_path.write_text(json.dumps(doc))
    elif kind == "weight":
        shard = bundle["artifact_dir"] / "model.safetensors"
        shard.write_bytes(shard.read_bytes()[:-6] + b"zzzzzz")
    else:
        tok_path = bundle["tokenizer_dir"] / "tokenizer.json"
        tok_doc = json.loads(tok_path.read_text())
        tok_doc["model"]["vocab"]["replacement"] = 99
        tok_path.write_bytes(canonical_json_bytes(tok_doc))

    with pytest.raises(ValueError, match="provenance|differ"):
        verify_result(copy.deepcopy(result), cfg, config_sha256="a" * 64)

    monkeypatch.delenv("PRISMAQUANT_DEV_MODE")
    monkeypatch.setattr(
        streamed_model_identity,
        "build_source_checkpoint_identity",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("dev replay must not rehash checkpoint")),
    )
    monkeypatch.setattr(
        endpoint_witness,
        "prove_files",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("dev replay must not rehash witnessed files")),
    )
    stored = copy.deepcopy(result["measurement"])
    dev_result = copy.deepcopy(result)
    assert verify_result(dev_result, cfg, config_sha256="a" * 64)["status"] == "passed"
    assert dev_result["measurement"] == stored
    assert dev_result["dev_uncertified"] is True
    assert OFFLINE_WITNESS_LIMITATION in dev_result["limitations"]
    assert "Stored dev metrics do not measure replacement model or tokenizer bytes." in dev_result["limitations"]
    assert "[DEV-MODE]" in capsys.readouterr().out
