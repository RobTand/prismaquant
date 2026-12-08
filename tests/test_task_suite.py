"""A task run must declare its backend, sample policy and tokenizer."""
import builtins
import copy
import json
from pathlib import Path

import pytest

from prismaquant.quality_replay import OFFLINE_WITNESS_LIMITATION
from prismaquant.quality_stage import artifact, evaluate_criteria, verify_result
from prismaquant.task_suite import measure_tasks, preflight_tasks, task_metrics, validate_config
from served_task_fixtures import (
    LoopbackCompletionsServer,
    canonical_json_bytes,
    install_lm_eval_protocol_stub,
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
    from prismaquant import quality_replay, task_suite

    def refuse_hf(*args, **kwargs):
        raise AssertionError("local-completions backend must never invoke HF reader on Tessera bytes")

    monkeypatch.setattr(task_suite, "require_hf_reader", refuse_hf)
    monkeypatch.setattr(quality_replay, "require_hf_reader", refuse_hf)
    monkeypatch.setattr(task_suite, "_versions", lambda: {
        "lm-eval": "0.4.12", "torch": "0", "transformers": "0", "datasets": "0",
    })
    task_specs = {
        "mc_task": {"output_type": "multiple_choice"},
        "roll_task": {"output_type": "loglikelihood_rolling"},
        "gen_task": {"output_type": "generate_until"},
    }
    recorded = install_lm_eval_protocol_stub(monkeypatch, task_specs=task_specs)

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
        assert preflight["identity"]["backend_name"] == "local-completions"
        assert preflight["identity"]["serving_witness"]["current_endpoint_verified"] is False
        assert preflight["identity"]["serving_witness"]["proof_scope"] == "recorded_runtime_byte_binding"
        assert preflight["identity"]["required_operations"]["operations"] == [
            "generate_until", "loglikelihood", "loglikelihood_rolling",
        ]
        assert server.requests == []

        output = tmp_path / "served_result.json"
        facts = measure_tasks(cfg, output)
        assert recorded["hflm_kwargs"] == []
        assert len(recorded["local_completions_kwargs"]) == 1
        client_kwargs = recorded["local_completions_kwargs"][0]
        assert client_kwargs["model"] == "tessera-alias"
        assert client_kwargs["pretrained"] is None
        assert client_kwargs["base_url"] == server.base_url
        assert client_kwargs["tokenizer"] == str(bundle["tokenizer_dir"])
        assert client_kwargs["tokenizer_backend"] == "huggingface"
        assert any(req["body"].get("echo") is True and req["body"].get("logprobs") == 1 for req in server.requests)
        assert any(req["body"].get("echo") is None and req["body"].get("model") == "tessera-alias"
                   for req in server.requests)

        metrics = facts.pop("metrics")
        assert metrics["mc_task/acc,none"] == 1.0
        assert metrics["gen_task/exact_match,none"] == 1.0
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
    install_lm_eval_protocol_stub(monkeypatch, task_specs=task_spec)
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
    install_lm_eval_protocol_stub(monkeypatch, task_specs={"mc": {"output_type": "multiple_choice"}})
    with LoopbackCompletionsServer(**server_kwargs) as server:
        bundle = make_serving_artifact_and_witness(tmp_path, endpoint=server.origin)
        cfg = make_serving_task_config(bundle, base_url=server.base_url, tasks=["mc"], criteria=[])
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
