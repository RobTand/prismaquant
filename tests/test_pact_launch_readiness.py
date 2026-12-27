"""Check PACT launch instructions against frozen model bytes and an offline Hub."""

import shlex

import pytest

from prismaquant import shipcard

from prismaquant.activation_operators import FP8_T2, NVFP4_T2
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from prismaquant.pact_checkpoint_catalog import launch_args, main, option_args
from prismaquant.pact_platform_tiers import tier_admits_format

FORMATS = ("PQ_FP4_R896", "PQ_FP8_R1024", "PQ_BF16_R1024")
REPO = "rdtand/qwen-launch"
DISK = ["--engram-config", '{"disk_offload":true}']
HF = ["--tokenizer-mode", "hf"]
HISTOGRAM = dict(schema=shipcard.ROUTE_HISTOGRAM_SCHEMA, units_total=1,
                 route_status_counts={"unattested": 1}, activation_contracts={"bf16_unquantized": 1})


@pytest.mark.parametrize("target,fmt,operator", [
    ("sm_89", FORMATS[1], FP8_T2), ("sm_120", FORMATS[0], NVFP4_T2),
    ("sm_120", FORMATS[1], FP8_T2), ("sm_100", FORMATS[0], NVFP4_T2),
])
def test_device_admission_keeps_the_activation_operator(target, fmt, operator):
    supported = {("PQ_FP8", FP8_T2): ("sm_121", "gfx1201"), ("PQ_FP4", NVFP4_T2): ("sm_121",)}
    with pytest.raises(ValueError, match="supported_operators"):
        tier_admits_format(target, fmt)
    assert not tier_admits_format(target, fmt + "@" + operator, supported)
    assert tier_admits_format("sm_121", fmt + "@" + operator, supported)
    assert tier_admits_format("gfx1201", FORMATS[1] + "@" + FP8_T2, supported)
    assert not tier_admits_format("gfx1201", FORMATS[0] + "@" + NVFP4_T2, supported)


def test_hub_refuses_a_moving_reference_before_reading_the_index(monkeypatch, capsys):
    from types import SimpleNamespace
    import huggingface_hub as hub

    class Moving:
        def model_info(self, *args, **kwargs):
            return SimpleNamespace(sha="catalog")

    monkeypatch.setattr(hub, "HfApi", Moving)
    with pytest.raises(SystemExit, match="2"):
        main(["--hub", REPO, "select", "--budget", "30", "--platform", "sm_121"])
    assert "immutable commit" in capsys.readouterr().err


def test_cli_distinguishes_sources(capsys):
    main(["--help"])
    text = capsys.readouterr().out
    assert "LOCAL_PACKAGE_ROOT" in text and "--hub REPO_ID" in text


def test_launch_requirements_follow_the_assets_and_measured_options():
    spec = dict(assets={"tokenizer.json": dict(path="tokenizer-compat/tokenizer.json")})
    ple = dict(shards=["ngram.safetensors"])
    with pytest.raises(ValueError, match="tokenizer-mode hf"):
        launch_args(spec | dict(tokenizer_mode="auto"), {}, ple, "cuda")
    with pytest.raises(ValueError, match="requires CUDA"):
        launch_args(spec | dict(engram_disk_offload=True), {}, ple, "hip")
    with pytest.raises(ValueError, match="requires Engram disk offload"):
        launch_args(spec | dict(engram_disk_offload=False, repo_id=REPO), {}, ple, "cuda")
    assert list(launch_args(dict(assets={}), dict(model_type="qwen4_moe"), ple, "cuda")) == HF + DISK
    assert option_args(dict(max_model_len=8192, moe_backend="triton")) == (
        "--max-model-len", "8192", "--moe-backend", "triton")


@pytest.mark.parametrize("host", [
    "localhost", "LOCALHOST:5000", "dev.local", "test.LAN.", "127.0.0.1", "169.254.1.1", "10.0.1.2",
    "192.168.1.107:5000", "172.31.2.1", "[::1]:5000", "[fe80::1]", "[fd00::1]", "[::ffff:10.0.0.1]",
    "nas.home.arpa", "home.arpa:5000", "registry.LocalDomain", "ghcr.io..",
])
def test_refuse_nonpublic_card_image(host):
    from prismaquant.pact_checkpoint_catalog import _card_image

    suffix = "/org/image@sha256:" + "b"*64
    with pytest.raises(ValueError, match="public_serving_image"):
        _card_image(dict(serving_image="ghcr.io" + suffix, public_serving_image=host + suffix))


@pytest.mark.parametrize("host", ["ghcr.io", "ghcr.io.", "registry.example.com:5000", "arpa.example.org"])
def test_accept_public_card_image(host):
    from prismaquant.pact_checkpoint_catalog import _card_image

    suffix = "/org/image@sha256:" + "b"*64
    assert _card_image(dict(serving_image="ghcr.io" + suffix, public_serving_image=host + suffix)) == host + suffix


def test_resume_prunes_reused_files_after_every_check_has_read_the_plan(tmp_path):
    """Six files span two windows of four checks. The second window reads the plan after the first is resolved."""
    from prismaquant.pact_checkpoint_files import HubFiles

    events = []

    class Plan(dict):
        def __getitem__(self, name):
            events.append("read")
            return super().__getitem__(name)

        def __delitem__(self, name):
            events.append("prune")
            super().__delitem__(name)

    class Interrupted(Exception):
        pass

    hub = HubFiles.__new__(HubFiles)
    hub.repo, hub.revision = "rdtand/fixture", "c" * 40
    output, stage = tmp_path / "pull", tmp_path / "stage"
    stage.mkdir()
    data = {f"shard-{i}.bin": bytes([i]) * 3 for i in range(6)}
    records = {name: dict(bytes=len(raw), sha256=bytes_sha256hex(raw)) for name, raw in data.items()}
    with pytest.raises(Interrupted), hub.resume(dict(records), "choice", output, stage) as partial:
        for name, raw in data.items():
            (partial / name).write_bytes(b"bad" if name == "shard-5.bin" else raw)
        raise Interrupted  # an interrupted pull keeps its completed files
    files = Plan(records)
    with hub.resume(files, "choice", output, stage) as partial:
        assert files.keys() == {"shard-5.bin"} and not (partial / "shard-5.bin").exists()
        assert {p.name: p.read_bytes() for p in stage.iterdir()} == {k: v for k, v in data.items() if k != "shard-5.bin"}
        assert events.count("prune") == 5 and "read" not in events[events.index("prune"):]
        (partial / "shard-5.bin").write_bytes(data["shard-5.bin"])  # the stage step downloads the dropped file again
    assert not partial.exists()


def _flash_config():
    return dict(model_type="deepseek_v41", architectures=["DeepseekV41ForCausalLM"],
                text_config=dict(model_type="deepseek_v41_text", num_hidden_layers=40, num_nextn_predict_layers=3),
                vision_config=dict(num_hidden_layers=32))


def test_checkpoint_component_owners():
    from prismaquant.pact_campaign_roles import embedding_owner, is_embedding_weight, optional_component
    from prismaquant.pact_embedding import embedding_owners

    flash, qwen = _flash_config(), dict(model_type="qwen4_moe")
    for name in ("vision.blocks.0.attn.wo.weight", "aligner.w2.bias", "image_start", "image_end", "image_newline"):
        assert optional_component(name, flash) == "vision"
        assert optional_component(name, qwen) is optional_component(name) is None
    assert optional_component("mtp.2.norm.weight", flash) == "mtp"
    assert optional_component("layers.1.engram.embed.weight", flash) is None
    for name, group in [("model.visual.blocks.0.w", "vision"), ("model.mtp.norm.weight", "mtp")]:
        assert optional_component(name, flash) is None
        assert optional_component(name, qwen) == optional_component(name) == group
    assert embedding_owners(flash) == ("embed",)
    assert embedding_owner("embed.weight", flash) == "embed"
    assert not is_embedding_weight("layers.1.engram.embed.weight", flash)
    for owner in ("model.embed_tokens", "model.language_model.embed_tokens"):
        assert embedding_owner(owner + ".weight", qwen) == embedding_owner(owner + ".weight") == owner
        assert not is_embedding_weight(owner + ".weight", flash)
    with pytest.raises(ValueError, match="input embedding"):
        embedding_owner("embed.weight", qwen)


def test_stock_lookup_releases_only_the_declared_private_backing():
    from types import SimpleNamespace
    from prismaquant.commingling_receipt import ComminglingReceipt
    from prismaquant.pact_embedding import lookup_world_bytes, stock_lookup_owners

    scope = SimpleNamespace(operators={"stock": SimpleNamespace(rank=0, family="stock", modules=["embed", "head"])},
                            phases=["decode"], tensor_parallel=1)
    row = SimpleNamespace(rank=0, byte_count=129280 * 5120 * 2, owners=[SimpleNamespace(operator="stock", module="embed")])
    receipt = ComminglingReceipt("fixture", scope, 1, {}, (), (), (), (), "resident_tensors", (row,))
    lookup = dict(owner="embed", runtime_module="embed", shape=[129280, 5120], reference_format="BF16")
    assert stock_lookup_owners(receipt, lookup, _flash_config()) == [("stock", "embed")]
    for other in ("head", "layers.14.engram.embed"):
        with pytest.raises(ValueError, match="invalid embedding owner"):
            stock_lookup_owners(receipt, dict(lookup, runtime_module=other))
    # A TP1 x EP2 world holds one whole lookup on each rank. The priced lookup names its TP degree.
    ep_scope = SimpleNamespace(operators=scope.operators | {"rank1/stock": SimpleNamespace(
        rank=1, family="stock", modules=["embed", "head"])}, phases=["decode"], tensor_parallel=2)
    rows = tuple(SimpleNamespace(rank=r, byte_count=row.byte_count, owners=[SimpleNamespace(operator=key, module="embed")])
                 for r, key in enumerate(("stock", "rank1/stock")))
    ep_receipt = ComminglingReceipt("fixture", ep_scope, 1, {}, (), (), (), (), "resident_tensors", rows)
    assert stock_lookup_owners(ep_receipt, dict(lookup, tensor_parallel=1), _flash_config()) == [
        ("rank1/stock", "embed"), ("stock", "embed")]
    assert lookup_world_bytes(dict(lookup, tensor_parallel=1), "BF16", 2) == (row.byte_count,) * 2
    for bad in (lookup, dict(lookup, tensor_parallel=True), dict(lookup, tensor_parallel=3)):
        with pytest.raises(ValueError, match="resident bytes differ|tensor parallel"):
            stock_lookup_owners(ep_receipt, bad, _flash_config())
    row.owners.append(SimpleNamespace(operator="stock", module="head"))
    with pytest.raises(ValueError, match="shares a backing"):
        stock_lookup_owners(receipt, lookup)


def test_serve_command_and_serving_launch_cuda_graph_controls():
    from prismaquant.pact_checkpoint_catalog import merge_engine_options, serve_command, serving_env, serving_launch

    assert serving_launch({}) == ({}, True)
    assert shlex.split(serve_command("m", [])) == [
        "vllm", "serve", "m",
        "--dtype", "bfloat16", "--tensor-parallel-size", "1", "--enforce-eager",
    ]
    env, eager = serving_launch({"serving_env": {"Z_NOTE": "a b", "VLLM_USE_BREAKABLE_CUDAGRAPH": "0"}})
    assert env == {"VLLM_USE_BREAKABLE_CUDAGRAPH": "0", "Z_NOTE": "a b"} and eager is False
    cmd = serve_command("m", ["--moe-backend", "triton"], "main", env=env, enforce_eager=eager)
    assert cmd.startswith("VLLM_USE_BREAKABLE_CUDAGRAPH=0 Z_NOTE='a b' vllm serve ")
    assert "--enforce-eager" not in shlex.split(cmd)
    # Explicit enforce_eager=True keeps --enforce-eager even with VLLM_USE_BREAKABLE_CUDAGRAPH=0.
    assert serving_launch({"serving_env": {"VLLM_USE_BREAKABLE_CUDAGRAPH": "0"}, "enforce_eager": True})[1] is True
    # Unrelated env var or VLLM_USE_BREAKABLE_CUDAGRAPH=1 does NOT silently disable eager mode.
    assert serving_launch({"serving_env": {"VLLM_LOGGING_LEVEL": "WARNING"}})[1] is True
    assert serving_launch({"serving_env": {"VLLM_USE_BREAKABLE_CUDAGRAPH": "1"}})[1] is True
    # Plan enforce_eager=False or compilation_config opts out of eager; conflicts fail closed.
    assert serving_launch({}, {"enforce_eager": False}) == ({}, False)
    assert serving_launch({}, {"compilation_config": {"mode": "NONE", "cudagraph_mode": "FULL_DECODE_ONLY"}}) == ({}, False)
    assert option_args({"compilation_config": {"mode": "NONE", "cudagraph_mode": "FULL_DECODE_ONLY"}}) == (
        "--compilation-config", '{"cudagraph_mode":"FULL_DECODE_ONLY","mode":"NONE"}',
    )
    with pytest.raises(ValueError, match="differs from engine_options"):
        serving_launch({"enforce_eager": False}, {"enforce_eager": True})
    with pytest.raises(ValueError, match="conflicts with compilation_config"):
        serving_launch({"enforce_eager": True}, {"compilation_config": {"mode": "NONE"}})
    with pytest.raises(ValueError, match="conflicts with compilation_config"):
        serving_launch({}, {"enforce_eager": True, "compilation_config": {"mode": "NONE"}})
    with pytest.raises(ValueError, match="invalid compilation_config"):
        option_args({"compilation_config": {}})
    # Invalid env names/values and conflicting CLI eager flags fail closed.
    for bad_env in (None, "x", {1: "a"}, {"": "1"}, {"lower": "1"}, {"1BAD": "1"}, {"A-B": "1"},
                    {"FOO": ""}, {"FOO": 0}, {"FOO": " 0"},
                    {"FOO": "a\nb"}, {"FOO": "a\x7fb"}):
        with pytest.raises(ValueError, match="serving_env"):
            serving_env(bad_env)
    with pytest.raises(ValueError, match="serving_env"):
        serving_launch({"serving_env": None})
    for bad_eager in (None, 0, 1, "false"):
        with pytest.raises(ValueError, match="boolean"):
            serving_launch({"enforce_eager": bad_eager})
    with pytest.raises(ValueError, match="conflicts with engine args"):
        serve_command("m", ["--enforce-eager"], enforce_eager=False)
    with pytest.raises(ValueError, match="conflicts with engine args"):
        serve_command("m", ["--no-enforce-eager"], enforce_eager=True)
    comp_args = option_args({"compilation_config": {"mode": "NONE"}})
    with pytest.raises(ValueError, match="conflicts with engine args"):
        serve_command("m", comp_args)
    with pytest.raises(ValueError, match="conflicts with engine args"):
        serve_command("m", ['--compilation-config={"mode":"NONE"}'])
    comp_cmd = serve_command("m", comp_args, enforce_eager=False)
    assert "--compilation-config" in shlex.split(comp_cmd) and "--enforce-eager" not in shlex.split(comp_cmd)
    assert merge_engine_options({"moe_backend": "triton"}, {"engine_options": {"moe_backend": "triton", "enforce_eager": False}}) == {
        "moe_backend": "triton", "enforce_eager": False,
    }
    with pytest.raises(ValueError, match="differs from the plan"):
        merge_engine_options({"moe_backend": "triton"}, {"engine_options": {"moe_backend": "cutlass"}})
    with pytest.raises(ValueError, match="spec.engine_options must be an object"):
        merge_engine_options({}, {"engine_options": None})


def test_profile_loader_and_draft_settings(tmp_path):
    from prismaquant.pact_checkpoint_catalog import MTP_ENGINE_ARGS, mtp_head_error, required_engine_args
    from prismaquant.pact_checkpoint_files import validate_loader_assets

    flash = _flash_config()
    qwen = dict(model_type="qwen4_exp", architectures=["Qwen4ExpForConditionalGeneration"], vision_config={"depth": 1})
    draft = ("--speculative-config", '{"method":"mtp","num_speculative_tokens":5}')
    assert required_engine_args(flash, False, True) == ("--language-model-only", *draft)
    assert required_engine_args(flash, True, True) == draft
    assert required_engine_args(qwen, True, True) == MTP_ENGINE_ARGS
    assert required_engine_args(qwen, False) == ("--language-model-only",)
    assert mtp_head_error(flash, {"head.weight", "embed.weight"}) is None
    assert mtp_head_error(flash, {"lm_head.weight"}) is not None
    ple = dict(shards=["ngram.safetensors"])
    assert launch_args(dict(assets={}), flash, ple, "cuda") == ()
    assert launch_args(dict(assets={}), qwen, ple, "cuda") == tuple(HF + DISK)
    validate_loader_assets(tmp_path, {}, flash)
    with pytest.raises(ValueError, match="preprocessor_config.json"):
        validate_loader_assets(tmp_path, {}, qwen)
    files = {"preprocessor_config.json": {"image_processor_type": "CLIPImageProcessorPil"},
             "processor_config.json": {"processor_class": "LlavaProcessor"}}
    for name, data in files.items():
        (tmp_path / name).write_bytes(codec.encoded(data))
    with pytest.raises(ValueError, match="video_preprocessor_config.json"):
        validate_loader_assets(tmp_path, files, qwen)
    with pytest.raises(ValueError, match="no verified engine argument"):
        required_engine_args(dict(architectures=["UnknownForCausalLM"], vision_config={"depth": 1}), False)


def test_dotless_embedding_owner_maps_by_its_weight():
    """DeepSeek V4.1 ``embed.weight`` maps as the loader maps it: to ``model.embed_tokens``."""
    from types import SimpleNamespace
    from prismaquant import pact_campaign_roles as roles
    from prismaquant.commingling_receipt import ComminglingReceipt
    from prismaquant.pact_embedding import stock_lookup_owners

    names = {"embed.weight": "model.embed_tokens.weight"}
    entry = dict(architecture="DeepseekV41ForCausalLM",
                 offered_non_linear=[{"class": "VocabParallelEmbedding", "prefix_pattern": "model.embed_tokens"}])
    contract = SimpleNamespace(construction_entry=lambda _: entry, vllm_module_name=lambda _entry, name: names.get(name, name))
    assert roles.censused_embedding_owner(("DeepseekV41ForCausalLM",), "embed.weight", contract=contract) == ("embed", "model.embed_tokens")
    quantization = dict(config_groups={"g": dict(targets=["model.embed_tokens"])}, ignore=["embed"])
    with pytest.raises(ValueError, match="both declared and ignored"):
        roles.validate_serving_targets(quantization, {"model.embed_tokens": {}}, architectures=("DeepseekV41ForCausalLM",), contract=contract)
    scope = SimpleNamespace(operators={"stock": SimpleNamespace(rank=0, family="stock", modules=["model.embed_tokens"])},
                            phases=["decode"], tensor_parallel=1)
    row = SimpleNamespace(rank=0, byte_count=128 * 64 * 2, owners=[SimpleNamespace(operator="stock", module="model.embed_tokens")])
    receipt = ComminglingReceipt("fixture", scope, 1, {}, (), (), (), (), "resident_tensors", (row,))
    lookup = dict(owner="embed", runtime_module="model.embed_tokens", shape=[96, 64], reference_format="BF16")
    assert stock_lookup_owners(receipt, lookup, _flash_config()) == [("stock", "model.embed_tokens")]
    with pytest.raises(ValueError, match="invalid embedding owner"):
        stock_lookup_owners(receipt, dict(lookup, runtime_module="model.embed"), _flash_config())
