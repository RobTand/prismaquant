"""Check PACT launch instructions against frozen model bytes and an offline Hub."""

import json
from pathlib import Path
import shlex
from shutil import copytree

import pytest
import torch
from safetensors.torch import save
from tessera.fused_frame import pack_fused
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from prismaquant import shipcard

from prismaquant.activation_operators import FP8_T2, NVFP4_T2
from prismaquant.digests import DIRECT_ASCII_STRICT as codec, bytes_sha256hex
from prismaquant.model_profiles import profile_from_config
from prismaquant.pact_campaign_io import write
from prismaquant.pact_campaign_package import _publish_revisions
from prismaquant.pact_checkpoint_catalog import (
    EDITIONS, INDEX, INDEX_SCHEMA, MANIFEST, SCHEMA, SENSITIVITY, SENSITIVITY_SCHEMA, SERVING,
    CheckpointCatalog, launch_args, main, option_args, verify_revision_trees,
)
from prismaquant.pact_checkpoint_files import frame_module_identity
from prismaquant.pact_platform_tiers import tier_admits_format
from prismaquant.shipcard import compute_model_sha, read_weight_content_manifest
from tools import publish_artifact

FORMATS = ("TESSERA_E2M1_K2_R896", "TESSERA_E4M3_K1_R1024", "TESSERA_BF16_K1_R1024")
REPO = "rdtand/qwen-launch"
DISK = ["--engram-config", '{"disk_offload":true}']
HF = ["--tokenizer-mode", "hf"]
HISTOGRAM = dict(schema=shipcard.ROUTE_HISTOGRAM_SCHEMA, units_total=1,
                 route_status_counts={"unattested": 1}, activation_contracts={"bf16_unquantized": 1})


def _open(package):
    root = package / "catalog"
    return CheckpointCatalog((root / INDEX).read_bytes(), (root / SENSITIVITY).read_bytes())


@pytest.fixture
def package(tmp_path):
    """One dense frame, tied embeddings and two optional heads. No solver or network."""
    output = tmp_path / "package"
    root = output / "catalog"
    config = dict(model_type="llava", architectures=["Qwen4MoeForConditionalGeneration"],
                  vision_config=dict(model_type="clip_vision_model"),
                  text_config=dict(tie_word_embeddings=True, mtp_num_hidden_layers=1))
    module = "model.language_model.layers.0.self_attn.o_proj"
    runtime = profile_from_config(config).to_vllm_internal_name(module)
    ple = "model.language_model.layers.0.ple.ngram_embedding.shard_0.weight"
    shards, rows, components, identities, residency = {}, {}, {}, {}, {}

    def put(name, data):
        ref = write(root, name, data)
        (root / name).chmod(0o444)
        return dict(bytes=len(data), sha256=ref["sha256"])

    for key, name in (("base", "model.language_model.embed_tokens.weight"), ("ple", ple),
                      ("vision", "model.visual.proj.weight"), ("mtp", "mtp.proj.weight")):
        filename = ("ngram" if key == "ple" else key) + "-00001.safetensors"
        tensor = torch.zeros((16, 2) if key == "base" else (2,), dtype=torch.bfloat16)
        shards[filename] = put(filename, save({name: tensor}))
        size = tensor.nbytes
        identities[name] = ["BF16", list(tensor.shape), bytes_sha256hex(bytes(size))]
        rows[filename] = dict(tensors=[name], modules={}, groups={}, payload_bytes=size, passthrough_bytes=size)
        component = components[key] = dict(shards=[filename], params=tensor.numel(), resident_bytes=0 if key == "ple" else size)
        if key in ("vision", "mtp"):
            component["resident_receipt_sha256"] = codec.sha256(key)
            residency[key] = dict(bytes=size, sha256=codec.sha256(key))
    components["mtp"]["refusal"] = None
    components["base"]["params"] += 256**2
    fixed = dict(tensors=identities, bytes={k: r["payload_bytes"] for r in rows.values() for k in r["tensors"]},
                 ple_weight_map={ple: "ngram-00001.safetensors"})
    from tests.pact_shared_fixtures import shared_unit
    blob = shared_unit(FORMATS[2])[0]
    wire = pack_fused([("o_proj", 256, blob)])
    size = len(wire)
    filename, tensor = "body.safetensors", module + ".wire_bytes"
    shards[filename] = put(filename, save({tensor: torch.tensor(list(wire), dtype=torch.uint8)}))
    roles = [dict(tensor=module + ".weight", role="o_proj", rows=256, cols=256, q256=1024,
                  cached_blob_sha256=bytes_sha256hex(blob))]
    frame = dict(family="TESSERA_BF16", structure="dense", q256=1024, roles=roles, wire_bytes=size,
                 container_bytes=size, resident_bytes_resident_mode=size)
    scheme = dict(family="TESSERA_BF16", structure="dense", grid="BF16", body="WINDOW", plane="CHANNEL",
                  q256=1024, rows=256, columns=256, roles=[["o_proj", 256]], wire_bytes=size)
    group = dict(format="TESSERA", targets=[module], scheme=scheme)
    rows[filename] = dict(tensors=[tensor], payload_bytes=size, passthrough_bytes=0, runtime_module=runtime,
                          modules={module: frame}, groups={module: group})
    frames = {filename: dict(frame_module_identity(module, runtime), roles_sha256=codec.sha256(roles), operative_scales=None)}
    backings = [[[], 64], [[filename], size]]
    tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "Hello": 1}, unk_token="[UNK]"))
    assets = {name: put(name, data) for name, data in {
        "tokenizer.json": tokenizer.to_str().encode(),
        "tokenizer_config.json": b'{"tokenizer_class":"TokenizersBackend"}',
        "chat_template.jinja": b"{{ messages[0].content }}",
        "preprocessor_config.json": b'{"image_processor_type":"CLIPImageProcessorPil"}',
        "processor_config.json": b'{"processor_class":"LlavaProcessor"}',
    }.items()}
    table = dict(schema=SENSITIVITY_SCHEMA, shards=shards, components=components, assets=assets,
                 blocks={module: [[0, sorted(shards).index(filename), size, size, 0]]}, formats=[FORMATS[2]],
                 mixed_formats={}, fixed_formats={}, choice_width=1, loss_scale=1, quantizable_params=256**2,
                 total_unique_params=256**2 + 38, frontiers={e: [[64 + size, 0, "AA=="]] for e in EDITIONS})
    spec = dict(repo_id=REPO, assets={"tokenizer.json": dict(path="tokenizer-compat/tokenizer.json")})
    common = launch_args(spec, config, components["ple"], "cuda")
    recipe = dict(schema=f"{SCHEMA}.serving.v1", config=config, config_sha256=codec.sha256(config),
                  common_engine_args=common, optional_residency=residency, shards=rows, fixed_source=fixed,
                  block_owners={module: [module, runtime]}, fixed_blocks={}, resident_backings=backings,
                  quantization=dict(format="mixed-precision"), manifest=dict(git={}, source={}, serving_gate={},
                  requires_lanes=[], pricing_backend="cuda", routed_moe=dict(modules=[]), fp4_attested={}, per_rank=False))
    put(SERVING, codec.encoded(recipe))
    put(SENSITIVITY, codec.encoded(table))
    index = dict(schema=INDEX_SCHEMA, flagship="blackwell-min-vl", catalog_revision="catalog", repo_id=REPO,
                 text_only_engine_args=["--language-model-only"], common_engine_args=common, tiers={},
                 optional_residency_sha256=codec.sha256(residency), serving_sha256=codec.sha256(recipe),
                 sensitivity_sha256=codec.sha256(table), priced_frames_sha256=codec.sha256(frames),
                 fixed_source_sha256=codec.sha256(fixed), resident_backings_sha256=codec.sha256(backings),
                 serving_image="192.168.1.107:5000/image@sha256:" + "a"*64, base_model="org/base",
                 public_serving_image="ghcr.io/org/image@sha256:" + "a"*64,
                 weight_content_schema=shipcard.WEIGHT_CONTENT_MANIFEST_SCHEMA)
    catalog = CheckpointCatalog(codec.encoded(index), codec.encoded(table))
    for name, vision in (("blackwell-min", False), ("blackwell-min-vl", True)):
        choice = catalog.select(30 * 10**9, "blackwell", vision=vision)
        index["tiers"][name] = dict(catalog.describe(choice), native_revision=catalog.native_revision(name, vision, False))
    put(INDEX, codec.encoded(index))
    _publish_revisions(output, root, _open(output), recipe, {"main": choice, "blackwell-min-vl": choice},
                       (), tmp_path, {}, shipcard)
    return output


def test_each_model_revision_passes_publisher_structure_before_evidence(package):
    from PIL import Image
    from transformers import AutoProcessor

    plan = verify_revision_trees(package)
    assert "shipcard.json" not in plan["catalog"]
    processor = AutoProcessor.from_pretrained(package / "main", local_files_only=True, trust_remote_code=False)
    assert processor.tokenizer.encode("Hello") == [1]
    pixels = processor.image_processor(images=Image.new("RGB", (2, 2)))["pixel_values"]
    assert pixels[0].shape == (3, 224, 224)
    for name in plan.keys() - {"catalog"}:
        root = package / name
        assert publish_artifact._publication_license_problem(root, REPO) is None
        assert publish_artifact._canonical_shipcard_problem(root, root / "shipcard.json") is None
        card, missing = publish_artifact.check_shipcard(root, root / "shipcard.json")
        assert card and card["model_sha"] == compute_model_sha(root) and missing
        assert all(problem.endswith(": UNFILLED") for problem in missing), missing
        assert card["build"]["route_histogram"] == HISTOGRAM
        assert read_weight_content_manifest(root)["files"] == {
            k: v for k, v in plan[name].items() if k.endswith(".safetensors")}
        readme = (root / "README.md").read_text()
        for tool in ("PrismaQuant", "Tessera"):
            assert f"Made with {tool} by Robert Tand - https://github.com/RobTand/{tool.lower()}" in readme
        launch = next(line for line in readme.splitlines() if line.startswith("TESSERA_SERVE_MODE="))
        assert shlex.split(launch) == [
            "TESSERA_SERVE_MODE=resident", "vllm", "serve", REPO, "--revision", name,
            "--dtype", "bfloat16", "--tensor-parallel-size", "1", "--enforce-eager", *HF, *DISK]
        assert json.loads((root / MANIFEST).read_bytes())["required_engine_args"] == HF + DISK
        assert "ghcr.io/org/image@" in readme and "192.168" not in readme
        for value in ("base_model:", "library_name: vllm", "pipeline_tag:", "tags:", "nvcc", "ninja",
                      "C++", "curl", "/v1/chat/completions", 'pip install "tessera-quant[serve]'):
            assert value in readme
        assert "UMA" in readme and "4 B" in readme
    (package / "main" / "extra").touch()
    with pytest.raises(ValueError, match="file roster differs in revision main"):
        verify_revision_trees(package)


def test_flagship_and_local_choices_keep_distinct_flags_and_ple_costs(package):
    catalog = _open(package)
    assert catalog.index["tiers"]["blackwell-min-vl"]["required_engine_args"] == HF + DISK
    assert catalog.index["tiers"]["blackwell-min"]["native_revision"] is None
    choice = catalog.select(30 * 10**9, "gb10", mtp=True)
    info = catalog.describe(choice)
    assert info["ple_storage_bytes"] == (package / "catalog/ngram-00001.safetensors").stat().st_size
    assert info["ple_host_bytes"] == 4
    assert info["resident_bytes"] == choice.resident_bytes
    dest = package.parent / "local"
    catalog.materialize(choice, (package / "catalog").joinpath, dest, acknowledge_engine_args=True)
    assert json.loads((dest / MANIFEST).read_bytes())["required_engine_args"] == HF + DISK + [
        "--language-model-only", "--speculative-config", '{"method":"mtp","num_speculative_tokens":1}']


@pytest.mark.parametrize("target,fmt,operator", [
    ("sm_89", FORMATS[1], FP8_T2), ("sm_120", FORMATS[0], NVFP4_T2),
    ("sm_120", FORMATS[1], FP8_T2), ("sm_100", FORMATS[0], NVFP4_T2),
])
def test_device_admission_keeps_the_activation_operator(target, fmt, operator):
    assert not tier_admits_format(target, fmt + "@" + operator)
    assert tier_admits_format("sm_121", fmt + "@" + operator)
    assert tier_admits_format("gfx1201", FORMATS[1] + "@" + FP8_T2)
    assert not tier_admits_format("gfx1201", FORMATS[0] + "@" + NVFP4_T2)


def test_selection_identifies_the_failing_operator_and_module(package):
    catalog = _open(package)
    table = catalog.table | {"formats": [FORMATS[1] + "@" + FP8_T2]}
    index = catalog.index | {"sensitivity_sha256": codec.sha256(table)}
    catalog = CheckpointCatalog(codec.encoded(index), codec.encoded(table))
    with pytest.raises(ValueError, match=rf"self_attn.o_proj: sm_89 .*{FP8_T2} .*sm_121.*No verified revision"):
        catalog.select(30 * 10**9, "sm_89", vision=True)
    with pytest.raises(ValueError, match="gfx1201: Engram disk offload requires CUDA.*priced for CUDA"):
        catalog.select(30 * 10**9, "gfx1201")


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


@pytest.mark.parametrize("relative", ["./checkpoint", "alias/output with spaces"])
def test_hub_pins_one_commit_and_announces_only_selected_bytes(package, monkeypatch, capsys, relative):
    from io import StringIO
    from types import SimpleNamespace
    import huggingface_hub as hub

    monkeypatch.chdir(package.parent)
    Path("alias").symlink_to(package.parent, target_is_directory=True)
    root, dest = package / "catalog", Path(relative)
    commit = "b" * 40
    cached = "ngram-00001.safetensors"
    calls = []
    log = StringIO()
    monkeypatch.setattr("sys.stderr", log)

    def cached_path(repo, name, *, revision):
        assert (repo, revision) == (REPO, commit)
        return str(root / name) if name == cached else None

    class Offline:
        def model_info(self, repo, *, revision, files_metadata):
            assert (repo, revision, files_metadata) == (REPO, "catalog", True)
            return SimpleNamespace(sha=commit, siblings=[
                SimpleNamespace(rfilename=p.relative_to(root).as_posix(), size=p.stat().st_size)
                for p in root.rglob("*") if p.is_file()])

        def hf_hub_download(self, repo, name, *, revision, local_dir=None):
            assert (repo, revision) == (REPO, commit)
            calls.append(name)
            if local_dir is None:
                assert name in (INDEX, SENSITIVITY, SERVING)
                return str(root / name)
            assert '"phase":"checkpoint"' in log.getvalue()
            path = Path(local_dir) / name
            path.write_bytes((root / name).read_bytes())
            return str(path)

    monkeypatch.setattr(hub, "HfApi", Offline)
    monkeypatch.setattr(hub, "try_to_load_from_cache", cached_path)
    args = ["--hub", REPO, "select", "--budget", "30", "--platform"]
    with pytest.raises(SystemExit, match="2"):
        main([*args, "sm_89", "--output", str(dest), "--acknowledge-engine-args"])
    assert calls == [INDEX, SENSITIVITY] and not dest.exists()
    assert "sm_89" in log.getvalue() and "No verified revision" in log.getvalue()
    calls.clear()
    capsys.readouterr()
    main([*args, "sm_121", "--output", relative, "--acknowledge-engine-args"])
    output = json.loads(capsys.readouterr().out)
    assert output["catalog_commit"] == commit and calls[:3] == [INDEX, SENSITIVITY, SERVING]
    assert "UMA" in output["ple_guidance"]
    assert shlex.split(output["serve_command"])[3] == str(dest.resolve())
    selected = set(output["shards"]) | _open(package).table["assets"].keys()
    assert set(calls[3:]) == selected - {cached}
    assert (dest / cached).samefile(root / cached)
    assert all((dest / name).read_bytes() == (root / name).read_bytes() for name in selected)
    assert not (dest / ".cache").exists()
    assert output["download_bytes"] == sum((root / name).stat().st_size for name in selected - {cached})
    new_bytes = sum(p.stat().st_size for p in dest.iterdir() if p.name != cached)
    assert output["additional_disk_bytes"] == new_bytes
    assert json.loads(log.getvalue().splitlines()[-1]) == dict(
        phase="checkpoint", download_bytes=output["download_bytes"],
        additional_disk_bytes=new_bytes)
    corrupt = dest.parent / cached
    corrupt.write_bytes(b"x" * (root / cached).stat().st_size)
    monkeypatch.setattr(hub, "try_to_load_from_cache",
                        lambda repo, name, **kw: str(corrupt) if name == cached else None)
    with pytest.raises(SystemExit, match="2"):
        main([*args, "sm_121", "--output", str(dest.parent / "bad"), "--acknowledge-engine-args"])
    assert "file identity differs" in log.getvalue() and not (dest.parent / "bad").exists()


def test_text_only_flagship_requires_exact_declared_arguments(package):
    catalog = _open(package)
    name = "blackwell-min"
    index = catalog.index
    index.update(flagship=name, flagship_engine_args=HF + DISK + ["--language-model-only"])
    index["tiers"][name]["native_revision"] = name
    text = CheckpointCatalog(codec.encoded(index), codec.encoded(catalog.table))
    choice = text.select(30 * 10**9, "blackwell")
    assert "vision-00001.safetensors" not in choice.shards
    assert list(choice.required_engine_args) == index["flagship_engine_args"]
    index["flagship_engine_args"] = ["--trust-remote-code"]
    with pytest.raises(ValueError, match="flagship engine arguments differ"):
        CheckpointCatalog(codec.encoded(index), codec.encoded(catalog.table))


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


@pytest.mark.parametrize("field", ["repo_id", "common_engine_args"])
def test_hub_requires_published_launch_metadata(package, monkeypatch, capsys, field):
    root = package / "catalog"
    index = _open(package).index
    del index[field]
    if field == "common_engine_args":
        for tier in index["tiers"].values():
            tier["required_engine_args"] = tier["required_engine_args"][4:]

    class Offline:
        revision = "c" * 40

        def __call__(self, name):
            return changed if name == INDEX else root / name

    changed = package.parent / "index.json"
    changed.write_bytes(codec.encoded(index))
    monkeypatch.setattr("prismaquant.pact_checkpoint_files.HubFiles", lambda repo, report: Offline())
    with pytest.raises(SystemExit, match="2"):
        main(["--hub", REPO, "diff", "blackwell-min", "blackwell-min-vl"])
    assert field in capsys.readouterr().err


def test_published_index_requires_a_canonical_repository(package):
    catalog = _open(package)
    with pytest.raises(ValueError, match="repo_id"):
        CheckpointCatalog(codec.encoded(catalog.index | dict(repo_id="other/model")), codec.encoded(catalog.table))


def _filled_card(root, monkeypatch):
    # Substitute only the device measurements. Real verification checks each slot and its artifact identity.
    class Measurement:
        @staticmethod
        def replay(record, **kwargs):
            return [] if record["passed"] else ["failed measurement"]

    card = shipcard.load_shipcard(root / "shipcard.json")
    assert card["build"]["route_histogram"] == HISTOGRAM
    required = shipcard.required_slots(card, model_dir=root)
    monkeypatch.setattr(shipcard, "ship_slot_registry", lambda: dict.fromkeys(required, Measurement))
    slots = card["slots"]
    for key in required:
        slots[key] = dict(slot=key, model_sha=card["model_sha"], passed=True)
    evidence = b'{"fixture":"offline"}'
    digest = bytes_sha256hex(evidence)
    slots["route.census"]["census_evidence_sha256"] = digest
    return card, digest, evidence


@pytest.mark.parametrize("damage", [
    None, "schema", "created", "model_dir", "reserved_file_bytes", "model_sha", "research_only",
    "forced_unverified", "missing slot", "unfilled", "tampered slot", "bad digest",
])
def test_pinned_shipcard_intake(package, monkeypatch, damage):
    card, digest, evidence = _filled_card(package / "main", monkeypatch)
    slots = card["slots"]
    write(package.parent, shipcard.route_census_evidence_name(digest), evidence)
    if damage == "research_only":
        card["build"]["research_only"] = True
    elif damage == "missing slot":
        del slots["native_export.eager"]
    elif damage == "unfilled":
        slots["native_export.eager"] = None
    elif damage == "tampered slot":
        slots["native_export.eager"]["model_sha"] = "0" * 64
    elif damage and damage != "bad digest":
        card[damage] = {"reserved_file_bytes": True, "model_sha": "0" * 64, "forced_unverified": True}.get(damage, " ")
    pin = write(package.parent, "pinned.json", codec.encoded(card))
    if damage == "bad digest":
        pin["sha256"] = "0" * 64
    output = package.parent / "second"
    source = copytree(package / "catalog", output / "catalog")
    catalog = _open(output)
    recipe = json.loads((source / SERVING).read_bytes())
    choice = catalog.select(30 * 10**9, "blackwell", vision=True)
    choices = {"main": choice, "blackwell-min-vl": choice}

    def publish():
        _publish_revisions(output, source, catalog, recipe, choices, (), package.parent, {"main": pin}, shipcard)

    if damage:
        with pytest.raises(ValueError, match="shipcard|SHA-256 mismatch"):
            publish()
        assert not (output / "upload-plan.json").exists()
    else:
        publish()
        plan = verify_revision_trees(output, shipcard=shipcard)
        assert plan["main"]["shipcard.json"]["sha256"] == pin["sha256"]
        assert plan["main"][shipcard.route_census_evidence_name(digest)]["sha256"] == digest
        assert publish_artifact.check_shipcard(output / "main", output / "main/shipcard.json") == (card, [])


@pytest.mark.parametrize("damage", ["schema", "model_sha", "research_only", "slots", "route.census"])
def test_frozen_tree_rejects_repinned_card_damage(package, damage):
    path = package / "main/shipcard.json"
    card = shipcard.load_shipcard(path)
    if damage == "research_only":
        card["build"]["research_only"] = True
    elif damage == "route.census":
        card["slots"][damage] = "invalid"
    else:
        card[damage] = "0" * 64
    raw = codec.encoded(card)
    path.write_bytes(raw)
    receipt = package / "upload-plan.json"
    plan = json.loads(receipt.read_bytes())
    plan["revisions"]["main"]["shipcard.json"] = dict(bytes=len(raw), sha256=bytes_sha256hex(raw))
    receipt.write_bytes(codec.encoded(plan))
    with pytest.raises(ValueError, match="shipcard"):
        verify_revision_trees(package, **({"shipcard": shipcard} if damage == "model_sha" else {}))


def test_selector_checks_pin_before_reading_a_catalog(tmp_path, monkeypatch, capsys):
    from prismaquant import pact_checkpoint_catalog as selector
    from prismaquant.tessera_serving_pin_core import load_tessera_serving_runtime_pin, tessera_install_command

    def missing():
        raise ModuleNotFoundError("tessera")

    for contract in (missing, lambda: (b"wrong", {})):
        monkeypatch.setattr(selector, "platform_contract", contract)
        with pytest.raises(SystemExit, match="2"):
            main([str(tmp_path), "select", "--budget", "24", "--edition", "fp8"])
        error = capsys.readouterr().err
        assert "Traceback" not in error and load_tessera_serving_runtime_pin().commit in error and tessera_install_command() in error


@pytest.mark.parametrize("mode,cap", [("kv", 17), ("balanced", 19.25), ("max", 21.5)])
def test_card_windows_and_native_selection(package, capsys, mode, cap):
    main([str(package), "select", "--card", "24", "--mode", mode, "--vision", "--edition", "blackwell"])
    result = json.loads(capsys.readouterr().out)
    assert result["budget_bytes"] == cap * 10**9
    assert result["kv_headroom_bytes"] == 24 * 10**9 - result["resident_bytes"]
    assert result["device_check"] == "none" and "sm_121" in result["attested_platforms"]
    assert result["tier"] == result["native_revision"] == "blackwell-min-vl"
    assert shlex.split(result["serve_command"])[1:6] == ["vllm", "serve", REPO, "--revision", result["tier"]]


def test_apple_transport_and_cli_refusals(package, capsys):
    args = [str(package), "select", "--budget", "24", "--platform", "M5"]
    dest = package.parent / "apple"
    for extra in ([], ["--output", str(dest), "--acknowledge-engine-args"]):
        main(args + extra)
        result = json.loads(capsys.readouterr().out)
        assert result["serve_command"] is None and "metal_pull" in result["message"]
        assert "vllm serve" not in str(result)
    with pytest.raises(SystemExit, match="2"):
        main([*args, "--output", str(package.parent / "other")])
    error = capsys.readouterr().err
    assert "--acknowledge-engine-args" in error and shlex.join(DISK) in error
    with pytest.raises(SystemExit, match="2"):
        main([str(package), "diff", "bad-name", "main"])
    assert "unknown name" in capsys.readouterr().err


def test_verify_counts_missing_evidence_and_excludes_only_snapshot_directories(package, capsys):
    stale = package / ".prismaquant-publish-snapshot-stale"
    stale.mkdir()
    main([str(package), "verify"])
    missing = sum(len(shipcard.unfilled_slots(shipcard.load_shipcard(p), model_dir=p.parent))
                  for p in package.glob("*/shipcard.json"))
    assert missing > 0 and f"{missing} unfilled" in capsys.readouterr().out
    stale.rmdir()
    stale.touch()
    with pytest.raises(ValueError, match="revision roster"):
        verify_revision_trees(package)


def test_package_refuses_unfilled_cards_and_standalone_catalog(package, capsys):
    assert publish_artifact.main(["--package", str(package), "--dry-run"]) == 1
    assert "UNFILLED" in capsys.readouterr().err
    assert publish_artifact.main(["--package", str(package), "--force-unverified", "--dry-run"]) == 2
    assert publish_artifact.main([str(package / "catalog"), "--revision", "catalog", "--repo-id", REPO, "--dry-run"]) == 2
    assert "canonical shipcard" in capsys.readouterr().err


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


def test_frozen_replay_reads_the_shipcard_checkpoint_from_the_frozen_tree(package):
    frozen = package.parent / "frozen"

    def freeze(root, files):
        copytree(root, frozen / root.name)
        if root.name != "catalog":  # the live tree changes after its freeze: a new inode, so no other tree changes
            (root / "config.json").unlink()
            (root / "config.json").write_bytes(b"{}")
        return frozen / root.name, files, None  # The copied tree contains only regular files.

    assert verify_revision_trees(package, shipcard=shipcard, freeze_revision=freeze).keys() >= {"main", "catalog"}
    with pytest.raises(ValueError, match="file identity differs"):
        verify_revision_trees(package, shipcard=shipcard)  # the live trees did change


@pytest.mark.parametrize("damage", [None, "main", "catalog", "conflict"])
def test_package_publishes_frozen_tiers_main_then_catalog(package, monkeypatch, capsys, damage):
    from dataclasses import replace
    from tests.publish_hub_fixtures import _FakeHubState, _install_fake_hub
    import os

    order = ("blackwell-min-vl", "main", "catalog")
    state = _FakeHubState(remote={}, revisions=order, conflict=damage == "conflict")
    _install_fake_hub(monkeypatch, state)
    receipt = package / "upload-plan.json"
    plan = json.loads(receipt.read_bytes())
    for name in order[:-1]:
        if name == damage:
            continue
        root = package / name
        card, digest, evidence = _filled_card(root, monkeypatch)
        for key, raw in (("shipcard.json", codec.encoded(card)), (shipcard.route_census_evidence_name(digest), evidence)):
            (root / key).write_bytes(raw)
            plan["revisions"][name][key] = dict(bytes=len(raw), sha256=bytes_sha256hex(raw))
    if damage == "catalog":
        plan["revisions"]["catalog"][SERVING]["sha256"] = "0"*64
    receipt.write_bytes(codec.encoded(plan))
    args = ["--package", str(package)]
    if damage in ("main", "catalog"):
        assert publish_artifact.main(args) == 1
        assert ("UNFILLED" if damage == "main" else "upload plan") in capsys.readouterr().err
        assert not state.events and not state.branches
        return
    shard = package / "catalog/body.safetensors"
    scan, scans, assets = publish_artifact._scan_file, [], list(package.glob("*/tokenizer.json"))

    def track(fd, size):
        data = scan(fd, size)
        if os.path.samestat(shard.stat(), os.fstat(fd)):
            scans.append(fd)
            return replace(data, content=None)  # Exercise held descriptors with a small frame.
        if any(os.path.samestat(asset.stat(), os.fstat(fd)) for asset in assets):
            return replace(data, content=None)  # A loader asset above the inline size is a held descriptor too.
        return data

    freeze, entries = publish_artifact._freeze_artifact, []

    def capture(*args, **kwargs):
        snapshot = freeze(*args, **kwargs)
        entries.extend(e for e in snapshot.entries if e.relative_path == shard.name)
        return snapshot

    monkeypatch.setattr(publish_artifact, "_scan_file", track)
    monkeypatch.setattr(publish_artifact, "_freeze_artifact", capture)
    assert publish_artifact.main(args + ["--dry-run"]) == 0
    out = capsys.readouterr().out
    assert " -> ".join(order) in out and "create missing branches" in out
    assert not state.events and not state.branches and len(scans) == 1
    assert len(entries) == 3 and sum(e.owns_fd for e in entries) == 1 and all(e.fd is None for e in entries)
    assert not list(package.glob(".prismaquant-publish-snapshot-*")) and len(assets) == 3
    assets.clear()  # The offline Hub takes a held descriptor only as LFS.
    expected = {key: (package / "catalog" / key).read_bytes() for key in plan["revisions"]["catalog"]}
    state.mutate_after_freeze = lambda: (package / "catalog" / SERVING).unlink()
    assert publish_artifact.main(args) == int(damage == "conflict")
    if damage:
        assert state.branches == [order[0]] and len(state.create_calls) == 1
    else:
        assert state.branches == [order[0], "catalog"]
        assert tuple(call["revision"] for call in state.create_calls) == order
        assert state.remote == expected and "shipcard.json" not in state.remote
        assert state.uploaded_lfs[shard.name] == expected[shard.name]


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


def test_resume_pull_verifies_completed_files_and_drops_corruption(package, monkeypatch, capsys):
    from types import SimpleNamespace
    import huggingface_hub as hub

    root, dest = package / "catalog", package.parent / "pull"
    calls = []

    class Offline:
        def model_info(self, *args, **kwargs):
            return SimpleNamespace(sha="c"*40, siblings=[
                SimpleNamespace(rfilename=p.relative_to(root).as_posix(), size=p.stat().st_size)
                for p in root.rglob("*") if p.is_file()])

        def hf_hub_download(self, repo, name, *, revision, local_dir=None):
            if local_dir is None:
                return str(root / name)
            calls.append(name)
            if name == "ngram-00001.safetensors" and calls.count(name) == 1:
                raise OSError("offline")
            target = Path(local_dir) / name
            target.write_bytes((root / name).read_bytes())
            return target

    monkeypatch.setattr(hub, "HfApi", Offline)
    monkeypatch.setattr(hub, "try_to_load_from_cache", lambda *a, **kw: None)
    args = ["--hub", REPO, "select", "--budget", "30", "--edition", "blackwell", "--output", str(dest),
            "--acknowledge-engine-args"]
    with pytest.raises(SystemExit, match="2"):
        main(args)
    assert not dest.exists() and "offline" in capsys.readouterr().err
    partial, = dest.parent.glob(".pull.prismaquant-pull-*")
    bad = partial / "tokenizer.json"
    size = bad.stat().st_size
    bad.unlink()
    bad.write_bytes(b"x"*size)
    main(args)
    assert calls.count("tokenizer.json") == 2 and calls.count("chat_template.jinja") == 1
    assert (dest / "tokenizer.json").read_bytes() == (root / "tokenizer.json").read_bytes()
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

    # Default stays eager with TESSERA_SERVE_MODE=resident only.
    assert serving_launch({}) == ({}, True)
    assert shlex.split(serve_command("m", [])) == [
        "TESSERA_SERVE_MODE=resident", "vllm", "serve", "m",
        "--dtype", "bfloat16", "--tensor-parallel-size", "1", "--enforce-eager",
    ]
    # CUDA-graph-safe env drops --enforce-eager and emits sorted quoted env vars after TESSERA_SERVE_MODE.
    env, eager = serving_launch({"serving_env": {"Z_NOTE": "a b", "VLLM_USE_BREAKABLE_CUDAGRAPH": "0"}})
    assert env == {"VLLM_USE_BREAKABLE_CUDAGRAPH": "0", "Z_NOTE": "a b"} and eager is False
    cmd = serve_command("m", ["--moe-backend", "triton"], "main", env=env, enforce_eager=eager)
    assert cmd.startswith("TESSERA_SERVE_MODE=resident VLLM_USE_BREAKABLE_CUDAGRAPH=0 Z_NOTE='a b' vllm serve ")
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
                    {"TESSERA_SERVE_MODE": "resident"}, {"FOO": ""}, {"FOO": 0}, {"FOO": " 0"},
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


def test_memory_receipts_and_readme_rendering(package, tmp_path, capsys):
    from prismaquant.pact_checkpoint_catalog import apply_peak_memory, load_memory_receipts, parse_memory_receipt

    root = package / "catalog"
    base_catalog = _open(package)
    flagship = base_catalog.index["flagship"]
    vl_choice = base_catalog.select(30 * 10**9, "blackwell", vision=True)
    text_choice = base_catalog.select(30 * 10**9, "blackwell", vision=False)
    choices = {flagship: vl_choice, "blackwell-min": text_choice}

    # Unmeasured PLE README keeps the exact existing string.
    assert "Peak RAM and GPU memory are unmeasured." in base_catalog.revision_metadata("main", vl_choice)["README.md"].decode()

    # Hero Bench shape (allocated + reserved GPU bytes, no host RAM) pinned via "main" -> flagship.
    hero = dict(
        schema="prismaquant.qwen4_v89.hero_benchmark.v1", verdict="pass", fallback_dispatches=0,
        vision=True, mtp=False, enforce_eager=False, resident_model_bytes=vl_choice.resident_bytes,
        peak_torch_allocated_bytes=26422753280, peak_torch_reserved_bytes=28798091264,
    )
    hero_pin = write(tmp_path, "hero.json", codec.encoded(hero))
    loaded = load_memory_receipts({"memory_receipts": {"main": hero_pin}}, tmp_path, choices, flagship=flagship, eager=False)
    assert loaded == {flagship: dict(
        receipt_sha256=hero_pin["sha256"], enforce_eager=False,
        peak_gpu_bytes=26422753280, peak_gpu_reserved_bytes=28798091264,
    )}
    # Attach to catalog index alongside serving_env + enforce_eager=False; non-flagship stays unmeasured.
    index = json.loads((root / INDEX).read_bytes())
    index["serving_env"] = {"VLLM_USE_BREAKABLE_CUDAGRAPH": "0"}
    index["enforce_eager"] = False
    index["memory_receipts"] = loaded
    apply_peak_memory(index["tiers"][flagship], loaded[flagship])
    cat = CheckpointCatalog(codec.encoded(index), (root / SENSITIVITY).read_bytes())
    main_md = cat.revision_metadata("main", vl_choice)["README.md"].decode()
    assert "TESSERA_SERVE_MODE=resident VLLM_USE_BREAKABLE_CUDAGRAPH=0 vllm serve " in main_md
    assert "--enforce-eager" not in main_md
    assert ("Measured peak memory: GPU 26422753280 B (24.608 GiB) allocated; "
            "GPU 28798091264 B (26.820 GiB) reserved. Peak host RAM is unmeasured.") in main_md
    assert "Peak RAM and GPU memory are unmeasured." not in main_md
    # describe() validates exact choice & shard identity before attaching tier measurements.
    assert cat.describe(vl_choice, tier=flagship)["peak_gpu_bytes"] == 26422753280
    assert cat.describe(text_choice, tier=flagship)["peak_gpu_bytes"] is None
    assert cat.describe(vl_choice._replace(shards=text_choice.shards), tier=flagship)["peak_gpu_bytes"] is None
    # Non-flagship tier and mismatched choice do not inherit flagship's peak memory.
    text_md = cat.revision_metadata("blackwell-min", text_choice)["README.md"].decode()
    assert "Peak RAM and GPU memory are unmeasured." in text_md
    mtp_choice = cat.select(30 * 10**9, "blackwell", mtp=True)
    assert "Peak RAM and GPU memory are unmeasured." in cat.revision_metadata("main", mtp_choice)["README.md"].decode()
    # Flipping enforce_eager to True without a matching eager receipt fails closed in __init__.
    with pytest.raises(ValueError, match="enforce_eager differs"):
        CheckpointCatalog(codec.encoded(dict(index, enforce_eager=True)), (root / SENSITIVITY).read_bytes())
    # Explicit enforce_eager=True with VLLM_USE_BREAKABLE_CUDAGRAPH=0 and matching eager receipt round-trips as eager=True.
    eager_rec = dict(loaded[flagship], enforce_eager=True)
    eager_index = dict(index, enforce_eager=True, memory_receipts={flagship: eager_rec})
    eager_cat = CheckpointCatalog(codec.encoded(eager_index), (root / SENSITIVITY).read_bytes())
    assert eager_cat.enforce_eager is True
    assert "--enforce-eager" in eager_cat.revision_metadata("main", vl_choice)["README.md"].decode()
    # Tampering a receipt's peak_gpu_bytes below tier resident_bytes fails closed in __init__.
    low_rec = dict(loaded[flagship], peak_gpu_bytes=vl_choice.resident_bytes - 1)
    low_idx = json.loads(codec.encoded(index))
    low_idx["memory_receipts"] = {flagship: low_rec}
    apply_peak_memory(low_idx["tiers"][flagship], low_rec)
    with pytest.raises(ValueError, match="below tier resident bytes"):
        CheckpointCatalog(codec.encoded(low_idx), (root / SENSITIVITY).read_bytes())

    # Discrete GPU + host RAM, UMA-only, host-only, and sub-1-MiB consistent GiB formatting.
    identity = dict(passed=True, vision=True, mtp=False, enforce_eager=True,
                    live_resident_bytes=vl_choice.resident_bytes)
    small_host = 4096
    for extra_fields, expected_text, forbid in (
        (dict(peak_gpu_bytes=2 << 30, peak_host_bytes=4 << 30),
         f"Measured peak memory: GPU {2 << 30} B (2.000 GiB); host RAM {4 << 30} B (4.000 GiB).", "unmeasured"),
        (dict(peak_uma_bytes=3 << 30),
         f"Measured peak memory: UMA {3 << 30} B (3.000 GiB).", "unmeasured"),
        (dict(peak_ram_bytes=4 << 30),
         f"Measured peak memory: host RAM {4 << 30} B (4.000 GiB). Peak GPU memory is unmeasured.", None),
        (dict(peak_host_bytes=small_host),
         f"Measured peak memory: host RAM {small_host} B (0.000 GiB). Peak GPU memory is unmeasured.", None),
    ):
        rec = parse_memory_receipt(identity | extra_fields, vl_choice, eager=True, where="r", sha256="a" * 64)
        idx = json.loads((root / INDEX).read_bytes())
        idx["memory_receipts"] = {flagship: rec}
        apply_peak_memory(idx["tiers"][flagship], rec)
        c = CheckpointCatalog(codec.encoded(idx), (root / SENSITIVITY).read_bytes())
        md = c.revision_metadata("main", vl_choice)["README.md"].decode()
        assert expected_text in md
        if forbid:
            assert forbid not in md

    # Genuine empty-PLE catalog: silent when unmeasured, emits measured peak memory when pinned.
    no_ple_table = json.loads((root / SENSITIVITY).read_bytes())
    ple_names = sorted(no_ple_table["shards"])
    ple_shard, = no_ple_table["components"]["ple"]["shards"]
    no_ple_table["total_unique_params"] -= no_ple_table["components"]["ple"]["params"]
    no_ple_table["components"]["ple"] = dict(shards=[], resident_bytes=0, params=0)
    del no_ple_table["shards"][ple_shard]
    new_names = sorted(no_ple_table["shards"])
    remap = {old_i: new_names.index(n) for old_i, n in enumerate(ple_names) if n in new_names}
    for menu in no_ple_table["blocks"].values():
        for entry in menu:
            entry[1] = remap[entry[1]]
    no_ple_raw = codec.encoded(no_ple_table)
    no_ple_idx = json.loads((root / INDEX).read_bytes())
    no_ple_idx["sensitivity_sha256"] = bytes_sha256hex(no_ple_raw)
    no_ple_idx["common_engine_args"] = list(HF)
    for t in no_ple_idx["tiers"].values():
        t["required_engine_args"] = list(HF) + ([] if t["vision"] else ["--language-model-only"])
    no_ple_cat = CheckpointCatalog(codec.encoded(no_ple_idx), no_ple_raw)
    no_ple_choice = no_ple_cat.select(30 * 10**9, "blackwell", vision=True)
    assert no_ple_cat.describe(no_ple_choice)["ple_storage_bytes"] == 0
    unmeasured_no_ple = no_ple_cat.revision_metadata("main", no_ple_choice)["README.md"].decode()
    assert "PLE n-gram" not in unmeasured_no_ple and "unmeasured" not in unmeasured_no_ple and "Measured peak memory" not in unmeasured_no_ple
    rec_uma = parse_memory_receipt(identity | dict(peak_uma_bytes=3 << 30), no_ple_choice, eager=True, where="u", sha256="b" * 64)
    no_ple_idx["memory_receipts"] = {flagship: rec_uma}
    apply_peak_memory(no_ple_idx["tiers"][flagship], rec_uma)
    measured_no_ple = CheckpointCatalog(codec.encoded(no_ple_idx), no_ple_raw).revision_metadata("main", no_ple_choice)["README.md"].decode()
    assert "PLE n-gram" not in measured_no_ple
    assert f"Measured peak memory: UMA {3 << 30} B (3.000 GiB)." in measured_no_ple

    # CLI select populates measured peak_* and CUDA-graph serve_command on the updated package.
    pkg2 = copytree(package, tmp_path / "pkg2")
    (pkg2 / "catalog" / INDEX).unlink()
    (pkg2 / "catalog" / INDEX).write_bytes(codec.encoded(index))
    main([str(pkg2), "select", "--card", "24", "--vision", "--edition", "blackwell"])
    selected = json.loads(capsys.readouterr().out)
    assert selected["peak_gpu_bytes"] == 26422753280 and selected["peak_gpu_reserved_bytes"] == 28798091264
    assert selected["peak_host_bytes"] is None and selected["peak_uma_bytes"] is None
    assert "VLLM_USE_BREAKABLE_CUDAGRAPH=0" in selected["serve_command"]
    assert "--enforce-eager" not in selected["serve_command"]

    # Tampered tier peak_gpu_bytes or unknown tier fails closed in CheckpointCatalog.__init__.
    bad_idx = json.loads(codec.encoded(index))
    bad_idx["tiers"][flagship]["peak_gpu_bytes"] = vl_choice.resident_bytes + 1
    with pytest.raises(ValueError, match="peak memory differs"):
        CheckpointCatalog(codec.encoded(bad_idx), (root / SENSITIVITY).read_bytes())
    unpinned_idx = json.loads((root / INDEX).read_bytes())
    unpinned_idx["tiers"][flagship]["peak_gpu_bytes"] = 12345
    with pytest.raises(ValueError, match="peak memory differs"):
        CheckpointCatalog(codec.encoded(unpinned_idx), (root / SENSITIVITY).read_bytes())
    unknown_idx = json.loads(codec.encoded(index))
    unknown_idx["memory_receipts"]["no-such-tier"] = loaded[flagship]
    with pytest.raises(ValueError, match="unknown catalog tier"):
        CheckpointCatalog(codec.encoded(unknown_idx), (root / SENSITIVITY).read_bytes())
    no_mode_idx = json.loads(codec.encoded(index))
    del no_mode_idx["memory_receipts"][flagship]["enforce_eager"]
    with pytest.raises(ValueError, match="enforce_eager must be a boolean"):
        CheckpointCatalog(codec.encoded(no_mode_idx), (root / SENSITIVITY).read_bytes())

    # Receipt validation refusals (including missing success/identity evidence).
    for bad_row in (
        dict(peak_gpu_bytes=2 << 30),
        {k: v for k, v in hero.items() if k != "verdict"},
        {k: v for k, v in hero.items() if k != "vision"},
        {k: v for k, v in hero.items() if k != "mtp"},
        {k: v for k, v in hero.items() if k != "enforce_eager"},
        {k: v for k, v in hero.items() if k != "resident_model_bytes"},
        dict(hero, verdict="fail"), dict(hero, passed=False), dict(hero, fallback_dispatches=1),
        dict(hero, resident_delta_bytes=16), dict(hero, resident_delta_bytes=-16),
        dict(hero, resident_model_bytes=vl_choice.resident_bytes + 1),
        dict(hero, live_resident_bytes=vl_choice.resident_bytes - 1),
        dict(hero, vision=False), dict(hero, mtp=True), dict(hero, enforce_eager=True),
        {k: v for k, v in hero.items() if not k.startswith("peak_")},
        dict(hero, peak_gpu_bytes=vl_choice.resident_bytes + 1),
        dict(hero, peak_torch_allocated_bytes=vl_choice.resident_bytes - 1),
        dict(hero, peak_torch_reserved_bytes=hero["peak_torch_allocated_bytes"] - 1),
        dict(hero, peak_host_bytes=10, peak_ram_bytes=20),
        dict(identity, enforce_eager=False, peak_gpu_bytes=True),
        dict(identity, enforce_eager=False, peak_gpu_bytes=0),
    ):
        with pytest.raises(ValueError):
            parse_memory_receipt(bad_row, vl_choice, eager=False, where="bad", sha256="a" * 64)
    with pytest.raises(ValueError, match="duplicate memory receipt"):
        load_memory_receipts({"memory_receipts": {"main": hero_pin, flagship: hero_pin}},
                             tmp_path, choices, flagship=flagship, eager=False)
    with pytest.raises(ValueError, match="unknown catalog tier"):
        load_memory_receipts({"memory_receipts": {"missing-tier": hero_pin}},
                             tmp_path, choices, flagship=flagship, eager=False)
    with pytest.raises(ValueError, match="sha256"):
        load_memory_receipts({"memory_receipts": {"main": {"path": "hero.json"}}},
                             tmp_path, choices, flagship=flagship, eager=False)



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


def test_catalog_binds_draft_tokens_to_serving_config(package):
    root = package / "catalog"
    recipe = json.loads((root / SERVING).read_bytes())
    recipe.update(config=_flash_config(), config_sha256=codec.sha256(_flash_config()))
    index = dict(_open(package).index, serving_sha256=codec.sha256(recipe), mtp_speculative_tokens=5)
    catalog = CheckpointCatalog(codec.encoded(index), (root / SENSITIVITY).read_bytes())
    catalog._serving_recipe(codec.encoded(recipe))
    choice = catalog.select(30 * 10**9, "gb10", mtp=True)
    assert choice.required_engine_args[-1] == '{"method":"mtp","num_speculative_tokens":5}'
    assert b'"num_speculative_tokens":5' in catalog.revision_metadata("main", choice)["README.md"]
    del index["mtp_speculative_tokens"]
    with pytest.raises(ValueError, match="engine arguments differ"):
        CheckpointCatalog(codec.encoded(index), (root / SENSITIVITY).read_bytes())._serving_recipe(codec.encoded(recipe))


def test_dotless_embedding_owner_maps_by_its_weight(monkeypatch):
    """DeepSeek V4.1 ``embed.weight`` maps as the loader maps it: to ``model.embed_tokens``."""
    from types import SimpleNamespace
    from prismaquant import pact_campaign_roles as roles
    from prismaquant.commingling_receipt import ComminglingReceipt
    from prismaquant.pact_embedding import stock_lookup_owners

    names = {"embed.weight": "model.embed_tokens.weight"}
    entry = dict(architecture="DeepseekV41ForCausalLM",
                 offered_non_linear=[{"class": "VocabParallelEmbedding", "prefix_pattern": "model.embed_tokens"}])
    monkeypatch.setattr(roles, "_serving_contract_mapper", lambda architectures, contract: (
        entry, lambda _entry, name: names.get(name, name)))
    assert roles.censused_embedding_owner(("DeepseekV41ForCausalLM",), "embed.weight") == ("embed", "model.embed_tokens")
    quantization = dict(config_groups={"g": dict(targets=["model.embed_tokens"])}, ignore=["embed"])
    with pytest.raises(ValueError, match="both declared and ignored"):
        roles.validate_serving_targets(quantization, {"model.embed_tokens": {}}, architectures=("DeepseekV41ForCausalLM",))
    scope = SimpleNamespace(operators={"stock": SimpleNamespace(rank=0, family="stock", modules=["model.embed_tokens"])},
                            phases=["decode"], tensor_parallel=1)
    row = SimpleNamespace(rank=0, byte_count=128 * 64 * 2, owners=[SimpleNamespace(operator="stock", module="model.embed_tokens")])
    receipt = ComminglingReceipt("fixture", scope, 1, {}, (), (), (), (), "resident_tensors", (row,))
    lookup = dict(owner="embed", runtime_module="model.embed_tokens", shape=[96, 64], reference_format="BF16")
    assert stock_lookup_owners(receipt, lookup, _flash_config()) == [("stock", "model.embed_tokens")]
    with pytest.raises(ValueError, match="invalid embedding owner"):
        stock_lookup_owners(receipt, dict(lookup, runtime_module="model.embed"), _flash_config())
