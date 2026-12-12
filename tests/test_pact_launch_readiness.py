"""Check PACT launch instructions against frozen model bytes and an offline Hub."""

import json
import shlex

import pytest

from prismaquant.activation_operators import FP8_T2, NVFP4_T2
from prismaquant.pact_checkpoint_catalog import INDEX, MANIFEST, SENSITIVITY, SERVING, main, verify_revision_trees
from prismaquant.pact_platform_tiers import tier_admits_format
from prismaquant.shipcard import compute_model_sha, read_weight_content_manifest
from tests.test_pact_checkpoint_catalog import FORMATS, _json, _make_campaign, _open, _package
from tools import publish_artifact

REPO = "rdtand/qwen-launch"
DISK = ["--engram-config", '{"disk_offload":true}']
HF = ["--tokenizer-mode", "hf"]


@pytest.fixture
def package(tmp_path, monkeypatch):
    spec = _make_campaign(tmp_path, monkeypatch, tied=True)
    for name in ("tokenizer.json", "tokenizer_config.json"):
        path = tmp_path / "tokenizer-compat" / name
        path.parent.mkdir(exist_ok=True)
        (tmp_path / name).rename(path)
        spec["assets"][name]["path"] = f"tokenizer-compat/{name}"
    return _package(tmp_path, spec | {"repo_id": REPO})


def test_each_model_revision_passes_publisher_structure_before_evidence(package):
    plan = verify_revision_trees(package, spec=package.parent / "hf.json")
    assert "shipcard.json" not in plan["catalog"]
    for name in plan.keys() - {"catalog"}:
        root = package / name
        assert publish_artifact._publication_license_problem(root, REPO) is None
        assert publish_artifact._canonical_shipcard_problem(root, root / "shipcard.json") is None
        card, missing = publish_artifact.check_shipcard(root, root / "shipcard.json")
        assert card and card["model_sha"] == compute_model_sha(root) and missing
        assert read_weight_content_manifest(root)["files"] == {
            k: v for k, v in plan[name].items() if k.endswith(".safetensors")}
        readme = (root / "README.md").read_text()
        for tool in ("PrismaQuant", "Tessera"):
            assert f"Made with {tool} by Robert Tand - https://github.com/RobTand/{tool.lower()}" in readme
        launch = next(line for line in readme.splitlines() if line.startswith("TESSERA_SERVE_MODE="))
        assert shlex.split(launch) == [
            "TESSERA_SERVE_MODE=resident", "vllm", "serve", REPO, "--revision", name,
            "--dtype", "bfloat16", "--tensor-parallel-size", "1", "--enforce-eager", *HF, *DISK]
        assert _json(root / MANIFEST)["required_engine_args"] == HF + DISK
        assert "UMA" in readme and "4 B" in readme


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
    assert _json(dest / MANIFEST)["required_engine_args"] == HF + DISK + [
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


def test_cli_distinguishes_sources(capsys):
    main(["--help"])
    text = capsys.readouterr().out
    assert "LOCAL_PACKAGE_ROOT" in text and "--hub REPO_ID" in text


def test_hub_pins_one_commit_and_announces_only_selected_bytes(package, monkeypatch, capsys):
    from io import StringIO
    from types import SimpleNamespace
    import huggingface_hub as hub

    root, dest = package / "catalog", package.parent / "output with spaces"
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
            path = dest.parent / local_dir / name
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
    main([*args, "sm_121", "--output", str(dest), "--acknowledge-engine-args"])
    output = json.loads(capsys.readouterr().out)
    assert output["catalog_commit"] == commit and calls[:3] == [INDEX, SENSITIVITY, SERVING]
    assert "UMA" in output["ple_guidance"]
    assert shlex.split(output["serve_command"])[3] == str(dest)
    selected = set(output["shards"]) | _open(package).table["assets"].keys()
    assert set(calls[3:]) == selected - {cached}
    assert (dest / cached).samefile(root / cached)
    assert all((dest / name).read_bytes() == (root / name).read_bytes() for name in selected)
    assert not (dest / ".cache").exists()
    assert output["download_bytes"] == sum((root / name).stat().st_size for name in selected - {cached})
    assert json.loads(log.getvalue().splitlines()[-1]) == dict(
        phase="checkpoint", download_bytes=output["download_bytes"],
        additional_disk_bytes=sum(p.stat().st_size for p in dest.iterdir()))
    corrupt = dest.parent / cached
    corrupt.write_bytes(b"x" * (root / cached).stat().st_size)
    monkeypatch.setattr(hub, "try_to_load_from_cache",
                        lambda repo, name, **kw: str(corrupt) if name == cached else None)
    with pytest.raises(SystemExit, match="2"):
        main([*args, "sm_121", "--output", str(dest.parent / "bad"), "--acknowledge-engine-args"])
    assert "file identity differs" in log.getvalue() and not (dest.parent / "bad").exists()


def test_text_only_flagship_requires_exact_declared_arguments(tmp_path, monkeypatch, capsys):
    spec = _make_campaign(tmp_path, monkeypatch, tied=True)
    spec.update(flagship="blackwell-min", flagship_engine_args=["--language-model-only"])
    root = _package(tmp_path, spec)
    assert _json(root / "main" / MANIFEST)["required_engine_args"] == ["--language-model-only"]
    assert not (root / "main/vision-00001.safetensors").exists()
    with pytest.raises(SystemExit, match="2"):
        _package(tmp_path, spec | {"flagship_engine_args": ["--trust-remote-code"]}, "unsafe")
    assert "flagship engine arguments differ" in capsys.readouterr().err
