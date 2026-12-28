"""Controller intake and loader policy. Each worker needs one CPU and 1 GiB. No network."""
import ast
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
import json
import os
from pathlib import Path
import re

import pytest

from prismaquant import dag_federated_protocol as wire
from prismaquant.campaign_registry import CampaignRegistry, CampaignStatus, campaign_source_weight_identity
from prismaquant.dag_federated_contracts import CampaignTrustPolicy
from prismaquant.digests import bytes_sha256hex
from prismaquant.model_profiles.registry import profile_from_config
from prismaquant.pact_campaign_io import pinned_bytes
from prismaquant.prompt_encoder import read_inert_source_py, resolve_prompt_encoder
from prismaquant.trust_policy import apply_offline_hf_env, resolve_trust_remote_code, verify_campaign_manifest_rce_safety
from prismaquant import deepseek_v41_prompt_encoding as deepseek_v41_encoding

ROOT = Path(__file__).resolve().parents[1]
PIN = "b" * 64
PUBLISHER = wire.CampaignPublisherSpec("Open Lab", "leader-1", "open-lab/Model-PQX", "MIT", "open-lab")
TREE = (
    {"path": "README.md"}, {"path": "config.json"}, {"path": "tokenizer_config.json"},
    {"path": "b.safetensors", "size": 32, "lfs": {"oid": PIN}},
    {"path": "a.safetensors", "size": 16, "lfs": {"oid": "a" * 64}},
)
SOURCE = campaign_source_weight_identity("lab/Model", TREE)
COMPUTATION = wire.ComputationIdentity(SOURCE.sha256, "pqx", PIN, "urtq-1", PIN, (2.5, 3), PIN, PIN)
FIRST = wire.ReleaseIdentity(COMPUTATION.sha256, 2.5, ("sm120",), PIN, PIN, PIN)
SECOND = replace(FIRST, target_bpp=3)
DOCS = {"config.json": b'{"model_type":"qwen4_moe"}', "tokenizer_config.json": {}}


@pytest.fixture
def registry(tmp_path):
    with closing(CampaignRegistry(tmp_path / "registry.db", publisher=PUBLISHER)) as db:
        yield db


def propose(registry, **changes):
    request = dict(repo_id="lab/Model", source_commit_sha="1" * 40, gated=False, source_public=True,
                   target_public=True, upstream_open_license="mit", redistribution_approved=True,
                   calibration_disclosure_approved=True, file_inventory=TREE, json_contents_by_path=DOCS,
                   computation=COMPUTATION, releases=[FIRST, SECOND])
    return registry.propose(**(request | changes))


def work(proposal):
    software = wire.SoftwareProvenanceRef(PIN, "https://issuer.example.org", "worker", PIN, 3, "1.0.0")
    return wire.WorkManifestV2(proposal.binding, proposal.computation, software, "layer-1-expert-3",
                               "routed_moe_encode", 32, 16, PIN)


def test_indexless_source_and_multi_budget_extensions(registry):
    assert SOURCE.weight_files == (wire.WeightFileEntry("a.safetensors", 16, "a" * 64),
                                  wire.WeightFileEntry("b.safetensors", 32, PIN))
    assert campaign_source_weight_identity("lab/Model", reversed(TREE)) == SOURCE
    first = propose(registry)
    again = propose(registry, releases=[SECOND, FIRST, FIRST])
    readme = propose(registry, file_inventory=(*TREE[1:], {"path": "README.md", "size": 50}),
                     source_commit_sha="2" * 40)
    assert first == again and first.version == readme.version == 1
    assert first.binding.source_weight_digest == readme.binding.source_weight_digest == SOURCE.sha256
    assert first.binding.source_commit_sha != readme.binding.source_commit_sha
    assert first.computation == readme.computation == COMPUTATION
    assert {r.sha256 for r in first.releases} == {FIRST.sha256, SECOND.sha256}
    assert FIRST.release_digest != SECOND.release_digest
    third = replace(FIRST, target_bpp=3.5)
    extended = propose(registry, releases=[FIRST, third])
    assert extended.computation == COMPUTATION and extended.version == 2
    assert propose(registry, releases=[third, FIRST]) == extended
    assert propose(registry, releases=[third]).version == 2
    assert propose(registry) == first


def test_publisher_approval_cannot_transfer_to_another_commit_or_work(registry, tmp_path):
    proposal = propose(registry)
    assert proposal.status == CampaignStatus.PENDING_APPROVAL and proposal.profile_id == "qwen4_exp"
    assert proposal.binding == wire.PublicCampaignBinding(proposal.campaign_id, SOURCE.sha256, "lab/Model",
        "1" * 40, "open-lab/Model-PQX", "MIT", "leader-1", "open-lab")
    manifest = work(proposal)
    with pytest.raises(PermissionError, match="approval"):
        registry.authorize_work(manifest)
    with pytest.raises(PermissionError):
        registry.mark_published(proposal.campaign_id, FIRST)
    approved = registry.approve(proposal.campaign_id, operator_id="operator")
    assert approved.status == CampaignStatus.APPROVED and approved.approved_by == "operator"
    assert propose(registry, source_commit_sha="2" * 40).status == CampaignStatus.PENDING_APPROVAL
    assert propose(registry, releases=[replace(FIRST, target_bpp=4)]).status == CampaignStatus.PENDING_APPROVAL
    registry.authorize_work(manifest)
    for wrong in (replace(manifest, binding=replace(proposal.binding, public_target_hf_repo="open-lab/other")),
                  replace(manifest, computation=replace(COMPUTATION, numeric_contract_sha256="0" * 64))):
        with pytest.raises(PermissionError):
            registry.authorize_work(wrong)
    with closing(CampaignRegistry(tmp_path / "registry.db", publisher=PUBLISHER)) as second:
        assert second.get(proposal.campaign_id) == approved
        second.revoke_leader("leader-1")
    with pytest.raises(PermissionError, match="revoked"):
        registry.authorize_work(manifest)
    with pytest.raises(PermissionError, match="revoked"):
        propose(registry)


def test_exact_publication_and_partial_budget_match(registry):
    proposal = propose(registry)
    registry.approve(proposal.campaign_id, operator_id="operator")
    published = registry.mark_published(proposal.campaign_id, FIRST)
    assert published.status == CampaignStatus.APPROVED and published.published == {FIRST.sha256}
    registry.authorize_work(work(proposal))
    assert propose(registry, releases=[FIRST], source_commit_sha="2" * 40).status == CampaignStatus.ALREADY_PUBLISHED
    for changes in (dict(platform_constraints=("sm90",)), dict(assignment_policy_sha256="1" * 64),
                    dict(serving_contract_sha256="2" * 64), dict(export_policy_sha256="3" * 64)):
        other = replace(FIRST, **changes)
        assert propose(registry, releases=[other]).status == CampaignStatus.PENDING_APPROVAL
        with pytest.raises(ValueError, match="outside"):
            registry.mark_published(proposal.campaign_id, other)
    assert registry.mark_published(proposal.campaign_id, SECOND).status == CampaignStatus.ALREADY_PUBLISHED
    with pytest.raises(PermissionError):
        registry.authorize_work(work(proposal))


@pytest.mark.parametrize("changes", [
    dict(source_public=False), dict(target_public=False), dict(gated=True), dict(gated=0),
    dict(upstream_open_license="closed"), dict(upstream_open_license="apache-2.0"),
    dict(redistribution_approved=False), dict(calibration_disclosure_approved=1),
    dict(source_commit_sha="main"), dict(file_inventory=TREE[:-1]), dict(releases=[]),
    dict(releases=[replace(FIRST, computation_digest="0" * 64)]),
    dict(json_contents_by_path={"config.json": {}}),
    dict(json_contents_by_path=DOCS | {"config.json": {"model_type": "unregistered"}}),
    dict(json_contents_by_path=DOCS | {"tokenizer_config.json": {"auto_map": {}}}),
    dict(json_contents_by_path=DOCS | {"tokenizer_config.json": b'{"nested":[{"custom_pipelines":{}}]}'}),
    dict(json_contents_by_path=DOCS | {"tokenizer_config.json": {"x": "owner/repo--module.Class"}}),
    *(dict(file_inventory=(*TREE, {"path": f"nested/file.{suffix}"}))
      for suffix in ("py", "PY", "pt", "bin", "pth", "pkl", "pickle", "joblib", "dill", "ckpt", "json")),
])
def test_intake_checks_every_commit_even_for_known_weights(registry, changes):
    propose(registry)
    with pytest.raises(ValueError):
        propose(registry, **changes)


def test_audited_proposal_requires_exact_source_bytes(registry):
    name = "encoding/encoding.py"
    source = Path(deepseek_v41_encoding.__file__).read_bytes()
    request = dict(profile_id="deepseek_v41", file_inventory=(*TREE, {"path": name}),
                   json_contents_by_path=DOCS | {"config.json": {"model_type": "deepseek_v41"}},
                   python_contents_by_path={name: source})
    proposal = propose(registry, **request)
    assert proposal.profile_id == "deepseek_v41" and proposal.status == CampaignStatus.PENDING_APPROVAL
    for changes, reason in [
        (dict(profile_id=None), "forbidden"),
        (dict(json_contents_by_path=DOCS), "profile differs"),
        (dict(python_contents_by_path={}), "inventory"),
        (dict(python_contents_by_path={name: source + b" "}), "digest"),
    ]:
        with pytest.raises(ValueError, match=reason):
            propose(registry, **(request | changes))
    for extra, reason in (
        ("inference/extra.py", "undeclared"),
        ("inference/model.py", "digest"),
        ("encoding/test_encoding.py", "digest"),
        ("inference/vision.py", "digest"),
        ("inference/image_processor.py", "digest"),
    ):
        with pytest.raises(ValueError, match=reason):
            propose(registry, **dict(request, file_inventory=(*request["file_inventory"], {"path": extra}),
                                     python_contents_by_path={name: source, extra: source}))


def test_audited_dsv41_snapshot_pins_all_nine_python_files(registry, monkeypatch):
    from prismaquant import trust_policy

    expected_ref_paths = {
        "encoding/test_encoding.py",
        "inference/model.py",
        "inference/kernel.py",
        "inference/convert.py",
        "inference/engram.py",
        "inference/generate.py",
        "inference/vision.py",
        "inference/image_processor.py",
    }
    assert set(trust_policy._DSV41_REFERENCE_PINS) == expected_ref_paths
    for relpath, digest in trust_policy._DSV41_REFERENCE_PINS.items():
        assert re.fullmatch(r"[0-9a-f]{64}", digest), relpath

    fake_bytes = {relpath: f"# inert {relpath}\n".encode() for relpath in expected_ref_paths}
    fake_pins = {relpath: bytes_sha256hex(data) for relpath, data in fake_bytes.items()}
    monkeypatch.setattr(trust_policy, "_DSV41_REFERENCE_PINS", fake_pins)

    encoder_path = "encoding/encoding.py"
    encoder_bytes = Path(deepseek_v41_encoding.__file__).read_bytes()
    all_py = {encoder_path: encoder_bytes, **fake_bytes}
    proposal = propose(
        registry,
        profile_id="deepseek_v41",
        file_inventory=(*TREE, *({"path": p} for p in sorted(all_py))),
        json_contents_by_path=DOCS | {"config.json": {"model_type": "deepseek_v41"}},
        python_contents_by_path=all_py,
    )
    assert proposal.profile_id == "deepseek_v41" and proposal.status == CampaignStatus.PENDING_APPROVAL


@pytest.mark.parametrize("suffix", ["PiCkLe", "JOBLIB", "dill"])
def test_shared_scan_refuses_pickle_formats(suffix):
    with pytest.raises(ValueError, match="pickle"):
        verify_campaign_manifest_rce_safety([f"weights.{suffix}"], {}, CampaignTrustPolicy.audited_profile("deepseek_v41"))


def test_controller_threads_share_registry(registry):
    with ThreadPoolExecutor(max_workers=2) as workers:
        first, second = workers.map(propose, [registry, registry])
    assert first == second == registry.get(first.campaign_id)


def test_license_and_profile_boundaries():
    with pytest.raises(ValueError, match="license"):
        replace(PUBLISHER, upstream_open_license="proprietary")
    with pytest.raises(ValueError, match="publisher"):
        replace(PUBLISHER, hf_namespace="different")
    assert profile_from_config({"model_type": "unknown"}).name == "default"
    with pytest.raises(ValueError, match="unregistered"):
        profile_from_config({"model_type": "unknown"}, allow_default_fallback=False)


def test_campaign_and_legacy_trust_are_separate(monkeypatch):
    key = "PQ_TRUST_REMOTE_CODE_OVERRIDE"
    monkeypatch.delenv(key, raising=False)
    assert not resolve_trust_remote_code(allow_legacy_operator_override=True)
    monkeypatch.setenv(key, "1")
    assert not resolve_trust_remote_code()
    assert resolve_trust_remote_code(allow_legacy_operator_override=True)
    for policy in (CampaignTrustPolicy.public_default(), CampaignTrustPolicy.audited_profile("deepseek_v41")):
        assert not resolve_trust_remote_code(policy, allow_legacy_operator_override=True)
    env = {"HOME": "/scratch", key: "1", "HF_HUB_OFFLINE": "0"}
    assert apply_offline_hf_env(env) == {"HOME": "/scratch", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    assert key not in env
    for variable in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.setenv(variable, "0")
    apply_offline_hf_env()
    assert os.environ["HF_HUB_OFFLINE"] == os.environ["TRANSFORMERS_OFFLINE"] == "1"
    assert not resolve_trust_remote_code(allow_legacy_operator_override=True)


def test_reviewed_encoder_pin_and_inert_identity(tmp_path, monkeypatch):
    name = "encoding/encoding.py"
    source = Path(deepseek_v41_encoding.__file__).read_bytes()
    digest = "bd194ea0bb5f65f0ceb16d9c7264edcc78e7abfee39b3722d943813626c5487f"
    assert bytes_sha256hex(source) == digest
    (tmp_path / "config.json").write_text('{"model_type":"deepseek_v41"}')
    path = tmp_path / name
    path.parent.mkdir()
    path.write_bytes(source)
    assert resolve_prompt_encoder(tmp_path).module_sha256 == digest
    assert read_inert_source_py(tmp_path, name, digest) == source
    assert pinned_bytes(tmp_path, dict(path=name, sha256=digest)) == source
    with pytest.raises(ValueError, match="inert"):
        pinned_bytes(tmp_path, dict(path=name, sha256=digest), profile_id="qwen4_exp")
    with monkeypatch.context() as patch:
        patch.syspath_prepend(str(path.parent))
        with pytest.raises(ValueError, match="import path"):
            resolve_prompt_encoder(tmp_path)
        with pytest.raises(ValueError, match="import path"):
            read_inert_source_py(tmp_path, name, digest)
    path.write_bytes(b"raise AssertionError('checkpoint code ran')")
    with pytest.raises(ValueError, match="digest"):
        resolve_prompt_encoder(tmp_path)
    with pytest.raises(ValueError, match="digest"):
        pinned_bytes(tmp_path, dict(path=name, sha256=digest))
    with pytest.raises(ValueError, match="source pin"):
        pinned_bytes(tmp_path, dict(path=name), allow_size_only=True)
    profile = json.loads((ROOT / "prismaquant/model_profiles/specs/deepseek_v41.json").read_bytes())
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="audited profile"):
        resolve_prompt_encoder(tmp_path, prompt_encoder=profile["prompt_encoder"])


_REMOTE = re.compile(r"""\btrust_remote_code\b['"]?\s*(?:=|:)\s*True\b""")
_SCRIPT = re.compile(
    r"""(?:^|[\s;&|])["']?(?:[^\s"']*/)?(?:python[\d.]*|\$\{?PYTHON\}?|source|bash|sh|exec|\.)["']?\s+"""
    r"""(?:-\S+\s+)*["']?(?P<file>[^\s"';|&]+\.py)\b|"""
    r"""(?:^|[;&|])\s*["']?(?P<direct>[^\s"';|&]+\.py)\b""", re.M)
_SPEC = {"spec_from_file_location", "module_from_spec", "exec_module"}
_DYNAMIC = _SPEC | {"exec", "eval", "SourceFileLoader", "SourcelessFileLoader", "load_module",
                    "run_path", "run_module", "get_class_from_dynamic_module", "import_module", "__import__"}
# Only these checkout tools and installed extensions load files. No path exempts a whole module.
_INTERNAL = {
    **{path: _SPEC for path in (
        "prismaquant/joint_projection_backend.py", "prismaquant/vendored/registration.py",
        "tools/bazel/build_files.py", "tools/build_platform_wheel.py", "tools/pq_profile_records.py",
        "tools/ci/bazel_artifacts.py", "tools/ci/bazel_parity.py", "tools/ci/gate_actions.py",
        "tools/ci/gate_replay.py", "tools/ci/gate_select.py", "tools/ci/graph_impact_imports.py")},
    **{path: {"run_path"} for path in (
        "prismaquant/campaign_container_spec.py", "tools/build_glm_derivative_image.py",
        "tools/pact_host_stage.py", "tools/prismaquant_runtime_snapshot.py",
        "tools/refresh_hosted_migration_pins.py", "tools/serve_fingerprint.py")},
    "prismaquant/pqx_dsv41_workers.py": {"spec_from_file_location"},
    "tools/prismaquant_source_bootstrap.py": {"run_module", "run_path"},
}
_PACKAGE_IMPORTS = {
    "prismaquant/__init__.py": {"module"},
    "prismaquant/fla_config_pin.py": {"module"},
    "prismaquant/lane_spec.py": {"spec.plugin", "family.plugin"},
    "prismaquant/model_profiles/__init__.py": {"module"},
    "prismaquant/model_profiles/structure/__init__.py": {"module"},
    "prismaquant/model_profiles/validate.py": {"modname"},
    "prismaquant/model_profiles/vllm_registry.py": {"f'vllm.model_executor.models.{module_path}'"},
    "prismaquant/serving_profiles.py": {"module_name"},
    "prismaquant/vendored/__init__.py": {"_EXPORTS[name]"},
    "prismaquant/vendored/registration.py": {"f'.{root.name}.modeling_deepseek_v41'"},
    "tools/gold_headless_peer.py": {"driver"},
}


def _internal_call(path, method, node):
    if method in _INTERNAL.get(path, ()):
        return True
    if method == "eval" and isinstance(node.func, ast.Attribute) and not node.args and not node.keywords:
        return True  # torch.nn.Module.eval()
    if method == "exec" and path == "tools/ci/bbrun.py" and node.args:
        return ast.unparse(node.args[0]) in {
            "compile(source, '<pinned-artifact-scanner>', 'exec')", "compile(argv[4], '<step-wrapper>', 'exec')",
            "compile(source, '<full-history-step>', 'exec')"}
    if method in ("import_module", "__import__") and node.args:
        arg = node.args[0]
        if isinstance(arg, ast.Constant):
            return arg.value in {
                ".pact_campaign", ".pact_campaign_reconcile", "prismaquant.shipcard", "prismaquant.model_profiles",
                "transformers", "transformers.models", "transformers.models.deepseek_v4.modeling_deepseek_v4",
                "triton", "fla.ops.utils.cache", "experiments.build_glm_tr3_teacher", "accepted.exl3_torch",
                "accepted.g3_lib", "accepted.full_vocab", "mixed_injection"}
        return method == "import_module" and ast.unparse(arg) in _PACKAGE_IMPORTS.get(path, ())
    return False


def _violations(path, text):
    relative = path.as_posix()
    if path.suffix == ".sh":
        text = text.replace("\\\n", " ")
        if _REMOTE.search(text) or "--trust-remote-code" in text:
            yield "shell enables remote code"
        for match in _SCRIPT.finditer(text):
            script = match["file"] or match["direct"]
            if script.startswith("tools/") and ".." not in Path(script).parts and (ROOT / script).is_file():
                continue
            if path.as_posix() == "prismaquant/run-pipeline.sh" and script == "$LLAMA_CPP_DIR/convert_hf_to_gguf.py":
                continue
            if relative == "scripts/lib/serve_manifest.sh" and script == "/repo/tools/prismaquant_source_bootstrap.py":
                continue
            yield f"shell executes {script}"
        return

    tree = ast.parse(text, filename=str(path))
    nodes = list(ast.walk(tree))
    aliases = {a.asname or a.name: a.name for n in nodes if isinstance(n, ast.ImportFrom) for a in n.names}

    def name(node):
        if isinstance(node, ast.Name):
            return aliases.get(node.id, node.id)
        return node.attr if isinstance(node, ast.Attribute) else ""

    def literal(node, value):
        return isinstance(node, ast.Constant) and node.value is value

    def trust_key(node):
        return isinstance(node, ast.Constant) and node.value == "trust_remote_code"

    # The standalone model walker requires both the operator switch and the environment override.
    legacy = relative == "prismaquant/model_walk.py" and (
        "trust = resolve_trust_remote_code(allow_legacy_operator_override=args.trust_remote_code)" in text)
    declarations = {n.args[0] for n in nodes if legacy and isinstance(n, ast.Call)
                    and name(n.func) == "add_argument" and n.args}
    # These callers construct the keyword dictionary before the call.
    options = {"prismaquant/build_production_cache.py": "load_kwargs",
               "prismaquant/perturbed_x_cache.py": "load_kwargs",
               "prismaquant/validate_assignments_kl.py": "tokenizer_kwargs"}.get(relative)
    disabled = options and any(isinstance(n, ast.Assign) and name(n.targets[0]) == options
                               and isinstance(n.value, ast.Dict)
                               and any(trust_key(k) and literal(v, False) for k, v in zip(n.value.keys, n.value.values))
                               for n in nodes)

    def safe_option(option):
        value = option.value
        if option.arg == "trust_remote_code":
            return (literal(value, False) or ast.unparse(value) == "resolve_trust_remote_code()"
                    or legacy and name(value) == "trust"
                    or relative == "prismaquant/model_profiles/validate.py"
                    and ast.unparse(value) == "profile.trust_remote_code"
                    or relative == "prismaquant/streaming_skeleton.py" and name(value) == "trust_remote_code"
                    and "if trust_remote_code is not False" in text)
        return option.arg is None and (
            isinstance(value, ast.Call) and name(value.func) == "remote_code_kwargs"
            or disabled and name(value) == options
            or legacy and name(value) == "load_kwargs" and '{"trust_remote_code": trust}' in text
            or relative == "prismaquant/streaming_skeleton.py" and name(value) == "auto_options"
            and 'return {"trust_remote_code": False}' in text)

    for node in nodes:
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and (
                _REMOTE.search(node.value) or "--trust-remote-code" in node.value and node not in declarations):
            yield f"{node.lineno} embedded code enables remote code"
        if isinstance(node, ast.arguments):
            args = node.posonlyargs + node.args
            positional = zip(reversed(args), reversed(node.defaults))
            for arg, default in (*positional, *zip(node.kwonlyargs, node.kw_defaults)):
                if arg.arg == "trust_remote_code" and literal(default, True):
                    yield f"{arg.lineno} parameter enables remote code"
        if isinstance(node, ast.keyword) and node.arg == "trust_remote_code" and literal(node.value, True):
            yield f"{node.lineno} keyword enables remote code"
        if isinstance(node, ast.Dict) and any(trust_key(k) and literal(v, True) for k, v in zip(node.keys, node.values)):
            yield f"{node.lineno} mapping enables remote code"
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and literal(node.value, True):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(name(t) == "trust_remote_code" or isinstance(t, ast.Subscript) and trust_key(t.slice)
                   for t in targets):
                yield f"{node.lineno} default enables remote code"
        if not isinstance(node, ast.Call):
            continue
        method = name(node.func)
        if (method in ("setdefault", "__setitem__") and len(node.args) >= 2
                and trust_key(node.args[0]) and literal(node.args[1], True)):
            yield f"{node.lineno} mapping enables remote code"
        if method in _DYNAMIC and not _internal_call(relative, method, node):
            yield f"{node.lineno} calls {method}"
        if (method in ("from_pretrained", "from_config") and isinstance(node.func, ast.Attribute)
                and (name(node.func.value).startswith(("AutoConfig", "AutoTokenizer", "AutoModel", "AutoProcessor"))
                     or relative == "tools/prepare_dsv4_wikitext_inputs.py" and name(node.func.value) == "constructor")
                and not any(map(safe_option, node.keywords))):
            yield f"{node.lineno} unguarded {method}"


def test_complete_loader_policy():
    issues = []
    scanned = set()
    for package in ("prismaquant", "tools", "scripts", "examples/launchers"):
        for path in (ROOT / package).rglob("*"):
            if path.suffix in (".py", ".sh") and path.is_file():
                relative = path.relative_to(ROOT)
                scanned.add(relative.as_posix())
                issues.extend(f"{relative} {error}" for error in _violations(relative, path.read_text()))
    assert {"prismaquant/prompt_encoder.py", "prismaquant/pact_campaign_io.py", "prismaquant/model_runtime.py",
            "tools/run_glm53_stock_harvest.sh", "tools/gold_engine_options.py", "tools/bazel/generate.sh",
            "scripts/cold_expert_atlas.py", "examples/launchers/launch-vllm-serve.sh",
            "examples/launchers/polish-frontier.sh"} <= scanned
    assert not issues, "\n".join(issues)


@pytest.mark.parametrize("path, text", [
    ("scripts/new.py", 'kw["trust_remote_code"] = True'),
    ("tools/new.py", 'kw.setdefault("trust_remote_code", True)'),
    ("prismaquant/new.py", 'argv = ["vllm", "serve", model, "--trust-remote-code"]'),
    ("examples/launchers/new.sh", 'vllm serve "$model" --trust-remote-code'),
    ("scripts/new.py", "importlib.util.spec_from_file_location(name, path).loader.exec_module(module)"),
    ("tools/new.py", "importlib.machinery.SourceFileLoader(name, path)"),
    ("tools/new.py", "importlib.import_module(checkpoint)"),
    ("tools/ci/gate_select.py", "exec(open(checkpoint).read())"),
    ("scripts/new.py", "exec(open(checkpoint).read())"),
    ("tools/new.py", "eval(checkpoint.read_text())"),
    ("scripts/new.py", "AutoTokenizer.from_pretrained(path)"),
    ("tools/new.py", "AutoConfig.from_pretrained(path)"),
    ("prismaquant/new.py", "AutoModelForCausalLM.from_pretrained(path, **unknown)"),
    ("tools/new.py", "load(x, trust_remote_code = (True))"),
    ("tools/new.py", "def load(*, trust_remote_code: bool = True): pass"),
    ("prismaquant/new.py", "{'trust_remote_code':\nTrue}"),
    ("tools/new.sh", "python3 -I \"$STAGED/encoding.py\""),
    ("prismaquant/new.sh", "/usr/bin/python3 \"$MODEL/src.py\""),
    ("tools/new.sh", "exec ${CHECKPOINT}/model.py"),
    ("tools/new.sh", "AutoConfig.from_pretrained(path, trust_remote_code=True)"),
    ("tools/new.sh", "vllm serve model --trust-remote-code"),
    ("prismaquant/prompt_encoder.py", "exec(code)"),
    ("prismaquant/pact_campaign_io.py", "importlib.util.spec_from_file_location(name, path)"),
    ("prismaquant/prompt_encoder.py", "from importlib.machinery import SourceFileLoader as L\nL(name, path)"),
    ("prismaquant/model_runtime.py", "from transformers import AutoTokenizer as Loader\nLoader.from_pretrained(path)"),
    ("prismaquant/model_runtime.py", "AutoConfig.from_pretrained(path, trust_remote_code=option)"),
    ("prismaquant/model_runtime.py", "transformers.AutoModelForCausalLM.from_pretrained(path)"),
])
def test_guard_detects_unsafe_sources(path, text):
    assert list(_violations(Path(path), text))


@pytest.mark.parametrize("options", ["trust_remote_code=False", "**remote_code_kwargs(policy)"])
def test_guard_accepts_explicit_loader_policy(options):
    assert not list(_violations(Path("scripts/new.py"), f"AutoConfig.from_pretrained(path, {options})"))
