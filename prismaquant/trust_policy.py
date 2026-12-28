"""Remote code policy for model loaders and staged campaign jobs."""
from collections.abc import Mapping
import json
import os

from .contract_checks import Contract
from .dag_federated_contracts import (
    CampaignTrustPolicy, required_offline_env, scan_repo_manifest_for_rce_risks as _scan,
    verify_inert_source_py_bytes,
)

_check = Contract(prefix="campaign trust: ")

# Inert reference files from deepseek-ai/DeepSeek-V4.1-Flash at 8108c1f477ea07125394e8be834696f6f9b13cfe.
_DSV41_REFERENCE_PINS = {
    "encoding/test_encoding.py": "df2ac146c17a2fcab17143a3fa7b756a4b272f3b6eb9f6d92ca2a4d9252c2058",
    "inference/model.py": "e5decd76fe70fd56ef2f10124d245c6f64fb6a0003cc9068a1d3182a168b8d2d",
    "inference/kernel.py": "1236c3507019ed176f5dba5e04bcea58867cf654818c6cf138ed4845398c2455",
    "inference/convert.py": "035028340479145594a81d6084a8424e57363adf83c0d5983914783d95614d76",
    "inference/engram.py": "11f35ecbead8150c35aa002b3d180ef290b05a25afe883a11884f94d476d3897",
    "inference/generate.py": "6ebc1484a2d5506255d1111687b7f1c27a3ff8434319d074be4dc1ece3088a80",
    "inference/vision.py": "5d49edc196a4ef22384abe76d35a40098cbe1e74b586c8f66a2edff4f076b26c",
    "inference/image_processor.py": "a7879f4e2459d35f23f6aa61d6eaa8d287e8a7c501bfe304864237b18ed2efe6",
}


def verify_campaign_manifest_rce_safety(file_inventory, json_contents_by_path, policy, *,
                                        python_contents_by_path: Mapping[str, bytes] | None = None):
    """Check every source file against installed pins. Never accept a digest from the proposal."""
    def paths():
        for entry in file_inventory:
            name = entry.get("path") if isinstance(entry, Mapping) else entry
            if isinstance(name, str) and name.lower().endswith((".pickle", ".joblib", ".dill")):
                _check.fail(f"pickle weights are forbidden in {name}")
            yield name

    inert = _scan(paths(), json_contents_by_path, policy)
    sources = {} if python_contents_by_path is None else _check.mapping(python_contents_by_path, where="Python sources")
    _check.require(set(inert) == sources.keys(), "Python inventory and supplied bytes differ")
    if inert:
        from .model_structure_metadata import checkpoint_structure_document, vendored_prompt_encoder_pin

        config = json_contents_by_path.get("config.json")
        if isinstance(config, (str, bytes)):
            config = json.loads(config)
        _check.mapping(config, where="config.json")
        text = _check.mapping(config.get("text_config") or config, where="text_config")
        profile = checkpoint_structure_document(config, text)
        _check.require(profile and profile["id"] == policy.profile_id == "deepseek_v41",
                       "audited profile differs from config.json")
        pin = vendored_prompt_encoder_pin(profile)
        pins = dict(_DSV41_REFERENCE_PINS)
        pins[pin.upstream_relpath] = pin.upstream_sha256
        for name in inert:
            _check.require(name in pins, f"undeclared Python source {name}")
            verify_inert_source_py_bytes(policy, sources[name], expected_sha256=pins[name], source_on_import_path=False)
    return inert


def resolve_trust_remote_code(policy: CampaignTrustPolicy | None = None, *,
                              allow_legacy_operator_override: bool = False) -> bool:
    if policy is not None:
        return policy.allow_trust_remote_code
    return (allow_legacy_operator_override is True
            and os.environ.get("PQ_TRUST_REMOTE_CODE_OVERRIDE") == "1")


def apply_offline_hf_env(env: dict[str, str] | None = None) -> dict[str, str]:
    """Set the child environment, or the current job environment before HF imports."""
    target = os.environ if env is None else env
    target.pop("PQ_TRUST_REMOTE_CODE_OVERRIDE", None)
    target.update(required_offline_env())
    return dict(target)
