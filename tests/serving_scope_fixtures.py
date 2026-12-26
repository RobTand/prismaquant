"""Synthetic scope, capture and execution records for CPU readers."""
import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import pytest

IMAGE = "example/runtime@sha256:" + "a" * 64
DENSE = "model.layers.0.self_attn.o_proj"
EXPERT = "model.layers.0.mlp.experts.0.down_proj"
SHARED = "model.layers.0.mlp.shared_expert.down_proj"
SERVE_PID = 4242
FAMILY = "PQ_FP8"
_TRIPLE = {"text_sha256": "a" * 64, "fit_ids_sha256": "b" * 64, "fit_tokens": 4096}
_SCALE_POLICY = "legacy_6_over_calibration_amax.v1"


def _cli_scope():
    return ["--serving-runtime-image", IMAGE, "--serving-execution-mode", "eager",
            "--serving-residency", "resident", "--serving-platform", "sm_121"]


def checkpoint_identity(model_dir):
    from prismaquant.checkpoint_identity import checkpoint_identity_from_snapshot
    from prismaquant.shipcard import snapshot_checkpoint_identity

    return checkpoint_identity_from_snapshot(snapshot_checkpoint_identity(model_dir))


def _scale():
    from prismaquant.nvfp4_activation_contract import input_global_scale_tensor

    return input_global_scale_tensor(448.0 * 6.0 / 37.5)


def _campaign_outputs(tmp_path, *, units=(DENSE, EXPERT, SHARED)):
    """Save the Hessian, its content digest and the static input scales."""
    import torch
    from safetensors.torch import save_file

    from prismaquant.hessian_capture import HESSIAN_IDENTITY, hessian_capture_sha256
    from prismaquant.nvfp4_activation_contract import INPUT_GLOBAL_SCALE_POLICY_METADATA_KEY

    cache = tmp_path / "cache"
    cache.mkdir(exist_ok=True)
    capture = cache / "hessian_capture.pt"
    scales = cache / "input_scales.safetensors"
    hessians = {name: torch.eye(4) for name in units}
    provenance = dict(_TRIPLE, hessian_role="fit")
    digest = hessian_capture_sha256(hessians, provenance)
    torch.save(dict(H=hessians, counts=dict.fromkeys(units, 4), provenance=provenance), capture)
    capture.with_suffix(".pt.provenance.json").write_text(json.dumps(
        dict(provenance, capture_sha256=digest, capture_sha256_schema=HESSIAN_IDENTITY)))
    save_file({f"{name}.input_global_scale": _scale() for name in units}, str(scales),
              metadata={INPUT_GLOBAL_SCALE_POLICY_METADATA_KEY: _SCALE_POLICY})
    return capture, scales, digest


def _stamp_rows(argv, *, fmt, capture_sha256, units=(DENSE, EXPERT, SHARED)):
    costs = Path(argv[argv.index("--costs") + 1])
    payload = pickle.loads(costs.read_bytes())
    scale = float(_scale().item())
    payload.setdefault("provenance", {})["activation_static_scales"] = {
        "policy": _SCALE_POLICY, "units": dict.fromkeys(units, scale)}
    for rows in payload["costs"].values():
        rows[fmt]["hessian_identity"] = dict(_TRIPLE, supplied=True, capture_sha256=capture_sha256)
        rows[fmt]["input_global_scale"] = scale
    costs.write_bytes(pickle.dumps(payload))


@pytest.fixture
def joined():
    """Keep declared and observed TP1 execution independent for field mutations."""
    inputs = {"execution": dict(owner_kind="single_dense", mode="resident", execution_mode="eager",
                                tensor_parallel=1, bias=False)}
    runtime = {"image": IMAGE, "execution": {"owner_kind": "single_dense", "mode": "resident",
                                             "execution_mode": "eager", "tensor_parallel": 1,
                                             "bias": False}}
    return inputs, {"runtime": runtime}


@pytest.fixture
def emitted(relation_fixture):
    """Supply the runtime records and a synthetic fixed-resource report for the readers."""
    from prismaquant.digests import DIRECT_ASCII_STRICT
    from runtime_fixed_admission_fixtures import agreeing_report

    evidence, relation, context = relation_fixture
    runtime = evidence.get(relation["runs"]["native"]["runtime"])
    engine = evidence.get(relation["runs"]["engine"]["runtime"])
    report = agreeing_report()
    identity = report["identity"]["run"]
    identity.update(configuration_sha256=relation["configuration"]["sha256"],
                    runtime_manifest_sha256=DIRECT_ASCII_STRICT.sha256(engine))
    report["partition"]["identity"] = dict(identity)
    return SimpleNamespace(root=evidence.root, evidence=evidence, relation=relation,
                           context=context, panel={"runtime": runtime},
                           report=evidence.put("report.json", report))
