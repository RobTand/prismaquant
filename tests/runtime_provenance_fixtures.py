"""Synthetic image, configuration and runtime observations for reader tests."""
import json

import pytest

from prismaquant.digests import DIRECT_ASCII_SPACED_LAX, DIRECT_ASCII_STRICT, bytes_sha256hex


def context_payload():
    return {
        "schema": "prismaquant.measured_runtime_context.v2",
        "runtime_identity_kind": "prismaquant.runtime_provenance_relation.v1",
        "serving_context": {"platform": "sm_121", "structure": "dense",
            "residency": "resident", "runtime_image": "example.invalid/runtime@sha256:" + "a" * 64,
            "execution_mode": "eager"},
        "gpu_identity": "synthetic-gpu", "runtime_sha256": "b" * 64,
        "source_sha256": "c" * 64, "calibration_sha256": "d" * 64,
        "prompt_tokens": 512, "batch_size": 1, "tensor_parallel": 1,
        "graph_mode": "eager", "operator_routes": {"layer": {"FP8": "synthetic"}},
    }


class Evidence:
    def __init__(self, root):
        self.root = root

    def raw(self, name, raw):
        path = self.root / name
        path.write_bytes(raw)
        return {"path": str(path), "sha256": bytes_sha256hex(raw)}

    def put(self, name, value):
        return self.raw(name, DIRECT_ASCII_SPACED_LAX.encoded(value))

    def get(self, reference):
        return json.loads((self.root / reference["path"]).read_bytes())

    def replace(self, reference, value):
        reference.update(self.put(reference["path"], value))


@pytest.fixture
def relation_fixture(tmp_path):
    evidence = Evidence(tmp_path)
    context = context_payload()
    image_id = "sha256:" + "8" * 64
    manifest = evidence.put("image-manifest.json", {
        "schemaVersion": 2, "mediaType": "application/vnd.docker.distribution.manifest.v2+json",
        "config": {"digest": image_id},
    })
    image = "example.invalid/runtime@sha256:" + manifest["sha256"]
    context["serving_context"]["runtime_image"] = image
    config = evidence.put("config.json", {"runtime_image": image, "engine_args": {}, "environment": {}})
    runs = {}
    for name, scope in (("native", "native_operator"), ("engine", "full_engine")):
        execution = {"mode": "resident", "execution_mode": "eager", "tensor_parallel": 1}
        base = {
            "image": image, "execution": execution,
            "gpu": {"uuid": "synthetic-gpu", "capability": [12, 1]},
            "versions": {"torch": "synthetic"}, "arithmetic": {"tf32": False},
            "image_declaration": {"record": {
                "refused": False, "present": True, "gated": True, "pinned": image,
                "required": image, "reason": "pinned", "resolved_reference": image,
                "requested": image, "repo_digests": [image], "local_id": image_id,
                "selection": {"configuration_sha256": config["sha256"]},
            }},
            "native_libraries": {"/usr/lib/libtorch.so": "5" * 64},
        }
        raw = base
        if scope == "full_engine":
            base["native_libraries"]["/usr/lib/engine-extra.so"] = "6" * 64
            raw = {"schema": "pqx.full_engine_runtime.v1", "base": base,
                   "actual_execution": execution, "configuration_sha256": config["sha256"],
                   "execution": {"engine_args": {}, "environment": {}}}
        runs[name] = {"scope": scope, "runtime_field": None,
                      "runtime": evidence.put(name + "-runtime.json", raw)}
    relation = {
        "schema": "prismaquant.runtime_provenance_relation.v1",
        "configuration": config, "image_manifest": manifest, "runs": runs,
        "full_engine_run_id": "engine",
        "production_dependencies": [{"native_run_id": "native", "native_path": "/usr/lib/libtorch.so",
                                     "full_engine_path": "/usr/lib/libtorch.so", "sha256": "5" * 64}],
        "full_engine_extra_libraries": {"/usr/lib/engine-extra.so": {"sha256": "6" * 64,
                                                                     "scope": "full_engine"}},
    }
    context["runtime_sha256"] = DIRECT_ASCII_STRICT.sha256(relation)
    return evidence, relation, context
