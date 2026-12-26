"""Extracted fixtures from tests/test_pact_campaign_run_cli.py (auto-split to avoid test-to-test imports)."""

from hashlib import sha256
import json


def recipe(root, **execution):
    def pinned(name, doc):
        data = json.dumps(doc).encode()
        (root / name).write_bytes(data)
        return dict(path=name, sha256=sha256(data).hexdigest())

    (root / "model").mkdir()
    (root / "model/config.json").write_bytes(b"{}")
    sections = dict(plan=dict(model="model", tensor_parallel=1),
                    draw=dict(fit_ids=pinned("ids", [1, 2]), wire=dict(experts_per_shard=1), stage1=dict(experts_per_shard=1)),
                    measurement=dict(canary="uniform", arms=dict(
                        uniform=dict(layout="uniform", pattern=[0], run_length=1))),
                    cases=dict(cases=dict(mixed=dict(objective="workload_ms"))),
                    # Each student pins its checkpoint, so the graph has no export-stage4 rows.
                    selection=dict(stage4=dict(arms=dict(teacher=dict(kind="teacher"), uniform=dict(
                        kind="uniform", uniform_endpoint="uniform", checkpoint="c"), pact=dict(
                        kind="pact", case="mixed", point_id="p", checkpoint="c")))), package=dict(flagship="mixed"),
                    execution=dict(resources=dict(output_bytes=1, filesystem=str(root)), **execution))
    spec = root / "recipe.json"
    spec.write_text(json.dumps(dict(schema="prismaquant.pact_campaign.v1", **{
        name: pinned(name, doc) for name, doc in sections.items()})))
    return str(spec), str(root / "out")
