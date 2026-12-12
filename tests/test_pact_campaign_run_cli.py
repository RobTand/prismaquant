"""One CPU worker. These campaign fixtures use less than 32 MiB of data."""

from hashlib import sha256
import json

import pytest

from prismaquant import pact_campaign, dag_flux_backend


def recipe(root):
    def pinned(name, doc):
        data = json.dumps(doc).encode()
        (root / name).write_bytes(data)
        return dict(path=name, sha256=sha256(data).hexdigest())

    sections = dict(plan=dict(model="/models/test", tensor_parallel=1),
                    draw=dict(fit_ids=pinned("ids", [1, 2])),
                    measurement=dict(canary="uniform", arms=dict(
                        uniform=dict(layout="uniform", pattern=[0], run_length=1))),
                    cases=dict(cases=dict(mixed=dict(objective="workload_ms"))),
                    selection=dict(controls=["uniform"]), package=dict(flagship="mixed"),
                    execution=dict(resources=dict(output_bytes=1, filesystem=str(root))))
    spec = root / "recipe.json"
    spec.write_text(json.dumps(dict(schema="prismaquant.pact_campaign.v1", **{
        name: pinned(name, doc) for name, doc in sections.items()})))
    return str(spec), str(root / "out")


def test_dry_run_closes_dependencies_without_side_effects(tmp_path, monkeypatch, capsys):
    args = recipe(tmp_path)
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    monkeypatch.setattr(dag_flux_backend, "FluxBackend", lambda *a: pytest.fail("opened backend"))
    assert pact_campaign.main(["run", *args, "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["target"] == "verify" and plan["deferred"]
    assert pact_campaign.main(["run", *args, "--until", "report", "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["targets"] == ["plan", "capture", "wire", "stage1", "canary", "stage2", "price", "solve", "report"]
    assert plan["missing"][0] == "plan"
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before
    (tmp_path / "ids").write_bytes(b"wrong")
    assert pact_campaign.main(["run", *args, "--dry-run"]) == 2
    assert "SHA-256" in capsys.readouterr().out
    assert not (tmp_path / "out").exists()
