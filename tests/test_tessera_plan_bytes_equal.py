"""Compare legacy and supported Tessera export plans and bytes (PQ #1587)."""
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import load_file, save_file

PQ_ROOT = Path(__file__).resolve().parents[1]

# GLM-5.3 names match the exporter's construction census.
LAYERS = "model.language_model.layers"
L0, L1 = f"{LAYERS}.0", f"{LAYERS}.1"
HIDDEN = INTERMEDIATE = 128
STACK = f"{LAYERS}.10.mlp.experts"
MLP = {"gate_proj": (INTERMEDIATE, HIDDEN), "up_proj": (INTERMEDIATE, HIDDEN),
       "down_proj": (HIDDEN, INTERMEDIATE)}
# The pin attests dense gate_up_proj at [12288, 12288] and the GLM indexer at [128, 32]; the indexer is the smallest fused dense module.
QUANTIZED = {
    **{f"{layer}.self_attn.indexer.{role}": ((rows, HIDDEN), rung)
       for layer, rung in ((L0, 1024), (L1, 896))
       for role, rows in (("wk", 128), ("weights_proj", 32))},
    **{f"{STACK}.{expert}.{role}": (shape, 1024)
       for expert in range(2) for role, shape in MLP.items()},
}
BF16_DOWNS = (f"{L0}.mlp.down_proj", f"{L1}.mlp.down_proj")
MANIFEST = "tessera_serving_manifest.json"


def _inputs(root):
    path = root / "src"
    path.mkdir()
    generator = torch.Generator().manual_seed(0)
    shapes = {
        **{unit: shape for unit, (shape, _) in QUANTIZED.items()},
        **{f"{L0}.self_attn.{role}_proj": (HIDDEN, HIDDEN) for role in "qkvo"},
        f"{L1}.self_attn.o_proj": (HIDDEN, HIDDEN),
        **dict.fromkeys(BF16_DOWNS, MLP["down_proj"]),
        f"{LAYERS}.10.mlp.gate": (2, HIDDEN),
    }
    tensors = {unit + ".weight": torch.randn(shape, generator=generator).bfloat16()
               for unit, shape in shapes.items()}
    save_file(tensors, str(path / "model.safetensors"))
    (path / "config.json").write_text(json.dumps({
        "architectures": ["Glm5NextForConditionalGeneration"],
        "hidden_size": HIDDEN, "intermediate_size": INTERMEDIATE, "moe_intermediate_size": INTERMEDIATE,
        "num_hidden_layers": 11, "num_experts": 2}))
    allocation = {unit: {"tessera_format": f"TESSERA_E4M3_K1_R{rung}"}
                  for unit, (_, rung) in QUANTIZED.items()}
    allocation.update(dict.fromkeys(BF16_DOWNS, "BF16"))
    assignment = root / "layer_config.json"
    assignment.write_text(json.dumps(allocation))
    return path, assignment


def _file_hashes(root):
    return {path.relative_to(root): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob("*") if path.is_file() and path != root / MANIFEST}


def _wire_charges(output):
    from tessera.container import parse
    from tessera.fused import parse_fused

    for shard in output.glob("*.safetensors"):
        for name, tensor in load_file(shard).items():
            if name.endswith((".wire", ".wire_bytes")):
                members = parse_fused(tensor.numpy().tobytes())
                if name.endswith(".wire_bytes"):
                    assert [member.name for member in members] == ["wk", "weights_proj"], name
                for member in members:
                    unit = parse(member.blob)
                    branch = unit.manifest.branch
                    yield branch.unit_id, branch.root_q256, [8 * len(unit.plane_region), 1]


def _manifest(root, plan):
    text = (root / MANIFEST).read_text()
    record = json.loads(text)
    raw = plan.read_bytes()
    entries = json.loads(raw)
    assert record["plan_sha256"] == hashlib.sha256(raw).hexdigest()
    assert record["plan_schema"] == entries.pop("schema", None)
    assert record["plan"] == entries
    assert isinstance(record["written"], str)
    text = text.replace(str(root), "<out>").replace(str(plan), "<plan>")
    for field in ("written", "plan_schema", "plan_sha256"):
        value = re.escape(json.dumps(record[field]))
        text = re.sub(rf'("{field}":\s*){value}', r'\1null', text, count=1)
    return text


LEGACY_EXPORT = """
import runpy
import sys
from pathlib import Path

planner, exporter, assignment, source, plan, out, pq_root = sys.argv[1:]
sys.path[0] = str(Path(planner).parent)
for argv in (
    [planner, assignment, source, plan, '--cover', 'as-allocated', '--prismaquant', pq_root],
    [exporter, source, out, '--plan-json', plan, '--device', 'cpu', '--no-verify'],
):
    sys.argv = argv
    try:
        runpy.run_path(argv[0], run_name='__main__')
    except SystemExit as exc:
        if exc.code not in (None, 0):
            raise
"""


def test_the_supported_path_exports_the_same_bytes(tmp_path):
    checkout = os.environ.get("TESSERA_REPO")
    if not checkout:
        pytest.skip("requires TESSERA_REPO to name a Tessera checkout")
    repo = Path(checkout).resolve()
    assert (repo / "src/tessera/export_serving.py").is_file()
    pin = json.loads((PQ_ROOT / "prismaquant/tessera_runtime/tessera_serving_runtime_pin.json").read_text())
    contract_bytes = (repo / "src/tessera/serving/runtime_contract.json").read_bytes()
    assert hashlib.sha256(contract_bytes).hexdigest() == pin["contract_sha256"]
    if (repo / ".git").exists():
        head = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
        assert head == pin["commit"]
    base_env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    checkout_pythonpath = os.pathsep.join((str(repo / "src"), str(PQ_ROOT)))

    def run(argv, cwd=repo, pythonpath=checkout_pythonpath):
        env = dict(base_env, PYTHONPATH=pythonpath)
        result = subprocess.run([sys.executable, *argv], cwd=cwd, env=env,
                                capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr

    src, assignment = _inputs(tmp_path)
    old_plan, new_plan = tmp_path / "plan-old.json", tmp_path / "plan-new.json"
    out_old, out_new = tmp_path / "exported-old", tmp_path / "exported-new"
    run(["-c", LEGACY_EXPORT, repo / "experiments/plan_from_layer_config.py",
         repo / "experiments/export_tessera_serving.py", assignment, src, old_plan, out_old, PQ_ROOT])
    run(["-m", "prismaquant.tessera_plan_writer", assignment, src, new_plan,
         "--cover", "as-allocated"], cwd=PQ_ROOT, pythonpath=str(PQ_ROOT))
    run(["-m", "tessera.export_serving", src, out_new, "--plan-json", new_plan,
         "--device", "cpu", "--no-verify"])

    # The supported plan adds a schema declaration.
    new = json.loads(new_plan.read_text())
    assert new.pop("schema") == "tessera.serving_plan.v1"
    assert new == json.loads(old_plan.read_text())
    assert new[STACK] == {"grid": "E4M3", "q256": 1024, "source_layout": "unpacked_per_expert"}
    prices = json.loads(new_plan.with_suffix(".json.provenance.json").read_text())["units"]
    assert {row["qname"]: (row["q256"], row["rows"], row["columns"]) for row in prices} == {
        name: (rung, *shape) for name, (shape, rung) in QUANTIZED.items()}
    assert sorted(_wire_charges(out_new)) == sorted(
        (row["tensor"], row["q256"], row["prismaquant_charged_bits_exact"]) for row in prices)
    assert _manifest(out_old, old_plan) == _manifest(out_new, new_plan)
    assert _file_hashes(out_old) == _file_hashes(out_new)
