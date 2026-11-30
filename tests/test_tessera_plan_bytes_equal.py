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
from safetensors.torch import save_file

PQ_ROOT = Path(__file__).resolve().parents[1]

# GLM-5.3 names match the exporter's construction census.
LAYERS = "model.language_model.layers"
L0, L1 = f"{LAYERS}.0", f"{LAYERS}.1"
MLP = {"gate_proj": (64, 32), "up_proj": (64, 32), "down_proj": (32, 64)}
UNITS = {
    **{f"{L0}.self_attn.{role}_proj": (32, 32) for role in "qkvo"},
    **{f"{L0}.mlp.{proj}": shape for proj, shape in MLP.items()},
    f"{L1}.self_attn.o_proj": (32, 32),
    **{f"{L1}.mlp.{proj}": shape for proj, shape in MLP.items()},
}
# Put a uniform two-expert stack past the GLM dense prefix. The router stays BF16.
L1MOE = f"{LAYERS}.10.mlp"
MOE_EXPERTS = (0, 1)
MOE_UNITS = {
    f"{L1MOE}.experts.{e}.{proj}": shape
    for e in MOE_EXPERTS
    for proj, shape in MLP.items()
}
MOE_ROUTER = f"{L1MOE}.gate"


def _repo():
    repo = os.environ.get("TESSERA_REPO")
    if not repo:
        pytest.skip("requires TESSERA_REPO to name a Tessera checkout")
    root = Path(repo).resolve()
    for needed in ("experiments/plan_from_layer_config.py",
                   "experiments/export_tessera_serving.py",
                   "src/tessera/export_serving.py"):
        if not (root / needed).is_file():
            pytest.skip(f"checkout carries no {needed} (pre-#687 pin)")
    return root


def _checkpoint(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator().manual_seed(0)
    shapes = {**UNITS, **MOE_UNITS, MOE_ROUTER: (len(MOE_EXPERTS), 32)}
    tensors = {
        unit + ".weight": torch.randn(shape, generator=generator).bfloat16()
        for unit, shape in shapes.items()
    }
    save_file(tensors, str(path / "model.safetensors"))
    (path / "config.json").write_text(json.dumps({
        "architectures": ["Glm5NextForConditionalGeneration"],
        "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 11,
        "num_experts": len(MOE_EXPERTS)}))
    return path


def _assignment(path: Path) -> Path:
    fmt = {"tessera_format": "TESSERA_E4M3_K1_R1024"}
    other = {"tessera_format": "TESSERA_E4M3_K1_R896"}
    # The GLM census excludes fused QKV (Tessera #706) and quantized o_proj.
    # Use gate/up to test fusion. Its shared rung differs between layers.
    allocation = {
        f"{L0}.mlp.gate_proj": fmt,
        f"{L0}.mlp.up_proj": fmt,
        f"{L1}.mlp.gate_proj": other,
        f"{L1}.mlp.up_proj": other,
        f"{L0}.mlp.down_proj": "BF16",
        f"{L1}.mlp.down_proj": "BF16",
        **dict.fromkeys(MOE_UNITS, fmt),
    }
    path.write_text(json.dumps(allocation, indent=2, sort_keys=True))
    return path


def _run(argv, *, cwd, env):
    result = subprocess.run(
        [sys.executable, *argv], cwd=str(cwd), env=env,
        capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def _tree_files(root: Path):
    return sorted(path.relative_to(root) for path in root.rglob("*") if path.is_file())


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
    repo = _repo()
    src = _checkpoint(tmp_path / "src")
    assignment = _assignment(tmp_path / "layer_config.json")

    old_plan = tmp_path / "plan-old.json"
    out_old = tmp_path / "exported-old"
    _run(["-c", LEGACY_EXPORT, repo / "experiments/plan_from_layer_config.py",
          repo / "experiments/export_tessera_serving.py", assignment, src,
          old_plan, out_old, PQ_ROOT], cwd=repo, env=dict(os.environ))

    # New path: PrismaQuant writes the plan; the package module exports.
    new_plan = tmp_path / "plan-new.json"
    env = dict(os.environ, PYTHONPATH=str(PQ_ROOT))
    _run(["-m", "prismaquant.tessera_plan_writer",
          str(assignment), str(src), str(new_plan), "--cover", "as-allocated"],
         cwd=PQ_ROOT, env=env)
    out_new = tmp_path / "exported-new"
    _run(["-m", "tessera.export_serving",
          str(src), str(out_new), "--plan-json", str(new_plan),
          "--device", "cpu", "--no-verify"],
         cwd=repo, env=dict(os.environ,
                            PYTHONPATH=str(repo / "src")))

    # The supported plan adds a schema declaration.
    new = json.loads(new_plan.read_text())
    assert new.pop("schema") == "tessera.serving_plan.v1"
    assert new == json.loads(old_plan.read_text())
    stack = f"{L1MOE}.experts"
    entry = new[stack]
    assert entry == {"grid": "E4M3", "q256": 1024,
                      "source_layout": "unpacked_per_expert"}, entry

    # Normalize the output path, plan path, timestamp, and schema declaration.
    def _neutral(root, plan, name):
        text = (root / name).read_text()
        text = text.replace(str(root), "<out>").replace(str(plan), "<plan>")
        text = re.sub(r'"written":\s*"[^"]*"', '"written":"<t>"', text)
        return re.sub(r'"plan_schema":\s*(?:"[^"]*"|null)',
                      '"plan_schema":"<s>"', text)
    old_files = _tree_files(out_old)
    assert old_files == _tree_files(out_new)
    for name in old_files:
        if name.name.endswith(".safetensors"):
            assert (hashlib.sha256((out_old / name).read_bytes()).digest()
                    == hashlib.sha256((out_new / name).read_bytes()).digest()), name
        if name.name.endswith(".json"):
            assert (_neutral(out_old, old_plan, name)
                    == _neutral(out_new, new_plan, name)), name
