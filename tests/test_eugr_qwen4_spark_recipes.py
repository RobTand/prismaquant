"""The eugr/spark-vllm-docker Qwen4 recipes obey the runner schema and the catalog launch contract (#6337)."""
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from prismaquant.pact_checkpoint_catalog import (
    DISK_ENGINE_ARGS, HF_ENGINE_ARGS, MTP_ENGINE_ARGS, TEXT_ENGINE_ARGS, engine_options, option_args, serve_command,
)
from prismaquant.tessera_serving_runtime_pin import load_tessera_serving_runtime_pin

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "examples/spark-vllm-docker"
MOD = KIT / "mods/tessera-qwen4"
REPO = "rdtand/Qwen4-35B-A3B-PrismaQuant-Universal"
IMAGE = "ghcr.io/robtand/tessera-vllm-qwen4@sha256:bb9a79c4709c1d2aed234b486b17175bac662764ac40e210b53794b63532259d"
PLAN = json.loads((ROOT / "configs/pact/qwen4-35b-a3b.json").read_text())
COMMON = HF_ENGINE_ARGS + DISK_ENGINE_ARGS + option_args(engine_options(PLAN["engine_options"]))
# Mode: (container, mods, pull_image). Variant: (served model, head arguments, --setup download).
# The vllm-node image has native Qwen4 support, so the mod recipes list no `mods/qwen4`.
MODES = {"mod": ("vllm-node", ["mods/tessera-qwen4"], False), "image": (IMAGE, [], True)}
VARIANTS = {"": (REPO, TEXT_ENGINE_ARGS, REPO), "-vision": ("/checkpoint", MTP_ENGINE_ARGS, None)}
REQUIRED = ("name", "recipe_version", "container", "command")
OPTIONAL = dict(description=str, model=str, mods=list, defaults=dict, env=dict, solo_only=bool, pull_image=bool)
LOCKED = ("--tokenizer-mode hf", "--load-format safetensors", "--safetensors-load-strategy lazy",
          "--dtype bfloat16", "--enforce-eager", "--engram-config")

MAPPER = "model_executor/models/qwen3_5.py"
GDN = "model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py"
REGISTRY = "model_executor/models/registry.py"
SOURCES = {
    REGISTRY: """\
    "Qwen4ExpForConditionalGeneration": (
        "vllm.models.qwen4_exp",
        "Qwen4ExpForConditionalGeneration",
    ),
    "Qwen4MoeForConditionalGeneration": (
        "vllm.models.qwen4_exp",
        "Qwen4ExpForConditionalGeneration",
    ),
""",
    "config/engram.py": "class EngramConfig: ...\n",
    MAPPER: """\
        orig_to_new_stacked={
            ".in_proj_qkv": (".in_proj_qkvz", (0, 1, 2)),
            ".in_proj_z": (".in_proj_qkvz", 3),
            ".in_proj_b": (".in_proj_ba", 0),
            ".in_proj_a": (".in_proj_ba", 1),
        },
""",
    GDN: """\
        # Uninitialized like the other attention backends: _forward_core
        # writes every row up to num_actual_tokens. Padding rows behind it
        # are only read by row-wise ops and never reach sampled outputs.
        core_attn_out = torch.empty(
""",
}
FUSED_WIRES = ("layers.2.linear_attn.in_proj_qkvz.wire_bytes", "layers.2.linear_attn.in_proj_ba.wire_bytes")


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("mode", MODES)
def test_recipe_obeys_the_runner_schema_and_the_catalog_launch(mode, variant):
    container, mods, pull_image = MODES[mode]
    model, head_args, download = VARIANTS[variant]
    recipe = yaml.safe_load((KIT / f"recipes/qwen4-35b-a3b-tessera-{mode}{variant}.yaml").read_text())

    # run-recipe.py load_recipe: four required keys, schema version "1" and typed optional keys.
    assert set(REQUIRED) <= recipe.keys() <= {*REQUIRED, *OPTIONAL}
    assert all(type(recipe[key]) is str for key in REQUIRED) and recipe["recipe_version"] == "1"
    assert all(type(recipe[key]) is kind for key, kind in OPTIONAL.items() if key in recipe)
    assert recipe["solo_only"] is True
    assert (recipe["container"], recipe.get("mods", []), recipe.get("pull_image", False)) == (container, mods, pull_image)
    assert recipe.get("model") == download

    # run-recipe.py generate_launch_script: str.format over the defaults, then bash.
    argv = shlex.split(recipe["command"].format(**recipe["defaults"]).replace("\\\n", " "))
    assert argv[3:7] == ["--host", "0.0.0.0", "--port", "8000"]
    env, *expected = shlex.split(serve_command(model, COMMON + head_args))
    assert argv[:3] + argv[7:] == expected
    assert recipe["env"] == dict([env.split("="), ("VLLM_PLUGINS", "tessera")]) == dict(
        TESSERA_SERVE_MODE="resident", VLLM_PLUGINS="tessera")
    assert all(flag in shlex.join(argv) for flag in LOCKED)
    assert json.loads(argv[argv.index("--engram-config") + 1]) == {"disk_offload": True}


def test_mod_installs_the_pinned_tessera_and_the_image_is_the_reviewed_one():
    pin = load_tessera_serving_runtime_pin()
    script = (MOD / "run.sh").read_text()
    assert f"TESSERA_COMMIT={pin.commit}\n" in script
    assert f'"tessera-quant @ git+{pin.repository.removesuffix(".git")}@$TESSERA_COMMIT"' in script
    assert subprocess.run(["bash", "-n", MOD / "run.sh"]).returncode == 0
    assert IMAGE.partition("@")[2] in (ROOT / "AGENTS.md").read_text()


def _mapped(source, key):
    """vLLM's stacked mapper: the first rule whose text is in the key rewrites the key."""
    for old, new in re.findall(r'"(\.in_proj_\w+\.?)": \("(\.in_proj_\w+\.?)"', source):
        if old in key:
            return key.replace(old, new)
    return key


def _patch(vllm, **sources):
    for name, text in sources.items():
        (vllm / name).parent.mkdir(parents=True, exist_ok=True)
        (vllm / name).write_text(text)
    done = subprocess.run([sys.executable, MOD / "patch_vllm.py", vllm], capture_output=True, text=True)
    return done, {name: (vllm / name).read_text() for name in SOURCES}


def test_patch_scopes_the_mapper_rules_and_does_not_change_a_patched_tree(tmp_path):
    # Tessera #2425: the stock rule adds a second `z` to a fused wire name.
    assert _mapped(SOURCES[MAPPER], FUSED_WIRES[0]) == "layers.2.linear_attn.in_proj_qkvzz.wire_bytes"
    done, first = _patch(tmp_path, **SOURCES)
    assert done.returncode == 0
    assert [_mapped(first[MAPPER], wire) for wire in FUSED_WIRES] == list(FUSED_WIRES)
    assert [_mapped(first[MAPPER], f"x.in_proj_{member}.weight") for member in ("qkv", "z", "b", "a")] == [
        "x.in_proj_qkvz.weight", "x.in_proj_qkvz.weight", "x.in_proj_ba.weight", "x.in_proj_ba.weight"]
    assert first[MAPPER] == re.sub(r'(\w)"', r'\1."', SOURCES[MAPPER])
    assert first[GDN] == SOURCES[GDN].replace("torch.empty(", "torch.zeros(")
    again, second = _patch(tmp_path)
    assert again.returncode == 0 and second == first


@pytest.mark.parametrize("name, text", [
    (MAPPER, SOURCES[MAPPER].replace('            ".in_proj_a": (".in_proj_ba", 1),\n', "")),
    (MAPPER, SOURCES[MAPPER] * 2),
    (GDN, "        core_attn_out = torch.empty(\n"),
    # A changed shard ID, before and after the edit.
    (MAPPER, SOURCES[MAPPER].replace('(".in_proj_ba", 0)', '(".in_proj_ba", 1)')),
    (MAPPER, re.sub(r'(\w)"', r'\1."', SOURCES[MAPPER]).replace('(".in_proj_ba.", 0)', '(".in_proj_ba.", 1)')),
    # A vLLM without native Qwen4 support.
    (REGISTRY, '    "Qwen3_5MoeForConditionalGeneration": (\n'),
])
def test_patch_refuses_an_unknown_source_and_writes_no_file(tmp_path, name, text):
    sources = SOURCES | {name: text}
    done, after = _patch(tmp_path, **sources)
    assert done.returncode != 0 and name in done.stderr
    assert after == sources
