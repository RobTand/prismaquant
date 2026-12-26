"""Metadata imports and actual model construction have separate boundaries."""
from pathlib import Path
import os
import subprocess
import sys
from unicodedata import normalize

import pytest


def test_metadata_import_does_not_load_numerical_runtime(tmp_path):
    root = Path(__file__).resolve().parents[1]
    child = '''
import sys, os
from pathlib import Path
class NoNumericalRuntime:
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] in {'torch', 'transformers', 'triton', 'vllm'}:
            raise AssertionError('metadata requested numerical runtime: ' + name)
sys.meta_path.insert(0, NoNumericalRuntime())
import prismaquant
from prismaquant import validate_pretrained_initialization_contract, validate_source_initialization_contract
from prismaquant.tessera_runtime_contract import installed_runtime_snapshot
from prismaquant.tessera_serving_runtime_pin import load_tessera_serving_runtime_pin
snapshot = installed_runtime_snapshot()
assert snapshot.published_formats
assert load_tessera_serving_runtime_pin().contract_sha256 == snapshot.sha256
record = {'schema': 'prismaquant.pretrained_initialization.v1', 'scope': 'checkpoint_missing_state',
          'status': 'completed', 'transformers_version': 'owned'}
assert validate_source_initialization_contract(record) == record
assert not any(name.split('.')[0] in {'torch', 'transformers', 'triton', 'vllm'} for name in sys.modules)
assert not Path(os.environ['TRITON_CACHE_DIR']).exists()
print('METADATA-OK')
'''
    environment = dict(os.environ, PYTHONPATH=str(root), TRITON_CACHE_DIR=str(tmp_path / 'unused-triton-cache'))
    result = subprocess.run([sys.executable, '-c', child], cwd=tmp_path,
                            env=environment, text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == 'METADATA-OK'


def test_wheel_and_sdist_ship_glm_ownership_declaration(tmp_path, monkeypatch):
    from shutil import copyfile
    from zipfile import ZipFile

    from setuptools.build_meta import build_sdist, build_wheel

    root = Path(__file__).resolve().parents[1]
    declaration = "prismaquant/lane_specs/glm_fused_ownership/prismaquant.tessera_lane.json"
    for source in (root / "pyproject.toml", root / "README.md", root / declaration):
        destination = tmp_path / source.relative_to(root)
        destination.parent.mkdir(parents=True, exist_ok=True)
        copyfile(source, destination)
    monkeypatch.chdir(tmp_path)
    with ZipFile(tmp_path / build_wheel(str(tmp_path))) as wheel:
        assert wheel.read(declaration) == (root / declaration).read_bytes()
    build_sdist(str(tmp_path))
    subprocess.run(["git", "init", "-q", tmp_path], check=True)
    subprocess.run(["git", "-C", tmp_path, "add", "prismaquant"], check=True)
    subprocess.run([sys.executable, root / ".github/scripts/check_dist.py", tmp_path, tmp_path], check=True)


def test_streaming_skeleton_initializes_checkpoint_policy_before_construction():
    import torch
    from transformers import Qwen3Config
    from prismaquant.streaming_model import build_streaming_skeleton

    config = Qwen3Config(vocab_size=16, hidden_size=8, intermediate_size=16,
                        num_hidden_layers=1, num_attention_heads=2,
                        num_key_value_heads=1, head_dim=4)
    skeleton = build_streaming_skeleton(config, multimodal=False)
    assert all(parameter.is_meta for parameter in skeleton.parameters())
    assert skeleton.config.vocab_size == 16
    assert next(skeleton.parameters()).dtype == torch.float32


def _hf_loader_runtime_gaps(source):
    import ast

    tree = ast.parse(source)
    functions = [node for node in ast.walk(tree)
                 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]

    def scopes(node):
        return [fn for fn in functions if fn.lineno <= node.lineno <= fn.end_lineno]

    initializers = [node for node in ast.walk(tree)
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id == 'initialize_model_runtime']
    missing = []
    for call in ast.walk(tree):
        if not isinstance(call, ast.Call):
            continue
        name = ast.unparse(call.func)
        if not name.endswith(('.from_pretrained', '.from_config', '._from_config')):
            continue
        if any(word in name for word in ('Tokenizer', 'Processor', 'Embedding')) or name == 'exllamav3.Model.from_config':
            continue
        owners = scopes(call) or [tree]
        initialized = any(
            node.lineno < call.lineno
            and min(scopes(node), key=lambda fn: fn.end_lineno - fn.lineno,
                    default=tree) in owners
            for node in initializers)
        if not initialized:
            missing.append(f'{call.lineno}:{name}')
    return missing


@pytest.mark.parametrize('source, expected', [
    ("def load():\n    initialize_model_runtime()\n    Model.from_pretrained()\n", []),
    ("def main():\n    initialize_model_runtime()\n    def load():\n        Model.from_pretrained()\n    load()\n", []),
    ("def main():\n    def unused():\n        initialize_model_runtime()\n    def load():\n        Model.from_pretrained()\n    load()\n", ['5:Model.from_pretrained']),
    ("def load():\n    Model.from_pretrained()\n    initialize_model_runtime()\n", ['2:Model.from_pretrained']),
    ("def load():\n    Model.from_config()\n", ['2:Model.from_config']),
    ("def load():\n    exllamav3.Model.from_config()\n", []),
], ids=['local', 'enclosing', 'unrelated-helper', 'too-late', 'missing', 'exllamav3'])
def test_hf_loader_runtime_gap_scope(source, expected):
    assert _hf_loader_runtime_gaps(source) == expected


def test_every_hf_loader_boundary_explicitly_initializes_the_model_runtime():
    """An initializer must precede a loader in its execution scope."""
    root = Path(__file__).resolve().parents[1]
    missing = []
    for path in [*(root / 'prismaquant').rglob('*.py'), *(root / 'tools').rglob('*.py'), *(root / 'experiments').rglob('*.py')]:
        source = path.read_text()
        candidate = normalize('NFKC', source)  # ast stores NFKC-normalized identifiers
        if 'vendored' in path.parts or ('from_pretrained' not in candidate and 'from_config' not in candidate):
            continue
        missing.extend(f'{path.relative_to(root)}:{gap}' for gap in _hf_loader_runtime_gaps(source))
    assert not missing, missing


def test_all_highs_calls_request_one_thread():
    """One CPU. Parse one module at a time. Include aliases and qualified calls."""
    import ast

    root = Path(__file__).resolve().parents[1]
    targets = {"milp", "linprog", "LinearConstraint"}
    seen = set()
    for sources in ((root / "prismaquant").rglob("*.py"), (root / "tools").rglob("*.py")):
        for path in sources:
            source = path.read_text()
            if not any(name in source for name in targets):
                continue
            tree = ast.parse(source, filename=str(path))
            aliases = {a.asname: a.name for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
                       for a in node.names if a.asname and a.name in targets}
            for call in (node for node in ast.walk(tree) if isinstance(node, ast.Call)):
                f = call.func
                name = f.attr if isinstance(f, ast.Attribute) else aliases.get(f.id, f.id) if isinstance(f, ast.Name) else None
                if name not in targets:
                    continue
                seen.add(name)
                where = f"{path}:{call.lineno}"
                args = {k.arg: k.value for k in call.keywords}
                if name == "LinearConstraint":
                    matrix = call.args[0] if call.args else args["A"]
                    assert isinstance(matrix, (ast.Name, ast.Attribute)) or (
                        isinstance(matrix, ast.Call) and ast.unparse(matrix.func).split(".")[-1] in
                        {"vstack", "csr_matrix", "csc_matrix", "coo_matrix", "tocsr", "tocsc"}), where
                    continue
                assert name != "milp" or "constraints" in args, where  # SciPy creates a dense default.
                options = args.get("options")
                assert isinstance(options, ast.Dict) and all(isinstance(k, ast.Constant) for k in options.keys), where
                threads = dict(zip((k.value for k in options.keys), options.values)).get("threads")
                assert isinstance(threads, ast.Constant) and type(threads.value) is int and threads.value == 1, where
    assert seen == targets
