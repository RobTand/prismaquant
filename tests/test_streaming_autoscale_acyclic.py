"""Keep the streaming and autoscale libraries outside the core import cycle."""
import ast
import json
from collections import Counter
from pathlib import Path


def test_streaming_libraries_are_singletons():
    root = Path(__file__).resolve().parents[1]
    members = json.loads((root / "tools/ci/cycle_members.json").read_text())["members"]
    names = ("autoscale", "layer_streaming", "streaming_model", "moe_imatrix", "export_gguf_direct")
    cyclic_names = {name.removeprefix("prismaquant/").removesuffix(".py") for name in members}
    cyclic = [name for name in names if name in cyclic_names]
    assert not cyclic, f"Streaming libraries in import cycles: {', '.join(cyclic)}"
    sizes = Counter(entry["target"] for entry in members.values())
    assert max(sizes.values(), default=1) <= 21
    assert sum(sizes.values()) <= 29
    libraries = {}
    for rule in ast.parse((root / "BUILD.bazel").read_text()).body:
        match rule:
            case ast.Expr(value=ast.Call(func=ast.Name(id="pq_py_library"), keywords=args)):
                fields = {arg.arg: arg.value for arg in args}
                libraries[ast.literal_eval(fields["name"])] = ast.literal_eval(fields["srcs"])
    for name in names:
        target = "prismaquant/" + name
        assert libraries[target] == [target + ".py"]
