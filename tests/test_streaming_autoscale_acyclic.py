"""Keep the streaming and autoscale libraries outside the core import cycle."""
import ast
from pathlib import Path


def test_streaming_libraries_are_singletons():
    root = Path(__file__).resolve().parents[1]
    names = ("autoscale", "layer_streaming", "streaming_model", "moe_imatrix", "export_gguf_direct")
    libraries = {}
    for rule in ast.parse((root / "BUILD.bazel").read_text()).body:
        match rule:
            case ast.Expr(value=ast.Call(func=ast.Name(id="pq_py_library"), keywords=args)):
                fields = {arg.arg: arg.value for arg in args}
                libraries[ast.literal_eval(fields["name"])] = ast.literal_eval(fields["srcs"])
    for name in names:
        target = "prismaquant/" + name
        assert libraries[target] == [target + ".py"]
