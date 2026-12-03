"""Keep the streaming and autoscale libraries outside the core import cycle."""
import json
from collections import Counter
from pathlib import Path


def test_streaming_libraries_are_singletons():
    root = Path(__file__).resolve().parents[1]
    members = json.loads((root / "tools/ci/cycle_members.json").read_text())["members"]
    names = ("autoscale", "layer_streaming", "streaming_model", "moe_imatrix", "export_gguf_direct")
    cyclic = [name for name in names if f"prismaquant/{name}.py" in members]
    assert not cyclic, f"Streaming libraries in import cycles: {', '.join(cyclic)}"
    sizes = Counter(entry["target"] for entry in members.values())
    assert max(sizes.values(), default=1) <= 42
    assert len(sizes) <= 2
