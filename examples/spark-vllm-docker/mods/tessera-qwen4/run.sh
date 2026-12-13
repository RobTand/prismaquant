#!/bin/bash
# Add the pinned Tessera plugin and its Qwen4 source edits to the vllm-node image.
set -euo pipefail

TESSERA_COMMIT=8c6fa26cd7fe84701ea90897f3bf75d143217799
MOD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Read the installed distributions without importing vLLM or initializing CUDA.
installed_commit() {
    python3 - <<'PY'
import json
from importlib.metadata import PackageNotFoundError, distribution

try:
    record = distribution("tessera-quant").read_text("direct_url.json")
except PackageNotFoundError:
    record = None
print(json.loads(record or "{}").get("vcs_info", {}).get("commit_id", ""))
PY
}

VLLM_DIR="$(python3 -c 'from importlib.metadata import distribution; print(distribution("vllm").locate_file("vllm"))')"
python3 "$MOD_DIR/patch_vllm.py" "$VLLM_DIR"
if [[ "$(installed_commit)" != "$TESSERA_COMMIT" ]]; then
    uv pip install --no-deps --no-build-isolation \
        "tessera-quant @ git+https://github.com/RobTand/tessera@$TESSERA_COMMIT"
fi
if [[ "$(installed_commit)" != "$TESSERA_COMMIT" ]]; then
    echo "[tessera-qwen4] The installed Tessera is not commit $TESSERA_COMMIT." >&2
    exit 1
fi
echo "[tessera-qwen4] vLLM has the Qwen4 edits and Tessera $TESSERA_COMMIT."
