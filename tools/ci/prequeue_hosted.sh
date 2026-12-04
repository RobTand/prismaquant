#!/bin/bash
set -euo pipefail
test "$(git rev-parse HEAD)" = "$1"
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
export TMPDIR="$scratch" UV_CACHE_DIR="$scratch/uv-cache" PYTHONPATH=.:tools/ci
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1 MAX_JOBS=1
archive=uv-x86_64-unknown-linux-gnu
curl -fsSL "https://github.com/astral-sh/uv/releases/download/0.10.10/$archive.tar.gz" -o "$scratch/uv.tar.gz"
printf '3e1027f26ce8c7e4c32e2277a7fed2cb410f2f1f9320d3df97653d40e21f415b  %s\n' "$scratch/uv.tar.gz" | sha256sum -c
tar -xzf "$scratch/uv.tar.gz" -C "$scratch"
uv="$scratch/$archive/uv"
"$uv" venv --python 3.12 "$scratch/venv"
export VIRTUAL_ENV="$scratch/venv" PATH="$scratch/venv/bin:$PATH"
tessera=$(python tools/resolve_tessera_dev_pin.py)
"$uv" pip install --no-deps "https://github.com/RobTand/tessera/archive/$tessera.tar.gz"
"$uv" pip install torch --index-url https://download.pytorch.org/whl/cpu
"$uv" pip install -c .github/ci-constraints.txt -e '.[test]' ninja
printf '%s\n' "$2" > "$scratch/plan.json"
python tools/ci/gate_run.py --plan "$scratch/plan.json" --workers 4 \
  --result "$BUILDBUDDY_ARTIFACTS_DIRECTORY/hosted-result.json" --junitxml "$scratch/junit.xml"
