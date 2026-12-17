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
curl -fsSL "https://github.com/RobTand/tessera/archive/$tessera.tar.gz" -o "$scratch/tessera.tar.gz"
"$uv" pip install --no-deps "$scratch/tessera.tar.gz"
"$uv" pip install torch --index-url https://download.pytorch.org/whl/cpu
"$uv" pip install -c .github/ci-constraints.txt -e '.[test]' ninja
if ! command -v cargo > /dev/null; then  # the Rust engines, as the hosted lane builds them
  rustup=https://static.rust-lang.org/rustup/archive/1.28.2/x86_64-unknown-linux-gnu/rustup-init
  curl -fsSL "$rustup" -o "$scratch/rustup-init"
  printf '20a06e644b0d9bd2fbdbfd52d42540bdde820ea7df86e92e533c073da0cdd43c  %s\n' "$scratch/rustup-init" | sha256sum -c
  chmod +x "$scratch/rustup-init"
  export RUSTUP_HOME="$scratch/rustup" CARGO_HOME="$scratch/cargo" PATH="$scratch/cargo/bin:$PATH"
  "$scratch/rustup-init" -y -q --no-modify-path --profile minimal --default-toolchain 1.88.0
fi
python tools/build_rust_engines.py
# tessera.native_wire refuses CPU wire work without its engine (Tessera #3135); the archive bundles none.
tar -xzf "$scratch/tessera.tar.gz" -C "$scratch"
cargo build -q --release --locked --manifest-path "$scratch/tessera-$tessera/rust/crates/tessera-wire-rs/Cargo.toml"
wire="$scratch/tessera-$tessera/rust/crates/tessera-wire-rs/target/release/libtessera_wire_rs.so"
export TESSERA_WIRE_RS_BUILT="$wire" TESSERA_WIRE_RS_BUILT_SHA256="$(sha256sum "$wire" | cut -d' ' -f1)"
exports=$(python -m prismaquant.rust_env --shell rust/target/engines.json)
eval "$exports"
printf '%s\n' "$2" > "$scratch/plan.json"
python tools/ci/gate_run.py --plan "$scratch/plan.json" --workers 4 \
  --result "$BUILDBUDDY_ARTIFACTS_DIRECTORY/hosted-result.json" --junitxml "$scratch/junit.xml"
