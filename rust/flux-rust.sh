#!/usr/bin/env bash
# Submit a build, check or benchmark to a Flux worker: x86_64, or ARCH=aarch64 (CPU only, no GPU in the shape).
set -euo pipefail
if [[ -n ${FLUX_JOB_ID:-} ]]; then
    repo=$1 rev=$2
    shift 2
    scratch=/var/tmp/flux-vanilla/$FLUX_JOB_ID
    mkdir -m 700 "$scratch"
    cleanup() {
        rc=$?
        trap - EXIT
        cd /
        rm -rf -- "$scratch" || rc=1
        test ! -e "$scratch" || rc=1
        echo "$rc" > "$OUT/payload-exit-code.txt"
        if [[ $rc == 0 ]]; then echo complete; else echo failed; fi > "$OUT/verdict"
        exit "$rc"
    }
    trap cleanup EXIT
    trap 'exit 143' TERM
    mkdir "$scratch/tmp"
    git clone --quiet --shared --no-checkout "$repo" "$scratch/src"
    git -C "$scratch/src" checkout --quiet --detach "$rev"
    cd "$scratch/src"
    export PATH=/home/rob/.cargo/bin:/home/rob/venvs/pq-cpu312/bin:/usr/local/bin:/usr/bin:/bin
    export CARGO_HOME=/home/rob/.cargo RUSTUP_HOME=/home/rob/.rustup
    export CARGO_TARGET_DIR="$scratch/target" TMPDIR="$scratch/tmp" CARGO_NET_OFFLINE=true
    export CARGO_BUILD_JOBS=$1 RUST_TEST_THREADS=$1
    shift
    export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    export PYTHONPATH="$PWD:/mnt/shared/tessera-pins/d4cc54645c7adee5cc89dcb1de49df25101d293f/src"
    echo "revision=$rev host=$(hostname) cores=$CARGO_BUILD_JOBS"
    git rev-parse HEAD
    if [[ $# == 0 ]]; then
        rustc --version
        cargo fmt --all --check --manifest-path rust/Cargo.toml
        cargo test --release --locked --manifest-path rust/Cargo.toml
        cargo clippy --locked --manifest-path rust/Cargo.toml --all-targets -- -D warnings
        cargo build --release --locked --manifest-path rust/Cargo.toml
        export PACT_SOLVE_RS="$CARGO_TARGET_DIR/release/pact-solve-rs"
        export PACT_SOLVE_RS_SHA256
        PACT_SOLVE_RS_SHA256=$(sha256sum "$PACT_SOLVE_RS" | cut -d' ' -f1)
        cp "$PACT_SOLVE_RS" "$OUT/"
        echo "$PACT_SOLVE_RS_SHA256" > "$OUT/binary.sha256"
        python -m compileall -q prismaquant/pact_exact_v2.py prismaquant/pact_solve_rs.py prismaquant/pact_v2_{binder,cli,promotion}.py \
            prismaquant/io_buffers.py rust/{benchmark,differential}.py
        python -m pytest -q tests/test_pact_exact_v2_rust.py tests/test_io_site_freeze.py \
            tests/test_architecture_doc.py tests/test_docs_staleness.py \
            tests/test_io_engine.py::test_seal_constants_resolve_without_cpython_build_time_names
        python rust/differential.py
    else
        "$@"
    fi
    exit
fi
label=${1:?usage: rust/flux-rust.sh LABEL [COMMAND ...]}
shift
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
rev=$(git -C "$repo" rev-parse --verify "${RELEASE_REV:-HEAD}^{commit}")
out=/mnt/shared/flux-jobs/$label
mkdir "$out"
if [[ ${ARCH:-x86_64} != x86_64 ]]; then
    # Another host cannot read this checkout: hand it the commit as a bundle in the shared receipts.
    ref=refs/heads/flux-bundle/$label  # a clone of a bundle fetches branch heads
    git -C "$repo" update-ref "$ref" "$rev"
    git -C "$repo" bundle create -q "$out/src.bundle" "$ref"
    git -C "$repo" update-ref -d "$ref"
    repo=$out/src.bundle
fi
cp /mnt/shared/flux-migration/INSTANCE "$out/instance.txt"
cp "$0" "$out/payload.sh"
echo "$rev" > "$out/src.commit"
read -r prefix _ < "$out/instance.txt"
export PATH="$prefix/install/bin:$prefix/deps/bin:/usr/bin:/bin" LD_LIBRARY_PATH="$prefix/install/lib:$prefix/deps/lib"
export FLUX_URI FLUX_F58_FORCE_ASCII=1
FLUX_URI=$(/mnt/shared/flux-migration/flux-uri.sh)
cores=${CORES:-2}
flux submit -n1 --resources-shape="slot/[core=$cores;memory=${MEM:-3}]" --requires="${ARCH:-x86_64}" \
    -t "${WALL:-20m}" --job-name="$label" --cwd="$out" --input=/dev/null '--env=-*' \
    --env=HOME=/home/rob --env=PATH=/usr/bin:/bin --env=OUT="$out" --env=FLUX_F58_FORCE_ASCII=1 \
    --output="$out/stdout" --error="$out/stderr" \
    /bin/bash "$out/payload.sh" "$repo" "$rev" "$cores" "$@" > "$out/jobid"
id=$(cat "$out/jobid")
echo "job=$id receipts=$out"
# Parse the complete collection step before waiting. The checkout can change during a job.
{
    rc=0
    flux job status --json --exception-exit-code=125 "$id" > "$out/status.json" || rc=$?
    echo "$rc" > "$out/flux-exit-code.txt"
    flux job eventlog "$id" > "$out/eventlog.txt"
    flux job info "$id" R > "$out/R.json"
    cat "$out/stdout" "$out/stderr"
    exit "$rc"
}
