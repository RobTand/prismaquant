#!/usr/bin/env bash
# Run a command on the x86_64 Flux worker against an exact commit of this checkout.
# Usage: flux.sh LABEL [COMMAND ...]   (no COMMAND: fmt, clippy, test, release build)
# The worker clones the commit, so commit before you submit.
set -euo pipefail
if [[ -n ${FLUX_JOB_ID:-} ]]; then
    repo=$1 rev=$2 cores=$3
    shift 3
    scratch=/var/tmp/flux-vanilla/$FLUX_JOB_ID
    mkdir -m 700 "$scratch"
    cleanup() {
        rc=$?
        trap - EXIT
        cd /
        rm -rf -- "$scratch" || rc=1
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
    export CARGO_HOME=/home/rob/.cargo RUSTUP_HOME=/home/rob/.rustup CARGO_NET_OFFLINE=true
    export CARGO_TARGET_DIR=${PQ_TARGET:-/mnt/shared/flux-jobs/pq-5647-target} TMPDIR="$scratch/tmp"
    export CARGO_BUILD_JOBS=$cores RUST_TEST_THREADS=$cores PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    echo "revision=$rev host=$(hostname) cores=$cores"
    git rev-parse HEAD
    crate=rust/crates/pq-anchored-cost-rs
    if [[ $# == 0 ]]; then
        rustc --version
        cargo fmt --manifest-path $crate/Cargo.toml --check
        cargo clippy --locked --manifest-path $crate/Cargo.toml --all-targets -- -D warnings
        cargo test --locked --release --manifest-path $crate/Cargo.toml
        cargo build --locked --release --manifest-path $crate/Cargo.toml
        sha256sum "$CARGO_TARGET_DIR/release/libpq_anchored_cost_rs.so"
    else
        "$@"
    fi
    exit
fi
label=${1:?usage: flux.sh LABEL [COMMAND ...]}
shift
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
rev=$(git -C "$repo" rev-parse --verify "${RELEASE_REV:-HEAD}^{commit}")
out=/mnt/shared/flux-jobs/$label
mkdir "$out"
cp /mnt/shared/flux-migration/INSTANCE "$out/instance.txt"
cp "$0" "$out/payload.sh"
echo "$rev" > "$out/src.commit"
read -r prefix _ < "$out/instance.txt"
export PATH="$prefix/install/bin:$prefix/deps/bin:/usr/bin:/bin" LD_LIBRARY_PATH="$prefix/install/lib:$prefix/deps/lib"
export FLUX_F58_FORCE_ASCII=1
FLUX_URI=$(/mnt/shared/flux-migration/flux-uri.sh)
export FLUX_URI
cores=${CORES:-2}
flux submit -n1 --resources-shape="slot/[core=$cores;memory=${MEM:-4}]" --requires=x86_64 \
    -t "${WALL:-20m}" --job-name="$label" --cwd="$out" --input=/dev/null '--env=-*' \
    --env=HOME=/home/rob --env=PATH=/usr/bin:/bin --env=OUT="$out" --env=FLUX_F58_FORCE_ASCII=1 \
    --env=PQ_TARGET="${PQ_TARGET:-}" \
    --output="$out/stdout" --error="$out/stderr" \
    /bin/bash "$out/payload.sh" "$repo" "$rev" "$cores" "$@" > "$out/jobid"
id=$(cat "$out/jobid")
echo "job=$id receipts=$out"
rc=0
flux job status --json --exception-exit-code=125 "$id" > "$out/status.json" || rc=$?
echo "$rc" > "$out/flux-exit-code.txt"
flux job eventlog "$id" > "$out/eventlog.txt"
flux job info "$id" R > "$out/R.json"
cat "$out/stdout" "$out/stderr"
exit "$rc"
