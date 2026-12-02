#!/usr/bin/env bash
# Run a command from a pushed revision on an x86_64 Flux worker (PQ #5645).
# Usage: flux.sh LABEL REV CORES MEM_GIB WALL COMMAND [ARG...]   (REV is a full commit SHA)
# The command runs in a shared clone of REV with cargo offline. Results go under $OUT.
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
        test ! -e "$scratch" || rc=1
        echo "$rc" > "$OUT/payload-exit-code.txt"
        exit "$rc"
    }
    trap cleanup EXIT
    trap 'exit 143' TERM
    mkdir "$scratch/tmp"
    git clone --quiet --shared --no-checkout "$repo" "$scratch/src"
    git -C "$scratch/src" checkout --quiet --detach "$rev"
    cd "$scratch/src"
    export PATH=/home/rob/.cargo/bin:/usr/bin:/bin CARGO_HOME=/home/rob/.cargo RUSTUP_HOME=/home/rob/.rustup
    export CARGO_TARGET_DIR=/mnt/shared/flux-jobs/pq-5645-target TMPDIR=$scratch/tmp CARGO_NET_OFFLINE=true
    export CARGO_BUILD_JOBS=$cores RUST_TEST_THREADS=$cores PYTHONDONTWRITEBYTECODE=1
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    echo "revision=$(git rev-parse HEAD) host=$(hostname) cores=$cores"
    "$@"
    exit
fi
label=${1:?usage: flux.sh LABEL REV CORES MEM_GIB WALL COMMAND [ARG...]}
rev=$(git rev-parse --verify "${2:?REV}^{commit}")
cores=${3:?CORES} mem=${4:?MEM_GIB} wall=${5:?WALL}
shift 5
repo=$(git rev-parse --show-toplevel)
out=/mnt/shared/flux-jobs/$label
mkdir "$out"
cp /mnt/shared/flux-migration/INSTANCE "$out/instance.txt"
cp "$0" "$out/payload.sh"
echo "$rev" > "$out/src.commit"
read -r prefix _ < "$out/instance.txt"
export PATH="$prefix/install/bin:$prefix/deps/bin:/usr/bin:/bin" LD_LIBRARY_PATH="$prefix/install/lib:$prefix/deps/lib"
export FLUX_URI FLUX_F58_FORCE_ASCII=1
FLUX_URI=$(/mnt/shared/flux-migration/flux-uri.sh)
flux submit -n1 --resources-shape="slot/[core=$cores;memory=$mem]" --requires=x86_64 \
    -t "$wall" --job-name="$label" --cwd="$out" --input=/dev/null '--env=-*' \
    --env=HOME=/home/rob --env=PATH=/usr/bin:/bin --env=OUT="$out" --env=FLUX_F58_FORCE_ASCII=1 \
    --output="$out/stdout" --error="$out/stderr" \
    /bin/bash "$out/payload.sh" "$repo" "$rev" "$cores" "$@" > "$out/jobid"
echo "job=$(cat "$out/jobid") out=$out"
