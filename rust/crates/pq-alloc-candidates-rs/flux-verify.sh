#!/usr/bin/env bash
# Verify pq-alloc-candidates-rs at one pushed commit in a Flux job.
# Usage: flux-verify.sh LABEL RED_SHA HEAD_SHA BASE_SHA
# RED_SHA holds the new tests without the bridge; they must fail there.
set -euo pipefail
if [[ -z ${FLUX_JOB_ID:-} ]]; then
    label=${1:?usage: flux-verify.sh LABEL RED_SHA HEAD_SHA BASE_SHA}
    repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
    out=/mnt/shared/flux-jobs/$label
    mkdir "$out"
    cp "$0" "$out/payload.sh"
    read -r prefix _ < /mnt/shared/flux-migration/INSTANCE
    export PATH="$prefix/install/bin:$prefix/deps/bin:/usr/bin:/bin" LD_LIBRARY_PATH="$prefix/install/lib:$prefix/deps/lib"
    FLUX_URI=$(/mnt/shared/flux-migration/flux-uri.sh) FLUX_F58_FORCE_ASCII=1
    export FLUX_URI FLUX_F58_FORCE_ASCII
    flux submit -n1 --resources-shape="slot/[core=${CORES:-4};memory=${MEM:-12}]" --requires=x86_64 \
        -t "${WALL:-60m}" --job-name="$label" --cwd="$out" --input=/dev/null '--env=-*' \
        --env=HOME=/home/rob --env=PATH=/usr/bin:/bin --env=OUT="$out" --env=FLUX_F58_FORCE_ASCII=1 \
        --output="$out/stdout" --error="$out/stderr" \
        /bin/bash "$out/payload.sh" "$repo" "${@:2}" "${CORES:-4}" > "$out/jobid"
    echo "job=$(cat "$out/jobid") receipts=$out"
    exit
fi
repo=$1 red=$2 head=$3 base=$4 CORES=$5
scratch=/var/tmp/pq-5644-$FLUX_JOB_ID
mkdir -m 700 "$scratch"
trap 'rc=$?; cd /; rm -rf -- "$scratch"; echo "$rc" > "$OUT/exit"; exit "$rc"' EXIT
export PATH=/home/rob/.cargo/bin:/usr/local/bin:/usr/bin:/bin CARGO_HOME=/home/rob/.cargo RUSTUP_HOME=/home/rob/.rustup
export CARGO_TARGET_DIR=/mnt/shared/flux-jobs/pq-5644-target CARGO_NET_OFFLINE=true CARGO_BUILD_JOBS=$CORES
export TMPDIR=$scratch PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
for rev in red head; do
    git clone --quiet --shared --no-checkout "$repo" "$scratch/$rev"
    git -C "$scratch/$rev" checkout --quiet --detach "${!rev}"
done
cd "$scratch/head"
echo "host=$(hostname) head=$(git rev-parse HEAD) red=$red base=$base"
rustc --version
crate=rust/crates/pq-alloc-candidates-rs
manifest=$crate/Cargo.toml
cargo fmt --check --manifest-path "$manifest"
cargo build --release --locked --manifest-path "$manifest"
cargo clippy --locked --all-targets --manifest-path "$manifest" -- -D warnings
cargo test --release --locked --manifest-path "$manifest"
binary=$scratch/pq-alloc-candidates-rs
cp "$CARGO_TARGET_DIR/release/pq-alloc-candidates-rs" "$binary"
sha256sum "$binary" | tee "$OUT/binary.sha256"

PY=$(bash tools/flux/test_venv.sh)
pin=$(sha256sum "$binary" | cut -d' ' -f1)
run_pytest() { (cd "$1" && shift && PYTHONPATH=. "$PY/bin/python" -m pytest -q -p no:cacheprovider -rfE "$@"); }
native_pytest() { PQ_ALLOC_CANDIDATES_RS=$binary PQ_ALLOC_CANDIDATES_RS_SHA256=$pin run_pytest "$@"; }
rc=0
run_pytest "$scratch/red" -p no:xdist tests/test_alloc_candidates_rs.py > "$OUT/red.log" 2>&1 || rc=$?
echo "RED exit=$rc (must be non-zero)"; grep -E "^(FAILED|ERROR)|passed|failed" "$OUT/red.log"
test "$rc" != 0
native_pytest "$scratch/head" -p no:xdist -s tests/test_alloc_candidates_rs.py | tee "$OUT/green.log"
mapfile -t suite < <(git grep -l allocator_candidates -- 'tests/test_*.py')
suite+=(tests/test_alloc_candidates_rs.py tests/test_architecture_doc.py tests/test_docs_staleness.py tests/test_bazel_build_files.py)
run_pytest "$scratch/head" -n "$CORES" "${suite[@]}" > "$OUT/suite-python.log" 2>&1
tail -1 "$OUT/suite-python.log"
native_pytest "$scratch/head" -n "$CORES" "${suite[@]}" > "$OUT/suite-rust.log" 2>&1
tail -1 "$OUT/suite-rust.log"

netdata() {
    local query="http://localhost:19999/api/v1/data?chart=system.cpu&after=-120&format=json"
    echo "$query" > "$OUT/netdata-$1.query"
    curl -s --max-time 10 "$query" > "$OUT/netdata-$1.json" || echo "curl exit $?" >> "$OUT/netdata-$1.query"
    echo "netdata $1: $(wc -c < "$OUT/netdata-$1.json") bytes"
}
netdata before
for workload in representative large preserve; do
    for engine in python rust; do
        PYTHONPATH=. /usr/bin/time -f '%e\t%U\t%S\t%M' -o "$OUT/bench-$workload-$engine.time" \
            "$PY/bin/python" "$crate/bench.py" "$engine" "$workload" "$binary" | tee "$OUT/bench-$workload-$engine.json"
        echo "time(wall user sys maxrss_kib): $(cat "$OUT/bench-$workload-$engine.time")"
    done
    python3 -c 'import json, sys; a, b = (json.load(open(p)) for p in sys.argv[1:]); assert a["digest"] == b["digest"], (a, b)' \
        "$OUT/bench-$workload-python.json" "$OUT/bench-$workload-rust.json"
done
netdata after
for engine in python rust; do
    PYTHONPATH=. "$PY/bin/python" -m cProfile -o "$OUT/profile-preserve-$engine.prof" \
        "$crate/bench.py" "$engine" preserve "$binary" > "$OUT/profile-preserve-$engine.json"
    test -s "$OUT/profile-preserve-$engine.json"
    "$PY/bin/python" -c 'import pstats, sys; pstats.Stats(sys.argv[1]).sort_stats("tottime").print_stats(12)' \
        "$OUT/profile-preserve-$engine.prof" > "$OUT/profile-preserve-$engine.txt"
    grep -A16 "ncalls" "$OUT/profile-preserve-$engine.txt"
done

PATH="$PY/bin:$PATH" "$PY/bin/python" tools/bazel/build_files.py --check
git fetch --quiet "$repo" "$base"
PATH="$PY/bin:/home/rob/.local/bin:$PATH" GATE_BASE=$base GATE_HEAD=$head tools/ci/static_checks.sh > "$OUT/static-checks.log" 2>&1 || {
    tail -40 "$OUT/static-checks.log"; exit 1; }
tail -5 "$OUT/static-checks.log"
test -z "$(git status --porcelain)"
echo VERIFIED
