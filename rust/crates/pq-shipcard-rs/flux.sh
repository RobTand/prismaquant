#!/bin/bash
# Flux payload for pq-shipcard-rs (PQ #5649). Usage: flux.sh MODE REPO REV BASE
#   lock        cargo generate-lockfile, copied to $OUT
#   regen       cargo fmt and the Bazel BUILD files, the diff copied to $OUT
#   red         the bridge tests alone (expected to fail on a test-only revision)
#   check       cargo fmt/build/clippy/test, the shipcard tests with the engine off, on and in
#               compare mode, the randomized differential suite and the static gate checks
#   diff        the randomized differential suite alone
#   bench       before/after timings of the three hashing APIs
set -euo pipefail
: "${FLUX_JOB_ID:?run inside a Flux job}" "${OUT:?}"
mode=$1 repo=$2 rev=$3 base=$4
scratch=/var/tmp/flux-vanilla/pq5649-$FLUX_JOB_ID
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
export TMPDIR=$scratch/tmp HOME=/home/rob PATH=/home/rob/.cargo/bin:/usr/bin:/bin
export CARGO_HOME=/home/rob/.cargo RUSTUP_HOME=/home/rob/.rustup CARGO_NET_OFFLINE=true
export CARGO_TARGET_DIR=/mnt/shared/flux-jobs/pq-5649-target
threads=$(nproc)
export CARGO_BUILD_JOBS=$threads RUST_TEST_THREADS=$threads PQ_SHIPCARD_RS_THREADS=$threads
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
echo "host=$(hostname) $(grep Cpus_allowed_list /proc/self/status) rev=$rev base=$base"
git clone -q --shared --no-checkout "$repo" "$scratch/src"
git -C "$scratch/src" checkout -q --detach "$rev"
cd "$scratch/src"
test "$(git rev-parse HEAD)" = "$rev"
crate=rust/crates/pq-shipcard-rs
cargo=(--locked --offline --manifest-path "$crate/Cargo.toml")
engine=$scratch/pq-shipcard-rs
build() {
    rustc --version
    cargo build --release "${cargo[@]}"
    cp "$CARGO_TARGET_DIR/release/pq-shipcard-rs" "$engine"
    sha256sum "$engine" | tee "$OUT/binary.sha256"
}
tests() {  # tests LABEL PYTEST_ARGS...
    local label=$1 rc=0
    shift
    bash tools/flux/run_tests.sh "$scratch/log-$label" "$@" > "$OUT/pytest-$label.log" 2>&1 || rc=$?
    echo "pytest $label rc=$rc: $(tail -n 1 "$OUT/pytest-$label.log")" | tee -a "$OUT/summary.txt"
    return "$rc"
}
case $mode in
lock)
    cargo generate-lockfile --offline --manifest-path "$crate/Cargo.toml"
    cp "$crate/Cargo.lock" "$OUT/"
    ;;
regen)
    cargo fmt --manifest-path "$crate/Cargo.toml"
    "$(bash tools/flux/test_venv.sh)/bin/python" -B tools/bazel/build_files.py
    git status --short | tee "$OUT/regen.status"
    git diff > "$OUT/regen.diff"
    ;;
red)
    tests red tests/test_shipcard_rs.py
    ;;
check)
    cargo fmt --check --manifest-path "$crate/Cargo.toml"
    build
    cargo clippy --release "${cargo[@]}" --all-targets -- -D warnings 2>&1 | tee "$OUT/clippy.log"
    cargo test --release "${cargo[@]}" 2>&1 | tee "$OUT/cargo-test.log"
    mapfile -t files < <(git grep -l shipcard -- 'tests/test_*.py')
    echo "shipcard test files: ${#files[@]}" | tee -a "$OUT/summary.txt"
    status=0
    tests off "${files[@]}" || status=1
    PQ_SHIPCARD_RS=$engine tests on "${files[@]}" || status=1
    PQ_SHIPCARD_RS=$engine PQ_SHIPCARD_RS_MODE=compare tests compare "${files[@]}" || status=1
    PQ_SHIPCARD_RS=$engine PQ_SHIPCARD_RS_CASES=${CASES:-10000} \
        tests differential -n 0 -s tests/test_shipcard_rs.py::test_randomized_differential_parity || status=1
    grep -h "pq-shipcard-rs parity" "$OUT/pytest-differential.log" | tee -a "$OUT/summary.txt" || status=1
    tests docs tests/test_architecture_doc.py tests/test_docs_staleness.py tests/test_docs_entrypoints.py \
        tests/test_io_site_freeze.py tests/test_tensor_digest_owner_recipes_2638.py || status=1
    # The whole-repository readers of the CI-speed census (engine off, as at the gate).
    readers=/home/rob/tmp/ci-speed/readers-times.tsv
    cp "$readers" "$OUT/readers.tsv"
    mapfile -t files < <(awk -F'\t' 'NR > 1 {print $5}' "$readers" | sort -u | while read -r t; do [ -e "$t" ] && echo "$t"; done)
    tests readers "${files[@]}" || status=1
    venv=$(bash tools/flux/test_venv.sh)
    rc=0
    PATH=$venv/bin:$PATH GATE_BASE=$base GATE_HEAD=$rev tools/ci/static_checks.sh > "$OUT/static-checks.log" 2>&1 || rc=$?
    echo "static_checks rc=$rc" | tee -a "$OUT/summary.txt"
    [ "$rc" = 0 ] || status=1
    rc=0
    "$venv/bin/python" -B tools/bazel/build_files.py --check > "$OUT/build-files-check.log" 2>&1 || rc=$?
    echo "build_files --check rc=$rc" | tee -a "$OUT/summary.txt"
    [ "$rc" = 0 ] || status=1
    rc=0
    git merge-tree --write-tree "$base" "$rev" > "$OUT/merge-tree.log" 2>&1 || rc=$?
    echo "merge-tree rc=$rc" | tee -a "$OUT/summary.txt"
    [ "$rc" = 0 ] || status=1
    exit "$status"
    ;;
diff)
    build
    PQ_SHIPCARD_RS=$engine PQ_SHIPCARD_RS_CASES=${CASES:-10000} \
        tests differential -n 0 -s tests/test_shipcard_rs.py::test_randomized_differential_parity
    grep -h "pq-shipcard-rs parity" "$OUT/pytest-differential.log" | tee -a "$OUT/summary.txt"
    ;;
bench)
    build
    python=$(bash tools/flux/test_venv.sh)/bin/python
    git clone -q --shared --no-checkout "$repo" "$scratch/base"
    git -C "$scratch/base" checkout -q --detach "$base"
    art=$scratch/data/artifact
    mkdir "$scratch/data" "$OUT/bench"
    PYTHONPATH=$PWD "$python" "$crate/bench.py" make "$art" "${SHARDS:-8}" "${MIB:-512}"
    du -sb "$art" | tee "$OUT/bench/artifact-bytes.txt"
    cat "$art"/* > /dev/null
    for rep in 1 2 3; do
        for api in accepted manifest verify; do
            for arm in base python rust rust1; do
                env=(PYTHONPATH="$PWD")
                case $arm in
                base) env=(PYTHONPATH="$scratch/base") ;;
                rust) env+=(PQ_SHIPCARD_RS="$engine") ;;
                rust1) env+=(PQ_SHIPCARD_RS="$engine" PQ_SHIPCARD_RS_THREADS=1) ;;
                esac
                env "${env[@]}" /usr/bin/time -f '%e\t%U\t%S\t%M' -o "$OUT/bench/$arm.$api.$rep.time" \
                    "$python" "$crate/bench.py" run "$api" "$art" > "$OUT/bench/$arm.$api.$rep.out"
            done
            for arm in python rust rust1; do
                cmp "$OUT/bench/base.$api.$rep.out" "$OUT/bench/$arm.$api.$rep.out"
            done
        done
    done
    echo "bench outputs identical across arms" | tee -a "$OUT/summary.txt"
    ;;
esac
