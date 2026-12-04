#!/usr/bin/env bash
# Run this payload in an admitted Flux job on dl380g10.
set -euo pipefail
: "${FLUX_JOB_ID:?Submit this payload through Flux}"
: "${RAYON_NUM_THREADS:?Set the Rayon thread limit to the admitted core count}"
repo=$(realpath "${1:?Repository path required}")
base=${2:?Base SHA required}
out=$(realpath "${3:?Receipt directory required}")
head=${4:?Head SHA required}
mode=${5:-}
if [[ -n $mode && $mode != --parity-only ]]; then
    printf 'Unknown verification mode %s\n' "$mode" >&2
    exit 2
fi
scratch=$(mktemp -d "${TMPDIR:-/var/tmp}/pq-graph-${FLUX_JOB_ID}.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT

export PYTHONDONTWRITEBYTECODE=1 PYTHONSAFEPATH=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CARGO_TARGET_DIR="$scratch/target" CARGO_BUILD_JOBS="$RAYON_NUM_THREADS"
export RUST_TEST_THREADS="$RAYON_NUM_THREADS" UV_CACHE_DIR="$scratch/uv"

hostname
awk '/Cpus_allowed_list/' /proc/self/status
rustc --version
python3 --version
for snapshot in base head; do
    git clone --shared --no-checkout --quiet "$repo" "$scratch/$snapshot"
    git -C "$scratch/$snapshot" checkout --detach --quiet "${!snapshot}"
    git -C "$scratch/$snapshot" rev-parse HEAD | tee "$out/$snapshot.sha"
    test "$(cat "$out/$snapshot.sha")" = "${!snapshot}"
done
manifest="$scratch/head/rust/crates/pq-graph-rs/Cargo.toml"
cargo fmt --check --manifest-path "$manifest"
if [[ $mode != --parity-only ]]; then
    cargo test --release --offline --locked --manifest-path "$manifest" | tee "$out/cargo-test.log"
fi
cargo clippy --offline --locked --all-targets --manifest-path "$manifest" -- -D warnings 2>&1 | tee "$out/clippy.log"
cargo build --release --offline --locked --manifest-path "$manifest"
rust="$CARGO_TARGET_DIR/release/pq-graph-rs"
sha256sum "$rust" > "$out/binary.sha256"

uv venv --python "$(command -v python3)" "$scratch/venv"
uv pip install --python "$scratch/venv/bin/python" pytest==9.1.1 pyyaml==6.0.3
export PATH="$scratch/venv/bin:$PATH"
cd "$scratch/head"
if [[ $mode != --parity-only ]]; then
    python -m pytest -q -p no:cacheprovider tests/test_bazel_build_files.py \
        tests/test_graph_impact.py tests/test_graph_impact_policy.py \
        tests/test_graph_impact_pq_history.py | tee "$out/pytest.log"
fi
export GRAPH_IMPACT_CACHE="$scratch/source-cache"
bash rust/crates/pq-graph-rs/verify-fixtures.sh "$rust" "$out/fixtures" "$scratch/fixtures"

timing() {
    local label=$1
    shift
    /usr/bin/time -f '%e\t%U\t%S\t%M' -o "$receipt/$label.time" "$@"
}

status() {
    local label=$1
    shift
    local rc=0
    "$@" > "$receipt/$label.stdout" 2> "$receipt/$label.stderr" || rc=$?
    printf '%s\n' "$rc" > "$receipt/$label.exit"
}

outputs=(BUILD.bazel tests/BUILD.bazel tools/ci/cycle_members.json)
python=(python3 -B tools/bazel/build_files.py)
for snapshot in base head; do
    cd "$scratch/$snapshot"
    receipt="$out/$snapshot"
    mkdir "$receipt"
    timing python.graph "${python[@]}" --uncertain --graph-json "$receipt/python.graph.json" > "$receipt/python.uncertain"
    timing rust.graph "$rust" --uncertain --graph-json "$receipt/rust.graph.json" > "$receipt/rust.uncertain"
    cmp "$receipt/python.graph.json" "$receipt/rust.graph.json"
    cmp "$receipt/python.uncertain" "$receipt/rust.uncertain"

    if [[ $snapshot == base ]] && python3 -B -c \
        'import json, sys; sys.exit(not json.load(open(sys.argv[1]))["cycles"])' "$receipt/python.graph.json"; then
        timing python.check "${python[@]}" --check
        status python.cycle python3 -B "$scratch/head/tools/bazel/build_files.py" --root "$PWD" --check
        status rust.cycle "$rust" --check
        for suffix in exit stdout stderr; do
            cmp "$receipt/python.cycle.$suffix" "$receipt/rust.cycle.$suffix"
        done
        test "$(cat "$receipt/rust.cycle.exit")" = 1
        cat "$receipt/rust.cycle.stderr"
        continue
    fi
    timing python.check "${python[@]}" --check
    timing rust.check "$rust" --check

    sha256sum "${outputs[@]}" > "$receipt/committed.sha256"
    for engine in python rust; do
        mkdir "$receipt/$engine"
        # The cycle manifest is a tracked input. Preserve it during emission.
        rm -- BUILD.bazel tests/BUILD.bazel
        if [[ $engine == python ]]; then
            "${python[@]}"
        else
            "$rust"
        fi
        sha256sum -c "$receipt/committed.sha256"
        cp --parents -- "${outputs[@]}" "$receipt/$engine/"
    done
    for output in "${outputs[@]}"; do
        cmp "$receipt/python/$output" "$receipt/rust/$output"
    done

    printf '# Changed by the parity check\n' >> BUILD.bazel
    rm tests/BUILD.bazel
    status python.stale "${python[@]}" --check
    status rust.stale "$rust" --check
    git checkout --quiet HEAD -- "${outputs[@]}"
    mkdir extra
    printf '# Unexpected BUILD file\n' > extra/BUILD.bazel
    status python.inventory "${python[@]}" --check
    status rust.inventory "$rust" --check
    rm extra/BUILD.bazel
    rmdir extra
    for case in stale inventory; do
        for suffix in exit stdout stderr; do
            cmp "$receipt/python.$case.$suffix" "$receipt/rust.$case.$suffix"
        done
        test "$(cat "$receipt/rust.$case.exit")" = 1
        cat "$receipt/rust.$case.stderr"
    done
    (
        cd "$receipt"
        sha256sum {python,rust}.graph.json {python,rust}.uncertain \
            {python,rust}/BUILD.bazel {python,rust}/tests/BUILD.bazel \
            {python,rust}/tools/ci/cycle_members.json | tee SHA256SUMS
    )
done

cd "$scratch/head"
test -z "$(git status --porcelain=v1 --untracked-files=all)"
sha256sum -c "$out/binary.sha256"
rc=0
GATE_BASE="$base" GATE_HEAD="$(git rev-parse HEAD)" tools/ci/static_checks.sh \
    > "$out/static-checks.log" 2>&1 || rc=$?
printf '%s\n' "$rc" > "$out/static-checks.exit"
cat "$out/static-checks.log"
exit "$rc"
