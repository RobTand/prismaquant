#!/usr/bin/env bash
# Run this payload in an admitted Flux job on dl380g10.
set -euo pipefail
: "${FLUX_JOB_ID:?Submit this payload through Flux}"
: "${RAYON_NUM_THREADS:?Set the Rayon thread limit to the admitted core count}"
repo=$(realpath "${1:?Repository path required}")
revision=${2:?Comparison revision required}
out=$(realpath "${3:?Receipt directory required}")
crate=$(cd -- "$(dirname -- "$0")" && pwd)
scratch=$(mktemp -d "${TMPDIR:-/var/tmp}/pq-graph-${FLUX_JOB_ID}.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT

export PYTHONDONTWRITEBYTECODE=1 PYTHONSAFEPATH=1 OMP_NUM_THREADS=1
export CARGO_TARGET_DIR="$scratch/target" CARGO_BUILD_JOBS="$RAYON_NUM_THREADS"
export RUST_TEST_THREADS="$RAYON_NUM_THREADS"

hostname
awk '/Cpus_allowed_list/' /proc/self/status
rustc --version
python3 --version
git -C "$repo" rev-parse HEAD "$revision^{commit}"
cd "$crate"
cargo test --release --offline --locked
cargo clippy --offline --locked --all-targets -- -D warnings
cargo build --release --offline --locked
rust=("$CARGO_TARGET_DIR/release/pq-graph-rs")

git clone --shared --no-checkout --quiet "$repo" "$scratch/src"
git -C "$scratch/src" checkout --detach --quiet "$revision"
cd "$scratch/src"
python=(python3 tools/bazel/build_files.py)
timing() {
    local label=$1
    shift
    /usr/bin/time -f '%e\t%U\t%S\t%M' -o "$out/$label.time" "$@"
}

unset GRAPH_IMPACT_CACHE
for temperature in cold warm; do
    timing "python.check.$temperature" "${python[@]}" --check
    timing "rust.check.$temperature" "${rust[@]}" --check
    timing "python.graph.$temperature" "${python[@]}" --uncertain --graph-json "$out/python.graph.$temperature.json" > "$out/python.uncertain"
    timing "rust.graph.$temperature" "${rust[@]}" --uncertain --graph-json "$out/rust.graph.$temperature.json" > "$out/rust.uncertain"
    cmp "$out/python.graph.$temperature.json" "$out/rust.graph.$temperature.json"
    cmp "$out/python.uncertain" "$out/rust.uncertain"
done

outputs=(BUILD.bazel tests/BUILD.bazel tools/ci/cycle_members.json)
for engine in python rust; do
    mkdir "$out/$engine"
    # The cycle manifest is also a tracked input. Preserve it during emission.
    rm -- BUILD.bazel tests/BUILD.bazel
    if [[ $engine == python ]]; then
        "${python[@]}"
    else
        "${rust[@]}"
    fi
    cp --parents -- "${outputs[@]}" "$out/$engine/"
done
for output in "${outputs[@]}"; do
    cmp "$out/python/$output" "$out/rust/$output"
done

status() {
    local label=$1
    shift
    local rc=0
    "$@" > "$out/$label.stdout" 2> "$out/$label.stderr" || rc=$?
    printf '%s\n' "$rc" > "$out/$label.exit"
}

printf '# Changed by the parity check\n' >> BUILD.bazel
rm tests/BUILD.bazel
status python.stale "${python[@]}" --check
status rust.stale "${rust[@]}" --check
git checkout --quiet HEAD -- "${outputs[@]}"
mkdir -p extra
printf '# Unexpected BUILD file\n' > extra/BUILD.bazel
status python.inventory "${python[@]}" --check
status rust.inventory "${rust[@]}" --check
for case in stale inventory; do
    for suffix in exit stdout stderr; do
        cmp "$out/python.$case.$suffix" "$out/rust.$case.$suffix"
    done
    test "$(cat "$out/rust.$case.exit")" = 1
    cat "$out/rust.$case.stderr"
done

(
    cd "$out"
    sha256sum python.graph.*.json rust.graph.*.json {python,rust}.uncertain \
        {python,rust}/BUILD.bazel {python,rust}/tests/BUILD.bazel \
        {python,rust}/tools/ci/cycle_members.json > SHA256SUMS
    cat SHA256SUMS
    printf 'case\twall_s\tuser_s\tsystem_s\tpeak_rss_kib\n'
    for sample in *.time; do
        printf '%s\t' "${sample%.time}"
        cat "$sample"
    done
)
