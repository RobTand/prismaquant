#!/usr/bin/env bash
# Verify pq-io-rs inside a Flux job (never on a fleet host):
#   CORES=8 MEM=16 rust/flux-rust.sh LABEL bash rust/crates/pq-io-rs/flux-check.sh [full|bench GiB|quick TEST...]
# Rust checks, the release library and its SHA-256 into $OUT, the Python suites
# on the Python engine and on this build, the BUILD and graph checks, and with
# `bench` the throughput benchmark. `quick` runs tests/test_io_rs.py and the
# named test files in place of the suites, for a fix that touches only those.
set -euo pipefail
crate=rust/crates/pq-io-rs
cargo=(--locked --manifest-path "$crate/Cargo.toml")
cargo fmt --check --manifest-path "$crate/Cargo.toml"
cargo clippy "${cargo[@]}" --all-targets -- -D warnings
cargo test --release "${cargo[@]}"
cargo build --release "${cargo[@]}"
cp "$CARGO_TARGET_DIR/release/libpq_io_rs.so" "$OUT/"
lib=$OUT/libpq_io_rs.so
sha=$(sha256sum "$lib" | cut -d' ' -f1)
echo "$sha" > "$OUT/libpq_io_rs.so.sha256"
echo "library sha256=$sha"
py=$(tools/flux/test_venv.sh)/bin/python
suites=(tests/test_io_rs.py tests/test_io_engine.py tests/test_io_engine_sealed_memory.py tests/test_io_site_freeze.py
        tests/test_no_new_seals.py tests/test_pact_checkpoint_catalog.py tests/test_pact_campaign.py
        tests/test_pact_campaign_mixed.py tests/test_staged_whole_entry_transaction.py tests/test_native_staged_readers.py
        tests/test_pwc_sealed_nonstream_1295.py tests/test_pwc_file_load_receipts.py tests/test_pwc_window_load_1210.py
        tests/test_safetensors_reader_owner.py tests/test_safetensors_prefix_owner_1800.py
        tests/test_alloc_candidates_rs.py tests/test_capture_original_material.py)
mode=${1:-full}
[[ $mode == quick ]] && suites=(tests/test_io_rs.py "${@:2}")
echo "== suites, Python engine"  # test_io_rs compares both engines itself
python_suites=()
for suite in "${suites[@]}"; do [[ $suite == tests/test_io_rs.py ]] || python_suites+=("$suite"); done
if (( ${#python_suites[@]} )); then
    PYTHONPATH=$PYTHONPATH:$crate "$py" -m pytest -q -p no:cacheprovider -p no:xdist -p io_rs_python_engine \
        "${python_suites[@]}"
fi
echo "== suites, this build named by PQ_IO_RS"
PQ_IO_RS=$lib PQ_IO_RS_SHA256=$sha "$py" -m pytest -q -p no:cacheprovider -p no:xdist -rA tests/test_io_rs.py \
    | grep -E "PASSED|FAILED|ERROR|spill |passed|failed" || true
PQ_IO_RS=$lib PQ_IO_RS_SHA256=$sha "$py" -m pytest -q -p no:cacheprovider -p no:xdist "${suites[@]}"
echo "== repository checks"
"$py" tools/bazel/build_files.py --check || { "$py" tools/bazel/build_files.py; cp BUILD.bazel "$OUT/BUILD.bazel.root";
    cp tests/BUILD.bazel "$OUT/BUILD.bazel.tests"; echo "BUILD regenerated into \$OUT"; exit 3; }
"$py" -m pytest -q -p no:cacheprovider -p no:xdist tests/test_graph_impact*.py tests/test_bazel_build_files.py \
    tests/test_duplication_baseline.py tests/test_duplication_coverage.py tests/test_architecture_doc.py \
    tests/test_docs_staleness.py
echo "== suites, default pin (PINS)"
"$py" -c "from prismaquant import io_rs; print('default library loaded:', io_rs.library() is not None)"
"$py" -m pytest -q -p no:cacheprovider -p no:xdist tests/test_io_rs.py
if [[ $mode == bench ]]; then
    echo "== benchmark"
    PQ_IO_RS=$lib PQ_IO_RS_SHA256=$sha "$py" "$crate/bench.py" "$TMPDIR" "${2:-4}"
fi
