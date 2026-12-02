#!/usr/bin/env bash
# Runs inside flux.sh: lint, build and test the crate, then run the Python suites with the native core on and off.
set -uo pipefail
rc=0
step() { echo "== $*"; "$@"; local r=$?; echo "rc=$r"; [[ $r == 0 ]] || rc=1; }
(cd rust/crates/pq-shape-prices-rs &&
    step cargo fmt --check &&
    step cargo build --release --locked &&
    step cargo clippy --locked --all-targets -- -D warnings &&
    step cargo test --locked) || rc=1
cp "$CARGO_TARGET_DIR/release/pq-shape-prices-rs" "$OUT/pq-shape-prices-rs"
sha=$(sha256sum "$OUT/pq-shape-prices-rs" | cut -d' ' -f1)
echo "$sha" > "$OUT/binary.sha256"
consumers=(tests/test_shape_runtime_prices.py tests/test_canonical_consumer_join.py tests/test_pact_allocator_replay.py
           tests/test_pact_constrained.py tests/test_json_profile_route_2651_cli_status_reports.py
           tests/test_architecture_doc.py tests/test_docs_staleness.py)
echo "== native on: parity suite (${PQ_SHAPE_PRICES_RS_CASES:-300} cases each) and every consumer"
PQ_SHAPE_PRICES_RS=$OUT/pq-shape-prices-rs PQ_SHAPE_PRICES_RS_SHA256=$sha \
    step tools/flux/run_tests.sh "$OUT/pytest-native" tests/test_shape_prices_rs.py "${consumers[@]}"
echo "== native off: the reference alone"
step tools/flux/run_tests.sh "$OUT/pytest-reference" tests/test_shape_prices_rs.py "${consumers[@]}"
exit $rc
