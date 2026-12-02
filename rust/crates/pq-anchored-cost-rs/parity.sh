#!/usr/bin/env bash
# Runs inside a flux.sh job at the repo root: build the cdylib, then run the anchored-cost
# tests once per engine. The rust pass must report zero skipped tests (the library ran).
set -euo pipefail
crate=rust/crates/pq-anchored-cost-rs
cargo build --locked --release --manifest-path $crate/Cargo.toml
cp "$CARGO_TARGET_DIR/release/libpq_anchored_cost_rs.so" "$OUT/"
export PQ_ANCHORED_COST_RS_LIB=$OUT/libpq_anchored_cost_rs.so
PQ_ANCHORED_COST_RS_SHA256=$(sha256sum "$PQ_ANCHORED_COST_RS_LIB" | cut -d' ' -f1)
export PQ_ANCHORED_COST_RS_SHA256
echo "library sha256=$PQ_ANCHORED_COST_RS_SHA256"
V=$(bash tools/flux/test_venv.sh)
tests=(tests/test_anchored_cost_rs.py tests/test_anchored_cost.py tests/test_anchored_aura_admission.py
       tests/test_stock_anchored_cost.py)
for engine in python rust; do
    echo "== engine=$engine"
    PQ_ANCHORED_COST_ENGINE=$engine "$V/bin/python" -m pytest -q -p no:cacheprovider -n 4 -rfEs -s \
        --basetemp="$TMPDIR/basetemp-$engine" "${tests[@]}"
done
