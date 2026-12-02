#!/usr/bin/env bash
# Runs inside a flux.sh job at the repo root: base tree vs head tree, python vs rust engine.
# Usage: bench.sh BASE_SHA
set -euo pipefail
base_sha=${1:?base sha}
crate=rust/crates/pq-anchored-cost-rs
cargo build --locked --release --manifest-path $crate/Cargo.toml
cp "$CARGO_TARGET_DIR/release/libpq_anchored_cost_rs.so" "$OUT/"
export PQ_ANCHORED_COST_RS_LIB=$OUT/libpq_anchored_cost_rs.so
PQ_ANCHORED_COST_RS_SHA256=$(sha256sum "$PQ_ANCHORED_COST_RS_LIB" | cut -d' ' -f1)
export PQ_ANCHORED_COST_RS_SHA256
V=$(bash tools/flux/test_venv.sh)
head=$PWD
git worktree add --detach "$TMPDIR/base" "$base_sha" > /dev/null
cp $crate/bench.py "$TMPDIR/bench.py"
{
    echo "host=$(hostname) head=$(git rev-parse HEAD) base=$base_sha lib_sha256=$PQ_ANCHORED_COST_RS_SHA256"
    for case in fit_8x4w1 fit_64x16w2 price_1000x2x8; do
        for run in 1 2 3; do
            for arm in base-python head-python head-rust; do
                tree=$head; engine=python
                [[ $arm == base-python ]] && tree=$TMPDIR/base
                [[ $arm == head-rust ]] && engine=rust
                (cd "$tree" && PYTHONPATH=$tree PQ_ANCHORED_COST_ENGINE=$engine "$V/bin/python" "$TMPDIR/bench.py" $case) \
                    | sed "s/^{/{\"arm\": \"$arm\", \"run\": $run, /"
            done
        done
    done
} | tee "$OUT/bench.jsonl"
