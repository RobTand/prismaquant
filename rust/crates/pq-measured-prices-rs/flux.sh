#!/usr/bin/env bash
# Run a pq-measured-prices-rs step in a Flux job on the exact PUSHED head.
#   flux.sh LABEL MODE        MODE: lock | check | red | decline | bench | regen | static
# Receipts go to /mnt/shared/flux-jobs/LABEL. BASE_REV (default origin/main) is the "before" tree.
set -euo pipefail
crate=rust/crates/pq-measured-prices-rs
if [[ -n ${FLUX_JOB_ID:-} ]]; then
    repo=$1 head=$2 base=$3 mode=$4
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
    export TMPDIR=$scratch PYTHONDONTWRITEBYTECODE=1 PYTHONSAFEPATH=1
    export CARGO_HOME=/home/rob/.cargo RUSTUP_HOME=/home/rob/.rustup
    export CARGO_TARGET_DIR=/mnt/shared/flux-jobs/pq-5646-target
    export PATH=/home/rob/.cargo/bin:/usr/local/bin:/usr/bin:/bin
    for tree in head base; do
        git clone --quiet --shared --no-checkout "$repo" "$scratch/$tree"
        git -C "$scratch/$tree" checkout --quiet --detach "${!tree}"
        git -C "$scratch/$tree" rev-parse HEAD | tee "$OUT/$tree.sha"
    done
    hostname | tee "$OUT/host.txt"; date -u +%FT%TZ | tee "$OUT/start-utc.txt"; cat /proc/loadavg | tee "$OUT/loadavg-start.txt"
    cd "$scratch/head"
    manifest=$crate/Cargo.toml
    python=$(tools/flux/test_venv.sh)/bin/python
    rustc --version | tee "$OUT/rustc.txt"
    build() { cargo build --release --locked --offline --manifest-path "$manifest"; }
    export_kernel() {
        export PRISMAQUANT_MEASURED_PRICES_RS=$CARGO_TARGET_DIR/release/pq-measured-prices-rs
        PRISMAQUANT_MEASURED_PRICES_RS_SHA256=$(sha256sum "$PRISMAQUANT_MEASURED_PRICES_RS" | cut -d' ' -f1)
        export PRISMAQUANT_MEASURED_PRICES_RS_SHA256
        cp "$PRISMAQUANT_MEASURED_PRICES_RS" "$OUT/"; echo "$PRISMAQUANT_MEASURED_PRICES_RS_SHA256" > "$OUT/binary.sha256"
    }
    suite=(tests/test_measured_prices_rs.py tests/test_measured_runtime_prices.py tests/test_runtime_rank_resources.py
           tests/test_shape_runtime_prices.py tests/test_prefill_frontier.py tests/test_prefill_frontier_dispersion.py
           tests/test_native_receipt_table.py tests/test_runtime_provenance.py tests/test_native_receipt_table_routed.py
           tests/test_architecture_doc.py tests/test_docs_staleness.py tests/test_bazel_build_files.py)
    case $mode in
    lock)
        cargo generate-lockfile --manifest-path "$manifest"
        cp "$crate/Cargo.lock" "$OUT/Cargo.lock"
        cargo build --release --locked --manifest-path "$manifest"
        cargo test --release --locked --manifest-path "$manifest" ;;
    check)
        cargo fmt --check --manifest-path "$manifest"
        cargo clippy --locked --offline --all-targets --manifest-path "$manifest" -- -D warnings
        cargo test --release --locked --offline --manifest-path "$manifest"
        build
        "$python" -m pytest -q -p no:cacheprovider "${suite[@]}" 2>&1 | tee "$OUT/pytest-python-reference.log"
        # The same suite again with the kernel configured, so every table and bootstrap goes through it.
        export_kernel
        "$python" -m pytest -q -p no:cacheprovider "${suite[@]}" 2>&1 | tee "$OUT/pytest-kernel.log"
        PYTHONPATH=$PWD "$python" "$crate/differential.py" | tee "$OUT/differential.json"
        PYTHONPATH=$PWD "$python" -O "$crate/differential.py" | tee "$OUT/differential-O.json" ;;
    red)
        # The new test must fail on the base tree (no bridge module) and pass on the head.
        cp tests/test_measured_prices_rs.py "$scratch/base/tests/"
        rc=0; (cd "$scratch/base" && "$python" -m pytest -q -p no:cacheprovider tests/test_measured_prices_rs.py) > "$OUT/red-base.log" 2>&1 || rc=$?
        echo "$rc" > "$OUT/red-base.exit"; test "$rc" != 0
        "$python" -m pytest -q -p no:cacheprovider tests/test_measured_prices_rs.py 2>&1 | tee "$OUT/green-head.log" ;;
    decline)
        # A stand-in that declines everything, under normal, -O and zero-case runs: the head's differential must fail all three.
        cat > "$scratch/decline-kernel" <<STANDIN
#!$python
import json, sys
sys.stdin.read()
print(json.dumps({"schema": "prismaquant.measured_prices.result.v1", "status": "decline", "reason": "stand-in"}))
STANDIN
        chmod +x "$scratch/decline-kernel"
        export PRISMAQUANT_MEASURED_PRICES_RS=$scratch/decline-kernel
        PRISMAQUANT_MEASURED_PRICES_RS_SHA256=$(sha256sum "$scratch/decline-kernel" | cut -d' ' -f1); export PRISMAQUANT_MEASURED_PRICES_RS_SHA256
        diff_run() { # tree label interpreter-flag cases
            local rc=0
            (cd "$scratch/$1" && PYTHONPATH=$PWD "$python" $3 "$scratch/$1/$crate/differential.py" --cases "$4" && echo differential passed) \
                > "$OUT/decline-$1-$2.log" 2>&1 || rc=$?
            echo "$rc" > "$OUT/decline-$1-$2.exit"
        }
        for tree in base head; do
            diff_run $tree normal "" 20
            diff_run $tree O -O 20
            diff_run $tree zero-cases "" 0
        done ;;
    bench)
        build; export_kernel
        kernel_pin=$PRISMAQUANT_MEASURED_PRICES_RS_SHA256 kernel=$PRISMAQUANT_MEASURED_PRICES_RS
        unset PRISMAQUANT_MEASURED_PRICES_RS PRISMAQUANT_MEASURED_PRICES_RS_SHA256
        bench=$scratch/head/$crate/bench.py
        run() { # tree label env-flag op args...
            local tree=$1 label=$2 flag=$3; shift 3
            if [[ $flag == kernel ]]; then
                PRISMAQUANT_MEASURED_PRICES_RS=$kernel PRISMAQUANT_MEASURED_PRICES_RS_SHA256=$kernel_pin \
                    PYTHONPATH=$tree "$python" "$bench" "$@" > "$OUT/bench-$label.json"
            else
                PYTHONPATH=$tree "$python" "$bench" "$@" > "$OUT/bench-$label.json"
            fi
        }
        for rows in 16 128; do
            run "$scratch/base" "before-bootstrap-$rows" python bootstrap --rows "$rows" --repeats 5
            run "$scratch/head" "after-bootstrap-$rows" kernel bootstrap --rows "$rows" --repeats 5
        done
        run "$scratch/base" before-roundtrip python roundtrip --repeats 20
        run "$scratch/head" after-roundtrip kernel roundtrip --repeats 20
        # The kernel's own peak RSS and CPU: rusage of a child counts its pre-exec image, so time the binary itself.
        printf '#!/bin/sh\nexec /usr/bin/time -f "%%e s wall %%U s user %%S s sys %%M KB peak RSS" -a -o "%s" "%s"\n' \
            "$OUT/kernel-time.txt" "$kernel" > "$scratch/timed-kernel.sh"
        chmod +x "$scratch/timed-kernel.sh"
        PRISMAQUANT_MEASURED_PRICES_RS=$scratch/timed-kernel.sh PRISMAQUANT_MEASURED_PRICES_RS_SHA256=$(sha256sum "$scratch/timed-kernel.sh" | cut -d' ' -f1) \
            PYTHONPATH=$scratch/head "$python" "$bench" bootstrap --rows 128 --repeats 3 > "$OUT/bench-after-timed-128.json"
        # In-process profile of one 16-row call: where the time goes before and after.
        PYTHONPATH=$scratch/base "$python" -m cProfile -s tottime "$bench" bootstrap --rows 16 --repeats 1 > "$OUT/profile-before.txt"
        PRISMAQUANT_MEASURED_PRICES_RS=$kernel PRISMAQUANT_MEASURED_PRICES_RS_SHA256=$kernel_pin PYTHONPATH=$scratch/head \
            "$python" -m cProfile -s tottime "$bench" bootstrap --rows 16 --repeats 1 > "$OUT/profile-after.txt" ;;
    regen)
        "$python" tools/bazel/build_files.py
        git status --short | tee "$OUT/regen-status.txt"; git diff > "$OUT/regen.patch" ;;
    static)
        export PATH=$(dirname "$python"):$PATH
        GATE_BASE=$base GATE_HEAD=$head tools/ci/static_checks.sh 2>&1 | tee "$OUT/static_checks.log"
        "$python" tools/bazel/build_files.py --check 2>&1 | tee "$OUT/build_files_check.log"
        git -C "$repo" merge-tree --write-tree "$base" "$head" | tee "$OUT/merge-tree.txt" ;;
    *) echo "unknown mode $mode" >&2; exit 2 ;;
    esac
    date -u +%FT%TZ | tee "$OUT/end-utc.txt"; cat /proc/loadavg | tee "$OUT/loadavg-end.txt"
    exit
fi
label=${1:?usage: flux.sh LABEL MODE} mode=${2:?mode}
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
head=$(git -C "$repo" rev-parse HEAD)
base=$(git -C "$repo" rev-parse "${BASE_REV:-origin/main}")
git -C "$repo" merge-base --is-ancestor "$head" "refs/remotes/origin/prismaquant-5646-pq-measured-prices-rs" ||
    { echo "push $head to origin first" >&2; exit 1; }
out=/mnt/shared/flux-jobs/$label
mkdir "$out"
cp /mnt/shared/flux-migration/INSTANCE "$out/instance.txt"
cp "$0" "$out/payload.sh"
read -r prefix _ < "$out/instance.txt"
export PATH="$prefix/install/bin:$prefix/deps/bin:/usr/bin:/bin" LD_LIBRARY_PATH="$prefix/install/lib:$prefix/deps/lib"
export FLUX_URI FLUX_F58_FORCE_ASCII=1
FLUX_URI=$(/mnt/shared/flux-migration/flux-uri.sh)
flux submit -n1 --resources-shape="slot/[core=${CORES:-2};memory=${MEM:-6}]" --requires=x86_64 \
    -t "${WALL:-30m}" --job-name="$label" --cwd="$out" --input=/dev/null '--env=-*' \
    --env=HOME=/home/rob --env=PATH=/usr/bin:/bin --env=OUT="$out" --env=FLUX_F58_FORCE_ASCII=1 \
    --env=OMP_NUM_THREADS=1 --env=OPENBLAS_NUM_THREADS=1 --env=MKL_NUM_THREADS=1 \
    --env=CARGO_BUILD_JOBS="${CORES:-2}" \
    --output="$out/stdout" --error="$out/stderr" \
    /bin/bash "$out/payload.sh" "$repo" "$head" "$base" "$mode" > "$out/jobid"
id=$(cat "$out/jobid")
echo "job=$id receipts=$out head=$head"
rc=0
flux job status --json --exception-exit-code=125 "$id" > "$out/status.json" || rc=$?
echo "$rc" > "$out/flux-exit-code.txt"
flux job eventlog "$id" > "$out/eventlog.txt"
flux job info "$id" R > "$out/R.json"
tail -n 40 "$out/stdout" "$out/stderr"
exit "$rc"
