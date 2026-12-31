#!/bin/bash
# The merge gate's checks that execute no test: generated inputs (BUILD files, requirements), the queue policy and
# the graph impact with its recorded baseline. The gate's Graph impact job runs this script. Before the `queue` label,
# run it on the PR head merged with the current main: tools/ci/static_checks.sh --merge-main
set -Eeuo pipefail
export PYTHONSAFEPATH=1  # Cache keys assume that the script directory cannot hide standard library modules.
if [ "${1:-}" = --merge-main ]; then
  git fetch -q origin main
  tree="$(mktemp -d "${TMPDIR:-$HOME/tmp}/static-checks-XXXXXX")"
  git worktree add -q --detach "$tree" HEAD
  trap 'git worktree remove --force "$tree"' EXIT
  git -C "$tree" -c user.name=checks -c user.email=checks@example.invalid merge -q --no-edit origin/main
  cd "$tree"
  export GATE_BASE=origin/main GATE_GRAPH_BASE_MODE=batch
fi
GATE_BASE="$(git rev-parse --verify --end-of-options "${GATE_BASE:?GATE_BASE names the base commit}^{commit}")"
[ -z "${UV:-}" ] || PATH="$(dirname "$UV"):$PATH"  # a sandbox can name uv without putting it on PATH
work="$(mktemp -d "${RUNNER_TEMP:-${TMPDIR:-$HOME/tmp}}/static-checks-XXXXXX")"
status=0 jobs=() cores="$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)"
[ "$cores" -gt 1 ] || export GRAPH_IMPACT_CACHE="${GRAPH_IMPACT_CACHE-$work/cache}"
check() { if [ "$cores" -gt 1 ]; then "$@" & jobs+=($!); else "$@" || status=1; fi; }
head="$(git rev-parse HEAD)"
check python tools/ci/test_growth.py "$GATE_BASE" "$head"
check python tools/ci/gate_select.py --base "$GATE_BASE" --head "$head" --mode full --check
check python tools/ci/graph_impact_pq.py --write base --snapshots "$work"
check python -c '
import sys
sys.path.append(".")
from tools.ci import bazel_generated, graph_impact_pq
sys.exit(graph_impact_pq.main(sys.argv[1:], check_generated=bazel_generated.check_generated))
' --write head --snapshots "$work"
for job in "${jobs[@]}"; do wait "$job" || status=1; done
[ "$status" = 0 ] && python tools/ci/graph_impact_pq.py --snapshots "$work" || status=1
rm -rf "$work"
exit "$status"
