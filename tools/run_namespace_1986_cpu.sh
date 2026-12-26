#!/bin/bash
# Run only as an admitted native payload with private bootstrap destinations.
set -euo pipefail
base=${1:?base interpreter required}
work=${2:?new private work directory required}
shift 2
: "${FLUX_JOB_ID:?native admission required}" "${FLUX_SCRATCH:?native scratch required}"
root=$(git rev-parse --show-toplevel)
job_scratch="$FLUX_SCRATCH/${FLUX_JOB_ID/#ƒ/f}"
"$base" -I -B - "$work" "$job_scratch" "$@" <<'PY'
from pathlib import Path
import sys
work, scratch = map(Path, sys.argv[1:3])
if not work.is_absolute() or work != work.resolve() or not work.is_relative_to(scratch.resolve()) or work == scratch.resolve():
    raise SystemExit('new work directory must be canonical and inside this native job scratch')
if any(not value.startswith('tests/') or value.startswith('-') for value in sys.argv[3:]):
    raise SystemExit('only explicit test selectors are accepted')
PY
mkdir "$work"
export TMPDIR="$work/tmp" PYTHONDONTWRITEBYTECODE=1
mkdir "$TMPDIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=-1
export UV_PROJECT_ENVIRONMENT="$work/venv"
uv sync --project "$root" --python "$base" --frozen --extra test --no-default-groups --no-install-project
py="$work/venv/bin/python"
export PYTHONPATH="$root:$root/tests" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
if [[ $# == 0 ]]; then set -- tests/test_pact_campaign_namespace_1986.py; fi
"$py" -s -B -m pytest -v -o addopts= -p no:cacheprovider -p pytest_timeout --timeout=90 \
  --basetemp="$work/pytest" "$@"
