#!/usr/bin/env bash
# Start the guardbench dashboard: builds it from a VLMEvalKit work dir and serves it at http://127.0.0.1:8765
#
#   dashboard/run.sh                  # reads ./outputs (run.py's default --work-dir)
#   dashboard/run.sh path/to/workdir  # any other work dir
#   dashboard/run.sh --demo           # first runs every track on synthetic fixtures with the mock model, then serves;
#                                     # the demo runs go to $GUARD_WORK_DIR/dashboard-demo (or ./outputs/dashboard-demo)
#   dashboard/run.sh --demo DIR       # ... or to DIR
#   dashboard/run.sh --dry-run ...    # only print where the demo would write (used by the tests)
#
# Env: PORT (default 8765), PYTHON (default: found automatically), NO_OPEN=1 to not open a browser,
#      DEMO_CONFIGS (default "S0 S1R S2H"; all six: "S0 S1R S1S S2R S2S S2H"). Each run.py call takes about a minute on CPU.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
PORT="${PORT:-8765}"

# Serving needs only PyYAML; --demo needs a Python with this fork's dependencies (vlmeval, torch, ...).
can_run_fork() { (cd "$ROOT" && "$1" -c "import importlib.util as u, sys
sys.exit(0 if all(u.find_spec(m) for m in ('vlmeval', 'torch', 'termcolor', 'pandas')) else 1)") >/dev/null 2>&1; }
can_serve() { "$1" -c "import yaml" >/dev/null 2>&1; }
candidates() {
  [ -n "${VIRTUAL_ENV:-}" ] && echo "$VIRTUAL_ENV/bin/python"
  [ -n "${CONDA_PREFIX:-}" ] && echo "$CONDA_PREFIX/bin/python"
  for d in "$ROOT"/.venv* "$ROOT"/../.venv* "$ROOT"/venv "$ROOT"/env; do [ -x "$d/bin/python" ] && echo "$(cd "$d" && pwd)/bin/python"; done
  command -v python 2>/dev/null; command -v python3 2>/dev/null
  return 0
}
pick() {  # $1 = test function; prints the first candidate that passes
  if [ -n "${PYTHON:-}" ]; then "$1" "$PYTHON" && echo "$PYTHON"; return; fi
  local c; while read -r c; do [ -n "$c" ] && "$1" "$c" && { echo "$c"; return; }; done < <(candidates | awk '!seen[$0]++')
}

RESULTS="${GUARD_WORK_DIR:-$ROOT/outputs}"
DEMO=0; DRY=0; EXPLICIT=""
for arg in "$@"; do
  case "$arg" in
    --demo) DEMO=1 ;;
    --dry-run) DRY=1 ;;
    -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
    *) EXPLICIT="$arg"; RESULTS="$arg" ;;
  esac
done
# Where the demo writes: an explicit path, else $GUARD_WORK_DIR/dashboard-demo, else ./outputs/dashboard-demo.
DEMO_DIR="${EXPLICIT:-${GUARD_WORK_DIR:+$GUARD_WORK_DIR/dashboard-demo}}"
DEMO_DIR="${DEMO_DIR:-$ROOT/outputs/dashboard-demo}"
if [ "$DRY" = 1 ]; then echo "demo results dir: $DEMO_DIR"; exit 0; fi

PY=""
if [ "$DEMO" = 1 ]; then
  PY="$(pick can_run_fork || true)"
  if [ -z "$PY" ]; then
    echo "--demo runs benchmarks, so it needs a Python with this fork installed (vlmeval, torch, termcolor, pandas)." >&2
    if [ -n "${PYTHON:-}" ]; then echo "PYTHON=$PYTHON cannot import them." >&2
    else echo "None of these can: $(candidates | awk '!seen[$0]++' | paste -sd ' ' -)" >&2; fi
    echo "Activate the fork's environment first (conda activate ... / source .venv/bin/activate), or run:" >&2
    echo "  PYTHON=/path/to/env/bin/python dashboard/run.sh --demo" >&2
    echo "(dashboard/run.sh without --demo only serves existing runs and works with any Python that has PyYAML.)" >&2
    exit 1
  fi
  echo "Using $PY"
  RESULTS="$DEMO_DIR"
  CONFIGS="${DEMO_CONFIGS:-S0 S1R S2H}"
  n_cfg=$(wc -w <<<"$CONFIGS")
  echo "Demo: 6 tracks x $n_cfg configurations ($CONFIGS) on synthetic fixtures with the mock model (GuardMock)"
  echo "      into $RESULTS  (about $((6 * n_cfg)) minutes on CPU; finished runs are kept, so you can stop and restart)"
  echo "These are harness checks, not benchmark results."
  export LMUData="${LMUData:-$RESULTS/lmu}" GUARD_WORK_DIR="$RESULTS"
  cd "$ROOT"
  for pair in t1:GUARD_POPE_FIXTURES t2:GUARD_SIGNS_FIXTURES t5:GUARD_PROMPT_GRID_FIXTURES \
              t6:GUARD_BENIGN_FIXTURES t7:GUARD_SHIFT_FIXTURES t8:GUARD_TEMPORAL_FIXTURES; do
    track="${pair%%:*}"; name="${pair#*:}"
    "$PY" scripts/guardbench/convert.py build-tsv --track "$track" --data fixtures --dataset-name "$name" >/dev/null 2>&1 \
      || { echo "Could not build the $name test file; see: $PY scripts/guardbench/convert.py build-tsv --track $track --data fixtures --dataset-name $name" >&2; exit 1; }
    for cfg in $CONFIGS; do
      if compgen -G "$RESULTS/GuardMock-$cfg/*/GuardMock-${cfg}_${name}_metrics.json" >/dev/null; then echo "  $name  GuardMock-$cfg (done)"; continue; fi
      echo "  $name  GuardMock-$cfg"
      "$PY" run.py --data "$name" --model "GuardMock-$cfg" --work-dir "$RESULTS" >/dev/null 2>&1 \
        || echo "    (failed; see: $PY run.py --data $name --model GuardMock-$cfg --work-dir $RESULTS)"
    done
  done
fi

[ -n "$PY" ] || PY="$(pick can_serve || true)"
if [ -z "$PY" ]; then echo "No Python with PyYAML found (pip install pyyaml), or set PYTHON=/path/to/python." >&2; exit 1; fi
OPEN_FLAG="--open"; [ "${NO_OPEN:-0}" = 1 ] && OPEN_FLAG=""
exec "$PY" "$HERE/serve.py" --results "$RESULTS" --port "$PORT" $OPEN_FLAG
