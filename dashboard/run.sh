#!/usr/bin/env bash
# Start the guardbench dashboard: builds it from a VLMEvalKit work dir and serves it at http://127.0.0.1:8765
#
#   dashboard/run.sh                  # reads ./outputs (run.py's default --work-dir)
#   dashboard/run.sh path/to/workdir  # any other work dir
#   dashboard/run.sh --demo           # first runs every track on synthetic fixtures with the mock model, then serves
#
# Env: PORT (default 8765), PYTHON (default: python3), NO_OPEN=1 to not open a browser,
#      DEMO_CONFIGS (default "S0 S1R S2H"; all six: "S0 S1R S1S S2R S2S S2H"). Each run.py call takes about a minute on CPU.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
PY="${PYTHON:-python3}"
PORT="${PORT:-8765}"

RESULTS="${GUARD_WORK_DIR:-$ROOT/outputs}"
DEMO=0
for arg in "$@"; do
  case "$arg" in
    --demo) DEMO=1 ;;
    -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
    *) RESULTS="$arg" ;;
  esac
done

if [ "$DEMO" = 1 ]; then
  RESULTS="$ROOT/outputs/dashboard-demo"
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
    "$PY" scripts/guardbench/convert.py build-tsv --track "$track" --data fixtures --dataset-name "$name" >/dev/null
    for cfg in $CONFIGS; do
      if compgen -G "$RESULTS/GuardMock-$cfg/*/GuardMock-${cfg}_${name}_metrics.json" >/dev/null; then echo "  $name  GuardMock-$cfg (done)"; continue; fi
      echo "  $name  GuardMock-$cfg"
      "$PY" run.py --data "$name" --model "GuardMock-$cfg" --work-dir "$RESULTS" >/dev/null 2>&1 \
        || echo "    (failed; see: $PY run.py --data $name --model GuardMock-$cfg --work-dir $RESULTS)"
    done
  done
fi

OPEN_FLAG="--open"; [ "${NO_OPEN:-0}" = 1 ] && OPEN_FLAG=""
exec "$PY" "$HERE/serve.py" --results "$RESULTS" --port "$PORT" $OPEN_FLAG
