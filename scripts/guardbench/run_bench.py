"""Run `run.py` and fail loudly. Upstream run.py logs "combination failed ... skipping this combination" and still
exits 0, so a broken model x dataset looks like a success. This wrapper (upstream run.py is untouched):

  * takes the same --data / --model / --work-dir (any other argument is passed through to run.py);
  * runs run.py, echoing its output;
  * checks that EVERY requested combination wrote a fresh <model>_<dataset>_metrics.json, and scans the output for
    "combination failed";
  * prints one line, `OK 4/4` or `FAILED 1/4: <model> x <data> (<first error line>)`, and exits non-zero on any failure.

    python scripts/guardbench/run_bench.py --data GUARD_POPE_MEVA --model InternVL3_5-1B-S0 InternVL3_5-1B-S1R \
        --work-dir "$GUARD_WORK_DIR"
"""
from __future__ import annotations
import argparse
import itertools
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FAILED_RE = re.compile(r"Model (\S+) x Dataset (\S+)(?: \((\S+)\))? combination failed: (.*?)(?:, skipping this combination\.)?\s*$")


def _fresh_metrics(work: Path, model: str, data: str, since: float) -> bool:
    for f in (work / model).rglob(f"{model}_{data}_metrics.json") if (work / model).is_dir() else []:
        if f.stat().st_mtime >= since:       # a file from an earlier run must not hide a failure now
            return True
    return False


def check(work: Path, models, datas, output: str, since: float):
    """[(model, data, why)] for every combination that did not produce fresh metrics, plus the combos run.py named."""
    logged = {}
    for line in output.splitlines():
        m = FAILED_RE.search(line)
        if m:
            logged[(m.group(1), m.group(2))] = m.group(4)
            if m.group(3):
                logged[(m.group(1), m.group(3))] = m.group(4)
    bad = []
    for model, data in itertools.product(models, datas):
        if (model, data) in logged:
            bad.append((model, data, logged[(model, data)]))
        elif not _fresh_metrics(work, model, data, since):
            bad.append((model, data, "no fresh metrics file was written"))
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--model", nargs="+", required=True)
    ap.add_argument("--work-dir", default=os.environ.get("GUARD_WORK_DIR") or "./outputs")
    a, extra = ap.parse_known_args(argv)
    work = Path(a.work_dir)
    env = dict(os.environ)
    if env.get("GUARD_WORK_DIR") and Path(env["GUARD_WORK_DIR"]).resolve() != work.resolve():
        print(f"note: $GUARD_WORK_DIR ({env['GUARD_WORK_DIR']}) differs from --work-dir ({work}); using --work-dir for both",
              file=sys.stderr)
    env["GUARD_WORK_DIR"] = str(work)
    since = time.time() - 1                  # 1 s of slack for coarse filesystem timestamps
    cmd = [sys.executable, "run.py", "--data", *a.data, "--model", *a.model, "--work-dir", str(work), *extra]
    p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    lines = []
    for line in p.stdout:
        sys.stdout.write(line)
        lines.append(line)
    rc = p.wait()
    output = "".join(lines)
    total = len(a.model) * len(a.data)
    bad = check(work, a.model, a.data, output, since)
    if rc != 0 and not bad:
        bad = [("run.py", "-", f"exited with code {rc}")]
    if bad:
        model, data, why = bad[0]
        first = why.strip().splitlines()[0] if why.strip() else "unknown error"
        print(f"FAILED {len(bad)}/{total}: {model} x {data} ({first})", end="")
        print("" if len(bad) == 1 else f"  [+{len(bad) - 1} more: " + "; ".join(f"{m} x {d}" for m, d, _ in bad[1:]) + "]")
        return 1
    print(f"OK {total}/{total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
