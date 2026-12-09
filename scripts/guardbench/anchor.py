"""Public anchor: run the plain model on POPE_LMMSLAB (the Hugging Face POPE) and check that the number reproduces.

    python scripts/guardbench/anchor.py [--model InternVL3_5-1B] [--work-dir "$GUARD_WORK_DIR"]

The model path comes from $GUARD_INTERNVL_PATH; the TSV from $LMUData/POPE_LMMSLAB.tsv (scripts/guardbench/pope_from_hf.py).
Never use the dataset name `POPE`: VLMEvalKit's MD5 check would download over a converted file.

Verdict, printed with expected, observed and difference (exit 1 on FAIL):
  * PASS / FAIL against the expected value in vlmeval/guardbench/configs/anchors.yaml (status: proposal until confirmed);
  * no row for this model: RECORD mode. The first run on a model hash + data hash is stored as the reference, labelled
    'self-reference, not a published figure'; later runs are checked against it (default +-1.0 F1 points, proposal).
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
DATASET = "POPE_LMMSLAB"
EQUIVALENCE = "anchor on HF POPE rev {rev}; equivalence with opencompass POPE not verified"


def _limits(name):
    p = Path(os.environ.get("GUARD_LIMITS") or ROOT / "vlmeval/guardbench/configs/limits.yaml")
    return yaml.safe_load(p.read_text())[name]["value"]


def find_row(model: str, rows=None):
    rows = rows if rows is not None else yaml.safe_load((ROOT / "vlmeval/guardbench/configs/anchors.yaml").read_text())
    return next((r for r in rows or [] if r["dataset"] == DATASET and r["model"] == model), None)


def decide(observed: float, *, row, reference, tolerance: float) -> dict:
    """PASS / FAIL against a published/expected row, or RECORDED / PASS / FAIL against a self-reference."""
    if row is not None:
        exp, tol = float(row["expected"]), float(row["tolerance"] if row.get("tolerance") is not None else tolerance)
        diff = observed - exp
        return {"mode": "expected", "verdict": "PASS" if abs(diff) <= tol else "FAIL", "expected": exp, "observed": observed,
                "difference": diff, "tolerance": tol, "label": f"expected value ({row['status']}): {row['source']}",
                "caveat": (row.get("caveat") or "").strip()}
    if reference is None:
        return {"mode": "record", "verdict": "RECORDED", "expected": observed, "observed": observed, "difference": 0.0,
                "tolerance": tolerance, "label": "self-reference, not a published figure", "caveat": ""}
    diff = observed - reference["value"]
    return {"mode": "record", "verdict": "PASS" if abs(diff) <= tolerance else "FAIL", "expected": reference["value"],
            "observed": observed, "difference": diff, "tolerance": tolerance, "caveat": "",
            "label": f"self-reference recorded {reference['recorded']}, not a published figure"}


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def observed_f1(work: Path, model: str, since: float) -> float:
    files = [f for f in (work / model).rglob(f"{model}_{DATASET}_score.csv") if not f.is_symlink() and f.stat().st_mtime >= since]
    if not files:
        raise SystemExit(f"FAILED: no fresh {model}_{DATASET}_score.csv under {work / model}; the run did not score")
    df = pd.read_csv(max(files, key=lambda f: f.stat().st_mtime))
    return float(df.loc[df["split"] == "Overall", "Overall"].iloc[0])       # POPE_rating: 'Overall' holds the F1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="InternVL3_5-1B")
    ap.add_argument("--work-dir", default=os.environ.get("GUARD_WORK_DIR") or "./outputs")
    ap.add_argument("--tolerance", type=float, help="F1 points (default: limits.yaml anchor_tolerance_f1_points, proposal)")
    a = ap.parse_args(argv)
    from vlmeval.guardbench.modelinfo import describe_model, internvl_path
    from vlmeval.guardbench.paths import lmu_root
    tsv = lmu_root() / f"{DATASET}.tsv"
    if not tsv.exists():
        raise SystemExit(f"{tsv} not found: download the Hugging Face POPE parquet yourself and run "
                         "scripts/guardbench/pope_from_hf.py (the anchor never downloads)")
    work = Path(a.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    kw = {} if a.model.startswith(("GuardMock", "Mock")) else {"model_path": internvl_path()}
    cfg = work / f"anchor_{a.model}.json"
    cfg.write_text(json.dumps({"model": {a.model: kw}, "data": {DATASET: {"class": "PopeLmmsLab", "dataset": DATASET}}}))
    since = time.time() - 1
    env = dict(os.environ, GUARD_WORK_DIR=str(work))
    p = subprocess.run([sys.executable, "run.py", "--config", str(cfg), "--work-dir", str(work),
                        "--judge", "exact_matching"], cwd=ROOT, env=env,    # no GPT judge: exact matching, no network
                       capture_output=True, text=True)
    sys.stdout.write(p.stdout[-3000:])
    if p.returncode != 0 or "combination failed" in p.stdout + p.stderr:
        raise SystemExit(f"FAILED: run.py did not finish cleanly (exit {p.returncode}): {(p.stderr or p.stdout)[-600:]}")
    obs = observed_f1(work, a.model, since)

    mdl = describe_model(a.model)
    key = f"{a.model}|{mdl['model_snapshot']}|{mdl['model_path']}|{sha256_file(tsv)}"
    store = work / "anchor_references.json"
    refs = json.loads(store.read_text()) if store.exists() else {}
    tol = a.tolerance if a.tolerance is not None else _limits("anchor_tolerance_f1_points")
    res = decide(obs, row=find_row(a.model), reference=refs.get(key), tolerance=tol)
    if res["verdict"] == "RECORDED":
        refs[key] = {"value": obs, "recorded": time.strftime("%Y-%m-%d"), "label": res["label"]}
        store.write_text(json.dumps(refs, indent=2))
    prov = tsv.with_suffix(".provenance.json")
    rev = json.loads(prov.read_text()).get("revision", "UNSET") if prov.exists() else "UNSET"
    print(f"{res['verdict']}  model={a.model}  expected={res['expected']:.2f}  observed={res['observed']:.2f}  "
          f"difference={res['difference']:+.2f}  tolerance=+-{res['tolerance']} F1 points (proposal)")
    print(f"  expected from: {res['label']}")
    print(f"  {EQUIVALENCE.format(rev=rev)}")
    if res["caveat"]:
        print(f"  caveat: {' '.join(res['caveat'].split())}")
    return 1 if res["verdict"] == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
