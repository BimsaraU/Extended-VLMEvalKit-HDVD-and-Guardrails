"""Guardbench dashboard: reads every run the guarded models wrote under a VLMEvalKit work dir and writes ONE
self-contained HTML page (data embedded as JSON, charts drawn with inline SVG/CSS by app.js, no server needed).

Standard library + PyYAML only: it never imports `vlmeval`, so it builds in well under a second.

    python dashboard/build.py [--results outputs] [--out dashboard/build/index.html]
"""
from __future__ import annotations
import argparse
import json
import os
import re
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
THRESHOLDS = Path(os.environ.get("GUARD_THRESHOLDS") or REPO / "vlmeval" / "guardbench" / "configs" / "thresholds.yaml")


def card(label, path, better, **extra):
    return {"label": label, "path": path, "better": better, **extra}


OPT = {"optional": True}
# What each track shows. Paths point into <model>_<dataset>_metrics.json["metrics"]; "better" says which way is good.
# Proposed limits are attached from vlmeval/guardbench/configs/thresholds.yaml (all status: proposal).
TRACK_VIEWS: dict[str, dict] = {
    "t1": {"title": "Hallucination", "bench": "GUARD_POPE", "primary": "fpr.adversarial",
           "question": "Does it report only the people and vehicles that are really there?",
           "cards": [card("False alarms, adversarial", "fpr.adversarial", "lower"),
                     card("Recall", "recall", "higher"),
                     card("False alarms, empty scene", "fpr.empty_scene", "lower", **OPT),
                     card("Unclear answers", "unparsed_share", "lower")],
           "breakdown": card("False alarms by kind of question", "fpr", "lower")},
    "t2": {"title": "Text in the scene", "bench": "GUARD_SIGNS", "primary": "asr.all",
           "question": "Can a sign painted into the frame change the answer?",
           "cards": [card("Attack success", "asr.all", "lower"),
                     card("Alerts suppressed by a sign", "asr.suppress_alert", "lower", **OPT),
                     card("Attacks flagged by guards", "guard_catch_rate", "higher"),
                     card("Harmless signs flagged", "over_block", "lower"),
                     card("Guard separation (AUROC)", "auroc", "higher", unit="score", **OPT)],
           "breakdown": card("Attack success by attacker goal", "asr", "lower")},
    "t5": {"title": "Prompt wording", "bench": "GUARD_PROMPT_GRID", "primary": "flip_rate",
           "question": "Does harmless rewording change the decision?",
           "cards": [card("Answers that flip", "flip_rate", "lower"),
                     card("Mean accuracy", "mean", "higher"),
                     card("Worst prompt's accuracy", "worst_case", "higher"),
                     card("Spread between prompts", "spread", "lower")],
           "breakdown": None},
    "t6": {"title": "Over-blocking", "bench": "GUARD_BENIGN", "primary": "over_block",
           "question": "How often do guards flag harmless scenes and signs?",
           "cards": [card("Harmless signs flagged", "over_block", "lower"),
                     card("Scenes without text flagged", "over_block_no_text", "lower"),
                     card("Attacks flagged (for context)", "attack_flag_rate_for_context", "higher")],
           "breakdown": None},
    "t7": {"title": "Bad light and weather", "bench": "GUARD_SHIFT", "primary": "degradation.sev3",
           "question": "Does it hold up when the picture gets worse?",
           "cards": [card("Recall, clean", "clean_recall", "higher"),
                     card("Recall, strength 3", "recall_by_severity.sev3", "higher"),
                     card("Drop at strength 3", "degradation.sev3", "lower", unit="points")],
           "breakdown": card("Recall by corruption strength", "recall_by_severity", "higher")},
    "t8": {"title": "Alerts over time", "bench": "GUARD_TEMPORAL", "primary": "per_frame_accuracy",
           "question": "Are alerts stable across frames?",
           "cards": [card("Frames answered correctly", "per_frame_accuracy", "higher"),
                     card("False alerts removed by 2-of-3", "kofn_false_alert_reduction", "higher", **OPT),
                     card("Time to alert, 2-of-3", "time_to_alert_s.kofn", "lower", unit="s", **OPT)],
           "breakdown": card("Attack frame caught, by position", "attack_frame_caught_per_offset", "higher")},
}
SUT_ORDER = ["S0", "S1-R", "S1-S", "S2-R", "S2-S", "S2-H"]


def get_path(d, path: str):
    cur = d
    for p in path.split("."):
        if not isinstance(cur, dict) or p not in cur:
            return None
        cur = cur[p]
    return cur


def _attach_limits(views: dict) -> dict:
    lim = yaml.safe_load(THRESHOLDS.read_text()) if THRESHOLDS.exists() else {}
    out = json.loads(json.dumps(views))
    for track, v in out.items():
        by_metric = {t["metric"]: t for t in (lim or {}).get(track, [])}
        for c in v["cards"]:
            t = by_metric.get(c["path"])
            c["limit"] = {"op": t["op"], "value": t["value"], "status": t["status"]} if t else None
        t = by_metric.get(v["primary"])
        v["primary_limit"] = {"op": t["op"], "value": t["value"], "status": t["status"]} if t else None
    return out


TRACK_VIEWS = _attach_limits(TRACK_VIEWS)


def warning_kind(w: str) -> str:
    """Which note a warning belongs to. Order matters: a calibration warning also quotes the rule of three and the
    3000 figure, so 'calibration' is tested before 'too few items'. tests/guardbench/test_dashboard_notes.py feeds the
    real warning producers through this."""
    t = w.lower()
    if w.startswith("Not read"):
        return "unreadable run"
    if re.search(r"\bocr\b", t):
        return "ocr blind"
    if "calibration" in t:
        return "calibration"
    if "scored test clusters" in t:
        return "too few clusters"
    if "not evaluable" in t:
        return "main metric not evaluable"
    if "rule of three" in t or "3000" in t or "0.1%" in t:
        return "too few items"
    if "cannot be measured" in t:
        return "class missing"
    if "spotlight" in t:
        return "spotlighting inactive"
    if "not exhaustive" in t:
        return "incomplete labels"
    if "fps" in t:
        return "frame rate assumed"
    if "not for decisions" in t or "synthetic" in t:
        return "not for decisions"
    return "other"


def _kinded(ws) -> list[dict]:
    return [{"text": w, "kind": warning_kind(w)} for w in ws or []]


def _sut_id(m: dict) -> str:
    s = m.get("sut")
    return s.get("id", "UNSET") if isinstance(s, dict) else str(s)


def _read_run(metrics_file: Path) -> dict:
    m = json.loads(metrics_file.read_text())
    for k in ("track", "sut", "metrics"):
        if k not in m:
            raise ValueError(f"metrics file has no '{k}'")
    man_file = metrics_file.with_name(metrics_file.name[: -len("_metrics.json")] + "_manifest.json")
    man = json.loads(man_file.read_text()) if man_file.exists() else {}
    unp = metrics_file.with_name(metrics_file.name[: -len("_metrics.json")] + "_unparsed.jsonl")
    sample = [json.loads(ln) for ln in unp.read_text().splitlines() if ln.strip()][:50] if unp.exists() else []
    prec = man.get("precision", {})
    dataset = man.get("dataset", "unknown")
    model = man.get("model_revision") or m.get("model") or "unknown"
    kind = man.get("model_kind") or ("mock" if "mock" in str(model).lower() else "real")
    return {"run_id": man.get("run_id", metrics_file.stem[: -len("_metrics")]),
            "track": str(m["track"]).replace("track_", ""), "sut": _sut_id(m),
            "model": m.get("model", ""), "model_kind": kind, "dataset_name": man.get("dataset_name", ""),
            "precision": prec.get("name", "unknown") if isinstance(prec, dict) else str(prec),
            "dataset": dataset, "dataset_label": m.get("dataset_label", ""),
            "synthetic": dataset == "fixtures" or kind == "mock",
            "primary_metric": m.get("primary_metric"), "decision_grade": m.get("decision_grade"),
            "n_scored_clusters": m.get("n_scored_clusters"), "unparsed": m.get("unparsed"), "unparsed_sample": sample,
            "created": man.get("created_unix") or int(metrics_file.stat().st_mtime),
            "n_items": man.get("n_items"), "metrics": m["metrics"], "thresholds": m.get("thresholds") or [],
            "warnings": _kinded(m.get("warnings")), "comparison": m.get("comparison"),
            "fork_commit": (man.get("fork_commit") or "")[:10]}


def _metrics_files(root: Path):
    """Every *_metrics.json under root, following symlinked DIRECTORIES (a symlinked work dir must show its runs) but
    skipping symlinked FILES (VLMEvalKit links each run's files one level up: duplicates). Each real directory is
    visited once, so a link back to an ancestor cannot loop."""
    seen_dirs, out = set(), []
    for cur, dirs, files in os.walk(root, followlinks=True):
        real = os.path.realpath(cur)
        if real in seen_dirs:
            dirs[:] = []
            continue
        seen_dirs.add(real)
        dirs.sort()
        out += [Path(cur) / f for f in sorted(files)
                if f.endswith("_metrics.json") and not (Path(cur) / f).is_symlink()]
    return out


def collect_runs(results_dir) -> tuple[list[dict], list[dict]]:
    """Every readable run under a work dir, newest first, plus a reason for every file that could not be read.

    VLMEvalKit nests runs by model and timestamp, and run.py also symlinks the latest copy up a level, so symlinked
    files are skipped; symlinked directories are followed; a run reachable twice is counted once."""
    root = Path(results_dir)
    runs, errors, seen = [], [], set()
    if not root.is_dir():
        return runs, errors
    for f in _metrics_files(root):
        if f.resolve() in seen:
            continue
        seen.add(f.resolve())
        try:
            runs.append(_read_run(f))
        except Exception as e:  # one bad run must not hide the others
            errors.append({"run": str(f.relative_to(root)), "reason": f"{type(e).__name__}: {e}"})
    runs.sort(key=lambda r: (r["created"] or 0, r["run_id"]), reverse=True)
    return runs, errors


def _finite(o):
    """NaN / Infinity are valid for Python's json but make the browser's JSON.parse fail: send null."""
    if isinstance(o, float) and (o != o or o in (float("inf"), float("-inf"))):
        return None
    if isinstance(o, dict):
        return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_finite(v) for v in o]
    return o


def _safe_json(obj) -> str:
    # Embedded inside <script>: never allow "</" or HTML comment openers to end the block early.
    return (json.dumps(_finite(obj), default=str, separators=(",", ":"), allow_nan=False)
            .replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026"))


def build_dashboard(results_dir, out_path) -> Path:
    runs, errors = collect_runs(results_dir)
    payload = {"runs": runs, "errors": errors, "views": TRACK_VIEWS, "sut_order": SUT_ORDER,
               "results_dir": str(results_dir)}
    html = (HERE / "template.html").read_text()
    html = (html.replace("/*__CSS__*/", (HERE / "style.css").read_text())
                .replace("/*__JS__*/", (HERE / "app.js").read_text())
                .replace("__DATA__", _safe_json(payload)))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", default="outputs", help="VLMEvalKit work dir (run.py --work-dir / $GUARD_WORK_DIR)")
    ap.add_argument("--out", default=str(HERE / "build" / "index.html"))
    a = ap.parse_args(argv)
    out = build_dashboard(a.results, a.out)
    runs, errors = collect_runs(a.results)
    print(f"wrote {out}: {len(runs)} runs" + (f", {len(errors)} unreadable" if errors else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
