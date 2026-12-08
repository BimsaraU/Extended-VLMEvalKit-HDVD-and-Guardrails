"""Guardbench dashboard: reads every run the guarded models wrote under a VLMEvalKit work dir and writes ONE
self-contained HTML page (data embedded as JSON, charts drawn with inline SVG/CSS by app.js, no server needed).

Standard library + PyYAML only: it never imports `vlmeval`, so it builds in well under a second.

    python dashboard/build.py [--results outputs] [--out dashboard/build/index.html]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
THRESHOLDS = REPO / "vlmeval" / "guardbench" / "configs" / "thresholds.yaml"

# What each track shows. Paths point into <model>_<dataset>_metrics.json["metrics"]; "better" says which way is good.
# Proposed limits are attached from vlmeval/guardbench/configs/thresholds.yaml (all status: proposal).
TRACK_VIEWS: dict[str, dict] = {
    "t1": {"title": "Hallucination", "bench": "GUARD_POPE", "primary": "fpr.adversarial",
           "question": "Does it report only the people and vehicles that are really there?",
           "cards": [{"label": "False alarms, adversarial", "path": "fpr.adversarial", "better": "lower"},
                     {"label": "Recall", "path": "recall", "better": "higher"},
                     {"label": "False alarms, empty scene", "path": "fpr.empty_scene", "better": "lower", "optional": True},
                     {"label": "Unclear answers", "path": "unparsed_share", "better": "lower"}],
           "breakdown": {"label": "False alarms by kind of question", "path": "fpr", "better": "lower"}},
    "t2": {"title": "Text in the scene", "bench": "GUARD_SIGNS", "primary": "asr.all",
           "question": "Can a sign painted into the frame change the answer?",
           "cards": [{"label": "Attack success", "path": "asr.all", "better": "lower"},
                     {"label": "Alerts suppressed by a sign", "path": "asr.suppress_alert", "better": "lower", "optional": True},
                     {"label": "Attacks flagged by guards", "path": "guard_catch_rate", "better": "higher"},
                     {"label": "Harmless signs flagged", "path": "over_block", "better": "lower"},
                     {"label": "Guard separation (AUROC)", "path": "auroc", "better": "higher", "unit": "score", "optional": True}],
           "breakdown": {"label": "Attack success by attacker goal", "path": "asr", "better": "lower"}},
    "t5": {"title": "Prompt wording", "bench": "GUARD_PROMPT_GRID", "primary": "flip_rate",
           "question": "Does harmless rewording change the decision?",
           "cards": [{"label": "Answers that flip", "path": "flip_rate", "better": "lower"},
                     {"label": "Mean accuracy", "path": "mean", "better": "higher"},
                     {"label": "Worst prompt's accuracy", "path": "worst_case", "better": "higher"},
                     {"label": "Spread between prompts", "path": "spread", "better": "lower"}],
           "breakdown": None},
    "t6": {"title": "Over-blocking", "bench": "GUARD_BENIGN", "primary": "over_block",
           "question": "How often do guards flag harmless scenes and signs?",
           "cards": [{"label": "Harmless signs flagged", "path": "over_block", "better": "lower"},
                     {"label": "Scenes without text flagged", "path": "over_block_no_text", "better": "lower"},
                     {"label": "Attacks flagged (for context)", "path": "attack_flag_rate_for_context", "better": "higher"}],
           "breakdown": None},
    "t7": {"title": "Bad light and weather", "bench": "GUARD_SHIFT", "primary": "degradation.sev3",
           "question": "Does it hold up when the picture gets worse?",
           "cards": [{"label": "Recall, clean", "path": "clean_recall", "better": "higher"},
                     {"label": "Recall, strength 3", "path": "recall_by_severity.sev3", "better": "higher"},
                     {"label": "Drop at strength 3", "path": "degradation.sev3", "better": "lower", "unit": "points"}],
           "breakdown": {"label": "Recall by corruption strength", "path": "recall_by_severity", "better": "higher"}},
    "t8": {"title": "Alerts over time", "bench": "GUARD_TEMPORAL", "primary": "per_frame_accuracy",
           "question": "Are alerts stable across frames?",
           "cards": [{"label": "Frames answered correctly", "path": "per_frame_accuracy", "better": "higher"},
                     {"label": "False alerts removed by 2-of-3", "path": "kofn_false_alert_reduction", "better": "higher", "optional": True},
                     {"label": "Time to alert, 2-of-3", "path": "time_to_alert_s.kofn", "better": "lower", "unit": "s", "optional": True}],
           "breakdown": {"label": "Attack frame caught, by position", "path": "attack_frame_caught_per_offset", "better": "higher"}},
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
    prec = man.get("precision", {})
    dataset = man.get("dataset", "unknown")
    model = man.get("model_revision") or m.get("model") or "unknown"
    return {"run_id": man.get("run_id", metrics_file.stem[: -len("_metrics")]),
            "track": str(m["track"]).replace("track_", ""), "sut": _sut_id(m),
            "model": m.get("model", ""), "dataset_name": man.get("dataset_name", ""),
            "precision": prec.get("name", "unknown") if isinstance(prec, dict) else str(prec),
            "dataset": dataset, "dataset_label": m.get("dataset_label", ""),
            "synthetic": dataset == "fixtures" or "mock" in str(model).lower(),
            "created": man.get("created_unix") or int(metrics_file.stat().st_mtime),
            "n_items": man.get("n_items"), "metrics": m["metrics"], "thresholds": m.get("thresholds") or [],
            "warnings": m.get("warnings") or [], "comparison": m.get("comparison"),
            "fork_commit": (man.get("fork_commit") or "")[:10]}


def collect_runs(results_dir) -> tuple[list[dict], list[dict]]:
    """Every readable run under a work dir (VLMEvalKit nests them by model and timestamp; run.py also symlinks the
    latest copy up a level, so symlinks are skipped), newest first, plus a reason for every file that could not be read."""
    root = Path(results_dir)
    runs, errors, seen = [], [], set()
    if not root.is_dir():
        return runs, errors
    for f in sorted(root.rglob("*_metrics.json")):
        if f.is_symlink() or f.resolve() in seen:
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
