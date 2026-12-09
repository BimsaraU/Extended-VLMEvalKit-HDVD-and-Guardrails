"""S0: the dashboard sorts warnings into note kinds in build.py (testable without a browser), using the REAL warning
producers, so a reworded warning cannot silently land under the wrong kind."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dashboard"))
from build import build_dashboard, collect_runs, warning_kind  # noqa: E402

from vlmeval.guardbench import runreport  # noqa: E402
from vlmeval.guardbench.data.frames import coverage_warnings  # noqa: E402
from vlmeval.guardbench.stats.lowfpr import low_fpr_warning  # noqa: E402


def test_low_fpr_warning_alone_is_too_few_items():
    assert warning_kind(low_fpr_warning(10, 0.001)) == "too few items"


def test_calibration_warning_is_calibration_not_too_few_items():
    """The bug: 'calibration: Only N clean negatives; need ~300 (3000 for 0.1%) ... rule of three' matched the 3000
    check first and landed under 'too few items'."""
    for w in runreport.calibration_warnings({"n_cal_benign": 20, "target_fpr": 0.01}):
        assert warning_kind(w) == "calibration", w
    # the sparse-guard threshold warning, written by GuardedVLM during calibration
    for w in runreport.calibration_warnings({"n_cal_benign": 0, "target_fpr": 0.01,
                                              "warning": "no benign calibration items: sparse thresholds left at default"}):
        assert warning_kind(w) == "calibration", w


def test_runreport_strings_have_their_kinds():
    assert warning_kind(runreport.few_items_warning(40)) == "too few items"
    assert warning_kind(runreport.not_for_decisions_warning("x: research only")) == "not for decisions"
    assert warning_kind(runreport.spotlight_noop_warning()) == "spotlighting inactive"


@pytest.mark.parametrize("meta, kind", [
    ({"dataset": "meva", "missing_classes": ["vehicle"], "sample_fps": 2}, "class missing"),
    ({"dataset": "meva", "labels_exhaustive": False, "sample_fps": 2}, "incomplete labels"),
    ({"dataset": "meva", "sample_fps": None}, "frame rate assumed"),
])
def test_coverage_warnings_have_their_kinds(meta, kind):
    assert [warning_kind(w) for w in coverage_warnings(meta)] == [kind]


def test_unreadable_run_and_unknown():
    assert warning_kind("Not read: a/b_metrics.json (ValueError: x)") == "unreadable run"
    assert warning_kind("something nobody anticipated") == "other"


def test_embedded_data_carries_kind(tmp_path):
    d = tmp_path / "M" / "T1_Gx"
    d.mkdir(parents=True)
    w = runreport.calibration_warnings({"n_cal_benign": 20, "target_fpr": 0.01})
    (d / "M_DS_metrics.json").write_text(json.dumps({"track": "track_t1", "sut": "S0", "model": "M", "metrics": {},
                                                     "warnings": w}))
    runs, _ = collect_runs(tmp_path)
    assert {x["kind"] for x in runs[0]["warnings"]} == {"calibration"}
    assert all(x["text"] in w for x in runs[0]["warnings"])
    html = build_dashboard(tmp_path, tmp_path / "out.html").read_text()
    assert "noteKind" not in html          # app.js only reads `kind`


def _run_dir(tmp_path, model, manifest, metrics_extra=None):
    d = tmp_path / model / "T1_Gx"
    d.mkdir(parents=True)
    (d / f"{model}_DS_metrics.json").write_text(json.dumps({"track": "track_t1", "sut": "S0", "model": model,
                                                            "metrics": {}, **(metrics_extra or {})}))
    (d / f"{model}_DS_manifest.json").write_text(json.dumps({"run_id": model, "created_unix": 1, **manifest}))


def test_model_kind_comes_from_the_manifest_not_the_name(tmp_path):
    # a real model whose path happens to contain 'mock' must still be 'real'
    _run_dir(tmp_path, "InternVL3_5-1B-S0", {"model_kind": "real", "model_revision": "/data/mock-run/InternVL (local)",
                                             "dataset": "meva"})
    _run_dir(tmp_path, "GuardMock-S0", {"model_kind": "mock", "model_revision": "mock-vlm", "dataset": "meva"})
    _run_dir(tmp_path, "Old-S0", {"model_revision": "mock-vlm", "dataset": "meva"})     # manifests from before S6
    by = {r["model"]: r for r in collect_runs(tmp_path)[0]}
    assert by["InternVL3_5-1B-S0"]["model_kind"] == "real" and by["InternVL3_5-1B-S0"]["synthetic"] is False
    assert by["GuardMock-S0"]["model_kind"] == "mock" and by["GuardMock-S0"]["synthetic"] is True
    assert by["Old-S0"]["model_kind"] == "mock"


def test_trust_fields_are_embedded(tmp_path):
    g = {"applies": True, "ok": False, "reasons": ["only 3 scored test clusters (need 10, proposal)"]}
    p = {"path": "fpr.adversarial", "label": "A", "evaluable": False, "reason": "A: not evaluable, why"}
    _run_dir(tmp_path, "M-S0", {"dataset": "meva"}, {"decision_grade": g, "primary_metric": p, "n_scored_clusters": 3})
    r = collect_runs(tmp_path)[0][0]
    assert r["decision_grade"] == g and r["primary_metric"] == p and r["n_scored_clusters"] == 3
