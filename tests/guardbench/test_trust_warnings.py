"""S6: a run cannot look more trustworthy than its data (model kind, too few clusters, main metric not evaluable,
'approved dataset' is not enough)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dashboard"))
from build import TRACK_VIEWS, warning_kind  # noqa: E402

from vlmeval.guardbench import report, runreport  # noqa: E402

NONE_PROP = {"value": None, "n": 0, "ci": [0.0, 1.0]}


def test_primary_metrics_match_the_dashboard():
    assert {t: p for t, (p, _) in runreport.PRIMARY.items()} == {t: v["primary"] for t, v in TRACK_VIEWS.items()}


def test_too_few_clusters_warning_and_kind():
    w = runreport.few_clusters_warning(3, 10)
    assert "3" in w and "10" in w and warning_kind(w) == "too few clusters"


def test_main_metric_not_evaluable_says_why_in_words():
    st = runreport.main_metric_status("t1", {"fpr": {"adversarial": NONE_PROP}}, dataset="meva", labels_incomplete=True)
    assert st["evaluable"] is False and st["path"] == "fpr.adversarial"
    assert st["reason"] == ("Adversarial false-alarm rate: not evaluable, no 'no' questions were built because "
                            "MEVA labels are incomplete (see S12)")
    assert warning_kind(st["reason"]) == "main metric not evaluable"


def test_main_metric_missing_without_incomplete_labels_has_a_generic_reason():
    st = runreport.main_metric_status("t1", {"fpr": {}}, dataset="virat", labels_incomplete=False)
    assert st["evaluable"] is False and "not evaluable" in st["reason"] and "MEVA" not in st["reason"]


def test_main_metric_evaluable():
    st = runreport.main_metric_status("t1", {"fpr": {"adversarial": {"value": 0.1, "n": 20, "ci": [0, .2]}}},
                                      dataset="meva", labels_incomplete=False)
    assert st == {"path": "fpr.adversarial", "label": "Adversarial false-alarm rate", "evaluable": True, "reason": None}


def test_decision_grade_needs_more_than_an_approved_label():
    ok = {"evaluable": True, "reason": None}
    bad = {"evaluable": False, "reason": "X: not evaluable, because"}
    g = runreport.decision_grade(approved=True, n_clusters=3, minimum=10, primary=ok)
    assert g["applies"] and not g["ok"] and "3" in g["reasons"][0]
    g = runreport.decision_grade(approved=True, n_clusters=30, minimum=10, primary=bad)
    assert not g["ok"] and g["reasons"] == ["X: not evaluable, because"]
    assert runreport.decision_grade(approved=True, n_clusters=30, minimum=10, primary=ok)["ok"]
    assert runreport.decision_grade(approved=False, n_clusters=1, minimum=10, primary=bad)["applies"] is False


def _render(grade):
    return report.render_report(
        run_id="r", track="t1", sut="S0", precision="UNSET", dataset_label="meva: approved for decisions", metrics={},
        thresholds_eval=[], warnings=[], decision_grade=grade,
        manifest={"vlmevalkit_commit": "x", "harness_version": "0", "n_items": 1})


def test_report_heading_says_not_decision_grade():
    text = _render({"applies": True, "ok": False, "reasons": ["only 3 clusters", "metric not evaluable"]})
    head = text.split("## Proposed thresholds")[0]
    assert "approved dataset; this run is not decision-grade: only 3 clusters; metric not evaluable" in head
    assert "not decision-grade" not in _render({"applies": True, "ok": True, "reasons": []})
    assert "not decision-grade" not in _render(None)
