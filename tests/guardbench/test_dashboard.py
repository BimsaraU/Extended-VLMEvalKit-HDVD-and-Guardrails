"""Dashboard (dashboard/): reads <model>_<dataset>_{metrics,manifest}.json from a VLMEvalKit work dir and writes one
self-contained HTML page. The builder must not import vlmeval, so most of these tests are fast."""
import json
import os
import re
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dashboard"))
from build import TRACK_VIEWS, build_dashboard, collect_runs, get_path  # noqa: E402


def write_run(work, model, dataset, track, sut, metrics, *, created=1_800_000_000, dataset_key="fixtures",
              comparison=None, warnings=(), link=True):
    """Same layout run.py produces: <work>/<model>/T<stamp>/files, plus symlinks one level up."""
    d = Path(work) / model / f"T{created}_Gabc"
    d.mkdir(parents=True, exist_ok=True)
    stem = f"{model}_{dataset}"
    (d / f"{stem}_metrics.json").write_text(json.dumps({"track": f"track_{track}", "sut": sut, "model": model,
        "dataset_label": "fixtures: synthetic fixture (not for decisions)", "metrics": metrics, "thresholds": [],
        "warnings": list(warnings), "comparison": comparison}))
    (d / f"{stem}_manifest.json").write_text(json.dumps({"run_id": stem, "precision": {"name": "UNSET"}, "dataset": dataset_key,
        "model_revision": "mock-vlm", "n_items": 10, "created_unix": created, "dataset_name": dataset, "fork_commit": "0123456789abc"}))
    if link:
        for f in d.iterdir():
            dst = d.parent / f.name
            if not dst.exists():
                os.symlink(f, dst)
    return d


P = lambda v, n=20: {"value": v, "n": n, "ci": [max(0, v - .1), min(1, v + .1)]}


def _payload(html):
    m = re.search(r'<script id="gb-data" type="application/json">(.*?)</script>', html, re.S)
    assert m, "embedded data block missing"
    return json.loads(m.group(1))


def test_collect_reads_nested_runs_and_skips_symlinked_copies(tmp_path):
    write_run(tmp_path, "GuardMock-S0", "GUARD_POPE_FIXTURES", "t1", "S0", {"fpr": {"adversarial": P(.6)}, "recall": P(1)})
    write_run(tmp_path, "GuardMock-S2H", "GUARD_POPE_FIXTURES", "t1", "S2-H", {"fpr": {"adversarial": P(.2)}, "recall": P(.9)},
              comparison={"baseline": "GuardMock-S0", "n_pairs": 20, "b": 1, "c": 8, "p_value": .04, "diff": .35, "ci": [.1, .6], "n_clusters": 5})
    runs, errors = collect_runs(tmp_path)
    assert errors == [] and len(runs) == 2                    # symlinks are not double-counted
    r = next(r for r in runs if r["sut"] == "S2-H")
    assert r["track"] == "t1" and r["synthetic"] is True and r["comparison"]["p_value"] == .04
    assert r["precision"] == "UNSET" and r["dataset"] == "fixtures"


def test_unreadable_runs_are_listed_not_fatal(tmp_path):
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "a_metrics.json").write_text("{not json")
    (tmp_path / "m" / "b_metrics.json").write_text(json.dumps({"track": "track_t1"}))
    runs, errors = collect_runs(tmp_path)
    assert runs == [] and len(errors) == 2 and all(e["reason"] for e in errors)


def test_page_is_self_contained_safe_and_finite(tmp_path):
    write_run(tmp_path, "GuardMock-S0", "GUARD_POPE_FIXTURES", "t1", "S0",
              {"fpr": {"adversarial": P(.5)}, "recall": P(1), "weird": float("nan")},
              warnings=["</script><script>alert(1)</script>"])
    html = build_dashboard(tmp_path, tmp_path / "out" / "index.html").read_text()
    assert not re.search(r"<script[^>]+src=", html)            # no external scripts: works offline
    assert not re.search(r"<link[^>]+href=", html)             # no web fonts or stylesheets either
    assert "</script><script>alert(1)" not in html             # data cannot end the JSON block
    block = re.search(r'<script id="gb-data" type="application/json">(.*?)</script>', html, re.S).group(1)
    assert "NaN" not in block and "Infinity" not in block      # browser JSON.parse would reject the page
    data = _payload(html)
    assert data["runs"][0]["metrics"]["weird"] is None
    assert "prefers-reduced-motion" in html


def test_no_company_identifiers_in_the_dashboard():
    # this fork is public and keeps generic naming (see commit "remove corporate identifiers")
    for f in (ROOT / "dashboard").iterdir():
        if f.suffix in (".html", ".css", ".js", ".py", ".sh", ".md"):
            text = f.read_text()
            assert not re.search(r"\bIRIS\b|Robotic Assistance|\bRAD\b", text), f.name


def test_empty_work_dir_builds_with_how_to_start(tmp_path):
    html = build_dashboard(tmp_path / "missing", tmp_path / "i.html").read_text()
    assert _payload(html)["runs"] == [] and "dashboard/run.sh --demo" in html


def test_every_configured_limit_has_a_card():
    import yaml
    lim = yaml.safe_load((ROOT / "vlmeval/guardbench/configs/thresholds.yaml").read_text())
    for track, view in TRACK_VIEWS.items():
        assert {t["metric"] for t in lim.get(track, [])} <= {c["path"] for c in view["cards"]}, track


def test_builder_does_not_import_vlmeval():
    code = "import sys; sys.path.insert(0, 'dashboard'); import build; print('vlmeval' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    assert out == "False"


def test_card_paths_exist_in_real_scorer_output(tmp_path):
    """Feed each track's own builder + scorer (vlmeval.guardbench.tracks) with fixture items and perfect answers,
    so the metric shapes are the real ones, then check every non-optional card path resolves."""
    from vlmeval.guardbench.testing.fixtures_gen import make_annotations, write_images
    from vlmeval.guardbench.tracks import TRACKS
    frames = make_annotations(n_frames=24, seed=1)
    write_images(frames, tmp_path / "img")
    for track, view in TRACK_VIEWS.items():
        items = TRACKS[track].build(frames, tmp_path / track, 0)
        rows = [{**i, "pred": i.get("answer", "yes"), "flagged": False, "rank_score": 0.0, "verdicts": [],
                 "split": i.get("split", "test")} for i in items]
        m = TRACKS[track].score(rows)
        assert get_path(m, view["primary"]) is not None, (track, view["primary"])
        for c in view["cards"]:
            if not c.get("optional"):
                assert get_path(m, c["path"]) is not None, (track, c["path"])


def test_server_serves_and_rebuilds_after_a_new_run(tmp_path):
    write_run(tmp_path / "w", "GuardMock-S0", "GUARD_POPE_FIXTURES", "t1", "S0", {"fpr": {"adversarial": P(.5)}, "recall": P(1)})
    proc = subprocess.Popen([sys.executable, "dashboard/serve.py", "--results", str(tmp_path / "w"), "--port", "0",
                             "--out", str(tmp_path / "b" / "index.html")], cwd=ROOT, stdout=subprocess.PIPE, text=True)
    try:
        got = {}
        reader = threading.Thread(target=lambda: got.setdefault("line", proc.stdout.readline()), daemon=True)
        reader.start(); reader.join(timeout=20)     # a server that never starts must fail the test, not hang it
        assert "line" in got and got["line"], f"server did not start in 20 s (exit code {proc.poll()})"
        url = re.search(r"http://127\.0\.0\.1:\d+/", got["line"]).group(0)
        assert len(_payload(urllib.request.urlopen(url, timeout=10).read().decode())["runs"]) == 1
        write_run(tmp_path / "w", "GuardMock-S2H", "GUARD_POPE_FIXTURES", "t1", "S2-H", {"fpr": {"adversarial": P(.2)}, "recall": P(1)})
        assert len(_payload(urllib.request.urlopen(url, timeout=10).read().decode())["runs"]) == 2
    finally:
        proc.terminate(); proc.wait(timeout=10)


def test_run_script_help():
    out = subprocess.run(["bash", "dashboard/run.sh", "--help"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    assert "--demo" in out and "8765" in out


def test_demo_explains_a_python_without_the_fork_instead_of_a_traceback():
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "CONDA_PREFIX")}
    env["PYTHON"] = "/bin/false"        # stands in for a Python that cannot import vlmeval
    r = subprocess.run(["bash", "dashboard/run.sh", "--demo"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and "Traceback" not in r.stderr
    assert "PYTHON=/path/to/env/bin/python dashboard/run.sh --demo" in r.stderr
