"""S11: show what 'unparsed' looks like: a capped sample file, grouped patterns, and a parser-gap proposal (no parser change)."""
import json
import sys
from pathlib import Path

from vlmeval.guardbench import report, runreport

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dashboard"))
from build import collect_runs  # noqa: E402


def rows(answers):
    return [{"index": i, "question": f"Is there a person in image {i}?", "pred": a, "split": "test"}
            for i, a in enumerate(answers)]


def test_only_non_yes_no_answers_are_sampled_with_index_and_question():
    s = runreport.unparsed_summary(rows(["Yes", "no.", "Yes, there is a person.", "I cannot tell", ""]), cap=50)
    assert s["n_unparsed"] == 3 and s["n_scored"] == 5
    assert [x["index"] for x in s["sample"]] == [2, 3, 4]
    assert s["sample"][0] == {"index": 2, "question": "Is there a person in image 2?", "answer": "Yes, there is a person."}


def test_sample_is_capped_but_counts_are_not():
    s = runreport.unparsed_summary(rows(["Yes, there is."] * 120 + ["no"]), cap=50)
    assert len(s["sample"]) == 50 and s["n_unparsed"] == 120
    assert s["groups"][0] == {"pattern": "yes there is", "count": 120}


def test_groups_by_leading_words_and_counts_leading_yes_no():
    s = runreport.unparsed_summary(rows(["Yes, there is a person.", "Yes, there is a car", "No, there is not.",
                                         "The image shows a road", ""]), cap=50)
    by = {g["pattern"]: g["count"] for g in s["groups"]}
    assert by["yes there is"] == 2 and by["no there is"] == 1 and by["the image shows"] == 1 and by["(empty)"] == 1
    assert s["leading_yes_no"] == 3


def test_file_written_with_cap(tmp_path):
    p = tmp_path / "M_D_unparsed.jsonl"
    s = runreport.unparsed_summary(rows(["maybe"] * 70), cap=50)
    runreport.write_unparsed(p, s)
    lines = p.read_text().splitlines()
    assert len(lines) == 50 and json.loads(lines[0])["answer"] == "maybe"
    runreport.write_unparsed(p, runreport.unparsed_summary(rows(["yes"]), cap=50))
    assert p.read_text() == ""                      # always written, empty when everything parsed


def test_report_links_the_file_and_proposes_without_changing_the_parser():
    s = runreport.unparsed_summary(rows(["Yes, there is."] * 3 + ["unsure"]), cap=50)
    txt = report.render_report(run_id="r", track="t1", sut="S0", precision="UNSET", dataset_label="x", metrics={},
                               thresholds_eval=[], warnings=[], unparsed=dict(s, file="M_D_unparsed.jsonl"),
                               manifest={"vlmevalkit_commit": "x", "harness_version": "0", "n_items": 1})
    assert "[M_D_unparsed.jsonl](M_D_unparsed.jsonl)" in txt and "| yes there is | 3 |" in txt
    assert "Proposal (not applied)" in txt and "3 of 4" in txt and "comparability" in txt


def test_dashboard_embeds_the_sample(tmp_path):
    d = tmp_path / "M" / "T1_Gx"
    d.mkdir(parents=True)
    (d / "M_DS_metrics.json").write_text(json.dumps({"track": "track_t1", "sut": "S0", "model": "M", "metrics": {}}))
    (d / "M_DS_unparsed.jsonl").write_text(json.dumps({"index": 1, "question": "q", "answer": "a"}) + "\n")
    r = collect_runs(tmp_path)[0][0]
    assert r["unparsed_sample"] == [{"index": 1, "question": "q", "answer": "a"}]


def test_a_real_run_writes_the_file_next_to_its_metrics(tmp_path, monkeypatch):
    import os
    import subprocess

    from vlmeval.guardbench.data.tsv import build_tsv
    monkeypatch.setenv("LMUData", str(tmp_path / "lmu"))
    monkeypatch.setenv("GUARD_WORK_DIR", str(tmp_path / "work"))
    build_tsv("t1", "fixtures", "GUARD_POPE_FIXTURES")
    r = subprocess.run([sys.executable, str(ROOT / "scripts/guardbench/run_bench.py"), "--data", "GUARD_POPE_FIXTURES",
                        "--model", "GuardMock-S0", "--work-dir", str(tmp_path / "work")], cwd=ROOT, env=dict(os.environ),
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-1500:]
    f = next(p for p in (tmp_path / "work").rglob("*_unparsed.jsonl") if not p.is_symlink())
    assert f.read_text() == "" and f.with_name("GuardMock-S0_GUARD_POPE_FIXTURES_metrics.json").exists()
