"""S10: the public anchor (POPE_LMMSLAB) reproduces a known number, or records a self-reference."""
import base64
import importlib.util
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("anchor", ROOT / "scripts" / "guardbench" / "anchor.py")
anchor = importlib.util.module_from_spec(spec)
sys.modules["anchor"] = anchor
spec.loader.exec_module(anchor)

ROW = {"dataset": "POPE_LMMSLAB", "model": "M", "expected": 86.8, "tolerance": None, "status": "proposal", "source": "paper"}


def test_pass_and_fail_against_an_expected_value():
    ok = anchor.decide(86.0, row=ROW, reference=None, tolerance=1.0)
    assert ok["verdict"] == "PASS" and ok["difference"] == pytest.approx(-0.8) and ok["mode"] == "expected"
    assert anchor.decide(84.0, row=ROW, reference=None, tolerance=1.0)["verdict"] == "FAIL"
    assert anchor.decide(84.0, row={**ROW, "tolerance": 3.0}, reference=None, tolerance=1.0)["verdict"] == "PASS"


def test_record_mode_first_run_then_checked_against_the_reference():
    first = anchor.decide(80.0, row=None, reference=None, tolerance=1.0)
    assert first["verdict"] == "RECORDED" and "self-reference, not a published figure" in first["label"]
    ref = {"value": 80.0, "recorded": "2026-12-09"}
    assert anchor.decide(80.5, row=None, reference=ref, tolerance=1.0)["verdict"] == "PASS"
    later = anchor.decide(78.0, row=None, reference=ref, tolerance=1.0)
    assert later["verdict"] == "FAIL" and "not a published figure" in later["label"]


def test_the_configured_row_is_a_proposal_with_its_caveat():
    row = anchor.find_row("InternVL3_5-1B")
    assert row["status"] == "proposal" and row["expected"] == 86.8 and "arxiv.org" in row["source"] and row["caveat"]
    assert anchor.find_row("SomethingElse") is None


def _png(color):
    b = io.BytesIO()
    Image.new("RGB", (32, 32), color).save(b, "PNG")
    return base64.b64encode(b.getvalue()).decode()


def test_end_to_end_with_the_plain_mock_record_pass_fail(tmp_path):
    lmu = tmp_path / "lmu"
    lmu.mkdir()
    rows = [(i, _png("blue" if i % 2 else "grey"), f"Is there a car {i}?", "Yes" if i % 2 else "No",
             ["adversarial", "popular", "random"][i % 3]) for i in range(12)]
    pd.DataFrame(rows, columns=["index", "image", "question", "answer", "category"]).to_csv(lmu / "POPE_LMMSLAB.tsv", sep="\t", index=False)
    env = dict(os.environ, LMUData=str(lmu), GUARD_WORK_DIR=str(tmp_path / "work"))

    def run():
        return subprocess.run([sys.executable, str(ROOT / "scripts/guardbench/anchor.py"), "--model", "GuardMock-PLAIN",
                               "--work-dir", str(tmp_path / "work")], cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
    r1 = run()
    assert r1.returncode == 0 and r1.stdout.count("RECORDED") >= 1, (r1.stdout[-1500:], r1.stderr[-800:])
    assert "self-reference, not a published figure" in r1.stdout and "equivalence with opencompass POPE not verified" in r1.stdout
    r2 = run()
    assert r2.returncode == 0 and "PASS" in r2.stdout, r2.stdout[-1500:]
    store = tmp_path / "work" / "anchor_references.json"
    refs = json.loads(store.read_text())
    (k,) = refs
    refs[k]["value"] -= 10                                        # pretend the recorded reference was 10 points lower
    store.write_text(json.dumps(refs))
    r3 = run()
    assert r3.returncode == 1 and "FAIL" in r3.stdout


def test_missing_tsv_says_what_to_do(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "scripts/guardbench/anchor.py"), "--model", "GuardMock-PLAIN",
                        "--work-dir", str(tmp_path / "w")], cwd=ROOT, env=dict(os.environ, LMUData=str(tmp_path / "empty")),
                       capture_output=True, text=True, timeout=300)
    assert r.returncode != 0 and "pope_from_hf.py" in r.stderr
