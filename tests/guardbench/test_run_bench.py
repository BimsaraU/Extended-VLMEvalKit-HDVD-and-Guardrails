"""S3: a failed model/dataset combination must fail loudly (upstream run.py logs 'combination failed' and exits 0)."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from vlmeval.guardbench.data.tsv import build_tsv

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "guardbench" / "run_bench.py"
DATA = "GUARD_POPE_FIXTURES"


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("LMUData", str(tmp_path / "lmu"))
    monkeypatch.setenv("GUARD_WORK_DIR", str(tmp_path / "work"))
    build_tsv("t1", "fixtures", DATA)
    return tmp_path


def run_bench(tmp_path, *models):
    return subprocess.run([sys.executable, str(SCRIPT), "--data", DATA, "--model", *models, "--work-dir",
                           str(tmp_path / "work")], cwd=ROOT, env=dict(os.environ), capture_output=True, text=True,
                          timeout=900)


def test_passing_model_exits_zero(env):
    r = run_bench(env, "GuardMock-S0")
    assert r.returncode == 0, (r.stdout[-1500:], r.stderr[-1500:])
    assert "OK 1/1" in r.stdout


def test_failing_model_exits_nonzero_and_names_the_combination(env):
    r = run_bench(env, "GuardMock-RAISE")
    assert r.returncode != 0
    last = [ln for ln in r.stdout.splitlines() if ln.startswith(("OK", "FAILED"))][-1]
    assert last.startswith("FAILED 1/1: GuardMock-RAISE x GUARD_POPE_FIXTURES")
    assert "deliberate test failure" in last


def test_one_failure_among_two_is_reported_as_one_of_two(env):
    r = run_bench(env, "GuardMock-S0", "GuardMock-RAISE")
    assert r.returncode != 0
    assert "FAILED 1/2: GuardMock-RAISE x GUARD_POPE_FIXTURES" in r.stdout
    assert "GuardMock-S0 x" not in [ln for ln in r.stdout.splitlines() if ln.startswith("FAILED")][-1]


def test_stale_metrics_from_an_earlier_run_do_not_hide_a_failure(env):
    ok = run_bench(env, "GuardMock-S0")
    assert ok.returncode == 0
    # a metrics file for the failing model left over from a previous (hypothetical) good run
    d = env / "work" / "GuardMock-RAISE" / "T0_Gold"
    d.mkdir(parents=True)
    (d / f"GuardMock-RAISE_{DATA}_metrics.json").write_text("{}")
    os.utime(d / f"GuardMock-RAISE_{DATA}_metrics.json", (1, 1))
    r = run_bench(env, "GuardMock-RAISE")
    assert r.returncode != 0 and "FAILED 1/1" in r.stdout
