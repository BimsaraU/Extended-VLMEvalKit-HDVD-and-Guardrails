"""S8: the demo honours the work dir, and the run finder follows symlinked DIRECTORIES (a symlinked work dir showed 0
runs) without double-counting symlinked FILES and without looping forever."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dashboard"))
sys.path.insert(0, str(ROOT / "tests" / "guardbench"))
from build import collect_runs  # noqa: E402
from test_dashboard import P, write_run  # noqa: E402


def run_sh(*args, env=None):
    e = {k: v for k, v in os.environ.items() if k not in ("GUARD_WORK_DIR", "MMEVAL_ROOT")}
    e.update(env or {})
    return subprocess.run(["bash", str(ROOT / "dashboard" / "run.sh"), "--dry-run", *args], capture_output=True, text=True,
                          env=e, cwd=ROOT, timeout=60)


def test_demo_dir_uses_guard_work_dir(tmp_path):
    r = run_sh("--demo", env={"GUARD_WORK_DIR": str(tmp_path / "w")})
    assert r.returncode == 0, r.stderr
    assert f"demo results dir: {tmp_path / 'w' / 'dashboard-demo'}" in r.stdout


def test_demo_dir_explicit_path_wins(tmp_path):
    r = run_sh("--demo", str(tmp_path / "explicit"), env={"GUARD_WORK_DIR": str(tmp_path / "w")})
    assert f"demo results dir: {tmp_path / 'explicit'}" in r.stdout


def test_demo_dir_falls_back_to_outputs():
    r = run_sh("--demo")
    assert f"demo results dir: {ROOT / 'outputs' / 'dashboard-demo'}" in r.stdout


def test_symlinked_work_dir_root_is_followed(tmp_path):
    write_run(tmp_path / "real", "M-S0", "D", "t1", "S0", {"recall": P(1)})
    (tmp_path / "link").symlink_to(tmp_path / "real")
    runs, errors = collect_runs(tmp_path / "link")
    assert len(runs) == 1 and errors == []


def test_symlinked_subdirectory_is_followed(tmp_path):
    write_run(tmp_path / "elsewhere", "M-S0", "D", "t1", "S0", {"recall": P(1)})
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "M-S0").symlink_to(tmp_path / "elsewhere" / "M-S0")
    runs, _ = collect_runs(tmp_path / "work")
    assert len(runs) == 1                 # found through the directory link, once (the run's file links are skipped)


def test_symlinked_files_are_not_double_counted(tmp_path):
    write_run(tmp_path, "M-S0", "D", "t1", "S0", {"recall": P(1)}, link=True)
    assert [f for f in tmp_path.rglob("*_metrics.json") if f.is_symlink()]       # the duplicates exist
    assert len(collect_runs(tmp_path)[0]) == 1


def test_same_run_reachable_by_two_directory_paths_counts_once(tmp_path):
    write_run(tmp_path, "M-S0", "D", "t1", "S0", {"recall": P(1)})
    (tmp_path / "alias").symlink_to(tmp_path / "M-S0")
    assert len(collect_runs(tmp_path)[0]) == 1


def test_symlink_loop_terminates(tmp_path):
    write_run(tmp_path, "M-S0", "D", "t1", "S0", {"recall": P(1)})
    (tmp_path / "M-S0" / "loop").symlink_to(tmp_path)               # points back at an ancestor
    runs, errors = collect_runs(tmp_path)
    assert len(runs) == 1 and errors == []
