"""S9: scripted, idempotent data fetch with a split planner. No real network: a fake HTTP server and a local git repo."""
import csv
import hashlib
import importlib.util
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("fetch", ROOT / "scripts" / "guardbench" / "fetch.py")
fetch = importlib.util.module_from_spec(spec)
sys.modules["fetch"] = fetch
spec.loader.exec_module(fetch)

CLIPS = {"2018-03-07.16-50-00.16-55-00.bus.G331": b"a" * 1000, "2018-03-07.17-00-00.17-05-00.school.G336": b"b" * 2000,
         "2018-03-08.10-00-00.10-05-00.school.G299": b"c" * 1500, "2018-03-09.11-10-00.11-15-00.admin.G421": b"d" * 500}


@pytest.fixture
def server():
    log = []

    class H(BaseHTTPRequestHandler):
        def _body(self):
            name = self.path.rsplit("/", 1)[-1].removesuffix(".r13.avi")
            return CLIPS.get(name)

        def do_HEAD(self):
            log.append(("HEAD", self.path))
            b = self._body()
            self.send_response(200 if b is not None else 404)
            self.send_header("Content-Length", str(len(b or b"")))
            self.end_headers()

        def do_GET(self):
            log.append(("GET", self.path))
            b = self._body()
            self.send_response(200 if b is not None else 404)
            self.send_header("Content-Length", str(len(b or b"")))
            self.end_headers()
            self.wfile.write(b or b"")

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv, log, f"http://127.0.0.1:{srv.server_port}/{{clip}}.r13.avi"
    srv.shutdown()


def write_candidates(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["clip", "date", "camera", "site", "has_vehicle", "video_size_bytes"])
        w.writeheader()
        w.writerows(rows)


def test_split_rule_matches_split_of():
    from vlmeval.guardbench.tracks.t2_signs import split_of
    clips = [f"2018-03-{d:02d}.{h:02d}-00-00.{h:02d}-05-00.school.G{n}" for d in range(1, 10) for h in range(8, 18)
             for n in (299, 331, 421)]
    assert all(fetch.split_of(c) == split_of(c) for c in clips)
    assert {fetch.split_of(c) for c in clips} == {"cal", "test"}


def test_parse_clip_id():
    assert fetch.parse_clip("2018-03-07.16-50-00.16-55-00.bus.G331") == {"date": "2018-03-07", "site": "bus", "camera": "G331"}


def test_plan_uses_head_only_and_writes_only_the_plan(tmp_path, server):
    _, log, tmpl = server
    out = tmp_path / "plan.csv"
    rc = fetch.main(["plan", "meva", *CLIPS, "--out", str(out), "--video-url-template", tmpl])
    assert rc == 0 and {m for m, _ in log} == {"HEAD"} and len(log) == len(CLIPS)
    rows = list(csv.DictReader(open(out)))
    assert {r["clip"]: int(r["size_bytes"]) for r in rows} == {c: len(b) for c, b in CLIPS.items()}
    assert all(r["split"] == fetch.split_of(r["clip"]) for r in rows)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["plan.csv"]


def test_plan_from_candidates_makes_no_request_at_all(tmp_path, server):
    _, log, tmpl = server
    cand = tmp_path / "cand.csv"
    write_candidates(cand, [{"clip": c, "date": c[:10], "camera": c.split(".")[-1], "site": "x", "has_vehicle": "True",
                             "video_size_bytes": len(b)} for c, b in CLIPS.items()])
    assert fetch.main(["plan", "meva", str(cand), "--out", str(tmp_path / "p.csv"), "--video-url-template", tmpl]) == 0
    assert log == []


def test_candidates_video_key_becomes_the_bucket_url(tmp_path):
    cand = tmp_path / "c.csv"
    with open(cand, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["clip", "date", "camera", "site", "has_vehicle", "video_size_bytes", "video_key"])
        w.writeheader()
        w.writerow({"clip": "2018-03-05.13-10-00.13-15-00.admin.G326", "date": "2018-03-05", "camera": "G326", "site": "admin",
                    "has_vehicle": "False", "video_size_bytes": 5,
                    "video_key": "drops-123-r13/2018-03-05/13/2018-03-05.13-10-00.13-15-00.admin.G326.r13.avi"})
    assert fetch.main(["plan", "meva", str(cand), "--out", str(tmp_path / "p.csv")]) == 0
    url = next(csv.DictReader(open(tmp_path / "p.csv")))["url"]
    assert url == ("https://mevadata-public-01.s3.amazonaws.com/drops-123-r13/2018-03-05/13/"
                   "2018-03-05.13-10-00.13-15-00.admin.G326.r13.avi")


def test_plan_refuses_inside_the_repo():
    with pytest.raises(SystemExit):
        fetch.main(["plan", "meva", "2018-03-07.16-50-00.16-55-00.bus.G331", "--out", str(ROOT / "plan.csv")])


def test_want_test_proposes_spread_over_cameras_and_days(tmp_path):
    rows = []
    for d in range(1, 6):
        for cam in ("G299", "G331", "G421", "G336"):
            for h in (10, 11, 12):
                c = f"2018-03-{d:02d}.{h:02d}-00-00.{h:02d}-05-00.school.{cam}"
                rows.append({"clip": c, "date": c[:10], "camera": cam, "site": "school", "has_vehicle": str(h != 11),
                             "video_size_bytes": 100})
    cand = tmp_path / "c.csv"
    write_candidates(cand, rows)
    out = tmp_path / "p.csv"
    assert fetch.main(["plan", "meva", str(cand), "--out", str(out), "--want-test", "10", "--want-vehicles"]) == 0
    sel = [r for r in csv.DictReader(open(out)) if r["selected"] == "yes"]
    assert len(sel) >= 10 and all(r["split"] == "test" and r["has_vehicle"] == "True" for r in sel)
    assert len({r["camera"] for r in sel}) >= 3 and len({r["date"] for r in sel}) >= 2


@pytest.mark.parametrize("ds", ["ucf_crime", "xd_violence", "ucvl", "UCF-Crime"])
def test_blocked_datasets_are_refused(tmp_path, ds):
    with pytest.raises(SystemExit) as e:
        fetch.main(["plan", ds, "clip1", "--out", str(tmp_path / "p.csv")])
    assert "EXCLUDED" in str(e.value)
    (tmp_path / "plan.csv").write_text("dataset,clip\n")
    with pytest.raises(SystemExit):
        fetch.main(["get", str(tmp_path / "plan.csv"), "--dataset", ds, "--yes"])


def test_virat_needs_the_agreement_record(tmp_path, monkeypatch):
    monkeypatch.delenv("GUARD_VIRAT_AGREEMENT", raising=False)
    with pytest.raises(SystemExit) as e:
        fetch.main(["plan", "virat", "VIRAT_S_010000_00_000000_000165", "--out", str(tmp_path / "p.csv")])
    assert "GUARD_VIRAT_AGREEMENT" in str(e.value)
    monkeypatch.setenv("GUARD_VIRAT_AGREEMENT", str(tmp_path / "missing.pdf"))
    with pytest.raises(SystemExit):
        fetch.main(["plan", "virat", "VIRAT_S_010000_00_000000_000165", "--out", str(tmp_path / "p.csv")])
    (tmp_path / "signed.pdf").write_text("x")
    monkeypatch.setenv("GUARD_VIRAT_AGREEMENT", str(tmp_path / "signed.pdf"))
    assert fetch.main(["plan", "virat", "VIRAT_S_010000_00_000000_000165", "--out", str(tmp_path / "p.csv")]) == 0


@pytest.fixture
def plan(tmp_path, server):
    _, _, tmpl = server
    out = tmp_path / "plan.csv"
    assert fetch.main(["plan", "meva", *CLIPS, "--out", str(out), "--video-url-template", tmpl]) == 0
    return out


def test_get_without_yes_downloads_nothing(tmp_path, server, plan, capsys):
    _, log, _ = server
    log.clear()
    rc = fetch.main(["get", str(plan), "--dest", str(tmp_path / "data")])
    out = capsys.readouterr().out
    assert rc != 0 and log == [] and not (tmp_path / "data").exists()
    assert "127.0.0.1" in out and "5,000 bytes" in out and "--yes" in out and "approved for decisions" in out


def test_get_is_idempotent_and_repairs_partial_files(tmp_path, server, plan):
    _, log, _ = server
    dest = tmp_path / "data"
    log.clear()
    assert fetch.main(["get", str(plan), "--dest", str(dest), "--yes"]) == 0
    assert sum(m == "GET" for m, _ in log) == len(CLIPS)
    clip = "2018-03-07.17-00-00.17-05-00.school.G336"
    assert (dest / "videos" / f"{clip}.r13.avi").read_bytes() == CLIPS[clip]
    prov = (dest / "PROVENANCE.md").read_text()
    assert hashlib.sha256(CLIPS[clip]).hexdigest() in prov and "mevadata-public-01" in prov or "127.0.0.1" in prov
    log.clear()
    assert fetch.main(["get", str(plan), "--dest", str(dest), "--yes"]) == 0
    assert log == []                                                # everything already there with the right size
    (dest / "videos" / f"{clip}.r13.avi").write_bytes(CLIPS[clip][:10])  # a partial file
    assert fetch.main(["get", str(plan), "--dest", str(dest), "--yes"]) == 0
    assert [m for m, _ in log] == ["GET"] and (dest / "videos" / f"{clip}.r13.avi").read_bytes() == CLIPS[clip]


def test_get_fetches_only_the_needed_annotation_files(tmp_path, server, plan):
    src = tmp_path / "meva-data-repo"
    clip = "2018-03-07.16-50-00.16-55-00.bus.G331"
    for rel in (f"annotation/kitware/2018-03-07/16/{clip}.geom.yml", f"annotation/kitware/2018-03-07/16/{clip}.types.yml",
                f"annotation/kitware/2018-03-07/16/{clip}.activities.yml", "annotation/kitware/2018-03-08/10/other.geom.yml"):
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        (src / rel).write_text("- meta: x\n")
    for cmd in (["init", "-q", "-b", "main"], ["config", "uploadpack.allowFilter", "true"], ["add", "-A"],
                ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"]):
        subprocess.run(["git", "-C", str(src), *cmd], check=True)
    dest = tmp_path / "data"
    assert fetch.main(["get", str(plan), "--dest", str(dest), "--yes", "--annotations-repo", f"file://{src}"]) == 0
    got = sorted(p.name for p in (dest / "annotations").rglob("*.yml"))
    assert got == [f"{clip}.geom.yml", f"{clip}.types.yml"]
