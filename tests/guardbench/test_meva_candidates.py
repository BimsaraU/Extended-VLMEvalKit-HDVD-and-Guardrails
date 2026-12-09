"""S9: meva_candidates.py joins the S3 listing with the annotation repo's types.yml files (fake server, local git repo)."""
import csv
import importlib.util
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("meva_candidates", ROOT / "scripts" / "guardbench" / "meva_candidates.py")
mc = importlib.util.module_from_spec(spec)
sys.modules["meva_candidates"] = mc
spec.loader.exec_module(mc)

A, B, C = "2018-03-07.16-50-00.16-55-00.bus.G331", "2018-03-08.10-00-00.10-05-00.school.G299", "2018-03-09.11-00-00.11-05-00.admin.G421"
KEYS = {f"drops-123-r13/{A[:10]}/16/{A}.r13.avi": 111, f"drop-5-mevid/{B[:10]}/10/{B}.r13.avi": 222,
        f"drops-123-r13/{C[:10]}/11/{C}.r13.avi": 333, "drops-123-r13/readme.txt": 5}       # C has no annotation


def page(keys, token=None):
    body = "".join(f"<Contents><Key>{k}</Key><Size>{s}</Size></Contents>" for k, s in keys)
    more = f"<IsTruncated>true</IsTruncated><NextContinuationToken>{token}</NextContinuationToken>" if token else "<IsTruncated>false</IsTruncated>"
    return f'<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">{body}{more}</ListBucketResult>'.encode()


@pytest.fixture
def server():
    log = []
    items = list(KEYS.items())

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            log.append(self.path)
            b = page(items[:2], "t2") if "continuation-token" not in self.path else page(items[2:])
            self.send_response(200)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def log_message(self, *a):
            pass
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/", log
    srv.shutdown()


@pytest.fixture
def repo(tmp_path):
    src = tmp_path / "src"
    for clip, vehicle in ((A, False), (B, True)):
        f = src / "annotation" / "kitware" / clip[:10] / clip.split(".")[1][:2] / f"{clip}.types.yml"
        f.parent.mkdir(parents=True, exist_ok=True)
        recs = [{"meta": "x"}, {"types": {"id1": 1, "cset3": {"person": 1.0}}}] + ([{"types": {"id1": 2, "cset3": {"vehicle": 1.0}}}] if vehicle else [])
        f.write_text(yaml.safe_dump(recs))
    (src / "annotation" / "kitware" / "2018-03-08" / "10" / f"{B}.geom.yml").write_text("- meta: x\n")
    for cmd in (["init", "-q", "-b", "main"], ["config", "uploadpack.allowFilter", "true"], ["add", "-A"],
                ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"]):
        subprocess.run(["git", "-C", str(src), *cmd], check=True)
    return f"file://{src}"


def test_without_yes_nothing_is_fetched(tmp_path, server, repo):
    url, log = server
    assert mc.main(["--out", str(tmp_path / "w" / "c.csv"), "--bucket-url", url, "--annotations-repo", repo]) == 2
    assert log == [] and not (tmp_path / "w").exists()


def test_joins_listing_and_annotations(tmp_path, server, repo):
    url, log = server
    out = tmp_path / "w" / "candidates.csv"
    assert mc.main(["--out", str(out), "--bucket-url", url, "--annotations-repo", repo, "--yes"]) == 0
    assert len(log) == 2                                                         # two listing pages, no video bytes
    rows = {r["clip"]: r for r in csv.DictReader(open(out))}
    assert set(rows) == {A, B}                                                   # C has a video but no annotation
    assert rows[A]["has_vehicle"] == "False" and rows[B]["has_vehicle"] == "True"
    assert rows[B]["video_key"] == f"drop-5-mevid/{B[:10]}/10/{B}.r13.avi" and rows[B]["video_size_bytes"] == "222"
    assert rows[A]["camera"] == "G331" and rows[A]["site"] == "bus" and rows[A]["date"] == "2018-03-07"
    assert all(r["split"] == mc.split_of(r["clip"]) for r in rows.values())
    assert not list((tmp_path / "w" / "meva-data-repo").rglob("*.geom.yml"))      # only types.yml was checked out


def test_refuses_the_repo(tmp_path):
    with pytest.raises(SystemExit, match="inside the repo"):
        mc.main(["--out", str(ROOT / "c.csv"), "--yes"])
