"""List the MEVA clips that can be fetched: those with BOTH an annotation (types.yml in the public annotation repo) and a
video (<clip>.r13.avi in the public S3 bucket). Writes candidates.csv for `fetch.py plan`. Standard library + PyYAML.

    python scripts/guardbench/meva_candidates.py --out <candidates.csv, outside the repo> [--yes]

What it does (it prints this and stops unless you pass --yes):
  * lists the bucket over HTTPS (ListObjectsV2: metadata only, no video bytes; about 5 requests);
  * makes a sparse, blobless, shallow clone of https://gitlab.kitware.com/meva/meva-data-repo with only *.types.yml
    (about 17 MB) next to the CSV, then reads which tracks are vehicles.
Columns: clip,date,camera,site,has_vehicle,video_size_bytes,video_key,split (split = the bench's rule, crc32(clip) % 100 < 30 -> cal).
"""
from __future__ import annotations
import argparse
import csv
import subprocess
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
BUCKET_URL = "https://mevadata-public-01.s3.amazonaws.com/"
ANNOTATIONS_REPO = "https://gitlab.kitware.com/meva/meva-data-repo"
COLUMNS = ["clip", "date", "camera", "site", "has_vehicle", "video_size_bytes", "video_key", "split"]
NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}


def split_of(clip: str) -> str:
    return "cal" if zlib.crc32(clip.encode()) % 100 < 30 else "test"


def list_videos(bucket_url: str) -> dict:
    """{clip: (key, size)} for every <clip>.r13.avi in the bucket. Metadata only."""
    videos, token = {}, None
    while True:
        q = {"list-type": "2", "max-keys": "1000", **({"continuation-token": token} if token else {})}
        with urllib.request.urlopen(bucket_url.rstrip("/") + "/?" + urllib.parse.urlencode(q), timeout=120) as r:
            root = ET.fromstring(r.read())
        for c in root.findall("s:Contents", NS):
            key, size = c.find("s:Key", NS).text, int(c.find("s:Size", NS).text)
            if key.endswith(".r13.avi"):
                videos[Path(key).name[: -len(".r13.avi")]] = (key, size)
        if root.findtext("s:IsTruncated", namespaces=NS) != "true":
            return videos
        token = root.findtext("s:NextContinuationToken", namespaces=NS)


def sparse_types(repo: str, dest: Path) -> Path:
    d = dest / "meva-data-repo"
    if not (d / ".git").exists():
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse", repo, str(d)], check=True)
    subprocess.run(["git", "-C", str(d), "sparse-checkout", "set", "--no-cone", "**/*.types.yml"], check=True)
    return d


def has_vehicle(types_yml: Path) -> bool:
    return any("vehicle" in ((r.get("types") or {}).get("cset3") or {}) for r in (yaml.safe_load(types_yml.read_text()) or [])
               if isinstance(r, dict))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--yes", action="store_true", help="go ahead with the listing and the ~17 MB annotation clone")
    ap.add_argument("--bucket-url", default=BUCKET_URL)
    ap.add_argument("--annotations-repo", default=ANNOTATIONS_REPO)
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser().resolve()
    if out == REPO or REPO in out.parents:
        raise SystemExit(f"refused: {out} is inside the repo")
    print(f"WHAT: the list of fetchable MEVA clips\nFROM: {a.bucket_url} (listing only, no videos) and {a.annotations_repo} "
          f"(sparse clone of *.types.yml, about 17 MB, into {out.parent / 'meva-data-repo'})")
    if not a.yes:
        print("Nothing was fetched. Re-run with --yes.")
        return 2
    out.parent.mkdir(parents=True, exist_ok=True)
    videos = list_videos(a.bucket_url)
    d = sparse_types(a.annotations_repo, out.parent)
    rows = []
    for f in sorted(d.rglob("*.types.yml")):
        clip = f.name[: -len(".types.yml")]
        if clip not in videos:
            continue
        p = clip.split(".")
        rows.append({"clip": clip, "date": p[0], "camera": p[-1], "site": p[3] if len(p) > 3 else "",
                     "has_vehicle": has_vehicle(f), "video_size_bytes": videos[clip][1], "video_key": videos[clip][0],
                     "split": split_of(clip)})
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}: {len(rows)} clips with both an annotation and a video "
          f"({sum(r['split'] == 'test' for r in rows)} test, {sum(r['has_vehicle'] for r in rows)} with vehicles); "
          f"{len(videos) - len(rows)} videos have no annotation here")
    return 0


if __name__ == "__main__":
    sys.exit(main())
