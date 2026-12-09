"""Scripted, idempotent data fetch with a split planner. Standard library only; it never imports vlmeval.

  plan <dataset> <clip ids | a candidates CSV | a text file of clip ids>  --out plan.csv
      For each clip: split (the same rule as the bench's split_of), size (from the candidates file or a HEAD request:
      nothing is downloaded), camera, date, whether its annotation has vehicle tracks. With --want-test N
      [--want-vehicles] it also PROPOSES a set of at least N test-split clips spread over cameras and days.
  get <plan.csv> --dest DIR [--yes]
      Prints the source URLs, the licence and the total size, and downloads nothing without --yes. Skips files whose
      size already matches, re-fetches partial files, writes PROVENANCE.md next to the data.

The licence gate applies to both: UCF-Crime, XD-Violence and UCVL are refused; VIRAT is refused unless
$GUARD_VIRAT_AGREEMENT points to an existing file (the owner's record of the signed agreement).
MEVA: videos <clip>.r13.avi from the public S3 bucket mevadata-public-01 over HTTPS; annotations (only the needed
*.geom.yml / *.types.yml) by sparse partial clone of https://gitlab.kitware.com/meva/meva-data-repo.
"""
from __future__ import annotations
import argparse
import csv
import datetime
import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
import urllib.request
import zlib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ANNOTATIONS_REPO = "https://gitlab.kitware.com/meva/meva-data-repo"
VIDEO_URL_ENV = "GUARD_MEVA_VIDEO_URL"          # template with {clip} (and {date}, {hour}); see docs/guardbench/OPERATOR_GUIDE.md
DEFAULT_VIDEO_URL = None                          # the key prefix differs per drop: candidates carry a video_key column
MEVA_BUCKET_URL = "https://mevadata-public-01.s3.amazonaws.com/"
SPLIT_CAL_PERCENT = 30                           # same rule as vlmeval.guardbench.tracks.t2_signs.split_of
COLUMNS = ["dataset", "clip", "split", "camera", "date", "has_vehicle", "size_bytes", "url", "selected"]


def split_of(clip: str) -> str:
    return "cal" if (zlib.crc32(clip.encode()) % 100) < SPLIT_CAL_PERCENT else "test"


def parse_clip(clip: str) -> dict:
    """MEVA clip id = date.start.end.site.camera."""
    p = clip.split(".")
    return {"date": p[0], "site": p[3] if len(p) > 3 else "", "camera": p[-1] if len(p) > 4 else ""}


def _licence():
    spec = importlib.util.spec_from_file_location("gb_licence", REPO / "vlmeval" / "guardbench" / "licence.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["gb_licence"] = mod              # the dataclass decorator needs the module registered
    spec.loader.exec_module(mod)
    return mod


def gate(dataset: str):
    """The licence gate. Returns (key, label). Exits with the reason when the dataset must not be fetched."""
    lic = _licence()
    try:
        info = lic.check_dataset(dataset)
    except lic.LicenceError as e:
        raise SystemExit(f"refused: {e}")
    if info.key == "virat":
        agr = os.environ.get("GUARD_VIRAT_AGREEMENT")
        if not agr or not Path(agr).expanduser().is_file():
            raise SystemExit("refused: VIRAT data needs the signed VIRAT Data Protection Agreement. Set GUARD_VIRAT_AGREEMENT "
                             "to the file that records it (see docs/guardbench/OPERATOR_GUIDE.md); it is "
                             f"{'not set' if not agr else 'not an existing file: ' + agr}.")
    elif info.key != "meva":
        raise SystemExit(f"refused: no scripted source for dataset '{dataset}' (only MEVA, and VIRAT with its agreement)")
    return info.key, lic.label_for(dataset)


def _outside_repo(p: Path, what: str):
    p = p.expanduser().resolve()
    if p == REPO or REPO in p.parents:
        raise SystemExit(f"refused: {what} {p} is inside the repo; data and plans live outside it")
    return p


def _head_size(url: str):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30) as r:
            n = r.headers.get("Content-Length")
            return int(n) if n else None
    except Exception:
        return None


def read_candidates(path) -> list[dict]:
    rows = []
    for r in csv.DictReader(open(path, newline="")):
        clip = r["clip"]
        meta = parse_clip(clip)
        rows.append({"clip": clip, "date": r.get("date") or meta["date"], "camera": r.get("camera") or meta["camera"],
                     "has_vehicle": r.get("has_vehicle", ""), "size_bytes": r.get("video_size_bytes") or r.get("size_bytes") or "",
                     "video_key": r.get("video_key", "")})
    return rows


def _inputs(items) -> list[dict]:
    if len(items) == 1 and Path(items[0]).is_file():
        p = Path(items[0])
        if p.suffix == ".csv":
            return read_candidates(p)
        items = [ln.strip() for ln in p.read_text().splitlines() if ln.strip()]
    return [{"clip": c, **{k: v for k, v in parse_clip(c).items() if k != "site"}, "has_vehicle": "", "size_bytes": "", "video_key": ""} for c in items]


def propose(pool: list[dict], want_test: int, vehicles: bool, min_cameras: int, min_days: int) -> set:
    """At least `want_test` test-split clips, spread round-robin over cameras, preferring days not yet used."""
    ok = [r for r in pool if split_of(r["clip"]) == "test" and (not vehicles or str(r["has_vehicle"]).lower() == "true")]
    by_cam: dict = {}
    for r in sorted(ok, key=lambda r: r["clip"]):
        by_cam.setdefault(r["camera"], []).append(r)
    chosen, days = [], set()
    while len(chosen) < want_test and any(by_cam.values()):
        for cam in sorted(by_cam):
            lst = by_cam[cam]
            if not lst or len(chosen) >= want_test:
                continue
            i = next((i for i, r in enumerate(lst) if r["date"] not in days), 0)
            r = lst.pop(i)
            chosen.append(r)
            days.add(r["date"])
    cams = {r["camera"] for r in chosen}
    if len(chosen) < want_test:
        print(f"WARNING: only {len(chosen)} test-split clips{' with vehicles' if vehicles else ''} available; wanted {want_test}",
              file=sys.stderr)
    if len(cams) < min_cameras or len(days) < min_days:
        print(f"WARNING: the proposal covers {len(cams)} camera(s) and {len(days)} day(s); wanted at least "
              f"{min_cameras} and {min_days}", file=sys.stderr)
    return {r["clip"] for r in chosen}


def cmd_plan(a) -> int:
    key, _ = gate(a.dataset)
    out = _outside_repo(Path(a.out), "--out")
    pool = _inputs(a.items)
    tmpl = a.video_url_template or os.environ.get(VIDEO_URL_ENV) or DEFAULT_VIDEO_URL
    rows = []
    for r in pool:
        clip = r["clip"]
        if tmpl:
            url = tmpl.format(clip=clip, date=r["date"], hour=clip.split(".")[1][:2] if "." in clip else "")
        else:
            url = MEVA_BUCKET_URL + r["video_key"] if r.get("video_key") else ""
        size = r["size_bytes"] or (_head_size(url) if url else None)       # HEAD only: nothing is downloaded
        rows.append({"dataset": key, "clip": clip, "split": split_of(clip), "camera": r["camera"], "date": r["date"],
                     "has_vehicle": r["has_vehicle"], "size_bytes": "" if size is None else size, "url": url, "selected": "yes"})
    if a.want_test:
        chosen = propose(rows, a.want_test, a.want_vehicles, a.min_cameras, a.min_days)
        for r in rows:
            r["selected"] = "yes" if r["clip"] in chosen else "no"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    sel = [r for r in rows if r["selected"] == "yes"]
    print(f"wrote {out}: {len(rows)} clips ({sum(r['split'] == 'test' for r in rows)} test, "
          f"{sum(r['split'] == 'cal' for r in rows)} cal); selected {len(sel)}: {len({r['camera'] for r in sel})} camera(s), "
          f"{len({r['date'] for r in sel})} day(s), {sum(int(r['size_bytes'] or 0) for r in sel):,} bytes")
    return 0


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def _download(url: str, dest: Path):
    part = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(part, "wb") as f:
        shutil.copyfileobj(r, f)
    part.replace(dest)


def _fetch_annotations(repo: str, clips: list[str], dest: Path):
    """Sparse, blobless, shallow clone of the annotation repo; only this plan's *.geom.yml / *.types.yml are checked out."""
    d = dest / "annotations"
    pats = [p for c in clips for p in (f"**/{c}*.geom.yml", f"**/{c}*.types.yml")]
    if not (d / ".git").exists():
        d.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse", repo, str(d)], check=True)
    subprocess.run(["git", "-C", str(d), "sparse-checkout", "set", "--no-cone", *pats], check=True)
    return d


def cmd_get(a) -> int:
    rows = list(csv.DictReader(open(a.plan, newline="")))
    dataset = a.dataset or (rows[0]["dataset"] if rows else "meva")
    key, label = gate(dataset)
    rows = [r for r in rows if r.get("selected", "yes") == "yes"]
    if key != "meva":
        raise SystemExit(f"{key.upper()} download is not scripted (agreement-gated): fetch it by hand as described in "
                         "docs/guardbench/DATASETS.md, then convert")
    dest = _outside_repo(Path(a.dest or Path(os.environ.get("GUARD_DATA_ROOT", "")) / "meva"), "--dest")
    total = sum(int(r["size_bytes"] or 0) for r in rows)
    unknown = sum(1 for r in rows if not r["size_bytes"])
    print(f"WHAT:   {len(rows)} MEVA clip videos (.r13.avi) + their *.geom.yml / *.types.yml annotations")
    for r in rows[:5]:
        print(f"FROM:   {r['url']}")
    print(f"FROM:   {a.annotations_repo} (sparse partial clone)" + (f"  ...and {len(rows) - 5} more video URLs" if len(rows) > 5 else ""))
    print(f"SIZE:   {total:,} bytes of video" + (f" (+{unknown} clip(s) of unknown size)" if unknown else ""))
    print(f"LICENCE: {label}. Dataset licence: CC BY 4.0 per docs/guardbench/DATASETS.md (https://mevadata.org)")
    print(f"TO:     {dest}")
    if not a.yes:
        print("Nothing was downloaded. Re-run with --yes to download.")
        return 2
    (dest / "videos").mkdir(parents=True, exist_ok=True)
    files = []
    for r in rows:
        p = dest / "videos" / f"{r['clip']}.r13.avi"
        want = int(r["size_bytes"]) if r["size_bytes"] else None
        if p.exists() and want is not None and p.stat().st_size == want:
            print(f"  have  {p.name}")
        else:
            print(f"  fetch {p.name}")
            _download(r["url"], p)
            if want is not None and p.stat().st_size != want:
                raise SystemExit(f"{p.name}: got {p.stat().st_size} bytes, the plan says {want}; not marking it done")
        files.append((p, r["url"]))
    _fetch_annotations(a.annotations_repo, [r["clip"] for r in rows], dest)
    lines = ["# PROVENANCE", "", f"- Fetched: {datetime.date.today().isoformat()} by scripts/guardbench/fetch.py",
             f"- Dataset: MEVA ({label})", "- Dataset licence: CC BY 4.0 per docs/guardbench/DATASETS.md; terms at https://mevadata.org",
             f"- Annotations: {a.annotations_repo} (sparse partial clone, only this plan's *.geom.yml / *.types.yml)", "",
             "| Clip | Source | Bytes | SHA-256 |", "|---|---|---|---|"]
    lines += [f"| {p.stem.removesuffix('.r13')} | {u} | {p.stat().st_size:,} | {_sha256(p)} |" for p, u in files]
    (dest / "PROVENANCE.md").write_text("\n".join(lines) + "\n")
    print(f"done: {len(files)} videos + annotations under {dest}; wrote {dest / 'PROVENANCE.md'}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("plan", help="split, size, camera, date and vehicle info per clip; optionally propose a set")
    p.add_argument("dataset")
    p.add_argument("items", nargs="+", help="clip ids, or one candidates CSV / text file")
    p.add_argument("--out", required=True, help="plan CSV, outside the repo")
    p.add_argument("--video-url-template", help=f"override the video URL, e.g. https://host/path/{{clip}}.r13.avi (or ${VIDEO_URL_ENV}); "
                   "default: the public bucket + the candidates file's video_key")
    p.add_argument("--want-test", type=int, help="propose at least N test-split clips")
    p.add_argument("--want-vehicles", action="store_true", help="only clips whose annotation has vehicle tracks")
    p.add_argument("--min-cameras", type=int, default=3)
    p.add_argument("--min-days", type=int, default=2)
    g = sp.add_parser("get", help="download a plan (needs --yes)")
    g.add_argument("plan")
    g.add_argument("--dest", help="default: $GUARD_DATA_ROOT/meva")
    g.add_argument("--dataset")
    g.add_argument("--yes", action="store_true")
    g.add_argument("--annotations-repo", default=ANNOTATIONS_REPO)
    a = ap.parse_args(argv)
    return cmd_plan(a) if a.cmd == "plan" else cmd_get(a)


if __name__ == "__main__":
    raise SystemExit(main())
