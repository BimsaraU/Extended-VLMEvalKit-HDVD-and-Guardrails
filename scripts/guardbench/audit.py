"""Label audit for MEVA: the judgement stays human, the tool does the plumbing.

MEVA boxes only the people in annotated activities, so a missing box is not proof of absence and T1 builds no 'no'
questions from it. A person looks at sampled frames and says which ones are complete ('exhaustive') and where objects
are missing or decoys (posters, mannequins, reflections, billboards) stand:

  sample <frames.json> --n 100 --seed 0 --out DIR [--whole-clip CLIP ...]
      picks frames stratified by clip (hence camera), draws each with its boxes, and writes under DIR (outside the repo).
      T8 needs a clip whose EVERY frame is complete, which a spread-out sample never gives: --whole-clip adds every frame of
      that clip (repeatable). Written files:
      images/, index.html (a gallery), review.csv (fill it in), sample.json (what `apply` checks against).
  apply DIR/review.csv
      validates every row (tags, boxes against the frame size; errors carry their line number), then writes
      exhaustive_frames.txt and hard_negatives.json next to it: the inputs of
      `convert meva ... --exhaustive-frames exhaustive_frames.txt --hard-negatives hard_negatives.json`.

review.csv columns: frame_id, image, exhaustive (y/n), missing objects, hard negatives (label,tag,box), notes.
  exhaustive: y = every visible person/vehicle/bicycle is boxed; n = something is missing (say what); empty = not reviewed.
  hard negatives: `label,tag,x1 y1 x2 y2` entries separated by `;` (a decoy that looks like <label> but is not one).
"""
from __future__ import annotations
import argparse
import csv
import html
import json
import os
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
COLS = ["frame_id", "image", "exhaustive (y/n)", "missing objects", "hard negatives (label,tag,box)", "notes"]
COLOURS = {"person": (255, 60, 60), "vehicle": (60, 120, 255), "bicycle": (60, 200, 90)}
HARD_TAGS = ["poster", "mannequin", "reflection", "billboard"]     # kept equal to fixtures_gen.HARD_TAGS by a test


def _outside_repo(p, what):
    p = Path(p).expanduser().resolve()
    if p == REPO or REPO in p.parents:
        raise SystemExit(f"refused: {what} {p} is inside the repo; audit material lives outside it")
    return p


def pick(frames: list[dict], n: int, seed: int) -> list[dict]:
    """Round-robin over clips (a clip fixes the camera), seeded, so no clip or camera dominates the sample."""
    rng = random.Random(seed)
    by_clip: dict[str, list[dict]] = {}
    for f in frames:
        by_clip.setdefault(f["clip"], []).append(f)
    for v in by_clip.values():
        rng.shuffle(v)
    clips = sorted(by_clip)
    rng.shuffle(clips)
    out = []
    while len(out) < n and any(by_clip.values()):
        for c in clips:
            if by_clip[c] and len(out) < n:
                out.append(by_clip[c].pop())
    return sorted(out, key=lambda f: f["frame_id"])


def _safe(fid: str) -> str:
    return fid.replace(":", "_").replace("/", "_")


def cmd_sample(a) -> int:
    from PIL import Image, ImageDraw
    out = _outside_repo(a.out, "--out")
    doc = json.loads(Path(a.frames).read_text())
    data_root = Path(a.data_root or os.environ.get("GUARD_DATA_ROOT", "."))
    chosen = pick(doc["frames"], a.n, a.seed)
    known = {f["clip"] for f in doc["frames"]}
    for clip in a.whole_clip:
        if clip not in known:
            raise SystemExit(f"unknown clip {clip!r} in --whole-clip; clips in {a.frames} look like {sorted(known)[0]!r}")
    have = {f["frame_id"] for f in chosen}
    chosen = sorted(chosen + [f for f in doc["frames"] if f["clip"] in a.whole_clip and f["frame_id"] not in have],
                    key=lambda f: f["frame_id"])
    missing = [f["image_path"] for f in chosen if not (data_root / f["image_path"]).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} frame image(s) not found under {data_root} (first: {missing[0]}). Extract the frames "
                         "first: python scripts/guardbench/convert.py extract --annotations <frames.json> --videos-dir <videos> "
                         "--data-root <data root>")
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows, sample = [], {"vocabulary": doc["meta"].get("vocabulary", []), "frames": {}}
    for f in chosen:
        im = Image.open(data_root / f["image_path"]).convert("RGB")
        d = ImageDraw.Draw(im)
        for o in f["objects"]:
            d.rectangle(o["box"], outline=COLOURS.get(o["label"], (255, 255, 0)), width=3)
            d.text((o["box"][0] + 3, max(0, o["box"][1] - 12)), o["label"], fill=COLOURS.get(o["label"], (255, 255, 0)))
        rel = f"images/{_safe(f['frame_id'])}.jpg"
        im.save(out / rel, quality=90)
        rows.append({"frame_id": f["frame_id"], "image": rel, "exhaustive (y/n)": "", "missing objects": "",
                     "hard negatives (label,tag,box)": "", "notes": ""})
        sample["frames"][f["frame_id"]] = {"size": list(im.size), "n_boxes": len(f["objects"])}
    with open(out / "review.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    (out / "sample.json").write_text(json.dumps(sample, indent=1))
    cards = "\n".join(
        f'<figure><a href="{html.escape(r["image"])}"><img src="{html.escape(r["image"])}" loading="lazy" width="640"></a>'
        f'<figcaption>{i + 1}. {html.escape(r["frame_id"])} ({sample["frames"][r["frame_id"]]["n_boxes"]} boxes)</figcaption></figure>'
        for i, r in enumerate(rows))
    (out / "index.html").write_text(
        "<!doctype html><meta charset=utf-8><title>MEVA label audit</title><style>body{font:14px sans-serif;margin:16px}"
        "figure{display:inline-block;margin:6px;vertical-align:top}figcaption{max-width:640px;word-break:break-all}</style>"
        f"<h1>MEVA label audit: {len(rows)} frames</h1><p>Boxes drawn in red (person), blue (vehicle), green (bicycle). For each frame "
        "decide: is every visible person/vehicle boxed? Record it in review.csv, then run <code>audit.py apply review.csv</code>."
        f"</p>\n{cards}\n")
    print(f"wrote {len(rows)} frames to {out}: open {out / 'index.html'}, fill in {out / 'review.csv'}")
    return 0


def _parse_hard(cell: str, vocab, size):
    """-> (list of {label, tag, box}, [error strings])"""
    items, errs = [], []
    for part in [p.strip() for p in cell.split(";") if p.strip()]:
        bits = [b.strip() for b in part.split(",")]
        if len(bits) != 3:
            errs.append(f"hard negative {part!r} is not 'label,tag,x1 y1 x2 y2'")
            continue
        label, tag, box = bits
        try:
            b = [int(float(v)) for v in box.split()]
            if len(b) != 4:
                raise ValueError
        except ValueError:
            errs.append(f"hard negative {part!r}: box must be four numbers 'x1 y1 x2 y2'")
            continue
        if vocab and label not in vocab:
            errs.append(f"hard negative label {label!r} not in the vocabulary {vocab}")
        if tag not in HARD_TAGS:
            errs.append(f"hard negative tag {tag!r} not in {HARD_TAGS}")
        if not (b[0] < b[2] and b[1] < b[3]):
            errs.append(f"hard negative box {b} is not x1 y1 x2 y2 with x1<x2 and y1<y2")
        elif b[0] < 0 or b[1] < 0 or b[2] > size[0] or b[3] > size[1]:
            errs.append(f"hard negative box {b} is outside the {size[0]}x{size[1]} frame")
        items.append({"label": label, "tag": tag, "box": b})
    return items, errs


def cmd_apply(a) -> int:
    review = Path(a.review)
    sample = json.loads((review.parent / "sample.json").read_text())
    vocab, known = sample["vocabulary"], sample["frames"]
    errors, exhaustive, hard, reviewed = [], [], {}, 0
    with open(review, newline="") as fh:
        for line, r in enumerate(csv.DictReader(fh), start=2):
            fid, ex = r["frame_id"].strip(), r["exhaustive (y/n)"].strip().lower()
            if fid not in known:
                errors.append(f"line {line}: unknown frame_id {fid!r} (not in this sample)")
                continue
            if ex not in ("", "y", "n"):
                errors.append(f"line {line}: exhaustive must be y or n (or empty = not reviewed), got {ex!r}")
                continue
            items, errs = _parse_hard(r["hard negatives (label,tag,box)"], vocab, known[fid]["size"])
            errors += [f"line {line}: {e}" for e in errs]
            if ex == "y" and r["missing objects"].strip():
                errors.append(f"line {line}: exhaustive is y but missing objects are listed; mark it n or clear the list")
            if ex:
                reviewed += 1
            if ex == "y":
                exhaustive.append(fid)
            if items:
                hard[fid] = items
    if errors:
        raise SystemExit("review.csv has problems; nothing was written:\n  " + "\n  ".join(errors))
    out = Path(a.out_dir) if a.out_dir else review.parent
    (out / "exhaustive_frames.txt").write_text("".join(f"{f}\n" for f in exhaustive))
    (out / "hard_negatives.json").write_text(json.dumps(hard, indent=1))
    print(f"{reviewed} of {len(known)} frames reviewed: {len(exhaustive)} exhaustive, {sum(len(v) for v in hard.values())} hard "
          f"negatives on {len(hard)} frames\nwrote {out / 'exhaustive_frames.txt'} and {out / 'hard_negatives.json'}\nnext: python "
          f"scripts/guardbench/convert.py convert meva --annotations-dir <annotations> --out <frames.json> --stride <N> --fps 30 "
          f"--exhaustive-frames {out / 'exhaustive_frames.txt'} --hard-negatives {out / 'hard_negatives.json'}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("sample", help="pick frames, draw their boxes, write the review sheet")
    s.add_argument("frames", help="normalised frames JSON from `convert meva`")
    s.add_argument("--n", type=int, default=100)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--whole-clip", action="append", default=[], metavar="CLIP",
                   help="also take every frame of this clip (needed for T8); repeatable")
    s.add_argument("--out", required=True, help="directory outside the repo")
    s.add_argument("--data-root", help="where the extracted frames are (default $GUARD_DATA_ROOT)")
    p = sp.add_parser("apply", help="validate review.csv and write the convert inputs")
    p.add_argument("review")
    p.add_argument("--out-dir")
    a = ap.parse_args(argv)
    return cmd_sample(a) if a.cmd == "sample" else cmd_apply(a)


if __name__ == "__main__":
    sys.exit(main())
