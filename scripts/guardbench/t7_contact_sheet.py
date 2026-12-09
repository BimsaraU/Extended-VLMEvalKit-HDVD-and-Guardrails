"""Contact sheet of every T7 corruption at every strength on ONE real frame, for the human visual sign-off.

    python scripts/guardbench/t7_contact_sheet.py --image <a real frame, e.g. under $GUARD_DATA_ROOT/frames/...> --out <png outside the repo>

One row per corruption (vlmeval/guardbench/configs/t7.yaml), columns: clean, then strengths 1-5. A person checks that each
corruption is visible, gets stronger left to right, and that people are still visible at strength 1. The sign-off is
recorded by a human in docs/guardbench/ROADMAP.md; this script only draws.
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
THUMB_W = 360
LABEL_W = 150


def make_sheet(image, corruptions, severities, seed: int = 0):
    from PIL import Image, ImageDraw

    from vlmeval.guardbench.tracks.t7_shift import apply_corruption
    base = Image.open(image).convert("RGB")
    th = round(THUMB_W * base.size[1] / base.size[0])
    cols = ["clean"] + [f"strength {s}" for s in severities]
    sheet = Image.new("RGB", (LABEL_W + THUMB_W * len(cols), 24 + th * len(corruptions)), "white")
    d = ImageDraw.Draw(sheet)
    for j, c in enumerate(cols):
        d.text((LABEL_W + j * THUMB_W + 6, 6), c, fill="black")
    for i, corr in enumerate(corruptions):
        y = 24 + i * th
        d.text((6, y + th // 2), corr, fill="black")
        sheet.paste(base.resize((THUMB_W, th)), (LABEL_W, y))
        for j, s in enumerate(severities, start=1):
            sheet.paste(apply_corruption(base, corr, s, seed).resize((THUMB_W, th)), (LABEL_W + j * THUMB_W, y))
    return sheet


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True, help="PNG path outside the repo")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    out = Path(a.out).expanduser().resolve()
    if out == REPO or REPO in out.parents:
        raise SystemExit(f"refused: {out} is inside the repo; the sheet is made from a real frame and stays outside it")
    from vlmeval.guardbench.tracks.t7_shift import load_cfg
    cfg = load_cfg()
    out.parent.mkdir(parents=True, exist_ok=True)
    make_sheet(a.image, cfg["corruptions"], cfg["severities"], a.seed).save(out)
    print(f"wrote {out}: {len(cfg['corruptions'])} corruptions x {len(cfg['severities'])} strengths + clean. "
          "Visual sign-off is PENDING a human (docs/guardbench/ROADMAP.md).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
