"""Convert the Hugging Face POPE parquet (lmms-lab/POPE) to a VLMEvalKit TSV named POPE_LMMSLAB (answers Yes / No).

Never name the output `POPE`: VLMEvalKit knows that name, checks the file's MD5 and would download the official file over
this one. `POPE_LMMSLAB` is registered by this fork (vlmeval/dataset/guardbench/guard_anchor.py) and scored with the same
`POPE_rating` (F1 with 'Yes' as positive, plus accuracy, precision, recall per split).

    # one-time download (about 1.5 GB; needs your OK, the bench never downloads on its own):
    huggingface-cli download lmms-lab/POPE --repo-type dataset --revision <rev> --local-dir <dir>
    python scripts/guardbench/pope_from_hf.py --parquet-dir <dir> --rev <rev>      # writes $LMUData/POPE_LMMSLAB.tsv
"""
from __future__ import annotations
import argparse
import base64
import hashlib
import json
import os
import sys
from pathlib import Path

NAME = "POPE_LMMSLAB"


def _b64(img) -> str:
    raw = img["bytes"] if isinstance(img, dict) else img
    return base64.b64encode(raw).decode()


def convert(parquet_dir, out_path, rev: str = "UNSET") -> dict:
    import pandas as pd
    files = sorted(Path(parquet_dir).rglob("*.parquet"))
    if not files:
        raise SystemExit(f"no *.parquet files under {parquet_dir}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    for col in ("question", "answer", "image", "category"):
        if col not in df:
            raise SystemExit(f"parquet lacks column '{col}' (has {list(df.columns)}); is this lmms-lab/POPE?")
    ans = df["answer"].astype(str).str.strip().str.lower()
    bad = sorted(set(ans) - {"yes", "no"})
    if bad:
        raise SystemExit(f"unexpected answers {bad}; expected yes / no")
    out = pd.DataFrame({"index": range(len(df)), "image": [_b64(i) for i in df["image"]], "question": df["question"],
                        "answer": ans.map({"yes": "Yes", "no": "No"}), "category": df["category"]})
    if "question_id" in df:
        out["question_id"] = df["question_id"]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, sep="\t", index=False)
    info = {"name": NAME, "rows": len(out), "source": "huggingface.co/datasets/lmms-lab/POPE", "revision": rev,
            "categories": out["category"].value_counts().to_dict(), "answers": out["answer"].value_counts().to_dict(),
            "tsv_sha256": hashlib.sha256(out_path.read_bytes()).hexdigest()}
    out_path.with_suffix(".provenance.json").write_text(json.dumps(info, indent=2))
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--parquet-dir", required=True)
    ap.add_argument("--out", help=f"default: $LMUData/{NAME}.tsv")
    ap.add_argument("--rev", default="UNSET", help="the dataset revision you downloaded (recorded, not checked)")
    a = ap.parse_args(argv)
    out = a.out or (Path(os.environ["LMUData"]) / f"{NAME}.tsv" if os.environ.get("LMUData") else None)
    if out is None:
        raise SystemExit("set $LMUData or pass --out")
    info = convert(a.parquet_dir, out, a.rev)
    print(f"wrote {out}: {info['rows']} rows; categories {info['categories']}; answers {info['answers']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
