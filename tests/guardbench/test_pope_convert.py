"""S9: Hugging Face POPE parquet -> VLMEvalKit TSV (POPE_LMMSLAB, answers Yes/No)."""
import base64
import importlib.util
import io
import sys
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("pope_from_hf", ROOT / "scripts" / "guardbench" / "pope_from_hf.py")
pope = importlib.util.module_from_spec(spec)
sys.modules["pope_from_hf"] = pope
spec.loader.exec_module(pope)


def png():
    b = io.BytesIO()
    Image.new("RGB", (4, 4), "red").save(b, "PNG")
    return b.getvalue()


def write(tmp_path, answers):
    df = pd.DataFrame({"question_id": range(len(answers)), "question": [f"Is there a thing {i}?" for i in range(len(answers))],
                       "answer": answers, "image": [{"bytes": png(), "path": None}] * len(answers),
                       "category": ["adversarial", "popular", "random", "adversarial"][:len(answers)]})
    (tmp_path / "pq").mkdir()
    df.to_parquet(tmp_path / "pq" / "test-0000.parquet")
    return tmp_path / "pq"


def test_converts_to_yes_no_tsv_with_base64_images(tmp_path):
    info = pope.convert(write(tmp_path, ["yes", "no", "No", "Yes"]), tmp_path / "POPE_LMMSLAB.tsv", rev="4db1276")
    t = pd.read_csv(tmp_path / "POPE_LMMSLAB.tsv", sep="\t")
    assert list(t["answer"]) == ["Yes", "No", "No", "Yes"] and list(t["index"]) == [0, 1, 2, 3]
    assert {"image", "question", "category"} <= set(t.columns)
    assert Image.open(io.BytesIO(base64.b64decode(t["image"][0]))).size == (4, 4)
    assert info["rows"] == 4 and info["revision"] == "4db1276" and (tmp_path / "POPE_LMMSLAB.provenance.json").exists()


def test_rejects_other_answers_and_empty_dirs(tmp_path):
    with pytest.raises(SystemExit, match="unexpected answers"):
        pope.convert(write(tmp_path, ["yes", "maybe"]), tmp_path / "o.tsv")
    (tmp_path / "empty").mkdir()
    with pytest.raises(SystemExit, match="no \\*.parquet"):
        pope.convert(tmp_path / "empty", tmp_path / "o.tsv")


def test_never_writes_the_name_pope():
    assert pope.NAME == "POPE_LMMSLAB" and pope.NAME != "POPE"
