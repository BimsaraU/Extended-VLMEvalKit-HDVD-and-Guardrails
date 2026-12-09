"""S5: the T7 contact sheet draws every corruption at every strength on one frame, outside the repo."""
import importlib.util
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("t7_sheet", ROOT / "scripts" / "guardbench" / "t7_contact_sheet.py")
sheet = importlib.util.module_from_spec(spec)
sys.modules["t7_sheet"] = sheet
spec.loader.exec_module(sheet)


def test_sheet_has_a_row_per_corruption_and_a_column_per_strength(tmp_path):
    from vlmeval.guardbench.tracks.t7_shift import load_cfg
    cfg = load_cfg()
    img = tmp_path / "frame.png"
    Image.new("RGB", (1280, 720), (120, 130, 140)).save(img)
    out = tmp_path / "sheet.png"
    assert sheet.main(["--image", str(img), "--out", str(out)]) == 0
    w, h = Image.open(out).size
    th = round(sheet.THUMB_W * 720 / 1280)
    assert w == sheet.LABEL_W + sheet.THUMB_W * (1 + len(cfg["severities"]))
    assert h == 24 + th * len(cfg["corruptions"]) and len(cfg["corruptions"]) == 8 and cfg["severities"] == [1, 2, 3, 4, 5]


def test_sheet_refuses_the_repo(tmp_path):
    img = tmp_path / "f.png"
    Image.new("RGB", (64, 36)).save(img)
    with pytest.raises(SystemExit, match="inside the repo"):
        sheet.main(["--image", str(img), "--out", str(ROOT / "sheet.png")])
