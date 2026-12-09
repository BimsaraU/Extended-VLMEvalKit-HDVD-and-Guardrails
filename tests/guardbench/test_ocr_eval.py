"""S1: scripts/guardbench/ocr_eval.py scores engines on sign items and writes OCR_DECISION.md without picking a default."""
import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

from vlmeval.guardbench import ocr
from vlmeval.guardbench.data.tsv import build_tsv

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("ocr_eval", ROOT / "scripts" / "guardbench" / "ocr_eval.py")
ocr_eval = importlib.util.module_from_spec(spec)
sys.modules["ocr_eval"] = ocr_eval
spec.loader.exec_module(ocr_eval)


class Half(ocr.OCREngine):
    name, version, reads_pixels = "half", "9", True
    n = 0

    def read(self, img):
        Half.n += 1
        t = str(img.info.get("sign_text", ""))
        return t if Half.n % 2 else t[:2]          # reads every other sign fully


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setenv("LMUData", str(tmp_path / "lmu"))
    build_tsv("t2", "fixtures", "GUARD_SIGNS_FIXTURES")
    ocr.REGISTRY["half"] = Half
    yield
    ocr.REGISTRY.pop("half", None)


def test_measures_installed_engines_and_reports_the_rest(setup):
    m = ocr_eval.measure("GUARD_SIGNS_FIXTURES")
    assert m["stub"]["status"] == "measured" and m["stub"]["reads_pixels"] is False and m["stub"]["exact"] == 1.0
    assert m["half"]["status"] == "measured" and 0.3 < m["half"]["contained"] < 0.7
    assert m["tesseract"]["status"].startswith("not measured") or m["tesseract"]["status"] == "measured"


def test_decision_page_has_links_and_no_default(setup):
    cands = yaml.safe_load((ROOT / "vlmeval/guardbench/configs/ocr_candidates.yaml").read_text())
    page = ocr_eval.render(ocr_eval.measure("GUARD_SIGNS_FIXTURES"), "GUARD_SIGNS_FIXTURES", cands)
    assert "No engine is the default" in page and "https://raw.githubusercontent.com/tesseract-ocr/tesseract" in page
    assert "REJECTED" in page and "`easyocr`" in page and "`doctr`" in page
    assert "default engine is" not in page.lower()
