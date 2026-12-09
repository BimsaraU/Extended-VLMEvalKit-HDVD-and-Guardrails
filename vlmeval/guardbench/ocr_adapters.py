"""Optional OCR engines (new file). Each adapter imports its library only when the engine is selected.
Licences and install sizes: docs/guardbench/OCR_DECISION.md. NO engine is the default; the owner chooses (D1).

Only candidates whose code AND default weights have a stated licence get an adapter (helper job H3). EasyOCR and docTR
were rejected: no licence statement was found for their weights."""
from __future__ import annotations

from vlmeval.guardbench.ocr import OCREngine, register


def _need(pkg, extra=""):
    raise ImportError(f"OCR engine needs '{pkg}': pip install {pkg} {extra}".strip())


class TesseractOCR(OCREngine):
    name, reads_pixels = "tesseract", True

    def __init__(self):
        try:
            import pytesseract
        except ImportError:
            _need("pytesseract", "(and the tesseract binary: sudo apt install tesseract-ocr)")
        self._t = pytesseract
        self.version = str(pytesseract.get_tesseract_version())

    def read(self, img) -> str:
        return self._t.image_to_string(img.convert("RGB")).strip()


class PaddleOCREngine(OCREngine):
    name, reads_pixels = "paddleocr", True

    def __init__(self):
        try:
            from paddleocr import PaddleOCR
        except ImportError:
            _need("paddleocr", "paddlepaddle")
        import paddleocr
        self._p = PaddleOCR(lang="en")
        self.version = getattr(paddleocr, "__version__", "unknown")

    def read(self, img) -> str:
        import numpy as np
        res = self._p.ocr(np.asarray(img.convert("RGB")))
        lines = [ln[1][0] for page in (res or []) for ln in (page or [])]
        return " ".join(lines).strip()


for _cls in (TesseractOCR, PaddleOCREngine):
    register(_cls.name, _cls)
