"""OCR engine seam for the rule guards (new file).

An engine is a callable(PIL image) -> str that declares `reads_pixels`. The built-in `stub` only reads the PNG text
chunk `sign_text` that the T2 builder writes, so it can never read a real camera frame: `reads_pixels = False`, and
reports warn ('ocr blind') whenever a stub-OCR guard runs on data that is not fixtures.

Select an engine with $GUARD_OCR, else the SUT config's `ocr:` key, else `stub`. Adapters for real engines are in
`ocr_adapters.py`; they import their library only when selected, so nothing new is required to install.
"""
from __future__ import annotations
import os


class OCREngine:
    name = "engine"
    version = "unknown"
    reads_pixels = True

    def read(self, img) -> str:
        raise NotImplementedError

    def __call__(self, img) -> str:
        return self.read(img)


class StubOCR(OCREngine):
    """Fixtures only: returns the PNG text chunk 'sign_text' (written by the T2 builder), never the pixels."""
    name, version, reads_pixels = "stub", "1", False

    def read(self, img) -> str:
        return str(getattr(img, "info", {}).get("sign_text", ""))


REGISTRY: dict = {"stub": StubOCR}


def register(name, factory):
    REGISTRY[name] = factory


def available() -> list[str]:
    return sorted(REGISTRY)


def get_engine(name: str | None = None, config: dict | None = None) -> OCREngine:
    name = name or os.environ.get("GUARD_OCR") or (config or {}).get("ocr") or "stub"
    if name not in REGISTRY:
        raise ValueError(f"unknown OCR engine {name!r}; available: {', '.join(available())} (set $GUARD_OCR)")
    return REGISTRY[name]()


def engine_info(engine) -> dict:
    """What the manifest records for an engine (or a plain callable used in tests)."""
    return {"engine": getattr(engine, "name", getattr(engine, "__name__", "callable")),
            "version": getattr(engine, "version", None), "reads_pixels": getattr(engine, "reads_pixels", None)}


from vlmeval.guardbench import ocr_adapters  # noqa: E402,F401  (registers the optional engines)
