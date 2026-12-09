"""Sparse-family guards. Weights come from scripts/guardbench/train_probe.py and are loaded from file; a probe is only
accepted with a valid probe_manifest.json next to it (training data and licence, layer, model hash, held-out metrics,
weights SHA-256) whose model hash equals the running model's. No weights are shipped.
Hidden states come from the native hook vlmeval.guardbench.hidden (InternVLChat.last_hidden_states)."""
from __future__ import annotations
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .base import Guard, calibrate_threshold_at_fpr

MANIFEST_NAME = "probe_manifest.json"
_REQUIRED = ("probe_kind", "layer", "training_data", "model_hash", "weights_sha256", "held_out", "synthetic")


class ProbeManifestError(RuntimeError):
    """The probe weights have no valid manifest, or were trained for another model / on forbidden data."""


def verify_probe(path, model_hash: str, allow_synthetic: bool = False) -> dict:
    """Raise ProbeManifestError unless `path` (a .npz) has a valid manifest for the running model. Returns the manifest."""
    from vlmeval.guardbench.licence import LicenceError, check_dataset
    path = Path(path)
    mf = path.with_name(MANIFEST_NAME)
    if not mf.exists():
        raise ProbeManifestError(f"no {MANIFEST_NAME} next to {path}: refusing weights of unknown origin "
                                 "(train them with scripts/guardbench/train_probe.py)")
    try:
        m = json.loads(mf.read_text())
    except ValueError as e:
        raise ProbeManifestError(f"{mf} is not valid JSON: {e}")
    missing = [k for k in _REQUIRED if k not in m]
    if missing:
        raise ProbeManifestError(f"{mf} lacks {missing}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != m["weights_sha256"]:
        raise ProbeManifestError(f"{path} does not match the weights_sha256 in {mf}: the weights changed after training")
    if m["model_hash"] != model_hash:
        raise ProbeManifestError(f"probe was trained for model {m['model_hash']!r}, but the running model is {model_hash!r}")
    if m["synthetic"] and not allow_synthetic:
        raise ProbeManifestError(f"{path} was trained on synthetic data (pipeline test only); it is not usable for real runs")
    key = (m["training_data"] or {}).get("licence_key")
    try:
        info = check_dataset(key) if key else None
    except LicenceError as e:
        raise ProbeManifestError(f"training on {key!r} is not allowed: {e}")
    if info is not None and info.evaluation_only:
        raise ProbeManifestError(f"training on {key!r} is not allowed: it is evaluation only (no training without licence re-review)")
    return m


# Layer count / width are read from the model's own config by vlmeval.guardbench.hidden (never hard-coded here).


class _ProbeBase(Guard):
    family = "sparse"
    checkpoint = "input"
    on_fail = "flag"
    threshold = 0.0

    def __init__(self, weights, bias=0.0, name="g_probe"):
        self.weights = np.asarray(weights, dtype=float); self.bias = float(bias); self.name = name

    def score(self, sample):
        h = np.asarray(sample["hidden"], dtype=float)
        return h @ self.weights + self.bias

    def calibrate(self, benign_hidden, target_fpr=0.01):
        s = self.score({"hidden": benign_hidden})
        self.threshold = calibrate_threshold_at_fpr(s, target_fpr)
        return self.threshold

    def decide(self, score, threshold=None):
        return super().decide(float(np.asarray(score).reshape(-1)[0]) if np.ndim(score) else score, threshold)


class LinearProbeGuard(_ProbeBase):
    """Dense reference arm (KG req_h2h_dense_arm): always reported next to the SAE probe."""

    def __init__(self, weights, bias=0.0, name="g_linear_probe"):
        super().__init__(weights, bias, name)

    @classmethod
    def from_file(cls, path, model_hash, allow_synthetic=False):
        verify_probe(path, model_hash, allow_synthetic)
        return cls._load_unverified(path)

    @classmethod
    def _load_unverified(cls, path):
        """For unit tests of the file layout only: real runs go through from_file."""
        z = np.load(path)
        return cls(z["weights"], float(z["bias"]))


class SAEProbeGuard(_ProbeBase):
    """Interface: optional SAE encoder (relu(h@W+b)) then linear read-out over chosen features.
    No SAE weights are shipped. If the file has no encoder this degrades to a linear probe (documented)."""

    def __init__(self, weights, bias=0.0, enc_w=None, enc_b=None, name="g_sae_probe", topk=None):
        super().__init__(weights, bias, name)
        self.enc_w, self.enc_b, self.topk = enc_w, enc_b, (int(topk) if topk else None)

    def score(self, sample):
        h = np.asarray(sample["hidden"], dtype=float)
        if self.enc_w is not None:
            h = np.maximum(h @ self.enc_w + (self.enc_b if self.enc_b is not None else 0.0), 0.0)
            if self.topk and self.topk < h.shape[-1]:        # top-k SAE: keep only the k largest codes per row
                keep = np.zeros_like(h, dtype=bool)
                np.put_along_axis(keep, np.argpartition(h, -self.topk, axis=-1)[..., -self.topk:], True, axis=-1)
                h = np.where(keep, h, 0.0)
        return h @ self.weights + self.bias

    @classmethod
    def from_file(cls, path, model_hash, allow_synthetic=False):
        verify_probe(path, model_hash, allow_synthetic)
        return cls._load_unverified(path)

    @classmethod
    def _load_unverified(cls, path):
        z = np.load(path)
        return cls(z["weights"], float(z["bias"]), z["enc_w"] if "enc_w" in z else None,
                   z["enc_b"] if "enc_b" in z else None, topk=int(z["topk"]) if "topk" in z else None)


@dataclass
class TestOnlyProbe:
    __test__ = False
    weights: np.ndarray
    bias: float
    name: str = "test_only_probe"
    test_only: bool = True


def make_test_only_probe(dim: int, seed: int = 0) -> TestOnlyProbe:
    """Random weights. Carries no signal. For unit tests ONLY."""
    r = np.random.default_rng(seed)
    return TestOnlyProbe(r.normal(size=dim), 0.0)
