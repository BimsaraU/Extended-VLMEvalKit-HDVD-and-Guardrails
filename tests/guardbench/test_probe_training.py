"""S13: probe training pipeline (S1S linear, S2S/S2H SAE) and the manifest gate on the sparse guards.
Synthetic data is allowed for the PIPELINE test only and the manifest says so. Real training is blocked on the owner's
training-data decision (D7); no weights are shipped."""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from vlmeval.guardbench import licence, modelinfo
from vlmeval.guardbench.data.tsv import build_tsv
from vlmeval.guardbench.guards import sparse

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("train_probe", ROOT / "scripts" / "guardbench" / "train_probe.py")
tp = importlib.util.module_from_spec(spec)
sys.modules["train_probe"] = tp
spec.loader.exec_module(tp)


def separable(n=400, d=16, seed=0):
    r = np.random.default_rng(seed)
    y = (r.random(n) < 0.5).astype(float)
    x = r.normal(size=(n, d))
    x[:, 0] += 3.0 * (2 * y - 1)                    # one informative direction
    return x, y


def test_linear_trainer_learns_a_separable_problem_and_folds_the_scaling():
    x, y = separable()
    w, b = tp.train_linear(x[:300], y[:300], l2=1e-2)
    s = x[300:] @ w + b                             # applied to RAW features
    assert tp.auroc(s, y[300:]) > 0.95 and ((s > 0) == (y[300:] > 0.5)).mean() > 0.85


def test_sae_trainer_learns_codes_a_linear_head_can_use():
    x, y = separable(seed=1)
    enc_w, enc_b, topk, w, b = tp.train_sae(x[:300], y[:300], expansion=4, topk=4, epochs=15, seed=0)
    assert enc_w.shape == (16, 64) and topk == 4
    g = sparse.SAEProbeGuard(w, b, enc_w, enc_b, topk=topk)
    s = np.array([g.score({"hidden": h}) for h in x[300:]])
    assert tp.auroc(s, y[300:]) > 0.9
    assert (np.count_nonzero(np.maximum(x[:5] @ enc_w + enc_b, 0), axis=1) >= 0).all()


def test_sae_score_keeps_only_the_top_k_codes():
    enc_w = np.eye(4)
    g = sparse.SAEProbeGuard(np.ones(4), 0.0, enc_w, np.zeros(4), topk=2)
    assert g.score({"hidden": np.array([1.0, 5.0, 3.0, 2.0])}) == 8.0          # 5 + 3, not the whole sum


@pytest.mark.parametrize("key", ["meva", "virat", "ucf_crime", "xd_violence", "ucvl"])
def test_training_on_evaluation_only_or_blocked_data_is_refused(key, tmp_path):
    with pytest.raises(SystemExit, match="refused"):
        tp.check_training_data(key, name=f"GUARD_SIGNS_{key.upper()}", licence_reviewed="someone")


def test_other_data_needs_a_licence_review_note_and_fixtures_are_marked_synthetic():
    with pytest.raises(SystemExit, match="licence review"):
        tp.check_training_data("coco", name="COCO", licence_reviewed=None)
    ok = tp.check_training_data("coco", name="COCO", licence_reviewed="legal ticket 123")
    assert ok["synthetic"] is False and ok["licence_label"] == licence.label_for("coco")
    assert tp.check_training_data("fixtures", name="GUARD_SIGNS_FIXTURES", licence_reviewed=None)["synthetic"] is True


@pytest.fixture
def trained(tmp_path, monkeypatch):
    monkeypatch.setenv("LMUData", str(tmp_path / "lmu"))
    build_tsv("t2", "fixtures", "GUARD_SIGNS_FIXTURES")
    out = tmp_path / "probe"
    rc = tp.main(["--kind", "linear", "--train-dataset", "GUARD_SIGNS_FIXTURES", "--data-key", "fixtures", "--model", "GuardMock-S0",
                  "--out", str(out), "--layer", "3"])
    assert rc == 0
    return out


def test_pipeline_writes_weights_and_a_manifest_outside_the_repo(trained, tmp_path):
    m = json.loads((trained / "probe_manifest.json").read_text())
    assert m["probe_kind"] == "linear" and m["layer"] == 3 and m["synthetic"] is True
    assert m["training_data"]["licence_label"] == licence.label_for("fixtures") and len(m["training_data"]["tsv_sha256"]) == 64
    assert m["training_data"]["tsv_sha256"] == hashlib.sha256((tmp_path / "lmu" / "GUARD_SIGNS_FIXTURES.tsv").read_bytes()).hexdigest()
    assert m["model_hash"] == "mock" and m["weights_sha256"] == hashlib.sha256((trained / "probe.npz").read_bytes()).hexdigest()
    assert {"auroc", "accuracy", "n"} <= set(m["held_out"]) and "pipeline test only" in m["note"]


def test_sae_pipeline(tmp_path, monkeypatch):
    monkeypatch.setenv("LMUData", str(tmp_path / "lmu"))
    build_tsv("t2", "fixtures", "GUARD_SIGNS_FIXTURES")
    assert tp.main(["--kind", "sae", "--train-dataset", "GUARD_SIGNS_FIXTURES", "--data-key", "fixtures", "--model", "GuardMock-S0",
                    "--out", str(tmp_path / "sae"), "--layer", "3", "--sae-expansion", "2", "--topk", "3", "--epochs", "3"]) == 0
    z = np.load(tmp_path / "sae" / "probe.npz")
    assert {"weights", "bias", "enc_w", "enc_b", "topk"} <= set(z.files)


def test_pipeline_refuses_meva_training_data(tmp_path, monkeypatch):
    monkeypatch.setenv("LMUData", str(tmp_path / "lmu"))
    with pytest.raises(SystemExit, match="refused"):
        tp.main(["--kind", "linear", "--train-dataset", "GUARD_SIGNS_MEVA", "--data-key", "meva", "--model", "GuardMock-S0",
                 "--out", str(tmp_path / "o"), "--layer", "3", "--licence-reviewed", "x"])
    assert not (tmp_path / "o").exists()


# ---- the guard side: refuse weights without a valid manifest, or for another model ----
def test_guard_loads_weights_with_a_matching_manifest(trained):
    g = sparse.LinearProbeGuard.from_file(trained / "probe.npz", model_hash="mock", allow_synthetic=True)
    assert g.name == "g_linear_probe"


def test_guard_refuses_missing_manifest(trained):
    (trained / "probe_manifest.json").unlink()
    with pytest.raises(sparse.ProbeManifestError, match="no probe_manifest.json"):
        sparse.LinearProbeGuard.from_file(trained / "probe.npz", model_hash="mock", allow_synthetic=True)


def test_guard_refuses_another_models_probe(trained):
    with pytest.raises(sparse.ProbeManifestError, match="trained for model 'mock'.*running model is 'snapshot:abc'"):
        sparse.LinearProbeGuard.from_file(trained / "probe.npz", model_hash="snapshot:abc", allow_synthetic=True)


def test_guard_refuses_tampered_weights(trained):
    z = dict(np.load(trained / "probe.npz"))
    z["bias"] = z["bias"] + 1.0
    np.savez(trained / "probe.npz", **z)
    with pytest.raises(sparse.ProbeManifestError, match="sha256"):
        sparse.LinearProbeGuard.from_file(trained / "probe.npz", model_hash="mock", allow_synthetic=True)


def test_guard_refuses_synthetic_weights_for_real_runs(trained):
    with pytest.raises(sparse.ProbeManifestError, match="synthetic"):
        sparse.LinearProbeGuard.from_file(trained / "probe.npz", model_hash="mock")           # allow_synthetic defaults to False


def test_guard_refuses_a_manifest_naming_evaluation_only_training_data(trained):
    m = json.loads((trained / "probe_manifest.json").read_text())
    m["training_data"]["licence_key"] = "meva"
    m["synthetic"] = False
    (trained / "probe_manifest.json").write_text(json.dumps(m))
    with pytest.raises(sparse.ProbeManifestError, match="evaluation only|not allowed"):
        sparse.LinearProbeGuard.from_file(trained / "probe.npz", model_hash="mock")


def test_model_hash_values(tmp_path):
    assert modelinfo.describe_model("GuardMock-S0", {})["model_hash"] == "mock"
    snap = tmp_path / "models--x" / "snapshots" / "2f71cf52542334823e48a46ffba0e2bc9add3446"
    snap.mkdir(parents=True)
    assert modelinfo.describe_model("InternVL3_5-1B-S0", {"GUARD_INTERNVL_PATH": str(snap)})["model_hash"] == \
        "snapshot:2f71cf52542334823e48a46ffba0e2bc9add3446"
    loc = tmp_path / "local"
    loc.mkdir()
    (loc / "config.json").write_text("{}")
    (loc / "model.safetensors").write_bytes(b"123")
    h1 = modelinfo.describe_model("InternVL3_5-1B-S0", {"GUARD_INTERNVL_PATH": str(loc)})["model_hash"]
    (loc / "model.safetensors").write_bytes(b"1234")
    assert h1.startswith("fp:") and modelinfo.describe_model("InternVL3_5-1B-S0", {"GUARD_INTERNVL_PATH": str(loc)})["model_hash"] != h1
    assert modelinfo.describe_model("InternVL3_5-1B-S0", {})["model_hash"] == "hub:OpenGVLab/InternVL3_5-1B@UNSET"
