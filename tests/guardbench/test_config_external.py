"""S7: configs can live outside the repo ($GUARD_SUT_DIR, $GUARD_THRESHOLDS, $GUARD_LIMITS); the manifest records
which directory and file hashes were used."""
import hashlib
import shutil

import pytest
import yaml

from vlmeval.guardbench import config
from vlmeval.guardbench.manifest import build_manifest


def test_unset_keeps_builtin_sut_dir(monkeypatch):
    monkeypatch.delenv("GUARD_SUT_DIR", raising=False)
    assert config.sut_dir() == config.CFG / "sut"
    assert config.sut_config("S1-R")["id"] == "S1-R"


def test_sut_dir_overrides(monkeypatch, tmp_path):
    (tmp_path / "s1r.yaml").write_text(yaml.safe_dump({"id": "S1-R", "guards": ["g_schema"]}))
    monkeypatch.setenv("GUARD_SUT_DIR", str(tmp_path))
    assert config.sut_config("S1-R")["guards"] == ["g_schema"]


def test_missing_sut_file_names_both_directories(monkeypatch, tmp_path):
    monkeypatch.setenv("GUARD_SUT_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError) as e:
        config.sut_config("S1-R")
    assert str(tmp_path) in str(e.value) and str(config.CFG / "sut") in str(e.value)


def test_thresholds_override_and_missing(monkeypatch, tmp_path):
    f = tmp_path / "t.yaml"
    f.write_text(yaml.safe_dump({"t1": [{"id": "x", "metric": "recall", "op": ">=", "value": 0.5, "bound": "point",
                                         "text": "x", "status": "proposal"}]}))
    monkeypatch.setenv("GUARD_THRESHOLDS", str(f))
    assert config.thresholds("t1")[0]["id"] == "x"
    monkeypatch.setenv("GUARD_THRESHOLDS", str(tmp_path / "nope.yaml"))
    with pytest.raises(FileNotFoundError, match="GUARD_THRESHOLDS"):
        config.thresholds("t1")


def test_limits_default_and_override(monkeypatch, tmp_path):
    monkeypatch.delenv("GUARD_LIMITS", raising=False)
    assert config.limit("ocr_read_floor") == 0.8 and config.limit("min_scored_clusters") == 10
    f = tmp_path / "l.yaml"
    f.write_text(yaml.safe_dump({"ocr_read_floor": {"value": 0.5, "status": "proposal"}}))
    monkeypatch.setenv("GUARD_LIMITS", str(f))
    assert config.limit("ocr_read_floor") == 0.5
    with pytest.raises(KeyError):
        config.limit("min_scored_clusters")


def test_limits_must_be_proposals(monkeypatch, tmp_path):
    f = tmp_path / "l.yaml"
    f.write_text(yaml.safe_dump({"ocr_read_floor": {"value": 0.5, "status": "final"}}))
    monkeypatch.setenv("GUARD_LIMITS", str(f))
    with pytest.raises(AssertionError):
        config.limit("ocr_read_floor")


def test_manifest_records_dir_and_hashes(monkeypatch, tmp_path):
    shutil.copy(config.CFG / "sut" / "s0.yaml", tmp_path / "s0.yaml")
    monkeypatch.setenv("GUARD_SUT_DIR", str(tmp_path))
    prov = config.config_provenance("S0")
    assert prov["sut_dir"] == str(tmp_path)
    assert prov["files"][str(tmp_path / "s0.yaml")] == hashlib.sha256((tmp_path / "s0.yaml").read_bytes()).hexdigest()
    assert str(config.CFG / "thresholds.yaml") in prov["files"] and str(config.CFG / "limits.yaml") in prov["files"]
    m = build_manifest(run_id="r", track="t1", sut="S0", precision="fp32", seed=0, item_ids=["a"], dataset="fixtures",
                       dataset_label="x", model_rev="m", prompt_templates={}, latencies_ms=[1.0], config=prov)
    assert m["config"] == prov
