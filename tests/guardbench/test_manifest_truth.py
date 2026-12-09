"""S2: manifests say what actually ran (model path + snapshot hash, GPU, dataset hash)."""
import types

from vlmeval.guardbench import modelinfo
from vlmeval.guardbench.manifest import build_manifest, file_sha256

HUB = "OpenGVLab/InternVL3_5-1B"


def test_env_path_in_hub_cache_records_snapshot_hash(tmp_path):
    snap = tmp_path / "models--OpenGVLab--InternVL3_5-1B" / "snapshots" / "2f71cf52542334823e48a46ffba0e2bc9add3446"
    snap.mkdir(parents=True)
    m = modelinfo.describe_model("InternVL3_5-1B-S0", {"GUARD_INTERNVL_PATH": str(snap)})
    assert m["model_kind"] == "real" and m["model_path"] == str(snap)
    assert m["model_snapshot"] == "2f71cf52542334823e48a46ffba0e2bc9add3446"
    assert "UNSET" not in m["model_revision"] and "2f71cf52" in m["model_revision"]


def test_plain_local_path_is_local_unhashed(tmp_path):
    p = tmp_path / "my-internvl"
    p.mkdir()
    m = modelinfo.describe_model("InternVL3_5-1B-S1R", {"GUARD_INTERNVL_PATH": str(p)})
    assert m["model_snapshot"] == "local, unhashed" and m["model_path"] == str(p)


def test_hub_id_when_no_path_set():
    m = modelinfo.describe_model("InternVL3_5-1B-S0", {})
    assert m["model_hub_id"] == HUB and m["model_path"] is None and "revision UNSET" in m["model_revision"]
    assert modelinfo.internvl_path({}) == HUB


def test_mock_model():
    m = modelinfo.describe_model("GuardMock-S2R", {"GUARD_INTERNVL_PATH": "/ignored"})
    assert m["model_kind"] == "mock" and m["model_revision"] == "mock-vlm" and m["model_path"] is None


def test_cpu_only(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    h = modelinfo.hardware_info(use_cuda=True)
    assert h == {"hardware_tag": "cpu", "gpu": None}
    assert modelinfo.hardware_info(use_cuda=False)["hardware_tag"] == "cpu"    # mock model never counts as GPU


def test_gpu_properties(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda i: types.SimpleNamespace(name="NVIDIA Fake 4090", total_memory=24 * 2**30))
    monkeypatch.setattr(torch.version, "cuda", "12.4", raising=False)
    monkeypatch.setattr(modelinfo, "_driver_version", lambda: "550.54")
    h = modelinfo.hardware_info(use_cuda=True)
    assert h["hardware_tag"] == "gpu:NVIDIA Fake 4090"
    assert h["gpu"] == {"name": "NVIDIA Fake 4090", "total_memory_gb": 24.0, "cuda_version": "12.4",
                        "driver_version": "550.54"}


def test_manifest_carries_model_hardware_and_data_hash(tmp_path):
    tsv = tmp_path / "d.tsv"
    tsv.write_text("a\tb\n")
    model = modelinfo.describe_model("GuardMock-S0", {})
    m = build_manifest(run_id="r", track="t1", sut="S0", precision="fp32", seed=0, item_ids=["a"], dataset="fixtures",
                       dataset_label="x", model_rev=model["model_revision"], prompt_templates={}, latencies_ms=[1.0],
                       model=model, hardware=modelinfo.hardware_info(False), dataset_tsv=tsv)
    assert m["model_kind"] == "mock" and m["hardware_tag"] == "cpu"
    assert m["dataset_tsv_sha256"] == file_sha256(tsv) and len(m["dataset_tsv_sha256"]) == 64
