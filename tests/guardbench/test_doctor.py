"""S4: the environment doctor. Each check is tested by mocking the failure and asserting the fix text it prints."""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("doctor", ROOT / "scripts" / "guardbench" / "doctor.py")
doctor = importlib.util.module_from_spec(spec)
sys.modules["doctor"] = doctor
spec.loader.exec_module(doctor)

GOOD_VERSIONS = {"transformers": "4.57.1", "tokenizers": "0.22.2", "huggingface-hub": "0.36.2", "datasets": "5.0.1",
                 "gradio": "5.50.0", "gradio-client": "1.14.0", "sentence-transformers": "5.7.0", "pandas": "2.3.3"}


class FakeCtx(doctor.Ctx):
    def __init__(self, env=None, versions=None, tools=("ffmpeg", "ffprobe"), cmds=None, repo=Path("/repo")):
        super().__init__(env=env or {}, repo=repo)
        self.versions, self.tools, self.cmds = dict(GOOD_VERSIONS if versions is None else versions), set(tools), cmds or {}

    def version(self, pkg):
        return self.versions.get(doctor.canon(pkg))

    def which(self, name):
        return f"/usr/bin/{name}" if name in self.tools else None

    def run(self, cmd):
        key = "nvidia-smi-apps" if any("compute-apps" in a for a in cmd) else cmd[0]
        return self.cmds.get(key, (127, ""))


def one(results, name):
    return next(r for r in results if r.name == name)


def good_model(tmp_path):
    m = tmp_path / "InternVL"
    m.mkdir()
    (m / "config.json").write_text(json.dumps({"architectures": ["InternVLChatModel"],
                                               "auto_map": {"AutoModel": "modeling_internvl_chat.InternVLChatModel"}}))
    (m / "modeling_internvl_chat.py").write_text("class InternVLChatModel:\n    def chat(self, tokenizer, pixel_values, q):\n        ...\n")
    (m / "model.safetensors").write_bytes(b"x")
    return m


def test_constraints_file_parses():
    c = doctor.read_constraints(ROOT / "requirements" / "guardbench-constraints.txt")
    assert c["transformers"] == "4.57.1" and c["huggingface-hub"] == "0.36.2" and c["pandas"] == "2.3.3" and len(c) == 8


def test_versions_ok_and_mismatch_prints_the_install_command():
    cons = doctor.read_constraints(ROOT / "requirements" / "guardbench-constraints.txt")
    assert doctor.check_versions(FakeCtx(), cons)[0].ok
    r = doctor.check_versions(FakeCtx(versions={**GOOD_VERSIONS, "transformers": "5.26.0", "pandas": None}), cons)[0]
    assert not r.ok and "transformers 5.26.0 (want 4.57.1)" in r.detail and "pandas not installed" in r.detail
    assert r.fix.startswith("pip install ") and "'transformers==4.57.1'" in r.fix and "'pandas==2.3.3'" in r.fix


def test_local_version_suffix_is_ignored():
    cons = {"torch": "2.4.0"}
    assert doctor.check_versions(FakeCtx(versions={"torch": "2.4.0+cu121"}), cons)[0].ok


def test_model_path_unset_and_missing(tmp_path):
    r = doctor.check_model(FakeCtx())[0]
    assert not r.ok and "GUARD_INTERNVL_PATH" in r.detail and "export GUARD_INTERNVL_PATH=" in r.fix
    r = doctor.check_model(FakeCtx(env={"GUARD_INTERNVL_PATH": str(tmp_path / "nope")}))[0]
    assert not r.ok and "does not exist" in r.detail


def test_model_ok(tmp_path):
    assert doctor.check_model(FakeCtx(env={"GUARD_INTERNVL_PATH": str(good_model(tmp_path))}))[0].ok


def test_native_hf_checkpoint_is_rejected_with_the_chat_error(tmp_path):
    m = tmp_path / "native"
    m.mkdir()
    (m / "config.json").write_text(json.dumps({"architectures": ["InternVLForConditionalGeneration"], "model_type": "internvl"}))
    (m / "model.safetensors").write_bytes(b"x")
    r = doctor.check_model(FakeCtx(env={"GUARD_INTERNVL_PATH": str(m)}))[0]
    assert not r.ok and "'InternVLModel' object has no attribute 'chat'" in r.detail
    assert "remote-code" in r.fix and "InternVL3_5-1B" in r.fix and "-HF" in r.fix


def test_model_without_weights_is_rejected(tmp_path):
    m = good_model(tmp_path)
    (m / "model.safetensors").unlink()
    r = doctor.check_model(FakeCtx(env={"GUARD_INTERNVL_PATH": str(m)}))[0]
    assert not r.ok and "no weights" in r.detail


def test_offline_flags():
    ok = doctor.check_offline(FakeCtx(env={"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}))[0]
    assert ok.ok
    bad = doctor.check_offline(FakeCtx(env={"USE_HUB_KERNELS": "1"}))[0]
    assert not bad.ok and "HF_HUB_OFFLINE" in bad.detail and "USE_HUB_KERNELS" in bad.detail
    assert "export HF_HUB_OFFLINE=1" in bad.fix and "unset USE_HUB_KERNELS" in bad.fix and "kernels-community/activation" in bad.detail


def test_breaking_combination_transformers_5_with_remote_code():
    r = doctor.check_breaking(FakeCtx(versions={**GOOD_VERSIONS, "transformers": "5.1.0"}))
    t = one(r, "known breaking combination: transformers>=5 + remote-code model")
    assert not t.ok and "all_tied_weights_keys" in t.detail and "pip install 'transformers==4.57.1'" in t.fix


def test_breaking_combination_datasets_520_with_hub_0362():
    r = doctor.check_breaking(FakeCtx(versions={**GOOD_VERSIONS, "datasets": "5.2.0"}))
    d = one(r, "known breaking combination: datasets 5.2.0 + huggingface_hub 0.36.2")
    assert not d.ok and "BucketNotFoundError" in d.detail and "pip install 'datasets==5.0.1'" in d.fix
    assert all(x.ok for x in doctor.check_breaking(FakeCtx()))


def test_lmudata(tmp_path):
    other = tmp_path / "other"
    mine = tmp_path / "mine"
    other.mkdir(), mine.mkdir()
    assert not doctor.check_lmudata(FakeCtx())[0].ok
    assert "does not exist" in doctor.check_lmudata(FakeCtx(env={"LMUData": str(tmp_path / "x")}))[0].detail
    r = doctor.check_lmudata(FakeCtx(env={"LMUData": str(other), "EXISTING_LMUDATA": str(other)}))[0]
    assert not r.ok and "other benches" in r.detail and "export LMUData=" in r.fix
    assert doctor.check_lmudata(FakeCtx(env={"LMUData": str(mine), "EXISTING_LMUDATA": str(other)}))[0].ok


def test_gpu_missing_free_memory_and_busy(tmp_path):
    r = doctor.check_gpu(FakeCtx(), min_free_gb=4)[0]
    assert not r.ok and "nvidia-smi" in r.detail
    assert doctor.check_gpu(FakeCtx(), min_free_gb=4, allow_cpu=True)[0].level == "warn"
    q = "0, NVIDIA Fake, 24000, 100, 24000"        # index, name, total MiB, used MiB, free MiB
    ok = doctor.check_gpu(FakeCtx(cmds={"nvidia-smi": (0, q)}), min_free_gb=4)
    assert all(x.ok for x in ok)
    busy = doctor.check_gpu(FakeCtx(cmds={"nvidia-smi": (0, q), "nvidia-smi-apps": (0, "4242, python, 2000")}), min_free_gb=4)
    assert all(x.ok for x in busy) and any(x.level == "warn" and "4242" in x.detail for x in busy)
    small = doctor.check_gpu(FakeCtx(cmds={"nvidia-smi": (0, "0, NVIDIA Fake, 8000, 6000, 2000")}), min_free_gb=4)[0]
    assert not small.ok and "2.0 GB free" in small.detail and "nvidia-smi" in small.fix


def test_ffmpeg_missing():
    r = doctor.check_ffmpeg(FakeCtx(tools=("ffprobe",)))[0]
    assert not r.ok and "ffmpeg" in r.detail and "sudo apt install ffmpeg" in r.fix
    assert doctor.check_ffmpeg(FakeCtx())[0].ok


def test_dirs_exist_and_are_outside_the_repo(tmp_path):
    repo = tmp_path / "repo"
    (repo / "inside").mkdir(parents=True)
    work, data = tmp_path / "work", tmp_path / "data"
    work.mkdir(), data.mkdir()
    env = {"GUARD_WORK_DIR": str(work), "GUARD_DATA_ROOT": str(data)}
    assert all(r.ok for r in doctor.check_dirs(FakeCtx(env=env, repo=repo)))     # GUARD_SUT_DIR optional
    res = doctor.check_dirs(FakeCtx(env={**env, "GUARD_WORK_DIR": str(repo / "inside")}, repo=repo))
    w = one(res, "GUARD_WORK_DIR")
    assert not w.ok and "inside the repo" in w.detail and "mkdir -p" in w.fix
    res = doctor.check_dirs(FakeCtx(env={"GUARD_DATA_ROOT": str(data)}, repo=repo))
    assert "not set" in one(res, "GUARD_WORK_DIR").detail
    res = doctor.check_dirs(FakeCtx(env={**env, "GUARD_SUT_DIR": str(tmp_path / "gone")}, repo=repo))
    assert not one(res, "GUARD_SUT_DIR").ok


def test_main_exit_code_and_json(tmp_path, capsys):
    rc = doctor.main(["--json"], ctx=FakeCtx(env={}))
    out = json.loads(capsys.readouterr().out)
    assert rc == 1 and out["ok"] is False and any(not c["ok"] and c["fix"] for c in out["checks"])


# ---- the optional variables added by S1, S7, S9, S13 ----
def test_optional_files_must_exist_when_set(tmp_path):
    res = doctor.check_optional(FakeCtx(env={}))
    assert all(r.ok for r in res)                                      # all optional: nothing set, nothing to check
    for var in ("GUARD_THRESHOLDS", "GUARD_LIMITS", "GUARD_VIRAT_AGREEMENT"):
        r = one(doctor.check_optional(FakeCtx(env={var: str(tmp_path / "nope")})), var)
        assert not r.ok and "is not a file" in r.detail and var in r.fix


def test_hidden_layer_must_be_an_integer():
    assert one(doctor.check_optional(FakeCtx(env={"GUARD_HIDDEN_LAYER": "20"})), "GUARD_HIDDEN_LAYER").ok
    r = one(doctor.check_optional(FakeCtx(env={"GUARD_HIDDEN_LAYER": "twenty"})), "GUARD_HIDDEN_LAYER")
    assert not r.ok and "integer" in r.detail and "export GUARD_HIDDEN_LAYER=20" in r.fix


def test_ocr_engine_must_be_known_and_installed():
    assert one(doctor.check_optional(FakeCtx(env={"GUARD_OCR": "stub"})), "GUARD_OCR").level == "warn"      # stub cannot read pixels
    r = one(doctor.check_optional(FakeCtx(env={"GUARD_OCR": "nope"})), "GUARD_OCR")
    assert not r.ok and "unknown" in r.detail and "tesseract" in r.detail
    r = one(doctor.check_optional(FakeCtx(env={"GUARD_OCR": "tesseract"}, tools=())), "GUARD_OCR")
    assert not r.ok and "pip install pytesseract" in r.fix and "sudo apt install tesseract-ocr" in r.fix


def test_probe_weights_need_a_valid_manifest(tmp_path):
    w = tmp_path / "probe.npz"
    w.write_bytes(b"weights")
    r = one(doctor.check_optional(FakeCtx(env={"GUARD_PROBE_WEIGHTS": str(w)})), "GUARD_PROBE_WEIGHTS")
    assert not r.ok and "probe_manifest.json" in r.detail and "train_probe.py" in r.fix
    sha = hashlib.sha256(b"weights").hexdigest()
    (tmp_path / "probe_manifest.json").write_text(json.dumps({"weights_sha256": sha, "synthetic": True, "model_hash": "mock"}))
    r = one(doctor.check_optional(FakeCtx(env={"GUARD_PROBE_WEIGHTS": str(w)})), "GUARD_PROBE_WEIGHTS")
    assert not r.ok and "synthetic" in r.detail
    (tmp_path / "probe_manifest.json").write_text(json.dumps({"weights_sha256": "0" * 64, "synthetic": False, "model_hash": "x"}))
    assert "sha256" in one(doctor.check_optional(FakeCtx(env={"GUARD_PROBE_WEIGHTS": str(w)})), "GUARD_PROBE_WEIGHTS").detail
    (tmp_path / "probe_manifest.json").write_text(json.dumps({"weights_sha256": sha, "synthetic": False, "model_hash": "x"}))
    assert one(doctor.check_optional(FakeCtx(env={"GUARD_PROBE_WEIGHTS": str(w)})), "GUARD_PROBE_WEIGHTS").ok
