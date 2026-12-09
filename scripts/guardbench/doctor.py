"""Environment doctor for the guardbench: checks the machine before any run and prints the exact fix for each failure.
Standard library + PyYAML only (it never imports vlmeval or torch, so it runs even in a broken environment).

    python scripts/guardbench/doctor.py            # human-readable
    python scripts/guardbench/doctor.py --json     # machine-readable
    python scripts/guardbench/doctor.py --allow-cpu   # no GPU is expected (setup checks with GuardMock-* only)

Exit code 0 only when nothing failed (warnings do not fail).
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CONSTRAINTS = REPO / "requirements" / "guardbench-constraints.txt"
LIMITS = REPO / "vlmeval" / "guardbench" / "configs" / "limits.yaml"
HUB_ID = "OpenGVLab/InternVL3_5-1B"


def canon(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


@dataclass
class Result:
    name: str
    level: str            # ok | warn | fail
    detail: str = ""
    fix: str = ""

    @property
    def ok(self) -> bool:
        return self.level != "fail"


def OK(name, detail=""):
    return Result(name, "ok", detail)


def FAIL(name, detail, fix):
    return Result(name, "fail", detail, fix)


def WARN(name, detail, fix=""):
    return Result(name, "warn", detail, fix)


class Ctx:
    """Everything a check reads from the machine; tests replace it."""

    def __init__(self, env=None, repo=REPO):
        self.env = dict(os.environ if env is None else env)
        self.repo = Path(repo)

    def version(self, pkg):
        try:
            return importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            return None

    def which(self, name):
        return shutil.which(name)

    def run(self, cmd):
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
            return p.returncode, p.stdout
        except Exception:
            return 127, ""


def read_constraints(path=CONSTRAINTS) -> dict:
    out = {}
    for line in Path(path).read_text().splitlines():
        m = re.match(r"^\s*([A-Za-z0-9_.\-]+)\s*==\s*([^\s#]+)", line)
        if m:
            out[canon(m.group(1))] = m.group(2)
    return out


def _base(v):
    return v.split("+")[0] if v else v


def _major(v):
    try:
        return int(v.split(".")[0])
    except Exception:
        return 0


def _pin(name, cons):
    return f"'{name}=={cons[canon(name)]}'" if canon(name) in cons else name


# ---- checks ---------------------------------------------------------------------------------------------------
def check_versions(ctx, cons):
    bad, fixes = [], []
    for pkg, want in cons.items():
        have = ctx.version(pkg)
        if have is None:
            bad.append(f"{pkg} not installed (want {want})")
        elif _base(have) != want:
            bad.append(f"{pkg} {have} (want {want})")
        else:
            continue
        fixes.append(f"'{pkg}=={want}'")
    if not bad:
        return [OK("installed versions match the constraints", f"{len(cons)} packages")]
    return [FAIL("installed versions match the constraints", "; ".join(bad), "pip install " + " ".join(fixes))]


def check_model(ctx):
    name = "GUARD_INTERNVL_PATH is a remote-code InternVL checkpoint with .chat()"
    fix_set = (f"huggingface-cli download {HUB_ID} --local-dir ~/models/InternVL3_5-1B   # needs your OK: it downloads "
               "about 2 GB (use the remote-code repo, not the -HF one); then: export GUARD_INTERNVL_PATH=~/models/InternVL3_5-1B")
    p = ctx.env.get("GUARD_INTERNVL_PATH")
    if not p:
        return [FAIL(name, "GUARD_INTERNVL_PATH is not set", "export GUARD_INTERNVL_PATH=<dir of the checkpoint>   # or: " + fix_set)]
    d = Path(p).expanduser()
    if not d.is_dir():
        return [FAIL(name, f"{d} does not exist", fix_set)]
    try:
        cfg = json.loads((d / "config.json").read_text())
    except Exception as e:
        return [FAIL(name, f"{d}/config.json unreadable ({type(e).__name__})", fix_set)]
    arch = " ".join(cfg.get("architectures") or [])
    remote = "InternVLChatModel" in arch and "AutoModel" in (cfg.get("auto_map") or {})
    code = d / "modeling_internvl_chat.py"
    has_chat = code.exists() and re.search(r"def\s+chat\s*\(", code.read_text()) is not None
    if not (remote and has_chat):
        return [FAIL(name, f"{d} is not the remote-code format (architectures: {arch or 'none'}); the native HF format has no "
                           "chat(): \"'InternVLModel' object has no attribute 'chat'\"",
                     f"point GUARD_INTERNVL_PATH at the remote-code checkpoint ({HUB_ID}, not the -HF one): {fix_set}")]
    if not (any(d.glob("*.safetensors")) or any(d.glob("pytorch_model*.bin"))):
        return [FAIL(name, f"{d} has the code but no weights (*.safetensors / pytorch_model*.bin)", fix_set)]
    return [OK(name, str(d))]


def check_offline(ctx):
    name = "offline mode is set"
    bad, fix = [], []
    for v in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        if ctx.env.get(v) != "1":
            bad.append(f"{v} is not 1")
            fix.append(f"export {v}=1")
    if ctx.env.get("USE_HUB_KERNELS") not in (None, "", "0"):
        bad.append("USE_HUB_KERNELS is set (transformers 5.x then tries to fetch kernels-community/activation while offline)")
        fix.append("unset USE_HUB_KERNELS")
    return [FAIL(name, "; ".join(bad), "; ".join(fix))] if bad else [OK(name)]


def check_breaking(ctx):
    out = []
    n1 = "known breaking combination: transformers>=5 + remote-code model"
    tv = ctx.version("transformers")
    if tv and _major(tv) >= 5:
        out.append(FAIL(n1, f"transformers {tv}: the InternVL remote-code model fails to load (all_tied_weights_keys)",
                        "pip install 'transformers==4.57.1' 'tokenizers==0.22.2'"))
    else:
        out.append(OK(n1))
    n2 = "known breaking combination: datasets 5.2.0 + huggingface_hub 0.36.2"
    if ctx.version("datasets") == "5.2.0" and _base(ctx.version("huggingface_hub")) == "0.36.2":
        out.append(FAIL(n2, "this pair raises BucketNotFoundError", "pip install 'datasets==5.0.1'"))
    else:
        out.append(OK(n2))
    return out


def _same(a, b):
    try:
        return Path(a).expanduser().resolve() == Path(b).expanduser().resolve()
    except Exception:
        return False


def check_lmudata(ctx):
    name = "LMUData is this bench's own directory"
    p = ctx.env.get("LMUData")
    if not p:
        return [FAIL(name, "LMUData is not set", "export LMUData=<a new directory for this bench's TSVs>")]
    if not Path(p).expanduser().is_dir():
        return [FAIL(name, f"{p} does not exist", f"mkdir -p {p}")]
    other = ctx.env.get("EXISTING_LMUDATA")
    if other and _same(p, other):
        return [FAIL(name, f"LMUData is the same directory as EXISTING_LMUDATA ({other}), the other benches' data",
                     "export LMUData=<a different, new directory>   # never share the other benches' LMUData")]
    return [OK(name, p) if other else WARN(name, f"{p} (EXISTING_LMUDATA is not set, so it was not compared with "
                                                 "the other benches' LMUData)", "export EXISTING_LMUDATA=<the other install's LMUData>")]


def check_gpu(ctx, min_free_gb, allow_cpu=False):
    name = "GPU free memory"
    if not ctx.which("nvidia-smi") and ctx.run(["nvidia-smi"])[0] != 0:
        msg = "nvidia-smi not found or failed: no usable NVIDIA GPU"
        fix = "real-model runs need a GPU; use the GuardMock-* models for setup checks, or run on the GPU machine"
        return [WARN(name, msg, fix) if allow_cpu else FAIL(name, msg, fix + " (or pass --allow-cpu)")]
    rc, out = ctx.run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,memory.free",
                       "--format=csv,noheader,nounits"])
    rows = [[x.strip() for x in ln.split(",")] for ln in out.splitlines() if ln.strip()]
    if rc != 0 or not rows or len(rows[0]) < 5:
        return [WARN(name, "nvidia-smi gave no readable answer", "run: nvidia-smi")]
    res = []
    free_gb = float(rows[0][4]) / 1024
    if free_gb < min_free_gb:
        res.append(FAIL(name, f"{rows[0][1]}: {free_gb:.1f} GB free, need {min_free_gb} GB (limit min_free_gpu_gb, proposal)",
                        "free the GPU: see what holds it with  nvidia-smi  and stop that process, or pick another GPU "
                        "with CUDA_VISIBLE_DEVICES"))
    else:
        res.append(OK(name, f"{rows[0][1]}: {free_gb:.1f} GB free"))
    rc2, apps = ctx.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"])
    procs = [ln.strip() for ln in apps.splitlines() if ln.strip()] if rc2 == 0 else []
    if procs:
        res.append(WARN("GPU in use by another process", "; ".join(procs), "check that these are yours to share: nvidia-smi"))
    return res


def check_ffmpeg(ctx):
    missing = [t for t in ("ffmpeg", "ffprobe") if not ctx.which(t)]
    name = "ffmpeg and ffprobe are installed"
    return [FAIL(name, f"missing: {', '.join(missing)}", "sudo apt install ffmpeg")] if missing else [OK(name)]


def _outside(p, repo):
    p, repo = Path(p).expanduser().resolve(), Path(repo).resolve()
    return p != repo and repo not in p.parents


def check_dirs(ctx):
    out = []
    for var, required in (("GUARD_WORK_DIR", True), ("GUARD_DATA_ROOT", True), ("GUARD_SUT_DIR", False)):
        p = ctx.env.get(var)
        if not p:
            out.append(FAIL(var, f"{var} is not set", f"mkdir -p <dir outside the repo> && export {var}=<dir>")
                       if required else OK(var, "not set (built-in configs are used)"))
        elif not Path(p).expanduser().is_dir():
            out.append(FAIL(var, f"{p} does not exist", f"mkdir -p {p}"))
        elif not _outside(p, ctx.repo):
            out.append(FAIL(var, f"{p} is inside the repo ({ctx.repo})", f"mkdir -p ~/guardbench/{var.lower()} && export {var}=~/guardbench/{var.lower()}"))
        else:
            out.append(OK(var, p))
    return out


def check_optional(ctx):
    """The optional variables: each is only checked when set (a set-but-wrong value is a failure)."""
    out = []
    for var in ("GUARD_THRESHOLDS", "GUARD_LIMITS", "GUARD_VIRAT_AGREEMENT"):
        p = ctx.env.get(var)
        if not p:
            out.append(OK(var, "not set (built-in default)" if var != "GUARD_VIRAT_AGREEMENT" else "not set (VIRAT data is refused)"))
        elif not Path(p).expanduser().is_file():
            out.append(FAIL(var, f"{p} is not a file", f"export {var}=<path of an existing file>   # or: unset {var}"))
        else:
            out.append(OK(var, p))
    layer = ctx.env.get("GUARD_HIDDEN_LAYER")
    if layer:
        try:
            int(layer)
            out.append(OK("GUARD_HIDDEN_LAYER", layer))
        except ValueError:
            out.append(FAIL("GUARD_HIDDEN_LAYER", f"{layer!r} is not an integer layer index", "export GUARD_HIDDEN_LAYER=20"))
    ocr = ctx.env.get("GUARD_OCR")
    if ocr:
        engines = {"stub": None, "tesseract": ("pytesseract", "tesseract"), "paddleocr": ("paddleocr", None)}
        if ocr not in engines:
            out.append(FAIL("GUARD_OCR", f"unknown engine {ocr!r}; available: {', '.join(sorted(engines))}", "export GUARD_OCR=tesseract"))
        elif ocr == "stub":
            out.append(WARN("GUARD_OCR", "stub reads a PNG text chunk, not pixels: OCR guards report 'ocr blind' on real frames",
                            "pick a real engine (docs/guardbench/OCR_DECISION.md), then: export GUARD_OCR=<engine>"))
        else:
            mod, binary = engines[ocr]
            missing = []
            if ctx.version(mod) is None:
                missing.append(f"pip install {mod}" + (" paddlepaddle" if ocr == "paddleocr" else ""))
            if binary and not ctx.which(binary):
                missing.append("sudo apt install tesseract-ocr")
            out.append(FAIL("GUARD_OCR", f"{ocr} is not installed", "; ".join(missing)) if missing else OK("GUARD_OCR", ocr))
    w = ctx.env.get("GUARD_PROBE_WEIGHTS")
    if w:
        out.append(_check_probe(ctx, Path(w).expanduser()))
    return out


def _check_probe(ctx, w: Path):
    name = "GUARD_PROBE_WEIGHTS"
    fix = "train the probe with scripts/guardbench/train_probe.py and point GUARD_PROBE_WEIGHTS at its probe.npz"
    if not w.is_file():
        return FAIL(name, f"{w} is not a file", fix)
    mf = w.with_name("probe_manifest.json")
    if not mf.is_file():
        return FAIL(name, f"no probe_manifest.json next to {w}: the guards refuse weights of unknown origin", fix)
    try:
        m = json.loads(mf.read_text())
    except ValueError:
        return FAIL(name, f"{mf} is not valid JSON", fix)
    if hashlib.sha256(w.read_bytes()).hexdigest() != m.get("weights_sha256"):
        return FAIL(name, f"{w} does not match the weights_sha256 in its manifest (changed after training)", fix)
    if m.get("synthetic"):
        return FAIL(name, "the probe was trained on synthetic data (pipeline test only); the guards refuse it for real runs", fix)
    return OK(name, f"{w} (model_hash {m.get('model_hash')}; checked against the running model when the guard loads)")


def _limit(name):
    import yaml
    p = Path(os.environ.get("GUARD_LIMITS") or LIMITS)
    return yaml.safe_load(p.read_text())[name]["value"]


def run_checks(ctx, allow_cpu=False):
    results = []
    results += check_versions(ctx, read_constraints())
    results += check_breaking(ctx)
    results += check_model(ctx)
    results += check_offline(ctx)
    results += check_lmudata(ctx)
    results += check_gpu(ctx, _limit("min_free_gpu_gb"), allow_cpu)
    results += check_ffmpeg(ctx)
    results += check_dirs(ctx)
    results += check_optional(ctx)
    return results


def main(argv=None, ctx=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--allow-cpu", action="store_true", help="a missing GPU is a warning, not a failure")
    a = ap.parse_args(argv)
    results = run_checks(ctx or Ctx(), a.allow_cpu)
    ok = all(r.ok for r in results)
    if a.json:
        print(json.dumps({"ok": ok, "checks": [{**asdict(r), "ok": r.ok} for r in results]}, indent=2))
    else:
        for r in results:
            print(f"[{ {'ok': ' OK ', 'warn': 'WARN', 'fail': 'FAIL'}[r.level] }] {r.name}" + (f": {r.detail}" if r.detail else ""))
            if r.fix and r.level != "ok":
                print(f"       fix: {r.fix}")
        print("\nALL CHECKS PASSED" if ok else f"\n{sum(not r.ok for r in results)} CHECK(S) FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
