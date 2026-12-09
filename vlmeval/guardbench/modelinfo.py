"""What model and hardware actually ran, for the manifest (new file). Machine settings come from environment
variables only: GUARD_INTERNVL_PATH (a local InternVL checkpoint; default is the Hub id)."""
from __future__ import annotations
import os
import re
import subprocess
from pathlib import Path

HUB_ID = "OpenGVLab/InternVL3_5-1B"
_SNAPSHOT = re.compile(r"/snapshots/([0-9a-f]{7,64})(?:/|$)")
LOCAL_UNHASHED = "local, unhashed"


def _fingerprint(d: Path) -> str:
    """A cheap identity for a local checkpoint that is not a Hub snapshot: config.json plus every weight file's name and
    size (no multi-GB read). Changing any weight file's size changes it."""
    import hashlib
    h = hashlib.sha256()
    for f in sorted(d.glob("*")):
        if f.name == "config.json":
            h.update(f.read_bytes())
        elif f.suffix in (".safetensors", ".bin"):
            h.update(f"{f.name}:{f.stat().st_size}".encode())
    return "fp:" + h.hexdigest()[:16]


def internvl_path(env=None) -> str:
    """Where the real model loads from: $GUARD_INTERNVL_PATH, else the Hub id."""
    return (env if env is not None else os.environ).get("GUARD_INTERNVL_PATH") or HUB_ID


def describe_model(model_name: str, env=None) -> dict:
    if model_name.startswith("GuardMock"):
        return {"model_kind": "mock", "model_hub_id": None, "model_path": None, "model_snapshot": "mock",
                "model_revision": "mock-vlm", "model_hash": "mock"}
    env = os.environ if env is None else env
    path = env.get("GUARD_INTERNVL_PATH")
    if not path:
        return {"model_kind": "real", "model_hub_id": HUB_ID, "model_path": None,
                "model_snapshot": "none (Hub id, revision UNSET)", "model_revision": f"{HUB_ID} (revision UNSET)",
                "model_hash": f"hub:{HUB_ID}@UNSET"}
    resolved = str(Path(path).expanduser().resolve())
    m = _SNAPSHOT.search(resolved.rstrip("/") + "/")
    snap = m.group(1) if m else LOCAL_UNHASHED
    mhash = f"snapshot:{snap}" if m else (_fingerprint(Path(resolved)) if Path(resolved).is_dir() else f"path:{resolved}")
    return {"model_kind": "real", "model_hub_id": None, "model_path": resolved, "model_snapshot": snap, "model_hash": mhash,
            "model_revision": f"{resolved} (snapshot {snap})" if m else f"{resolved} ({LOCAL_UNHASHED})"}


def _driver_version() -> str:
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                      text=True, stderr=subprocess.DEVNULL, timeout=10)
        return out.strip().splitlines()[0]
    except Exception:
        return "unknown"


def hardware_info(use_cuda: bool) -> dict:
    """GPU name, memory, driver and CUDA version when CUDA is used; otherwise 'cpu'."""
    if use_cuda:
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            return {"hardware_tag": f"gpu:{p.name}",
                    "gpu": {"name": p.name, "total_memory_gb": round(p.total_memory / 2**30, 1),
                            "cuda_version": torch.version.cuda, "driver_version": _driver_version()}}
    return {"hardware_tag": "cpu", "gpu": None}
