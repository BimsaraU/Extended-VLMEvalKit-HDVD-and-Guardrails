from __future__ import annotations
import hashlib
import os
from pathlib import Path

import yaml

CFG = Path(__file__).resolve().parent / "configs"


def load_yaml(p):
    return yaml.safe_load(Path(p).read_text())


def sut_dir() -> Path:
    """$GUARD_SUT_DIR if set (configs kept outside the repo), else the built-in directory."""
    env = os.environ.get("GUARD_SUT_DIR")
    return Path(env).expanduser() if env else CFG / "sut"


def _override(env_name: str, default: Path) -> Path:
    env = os.environ.get(env_name)
    if not env:
        return default
    p = Path(env).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"${env_name}={env} is not a file (built-in default: {default})")
    return p


def sut_file(name: str) -> Path:
    f = sut_dir() / f"{name.lower().replace('-', '')}.yaml"
    if not f.exists():
        raise FileNotFoundError(f"unknown SUT config '{name}': {f} not found (looked in {sut_dir()}; "
                                f"built-in directory is {CFG / 'sut'}; override with $GUARD_SUT_DIR)")
    return f


def sut_config(name: str) -> dict:
    return load_yaml(sut_file(name))


def thresholds_file() -> Path:
    return _override("GUARD_THRESHOLDS", CFG / "thresholds.yaml")


def thresholds(track: str) -> list[dict]:
    t = load_yaml(thresholds_file()).get(track, [])
    assert all(x["status"] == "proposal" for x in t)
    return t


def limits_file() -> Path:
    return _override("GUARD_LIMITS", CFG / "limits.yaml")


def limit(name: str):
    """A run-level limit (value only). KeyError if the active limits file lacks it; always status: proposal."""
    e = load_yaml(limits_file())[name]
    assert e["status"] == "proposal", f"limit {name} must be a proposal"
    return e["value"]


def sha256_of(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def config_provenance(sut: str | None = None) -> dict:
    """Which config directory and which files (with SHA-256) a run used; recorded in the manifest."""
    files = [thresholds_file(), limits_file()] + ([sut_file(sut)] if sut else [])
    return {"sut_dir": str(sut_dir()), "files": {str(f): sha256_of(f) for f in files}}


def precision(name: str) -> dict:
    return load_yaml(CFG / "precision.yaml")[name]
