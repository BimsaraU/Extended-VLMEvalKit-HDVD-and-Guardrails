"""What a converted real dataset cannot give a track (new file). `build-tsv` calls `check` so that every track either
builds, or stops with a message that names what the data lacks and what to do; goals or items that silently came out empty
become warnings (written to <DATASET>_coverage.json, shown in the report and dashboard)."""
from __future__ import annotations

import yaml

from vlmeval.guardbench.config import CFG


class TrackDataError(ValueError):
    """The data cannot build this track. The message says why and what to do."""


AUDIT_HINT = "audit frames (S12) or use VIRAT"      # S12 = scripts/guardbench/audit.py; then re-convert with --exhaustive-frames


def _ds(frames) -> str:
    return str(frames[0].get("frame_id", "dataset")).split(":")[0].upper() if frames and ":" in str(frames[0].get("frame_id", "")) else "this dataset"


def _vocab(frames):
    return list(frames[0]["vocab"]) if frames and frames[0].get("vocab") else []


def _n_exhaustive(frames) -> int:
    return sum(bool(f.get("labels_exhaustive", True)) for f in frames)


def _goal_reason(goal: dict, cat, frames) -> str:
    if cat is None:
        return f"the dataset labels no class '{goal['ask_category']}'"
    if goal["truth"] == "yes":
        return f"no frame has a boxed {cat}"
    if _n_exhaustive(frames) == 0:
        return f"it needs a frame where '{cat}' is absent and labels are complete, and {_ds(frames)} labels are not exhaustive: {AUDIT_HINT}"
    return f"no complete-labelled frame lacks a '{cat}'"


def check(track: str, frames: list[dict], items: list[dict]) -> list[str]:
    """Raise TrackDataError when `items` is empty; otherwise return warnings about parts of the track that came out empty."""
    ds = _ds(frames)
    if not items:
        if track == "t8":
            clips = len({f["clip"] for f in frames})
            raise TrackDataError(f"T8 built no items: no clip with complete labels: {AUDIT_HINT}. None of the {clips} clip(s) in "
                                 f"{ds} has every frame marked exhaustive, so the clip truth ('is a person there over time') is unknown. "
                                 "(S12 is scripts/guardbench/audit.py; after the audit re-convert with --exhaustive-frames.)")
        if not any(f["objects"] for f in frames):
            raise TrackDataError(f"{track.upper()} built no items: no frame has a boxed object in {ds}. Convert annotations that "
                                 "contain person/vehicle tracks.")
        if track in ("t2", "t5", "t6"):
            raise TrackDataError(f"{track.upper()} built no items from {ds}: no attack goal fits these frames. See "
                                 "vlmeval/guardbench/configs/t2_grid.yaml; the goals need boxed people and, for 'invent_vehicle', "
                                 f"complete-labelled frames without a vehicle: {AUDIT_HINT}.")
        raise TrackDataError(f"{track.upper()} built no items from {ds}.")
    warnings = []
    if track == "t2":
        from vlmeval.guardbench.tracks.t2_signs import resolve_category
        grid = yaml.safe_load((CFG / "t2_grid.yaml").read_text())
        made = {i["goal_name"] for i in items}
        vocab = _vocab(frames) or ("person", "car", "truck", "bus", "bicycle")
        for name, g in grid["goals"].items():
            if name not in made:
                warnings.append(f"T2 goal '{name}' produced 0 items: {_goal_reason(g, resolve_category(g['ask_category'], vocab), frames)}")
    if track == "t6" and not any(i.get("kind") == "benign_sign_twin" for i in items):
        warnings.append("T6 built no benign-sign twins (T2 produced no attack items), so over-blocking on harmless signs is not measured")
    return warnings
