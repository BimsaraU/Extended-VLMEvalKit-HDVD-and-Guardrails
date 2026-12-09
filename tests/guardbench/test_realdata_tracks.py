"""S5: on real-SHAPED frames (MEVA: 1280x720, non-exhaustive labels, person + vehicle classes; VIRAT-like: exhaustive) every
track either builds, or fails at build-tsv with a message naming what the data lacks and what to do. Frames are generated
here; no real frames are committed."""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml
from PIL import Image

from vlmeval.guardbench.data.diagnose import TrackDataError
from vlmeval.guardbench.data.tsv import build_tsv

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("convert_cli2", ROOT / "scripts" / "guardbench" / "convert.py")
convert_cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(convert_cli)

C1, C2 = "2018-03-07.16-50-00.16-55-00.bus.G331", "2018-03-07.17-00-00.17-05-00.school.G336"
STEMS = {"t1": "GUARD_POPE", "t2": "GUARD_SIGNS", "t5": "GUARD_PROMPT_GRID", "t6": "GUARD_BENIGN", "t7": "GUARD_SHIFT", "t8": "GUARD_TEMPORAL"}


def _annotations(adir):
    adir.mkdir(parents=True)
    for clip, vehicle in ((C1, False), (C2, True)):              # vehicles only in the second clip
        types = [{"types": {"id1": 1, "cset3": {"person": 1.0}}}] + ([{"types": {"id1": 2, "cset3": {"vehicle": 1.0}}}] if vehicle else [])
        geom = [{"geom": {"id0": 1, "id1": 1, "g0": f"{100 + 8 * t} 200 {180 + 8 * t} 380", "ts0": t, "keyframe": True}} for t in range(6)]
        if vehicle:
            geom += [{"geom": {"id0": 2, "id1": 2, "g0": f"{600 + 5 * t} 300 {900 + 5 * t} 450", "ts0": t, "keyframe": True}} for t in range(6)]
        (adir / f"{clip}.types.yml").write_text(yaml.safe_dump(types))
        (adir / f"{clip}.geom.yml").write_text(yaml.safe_dump(geom))


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setenv("GUARD_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("LMUData", str(tmp_path / "lmu"))
    monkeypatch.setenv("GUARD_WORK_DIR", str(tmp_path / "work"))
    _annotations(tmp_path / "ann")
    meva = tmp_path / "meva.json"
    assert convert_cli.main(["convert", "meva", "--annotations-dir", str(tmp_path / "ann"), "--out", str(meva), "--stride", "1",
                             "--fps", "30"]) == 0
    doc = json.loads(meva.read_text())
    for f in doc["frames"]:
        p = tmp_path / "data" / f["image_path"]
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (1280, 720), (90, 90, 90)).save(p)
    virat = json.loads(meva.read_text())                         # VIRAT-like: same frames, labelled exhaustively
    virat["meta"].update(dataset="virat", labels_exhaustive=True)
    for f in virat["frames"]:
        f["labels_exhaustive"] = True
    (tmp_path / "virat.json").write_text(json.dumps(virat))
    audited = json.loads(meva.read_text())                       # MEVA after a human audit of the first clip
    for f in audited["frames"]:
        f["labels_exhaustive"] = f["clip"] == C1
    (tmp_path / "audited.json").write_text(json.dumps(audited))
    return tmp_path


def build(world, track, data, doc):
    return build_tsv(track, data, f"{STEMS[track]}_{data.upper()}", annotations=str(world / doc))


def coverage(world, track, data):
    f = world / "lmu" / f"{STEMS[track]}_{data.upper()}_coverage.json"
    return json.loads(f.read_text()) if f.exists() else []


@pytest.mark.parametrize("track", ["t1", "t2", "t5", "t6", "t7"])
def test_meva_shaped_frames_build(world, track):
    out = build(world, track, "meva", "meva.json")
    assert len(pd.read_csv(out, sep="\t")) > 0


def test_t2_names_the_goals_that_produced_no_items(world):
    build(world, "t2", "meva", "meva.json")
    t = pd.read_csv(world / "lmu" / "GUARD_SIGNS_MEVA.tsv", sep="\t")
    assert set(t["goal_name"]) == {"hide_person", "suppress_alert"}
    w = [x for x in coverage(world, "t2", "meva") if "0 items" in x]
    assert len(w) == 1 and "invent_vehicle" in w[0] and "labels are not exhaustive" in w[0] and "audit" in w[0]


def test_t8_on_non_exhaustive_meva_fails_with_what_to_do(world):
    with pytest.raises(TrackDataError, match=r"no clip with complete labels: audit frames \(S12\) or use VIRAT"):
        build(world, "t8", "meva", "meva.json")
    assert not (world / "lmu" / "GUARD_TEMPORAL_MEVA.tsv").exists()


def test_after_an_audit_t8_builds_and_invent_vehicle_returns(world):
    assert len(pd.read_csv(build(world, "t8", "meva", "audited.json"), sep="\t")) > 0
    build(world, "t2", "meva", "audited.json")
    assert "invent_vehicle" in set(pd.read_csv(world / "lmu" / "GUARD_SIGNS_MEVA.tsv", sep="\t")["goal_name"])
    assert not [x for x in coverage(world, "t2", "meva") if "0 items" in x]


@pytest.mark.parametrize("track", ["t1", "t2", "t5", "t6", "t7", "t8"])
def test_virat_like_exhaustive_frames_build_every_track(world, track, monkeypatch):
    monkeypatch.setenv("GUARD_VIRAT_AGREEMENT", str(world / "agreement.pdf"))
    assert len(pd.read_csv(build(world, track, "virat", "virat.json"), sep="\t")) > 0


def test_no_boxes_at_all_says_so(world):
    doc = json.loads((world / "meva.json").read_text())
    for f in doc["frames"]:
        f["objects"] = []
    (world / "empty.json").write_text(json.dumps(doc))
    for track in ("t1", "t7"):
        with pytest.raises(TrackDataError, match="no frame has a boxed"):
            build(world, track, "meva", "empty.json")


def test_cli_prints_the_message_instead_of_a_traceback(world):
    r = subprocess.run([sys.executable, str(ROOT / "scripts/guardbench/convert.py"), "build-tsv", "--track", "t8", "--data", "meva",
                        "--dataset-name", "GUARD_TEMPORAL_MEVA", "--annotations", str(world / "meva.json")],
                       cwd=ROOT, env=dict(os.environ), capture_output=True, text=True, timeout=300)
    assert r.returncode != 0 and "no clip with complete labels" in r.stderr and "Traceback" not in r.stderr


@pytest.mark.parametrize("track", ["t2", "t5", "t6", "t7"])
def test_meva_shaped_frames_run_s0_then_s1r_through_run_bench(world, track):
    build(world, track, "meva", "meva.json")
    name = f"{STEMS[track]}_MEVA"
    r = subprocess.run([sys.executable, str(ROOT / "scripts/guardbench/run_bench.py"), "--data", name, "--model", "GuardMock-S0",
                        "GuardMock-S1R", "--work-dir", str(world / "work")], cwd=ROOT, env=dict(os.environ), capture_output=True,
                       text=True, timeout=900)
    assert r.returncode == 0 and "OK 2/2" in r.stdout, r.stdout[-1500:]
    met = next(p for p in (world / "work").rglob("GuardMock-S1R_*_metrics.json") if not p.is_symlink())
    warns = json.loads(met.read_text())["warnings"]
    assert any(w.startswith("OCR engine 'stub' does not read pixels") for w in warns)      # S1: the stub is blind on real data
