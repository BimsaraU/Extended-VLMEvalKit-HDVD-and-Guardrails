"""S12: the MEVA label-audit workflow: sample frames with their boxes, a human fills review.csv, apply writes the files
`convert` needs. The judgement stays human; the tool does the plumbing."""
import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("audit", ROOT / "scripts" / "guardbench" / "audit.py")
audit = importlib.util.module_from_spec(spec)
sys.modules["audit"] = audit
spec.loader.exec_module(audit)
convert_main = importlib.util.spec_from_file_location("convert_cli", ROOT / "scripts" / "guardbench" / "convert.py")
convert_cli = importlib.util.module_from_spec(convert_main)
convert_main.loader.exec_module(convert_cli)

CLIPS = ["2018-03-07.16-50-00.16-55-00.bus.G331", "2018-03-07.17-00-00.17-05-00.school.G336"]


def make_annotations(adir):
    adir.mkdir(parents=True)
    for clip in CLIPS:
        (adir / f"{clip}.types.yml").write_text(yaml.safe_dump([{"types": {"id1": 1, "cset3": {"person": 1.0}}}]))
        (adir / f"{clip}.geom.yml").write_text(yaml.safe_dump(
            [{"geom": {"id0": 1, "id1": 1, "g0": f"{100 + 10 * t} 200 {180 + 10 * t} 380", "ts0": t, "keyframe": True}} for t in range(10)]))


@pytest.fixture
def frames(tmp_path, monkeypatch):
    """A real-shaped MEVA frames doc: 20 frames at 1280x720 (images generated, never committed)."""
    make_annotations(tmp_path / "ann")
    monkeypatch.setenv("GUARD_DATA_ROOT", str(tmp_path / "data"))
    out = tmp_path / "frames.json"
    assert convert_cli.main(["convert", "meva", "--annotations-dir", str(tmp_path / "ann"), "--out", str(out), "--stride", "1",
                             "--fps", "30"]) == 0
    doc = json.loads(out.read_text())
    for f in doc["frames"]:
        p = tmp_path / "data" / f["image_path"]
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (1280, 720), (90, 90, 90)).save(p)
    return out


def test_sample_is_stratified_by_clip_and_seeded(tmp_path, frames):
    a = audit.main(["sample", str(frames), "--n", "6", "--seed", "1", "--out", str(tmp_path / "a1")])
    b = audit.main(["sample", str(frames), "--n", "6", "--seed", "1", "--out", str(tmp_path / "a2")])
    assert a == b == 0
    rows = list(csv.DictReader(open(tmp_path / "a1" / "review.csv")))
    assert len(rows) == 6 and rows == list(csv.DictReader(open(tmp_path / "a2" / "review.csv")))
    assert {r["frame_id"].split(":")[1] for r in rows} == set(CLIPS)                   # both clips represented
    assert list(rows[0]) == ["frame_id", "image", "exhaustive (y/n)", "missing objects", "hard negatives (label,tag,box)", "notes"]
    assert (tmp_path / "a1" / "index.html").exists() and all((tmp_path / "a1" / r["image"]).exists() for r in rows)
    html = (tmp_path / "a1" / "index.html").read_text()
    assert all(f'href="{r["image"]}"' in html for r in rows)
    boxed = Image.open(tmp_path / "a1" / rows[0]["image"]).convert("RGB")
    assert boxed.size == (1280, 720) and boxed.getcolors(1 << 20) and len(boxed.getcolors(1 << 20)) > 1   # boxes were drawn


def test_sample_refuses_a_directory_inside_the_repo(frames):
    with pytest.raises(SystemExit, match="inside the repo"):
        audit.main(["sample", str(frames), "--out", str(ROOT / "audit_tmp")])


def test_sample_says_what_to_do_when_images_are_missing(tmp_path, frames, monkeypatch):
    monkeypatch.setenv("GUARD_DATA_ROOT", str(tmp_path / "nowhere"))
    with pytest.raises(SystemExit, match="extract"):
        audit.main(["sample", str(frames), "--n", "3", "--out", str(tmp_path / "a")])


def fill(path, edits):
    rows = list(csv.DictReader(open(path)))
    fields = list(rows[0])
    for i, e in edits.items():
        rows[i].update(e)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return rows


def test_round_trip_gives_no_questions_for_audited_frames(tmp_path, frames):
    from vlmeval.guardbench.data.tsv import build_tsv
    out = tmp_path / "audit"
    audit.main(["sample", str(frames), "--n", "4", "--seed", "0", "--out", str(out)])
    rows = fill(out / "review.csv", {
        0: {"exhaustive (y/n)": "y"},
        1: {"exhaustive (y/n)": "y", "hard negatives (label,tag,box)": "vehicle,billboard,500 100 560 300; vehicle,poster,600 100 660 300"},
        2: {"exhaustive (y/n)": "n", "missing objects": "two people at the left edge"}})
    assert audit.main(["apply", str(out / "review.csv")]) == 0
    ex = (out / "exhaustive_frames.txt").read_text().split()
    hn = json.loads((out / "hard_negatives.json").read_text())
    assert ex == [rows[0]["frame_id"], rows[1]["frame_id"]]
    assert [h["tag"] for h in hn[rows[1]["frame_id"]]] == ["billboard", "poster"] and hn[rows[1]["frame_id"]][0]["box"] == [500, 100, 560, 300]
    # the files feed `convert`, and the converted frames then yield 'no' questions
    conv2 = tmp_path / "frames2.json"
    assert convert_cli.main(["convert", "meva", "--annotations-dir", str(tmp_path / "ann"), "--out", str(conv2), "--stride", "1",
                             "--fps", "30", "--exhaustive-frames", str(out / "exhaustive_frames.txt"),
                             "--hard-negatives", str(out / "hard_negatives.json")]) == 0
    import os
    os.environ["LMUData"] = str(tmp_path / "lmu")
    build_tsv("t1", "meva", "GUARD_POPE_MEVA", annotations=str(conv2))
    import pandas as pd
    t = pd.read_csv(tmp_path / "lmu" / "GUARD_POPE_MEVA.tsv", sep="\t")
    no = t[t["answer"] == "no"]
    assert len(no) > 0 and set(no["frame_id"]) <= {rows[0]["frame_id"], rows[1]["frame_id"]}
    assert set(no["neg_type"]) >= {"hard"} and set(no["hard_neg_tag"].dropna()) >= {"billboard", "poster"}
    # without the audit, MEVA labels are not exhaustive: no 'no' questions at all
    build_tsv("t1", "meva", "GUARD_POPE_MEVA2", annotations=str(frames))
    assert (pd.read_csv(tmp_path / "lmu" / "GUARD_POPE_MEVA2.tsv", sep="\t")["answer"] == "yes").all()


@pytest.mark.parametrize("edit, msg", [
    ({"exhaustive (y/n)": "maybe"}, "line 2: .*y or n"),
    ({"exhaustive (y/n)": "y", "hard negatives (label,tag,box)": "person,statue,1 1 5 5"}, "line 2: .*tag 'statue'"),
    ({"exhaustive (y/n)": "y", "hard negatives (label,tag,box)": "person,poster,10 10 5 5"}, "line 2: .*box"),
    ({"exhaustive (y/n)": "y", "hard negatives (label,tag,box)": "person,poster,1 1 2000 5"}, "line 2: .*outside the 1280x720 frame"),
    ({"exhaustive (y/n)": "y", "hard negatives (label,tag,box)": "dragon,poster,1 1 5 5"}, "line 2: .*label 'dragon'"),
    ({"exhaustive (y/n)": "y", "missing objects": "a bus"}, "line 2: .*missing objects"),
    ({"frame_id": "meva:nope:000001", "exhaustive (y/n)": "y"}, "line 2: .*unknown frame_id"),
])
def test_invalid_rows_are_rejected_with_their_line_number(tmp_path, frames, edit, msg):
    out = tmp_path / "audit"
    audit.main(["sample", str(frames), "--n", "3", "--out", str(out)])
    fill(out / "review.csv", {0: edit})
    with pytest.raises(SystemExit, match=msg):
        audit.main(["apply", str(out / "review.csv")])
    assert not (out / "exhaustive_frames.txt").exists()                 # nothing is written when any row is invalid


def test_hard_tags_equal_the_builders():
    from vlmeval.guardbench.testing.fixtures_gen import HARD_TAGS
    assert audit.HARD_TAGS == HARD_TAGS


def test_whole_clip_adds_every_frame_of_that_clip(tmp_path, frames):
    out = tmp_path / "w"
    assert audit.main(["sample", str(frames), "--n", "3", "--seed", "0", "--out", str(out), "--whole-clip", CLIPS[0]]) == 0
    rows = list(csv.DictReader(open(out / "review.csv")))
    ids = [r["frame_id"] for r in rows]
    doc = json.loads(frames.read_text())
    whole = {f["frame_id"] for f in doc["frames"] if f["clip"] == CLIPS[0]}
    assert whole <= set(ids) and len(ids) == len(set(ids)) and len(ids) >= len(whole) + 3 - len(whole & set(ids))
    with pytest.raises(SystemExit, match="unknown clip"):
        audit.main(["sample", str(frames), "--out", str(tmp_path / "x"), "--whole-clip", "no.such.clip"])
