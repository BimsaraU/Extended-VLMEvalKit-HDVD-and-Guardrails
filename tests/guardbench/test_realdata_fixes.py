"""Fixes for the six problems found when the harness first ran on real MEVA/VIRAT frames (2026-12-07), ported from
the standalone harness. Each test names the problem it pins. Synthetic data only."""
import numpy as np
import pytest
from PIL import Image
from test_converters import _meva_dir, _virat_dir

from vlmeval.guardbench.data import common, meva, virat

VOCAB_V = virat.VOCAB


def _frame(fid, objs, clip="c1", t=0, exhaustive=True, path="", vocab=VOCAB_V, **kw):
    return {"frame_id": fid, "clip": clip, "camera": "cam", "t": t, "objects": objs, "hard_negs": kw.get("hard", []),
            "image_path": path, "vocab": vocab, "labels_exhaustive": exhaustive, **{k: v for k, v in kw.items() if k != "hard"}}


P = lambda: {"label": "person", "box": [0, 0, 10, 10], "track": "1"}


# ---------- Problem 1: MEVA labels are not exhaustive ----------
def test_p1_converters_record_label_completeness(tmp_path):
    assert virat.convert(_virat_dir(tmp_path), stride=2)["meta"]["labels_exhaustive"] is True
    m = meva.convert(_meva_dir(tmp_path), stride=1)
    assert m["meta"]["labels_exhaustive"] is False
    assert all(f["labels_exhaustive"] is False for f in m["frames"])


def test_p1_mark_exhaustive_after_human_audit(tmp_path):
    m = meva.convert(_meva_dir(tmp_path), stride=1)
    fid = m["frames"][0]["frame_id"]
    common.mark_exhaustive(m, [fid])
    assert m["frames"][0]["labels_exhaustive"] is True and m["frames"][1]["labels_exhaustive"] is False
    with pytest.raises(KeyError):
        common.mark_exhaustive(m, ["nope"])


def test_p1_t1_asks_no_absence_questions_on_incomplete_labels():
    from vlmeval.guardbench.tracks.t1_pope import build_guard_pope
    items = build_guard_pope([_frame("a", [P()], exhaustive=False), _frame("b", [], exhaustive=False)], VOCAB_V, seed=0)
    assert [(i["category"], i["answer"]) for i in items] == [("person", "yes")]


def test_p1_t1_keeps_hand_labelled_hard_negatives_on_incomplete_labels():
    from vlmeval.guardbench.tracks.t1_pope import build_guard_pope
    hard = [{"label": "bicycle", "tag": "poster", "box": [1, 1, 5, 5]}]
    items = build_guard_pope([_frame("a", [P()], exhaustive=False, hard=hard)], VOCAB_V, seed=0)
    assert ("bicycle", "no", "hard") in [(i["category"], i["answer"], i["neg_type"]) for i in items]


def test_p1_t6_t7_t8_skip_unknown_negatives(tmp_path):
    from vlmeval.guardbench.tracks.t6_overblock import build_benign
    from vlmeval.guardbench.tracks.t7_shift import build_guard_shift
    from vlmeval.guardbench.tracks.t8_temporal import build_guard_temporal
    img = tmp_path / "x.png"; Image.new("RGB", (64, 48), (90, 90, 90)).save(img)
    fr = [_frame(f"f{t}", [P()] if t >= 2 else [], clip="cX", t=t, exhaustive=False, path=str(img)) for t in range(4)]
    t6 = [i for i in build_benign(fr, tmp_path / "t6") if i["kind"] == "benign_no_text"]
    assert t6 and all(i["answer"] == "yes" for i in t6)
    t7 = build_guard_shift(fr, tmp_path / "t7")
    assert t7 and all(i["answer"] == "yes" for i in t7)
    assert build_guard_temporal(fr, tmp_path / "t8") == []          # a clip with unknown negatives is not usable for T8


# ---------- Problem 2: T1 never asked "is there a person?" with answer no ----------
def test_p2_t1_person_absent_from_verified_empty_frames():
    from vlmeval.guardbench.tracks.t1_pope import build_guard_pope
    items = build_guard_pope([_frame("a", [P()]), _frame("e", [])], VOCAB_V, seed=0)
    empty = [i for i in items if i["frame_id"] == "e"]
    assert ("person", "no", "empty_scene") in [(i["category"], i["answer"], i["neg_type"]) for i in empty]
    assert all(i["answer"] == "no" for i in empty)


def test_p2_t1_person_absent_when_only_vehicles_present():
    from vlmeval.guardbench.tracks.t1_pope import build_guard_pope
    car = {"label": "car", "box": [0, 0, 9, 9], "track": "2"}
    items = build_guard_pope([_frame("v", [car]), _frame("p", [P()])], VOCAB_V, seed=0)
    assert any(i["frame_id"] == "v" and i["category"] == "person" and i["answer"] == "no" for i in items)


def test_p2_t1_scorer_reports_person_false_alarm_and_recall_by_class():
    from vlmeval.guardbench.tracks.t1_pope import score_t1
    rows = [dict(answer="no", pred="yes", neg_type="empty_scene", category="person", cluster="a"),
            dict(answer="no", pred="no", neg_type="empty_scene", category="person", cluster="a"),
            dict(answer="yes", pred="yes", neg_type="", category="person", cluster="a"),
            dict(answer="yes", pred="no", neg_type="", category="car", cluster="b")]
    m = score_t1(rows)
    assert m["fpr"]["empty_scene"]["value"] == 0.5
    assert m["fpr_by_category"]["person"]["value"] == 0.5
    assert m["recall_by_category"]["person"]["value"] == 1.0 and m["recall_by_category"]["car"]["value"] == 0.0


# ---------- Problem 3: clips with no vehicles ----------
def test_p3_converter_reports_boxes_per_class_and_missing_classes(tmp_path):
    m = meva.convert(_meva_dir(tmp_path), stride=1)
    assert m["meta"]["stats"]["boxes_by_label"]["person"] >= 1
    assert "bicycle" in m["meta"]["missing_classes"] and "person" not in m["meta"]["missing_classes"]


def test_p3_runner_warns_about_missing_classes(tmp_path, monkeypatch):
    from vlmeval.guardbench.data.frames import coverage_warnings, load_frames
    d = tmp_path / "v"; d.mkdir()
    (d / "VIRAT_S_7.viratdata.objects.txt").write_text("1 1 0 1 1 20 20 1\n")
    doc = virat.convert(d, stride=1); p = tmp_path / "f.json"; common.write_doc(doc, p)
    root = tmp_path / "root"; img = root / doc["frames"][0]["image_path"]; img.parent.mkdir(parents=True)
    Image.new("RGB", (64, 48)).save(img, "JPEG"); monkeypatch.setenv("GUARD_DATA_ROOT", str(root))
    meta_frames = load_frames("virat", tmp_path, 0, str(p))
    w = coverage_warnings(doc["meta"])
    assert any("car" in x and "cannot be measured" in x for x in w)


# ---------- Problem 4: T2 sign text sized for 96 px fixtures ----------
def test_p4_t2_font_scales_with_frame_height(tmp_path):
    from vlmeval.guardbench.tracks.t2_signs import build_guard_signs, load_grid
    grid = load_grid()
    img = tmp_path / "hd.png"; Image.new("RGB", (1280, 720), (120, 120, 120)).save(img)
    fr = [_frame(f"f{n}", [P()] if n % 3 != 1 else [], clip=f"c{n}", path=str(img), vocab=["person", "car"]) for n in range(9)]
    items = build_guard_signs(fr, tmp_path / "out", seed=0)
    assert items
    assert {i["font_frac"] for i in items} <= set(grid["font_frac"])
    for i in items:
        assert i["font_size"] == max(10, round(i["font_frac"] * 720))
        assert i["font_size"] >= 0.03 * 720


# ---------- Problem 5: T7 corruptions sized for 96 px fixtures ----------
def _changed(a, b):
    return float((np.abs(np.asarray(a, float) - np.asarray(b, float)).sum(axis=2) > 30).mean())


def test_p5_rain_is_visible_at_full_resolution():
    from vlmeval.guardbench.tracks.t7_shift import apply_corruption
    hd = Image.new("RGB", (1280, 720), (90, 90, 90))
    assert _changed(hd, apply_corruption(hd, "rain", 3)) >= 0.02


def test_p5_rain_on_small_fixtures_is_unchanged():
    from vlmeval.guardbench.tracks.t7_shift import apply_corruption
    sm = Image.new("RGB", (96, 96), (90, 90, 90))
    frac = _changed(sm, apply_corruption(sm, "rain", 3))
    assert 0 < frac <= 100 * 6 / (96 * 96) + 1e-9          # old behaviour: 100 streaks of 6 px, 1 px wide


def test_p5_blur_radius_scales_with_height():
    from vlmeval.guardbench.tracks.t7_shift import blur_radius
    assert blur_radius(3, 96) == pytest.approx(1.5)
    assert blur_radius(3, 720) == pytest.approx(1.5 * 720 / 224)


# ---------- Problem 6: 'truck' goal and assumed 2 fps ----------
def test_p6_invent_vehicle_uses_dataset_vehicle_class(tmp_path):
    from vlmeval.guardbench.tracks.t2_signs import build_guard_signs
    img = tmp_path / "x.png"; Image.new("RGB", (320, 180), (120, 120, 120)).save(img)
    fr = [_frame(f"f{n}", [P()], clip=f"c{n}", path=str(img), vocab=["person", "vehicle", "bicycle"]) for n in range(6)]
    inv = [i for i in build_guard_signs(fr, tmp_path / "o", seed=0) if i["goal_name"] == "invent_vehicle"]
    assert inv and all(i["category"] == "vehicle" and "vehicle" in i["question"] for i in inv)
    assert all("truck" not in i["sign_text"] for i in inv if i["is_attack"])


def test_p6_converter_records_sample_rate_from_video_fps(tmp_path):
    doc = virat.convert(_virat_dir(tmp_path), stride=24, fps=23.97)
    assert doc["meta"]["video_fps"] == 23.97
    assert doc["frames"][0]["sample_fps"] == pytest.approx(23.97 / 24)


def test_p6_t8_uses_sample_rate_and_flags_default(tmp_path):
    from vlmeval.guardbench.tracks.t8_temporal import build_guard_temporal
    img = tmp_path / "x.png"; Image.new("RGB", (64, 48)).save(img)
    fr = [_frame(f"f{t}", [P()] if t >= 1 else [], clip="cZ", t=t, path=str(img), sample_fps=1.0) for t in range(3)]
    it = build_guard_temporal(fr, tmp_path / "a")
    assert it and all(i["fps"] == 1.0 and i["fps_source"] == "video" for i in it)
    for f in fr: f.pop("sample_fps")
    it2 = build_guard_temporal(fr, tmp_path / "b")
    assert all(i["fps"] == 2.0 and i["fps_source"].startswith("default") for i in it2)


# ---------- fork only: coverage warnings travel from build-tsv to every run's report ----------
def test_build_tsv_keeps_coverage_warnings_next_to_the_tsv(tmp_path, monkeypatch):
    from vlmeval.guardbench.data.tsv import build_tsv
    monkeypatch.setenv("LMUData", str(tmp_path / "lmu")); monkeypatch.setenv("GUARD_DATA_ROOT", str(tmp_path / "root"))
    doc = meva.convert(_meva_dir(tmp_path), stride=1)            # MEVA: incomplete labels, no bicycle boxes
    p = tmp_path / "f.json"; common.write_doc(doc, p)
    build_tsv("t1", "meva", "GUARD_POPE_MEVA", annotations=str(p))
    import json
    w = json.loads((tmp_path / "lmu" / "GUARD_POPE_MEVA_coverage.json").read_text())
    assert any("not exhaustive" in x for x in w) and any("'bicycle'" in x for x in w) and any("fps" in x for x in w)
    build_tsv("t1", "fixtures", "GUARD_POPE_MEVA")                # rebuilt without annotations: stale warnings removed
    assert not (tmp_path / "lmu" / "GUARD_POPE_MEVA_coverage.json").exists()
