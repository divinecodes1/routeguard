"""RouteGuard training tools: split grouping / determinism / frozen test, thinning, dataset YAML class
order, label QA, TP matching and the per-class threshold rule. All data here is SYNTHETIC (tiny
fake sessions, blank images, hand-made scores); no ultralytics, no camera, no measured results."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from picar_os.routeguard.contract import CLASSES, MIN_THRESHOLD, RawDetection  # noqa: E402
from training import dataset_tools as dt  # noqa: E402
from training import evaluate as ev  # noqa: E402
from training import thresholds as th  # noqa: E402
from training import train_grid as tg  # noqa: E402
from training.common import SourceTags, label_path_for, read_manifest  # noqa: E402
from training.export_imx500 import check_labels, pick  # noqa: E402


# ---------------------------------------------------------------- synthetic dataset helpers
def make_session(root: Path, sid: str, n: int, labels: str = "0 0.5 0.5 0.2 0.4\n") -> None:
    (root / "images" / sid).mkdir(parents=True, exist_ok=True)
    (root / "labels" / sid).mkdir(parents=True, exist_ok=True)
    for i in range(n):
        name = f"{sid}_{i:05d}_{i * 500:08d}ms"
        (root / "images" / sid / f"{name}.jpg").write_bytes(b"synthetic")
        (root / "labels" / sid / f"{name}.txt").write_text(labels)


def write_sessions(root: Path, rows: list[dict]) -> None:
    with open(root / "sessions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["session_id", "scene", "persons", "group"])
        w.writeheader()
        for r in rows:
            w.writerow({"group": "", **r})


SESSIONS = [  # synthetic: s1/s2 share a scene, s3/s4 share a person, the rest are independent
    {"session_id": "s1", "scene": "demo_a", "persons": ""},
    {"session_id": "s2", "scene": "demo_a", "persons": ""},
    {"session_id": "s3", "scene": "desk", "persons": "p1"},
    {"session_id": "s4", "scene": "floor", "persons": "p1;p2"},
    {"session_id": "s5", "scene": "shelf", "persons": ""},
    {"session_id": "s6", "scene": "hall", "persons": "p3"},
    {"session_id": "s7", "scene": "window", "persons": ""},
]


@pytest.fixture
def dataset(tmp_path):
    for r, n in zip(SESSIONS, (30, 25, 20, 20, 10, 12, 8)):
        make_session(tmp_path, r["session_id"], n)
    write_sessions(tmp_path, SESSIONS)
    return tmp_path


def split_of(root: Path) -> dict[str, set[str]]:
    return {s: {p.parent.name for p in read_manifest(root / f"{s}.txt")} for s in dt.SPLITS}


# ---------------------------------------------------------------- split
def test_groups_link_scene_and_person():
    groups = dt.session_groups(SESSIONS)
    assert ["s1", "s2"] in groups and ["s3", "s4"] in groups
    assert len(groups) == 5


def test_split_never_puts_a_group_in_two_splits(dataset):
    assert dt.main(["split", "--root", str(dataset)]) == 0
    sp = split_of(dataset)
    assert all(sp[s] for s in dt.SPLITS)                         # every split non-empty
    for g in dt.session_groups(SESSIONS):
        assert sum(bool(set(g) & sp[s]) for s in dt.SPLITS) == 1
    assert sp["train"] | sp["val"] | sp["test"] == {r["session_id"] for r in SESSIONS}


def test_split_is_deterministic_and_seed_dependent(dataset):
    counts = {r["session_id"]: 10 for r in SESSIONS}      # equal sizes: the seed breaks the ties
    a = dt.assign_splits(SESSIONS, counts, seed=0)
    assert a == dt.assign_splits(SESSIONS, counts, seed=0)
    assert any(dt.assign_splits(SESSIONS, counts, seed=s) != a for s in range(1, 10))


def test_split_refuses_too_few_groups():
    with pytest.raises(ValueError):
        dt.assign_splits(SESSIONS[:2], {"s1": 5, "s2": 5})


def test_split_requires_every_session_in_sessions_csv(dataset):
    make_session(dataset, "unknown", 3)
    assert dt.main(["split", "--root", str(dataset)]) == 2


def test_frozen_test_split_is_kept_and_protected(dataset):
    assert dt.main(["split", "--root", str(dataset), "--freeze-test"]) == 0
    test_before = (dataset / "test.txt").read_text()
    frozen = set(json.loads((dataset / dt.FROZEN).read_text())["sessions"])
    # new data arrives (bootstrap): one session linked to a test scene, one independent
    test_scene = next(r["scene"] for r in SESSIONS if r["session_id"] in frozen)
    make_session(dataset, "s8", 9)
    make_session(dataset, "s9", 9)
    write_sessions(dataset, SESSIONS + [{"session_id": "s8", "scene": test_scene, "persons": ""},
                                        {"session_id": "s9", "scene": "new_room", "persons": ""}])
    assert dt.main(["split", "--root", str(dataset), "--seed", "3"]) == 0
    assert (dataset / "test.txt").read_text() == test_before         # never rewritten
    summary = json.loads((dataset / "split_manifest.json").read_text())
    assert summary["excluded_sessions"] == ["s8"]                   # would leak the test scene
    sp = split_of(dataset)
    assert "s8" not in sp["train"] | sp["val"] and "s9" in sp["train"] | sp["val"]
    # someone edits the frozen manifest -> refuse
    (dataset / "test.txt").write_text(test_before + "./images/s9/x.jpg\n")
    assert dt.main(["split", "--root", str(dataset)]) == 2


# ---------------------------------------------------------------- thinning
def test_thin_indices_caps_rate():
    ts = [i * 0.1 for i in range(30)]                    # 10 fps for 3 s
    keep = dt.thin_indices(ts, 2.0)
    assert keep == [0, 5, 10, 15, 20, 25]
    assert dt.thin_indices([0.0, 5.0, 5.05, 5.1, 9.0], 2.0) == [0, 1, 4]   # bursts keep their first frame
    assert dt.thin_indices([1.0, 0.0, 0.2], 2.0) == [0, 1]                 # order-independent


def test_thin_moves_frames_and_labels(tmp_path):
    make_session(tmp_path, "b1", 10)                       # synthetic frames 0.5 s apart
    for i in range(10):                                    # add a 10 fps burst between them
        p = tmp_path / "images" / "b1" / f"b1_{100 + i:05d}_{20000 + i * 100:08d}ms.jpg"
        p.write_bytes(b"synthetic")
        label_path_for(p).write_text("")
    assert dt.main(["thin", "--root", str(tmp_path), "--session", "b1"]) == 0
    assert len(list((tmp_path / "images" / "b1").glob("*.jpg"))) == 12
    assert len(list((tmp_path / "thinned" / "b1").glob("*.jpg"))) == 8
    assert len(list((tmp_path / "thinned" / "b1").glob("*.txt"))) == 8


# ---------------------------------------------------------------- yaml / calib
def test_yaml_class_order_matches_contract(dataset):
    assert dt.main(["yaml", "--root", str(dataset), "--path", "/data/rg"]) == 0
    yaml = pytest.importorskip("yaml")   # workstation dependency (training/requirements.txt), not on the Pi
    y = yaml.safe_load((dataset / "routeguard.yaml").read_text())
    assert y["path"] == "/data/rg" and y["nc"] == len(CLASSES)
    assert [y["names"][i] for i in range(len(CLASSES))] == list(CLASSES)
    assert (y["train"], y["val"], y["test"]) == ("train.txt", "val.txt", "test.txt")


def test_calib_samples_train_only(dataset):
    dt.main(["split", "--root", str(dataset)])
    assert dt.main(["calib", "--root", str(dataset), "--n", "20"]) == 0
    calib = set(map(str, read_manifest(dataset / "calib.txt")))
    assert len(calib) == 20 and calib <= set(map(str, read_manifest(dataset / "train.txt")))
    yaml = pytest.importorskip("yaml")   # workstation dependency (training/requirements.txt), not on the Pi
    y = yaml.safe_load((dataset / "calib.yaml").read_text())
    assert y["val"] == "calib.txt" and y["train"] == "calib.txt"


# ---------------------------------------------------------------- label QA
@pytest.mark.parametrize("line,problem", [
    ("7 0.5 0.5 0.1 0.1", "out of range"),
    ("-1 0.5 0.5 0.1 0.1", "out of range"),
    ("0 320 240 50 80", "not normalised"),
    ("0 0.5 0.5 0.0 0.2", "degenerate"),
    ("0 0.95 0.5 0.3 0.2", "outside the image"),
    ("0 0.5 0.5 0.2", "malformed"),
    ("1.5 0.5 0.5 0.2 0.2", "malformed"),
])
def test_label_check_catches_bad_boxes(line, problem):
    rows, problems = dt.check_label_text(line + "\n")
    assert not rows and len(problems) == 1 and problem in problems[0]


def test_label_check_accepts_good_and_flags_duplicates():
    rows, problems = dt.check_label_text("0 0.5 0.5 0.2 0.4\n5 0.1 0.1 0.2 0.2\n\n")
    assert len(rows) == 2 and not problems
    _, problems = dt.check_label_text("2 0.5 0.5 0.2 0.4\n2 0.5 0.5 0.2 0.4\n")
    assert any("duplicate" in p for p in problems)


def test_check_dataset_counts_pairs_and_sources(tmp_path):
    make_session(tmp_path, "toy1", 3, "0 0.5 0.5 0.2 0.4\n1 0.2 0.2 0.1 0.1\n")
    make_session(tmp_path, "ppl1", 2, "0 0.5 0.5 0.2 0.4\n")
    make_session(tmp_path, "bad", 1, "9 0.5 0.5 0.2 0.4\n")
    (tmp_path / "images" / "ppl1" / "orphanless.jpg").write_bytes(b"synthetic")      # no label
    (tmp_path / "labels" / "ppl1" / "ghost.txt").write_text("")                      # no image
    tags = SourceTags({"toy1": "toy", "ppl1": "person"})
    rep = dt.check_dataset(tmp_path, tags)
    assert rep["boxes_per_class"]["pedestrian"] == 5 and rep["boxes_per_class"]["barrier"] == 3
    assert rep["pedestrian_boxes_by_source"] == {"toy": 3, "person": 2}
    assert rep["unlabeled"] == ["ppl1/orphanless"]
    assert rep["orphan_labels"] == [str(Path("labels/ppl1/ghost.txt"))]
    assert list(rep["errors"]) == ["bad/bad_00000_00000000ms"]


def test_source_tags_most_specific_wins():
    t = SourceTags({"s1": "toy", "s1/img": "person", "s1/img:1": "toy"})
    assert t.source("s1/other", 0) == "toy"
    assert t.source("s1/img", 0) == "person"
    assert t.source("s1/img", 1) == "toy"
    assert t.source("s2/img", 0) is None


# ---------------------------------------------------------------- TP matching
def test_match_image_greedy_by_score_iou_05():
    gts = [(0, (0.1, 0.1, 0.3, 0.5)), (0, (0.6, 0.1, 0.8, 0.5))]
    preds = [(0, 0.9, (0.1, 0.1, 0.3, 0.5)),        # exact hit on gt 0
             (0, 0.8, (0.11, 0.1, 0.31, 0.5)),      # duplicate of gt 0 -> FP
             (0, 0.7, (0.6, 0.1, 0.8, 0.32)),       # IoU 0.55 with gt 1 -> TP
             (1, 0.95, (0.6, 0.1, 0.8, 0.5))]       # right place, wrong class -> FP
    tp, gt_score = th.match_image(preds, gts, 0.5)
    assert tp == [True, False, True, False]
    assert gt_score == [0.9, 0.7]


def test_match_image_low_iou_is_fp():
    tp, gs = th.match_image([(0, 0.9, (0.0, 0.0, 0.2, 0.2))], [(0, (0.15, 0.15, 0.35, 0.35))], 0.5)
    assert tp == [False] and gs == [None]


def test_match_dataset_counts_missing_images_as_misses():
    gts = {"s/a": [(0, (0.1, 0.1, 0.3, 0.5))], "s/b": [(0, (0.1, 0.1, 0.3, 0.5))]}
    preds = {"s/a": [RawDetection("pedestrian", 0.9, (0.1, 0.1, 0.3, 0.5))],
             "x/ignored": [RawDetection("pedestrian", 0.9, (0.1, 0.1, 0.3, 0.5))]}
    m, gs = th.match_dataset(preds, gts)
    assert m["pedestrian"].n_gt == 2 and m["pedestrian"].tp.tolist() == [True]
    assert gs == {"s/a": [0.9], "s/b": [None]}


# ---------------------------------------------------------------- PR curves and thresholds
def cm(scores, tp, n_gt):
    return th.ClassMatches(np.asarray(scores, float), np.asarray(tp, bool), n_gt)


def test_pr_curve_handles_ties():
    t, p, r = th.pr_curve(cm([0.9, 0.8, 0.8, 0.3], [1, 1, 0, 1], 4))
    assert t.tolist() == [0.9, 0.8, 0.3]
    assert p.tolist() == pytest.approx([1.0, 2 / 3, 0.75])
    assert r.tolist() == pytest.approx([0.25, 0.5, 0.75])


def test_average_precision_perfect_and_empty():
    assert th.average_precision(cm([0.9, 0.8], [1, 1], 2)) == pytest.approx(1.0)
    assert th.average_precision(cm([], [], 3)) == 0.0
    assert np.isnan(th.average_precision(cm([0.5], [0], 0)))


def test_hazard_rule_max_f2_subject_to_recall():
    # synthetic: 10 ground truths; recall reaches 0.9 at 0.40 and 1.0 at 0.30 (after 8 more FPs)
    scores = [0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.6, 0.5, 0.45, 0.40] + [0.39 - 0.01 * i for i in range(8)] + [0.30]
    tp = [1, 1, 1, 1, 1, 1, 1, 1, 0, 1] + [0] * 8 + [1]
    ch = th.choose_threshold(cm(scores, tp, 10), "F2")
    assert ch["constraint_met"] and ch["recall"] >= 0.9
    assert ch["threshold"] == pytest.approx(0.40)        # F2 at 0.40 (9/10 P, 0.9 R) = 0.90 beats 0.30 (10/18 P, 1.0 R)
    f2_030 = th.f_beta(10 / 18, 1.0, 2.0)
    assert ch["f"] > float(f2_030)


def test_marker_rule_max_f05_subject_to_precision():
    scores = [0.95, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5]
    tp = [1, 1, 1, 1, 0, 1, 0]
    ch = th.choose_threshold(cm(scores, tp, 8), "F0.5")
    assert ch["constraint_met"] and ch["precision"] >= 0.9
    assert ch["threshold"] == pytest.approx(0.80)        # 4/4 precision; 0.6 drops to 5/6 < 0.9


def test_threshold_never_below_floor():
    # every TP sits below 0.25 apart from one: the floor wins and the constraint is flagged
    scores = [0.6, 0.2, 0.15, 0.1]
    ch = th.choose_threshold(cm(scores, [1, 1, 1, 1], 4), "F2")
    assert ch["threshold"] >= MIN_THRESHOLD
    assert not ch["constraint_met"] and ch["recall"] == pytest.approx(0.25)
    assert "not reachable" in ch["note"]


def test_unmet_marker_constraint_picks_best_precision_and_flags():
    scores = [0.9, 0.8, 0.7, 0.6, 0.5]
    tp = [0, 1, 1, 0, 1]                                  # precision never reaches 0.9
    ch = th.choose_threshold(cm(scores, tp, 3), "F0.5")
    assert not ch["constraint_met"]
    assert ch["precision"] == pytest.approx(2 / 3) and ch["threshold"] == pytest.approx(0.70)


def test_no_data_keeps_safe_default_and_flags():
    ch = th.choose_threshold(cm([0.1, 0.2], [1, 0], 2), "F0.5")
    assert ch["threshold"] >= MIN_THRESHOLD and not ch["constraint_met"] and ch["recall"] is None


def test_rules_and_contract_json_format():
    assert th.rule_for("pedestrian") == "F2" and th.rule_for("barrier") == "F2" and th.rule_for("parcel") == "F2"
    assert th.rule_for("station_b") == "F0.5" and th.rule_for("junction") == "F0.5"
    chosen = th.choose_all({c: cm([0.9], [1], 1) for c in CLASSES})
    j = th.thresholds_json(chosen, "synthetic-v0")
    assert set(j) == {"detector_version", "thresholds", "chosen_on", "rule", "created"}
    assert j["chosen_on"] == "val" and list(j["thresholds"]) == list(CLASSES)
    assert all(v >= MIN_THRESHOLD for v in j["thresholds"].values())


def test_thresholds_cli_refuses_test_split(tmp_path):
    (tmp_path / "test.txt").write_text("")
    (tmp_path / "p.jsonl").write_text("")
    assert th.main(["--pred", str(tmp_path / "p.jsonl"), "--manifest", str(tmp_path / "test.txt"),
                    "--detector-version", "x"]) == 2


def test_thresholds_cli_end_to_end(tmp_path):
    make_session(tmp_path, "v1", 4, "0 0.5 0.5 0.2 0.4\n")
    imgs = sorted((tmp_path / "images" / "v1").glob("*.jpg"))
    (tmp_path / "val.txt").write_text("".join(f"./images/v1/{p.name}\n" for p in imgs))
    with open(tmp_path / "pred.jsonl", "w") as f:            # synthetic predictions
        for i, p in enumerate(imgs):
            f.write(json.dumps({"image": f"v1/{p.name}", "detections": [
                {"label": "pedestrian", "score": 0.9 - 0.1 * i, "box": [0.4, 0.3, 0.6, 0.7]}]}) + "\n")
    out = tmp_path / "thresholds.json"
    assert th.main(["--pred", str(tmp_path / "pred.jsonl"), "--manifest", str(tmp_path / "val.txt"),
                    "--detector-version", "synthetic", "--out", str(out), "--plots", str(tmp_path / "pr")]) == 0
    j = json.loads(out.read_text())
    assert j["thresholds"]["pedestrian"] == pytest.approx(0.6)     # lowest score, all 4 found
    assert json.loads((tmp_path / "thresholds_report.json").read_text())["classes"]["pedestrian"]["recall"] == 1.0


# ---------------------------------------------------------------- evaluation table
def test_evaluate_per_source_recall_and_misses():
    gts = {"t/a": [(0, (0.1, 0.1, 0.3, 0.5))], "p/b": [(0, (0.5, 0.1, 0.7, 0.5)), (1, (0.0, 0.6, 0.2, 0.9))]}
    flt = {"t/a": [RawDetection("pedestrian", 0.8, (0.1, 0.1, 0.3, 0.5))],
           "p/b": [RawDetection("pedestrian", 0.7, (0.5, 0.1, 0.7, 0.5)),
                   RawDetection("barrier", 0.6, (0.0, 0.6, 0.2, 0.9))]}
    q = {"t/a": [RawDetection("pedestrian", 0.2, (0.1, 0.1, 0.3, 0.5))],     # below threshold after INT8
         "p/b": [RawDetection("pedestrian", 0.6, (0.5, 0.1, 0.7, 0.5))]}
    thr = {c: 0.25 for c in CLASSES}
    tags = SourceTags({"t": "toy", "p": "person"})
    rf, rq = ev.evaluate_predictions(flt, gts, thr, tags), ev.evaluate_predictions(q, gts, thr, tags)
    assert rf["map50"] == pytest.approx(1.0) and rf["pedestrian_recall_by_source"]["toy"]["recall"] == 1.0
    assert rq["pedestrian_recall_by_source"] == {"toy": {"n": 1, "recall": 0.0}, "person": {"n": 1, "recall": 1.0}}
    assert rq["classes"]["barrier"]["recall"] == 0.0
    missed = ev.missed_by(rf, rq, gts, thr)
    assert {(m["image"], m["class"]) for m in missed} == {("t/a", "pedestrian"), ("p/b", "barrier")}
    md = ev.markdown({"float": rf, "int8": rq}, "val.txt")
    assert "| float |" in md and "| toy |" in md


# ---------------------------------------------------------------- grid / export planning (no ultralytics)
def test_grid_is_3x2_with_section9_args():
    g = tg.grid()
    assert len(g) == 6 and {lr for lr, _ in g} == {0.0005, 0.001, 0.002} and {f for _, f in g} == {0, 10}
    kw = tg.train_kwargs("d.yaml", 0.001, 10, "runs", "x")
    for k, v in {"imgsz": 640, "epochs": 150, "patience": 30, "batch": 16, "optimizer": "AdamW", "cos_lr": True,
                 "warmup_epochs": 3, "fliplr": 0.0, "hsv_v": 0.5, "mosaic": 1.0, "close_mosaic": 10, "seed": 0,
                 "deterministic": True, "lr0": 0.001, "freeze": 10}.items():
        assert kw[k] == v, k
    assert tg.grid(["0.001:0"]) == [(0.001, 0)]


def test_rank_and_pick_use_quantized_map(tmp_path):
    rows = [{"run": "a", "status": "ok", "val_map50": "0.6", "val_map50_95": "0.40"},
            {"run": "b", "status": "ok", "val_map50": "0.6", "val_map50_95": "0.42"},
            {"run": "c", "status": "failed", "val_map50": "", "val_map50_95": ""}]
    assert [r["run"] for r in tg.rank_runs(rows)] == ["b", "a"]
    cands = [{"run": "b", "int8_val_map50_95": 0.30}, {"run": "a", "int8_val_map50_95": 0.33}]
    assert pick(cands)["run"] == "a"                        # quantized mAP decides, not float
    assert pick([{"run": "b", "int8_val_map50_95": None}]) is None
    (tmp_path / "labels.txt").write_text("\n".join(CLASSES) + "\n")
    assert check_labels(tmp_path / "labels.txt") is None
    (tmp_path / "labels.txt").write_text("\n".join(reversed(CLASSES)))
    assert "order" in check_labels(tmp_path / "labels.txt")
