"""FrodoBots -> training shards (training/covla/frodobots.py), on synthetic robot recordings."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

cv2 = pytest.importorskip("cv2")

from training.covla import common as C  # noqa: E402
from training.covla import frodobots as fb  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_covla_pipeline import make_teleop  # noqa: E402


def make_state(n, lat=48.0, lon=11.0, rpm=80.0, ang=0.0):
    s = np.zeros((n, 23), np.float32)
    s[:, 17:21] = rpm
    s[:, 11] = np.asarray(ang) * 34.0              # gyro, + = left like the command
    s[:, 21], s[:, 22] = lat, lon
    return s


# ============================================================== conventions
def test_left_command_becomes_negative_car_steering_with_the_same_curve():
    s = float(fb.steer_norm(0.7, 0.4))
    assert s < 0 and float(fb.steer_norm(0.7, -0.4)) == pytest.approx(-s) and float(fb.steer_norm(0.7, 0.0)) == 0
    curvature = math.tan(math.radians(-s * fb.STEER_REF_DEG)) / fb.PICAR_WHEELBASE_M
    assert curvature == pytest.approx((0.4 * 0.6) / (0.7 * 0.8))
    assert float(fb.steer_norm(0.1, 2.0)) == -1.0                      # clipped
    assert np.isnan(fb.steer_norm(0.0, 0.5)) and np.isnan(fb.steer_norm(-0.5, 0.5)) and np.isnan(fb.steer_norm(np.nan, 0))


def test_frame_gets_the_command_given_delay_frames_earlier():
    cmd = np.stack([np.linspace(0.2, 0.9, 40), np.zeros(40)], -1)
    act, ok = fb.targets(cmd, make_state(40), delay=5)
    assert not ok[:5].any() and ok[5:].all()
    np.testing.assert_allclose(act[5:, 1], cmd[:-5, 0], rtol=1e-6)
    assert fb.targets(cmd, make_state(40), delay=0)[1].all()
    assert not fb.targets(cmd[:3], make_state(3), delay=5)[1].any()    # shorter than the delay


@pytest.mark.parametrize("what", ["still", "reverse", "corrupt_angle", "corrupt_rpm", "stuck", "nan"])
def test_unusable_rows_are_left_out(what):
    cmd, st = np.tile([0.7, 0.1], (60, 1)), make_state(60)
    if what == "still":
        cmd[20:30, 0] = 0.0
    elif what == "reverse":
        cmd[20:30, 0] = -0.5
    elif what == "corrupt_angle":
        cmd[20:30, 1] = 1.7e7
    elif what == "corrupt_rpm":
        st[20:30, 18] = 30000
    elif what == "stuck":
        st[20:30, 17:21] = 0
    else:
        cmd[20:30, 1] = np.nan
    act, ok = fb.targets(cmd, st, delay=0)
    assert ok.sum() == 50 and not ok[20:30].any()
    assert fb.segments(ok) == [(0, 20), (30, 60)]                      # history never crosses a gap
    a, m = fb.chunk_targets(act, ok, 0, 20)
    assert m[10].sum() == 9 and m[19].sum() == 0 and np.isfinite(a).all()


def test_places_are_never_split_and_bad_gps_always_trains():
    places = {f"{i}.00_1.00": 100 for i in range(50)} | {"nogps": 5}
    split = fb.split_places(places, 0.2)
    assert split["nogps"] == "train" and 2 <= sum(v == "val" for v in split.values()) <= 20
    assert fb.split_places({"a": 10, "b": 3, "nogps": 1}, 1e-9) == {"a": "train", "b": "val", "nogps": "train"}
    assert set(fb.split_places({"a": 10, "b": 3}, 1.0).values()) == {"train", "val"}
    assert fb.split_places({"a": 10}, 0.5) == {"a": "train"}
    st = make_state(9)
    st[0, 21] = 1000.0
    assert fb.place_of(st) == "48.00_11.00" and fb.place_of(make_state(3, 0, 0)) == "nogps"


def test_spread_picks_evenly():
    assert fb.spread(list(range(100)), 4) == [12, 37, 62, 87]
    assert fb.spread([1, 2], 5) == [1, 2] and fb.spread([1, 2], 0) == [1, 2]


def test_index_must_fill_the_video_exactly():
    eps = [{"t0": 0.0, "n": 30}, {"t0": 3.0, "n": 20}, {"t0": 5.0, "n": 5}]
    assert fb.index_problem(eps, 10) is None and fb.index_problem(eps, 10, 55) is None
    assert "has 40" in fb.index_problem(eps, 10, 40)
    assert "overlap" in fb.index_problem([eps[0], {"t0": 0.0, "n": 10}], 10)
    assert "gap" in fb.index_problem([eps[0], eps[2]], 10) and "gap" in fb.index_problem(eps[1:], 10)


# ============================================================== files, end to end
def make_dataset(root: Path, frozen_ep: int = 3) -> int:
    """5 recordings of 80 frames in one video; recording 3 has a frozen camera, 4 is elsewhere."""
    av = pytest.importorskip("av")
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    n, eps = 80, 5
    video, data = root / fb._video_rel(0, 2), root / fb._data_rel(0, 1)
    index = root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    for p in (video, data, index):
        p.parent.mkdir(parents=True, exist_ok=True)
    (root / "meta" / "info.json").write_text(json.dumps({"fps": 10}))
    rng = np.random.default_rng(0)
    noise = cv2.GaussianBlur(rng.integers(0, 255, (128, 1200, 3), np.uint8), (0, 0), 3)
    with av.open(str(video), "w") as box:
        s = box.add_stream("mpeg4", rate=10)
        s.width, s.height, s.pix_fmt, s.bit_rate = 224, 128, "yuv420p", 4_000_000
        for e in range(eps):
            for i in range(n):
                x = 0 if e == frozen_ep else i * 5
                img = noise[:, x:x + 224].copy()
                img[:20] = 40 * e + 20                                  # top band tells the recording
                for pkt in s.encode(av.VideoFrame.from_ndarray(img, format="bgr24")):
                    box.mux(pkt)
        for pkt in s.encode():
            box.mux(pkt)
    rows = {"observation.action_original": [], "observation.state": [], "episode_index": [], "frame_index": []}
    for e in range(eps):
        ang = 0.4 * np.sin(np.arange(n) / 6 + e)
        st = make_state(n, lat=48.0 if e < 4 else 52.0, ang=np.r_[np.zeros(5), ang[:-5]])
        rows["observation.action_original"] += [[0.7, float(a)] for a in ang]
        rows["observation.state"] += st.tolist()
        rows["episode_index"] += [10 + e] * n
        rows["frame_index"] += list(range(n))
    f32 = pa.list_(pa.float32())
    pq.write_table(pa.table({k: pa.array(v, f32) if k.startswith("obs") else pa.array(v, pa.int64()) for k, v in rows.items()}), data)
    pq.write_table(pa.table({"episode_index": [10 + e for e in range(eps)], "length": [n] * eps,
                             "data/chunk_index": [0] * eps, "data/file_index": [1] * eps,
                             f"{fb.FRONT}/chunk_index": [0] * eps, f"{fb.FRONT}/file_index": [2] * eps,
                             f"{fb.FRONT}/from_timestamp": [e * n / 10 for e in range(eps)]}), index)
    return n


def test_convert_end_to_end(tmp_path):
    n = make_dataset(tmp_path / "src")
    out = tmp_path / "shards"
    args = ["convert", "--root", str(tmp_path / "src"), "--out", str(out), "--workers", "1", "--val-frac", "0.000001"]
    assert fb.main(args) == 0
    man = json.loads((out / "manifest.json").read_text())
    assert man["domain"] == "frodobots" and set(man["scenes"]) == {f"ep{e:06d}_00" for e in (10, 11, 12, 14)}
    assert man["dropped"]["frozen camera"] == n - fb.DELAY
    assert man["scenes"]["ep000014_00"]["split"] == "val" and man["scenes"]["ep000010_00"]["split"] == "train"
    assert "48.0" not in json.dumps(man)                                # no robot positions in the shards
    assert man["sign_check"]["corr_steer_vs_gyro_right"] > 0.99
    with np.load(out / "scenes" / "ep000011_00" / "meta.npz") as m:
        assert m["frame_idx"][0] == fb.DELAY and len(m["frame_idx"]) == n - fb.DELAY - 1
        want = fb.steer_norm(0.7, 0.4 * np.sin((np.arange(1, 11)) / 6 + 1))    # t+1.. at frame 5, delayed by 5
        np.testing.assert_allclose(m["actions"][0, :, 0], want, atol=1e-5)
        raw = (out / "scenes" / "ep000011_00" / "frames.bin").read_bytes()
        img = C.decode_jpeg(raw[int(m["offsets"][0]):int(m["offsets"][1])])
        assert img.shape == (C.IMG_H, C.IMG_W, 3) and abs(float(img[:10].mean()) - 60) < 8    # recording 1's band
    before = json.loads((out / "videos" / "000-002.json").read_text())
    stamp = (out / "videos" / "000-002.json").stat().st_mtime_ns
    assert fb.main(args) == 0 and (out / "videos" / "000-002.json").stat().st_mtime_ns == stamp    # resumed
    assert before["frames"] > 0


def test_video_claimed_by_two_sets_of_recordings_is_refused(tmp_path):
    make_dataset(tmp_path / "src")
    pq = pytest.importorskip("pyarrow.parquet")
    index = tmp_path / "src" / "meta" / "episodes" / "chunk-000"
    t = pq.read_table(index / "file-000.parquet")
    other = t.set_column(0, "episode_index", [[90 + i for i in range(t.num_rows)]])
    pq.write_table(other, index / "file-001.parquet")
    assert fb.main(["convert", "--root", str(tmp_path / "src"), "--out", str(tmp_path / "sh"), "--workers", "1"]) == 1
    assert not (tmp_path / "sh" / "scenes").exists()


def test_pretrain_then_finetune_start_uses_the_frodobots_head(tmp_path):
    torch = pytest.importorskip("torch")
    from training.covla import export_onnx, train
    from training.covla.model import PolicyNet, load_checkpoint

    make_dataset(tmp_path / "src")
    fb.main(["convert", "--root", str(tmp_path / "src"), "--out", str(tmp_path / "sh"), "--workers", "1", "--val-frac", "0.000001"])
    base = ["pretrain", "--shards", str(tmp_path / "sh"), "--epochs", "1", "--batch", "8", "--workers", "0", "--smoke", "--device", "cpu"]
    assert train.main([*base, "--out", str(tmp_path / "a")]) == 0
    net, vocab, ck = load_checkpoint(tmp_path / "a" / "best.pt")
    assert ck["domain"] == "frodobots" and "frodobots" in net.heads
    with pytest.raises(SystemExit):
        export_onnx.main(["--ckpt", str(tmp_path / "a" / "best.pt"), "--domain", "frodobots", "--out", str(tmp_path / "x")])
    # fine-tuning starts the PiCar head from the frodobots head (lr 0 keeps it unchanged)
    make_teleop(tmp_path / "teleop")
    assert train.main(["finetune", "--teleop", str(tmp_path / "teleop"), "--init", str(tmp_path / "a" / "best.pt"), "--out",
                       str(tmp_path / "ft"), "--epochs", "1", "--batch", "4", "--workers", "0", "--val-frac", "0", "--lr", "0",
                       "--smoke", "--device", "cpu"]) == 0
    tuned = load_checkpoint(tmp_path / "ft" / "last.pt")[0]
    assert torch.equal(tuned.heads["picar"].weight, net.heads["frodobots"].weight)
    assert train.main([*base, "--init", str(tmp_path / "a" / "best.pt"), "--out", str(tmp_path / "b")]) == 0
    # an older CoVLA checkpoint (no "domain", no frodobots head) can be continued too
    old = PolicyNet(len(vocab))
    ck.pop("domain")
    ck.update(model=old.state_dict(), model_config=old.config)
    torch.save(ck, tmp_path / "old.pt")
    assert train.main([*base, "--init", str(tmp_path / "old.pt"), "--out", str(tmp_path / "c")]) == 0
    assert load_checkpoint(tmp_path / "c" / "best.pt")[2]["domain"] == "frodobots"
