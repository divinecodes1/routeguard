"""CoVLA pre-training / PiCar fine-tuning / serving pipeline (training/covla, cloud/vla_policy).

Everything runs on synthetic data: a tiny CoVLA-like scene (video + per-frame states + captions) and
a tiny teleop episode. Data, conventions and serving checks need only NumPy and OpenCV; the model,
training and ONNX checks skip without torch / onnx / onnxruntime (run them on the training PC).
"""
import base64
import io
import json
import math
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

cv2 = pytest.importorskip("cv2")

from training.covla import common as C  # noqa: E402
from training.covla import covla_io as cio  # noqa: E402
from training.covla import download as dl  # noqa: E402
from training.covla import preprocess as pre  # noqa: E402

sys.path.insert(0, str(ROOT / "cloud" / "vla_policy"))
import score  # noqa: E402


# ============================================================== synthetic data
def make_scene(root: Path, sid: str = "scene_a", frames: int = 40, fps: int = 20, turn_left: bool = True,
               wrapped: bool = False) -> None:
    """A 2 s clip: a bright bar drifts sideways; the 'car' steers left (openpilot: angle > 0)."""
    (root / "videos").mkdir(parents=True, exist_ok=True)
    (root / "states").mkdir(exist_ok=True)
    (root / "captions").mkdir(exist_ok=True)
    w, h = 320, 200
    vw = cv2.VideoWriter(str(root / "videos" / f"{sid}.avi"), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    assert vw.isOpened(), "OpenCV cannot write MJPG video here"
    sign = 1.0 if turn_left else -1.0
    with (root / "states" / f"{sid}.jsonl").open("w") as fs, (root / "captions" / f"{sid}.jsonl").open("w") as fc:
        for i in range(frames):
            img = np.full((h, w, 3), 40, np.uint8)
            x = int(w / 2 - sign * i * 3)
            cv2.rectangle(img, (x - 5, 0), (x + 5, h - 1), (255, 255, 255), -1)
            vw.write(img)
            angle = sign * (30.0 + i)                          # left positive, like openpilot
            traj = [[k * 0.5, sign * 0.002 * k * k, 0.0] for k in range(60)]    # path bends left (CoVLA: y > 0)
            rec = {"frame_id": i, "vEgo": 5.0 + 0.1 * i, "steeringAngleDeg": angle, "trajectory": traj,
                   "angular_velocities_calib": [0.0, 0.0, -sign * 0.1]}
            fs.write(json.dumps({str(i): rec} if wrapped else rec) + "\n")
            fc.write(json.dumps({"frame_id": i, "caption": "The ego vehicle is turning left slowly." if turn_left
                                 else "The ego vehicle is turning right slowly."}) + "\n")
    vw.release()


def make_teleop(root: Path, name: str = "20261230-120000-drive-to-the-box", steps: int = 30, front_every: int = 1,
                front_until: int | None = None, result: str | None = "success", speed: float = 30.0,
                task: str = "Drive to the box") -> Path:
    """A teleop episode in the recorder's format. front_every=2: a new front frame every 2nd step;
    front_until=1: the front camera froze after its first frame. The rear camera sends every step."""
    d = root / name
    (d / "front").mkdir(parents=True)
    (d / "rear").mkdir()
    rows = []
    for i in range(steps):
        front = None
        if i % front_every == 0 and (front_until is None or i < front_until):
            cv2.imwrite(str(d / "front" / f"{i:06d}.jpg"), np.full((240, 320, 3), 60 + i, np.uint8))
            front = f"front/{i:06d}.jpg"
        cv2.imwrite(str(d / "rear" / f"{i:06d}.jpg"), np.full((240, 320, 3), 200 - i, np.uint8))
        rows.append({"step": i, "t": round(i * 0.1, 3), "front": front, "rear": f"rear/{i:06d}.jpg",
                     "ultrasonic_cm": 80.0 - i, "sonar_ok": True, "speed": speed, "steer": -10.0 + i,
                     "joy_speed": speed, "joy_steer": -10.0 + i, "pan": 0, "tilt": 0,
                     "grayscale": [500, 500, 500], "line": [0, 0, 0], "cliff": False,
                     "intervention": "collision guard" if i == 5 else None, "detections": [],
                     "gps": None, "battery_v": 7.8, "loop_hz": 20.0, "mode": "manual", "estop": False})
    (d / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    meta = {"episode_id": name, "task": task, "rate_hz": 10.0, "steps": steps, "duration_s": steps / 10}
    if result:
        meta["result"] = result
    (d / "episode.json").write_text(json.dumps(meta))
    return d


def _snapshot(root: Path) -> dict:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


# ============================================================== conventions
def test_vocab_encode_mirror_and_roundtrip():
    v = C.Vocab.build(["turn left at the light", "turn right now", "turn left"], min_count=1)
    ids = v.encode("Turn LEFT, now!")
    assert len(ids) == C.MAX_TOKENS and ids[3:] == [C.PAD] * (C.MAX_TOKENS - 3)
    assert v.encode("turn left", mirror=True)[:2] == v.encode("turn right")[:2]
    assert v.encode("zebra")[0] == C.UNK
    assert C.Vocab.from_json(v.to_json()).encode("turn left") == v.encode("turn left")
    assert "left" in C.Vocab.build(["nothing here"], min_count=5).stoi   # mirroring always needs left/right


def test_crop_resize_keeps_centre_and_target_size():
    wide = np.zeros((1208, 1928, 3), np.uint8)
    wide[:, 964 - 10:964 + 10] = 255                       # a centred stripe stays centred
    out = C.crop_resize(wide)
    assert out.shape == (C.IMG_H, C.IMG_W, 3)
    assert out[:, C.IMG_W // 2].mean() > 200 and out[:, 5].mean() < 10
    assert C.crop_resize(np.zeros((480, 200, 3), np.uint8)).shape == (C.IMG_H, C.IMG_W, 3)


def test_covla_steering_maps_left_positive_to_car_left_negative():
    assert C.covla_steer_norm(90.0) == pytest.approx(-0.25)          # 90 deg to the LEFT -> left (negative)
    assert C.covla_steer_norm(-720.0) == 1.0                         # full lock to the right, clipped
    assert math.isnan(C.covla_steer_norm(None)) and math.isnan(C.covla_speed_norm("x"))
    assert C.covla_speed_norm(40.0) == 1.0 and C.covla_speed_norm(-1) == 0.0
    t = C.resample_trajectory([[k, 0.1 * k, 0] for k in range(60)])
    assert t.shape == (C.TRAJ_POINTS, 2) and t[-1, 0] == pytest.approx(59 / C.TRAJ_SCALE_M)
    assert C.resample_trajectory([[1, 2]]) is None and C.resample_trajectory("bad") is None


def test_split_is_deterministic_and_by_id():
    assert C.split_of("scene_x", 0.5) == C.split_of("scene_x", 0.5)
    assert C.split_of("anything", 0.0) == "train" and C.split_of("anything", 1.0) == "val"


# ============================================================== reading CoVLA files
def test_load_records_accepts_likely_formats_and_refuses_pickle(tmp_path):
    (tmp_path / "a.jsonl").write_text('{"frame_id": 1, "vEgo": 2}\n{"frame_id": 0, "vEgo": 1}\n')
    assert [r["vEgo"] for r in cio.load_records(tmp_path / "a.jsonl")] == [1, 2]
    (tmp_path / "b.jsonl").write_text('{"5": {"vEgo": 3}}\n')
    assert cio.load_records(tmp_path / "b.jsonl") == [{"vEgo": 3, "frame_id": 5}]
    (tmp_path / "c.json").write_text(json.dumps({"1": {"v": 1}, "0": {"v": 0}}))
    assert [r["v"] for r in cio.load_records(tmp_path / "c.json")] == [0, 1]
    (tmp_path / "d.json").write_text(json.dumps({"vEgo": [1, 2, 3], "caption": ["a", "b", "c"]}))
    assert [r["frame_id"] for r in cio.load_records(tmp_path / "d.json")] == [0, 1, 2]
    (tmp_path / "e.pkl").write_bytes(b"x")
    with pytest.raises(ValueError, match="unpickle"):
        cio.load_records(tmp_path / "e.pkl")


def test_discover_and_caption_lookup(tmp_path):
    make_scene(tmp_path, "s1", frames=4)
    (tmp_path / "states" / "only_states.jsonl").write_text('{"frame_id": 0}\n')
    found = cio.discover(tmp_path)
    assert found["s1"].video.name == "s1.avi" and found["s1"].states and found["s1"].captions
    assert found["only_states"].video is None
    assert cio.caption_at({0: "a", 10: "b"}, 7) == "a" and cio.caption_at({5: "a"}, 2) is None


# ============================================================== preprocessing
@pytest.mark.parametrize("wrapped", [False, True])
def test_preprocess_scene_targets_and_sign_check(tmp_path, wrapped):
    make_scene(tmp_path / "covla", "s1", frames=40, fps=20, wrapped=wrapped)
    make_scene(tmp_path / "covla", "s2", frames=40, fps=20, turn_left=False)
    out = tmp_path / "shards"
    assert pre.main(["--root", str(tmp_path / "covla"), "--out", str(out), "--workers", "1", "--val-frac", "0"]) == 0
    man = json.loads((out / "manifest.json").read_text())
    # 40 frames at 20 fps -> 20 policy steps; the last has no future action and is dropped
    assert set(man["scenes"]) == {"s1", "s2"} and man["frames"] == 38
    m = np.load(out / "scenes" / "s1" / "meta.npz")
    assert list(m["frame_idx"][:3]) == [0, 2, 4]                      # 20 fps -> 10 Hz
    assert m["actions"].shape == (19, C.CHUNK, 2)
    assert (m["actions"][0, :, 0] < 0).all(), "a left turn must give negative (left) steering"
    np.testing.assert_allclose(m["actions"][0, 0, 1], (5.0 + 0.1 * 2) / C.COVLA_SPEED_REF, rtol=1e-5)
    assert m["act_mask"][0].all()
    assert 0 < m["act_mask"][-1].sum() < C.CHUNK                        # end of clip: partly masked
    assert json.loads(bytes(m["captions_json"]).decode()) == ["The ego vehicle is turning left slowly."]
    sc = man["sign_check"]
    assert sc["corr_steer_vs_path_right"] > 0.9 and sc["corr_steer_vs_yaw_rate"] > 0.9 and sc["verdict"].startswith("consistent")
    data = (out / "scenes" / "s1" / "frames.bin").read_bytes()
    img = C.decode_jpeg(data[int(m["offsets"][0]):int(m["offsets"][1])])
    assert img.shape == (C.IMG_H, C.IMG_W, 3)
    # resumable: a second run skips finished scenes and keeps the same result
    assert pre.main(["--root", str(tmp_path / "covla"), "--out", str(out), "--workers", "1", "--val-frac", "0"]) == 0
    assert json.loads((out / "manifest.json").read_text())["frames"] == 38


def test_inverted_sign_is_flagged(tmp_path):
    make_scene(tmp_path / "covla", "s1")
    make_scene(tmp_path / "covla", "s2", turn_left=False)
    out = tmp_path / "shards"
    pre.main(["--root", str(tmp_path / "covla"), "--out", str(out), "--workers", "1", "--steer-sign", "1"])
    assert json.loads((out / "manifest.json").read_text())["sign_check"]["verdict"].startswith("SUSPICIOUS")


# ============================================================== download helpers
def test_pick_is_deterministic_and_grows_as_superset():
    vids = [f"videos/x/scene_{i:04d}.mp4" for i in range(100)]
    small, big = dl.pick(vids, 10, 0), dl.pick(vids, 30, 0)
    assert small == dl.pick(list(reversed(vids)), 10, 0) and set(small) <= set(big)
    assert dl.pick(vids, 10, 1) != small and len(dl.pick(vids, 0, 0)) == 100


def test_extract_selected_only_chosen_and_rejects_escapes(tmp_path):
    arc = tmp_path / "states.tar.gz"
    with tarfile.open(arc, "w:gz") as tar:
        for name in ("states/keep_me.jsonl", "states/other.jsonl"):
            data = b'{"frame_id": 0}\n'
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    r = dl.extract_selected(arc, tmp_path / "out", {"keep_me"})
    assert r["extracted"] == 1 and (tmp_path / "out" / "states" / "keep_me.jsonl").exists()
    assert not (tmp_path / "out" / "states" / "other.jsonl").exists()
    bad = tmp_path / "bad.tar.gz"
    with tarfile.open(bad, "w:gz") as tar:
        info = tarfile.TarInfo("../evil.jsonl")
        info.size = 1
        tar.addfile(info, io.BytesIO(b"x"))
    with pytest.raises(ValueError, match="unsafe"):
        dl.extract_selected(bad, tmp_path / "out", {"evil"})


# ============================================================== teleop pack (training/vla/pack_teleop.py)
def _make_recordings(root: Path) -> Path:
    src = root / "teleop"
    make_teleop(src, "20261230-100000-good", front_every=2)
    make_teleop(src, "20261230-100100-frozen", front_until=1)
    make_teleop(src, "20261230-100200-unfinished", result=None)
    make_teleop(src, "20261230-100300-parked", speed=0.0, task="room scout 1")
    (src / "task_map.json").write_text(json.dumps({"room scout 1": "scout the room"}))
    return src


def test_pack_keeps_every_episode_flagged_and_never_touches_recordings(tmp_path):
    from training.vla import pack_teleop as pk

    src = _make_recordings(tmp_path)
    before = _snapshot(src)
    out = tmp_path / "pack"
    assert pk.main(["--src", str(src), "--out", str(out), "--val-frac", "0"]) == 0
    assert _snapshot(src) == before, "the recordings must stay byte-for-byte unchanged"
    man = json.loads((out / "manifest.json").read_text())
    eps = man["episodes"]
    assert man["format"] == pk.PACK_FORMAT and len(eps) == 4 and man["totals"]["steps"] == 120
    assert eps["20261230-100000-good"]["flags"] == [] and eps["20261230-100000-good"]["cameras"]["front"]["trainable"]
    assert "front_frozen" in eps["20261230-100100-frozen"]["flags"]
    assert eps["20261230-100100-frozen"]["cameras"]["rear"]["trainable"]       # rear + sensors still usable
    assert "unfinished" in eps["20261230-100200-unfinished"]["flags"]
    parked = eps["20261230-100300-parked"]
    assert "no_driving" in parked["flags"] and parked["task"] == "scout the room" and parked["task_recorded"] == "room scout 1"
    assert man["totals"]["trainable_front_success"] == 2 and man["qa"]["episodes"] == 4

    z = np.load(out / "episodes" / "20261230-100000-good" / "steps.npz")
    assert z["front_frame"][:4].tolist() == [0, 0, 1, 1] and z["front_new"][:3].tolist() == [True, False, True]
    np.testing.assert_allclose(z["front_age_s"][:3], [0, 0.1, 0], atol=1e-6)
    assert len(z["front_offsets"]) == 16 and len(z["rear_offsets"]) == 31
    np.testing.assert_allclose(z["action"][0], [-10 / 30, 0.3], rtol=1e-6)
    assert z["intervention"][5] and not z["intervention"][4]
    img = C.decode_jpeg((out / "episodes" / "20261230-100000-good" / "front.bin").read_bytes()[: int(z["front_offsets"][1])])
    assert img.shape == (C.IMG_H, C.IMG_W, 3)
    extras = (out / "episodes" / "20261230-100000-good" / "extras.jsonl").read_text().splitlines()
    assert len(extras) == 30 and json.loads(extras[5])["intervention"] == "collision guard"


def test_pack_refuses_unsafe_outputs(tmp_path):
    from training.vla import pack_teleop as pk

    src = _make_recordings(tmp_path)
    assert pk.main(["--src", str(src), "--out", str(src / "inside")]) == 2
    other = tmp_path / "not_a_pack"
    other.mkdir()
    (other / "keep.txt").write_text("mine")
    assert pk.main(["--src", str(src), "--out", str(other), "--force"]) == 2
    assert (other / "keep.txt").read_text() == "mine"
    out = tmp_path / "pack"
    assert pk.main(["--src", str(src), "--out", str(out)]) == 0
    assert pk.main(["--src", str(src), "--out", str(out)]) == 2               # exists: needs --force
    assert pk.main(["--src", str(src), "--out", str(out), "--force"]) == 0


def test_pack_and_raw_recordings_give_the_same_training_samples(tmp_path):
    pytest.importorskip("torch")
    from training.covla.data import TeleopEpisodes
    from training.vla import pack_teleop as pk

    src = _make_recordings(tmp_path)
    out = tmp_path / "pack"
    assert pk.main(["--src", str(src), "--out", str(out)]) == 0
    vocab = C.Vocab(["drive", "to", "the", "box"])
    for drop in (False, True):
        raw = TeleopEpisodes(src, "train", vocab, val_frac=0, drop_intervened=drop)
        packed = TeleopEpisodes(out, "train", vocab, val_frac=0, drop_intervened=drop)
        assert len(raw) == len(packed) > 0 and raw.skipped.keys() == packed.skipped.keys()
        assert raw.tasks() == packed.tasks()
        for n in (0, 3, len(raw) - 1):
            a, b = raw[n], packed[n]
            assert torch_equal(a["actions"], b["actions"]) and torch_equal(a["act_mask"], b["act_mask"])
            assert torch_equal(a["proprio"], b["proprio"]) and torch_equal(a["tokens"], b["tokens"])
            assert (a["images"].float() - b["images"].float()).abs().mean() < 3     # same frames (JPEG re-encode)


def torch_equal(a, b) -> bool:
    import torch

    return bool(torch.allclose(a.float(), b.float(), atol=1e-6))


# ============================================================== serving (fake ONNX session)
class FakeSession:
    def __init__(self, value):
        self.value, self.calls = value, []

    def run(self, names, feeds):
        self.calls.append(feeds)
        return [np.tile(np.asarray(self.value, np.float32), (1, C.CHUNK, 1))]


def _state(value=(0.5, 0.25)):
    meta = {"model_version": "picar-vla-test", "rate_hz": 10.0, "steer_deg_per_unit": 30.0, "speed_pct_per_unit": 100.0,
            "vocab": C.Vocab(["drive", "to", "the", "box"]).to_json()}
    return {"sess": FakeSession(value), "meta": meta, "vocab": C.Vocab.from_json(meta["vocab"])}


def _b64_jpeg(shade=100):
    return base64.b64encode(C.encode_jpeg(np.full((480, 640, 3), shade, np.uint8))).decode()


def test_score_scales_actions_and_pads_history(monkeypatch):
    st = _state()
    monkeypatch.setattr(score, "_state", st)
    out = score.run(json.dumps({"images": [_b64_jpeg()], "instruction": "Drive to the zebra",
                                "ultrasonic_cm": 30, "request_id": "r1"}))
    assert out["request_id"] == "r1" and out["model_version"] == "picar-vla-test" and len(out["steps"]) == C.CHUNK
    assert out["steps"][0] == {"t_s": 0.1, "steer_deg": 15.0, "speed_pct": 25.0}
    assert out["unknown_words"] == ["zebra"]
    feeds = st["sess"].calls[0]
    assert feeds["images"].shape == (1, C.HISTORY, 3, C.IMG_H, C.IMG_W)
    assert feeds["proprio"][0, 0].tolist() == pytest.approx([0, 0, 0.1, 1])


@pytest.mark.parametrize("body", [
    {"images": []}, {"images": ["!!notbase64"]}, {"images": [_b64_jpeg()] * 5},
    {"images": [_b64_jpeg()], "instruction": "x" * 500}, {"images": [_b64_jpeg()], "ultrasonic_cm": "near"},
    {"images": [base64.b64encode(b"not a jpeg").decode()]}, "not json", [1, 2],
])
def test_score_rejects_bad_requests_without_actions(monkeypatch, body):
    monkeypatch.setattr(score, "_state", _state())
    out = score.run(body)
    assert "error" in out and "steps" not in out


def _covla_state(value=(0.5, 0.25)):
    st = _state(value)
    st["meta"] = {"model_version": "covla-pre-test", "rate_hz": 10.0, "domain": "covla", "vocab": st["meta"]["vocab"]}
    return st


def test_score_covla_model_uses_speed_and_cannot_be_read_as_picar_commands(monkeypatch):
    st = _covla_state()
    monkeypatch.setattr(score, "_state", st)
    out = score.run({"images": [_b64_jpeg()], "ego_speed_mps": 10})
    assert out["domain"] == "covla" and out["steps"][0] == {"t_s": 0.1, "steering_wheel_deg": 180.0, "speed_mps": 5.0}
    assert st["sess"].calls[0]["proprio"][0, -1].tolist() == pytest.approx([0.5, 1, 1, 0])     # as in preprocess.py


@pytest.mark.parametrize("speed", [None, "fast", -1, math.nan, True])
def test_score_covla_model_needs_a_valid_speed(monkeypatch, speed):
    monkeypatch.setattr(score, "_state", _covla_state())
    out = score.run({"images": [_b64_jpeg()], "ego_speed_mps": speed})
    assert "ego_speed_mps" in out["error"] and "steps" not in out


def test_score_refuses_non_finite_model_output(monkeypatch):
    monkeypatch.setattr(score, "_state", _state((math.nan, 0.1)))
    assert "error" in score.run({"images": [_b64_jpeg()]})


# ============================================================== model + training (training PC)
def test_model_shapes_and_vocab_growth():
    torch = pytest.importorskip("torch")
    from training.covla.model import PolicyNet

    net = PolicyNet(vocab_size=50).eval()
    out = net(torch.zeros(2, C.HISTORY, 3, C.IMG_H, C.IMG_W), torch.zeros(2, C.MAX_TOKENS, dtype=torch.long),
              torch.zeros(2, C.HISTORY, 4), "picar")
    assert out["actions"].shape == (2, C.CHUNK, 2) and out["traj"].shape == (2, C.TRAJ_POINTS, 2)
    assert out["actions"].abs().max() <= 1.0
    old = net.embed.weight[:50].clone()
    net.grow_vocab(60)
    assert net.embed.num_embeddings == 60 and torch.equal(net.embed.weight[:50], old)
    assert sum(p.numel() for p in net.parameters()) < 2_000_000


def test_export_pooling_equals_adaptive_pooling():
    torch = pytest.importorskip("torch")
    from training.covla.export_onnx import FixedAvgPool

    for in_hw, out_hw in [((8, 10), (3, 4)), ((7, 9), (3, 4)), ((6, 8), (3, 4))]:
        x = torch.randn(2, 5, *in_hw)
        want = torch.nn.functional.adaptive_avg_pool2d(x, out_hw)
        assert torch.allclose(FixedAvgPool(in_hw, out_hw)(x), want, atol=1e-6)


def test_pretrain_finetune_export_end_to_end(tmp_path):
    torch = pytest.importorskip("torch")
    from training.covla import train
    from training.covla.model import load_checkpoint

    make_scene(tmp_path / "covla", "s1")
    make_scene(tmp_path / "covla", "s2", turn_left=False)
    shards = tmp_path / "shards"
    assert pre.main(["--root", str(tmp_path / "covla"), "--out", str(shards), "--workers", "1", "--val-frac", "0"]) == 0
    common = ["--epochs", "2", "--batch", "4", "--workers", "0", "--device", "cpu", "--warmup", "1", "--log-every", "1000"]
    assert train.main(["pretrain", "--shards", str(shards), "--out", str(tmp_path / "pre"), *common]) == 0
    net, vocab, ck = load_checkpoint(tmp_path / "pre" / "best.pt")
    assert ck["stage"] == "pretrain" and "left" in vocab.stoi

    teleop = tmp_path / "teleop"
    ep = make_teleop(teleop)
    before = sorted(p.relative_to(teleop) for p in teleop.rglob("*"))
    assert train.main(["finetune", "--teleop", str(teleop), "--init", str(tmp_path / "pre" / "best.pt"),
                       "--out", str(tmp_path / "ft"), "--val-frac", "0", "--freeze-encoder-epochs", "1", *common]) == 0
    assert sorted(p.relative_to(teleop) for p in teleop.rglob("*")) == before, "teleop data must stay untouched"
    net2, vocab2, ck2 = load_checkpoint(tmp_path / "ft" / "best.pt")
    assert ck2["stage"] == "finetune" and "box" in vocab2.stoi and len(vocab2) > len(vocab)
    assert ep.exists()

    pytest.importorskip("onnx")
    from training.covla import export_onnx

    res = export_onnx.export(tmp_path / "pre" / "best.pt", tmp_path / "model_covla", "covla")
    assert res["meta"]["model_version"].startswith("covla-pre-") and "steer_deg_per_unit" not in res["meta"]
    if res["check"].startswith("ok"):
        out = score.predict(score.load(tmp_path / "model_covla"), {"images": [_b64_jpeg()], "ego_speed_mps": 5})
        assert len(out["steps"]) == C.CHUNK and "steering_wheel_deg" in out["steps"][0]
    res = export_onnx.export(tmp_path / "ft" / "best.pt", tmp_path / "model")
    assert (tmp_path / "model" / "policy.onnx").exists()
    meta = json.loads((tmp_path / "model" / "policy_meta.json").read_text())
    assert meta["vocab"] == vocab2.to_json() and meta["checkpoint"]["stage"] == "finetune"
    pytest.importorskip("onnxruntime")
    assert res["check"].startswith("ok")
    st = score.load(tmp_path / "model")
    out = score.predict(st, {"images": [_b64_jpeg()] * 4, "instruction": "drive to the box", "ultrasonic_cm": 50})
    assert len(out["steps"]) == C.CHUNK and all(abs(s["steer_deg"]) <= 30 for s in out["steps"])
