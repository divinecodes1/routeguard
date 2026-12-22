"""Teleop dataset recorder: fake brain/cameras, fake clock, no hardware."""
import json
import threading

import numpy as np
import pytest

from picar_os.teleop_recorder import TeleopRecorder, list_episodes


class FakeCam:
    def __init__(self, on_demand=False):
        self.seq, self.on_demand, self._demand_t = 0, on_demand, 0.0
        self.frame = np.zeros((480, 640, 3), np.uint8)

    def new_frame(self):
        self.seq += 1
        self.frame[:] = self.seq % 255

    def frame_with_seq(self):
        return self.seq, self.frame

    def _demand(self, wait=2.0):
        pass


class FakeBrain:
    def __init__(self):
        self.lock = threading.Lock()
        self.manual_speed, self.manual_steer = 0.0, 0.0
        self.telemetry = {"mode": "manual", "speed": 0, "steer": 0.0, "pan": 0.0, "tilt": -10.0,
                          "distance": 42.0, "closing_speed": 0.0, "sonar_ok": True,
                          "grayscale": [900, 1500, 880], "line": [0, 1, 0], "cliff": False,
                          "battery_soc": 80, "intervention": None, "estop": False}

    def drive(self, speed, steer, intervention=None):
        self.manual_speed, self.manual_steer = speed, steer
        self.telemetry.update(speed=speed, steer=steer, intervention=intervention)


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


@pytest.fixture
def rig(tmp_path):
    brain, front, rear, clock = FakeBrain(), FakeCam(), FakeCam(on_demand=True), Clock()
    rec = TeleopRecorder(brain, front, rear, base_dir=tmp_path, clock=clock, wall=lambda: 1_765_000_000.0)
    rec._run = lambda: None                    # drive steps by hand with the fake clock
    yield rec, brain, front, rear, clock
    if rec.recording:                          # close steps.jsonl (ResourceWarning otherwise)
        rec.stop("failure")


def steps(rec):
    return [json.loads(x) for x in (rec.dir / "steps.jsonl").read_text().splitlines()]


def test_records_cameras_sensors_and_executed_action(rig):
    rec, brain, front, rear, clock = rig
    rec.start("drive to the red box", operator="team", scene="lab")
    brain.drive(30, 12.5)
    brain.telemetry["speed"] = 25        # safety layer capped the joystick's 30 %
    front.new_frame(); rear.new_frame()
    assert rec.record_step()
    s = steps(rec)[0]
    assert s["front"] == "front/000000.jpg" and s["rear"] == "rear/000000.jpg"
    assert (rec.dir / s["front"]).stat().st_size > 0
    assert s["ultrasonic_cm"] == 42.0 and s["grayscale"] == [900, 1500, 880] and s["line"] == [0, 1, 0]
    assert s["speed"] == 25 and s["joy_speed"] == 30 and s["steer"] == 12.5 and s["tilt"] == -10.0
    import cv2
    img = cv2.imread(str(rec.dir / s["front"]))
    assert img.shape[1] == 320                 # downscaled to image_width


def test_stale_frame_not_repeated_and_intervention_logged(rig):
    rec, brain, front, rear, clock = rig
    rec.start("follow the hallway")
    brain.drive(20, 0, intervention={"layer": "collision", "reason": "obstacle 9 cm ahead"})
    front.new_frame()
    rec.record_step()
    clock.t += 0.1
    rec.record_step()                          # no new camera frame since the last step
    a, b = steps(rec)
    assert a["front"] and b["front"] is None and b["front_seq"] == a["front_seq"]
    assert a["intervention"] == "collision: obstacle 9 cm ahead"


def test_only_manual_mode_and_idle_skipped(rig):
    rec, brain, front, rear, clock = rig
    rec.start("park next to the chair")
    brain.telemetry["mode"] = "avoid"
    assert not rec.record_step()
    brain.telemetry["mode"] = "manual"
    assert rec.record_step()                   # standing still: kept for the first 2 s
    clock.t += 2.5
    assert not rec.record_step()               # still idle -> skipped
    brain.drive(20, 0)
    assert rec.record_step()
    assert rec.episode.skipped_idle == 1 and rec.episode.steps == 2


def test_erase_last_seconds_removes_steps_and_images(rig):
    rec, brain, front, rear, clock = rig
    rec.start("drive around the box")
    brain.drive(20, 0)
    for _ in range(30):                        # 3 s at 10 Hz
        front.new_frame(); rear.new_frame()
        rec.record_step()
        clock.t += 0.1
    removed = rec.erase_last(1.0)
    assert removed == 10
    left = steps(rec)
    assert len(left) == 20 and left[-1]["step"] == 19
    assert not (rec.dir / "front/000025.jpg").exists() and (rec.dir / "front/000019.jpg").exists()
    front.new_frame(); rec.record_step()       # recording continues after an erase
    assert steps(rec)[-1]["step"] == 20


def test_stop_writes_metadata_and_discard_deletes(rig, tmp_path):
    rec, brain, front, rear, clock = rig
    rec.start("drive to the door", lighting="daylight")
    brain.drive(20, 5); front.new_frame(); rec.record_step()
    clock.t += 4
    ep = rec.stop("success", notes="clean run")
    meta = json.loads((tmp_path / ep.episode_id / "episode.json").read_text())
    assert meta["result"] == "success" and meta["steps"] == 1 and meta["duration_s"] == 4.0
    assert meta["task"] == "drive to the door" and meta["notes"] == "clean run"
    assert list_episodes(tmp_path)[0]["episode_id"] == ep.episode_id

    rec.start("bad run"); rec.record_step()
    d = rec.dir
    rec.stop("discard")
    assert not d.exists()


def test_validation(rig):
    rec, *_ = rig
    with pytest.raises(ValueError):
        rec.start("   ")
    rec.start("a task")
    with pytest.raises(RuntimeError):
        rec.start("another")
    with pytest.raises(ValueError):
        rec.stop("great")


def test_background_thread_records(tmp_path):
    brain, front = FakeBrain(), FakeCam()
    brain.drive(20, 0)
    rec = TeleopRecorder(brain, front, None, base_dir=tmp_path)
    rec.start("real thread", rate_hz=20)
    import time
    for _ in range(10):
        front.new_frame()
        time.sleep(0.05)
    ep = rec.stop("success")
    assert ep.steps >= 3 and ep.rear_frames == 0


def test_converter_qa_and_vectors(rig, tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("conv", "training/vla/convert_to_lerobot.py")
    conv = importlib.util.module_from_spec(spec); spec.loader.exec_module(conv)
    rec, brain, front, rear, clock = rig
    rec.start("drive to the red box")
    brain.drive(30, -15)
    for i in range(12):
        if i % 3:
            front.new_frame()                  # steps 3, 6, 9 get no fresh front frame
        rear.new_frame()
        rec.record_step(); clock.t += 0.1
    ep = rec.stop("success")
    report = conv.qa(tmp_path)
    assert report["episodes"] == 1 and report["steps"] == 12 and report["stale_front_pct"] == 25.0
    assert any("50 per task" in a for a in report["advice"])
    _, steps = conv.load_episode(tmp_path / ep.episode_id)
    rows = conv.usable_steps(steps, "front", drop_intervened=False)
    assert len(rows) == 12 and steps[3]["front"] is None and rows[3][1] == rows[2][1]  # stale step reuses the last image
    assert conv.action_vector(steps[0]) == [0.3, -0.5, 0.0, -10.0 / 65.0]
    assert len(conv.state_vector(steps[0])) == len(conv.STATE_NAMES)


def test_gps_heading_and_ai_detections(rig):
    import time as _t
    from types import SimpleNamespace
    rec, brain, front, rear, clock = rig
    fix = SimpleNamespace(lat=48.8299123456, lon=12.9581234567, accuracy=3.5, speed=0.4, course=91.0, source="serial")
    brain.gps = SimpleNamespace(current=lambda: fix, heading=lambda: (91.04, "gps course"))
    front.ai_model, front.ai_t = "model.rpk", _t.monotonic()
    front.ai_detections = [("person", 0.8123, (0.1, 0.2, 0.3, 0.9))]
    rec.start("drive to the bench"); brain.drive(20, 0); front.new_frame()
    rec.record_step()
    s = steps(rec)[0]
    assert s["gps"] == {"lat": 48.8299123, "lon": 12.9581235, "accuracy_m": 3.5, "speed_mps": 0.4,
                        "course_deg": 91.0, "source": "serial"}
    assert s["heading_deg"] == 91.0 and s["heading_src"] == "gps course"
    assert s["detections"] == [["person", 0.812, [0.1, 0.2, 0.3, 0.9]]]
    front.ai_t = _t.monotonic() - 2               # stale AI result -> recorded as no objects, not old ones
    brain.gps = SimpleNamespace(current=lambda: None, heading=lambda: (None, "none"))
    clock.t += 0.1; rec.record_step()
    s = steps(rec)[1]
    assert s["detections"] == [] and s["gps"] is None and s["heading_deg"] is None


def _conv():
    import importlib.util
    spec = importlib.util.spec_from_file_location("conv_stale", "training/vla/convert_to_lerobot.py")
    conv = importlib.util.module_from_spec(spec); spec.loader.exec_module(conv)
    return conv


def test_frozen_camera_flagged_and_recovers(rig):
    rec, brain, front, rear, clock = rig
    rec.start("drive to hall")
    brain.drive(30, 0)
    front.new_frame()
    for _ in range(30):                        # 3 s: rear streams, front never sends another frame
        rear.new_frame()
        rec.record_step(); clock.t += 0.1
    assert rec.status()["stale_cameras"] == ["front"]
    front.new_frame(); rear.new_frame()
    rec.record_step()
    assert rec.status()["stale_cameras"] == []


def test_idle_time_is_not_a_camera_stall(rig):
    rec, brain, front, rear, clock = rig
    rec.start("drive to hall")
    brain.drive(30, 0)
    front.new_frame(); rear.new_frame()
    rec.record_step()
    brain.drive(0, 0)
    clock.t += 30                              # parked: idle steps are skipped, cameras keep running
    front.new_frame(); rear.new_frame()
    brain.drive(30, 0)
    rec.record_step()
    assert rec.status()["stale_cameras"] == []


def test_converter_skips_frozen_camera_and_broken_images(rig, tmp_path):
    conv = _conv()
    rec, brain, front, rear, clock = rig
    rec.start("room scout 1")
    brain.drive(30, 5)
    front.new_frame()
    for _ in range(40):                        # front frozen after step 0, rear healthy
        rear.new_frame()
        rec.record_step(); clock.t += 0.1
    ep = rec.stop("success")
    d = tmp_path / ep.episode_id
    _, st = conv.load_episode(d)
    assert "front camera frozen" in conv.skip_reason(st, ["front", "rear"], d)
    assert conv.skip_reason(st, ["rear"], d) is None
    # the single front image is never reused beyond MAX_STALE_S
    assert len(conv.usable_steps(st, "front", False, d)) == 1 + round(conv.MAX_STALE_S / 0.1)
    # a JPEG cut short by a power cut counts as no new frame
    (d / st[5]["rear"]).write_bytes(b"\xff\xd8\xff\xe0broken")
    rows = conv.usable_rows(st, ["rear"], False, d)
    assert len(rows) == 40 and rows[5][1]["rear"] == st[4]["rear"]
    (tmp_path / "task_map.json").write_text(json.dumps({"Room  Scout 1": "scout the room"}))
    report = conv.qa(tmp_path, conv.load_task_map(tmp_path / "task_map.json"))
    assert report["episodes_per_task"] == {"scout the room": 1}
    assert report["frozen_camera_episodes"] == {"front": [ep.episode_id]}
    assert report["broken_images"] == {ep.episode_id: 1}
    assert report["convertible_success_episodes"] == {"front+rear": 0, "front": 0, "rear": 1}
    assert not any("record rate" in a for a in report["advice"])   # the frozen camera explains the stale steps
