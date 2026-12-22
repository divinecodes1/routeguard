"""Record RouteGuard training images with the car's own AI Camera (IMX500), at the car's height.

Why on the car: training images must look like what the deployed model sees (sensor, height,
field of view, motion blur), and the course's most common failure last term was training on
other backgrounds than the demo room. Run ON THE PI with the PiCar OS service stopped (the camera
is exclusive):

    sudo systemctl stop picar-os
    python3 training/record_on_car.py --scene demo_room_bg1 --lighting ceiling --location demo_room \
        --persons "" --mode interval --interval-s 0.5 --count 120
    python3 training/record_on_car.py --scene desk_clutter --lighting window --persons p2 --mode burst
    sudo systemctl start picar-os

Each run is one session: images/<session_id>/<session>_<seq>_<t_ms>ms.jpg under --out, plus a
row in <out>/sessions.csv (scene, lighting, persons...: split_by-group input for dataset_tools.py).
The timestamp in the file name is what `dataset_tools.py thin` uses.

--rpk loads a packaged network onto the IMX500 and also writes detections.jsonl (one line per
saved frame, RawDetection boxes normalised to the saved image), for the on-car INT8 evaluation
and the week-2 frame-rate measurement. The car never moves: push it by hand for motion blur.
Python 3.11, picamera2 imported lazily.
"""
from __future__ import annotations

import argparse
import csv
import json
import select
import subprocess
import sys
import time
from pathlib import Path

try:
    from training.common import DEFAULT_DATASET, RawDetection
except ImportError:  # run as a script
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from training.common import DEFAULT_DATASET, RawDetection

SESSION_FIELDS = ("session_id", "date", "scene", "lighting", "location", "persons", "objects", "group", "mode",
                  "camera_height_cm", "size", "n_images", "rpk", "notes")


def new_session_id(scene: str) -> str:
    return time.strftime("%Y%m%d_%H%M%S") + "_" + "".join(ch if ch.isalnum() else "-" for ch in scene)[:24]


def frame_name(session: str, seq: int, t_s: float) -> str:
    return f"{session}_{seq:05d}_{int(t_s * 1000):08d}ms.jpg"


def append_session(path: Path, row: dict) -> None:
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SESSION_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in SESSION_FIELDS})


def service_active(name: str = "picar-os") -> bool:
    try:
        return subprocess.run(["systemctl", "is-active", "--quiet", name], timeout=5).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


class Recorder:
    """Owns the camera for one session; frames are saved via the request (correct colour order)."""

    def __init__(self, a: argparse.Namespace, folder: Path) -> None:
        from libcamera import Transform
        from picamera2 import Picamera2
        self.a, self.folder = a, folder
        self.imx = None
        self.labels: list[str] = []
        self.intr = None
        if a.rpk:
            from picamera2.devices import IMX500
            from picamera2.devices.imx500 import NetworkIntrinsics
            self.imx = IMX500(a.rpk)                      # uploads the network (tens of seconds)
            intr = self.imx.network_intrinsics or NetworkIntrinsics()
            intr.task = "object detection"
            # Ultralytics IMX exports: boxes in input pixels and x-first; the two "last term" flags.
            intr.bbox_normalization = a.bbox_normalization
            intr.bbox_order = a.bbox_order
            intr.update_with_defaults()
            self.intr = intr      # IMX500.network_intrinsics is read-only and may be None: keep our own
            self.labels = [ln.strip() for ln in Path(a.labels).read_text().splitlines() if ln.strip()]
            index = self.imx.camera_num
        else:
            infos = Picamera2.global_camera_info()
            index = next((i for i, c in enumerate(infos) if "imx500" in str(c.get("Model", "")).lower()), None)
            if index is None:
                raise RuntimeError(f"no IMX500 camera found: {[c.get('Model') for c in infos]}")
        self.cam = Picamera2(index)
        w, h = (int(v) for v in a.size.lower().split("x"))
        self.size = (w, h)
        cfg = self.cam.create_video_configuration(
            main={"size": (w, h), "format": "RGB888"},
            transform=Transform(hflip=int(a.hflip), vflip=int(a.vflip)))
        self.cam.configure(cfg)
        self.cam.start()
        time.sleep(1.0)                                    # let exposure and white balance settle
        self.t0 = time.monotonic()
        self.n = 0
        self.det_log = open(folder / "detections.jsonl", "a") if self.imx else None
        self._inf_t: list[float] = []

    def grab(self) -> Path:
        req = self.cam.capture_request(wait=5.0)     # a frozen camera ends the session (TimeoutError), never hangs it
        try:
            t = time.monotonic() - self.t0
            path = self.folder / frame_name(self.a.session, self.n, t)
            req.save("main", str(path))
            if self.imx is not None:
                self._log_detections(req.get_metadata(), path, t)
        finally:
            req.release()
        self.n += 1
        return path

    def _log_detections(self, metadata: dict, path: Path, t: float) -> None:
        import numpy as np
        out = self.imx.get_outputs(metadata, add_batch=True)
        dets: list[dict] = []
        if out is not None:
            self._inf_t.append(t)
            boxes, scores, classes = out[0][0], out[1][0], out[2][0]
            intr = self.intr or self.imx.network_intrinsics
            if intr is not None and intr.bbox_normalization:
                boxes = boxes / self.imx.get_input_size()[1]
            if intr is not None and intr.bbox_order == "xy":
                boxes = boxes[:, [1, 0, 3, 2]]
            w, h = self.size
            for box, s, c in zip(boxes, np.asarray(scores), np.asarray(classes)):
                if float(s) < self.a.det_threshold or not 0 <= int(c) < len(self.labels):
                    continue
                x, y, bw, bh = self.imx.convert_inference_coords(tuple(float(v) for v in box), metadata, self.cam)
                d = RawDetection(self.labels[int(c)], round(float(s), 4),
                                 (max(0.0, x / w), max(0.0, y / h), min(1.0, (x + bw) / w), min(1.0, (y + bh) / h)))
                dets.append(d.__dict__)
        self.det_log.write(json.dumps({"session_id": self.a.session, "frame": self.n, "t_mono": round(t, 4),
                                       "image": f"{self.a.session}/{path.name}", "inference": out is not None,
                                       "detections": dets}) + "\n")
        self.det_log.flush()              # a power cut / Ctrl-C loses at most this line

    def inference_hz(self) -> float | None:
        """Rate of new IMX500 results seen while capturing (a lower bound in burst gaps)."""
        ts = self._inf_t
        return (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 2 and ts[-1] > ts[0] else None

    def close(self) -> None:
        if self.det_log:
            self.det_log.close()
        self.cam.stop()
        self.cam.close()


def _enter_pressed(timeout: float) -> str | None:
    r, _, _ = select.select([sys.stdin], [], [], timeout)
    return sys.stdin.readline().strip() if r else None


def run(a: argparse.Namespace) -> int:
    if service_active() and not a.force:
        print("error: picar-os is running and owns the camera: sudo systemctl stop picar-os", file=sys.stderr)
        return 2
    a.session = a.session or new_session_id(a.scene)
    folder = Path(a.out) / "images" / a.session
    folder.mkdir(parents=True, exist_ok=False)            # never mix two sessions in one folder
    rec = Recorder(a, folder)
    print(f"session {a.session}: saving to {folder}")
    try:
        if a.mode == "interval":
            nxt = time.monotonic()
            while a.count <= 0 or rec.n < a.count:
                nxt += a.interval_s
                rec.grab()
                time.sleep(max(0.0, nxt - time.monotonic()))
                if rec.n % 20 == 0:
                    print(f"  {rec.n} frames")
        else:
            print(f"burst mode: Enter = {a.burst_size} frames at {a.burst_fps}/s, q + Enter = finish")
            while a.count <= 0 or rec.n < a.count:
                cmd = _enter_pressed(3600)
                if cmd is None or cmd.lower() == "q":
                    break
                for _ in range(a.burst_size):
                    t = time.monotonic()
                    rec.grab()
                    time.sleep(max(0.0, 1.0 / a.burst_fps - (time.monotonic() - t)))
                print(f"  {rec.n} frames")
    except KeyboardInterrupt:
        pass
    finally:
        hz = rec.inference_hz()
        rec.close()
        append_session(Path(a.out) / "sessions.csv", {
            "session_id": a.session, "date": time.strftime("%Y-%m-%d %H:%M"), "scene": a.scene,
            "lighting": a.lighting, "location": a.location, "persons": a.persons, "objects": a.objects,
            "group": a.group, "mode": a.mode, "camera_height_cm": a.camera_height_cm, "size": a.size,
            "n_images": rec.n, "rpk": a.rpk or "", "notes": a.notes})
    print(f"session {a.session}: {rec.n} images")
    if hz is not None:
        print(f"IMX500 results seen at {hz:.1f}/s while saving frames (for the network's own rate use "
              f"--mode interval --interval-s 0 --size 640x480; saving JPEGs can be the bottleneck)")
    if a.persons:
        print("people recorded: check the consent notes; blur faces before sharing outside the team")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(DEFAULT_DATASET), help="dataset root")
    ap.add_argument("--session", help="default: <date>_<time>_<scene>")
    ap.add_argument("--scene", required=True, help="background/arrangement id; same scene = same split")
    ap.add_argument("--lighting", required=True, help="e.g. ceiling, window, dim, evening")
    ap.add_argument("--location", default="", help="demo_room, desk, floor, shelf ...")
    ap.add_argument("--persons", default="", help="consenting team-member ids, comma separated ('' = none)")
    ap.add_argument("--objects", default="", help="props in view, free text (e.g. lego_ped,barrier,station_b)")
    ap.add_argument("--group", default="", help="optional extra split group (sessions sharing it stay together)")
    ap.add_argument("--notes", default="")
    ap.add_argument("--mode", choices=("interval", "burst"), default="interval")
    ap.add_argument("--interval-s", type=float, default=0.5, help="interval mode: seconds between frames")
    ap.add_argument("--count", type=int, default=0, help="stop after this many frames (0 = until Ctrl-C / q)")
    ap.add_argument("--burst-size", type=int, default=10)
    ap.add_argument("--burst-fps", type=float, default=5.0)
    ap.add_argument("--size", default="1280x960", help="saved image size (4:3 = full sensor field of view)")
    ap.add_argument("--hflip", action="store_true", help="match the car's camera mounting")
    ap.add_argument("--vflip", action="store_true")
    ap.add_argument("--camera-height-cm", default="10")
    ap.add_argument("--rpk", help="also run this network on the IMX500 and log detections")
    ap.add_argument("--labels", default="models/routeguard/labels.txt")
    ap.add_argument("--bbox-normalization", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--bbox-order", choices=("xy", "yx"), default="xy")
    ap.add_argument("--det-threshold", type=float, default=0.01, help="lowest score logged (keep low for PR curves)")
    ap.add_argument("--force", action="store_true", help="skip the picar-os service check")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
