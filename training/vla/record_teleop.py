#!/usr/bin/env python3
"""Record VLA training episodes by driving the PiCar-X from the keyboard (over SSH).

Runs PiCar OS's own Hardware, cameras, battery monitor and Brain in this process, so every
command passes the same 20 Hz safety layers (collision, edge, battery, E-stop) as in the app,
and TeleopRecorder logs front/rear camera, ultrasonic, grayscale and the executed command.

On the Pi (the picar-os service owns the cameras and motors, so stop it first):

    sudo systemctl stop picar-os
    cd ~/Documents/project
    python3 training/vla/record_teleop.py --task "drive to the red box" --operator parth --scene lab

Keys
    W / S       faster / slower (steps of 10 %; negative = reverse)     SPACE  stop
    A / D       steer left / right (steps of 10 deg)                    C      straight
    J / L       camera pan left / right     I / K  tilt up / down       O      centre camera
    R           start an episode (asks for the task if --task was not given)
    1 / 2 / 3   end the episode as success / failure / discard
    E           erase the last 5 seconds of the episode
    X           emergency stop on/off
    Q           quit (an unfinished episode is saved as failure)

The car only moves while this script runs: if it stops or hangs, the Brain's manual timeout
(0.6 s) halts the motors. Keep the battery switch within reach anyway.

Smoke test without a car (no keyboard needed):
    python training/vla/record_teleop.py --simulate --autodrive 8 --task "test drive" --out /tmp/teleop
"""
from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from picar_os.battery import BatteryMonitor          # noqa: E402
from picar_os.brain import Brain                     # noqa: E402
from picar_os.camera import AI_MODEL, FRONT_SENSOR, REAR_SENSOR, Camera  # noqa: E402
from picar_os.gps import GpsService, Mission         # noqa: E402
from picar_os.hardware import Hardware               # noqa: E402
from picar_os.settings import DATA_DIR, SettingsStore  # noqa: E402
from picar_os.teleop_recorder import TELEOP_DIR, TeleopRecorder  # noqa: E402

log = logging.getLogger("record_teleop")
SPEED_STEP, STEER_STEP, PAN_STEP, TILT_STEP = 0.1, 10.0, 10.0, 5.0
TICK = 0.05                                  # resend the joystick command at 20 Hz (timeout is 0.6 s)


def service_running() -> bool:
    if not shutil.which("systemctl"):
        return False
    r = subprocess.run(["systemctl", "is-active", "--quiet", "picar-os"], check=False)
    return r.returncode == 0


class Car:
    """PiCar OS parts needed for safe manual driving, started and stopped together."""

    def __init__(self, simulate: bool, rear: bool) -> None:
        self.store = SettingsStore()
        s = self.store.s
        self.hw = Hardware(simulate=simulate)
        if self.hw.simulated and not simulate:
            raise SystemExit("PiCar-X hardware did not start (see the log above) - refusing to record "
                             "simulated sensors as real data. Use --simulate only for a dry run.")
        self.cam = Camera(hflip=s.cam_hflip, vflip=s.cam_vflip, simulate=simulate, sensor=FRONT_SENSOR, name="front",
                          ai_model=AI_MODEL if s.ai_camera_detection and Path(AI_MODEL).exists() else None)
        self.gps = GpsService(self.store, simulate=simulate)   # USB/UART GPS (e.g. Air530) if plugged in
        self.rear = None
        if rear and s.rear_camera:
            self.rear = Camera(fps=15, hflip=s.rear_hflip, vflip=s.rear_vflip, simulate=simulate,
                               sensor=REAR_SENSOR, name="rear", on_demand=True,
                               wb_fn=lambda: None if s.rear_auto_wb else (s.rear_red_gain, s.rear_blue_gain))
        self.power = BatteryMonitor(self.hw, self.store, history_path=DATA_DIR / (
            "battery_history_sim.json" if self.hw.simulated else "battery_history.json"))
        self.brain = Brain(self.hw, self.cam, self.store, perception=None, gps=self.gps, mission=Mission(),
                           power=self.power)
        self.power.speed_fn = lambda: self.brain.telemetry.get("speed", 0)
        self.power.on_event = self.brain.battery_event

    def start(self) -> None:
        for part in (self.hw, self.cam, self.rear, self.gps, self.power, self.brain):
            if part is not None:
                part.start()
        self.brain.set_mode("manual")
        time.sleep(1.0)                                   # first frames and sensor readings
        if self.hw.simulated:
            log.warning("simulation: cameras give no frames, sensors are synthetic - test data only")
        elif not self.cam.available:
            log.warning("front camera not available: %s", self.cam.error)

    def stop(self) -> None:
        try:
            self.brain.manual_drive(0, 0)
        except Exception:  # noqa: BLE001
            pass
        for part in (self.brain, self.power, self.gps, self.cam, self.rear):
            if part is None:
                continue
            try:
                part.stop()
            except Exception:  # noqa: BLE001
                pass
        self.hw.close()


class Controls:
    """Held joystick state (a terminal has no key-release events, so values persist until changed)."""

    def __init__(self) -> None:
        self.speed = 0.0   # -1..1 of max_speed
        self.steer = 0.0   # degrees
        self.pan = 0.0
        self.tilt = 0.0

    def apply(self, brain) -> None:
        brain.manual_drive(self.speed, self.steer / 30.0)
        brain.manual_look(self.pan, self.tilt)


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


# ------------------------------------------------------------------ keyboard UI (curses)
def run_keyboard(car: Car, rec: TeleopRecorder, args) -> None:
    import curses

    def ui(scr) -> None:
        curses.curs_set(0)
        scr.nodelay(True)
        c = Controls()
        msg = "R = start episode   Q = quit"

        def ask(prompt: str) -> str:
            scr.nodelay(False)
            curses.echo()
            curses.curs_set(1)
            scr.addstr(14, 0, " " * 100)
            scr.addstr(14, 0, prompt)
            # keep the car stopped while typing: the brain's manual timeout halts it anyway
            text = scr.getstr(14, len(prompt), 80).decode("utf-8", "replace").strip()
            curses.noecho()
            curses.curs_set(0)
            scr.nodelay(True)
            return text

        def end(result: str) -> str:
            ep = rec.stop(result)
            return f"episode {result}: {ep.episode_id} ({ep.steps} steps)" if ep else "no episode running"

        while True:
            key = scr.getch()
            ch = chr(key).lower() if 0 <= key < 256 else ""
            if ch == "q":
                if rec.recording:
                    end("failure")
                return
            if ch == "w":
                c.speed = clamp(round(c.speed + SPEED_STEP, 2), -1, 1)
            elif ch == "s":
                c.speed = clamp(round(c.speed - SPEED_STEP, 2), -1, 1)
            elif ch == " ":
                c.speed = 0.0
            elif ch == "a":
                c.steer = clamp(c.steer - STEER_STEP, -30, 30)
            elif ch == "d":
                c.steer = clamp(c.steer + STEER_STEP, -30, 30)
            elif ch == "c":
                c.steer = 0.0
            elif ch == "j":
                c.pan = clamp(c.pan - PAN_STEP, -90, 90)
            elif ch == "l":
                c.pan = clamp(c.pan + PAN_STEP, -90, 90)
            elif ch == "i":
                c.tilt = clamp(c.tilt + TILT_STEP, -35, 65)
            elif ch == "k":
                c.tilt = clamp(c.tilt - TILT_STEP, -35, 65)
            elif ch == "o":
                c.pan, c.tilt = 0.0, 0.0
            elif ch == "x":
                car.brain.set_estop(not car.brain.estop)
                c.speed = 0.0
            elif ch == "r":
                if rec.recording:
                    msg = "already recording - end it with 1/2/3 first"
                else:
                    c.speed = 0.0
                    car.brain.manual_drive(0, c.steer / 30.0)
                    task = args.task or ask("Task instruction: ")
                    try:
                        ep = rec.start(task, args.operator, args.scene, args.lighting, args.notes,
                                       rate_hz=args.rate, image_width=args.width)
                        msg = f"recording {ep.episode_id}"
                    except (ValueError, RuntimeError) as exc:
                        msg = str(exc)
            elif ch in ("1", "2", "3"):
                c.speed = 0.0
                msg = end({"1": "success", "2": "failure", "3": "discard"}[ch])
            elif ch == "e":
                msg = f"erased {rec.erase_last(5.0)} steps" if rec.recording else "no episode running"
            c.apply(car.brain)
            draw(scr, car, rec, c, msg)
            time.sleep(TICK)

    curses.wrapper(ui)


def draw(scr, car: Car, rec: TeleopRecorder, c: Controls, msg: str) -> None:
    t = car.brain.telemetry or {}
    st = rec.status()
    iv = t.get("intervention")
    lines = [
        "PiCar-X teleop recorder" + ("   [SIMULATED]" if car.hw.simulated else ""),
        "",
        f"joystick   speed {c.speed * 100:+4.0f} % of max   steer {c.steer:+4.0f} deg   pan {c.pan:+4.0f}   tilt {c.tilt:+4.0f}",
        f"executed   speed {t.get('speed', 0):+4} %          steer {t.get('steer', 0):+5} deg   mode {t.get('mode')}"
        + ("   E-STOP" if t.get("estop") else ""),
        f"ultrasonic {t.get('distance')} cm   closing {t.get('closing_speed')} cm/s   ok {t.get('sonar_ok')}",
        f"grayscale  {t.get('grayscale')}   line {t.get('line')}   edge {t.get('cliff')}   battery {t.get('battery_soc')} %",
        f"safety     {str(iv.get('layer')) + ': ' + str(iv.get('reason')) if isinstance(iv, dict) else '-'}",
        f"cameras    front {'ok' if car.cam.available else 'MISSING'}   rear {'ok' if car.rear and car.rear.available else 'off'}"
        f"   objects {len(car.cam.ai_detections) if car.cam.ai_model else 'off'}",
        f"gps        {gps_line(car)}",
        "",
        (f"REC  {st['task']}   {st['seconds']:.0f} s   {st['steps']} steps   front {st['front_frames']}   "
         f"rear {st['rear_frames']}   idle skipped {st['skipped_idle']}") if st["recording"] else "not recording",
        f"     {st['error']}" if st.get("error") else "",
        f"     !! {' + '.join(st['stale_cameras'])} camera FROZEN - no new frames, stop and check it"
        if st.get("stale_cameras") else "",
        "",
        "W/S speed  A/D steer  SPACE stop  C straight  J/L/I/K camera  O centre  X e-stop",
        "R record  1 success  2 failure  3 discard  E erase 5 s  Q quit",
        "",
        msg,
    ]
    scr.erase()
    for i, line in enumerate(lines):
        try:
            scr.addstr(i, 0, line[: max(1, curses_cols(scr) - 1)])
        except Exception:  # noqa: BLE001 - tiny terminal
            pass
    scr.refresh()


def gps_line(car: Car) -> str:
    f = car.gps.current()
    heading, src = car.gps.heading()
    h = f"   heading {heading:.0f} deg ({src})" if heading is not None else ""
    if f is None:
        return f"no fix ({car.gps.serial_status}){h}"
    acc = f" +-{f.accuracy:.0f} m" if f.accuracy else ""
    return f"{f.lat:.6f}, {f.lon:.6f}{acc} via {f.source}{h}"


def curses_cols(scr) -> int:
    return scr.getmaxyx()[1]


# ------------------------------------------------------------------ scripted drive (smoke test)
def run_autodrive(car: Car, rec: TeleopRecorder, args) -> None:
    """Drive a fixed pattern for --autodrive seconds and record it (checks the whole pipeline)."""
    c = Controls()
    ep = rec.start(args.task or "autodrive test", args.operator, args.scene, args.lighting, args.notes,
                   rate_hz=args.rate, image_width=args.width)
    t0 = time.monotonic()
    while (el := time.monotonic() - t0) < args.autodrive:
        c.speed = 0.25
        c.steer = 20.0 if int(el / 2) % 2 else -20.0
        c.pan = 15.0 if int(el) % 2 else -15.0
        c.apply(car.brain)
        time.sleep(TICK)
    car.brain.manual_drive(0, 0)
    ep = rec.stop(args.result)
    print(f"saved {ep.episode_id}: {ep.steps} steps, front {ep.front_frames}, rear {ep.rear_frames}, "
          f"{ep.duration_s} s -> {rec.base_dir / ep.episode_id}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="", help="instruction for every episode (else asked on R)")
    ap.add_argument("--operator", default="")
    ap.add_argument("--scene", default="")
    ap.add_argument("--lighting", default="")
    ap.add_argument("--notes", default="")
    ap.add_argument("--rate", type=float, default=10.0, help="steps per second (1-20)")
    ap.add_argument("--width", type=int, default=320, help="saved image width in px")
    ap.add_argument("--no-rear", action="store_true", help="do not record the rear camera")
    ap.add_argument("--out", type=Path, default=TELEOP_DIR, help="episodes folder")
    ap.add_argument("--simulate", action="store_true", help="no hardware: simulated sensors and cameras")
    ap.add_argument("--autodrive", type=float, default=0.0, help="record a scripted drive of N seconds, no keyboard")
    ap.add_argument("--result", default="success", choices=("success", "failure", "discard"),
                    help="result for --autodrive episodes")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    if not args.simulate and service_running():
        raise SystemExit("the picar-os service is running and owns the cameras and motors:\n"
                         "    sudo systemctl stop picar-os\nthen run this again.")
    car = Car(args.simulate, rear=not args.no_rear)
    rec = TeleopRecorder(car.brain, car.cam, car.rear, base_dir=args.out)
    car.start()
    try:
        if args.autodrive > 0:
            run_autodrive(car, rec, args)
        else:
            run_keyboard(car, rec, args)
    finally:
        if rec.recording:
            rec.stop("failure")
        car.stop()


if __name__ == "__main__":
    main()
