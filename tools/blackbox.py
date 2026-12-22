#!/usr/bin/env python3
"""Black-box recorder for "the car dies after a few minutes" problems (Raspberry Pi 5 + PiCar-X).

Symptom it was written for: after 2-5 minutes of driving the app loses the connection and the
wheels keep turning. The Robot HAT's microcontroller keeps generating the last motor PWM on its
own, so ANY failure of the Pi side looks the same from the outside:

  brownout     battery sags under motor load, the Pi 5 resets (Wi-Fi gone, HAT keeps driving)
  overheating  the fan-less Pi passes 85 C and throttles hard
  crash        PiCar OS dies (systemd restarts it after 3 s)
  hang         PiCar OS stops responding (e.g. a stuck I2C bus), the control loop freezes
  wifi         the car is fine but the phone can't reach it

This process runs separately from PiCar OS and writes one line per second to disk with fsync,
so the last seconds before a failure survive a hang, a crash and even a power loss / reboot.
`analyze` then reads the end of the log(s) and says which of the above it was.

    python3 tools/blackbox.py record            # leave running (or install the service, see below)
    python3 tools/blackbox.py analyze           # after the failure (after a reboot, too)

Run it as a service so it starts at boot and survives everything:
    sudo cp tools/picar-blackbox.service /etc/systemd/system/ && sudo systemctl enable --now picar-blackbox
Also make the system journal persistent, so kernel messages from before a reboot are kept:
    sudo mkdir -p /var/log/journal && sudo systemctl restart systemd-journald
Standard library only.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "blackbox"
STATE_URL = "http://127.0.0.1:{port}/api/state"
KERNEL_PAT = re.compile(r"under-?voltage|voltage|brcmfmac|wlan0|i2c|oom|out of memory|throttl|thermal|"
                        r"reset|watchdog|hung task|blocked for more than|segfault|killed process", re.I)
APP_PAT = re.compile(r"ERROR|CRITICAL|Traceback|Exception|Error:|WARNING|Hardware error|killed|Main process exited", re.I)
KEEP_LOGS = 30          # newest log files kept; older ones are deleted at start and on rotation
MAX_LOG_BYTES = 20 * 1024 * 1024   # start a new file past this (~10 h at 1 Hz): bounds the total at ~600 MB
FOLLOW_RETRY_S = 5.0    # restart a journalctl follower that exited (journald restart, rotation)
THROTTLE_BITS = {0: "UNDERVOLTAGE_NOW", 1: "FREQ_CAPPED_NOW", 2: "THROTTLED_NOW", 3: "TEMP_LIMIT_NOW",
                 16: "undervoltage_since_boot", 17: "freq_capped_since_boot", 18: "throttled_since_boot",
                 19: "temp_limit_since_boot"}


# ------------------------------------------------------------------ probes (each must be fast and never raise)
def run(cmd: list[str], timeout: float = 1.0) -> str:
    if not shutil.which(cmd[0]):
        return ""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def read(path: str) -> str:
    try:
        return Path(path).read_text(encoding="ascii", errors="replace")
    except OSError:
        return ""


def boot_id() -> str:
    return read("/proc/sys/kernel/random/boot_id").strip()[:8] or "noboot"


def pi_health() -> dict:
    out: dict = {}
    t = read("/sys/class/thermal/thermal_zone0/temp").strip()
    out["temp_c"] = round(int(t) / 1000, 1) if t.isdigit() else None
    m = re.search(r"0x([0-9a-fA-F]+)", run(["vcgencmd", "get_throttled"]))
    if m:
        bits = int(m.group(1), 16)
        out["throttled"] = hex(bits)
        out["throttle_flags"] = [name for b, name in THROTTLE_BITS.items() if bits >> b & 1]
    m = re.search(r"EXT5V_V volt\(\d+\)=([\d.]+)V", run(["vcgencmd", "pmic_read_adc", "EXT5V_V"]))
    out["pi_5v"] = round(float(m.group(1)), 3) if m else None          # Pi 5 input rail: <4.8 V is trouble
    m = re.search(r"=(\d+)", run(["vcgencmd", "measure_clock", "arm"]))
    out["arm_mhz"] = round(int(m.group(1)) / 1e6) if m else None
    la = read("/proc/loadavg").split()
    try:
        out["load1"] = float(la[0]) if la else None
    except ValueError:
        out["load1"] = None
    mem = dict(re.findall(r"(\w+):\s+(\d+)", read("/proc/meminfo")))
    out["mem_avail_mb"] = int(mem["MemAvailable"]) // 1024 if "MemAvailable" in mem else None
    up = read("/proc/uptime").split()
    try:
        out["uptime_s"] = round(float(up[0])) if up else None
    except ValueError:
        out["uptime_s"] = None
    return out


def wifi() -> dict:
    out: dict = {}
    for line in read("/proc/net/wireless").splitlines()[2:]:
        f = line.split()
        if len(f) > 3 and f[0].startswith("wlan"):
            try:
                out["wifi_link"] = float(f[2].rstrip("."))
                out["wifi_dbm"] = float(f[3].rstrip("."))
            except ValueError:
                pass
    link = run(["iw", "dev", "wlan0", "link"])
    out["wifi_connected"] = "Connected to" in link if link else None
    m = re.search(r"tx bitrate:\s*([\d.]+)", link)
    out["wifi_mbps"] = float(m.group(1)) if m else None
    return out


def gateway_ip() -> str | None:
    for line in read("/proc/net/route").splitlines()[1:]:
        f = line.split()
        if len(f) > 2 and f[1] == "00000000":
            h = f[2]
            try:
                return ".".join(str(int(h[i:i + 2], 16)) for i in (6, 4, 2, 0))
            except ValueError:
                return None
    return None


def ping(ip: str | None) -> float | None:
    if not ip:
        return None
    m = re.search(r"time=([\d.]+)", run(["ping", "-c", "1", "-W", "1", ip], timeout=1.5))
    return float(m.group(1)) if m else None


def service() -> dict:
    txt = run(["systemctl", "show", "picar-os", "-p", "ActiveState,SubState,MainPID,NRestarts"])
    d = dict(line.split("=", 1) for line in txt.splitlines() if "=" in line)
    return {"svc": f"{d.get('ActiveState', '?')}/{d.get('SubState', '?')}" if d else None,
            "svc_pid": int(d["MainPID"]) if d.get("MainPID", "").isdigit() else None,
            "svc_restarts": int(d["NRestarts"]) if d.get("NRestarts", "").isdigit() else None}


def app_state(port: int) -> dict:
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(STATE_URL.format(port=port), timeout=1.5) as r:
            st = json.loads(r.read().decode("utf-8", "replace"))
    except Exception as exc:  # noqa: BLE001
        return {"app_ok": False, "app_err": type(exc).__name__}
    if not isinstance(st, dict):
        return {"app_ok": False, "app_err": "bad state"}
    tel = st.get("telemetry", st)
    tel = tel if isinstance(tel, dict) else {}
    power = tel.get("power") if isinstance(tel.get("power"), dict) else {}
    iv = tel.get("intervention")
    return {"app_ok": True, "app_ms": round((time.monotonic() - t0) * 1000),
            "loop_hz": tel.get("loop_hz"), "mode": tel.get("mode"), "speed": tel.get("speed"),
            "steer": tel.get("steer"), "estop": tel.get("estop"), "batt_v": tel.get("battery"),
            "batt_measured": power.get("measured"), "batt_soc": tel.get("battery_soc"),
            "charging": power.get("charging"), "sonar_ok": tel.get("sonar_ok"), "speaking": st.get("speaking"),
            "intervention": iv.get("reason") if isinstance(iv, dict) else None}


# ------------------------------------------------------------------ recorder
class Recorder:
    def __init__(self, out_dir: Path, port: int, quiet: bool, keep: int = KEEP_LOGS,
                 max_bytes: int = MAX_LOG_BYTES) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        self.out_dir, self.keep, self.max_bytes = out_dir, keep, max_bytes
        self.boot = boot_id()
        self.f = None
        self._open_new()
        self.port, self.quiet = port, quiet
        self.lock = threading.Lock()
        self.gw = gateway_ip()
        self.write_errors = 0

    def _open_new(self) -> None:
        """Start a new log file. Before: delete all but the keep-1 newest, so the SD card cannot fill up
        (prune only at start was not enough: the service runs for days and one file grew without limit)."""
        prune(self.out_dir, self.keep - 1)
        name = f"{time.strftime('%Y%m%d-%H%M%S')}-boot{self.boot}"
        path, n = self.out_dir / f"{name}.jsonl", 1
        while path.exists():                    # a rotation within the same second
            n += 1
            path = self.out_dir / f"{name}-{n}.jsonl"
        old, self.path = self.f, path
        self.f = open(self.path, "a", encoding="utf-8")
        if old is not None:
            try:
                old.close()
            except OSError:
                pass

    def write(self, rec: dict, sync: bool = True) -> None:
        """sync=False (journal lines) only flushes: the next 1 Hz sample's fsync persists them too, so a
        burst of app log lines cannot turn into a burst of SD-card fsyncs."""
        line = json.dumps(rec, separators=(",", ":"), default=str)
        with self.lock:
            try:
                if self.f.tell() >= self.max_bytes:
                    self._open_new()
                self.f.write(line + "\n")
                self.f.flush()
                if sync:
                    os.fsync(self.f.fileno())  # survives a power cut / reset right after this line
            except (OSError, ValueError) as exc:   # disk full / SD error: keep running, try again next second
                self.write_errors += 1
                if self.write_errors in (1, 10, 100) or self.write_errors % 1000 == 0:
                    print(f"blackbox: write failed ({self.write_errors}x): {exc}", file=sys.stderr, flush=True)

    def follow(self, kind: str, cmd: list[str], pattern: re.Pattern) -> None:
        """Copy interesting lines from a journal stream (kernel or PiCar OS) into the log."""
        if not shutil.which(cmd[0]):
            return
        while True:                             # journalctl can exit (journald restarted): follow again
            try:
                p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                                     errors="replace")
            except OSError:
                return
            for line in p.stdout:
                if pattern.search(line):
                    self.write({"t": round(time.time(), 2), "boot": self.boot, "kind": kind,
                                "line": line.strip()[:400]}, sync=False)
            p.wait()
            time.sleep(FOLLOW_RETRY_S)

    def loop(self) -> None:
        threading.Thread(target=self.follow, args=("kernel", ["journalctl", "-k", "-f", "-n", "0", "-o", "short-iso"],
                                                   KERNEL_PAT), daemon=True).start()
        threading.Thread(target=self.follow, args=("app", ["journalctl", "-u", "picar-os", "-f", "-n", "0",
                                                           "-o", "short-iso"], APP_PAT), daemon=True).start()
        self.write({"t": round(time.time(), 2), "boot": self.boot, "kind": "start", "file": self.path.name})
        n = 0
        while True:
            t0 = time.monotonic()
            rec = {"t": round(time.time(), 2), "boot": self.boot, "kind": "s"}
            probes = [pi_health, service, lambda: app_state(self.port)]
            if n % 3 == 0:
                probes += [wifi, lambda: {"gw_ms": ping(self.gw)}]
            for probe in probes:
                try:
                    rec.update(probe())
                except Exception as exc:  # noqa: BLE001 - one odd probe must not stop the recorder
                    rec.setdefault("probe_errors", []).append(f"{getattr(probe, '__name__', 'probe')}: "
                                                              f"{type(exc).__name__}")
            self.write(rec)
            if not self.quiet and n % 5 == 0:
                print(fmt(rec), flush=True)
            n += 1
            time.sleep(max(0.0, 1.0 - (time.monotonic() - t0)))


def fmt(r: dict) -> str:
    return (f"{time.strftime('%H:%M:%S', time.localtime(r['t']))}  temp {r.get('temp_c')}C  "
            f"5V {r.get('pi_5v')}  batt {r.get('batt_measured') or r.get('batt_v')}V  "
            f"flags {','.join(r.get('throttle_flags') or []) or '-'}  app {'ok' if r.get('app_ok') else 'DOWN'} "
            f"{r.get('loop_hz')}Hz  speed {r.get('speed')}  wifi {r.get('wifi_dbm')}dBm gw {r.get('gw_ms')}ms  "
            f"svc {r.get('svc')} restarts {r.get('svc_restarts')}")


def prune(out_dir: Path, keep: int) -> list[Path]:
    """Delete all but the `keep` newest *.jsonl logs (names start with a timestamp). Returns the removed."""
    files = sorted(out_dir.glob("*.jsonl"))
    old = files[:-keep] if keep > 0 else files
    removed = []
    for f in old:
        try:
            f.unlink()
            removed.append(f)
        except OSError:
            pass
    return removed


# ------------------------------------------------------------------ analyzer
def load(files: list[Path]) -> list[dict]:
    recs = []
    for f in files:
        try:
            text = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for line in text.splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue                        # a torn last line from a power cut
            # a torn line can still parse (e.g. just a number); keep only well-formed records
            if isinstance(r, dict) and isinstance(r.get("t"), (int, float)) and not isinstance(r["t"], bool):
                recs.append(r)
    return sorted(recs, key=lambda r: r["t"])


def analyze(recs: list[dict], window_s: float = 60.0) -> dict:
    """Find the failure and classify it from what the last seconds before it looked like."""
    samples = [r for r in recs if r.get("kind") == "s"]
    if len(samples) < 5:
        return {"verdict": "not enough data", "evidence": ["record at least a few seconds first"]}
    failure, kind = None, None
    for prev, cur in zip(samples, samples[1:]):
        if cur.get("boot") != prev.get("boot"):
            failure, kind = prev, "reboot"
            break
        if cur["t"] - prev["t"] > 10:
            failure, kind = prev, "gap"
            break
        if prev.get("app_ok") and not cur.get("app_ok"):
            failure, kind = prev, "app_down"
            break
        if (cur.get("svc_restarts") or 0) > (prev.get("svc_restarts") or 0):
            failure, kind = prev, "app_restart"
            break
    last = samples[-1]
    if failure is None:
        failure, kind = last, "none"
    t_fail = failure["t"]
    before = [r for r in samples if t_fail - window_s <= r["t"] <= t_fail]
    lines = [r for r in recs if r.get("kind") in ("kernel", "app") and isinstance(r.get("line"), str)
             and t_fail - window_s <= r["t"] <= t_fail + 15]

    def vals(key):
        return [r[key] for r in before if isinstance(r.get(key), (int, float))]

    temps, five, batt = vals("temp_c"), vals("pi_5v"), vals("batt_measured") or vals("batt_v")
    flags = set(str(f) for r in before for f in (r.get("throttle_flags") or []))
    hz = vals("loop_hz")
    dbm = vals("wifi_dbm")
    ev: list[str] = []
    verdicts: list[str] = []

    if temps:
        ev.append(f"CPU temperature in the last {window_s:.0f} s: max {max(temps)} C (last {temps[-1]} C)")
    if five:
        ev.append(f"Pi 5 V input rail: min {min(five)} V (last {five[-1]} V)")
    if batt:
        ev.append(f"Battery: min {min(batt)} V, max {max(batt)} V (last {batt[-1]} V)")
    if flags:
        ev.append("Firmware flags: " + ", ".join(sorted(flags)))
    if hz:
        ev.append(f"Control loop: min {min(hz)} Hz (normal ~20)")
    if dbm:
        ev.append(f"Wi-Fi signal: min {min(dbm)} dBm (last {dbm[-1]} dBm)")
    ev += [f"{r['kind']} log: {r['line']}" for r in lines[-12:]]

    undervolt = any("UNDERVOLTAGE" in f.upper() for f in flags) or (five and min(five) < 4.75) or \
        any(re.search(r"under-?voltage", r["line"], re.I) for r in lines)
    hot = (temps and max(temps) >= 85) or any("TEMP_LIMIT" in f.upper() or "THROTTLED" in f.upper() for f in flags)

    if kind == "none":
        verdicts.append("No failure in this log yet. Leave the recorder running and reproduce the problem.")
    elif kind in ("reboot", "gap"):
        verdicts.append("The Raspberry Pi itself stopped (log gap" + (" and a new boot" if kind == "reboot" else "")
                        + ") - power loss or reset, not a software crash.")
        if undervolt:
            verdicts.append("BROWNOUT: undervoltage before the reset. The battery/HAT 5 V supply sagged under load "
                            "(low or weak cells, motors starting, fan-less Pi at full CPU). Charge or replace the "
                            "18650 cells, check the battery connector, and lower max speed / acceleration.")
        elif batt and min(batt) < 6.8:
            verdicts.append("Battery was very low before the reset (< 6.8 V under load): likely brownout.")
        elif hot:
            verdicts.append("The Pi was at its thermal limit before the reset: fit the active cooler.")
        else:
            verdicts.append("No undervoltage or heat recorded before it - check the battery wiring/switch and the "
                            "HAT connection for an intermittent contact (vibration while driving).")
    elif kind == "app_restart":
        verdicts.append("PiCar OS CRASHED and systemd restarted it. The motors ran on while it was down. "
                        "See the app log lines below for the error.")
    elif kind == "app_down":
        svc_after = next((r for r in samples if r["t"] > t_fail), {})
        if str(svc_after.get("svc") or "").startswith("active") and svc_after.get("svc_pid") == failure.get("svc_pid"):
            verdicts.append("PiCar OS HUNG: the process is still running but stopped answering (a stuck I2C bus or "
                            "a deadlock). Check the kernel log for i2c errors below.")
        else:
            verdicts.append("PiCar OS stopped (process exited). See the app log lines below.")
    if kind != "none" and hot and not any("thermal" in v.lower() for v in verdicts):
        verdicts.append("Also: the Pi was at its thermal limit (>= 85 C / throttled). Fit the active cooler.")
    if kind in ("none", "app_down") and dbm and min(dbm) < -75:
        verdicts.append("Wi-Fi signal was weak (< -75 dBm): the phone may lose the car even when it runs fine.")
    return {"failure": kind, "at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t_fail)),
            "verdict": " ".join(verdicts), "evidence": ev,
            "last_seconds": [fmt(r) for r in before[-8:]]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record", help="log once per second until stopped")
    r.add_argument("--out", type=Path, default=OUT_DIR)
    r.add_argument("--port", type=int, default=int(os.environ.get("PICAR_OS_PORT", 8080)))
    r.add_argument("--quiet", action="store_true")
    a = sub.add_parser("analyze", help="classify the last failure")
    a.add_argument("--dir", type=Path, default=OUT_DIR)
    a.add_argument("--files", type=int, default=3, help="how many of the newest logs to read (spans reboots)")
    a.add_argument("--window", type=float, default=60.0, help="seconds before the failure to examine")
    args = ap.parse_args()
    if args.cmd == "record":
        rec = Recorder(args.out, args.port, args.quiet)
        print(f"recording to {rec.path} (Ctrl+C to stop)", flush=True)
        try:
            rec.loop()
        except KeyboardInterrupt:
            pass
    else:
        files = sorted(args.dir.glob("*.jsonl"))[-args.files:]
        if not files:
            sys.exit(f"no logs in {args.dir} - run 'record' first")
        res = analyze(load(files), args.window)
        print(f"Failure: {res.get('failure')} at {res.get('at')}\n")
        print("VERDICT: " + res["verdict"] + "\n")
        print("Evidence:")
        for e in res["evidence"]:
            print("  - " + e)
        if res.get("last_seconds"):
            print("\nLast seconds before the failure:")
            for line in res["last_seconds"]:
                print("  " + line)


if __name__ == "__main__":
    main()
