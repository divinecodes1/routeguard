"""GPS: position sources, geodesy helpers, saved places and waypoint missions.

Sources (``settings.gps_source``):
  phone   the browser's Geolocation API on the phone (needs the HTTPS address).
          If the phone rides on the car, its compass becomes the car's heading.
  serial  a USB/UART GPS module speaking NMEA 0183 (e.g. u-blox NEO-6M/M8N).
  sim     a simulated fix that integrates the commanded motion (bicycle model),
          for testing missions on the desk.
  auto    the GPS module while it has a fix; until then (indoors, cold start) the phone's
          shared position, if any.
"""
from __future__ import annotations

import collections
import glob
import json
import logging
import math
import os
import re
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .gpsheading import GpsHeading

log = logging.getLogger(__name__)
EARTH_R = 6371008.8  # m


# ------------------------------------------------------------------ geodesy
def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in metres."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_R * math.asin(min(1.0, math.sqrt(a)))


def bearing(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Initial bearing from point 1 to point 2, degrees clockwise from north."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    x = math.sin(dl) * math.cos(p2)
    y = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(x, y)) + 360) % 360


def wrap180(deg: float) -> float:
    return (deg + 180) % 360 - 180


def check_coords(lat, lon) -> tuple[float, float]:
    """Validate a latitude/longitude pair; returns them as floats or raises ValueError."""
    try:
        lat, lon = float(lat), float(lon)
    except (TypeError, ValueError):
        raise ValueError("invalid coordinates") from None
    if not (math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError("invalid coordinates")
    return lat, lon


def _opt_float(value, lo: float = -math.inf, hi: float = math.inf) -> float | None:
    """Optional numeric input (e.g. from the phone) -> finite float within [lo, hi], else None."""
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) and lo <= out <= hi else None


def destination(lat: float, lon: float, brg: float, dist: float) -> tuple[float, float]:
    """Point reached travelling ``dist`` metres on bearing ``brg`` (degrees)."""
    d, b = dist / EARTH_R, math.radians(brg)
    p1, l1 = math.radians(lat), math.radians(lon)
    p2 = math.asin(math.sin(p1) * math.cos(d) + math.cos(p1) * math.sin(d) * math.cos(b))
    l2 = l1 + math.atan2(math.sin(b) * math.sin(d) * math.cos(p1), math.cos(d) - math.sin(p1) * math.sin(p2))
    return math.degrees(p2), (math.degrees(l2) + 540) % 360 - 180


# ------------------------------------------------------------------ NMEA
def _nmea_coord(value: str, hemi: str, limit: float = 180.0) -> float | None:
    """ddmm.mmmm / dddmm.mmmm + hemisphere -> signed degrees; ValueError on anything malformed.

    A garbled sentence can still pass the 8-bit XOR checksum, so the fields are checked strictly:
    a valid hemisphere letter, 0 <= minutes < 60 and a finite result within +-limit degrees."""
    if not value:
        return None
    if hemi not in ("N", "S", "E", "W"):
        raise ValueError(f"bad hemisphere {hemi!r}")
    dot = value.index(".") if "." in value else len(value)
    if dot < 3:
        raise ValueError(f"bad coordinate {value!r}")
    deg = float(value[:dot - 2])
    minutes = float(value[dot - 2:])
    if not (math.isfinite(deg) and math.isfinite(minutes)) or deg < 0 or not 0 <= minutes < 60:
        raise ValueError(f"bad coordinate {value!r}")
    out = deg + minutes / 60
    if out > limit:
        raise ValueError(f"coordinate {value!r} out of range")
    return -out if hemi in ("S", "W") else out


def _finite(value: str) -> float:
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"not a finite number: {value!r}")
    return out


def nmea_sentence(body: str) -> bytes:
    """``body`` (between "$" and "*") as a complete NMEA sentence with checksum, ready to send."""
    cs = 0
    for ch in body:
        cs ^= ord(ch)
    return f"${body}*{cs:02X}\r\n".encode("ascii")


# Which satellite systems the module tracks. Seeed's Grove-GPS ships with one of two chips, each
# ignoring the other's commands, so both are sent:
#   Air530Z (CASIC AT6558R): $PCAS04,<mode>, 3 = GPS+BeiDou (default), 7 = GPS+BeiDou+GLONASS.
#            It has no Galileo receiver. The manual promises only two systems at once, but mode 7 was
#            verified on the car (GL satellites reported next to GP and BD).
#   Air530 (Goke GK9501): $PGKC115,<GPS>,<GLONASS>,<BeiDou>,<Galileo>, default 1,0,1,0.
# Neither manual documents a save command, so the choice is sent again on every connect.
GNSS_ALL = ("PCAS04,7", "PGKC115,1,1,1,1")
GNSS_DEFAULT = ("PCAS04,3", "PGKC115,1,0,1,0")


def parse_nmea(line: str) -> dict | None:
    """Parse RMC/GGA sentences into a partial fix dict (checksum verified).

    GSV (satellites in view) gives ``{"talker": "GP", "in_view": n}`` - no "valid" key.
    Estimated (dead-reckoning), manual and simulated fixes count as no fix."""
    line = line.strip()
    if not line.startswith("$") or "*" not in line:
        return None
    body, _, checksum = line[1:].partition("*")
    calc = 0
    for ch in body:
        calc ^= ord(ch)
    cs = checksum[:2]
    # exactly two hex digits: int() alone would also take "+5", " 5" or a lone "5" from a garbled line
    if len(cs) != 2 or any(c not in "0123456789abcdefABCDEF" for c in cs) or int(cs, 16) != calc:
        return None
    f = body.split(",")
    kind = f[0][2:]
    try:
        if kind == "RMC" and len(f) > 8:
            # NMEA 2.3+ mode field: N none, E estimated, M manual, S simulator
            if f[2] != "A" or (len(f) > 12 and f[12][:1] in ("N", "E", "M", "S")):
                return {"valid": False}
            out = {"valid": True, "lat": _nmea_coord(f[3], f[4], 90.0), "lon": _nmea_coord(f[5], f[6])}
            if (out["lat"] is None) != (out["lon"] is None):
                return None                        # half a position is no position
            if f[7]:
                out["speed"] = abs(_finite(f[7])) * 0.514444  # knots -> m/s
            if f[8]:
                out["course"] = _finite(f[8]) % 360
            return out
        if kind == "GGA" and len(f) > 9:
            if f[6] in ("", "0", "6", "7", "8"):       # none, estimated, manual, simulator
                return {"valid": False, "sats": int(f[7] or 0)}
            out = {"valid": True, "lat": _nmea_coord(f[2], f[3], 90.0), "lon": _nmea_coord(f[4], f[5])}
            if (out["lat"] is None) != (out["lon"] is None):
                return None
            if f[8]:
                out["accuracy"] = abs(_finite(f[8])) * 5.0  # HDOP x ~5 m UERE (rough)
            if f[9]:
                out["alt"] = _finite(f[9])
            out["sats"] = int(f[7] or 0)
            return out
        if kind == "GSV" and len(f) > 3:
            n = int(f[3] or 0)
            if not 0 <= n <= 99:
                return None
            return {"talker": f[0][:2], "in_view": n}
    except (ValueError, IndexError):
        return None
    return None


# ------------------------------------------------------------------ service
@dataclass
class Fix:
    lat: float
    lon: float
    accuracy: float | None = None   # m (1-sigma-ish)
    alt: float | None = None
    speed: float | None = None      # m/s
    course: float | None = None     # deg, direction of travel
    source: str = "phone"
    t: float = 0.0                  # time.monotonic()


class GpsService:
    STALE_S = 5.0

    def __init__(self, store, simulate: bool = False) -> None:
        self.store = store
        self.simulate = simulate
        self.lock = threading.Lock()
        self.fix: Fix | None = None
        self.compass: tuple[float, float] | None = None   # (deg, t)
        self.track: collections.deque[list[float]] = collections.deque(maxlen=600)
        self.serial_port: str | None = None
        self.serial_status = "not connected"
        self.sats_used: int | None = None
        self._in_view: dict[str, tuple[int, float]] = {}   # talker -> (satellites in view, t)
        self._port_errors: dict[str, str] = {}
        self._systems_applied: bool | None = None   # gps_all_systems value last sent to the module
        self._running = False
        self._wake = threading.Event()          # cuts the wait between port scans short (search())
        self._sim_heading = 0.0
        self.track_heading = GpsHeading()     # heading learned from GPS + commanded motion

    # ------------------------------------------------------------- lifecycle
    @property
    def source(self) -> str:
        src = self.store.s.gps_source
        if self.simulate and src == "auto":
            return "sim"
        if src == "auto":
            if not self.serial_port:
                return "phone"
            f = self.current()
            return "phone" if f is not None and f.source == "phone" else "serial"
        return src

    def _accepts(self, kind: str) -> bool:
        """Whether a fix from `kind` ("serial"/"phone") may be used. In auto mode both may: a module
        without a fix must not hide the phone's position, which left the map empty indoors."""
        if self.store.s.gps_source == "auto" and not self.simulate:
            return kind in ("serial", "phone")
        return self.source == kind

    def start(self) -> None:
        self._running = True
        threading.Thread(target=self._serial_loop, name="gps-serial", daemon=True).start()

    def stop(self) -> None:
        self._running = False
        self._wake.set()

    def _pause(self, seconds: float) -> None:
        """Wait between port scans; search() cuts it short. Short time.sleep() steps rather than
        Event.wait(), so stop() and the tests' fake clocks still pace the loop."""
        end = time.monotonic() + seconds
        while self._running and not self._wake.is_set() and time.monotonic() < end:
            time.sleep(0.1)
        self._wake.clear()

    def search(self) -> None:
        """Look for the GPS module now instead of after the pause between scans (the app's
        "Search GPS" button). A module that is already found and tracking satellites is left alone:
        only time under open sky gets it a fix."""
        self._wake.set()

    # The Robot HAT's 4-pin UART port is wired to GPIO14/15. On a Pi 5 that is
    # /dev/ttyAMA0 (exists once config.txt has dtparam=uart0=on); /dev/serial0
    # there points at the 3-pin debug connector (ttyAMA10) instead.
    HAT_UART = "/dev/ttyAMA0"

    def _candidate_ports(self) -> list[str]:
        ports = sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*"))
        if os.path.exists(self.HAT_UART):
            ports.append(self.HAT_UART)
        if self.store.s.gps_source == "serial":
            ports.append("/dev/serial0")
        seen, out = set(), []
        for p in ports:  # serial0 may be a symlink to a port already listed
            real = os.path.realpath(p)
            if real not in seen:
                seen.add(real)
                out.append(p)
        return out

    def _serial_loop(self) -> None:
        try:
            import serial  # pyserial
        except ImportError:
            self.serial_status = "pyserial not installed"
            return
        while self._running:
            src = self.store.s.gps_source
            # --simulate with "auto" drives the simulated GPS (see source): don't open the serial ports,
            # which the car's own PiCar OS service may be reading at the same time
            if src not in ("auto", "serial") or (self.simulate and src == "auto"):
                self._pause(2)
                continue
            for port in self._candidate_ports():
                for baud in (9600, 38400, 115200):
                    try:
                        with serial.Serial(port, baud, timeout=1.5) as ser:
                            got_nmea = False
                            deadline = time.monotonic() + 3
                            self._systems_applied = None
                            while self._running and (got_nmea or time.monotonic() < deadline):
                                raw = ser.readline().decode("ascii", "ignore")
                                if raw.startswith("$PGKC001,115,"):     # Air530 (Goke) answer to PGKC115
                                    log.info("GPS module: satellite systems %s", "set" if raw[13:14] == "3"
                                             else f"refused ({raw.strip()})")
                                data = parse_nmea(raw)
                                if data is None:
                                    if got_nmea and not raw:
                                        break  # port went quiet
                                    continue
                                if not got_nmea:
                                    got_nmea = True
                                    self.serial_port = port
                                    self._port_errors.pop(port, None)
                                    log.info("GPS module found on %s @ %d baud", port, baud)
                                self._note_nmea(port, baud, data)
                                if self._systems_applied != bool(self.store.s.gps_all_systems):
                                    self._configure_systems(ser)
                    except Exception as exc:  # noqa: BLE001 - port busy/unplugged/no permission
                        msg = f"{type(exc).__name__}: {exc}"
                        if self._port_errors.get(port) != msg:   # log each new problem once
                            self._port_errors[port] = msg
                            log.warning("GPS port %s @ %d: %s", port, baud, msg)
                    if self.serial_port == port:
                        break
            self.serial_port = None
            self.serial_status = "not connected"
            self.sats_used = None
            self._in_view.clear()
            self._pause(3)

    def _configure_systems(self, ser) -> None:
        """Tell the module which satellite systems to track (setting gps_all_systems).
        More systems = more satellites in view: a faster, steadier fix between buildings."""
        want = bool(self.store.s.gps_all_systems)
        try:
            for body in GNSS_ALL if want else GNSS_DEFAULT:
                ser.write(nmea_sentence(body))
        except Exception as exc:  # noqa: BLE001 - a write failure must not drop a working port
            log.warning("GPS module: could not set satellite systems: %s", exc)
        else:
            log.info("GPS module: asked to track %s", "GPS, BeiDou, GLONASS (and Galileo on an Air530)"
                     if want else "GPS and BeiDou (module default)")
        self._systems_applied = want      # also after a failure: don't retry on every line

    def _note_nmea(self, port: str, baud: int, data: dict) -> None:
        if "in_view" in data:                      # GSV: satellites in view, per constellation
            self._in_view[data["talker"]] = (data["in_view"], time.monotonic())
            return
        if "sats" in data:
            self.sats_used = data["sats"]
        if data.get("valid"):
            self.serial_status = f"{port} @ {baud}"
            if data.get("lat") is not None:
                self._merge_serial(data)
        else:
            view = self.sats_in_view()
            seen = f"{view} in view, {self.sats_used or 0} used" if view is not None else "none seen yet"
            self.serial_status = f"{port}: searching for satellites ({seen})"

    SYSTEMS = {"GP": "GPS", "BD": "BeiDou", "GB": "BeiDou", "GL": "GLONASS", "GA": "Galileo",
               "GQ": "QZSS", "QZ": "QZSS", "GI": "NavIC"}

    def sats_by_system(self) -> dict[str, int]:
        """Satellites in view per constellation (GSV talker), e.g. {"GPS": 7, "BeiDou": 4}."""
        now = time.monotonic()
        out: dict[str, int] = {}
        for talker, (n, t) in list(self._in_view.items()):
            if now - t < 5.0:
                name = self.SYSTEMS.get(talker, talker)
                out[name] = out.get(name, 0) + n
        return out

    def sats_in_view(self) -> int | None:
        now = time.monotonic()
        recent = [n for n, t in list(self._in_view.values()) if now - t < 5.0]
        return sum(recent) if recent else None

    def _merge_serial(self, d: dict) -> None:
        if not self._accepts("serial"):       # a module fix always wins over the phone's
            return
        with self.lock:
            prev = self.fix if self.fix and self.fix.source == "serial" else None
            if prev and time.monotonic() - prev.t > 2.0:
                prev = None    # don't carry speed/course/accuracy over from before an outage
            fix = Fix(d["lat"], d["lon"], d.get("accuracy", prev.accuracy if prev else None),
                      d.get("alt", prev.alt if prev else None),
                      d.get("speed", prev.speed if prev else None),
                      d.get("course", prev.course if prev else None), "serial", time.monotonic())
            self._set_fix(fix)

    # --------------------------------------------------------------- inputs
    def update_from_phone(self, lat: float, lon: float, accuracy: float | None = None,
                          alt: float | None = None, speed: float | None = None,
                          course: float | None = None) -> bool:
        if not self._accepts("phone"):
            return False
        lat, lon = check_coords(lat, lon)
        # the browser sends whatever it likes (null, strings, NaN): only finite numbers reach the
        # 20 Hz control loop, anything else becomes None ("unknown")
        course = _opt_float(course)
        fix = Fix(lat, lon, _opt_float(accuracy, 0.0), _opt_float(alt), _opt_float(speed, 0.0),
                  course % 360 if course is not None else None, "phone", time.monotonic())
        with self.lock:
            cur = self.current()
            if cur is not None and cur.source == "serial":    # auto: the module has a fix, keep it
                return False
            self._set_fix(fix)
        return True

    def update_compass(self, heading: float) -> bool:
        """Phone compass heading in degrees; non-numeric / NaN / inf input is ignored (returns False)
        so it can never reach the navigation controller."""
        heading = _opt_float(heading)
        if heading is None:
            return False
        self.compass = ((heading + self.store.s.heading_offset) % 360, time.monotonic())
        return True

    def sim_step(self, speed_pct: float, steer_deg: float, dt: float) -> None:
        """Integrate commanded motion with a kinematic bicycle model."""
        if self.source != "sim":
            return
        with self.lock:
            if self.fix is None or self.fix.source != "sim":
                self.fix = Fix(self.store.s.sim_lat, self.store.s.sim_lon, 3.0, source="sim", t=time.monotonic())
            v = speed_pct / 100 * 0.45            # PiCar-X tops out around 0.45 m/s
            wheelbase = 0.095                     # m
            self._sim_heading = (self._sim_heading
                                 + math.degrees(v / wheelbase * math.tan(math.radians(steer_deg))) * dt) % 360
            lat, lon = destination(self.fix.lat, self.fix.lon, self._sim_heading, v * dt)
            self._set_fix(Fix(lat, lon, 3.0, None, abs(v), self._sim_heading if abs(v) > 0.01 else self.fix.course,
                              "sim", time.monotonic()))
            self.compass = (self._sim_heading, time.monotonic())

    def motion_step(self, speed_pct: float, steer_deg: float, dt: float) -> None:
        """Called every control tick with the command sent to the motors."""
        self.sim_step(speed_pct, steer_deg, dt)
        self.track_heading.step(speed_pct, steer_deg, dt)
        f = self.current()
        if f is not None:
            self.track_heading.add_fix(f.lat, f.lon, f.t)

    def _set_fix(self, fix: Fix) -> None:
        if self.fix is not None and self.fix.source != fix.source:
            # phone and module positions disagree by metres: mixing them would fake a turn
            self.track_heading.reset()
        if not self.track or haversine(self.track[-1][0], self.track[-1][1], fix.lat, fix.lon) > 1.0:
            self.track.append([round(fix.lat, 7), round(fix.lon, 7)])
        self.fix = fix

    # --------------------------------------------------------------- outputs
    def current(self) -> Fix | None:
        f = self.fix
        if f is None or time.monotonic() - f.t > self.STALE_S:
            return None
        return f

    def heading(self) -> tuple[float | None, str]:
        """Best estimate of the car's heading and where it came from."""
        now = time.monotonic()
        if self.compass and now - self.compass[1] < 2.0 and (self.store.s.phone_mounted or self.source == "sim"):
            return self.compass[0], "compass"
        track = self.track_heading.heading()
        if track is not None:
            return track[0], "gps-track"
        f = self.current()
        if f and f.course is not None and (f.speed or 0) > 0.25:
            return f.course, "gps-course"
        return None, "none"

    def status(self) -> dict:
        f = self.current()
        hdg, hsrc = self.heading()
        out = {"source": self.source, "fix": f is not None, "serial": self.serial_status,
               "heading": round(hdg, 1) if hdg is not None else None, "heading_source": hsrc,
               "heading_learn": self.track_heading.status()}
        if self.sats_used is not None:
            out["sats"] = self.sats_used
        view = self.sats_in_view()
        if view is not None:
            out["sats_in_view"] = view
            out["sats_by_system"] = self.sats_by_system()
        if f:
            d = asdict(f)
            d["age"] = round(time.monotonic() - f.t, 1)
            d.pop("t")
            out.update({k: (round(v, 7) if isinstance(v, float) else v) for k, v in d.items()})
        return out


# ------------------------------------------------------------------ places & missions
class Places:
    """Named locations ("home", "garage"...) persisted to disk."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.lock = threading.Lock()
        self.items: dict[str, dict] = {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            data = {}
        except (OSError, ValueError) as exc:     # corrupt (power cut), unreadable, bad encoding
            log.warning("saved places %s unreadable (%s); starting empty", self.path, exc)
            data = {}
        if isinstance(data, dict):
            for key, v in data.items():
                try:
                    lat, lon = check_coords(v["lat"], v["lon"])
                except (TypeError, KeyError, ValueError):
                    continue                     # skip entries that would crash navigation later
                self.items[str(key)] = {"name": str(v.get("name") or key), "lat": lat, "lon": lon}

    def _save(self) -> None:
        """Atomic write (temp file + fsync + rename): a power cut leaves the old or the new file."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(json.dumps(self.items, indent=2))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)

    def add(self, name: str, lat: float, lon: float) -> dict:
        name = " ".join(name.split())[:40]
        if not name:
            raise ValueError("place needs a name")
        lat, lon = check_coords(lat, lon)
        with self.lock:
            self.items[name.lower()] = {"name": name, "lat": lat, "lon": lon}
            self._save()
            return self.items[name.lower()]

    def remove(self, name: str) -> None:
        with self.lock:
            self.items.pop(name.lower(), None)
            self._save()

    @staticmethod
    def _norm(name: str) -> str:
        return " ".join(str(name).lower().split())

    def find(self, name: str) -> dict | None:
        """Exact (case/whitespace-insensitive) match first; otherwise a saved place whose name
        appears as whole word(s) in the query ("the garage" -> "garage"), longest name wins.
        Never the reverse: find("charger") must not return a place called "c" or "char", and
        find("home") must not return "home depot" - the battery return-to-charger flow relies on it."""
        key = self._norm(name)
        if not key:
            return None
        with self.lock:
            items = {self._norm(k): v for k, v in self.items.items()}
        if key in items:
            return items[key]
        best: tuple[int, dict] | None = None
        for k, v in items.items():
            if k and re.search(r"(?<!\w)" + re.escape(k) + r"(?!\w)", key):
                if best is None or len(k) > best[0]:
                    best = (len(k), v)
        return best[1] if best else None

    def list(self) -> list[dict]:
        with self.lock:
            return list(self.items.values())


class Mission:
    """An ordered list of waypoints that the Navigate mode drives through."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.waypoints: list[dict] = []
        self.index = 0
        self.active = False

    def set(self, waypoints: list[dict]) -> None:
        wps = []
        for i, w in enumerate(waypoints):          # validate everything before replacing the mission
            if not isinstance(w, dict) or "lat" not in w or "lon" not in w:
                raise ValueError(f"waypoint {i + 1} needs lat and lon")
            lat, lon = check_coords(w["lat"], w["lon"])
            wps.append({"lat": lat, "lon": lon, "name": str(w.get("name") or f"Waypoint {i + 1}")[:40]})
        with self.lock:
            self.waypoints = wps
            self.index = 0

    def add(self, lat: float, lon: float, name: str | None = None) -> None:
        lat, lon = check_coords(lat, lon)
        with self.lock:
            self.waypoints.append({"lat": lat, "lon": lon,
                                   "name": str(name or f"Waypoint {len(self.waypoints) + 1}")[:40]})

    def clear(self) -> None:
        with self.lock:
            self.waypoints, self.index, self.active = [], 0, False

    def current(self) -> dict | None:
        with self.lock:
            return self.waypoints[self.index] if self.index < len(self.waypoints) else None

    def advance(self) -> dict | None:
        with self.lock:
            self.index += 1
            if self.index >= len(self.waypoints):
                self.active = False
            return self.waypoints[self.index] if self.index < len(self.waypoints) else None

    @property
    def done(self) -> bool:
        return self.index >= len(self.waypoints)

    def to_dict(self) -> dict:
        with self.lock:
            return {"waypoints": list(self.waypoints), "index": self.index, "active": self.active}
