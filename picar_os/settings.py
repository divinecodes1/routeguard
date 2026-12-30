"""User-tunable settings, persisted as JSON next to the project."""
from __future__ import annotations

import json
import logging
import math
import os
import threading
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from urllib.parse import urlsplit

log = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_PATH = DATA_DIR / "settings.json"
MAX_STR_LEN = 500           # no setting is longer; caps what a client can make us store and echo back


@dataclass
class Settings:
    # ---- driving
    max_speed: int = 50          # manual joystick full deflection (0-100)
    auto_speed: int = 30         # explore / follow modes
    line_speed: int = 15         # grayscale line follower
    line_steer: int = 20         # grayscale line follower steering angle
    lane_speed: int = 18         # camera lane keeping
    # ---- safety
    safe_distance: int = 40      # cm, start avoiding below this
    danger_distance: int = 20    # cm, minimum stopping distance at standstill
    cliff_guard: bool = True     # back away from table edges
    obstacle_brake: bool = True  # block forward driving into obstacles (manual/agent)
    ttc_brake: bool = True       # brake when time-to-collision is too short
    traffic_rules: bool = True   # obey stop signs, yield to people (autopilot)
    # ---- battery & charging
    low_battery_pct: int = 20    # warn below this state of charge
    critical_battery_pct: int = 8   # autopilot off, speed limited below this
    auto_charge_mode: bool = True   # enter charge mode when a charger is detected
    auto_return_home: bool = False  # at critical level, drive to the saved place "charger"/"home" (GPS)
    # ---- perception
    object_detection: bool = True
    ai_camera_detection: bool = True   # run detection on the IMX500 AI Camera itself (restart to apply)
    target_color: str = "red"
    follow_size: float = 0.30    # stop approaching when target is this wide
    cam_hflip: bool = False      # camera changes need a restart
    cam_vflip: bool = False
    # ---- rear camera (OV5647)
    rear_camera: bool = True     # use the rear camera (restart to apply)
    rear_auto: bool = True       # Drive view switches to the rear camera while reversing
    rear_mirror: bool = True     # show the rear view mirrored, like a car's rear-view mirror
    rear_hflip: bool = False     # sensor flips for the way it is mounted (restart to apply)
    rear_vflip: bool = False
    rear_auto_wb: bool = False   # the stock OV5647 tuning turns this module blue: fixed gains by default
    rear_red_gain: float = 1.6
    rear_blue_gain: float = 1.6
    # ---- navigation (GPS)
    gps_source: str = "auto"     # auto | phone | serial | sim
    gps_all_systems: bool = True  # GPS module tracks GLONASS too (Galileo on an Air530), not just GPS+BeiDou
    nav_speed: int = 35
    arrive_radius: float = 4.0   # m
    phone_mounted: bool = False  # phone rides on the car -> use its compass as heading
    heading_offset: float = 0.0  # deg, phone-to-car mounting offset
    sim_lat: float = 37.4275     # simulator start (Stanford - home of "Stanley")
    sim_lon: float = -122.1697
    # ---- AI agent & voice
    agent_effort: str = "low"    # low | medium | high  (lower = faster replies)
    voice_enabled: bool = False  # master switch; disables microphone capture and all speech output
    wake_word: bool = False      # always listen for "hey car" (off: the car only listens when you press Talk)
    mic_gain: int = 12           # USB microphone capture gain 0-16 (12 = +18 dB; 0 was far too quiet)
    narrate: bool = True         # the car announces what autopilot is doing
    speak_on_car: bool = True    # speak through the Robot HAT speaker
    voice: str = "piper"         # piper | espeak | azure
    # ---- Azure AI services (student credit friendly)
    azure_region: str = ""       # Speech region of your Azure AI services resource, e.g. "eastus"
    azure_vision_endpoint: str = ""  # https://<name>.cognitiveservices.azure.com/
    azure_voice: str = "en-US-GuyNeural"
    cloud_stt: bool = True       # after "hey car", transcribe the command with Azure Speech
    cloud_vision: bool = True    # describe scenes with Azure Vision when configured
    # ---- AI brain (Driver agent)
    ai_brain: str = "auto"       # auto | claude | azure | offline
    azure_openai_endpoint: str = ""      # https://<resource>.openai.azure.com/
    azure_openai_deployment: str = ""    # deployment name, e.g. "picar-vla"
    azure_brain_effort: str = "none"     # reasoning effort: none | minimal | low | medium | default
    # ---- VLA pilot (vision-language-action driving)
    vla_backend: str = "auto"    # auto (Claude if a key is set, else Azure OpenAI) | azure | claude
    vla_speed: int = 25          # top speed the VLA model may command (%)
    vla_minutes: int = 3         # time limit per instruction
    vla_record: bool = True      # save frames + actions to data/vla_episodes/ (dataset for evaluation/training)
    # ---- Scout agent
    scout_minutes: int = 3       # how long an exploration mission lasts
    scout_interval: int = 15     # seconds between observations
    # ---- RouteGuard course project (docs/ROUTEGUARD.md)
    rg_decision_mode: str = "A"          # A local rules (offline) | B Azure OpenAI | C fusion MLP (via the gateway)
    rg_gateway_url: str = ""             # https://<app>.azurewebsites.net (modes B/C); http only for localhost
    rg_target_station: str = "station_b"
    rg_detector: str = "stock"           # IMX500 network: stock (SSD, COCO) | routeguard (models/routeguard, restart to apply)
    rg_route_speed: int = 15             # % line-following speed during a mission (proposal section 9)

    LIMITS = {
        "max_speed": (0, 100), "auto_speed": (0, 100), "line_speed": (0, 100),
        "line_steer": (0, 30), "lane_speed": (0, 60), "safe_distance": (5, 200),
        "danger_distance": (3, 150), "follow_size": (0.05, 0.9),
        "low_battery_pct": (5, 60), "critical_battery_pct": (3, 30),
        "scout_minutes": (1, 30), "scout_interval": (5, 120), "mic_gain": (0, 16),
        "nav_speed": (10, 80), "arrive_radius": (1.0, 50.0), "heading_offset": (-180.0, 180.0),
        "sim_lat": (-90.0, 90.0), "sim_lon": (-180.0, 180.0),
        "rear_red_gain": (0.5, 4.0), "rear_blue_gain": (0.5, 4.0),
        "vla_speed": (10, 60), "vla_minutes": (1, 15),
        "rg_route_speed": (5, 25),     # 25 % = the fastest speed the stopping distance is measured at
    }
    CHOICES = {
        "gps_source": ("auto", "phone", "serial", "sim"),
        "agent_effort": ("low", "medium", "high"),
        "voice": ("piper", "espeak", "azure"),
        "ai_brain": ("auto", "claude", "azure", "offline"),
        "azure_brain_effort": ("none", "minimal", "low", "medium", "default"),
        "vla_backend": ("auto", "azure", "claude"),
        "rg_decision_mode": ("A", "B", "C"),
        "rg_target_station": ("station_a", "station_b"),
        "rg_detector": ("stock", "routeguard"),
    }


def gateway_url_ok(url: str) -> bool:
    """The device token travels in the Authorization header: HTTPS only, plain HTTP just for a
    gateway on this machine (tests, local development)."""
    u = urlsplit(url)
    if u.scheme == "https":
        return bool(u.hostname)
    return u.scheme == "http" and u.hostname in ("localhost", "127.0.0.1", "::1")


class SettingsStore:
    def __init__(self, path: Path = DEFAULT_PATH) -> None:
        self.path = Path(path)
        self.lock = threading.Lock()
        self.s = Settings()
        self.load()

    def load(self) -> None:
        try:
            self.s = self._applied(json.loads(self.path.read_text(encoding="utf-8")))
        except FileNotFoundError:
            pass
        except Exception as exc:  # noqa: BLE001
            log.warning("could not read %s: %s (using defaults)", self.path, exc)

    def save(self) -> None:
        """Write-to-temp, fsync, rename: a power cut leaves the old or the new file, never a
        truncated one (ext4 may otherwise commit the rename before the data)."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(json.dumps(asdict(self.s), indent=2))
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        try:                                  # make the rename itself durable (POSIX only)
            fd = os.open(self.path.parent, os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(fd)
        except OSError:
            pass
        finally:
            os.close(fd)

    def to_dict(self) -> dict:
        return asdict(self.s)

    def update(self, data: dict) -> dict:
        """Apply a partial update atomically: invalid keys are skipped, and the new settings only
        replace the live ones once every key has been processed."""
        with self.lock:
            self.s = self._applied(data)      # one reference swap: readers see old or new, never a mix
            try:
                self.save()
            except OSError as exc:            # full / read-only SD card: keep driving on the new values
                log.error("could not save %s: %s (settings apply until restart)", self.path, exc)
            return self.to_dict()

    def _applied(self, data: dict) -> Settings:
        """A validated copy of the current settings with `data` applied; self.s is not touched."""
        new = replace(self.s)
        if isinstance(data, dict):
            self._apply(data, new)
        return new

    @staticmethod
    def _apply(data: dict, target: Settings) -> None:
        from .vision import COLOR_RANGES
        names = {f.name for f in fields(Settings)}
        for key, value in data.items():
            if key not in names:
                continue
            current = getattr(target, key)
            try:
                if isinstance(current, bool):
                    # null / "maybe" must not read as False: that would switch off obstacle_brake,
                    # cliff_guard or traffic_rules. Unrecognised values leave the setting alone.
                    if not isinstance(value, bool):
                        text = str(value).strip().lower()
                        if isinstance(value, (int, float)) and math.isfinite(value):
                            value = value != 0
                        elif isinstance(value, str) and text in ("1", "true", "yes", "on"):
                            value = True
                        elif isinstance(value, str) and text in ("0", "false", "no", "off"):
                            value = False
                        else:
                            continue
                elif isinstance(current, (int, float)):
                    number = float(value)
                    if not math.isfinite(number):        # Infinity / NaN from JSON: skip the key
                        continue
                    value = int(number) if isinstance(current, int) else number
                else:
                    if not isinstance(value, (str, int, float)) or isinstance(value, bool):
                        continue                         # null, lists, objects: not a text setting
                    value = str(value)
                    if len(value) > MAX_STR_LEN:
                        continue
            except (TypeError, ValueError, OverflowError):
                continue
            if key in Settings.LIMITS:
                lo, hi = Settings.LIMITS[key]
                value = type(current)(max(lo, min(hi, value)))
            if key in Settings.CHOICES and value not in Settings.CHOICES[key]:
                continue
            if key == "target_color" and value not in COLOR_RANGES:
                continue
            if key in ("azure_vision_endpoint", "azure_openai_endpoint"):
                value = value.strip()
                if value and not value.startswith("https://"):
                    continue
            if key == "rg_gateway_url":
                value = value.strip().rstrip("/")
                if value and not gateway_url_ok(value):
                    continue
            if key == "azure_region":
                value = value.strip().lower().replace(" ", "")
            setattr(target, key, value)
        if target.critical_battery_pct >= target.low_battery_pct:
            target.critical_battery_pct = max(3, target.low_battery_pct - 5)
        if target.danger_distance >= target.safe_distance:
            target.danger_distance = max(3, target.safe_distance - 5)
