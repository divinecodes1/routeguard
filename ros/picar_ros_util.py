"""Pure helpers for the PiCar OS <-> ROS 2 bridge (no rclpy import, so they're unit-testable
with the system Python).

Conventions
  ROS (REP 103): x forward, y left, z up; angular.z > 0 = counter-clockwise = turning left.
  PiCar OS:      steer in degrees, negative = left, +-30; speed in percent, negative = reverse.
  /api/drive:    joystick-style speed and steer in -1..1; speed is scaled by the max_speed setting.

The PiCar-X has Ackermann (bicycle-model) steering: it cannot turn on the spot.
    omega = v * tan(delta) / wheelbase   ->   delta = atan(wheelbase * omega / v)
"""
from __future__ import annotations

import math

STEER_LIMIT_DEG = 30.0


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def twist_to_drive(v: float, omega: float, max_speed_mps: float, max_speed_pct: float,
                   wheelbase: float) -> tuple[float, float]:
    """geometry_msgs/Twist (m/s, rad/s) -> /api/drive {speed, steer} in -1..1."""
    # a bad parameter or setting (0, negative, NaN) must mean "stop", never full speed: clamp()
    # turns NaN into +1
    if not all(map(math.isfinite, (v, omega, max_speed_mps, max_speed_pct, wheelbase))) \
            or max_speed_mps <= 0 or wheelbase <= 0:
        return 0.0, 0.0
    speed_pct = v / max_speed_mps * 100.0
    speed = clamp(speed_pct / max(max_speed_pct, 1.0), -1.0, 1.0)
    if abs(v) > 1e-3:
        delta = math.atan(wheelbase * omega / v)              # ROS sign: + = left
    elif abs(omega) > 1e-3:
        delta = math.copysign(math.radians(STEER_LIMIT_DEG), omega)   # no motion: just point the wheels
    else:
        delta = 0.0
    steer_deg = -math.degrees(delta)                          # PiCar sign: + = right
    return round(speed, 3), round(clamp(steer_deg / STEER_LIMIT_DEG, -1.0, 1.0), 3)


def drive_to_twist(speed_pct: float, steer_deg: float, max_speed_mps: float,
                   wheelbase: float) -> tuple[float, float]:
    """Executed PiCar command (after the safety layers) -> (v m/s, omega rad/s), ROS signs."""
    v = (speed_pct or 0.0) / 100.0 * max_speed_mps
    delta = -math.radians(steer_deg or 0.0)
    return v, v * math.tan(delta) / wheelbase


class MjpegParser:
    """Splits a PiCar OS multipart MJPEG stream into JPEG frames.

    Each part is: --frame CRLF Content-Type: image/jpeg CRLF Content-Length: N CRLF CRLF <N bytes> CRLF
    Falls back to scanning for JPEG start/end markers if a part has no Content-Length.
    """
    MAX_BUFFER = 4 * 1024 * 1024

    def __init__(self) -> None:
        self.buf = b""

    def feed(self, data: bytes) -> list[bytes]:
        self.buf += data
        frames: list[bytes] = []
        while True:
            head_end = self.buf.find(b"\r\n\r\n")
            if head_end < 0:
                break
            head = self.buf[:head_end].decode("latin-1", "replace").lower()
            body = head_end + 4
            length = None
            for line in head.split("\r\n"):
                if line.startswith("content-length:"):
                    try:
                        length = int(line.split(":", 1)[1])
                    except ValueError:
                        length = None
            if length is not None:
                if len(self.buf) < body + length:
                    break
                frames.append(self.buf[body:body + length])
                self.buf = self.buf[body + length:].lstrip(b"\r\n")
                continue
            end = self.buf.find(b"\xff\xd9", body)
            if end < 0:
                break
            start = self.buf.find(b"\xff\xd8", body)
            if 0 <= start < end:
                frames.append(self.buf[start:end + 2])
            self.buf = self.buf[end + 2:].lstrip(b"\r\n")
        if len(self.buf) > self.MAX_BUFFER:            # garbage: resynchronise
            self.buf = b""
        return frames


def battery_status(power: dict) -> tuple[float, float, str]:
    """PiCar OS power dict -> (voltage, percentage 0..1 or nan, 'charging'|'full'|'discharging'|'unknown')."""
    voltage = power.get("voltage")
    soc = power.get("soc")
    state = power.get("state") or "unknown"
    if state == "full":
        status = "full"
    elif power.get("charging"):
        status = "charging"
    elif state in ("off", "unknown") or voltage is None:
        status = "unknown"
    else:
        status = "discharging"
    return (float(voltage) if voltage is not None else math.nan,
            float(soc) / 100.0 if soc is not None else math.nan, status)
