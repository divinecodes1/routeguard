#!/usr/bin/env python3
"""ROS 2 bridge for PiCar OS (ROS 2 Jazzy, RoboStack).

PiCar OS keeps owning the hardware (motors, servos, cameras, I2C) and its 20 Hz safety layers.
This node talks to it over the local HTTP API, so everything sent from ROS still passes the
collision, edge, stuck, battery and E-stop guards.

Subscribed
  /cmd_vel                geometry_msgs/Twist    drive (manual mode only); stops if no message for cmd_timeout
  /picar/look             geometry_msgs/Vector3  camera pan (x) and tilt (y) in degrees
  /picar/mode             std_msgs/String        manual | avoid | line | lane | follow_face | follow_color | navigate
  /picar/estop            std_msgs/Bool          true = emergency stop, false = release. Handled in its own
                                                 callback group (never waits behind the HTTP polling), retried
                                                 if the POST fails; while on, the bridge sends no drive commands
  /vla/goal               std_msgs/String        start the VLA pilot with this instruction; "" or "stop" stops it

Published
  /ultrasonic             sensor_msgs/Range              forward distance (+inf = nothing in range, REP 117)
  /battery                sensor_msgs/BatteryState
  /fix                    sensor_msgs/NavSatFix          when PiCar OS has a GPS fix
  /image_raw/compressed   sensor_msgs/CompressedImage    front (or rear) camera JPEG, image_hz
  /picar/cmd_executed     geometry_msgs/TwistStamped     the command actually sent to the motors (after safety)
  /picar/grayscale        std_msgs/Int32MultiArray       the three floor sensors
  /picar/state            std_msgs/String                JSON: mode, status, intervention, pan/tilt, ...
  /picar/detections       std_msgs/String                JSON list of on-car object detections
  /picar/events           std_msgs/String                PiCar OS event log lines
  /vla/status             std_msgs/String                JSON VLA pilot status (on change)

Run:  cd ros && ~/.pixi/bin/pixi run bridge        (PIN: export PICAR_OS_PIN=...)
"""
from __future__ import annotations

import json
import math
import os
import threading
import time

import rclpy
import rclpy.executors
import requests
from geometry_msgs.msg import Twist, TwistStamped, Vector3
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import BatteryState, CompressedImage, NavSatFix, NavSatStatus, Range
from std_msgs.msg import Bool, Int32MultiArray, String

from picar_ros_util import MjpegParser, battery_status, drive_to_twist, twist_to_drive

BATTERY_STATUS = {"charging": BatteryState.POWER_SUPPLY_STATUS_CHARGING,
                  "full": BatteryState.POWER_SUPPLY_STATUS_FULL,
                  "discharging": BatteryState.POWER_SUPPLY_STATUS_DISCHARGING,
                  "unknown": BatteryState.POWER_SUPPLY_STATUS_UNKNOWN}
ESTOP_ATTEMPTS = 5          # E-stop ON is retried this many times ...
ESTOP_RETRY_S = 0.2         # ... this far apart ...
ESTOP_TIMEOUT_S = 0.5       # ... with this HTTP timeout per attempt


class PicarBridge(Node):
    def __init__(self) -> None:
        super().__init__("picar_bridge")
        p = self.declare_parameter
        self.base = p("base_url", "http://127.0.0.1:8080").value.rstrip("/")
        self.state_hz = float(p("state_hz", 10.0).value)
        self.image_hz = float(p("image_hz", 5.0).value)          # 0 = no camera topic
        self.camera = p("camera", "front").value
        self.cmd_timeout = float(p("cmd_timeout", 0.5).value)
        # m, axle to axle; 0.095 matches PiCar OS (GPS sim, EKF) - measure it on your car
        self.wheelbase = float(p("wheelbase", 0.095).value)
        self.max_speed_mps = float(p("max_speed_mps", 0.45).value)  # at 100 %, rough estimate
        # requests.Session is not thread-safe: one per thread of use. self.http is only used from
        # the io callback group (timers + command subscriptions, mutually exclusive) and shutdown.
        self.http = self._session()
        self.http_estop = self._session()      # E-stop callback group (and the reconnect re-assert)
        self.http_image = self._session()      # camera thread
        self._estop_lock = threading.Lock()

        self.max_speed_pct = 50.0
        self._settings_t = 0.0
        self._events_since = 0
        self._events_primed = False            # first poll after (re)connecting: skip the backlog
        self._estop_requested = False          # E-stop ON requested from ROS (blocks /cmd_vel)
        self._estop_pending = False            # ... but the POST never got through
        self._vla_last = None
        self._cmd: tuple[float, float] | None = None
        self._cmd_t = 0.0
        self._cmd_active = False
        self._mode = "manual"
        self._mode_warned = False
        self._online = None

        sensor = qos_profile_sensor_data
        reliable = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self.pub_range = self.create_publisher(Range, "ultrasonic", sensor)
        self.pub_batt = self.create_publisher(BatteryState, "battery", reliable)
        self.pub_fix = self.create_publisher(NavSatFix, "fix", sensor)
        self.pub_img = self.create_publisher(CompressedImage, "image_raw/compressed", sensor)
        self.pub_exec = self.create_publisher(TwistStamped, "picar/cmd_executed", reliable)
        self.pub_gray = self.create_publisher(Int32MultiArray, "picar/grayscale", sensor)
        self.pub_state = self.create_publisher(String, "picar/state", reliable)
        self.pub_det = self.create_publisher(String, "picar/detections", reliable)
        self.pub_events = self.create_publisher(String, "picar/events", QoSProfile(depth=50))
        self.pub_vla = self.create_publisher(String, "vla/status", reliable)

        # Spun by a MultiThreadedExecutor. The E-stop has its own group so it runs at once, even
        # while a timer is blocked in a (1 s timeout) HTTP call; /cmd_vel only stores the command.
        estop_group = MutuallyExclusiveCallbackGroup()
        cmd_group = MutuallyExclusiveCallbackGroup()
        io_group = MutuallyExclusiveCallbackGroup()
        self.create_subscription(Bool, "picar/estop", self.on_estop, 10, callback_group=estop_group)
        self.create_subscription(Twist, "cmd_vel", self.on_cmd_vel, 10, callback_group=cmd_group)
        self.create_subscription(Vector3, "picar/look", self.on_look, 10, callback_group=io_group)
        self.create_subscription(String, "picar/mode", self.on_mode, 10, callback_group=io_group)
        self.create_subscription(String, "vla/goal", self.on_vla_goal, 10, callback_group=io_group)

        self.create_timer(1.0 / max(self.state_hz, 0.5), self.poll_state, callback_group=io_group)
        # /api/drive has a 0.6 s watchdog: resend at 10 Hz
        self.create_timer(0.1, self.send_drive, callback_group=io_group)
        self._stop = threading.Event()
        if self.image_hz > 0:
            threading.Thread(target=self.image_loop, name="mjpeg", daemon=True).start()
        self.get_logger().info(f"bridging PiCar OS at {self.base} (camera {self.camera if self.image_hz > 0 else 'off'})")

    # ------------------------------------------------------------- HTTP
    @staticmethod
    def _session() -> requests.Session:
        s = requests.Session()
        pin = os.environ.get("PICAR_OS_PIN")
        if pin:
            s.headers["X-Pin"] = pin
        return s

    def _post(self, path: str, body: dict, session: requests.Session | None = None,
              timeout: float = 1.0) -> dict | None:
        try:
            r = (session or self.http).post(self.base + path, json=body, timeout=timeout)
        except requests.RequestException as exc:
            self.get_logger().warning(f"POST {path} failed: {exc.__class__.__name__}", throttle_duration_sec=5.0)
            return None
        try:
            data = r.json()
        except ValueError:
            data = {}
        if not isinstance(data, dict):
            data = {}
        if not r.ok:
            self.get_logger().warning(f"POST {path}: HTTP {r.status_code} {data.get('error', '')}")
            return None
        return data

    # ------------------------------------------------------------- commands
    def on_cmd_vel(self, msg: Twist) -> None:
        self._cmd = twist_to_drive(msg.linear.x, msg.angular.z, self.max_speed_mps, self.max_speed_pct, self.wheelbase)
        self._cmd_t = time.monotonic()

    def send_drive(self) -> None:
        if self._estop_requested:                    # E-stop from ROS: send nothing until released
            self._cmd_active = False
            return
        fresh = self._cmd is not None and time.monotonic() - self._cmd_t < self.cmd_timeout
        if fresh:
            if self._mode != "manual":
                if not self._mode_warned:
                    self.get_logger().warning(f"/cmd_vel ignored: PiCar is in '{self._mode}' mode "
                                              "(publish 'manual' to /picar/mode)")
                    self._mode_warned = True
                return
            speed, steer = self._cmd
            self._post("/api/drive", {"speed": speed, "steer": steer})
            self._cmd_active = True
        elif self._cmd_active:                       # timed out: stop once, keep the wheels' angle
            self._post("/api/drive", {"speed": 0, "steer": self._cmd[1] if self._cmd else 0})
            self._cmd_active = False

    def on_look(self, msg: Vector3) -> None:
        self._post("/api/look", {"pan": msg.x, "tilt": msg.y})

    def on_mode(self, msg: String) -> None:
        if self._post("/api/mode", {"mode": msg.data.strip()}) is not None:
            self.get_logger().info(f"mode -> {msg.data.strip()}")

    def on_estop(self, msg: Bool) -> None:
        on = bool(msg.data)
        if on:
            self._estop_requested = True             # block /cmd_vel first, before any network I/O
            self._estop_pending = not self._send_estop(True, ESTOP_ATTEMPTS)
        else:
            self._estop_pending = False
            self._estop_requested = False
            self._send_estop(False, 1)

    def _send_estop(self, on: bool, attempts: int) -> bool:
        """POST /api/estop, retrying on connection errors and 5xx. True once PiCar OS confirms it."""
        with self._estop_lock:
            for i in range(attempts):
                try:
                    r = self.http_estop.post(self.base + "/api/estop", json={"on": on}, timeout=ESTOP_TIMEOUT_S)
                    if r.ok:
                        self.get_logger().info(f"E-stop {'ON' if on else 'released'}")
                        return True
                    err = f"HTTP {r.status_code}"
                    if r.status_code < 500:              # 401/403/400: retrying won't help
                        break
                except requests.RequestException as exc:
                    err = exc.__class__.__name__
                if i + 1 < attempts:
                    time.sleep(ESTOP_RETRY_S)
            self.get_logger().error(f"E-stop {'ON' if on else 'release'} NOT confirmed by PiCar OS "
                                    f"after {i + 1} attempt(s): {err}"
                                    + (" - /cmd_vel stays blocked, will re-send on reconnect" if on else ""))
            return False

    def on_vla_goal(self, msg: String) -> None:
        text = msg.data.strip()
        if text.lower() in ("", "stop"):
            self._post("/api/vla", {"action": "stop"})
        elif self._post("/api/vla", {"action": "start", "instruction": text}) is not None:
            self.get_logger().info(f"VLA pilot: {text}")

    # ------------------------------------------------------------- state -> topics
    def poll_state(self) -> None:
        try:
            r = self.http.get(f"{self.base}/api/state", params={"events_since": self._events_since}, timeout=1.0)
            st = r.json()
        except (requests.RequestException, ValueError) as exc:
            if self._online is not False:
                self.get_logger().error(f"PiCar OS unreachable at {self.base}: {exc.__class__.__name__}")
            self._online = False
            # PiCar OS may restart (event ids start again at 1): re-sync the event cursor on reconnect
            self._events_since, self._events_primed = 0, False
            return
        if not isinstance(st, dict):
            return
        if self._online is not True:
            self.get_logger().info("connected to PiCar OS" + (" (simulation)" if st.get("simulated") else ""))
        self._online = True
        if self._estop_pending and self._estop_requested and not st.get("estop"):
            self._estop_pending = not self._send_estop(True, 1)   # ROS E-stop never got through: re-send
        now = self.get_clock().now().to_msg()
        mode = st.get("mode", "manual")
        if mode != self._mode:
            self._mode, self._mode_warned = mode, False
        self._refresh_settings()

        rng = Range()
        rng.header.stamp, rng.header.frame_id = now, "ultrasonic_link"
        rng.radiation_type = Range.ULTRASOUND
        rng.field_of_view = math.radians(15.0)
        rng.min_range, rng.max_range = 0.02, 3.0
        d = st.get("distance")
        rng.range = d / 100.0 if d is not None else math.inf
        self.pub_range.publish(rng)

        bat = BatteryState()
        bat.header.stamp = now
        volt, pct, status = battery_status(st.get("power") or {})
        bat.voltage, bat.percentage = volt, pct
        bat.power_supply_status = BATTERY_STATUS[status]
        bat.power_supply_technology = BatteryState.POWER_SUPPLY_TECHNOLOGY_LION
        bat.design_capacity = 2.0
        bat.present = not st.get("battery_off", False)
        for name in ("current", "charge", "capacity", "temperature"):
            setattr(bat, name, math.nan)
        self.pub_batt.publish(bat)

        g = st.get("gps") or {}
        if g.get("fix"):
            fix = NavSatFix()
            fix.header.stamp, fix.header.frame_id = now, "gps_link"
            fix.status.status = NavSatStatus.STATUS_FIX
            fix.status.service = NavSatStatus.SERVICE_GPS
            fix.latitude, fix.longitude = float(g["lat"]), float(g["lon"])
            fix.altitude = float(g["alt"]) if g.get("alt") is not None else math.nan
            acc = g.get("accuracy")
            if acc is not None:
                fix.position_covariance = [acc ** 2, 0.0, 0.0, 0.0, acc ** 2, 0.0, 0.0, 0.0, (2 * acc) ** 2]
                fix.position_covariance_type = NavSatFix.COVARIANCE_TYPE_APPROXIMATED
            self.pub_fix.publish(fix)

        ex = TwistStamped()
        ex.header.stamp, ex.header.frame_id = now, "base_link"
        ex.twist.linear.x, ex.twist.angular.z = drive_to_twist(st.get("speed", 0), st.get("steer", 0),
                                                               self.max_speed_mps, self.wheelbase)
        self.pub_exec.publish(ex)

        self.pub_gray.publish(Int32MultiArray(data=[int(v) for v in st.get("grayscale") or []]))
        keys = ("mode", "status", "estop", "speed", "steer", "pan", "tilt", "distance", "closing_speed",
                "stopping_distance", "cliff", "intervention", "battery_soc", "nav", "loop_hz", "simulated")
        self.pub_state.publish(String(data=json.dumps({k: st.get(k) for k in keys})))
        self.pub_det.publish(String(data=json.dumps((st.get("perception") or {}).get("objects", []))))
        events = st.get("events") or []
        for ev in events:
            prev, self._events_since = self._events_since, max(self._events_since, ev.get("id", 0))
            if self._events_primed and ev.get("id", 0) > prev:
                self.pub_events.publish(String(data=f"[{ev.get('level', 'info')}] {ev.get('text', '')}"))
        self._events_primed = True                   # events that existed at connect time are not replayed
        vla = st.get("vla")
        if vla is not None:
            key = (vla.get("state"), vla.get("step"), vla.get("result"))
            if key != self._vla_last:
                self._vla_last = key
                self.pub_vla.publish(String(data=json.dumps(vla)))

    def _refresh_settings(self) -> None:
        if time.monotonic() - self._settings_t < 10.0:
            return
        self._settings_t = time.monotonic()
        try:
            pct = float(self.http.get(self.base + "/api/settings", timeout=1.0).json()["max_speed"])
        except (requests.RequestException, ValueError, KeyError, TypeError):
            return
        if math.isfinite(pct) and pct > 0:          # keep the last good value otherwise
            self.max_speed_pct = pct

    # ------------------------------------------------------------- camera
    def image_loop(self) -> None:
        period = 1.0 / self.image_hz
        while not self._stop.is_set() and rclpy.ok():
            parser, last = MjpegParser(), 0.0
            try:
                with self.http_image.get(f"{self.base}/stream.mjpg", params={"cam": self.camera},
                                   stream=True, timeout=(2.0, 5.0)) as r:
                    r.raise_for_status()
                    for chunk in r.iter_content(chunk_size=32768):
                        if self._stop.is_set():
                            return
                        for jpeg in parser.feed(chunk):
                            t = time.monotonic()
                            if t - last < period:
                                continue                   # rate limit: drop frames between publishes
                            last = t
                            msg = CompressedImage()
                            msg.header.stamp = self.get_clock().now().to_msg()
                            msg.header.frame_id = f"{self.camera}_camera_optical_frame"
                            msg.format = "jpeg"
                            msg.data = jpeg
                            self.pub_img.publish(msg)
            except requests.RequestException as exc:
                self.get_logger().warning(f"camera stream: {exc.__class__.__name__}, retrying",
                                          throttle_duration_sec=10.0)
                self._stop.wait(2.0)

    def destroy_node(self) -> None:
        self._stop.set()
        if self._cmd_active:
            self._post("/api/drive", {"speed": 0, "steer": 0})
        super().destroy_node()


def main() -> None:
    rclpy.init()
    node = PicarBridge()
    executor = rclpy.executors.MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        executor.shutdown(timeout_sec=1.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
