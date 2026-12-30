# PiCar OS on ROS 2

ROS 2 **Jazzy** runs on the car's Raspberry Pi 5 (Raspberry Pi OS Bookworm, arm64) through
[RoboStack](https://robostack.github.io/): prebuilt conda packages in a self-contained environment in
`ros/.pixi/` (about 1.3 GB). It needs no sudo and doesn't change the OS. Delete `ros/.pixi` to remove it.

```
 ROS 2 graph (this Pi, or a laptop on the same Wi-Fi)
   /cmd_vel /vla/goal /picar/mode /picar/estop /picar/look      /ultrasonic /battery /fix /image_raw/compressed ...
                 │                                                       ▲
                 ▼                                                       │
        picar_bridge.py ── HTTP 127.0.0.1:8080 ──► PiCar OS (owns motors, servos, cameras, I2C)
                                                    20 Hz safety layers: collision, edge, stuck, battery, E-stop
```

PiCar OS keeps the hardware and the safety layers. Every ROS command goes through them, exactly like the
phone joystick. So ROS and the phone app work at the same time, and nothing has to be stopped.

## Use

```bash
cd ~/Documents/project/ros
~/.pixi/bin/pixi run bridge          # start the bridge (PiCar OS must be running)
~/.pixi/bin/pixi run record          # record all topics to bags/ (MCAP) - full-rate dataset
~/.pixi/bin/pixi shell               # a shell with ros2 on the PATH
```

In `pixi shell`:

```bash
ros2 topic list
ros2 topic echo /ultrasonic --qos-reliability best_effort
ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.1}, angular: {z: 0.3}}"
ros2 topic pub --once /vla/goal std_msgs/msg/String "{data: 'drive to the door and stop in front of it'}"
ros2 topic pub --once /vla/goal std_msgs/msg/String "{data: stop}"
ros2 topic pub --once /picar/estop std_msgs/msg/Bool "{data: true}"
```

Parameters (`python picar_bridge.py --ros-args -p name:=value`): `base_url` (default `http://127.0.0.1:8080`),
`state_hz` 10, `image_hz` 5 (0 = no camera topic), `camera` front|rear, `cmd_timeout` 0.5 s,
`wheelbase` 0.095 m (the value PiCar OS uses) and `max_speed_mps` 0.45 (both estimates: measure your car and set them for accurate
`/cmd_vel` turning). If PiCar OS has a PIN, `export PICAR_OS_PIN=...` first.

## Topics

| Topic | Type | Direction | Notes |
|---|---|---|---|
| `/cmd_vel` | geometry_msgs/Twist | in | m/s and rad/s, Ackermann conversion (no turning on the spot). Only in **manual** mode; stops 0.5 s after the last message |
| `/picar/look` | geometry_msgs/Vector3 | in | camera pan = x, tilt = y (degrees) |
| `/picar/mode` | std_msgs/String | in | `manual`, `avoid` (explore), `line`, `lane`, `follow_face`, `follow_color`, `navigate` |
| `/picar/estop` | std_msgs/Bool | in | true = emergency stop |
| `/vla/goal` | std_msgs/String | in | start the VLA pilot with an instruction; `stop` or empty stops it |
| `/ultrasonic` | sensor_msgs/Range | out | `+inf` = nothing within 3 m (REP 117) |
| `/battery` | sensor_msgs/BatteryState | out | `present: false` when the battery switch is off |
| `/fix` | sensor_msgs/NavSatFix | out | only while PiCar OS has a GPS fix (phone or USB GPS) |
| `/image_raw/compressed` | sensor_msgs/CompressedImage | out | JPEG, `image_hz` |
| `/picar/cmd_executed` | geometry_msgs/TwistStamped | out | what the motors actually got, **after** the safety layers |
| `/picar/grayscale` | std_msgs/Int32MultiArray | out | three floor sensors |
| `/picar/state`, `/picar/detections`, `/vla/status`, `/picar/events` | std_msgs/String | out | JSON / log lines |

Measured on this car (2026-11-15): all state topics at 10 Hz, the camera at about 4.7 Hz. Checked against the simulator:
`/cmd_vel` 0.1 m/s, 0.4 rad/s → 22 % speed, 25.6° left, reported back on `/picar/cmd_executed` as 0.099 m/s, 0.395 rad/s.

## From a laptop

Install ROS 2 Jazzy on the laptop (or RoboStack, same as here), join the same Wi-Fi and use the same `ROS_DOMAIN_ID`
(default 0). The topics appear automatically through DDS discovery, and you can use `rviz2`, `rqt_image_view`
(`/image_raw/compressed`) or `ros2 bag`. Multicast must be allowed on the Wi-Fi. If discovery fails, try
`export ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET` on both machines.

## micro-ROS

micro-ROS is ROS 2 for **microcontrollers** (ESP32, Raspberry Pi Pico, STM32). A Pi runs full ROS 2 (this setup).
The PiCar-X Robot HAT's own chip runs SunFounder's firmware and isn't a micro-ROS target. If a micro-ROS board is
ever connected (USB serial or Wi-Fi), it needs the **micro-ROS agent** on the Pi. RoboStack doesn't package it
(checked 2026-11-15), so use one of these:

* Docker (needs Docker installed): `docker run -it --rm --net=host --device /dev/ttyUSB0 microros/micro-ros-agent:jazzy serial --dev /dev/ttyUSB0`
* Build it from source in this environment: add `colcon-common-extensions`, `cmake` and `compilers` with `pixi add`,
  clone `micro-ROS/micro-ROS-Agent` (jazzy branch) into a colcon workspace and `colcon build`.

The board's topics then join the same ROS 2 graph as the bridge.

## Start at boot (optional)

`picar-ros-bridge.service` runs the bridge after PiCar OS. To install it, run the three commands at the top of that file.
