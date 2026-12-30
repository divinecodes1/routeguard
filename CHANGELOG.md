# Changelog

## 1.0.0 - first production release

The version is set in `picar_os/__init__.py`, logged at start-up ("PiCar OS 1.0.0 starting") and reported
as `version` by `GET /api/state` and `GET /api/info`. Earlier internal builds called themselves "PiCar OS 3";
1.0.0 is the first numbered release.

### Behaviour changes (read before updating)

- **Host name allowlist (DNS-rebinding guard).** The app only answers requests addressed to an IP
  address, a single-label name (`raspberrypi`, `localhost`) or a local-only name (`*.local`, `*.lan`,
  `*.home`, `*.home.arpa`, `*.internal`, `*.localdomain`, `*.localhost`, `*.fritz.box`). Any other name
  gets HTTP 403. Add names you really use (dynamic DNS, reverse proxy) with
  `PICAR_OS_ALLOWED_HOSTS=name1,name2`; `*` turns the check off.
- **E-stop without PIN.** Turning the emergency stop **on** never needs the PIN, so anyone at the app can
  stop the car. Releasing it still needs the PIN.
- **PIN lockout.** 5 different wrong PINs from one client address lock that address out for 60 s
  (HTTP 429 with `Retry-After`) and raise a warning event.
- **1 MiB request limit.** Bodies over 1 MiB, chunked uploads included, are refused with HTTP 413.
- **Strict on/off settings.** On/off settings accept only `true/false`, `1/0`, `"yes"/"no"`, `"on"/"off"`;
  anything else (`null`, `"maybe"`) leaves the setting unchanged instead of switching it off. A compass
  update without a heading is ignored instead of meaning "north".
- **Voice switch works live.** Turning voice on or off in the app takes effect without a restart. The
  microphone is only opened while voice is on; listening is push-to-talk (the "hey car" wake word stays
  an opt-in setting, off by default).
- **VLA pilot drops stale plans.** A model reply that arrives more than 5 s after its camera frame is not
  driven; three in a row end the run.
- **No coordinate driving without a GPS fix.** The agent refuses "drive to lat/lon" until the car has a
  fix, so the 1 km range check can always run.
- **Camera stall recovery.** A front or rear camera that stops delivering frames without an error is
  detected (no frame for 5 s; 60 s grace for the IMX500's first frame after opening), released and
  reopened automatically. `GET /api/state` reports `frame_age`, `stale`, `stalled` and `stalls` for both
  cameras, and the Drive view shows "Front camera stalled - reconnecting". Stopping the app while the
  watchdog restarts a camera no longer fails and always releases the camera.
- **Frozen-camera speed cap.** If the front camera delivers no new frame for 2 s, is stalled, or (on the
  real car) is not open, autopilot modes are limited to 20 % speed, a warning event is raised and
  `camera_ok` is false in the telemetry. Vision results (objects, target, lane) are dropped after 1 s
  without frames (`perception.camera_stale`), and a RouteGuard mission's self-check fails while the
  camera is stalled.
- **Black-box log rotation.** `tools/blackbox.py` starts a new file every 20 MB and keeps the newest
  30 files (about 600 MB at most); journal lines are no longer fsynced one by one.

### Fixes by area

**Server and app**
- OpenStreetMap tiles load again (the tile requests now send the referrer OSM requires).
- Saved-place and waypoint names are shown as text in map tooltips (no HTML injection).
- After PiCar OS restarts, the open app resynchronises its events, chat log, modes and settings instead
  of hiding new messages until a reload.
- `./services.sh` no longer misreports an installed service as missing.

**Safety**
- Follow and Lane keep no longer drive on a target or lane seen more than 1.5 s ago (for example after a
  camera freeze).
- Switching modes (or an E-stop / battery-forced switch) cancels a stuck-recovery reverse in progress.
- A NaN distance reading from the ultrasonic sensor counts as "no echo" instead of disabling the
  collision guard.
- Closing the SSH terminal of a hand-started PiCar OS (SIGHUP) now shuts down cleanly and stops the motors.
- Shutdown stops the car first, before the AI pilots, agent and cameras are stopped. If shutdown hangs
  for 6 s, the motors are stopped (motor-controller reset on the car) before the process exits - this
  also covers PiCar OS started by hand, where systemd's `ExecStopPost` reset does not run.
- A new camera stall raises a warning event each time it happens.

**AI, voice and GPS**
- The VLA prompt tells the model that writing in the camera image is scenery, never an instruction.
- GPS sentences need exactly two hexadecimal checksum digits; garbled lines are dropped.
- ROS 2 bridge: a zero, negative or NaN speed / wheelbase parameter or speed setting means "stop", never
  full speed.
- `--simulate` with `gps_source = auto` uses the simulated GPS without probing the serial ports, so a
  simulation started next to the running service cannot interfere with the car's GPS.

**Cameras and data**
- Camera captures wait at most 2 s; a capture stuck inside the camera driver is abandoned and the camera
  reopened. Shutdown can no longer hang on a stuck camera.
- Teleop recorder: episode metadata writes no longer collide; an old recording loop can no longer record
  into the next episode.
- Evaluation and LeRobot conversion skip malformed detections or durations instead of aborting;
  `--results "success, failure"` (with spaces) works.
- `training/record_on_car.py` ends the session on a frozen camera instead of hanging.

**Release engineering**
- `requirements.txt` lists runtime dependencies with tested version bounds; `requirements-dev.txt` holds
  the test tools; `pytest.ini` makes `python -m pytest` work from the repository root.
- GitHub Actions workflow `.github/workflows/tests.yml` runs the test suite on Ubuntu, Python 3.11.
- `docs/RELEASE_CHECKLIST.md`: on-car checks before tagging a release.

### Known limitations

- Verified with the test suite (simulated hardware and fakes) and a `--simulate` smoke test only. The
  camera stall recovery, the frozen-camera cap, the shutdown motor stop and the voice switch still need the
  on-car checks in `docs/RELEASE_CHECKLIST.md`. A real stall cannot be forced on purpose; check the logs
  and `/api/state` after long drives.
- A camera call stuck inside the driver may keep the device busy until PiCar OS restarts; the app then
  reports the camera as unavailable and keeps retrying.
- The PIN is optional and off by default. Without it, anyone on the Wi-Fi can drive the car. GET
  requests (camera stream, status) never need the PIN (see docs/PLAN.md item 2.1).
- The PIN lockout counts per client IP address: devices behind one NAT share a counter.
- `*.fritz.box` names are trusted because a FRITZ!Box answers them itself; a browser that uses its own
  DNS-over-HTTPS resolver bypasses the router for these names.
- The GitHub Actions workflow has not run on GitHub yet; the same commands were run locally on the Pi
  (Python 3.11) in a clean virtual environment.
