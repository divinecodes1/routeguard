# PiCar OS: work plan

Status on 2026-12-03, and the plan from here to a production-grade car and a finished RouteGuard project.

**Owner key:** **You** means the work needs the physical car, money or a decision. **Agent** means an AI coding agent can do it from the repo (follow `AGENTS.md`, a local file that git ignores, so it is missing from a fresh clone).

## Where we are

| Done | Notes |
|---|---|
| Azure setup | `rg-picar-os` / `picar-os-ai-042c` (francecentral). The only deployment is `picar-vla` (gpt-6.1-terra). Azure Maps: `picar-os-maps-042c` was created later on 2026-12-03 (place search not yet re-tested). |
| RouteGuard code | Tracker, mission state machine, decision modes A/B/C, gateway, fusion model, evaluation harness. |
| Teleop dataset pipeline | Phone Record button, keyboard script, LeRobot v3 converter. |
| False "charging" bug fixed | Charging is now inferred from voltage and confirmed by load-aware checks. |
| Black-box recorder | `tools/blackbox.py` plus `picar-blackbox.service`. |
| Motor fail-safe | In-process watchdog, systemd watchdog, ExecStopPost reset and a boot-time reset. |
| Production hardening pass | About 60 fixes: NaN-to-full-throttle, E-stop, power-loss safety, input validation, camera and GPS robustness, AI retries. 563 tests pass. |

**Not verified on the car yet:** the hardening pass, the fail-safe, and the cause of the "stops after 2 to 5 minutes, motor keeps turning" failure.

---

## Phase 0: deploy and verify on the car (this week, You)

Goal: the code in git is the code running on the car, and the safety features are shown to work there.

| # | Task | How | Done when |
|---|---|---|---|
| 0.1 | Update the car | `git pull`, then `./install_service.sh`. It now restarts the service and installs `picar-motor-stop.service`. | `systemctl show picar-os -p Type,WatchdogUSec` shows `notify` and `10s` |
| 0.2 | Check the motor reset works | `python3 tools/motor_stop.py` | It prints "motor controller reset" |
| 0.3 | Fail-safe test (wheels off the ground) | Drive, then `sudo kill -STOP $(pgrep -f picar_os)` | The wheels stop within 10 s and the service restarts |
| 0.4 | Crash test | Drive, then `sudo kill -9 <pid>` | The wheels stop (ExecStopPost) and the service restarts |
| 0.5 | E-stop test | Drive, press E-stop, release | The car stops. After release it does **not** move until you touch the joystick |
| 0.6 | Phone tests | Lock the phone and switch apps mid-drive | The car stops within 0.6 s |
| 0.7 | Camera unplug test (car parked) | Pull the ribbon cable while the app is open | The UI shows a stale camera and the autopilot stops. The camera comes back after you reconnect it |
| 0.8 | Smoke-test every mode | Manual, explore, line, lane, follow, navigate, VLA (short), RouteGuard desk mode | No errors in `journalctl -u picar-os` |

If any test fails: save `journalctl -u picar-os -b` and `data/failsafe.log`, and hand both to an agent.

## Phase 1: find and fix the 2-to-5-minute failure (1 to 2 weeks, You and an agent)

The fail-safe stops the run-away car. This phase removes the cause.

| # | Task | Owner | Done when |
|---|---|---|---|
| 1.1 | Enable the black box: `sudo cp tools/picar-blackbox.service /etc/systemd/system/ && sudo systemctl enable --now picar-blackbox` | You | `data/blackbox/*.jsonl` is growing |
| 1.2 | Reproduce: drive normally until it fails, three times, on a full battery and on a half-full one | You | 3 recorded failures |
| 1.3 | `python3 tools/blackbox.py analyze` and send the output | You | A verdict for each failure |
| 1.4 | Fix by cause (see the table below) | Agent / You | 30 minutes of driving without a failure, 3 times |

| Verdict | Likely fix |
|---|---|
| BROWNOUT (Pi 5 V below 4.75 V, or a reboot while driving) | Hardware: a separate 5 V 5 A buck regulator for the Pi, charged 18650 cells, thicker battery leads, `usb_max_current_enable=1`. Software: cap acceleration (a speed ramp in `hardware.drive`) |
| Thermal (above 80 °C, throttled) | Fit the active cooler, and lower the camera or AI frame rate when hot (the thermal governor already exists) |
| Crash (traceback) | An agent fixes the traceback and adds a regression test |
| Hung (process alive, loop silent, I2C timeout in the kernel log) | Lower the I2C clock or add an I2C bus-recovery step. Check the HAT wiring. The fail-safe already restarts the app |
| Weak Wi-Fi (below -75 dBm) | Move the car or the router closer, or use a 5 GHz access point. The app stops by design on link loss |

## Phase 2: safety and security decisions (1 week, You decide, then an agent builds)

| # | Decision | Recommendation | Agent work after the decision |
|---|---|---|---|
| 2.1 | Require the PIN to view the camera and status | Yes, whenever a PIN is set | A session cookie after PIN entry, checked on GET `/stream.mjpg`, `/snapshot.jpg`, `/api/*` |
| 2.2 | PIN brute-force protection | **Done in 1.0.0** | 5 different wrong PINs from one client IP mean a 60 s lockout (HTTP 429), plus a warning event. Turning the E-stop on never needs the PIN |
| 2.3 | HTTPS-only control | Optional: the self-signed certificate is awkward on phones | Redirect POSTs from `:8080` to `:8443` when TLS is on |
| 2.4 | E-stop cancels in-flight AI requests | Yes | Cancellable HTTP sessions in `agent.py` / `azure_brain.py` / `vla.py`. The E-stop closes them |
| 2.5 | Battery sensor stale | Yes | `power.stale` after 30 s without a reading. The UI shows "unknown"; the autopilot is allowed, with a warning |
| 2.6 | Earlier boot motor stop | Test on the car first | `DefaultDependencies=no` ordering for `picar-motor-stop.service` |
| 2.7 | RouteGuard: reverse during the route-lost search? | No (there is no rear sensor) | None, or turn on the spot only |
| 2.8 | RouteGuard `in_route`: box centre or overlap | Centre (simpler, matches the labels) | Contract change and tests, if you choose overlap |

## Phase 3: production engineering (2 to 3 weeks, Agent; parallel with Phase 4)

| # | Task | Done when |
|---|---|---|
| 3.1 | **CI**: a GitHub Actions workflow on Linux, Python 3.11, running `pytest`, with the Pi-only packages mocked | Every push runs the tests; the Windows-only failures disappear on Linux |
| 3.2 | **Lint and types**: `ruff` (pyflakes, bugbear) and `mypy` on `picar_os/` in CI. Fix the findings | CI fails on new warnings |
| 3.3 | **Fix the 9 Windows-only test failures** (the platform skips the chmod test; OpenCV-version guards) | 0 failing tests on any platform |
| 3.4 | **Log rotation**: journald limits (`SystemMaxUse=200M`), and pruning `data/blackbox`, `data/teleop` and photos when disk space is low | The SD card never fills up from logs |
| 3.5 | **Health endpoint** `/api/health`: loop Hz, watchdog state, camera age, sonar state, disk, temperature, throttle flags | One call tells you whether the car is fit to drive |
| 3.6 | **Version and update script**: `tools/update.sh` (git pull, run the tests that need no hardware, install, restart, health check; roll back to the previous commit if it fails) | One-command safe update |
| 3.7 | **Config backup**: export and import of settings and places (secrets excluded) | Survives an SD card re-flash |
| 3.8 | **Car hardware-in-the-loop script**: `tools/selftest.py` checks servos, motors (wheels up), sonar, grayscale, both cameras, the speaker and the battery reading | A green report before every demo |
| 3.9 | **Wire in `fusion.py` (EKF) and `mapping.py`** behind settings flags, default off | Pose and occupancy grid are visible in the UI; navigate mode can use the EKF pose |
| 3.10 | **Docs pass**: update the README (test count, new endpoints, fail-safe) and keep AGENTS.md current | Docs match the code |

## Phase 4: RouteGuard course project (8 weeks, You and an agent)

This follows the runbook in [ROUTEGUARD.md §3](ROUTEGUARD.md). Paid cloud parts run only inside their test window.

| Week | Work | Owner | Exit evidence |
|---|---|---|---|
| 1 | Car setup and calibration (servos, floor sensors), stock IMX500 model, props and markers, **active cooler fitted** | You | The stock detector runs on the IMX500 |
| 2 | Record and label 400 pilot images, first YOLO11n fine-tune, export to IMX500, measure fps | You record; an agent helps with scripts and QA | Own model on the car, `results/runtime.json` |
| 3 | Bootstrap data, 3 × 2 training grid, float vs INT8, PR curves, thresholds | You (Colab/Kaggle GPU) | `results/float_vs_int8.md`, `thresholds.json` |
| 4 | Mission in desk mode, then on the route; stopping-distance calibration; gateway plus mode B | You; an agent for the gateway deploy | Missions in modes A and B |
| 5 | Part 1 scenario trials (at least 10 each), frozen test set; record events for Part 2 | You | `results/scenario_trials.csv`, labelled `events.jsonl` |
| 6 | Train the fusion model, deploy mode C, missions in all three modes | You and an agent | Mission in each mode |
| 7 | Replay comparison, randomised live missions, ablations, injected failures; **tear down paid resources** (`cloud/teardown.sh`) | You | `results/replay.md`, cost report |
| 8 | Dry run, presentation, AI tool statement, documentation, rehearsal | You; an agent drafts the documents | Submission and demo |

## Phase 5: VLA dataset and model (in parallel; ongoing)

| # | Task | Owner | Done when |
|---|---|---|---|
| 5.1 | Write the task list (for example "drive to the door", "follow the line to the box"), 5 to 10 tasks | You | `training/vla/tasks.md` |
| 5.2 | Record 50+ episodes per task with the phone Record button; mixed lighting and scenes | You | `data/teleop/` with QA passing (`convert_to_lerobot.py qa`) |
| 5.3 | Convert to LeRobot v3 and push to a private Hugging Face dataset | You and an agent | The dataset loads with `lerobot` |
| 5.4 | Fine-tune a small VLA (SmolVLA or similar) off-car, then evaluate success rates against the gpt-6.1-terra pilot | You (GPU) and an agent | A comparison table |
| 5.5 | Optional: serve the fine-tuned policy (local or Azure) as a second `vla.py` backend | Agent | Selectable in Settings |

## Risks

| Risk | Impact | Mitigation |
|---|---|---|
| Power brownouts are the real cause of the failures | Resets during demos | Phase 1 first; a separate Pi regulator; good cells |
| Azure student credit runs out | Cloud modes B/C and VLA stop working | Tear down after each test window; mode A works offline |
| IMX500 model export or fps falls short of the target | RouteGuard accuracy and latency | Keep the stock model as a fallback; smaller input size |
| SD card corruption | Lost data and configuration | Writes are already safe against power loss; config backup (3.7); keep a spare flashed card |
| Unverified behaviour on the car (tested only in simulation) | Surprise at the demo | Phase 0 checklist and the `selftest.py` report before every session |

## Definition of production grade (exit criteria)

- [ ] Phase 0 tests pass on the car, and the fail-safe is shown to work by the kill tests.
- [ ] Three runs of 30 minutes each with no failure (Phase 1).
- [ ] CI is green on Linux, with lint and types, and there are no known failing tests.
- [ ] The security decisions in Phase 2 are made and built.
- [ ] Health endpoint, self-test and the one-command update with rollback all exist.
- [ ] README and AGENTS.md match the code.
