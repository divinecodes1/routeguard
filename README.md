# PiCar OS

**Version 1.0.0** - first production release. Changes and known limitations: [CHANGELOG.md](CHANGELOG.md).

An autonomous-driving stack, AI agent and phone app for the **SunFounder PiCar-X v2.0** on a Raspberry Pi 5.
You can talk to the car, see what it perceives, give it a GPS destination, and watch it explain its decisions.

```
                 ┌──────────── phone (browser / home-screen app) ─────────────┐
                 │ Drive · Autopilot · AI chat & voice · Map (GPS) · Garage   │
                 └──────────────▲──────────────────────────────┬──────────────┘
                     MJPEG + JSON (HTTP :8080 / HTTPS :8443)   │ phone GPS, compass, voice
┌────────────────────────────────┴──────────────────────────────▼──────────────────────────┐
│ AI agent (Claude, tool use)  ── "deliberative" layer: talks, looks, plans, remembers      │
│        │ tools: look · drive(≤5 s) · set_autopilot · navigate_to · say · remember · …     │
│ Behaviours (modes.py) ── Manual · Explore · Line · Lane keep (PID) · Follow · Navigate    │
│ Safety layers (brain.py, 20 Hz, highest priority last):                                   │
│     traffic rules → collision guard (RSS-style stopping distance + TTC) → edge → E-STOP   │
│ Perception ── SSD-MobileNet objects · lane line · face/colour target · thermal governor   │
│ Sensors ── camera · ultrasonic thread · grayscale · battery · GPS (phone/USB/sim)         │
│ Voice ── push-to-talk (Vosk, offline; wake word opt-in) · Piper neural TTS · espeak       │
└───────────────────────────────────────────────────────────────────────────────────────────┘
```

Design rationale and citations: [docs/RESEARCH.md](docs/RESEARCH.md).
Course project built on this stack (ASE-M-2, Winter Term 2026/27): RouteGuard, see [below](#routeguard-course-project) and [docs/ROUTEGUARD.md](docs/ROUTEGUARD.md).

## Quick start

**Requirements:** a PiCar-X v2.0 on a Raspberry Pi 5 with Raspberry Pi OS Bookworm (64-bit, Python 3.11) and
SunFounder's robot-hat / picar-x / vilib installed as in the PiCar-X docs; the project in
`/home/pi/Documents/project` (the service files use that path). The remaining Python packages:

```bash
cd ~/Documents/project
pip3 install --user --break-system-packages -r requirements.txt   # bounds match the tested set: normally a no-op
./run.sh                 # real car
./run.sh --simulate      # no hardware: simulated sensors and GPS, the full UI
```

**Update:** `git pull`, then `./install_service.sh` (re-installs the unit files and restarts the service).
Check the version in Garage › System or with `curl -s http://127.0.0.1:8080/api/info`. After updating,
work through [docs/RELEASE_CHECKLIST.md](docs/RELEASE_CHECKLIST.md) before relying on the car.

On your phone (same Wi-Fi as the Pi), open:

| Address | Use it for |
|---|---|
| `http://<pi-ip>:8080` | Everything except the items below |
| `https://<pi-ip>:8443` | Voice on the phone, phone GPS and phone compass. Browsers only allow the microphone, GPS and compass on secure pages. Accept the self-signed certificate warning once. |

Use **Add to Home Screen** to install it as a full-screen app. At startup the Pi logs both addresses.

**Start at boot:** run `./install_service.sh`, then follow the logs with `journalctl -u picar-os -f`.
Stop it with `./services.sh stop` (or `sudo systemctl stop picar-os`) before running SunFounder's own examples, since only one program can use the camera and motors at a time.

**Start and stop the services:** `./services.sh start|stop|restart|status|logs [all|os|ros]`. The target `all` (the default) covers PiCar OS plus the ROS 2 bridge if `picar-ros-bridge` is installed; stop takes the bridge down first. Stopping doesn't change whether PiCar OS starts at boot.

## The AI agent

PiCar talks in the first person, sees through its camera, and acts through tools. Every motion it requests goes through the same safety layers as a human driver's.

* **With an Anthropic API key**, PiCar runs on Claude (`claude-opus-5-5`). Add the key in **AI → key icon**; it's stored only on the Pi in `data/secrets.json` with mode 600. You can also set `ANTHROPIC_API_KEY` in the environment.
  * Thinking effort defaults to `low` for quick spoken replies. You can change it in the AI sheet or in Garage › Settings.
  * Server-side refusal fallback (`fallbacks: "default"`) is enabled, so a declined request is retried on Anthropic's recommended fallback model.
  * It can see (`look` sends a camera frame), drive in short steps, run the autopilot modes, navigate to saved places, take photos, change preferences ("I'm in a hurry"), and remember things across sessions.
* **Without a key**, an offline command parser still understands: *explore, follow me, follow the red ball, follow the line, go forward 2 seconds, turn left, back up, look left, what do you see, where am I, save this spot as home, go home, take a photo, battery, faster/slower, stop*.

**Ways to talk to it**

| Where | How |
|---|---|
| Near the car | Turn on **Enable voice input and output** (Garage › Settings), press **Talk** and say *"explore the room"*. Recognition runs offline on the USB microphone and is muted while the car speaks. Voice is off by default; the microphone is only opened while it is on. Always-on listening for "hey car" is a separate opt-in setting, off by default. |
| Phone | Tap the mic in the AI tab or **Ask PiCar** on the Drive tab (HTTPS address). |
| Typing | Type in the AI tab, or tap a quick-prompt chip. |

Replies are spoken by the car with Piper's neural voice (`en_US-ryan-low`), and optionally by the phone too.

## The agent team

PiCar is organised as specialist agents. Each one has a status card under **AI › Agent team**.

| Agent | Job | Runs on |
|---|---|---|
| **Driver** | Talks with you, plans and delegates to the others | **Azure OpenAI** (`gpt-6.1-terra`, deployment `picar-vla`), or Claude with an Anthropic key, otherwise an offline command planner |
| **Perception** | Objects, people, signs, lanes, scene descriptions, reading text | SSD-MobileNet on the IMX500 AI Camera (CPU fallback) + **Azure Vision** |
| **Navigator** | GPS, saved places, place search, walking routes, missions | Phone/USB GPS + **Azure Maps** |
| **Voice** | Push-to-talk (optional "hey car" wake word), speech recognition, speaking | Vosk (offline) + **Azure Speech**, falling back to Piper |
| **Safety** | Collision, edge, traffic and E-stop layers | Deterministic code at 20 Hz. No agent can override it |
| **Energy** | Battery level, charging, protection | Battery monitor |
| **Scout** | Explores on its own, describes and photographs new things, reports back | Explore autopilot + Azure Vision (or the on-car detector) |
| **Pilot (VLA)** | Drives to goals it can see ("drive to the door") with a vision-language-action policy | Azure OpenAI or Claude as the action model, safety layers on top |

Try: *"Hey car, explore and report"*, *"read the sign"*, *"what do you see?"*, *"find the nearest park"*, *"take me to the park"*.

## Azure (works with Azure for Students)

Azure for Students **can't pay for Claude**: Microsoft requires a pay-as-you-go subscription with a card for Claude in Foundry. This subscription *does* have quota for Azure OpenAI models, so the Driver agent runs on **Azure OpenAI `gpt-6.1-terra`** (deployment `picar-vla`), paid from the student credit. It uses the same tools and safety layers as the Claude driver (`picar_os/azure_brain.py`, v1 Chat Completions with function calling and camera images). Choose the brain in Garage › Cloud › *AI brain*: Auto (Claude if a key is set, else Azure, else offline), Azure, Claude or Offline. Azure's own AI services are used too:

| Service | What PiCar does with it | Fallback without it |
|---|---|---|
| Azure AI **Speech** | Natural neural voice (e.g. `en-US-GuyNeural`, `en-IN-PrabhatNeural`). After you press Talk (or say the optional "hey car" wake word), the command itself is transcribed by Azure, which is far more accurate. Nothing is uploaded before that | Piper / espeak voice, Vosk recognition |
| Azure AI **Vision** (Image Analysis 4.0) | Scene captions, details, objects, reading signs (OCR) for "what do you see", "read the sign" and the Scout | On-car SSD-MobileNet object list |
| Azure **Maps** | Search places and addresses near the car, and walking routes along real paths (Route Directions 2025-01-01, `travelMode: walking`), thinned into ~8 m waypoints | Saved places and straight-line waypoints |

**What is provisioned** (re-created on 2026-12-03 with `az`, after the 2026-11-11 resources had been deleted; subscription "Azure for Students", region policy allows only francecentral, swedencentral, spaincentral, austriaeast and uaenorth):

| Resource | Name | Region / SKU |
|---|---|---|
| Resource group | `rg-picar-os` | France Central |
| Azure AI services (Speech, Vision, OpenAI) | `picar-os-ai-042c` | France Central, S0 |
| Model deployment (Driver, VLA pilot, RouteGuard mode B) | `picar-vla` = `gpt-6.1-terra` | 100K tokens/min. The only deployment: the earlier `picar-brain` (`gpt-5.4-mini`) was deleted, so there is no second Azure model to fall back to |
| Azure Maps | `picar-os-maps-042c` | Global, Gen2 (G2). Created later on 2026-12-03; France Central is not offered for Maps. To re-create it: `az maps account create -n <name> -g rg-picar-os --sku G2 --kind Gen2 --accept-tos` |

Tested live on 2026-12-03 through PiCar OS's own clients: speech synthesis and recognition, scene captioning, the VLA pilot and a driver tool call on `picar-vla`. Place search was tested only on the earlier, deleted Maps account; press Garage › Cloud › **Test maps** to check the new one.

**Costs:** everything is pay-per-use from the student credit. Watch it at [portal.azure.com](https://portal.azure.com) › Cost Management. Cost-saving switches: *AI brain* → Offline, *Speak with the Azure voice* off, *Describe scenes with Azure Vision* off. To delete everything: `az group delete -n rg-picar-os`. PiCar then falls back to its offline agents.

**Manual setup for a different subscription (about 10 minutes):** Garage › **Cloud** has step-by-step instructions.
1. In [portal.azure.com](https://portal.azure.com) create an **Azure AI services** resource in **East US** (captions need a supported region). Copy KEY 1, the Endpoint and the Region.
2. Create an **Azure Maps** account and copy its Primary Key.
3. Paste them into Garage › Cloud, **Save**, then press **Test speech / Test vision / Test maps**.
4. Turn on *Speak with the Azure neural voice* if you like it.

Keys are stored only on the Pi (`data/secrets.json`, mode 600). The API never sends them to the phone. `AZURE_AI_KEY`, `AZURE_VISION_KEY` and `AZURE_MAPS_KEY` environment variables also work.

> Microsoft has deprecated Image Analysis 4.0, with retirement on 25 Sep 2028. It works until then, and PiCar falls back to the on-car detector if it stops working.

## Battery & charging

The top bar shows a live **battery level** (percentage, with a fill gauge and a bolt while charging). Tap it to open **Garage › Power**.

| Feature | How it works |
|---|---|
| **Charge level (%)** | Pack voltage (Robot HAT ADC A4, ×3 divider) is converted with a 2S Li-ion discharge curve. Voltage dips while driving, so PiCar learns the dip per % of motor speed and corrects for it. Without that, the level would drop every time you accelerate. |
| **Time left / to full** | Measured from the trend over the last 10 minutes, or modelled from the 14.8 Wh pack until enough history exists (shown with ≈). |
| **Charging detection** | The HAT has no "charging" signal, so PiCar infers it from the voltage. Plugging in USB-C makes the voltage jump about 0.1 V and then climb steadily. When it flattens near 8.4 V, the pack is **full**. Unplugging makes it drop. Each event is announced ("Charger connected", "Battery at 80 percent", "Fully charged"). |
| **Charge mode** | Turns on automatically when a charger is detected, as long as nobody is driving. Motors stop, servos centre, and vision pauses to save power and heat. A full-screen ring shows % and time to full. You can **Minimise** it or **Exit**; charging continues either way. |
| **Battery protection** | Below the low level (20%) you get a spoken warning. At critical level (8%), autopilot is switched off and blocked, and speed is capped at 40% so you can still drive to the charger. Optionally, PiCar drives to a saved place called **"charger"** (or "home") by GPS. |
| **History** | Charge-level chart for the last 2 h or 24 h, with charging periods shaded. It's saved to `data/battery_history.json` and survives restarts. Also shows the charge-session count and an estimate of the pack's internal resistance. |
| **Ask PiCar** | "How's your battery?", "Start charging mode", "Go back to the charger" (works offline too). |

**To charge:** plug a 5 V / 3 A USB-C charger into the USB-C port on the **Robot HAT**. The red LED lights while charging and goes off when full. It works with the power switch on or off. Leave the switch **on** if you want to see progress in the app, since the HAT can only measure the battery when it's on. With `--simulate`, Garage › Power has a "Plug in charger (sim)" button for testing.

> The percentage is an estimate from voltage. It's most accurate after the car has been still for a few seconds, and it reads a little high in the first minutes after unplugging.

## GPS navigation

* **Phone as the GPS:** on the Map tab, turn on *Share this phone's GPS* (HTTPS address). If the phone rides on the car, also turn on *Phone is mounted on the car* so its compass gives the car's heading. Without that, heading comes from GPS course over ground while the car is moving.
* **USB GPS module** (e.g. u-blox NEO-6M/M8N): plug it in. `gps_source = auto` detects NMEA on `/dev/ttyUSB*`, `/dev/ttyACM*` and the Robot HAT's UART port (`/dev/ttyAMA0`, needs `dtparam=uart0=on` in `config.txt`).
* **Missions:** tap the map to add waypoints, then **Go**. Use **Save spot** to name places, then say "go home" or tap **Go** on a saved place.
* **Limits:** GPS is accurate to a few metres and works outdoors only. Navigate mode refuses fixes worse than ±25 m and counts a waypoint as reached within 4 m (adjustable).
* **Simulation:** `./run.sh --simulate` starts a simulated GPS at Stanford that moves with the car's commands, so you can test missions on a desk.

## VLA pilot (vision-language-action driving)

Tell the car a goal in plain words and it drives there by looking: **Autopilot → VLA pilot**, type
*"drive to the door and stop in front of it"* and tap **Go**. You can also ask the AI: *"Hey car, go park next to the sofa"*,
and the Driver hands the goal to the Pilot (tool `vla_drive`).

```
 camera frame ─┐
 instruction ──┼─► VLA model (Azure OpenAI gpt-6.1-terra, or Claude) ─► action chunk (JSON, schema-checked)
 sonar, edge, ─┤     ~1 s per step                                   {thought, ≤4 × (speed, steer, seconds),
 overrides,    │                                                       camera pan/tilt, continue|done|impossible}
 last 5 steps ─┘                                                              │
                         VLAMode plays the chunk at 20 Hz  ◄──────────────────┘
                         → traffic rules → collision guard → edge → stuck → battery → E-STOP → motors
```

| Design choice | Why |
|---|---|
| **Hosted VLM as the policy.** Open VLA models (OpenVLA 7B, π0, SmolVLA) need a GPU and are trained for robot arms. | A Pi 5 CPU can't run them at a useful rate. A vision-language model with a strict action schema is the practical VLA on this car (the "VLM-as-policy" approach). |
| **Action chunking + receding horizon.** Each reply is a short plan (≤ 3 s). The next query is sent while it runs, and a new chunk replaces the rest of the old one. | Smooth driving despite ~1 s model latency, the same idea as ACT / π0 action chunks. |
| **Fail-safe: no fresh chunk means stop.** | A slow or lost network stops the car. It never keeps driving blind. |
| **Safety stays in charge.** The hard stopping-distance block applies to the VLA like a human driver, plus TTC, edge, stuck, traffic and E-stop. | The model can be wrong; the 20 Hz layers can't be argued with. Overrides are fed back to the model ("SAFETY OVERRIDES since your last decision…") so it changes plan. |
| **Bounded.** Speed cap (`vla_speed`, default 25 %), time limit (`vla_minutes`, default 3), gives up after 3 model errors, stops on E-stop or when you switch modes. | |
| **Dataset recording** (on by default): every step's frame, observation, prompt, raw reply and action go to `data/vla_episodes/<time>/` (`steps.jsonl`, `0001.jpg`…, `episode.json`). The last 30 episodes are kept. | Evaluate the pilot, or fine-tune or distil a small on-device policy later. |

Settings (Autopilot → VLA pilot → *Pilot settings*): model (Auto = Claude if an Anthropic key is set, else Azure),
top speed, time limit and recording. **Cost:** one image (low detail) and about 1k tokens per step, about 1 step per second.

> The VLA is a demo-grade pilot for a toy car on the floor, not a certified driving system. Start it with space around
> the car and a hand near the STOP button.

## ROS 2

ROS 2 Jazzy runs on the Pi through RoboStack (no OS change, no sudo). `ros/picar_bridge.py` publishes the car's
sensors and camera as standard ROS topics and accepts `/cmd_vel`, `/vla/goal`, mode and E-stop. PiCar OS keeps
the hardware and the safety layers. `pixi run record` saves everything at full rate to MCAP bags.
See [ros/README.md](ros/README.md).

## Autopilot modes

| Mode | Behaviour |
|---|---|
| Explore | Roams. Turns away below the avoid distance and backs up and turns inside the stopping distance. |
| Line follow | Follows dark tape with the 3 floor sensors. Calibrate them first. |
| Lane keep | Follows a dark lane line with the camera (which tilts down), using a PID controller on offset and angle. |
| Follow face / colour | Tracks the target with pan and tilt, steers toward it and keeps the set follow distance. |
| Navigate | Drives through GPS waypoints, with obstacle avoidance taking over when something is in the way. |

**Traffic rules** (autopilot only): stops fully for 2.5 s at a stop sign, then proceeds, and yields to a person standing ahead. Detection uses a COCO model, so treat this as a demo, not a certified system.

## Safety layers

Applied in this order on every tick, for every mode, including the AI:

1. **Traffic rules:** stop signs and pedestrians (autopilot modes).
2. **Collision guard:** forward motion is blocked inside the speed-dependent stopping distance `danger + 0.3 × speed` cm (inspired by RSS), and the car brakes when time-to-collision is under 0.7 s.
3. **Edge guard:** if the floor sensors see "air", the car backs off. Take the *Air* sample on the Calibrate tab first.
4. **Emergency stop:** the red button, or Space on a keyboard. It also cancels the AI agent.
5. **Watchdogs:** manual driving stops if the phone sends no joystick update for 0.6 s. AI moves are limited to 5 s each.
6. **Sensor health:** if the ultrasonic sensor stops responding, every mode except Manual stops moving forward
   and Manual is capped at 30 %. If the object detector delivers nothing (traffic rules on), or the front camera
   delivers no new frame for 2 s (frozen, stalled or not open), autopilot speed is capped at 20 % and a warning
   is shown; vision results (objects, target, lane) are dropped after 1 s without a new frame. A camera that
   freezes without an error is reopened automatically (the Drive view shows "Front camera stalled - reconnecting").

Each intervention is shown on screen with a reason (for example "Yielding to a person (87%)"), logged under Autopilot › Decisions, spoken if narration is on, and reported back to the AI agent.

**Motor fail-safe.** The Robot HAT keeps driving the motors at their last speed even if PiCar OS stops. So the motor controller is reset (through its reset pin, not I2C) when:

- the control loop freezes for 1.5 s while the car is moving, or for 8 s at any time. PiCar OS then exits and systemd restarts it. Each event is logged in `data/failsafe.log`.
- the whole process freezes. systemd's `WatchdogSec=10` kills it.
- PiCar OS exits for any reason. `ExecStopPost` runs `tools/motor_stop.py`.
- PiCar OS shuts down (also when started by hand: Ctrl+C, a closed SSH terminal). The control loop and motors are
  stopped first; if the rest of the shutdown hangs for 6 s, the motor controller is reset before the process exits.
- the Pi boots. `picar-motor-stop.service` stops a car that kept running through a brownout reboot.

Run `./install_service.sh` again after updating to install the fail-safe. To stop the motors by hand, run `python3 tools/motor_stop.py`.

## Hardware notes from testing

* **Cooling: a Pi 5 needs a fan or heatsink.** On this car the CPU sat at 82–86 °C even when idle, and the firmware reported soft throttling. PiCar OS includes a thermal governor: perception normally runs at 3 Hz, or 8 Hz while an autopilot mode or the AI needs vision. Above 78 °C it is capped at 4 Hz; above 83 °C it drops to 1 Hz and object detection pauses. Fit the official Active Cooler to get full vision.
* **Rear camera:** an OV5647 faces backwards (front = IMX500). Tap the rear-camera button on the Drive view, or just reverse: the view switches to the rear camera and back 1.5 s after you stop. The picture is mirrored like a rear-view mirror. The rear camera only runs while someone watches it, to spare the CPU. The stock OV5647 colour tuning turns this module blue, so it uses fixed colour gains (Garage › Settings › Rear camera). Cameras are picked by sensor model, so start-up order can't swap them.
* **Camera:** the car carries the Raspberry Pi AI Camera (Sony IMX500). Object detection runs on the sensor itself (stock SSD-MobileNetV2, `ai_camera_detection`), with the CPU detector as a fallback. RouteGuard loads its own YOLO11n network there instead (`rg_detector = routeguard`, restart to apply).
* **Battery switch:** if the battery reads 0 V, the app shows **OFF** and warns you. The Pi is then on USB power, so the motors, servos, speaker amplifier and ultrasonic sensor won't work.
* **Charging offset:** while charging, the voltage reads high by the charger's current × internal resistance. On this car, with a phone charger, that was measured at 0.08 V. The monitor learns it from each plug-in and unplug, so the percentage stays honest.
* **Battery pack:** 2 × 18650 Li-ion, 2000 mAh, 14.8 Wh, 8.4 V full, with over-discharge cut-off at 6.0 V (SunFounder Robot HAT V4 docs).
* **Calibration:** use Garage › Calibrate (servo trims, motor direction, floor sensors). It writes the same `/opt/picar-x/picar-x.conf` that SunFounder's scripts use.

## RouteGuard (course project)

RouteGuard (ASE-M-2, Winter Term 2026/27) turns the car into a small courier: it follows a taped
route from Station A to Station B, detects pedestrians, barriers, parcels, station markers and a
junction marker with a six-class **YOLO11n running on the IMX500**, confirms detections over
several frames, and runs a mission state machine (yield, wait at a barrier, look left and right at
a junction, stop at the destination). At junctions and ambiguous events a decision mode is asked
while the car is stopped: **A** local rules (offline), **B** Azure OpenAI (`picar-vla`,
gpt-6.1-terra) or **C** our own fusion MLP on Azure ML, both through an authenticated gateway.
Every decision still passes the safety layers above; the cloud never sets speed or steering.

Start a mission in **Autopilot › RouteGuard mission**: pick the decision mode (locked while a
mission runs) and the target, press **Start mission**. The panel shows the state, confirmed tracks,
the last decision with its latency and validator result, the self-check and a link to the session
log (`data/routeguard/<session>/`).

| Document | Contents |
|---|---|
| [docs/ROUTEGUARD.md](docs/ROUTEGUARD.md) | Architecture, data flow, component → file map, API, week-by-week runbook, stopping-distance calibration, demo checklist, safety rules |
| [training/README.md](training/README.md) | Record, label, split, train, export to the IMX500, thresholds |
| [cloud/README.md](cloud/README.md) | Gateway, modes B and C, device tokens, deploy and tear down |
| [evaluation/README.md](evaluation/README.md) | Q1–Q5 evaluation, result files, reporting rules |
| [docs/COVLA_TRAINING.md](docs/COVLA_TRAINING.md) | CoVLA pre-training of the small driving policy: method, results, limits (the weights are not published) |
| [docs/presentation/OUTLINE.md](docs/presentation/OUTLINE.md) | Presentation outline; every number is a placeholder pointing at its result file |
| [docs/AI_TOOL_STATEMENT.md](docs/AI_TOOL_STATEMENT.md) | Draft statement on AI tool use (team sections to complete) |
| [docs/RouteGuard_Complete_Project_Proposal.pdf](docs/RouteGuard_Complete_Project_Proposal.pdf) | Proposal, revision 4 (corrected 30 December 2026: PiCar OS version and the mode B model) |

## Security: PIN and host names

**PIN (optional, off by default).** Without a PIN anyone on your Wi-Fi can drive the car. With one, every
control action (POST/PUT/DELETE under `/api/`) needs it; the app asks once and remembers it. Use 6 or more
digits and keep it out of the repository with a systemd override:

```bash
sudo systemctl edit picar-os        # add the two lines below, save, then: sudo systemctl restart picar-os
# [Service]
# Environment=PICAR_OS_PIN=<your 6+ digit PIN>
```

By hand: `PICAR_OS_PIN=<pin> ./run.sh`. Local users can read the value with `systemctl show`.
5 different wrong PINs from one address lock it out for 60 s (HTTP 429). **Turning the E-stop on never needs
the PIN**, so anyone at the app can stop the car; releasing it does. Viewing (camera, status) needs no PIN.

**Host names (`PICAR_OS_ALLOWED_HOSTS`).** Against DNS rebinding, the app only answers requests addressed to an
IP address, a single-label name (`raspberrypi`) or a local name (`*.local`, `*.lan`, `*.home`, `*.home.arpa`,
`*.internal`, `*.localdomain`, `*.localhost`, `*.fritz.box`); other names get HTTP 403. To use another name
(dynamic DNS, reverse proxy), list it: `Environment=PICAR_OS_ALLOWED_HOSTS=car.example.org,other.name`
(`*` turns the check off). Every control request must also be JSON from the app's own origin, and bodies are
limited to 1 MiB.

## Known limitations

- Hardware-dependent safety features (camera stall recovery, frozen-camera speed cap, shutdown motor stop,
  voice switch) are covered by simulated tests; confirm them on the car with
  [docs/RELEASE_CHECKLIST.md](docs/RELEASE_CHECKLIST.md).
- A camera stuck inside its driver may stay busy until PiCar OS restarts; the app keeps retrying.
- GPS works outdoors only (a few metres accuracy); GPS heading needs about 4 m of driving first.
- The battery percentage is estimated from voltage.
- See [CHANGELOG.md](CHANGELOG.md) for the full list.

## Development

Architecture: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). The roadmap is in [docs/PLAN.md](docs/PLAN.md).

```bash
python3 -m venv --system-site-packages ~/.venvs/picar-test     # sees the car's packages, changes nothing system-wide
~/.venvs/picar-test/bin/pip install -r requirements-dev.txt
~/.venvs/picar-test/bin/python -m pytest                       # ~660 hardware-free tests (cloud/model calls mocked)
./run.sh --simulate --port 8090 --https-port 0                 # UI work without the car (next to the running service)
```

Tests that need optional packages (FastAPI and PyTorch for the RouteGuard cloud) skip without them. GitHub
Actions runs the same suite on every push (`.github/workflows/tests.yml`).

```
picar_os/
  hardware.py    Picarx wrapper: I2C lock, change-only writes, sonar thread, calibration
  camera.py      Picamera2 capture by sensor model (front IMX500, rear OV5647 on demand); MJPEG only while watched
  perception.py  SSD-MobileNet detector, lane detector, face/colour tracking, thermal governor
  vision.py      face (Haar) and colour (HSV) detectors
  modes.py       behaviours + PID + GPS navigation + AI manoeuvres + VLA chunk playback
  brain.py       20 Hz loop: sense → behave → safety layers → act; battery policy; telemetry & events
  battery.py     state of charge, load-sag learning, charging/full detection, estimates, history
  azure.py       Azure Speech (TTS/STT), Vision (Image Analysis 4.0), Maps (geocode, walking routes)
  azure_brain.py Driver agent on Azure OpenAI (same tools as the Claude driver)
  scout.py       Scout agent: autonomous exploration with observations, photos and a spoken report
  vla.py         VLA pilot: camera + instruction -> action chunks (Azure OpenAI / Claude), episode recording
  secrets.py     API keys in data/secrets.json (600), never returned by the API
  gps.py         geodesy, NMEA parser, phone/serial/sim sources, places, missions
  speech.py      Piper/espeak speech queue, Vosk "hey car" listener
  agent.py       Claude tool-use agent, offline intent parser, memory, conversation log
  settings.py    validated, persisted settings (data/settings.json)
  system.py      Pi health, photos, power
  server.py      Flask API, HTTP + HTTPS (self-signed cert in data/tls/)
  fusion.py      EKF pose estimate (commanded motion + GPS + compass) - tested, not yet wired into the brain
  mapping.py     sonar occupancy grid ("miniature lidar") - tested, not yet wired into the brain
  routeguard/    RouteGuard course project: contract, tracker, mission, rules, cloud client, inspector, mode (PiCar OS adapter)
training/        RouteGuard dataset, training, IMX500 export, thresholds
cloud/           RouteGuard gateway (modes B/C) and fusion model
evaluation/      RouteGuard evaluation harness (Q1-Q5)
ros/             ROS 2 Jazzy (RoboStack/pixi) workspace: picar_bridge.py, picar_ros_util.py, pixi.toml
web/             index.html · style.css · app.js · scene.js (AR overlay + top-down scene)
docs/            RESEARCH.md - literature and design rationale
                 RouteGuard_Complete_Project_Proposal.pdf - course project proposal
                 ASE_M100_project_work.pdf - course brief and requirements
                 build/ - scripts that regenerate both PDFs; archive/ - superseded versions
```

### API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/state` | Telemetry, perception, GPS, mission, agent and voice status, events, camera health (`frame_age`, `stale`, `stalled`, `stalls`), `version`, `app_started` |
| POST | `/api/mode` | `{"mode": "manual\|avoid\|line\|lane\|follow_face\|follow_color\|navigate"}` |
| POST | `/api/drive` · `/api/look` · `/api/estop` | Manual control |
| POST | `/api/agent/message` | `{"text": "...", "source": "chat"}`; read replies from `GET /api/agent/log?since=` |
| POST | `/api/gps` · `/api/compass` | Phone position and heading |
| GET/POST | `/api/mission` · `/api/places` | Waypoints and saved places |
| GET/POST | `/api/settings` | Validated settings |
| GET | `/api/battery` | Charge level, state, estimates, 24 h history |
| GET/POST | `/api/cloud` · POST `/api/cloud/test` | Azure configuration (keys write-only) · `{"service": "speech\|vision\|maps"}` |
| GET | `/api/agents` | Status of every agent |
| GET/POST | `/api/scout` | `{"action": "start", "minutes": 3}` / `{"action": "stop"}` |
| GET/POST | `/api/vla` | VLA pilot status and recent steps · `{"action": "start", "instruction": "drive to the door", "minutes": 3}` / `{"action": "stop"}` |
| GET · POST | `/api/maps/search?q=` · `/api/maps/route` | Azure Maps place search · walking route → mission |
| POST | `/api/battery/charge_mode` · `/api/battery/return_home` | `{"on": true}` · drive to "charger"/"home" |
| GET | `/stream.mjpg` · `/snapshot.jpg` | Camera; add `?cam=rear` for the rear camera |
| GET · POST | `/api/routeguard/status` · `/start` · `/stop` · `/mode` · `/token`, GET `/api/routeguard/events?session=` | RouteGuard mission (see [docs/ROUTEGUARD.md](docs/ROUTEGUARD.md#http-api)) |
