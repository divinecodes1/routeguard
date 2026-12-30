# Research notes: from full-size autonomy to a 1/14-scale car

This document records the literature behind PiCar OS's design and where each idea shows up in the code. The aim was to copy the architecture of real autonomous vehicles where it transfers to a small car with an ultrasonic sensor, three floor sensors, one camera and a Raspberry Pi 5. Where it doesn't transfer, the limits are stated.

> **Method:** Google Scholar blocks automated queries with a CAPTCHA, so the sources were found by web search and checked against arXiv, IEEE, PMLR and the authors' pages. The original full texts were not reviewed in depth. Treat the summaries below as design pointers, not literature reviews.

## 1. System architecture

| Source | Idea | In PiCar OS |
|---|---|---|
| Yurtsever, Lambert, Carballo, Takeda, *A Survey of Autonomous Driving: Common Practices and Emerging Technologies*, IEEE Access 8 (2020) 58443–58469, [arXiv:1906.05113](https://arxiv.org/abs/1906.05113) | The modular pipeline used across the field: localisation → perception → planning → control, plus human-machine interfaces. | `perception.py` → `modes.py` (planning/behaviour) → `brain.py` (safety and arbitration) → `hardware.py` (control). The phone app is the HMI. |
| Thrun et al., *Stanley: The Robot that Won the DARPA Grand Challenge*, J. Field Robotics 23(9) (2006) 661–692, doi:10.1002/rob.20147 | Software built from many probabilistic, learned components running at different rates. | Separate threads at separate rates: camera at 20 fps, perception at 3 Hz (8 Hz while autopilot or the agent needs vision; 4 Hz or 1 Hz when the CPU is hot), sonar at about 20 Hz, control loop at 20 Hz, AI agent at seconds per turn. The simulator starts at Stanford as a nod to Stanley. |
| Brooks, *A robust layered control system for a mobile robot*, IEEE J. Robotics & Automation RA-2(1) (1986) | Subsumption: higher-priority layers override lower ones, so safety doesn't depend on the planner being right. | `Brain.tick` applies, in order: behaviour → traffic rules → collision guard → edge guard → emergency stop. The AI agent sits *above* the behaviour layer and can't bypass any of them. |

## 2. Safety

| Source | Idea | In PiCar OS |
|---|---|---|
| Shalev-Shwartz, Shammah, Shashua, *On a Formal Model of Safe and Scalable Self-driving Cars* (RSS), [arXiv:1708.06374](https://arxiv.org/abs/1708.06374) (2017) | A white-box, interpretable safety model. The required safe longitudinal distance grows with speed, and safety should be model-based rather than only statistical. | `modes.stopping_distance(cfg, speed) = danger_distance + 0.3·speed`. The collision guard and the Explore mode both use it, so they can't disagree and deadlock. This is a simplification of RSS, not an implementation of it. |
| Time-to-collision (a standard measure in automotive safety) | Brake when the time to impact falls below a threshold, not only when the gap is small. | The brain median-filters the ultrasonic reading, estimates closing speed, and brakes when TTC is under 0.7 s. |
| Explainability (see DriveLM in §4) | People trust an autonomous system more when it says *why* it acted. | Every intervention is logged with its layer and reason. It's shown as the "decision" chip and decision log, spoken by the narrator, and returned to the AI agent so it can explain honestly. |

## 3. Perception and control

| Source | Idea | In PiCar OS |
|---|---|---|
| Paull et al., *Duckietown: An open, inexpensive and flexible platform for autonomy education and research*, ICRA 2017, pp. 1497–1504, doi:10.1109/ICRA.2017.7989179 | Real autonomy on a monocular camera and a Raspberry Pi: lane following, obstacle handling, signs. | The Lane keep mode uses classical computer vision (Otsu threshold → contour → fitted line) for cross-track and heading error, then a PID controller. Stop-sign handling is in the traffic-rules layer. |
| Liu et al., *SSD: Single Shot MultiBox Detector*, ECCV 2016; Howard et al., *MobileNets*, [arXiv:1704.04861](https://arxiv.org/abs/1704.04861) (2017) | Single-stage detection on a lightweight backbone, fast enough for embedded CPUs. | `ObjectDetector` runs the SSD-MobileNet COCO model shipped with SunFounder's vilib (`/opt/vilib/detect.tflite`) on the Pi's CPU. Detections feed the traffic rules, the AR overlay, the top-down scene and the agent. The car's camera is the IMX500 AI Camera, but PiCar OS doesn't use its on-sensor inference yet; the RouteGuard course project does (see §6). |
| Viola & Jones, *Rapid object detection using a boosted cascade of simple features*, CVPR 2001 | Haar-cascade face detection. | Follow face mode, via OpenCV's frontal-face cascade (`models/`). |
| Paden, Čáp, Yong, Yershov, Frazzoli, *A Survey of Motion Planning and Control Techniques for Self-driving Urban Vehicles*, IEEE T-IV (2016), [arXiv:1604.07446](https://arxiv.org/abs/1604.07446); Coulter, *Implementation of the Pure Pursuit Path Tracking Algorithm*, CMU-RI-TR-92-01 (1992) | Geometric path tracking: steer in proportion to the heading error toward a target point. | `NavigateMode` steers by `k · wrap180(bearing_to_waypoint − heading)`. That's a heading-error tracker in the pure-pursuit family; with GPS at metre-level accuracy and no odometry, a full look-ahead controller wouldn't help. The GPS simulator uses a kinematic bicycle model. |
| Bojarski et al. (NVIDIA), *End to End Learning for Self-Driving Cars* (PilotNet), [arXiv:1604.07316](https://arxiv.org/abs/1604.07316) (2016) | A CNN that maps camera pixels straight to steering, trained on human driving. | **Not implemented, deliberately.** End-to-end driving needs hours of recorded driving per environment and a GPU to train. The modular stack is explainable and works out of the box. Logging joystick and camera pairs for PilotNet-style behavioural cloning is a natural next step (see §6). |
| O'Kelly, Zheng, Karthik, Mangharam, *F1TENTH: An Open-source Evaluation Environment for Continuous Control and Reinforcement Learning*, PMLR 123 (NeurIPS 2019 Competition track) 77–89 | Small-scale vehicles as safe, cheap testbeds, with simulators beside the hardware. | `--simulate` runs the full stack (brain, GPS missions, agent, UI) without hardware. The hardware-free test suite (`tests/`, about 700 tests) covers the safety layers, planners, battery logic, API and (mocked) Azure services. |

## 4. Language models as the driver's "deliberative" layer

| Source | Idea | In PiCar OS |
|---|---|---|
| Cui et al., *Personalized Autonomous Driving with Large Language Models: Field Experiments* (Talk2Drive), IEEE ITSC 2024, [arXiv:2312.09397](https://arxiv.org/abs/2312.09397) | A cloud LLM turns spoken commands, including indirect ones like "I'm in a hurry", into vehicle programs. A memory of past preferences reduced driver takeovers in field tests. | Voice and text go to the Driver agent, which runs on Claude (`claude-opus-5-5`) when an Anthropic key is set, or on Azure OpenAI `gpt-6.1-terra` (deployment `picar-vla`) on the student subscription (`ai_brain = auto` picks Claude first, then Azure, then the offline parser). It calls tools such as `set_preference`, `set_autopilot` and `drive`. The `remember` tool keeps persistent notes (`data/agent_memory.json`) that go into later prompts. "Hurry" and "slow down" also work offline. |
| Ahn et al., *Do As I Can, Not As I Say* (SayCan), [arXiv:2204.01691](https://arxiv.org/abs/2204.01691) (2022); Liang et al., *Code as Policies*, [arXiv:2209.07753](https://arxiv.org/abs/2209.07753) (ICRA 2023) | The LLM picks among *grounded skills* the robot can actually perform, instead of producing raw motor commands. | The agent's tools are the car's skills, each bounded: `drive` lasts at most 5 s and is capped at the manual top speed, and autopilot modes are named behaviours. Reactive control stays at 20 Hz in the brain. |
| Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models*, [arXiv:2210.03629](https://arxiv.org/abs/2210.03629) (ICLR 2023) | Interleave reasoning, acting and observing. | The system prompt asks for short moves followed by `look` or `get_status`. Tool results report what actually happened, including safety interventions. |
| Surveys: *LLM4Drive* ([arXiv:2311.01043](https://arxiv.org/abs/2311.01043)); *Vision Language Models in Autonomous Driving* ([arXiv:2310.14414](https://arxiv.org/abs/2310.14414)); *Applications of Large Scale Foundation Models for Autonomous Driving* ([arXiv:2311.12144](https://arxiv.org/abs/2311.12144)); *Multi-Agent Autonomous Driving Systems with LLMs* ([arXiv:2502.16804](https://arxiv.org/abs/2502.16804)) | LLMs are used for decision-making (LanguageMPC), planning (GPT-Driver), explainable question answering (DriveLM) and memory and reflection (DiLu). Latency and reliability rule them out of the fast control loop. | The LLM is advisory and conversational. Hard real-time safety stays in deterministic code, and the agent sees camera frames through `look` (vision-language). |

## 5. What transfers, and what doesn't

The following carry over to this car honestly: the layered safety architecture, explainable interventions, speed-dependent stopping distance, TTC braking, stop-sign and pedestrian rules (with a COCO detector, not a certified one), lane keeping with a PID controller, a GPS waypoint mission, and a supervised LLM agent with memory.

These don't carry over:
- **Localisation.** Real AVs fuse lidar, HD maps, RTK-GNSS and IMU to centimetre accuracy. Phone or USB GPS is accurate to 3–10 m and only works outdoors. Navigate mode refuses fixes worse than ±25 m and arrives within a 4 m radius by default.
- **Range sensing.** There's one ultrasonic beam (about ±15°, 2–300 cm) and no side or rear sensing. Objects seen by the camera are placed in the top-down view with a size heuristic, which is only an estimate.
- **Odometry.** The car has no wheel encoders. Heading comes from the phone's compass (if mounted on the car) or from GPS course over ground while moving.
- **Certification.** Nothing here is safety-certified. It's an educational prototype for a toy-scale car.

## 6. Next steps the literature suggests

1. **Behavioural cloning (PilotNet):** record `(frame, steer, speed)` while you drive manually, train a small CNN off-board, and run it as a mode under the same safety layers.
2. **Sensor fusion:** a Kalman filter combining GPS, phone IMU or compass, and commanded motion would smooth position and heading between GPS fixes. *Status:* `picar_os/fusion.py` implements an EKF (kinematic bicycle model, GPS chi-square gating), and has unit tests, but nothing calls it yet.
3. **Scanning sonar:** mount the ultrasonic sensor on the pan servo to build a local occupancy grid, like a miniature lidar. *Status:* `picar_os/mapping.py` implements a log-odds sonar grid (Elfes 1989), and has unit tests, but it isn't wired in and the `sonar_on_pan` setting it expects doesn't exist yet.
4. **Map-based routing:** plan over OpenStreetMap footpaths (A*) instead of straight-line waypoints.
5. **On-sensor detection (IMX500):** run a quantized YOLO11n detector on the AI Camera itself, so detection no longer competes with the CPU and the thermal governor. This is the RouteGuard course project (`docs/RouteGuard_Complete_Project_Proposal.pdf`), which also adds smoothing over frames and a confidence threshold chosen from the precision/recall curve.
