# Driving VLAs/VLMs and Language/Visual Navigation Foundation Models: lessons for a small language-goal robot car (survey as of Nov 2026)

Scope note: Items marked **[verified]** were checked against the primary source (arXiv HTML/abstract) during this research session. Items marked **[bg]** come from the researcher's prior knowledge of the paper. The arXiv link points to the primary source, but the specific number was not re-fetched this session, so the report writer should treat it as lower confidence. Secondary aggregator figures are labelled as such.

---

## Q1. Driving VLA/VLM architectures and action output spaces (DriveVLM, EMMA, OpenDriveVLA, LMDrive, DriveLM, Senna, AutoVLA, ORION, DriveGPT4, GPT-Driver, Alpamayo-R1, SimLingo/CarLLaVA, ReCogDrive, 2025-2026 work)

### Takeaway
The field has largely stopped having the VLM emit raw controls as free text. The 2025-2026 consensus is a VLM backbone that does the reasoning (scene description, meta-actions, chain of thought), with actions produced by either (a) a dedicated continuous action head (regression, diffusion or flow-matching "action expert") that outputs trajectory waypoints, or (b) discrete trajectory tokens. Language or meta-action outputs ("slow down, turn left") feed a classical or learned planner in "dual-system" designs. NVIDIA's open Alpamayo-R1 (Nov 2025, "Alpamayo 1" at CES 2026) is the flagship example: reasoning text plus a flow-matching trajectory decoder at 99 ms.

### Cited Findings
**Taxonomy (survey, Dec 2025 / rev. Jan 2026)**
- The survey "VLA Models for Autonomous Driving: Past, Present, and Future" (arXiv 2512.16760) splits the field into **End-to-End VLA** (one model does perception, reasoning and planning, with textual or numerical action generators) and **Dual-System VLA** (a VLM does slow deliberation and a planner does fast, safety-critical execution, through explicit action guidance or implicit representation transfer). It names four action-head types: Language Head (LH), Regression (REG), Trajectory Selection (SEL) and Trajectory Generation (GEN). [verified] — [arXiv 2512.16760](https://arxiv.org/html/2512.16760)
- Per-model classification from that survey's Table 3 [verified], as backbone / head / output:
  - DriveGPT4: CLIP+LLaMA-2 / LH / description + **control** text.
  - DriveLM: BLIP-2+LLaMA / LH / meta-action + trajectory.
  - LMDrive: LLaMA/Vicuna+ResNet / REG / **control**.
  - ORION: EVA-02+Vicuna-1.5 / GEN / description + trajectory.
  - SimLingo: InternViT+Qwen2 / REG / control + trajectory.
  - AutoVLA: Qwen2.5-VL / LH (action tokens) / trajectory.
  - DriveMoE: PaliGemma / GEN / control.
  - DriveVLM (dual): QwenVL / REG / description + trajectory.
  - OpenDriveVLA: Qwen2.5+BEVFormer / LH / control + trajectory.
  - EMMA: Gemini / LH / description + trajectory (as text).
  - AdaThinkDrive: InternVL3 / REG / description + trajectory + meta-action.
  - Alpamayo-R1: Cosmos-Reason1 / REG / description + control + trajectory.
  - LeapAD (dual): QwenVL / LH / control + trajectory.

  — [arXiv 2512.16760](https://arxiv.org/html/2512.16760)
- An earlier survey, "A Survey on VLA Models for Autonomous Driving" (arXiv 2506.24044, ICCV 2025 workshop), has a companion "Awesome-VLA4AD" repo. — [arXiv 2506.24044](https://arxiv.org/html/2506.24044v1); [ICCV 2025W](https://openaccess.thecvf.com/content/ICCV2025W/WDFM-AD/html/Jiang_A_Survey_on_Vision-Language-Action_Models_for_Autonomous_Driving_ICCVW_2025_paper.html). A curated list tracking 2026 driving-VLA preprints is at [worldbench/awesome-vla-for-ad](https://github.com/worldbench/awesome-vla-for-ad).

**Alpamayo-R1 / Alpamayo 1 (NVIDIA, arXiv 2511.00088, Nov 2025)** [verified]
- Architecture: Cosmos-Reason VLM backbone plus a flow-matching (diffusion-family) "action expert" trajectory decoder. The paper reports scaling from 0.5B to 7B with consistent gains, and the HF checkpoint is named "Alpamayo-R1-10B". The exact total is ambiguous across sources: Introl's blog says the base is Cosmos-Reason1-7B. — [arXiv 2511.00088](https://arxiv.org/html/2511.00088v2); [Introl blog](https://introl.com/blog/nvidia-physical-ai-alpamayo-cosmos-neurips-2025)
- Inputs: multi-camera images over multiple timesteps plus ego-motion history (2 s). Output: a **6.4 s trajectory at 10 Hz (64 waypoints of x, y, yaw)**. — [arXiv 2511.00088](https://arxiv.org/html/2511.00088v2)
- **Output-representation finding:** the authors found that training directly on raw position waypoints is sensitive to sensor noise and slows convergence. They instead predict **acceleration and curvature per step under unicycle dynamics (Δt = 0.1 s)**, integrated into a trajectory. During training, actions are also discretized into 128 tokens; inference uses the continuous flow-matching decoder. — [arXiv 2511.00088](https://arxiv.org/html/2511.00088v2)
- Reasoning: "Chain of Causation" (CoC) dataset of decision-grounded causal reasoning traces. About 10% is human-labelled; the rest is auto-labelled with GPT-5. Training runs SFT, then RL (GRPO) with rewards for reasoning quality (from LRM critics), reasoning-action consistency and trajectory quality. — [arXiv 2511.00088](https://arxiv.org/html/2511.00088v2)
- Results: up to 12% better planning accuracy on hard cases vs a trajectory-only baseline; 35% lower close-encounter rate in closed-loop simulation; RL improves reasoning quality by 45% and reasoning-action consistency by 37%; **99 ms end-to-end latency**, with on-vehicle urban road tests. — [arXiv 2511.00088](https://arxiv.org/abs/2511.00088v2)
- Latency breakdown (secondary, unverified): 99 ms on an RTX 6000 Pro Blackwell = vision encoding 3.4 ms + prefill 16.5 ms + **reasoning decode 70 ms** + flow matching 8.75 ms. — [Emergent Mind summary](https://api.emergentmind.com/topics/alpamayo-r1-ar1)
- Open: weights at huggingface.co/nvidia/Alpamayo-R1-10B, inference code at github.com/NVlabs/alpamayo. — [arXiv 2511.00088](https://arxiv.org/abs/2511.00088v2)

**DriveVLM / DriveVLM-Dual (Tsinghua + Li Auto, arXiv 2402.12289, Feb 2024)** [bg]
- A VLM runs a chain of scene description, then scene analysis, then hierarchical planning: meta-actions, then decisions, then coarse waypoints. **DriveVLM-Dual** passes the VLM's low-frequency coarse trajectory to a classical/learned fast planner (e.g. VAD-style) that refines it at high frequency. It was deployed on a production vehicle. — [arXiv 2402.12289](https://arxiv.org/abs/2402.12289)

**EMMA (Waymo, arXiv 2410.23262, Oct 2024)** [bg]
- Built on Gemini. Everything is expressed as text: future ego waypoints are written as plain-text coordinates, and the same model also outputs 3D detections and road graph as text. Camera-only. Reported SOTA motion planning on nuScenes and strong WOMD results. The paper's own limitations: few image frames, no LiDAR/radar, and computational expense for real-time deployment. Not open. — [arXiv 2410.23262](https://arxiv.org/abs/2410.23262)

**GPT-Driver (arXiv 2310.01415, 2023)** [bg]
- Reformulates planning as language modelling: GPT-3.5 is fine-tuned to output trajectory waypoint coordinates as text after a prompt-reasoning-finetune chain on nuScenes (open-loop). Hosted OpenAI model, not open. — [arXiv 2310.01415](https://arxiv.org/abs/2310.01415)

**DriveGPT4 (arXiv 2310.01412)** [bg]
- A video LLM that outputs explanations plus low-level control predictions (speed, turning angle) as text tokens, trained on BDD-X. Open-loop only. — [arXiv 2310.01412](https://arxiv.org/abs/2310.01412)

**LMDrive (CVPR 2024, arXiv 2312.07488)** [bg]
- The first language-guided closed-loop end-to-end driving agent in CARLA. A LLaMA-7B-class LLM with multi-view camera and LiDAR encoders regresses **waypoints**, which a PID controller tracks. It introduced the LangAuto benchmark and ~64k instruction-following clips. Open code/weights. — [arXiv 2312.07488](https://arxiv.org/abs/2312.07488)

**DriveLM (ECCV 2024, arXiv 2312.14150)** [bg]
- Graph VQA (perception, prediction, planning, behavior, motion). Outputs meta-behaviors and then trajectories. Datasets: DriveLM-nuScenes and DriveLM-CARLA. — [arXiv 2312.14150](https://arxiv.org/abs/2312.14150)

**Senna (arXiv 2410.22313)** [bg]
- A dual design: the Senna-VLM outputs **natural-language meta-actions** (lateral and longitudinal decisions) that condition an end-to-end planner (Senna-E2E), which outputs trajectories. Its stated rationale is that VLMs are poor at precise numeric trajectory prediction but good at high-level decisions. — [arXiv 2410.22313](https://arxiv.org/abs/2410.22313)

**OpenDriveVLA (arXiv 2503.23463, 2025)** [bg]
- Open Qwen2.5-VL-based driving VLA with hierarchical vision-language alignment and agent-env-ego interaction. Autoregressively outputs trajectory/control tokens. nuScenes open-loop. — [arXiv 2503.23463](https://arxiv.org/abs/2503.23463)

**AutoVLA (UCLA, arXiv 2506.13757, 2025)** [bg]
- Qwen2.5-VL with **discrete physical action tokens** (a trajectory codebook). Supports fast thinking (direct action) and slow thinking (CoT then action), trained with SFT plus GRPO RFT that also penalizes unnecessary reasoning length. — [arXiv 2506.13757](https://arxiv.org/abs/2506.13757)

**ORION (arXiv 2503.19755, 2025)** [bg]
- QT-Former long-term history queries, a Vicuna LLM for reasoning, and a generative (VAE/diffusion) planner conditioned on a planning token. Output is a trajectory. — [arXiv 2503.19755](https://arxiv.org/abs/2503.19755)

**SimLingo / CarLLaVA (Wayve/Tübingen; CVPR 2025, arXiv 2503.09594; CarLLaVA arXiv 2406.10165)** [bg]
- Camera-only. InternVL2-1B-class backbone (InternViT + Qwen2-0.5B, per the survey table). Outputs **disentangled path waypoints (geometric, speed-independent) plus speed waypoints**. CarLLaVA won the CARLA Leaderboard 2.0 challenge (2024). SimLingo adds "Action Dreaming" for language-action alignment. Open code. — [arXiv 2503.09594](https://arxiv.org/abs/2503.09594); [arXiv 2406.10165](https://arxiv.org/abs/2406.10165)

**ReCogDrive (arXiv 2506.08052, 2025)** [bg]
- A VLM with a diffusion planner, trained in 3 stages (driving QA, imitation, diffusion-planner RL). Strong NAVSIM results (see Q3). — [arXiv 2506.08052](https://arxiv.org/abs/2506.08052)

**2026 work found**
- **"Think at 5 Hz, Act at 20 Hz"** (arXiv 2607.15621, 17 Jul 2026; U. Tokyo/TIER IV/Huawei) [verified]: a frozen 7B LMDrive backbone is the slow system at ~5 Hz. A lightweight transformer "Action Expert" runs every 50 ms tick (20 Hz), cross-attending to the slow model's cached KV plus the newest camera tokens, ego state and target waypoint. It regresses waypoints. — [alphaXiv 2607.15621](https://www.alphaxiv.org/abs/2607.15621)
- **BLUE** (arXiv 2606.08684, Jun 2026): "Toward Better Language Use in Efficient VLA Models for Autonomous Driving". Only the title and abstract were found in search; details were not read. — [arXiv 2606.08684](https://arxiv.org/pdf/2606.08684)
- **VLDrive** (arXiv 2511.06256): lightweight MLLMs for efficient language-grounded driving. Title only; not read in detail. — [arXiv 2511.06256](https://arxiv.org/html/2511.06256v1)
- Other 2026 driving-VLA papers seen in search results (titles only, not read): LinkVLA / "Unifying Language-Action Understanding and Generation" ([arXiv 2603.01441](https://arxiv.org/pdf/2603.01441)), LaST-VLA ([arXiv 2603.01928](https://arxiv.org/pdf/2603.01928)), DriveFine masked-diffusion VLA ([arXiv 2602.14577](https://arxiv.org/pdf/2602.14577)), Drive-JEPA ([arXiv 2601.22032](https://arxiv.org/pdf/2601.22032)), RAF-VLA ([arXiv 2609.17728](https://arxiv.org/pdf/2609.17728)), and a survey on action-grounded (non-textual) reasoning in AD ([arXiv 2609.01659](https://arxiv.org/pdf/2609.01659)).

### Inferences
- The user's current design (a hosted VLM emitting a JSON "action chunk" of timed speed/steer steps) is closest to DriveGPT4- and GPT-Driver-style "language-head control output". That is the oldest, least-favoured design in the driving literature. Modern systems keep the VLM for reasoning and meta-actions or a coarse goal, and give low-level action generation to a fast, specialised component.
- Alpamayo's finding generalises cleanly to an Ackermann car. **Parameterising actions as curvature plus acceleration (or speed) under a kinematic model, then integrating to a path**, gives smooth, dynamically feasible trajectories. For the PiCar-X, a bicycle model maps curvature to steer angle (κ = tan(δ)/L) and integrates easily. The VLM could output a small number of (curvature, speed, duration) segments or a short path, and the 20 Hz layer would track it.
- Senna and DriveVLM-Dual are the most directly transferable templates: VLM produces a meta-action or coarse path at about 1 Hz, and a cheap local planner (pure pursuit plus ultrasonic stop) executes at 20 Hz.

### Gaps
- Exact parameter count of the released Alpamayo-R1 checkpoint (7B vs "10B" naming) was not resolved.
- BLUE, VLDrive, LinkVLA, LaST-VLA, DriveFine and RAF-VLA were seen only as titles/snippets. Their architectures and numbers were not verified.
- The [bg] items (DriveVLM, EMMA, GPT-Driver, DriveGPT4, LMDrive, Senna, OpenDriveVLA, AutoVLA, ORION, SimLingo, ReCogDrive) were not re-fetched this session. Their descriptions are from prior knowledge plus the survey's Table 3.

---

## Q2. How driving VLAs handle latency (dual / slow-fast systems, asynchronous inference)

### Takeaway
Latency is handled in three ways, and all three apply to a 1 Hz cloud VLM on a Pi.
1. **Dual system**: the slow VLM emits a coarse plan or meta-action and a fast planner refines and executes it (DriveVLM-Dual, Senna, LeapAD).
2. **Asynchronous slow-fast with a cached VLM representation**: a small action expert runs every tick on fresh images and conditions on stale VLM features, trained with random staleness (the 2026 "Think at 5 Hz, Act at 20 Hz", TIC-VLA).
3. **Shortening or skipping reasoning** (AutoVLA fast/slow thinking, adaptive-think methods), since token decoding dominates latency.

### Cited Findings
- **Think at 5 Hz, Act at 20 Hz** (Jul 2026) [verified], on CARLA LangAuto-Short vs the frame-skipping LMDrive baseline:
  - Route completion **37.0 → 94.0**; driving score 28.8 → 32.9; timeouts 2.9 → 0.08 per km.
  - **Ablation:** with the same expert, per-tick updates (fresh images) vs frame-skip raise completion 82.1 → 94.0 and cut red-light violations by about a third.
  - Training uses **staleness augmentation**: the expert predicts for time t using visual history only up to t−δ, with δ∈{0..3} ticks.
  - Trained on one town, it holds 84–94% route completion on two unseen towns vs 31–41% for the baseline, and cuts open-loop waypoint error about 4× vs the backbone's own action head.
  - Compute: 32 ms per tick on a consumer GPU (abstract); about 7.5 ms for the expert alone on an RTX 3090 Ti (body).

  The paper's town names are inconsistent across caption and text. — [alphaXiv 2607.15621](https://www.alphaxiv.org/abs/2607.15621)
- **Alpamayo-R1 latency is dominated by reasoning-token decoding** (70 of 99 ms, per a secondary breakdown). — [Emergent Mind](https://api.emergentmind.com/topics/alpamayo-r1-ar1); total 99 ms [verified] at [arXiv 2511.00088](https://arxiv.org/abs/2511.00088v2)
- The 2512.16760 survey says End-to-End VLAs "must simultaneously reason and act in real time, creating challenges for latency and safety", which motivates dual-system designs. It gives no measured latencies. — [arXiv 2512.16760](https://arxiv.org/html/2512.16760)
- LocalNav (Jun 2026, a 4B distilled VLM on Jetson Orin AGX for object-goal navigation) found that **token generation accounted for 93.3% of runtime** (search snippet). — [alphaXiv 2606.27871](https://www.alphaxiv.org/abs/2606.27871)
- AutoVLA: the RL fine-tuning reward penalises unnecessary chain-of-thought, giving adaptive fast/slow thinking. [bg] — [arXiv 2506.13757](https://arxiv.org/abs/2506.13757)

### Inferences
- For the PiCar-X, the cheapest high-value change is to make the 1 Hz cloud VLM output something **that stays valid while stale**: a goal or path in the ground plane or world frame, or a meta-action. Timed open-loop speed/steer steps go stale. The on-Pi 20 Hz loop then re-tracks that target using odometry and fresh sensing. The "staleness" idea can be implemented without learning: transform the VLM's ground-plane waypoint by the dead-reckoned ego motion since the frame was captured.
- Keep VLM output tokens minimal: no long chain of thought on the control path, or reasoning in a separate, slower call. Decode time dominates.
- The frame-skip vs per-tick ablation is evidence that a fast loop on fresh images matters a lot. Even a tiny on-Pi visual tracker or "follow the chosen image point" controller between VLM calls may beat open-loop timed action chunks.

### Gaps
- No primary-source latency numbers were found for DriveVLM-Dual's fast/slow frequencies or EMMA inference time.

---

## Q3. Closed-loop and benchmark results (CARLA/LangAuto, Bench2Drive, NAVSIM)

### Takeaway
On Bench2Drive (CARLA closed loop), camera-only **SimLingo (~1B VLM, waypoint outputs)** remained a top reference at about 85 DS until 2026 methods (LinkVLA ~91 DS) passed it. Larger reasoning VLAs (ORION, AutoVLA) score about 78 DS. On NAVSIM, VLAs with diffusion/RL planners reach about 89–92 PDMS. Small VLMs with good action heads beat large text-output VLMs.

### Cited Findings
- Bench2Drive DS / SR as compiled in 2026 papers' tables:
  - SimLingo 85.07 / 67.27; SimLingo-Base 85.94 / 66.82.
  - ORION 77.74 / 54.62.
  - AutoVLA 78.84 / 57.73.
  - ReCogDrive 71.36 / 45.45.
  - LinkVLA (2026) 91.01 / 74.55, citing SimLingo as the prior SOTA.

  — [LinkVLA arXiv 2603.01441](https://arxiv.org/pdf/2603.01441); [survey arXiv 2512.16760](https://arxiv.org/pdf/2512.16760) (aggregated by search; individual table cells not individually fetched)
- NAVSIM v1 PDMS: AutoVLA 89.1 (best-of-6 variant 92.1); ReCogDrive 89.6. LaST-VLA reports 91.3 and says it surpasses ReCogDrive-2B by 0.5 PDMS. (These figures conflict slightly: 91.3 − 0.5 = 90.8 implies a ReCogDrive number of 90.8, not 89.6, probably a different ReCogDrive version.) — [LaST-VLA arXiv 2603.01928](https://arxiv.org/pdf/2603.01928); [DriveFine arXiv 2602.14577](https://arxiv.org/pdf/2602.14577)
- Caveats from 2026 papers: Bench2Drive is described as closer to a "training" benchmark because test towns are seen during training. One study reports Spearman ρ = 0.90 between NAVSIM PDMS and Bench2Drive DS, but with clear ranking inversions. — [arXiv 2605.00066](https://arxiv.org/pdf/2605.00066); [arXiv 2603.25946](https://arxiv.org/pdf/2603.25946)
- LangAuto (language-instructed CARLA): LMDrive baseline route completion 37.0 vs 94.0 for the async slow-fast expert (see Q2). — [alphaXiv 2607.15621](https://www.alphaxiv.org/abs/2607.15621)
- Alpamayo-R1: 35% lower close-encounter rate in closed-loop sim; no Bench2Drive/NAVSIM number seen. — [arXiv 2511.00088](https://arxiv.org/abs/2511.00088v2)

### Inferences
- A ~1B VLM with a dedicated waypoint head (SimLingo) out-drives 7B+ reasoning VLAs in closed loop. For a small car, **output parameterisation and a closed-loop executor matter more than VLM size or reasoning depth**.
- Benchmarks are full-scale road driving and only weakly relevant to indoor toy-car goals. The transferable signal is architectural, not the absolute scores.

### Gaps
- No single consolidated table with all methods on both benchmarks; numbers come from different papers and may use different versions or splits.
- DriveVLM, EMMA, DriveGPT4 and GPT-Driver are open-loop only (nuScenes, WOMD). I found no closed-loop numbers for them.

---

## Q4. Language/visual navigation foundation models for mobile robots (NaVILA, NaVid, Uni-NaVid, StreamVLN, LeLaN, CityWalker, ViNT, NoMaD, GNM, Mobility VLA, VLMaps, NavGPT, OmniVLA, VAMOS, TIC-VLA)

### Takeaway
There are two families.
- **Small, fast visual-navigation policies** (GNM/ViNT/NoMaD, about 10–50M params; LeLaN, CityWalker; OmniVLA-edge about 50M) output **short waypoint sequences in the robot's local frame**. They are trained on large cross-embodiment datasets, including RC cars, and run onboard Jetson-class hardware.
- **Large VLN VLAs** (NaVid, Uni-NaVid, NaVILA, StreamVLN, OmniVLA 7.5B) output discrete or mid-level actions or waypoints at about 1–5 Hz on desktop GPUs.

The 2026 trend is hierarchical and asynchronous: a VLM (sometimes 1B) for semantics plus a fast action expert (TIC-VLA, VAMOS). Hierarchies that pair a VLM with a topological graph or classical planner (Mobility VLA, VLMaps) strongly beat direct VLM action prompting.

### Cited Findings
**OmniVLA (Hirose, Glossop, Shah, Levine; arXiv 2509.19480, Sep 2025)** [verified]
- Built on OpenVLA (Llama2-7B, DINOv2+SigLIP, 7.5B total).
- Goals can be language, 2D pose, egocentric goal image, or combinations, with randomized modality fusion / dropout.
- **OmniVLA-edge is ~50M params, built on ViNT.**
- Output is an action chunk of **8 steps at 3 Hz (2.4 s horizon)** from a linear head, executed as linear and angular velocity.
- Training data: about 9,500 h from 13 public datasets across 10 platforms.
- Eval robots: FrodoBots EarthRover Zero, the VizBot wheeled robot, Unitree Go1.
- Inference runs on a **remote RTX 4090 PC that receives images and sends velocity commands over the internet**, an architecture similar to the user's cloud setup.
- Language-goal success / behavior score: CoW 0.30/0.05, LeLaN 0.43/0.15, CounterfactualVLA 0.33/0.45, **OmniVLA-edge 0.60/0.25, OmniVLA 0.73/0.65**.
- The paper says checkpoints and training code will be released at omnivla-nav.github.io; a secondary summary says checkpoints for both are released.

— [arXiv 2509.19480 HTML](https://arxiv.org/html/2509.19480); [abstract](https://arxiv.org/abs/2509.19480); [Emergent Mind](https://www.emergentmind.com/papers/2509.19480)

**NaVILA (arXiv 2412.04453, Dec 2024; RSS 2025)** [verified]
- 8B VLA on VILA. It emits **mid-level actions in language** ("move forward 75cm", "turn left 30 degrees") from a fixed vocabulary (forward/left/right/stop), parsed by regex. These map to fixed velocities (0.5 m/s, ±π/6 rad/s) for an RL locomotion policy (Isaac Lab PPO, joint targets, LiDAR height map).
- VLA runs at about **1 FPS on an RTX 4090**. W4A16 quantization cuts latency 594.6 → 367.8 ms and memory 18.5 → 8.6 GB.
- R2R-CE val-unseen SR 54.0 / SPL 49.0; RxR-CE SR 49.3. Cross-dataset R2R → RxR SR 34.3 vs NaVid 23.8.
- Real world: 88% success over 25 instructions (75% on complex ones) on a Unitree Go2 and a Booster T1 humanoid.
- **No ablation of language mid-level actions vs low-level actions**; the argument is qualitative.
- Code/data were "to be released" at publication (navila-bot.github.io).

— [arXiv 2412.04453](https://arxiv.org/html/2412.04453)

**Uni-NaVid (arXiv 2412.06224; RSS 2025)**
- Video-based VLA unifying VLN, ObjectNav, embodied QA and following. Online token merging (cosine > 0.95) gives about **5 Hz inference**, enabling "non-blocking" real-robot deployment. — [arXiv 2412.06224](https://arxiv.org/html/2412.06224v2); [RSS 2025](https://www.roboticsproceedings.org/rss21/p013.html)
- NaVid (predecessor, arXiv 2402.15852): video-based VLM, RGB-only, outputs discrete low-level actions such as "move forward 75 cm" or "turn 30°". [bg] — [arXiv 2402.15852](https://arxiv.org/abs/2402.15852)

**StreamVLN (arXiv 2507.05240, 2025)**
- Streaming VLN with a SlowFast context: a sliding-window KV cache for dialogue plus a pruned memory of older tokens. Built on LLaVA-Video/Qwen-7B-class. [bg] — [arXiv 2507.05240](https://arxiv.org/abs/2507.05240)
- A third party (LiveVLN, arXiv 2604.19536) measured native StreamVLN on a real robot: inference rounds of about 0.52 s, atomic actions of about 1.14 s, and "stop-and-go" motion. Their non-blocking wrapper cut episode time from 41.98 s to 36.71 s. — [LiveVLN arXiv 2604.19536](https://arxiv.org/pdf/2604.19536)

**GNM / ViNT / NoMaD (Berkeley, Shah/Sridhar/Levine)** [bg]
- GNM (arXiv 2210.03370): a general navigation model trained on multi-robot data, including RC cars and Jackal. Outputs normalized waypoints in the robot frame.
- ViNT (arXiv 2306.14846, CoRL 2023): ~31M-param transformer, image-goal conditioned. Predicts future waypoints plus temporal distance and uses a topological graph for long range. Deployed on several robots with onboard compute.
- NoMaD (arXiv 2310.07896, ICRA 2024): ~19M params. A diffusion policy with goal masking unifies exploration and goal reaching and outputs waypoint sequences. Deployed on LoCoBot-class robots with onboard Jetson.

All three are open (github.com/robodhruv/visualnav-transformer). — [GNM](https://arxiv.org/abs/2210.03370); [ViNT](https://arxiv.org/abs/2306.14846); [NoMaD](https://arxiv.org/abs/2310.07896)

**LeLaN (arXiv 2410.03603, CoRL 2024)** [bg]
- Language-conditioned object navigation policy. Labels in-the-wild videos (YouTube, phones) with VLM-generated instructions and trains a small policy that outputs velocity/waypoint commands toward a named object. Lightweight enough for onboard use. Baseline in OmniVLA: SR 0.43. — [arXiv 2410.03603](https://arxiv.org/abs/2410.03603); [OmniVLA table](https://arxiv.org/html/2509.19480)

**CityWalker (arXiv 2411.17820, CVPR 2025)** [bg]
- Learns urban point-goal navigation from thousands of hours of web walking videos. Outputs **future waypoints toward a GPS-like target**. Deployed on a Unitree Go1 with GPS goals. Relevant to the user's outdoor phone-GPS mode. — [arXiv 2411.17820](https://arxiv.org/abs/2411.17820)

**Mobility VLA (Google DeepMind; arXiv 2407.07775; CoRL 2024 / PMLR 270)**
- Gemini 1.5 Pro (long context) reads a demonstration tour video plus the user's multimodal instruction and returns a **goal frame index**. A low-level policy navigates an offline topological graph built from the tour.
- Sim office: 90% success, SPL 0.84. **Asking Gemini to output waypoint actions directly scored 0%** and took about 26 s per step to move 1 m.
- Real 836 m² office: up to 90% success over 57 tests. On reasoning-heavy instructions, 86% vs 60% for a text-based system and 33% for CLIP.
- High-level VLM call 10–30 s; low-level step about 0.19 s.

— [arXiv 2407.07775](https://arxiv.org/pdf/2407.07775); [PMLR](https://proceedings.mlr.press/v270/xu25b.html); [The Decoder](https://the-decoder.com/google-deepmind-shows-off-robots-with-improved-spatial-understanding-thanks-to-tons-of-multimodal-input/)

**VLMaps (arXiv 2210.05714, ICRA 2023)** [bg]
- Fuses LSeg/CLIP features into a top-down metric map. An LLM writes code calling navigation primitives over map landmarks ("move between the sofa and TV"). Needs depth and pose. — [arXiv 2210.05714](https://arxiv.org/abs/2210.05714)

**NavGPT (arXiv 2305.16986, AAAI 2024)** [bg]
- Zero-shot GPT-4 reasons over textual descriptions of observations to choose the next viewpoint on a discrete navigation graph (R2R). Showed explicit reasoning but lagged trained models. — [arXiv 2305.16986](https://arxiv.org/abs/2305.16986)

**VAMOS (UW + DEVCOM ARL; arXiv 2510.20818, Oct 2025)**
- A hierarchical VLA. The **planner is a PaliGemma 2 3B (LoRA) that proposes candidate 2D paths in pixel space** from the image and a goal coordinate. It was trained on 29.8 h of real data (SCAND, TartanDrive 2, CODa, Spot).
- A per-embodiment affordance model, trained in sim, scores the paths after projection to the ground plane and executes the best one.
- The same planner runs on a Spot (legged) and the UW Hound (wheeled). Affordance modulation raised wheeled-robot success on a stairs-vs-ramp test from about 60% to 90% (derived from secondary summary).

— [arXiv 2510.20818](https://arxiv.org/abs/2510.20818v1); [project page](https://homes.cs.washington.edu/~sidhraja/my-research/vamos/); [Emergent Mind](https://api.emergentmind.com/papers/2510.20818)

**TIC-VLA (UCLA; arXiv 2602.02459, v2 May 2026)** [verified]
- **InternVL3-1B** (InternViT-300M + Qwen2.5-0.5B) as an asynchronous VLM, plus a 6-layer cross-attention action expert with 30 queries.
- Output: (dx, dy, dθ) chunks over 3 s, cumsum'd into (x, y, θ) waypoints, with one target point executed.
- The policy uses cached (stale) VLM KV features plus **latency metadata (Δt and ego-motion offsets since the VLM frame)**. IL samples delays of 0–10 s; then PPO fine-tunes only the action policy with injected delays.
- Sim: action policy 10 Hz, VLM about 0.5 Hz.
- Real world (Unitree Go2), action policy / VLM latency / success:
  - RTX 4060 laptop: 85.7 ms / 3.43 s / SR 0.85.
  - **Jetson Orin NX 25 W: 120.3 ms / 4.83 s / SR 0.75.**
  - RTX A6000: 32.7 ms / 1.68 s / SR 0.80.
- DynaNav sim SR: TIC-VLA 55.3% vs MobileVLA 32.9, OmniVLA 31.8, DualVLN 30.6, NaVILA 28.2, Uni-NaVid 22.4. The **synchronous variant scored only 32.9%**.

— [arXiv 2602.02459](https://arxiv.org/html/2602.02459v2)

**Other**
- PROSPECT (arXiv 2603.03739) reports a VLA policy running at about 4 Hz at inference (backbone attribution unclear from snippet). — [arXiv 2603.03739](https://arxiv.org/pdf/2603.03739)

### Inferences
- **OmniVLA is the closest public analogue to what the user wants**: language goal → 2.4 s chunk of 8 waypoints at 3 Hz → velocity commands, served from a remote GPU to a small wheeled robot (FrodoBots EarthRover). Its ~50M "edge" variant is ViNT-sized. It is a plausible candidate to run on a Pi 5 CPU at low rate (perhaps 1–5 Hz) or on a home GPU server, but Pi 5 throughput is untested (see Gaps).
- TIC-VLA shows that even a 1B VLM needs about 5 s per reasoning call on a Jetson Orin NX. This sets the bar for edge VLMs: a Pi 5 CPU would be slower still. The **cloud VLM at about 1 Hz plus a local fast policy** split is the realistic architecture, and TIC-VLA's latency metadata (Δt, ego offset) is a cheap, principled trick to copy.
- Mobility VLA's 0% for direct waypoint prompting is a strong warning against asking a frontier VLM for precise metric motion. Use the VLM to select a goal (image region, frame, landmark) and let geometry or a graph do the motion.

### Gaps
- No verified Pi 5 (CPU-only) benchmarks were found for ViNT/NoMaD/OmniVLA-edge/LeLaN. Their small size (19–50M params) suggests feasibility at a few Hz, but this is unverified.
- The current release status of NaVILA, StreamVLN and OmniVLA code and weights in Nov 2026 was not re-checked. Papers said "will release"; a secondary summary says OmniVLA checkpoints are released.
- Exact ViNT/NoMaD parameter counts and onboard hardware are from prior knowledge, not re-verified.

---

## Q5. Is "waypoints in image/ground plane" a better VLM output space than raw speed/steer? Evidence

### Takeaway
The evidence consistently favours a **geometric intermediate output** (pixel/ground-plane waypoints or paths, goal selection, or mid-level language actions) executed by a fast controller over a VLM emitting raw low-level controls. The cleanest negative result is Mobility VLA (direct waypoint actions from Gemini: 0%). There is a nuance: for *learned action heads* (not text output), Alpamayo found **curvature/acceleration under a kinematic model** trains better than raw position waypoints. The best output for a car is therefore a kinematically parameterised short path, not timed open-loop throttle/steer.

### Cited Findings
- Mobility VLA: zero-shot Gemini 1.5 Pro prompted to output waypoint actions directly scored **0%** in sim, vs 90% when Gemini only picks a goal frame and a topological graph handles motion. — [arXiv 2407.07775](https://arxiv.org/pdf/2407.07775)
- VAMOS: a 3B VLM proposes **pixel-space 2D paths**, which are projected to the ground plane and filtered by an embodiment-specific affordance model. One planner transfers across legged and wheeled robots by swapping only the affordance model. — [arXiv 2510.20818](https://arxiv.org/abs/2510.20818v1)
- NaVILA argues for **mid-level language actions** (distances and angles) decoupled from a low-level policy. It reaches R2R-CE SR 54.0 and transfers to legged and humanoid robots, but has no direct ablation vs low-level actions. — [arXiv 2412.04453](https://arxiv.org/html/2412.04453)
- Alpamayo-R1: raw position waypoints were sensitive to sensor noise and slowed convergence. **Unicycle-model acceleration and curvature** sequences were used instead and integrated into the trajectory. — [arXiv 2511.00088](https://arxiv.org/html/2511.00088v2)
- SimLingo/CarLLaVA separate **path waypoints (geometry) from speed waypoints**, which helps lateral control at low speeds and in turns. [bg] — [arXiv 2406.10165](https://arxiv.org/abs/2406.10165)
- Senna's stated rationale: VLMs are weak at precise numerical trajectory prediction, so the VLM outputs meta-actions and an E2E planner outputs the trajectory. [bg] — [arXiv 2410.22313](https://arxiv.org/abs/2410.22313)
- Waypoint-output policies (GNM/ViNT/NoMaD/OmniVLA/TIC-VLA/CityWalker) dominate navigation foundation models because waypoints are embodiment-agnostic: a robot-specific low-level controller tracks them, enabling cross-robot training (GNM includes RC-car data). [bg for GNM/ViNT/NoMaD] — [GNM](https://arxiv.org/abs/2210.03370); [TIC-VLA](https://arxiv.org/html/2602.02459v2)
- Driving VLAs that emit controls as text (DriveGPT4) are open-loop only. LMDrive (waypoints + PID) and SimLingo (waypoints) are the closed-loop performers. — [arXiv 2512.16760 Table 3](https://arxiv.org/html/2512.16760); [Bench2Drive numbers via arXiv 2603.01441](https://arxiv.org/pdf/2603.01441)
- PIVOT (arXiv 2402.07872, 2024) [bg]: iterative visual prompting. Candidate actions are drawn as numbered arrows/points on the image, and a frontier VLM picks among them, refined over iterations. It was demonstrated for navigation. This makes "choose among annotated image waypoints" a proven zero-shot interface for hosted VLMs. — [arXiv 2402.07872](https://arxiv.org/abs/2402.07872)

### Inferences
- Recommended output for the PiCar-X VLM pilot: have the VLM **select or emit a target point in the image** (ideally choosing among pre-drawn candidate points or arcs, PIVOT-style) or a short ground-plane path. The car then uses the known camera intrinsics, pan/tilt angles and flat-floor assumption to project it to a ground (x, y) goal. The 20 Hz loop tracks it with pure pursuit (Ackermann curvature ≤ tan 30°/L), dead reckoning and ultrasonic stopping. This stays valid while the 1 Hz VLM is busy and is robust to the VLM's poor metric precision.
- Drawing candidate arcs that correspond to feasible steering curvatures (e.g. 5–7 arcs from −30° to +30°) bakes Ackermann constraints into the choice set. This is a cheap analogue of VAMOS's affordance filter.
- Keep mid-level discrete actions (NaVILA-style "forward 0.5 m / turn-arc left 30° / stop") as a fallback vocabulary. They are more robust than timed raw speed/steer chunks.

### Gaps
- I found no controlled study comparing, for the *same hosted VLM*, timed speed/steer output vs image-waypoint output on a ground robot. The evidence is indirect: across systems and ablations.
- PIVOT, SimLingo and Senna details are [bg] and were not re-fetched.

---

## Q6. VLMs/VLAs on RC cars, Donkey cars, Duckiebots, F1TENTH, PiCar-type platforms

### Takeaway
Primary literature on generative VLMs controlling hobby-scale cars is thin. The closest items are a Duckietown student project running quantized Qwen2.5-VL on a Jetson Nano, which hit latency problems; cross-embodiment navigation datasets and models that include RC cars (GNM family); and small wheeled robots (FrodoBots EarthRover, Jackal-class UGVs) driven by remotely served VLAs. I found no F1TENTH or Donkey-car VLM paper in this search.

### Cited Findings
- **AutoDuck (Duckietown, DB21J)**: vision-based control using quantized Qwen 2.5 VL via llama.cpp on a Jetson Nano. It reported **inference latency exceeding the 100 ms control-cycle requirement** as a main challenge. This is a student project, not peer reviewed. — [Duckietown AutoDuck](https://duckietown.com/category/post-cat/project/perception/)
- **"Words to Wheels"** (arXiv 2410.10577, Oct 2024): foundation-model language instruction following on a UGV, with **local path planning by an MPPI planner**. The VLM handles semantics and a classical planner handles motion. — [arXiv 2410.10577](https://arxiv.org/html/2410.10577v1)
- OmniVLA was evaluated on the **FrodoBots EarthRover Zero**, a small low-cost sidewalk robot comparable in scale to a PiCar, with a remote GPU sending velocity commands over the internet. — [arXiv 2509.19480](https://arxiv.org/html/2509.19480)
- GNM training data includes RC-car and small UGV datasets, and the GNM/ViNT/NoMaD family targets low-cost robots. [bg] — [arXiv 2210.03370](https://arxiv.org/abs/2210.03370)
- **VL-Nav** (arXiv 2502.00931, v3 Jul 2026): 30 Hz on a Jetson Orin NX on a small wheeled robot with LiDAR plus RGB-D. It uses a lightweight CLIP-style vision-language scorer, not a generative VLM. — [arXiv 2502.00931](https://arxiv.org/pdf/2502.00931)
- **TIC-VLA** runs its 1B VLM plus action expert onboard a Jetson Orin NX (VLM about 4.8 s per call, policy 120 ms) on a Go2. Its simulation includes the Nova Carter wheeled robot. — [arXiv 2602.02459](https://arxiv.org/html/2602.02459v2)
- **Jetson-PI** (arXiv 2607.12659, Jul 2026): "onboard real-time robot control via foresight-aligned asynchronous inference". Title/snippet only. — [arXiv 2607.12659](https://arxiv.org/pdf/2607.12659)
- Semantic autonomy framework for VLM-integrated indoor mobile robots, "hybrid deterministic reasoning" (arXiv 2605.02525). Title/snippet only. — [arXiv 2605.02525](https://arxiv.org/pdf/2605.02525)

### Inferences
- The user's setup (hosted VLM at about 1 Hz plus a 20 Hz deterministic safety layer on a Pi) already matches the dominant pattern: cloud/remote "slow brain" plus local "fast reflexes". The literature's main upgrades are:
  1. Change the VLM output to geometric targets or goal selection.
  2. Make the fast loop closed-loop on fresh sensing and latency-aware (transform stale targets by ego motion).
  3. Optionally add a tiny learned local policy (ViNT/NoMaD/OmniVLA-edge-class, about 20–50M params) or simple visual servoing between VLM calls.
- Running any generative VLM on the Pi 5 CPU for control is not supported by the evidence. Even a 1B VLM on a Jetson Orin NX takes about 5 s per call (TIC-VLA), and a Jetson Nano missed 100 ms budgets (AutoDuck).

### Gaps
- No F1TENTH, Donkey car or PiCar-X VLM/VLA paper was found. A dedicated search (e.g. "DonkeyCar LLM", "F1TENTH VLM racing") was not completed within the tool budget.
- No verified measurements of ViNT/NoMaD inference on a Raspberry Pi 5 CPU.
- Jetson-PI and arXiv 2605.02525 were not read beyond titles.
