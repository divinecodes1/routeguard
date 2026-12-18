# General-purpose robot Vision-Language-Action (VLA) models: state of the art as of Nov 2026

Notes for the report writer. Tags used below:
- **[verified]** means the fact was read from the cited page or its search snippet during this session (15 Nov 2026).
- **[KB]** means the fact comes from the researcher's background knowledge of the primary paper (knowledge cutoff mid-2026). The URL is the primary source, but it was not re-fetched this session because of the tool budget. These facts are high-confidence, but spot-check them before quoting exact numbers.
- Anything published before 2025 is flagged **(background, pre-2025)**.

---

## Q1. What are the major general robot VLAs (architecture, size, data, speed, licence, results), and which are newest and most relevant as of late 2026?

### Takeaway
VLAs have converged on one recipe: a pretrained VLM backbone (2–7B, now often 0.5–4B) plus a separate continuous "action expert" or head. The head is usually flow matching or diffusion. It emits **action chunks** (multi-step trajectories), so a slow backbone can still drive fast control. Discrete-token VLAs (RT-2, OpenVLA) are now mostly background.

The frontier in late 2026 is:
- **Physical Intelligence π0.7** (Apr 2026; Gemma 3 4B plus an 860M action expert; weights not open as far as I found).
- **Google DeepMind Gemini Robotics 2 / ER 2 / On-Device 2** (Jul 2026; mostly closed, early access).
- **NVIDIA GR00T N1.6 / N1.7** (Dec 2025 / mid-2026; 3B, open, Cosmos-Reason2-2B backbone).

The open small models that matter most for a hobby robot are **SmolVLA** (450M), **VLA-Adapter** (0.5B), and the **openpi π0/π0.5** checkpoints.

### Cited Findings

**Discrete-token generation (background, pre-2025)**
- **RT-1** (Dec 2022): a 35M-parameter EfficientNet + TokenLearner + Transformer policy. It runs at 3 Hz, was trained on ~130k episodes covering 700+ tasks on 13 Everyday Robots mobile manipulators, and is not a VLM-based model. [KB] — [RT-1 arXiv 2212.06817](https://arxiv.org/abs/2212.06817)
- **RT-2** (Jul 2023): co-fine-tunes a PaLI-X 55B or PaLM-E 12B VLM so it outputs actions as text tokens (each dimension discretised into 256 bins). It runs at about 1–3 Hz (55B) to ~5 Hz (5B) on cloud TPUs, and is closed. [KB] — [RT-2 arXiv 2307.15818](https://arxiv.org/abs/2307.15818)
- **Open X-Embodiment / RT-1-X / RT-2-X** (Oct 2023): a pooled dataset of 1M+ trajectories from 22 embodiments and 21 institutions. RT-1-X and RT-2-X showed positive transfer across robots. OXE is the standard pretraining corpus for most later open VLAs. [KB] — [OXE arXiv 2310.08864](https://arxiv.org/abs/2310.08864)
- **Octo** (May 2024): open models of 27M (Small) and 93M (Base). It is a transformer with a diffusion action head, trained on ~800k OXE trajectories, and supports language or goal-image conditioning. Fine-tuning to new observation and action spaces with ~100 demos takes hours on a single 24 GB GPU. [KB] — [Octo arXiv 2405.12213](https://arxiv.org/abs/2405.12213)
- **OpenVLA** (Jun 2024):
  - Architecture: 7B, built on Prismatic (Llama 2 7B with fused DINOv2 + SigLIP vision). Actions are 256-bin discrete tokens.
  - Data: 970k OXE trajectories.
  - Results: beat the 55B RT-2-X by 16.5% absolute.
  - Speed and memory: ~6 Hz on an RTX 4090 in bf16; 4-bit quantised weights take ~7 GB with little loss.
  - Fine-tuning: LoRA on a single A100.
  - Licence: MIT code; the weights inherit the Llama 2 licence. [KB] — [OpenVLA arXiv 2406.09246](https://arxiv.org/abs/2406.09246)
- **HPT** (Heterogeneous Pre-trained Transformers, Sep 2024, NeurIPS): embodiment-specific "stems" and "heads" around a shared trunk, pretrained on 52 datasets, scaled to ~1B parameters. [KB] — [HPT arXiv 2409.20537](https://arxiv.org/abs/2409.20537)
- **RDT-1B** (Oct 2024): a 1.2B diffusion transformer for bimanual manipulation, pretrained on 46 datasets (1M+ episodes) and fine-tuned on 6k+ self-collected bimanual episodes. [KB] — [RDT arXiv 2410.07864](https://arxiv.org/abs/2410.07864)
- **CogACT** (Nov 2024): a 7B VLM ("cognition") feeding a separate diffusion action transformer (~300M). It reported large gains over OpenVLA in simulation and on real robots. [KB] — [CogACT arXiv 2411.19650](https://arxiv.org/abs/2411.19650)
- **TinyVLA** (Sep 2024): a small VLM (<1.5B) with a diffusion policy head and no OXE pretraining. It is faster and more data-efficient than OpenVLA on its tasks. [KB] — [TinyVLA arXiv 2409.12514](https://arxiv.org/abs/2409.12514)
- **MiniVLA** (Stanford, Dec 2024): swaps OpenVLA's Llama-2-7B for Qwen2.5-0.5B (~1B total, about 7× smaller) and adds VQ-based action chunking. It matched or exceeded OpenVLA on LIBERO-90. [KB; blog post, not a peer-reviewed paper] — [Stanford AI Lab blog](https://ai.stanford.edu/blog/minivla/)

**Flow-matching / action-expert generation (late 2024 to 2025)**
- **π0** (Physical Intelligence, Oct 2024):
  - Architecture: PaliGemma-3B VLM plus a ~300M flow-matching "action expert", 3.3B total.
  - Output: 50-step action chunks for control up to 50 Hz. Reported inference was ~73 ms on an RTX 4090.
  - Data: ~10k hours from 7 robot configurations, plus OXE. [KB] — [π0 arXiv 2410.24164](https://arxiv.org/abs/2410.24164)
- **FAST / π0-FAST** (Jan 2025): an action tokenizer based on the DCT plus byte-pair encoding. It compresses action chunks so autoregressive VLAs can do high-frequency and dexterous tasks, and π0-FAST trains about 5× faster than π0. "FAST+" is a universal tokenizer trained on ~1M trajectories. [KB] — [FAST arXiv 2501.09747](https://arxiv.org/abs/2501.09747)
- **openpi** (open release of π0, π0-FAST and π0.5):
  - Licence: Apache-2.0.
  - Memory: inference needs >8 GB (RTX 4090); LoRA fine-tuning >22.5 GB (RTX 4090); full fine-tuning >70 GB (A100/H100 80 GB).
  - Remote serving: there is a websocket "remote inference" server (`serve_policy.py`, port 8000), so the model can run off-robot and stream actions.
  - Releases: π0.5 and a PyTorch port arrived in Sep 2025.
  - Example platforms: DROID, ALOHA, LIBERO, UR5. Mobile robots are not mentioned. [verified] — [openpi GitHub](https://github.com/Physical-Intelligence/openpi)
- **π0.5** (Apr 2025):
  - Co-trained on web data, high-level semantic subtask prediction, and multi-robot data.
  - At inference it first predicts a language subtask, then flow-matching actions.
  - Demonstrated on **mobile manipulators** cleaning kitchens and bedrooms in homes not seen in training.
  - Training used "knowledge insulation" (a discrete-token VLM pathway with a gradient-isolated continuous action expert). [KB] — [π0.5 arXiv 2504.16054](https://arxiv.org/abs/2504.16054); [Knowledge Insulation arXiv 2505.23705](https://arxiv.org/abs/2505.23705). (The pi.website blog returned HTTP 429 this session.)
- **π*0.6 / π0.6** (17 Nov 2025): π0.6 is the base model, built from π0.5. π*0.6 adds "RECAP" reinforcement learning from experience, corrections and rewards. It was shown on espresso-making, laundry folding and box assembly, with long autonomous runs. These are company-reported results. [verified] — [PI blog π*0.6](https://pi.website/blog/pistar06); [arXiv 2511.14759](https://arxiv.org/abs/2511.14759)
  - OpenPIE-0.6 is a community PyTorch reimplementation, not official. [verified] — [HF exla-ai/openpie-0.6](https://huggingface.co/exla-ai/openpie-0.6)
- **π0.7** (16 Apr 2026, newest PI release found):
  - Title: "π0.7: a Steerable Generalist Robotic Foundation Model with Emergent Capabilities".
  - Architecture: **Gemma 3 4B** backbone plus an **860M action expert**.
  - Prompting: trained on "diverse context" multimodal prompts that can carry step-by-step language coaching and subgoals.
  - Data: demonstrations, failed autonomous episodes, and non-robot data.
  - Results: claimed compositional generalisation, for example using a new air fryer after language coaching, and 80% success folding t-shirts zero-shot on a bimanual UR5e that had no folding data.
  - Critics note the training data did contain two air-fryer episodes. PI's Sergey Levine is quoted as saying it works best when guided step by step. [verified] — [PI π0.7 page](https://pi.website/pi07); [arXiv 2604.15483](https://arxiv.org/abs/2604.15483); [The Decoder](https://the-decoder.com/physical-intelligence-shows-robot-model-with-llm-like-generalization-flaws-included/)
- **SmolVLA** (Hugging Face/LeRobot, 3 Jun 2025):
  - Architecture: 450M total ("0.5B" on the model card). SmolVLM2-500M backbone (SigLIP + SmolLM2) that skips the upper half of the layers and uses 64 visual tokens per frame (pixel-shuffle). A ~100M flow-matching action expert interleaves cross-attention and causal self-attention.
  - Data: pretrained on 487 community datasets (mostly SO-100 arms) at 30 fps, ~10M frames, "fewer than 30k episodes".
  - Hardware: "can run on CPU, train on a single consumer GPU, or even a MacBook".
  - Asynchronous inference: tasks finish ~30% faster (9.7 s vs 13.75 s), with 2× completions in a fixed window (19 vs 9 cubes). A new chunk is requested when the action queue falls to 70%.
  - Effect of pretraining: community pretraining lifted SO100 success from 51.7% to 78.3%.
  - Fine-tuning example: 20k steps at batch size 64. [verified] — [HF SmolVLA blog](https://huggingface.co/blog/smolvla); paper: [arXiv 2506.01844](https://arxiv.org/abs/2506.01844) [KB]
- **OpenVLA-OFT** (Feb 2025):
  - Recipe: parallel decoding, action chunking, continuous actions with an L1 regression loss, and FiLM language conditioning ("OFT+"), with LoRA.
  - Speed: 25–50× faster inference (26× action-generation throughput, 3× lower latency than OpenVLA).
  - Results: LIBERO average 97.1% (from OpenVLA's ~76.5% [KB]), beating π0, Octo and Diffusion Policy. The ALOHA real task used 300 demos.
  - Fine-tuning: 8× A100/H100 80 GB for 50k–150k steps (1–2 days). Minimum bf16 memory is 25.6 GB for LIBERO with 1 image and 38.6 GB for ALOHA (3 images + FiLM); inference needs 18 GB. [verified] — [OpenVLA-OFT project page](https://openvla-oft.github.io/); [arXiv 2502.19645](https://arxiv.org/abs/2502.19645)
- **SpatialVLA** (Jan 2025): built on PaliGemma 2, about 4B. Adds Ego3D position encoding and "adaptive action grids" for spatial action tokens; pretrained on ~1.1M episodes. [KB] — [arXiv 2501.15830](https://arxiv.org/abs/2501.15830)
- **Magma** (Microsoft, Feb 2025): an 8B multimodal agent foundation model covering both UI navigation and robot manipulation, trained with Set-of-Mark and Trace-of-Mark. [KB] — [arXiv 2502.13130](https://arxiv.org/abs/2502.13130)
- **NORA** (Apr 2025): 3B, Qwen2.5-VL-3B backbone with the FAST+ tokenizer, trained on 970k real robot demos, open. [verified] — [arXiv 2504.19854](https://arxiv.org/abs/2504.19854)

**Dual-system humanoid models (2025–2026)**
- **Figure Helix** (Feb 2025, closed):
  - System 2: a 7B VLM at 7–9 Hz.
  - System 1: an 80M visuomotor transformer at 200 Hz.
  - Trained on ~500 h of teleoperation and runs on embedded GPUs on the Figure 02 humanoid. [KB] — [Figure Helix announcement](https://www.figure.ai/news/helix)
- **GR00T N1** (NVIDIA, Mar 2025, open weights):
  - System 2 is an Eagle-2 VLM running at ~10 Hz. System 1 is a flow-matching DiT generating actions at ~120 Hz.
  - ~2.2B parameters; a 16-action chunk took ~64 ms on an L40.
  - Trained on a "data pyramid" of real, simulated and human-video data. [KB] — [arXiv 2503.14734](https://arxiv.org/abs/2503.14734)
- **GR00T N1.5** (mid-2025): frozen Eagle 2.5 VLM and the FLARE objective, with better language following. [KB] — [Isaac-GR00T GitHub](https://github.com/NVIDIA/Isaac-GR00T)
- **GR00T N1.6** (15 Dec 2025): 3B (`nvidia/GR00T-N1.6-3B`), using an internal Cosmos-Reason-2B VLM that handles native aspect ratio. [verified] — [NVIDIA research page](https://research.nvidia.com/labs/gear/gr00t-n1_6/index.html); [Isaac-GR00T GitHub](https://github.com/NVIDIA/Isaac-GR00T)
  - Thor latency is reported as ~9.5 Hz with `torch.compile` (third-party wiki) or ~10.7 Hz with TensorRT (NVIDIA LLM-info page; model version unclear). These sources disagree. — [mintlify wiki](https://mintlify.wiki/NVIDIA/Isaac-GR00T/resources/faq); [NVIDIA GR00T llm-info](https://developer.nvidia.com/isaac/gr00t/llm-info.md)
- **GR00T N1.7** (2026; repo commit dated 8 Jul 2026; a secondary source says it was added to LeRobot in Jul 2026):
  - Architecture: 3B. Backbone is `nvidia/Cosmos-Reason2-2B` (Qwen3-VL architecture), using only 16 of its 28 LLM layers. Action head is a 32-layer "AlternateVLDiT" diffusion transformer running 4 flow-matching denoising steps.
  - Jetson AGX Thor latency (batch 1, 1 camera): 126 ms (8 Hz) in PyTorch eager, 105 ms with `torch.compile`, 81 ms with TensorRT bf16, 44 ms with FP8, and 39.9 ms (25 Hz) with mixed NVFP4.
  - Embodiments shown: Unitree G1, AgiBot G1, YAM arms, LIBERO Panda. [verified] — [Jetson AI Lab N1.7 tutorial](https://www.jetson-ai-lab.com/tutorials/groot_n17_on_thor/)
- **Gemini Robotics / Gemini Robotics-ER** (Mar 2025):
  - Built on Gemini 2.0. The VLA backbone runs in the cloud and a local action decoder runs on the robot. Reported ~250 ms end-to-end latency, with ~50 Hz effective control via chunks.
  - ER is the embodied-reasoning VLM (pointing, 3D boxes, trajectories). Closed. [KB] — [arXiv 2503.20020](https://arxiv.org/abs/2503.20020)
  - On-Device (Jun 2025) is a local variant that adapts with 50–100 demos. Gemini Robotics 1.5 / ER 1.5 (Sep 2025) added "thinking before acting" and motion transfer across embodiments, and ER 1.5 was made available in the Gemini API. [KB] — [DeepMind Gemini Robotics](https://deepmind.google/models/gemini-robotics/)
- **Gemini Robotics 2 / ER 2 / On-Device 2** (30 Jul 2026):
  - Capabilities: whole-body humanoid control and multi-robot coordination. On-Device 2 runs fully offline on the robot and reportedly adapts to new bodies with <200 examples and several hours of training.
  - Availability: Robotics 2 and On-Device 2 are limited to early-access/"trusted testers". ER 2 is available to developers.
  - Not disclosed: latency, compute footprint and pricing. All claims are company-reported. [verified, mostly secondary coverage] — [DeepMind On-Device 2 page](https://deepmind.google/models/gemini-robotics/on-device/); [GCN](https://gcn.com/google-deepmind-gemini-robotics-2-humanoid/20314); [ProPakistani](https://propakistani.pk/2026/07/31/googles-gemini-robotics-2-can-control-humanoids/)

**Other 2026 items (secondary sources only, not verified)**
- LingBot-VLA (Ant Group, Jan 2026), MemoryVLA (ICLR 2026, memory of past interactions), UniVLA (unified discrete tokens), and a growing "world action model" trend (for example DreamWAM, arXiv 2608.04996). — [awesome-vision-language-action list](https://github.com/ai4s-research/awesome-vision-language-action); [DreamWAM](https://arxiv.org/pdf/2608.04996); [Cervo VLA stats (secondary)](https://www.cervo-tech.com/blog/vla-model-statistics-2026.html)
- Driving-specific VLAs are scaling up, for example DeepRoute.ai's 40B driving VLA presented at GTC 2026. These are out of scope for a toy car. — [PR Newswire](https://www.prnewswire.com/news-releases/deeprouteai-presents-40b-vision-language-action-foundation-model-at-nvidia-gtc-2026-accelerating-autonomous-driving-at-scale-302716046.html)

**Compact summary table** (V = verified this session, K = background knowledge)

| Model (date) | Params | Backbone → action head | Speed / hardware | Open? | Embodiments |
|---|---|---|---|---|---|
| RT-1 (2022) K | 35M | EfficientNet+TF → discrete | 3 Hz | code only | mobile manipulator |
| RT-2 (2023) K | 5–55B | PaLI-X/PaLM-E → text tokens | 1–5 Hz, cloud TPU | no | mobile manipulator |
| Octo (2024) K | 27M / 93M | TF → diffusion | fast on 1 GPU | yes | arms (OXE) |
| OpenVLA (2024) K | 7B | Llama2+DINO/SigLIP → 256-bin tokens | ~6 Hz RTX 4090 | yes | arms |
| OpenVLA-OFT (Feb 2025) V | 7B | same → parallel continuous chunks (L1) | 25–50× OpenVLA; 18 GB inference | yes | arms, ALOHA |
| π0 (2024) K/V | 3.3B | PaliGemma → flow-matching expert | ~73 ms RTX 4090, 50 Hz chunks | Apache-2.0 | arms, bimanual, mobile manip. |
| π0.5 (Apr 2025) K/V | ~3B+ | PaliGemma → subtask text + flow | n/a | Apache-2.0 (Sep 2025) | mobile manipulators in homes |
| π0.7 (Apr 2026) V | Gemma3 4B + 860M | → action expert | n/a | not found open | arms, bimanual |
| SmolVLA (Jun 2025) V | 450M | SmolVLM2 (half layers) → flow expert ~100M | runs on CPU/MacBook; async | Apache-2.0 [K] | SO-100/101 arms |
| VLA-Adapter (Sep 2025) V | 0.5B + 97M policy | Qwen2.5-0.5B Prismatic → bridge policy | 219 Hz throughput (authors' setup) | yes | arms (LIBERO, CALVIN) |
| NORA (Apr 2025) V | 3B | Qwen2.5-VL-3B → FAST+ tokens | n/a | yes | arms |
| GR00T N1.6 (Dec 2025) V | 3B | Cosmos-Reason-2B → DiT flow | ~9.5–10.7 Hz Thor | yes | humanoids, arms |
| GR00T N1.7 (2026) V | 3B | Cosmos-Reason2-2B (16/28 layers) → DiT, 4 steps | 39.9 ms / 25 Hz Thor NVFP4 | yes | humanoids, arms |
| Helix (Feb 2025) K | 7B + 80M | VLM 7–9 Hz → 200 Hz policy | embedded GPU | no | humanoid |
| Gemini Robotics 2 (Jul 2026) V | undisclosed | Gemini → action | undisclosed | early access | humanoids, arms |

### Inferences
- The architectural trend that matters for the PiCar-X project is the **dual-rate split**: a slow, semantic "System 2" (VLM, ~1–10 Hz) emitting either language subgoals (π0.5/π0.7, NaVILA) or latents/chunks, and a fast "System 1" (≥20–200 Hz). The user's pilot already has this structure: a hosted VLM at ~1 Hz emitting ≤3 s action chunks, executed at 20 Hz under safety layers. The gap is that their System 1 is a deterministic executor rather than a learned reactive policy.
- π0.7's main lesson is that **prompting with rich context (subgoals, coaching, metadata) improves steerability**. That carries over directly to a VLM-as-policy pilot without training anything.
- None of the frontier models (π0.7, Gemini Robotics 2, GR00T N1.7) targets small wheeled toy cars. All are arm- or humanoid-centric and need GPU-class compute.

### Gaps
- π0.7 inference latency and hardware, and whether its weights will be released: not found.
- Gemini Robotics 2 parameter count and latency are not disclosed by DeepMind.
- GR00T N1.7's official release date and licence text were not confirmed (only a repo commit date of 2026-07-08 and secondary claims). Some sources conflict about N1.6 and N1.7 timing.
- BitVLA (1-bit VLA, ~Jun 2025) and EdgeVLA details were only partly confirmed. EdgeVLA (arXiv 2507.14049) reports ~7× inference speedup from non-autoregressive end-effector prediction and uses a Qwen2 0.5B LM ([EdgeVLA arXiv](https://arxiv.org/html/2507.14049v1)). BitVLA's numbers were not verified this session ([BitVLA arXiv 2506.07530](https://arxiv.org/abs/2506.07530), KB).
- SmolVLA's exact LIBERO/Meta-World numbers versus π0 appear only in images in the blog and were not extracted.

---

## Q2. Which VLAs have been applied to wheeled or mobile robots, cars, or navigation? Any cross-embodiment results with mobile bases?

### Takeaway
Most "general" VLAs are arm-centric. Mobile and navigation results come from:
- **π0.5**, on mobile manipulators in unseen homes.
- **RT-1 and RT-2**, on Everyday Robots mobile manipulators.
- **CrossFormer**, one 130M policy covering arms, wheeled navigation robots, quadrupeds and quadcopters.
- A dedicated line of **navigation VLAs/foundation models**: OmniVLA, NaVILA, ViNT/NoMaD/GNM, and MobilityVLA.

**OmniVLA-edge** (built on the 50M ViNT) is the most directly relevant small, open, wheeled-robot language-conditioned navigation policy found.

### Cited Findings
- **OmniVLA** (Hirose, Glossop, Shah, Levine; Sep 2025):
  - A navigation VLA taking goals as 2D poses, egocentric goal images, or natural-language prompts, alone or combined.
  - The large model is built on OpenVLA 7B with LoRA (~5% of parameters trainable). **OmniVLA-edge** is built on ViNT (~50M parameters) for lightweight deployment.
  - Trained on 13 public datasets totalling ~9,500 hours across 10 robot platforms, with zero-shot cross-embodiment transfer reported (e.g. wheeled FrodoBots and VizBot, quadruped Unitree Go1). [verified, abstract plus secondary summaries] — [arXiv 2509.19480](https://arxiv.org/abs/2509.19480); [Emergent Mind summary](https://www.emergentmind.com/papers/2509.19480)
- **CrossFormer** (Aug 2024, background):
  - A single transformer policy, ~130M parameters, trained on 900k trajectories across 20 embodiments: single and bimanual arms, **wheeled navigation robots**, quadcopters and quadrupeds.
  - Needs no manual alignment of observation or action spaces, and matches specialist policies for each embodiment. Sources disagree on 20 vs 30 embodiments; the text says 20. [verified] — [arXiv 2408.11812](https://arxiv.org/html/2408.11812v1)
- **π0.5** (Apr 2025): deployed on mobile manipulators cleaning entirely new homes. The paper reports that the mobile-manipulation data alone was not enough, and that cross-embodiment and web co-training was needed for generalisation. [KB] — [arXiv 2504.16054](https://arxiv.org/abs/2504.16054)
- **NaVILA** (Dec 2024, background): a navigation VLA for legged robots (Unitree Go2, H1). The VLA outputs **mid-level language actions** (e.g. "move forward 75 cm", "turn left 30°") that a low-level RL locomotion policy executes. This is architecturally the same as the user's pilot, where the VLM emits timed speed and steer steps. [KB] — [arXiv 2412.04453](https://arxiv.org/abs/2412.04453)
- **ViNT / NoMaD / GNM** (2023, background): small navigation foundation models for wheeled robots that are image-goal-conditioned rather than language-conditioned.
  - ViNT is ~31M parameters. NoMaD is a ~19M diffusion policy unifying exploration and goal-reaching, and runs on a Jetson Orin onboard a LoCoBot.
  - Trained on multi-robot driving datasets (RECON, SCAND, etc.). [KB] — [ViNT arXiv 2306.14846](https://arxiv.org/abs/2306.14846); [NoMaD arXiv 2310.07896](https://arxiv.org/abs/2310.07896)
- **Mobility VLA** (Google DeepMind, Jul 2024, background): Gemini 1.5 Pro long-context reasoning over a demonstration tour video, combined with a topological graph for low-level navigation. It handles multimodal instruction navigation in an office or home. [KB] — [arXiv 2407.07775](https://arxiv.org/abs/2407.07775)
- **LiteVLA** (Nov 2025): fine-tuned a SmolVLM-family VLM to output **semantic action strings** (e.g. `forward_0.2_3.0s`, `turn_left_0.1_2.5s`). These were parsed into ROS 2 `Twist` commands on a **TurtleBot 4** (wheeled), using action chunking with asynchronous reasoning. This is close to the user's JSON-action-chunk design. [verified] — [arXiv 2511.05642](https://arxiv.org/html/2511.05642v1)
- **Gemini Robotics 1.5** reports "motion transfer" across embodiments (ALOHA, Franka, Apollo humanoid). Gemini Robotics 2 adds humanoid whole-body control and multi-robot teamwork. Neither targets wheeled cars. [KB / verified secondary] — [DeepMind Gemini Robotics](https://deepmind.google/models/gemini-robotics/); [GCN](https://gcn.com/google-deepmind-gemini-robotics-2-humanoid/20314)
- **Octo, OpenVLA, SmolVLA and GR00T** checkpoints are pretrained on arm, humanoid and bimanual data. Their official repos list no wheeled-car embodiments; openpi lists DROID, ALOHA, LIBERO and UR5 and does not mention mobile robots. [verified for openpi and GR00T N1.7] — [openpi GitHub](https://github.com/Physical-Intelligence/openpi); [Jetson AI Lab N1.7](https://www.jetson-ai-lab.com/tutorials/groot_n17_on_thor/)

### Inferences
- For an Ackermann toy car, the closest "VLA-style" prior art is the **navigation VLA line** (OmniVLA/OmniVLA-edge, NaVILA, LiteVLA), not the arm-centric generalists. The general VLAs' pretrained action spaces (end-effector deltas, joint positions) do not transfer to speed/steer. Their action heads would need to be learned from scratch on car data, which removes most of the benefit of pretraining.
- NaVILA- and LiteVLA-style "language/semantic mid-level actions" executed by a deterministic low-level controller is a well-supported pattern. It validates the user's current architecture, which effectively already is a NaVILA-style VLM-to-mid-level-action system.
- The highest-leverage open model for language-conditioned driving on a tiny wheeled robot appears to be **OmniVLA-edge (~50M)**, which is small enough for a Pi 5 CPU or the IMX500, but this is unverified. Running it on a Pi has not been reported (see Q3).

### Gaps
- OmniVLA control rate, latency, licence, and whether OmniVLA-edge accepts language goals in its edge form: not confirmed this session. Check [the project page](https://omnivla-nav.github.io).
- No VLA paper was found evaluated on an Ackermann-steered 1/10–1/14 hobby car (Donkey Car / PiCar-class). Driving VLAs target full-size AVs.
- No public result was found fine-tuning SmolVLA, π0 or GR00T on a wheeled base's velocity commands. LeRobot does ship mobile bases (e.g. LeKiwi) [KB], but no published VLA benchmark on them was found.

---

## Q3. What are the smallest VLAs, and what is their latency on consumer GPUs, Jetson, or CPUs? Any reports of a VLA running on a Raspberry Pi or similar ARM CPU?

### Takeaway
The smallest capable VLAs are now 0.45–1B parameters (SmolVLA, VLA-Adapter, MiniVLA, EdgeVLA). Navigation-specific policies are far smaller (ViNT ~31–50M, NoMaD ~19M, Octo-Small 27M).

The only VLA found running fully on a Raspberry Pi CPU is **LiteVLA** on a **Raspberry Pi 4**, and it is **extremely slow**: about 11 s per query for unquantised SmolVLM-256M, and minutes per query for the fine-tuned quantised variants. Jetson-class hardware reaches about 6–25 Hz. A Pi 5 CPU running a 0.5B+ VLA in real time is not supported by any evidence found.

### Cited Findings
- **LiteVLA** (Nov 2025, arXiv 2511.05642):
  - Model and platform: SmolVLM-family backbone with a SmolVLM-256M baseline, on a **Raspberry Pi 4 (4 GB, quad-core Cortex-A72 @1.5 GHz, no GPU or NPU)** driving a TurtleBot 4.
  - Format: hybrid 4-bit NF4 backbone with an FP32 projection head, in GGUF via llama.cpp, with ~75% lower memory.
  - Latency per query:

    | Configuration | Latency |
    |---|---|
    | SmolVLM-256M FP32 baseline | ~11.1 s (0.09 Hz) |
    | LiteVLA FP32 | ~18 min |
    | LiteVLA hybrid 4-bit | ~2 min (9× faster than FP32) |
    | LiteVLA fully NF4 | ~1.5 min, but unstable outputs |

  - Training: LoRA r=8 on ~13–15k teleop image→(linear, angular velocity) pairs, roughly evenly split across forward/left/right/stop with fewer backward. Trained ~2 epochs on a CPU backend.
  - Results: no task-success metrics are reported, only latency. [verified] — [arXiv 2511.05642](https://arxiv.org/html/2511.05642v1)
- **LiteVLA-Edge** (Mar 2026, arXiv 2603.03380): an FP32 supervised image-to-action fine-tune, then post-training 4-bit GGUF quantisation, running on **Jetson Orin-class** hardware. Mean end-to-end latency is **150.5 ms (~6.6 Hz)**, fully offline in ROS 2. Task-level evaluation is left as future work, and the base model size was not stated in the abstract. [verified] — [arXiv 2603.03380](https://arxiv.org/abs/2603.03380)
- **SmolVLA** (450M): "can run on CPU, train on a single consumer GPU, or even a MacBook". Async inference decouples model latency from control. No Raspberry Pi numbers are given. [verified] — [HF SmolVLA blog](https://huggingface.co/blog/smolvla)
- **VLA-Adapter** (Sep 2025; AAAI):
  - Size: Qwen2.5-0.5B backbone (Prismatic) plus a ~97M policy, with no robotic pretraining.
  - Results: LIBERO average 97.3% (Pro: 98.5%), versus 97.1% for 7B OpenVLA-OFT.
  - Speed: **219.2 Hz throughput versus 71.4 Hz** for OpenVLA-OFT. These are the authors' own measurements and are not directly comparable to latency figures elsewhere.
  - Training: ~8 h on a single consumer GPU, 24.7 GB VRAM (versus 62 GB for 7B OFT). [verified] — [arXiv 2509.09372](https://arxiv.org/pdf/2509.09372v2); [HF model card](https://huggingface.co/VLA-Adapter/LIBERO-Spatial)
- **EdgeVLA** (Jul 2025): uses a Qwen2 0.5B small language model and non-autoregressive end-effector prediction, for ~7× faster inference. Checkpoints and code were released. [verified] — [arXiv 2507.14049](https://arxiv.org/html/2507.14049v1)
- **GR00T N1.7 (3B) on Jetson AGX Thor**: 126 ms in eager mode, down to 39.9 ms (25 Hz) with NVFP4 TensorRT. Thor has 128 GB unified memory. [verified] — [Jetson AI Lab](https://www.jetson-ai-lab.com/tutorials/groot_n17_on_thor/)
- **π0 (3.3B)**: ~73 ms on an RTX 4090 [KB, arXiv 2410.24164](https://arxiv.org/abs/2410.24164). openpi inference needs >8 GB GPU memory [verified, openpi](https://github.com/Physical-Intelligence/openpi).
- **π0.5** needs ~1,000 GB/s DDR bandwidth at full size, per one analysis summarised in search results. That is far beyond a Pi-class CPU, whose bandwidth is well under 20 GB/s [inference]. **Intel** has a π0.5 + Real-Time-Chunking sample pipeline for its edge platforms. [search snippets, secondary; not opened] — [Intel Open Edge Platform docs](https://docs.openedgeplatform.intel.com/2026.1/edge-ai-suites/robotics-ai-suite/embodied/sample_pipelines/pi05_with_rtc.html)
- **OpenVLA-OFT** needs 18 GB of GPU memory for inference (ALOHA, FiLM). [verified] — [OpenVLA-OFT](https://openvla-oft.github.io/)
- **Raspberry Pi 5 CPU** LLM inference with LiteRT/XNNPACK for Gemma is documented by Raspberry Pi, but that is LLM text-generation benchmarking, not a VLA. [search snippet, not opened] — [Raspberry Pi blog](https://www.raspberrypi.com/news/mastering-edge-ai-on-raspberry-pi-with-litert-and-gemma/)

### Inferences
- On a Pi 5 (Cortex-A76, roughly 2–3× a Pi 4 per core), even a 256M SmolVLM-based VLA would likely take **several seconds per query**, extrapolating from LiteVLA's ~11 s on a Pi 4. That is worse than the user's current hosted VLM at ~1 Hz. Running a 450M SmolVLA or larger on the Pi 5 CPU in the control loop is not viable; at best it is an offline or fallback mode.
- The realistic deployment patterns are:
  - (a) keep a hosted or remote model as System 2, as now;
  - (b) run a local GPU or Jetson server (openpi's websocket server and LeRobot async inference both support remote policy servers);
  - (c) use a tiny navigation-specific network (ViNT/NoMaD/OmniVLA-edge scale, 20–50M) or a distilled CNN as on-robot System 1, potentially on the IMX500 NPU. IMX500 feasibility is not researched here.
- Hardware-specific quantisation (NVFP4/FP8 on Thor) gives ~3× speedups. CPU 4-bit GGUF helps memory but, in LiteVLA's report, destabilises outputs when applied fully.

### Gaps
- No benchmark was found of SmolVLA, VLA-Adapter or any VLA on a **Raspberry Pi 5** or an Arm Cortex-A76-class CPU.
- No reports were found of running VLA components on the Sony IMX500 NPU.
- OmniVLA-edge and NoMaD CPU latency was not found this session.
- The BitVLA memory and latency figures were not verified.

---

## Q4. What does fine-tuning cost? How many demonstrations and what GPU are needed to adapt SmolVLA, OpenVLA-OFT, or π0 to a new robot?

### Takeaway
Adapting an open VLA to a new embodiment typically takes **~50–300 teleoperated demonstrations** and a **single 24–80 GB GPU** for LoRA or small models, or multi-GPU A100/H100 for full fine-tuning of 7B models.

- SmolVLA and VLA-Adapter are the cheapest: a single consumer GPU for hours.
- π0/π0.5 LoRA needs >22.5 GB (RTX 4090); full fine-tuning needs >70 GB (A100/H100).
- OpenVLA-OFT's reference recipe used 8× A100/H100 for 1–2 days, though LIBERO with 1 image fits in a minimum of 25.6 GB.
- Closed models (Gemini Robotics On-Device 2) claim <200 examples.

### Cited Findings
- **SmolVLA**: fine-tune from `smolvla_base` for 20k steps at batch size 64 (described as "10% of the training budget"; from-scratch pretraining is 200k steps). Trains on "a single consumer GPU, or even a MacBook". The blog gives no recommended episode count. [verified] — [HF SmolVLA blog](https://huggingface.co/blog/smolvla)
  - The LeRobot docs and tutorials commonly cite **~50 episodes** per task for SO-100 fine-tuning, and ~4 h on a single A100 for 20k steps. [KB, not re-verified] — [LeRobot SmolVLA docs](https://huggingface.co/docs/lerobot/smolvla)
- **OpenVLA-OFT**: real ALOHA task with **300 demos** (the FAQ says fewer can work). Fine-tuned on 8× A100/H100 80 GB for 50k–150k steps over 1–2 days. Minimum memory is 25.6 GB (LIBERO, 1 image) and 38.6 GB (ALOHA, 3 images + FiLM); recommended memory is 44–73.5 GB. Inference needs 18 GB. [verified] — [OpenVLA-OFT](https://openvla-oft.github.io/)
- **OpenVLA (original)**: LoRA fine-tuning fits on a single A100 80 GB. The paper fine-tuned on ~10–150 demos per task in its data-efficient adaptation experiments. [KB] — [arXiv 2406.09246](https://arxiv.org/abs/2406.09246)
- **π0 / π0-FAST / π0.5 (openpi)**: LoRA needs >22.5 GB (RTX 4090) and full fine-tuning >70 GB (A100/H100). The PyTorch port does not support LoRA, FSDP or π0-FAST. Multi-node training is not supported. [verified] — [openpi GitHub](https://github.com/Physical-Intelligence/openpi)
  - The π0 paper fine-tuned to new tasks with roughly 1–20 hours of data per task (task-dependent). [KB] — [arXiv 2410.24164](https://arxiv.org/abs/2410.24164)
- **VLA-Adapter**: ~8 h on a single consumer GPU, 24.7 GB VRAM. [verified] — [arXiv 2509.09372](https://arxiv.org/pdf/2509.09372v2)
- **GR00T N1.x**: post-trained per embodiment, with LeRobot-format data and embodiment tags in the Isaac-GR00T repo. The N1.7 Thor tutorial uses LIBERO checkpoints. Exact demo counts for new embodiments were not verified this session. [partial] — [Isaac-GR00T GitHub](https://github.com/NVIDIA/Isaac-GR00T)
- **Gemini Robotics On-Device (2025)**: adapts with 50–100 demos [KB]. **On-Device 2 (2026)**: "<200 examples and several hours of training", but only for trusted testers. [verified, secondary] — [DeepMind On-Device 2](https://deepmind.google/models/gemini-robotics/on-device/); [GCN](https://gcn.com/google-deepmind-gemini-robotics-2-humanoid/20314)
- **LiteVLA (wheeled TurtleBot)**: ~13–15k teleop image→velocity frames (from >60k collected), LoRA r=8, ~2 epochs on CPU. No task-success metrics were reported. [verified] — [arXiv 2511.05642](https://arxiv.org/html/2511.05642v1)
- **Octo**: ~100 demos, fine-tuned in hours on a single 24 GB GPU. [KB] — [arXiv 2405.12213](https://arxiv.org/abs/2405.12213)

### Inferences
- For the PiCar-X, logging the existing pilot's (frame, goal, executed action chunk, outcome) tuples would build a fine-tuning dataset almost for free. Successful hosted-VLM runs serve as demonstrations; π*0.6/RECAP and π0.7 both stress learning from autonomous and corrected data.
- A few hundred short teleoperated or VLM-piloted episodes (tens of thousands of frames at 20 Hz) is in line with what SmolVLA, LiteVLA and OFT used. Training would run on a rented or borrowed 24 GB GPU (RTX 4090/3090/A10/L4) for SmolVLA or VLA-Adapter. The resulting policy would still need off-board inference to beat ~1 Hz.
- The cost/benefit for a small car favours: (1) improving the hosted-VLM pilot (prompting, context, subgoals, async chunking); and (2) optionally distilling it into a tiny on-device reactive policy. Fine-tuning a 3–7B generalist VLA whose pretraining is mostly irrelevant arm data is the weaker option.

### Gaps
- No primary source gives a minimum demo count for adapting SmolVLA, π0 or OFT to a **wheeled/Ackermann** action space.
- GR00T N1.6/N1.7 fine-tuning GPU memory and demo counts were not confirmed this session.
- Whether π0.7 or π0.6 weights are (or will be) open was not found; openpi currently lists only π0, π0-FAST and π0.5.
