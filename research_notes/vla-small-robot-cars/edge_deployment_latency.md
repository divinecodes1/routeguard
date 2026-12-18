# Edge deployment and latency: VLM/VLA inference for a Pi 5 PiCar-X (on-device, IMX500, accelerators, LAN GPU, cloud)

Research date: 2026-11-15. Target hardware: Raspberry Pi 5 (Cortex-A76 x4, CPU only, currently uncooled, idling 82-86 °C), Raspberry Pi AI Camera (Sony IMX500) at the front, OV5647 at the rear. Current pipeline: SSD-MobileNet v1 TFLite on CPU at 3-8 Hz, plus a hosted VLM at about 1 Hz (512-px JPEG, JSON action schema).

## Q1. Raspberry Pi 5 CPU: small-VLM speed (image encode, time to first token, tokens/s) and thermal effects

### Takeaway
On an actively cooled Pi 5 with llama.cpp at Q4_K_M, the smallest VLMs take about 2 s per image for SmolVLM-256M, about 3 s for SmolVLM-500M, about 8 s for Moondream2 and about 10 s for Qwen2-VL-2B (64-token answer). A 3B Qwen2.5-VL took minutes on a long OCR task. That rules the CPU out as a 1 Hz VLM driver, and the user's uncooled Pi, which is already above the 80 °C throttle point at idle, would be slower still. Fitting the official Active Cooler is a precondition for any on-device inference.

### Cited Findings
- Reference table from a Japanese edge-AI blog (Pi 5 8GB, official Active Cooler, llama.cpp, Q4_K_M, 64 output tokens, posted 2026-05-21). Columns are model, image encode, 64-token generation, total per image and peak RAM:
  - SmolVLM-256M: about 0.4 s, about 1.5 s, about 2 s, about 0.5 GB.
  - SmolVLM-500M: about 0.8 s, about 2.5 s, about 3 s, about 0.9 GB.
  - Moondream2 (1.86B): about 3-4 s, about 4-5 s, about 8 s, about 1.5 GB.
  - Qwen2-VL-2B: about 4 s, about 5-6 s, about 10 s, about 1.6 GB.
  - The authors call these "reference values". They say llama.cpp/GGUF runs about 1.5-3x faster than Python transformers on Pi 5, that `-t 4` is the sweet spot, and that these speeds suit triggered inference every few seconds, not real-time video. They suggest a lightweight detector to trigger the VLM. — [Technosphere blog (JP)](https://technosphere.co.jp/blog/raspberry-pi-vlm-edge-ai)
- Token rates derived from that table (64 tokens divided by generation time) are about 43 tok/s for SmolVLM-256M, about 26 for 500M, about 13-16 for Moondream2 and about 11-13 for Qwen2-VL-2B. These are my calculations, not the source's. — [Technosphere blog (JP)](https://technosphere.co.jp/blog/raspberry-pi-vlm-edge-ai)
- Qwen2.5-VL-3B on an OCR task took 145.43 s on a Pi 5, versus 21.27 s on a Jetson Orin Nano and 302.41 s on a Pi 4B 8GB; other models ran out of memory. The model uses about 5 GB of RAM (3.2 GB download). — [LearnOpenCV, "VLM on Edge"](https://learnopencv.com/vlm-on-edge-devices/)
- On a Raspberry Pi 4 (Cortex-A72, 4 GB) with llama-cpp-python/GGUF, SmolVLM-256M in FP32 took about 11 s per inference (0.09 Hz). A LoRA-fine-tuned "LiteVLA" took about 18 min unquantized, about 2 min with a hybrid NF4 backbone and FP32 head, and about 1.5 min with full NF4 (unstable output). The authors report CPU frequency scaling under sustained load and latency spikes from camera capture competing for the same cores. They decouple reasoning from control with ROS 2 action chunking. (Williams et al., arXiv 2511.05642, Nov 2025.) — [Lite VLA paper](https://arxiv.org/html/2511.05642)
- Pi 5 CPU text LLM decode speeds via Ollama (CM5/Pi 5, Jan 2026): Qwen2 1.5B 11.29 tok/s, Qwen2.5-Instruct 1.5B 11.73, DeepSeek-R1 1.5B 9.04, Llama 3.2 3B 4.78. — [CNX Software AI HAT+ 2 review](https://www.cnx-software.com/2026/01/20/raspberry-pi-ai-hat-2-review-a-40-tops-ai-accelerator-tested-with-computer-vision-llm-and-vlm-workloads/)
- A community Ollama run on an 8GB Pi 5 with zram measured Qwen2.5 1.5B at prompt 18.65 tok/s and generation 7.05 tok/s. — [mcleo-d/openclaw-pi-oss notes](https://github.com/mcleo-d/openclaw-pi-oss/blob/main/docs/05-ollama-model-research.md)
- A leaderboard lists SmolLM2-1.7B on Pi 5 (Q4_0_4_4, llama.cpp) at prefill 50.27 and decode 9.24 (units presumably tok/s). — [benchmarklist Edge LLM Pi 5](https://benchmarklist.com/benchmarks/edge_llm_raspberry_pi_5/)
- A llama.cpp server webcam demo for SmolVLM exists (SmolVLM-500M-Instruct-GGUF via `llama-server -hf`). It is a usable pattern for a local OpenAI-compatible VLM endpoint. — [ngxson/smolvlm-realtime-webcam](https://github.com/ngxson/smolvlm-realtime-webcam)
- Thermals, from official Raspberry Pi figures: all boards begin throttling at 80 °C and throttle further at 85 °C. An uncooled Pi 5 under extended load stabilises just above 85 °C. — [Raspberry Pi: Heating and cooling Pi 5](https://www.raspberrypi.com/news/heating-and-cooling-raspberry-pi-5/)
- With the official Active Cooler, sustained llama.cpp-style load peaks around 62-65 °C, and another review reports about 64 °C at 22 °C ambient. These are secondary reviews. — [singularitymoments review](https://singularitymoments.com/content/keeping-the-pi-5-chill-the-raspberry-pi-active-cooler-reviewed-for-local-ai-enthusiasts/); [Specpicks Ollama guide](https://specpicks.com/reviews/local-ai-on-raspberry-pi-5-ollama-guide)
- One unverified claim says throttling cuts sustained tok/s by 15-30% on a bare Pi 5 after about 8 minutes. — [Specpicks cooling guide](https://specpicks.com/reviews/raspberry-pi-5-heatsink-cooling-guide-2026)
- The Technosphere blog recommends the Active Cooler as required, a 27 W USB-C PD supply, and backing off inference at about 78 °C (`vcgencmd measure_temp`). — [Technosphere blog (JP)](https://technosphere.co.jp/blog/raspberry-pi-vlm-edge-ai)

### Inferences
- The user idles at 82-86 °C, so the Pi is already throttling before any inference load. Every CPU number above was measured with active cooling, or reflects throttled behaviour. The Active Cooler (about US$5) is the cheapest high-impact fix and also speeds up the existing SSD-MobileNet loop.
- A local SmolVLM-256M/500M at 2-3 s per frame is roughly 3x slower than the current cloud call (about 1 s). It would also compete with the detector and motor control for the four cores, so it fits only as an offline fallback or a slow "scene description" channel, not as the primary pilot.
- 2B-class VLMs (Qwen2-VL-2B, Moondream2) at 8-10 s per frame are only usable for occasional high-level goal or scene reasoning.

### Gaps
- I found no rigorous, dated Pi 5 benchmark of Gemma 3 4B / Gemma 3n, PaliGemma, Florence-2, SmolVLM2-2.2B, Qwen3-VL-2B or LLaVA variants with image time-to-first-token. The Technosphere table is the only per-model Pi 5 VLM source, it is labelled "reference values", and it does not state the image resolution per model.
- I found no ONNX Runtime or ExecuTorch Pi 5 VLM latency figures.
- Most throttling-impact figures come from blogs; I found no rigorous measurement.

## Q2. VLAs (SmolVLA, MiniVLA, TinyVLA, OpenVLA etc.) on Pi 5 or similar ARM CPUs

### Takeaway
The best-measured data point is SmolVLA (450M) on a passively cooled Pi 5: about 8.2 s per query, giving roughly 6 actions/s from a 50-action chunk. Small action-chunking policies without a VLM backbone (ACT, IMPACT) reach 30-240 actions/s on the same Pi 5. No published work runs OpenVLA (7B) on a Pi, and its throughput even on large GPUs is single-digit Hz.

### Cited Findings
- vla.simd (Nguyen, Truong, Le; arXiv 2609.24274, Sep 2026) measures Raspberry Pi 5 CPU inference (4 threads, NEON, passively cooled). T_q is nominal fp32 latency per query (the median of 15 queries after warm-up). f_eff = H/T_q is the action-supply rate, where H is the number of actions per query.
  - SmolVLA (H=50): T_q 8.19 s, f_eff 6.1 actions/s.
  - Octo-Small (H=4): 0.51 s, 7.8 actions/s; after a 90 s soak 5.8 (fp32) and 11.3 (int8).
  - TurboVLA (H=12): 1.28 s, 9.3 actions/s; 7.2 after the soak.
  - ACT (H=100): 0.92 s, 109 actions/s; 89.9 (fp32) and 242 (int8) after the soak.
  - IMPACT (H=50): 1.21 s, 41 actions/s; 33.5 (fp32) and 81.2 (int8) after the soak.
  - Diffusion Policy (10 steps): 5.08 s; (100 steps): 40.1 s.
  - W8A8 quantization speeds up ACT 2.68x, IMPACT 2.39x and Octo-Small 1.73x on the Pi 5. For comparison, SmolVLA on an Apple M4 reaches 73 actions/s and on a Ryzen 5 5500 38 actions/s.
  - Source: [vla.simd paper](https://arxiv.org/html/2609.24274v1)
- A separate project timed SmolVLA on a single CPU thread in PyTorch fp32 at about 9.4 s p50 per chunk (10.1 s with split graphs from Python, 9.95 s from C++), versus about 290 ms per chunk on GPU-class hardware. — [jakhon37/smolvla-latency](https://github.com/jakhon37/smolvla-latency)
- A separate CPU benchmark found SmolVLA's warm median at about 7.1 s and calls it "too slow for continuous 20 Hz chunk generation". — [krmayn/robotics-ai-comparison exp 005](https://github.com/krmayn/robotics-ai-comparison/blob/main/experiments/005-inference-latency/README.md)
- On a Horizon BPU (a non-Pi edge NPU), SmolVLA-0.45B prefill took about 74 ms at a 512-token prefix and about 899 ms at 2048 tokens, and action-expert decoding took about 12-50 ms. (EdgeFM, arXiv 2604.27476.) — [EdgeFM paper](https://arxiv.org/pdf/2604.27476)
- Lite VLA (SmolVLM-256M backbone with LoRA, GGUF, Pi 4): about 2 min per inference in hybrid NF4, run asynchronously from control via ROS 2 action chunking. — [Lite VLA paper](https://arxiv.org/html/2511.05642)
- OpenVLA's single-step policy reportedly caps at 5.8 Hz even on Hopper/Ada-class GPUs. This is a vendor blog, so treat it cautiously. — [Yotta Labs VLA GPU benchmarks](https://www.yottalabs.ai/post/vla-inference-gpu-benchmarks.md)

### Inferences
- SmolVLA on the Pi 5 CPU (about 8 s per chunk, with no thermal headroom on this uncooled unit) is workable only if the car executes long chunks slowly. It is not suitable for reactive driving.
- The Pi 5 CPU handles small chunked policies (ACT/IMPACT class, tens of ms per action effective) well. A learned low-level policy distilled from VLM decisions or teleop is feasible on-device, while language-level reasoning stays remote.
- None of these VLAs were trained on car-like (Ackermann) robots. They target arms (SO-100, LIBERO, ALOHA), so a PiCar-X would need its own fine-tuning data regardless of compute placement.

### Gaps
- I found no published MiniVLA, TinyVLA or OpenVLA (quantized) latency on a Pi 5, and no SmolVLA on Hailo-10H.
- vla.simd does not report thermal logs or cooled-versus-uncooled SmolVLA numbers.

## Q3. Pi 5 accelerators: AI HAT+ (Hailo-8/8L), AI HAT+ 2 (Hailo-10H), Coral

### Takeaway
The Hailo HATs are excellent for CNN perception (detectors and segmentation at tens to over 100 FPS). The AI HAT+ 2 (Hailo-10H, 40 TOPS, 8 GB onboard, $130) can run 1.5-3B LLMs and Qwen2-VL-2B, but LLM decode is slower than the Pi 5 CPU because both are LPDDR4X-bandwidth-bound. Its value is offloading the CPU, not speed. Neither HAT is a path to a fast on-board VLA.

### Cited Findings
- AI HAT+ 2 (Hailo-10H): 40 TOPS, 8 GB on-board RAM, US$130; the first-gen AI HAT+ (26 TOPS) is $110. Reviewed by CNX Software in January 2026. — [CNX Software review](https://www.cnx-software.com/2026/01/20/raspberry-pi-ai-hat-2-review-a-40-tops-ai-accelerator-tested-with-computer-vision-llm-and-vlm-workloads/)
- Decode speed on the HAT+ 2 (hailo-ollama) versus the Pi 5/CM5 CPU (Ollama), in tok/s:
  - Qwen2 1.5B: 5.89 vs 11.29.
  - Qwen2.5-Instruct 1.5B: 6.74 vs 11.73.
  - Qwen2.5-Coder 1.5B: 8.06 vs 10.26.
  - DeepSeek-R1 1.5B: 6.72 vs 9.04.
  - Llama 3.2 3B: 2.60 vs 4.78.
  - The HAT figures may include prompt evaluation time.
  - Eben Upton attributes the gap to memory bandwidth: both use LPDDR4X-4267.
  - Host CPU stays near idle with the HAT.
  - Power draw for DeepSeek R1 1.5B was 7.2-7.6 W (Pi 5 2GB plus HAT) versus 10.2-10.6 W (CPU on CM5).
  - The hailo-ollama model list is deepseek_r1_distill_qwen:1.5b, llama3.2:3b, qwen2.5-coder:1.5b, qwen2.5-instruct:1.5b and qwen2:1.5b.
  - Qwen2-VL-2B-Instruct runs (camera demo), but no latency was published.
  - Source: [CNX Software review](https://www.cnx-software.com/2026/01/20/raspberry-pi-ai-hat-2-review-a-40-tops-ai-accelerator-tested-with-computer-vision-llm-and-vlm-workloads/)
- Other HAT+ 2 measurements: one blog reports TTFT averaging 0.7 s with 6.9 tok/s output (versus 12.0 tok/s on the Pi CPU via llama.cpp) — [marius.blog](https://marius.blog/raspberry-pi-ai-hat-plus-2/). Another reports qwen2:1.5b at 8.03 tok/s — [schwab.sh benchmarks](https://www.schwab.sh/blog/hailo-ai-hat-benchmarks/).
- A hobbyist project reports Qwen2-VL-2B on the Pi 5 + AI HAT+ 2 at about 7 tok/s including image prefill, with about 8 s to load warm and 33 s cold from SD. The project says the HAT's value is vision (YOLO at 15-20 fps versus about 1 on the CPU) and a free CPU. — [MarioCruz/ML-AI](https://github.com/MarioCruz/ML-AI)
- Hailo-8 (26 TOPS AI HAT+) vision throughput on Pi 5 varies with test setup:
  - YOLOv8s about 80 FPS, YOLOv8n about 136 FPS (batch 8) and YOLOv8m 50-60 FPS — [raspberry.tips tutorial](https://raspberry.tips/en/raspberrypi-tutorials/raspberry-pi-ai-hat-plus-ai-acceleration).
  - 640x640 YOLO at batch 8 with 720p video: 76.99 FPS on one stream at PCIe Gen 3, 39.82 at Gen 2 — [Seeed multistream benchmark (JP)](https://wiki.seeedstudio.com/ja/benchmark_of_multistream_inference_on_raspberrypi5_with_hailo8/).
  - YOLOv8l 19.6 FPS (async, 8 in flight) and DeepLabV3 segmentation 121.9 FPS. This is a competitor's (Sixfab/DEEPX) test; its DX-M1M reached 50.1 FPS on YOLOv8l — [Sixfab benchmark](https://sixfab.com/blog/raspberry-pi-5-ai-hat-benchmark-deepx-vs-hailo/).
- Official documentation confirms the AI HAT+ is rated at 26 INT8 TOPS (Hailo-8) but publishes no FPS table. — [Raspberry Pi AI HAT+ docs](https://raspberrypi.com/documentation/accessories/ai-hat-plus.html)
- The CNX reviewer says the Hailo-10H matches the first-gen Hailo-8 HAT for vision but gives no FPS. — [CNX Software review](https://www.cnx-software.com/2026/01/20/raspberry-pi-ai-hat-2-review-a-40-tops-ai-accelerator-tested-with-computer-vision-llm-and-vlm-workloads/)

### Inferences
- For this car, the IMX500 already provides on-sensor detection for free (see Q4). A Hailo HAT would add value only if more perception is needed: segmentation for lane or floor-free-space, a second camera's detector, or depth.
- On the PiCar-X, the AI HAT+ / HAT+ 2 also competes with the Robot HAT for the GPIO header and uses the PCIe FFC. Mechanical fit needs checking; I have no source for this.
- The HAT+ 2's Qwen2-VL-2B at about 7 tok/s (several seconds per image) does not beat the 1 s cloud call for control. It would mainly provide an offline fallback without loading the CPU.

### Gaps
- I found no published Hailo-10H image-to-first-token latency for Qwen2-VL-2B, and no VLA support on Hailo.
- I found no 2025-2026 Coral (Edge TPU) Pi 5 benchmarks in this pass. Coral is a legacy option (USB, TFLite-only, limited Python 3.11 support historically), but I did not verify its current status, so I am not citing it.
- I did not check the AI HAT+ Hailo-8L (13 TOPS) variant's FPS.

## Q4. IMX500 (Raspberry Pi AI Camera): supported models, packaging flow, FPS, Picamera2 usage

### Takeaway
The IMX500 runs small quantized CNNs (an approximately 8 MB budget for weights plus activations, input at most 640x480x3 uint8) on-sensor, and outputs tensors alongside frames. The official zoo includes YOLO11n/YOLOv8n with on-chip post-processing, NanoDet, EfficientDet-Lite0, SSD-MobileNetV2-FPNLite 320, DeepLabv3+ segmentation 320x320, HigherHRNet pose and many classifiers. Low-res models reach about 20-30 FPS, which removes the CPU detector (currently 3-8 Hz) almost entirely. It cannot run any VLM or VLA.

### Cited Findings
- Official model zoo (`sudo apt install imx500-models`, installed to `/usr/share/imx500-models/`, distributed as `.rpk`). "pp" means post-processing runs on the IMX500.
  - Detection (COCO mAP): YOLO11n (pp) 640x640 0.374; YOLOv8n (pp) 640x640 0.279; NanoDet Plus 416x416 0.332 (pp version 0.320); EfficientDet-Lite0 (pp) 320x320 0.252; SSD MobileNetV2 FPN-Lite (pp) 320x320 0.218.
  - Segmentation: DeepLabv3Plus 320x320, VOC mIoU 0.7214.
  - Pose: HigherHRNet 288x384, COCO-kp mAP 0.188.
  - Classification: EfficientNet-B0/Lite0/V2-B0..B2, MobileNetV2, MobileViT-XS/XXS, RegNet, ResNet-18, ShuffleNetV2, SqueezeNet, MnasNet, at 224-260 px.
  - The repository publishes no FPS figures.
  - Source: [raspberrypi/imx500-models](https://github.com/raspberrypi/imx500-models)
- Memory and input limits: the IMX500 has about 8 MB for AI operations, covering parameters and feature tensors — [Midokura, Edge AI challenges](https://midokura.com/edge-ai-challenges/). Arducam's SDK lists a quantized model size of at most 8 MB and a uint8 input of at most 640x480x3 — [ArducamIMX500SDK](https://github.com/ArduCAM/ArducamIMX500SDK).
- Models must be static, with no loops or conditionals, and use only supported layers. The pipeline is Model Compression Toolkit, then the IMX500 Converter, then the IMX500 Packager. — [Midokura](https://midokura.com/edge-ai-challenges/)
- Official conversion flow (Raspberry Pi docs):
  1. Start with a float PyTorch or TensorFlow model.
  2. Run `pip install edge-mdt[pt]` or `edge-mdt[tf]`, in separate virtual environments.
  3. Quantize with Sony MCT, which outputs ONNX (PyTorch) or Keras (TensorFlow).
  4. Run `imxconv-pt -i model.onnx -o out/` or `imxconv-tf`. The option `--no-input-persistency` saves accelerator memory.
  5. On the Pi, install `imx500-tools`, then run `imx500-package -i packerOut.zip -o out/` to produce `network.rpk`.
  - Steps 1-4 normally run on a desktop.
  - The firmware upload at camera start "might take several minutes" if the model isn't cached; the RP2040 on the camera caches firmware.
  - Source: [Raspberry Pi AI Camera docs](https://www.raspberrypi.com/documentation/accessories/ai-camera.html)
- Picamera2 usage: create `IMX500(model_file)` before `Picamera2()`. The helpers are `get_outputs()`, `get_input_size()`, `set_inference_roi_abs()`, `set_inference_aspect_ratio()`, `convert_inference_coords()`, `get_kpi_info()` (for timing KPIs) and `show_network_fw_progress_bar()`. Examples are in `picamera2/examples/imx500/` (`imx500_object_detection_demo.py --model ...`, `imx500_pose_estimation_higherhrnet_demo.py`, plus classification and segmentation scripts). SSD output needs no significant host processing, while pose output needs host-side post-processing. — [Raspberry Pi AI Camera docs](https://www.raspberrypi.com/documentation/accessories/ai-camera.html)
- Frame rates: some heavier zoo models run at about 20 FPS but only at low input resolution (256x256 or lower), and full-resolution video with AI processing is limited to 30 FPS. — [magazinmehatronika AI Camera review](https://magazinmehatronika.com/en/raspberry-pi-ai-camera-review-even-more-approachable-ai/)
- Arducam's IMX500 modules quote 10-20 FPS with AI at 2016x2300, and 20 FPS at 1024x600, on non-Pi hosts. — [Arducam UVC IMX500](https://www.arducam.com/arducam-uvc-ai-camera-module-powered-by-imx500.html); [Arducam ESP32-P4 IMX500 datasheet](https://cdn.arducam.com/wp-content/uploads/2026/04/Arducam_B0642_IMX500_AI_Camera_for_MCU_Datasheet.pdf)

### Inferences
- Replacing the CPU SSD-MobileNet v1 TFLite (3-8 Hz) with the on-sensor SSD-MobileNetV2-FPNLite or YOLO11n `.rpk` should give detections at roughly camera rate (about 20-30 FPS) with near-zero Pi CPU cost. It also lowers SoC heat, which matters given the thermal state.
- DeepLabv3+ on-sensor segmentation (VOC classes) is not a floor or lane segmenter. A custom MCT-quantized small segmentation network for floor or free space under 8 MB is plausible but needs training.
- A useful hybrid pattern is IMX500 detections as structured text (class, box, distance proxy) passed to the remote VLM in the JSON prompt, alongside or instead of the JPEG. This shrinks payload and latency.

### Gaps
- No official per-model FPS table exists. I found no official Sony number for the IMX500's exact NPU memory or supported-op list in this pass; Midokura and Arducam are secondary.
- I found no measurement of Pi CPU utilisation while running IMX500 inference.

## Q5. Hybrid LAN GPU or cloud: per-step latency, network round trips, serving patterns, cloud VLM latency and cost

### Takeaway
A LAN GPU policy server is the only option that gives sub-100-ms action steps. On an RTX 4090, SmolVLA round-trips in under 100 ms over gRPC with LeRobot async inference, and pi0 runs in 73 ms on-board or 86 ms including 13 ms of network. Cloud VLMs land at roughly 0.2-1 s per call for non-reasoning "lite" models at fractions of a cent per frame. Measured TTFT varies widely (seconds) on aggregate leaderboards, especially for reasoning-enabled variants. The user's current 1 Hz cloud pilot sits at the practical limit of hosted VLMs.

### Cited Findings
- LeRobot async inference splits the system into a `RobotClient` (on the robot) and a `PolicyServer` (on the GPU), connected over gRPC. With SmolVLA on an RTX 4090 on a local network, round-trip latency stays under 100 ms. Async inference cuts task completion time about 2x with comparable success. Flags include `--fps` and `--inference_latency`. — [HF blog: Asynchronous Robot Inference](https://huggingface.co/blog/async-robot-inference); [LeRobot async docs](https://huggingface.co/docs/lerobot/async)
- LeRobot paper (arXiv 2602.22818), SO-100 experiments: sync averaged 13.75 s per task versus 9.70 s async, with success 78.3% (sync) versus 73.3% (async). — [LeRobot paper](https://arxiv.org/pdf/2602.22818)
- LeRobot docs say async inference suits large models with high inference latency, while Real-Time Chunking (RTC) targets flow-matching policies like SmolVLA, and the two can be combined. — [LeRobot RTC docs](https://huggingface.co/docs/lerobot/en/rtc)
- A known problem report: a user's async setup received observations at about 5.95 FPS against a 30 FPS target and the robot never moved. — [lerobot issue #1500](https://github.com/huggingface/lerobot/issues/1500)
- pi0 on an RTX 4090 takes 73 ms on-board (image encoders, forward pass and 10 flow-matching steps) and 86 ms off-board, which includes 13 ms of network latency. It produces an H-step chunk per call. — [pi0 paper, arXiv 2410.24164](https://arxiv.org/pdf/2410.24164)
- An optimized pi0 pipeline runs at about 20.0 ms with one camera view, 27.3 ms with two and 36.8 ms with three on one RTX 4090, claiming a 30 Hz frame rate. — [Running VLAs at Real-time Speed, arXiv 2510.26742](https://arxiv.org/html/2510.26742v1)
- pi0.5 on an RTX 4090 (bf16, 5 denoising steps) takes about 109-139 ms total. — [Real-Time Chunking paper, arXiv 2506.07339](https://arxiv.org/html/2506.07339v2)
- OpenVLA-OFT+ on an A100 (ALOHA, chunk K=25) reaches 77.9 Hz throughput with 0.321 s latency, versus pi0 at 291.6 Hz and 0.086 s. OFT uses parallel decoding in a single forward pass. — [OpenVLA-OFT paper, arXiv 2502.19645](https://arxiv.org/pdf/2502.19645)
- SmolVLA takes about 290 ms per chunk on GPU-class hardware (single repository measurement). — [jakhon37/smolvla-latency](https://github.com/jakhon37/smolvla-latency)
- Jetson Orin Nano, as an edge comparison: Qwen2.5-VL-3B took 21.27 s versus 145.43 s on Pi 5 on the same OCR task (a long-output task, not a control step). — [LearnOpenCV](https://learnopencv.com/vlm-on-edge-devices/)
- A local VLM server on a GPU (Qwen2.5-VL-7B via PhotoPrism) took a median of 2.7 s per image for label generation, a long output. — [PhotoPrism model comparison](https://docs.photoprism.app/developer-guide/vision/model-comparison/)
- Cloud latency comes from Artificial Analysis, text prompts averaged over five days:
  - Gemini 3.1 Flash-Lite TTFT 4.79 s versus Claude 4.5 Haiku (Reasoning) 19.39 s.
  - On a newer page, Gemini 3.5 Flash-Lite 5.08 s versus Claude 4.5 Haiku (Reasoning) 44.28 s.
  - Reasoning modes inflate TTFT, and these figures include queueing on long prompts, so they are not representative of a minimal-reasoning JSON call.
  - Sources: [Artificial Analysis: 3.1 Flash-Lite vs Haiku 4.5](https://artificialanalysis.ai/models/comparisons/gemini-3-1-flash-lite-preview-vs-claude-4-5-haiku-reasoning); [Artificial Analysis: 3.5 Flash-Lite vs Haiku 4.5](https://artificialanalysis.ai/models/comparisons/gemini-3-5-flash-lite-vs-claude-4-5-haiku-reasoning)
- Google reportedly claims a median first-token latency of 180 ms for Gemini 3.1 Flash-Lite versus 220 ms for GPT-5 Mini. This is a secondary blog repeating a vendor claim without methodology. — [digitalapplied blog](https://www.digitalapplied.com/blog/gemini-3-1-flash-lite-cheapest-ai-beats-gpt-5-mini)
- Another comparison lists GPT-5 Mini TTFT at 80.3 s (reasoning-heavy default) and Gemini 3.5 Flash at 11.8 s. This conflicts strongly with the vendor claims above, which shows how dependent these figures are on reasoning settings. — [opper.ai compare](https://opper.ai/compare/google/gemini-3-5-flash/openai/gpt-5-mini/anthropic/claude-haiku-4-5)
- Gemini API standard paid prices per 1M tokens (page fetched 2026-11-15):
  - Gemini 2.5 Flash-Lite: $0.10 in, $0.40 out.
  - Gemini 3.1 Flash-Lite: $0.25 in, $1.50 out.
  - Gemini 3.5 Flash-Lite: $0.30 in, $2.50 out.
  - Gemini 3 Flash Preview: $0.50 in, $3.00 out.
  - Gemini 3.6 and 3.8 Flash: $0.75 in, $3.75 out through 2026-12-31, rising to $1.50 in and $7.50 out from 2027-01-01.
  - Gemini 2.5 Flash is deprecated and routes to 3.5 Flash-Lite on 2026-12-01.
  - Source: [Google AI Studio pricing](https://aistudio.google.com/docs/pricing)

### Inferences
- Cost per 1k image requests, as an illustrative calculation of my own: assume about 1,000 input tokens per call (one small image plus the prompt and JSON schema) and about 50 output tokens.
  - Gemini 2.5 Flash-Lite: about $0.10 + $0.02, roughly $0.12 per 1k calls.
  - Gemini 3.1 Flash-Lite: about $0.25 + $0.075, roughly $0.33 per 1k calls.
  - Gemini 3.6/3.8 Flash (2026 price): about $0.75 + $0.19, roughly $0.94 per 1k calls.
  - At 1 Hz, one hour of driving is 3,600 calls, or about $0.43-$3.40 per hour on these tiers.
  - The per-image token count depends on the provider's image tokenisation. I did not verify it from a fetched source; Gemini has historically used 258 tokens per small image tile.
- For a 1 Hz high-level pilot, latency is dominated by provider queueing and reasoning settings, not by the JPEG upload (a 512-px JPEG is about 30-60 KB, which takes only tens of ms on Wi-Fi). The practical levers are disabling or minimising reasoning, keeping outputs tiny, using a low image-detail setting, and reusing persistent HTTP/2 connections. These levers are standard practice; I found no measured breakdown.
- A recommended architecture shape consistent with the evidence has three layers:
  - Fast loop (20-30 Hz, on the Pi): IMX500 on-sensor detection plus a simple reactive controller (obstacle stop, lane/line following), and optionally a tiny ACT-style policy on the CPU.
  - Mid loop (5-30 Hz, optional): LAN GPU running a fine-tuned SmolVLA or pi0 via LeRobot async inference over gRPC at under 100 ms round trip.
  - Slow loop (about 0.5-1 Hz): cloud VLM for goals and semantic decisions, with action chunks or waypoints executed locally while the next call is in flight (the async pattern from LeRobot and Lite VLA).
  - On-device VLMs (SmolVLM-256M/500M, about 2-3 s) serve as an offline fallback only.

### Gaps
- I found no measured image-input (vision) TTFT benchmarks for GPT-5.x-mini, Gemini Flash-Lite or Claude Haiku. All aggregate figures are text-prompt and setting-dependent, so a direct measurement from the Pi over Wi-Fi is needed.
- OpenAI and Azure OpenAI pricing (gpt-5.x-mini/nano) could not be fetched (openai.com returned 403). Anthropic Haiku pricing was not checked in this pass.
- I found no ZeroMQ or WebRTC robot-streaming latency measurements specific to a Pi 5 over Wi-Fi. The only measured network component is pi0's 13 ms off-board overhead, on unspecified networking.
- I found no OpenVLA-OFT latency on an RTX 3060/4090 or Apple Silicon, and no Jetson Orin VLA (SmolVLA/pi0) step latency in this pass.
