# Data collection and training/distillation of a small on-device driving policy for a hobby robot car (as of Nov 2026)

Scope: SunFounder PiCar-X v2.0 (Ackermann, 1/14 scale), Raspberry Pi 5 (CPU only), Sony IMX500 AI Camera. The existing VLA pilot calls a hosted VLM at about 1 Hz and logs steps.jsonl, 512-px JPEGs and episode.json under data/vla_episodes/<time>/. Joystick teleop runs from a phone web app.

Note on sourcing: items marked **[fetched]** were read in full during this session. Items marked **[snippet]** come only from search-result summaries. Items marked **[prior knowledge, not re-verified]** are well-known references I did not re-open this session, so check them before quoting exact numbers.

---

## 1. LeRobot dataset format, converting custom episodes, recording/training APIs, mobile-robot support, episode counts and hardware

### Takeaway
LeRobotDataset v3.0 (lerobot >= 0.4.0) stores frame data as Parquet shards, camera streams as MP4 shards and metadata in `meta/`. Custom logs such as `data/vla_episodes/` convert with a short script using `LeRobotDataset.create()`, `add_frame()`, `save_episode()` and `finalize()`. HF recommends about 50 episodes as a starting point for fine-tuning SmolVLA (450M). 20k steps take about 4 h on one A100. Training is a GPU or Colab job; the Pi only collects data and runs inference of small models.

### Cited Findings
- **v3 layout [fetched]:** `meta/info.json` holds the canonical schema (features, shapes, dtypes), FPS, codebase version and path templates for the data and video shards. `meta/stats.json` holds global mean/std/min/max used for normalisation. `meta/tasks.parquet` maps natural-language task descriptions to integer IDs "for task-conditioned policies". `meta/episodes/` holds per-episode records (lengths, tasks, offsets) as chunked Parquet. `data/` holds Parquet shards and `videos/` holds MP4 shards per camera, with many episodes per file. — [LeRobot docs: LeRobotDataset v3.0](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)
- **v2.1 vs v3 paths [fetched]:** v2.1 used `data/chunk-000/episode_000000.parquet`, `videos/chunk-000/camera/episode_000000.mp4` and `meta/episodes.jsonl`. v3 uses `data/chunk-000/file-000.parquet`, `videos/camera/chunk-000/file-000.mp4` and `meta/episodes/chunk-000/file-000.parquet`. The migration command is `python -m lerobot.scripts.convert_dataset_v21_to_v30 --repo-id=<HF_USER/DATASET_ID>`. Claimed benefit: "3-5x reduction in initialization time". — [LeRobot docs: Porting datasets v3](https://huggingface.co/docs/lerobot/porting_datasets_v3); [v3 doc](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)
- **File size defaults [snippet, third-party]:** about 100 MB per Parquet file and 200 MB per video file, so 1000 episodes fit in tens of files. — [sebastiandavidlee blog](https://sebastiandavidlee.github.io/seb-lab/lerobot-study/data.html)
- **Programmatic creation [fetched]:** the pattern is `dataset = LeRobotDataset.create(...)`, then `dataset.add_frame(frame)` for each frame and `dataset.save_episode()` for each episode. Finish with `dataset.finalize()` and then `dataset.push_to_hub()`. "Without calling `finalize()`, your parquet files will be incomplete". — [v3 doc](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)
- **Example feature schema [fetched]:** DROID's port uses `"observation.images.<cam>": {"dtype":"video","shape":(180,320,3),"names":["height","width","channels"]}`, `"observation.state": {"dtype":"float32","shape":(8,)}`, `"action": {"dtype":"float32","shape":(8,)}` and a string `language_instruction`. — [Porting datasets v3](https://huggingface.co/docs/lerobot/porting_datasets_v3)
- **Conversion from other formats [snippet]:** the official porting guide has HDF5 and RLDS examples. Raw video plus CSV can go through `LeRobotDataset.create()` and `add_frame()`, with `task` included in each frame. — [Mintlify mirror of porting docs](https://www.mintlify.com/huggingface/lerobot/datasets/porting-datasets); [Claru guide](https://claru.ai/formats/lerobot-format)
- **Recording CLI [fetched]:** `lerobot-record --robot.type=... --robot.cameras="{ front: {type: opencv, index_or_path: 0, width: 1920, height: 1080, fps: 30}}" --teleop.type=... --dataset.repo_id=${HF_USER}/record-test --dataset.num_episodes=5 --dataset.single_task="Grab the black cube" --dataset.streaming_encoding=true`. — [v3 doc](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)
- **Temporal windows [fetched]:** `delta_timestamps={"observation.images.front_left": [-0.2,-0.1,0.0]}` returns stacked `[T,C,H,W]` frames. This is useful for frame history in a driving policy. — [v3 doc](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)
- **Augmentation [fetched]:** transforms apply only at training time, so raw frames stay stored. Built-ins include ColorJitter, SharpnessJitter, RandomAffine, GaussianNoise, MotionBlur, JPEGCompression, RandomShadow, CoarseDropout, GammaCorrection and PlanckianJitter. The default is `max_num_transforms=3` and transforms are disabled unless `enable=True`. — [v3 doc](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)
- **Streaming/Lance [fetched]:** `--dataset.streaming=true` trains from the Hub without downloading. An optional LanceDB backend lets you add columns such as scores, embeddings or corrected labels "without rewriting the videos", which suits relabelling with VLM annotations. — [v3 doc](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)
- **A real driving dataset already ships in this format [fetched]:** the docs' loading example uses `yaak-ai/L2D-v3`, a car driving dataset with camera key `observation.images.front_left`. — [v3 doc](https://huggingface.co/docs/lerobot/lerobot-dataset-v3)
- **SmolVLA fine-tuning numbers [fetched]:** "We recommend recording ~50 episodes of your task as a starting point." The paper dataset had 50 episodes across 5 cube positions, 10 per position. "We tried similar dataset with 25 episodes, and it was not enough leading to a bad performance." The base model is `smolvla_base` with 450M parameters. "Training the model for 20k steps will roughly take ~4 hrs on a single A100 GPU". The example uses `--batch_size=64 --steps=20000`, and there is a Colab notebook for users without a GPU. RTC inference (`--inference.type=rtc`) gives "smoother motion when inference is slow, e.g. on low-power hardware". Camera names must be remapped to `camera1/2/3` via `--rename_map`. — [LeRobot docs: SmolVLA](https://huggingface.co/docs/lerobot/smolvla)
- **Default and rule-of-thumb episode counts [snippet]:** the IL tutorial's default `--dataset.num_episodes` is 50. One third-party guide puts diminishing returns at around 80-150 episodes for a single task. — [LeRobot IL robots docs](https://huggingface.co/docs/lerobot/il_robots); [roboticscenter.ai (third-party)](https://roboticscenter.ai/learn/paths/lerobot/unit-6-iterate)
- **Mobile robots [snippet]:** LeRobot supports LeKiwi, a mobile base with an SO-101 arm, alongside SO-101 and Koch. Community models exist for ACT on LeKiwi (`BravoRobots/act_lekiwi_record1`) and SmolVLA on LeKiwi (`HyeonseokE/smolvla_lekiwi_spin_cycle`), run with `--robot.type=lekiwi_client`. ACT is the recommended first policy. — [LeRobot docs index](https://huggingface.co/docs/lerobot/en); [act_lekiwi_record1](https://huggingface.co/BravoRobots/act_lekiwi_record1); [smolvla_lekiwi_spin_cycle](https://huggingface.co/HyeonseokE/smolvla_lekiwi_spin_cycle)
- **CLI churn [snippet]:** older docs use `python -m lerobot.record` and `lerobot/scripts/train.py`, while newer ones use `lerobot-record`, `lerobot-train` and `lerobot-rollout`. Pin your LeRobot version. — [search summary of LeRobot docs](https://huggingface.co/docs/lerobot/getting_started_real_world_robot)

### Inferences
- **Mapping existing logs to v3:** each `data/vla_episodes/<time>/` becomes one episode, and `instruction` becomes the `task` string.
  - The 512-px JPEGs become `observation.images.front`, preferably downscaled to the training resolution, for example 160x120 or 224x224.
  - The executed steering and throttle become `action` (float32, shape (2,)): steering angle in degrees normalised to [-1,1], plus speed.
  - Ultrasonic distance, grayscale sensors, current servo angle and camera pan/tilt can go in `observation.state`.
  - `episode.json` result (done/failed/stopped) and VLM latency can go in extra columns, or be used to filter episodes.
- **Logging rate:** VLM steps happen at about 1 Hz, while the motors are commanded through an action chunk. Log at the *control* rate (10-20 Hz) with the actually executed command, not only at VLM-query times. Otherwise there is too little temporal supervision for a 10+ Hz student.
- **LeRobot's role:** it is useful mainly as a storage, visualisation and Hub format, and for trying ACT or SmolVLA as an off-board or GPU baseline. SmolVLA (450M) is not realistic at 10 Hz on a Pi 5 CPU, so the on-device student should be a custom small CNN trained from the same dataset.

### Gaps
- I did not verify the exact current `LeRobotDataset.create()` signature (`repo_id`, `fps`, `features`, `robot_type`, `use_videos`, `root`) against the latest release. Check `lerobot/datasets/lerobot_dataset.py` in the installed version.
- I found no official LeRobot robot class for wheeled Ackermann cars such as PiCar-X or Donkey. A custom `Robot` subclass or direct `add_frame` conversion is needed.
- I found no official episode-count guidance for ACT or Diffusion Policy on mobile or driving tasks.

---

## 2. Prior small-car learning projects: DonkeyCar, Duckietown, F1TENTH, JetBot, PilotNet

### Takeaway
Hobby-scale behavioural cloning works with surprisingly little data, provided it is clean and consistent. Reported amounts:
- DonkeyCar: 5-20k frames, about 10-20 laps.
- JetBot road following: about 120-200 labelled images for a ResNet18 regressor.
- Duckietown's AI-DO 2019 lane-following winner: imitation of a PD-controller expert, mixing real and simulated logs.

Generalisation beyond the training track remains the main weakness.

### Cited Findings
- **DonkeyCar data guidance [fetched]:** "10-20 laps of good data (5-20k images)". The erase button removes "the last 100 records", about 5 s at the 20 Hz drive loop. `AUTO_RECORD_ON_THROTTLE = True`; `donkey tubclean` removes mistakes. On two-lane tracks, drive about 33% in each lane and 33% transitioning between them. Behaviour models need "at least 50, but more like 100" state transitions. "If your data has segments where you drive off the track, then there will be an aspect of the trained model that will reflect that." — [DonkeyCar docs: Train an autopilot with Keras](https://docs.donkeycar.com/guide/deep_learning/train_autopilot/)
- **DonkeyCar training and deployment [fetched]:**
  - The training command is `donkey train --tub ./data --model ./models/mypilot.h5 --type ...`.
  - Augmentations `['MULTIPLY','BLUR']` apply only during training. Transformations `['CROP']` or `['TRAPEZE']` must match between training and driving.
  - Since 4.3.0 a `.tflite` file is created automatically. "On RPi, the tflite model will be the fastest". The drive command is `--type tflite_linear`.
  - Training is done on a host PC, not on the Pi.

  — [DonkeyCar docs](https://docs.donkeycar.com/guide/deep_learning/train_autopilot/)
- **DonkeyCar model types [snippet]:** the CLI accepts `--type linear|categorical|inferred|...`. "Linear" is described as a simple network suited to simple tracks. — [mintlify DonkeyCar CLI mirror](https://mintlify.wiki/autorope/donkeycar/cli/train)
- **DonkeyCar data in practice [snippet, one course]:** "10,000 records is recommended to see any behavior". The team needed almost 30,000 records for a working model. — [Univ. of Tartu DeltaX course](https://courses.cs.ut.ee/t/DeltaXSelfDriving/Main/Data)
- **DonkeyCar defaults [prior knowledge, not re-verified]:** default camera input is 160x120 RGB (`IMAGE_W=160, IMAGE_H=120`) and the default `DRIVE_LOOP_HZ=20`. The 20 Hz figure is consistent with the fetched "100 records ≈ 5 s".
- **JetBot road following [snippet]:** a ResNet18 has its final layer replaced with 2 outputs (x,y target point) and is trained by regression on images labelled by clicking a target point. One course reports a working model after only 123 images. A secondhand claim says NVIDIA states 150-200 images suffice. — [UAEU ELEC 395 JetBot notebook](https://faculty.uaeu.ac.ae/mffbataineh/week12.html); [JetBot road following example](https://tokk-nv.github.io/jetbot/master/examples/road_following.html); [student blog](https://bell-orchid-xese.squarespace.com/blogs/ai-student-blog/student-blog-project-bridging-ai-and-robotics)
- **Duckietown AI-DO [snippet]:** Sazanovich et al. trained a CNN by imitation learning, with a PD-controller expert, outputting left and right wheel voltages under an MSE loss. Training mixed real Duckietown logs and simulation data, and the entry took **1st place at the AIDO 2019 Lane Following challenge**. The hybrid real+sim model drove about 3.5 more tiles than a real-only model. Accepted to the ICML 2020 AIAD workshop. — [arXiv 2007.03514](https://arxiv.org/abs/2007.03514)
- **AI-DO competition [snippet]:** the challenges range "from simple lane-following to fleet management". The authors note that algorithms best in simulation often fail on the real robot, and vice versa. — [Zilly et al., arXiv 1903.02503](https://arxiv.org/abs/1903.02503)
- **PilotNet [snippet]:**
  - A CNN maps raw pixels from one front camera to steering. About 72 hours of driving data had been collected as of March 2016, and the system runs at 30 FPS on a DRIVE PX.
  - Early tests reportedly ran 98% autonomously; this figure is from secondary coverage.
  - The often-quoted 250k-parameter figure was not confirmed in what I read.

  — [arXiv 1604.07316](https://arxiv.org/abs/1604.07316); [NVIDIA blog](https://developer.nvidia.com/blog/deep-learning-self-driving-cars/); [Computerworld](https://www2.computerworld.com.au/article/598917/nvidia-gpu-powered-autonomous-car-teaches-itself-see-steer/)
- **F1TENTH [snippet]:** recent end-to-end imitation work is mostly LiDAR-based, not camera-based.
  - End2Race (Sep 2025) uses a GRU on sigmoid-normalised LiDAR "spatial pressure tokens". It imitates a lattice planner with a Pure Pursuit expert.
  - It reports a 94.2% safety rate over 2,400 overtaking scenarios and 59.2% overtake success in simulation, with inference under 0.5 ms.
  - Sun et al. 2022 benchmark imitation-learning policies (LiDAR input, pure-pursuit expert).
  - The "Beat-the-Expert" project bootstraps PPO from an HG-DAgger policy.

  — [End2Race arXiv 2509.16894](https://arxiv.org/abs/2509.16894); [Sun et al. arXiv 2209.15073](https://arxiv.org/abs/2209.15073); [Beat-the-Expert](https://vineetpasumarti.github.io/beatexpert.html)
- **Hobby Pi RC car with learned steering [snippet]:** small tinyML steering networks on Raspberry Pi RC cars exist. — [Hackster: Raspberry Pi RC car with learned steering](https://www.hackster.io/husnain-builds/raspberry-pi-rc-car-with-learned-steering-900ed3)

### Inferences
- **Data budget for one route or skill:** for single-skill behaviours like lane or line following and corridor following, plan for 5-20k frames, i.e. about 5-15 minutes of driving at 20 Hz. The JetBot result shows a few hundred well-chosen, target-point-labelled frames can suffice for a narrow task.
- **Language-conditioned budget:** multiply the single-skill budget per instruction or skill, and keep the DonkeyCar "behaviour model" advice of at least 50-100 examples of each transition.
- **Clean expert data matters more than volume.** Every successful project used a consistent expert: a careful human, a PD controller, or a planner. The VLM pilot's 1 Hz chunked actions may be noisier than human joystick data. Filter VLM episodes to `result=done` and consider relabelling actions (see section 3).
- **Real plus sim data helped in Duckietown.** Mixing real and sim data is a proven trick at small-car scale.

### Gaps
- I did not fetch an official DonkeyCar inference-Hz benchmark on a Pi 4 or Pi 5. Community reports commonly cite 20 Hz loops with TFLite, but I have no fetched source.
- I did not obtain AI-DO leaderboard numbers beyond the 2019 lane-following win, or a camera-based F1TENTH end-to-end result.
- I did not fetch the NVIDIA JetBot repo itself for the official image counts.

---

## 3. Distilling a large VLM/VLA teacher into a small student policy

### Takeaway
The closest validated recipe is **LeLaN (CoRL 2024)**. It uses foundation models (CogVLM, GPT-3.5, SAM, monocular depth, NoMaD) to auto-label about 130 h of action-free video with language instructions and counterfactual actions. It then trains a small CLIP-text + FiLM-ResNet + EfficientNet-B0 policy that runs at 0.054 s per action (about 18 Hz) on a Jetson Orin, reaching 0.85-0.89 real-world success against 0.43-0.67 for foundation-model pipelines. Most "VLM distillation for driving" papers from 2025-2026 distil into still-large students of 1-8B parameters, which do not fit a Pi.

### Cited Findings
- **LeLaN labelling pipeline [fetched]:**
  - SAM segments objects; CogVLM (open-source, chosen over GPT-4V because of cost and latency) describes them.
  - GPT-3.5-turbo turns the descriptions into "Go to X"-style instructions.
  - Metric3D or Depth360 estimates depth for point clouds.
  - NoMaD, fine-tuned on cropped goal images, supplies collision-aware counterfactual action labels.

  — [LeLaN, arXiv 2410.03603](https://arxiv.org/html/2410.03603v1)
- **LeLaN policy [fetched]:** a frozen CLIP ViT-B/32 text encoder, a ResNet-FiLM visual encoder trained from scratch and conditioned on the prompt, and EfficientNet-B0 history features feeding a Transformer and MLP. It outputs 24 (linear, angular) velocity pairs. Training used Adam at lr 1e-4 with batch 256 on one RTX 4090 workstation. — [LeLaN](https://arxiv.org/html/2410.03603v1)
- **LeLaN data [fetched]:** 31.0 h of robot navigation, 82.5 h of YouTube tours from 32 countries and 15.7 h of human walking, about 129 h or 818K images in total. — [LeLaN](https://arxiv.org/html/2410.03603v1)
- **LeLaN results [fetched]:**
  - Real-robot success: LeLaN 0.89 with all data, 0.85 with partial video data and 0.65 with no YouTube or human-walking data.
  - Baselines: OpenFMNav 0.43, OWL-ViT+ViNT 0.47, CoW 0.58, OWL-v2+ZoeDepth 0.67.
  - Inference: 0.054 s on a Jetson Orin, against 22 s for OpenFMNav, 0.33 s for OWL-ViT+ViNT and 2.82 s for OWL-v2+ZoeDepth.
  - Obstacle avoidance 0.60 vs 0.40; dynamic objects 0.83 vs 0.33.
  - Trial counts are reported inconsistently in the paper (150 in a table caption, "over 1000" in the abstract).

  — [LeLaN](https://arxiv.org/html/2410.03603v1)
- **ViNT/NoMaD [snippet]:** EfficientNet encoders feed a Transformer. ViNT lists about 5M parameters per encoder and 21M for the Transformer. NoMaD uses goal masking plus action diffusion, needs "over 15x fewer parameters" than image-generating approaches and runs onboard a Jetson Orin. — [NoMaD arXiv 2310.07896](https://arxiv.org/abs/2310.07896); [ViNT project](https://visualnav-transformer.github.io)
- **Distilling VLMs for full-size autonomous driving, 2025-2026 [snippet]:** the students are still LLM/VLM-scale.
  - Drive-KD distils perception, reasoning and planning from multiple teachers into a small VLM, and finds attention transfer more stable than hidden-state transfer.
  - Outcome-Guided Distillation goes from a 78B teacher to an 8B student plus a 1B waypoint decoder, scoring 7.240 vs 7.639 RFS at about 7x faster per token.
  - On-policy distillation targets a Qwen3-1.7B student, about 5x smaller.
  - RT-VLA distils SimLingo into a lightweight student via feature, waypoint and logit supervision.
  - DSDrive distils reasoning into a compact LLM-based end-to-end planner.

  — [Drive-KD arXiv 2601.21288](https://arxiv.org/abs/2601.21288); [Outcome-Guided Distillation arXiv 2607.29052](https://arxiv.org/abs/2607.29052); [On-policy distillation arXiv 2604.07944](https://arxiv.org/abs/2604.07944); [RT-VLA arXiv 2606.14010](https://arxiv.org/abs/2606.14010); [DSDrive arXiv 2505.05360](https://arxiv.org/abs/2505.05360)
- **Mobile-robot distillation into small students [snippet]:**
  - SOPD-SocialNav does selective on-policy distillation from a large VLM into a lightweight VLM, deployed on a Scout Mini.
  - One paper distils VLM free-space segmentation into a small network that runs in real time on embedded devices; its student architecture is unverified.
  - Another distils an omni-view depth policy into a monocular student.
  - "Refined Policy Distillation" uses a VLA generalist to bootstrap RL experts.

  — [SOPD-SocialNav arXiv 2607.19850](https://arxiv.org/abs/2607.19850); [Online nav with distilled VLMs (review)](https://www.themoonlight.io/review/online-robot-navigation-and-manipulation-with-distilled-vision-language-models); [Omni-view KD arXiv 2603.20679](https://arxiv.org/abs/2603.20679); [RPD arXiv 2503.05833](https://arxiv.org/abs/2503.05833)
- **DAgger, HG-DAgger and FiLM [prior knowledge, not re-verified]:**
  - DAgger (Ross et al., 2011, [arXiv 1011.0686](https://arxiv.org/abs/1011.0686)) iteratively aggregates expert labels on states the learner visits. This addresses the covariate shift that plain behavioural cloning suffers.
  - HG-DAgger ([arXiv 1810.02890](https://arxiv.org/abs/1810.02890)) has a human take over only when needed and trains on those interventions.
  - FiLM ([arXiv 1709.07871](https://arxiv.org/abs/1709.07871)) conditions CNN feature maps on text through per-channel scale and shift.

### Inferences
- **Recommended distillation recipe for PiCar-X:**
  1. Use the existing VLM pilot plus phone joystick as the expert, with the joystick acting as HG-DAgger interventions. Log every override with a flag.
  2. Train a student (CNN with FiLM on a frozen text embedding) to predict steering and speed at 10-20 Hz, with the VLM's goal or instruction as the conditioning input.
  3. Run the student and let the VLM, queried at 1 Hz in parallel, plus human overrides relabel the states the student visits (DAgger). Retrain and repeat.
  4. Use the VLM offline as a labeller in LeLaN style: for joystick-driven episodes with no instruction, have the VLM write hindsight instructions ("drive to the red box", "follow the hallway and turn left") and success labels.
- **Keep the student's job narrow.** LeLaN's student predicts velocities toward a described object. The VLM keeps high-level goal selection and decomposition, and sends short sub-goal text or a target-point bearing to the student.
- **Relabel action chunks for training.** The VLM teacher's 1 Hz chunked actions are coarse, so smoothing or interpolating the executed commands is needed. An alternative is to train the student on target-point outputs, as JetBot did with (x,y) image coordinates, and use a geometric controller. Target points are much easier for a VLM to label consistently than steering angles.

### Gaps
- I found no published result that distils GPT-4V, GPT-4o or Gemini driving labels specifically into a sub-10M-parameter on-device car policy, with numbers. LeLaN, which used CogVLM and GPT-3.5, is the closest.
- I did not verify NoMaD or ViNT Hz on Jetson; only LeLaN's 0.054 s was fetched.

---

## 4. Language-conditioned small policies on a Pi 5 CPU at 10+ Hz; vision backbone on the IMX500

### Takeaway
A practical design is a 160x120 to 224x224 MobileNet or EfficientNet-B0 class CNN with FiLM conditioning on a *precomputed* text embedding. Instructions come from a small fixed vocabulary, so CLIP or SigLIP text embeddings are computed once per instruction and the text encoder never runs per frame. This mirrors LeLaN's frozen CLIP text plus FiLM-ResNet design. The vision backbone can run on the IMX500 via Sony's Model Compression Toolkit, converter and packager to `.rpk`. The Pi then runs only a small head on the output tensor.

### Cited Findings
- **LeLaN conditioning [fetched]:** a frozen CLIP ViT-B/32 text encoder conditions a ResNet-FiLM image encoder; the policy runs in 0.054 s on a Jetson Orin. — [LeLaN](https://arxiv.org/html/2410.03603v1)
- **IMX500 custom model pipeline [snippet]:** take a float PyTorch or TF model, quantise it with Sony's Model Compression Toolkit (MCT), then run the Converter (input `.onnx` or `.keras`). The Packager turns `packerOut.zip` into an `.rpk` file, which deploys via picamera2. Arducam offers a web converter for PyTorch and Keras models. — [Raspberry Pi AI Camera docs](https://www.raspberrypi.com/documentation/accessories/ai-camera.html); [Ultralytics IMX500 integration](https://docs.ultralytics.com/integrations/sony-imx500); [edge-mdt on PyPI](https://pypi.org/project/edge-mdt/); [Arducam converter tutorial](https://docs.arducam.com/AI-Camera-Solutions/IMX500-AI-Model-Converter/Quick-Start-Guide/Ultralytics-Model-Conversion-Tutorial/); [Roboflow forum](https://discuss.roboflow.com/t/roboflow-model-raspberry-pi-ai-camera/11890)
- **Prepackaged IMX500 models [snippet]:** Raspberry Pi docs cover running the prepackaged MobileNet SSD. Custom models can be deployed "with minimal effort". — [Raspberry Pi AI Camera docs](https://www.raspberrypi.com/documentation/accessories/ai-camera.html)
- **DonkeyCar on the Pi [fetched]:** TFLite is the fastest format on the Raspberry Pi. — [DonkeyCar docs](https://docs.donkeycar.com/guide/deep_learning/train_autopilot/)
- **Small CLIP-family encoders [prior knowledge, not re-verified]:** options for computing instruction embeddings offline or on the Pi include TinyCLIP ([arXiv 2309.12314](https://arxiv.org/abs/2309.12314)), MobileCLIP ([arXiv 2311.17049](https://arxiv.org/abs/2311.17049)) and SigLIP.

### Inferences
- **Pi 5 CPU budget:** a DonkeyCar-style 5-conv-layer CNN at 160x120, or a MobileNetV3-Small/EfficientNet-B0 at 128-224 px with int8 TFLite or ONNX Runtime, should comfortably exceed 10 Hz on a Pi 5's four A76 cores. This is an inference from model FLOPs and DonkeyCar's 20 Hz loop on older Pis, not a measured number. Benchmark on the device.
- **IMX500 split option:** run a MobileNet backbone (classification-style, outputting an embedding or logits tensor) on the IMX500, read the output tensor via picamera2 metadata, and run the FiLM and MLP head on the Pi CPU.
  - FiLM inside the backbone would require the text input on-sensor, which is impractical. Apply FiLM only in the Pi-side head, or train one small head per instruction class.
- **Fixed instruction set:** with a fixed, small instruction set (follow lane, go to X, stop at Y, turn left at next opening), replacing free text with a one-hot or learned task embedding is the simplest, fastest option. The VLM maps free-form user goals to these skills.

### Gaps
- I found no fetched benchmark of Hz for MobileNet, EfficientNet or TinyCLIP on a Pi 5 CPU, or for a custom classification backbone on the IMX500 (the IMX500 model-size limit is about 8 MB per Sony/RPi docs, but I did not fetch it this session).
- I did not verify whether MCT supports exporting a backbone with arbitrary (non-detection) output tensors without custom post-processing. Prior experience suggests classification models are supported, but this is unconfirmed here.

---

## 5. Projects using VLMs/LLMs with PiCar-X and similar small cars

### Takeaway
SunFounder's official PiCar-X v2.0 docs ship GPT-4o and GPT-4o-mini examples for conversational, vision Q&A and voice-driven action selection, not continuous closed-loop driving. Hobby "VLM-drives-the-car" projects exist (e.g. VLM & Toys) but publish few quantitative results. I found no published PiCar or RC-car VLA project with a learned, distilled low-level policy.

### Cited Findings
- **SunFounder GPT-4o example [snippet]:** `gpt_car.py` in `~/picar-x/gpt_examples/`, with `--keyboard` for text input and voice otherwise. With GPT-4o you can ask questions about what PiCar-X sees. The speaker requires sudo. — [SunFounder: AI Interaction Using GPT-4O](https://docs.sunfounder.com/projects/picar-x-v20/en/latest/openai.html)
- **SunFounder online LLM wrapper [snippet]:** the `picarx.llm` module provides an `OpenAI` class, with the key in `secret.py` and `model="gpt-4o"` in `18.online_llm_test.py`. A forum thread reports tracebacks with this setup and also covers Ollama. — [SunFounder: Connecting Online LLMs](https://docs.sunfounder.com/projects/picar-x-v20/en/latest/ai_interaction/python_online_llms.html); [SunFounder forum: Ollama](https://forum.sunfounder.com/t/picarx-connecting-to-ollama-online/4158)
- **SunFounder voice-assistant car [snippet]:** `21.voice_active_car_gpt.py` uses GPT-4o-mini, Piper TTS, Vosk STT and a wake phrase. — [SunFounder: AI robot](https://docs.sunfounder.com/projects/picar-x-v20/en/latest/ai_interaction/python_ai_robot.html)
- **VLM & Toys, 2024 [snippet]:** a toy car where a VLM receives the road image, describes it and outputs a driving command. The author suggests a Pi 5 with enough RAM to run models locally. — [Medium: VLM & Toys v2](https://medium.com/@bergamasco.florian/vlm-toys-an-autonomous-toy-car-with-generative-ai-2de30aff94a2)
- **Hiwonder MentorPi [snippet]:** a Pi 5 ROS 2 car (Mecanum or Ackermann) with multimodal AI (local or cloud models such as GPT-4V) plus LiDAR SLAM navigation. A similar Hiwonder TurboPi multimodal-AI project is on Hackster. — [CNX Software](https://www.cnx-software.com/2024/10/23/mentorpi-is-a-ros2-compatible-raspberry-pi-5-based-robot-car-with-mecanum-or-ackermann-chassis/); [Hackster TurboPi](https://www.hackster.io/HiwonderRobot/integrating-multimodal-ai-on-turbopi-765b2c)
- **Community repo [snippet]:** `brucesdad13/autonomous-picar-x` is a PiCar-X autonomy repo; its contents were not verified. — [ecosyste.ms listing](https://awesome.ecosyste.ms/projects/github.com%2Fbrucesdad13%2Fautonomous-picar-x)

### Inferences
- The existing pilot (hosted VLM at about 1 Hz, action chunks, full logging) is already beyond the vendor examples. The novel step is distilling it into a 10+ Hz on-device student.
- Vendor and hobby examples confirm the weak spots of a VLM-only approach: 1 Hz latency and costly API calls. This matches LeLaN's finding that foundation-model pipelines are 0.2-22 s per action.

### Gaps
- I found no hobby or GitHub PiCar-X or RC-car project that publishes success rates for VLM-driven navigation, and none that distils VLM labels into an on-device policy. This search was limited; YouTube and Hackster were not deeply searched.

---

## 6. Evaluation: benchmarking a small-car language-goal pilot; sim options and test courses

### Takeaway
Use navigation-style metrics adapted from LeLaN, AI-DO and F1TENTH: success rate per instruction class, collisions, human interventions (count, and distance or time between them), time to goal and path efficiency. Evaluate on a fixed real-world course with fixed start poses and a fixed instruction set, and split seen and unseen objects and layouts. Duckietown's gym is the most car-like small-scale simulator. Mixing sim and real data was what won AI-DO 2019.

### Cited Findings
- **LeLaN's evaluation protocol [fetched]:** success rate against baselines in 5 environments (3 indoor, 2 outdoor) with 28 objects. Separate tests cover obstacle avoidance (15 trials), dynamic objects (6 objects), noisy prompts and cross-embodiment (other cameras and robots). — [LeLaN](https://arxiv.org/html/2410.03603v1)
- **AI-DO metrics [snippet]:** AI-DO tasks run from lane following to fleet management in standardised Duckietown environments. The lane-following comparison used tiles driven. — [AI-DO NeurIPS 2018 arXiv 1903.02503](https://arxiv.org/abs/1903.02503); [arXiv 2007.03514](https://arxiv.org/abs/2007.03514)
- **F1TENTH-style metrics [snippet]:** End2Race reports safety rate (no collision) over 2,400 scenarios with an 8 s limit, task success (overtake) rate and evaluation on 3 unseen tracks. — [End2Race](https://arxiv.org/abs/2509.16894)
- **SmolVLA rollout tooling [fetched]:** `lerobot-rollout --strategy.type=episodic` records evaluation episodes, optionally with teleop resets between them, and `--duration=60` sets automatic stops. — [LeRobot SmolVLA docs](https://huggingface.co/docs/lerobot/smolvla)
- **DonkeyCar sim [snippet]:** DonkeyCar-style sims exist, e.g. the Triton Racer Sim. — [Triton-Racer-Sim GitHub](https://github.com/Triton-AI/Triton-Racer-Sim)
- **Duckietown gym [prior knowledge, not re-verified]:** gym-duckietown ([GitHub](https://github.com/duckietown/gym-duckietown)) is a lightweight Python/OpenGL lane-following simulator used for AI-DO.

### Inferences
- **Suggested benchmark for PiCar-X:** 6-10 instruction templates, 3 start poses each and 3-5 trials each, i.e. 50-150 trials per policy version. Log:
  - success (reached goal and stopped within X cm),
  - collisions (ultrasonic below a threshold or bumper events),
  - joystick interventions per minute,
  - time to goal,
  - controller Hz and latency.

  Report Wilson confidence intervals: with 20 trials per cell, a success-rate difference must be large (about 25 percentage points) to be meaningful.
- **Comparison set:**
  1. VLM-only pilot (1 Hz).
  2. Student-only.
  3. Hybrid: the VLM picks the sub-goal and the student drives.
  4. Hybrid with DAgger rounds.

  Include a held-out room or layout and unseen objects for generalisation, following LeLaN's seen/unseen and noisy-prompt design.
- **Use the existing logs.** `episode.json` (done/failed/stopped) plus steps.jsonl already holds most of these metrics. Adding intervention flags and collision events makes every data-collection run double as an evaluation run.
- **Simulation priority:** for a CPU-only Pi project, Isaac Sim/Lab and Habitat are heavy, GPU-bound workflows. gym-duckietown or a DonkeyCar sim is a cheaper source of extra lane or track data. Real-world evaluation should stay primary.

### Gaps
- I did not fetch Isaac Lab, Gazebo or Habitat documentation for small-Ackermann-car support, or any sim-to-real numbers for PiCar-class cars.
- I found no standard published benchmark for "language-goal small RC car" tasks. Evaluation protocols must be adapted from LeLaN, AI-DO and F1TENTH.
