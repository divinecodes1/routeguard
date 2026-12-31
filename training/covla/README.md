# Small VLA driving policy: CoVLA pre-training → PiCar fine-tuning → Azure API

Train on your **PC**, never on the Pi (no GPU, little disk). Serve the result from an **Azure ML
endpoint** that the car calls over HTTPS.

```
CoVLA (Turing, 10,000 × 30 s real driving clips, captions, CAN data)
   │ download.py → inspect_covla.py → preprocess.py          (PC, ~40 GB for 500 clips)
   ▼
pretrain   learns road vision + "turn left/stop/follow" language → steering/speed   (PC GPU)
   │ best.pt
   ▼
finetune   on the car's own teleop episodes (data/teleop)  → PiCar speed % / steer °  (PC)
   │ best.pt
   ▼
export_onnx.py → models/vla_policy/ (policy.onnx + policy_meta.json)
   ▼
cloud/vla_policy/deploy.py → Azure ML managed online endpoint (1 CPU instance) → REST API
```

The model (`model.py`, about 0.5 M parameters) follows [docs/PICAR_X_VLA_ARCHITECTURE.md](../../docs/PICAR_X_VLA_ARCHITECTURE.md),
simplified to the front camera plus language: a small CNN on 160×120 frames keeps a coarse left/right grid, a GRU fuses the last
4 frames (0.3 s at 10 Hz), and the instruction modulates the result. Each domain (the CoVLA car, the PiCar) has its own action head,
which predicts the next 10 steps (1 s) of `[steer, speed]`. The car runs them receding-horizon.

## License: read before you start

CoVLA is gated and licensed **for academic and non-commercial use only**. You may not redistribute
the data **or derivatives** without written permission from Turing Inc., and publications or
presentations must credit Turing. In practice:

- Keep the dataset, the shards, the checkpoints and the exported model **private**: do not push them to GitHub or the Hugging Face Hub.
  `runs/`, `models/vla_policy/` and `covla_inspect/` are already in `.gitignore`.
- A course demo served privately from your own Azure subscription is most likely "use", but check `covla_dataset_license.pdf`
  (downloaded with the data) or ask your supervisor. Don't give others access to the endpoint.
- Credit "CoVLA dataset, Turing Inc. (Arai et al., WACV 2025)" in the report and slides.

## 1. Set up the PC (once)

Python 3.10–3.12. Install PyTorch **first**, using the command from <https://pytorch.org/get-started/locally/> for your GPU. On Windows,
a plain `pip install torch` is CPU-only. Then:

```powershell
git clone https://github.com/divinecodes1/routeguard.git picar ; cd picar      # or git pull
python -m venv .venv ; .venv\Scripts\activate                                 # Linux: source .venv/bin/activate
pip install -r training/covla/requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m pytest tests/test_covla_pipeline.py -q        # all must pass, including the torch tests
huggingface-cli login                                     # token from huggingface.co/settings/tokens
```

## 2. Download 500 clips

```powershell
python training/covla/download.py --root D:/covla --scenes 500 --list-only   # dry run
python training/covla/download.py --root D:/covla --scenes 500
```

This downloads about 25 GB of video plus the 12 GB `states.tar.gz`, and extracts only the chosen scenes from the archive. The same command
always picks the same scenes, and a larger `--scenes` later is a superset of a smaller one. Add `--delete-archives`
when disk is short (a larger run then downloads the archive again).

## 3. Inspect: do this once, and send the output if anything looks wrong

```powershell
python training/covla/inspect_covla.py --root D:/covla --out covla_inspect
```

The dataset card names the fields but not the file layout, so the reader was written for the likely layouts
(`videos/<scene>.mp4`, `states/<scene>.jsonl`, `captions/<scene>.jsonl`). Check in the report that:

- `scenes.usable` is about 500, and `missing_expected_fields` is empty or harmless.
- `video_fps` is about 20 and the video frame count matches the state rows.
- `corr_steer_vs_path_right` and `corr_steer_vs_yaw_rate` are clearly **positive**.
- In `covla_inspect/steer_*.jpg`, the pictures labelled **RIGHT** show the road bending right.

If the steering looks inverted, add `--steer-sign 1` to the next step. If files are not found, send me the
report: only `covla_io.discover()` would need a change.

## 4. Preprocess (CPU, all cores)

```powershell
python training/covla/preprocess.py --root D:/covla --out D:/covla_shards
```

The result is about 300 frames per clip at 10 Hz, 160×120 JPEG, roughly 1–2 GB for 500 clips. The run can be resumed. `manifest.json`
repeats the steering-sign check over every frame.

## 5. Pre-train on CoVLA (GPU)

```powershell
python -m training.covla.train pretrain --shards D:/covla_shards --out runs/covla_pre --smoke    # 1 minute check
python -m training.covla.train pretrain --shards D:/covla_shards --out runs/covla_pre --epochs 15
```

On Windows, if the data loader hangs, add `--workers 0`. Watch `val_steer_mae_*` and `val_speed_mae_*` in
`runs/covla_pre/metrics.jsonl`. With the first 500 clips working, scale up with `--scenes 2000` in steps 2 and 4.

## 5b. Or pre-train on FrodoBots (small robots, no login needed)

[FrodoBots-7K](https://huggingface.co/datasets/BitRobot/berkeley-frodobots-lerobot-7k) is people driving small sidewalk robots
outdoors: closer to the PiCar's size and camera height than CoVLA, but **without any instructions**.

```bash
python training/covla/frodobots.py download --root ~/frodobots --videos 8 --list-only   # index only (0.4 GB), shows the size
python training/covla/frodobots.py download --root ~/frodobots --videos 8               # about 4 GB, 30-35 hours of driving
python training/covla/frodobots.py convert  --root ~/frodobots --out ~/frodobots_shards
python -m training.covla.train pretrain --shards ~/frodobots_shards --out runs/frodobots_pre --smoke
```

The converter prints a `sign_check`; do not train if it says SUSPICIOUS. What it corrects, and the measurements behind it, are
in the header of `frodobots.py`. Things to know:

- It has its own action head (`frodobots`), and fine-tuning starts the PiCar head from it. `export_onnx.py` refuses this head,
  because its outputs are fractions of that robot's range, not PiCar commands.
- About one video in six has a faulty index (pictures paired with another recording's steering). They are left out and listed
  under `excluded_videos`.
- Standing still is left out, so the model does not learn to stop. The car's own safety layers stay responsible for that.
- `pretrain --init runs/covla_pre/best.pt` continues from a CoVLA model and keeps its words. The result is then also
  covered by the CoVLA licence. Train without `--init` for a model that is not.
- Licence tags differ: Apache-2.0 on this version, CC BY-SA 4.0 on the original. Settle this before publishing any weights.

## 6. Fine-tune on the car's recordings

First pack the recordings on the car. This is quick, needs nothing extra installed, and reads `data/teleop` without changing it.
Then copy the pack (about 45 MB) to the PC:

```bash
python3 training/vla/pack_teleop.py --src data/teleop --out data/datasets/picar_teleop_pack [--force]   # on the Pi
```
```powershell
scp -r pi@192.168.178.44:~/Documents/project/data/datasets/picar_teleop_pack D:/picar_teleop_pack
python -m training.covla.train finetune --teleop D:/picar_teleop_pack --init runs/covla_pre/best.pt --out runs/picar_ft
```

The pack has every episode at 160×120 (front and rear), the executed actions, joystick commands, sensors,
detections and GPS, plus per-episode flags (`front_frozen`, `no_driving`, `unfinished`, `many_interventions`, ...), a
fixed train/val split and the QA report in `manifest.json`. `--teleop` also accepts a raw copy of `data/teleop`.
Both give the same training samples.

Only episodes with a working front camera are used. Today that is **4 of 11** successful episodes,
because the front camera froze in 8 of them (camera stall, fixed 2026-12-30). Skipped episodes are listed with
the reason and stay on disk. The fine-tune needs far more data before the car can drive with it: record about 50 clean
episodes per task (see [../vla/README.md](../vla/README.md)), and check the front camera before you start each one.

## 7. Export and test locally

```powershell
python -m training.covla.export_onnx --ckpt runs/picar_ft/best.pt --out models/vla_policy
python cloud/vla_policy/score.py --model-dir models/vla_policy --image f1.jpg --image f2.jpg --instruction "drive to the red box"
```

The export compares ONNX with PyTorch, and `score.py` runs the exact request path that the endpoint runs.

## 8. Serve as an API on Azure (costs money while it exists)

```powershell
az login ; az extension add -n ml
python cloud/vla_policy/deploy.py create models/vla_policy
python cloud/vla_policy/deploy.py test f1.jpg f2.jpg --instruction "drive to the red box"
python cloud/vla_policy/deploy.py delete            # right after the test window
```

The deploy script uses the RouteGuard workspace (`rg-picar-os` / `mlw-routeguard`) and one `Standard_DS2_v2`
CPU instance. Override them with the `RG`, `AML_WORKSPACE`, `AML_ENDPOINT` and `INSTANCE_TYPE` environment variables.

API (`POST <scoring URI>`, header `Authorization: Bearer <key>`):

```json
{"images": ["<base64 JPEG>", "..."], "instruction": "drive to the red box", "ultrasonic_cm": 42.0, "request_id": "abc"}
```

`images` holds 1–4 front-camera frames, oldest first, about 0.1 s apart. The reply looks like this:

```json
{"request_id": "abc", "model_version": "picar-vla-1a2b3c4d5e6f", "domain": "picar", "dt_s": 0.1,
 "steps": [{"t_s": 0.1, "steer_deg": -12.3, "speed_pct": 24.0}, "... 10 steps"],
 "unknown_words": [], "latency_ms": 4.1}
```

A bad request gets `{"error": ...}` and **no steps**. Steering is negative for left, ±30°.

### Serving the pre-trained model (before any fine-tuning)

The PiCar head is untrained until `finetune` has run, so export the CoVLA head instead:

```bash
python -m training.covla.export_onnx --ckpt runs/covla_pre2000/best.pt --domain covla --out models/vla_policy_covla
python cloud/vla_policy/score.py --model-dir models/vla_policy_covla --image road.jpg --ego-speed 10
python cloud/vla_policy/deploy.py create models/vla_policy_covla
python cloud/vla_policy/deploy.py test road.jpg --ego-speed 10
```

This model needs `ego_speed_mps` (the filmed car's current speed) in every request. It answers with
`steering_wheel_deg` (+ = right) and `speed_mps` for a full-size car. It is a demo of the pre-training and
**must not drive the PiCar**: the field names differ from `steer_deg` / `speed_pct` so that it can't by accident.

## Not built yet: the car side

PiCar OS doesn't call this endpoint yet. The intended integration is a new VLA backend in
`picar_os/vla.py` that works like the existing ones:

- It sends the last 4 front frames about every 0.2 s.
- It runs the returned steps receding-horizon and drops replies older than `MAX_OBS_AGE_S`.
- It caps the speed with the `vla_speed` setting.
- It keeps every safety layer in `brain.py`.

The endpoint key goes into `data/secrets.json`, never into the repo.

## Results so far

The pre-training runs, their scores and the sign check are in [docs/COVLA_TRAINING.md](../../docs/COVLA_TRAINING.md).

## Domain gap: what to expect

CoVLA is a full-size car on Japanese roads, filmed from about 1.3 m. The PiCar is 1/14 scale, with its camera about 10 cm above an indoor floor.
Pre-training mainly gives the encoder general driving vision and ties language like "turn left" or "stop" to steering and speed.
The PiCar head learns its own speeds and steering only from your teleop data. Compare `finetune` with and without
`--init` on the same episodes (and `--fresh-head`) to show in the report whether CoVLA helped.
