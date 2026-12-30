# CoVLA pre-training: method and results

Pre-training of the small driving policy in [`training/covla`](../training/covla/README.md) on real road video,
run on 30 December 2026. **The model has not been fine-tuned on PiCar recordings and has not driven the car.**

> **The trained weights are not in this repository.** The CoVLA terms forbid redistributing the dataset "or any
> derivative works based on the Dataset" without written permission from Turing Inc., and we treat trained
> weights as derivative works. Anyone with their own CoVLA access can repeat the run with the commands below.

## Setup

| | |
|---|---|
| Data | CoVLA-Dataset (Turing Inc.), 2,000 of 10,000 clips, picked with seed 0 |
| Samples | 598,000 at 10 Hz: 564,811 training, 33,189 validation, split by clip |
| Input | last 4 front frames (160×120), caption, current speed |
| Output | steering and speed for the next 10 steps (1 s) |
| Model | CNN + GRU + caption modulation, 0.46 M parameters ([`model.py`](../training/covla/model.py)) |
| Training | AdamW, learning rate 3e-4, batch 128, 10 epochs, seed 0; captions hidden in 30 % of samples |
| Hardware | one NVIDIA RTX A5000, 28.6 minutes |
| Code | commit `518b720` |

```bash
python training/covla/download.py --root ~/covla --scenes 2000
python training/covla/preprocess.py --root ~/covla --out ~/covla_shards
python -m training.covla.train pretrain --shards ~/covla_shards --out runs/covla_pre2000 --epochs 10
```

## Results

A first model was trained on 500 of these clips for 15 epochs. For both runs the checkpoint with the lowest
validation loss was kept (epoch 7 and epoch 8). Both are scored below on the same 33,189 validation frames, for the first
predicted step. Errors are mean absolute errors in degrees at the **steering wheel**, not at the road wheels.
"Turns" are the 6,250 frames with more than 18° of steering.

| Model | Caption given | Error, all | Error, turns | Right direction on turns | Correlation, all |
|---|---|---|---|---|---|
| Always straight | - | 22.3° | 103.0° | - | - |
| 500 clips | no | 20.5° | 81.0° | 76 % | +0.37 |
| **2,000 clips** | **no** | **13.5°** | **54.2°** | **87 %** | **+0.69** |
| 500 clips | yes | 14.4° | 49.2° | 90 % | +0.80 |
| 2,000 clips | yes | 10.1° | 37.5° | 94 % | +0.89 |

The rows without a caption matter most: CoVLA captions often describe the current motion ("turning left"), which gives part
of the answer away. An instruction such as "drive to the red box" does not.

The speed error of the 2,000-clip model is about 0.3 m/s. That is an easy target, because the model is given its current speed.

## Checking the steering direction

The dataset card does not state the sign conventions, so they were compared with the car's real motion, computed from the
ECEF positions and velocities (30 clips, 563 turning samples):

| Field | Correlation with true left motion | Meaning |
|---|---|---|
| `steeringAngleDeg` | +0.840 | positive = left |
| `angular_velocities_calib[2]` | -0.861 | positive = right |
| `trajectory` y | +0.994 | positive = **left** |

The default `--steer-sign -1` is therefore correct. An earlier version of `inspect_covla.py` and `preprocess.py` assumed path y
was positive to the right and wrongly reported `SUSPICIOUS`. Only that check was wrong: shards made with it are
still valid and do not need to be rebuilt.

## Limits

- One run per setting, one seed. The checkpoints were chosen on the same validation clips that are scored here, so the numbers are slightly optimistic.
- These are open-loop scores: they compare predictions with a human driver and do not show that the model can drive.
- The first 500 clips gave a vocabulary of only 68 words, so little instruction understanding can be expected from this stage.
- CoVLA shows a full-size car on Japanese roads. The PiCar is far smaller, drives indoors and has its camera near the floor.
- Fine-tuning needs many more clean PiCar episodes. When this was written, 4 of 11 successful episodes had a usable front camera.

## Credit

CoVLA dataset, Turing Inc. (Arai et al., WACV 2025),
[turing-motors/CoVLA-Dataset](https://huggingface.co/datasets/turing-motors/CoVLA-Dataset), used for academic, non-commercial work only.
