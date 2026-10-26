# Cross-user wearable hand interface through memoryless strain sensing and user-conditioned alignment

**Authors**: Yunheum Lee<sup>1,†</sup>, Min Kim<sup>2,†</sup>, Kyunghyun Jo<sup>3,†</sup>, Younho Jeon<sup>2</sup>, Jinwook Yeo<sup>4</sup>, Joonhee Won<sup>5</sup>, Kum Seok Nam<sup>3</sup>, Hyeonseok Yoo<sup>6</sup>, Yechan Yang<sup>7</sup>, Chul Kim<sup>1</sup>, Suwon Bae<sup>8</sup>, Seunghwa Ryu<sup>4</sup>, Carmel Majidi<sup>9</sup>, Gun-Hee Lee<sup>10,\*</sup>, Sungho Jo<sup>2,\*</sup>, Seongjun Park<sup>3,7,11,12,13,14,\*</sup>

<sup>†</sup> Equal contribution.  <sup>\*</sup> Corresponding authors: gunheel@unist.ac.kr, shjo@kaist.ac.kr, seongjunpark@snu.ac.kr

**Paper Teaser**:

![Paper Teaser](assets/teaser.png)

---

## Overview

Eight hand gestures are recognised from a two-channel fibre-optic strain signal on a
**user the model has never seen**, using only a short **unlabelled** calibration
recording from that person. No gesture label and no weight update are required from
the new user.

This repository contains:
- **Vision + sensor data collection** — hand landmarks and synchronized sensor logging
- **CapX model** — user-conditioned alignment for cross-user generalization
- **Stage 1 pretraining** (label-free cross-modal reconstruction) and **stage 2 transfer**
  (cross-user contrastive alignment), plus an optional movement/rest gate
- **Evaluation** — file-based accuracy and confusion matrix, and real-time prediction
- **Sensor-memory experiment** — the history-dependence operator behind Fig. 4d-f, with
  a browser simulator that is also this repository's [demo](#3-demo)

It ships **no model weights**, and the full recordings are not included; see
[Instructions for use](#4-instructions-for-use) for how to obtain them. The one exception
is the demo: `sensor_memory/simulator/bench.html` embeds a single recording pair, two
sensor channels and their gesture labels only, so that the page runs with no install.

### How it works

```
             ┌─ sensor window (32 frames x 2 channels)
             └─ joint window  (32 frames x 24 quaternion values)
                        │
      ┌─────────────────▼─────────────────┐
      │  pairwise cross-capsule encoder   │  one capsule per (sensor, joint) pair
      └─────────────────┬─────────────────┘
      ┌─────────────────▼─────────────────┐
      │  competitive set binder (GRU)     │  N capsules -> 4 summary capsules
      └─────────────────┬─────────────────┘   = the user embedding
                        │
      ┌─────────────────▼─────────────────┐
      │  cross-modal reconstruction       │  sensor <-> joint, conditioned on
      │  + action embedding               │  the summary capsules
      └───────────────────────────────────┘
```

Training reconstructs each modality from the other while conditioned on summary capsules
built from a reference set of the user's own windows. The action embedding therefore only
carries what the capsules do not already explain — the gesture — and user-dependent
variation is absorbed by the capsules. At inference the capsules come from one unlabelled
calibration recording of the new user, and the gesture is read out by nearest class
prototype over the labelled source users.

| Stage | Script | Labels used | What it does |
|---|---|---|---|
| 1. Pretrain | `scripts/pretrain.py` | none | cross-modal reconstruction + a label-free contrastive term over temporally adjacent windows, with synthetic-user positives |
| 2. Transfer | `scripts/transfer.py` | **source users only** | supervised contrastive term where every positive is the same gesture performed by a *different* user |
| 3. Gate (optional) | `scripts/transfer.py --with-phase` | source users only | movement-vs-rest head; every other parameter frozen, so retrieval is unchanged |

Both stages run a cosine schedule to their final epoch and **the final epoch is the
checkpoint used** — no held-out-user data is consulted when choosing it.

---

## 1. System requirements

### Software dependencies

| Package | Version | Needed for |
|---|---|---|
| Python | 3.9 – 3.11 | everything |
| PyTorch | ≥ 2.1 | training and inference |
| Lightning | ≥ 2.1 | training loop |
| NumPy | ≥ 1.24 | everything |
| pyserial | ≥ 3.5 | recording and live prediction only |
| opencv-python | ≥ 4.8 | recording only |
| mediapipe | ≥ 0.10 | recording only |
| keyboard | ≥ 0.13 | recording only |
| PyQt6, pyqtgraph | ≥ 6.5, ≥ 0.13 | optional — live plot during recording |
| numba | ≥ 0.56 | optional — `sensor_memory/` runs ~100x faster, identical results |

Training and evaluation need only the first four. `sensor_memory/` needs NumPy alone and
does not use PyTorch. The demo needs nothing but a web browser. No custom compilation and
no external geometry or capsule library is required anywhere.

### Operating systems and versions tested

| OS | Hardware | Python | PyTorch | Accelerator |
|---|---|---|---|---|
| macOS 26.6 | Apple M5 Pro, 24 GB | 3.9.6 | 2.8.0 | MPS |

The code is OS-independent and uses no platform-specific calls; `DEVICE = "auto"` in
`config.py` selects CUDA, MPS or CPU automatically.

### Non-standard hardware

Recording new data requires the custom hardware described in the paper: the flocculated
liquidic-spring fibre (FLSF) strain sensor, the wrist-worn acquisition module
(nRF52840, 33.0 × 26.1 × 18.2 mm, 14 g) and a commodity webcam.

**No custom hardware is needed to run this software**, to reproduce the reported results,
or to run the demo. Training, evaluation and the demo operate on recorded CSV files.
Only `scripts/collect.py` and `scripts/realtime.py` open a sensor device.

---

## 2. Installation guide

```bash
git clone https://github.com/MinKim14/CapX.git
cd CapX
python3 -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install torch                                      # or the CUDA build for your machine
pip install -r requirements.txt
```

Install PyTorch first, matching your hardware, following
<https://pytorch.org/get-started/locally/>.

**Typical install time on a normal desktop computer: about 5 minutes**, almost all of it
downloading PyTorch over a broadband connection. No compilation step is involved.

### Optional: MediaPipe hand landmark model

Needed only to record new data. Data collection uses
[MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)'s
pre-trained `hand_landmarker.task`:

```bash
mkdir -p data
curl -L -o data/hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

Then set `HAND_LANDMARKER` in `config.py` to that path.

### Verify the install

```bash
python -c "import torch, lightning; print(torch.__version__, lightning.__version__)"
python -c "import config; print(config.SOURCE_FILES[0])"
```

See `INSTALL.md` for platform notes (serial permissions, `keyboard` on macOS and Linux)
and troubleshooting.

---

## 3. Demo

The demo is `sensor_memory/simulator/bench.html`, a self-contained page that runs the
sensor-memory operator in the browser on an **embedded real recording** — one enrolment
session, a 52 s gap, and one labelled task session from a held-out user, stored as int16
ADC codes for the two sensor channels together with their gesture labels. No hand
landmarks and no video are included.

### Instructions

```bash
open sensor_memory/simulator/bench.html          # macOS
xdg-open sensor_memory/simulator/bench.html      # Linux
```

No installation, no network access and no custom hardware are required: the page carries
its own data and its own implementation of the operator. Drag the strip below the plot to
move the window along the recording, and use the controls to set the dose (memory
amplitude, 0 = none, 1.0 = the value calibrated on the CNT device), to switch between
full hysteresis / overshoot only / recovery deficit only, and to shift all timescales in
log time.

To reproduce the same operator from Python instead:

```bash
cd sensor_memory
python scripts/verify.py
```

### Expected output

The page shows four linked panels:

- **Signal** — the recording as a memoryless sensor reads it, overlaid with the same
  recording after memory is injected, in ln(R/R₀), with the gesture segments marked and
  the residual left over when the next gesture starts highlighted.
- **What each term adds** — the separate contributions of the fast overshoot band
  (1.4 ms – 17 s), the slow overshoot band (17 s – 88 h) and the recovery deficit
  (23 ms – 16 min) for the window on screen.
- **What it costs** — the measured held-out recognition accuracy for the selected term,
  against distortion magnitude (nRMSE), with a marker at the current setting. These are
  the points plotted in Fig. 4e and tabulated in `sensor_memory/data/accuracy_points.csv`.
- **Readouts** — the nRMSE of the current setting against the clean recording.

At dose 0 the operator returns the original integer ADC codes exactly, so the two signal
traces coincide. `python scripts/verify.py` prints the operator self-checks, including
that bit-exact round trip, and exits without error.

### Expected run time

**Under 5 seconds on a normal desktop computer** — the page opens and renders
immediately, and every control updates interactively. `scripts/verify.py` takes a few
seconds.

### Running the recognition model on data

The CapX recognition pipeline is not exercised by this demo; it requires recordings, which
are not included. See [Instructions for use](#4-instructions-for-use) for how to obtain
them or record your own, and the paths to set in `config.py`.

---

## 4. Instructions for use

### Running on your own data

**Step 1 — put your recordings in the layout below and point `config.py` at them.**
`config.py` is the only file you edit; no script takes a path argument you cannot set there.

```python
DATA_ROOT    = Path("data")
SOURCE_FILES = [DATA_ROOT / "source" / f"wearer{i}.csv" for i in range(1, 6)]
CALIBRATION  = DATA_ROOT / "target" / "calibration.csv"
TARGET_FILE  = DATA_ROOT / "target" / "session.csv"
```

| Key | Meaning |
|---|---|
| `SOURCE_FILES` | labelled recordings of the source users — training data *and* the retrieval key set |
| `CALIBRATION` | the new user's short unlabelled recording; the user embedding is built from it |
| `TARGET_FILE` | a labelled session of the new user, used for scoring only |
| `LABEL_CODES`, `LABEL_NAMES` | raw CSV label codes and their display names |
| `NUM_SUMMARY` | number of summary capsules (4 in the paper) |
| `PRETRAIN`, `TRANSFER`, `PHASE_HEAD` | per-stage epochs and objective weights |
| `RUN_ROOT`, `RESULT_ROOT` | where checkpoints and results are written |
| `SERIAL_PORT`, `SERIAL_BAUD`, `CAMERA_INDEX`, `HAND_LANDMARKER` | live capture |

**What you need to supply.** Either request the recordings from the corresponding authors,
or record your own: labelled sessions from several source users (five in the paper; fewer
works but cross-user transfer degrades), plus one 60 s unlabelled calibration recording
from the new user. A labelled session of the new user is needed only if you want to
*measure* accuracy.

#### CSV layout (76 columns, header row required)

| Columns | Content |
|---|---|
| 0 | `timestamp` — seconds from the start of the recording |
| 1–4 | `ch0..ch3` — raw sensor channels. **The model reads `ch0` and `ch1`.** |
| 5–7 | `acc_x, acc_y, acc_z` |
| 8–10 | `ori_x, ori_y, ori_z` |
| 11 | `label` — gesture code; `0` means rest |
| 12 | `timestamp2` — repeat of column 0, kept for format compatibility |
| 13–75 | `0_x, 0_y, 0_z … 20_x, 20_y, 20_z` — 21 MediaPipe hand landmarks in 3D |

Within each gesture class the first 80 % of repetitions is the train split and the last
20 % the held-out split; the loader does this by time, so keep each recording in
chronological order.

Label codes default to keyboard codes (`a`=10 … `z`=35) because the recordings were
labelled by key press. The eight gestures are:

| key | a | c | d | g | s | w | x | z |
|---|---|---|---|---|---|---|---|---|
| gesture | left | grasp | right | click | down | up | zoom out | zoom in |

Using different gestures is fine — set `LABEL_CODES` and `LABEL_NAMES` to match your own.

**Step 2 — record new sessions (only if you have the hardware).**

```bash
python scripts/collect.py data/source/wearer1.csv --seconds 600
python scripts/collect.py data/source/wearer1.csv --seconds 600 --gui
python scripts/collect.py data/target/calibration.csv --seconds 60 --no-keyboard
```

`--gui` adds a live plot of the four channels (needs `PyQt6` and `pyqtgraph`; the headless
default needs neither). `--no-keyboard` labels every row `0`, which is what a calibration
recording needs. `--no-camera` writes zeros for the landmark columns — useful for a
sensor-only capture, but such a file must not be used for training.
Runs in real time; one timestamped CSV is written continuously until `--seconds` elapses
or Ctrl-C.

**Step 3 — train.**

```bash
python scripts/pretrain.py                  # stage 1  -> runs/stage1_pretrain
python scripts/transfer.py                  # stage 2  -> runs/stage2_transfer
python scripts/transfer.py --with-phase     # stage 2 + the movement/rest gate (stage 3)
python scripts/transfer.py --from-stage1 runs/other_run
```

`transfer.py` picks up stage 1's final checkpoint automatically. One checkpoint per epoch
is written, and the selected one is printed at each handover.

Run time: about 3.5–5 min per epoch on an Apple M5 Pro (MPS) with the five-user corpus, so
roughly 6–9 h for the default 100 epochs per stage. A discrete GPU is faster. Stage 3 is
much quicker — every parameter but the gate head is frozen.

**Step 4 — evaluate, or run live.**

```bash
python scripts/evaluate.py                           # held-out split of TARGET_FILE
python scripts/evaluate.py --split all               # the whole recording
python scripts/evaluate.py --query other.csv         # a different session
python scripts/evaluate.py --ckpt runs/.../x.ckpt    # a specific checkpoint

python scripts/realtime.py                           # live, retrieval only
python scripts/realtime.py --gate                    # suppress rest with the stage-3 head
```

`realtime.py` builds the user embedding once at startup from the calibration recording;
after that the camera is no longer needed and only the sensor stream is read. It prints the
predicted gesture continuously, majority-voted over `SMOOTH_WINDOW` windows, in real time
at the 33 Hz sampling rate.

### Using the model directly

For inference with user-feature cancellation, the two calls are:

```python
caps = model.get_capsules(ref_sensor, ref_joint)          # from the reference set
emb, phase = model.inference_with_capsules(sensor, caps)  # from sensor data alone
```

`capx/runtime.py` wraps these as `capsules()`, `embed()` and `predict()`.

---

## 5. Reproduction instructions

To reproduce the cross-user recognition result reported in the paper:

1. Obtain the five labelled source-user sessions and the held-out user's calibration and
   task recordings (see **Instructions for use**), and set the paths in `config.py`.
2. For each held-out user, list the other four in `SOURCE_FILES` and set `CALIBRATION` and
   `TARGET_FILE` to that user's recordings. Leave every other setting at its default:
   `NUM_SUMMARY = 4`, 100 epochs per stage, `SELECT = "last"`.
3. `python scripts/pretrain.py`, then `python scripts/transfer.py`.
4. `python scripts/evaluate.py` — this reports the calibration-only accuracy, i.e. with no
   label and no weight update from the held-out user.
5. Repeat for all five users and average. Model selection consults no held-out-user data:
   each stage runs its cosine schedule to its final epoch and that epoch is used.

To reproduce the few-shot numbers, build the class prototypes from the target user's own
labelled demonstrations (`scripts/evaluate.py --split train`) instead of the source users.

---

## 6. Sensor-memory experiment

`sensor_memory/` holds the supporting code for Fig. 4d-f: a history-dependence operator
calibrated on a CNT strain sensor and applied to FLSF recordings at the level of sensor
resistance, so that overshoot, recovery deficit and drift can be added to the *same*
recording and compared at matched magnitude.

It is independent of the recognition pipeline. It writes distorted copies of a recording
pair, which are then fed to the unmodified `capx/` training pipeline; no change to the
model or the training code is involved. It needs NumPy but not PyTorch, and `numba` is
optional (about 100x faster, identical results).

```bash
cd sensor_memory
python scripts/verify.py                                  # operator self-checks
python scripts/make_conditions.py REF.csv TASK.csv OUT --ladder
python scripts/verify.py OUT                              # audit the generated sweep
open simulator/bench.html                                 # browser demo, no install
```

`simulator/bench.html` is the repository's demo; see [Demo](#3-demo). The per-condition
accuracy data plotted in Fig. 4e is in `sensor_memory/data/accuracy_points.csv`. See
`sensor_memory/README.md` for the operator equations, the fitted parameters and how
distortion magnitude is defined.

---

## Repository layout

```
config.py                   every path and hyperparameter — the only file you edit
capx/
  model.py                  architecture + both training objectives
  dataset.py                CSV parsing, windowing, train/held-out split, batching
  geometry.py               landmarks -> per-bone relative rotations (quaternions)
  trainer.py                the three stages
  runtime.py                device, datasets, retrieval, checkpoint selection
scripts/
  collect.py                record a session (headless or --gui)
  pretrain.py               stage 1
  transfer.py               stage 2 (+ optional stage 3)
  evaluate.py               file-based evaluation + confusion matrix
  realtime.py               live prediction from the sensor stream
sensor_memory/              the synthetic-distortion experiment (Fig. 4d-f)
  histop/                   the history-dependence operator
  params/                   parameters fitted to the CNT device
  scripts/                  condition generator and self-checks
  data/                     CNT calibration record, per-condition accuracy (Fig. 4e)
  simulator/bench.html      this repository's demo — runs in a browser, no install
assets/                     figures used by this README
README.md                   this file
INSTALL.md                  environment, platform notes, troubleshooting
LICENSE                     MIT
requirements.txt
```

---

## License

Released under the MIT License (see `LICENSE`), an
[OSI-approved](https://opensource.org/licenses/MIT) open source license.

---

## Citation

```bibtex
@article{lee2026crossuser,
  title   = {Cross-user wearable hand interface through memoryless strain sensing
             and user-conditioned alignment},
  author  = {Lee, Yunheum and Kim, Min and Jo, Kyunghyun and Jeon, Younho and
             Yeo, Jinwook and Won, Joonhee and Nam, Kum Seok and Yoo, Hyeonseok and
             Yang, Yechan and Kim, Chul and Bae, Suwon and Ryu, Seunghwa and
             Majidi, Carmel and Lee, Gun-Hee and Jo, Sungho and Park, Seongjun},
  journal = {},
  year    = {2026}
}
```
