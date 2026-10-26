# Installation

Python 3.9–3.11. A GPU is optional: the model is 1.1 M parameters and trains on
CPU or Apple Silicon, just slower.

## 1. Environment

```bash
git clone <this-repo> capx && cd capx
python3 -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install --upgrade pip
```

## 2. PyTorch

Install the build that matches your hardware **before** the rest, following
<https://pytorch.org/get-started/locally/>.

```bash
pip install torch                                   # CPU, or macOS (MPS included)
# CUDA 12.1:
# pip install torch --index-url https://download.pytorch.org/whl/cu121
```

## 3. The rest

```bash
pip install -r requirements.txt
```

`requirements.txt` has two groups. The first is needed to train and evaluate:

```
torch lightning numpy
```

The second is needed **only to record new data or run live prediction**:

```
pyserial opencv-python mediapipe keyboard
```

and, only if you want `collect.py --gui`:

```bash
pip install PyQt6 pyqtgraph
```

If you are working from recordings we sent you, the second group is unnecessary.

## 4. Hand landmarker (data collection only)

`collect.py` runs MediaPipe's hand landmarker, which needs its model file:

```bash
mkdir -p data
curl -L -o data/hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

Then set `HAND_LANDMARKER` in `config.py` to that path.

## 5. Platform notes

**macOS** — `keyboard` needs Accessibility permission (System Settings →
Privacy & Security → Accessibility) and must be run with `sudo` to read global
key state. The camera prompts for permission on first use. MPS is picked up
automatically by `DEVICE = "auto"`.

**Linux** — `keyboard` reads `/dev/input`, so either run as root or add your user
to the `input` group. Serial access usually needs the `dialout` group:
`sudo usermod -aG dialout $USER`, then log out and back in.

**Windows** — `keyboard` works without elevation. The serial device is a `COM`
port; set `SERIAL_PORT = "COM3"` or similar in `config.py`.

## 6. Check the install

```bash
python -c "import torch, lightning; print(torch.__version__, lightning.__version__)"
python -c "import config; print(config.SOURCE_FILES[0])"
```

Then, once `config.py` points at real recordings, a one-epoch dry run:

```bash
python - <<'PY'
import config as cfg
cfg.PRETRAIN["max_epochs"] = 1
from capx.trainer import pretrain
print(pretrain())
PY
```

If that writes a checkpoint, the install is good.

## Troubleshooting

| Symptom | Cause |
|---|---|
| `FileNotFoundError` on a CSV | `config.py` paths do not point at your data |
| `no periodic checkpoints under runs/...` | the previous stage has not been run |
| Every class predicted as one label | label codes in the CSV do not match `LABEL_CODES` |
| Accuracy near chance (12.5 %) | the joint columns (13–75) are zero or missing |
| `SerialException` | wrong `SERIAL_PORT`, or the device is held by another program |
| `keyboard` raises on import | missing permissions — see the platform notes |
