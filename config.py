"""All paths and hyperparameters live here. Nothing else needs editing.

Set the DATA_ROOT and the file lists to point at your own recordings, or at the
recordings you received from us. See README.md for the required CSV format.
"""
from pathlib import Path

# --------------------------------------------------------------------- paths --
DATA_ROOT = Path("data")          # where your recordings live
RUN_ROOT = Path("runs")           # checkpoints and logs are written here
RESULT_ROOT = Path("results")     # CSVs and figures

# Labelled recordings of the SOURCE wearers. Used for both training stages and,
# at inference, as the retrieval key set. One CSV per wearing session.
SOURCE_FILES = [
    DATA_ROOT / "source" / "wearer1.csv",
    DATA_ROOT / "source" / "wearer2.csv",
    DATA_ROOT / "source" / "wearer3.csv",
    DATA_ROOT / "source" / "wearer4.csv",
    DATA_ROOT / "source" / "wearer5.csv",
]

# The TARGET wearer, who supplies no labels.
#   CALIBRATION  a short rest-only recording; the capsules are built from it
#   TARGET_FILE  the labelled session used for scoring only
CALIBRATION = DATA_ROOT / "target" / "calibration.csv"
TARGET_FILE = DATA_ROOT / "target" / "session.csv"

# --------------------------------------------------------------------- labels --
# Raw label codes as they appear in the CSV, paired with display names.
# 0 is rest and is never a class.
# The released recordings use keyboard codes (a=10 ... z=35); the eight gestures
# are a/c/d/g/s/w/x/z. Replace with your own mapping if you collect your own.
LABEL_CODES = [10, 12, 13, 16, 28, 32, 33, 35]
LABEL_NAMES = ["left", "grasp", "right", "click", "down", "up", "zoom_out", "zoom_in"]
REST_CODE = 0

# ---------------------------------------------------------------- windowing --
WINDOW_SIZE = 32
REFERENCE_SET_SIZE = 100          # windows drawn per wearer to build capsules
NORMALIZE = "minmax"

# -------------------------------------------------------------- architecture --
NUM_SUMMARY = 4                   # summary capsules; the paper's released value

# ------------------------------------------------------------------ training --
# Stage 1: label-free pretraining.
PRETRAIN = dict(
    max_epochs=100,
    align_weight=0.5,
    align_mode="neighbor",        # positives are temporally nearby windows
    neighbor_span=48,
    augment="epoch",              # per-channel shift/scale, redrawn each epoch
    neighbor_synthwearer=True,    # positive rendered as a different synthetic wearer
    capsule_use_weight=1.0,       # hinge keeping the capsule in use
)

# Stage 2: labelled transfer. Uses SOURCE labels only.
TRANSFER = dict(
    max_epochs=100,
    align_weight=0.5,
    align_mode="label",           # positives are the same gesture on another wearer
    augment="epoch",
)

# Stage 3 (optional): the rest/gesture gate. Everything but the gate head is
# frozen, so retrieval is bit-identical to the stage-2 checkpoint.
PHASE_HEAD = dict(
    max_epochs=40,
    phase_weight=10.0,
)

LR = 2e-4
LR_MIN = 6e-5
BATCH_PER_WEARER = 16             # two wearers per batch -> 32 windows
SEED = 0

# Checkpoint selection: both stages run their cosine schedule to the final
# epoch, and the final epoch is the one used. No target data is consulted.
SELECT = "last"

# ----------------------------------------------------------------- inference --
SMOOTH_WINDOW = 21                # majority vote over this many windows
KEY_WINDOWS = 3000                # retrieval keys sampled from the source files
EVAL_SEEDS = 3
GATE_THRESHOLD = 0.6              # only used when the phase head is trained

# ------------------------------------------------------------------- devices --
DEVICE = "auto"                   # auto | cpu | cuda | mps

# ------------------------------------------------------- live capture (collect) --
SERIAL_PORT = "/dev/tty.usbmodem1101"
SERIAL_BAUD = 921600
CAMERA_INDEX = 0
HAND_LANDMARKER = DATA_ROOT / "hand_landmarker.task"
