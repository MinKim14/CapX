#!/usr/bin/env python3
"""Stage 1 -- label-free pretraining on the source wearers."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import config as cfg
from capx.trainer import pretrain

if __name__ == "__main__":
    out = pretrain()
    print(f"stage 1 done -> {out}")
    print(f"selected checkpoint: periodic-epoch={cfg.PRETRAIN['max_epochs'] - 1}.ckpt")
