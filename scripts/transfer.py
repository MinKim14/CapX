#!/usr/bin/env python3
"""Stage 2 -- labelled transfer, and optionally stage 3 (the rest gate)."""
import argparse, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import config as cfg
from capx.runtime import select_checkpoint
from capx.trainer import phase_head, transfer

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-stage1", default=None,
                    help="stage-1 run directory (default: runs/stage1_pretrain)")
    ap.add_argument("--with-phase", action="store_true",
                    help="also train the rest/gesture gate (stage 3)")
    a = ap.parse_args()

    s1 = pathlib.Path(a.from_stage1 or cfg.RUN_ROOT / "stage1_pretrain")
    init = select_checkpoint(s1, cfg.PRETRAIN["max_epochs"])
    print(f"stage 1 handover: {init}")

    out = transfer(init)
    final = select_checkpoint(out, cfg.TRANSFER["max_epochs"])
    print(f"stage 2 done -> {final}")

    if a.with_phase:
        out3 = phase_head(final)
        gate = select_checkpoint(out3, cfg.PHASE_HEAD["max_epochs"])
        print(f"stage 3 done -> {gate}")
