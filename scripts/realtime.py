#!/usr/bin/env python3
"""Live prediction from the serial stream.

Startup needs one unlabelled calibration recording from the wearer: the summary
capsules are built from it once, and the retrieval keys come from the source
wearers. Nothing is trained and no label is read from the wearer.
"""
import argparse, collections, sys, pathlib

import torch
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import config as cfg
from capx.runtime import (build_keys, capsules, dataset, load_model,
                          select_checkpoint)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--calibration", default=None)
    ap.add_argument("--gate", action="store_true",
                    help="use the trained rest/gesture head to suppress rest")
    a = ap.parse_args()

    ckpt = a.ckpt or select_checkpoint(cfg.RUN_ROOT / "stage2_transfer",
                                       cfg.TRANSFER["max_epochs"])
    model = load_model(ckpt)
    print(f"model      : {ckpt}")

    cal = dataset(a.calibration or cfg.CALIBRATION, "all")
    capsule = capsules(model, cal)
    codes, proto = build_keys(model, seed=0)
    names = {c: cfg.LABEL_NAMES[cfg.LABEL_CODES.index(c)] for c in codes
             if c in cfg.LABEL_CODES}
    print(f"calibration: {a.calibration or cfg.CALIBRATION}")
    print(f"classes    : {[names.get(c, c) for c in codes]}\n")

    import serial
    if not cfg.SERIAL_PORT or not cfg.SERIAL_BAUD:
        raise SystemExit("set SERIAL_PORT and SERIAL_BAUD in config.py")
    port = serial.Serial(cfg.SERIAL_PORT, cfg.SERIAL_BAUD, timeout=1)
    window = collections.deque(maxlen=cfg.WINDOW_SIZE)
    recent = collections.deque(maxlen=cfg.SMOOTH_WINDOW)
    lo = hi = None
    print("streaming -- ctrl-c to stop")
    try:
        while True:
            raw = port.readline().decode("utf-8", "ignore").strip().split(",")
            if len(raw) < 3:
                continue
            try:
                ch = [float(raw[1]), float(raw[2])]
            except ValueError:
                continue
            window.append(ch)
            if len(window) < cfg.WINDOW_SIZE:
                continue

            # the loader normalises each file by its own min/max; live, the best
            # available stand-in is a running min/max over what has streamed so far
            x = torch.tensor(list(window), dtype=torch.float32)
            lo = x.min(0).values if lo is None else torch.minimum(lo, x.min(0).values)
            hi = x.max(0).values if hi is None else torch.maximum(hi, x.max(0).values)
            x = (x - lo) / torch.clamp(hi - lo, min=1e-6)

            with torch.no_grad():
                emb, phase = model.inference_with_capsules(x[None], capsule)
                emb = F.normalize(emb.reshape(1, -1), dim=-1)
                code = codes[int((emb @ proto.T).argmax(1))]
            if a.gate and phase[0, 0].item() > cfg.GATE_THRESHOLD:
                code = cfg.REST_CODE
            recent.append(code)
            voted = collections.Counter(recent).most_common(1)[0][0]
            label = "rest" if voted == cfg.REST_CODE else names.get(voted, voted)
            print(f"\r{label:>10}", end="", flush=True)
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        port.close()


if __name__ == "__main__":
    main()
