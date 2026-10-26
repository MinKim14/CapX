#!/usr/bin/env python3
"""File-based evaluation of a trained checkpoint.

Capsules come from the target's unlabelled calibration recording; retrieval
keys come from the source wearers. No target label is read.
"""
import argparse, csv, sys, pathlib
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import config as cfg
from capx.runtime import (build_keys, capsules, dataset, load_model, predict,
                          seed_everything, select_checkpoint)


def score(model, query, split, seeds):
    """Accuracy and a summed confusion matrix over `seeds` key draws."""
    cal = dataset(cfg.CALIBRATION, "all")
    qd = dataset(query, split)
    src = dataset(cfg.SOURCE_FILES, "train")
    accs, mats, codes_seen = [], [], None
    for s in range(seeds):
        seed_everything(s)
        codes, proto = build_keys(model, seed=s, src=src)
        codes_seen = codes
        pred, true = predict(model, qd, capsules(model, cal), codes, proto)
        keep = true != cfg.REST_CODE
        accs.append((pred[keep] == true[keep]).float().mean().item() * 100)
        idx = {c: i for i, c in enumerate(codes)}
        m = np.zeros((len(codes), len(codes)))
        for t, p in zip(true[keep].tolist(), pred[keep].tolist()):
            if t in idx and p in idx:
                m[idx[t], idx[p]] += 1
        mats.append(m)
    return float(np.mean(accs)), np.mean(mats, 0), codes_seen


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="default: the stage-2 selection")
    ap.add_argument("--query", default=None, help="default: config.TARGET_FILE")
    ap.add_argument("--split", default="test", choices=("test", "all", "train"))
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--out", default=None, help="write the confusion matrix here")
    a = ap.parse_args()

    ckpt = a.ckpt or select_checkpoint(cfg.RUN_ROOT / "stage2_transfer",
                                       cfg.TRANSFER["max_epochs"])
    model = load_model(ckpt)
    acc, mat, codes = score(model, a.query or cfg.TARGET_FILE, a.split,
                            a.seeds or cfg.EVAL_SEEDS)
    names = [cfg.LABEL_NAMES[cfg.LABEL_CODES.index(c)] if c in cfg.LABEL_CODES
             else str(c) for c in codes]
    print(f"\ncheckpoint : {ckpt}")
    print(f"split      : {a.split}   windows: {int(mat.sum())}")
    print(f"gesture accuracy (gate off): {acc:.1f}%\n")
    rown = mat / np.maximum(mat.sum(1, keepdims=True), 1e-9) * 100
    print("            " + " ".join(f"{n[:8]:>9}" for n in names))
    for i, n in enumerate(names):
        print(f"{n:>11} " + " ".join(f"{v:9.1f}" for v in rown[i]))

    out = a.out or cfg.RESULT_ROOT / "confusion.csv"
    pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["true\\pred"] + names)
        for i, n in enumerate(names):
            w.writerow([n] + [f"{v:.2f}" for v in rown[i]])
    print(f"\nwrote {out}")
