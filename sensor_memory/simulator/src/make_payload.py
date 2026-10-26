#!/usr/bin/env python3
"""Build payload.json for the simulator from one reference/task recording pair.

    python make_payload.py REFERENCE.csv TASK.csv OUT.json

Stores both sensor channels (int16), per-sample intervals (ms, uint8), labels,
gesture segments, the inter-session gap, the operator parameters and the measured
accuracy points. Arrays are base64-encoded.
"""
import base64
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from histop import OperatorParams, application_params, encoding

GAP_S = 52.34          # inter-session gap (s), from wall-clock stamps
ACCURACY = {           # held-out accuracy vs nRMSE, measured conditions
    "full":      [[0.00, 75.5], [0.15, 69.3], [0.39, 53.7], [0.65, 44.0], [0.77, 41.3], [1.00, 34.6]],
    "overshoot": [[0.00, 74.6], [0.15, 75.7], [0.39, 71.9], [0.65, 63.5], [0.77, 64.1], [1.00, 59.5]],
    "recovery":  [[0.00, 74.6], [0.15, 61.2], [0.39, 17.3], [0.65, 7.3],  [0.77, 6.8],  [1.00, 5.1]],
    "drift":     [[0.00, 75.5], [0.16, 74.5], [0.41, 70.2], [0.69, 53.6], [1.06, 41.8]],
}


def read(path):
    d = list(csv.reader(open(path)))[1:]
    return (np.array([float(r[0]) for r in d]), np.array([float(r[1]) for r in d]),
            np.array([float(r[2]) for r in d]), np.array([int(float(r[11])) for r in d]))


def main(ref_path, task_path, out_path):
    tp, p0, p1, lp = read(ref_path)
    tt, q0, q1, lt = read(task_path)
    T = np.concatenate([tp, tt + tp[-1] + GAP_S - tt[0]])
    n_ref = len(tp)
    dt_ms = np.round(np.maximum(np.round(np.diff(T), 3), 1e-3) * 1000).astype(int)
    dt_ms[n_ref - 1] = 31          # gap stored separately as gap_s
    assert dt_ms.max() < 256

    nz = lt != 0
    on = np.flatnonzero((~nz[:-1]) & nz[1:]) + 1
    off = np.flatnonzero(nz[:-1] & (~nz[1:])) + 1
    segs = []
    for o in on:
        e = off[off > o]
        segs.append([round(float(tt[o] - tt[0]), 3),
                     round(float(tt[e[0]] - tt[0]), 3) if len(e) else round(float(tt[-1] - tt[0]), 3),
                     int(lt[o])])

    here = os.path.dirname(os.path.abspath(__file__))
    p = application_params(OperatorParams.from_csv(
        os.path.join(here, "..", "..", "params", "params_cnt_v1.csv")), encoding.GAUGE_FACTOR)
    b64 = lambda a: base64.b64encode(a.tobytes()).decode()
    payload = dict(
        n=len(T), n_ref=n_ref, gap_s=GAP_S,
        ch0=b64(np.concatenate([p0, q0]).astype(np.int16)),
        ch1=b64(np.concatenate([p1, q1]).astype(np.int16)),
        dt_ms=b64(dt_ms.astype(np.uint8)),
        label=b64(np.concatenate([lp, lt]).astype(np.uint8)),
        segments=segs, t0_task=round(float(tt[0]), 3), accuracy=ACCURACY,
        params=dict(g1=p.g1, g2=p.g2, A1=p.A1, band1_lo=p.band1_lo, band1_hi=p.band1_hi,
                    A2=p.A2, band2_hi=p.band2_hi, n=p.n, kap=p.kap,
                    rec_lo=p.rec_lo, rec_hi=p.rec_hi),
    )
    json.dump(payload, open(out_path, "w"), separators=(",", ":"))
    print(f"wrote {out_path} ({os.path.getsize(out_path) / 1024:.0f} KB)")


if __name__ == "__main__":
    main(*sys.argv[1:4])
