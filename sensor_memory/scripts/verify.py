#!/usr/bin/env python3
"""Self-checks on the operator, and an audit of a generated sweep.

    python verify.py                 operator checks only
    python verify.py SWEEP_DIR       also audit the written conditions

Operator checks: bit-exact encoding round trip; dose 0 is the identity; output
is linear in the amplitudes; band relaxation is log-linear; output bounded by
the input range; reading rises on release (kap > 1).

Sweep audit: every condition is integral, finite and unclipped; nRMSE recomputed
from the files matches the manifest.
"""

from __future__ import annotations

import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from histop import (
    OperatorParams,
    application_params,
    box_weights,
    encoding,
    forward,
    relaxation,
    sampling_index,
)

HERE = os.path.dirname(os.path.abspath(__file__))
PARAMS = os.path.join(HERE, "..", "params", "params_cnt_v1.csv")


def _synthetic(n=6000, fs=32.0, seed=3):
    """Gesture-like strain trajectory: repeated bend-hold-release with rests."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    eps = np.zeros(n)
    i = 0
    while i < n - 200:
        hold = int(rng.integers(20, 60))
        rise = int(rng.integers(8, 20))
        amp = float(rng.uniform(0.04, 0.16))
        eps[i:i + rise] = np.linspace(0, amp, rise)
        eps[i + rise:i + rise + hold] = amp
        eps[i + rise + hold:i + rise + hold + rise] = np.linspace(amp, 0, rise)
        i += rise * 2 + hold + int(rng.integers(20, 80))
    return t, eps


def check(label: str, ok: bool, detail: str = "") -> bool:
    print(f"  [{'ok ' if ok else 'FAIL'}] {label}{('  ' + detail) if detail else ''}")
    return ok


def operator_checks() -> bool:
    print("operator checks")
    p = application_params(OperatorParams.from_csv(PARAMS), encoding.GAUGE_FACTOR)
    t, eps = _synthetic()
    dt_index, dt_values = sampling_index(t)
    ok = True

    rng = np.random.default_rng(0)
    codes = np.round(rng.uniform(80, 520, 4000))
    try:
        encoding.assert_roundtrip_exact(codes)
        ok &= check("encoding round trip is bit-exact", True)
    except AssertionError as exc:
        ok &= check("encoding round trip is bit-exact", False, str(exc))

    y0 = forward(eps, dt_index, dt_values, p.scaled(0.0))
    worst = float(np.max(np.abs(y0 - encoding.GAUGE_FACTOR * eps)))
    ok &= check("zero dose is the identity", worst == 0.0, f"max |diff| {worst:.2e}")

    half = forward(eps, dt_index, dt_values, p.scaled(0.5)) - y0
    full = forward(eps, dt_index, dt_values, p.scaled(1.0)) - y0
    err = float(np.max(np.abs(full - 2.0 * half))) / float(np.max(np.abs(full)))
    ok &= check("output is linear in the amplitudes", err < 1e-12, f"rel error {err:.2e}")

    lo, hi = -1.0, 3.0
    grid = np.logspace(lo + 0.3, hi - 0.3, 40)
    phi = relaxation(lo, hi, grid)
    fit = np.polyfit(np.log10(grid), phi, 1)
    resid = phi - np.polyval(fit, np.log10(grid))
    r2 = 1 - (resid ** 2).sum() / ((phi - phi.mean()) ** 2).sum()
    ok &= check("band relaxation is log-linear inside its edges", r2 > 0.999,
                f"R2 {r2:.5f}, {fit[0]:.3f} per decade")

    w = box_weights(lo, hi)
    ok &= check("band weights are normalized", abs(w.sum() - 1.0) < 1e-12)

    y = forward(eps, dt_index, dt_values, p.scaled(1.0))
    ok &= check("output bounded below by the input range", y.min() >= min(0.0, y0.min()) - 1e-9)

    step = np.argmin(np.diff(eps))
    window = slice(step + 1, step + 12)
    ok &= check("reading rises transiently on release (kap > 1)", y[window].max() > y[step],
                f"peak/pre = {y[window].max() / max(abs(y[step]), 1e-9):.2f}")
    return ok


def sweep_checks(sweep_dir: str) -> bool:
    print(f"\nsweep audit: {sweep_dir}")
    manifest_path = os.path.join(sweep_dir, "manifest.csv")
    if not os.path.exists(manifest_path):
        return check("manifest.csv present", False, manifest_path)
    with open(manifest_path, newline="") as fh:
        manifest = list(csv.DictReader(fh))

    def read_channels(name):
        out = []
        for filename in ("motion_prev.csv", "motion_label.csv"):
            path = os.path.join(sweep_dir, name, filename)
            with open(path, newline="") as fh:
                rows = list(csv.reader(fh))[1:]
            out.append(np.array([[float(r[1]), float(r[2])] for r in rows]))
        return np.vstack(out), len(out[0])

    base_name = "D_dose__d0.00"
    if not os.path.isdir(os.path.join(sweep_dir, base_name)):
        return check(f"{base_name} present", False)
    clean, n_ref = read_channels(base_name)
    r0 = [encoding.reference_resistance(clean[:, i]) for i in range(2)]
    y_clean = np.column_stack([
        np.log(encoding.adc_to_resistance(clean[:, i]) / r0[i]) for i in range(2)
    ])
    task = slice(n_ref, None)
    span = [float(np.percentile(y_clean[task, i], 99)
                  - np.percentile(y_clean[task, i], 1)) for i in range(2)]

    ok = True
    worst_name, worst_delta = None, 0.0
    for row in manifest:
        name = row["name"]
        codes, _ = read_channels(name)
        problems = []
        if not np.all(np.isfinite(codes)):
            problems.append("non-finite")
        if not np.array_equal(codes, np.round(codes)):
            problems.append("non-integer")
        if codes.max() >= encoding.ADC_FS or codes.min() <= 0:
            problems.append("clipped")
        if problems:
            ok &= check(name, False, ", ".join(problems))
            continue
        y = np.column_stack([
            np.log(encoding.adc_to_resistance(codes[:, i]) / r0[i]) for i in range(2)
        ])
        got = float(np.mean([
            np.sqrt(np.mean((y[:, i] - y_clean[:, i]) ** 2)) / span[i] for i in range(2)
        ]))
        delta = abs(got - float(row["nrmse"]))
        if delta > worst_delta:
            worst_name, worst_delta = name, delta

    ok &= check("all conditions integral, finite and unclipped", ok)
    ok &= check("magnitudes recomputed from files match the manifest",
                worst_delta < 5e-4, f"worst {worst_delta:.1e} ({worst_name})")
    print(f"  {len(manifest)} conditions audited")
    return ok


def main() -> int:
    ok = operator_checks()
    if len(sys.argv) > 1:
        ok &= sweep_checks(sys.argv[1])
    print("\n" + ("all checks passed" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
