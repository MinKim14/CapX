#!/usr/bin/env python3
"""Generate the distortion-condition sweep from one reference/task recording pair.

    python make_conditions.py REFERENCE.csv TASK.csv OUTDIR [--strain linear|log] [--ladder]

Each condition is the original recording with only the two sensor columns
replaced. Conditions:

    D_dose__d*        A1, A2, kap scaled together (9 levels, 0-1.3)  = full hysteresis
    T_shift__*        all bands shifted in log tau at dose 1 (7 levels)
    M_mech__*         overshoot terms only / recovery term only, at dose 1
    N_noise__m*       white Gaussian noise, magnitude-matched to the dose axis
    R_drift__m*       linear baseline ramp, magnitude-matched to the dose axis
    O_over__m*        overshoot only, rescaled to the dose-axis magnitudes (--ladder)
    K_rec__m*         recovery only, rescaled to the dose-axis magnitudes (--ladder)

Strain fed to the strain-time coupling a(eps):
    --strain linear   eps = (R/R0 - 1)/GF, GF = 1.3 (default; true strain)
    --strain log      eps = ln(R/R0)/G,    G = 2.3  (v1 conditions, scaled strain)
In both cases the memoryless response is the measured y_inst = ln(R/R0), so the
strain definition enters only through a(eps).

Magnitude = nRMSE against the clean recording, per channel, normalized by the
channel's 1st-99th percentile range over the task session, averaged over channels.
Controls and ladders are matched analytically (operator is linear in its
amplitudes; a ramp has RMS 1/sqrt(3) of its span).

The two sessions are processed as one continuous record; state is carried across
the inter-session gap. Dose 0 is asserted to reproduce the input codes exactly.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from histop import OperatorParams, application_params, encoding, forward, sampling_index

# column layout of the acquisition CSV
COL_TIME, COL_CH0, COL_CH1, COL_UNIX = 0, 1, 2, 12

DOSES = [0.0, 0.10, 0.20, 0.35, 0.50, 0.70, 0.85, 1.00, 1.30]
SHIFTS = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0]
CONTROL_DOSES = [0.20, 0.50, 0.85, 1.30]
LADDER_DOSES = [0.20, 0.50, 0.85, 1.00, 1.30]
NOISE_SEED = 7
CHANNELS = ("ch0", "ch1")


def build_conditions(t_all, raw, n_ref, params_path, strain="linear",
                     gauge_factor=None, ladder=True, log=print):
    """All conditions for one continuous record.

    t_all   sample times (s), reference + gap + task
    raw     {"ch0": codes, "ch1": codes}
    n_ref   number of reference-session samples
    Returns a list of (name, codes{ch: array}, manifest_row).
    """
    if gauge_factor is None:
        gauge_factor = encoding.GAUGE_FACTOR_LINEAR if strain == "linear" else encoding.GAUGE_FACTOR
    dt_index, dt_values = sampling_index(t_all)

    r0 = {ch: encoding.reference_resistance(raw[ch]) for ch in CHANNELS}
    yin = {ch: encoding.log_resistance_from_adc(raw[ch], r0[ch]) for ch in CHANNELS}
    if strain == "linear":
        eps = {ch: encoding.strain_linear_from_adc(raw[ch], r0[ch], gauge_factor) for ch in CHANNELS}
    else:
        eps = {ch: encoding.strain_from_adc(raw[ch], r0[ch], gauge_factor) for ch in CHANNELS}
    base = application_params(OperatorParams.from_csv(params_path), 1.0)

    def run(ch, dose=0.0, shift=0.0, loading=True, unloading=True):
        p = base.scaled(dose, loading=loading, unloading=unloading)
        if shift:
            p = p.shifted(shift)
        return forward(eps[ch], dt_index, dt_values, p, y_inst=yin[ch])

    clean = {ch: run(ch) for ch in CHANNELS}
    for ch in CHANNELS:                                   # dose 0 must be the recording
        assert np.max(np.abs(clean[ch] - yin[ch])) < 1e-9
        back = encoding.adc_from_log_resistance(clean[ch], r0[ch])
        if np.max(np.abs(back - raw[ch])) != 0:
            raise AssertionError(f"zero-dose round trip is not bit-exact on {ch}")
    log(f"strain = {strain} (GF/G = {gauge_factor}); dose 0 reproduces the original codes exactly (0 LSB)")

    task = slice(n_ref, None)
    span = {ch: float(np.percentile(clean[ch][task], 99) - np.percentile(clean[ch][task], 1))
            for ch in CHANNELS}

    def nrmse(ys):
        return float(np.mean([np.sqrt(np.mean((ys[ch] - clean[ch]) ** 2)) / span[ch]
                              for ch in CHANNELS]))

    out = []

    def emit(name, axis, ys, **extra):
        codes = {ch: encoding.adc_from_log_resistance(ys[ch], r0[ch]) for ch in CHANNELS}
        peak = max(float(codes[ch].max()) for ch in CHANNELS)
        if peak >= encoding.ADC_FS:
            log(f"warning: {name} reaches ADC full scale")
        row = dict(name=name, axis=axis, nrmse=nrmse(ys), max_code=peak, strain=strain, **extra)
        out.append((name, codes, row))
        log(f"  {name:22s} nRMSE {row['nrmse']:6.3f}   max code {peak:.0f}")
        return row

    log("dose axis (full hysteresis)")
    magnitude_at = {}
    for d in DOSES:
        row = emit(f"D_dose__d{d:.2f}", "dose", {ch: run(ch, dose=d) for ch in CHANNELS},
                   dose=d, shift=0.0, amplitude_factor=d)
        magnitude_at[d] = row["nrmse"]

    log("timescale axis (dose 1)")
    for s in SHIFTS:
        tag = f"{'m' if s < 0 else 'p'}{abs(s):.1f}"
        emit(f"T_shift__{tag}", "timescale", {ch: run(ch, dose=1.0, shift=s) for ch in CHANNELS},
             dose=1.0, shift=s, amplitude_factor=1.0)

    log("mechanism axis (dose 1)")
    emit("M_mech__overshoot", "mechanism", {ch: run(ch, dose=1.0, unloading=False) for ch in CHANNELS},
         dose=1.0, shift=0.0, amplitude_factor=1.0)
    emit("M_mech__recovery", "mechanism", {ch: run(ch, dose=1.0, loading=False) for ch in CHANNELS},
         dose=1.0, shift=0.0, amplitude_factor=1.0)

    rng = np.random.default_rng(NOISE_SEED)
    noise = {ch: rng.standard_normal(len(t_all)) for ch in CHANNELS}
    log("white-noise control")
    for d in CONTROL_DOSES:
        emit(f"N_noise__m{d:.2f}", "noise",
             {ch: clean[ch] + magnitude_at[d] * span[ch] * noise[ch] for ch in CHANNELS},
             dose=d, shift=0.0, matched_to=f"D_dose__d{d:.2f}",
             noise_sd_ch0=magnitude_at[d] * span["ch0"], noise_sd_ch1=magnitude_at[d] * span["ch1"])

    ramp = (t_all - t_all[0]) / (t_all[-1] - t_all[0])
    log("linear-drift control")
    for d in CONTROL_DOSES:
        emit(f"R_drift__m{d:.2f}", "drift",
             {ch: clean[ch] + magnitude_at[d] * span[ch] * np.sqrt(3) * ramp for ch in CHANNELS},
             dose=d, shift=0.0, matched_to=f"D_dose__d{d:.2f}",
             drift_span_ch0=magnitude_at[d] * span["ch0"] * np.sqrt(3),
             drift_span_ch1=magnitude_at[d] * span["ch1"] * np.sqrt(3))

    if ladder:
        log("magnitude-matched mechanism ladders")
        unit = {"overshoot": nrmse({ch: run(ch, dose=1.0, unloading=False) for ch in CHANNELS}),
                "recovery": nrmse({ch: run(ch, dose=1.0, loading=False) for ch in CHANNELS})}
        for term, prefix, loading, unloading in (("overshoot", "O_over", True, False),
                                                 ("recovery", "K_rec", False, True)):
            for d in LADDER_DOSES:
                factor = magnitude_at[d] / unit[term]
                emit(f"{prefix}__m{d:.2f}", f"ladder_{term}",
                     {ch: run(ch, dose=factor, loading=loading, unloading=unloading) for ch in CHANNELS},
                     dose=d, shift=0.0, amplitude_factor=factor, matched_to=f"D_dose__d{d:.2f}")
    return out


def read_recording(path):
    """Read one acquisition CSV; rows are kept intact for rewriting."""
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    header, body = rows[0], rows[1:]
    t = np.array([float(r[COL_TIME]) for r in body])
    ch0 = np.array([float(r[COL_CH0]) for r in body])
    ch1 = np.array([float(r[COL_CH1]) for r in body])
    unix = np.array([float(r[COL_UNIX]) if len(r) > COL_UNIX and r[COL_UNIX] not in ("", "0")
                     else np.nan for r in body])
    return header, body, t, ch0, ch1, unix


def session_gap(t_ref, unix_ref, t_task, unix_task) -> float:
    """Seconds between end of reference session and start of task session,
    from wall-clock stamps. Zero if stamps are absent."""
    ok_ref = np.isfinite(unix_ref)
    ok_task = np.flatnonzero(np.isfinite(unix_task))
    if not ok_ref.any() or not ok_task.size:
        print("warning: no wall-clock stamps; assuming zero gap")
        return 0.0
    i = int(ok_task[0])
    task_start = unix_task[i] - (t_task[i] - t_task[0])
    return float(task_start - unix_ref[ok_ref][-1])


def write_condition(outdir, name, header_ref, body_ref, header_task, body_task, codes, n_ref):
    """Write one condition: original files with the two sensor columns replaced."""
    d = os.path.join(outdir, name)
    os.makedirs(d, exist_ok=True)
    parts = (("motion_prev.csv", header_ref, body_ref, slice(0, n_ref)),
             ("motion_label.csv", header_task, body_task, slice(n_ref, None)))
    for filename, header, body, sl in parts:
        a0, a1 = codes["ch0"][sl], codes["ch1"][sl]
        with open(os.path.join(d, filename), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            for i, row in enumerate(body):
                row = list(row)
                row[COL_CH0] = f"{a0[i]:.1f}"
                row[COL_CH1] = f"{a1[i]:.1f}"
                w.writerow(row)


def write_manifest(path, rows):
    keys = sorted({k for row in rows for k in row})
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reference")
    ap.add_argument("task")
    ap.add_argument("outdir")
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--params", default=os.path.join(here, "..", "params", "params_cnt_v1.csv"))
    ap.add_argument("--strain", choices=("linear", "log"), default="linear")
    ap.add_argument("--gauge-factor", type=float, default=None,
                    help="default 1.3 for --strain linear, 2.3 for --strain log")
    ap.add_argument("--ladder", action="store_true",
                    help="also emit magnitude-matched overshoot and recovery ladders")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    h_ref, b_ref, t_ref, r0_ch, r1_ch, u_ref = read_recording(args.reference)
    h_task, b_task, t_task, t0_ch, t1_ch, u_task = read_recording(args.task)
    gap = session_gap(t_ref, u_ref, t_task, u_task)
    print(f"inter-session gap: {gap:.2f} s")

    n_ref = len(t_ref)
    t_all = np.concatenate([t_ref, t_task + t_ref[-1] + gap - t_task[0]])
    raw = {"ch0": np.concatenate([r0_ch, t0_ch]), "ch1": np.concatenate([r1_ch, t1_ch])}

    conds = build_conditions(t_all, raw, n_ref, args.params, args.strain, args.gauge_factor, args.ladder)
    for name, codes, _ in conds:
        write_condition(args.outdir, name, h_ref, b_ref, h_task, b_task, codes, n_ref)
    write_manifest(os.path.join(args.outdir, "manifest.csv"), [row for *_, row in conds])
    print(f"\n{len(conds)} conditions written to {args.outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
