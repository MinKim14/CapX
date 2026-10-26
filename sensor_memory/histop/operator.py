"""History-dependence operator: parameters, state recursion, forward pass.

Acts in y = ln(R / R0).

    y_inst = g1 * eps + g2 * eps^2
    u_k   <- u_k + (y_inst - u_k) * (1 - exp(-dt / (a(eps) * tau_k)))     k = 1..40
    y = y_inst + A1 * max(y_inst - u_band1, 0)      overshoot, fast band
              + A2 * max(y_inst - u_band2, 0)      overshoot, slow band
              + kap * max(u_rec - y_inst, 0)       recovery deficit

u_band is the band-weighted mean of the states. Terms are rectified (max) so
loading and unloading are handled separately. `c` and `c1` are offset terms
used only in calibration; they are zero on application.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, fields

import numpy as np

from .kernels import (
    MIN_BAND_DECADES,
    N_ACCEL_LEVELS,
    TAUS,
    box_weights,
    decay_table,
    quantize_accel,
    strain_time_factor,
)

try:
    from numba import njit
    HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    HAVE_NUMBA = False

    def njit(*args, **kwargs):
        """Fallback when numba is absent: same result, ~100x slower."""
        def wrap(fn):
            warnings.warn("numba not installed; forward pass will be slow.",
                          RuntimeWarning, stacklevel=2)
            return fn
        return wrap(args[0]) if args and callable(args[0]) else wrap


@dataclass
class OperatorParams:
    """One parameter set. Band edges are log10(tau / s).

    g1, g2              memoryless gains
    A1, band1_lo/hi     fast overshoot amplitude and band
    A2, band2_hi        slow overshoot amplitude; its band starts at band1_hi
    kap, rec_lo/hi      recovery-deficit amplitude and band
    n                   strain-time coupling exponent (fixed)
    u0                  initial state value
    c, c1               calibration-only offset and session-scale drift
    """

    g1: float
    g2: float
    A1: float
    band1_lo: float
    band1_hi: float
    A2: float
    band2_hi: float
    n: float
    kap: float
    rec_lo: float
    rec_hi: float
    u0: float = 0.0
    c: float = 0.0
    c1: float = 0.0

    _CSV_ALIASES = {
        "A": "A1", "h_lo": "band1_lo", "h_hi": "band1_hi",
        "h2_hi": "band2_hi", "r_lo": "rec_lo", "r_hi": "rec_hi",
    }

    @classmethod
    def from_csv(cls, path) -> "OperatorParams":
        """Load the single-row parameter CSV in params/."""
        import csv

        with open(path, newline="") as fh:
            row = next(iter(csv.DictReader(fh)))
        kw = {cls._CSV_ALIASES.get(k, k): float(v) for k, v in row.items()}
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in kw.items() if k in known})

    def replace(self, **kw) -> "OperatorParams":
        """Copy with fields overridden."""
        current = {f.name: getattr(self, f.name) for f in fields(self)}
        current.update(kw)
        return OperatorParams(**current)

    def scaled(self, dose: float, loading: bool = True, unloading: bool = True
               ) -> "OperatorParams":
        """Dose axis: scale A1, A2, kap by `dose`; optionally switch a term group off."""
        return self.replace(
            A1=dose * self.A1 if loading else 0.0,
            A2=dose * self.A2 if loading else 0.0,
            kap=dose * self.kap if unloading else 0.0,
        )

    def shifted(self, decades: float) -> "OperatorParams":
        """Timescale axis: shift all band edges by `decades` in log10(tau)."""
        return self.replace(
            band1_lo=self.band1_lo + decades,
            band1_hi=self.band1_hi + decades,
            band2_hi=self.band2_hi + decades,
            rec_lo=self.rec_lo + decades,
            rec_hi=self.rec_hi + decades,
        )


@njit(cache=True, fastmath=True)
def _recurse(eps, g1, g2, A1, w1, A2, w2, kap, wr, decay, decay_index, u0, want_parts):
    """Sequential state update and rectified read; see module docstring."""
    n = eps.shape[0]
    n_states = w1.shape[0]
    out = np.empty(n)
    m = n if want_parts else 1
    part1 = np.empty(m)
    part2 = np.empty(m)
    part3 = np.empty(m)
    u = np.empty(n_states)
    for k in range(n_states):
        u[k] = u0
    for i in range(n):
        e = eps[i]
        y_inst = g1 * e + g2 * e * e
        j = decay_index[i]
        mean1 = 0.0
        mean2 = 0.0
        mean_rec = 0.0
        for k in range(n_states):
            u[k] = u[k] + (y_inst - u[k]) * decay[j, k]
            mean1 += w1[k] * u[k]
            mean2 += w2[k] * u[k]
            mean_rec += wr[k] * u[k]
        over1 = y_inst - mean1
        if over1 < 0.0:
            over1 = 0.0
        over2 = y_inst - mean2
        if over2 < 0.0:
            over2 = 0.0
        recov = mean_rec - y_inst
        if recov < 0.0:
            recov = 0.0
        out[i] = y_inst + A1 * over1 + A2 * over2 + kap * recov
        if want_parts:
            part1[i] = A1 * over1
            part2[i] = A2 * over2
            part3[i] = kap * recov
    return out, part1, part2, part3


def sampling_index(t: np.ndarray, round_to: int = 3):
    """Sampling intervals grouped to distinct values. Returns (dt_index, dt_values).
    The first sample is assigned the median interval."""
    t = np.asarray(t, dtype=float)
    dt = np.maximum(np.round(np.diff(t), round_to), 10.0 ** (-round_to))
    dt_values, inverse = np.unique(dt, return_inverse=True)
    first = int(np.argmin(np.abs(dt_values - np.median(dt))))
    return np.r_[first, inverse].astype(np.int64), dt_values


def forward(eps, dt_index, dt_values, p: OperatorParams,
            time_fraction=None, return_parts: bool = False, y_inst=None):
    """Apply the operator to a strain trajectory.

    eps                  strain
    dt_index, dt_values  from `sampling_index`
    p                    parameters
    time_fraction        0..1 position in the record; used only by the c1 term
    return_parts         also return the three rectified contributions
    y_inst               optional memoryless response given directly (e.g. the measured
                         ln(R/R0)); then g1, g2 are ignored and eps is used only in a(eps)

    Returns y = ln(R/R0), or (y, fast, slow, recovery).
    """
    eps = np.asarray(eps, dtype=float)
    w1 = box_weights(p.band1_lo, p.band1_hi)
    w2 = box_weights(p.band1_hi, max(p.band2_hi, p.band1_hi + MIN_BAND_DECADES))
    wr = box_weights(p.rec_lo, p.rec_hi)

    accel = strain_time_factor(eps, p.n)
    accel_index, accel_levels = quantize_accel(accel, N_ACCEL_LEVELS)
    decay = decay_table(dt_values, accel_levels)
    decay_index = (np.asarray(dt_index, dtype=np.int64) * N_ACCEL_LEVELS
                   + accel_index).astype(np.int64)

    if y_inst is None:
        src, g1, g2 = eps, p.g1, p.g2
    else:
        src, g1, g2 = np.asarray(y_inst, dtype=float), 1.0, 0.0
    y, p1, p2, p3 = _recurse(src, g1, g2, p.A1, w1, p.A2, w2, p.kap, wr,
                             decay, decay_index, p.u0, return_parts)

    offset = p.c
    if time_fraction is not None:
        offset = offset + p.c1 * (1.0 - np.asarray(time_fraction, dtype=float))
    y = y + offset
    return (y, p1, p2, p3) if return_parts else y


def application_params(source: OperatorParams, gauge_factor: float) -> OperatorParams:
    """Calibration parameters -> application parameters:
    g1 = gauge factor of the target sensor, g2 = 0, c = c1 = 0, u0 = 0."""
    return source.replace(g1=gauge_factor, g2=0.0, c=0.0, c1=0.0, u0=0.0)
