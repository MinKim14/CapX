"""Relaxation spectrum: fixed tracker grid, band weights, strain-time coupling.

A single bank of 40 first-order states spans tau = 1 ms to 10^5.5 s (log-spaced).
A band is a normalized weight vector over this bank, flat in log tau between its
edges with 0.35-decade linear fades. A flat band yields log-linear relaxation,
which is the measured CNT behaviour under hold.
"""

from __future__ import annotations

import numpy as np

TAUS = np.logspace(-3.0, 5.5, 40)       # tracker time constants (s)
LOG_TAUS = np.log10(TAUS)

EPS_FLOOR = 0.02                        # strain floor of a(eps)
N_ACCEL_LEVELS = 48                     # quantization levels of a(eps)
MIN_BAND_DECADES = 0.15
DEFAULT_SOFT_EDGE = 0.35                # edge fade (decades)


def box_weights(lo: float, hi: float, soft: float = DEFAULT_SOFT_EDGE) -> np.ndarray:
    """Normalized band weights over TAUS; lo, hi are log10(tau/s)."""
    if hi < lo + MIN_BAND_DECADES:
        hi = lo + MIN_BAND_DECADES
    w = (np.clip((LOG_TAUS - (lo - soft)) / soft, 0.0, 1.0)
         * np.clip(((hi + soft) - LOG_TAUS) / soft, 0.0, 1.0))
    total = w.sum()
    if total <= 0.0:
        return np.full(TAUS.size, 1.0 / TAUS.size)
    return w / total


def relaxation(lo: float, hi: float, t) -> np.ndarray:
    """Band relaxation function phi(t) = sum_k w_k exp(-t / tau_k)."""
    w = box_weights(lo, hi)
    t = np.atleast_1d(np.asarray(t, dtype=float))
    return (w[None, :] * np.exp(-t[:, None] / TAUS[None, :])).sum(axis=1)


def relaxation_time(lo: float, hi: float, frac: float = 0.5) -> float:
    """Time at which phi(t) first falls to `frac`."""
    grid = np.logspace(-4, 7, 4000)
    below = np.flatnonzero(relaxation(lo, hi, grid) <= frac)
    return float(grid[below[0]]) if below.size else float("inf")


def strain_time_factor(eps, n_exp: float) -> np.ndarray:
    """a(eps) = (max(|eps|, EPS_FLOOR) / EPS_FLOOR)^(-n); effective tau = a * tau."""
    eps = np.asarray(eps, dtype=float)
    ratio = np.maximum(np.abs(eps), EPS_FLOOR) / EPS_FLOOR
    return np.clip(ratio ** (-n_exp), 1e-3, 1.0)


def decay_table(dt_values: np.ndarray, accel_levels: np.ndarray) -> np.ndarray:
    """Table of 1 - exp(-dt / (a * tau)) for each (dt, a) pair, flattened to
    (len(dt_values) * len(accel_levels), len(TAUS)); row = dt_index * n_levels + a_index."""
    table = 1.0 - np.exp(
        -dt_values[:, None, None] / (TAUS[None, None, :] * accel_levels[None, :, None])
    )
    return table.reshape(-1, TAUS.size)


def quantize_accel(a: np.ndarray, n_levels: int = N_ACCEL_LEVELS):
    """Quantize a(eps) to log-spaced levels spanning its range. Returns (index, levels)."""
    a = np.asarray(a, dtype=float)
    log_levels = np.linspace(np.log(a.min()), np.log(a.max()) + 1e-12, n_levels)
    index = np.clip(np.searchsorted(log_levels, np.log(a)), 0, n_levels - 1)
    return index, np.exp(log_levels)
