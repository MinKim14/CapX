"""Acquisition chain: ADC code <-> sensor resistance <-> strain.

    R   = R_ref * a / (a_FS - a)        divider inverse
    eps = (R / R0 - 1) / GF             strain, linear gauge factor (default, GF = 1.3)
    eps = ln(R / R0) / G                 legacy scaled strain used in v1 (G = 2.3)
    y   = ln(R / R0)                     log-resistance, the operator's working variable

R0 is the 1st percentile of R over the whole record of a channel.
With the operator's memory terms at zero, decode followed by re-encode returns
the original integer codes exactly (asserted in `assert_roundtrip_exact`).
"""

from __future__ import annotations

import numpy as np

R_REF_OHM = 50.0      # divider reference resistor
ADC_FS = 1023         # 10-bit full scale
GAUGE_FACTOR_LINEAR = 1.3   # FLSF linear gauge factor: R/R0 = 2.3 at 100% strain
GAUGE_FACTOR = 2.3          # legacy v1 scaling constant for eps = ln(R/R0)/G (not a gauge factor)


def adc_to_resistance(code, r_ref: float = R_REF_OHM, adc_fs: int = ADC_FS):
    """ADC code -> resistance (ohm)."""
    code = np.asarray(code, dtype=float)
    return r_ref * code / np.maximum(adc_fs - code, 1e-9)


def resistance_to_adc(resistance, r_ref: float = R_REF_OHM, adc_fs: int = ADC_FS):
    """Resistance (ohm) -> integer ADC code, rounded and clipped to range."""
    resistance = np.asarray(resistance, dtype=float)
    return np.clip(np.round(adc_fs * resistance / (resistance + r_ref)), 0, adc_fs)


def reference_resistance(code, percentile: float = 1.0):
    """R0: low percentile of resistance over the record."""
    return float(np.percentile(adc_to_resistance(code), percentile))


def strain_from_adc(code, r0: float, gauge_factor: float = GAUGE_FACTOR):
    """ADC code -> strain."""
    return np.log(adc_to_resistance(code) / r0) / gauge_factor


def log_resistance_from_adc(code, r0: float):
    """ADC code -> y = ln(R/R0)."""
    return np.log(adc_to_resistance(code) / r0)


def strain_linear_from_adc(code, r0: float, gauge_factor: float = GAUGE_FACTOR_LINEAR):
    """ADC code -> strain with the linear gauge factor, eps = (R/R0 - 1)/GF."""
    return (adc_to_resistance(code) / r0 - 1.0) / gauge_factor


def adc_from_log_resistance(y, r0: float, **kw):
    """y = ln(R/R0) -> integer ADC code."""
    return resistance_to_adc(r0 * np.exp(np.asarray(y, dtype=float)), **kw)


def assert_roundtrip_exact(code, gauge_factor: float = GAUGE_FACTOR) -> None:
    """Raise unless decode -> encode reproduces the codes with 0 LSB error."""
    code = np.asarray(code, dtype=float)
    r0 = reference_resistance(code)
    eps = strain_from_adc(code, r0, gauge_factor)
    back = adc_from_log_resistance(gauge_factor * eps, r0)
    worst = float(np.max(np.abs(back - code)))
    if worst != 0.0:
        raise AssertionError(f"round trip not bit-exact: {worst} LSB")
