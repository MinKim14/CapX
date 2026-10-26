"""Synthetic history-dependence operator for strain-sensor recordings.

    from histop import OperatorParams, application_params, encoding, forward, sampling_index

    p   = application_params(OperatorParams.from_csv("params/params_cnt_v1.csv"),
                             encoding.GAUGE_FACTOR)
    r0  = encoding.reference_resistance(code)
    eps = encoding.strain_from_adc(code, r0)
    dt_index, dt_values = sampling_index(t)
    y   = forward(eps, dt_index, dt_values, p.scaled(dose=1.0))
    out = encoding.adc_from_log_resistance(y, r0)
"""

from . import encoding, kernels
from .kernels import TAUS, box_weights, relaxation, relaxation_time, strain_time_factor
from .operator import (
    HAVE_NUMBA,
    OperatorParams,
    application_params,
    forward,
    sampling_index,
)

__all__ = [
    "encoding", "kernels", "TAUS", "box_weights", "relaxation", "relaxation_time",
    "strain_time_factor", "OperatorParams", "application_params", "forward",
    "sampling_index", "HAVE_NUMBA",
]

__version__ = "1.0.0"
