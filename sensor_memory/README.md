# sensor_memory — the synthetic-distortion experiment

Supporting code for Fig. 4d-f of the paper. A history-dependence operator is
calibrated on a CNT strain sensor and applied to FLSF recordings at the level of
sensor resistance, so that overshoot, recovery deficit and drift can be added to
the *same* recording and compared at matched magnitude. Includes the condition
generator, the accuracy data behind the figure, and a browser simulator.

This directory is independent of the recognition pipeline in `capx/`: it produces
distorted recordings, which are then fed to the unmodified training pipeline.
Run its commands from inside this directory.

```
histop/                 operator (Python)
  encoding.py           ADC code <-> resistance <-> strain, bit-exact round trip
  kernels.py            40-state tracker grid, band weights, strain-time coupling
  operator.py           parameters, state recursion, forward pass
params/params_cnt_v1.csv   calibrated parameters (CNT device)
scripts/
  make_conditions.py    generate the condition sweep from a recording pair
  verify.py             operator self-checks; audit of a generated sweep
data/
  cnt_calibration_record.npz   CNT tensile record used for calibration
  accuracy_*.csv        per-epoch held-out accuracy, by condition
  manifest_*.csv        condition name, axis, nRMSE
simulator/
  bench.html            self-contained page; runs the operator in the browser
  build.py              assembles bench.html from src/
  src/make_payload.py   builds the embedded data from a recording pair
```

## Install

Covered by the repository's top-level `requirements.txt`. This directory needs NumPy
alone; `numba` is optional and gives a ~100x faster forward pass with identical results.
To install only what this directory needs:

```bash
pip install -r requirements.txt
```

Python >= 3.9. No part of this directory requires PyTorch.

## Use

```python
from histop import OperatorParams, application_params, encoding, forward, sampling_index

p = application_params(OperatorParams.from_csv("params/params_cnt_v1.csv"),
                       encoding.GAUGE_FACTOR)
r0 = encoding.reference_resistance(code)
eps = encoding.strain_from_adc(code, r0)
dt_index, dt_values = sampling_index(t)
y = forward(eps, dt_index, dt_values, p.scaled(dose=1.0))
distorted_code = encoding.adc_from_log_resistance(y, r0)
```

`p.scaled(dose, loading=, unloading=)` sets the dose and switches term groups
off; `p.shifted(decades)` moves all bands in log time.

```bash
python scripts/verify.py                                  # self-checks
python scripts/make_conditions.py REF.csv TASK.csv OUT --ladder
python scripts/verify.py OUT                              # audit the sweep
python simulator/build.py                                 # rebuild bench.html
```

## Operator

Acts in y = ln(R/R0). One bank of 40 first-order states, tau = 1 ms to 10^5.5 s,
read through three rectified bands:

```
y = y_inst + A1 * max(y_inst - u_fast, 0)      overshoot, 1.4 ms - 17 s
           + A2 * max(y_inst - u_slow, 0)      overshoot, 17 s - 88 h
           + kap * max(u_rec - y_inst, 0)      recovery deficit, 23 ms - 16 min
```

| parameter | value | note |
|---|---|---|
| A1, A2 | 2.66, 1.23 | overshoot amplitudes |
| kap | 4.88 | recovery-deficit amplitude |
| n | 0.70 | strain-time coupling, fixed |
| g1, g2 | 2.06, 1.58 | CNT gains; replaced by the FLSF gauge factor (2.3, 0) on application |
| c, c1 | 0.020, 0.272 | calibration-record offsets; zero on application |

Fitted to one CNT device, 7.9 h at 70 Hz. Held out: nine windows, mean R^2 0.63.
Band lower edges lie below the sampling interval and were fixed; the slow band's
upper edge sits at the grid limit.

## Conditions and magnitude

Distortion magnitude is nRMSE against the clean recording, per channel,
normalized by the channel's 1st-99th percentile range over the task session.
Dose 0 reproduces the input codes exactly. Each condition is the original
recording with only the two sensor columns replaced.

Drift and white noise are history-free controls, not operator terms. Overshoot
and recovery ladders are rescaled to the dose-axis magnitudes (factors 1.35 and
1.61 at dose 1).

## Accuracy data

`data/accuracy_points.csv`: the plotted points (mean, s.d., s.e.m. over the last
20 of 100 epochs of one run). Full hysteresis and drift were trained in batch 1
(undistorted baseline 75.5 %); overshoot and recovery ladders in batch 2
(74.6 %). Repeat runs on identical data differed by up to 2.8 percentage points.

## Data

The full glove recordings are not included; see the repository README for how to
obtain them. Two excerpts are available:

- `data/cnt_calibration_record.npz` — the 7.9 h CNT tensile record the operator
  parameters were fitted to.
- `simulator/bench.html` embeds one FLSF reference/task recording pair as int16
  ADC codes (two sensor channels and gesture labels only, no hand landmarks and no
  video), so the operator can be explored in a browser with no install.
