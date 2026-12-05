# aqsentinel

A small Python toolkit for working with data from low-cost urban air-quality
sensor networks. It contains four tools, each usable as a Python function and
as a command-line subcommand:

| Tool | What it does |
|------|--------------|
| `aqi` | US EPA Air Quality Index from pollutant concentrations (single sample or CSV batch) |
| `calibrate` | Field calibration of a low-cost PM2.5 sensor against a collocated reference monitor |
| `anomaly` | Data quality flags: out-of-range, stuck, spike and network-outlier checks |
| `forecast` | 1 to 24 hour ahead PM2.5 forecast with walk-forward validation against persistence |

It is research and educational software. Please read the
[Limitations](#limitations) section before using it for anything else.

## Install

Python 3.10 or newer, with numpy, pandas, scikit-learn and joblib.

```
pip install -e .
```

This installs the `aqsentinel` command (and the shortcuts `aqsentinel-aqi`,
`aqsentinel-calibrate`, `aqsentinel-anomaly`, `aqsentinel-forecast`). Without
installing, run the same commands from the repository root as
`python -m aqsentinel.cli <tool> ...`, which is the form used below.

Run the tests (standard-library `unittest`, no extra packages):

```
python -m unittest discover -s tests -v
```

## Sample data (synthetic)

All files in `examples/` are **synthetic**. They are produced by
`examples/generate_sample_data.py` from a simple statistical model with a
fixed random seed and contain no measurements. They exist to make the tools
runnable and testable; results obtained on them say nothing about real
sensors, real cities or real model performance.

| File | Content |
|------|---------|
| `sensor_network.csv` | 60 days of hourly raw PM2.5, relative humidity and temperature for six simulated sensors (8640 rows), with deliberately injected faults |
| `injected_faults.csv` | List of the injected faults (sensor, type, start, end) |
| `collocation.csv` | Simulated sensor S01 next to a simulated reference monitor (1440 rows) |
| `daily_pollutants.csv` | 60 simulated daily values of PM2.5, PM10, O3, CO, NO2 |
| `generate_sample_data.py` | The generator; documents the model and the faults |
| `run_demo.py` | Runs all four tools on the files above |

```
python examples/generate_sample_data.py   # rewrites the CSV files identically
python examples/run_demo.py               # runs every tool
```

## Tools

The outputs shown below were copied from runs of these commands on the
synthetic sample data (Windows, Python 3.12, numpy 2.5, pandas 3.1,
scikit-learn 1.9). Tree-based models can give slightly different numbers
with other library versions. The commands write to a directory named `out`,
which must exist (`mkdir out`); any other path works.

### 1. aqi

```
python -m aqsentinel.cli aqi --pm25 40.2 --no2 45
```

```
{
  "aqi": 113,
  "category": "Unhealthy for Sensitive Groups",
  "dominant_pollutant": "pm25",
  "beyond_table": false,
  "sub_indices": {
    "pm25": {
      "concentration": 40.2,
      "truncated": 40.2,
      "unit": "ug/m3",
      "averaging": "24-hour",
      "index": 113,
      "category": "Unhealthy for Sensitive Groups",
      "beyond_table": false
    },
    "no2": {
      "concentration": 45.0,
      "truncated": 45.0,
      "unit": "ppb",
      "averaging": "1-hour",
      "index": 42,
      "category": "Good",
      "beyond_table": false
    }
  }
}
```

Batch mode reads a CSV (or a `.json` file with a list of records) that has
any of the columns `pm25`, `pm10`, `o3`, `co`, `no2`:

```
python -m aqsentinel.cli aqi --input examples/daily_pollutants.csv --output out/daily_aqi.csv
```

First lines of `out/daily_aqi.csv`:

```
date,pm25,pm10,o3,co,no2,aqi_pm25,aqi_pm10,aqi_o3,aqi_co,aqi_no2,aqi,category,dominant_pollutant,beyond_table
2025-01-01,24.2,46.0,0.038,1.1,35.0,79,43,35,13,33,79,Moderate,pm25,False
2025-01-02,21.1,35.0,0.05,0.7,32.0,73,32,46,8,30,73,Moderate,pm25,False
2025-01-03,15.8,34.0,0.059,0.6,30.0,63,31,64,7,28,64,Moderate,o3,False
```

Python:

```python
from aqsentinel import compute_aqi
result = compute_aqi({"pm25": 40.2, "no2": 45})
print(result.aqi, result.category, result.dominant_pollutant)
```

### 2. calibrate

Compare the three model types on the last 30 % of the collocation record:

```
python -m aqsentinel.cli calibrate compare --input examples/collocation.csv
```

```
       model     r2   rmse    mae   bias   n
uncalibrated -0.778 16.056 13.465 13.452 432
      linear  0.733  6.227  4.756  0.314 432
         mlr  0.891  3.975  3.085  0.063 432
          rf  0.937  3.030  2.322  0.359 432
```

RMSE, MAE and bias are in ug/m3. These numbers describe the synthetic data,
in which the humidity effect was built in by the generator; they are not a
statement about any real sensor.

Fit one model, save it, and apply it to other raw data:

```
python -m aqsentinel.cli calibrate fit --input examples/collocation.csv --model mlr --model-out out/mlr.joblib --report out/report.json
python -m aqsentinel.cli calibrate apply --input examples/sensor_network.csv --model out/mlr.joblib --output out/calibrated.csv
```

`fit` prints (and writes to `--report`) a JSON report with the coefficients,
the split (here 1008 training and 432 test hours, test period starting
2025-02-12T00:00:00) and the test metrics before and after calibration.
`apply` printed `wrote 8640 rows to out/calibrated.csv (mlr model, column
pm25_calibrated)`; first lines of the file:

```
timestamp,sensor_id,pm25_raw,rh,temp_c,pm25_calibrated
2025-01-01 00:00:00,S01,43.7,76.9,14.2,25.782453752656682
2025-01-01 01:00:00,S01,48.4,79.0,12.2,27.996520871844528
```

(The example applies the model fitted on sensor S01 to all six simulated
sensors, including the rows with injected faults, purely to show the
mechanics. With real sensors, unit-to-unit differences matter and faulty
records should be removed first.)

Python:

```python
import pandas as pd
from aqsentinel import fit_calibration, save_model, load_model, apply_calibration

result = fit_calibration(pd.read_csv("examples/collocation.csv"), "mlr")
print(result.metrics_before, result.metrics_after)
save_model(result.model, "mlr.joblib")
calibrated = apply_calibration(load_model("mlr.joblib"), pd.read_csv("examples/sensor_network.csv"))
```

Model files are joblib pickles. Loading a pickle can execute code, so only
load model files you created yourself or fully trust.

### 3. anomaly

```
python -m aqsentinel.cli anomaly --input examples/sensor_network.csv --flags-out out/flags.csv --summary-out out/summary.csv
```

```
sensor_id  n_records  n_missing  n_range  n_stuck  n_spike  n_network  n_flagged  pct_flagged
      S01       1440          0        0        0        1          0          1        0.070
      S02       1440          0        0       12        1          7         13        0.900
      S03       1440          0        0        0        7          0          7        0.490
      S04       1440          0        5        0        2          0          7        0.490
      S05       1440          0        0        0        1         72         73        5.070
      S06       1440          0        0        0        2          0          2        0.140
```

`out/flags.csv` has one row per record with the columns `timestamp,
sensor_id, pm25_raw, flag_range, flag_stuck, flag_spike, flag_network,
flag_any`.

How this compares with the faults that the generator injected (S02: 12 h
stuck; S03: five one-hour spikes; S04: five out-of-range hours; S05: a 72 h
gain/offset fault; S01 and S06: none): every injected fault hour is flagged
by the matching check, and the range, stuck and network checks flag nothing
outside the injected intervals (the 7 network flags on S02 fall inside its
stuck interval). The spike check additionally flags 9 hours that are not
injected faults (1 on S01, 1 on S02, 2 on S03, 2 on S04, 1 on S05, 2 on
S06): with the default threshold it also reacts to some of the sharper
natural-looking variations in the simulated series. Thresholds can be
changed with options such as `--spike-threshold`, `--stuck-min-run`,
`--network-min-duration` (see `anomaly --help`), and a JSON file mapping each
sensor to its neighbours can be given with `--neighbours`.

Python:

```python
import pandas as pd
from aqsentinel import run_qa, QAConfig

flags, summary = run_qa(pd.read_csv("examples/sensor_network.csv"), config=QAConfig(spike_threshold=8.0))
```

### 4. forecast

```
python -m aqsentinel.cli forecast validate --input examples/collocation.csv --value-col pm25_ref --horizons 1,6,24 --output out/validation.csv
```

```
 horizon_h  n_folds  n_test  mae_model  rmse_model  mae_persistence  rmse_persistence  skill_mae  skill_rmse  beats_persistence
         1        5     720      2.947       4.683            3.229             4.141      0.087      -0.131              False
         6        5     720      5.646       7.639            9.386            11.803      0.398       0.353               True
        24        5     720      8.468      10.906            9.005            11.515      0.060       0.053               True
```

Errors are in ug/m3. In this run the model is **worse than persistence at
the 1-hour horizon by RMSE** (skill -0.131) although its MAE is lower, is
better at 6 hours, and is only marginally better at 24 hours. The series is
synthetic, with a regular diurnal cycle built in, so even the positive
skills should not be read as expected performance on real data.

Fit on the whole series and forecast ahead from its last hour:

```
python -m aqsentinel.cli forecast predict --input examples/collocation.csv --value-col pm25_ref --horizons 1,6,24 --output out/ahead.json
```

```
 horizon_h           issued_at         target_time  forecast  persistence
         1 2025-03-01 23:00:00 2025-03-02 00:00:00    32.283       35.600
         6 2025-03-01 23:00:00 2025-03-02 05:00:00    34.680       35.600
        24 2025-03-01 23:00:00 2025-03-02 23:00:00    38.991       35.600
```

Python:

```python
import pandas as pd
from aqsentinel import walk_forward_validate, fit_forecaster

series = pd.read_csv("examples/collocation.csv", parse_dates=["timestamp"]).set_index("timestamp")["pm25_ref"]
print(walk_forward_validate(series, horizons=(1, 6, 24), n_splits=5).summary)
print(fit_forecaster(series, horizons=(1, 6, 24)).predict(series))
```

## Method background

### AQI

For a concentration `C` inside the breakpoint interval `[C_lo, C_hi]`, whose
index interval is `[I_lo, I_hi]`:

```
I = (I_hi - I_lo) / (C_hi - C_lo) * (C - C_lo) + I_lo
```

`C` is truncated (not rounded) to the pollutant's reporting resolution before
the calculation and `I` is rounded to the nearest integer. The overall AQI is
the largest sub-index, and the pollutant that gives it is the dominant
pollutant. Breakpoints used by the code (`aqsentinel/aqi.py`, `BREAKPOINTS`):

| AQI | Category | PM2.5 24-h ug/m3 | PM10 24-h ug/m3 | O3 8-h ppm | CO 8-h ppm | NO2 1-h ppb |
|-----|----------|------------------|-----------------|------------|------------|-------------|
| 0-50 | Good | 0.0-9.0 | 0-54 | 0.000-0.054 | 0.0-4.4 | 0-53 |
| 51-100 | Moderate | 9.1-35.4 | 55-154 | 0.055-0.070 | 4.5-9.4 | 54-100 |
| 101-150 | Unhealthy for Sensitive Groups | 35.5-55.4 | 155-254 | 0.071-0.085 | 9.5-12.4 | 101-360 |
| 151-200 | Unhealthy | 55.5-125.4 | 255-354 | 0.086-0.105 | 12.5-15.4 | 361-649 |
| 201-300 | Very Unhealthy | 125.5-225.4 | 355-424 | 0.106-0.200 | 15.5-30.4 | 650-1249 |
| 301-500 | Hazardous | 225.5-325.4 | 425-604 | not defined | 30.5-50.4 | 1250-2049 |
| truncation | | 0.1 | 1 | 0.001 | 0.1 | 1 |

The PM2.5 row is the 2024 revision. Verify the table against the current US
EPA Technical Assistance Document for the Reporting of Daily Air Quality
before any official use.

Implementation choices that go beyond the equation:

- The tool does not compute averages. You must supply concentrations that
  already have the averaging period and unit shown above. Feeding hourly
  PM2.5 into the 24-hour breakpoints gives a number that is not an AQI.
- Concentrations above the highest tabulated breakpoint are extrapolated
  along the last segment and marked `beyond_table = true`. This includes
  8-hour O3 above 0.200 ppm, for which the 8-hour table defines no index.
  Such values are not officially defined AQI values.
- 1-hour O3, SO2 and the NowCast are not implemented.
- Ties for the dominant pollutant are resolved in the order PM2.5, PM10, O3,
  CO, NO2.

### Calibration

Models map the raw reading to the reference concentration `y` (ug/m3), with
`RH` in percent and `T` in degrees Celsius:

```
linear:  y = b0 + b1 * raw
mlr:     y = b0 + b1 * raw + b2 * RH + b3 * T
rf:      y = RandomForest(raw, RH, T)      (200 trees, at least 5 samples per leaf)
```

The record is sorted by time; the first 70 % (default) is used for fitting
and the last 30 % for testing, without shuffling. The saved model is the one
fitted on the training part. Metrics on the test part, for reference `y` and
prediction `p`:

```
R2   = 1 - sum((y - p)^2) / sum((y - mean(y))^2)
RMSE = sqrt(mean((p - y)^2))
MAE  = mean(|p - y|)
bias = mean(p - y)
```

R2 is the coefficient of determination, not a squared correlation, so it can
be negative (as for the uncalibrated row above). "Before" metrics compare the
raw reading with the reference on the same test rows. Rows with a missing
input or reference are dropped. Predictions are not clipped at zero.

### Anomaly flags

Applied per sensor to the series `x_t`; windows and durations are counted in
records (hours for hourly data). Defaults are in `QAConfig`.

- **Range**: `x_t < valid_min` or `x_t > valid_max` (defaults 0 and 1000).
- **Stuck**: `x_t` is in a run of at least `stuck_min_run` (4) consecutive
  records, each differing from the previous by at most `stuck_tolerance` (0).
- **Spike**: robust z-score in a centred window of `spike_window` (13)
  records,

  ```
  m_t   = median(window)
  MAD_t = median(|window - m_t|)
  z_t   = 0.6745 * (x_t - m_t) / max(MAD_t, spike_min_mad)
  ```

  flagged when `|z_t| > spike_threshold` (6). `spike_min_mad` (1.0) prevents
  division by a near-zero spread.
- **Network outlier**: with `n_t` the median of the neighbouring sensors at
  the same time, the record exceeds the tolerance when

  ```
  |x_t - n_t| > max(network_abs_threshold, network_rel_threshold * n_t)
  ```

  (defaults 15 and 0.5) and is flagged when it is part of at least
  `network_min_duration` (6) consecutive exceeding records. By default the
  neighbours of a sensor are all other sensors in the file; at least
  `network_min_neighbours` (2) must have valid data.

Out-of-range records are excluded from the spike statistics and from the
neighbour median. Missing values are never flagged. The checks only flag;
they do not remove or correct data.

### Forecast

One gradient-boosting model (scikit-learn `HistGradientBoostingRegressor`)
per horizon `h` (direct strategy). For a forecast issued at hour `t` for hour
`t + h`, the inputs use observations up to `t` only:

```
lag_k            y[t-k], k = 0, 1, 2, 3, 6, 12, 24
target_minus_24  y[t+h-24]
roll_mean_w      mean of the last w hours, w = 3, 6, 24
roll_std_24      standard deviation of the last 24 hours
hour_sin, hour_cos, dayofweek, is_weekend    calendar of the target hour
```

Baseline: persistence, `p[t+h] = y[t]`.

Walk-forward validation: the last `n_splits * test_size` hours are cut into
consecutive test blocks. For each block the model is trained only on samples
whose target hour lies before the block (expanding window) and then forecasts
the block. Errors `e = forecast - observed` are pooled over the blocks:

```
MAE  = mean(|e|)            RMSE = sqrt(mean(e^2))
skill_mae  = 1 - MAE_model  / MAE_persistence
skill_rmse = 1 - RMSE_model / RMSE_persistence
```

Skill 0 means no gain over persistence and negative skill means worse than
persistence. `beats_persistence` is true when `rmse_model <
rmse_persistence`. The table is printed as computed, including the horizons
where the model loses.

## Limitations

- This is a research and educational tool. It is **not** an official AQI
  reporting system and **not** a regulatory-grade monitoring or data
  validation method. Do not use its output for public health advisories,
  compliance or regulatory reporting.
- The software has only been exercised on the synthetic sample data and the
  unit tests in this repository. It has not been validated against field
  measurements or against official AQI calculators.
- The AQI breakpoint table is hard-coded and must be checked against the
  current EPA document by the user. Averaging (24-hour, 8-hour, NowCast) is
  the user's responsibility. Values marked `beyond_table` are extrapolations.
- Calibration models are empirical. They hold only for the sensor type,
  location, season, concentration range and humidity range of the collocation
  data; the linear models can return negative concentrations and the random
  forest cannot extrapolate beyond the range it was trained on. The additive
  humidity term of the `mlr` model is a simplification of a hygroscopic
  effect that is not additive. A single hold-out period gives one estimate of
  performance, with no uncertainty attached.
- The anomaly checks are simple rules with fixed thresholds. They produce
  false positives (see the spike counts above) and can miss faults, for
  example slow drift below the network threshold, faults that affect most
  sensors at once, or real local pollution events, which look the same as a
  network outlier. The network check ignores distance and wind; "neighbours"
  are whatever the user lists. Flags need human review.
- The forecast uses only the past of a single PM2.5 series. It has no
  meteorology, emissions or transport information, gives no uncertainty
  estimate, and may not beat persistence (it does not at 1 hour in the
  example above). Hyper-parameters are fixed and were not tuned.
- Timestamps are used as given; there is no time-zone handling.

## Related publication

A. Siddiki, M. Al-Arafat, I. Arif, M. R. Islam (2024). "PRISMA Guided Review
of AI Driven Automated Control Systems for Real Time Air Quality Monitoring
in Smart Cities."

This software is an independent open toolkit motivated by the themes of that
review (sensor calibration, data quality control and short-term prediction
for real-time air-quality monitoring). It is not software described in the
paper, and the paper does not report results obtained with it.

## License

MIT License. Copyright (c) 2026 Md. Rashedul Islam. See `LICENSE`.
