"""Generate the SYNTHETIC sample data shipped in this directory.

Nothing here is a measurement. Every number is drawn from the simple
statistical model below with a fixed seed, so running the script again
reproduces the CSV files exactly:

    python examples/generate_sample_data.py

Files written next to this script:

    sensor_network.csv    60 days of hourly raw PM2.5, RH and temperature for
                          six low-cost sensors (long format), with the
                          injected faults listed in INJECTED_FAULTS.
    injected_faults.csv   the fault list, one row per fault interval.
    collocation.csv       sensor S01 next to a simulated reference monitor.
    daily_pollutants.csv  60 daily values of five pollutants for the AQI tool.

Model
-----
City-wide "true" PM2.5 (ug/m3) at hour t:

    true[t] = 28 * diurnal(hour) * weekend(day) * exp(e[t])

``diurnal`` has a morning peak near 08:00, an evening peak near 20:00 and an
afternoon dip; ``weekend`` is 0.9 on Saturday and Sunday; ``e`` is an AR(1)
process (coefficient 0.985) that creates multi-day pollution episodes. Each
sensor site scales the city value by a fixed factor and a small AR(1) term.

Temperature (deg C) follows a daily sine wave plus slow noise; relative
humidity (%) falls as temperature rises, plus slow noise, limited to 20-92 %.

The raw low-cost reading over-reads in humid air (a hygroscopic-growth type
term, the "humidity-dependent sensor bias"):

    raw = 1.6 + 1.12 * true_site * (1 + 0.15 * a^2 / (1 - a)) + noise,
    a = RH / 100,   noise ~ N(0, 1.5 + 0.05 * true_site)

The reference monitor reads ``true_site + N(0, 1)``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20240611
START = "2025-01-01 00:00"
N_DAYS = 60
SENSORS = ("S01", "S02", "S03", "S04", "S05", "S06")
SITE_FACTORS = (1.00, 0.92, 1.08, 0.97, 1.05, 0.95)

# Faults injected into sensor_network.csv. Intervals are inclusive.
# tests/test_anomaly.py checks that the anomaly tool finds every one of them.
#   stuck           the reading freezes at its value at ``start``
#   spike           one-hour spikes: 150 ug/m3 is added to the reading
#   out_of_range    the reading is replaced by ``value`` (ug/m3)
#   network_offset  the reading becomes 1.8 * raw + 20 ug/m3 (a drifted sensor)
# S01 and S06 have no injected fault.
INJECTED_FAULTS: tuple[dict[str, object], ...] = (
    {"sensor_id": "S02", "fault_type": "stuck", "start": "2025-01-15 08:00", "end": "2025-01-15 19:00"},
    {"sensor_id": "S03", "fault_type": "spike", "start": "2025-01-07 03:00", "end": "2025-01-07 03:00"},
    {"sensor_id": "S03", "fault_type": "spike", "start": "2025-01-19 14:00", "end": "2025-01-19 14:00"},
    {"sensor_id": "S03", "fault_type": "spike", "start": "2025-02-01 22:00", "end": "2025-02-01 22:00"},
    {"sensor_id": "S03", "fault_type": "spike", "start": "2025-02-11 09:00", "end": "2025-02-11 09:00"},
    {"sensor_id": "S03", "fault_type": "spike", "start": "2025-02-24 17:00", "end": "2025-02-24 17:00"},
    {"sensor_id": "S04", "fault_type": "out_of_range", "start": "2025-02-03 02:00", "end": "2025-02-03 04:00",
     "value": -5.0},
    {"sensor_id": "S04", "fault_type": "out_of_range", "start": "2025-02-10 14:00", "end": "2025-02-10 15:00",
     "value": 1500.0},
    {"sensor_id": "S05", "fault_type": "network_offset", "start": "2025-02-12 00:00", "end": "2025-02-14 23:00"},
)

SPIKE_HEIGHT = 150.0
OFFSET_GAIN = 1.8
OFFSET_SHIFT = 20.0


def _ar1(rng: np.random.Generator, n: int, coefficient: float, sigma: float) -> np.ndarray:
    """AR(1) series x[t] = coefficient * x[t-1] + N(0, sigma), started at 0."""
    out = np.zeros(n)
    shocks = rng.normal(0.0, sigma, n)
    for t in range(1, n):
        out[t] = coefficient * out[t - 1] + shocks[t]
    return out


def _circular_bump(hour: np.ndarray, centre: float, width: float) -> np.ndarray:
    """Gaussian bump on the 24-hour circle."""
    distance = np.minimum(np.abs(hour - centre), 24.0 - np.abs(hour - centre))
    return np.exp(-((distance / width) ** 2))


def generate() -> dict[str, pd.DataFrame]:
    """Return the four synthetic tables keyed by file name."""
    rng = np.random.default_rng(SEED)
    index = pd.date_range(START, periods=N_DAYS * 24, freq="h")
    n = len(index)
    hour = index.hour.to_numpy(dtype=float)

    diurnal = 1.0 + 0.35 * _circular_bump(hour, 8.0, 2.0) + 0.45 * _circular_bump(hour, 20.0, 2.5) \
        - 0.15 * _circular_bump(hour, 14.0, 3.0)
    weekend = np.where(index.day_of_week >= 5, 0.9, 1.0)
    true_city = 28.0 * diurnal * weekend * np.exp(_ar1(rng, n, 0.985, 0.06))

    temp_city = 18.0 + 6.0 * np.sin(2.0 * np.pi * (hour - 9.0) / 24.0) + _ar1(rng, n, 0.97, 0.5)
    rh_city = np.clip(65.0 - 2.5 * (temp_city - 18.0) + _ar1(rng, n, 0.95, 2.0), 20.0, 92.0)

    frames = []
    reference = None
    for sensor, factor in zip(SENSORS, SITE_FACTORS):
        true_site = true_city * factor * np.exp(_ar1(rng, n, 0.8, 0.03))
        rh = np.clip(rh_city + rng.normal(0.0, 1.0, n), 20.0, 92.0)
        temp = temp_city + rng.normal(0.0, 0.3, n)
        a = rh / 100.0
        raw = 1.6 + 1.12 * true_site * (1.0 + 0.15 * a**2 / (1.0 - a)) \
            + rng.normal(0.0, 1.5 + 0.05 * true_site)
        frame = pd.DataFrame(
            {
                "timestamp": index,
                "sensor_id": sensor,
                "pm25_raw": np.clip(raw, 0.0, None).round(1),
                "rh": rh.round(1),
                "temp_c": temp.round(1),
            }
        )
        if sensor == "S01":
            reference = np.clip(true_site + rng.normal(0.0, 1.0, n), 0.0, None).round(1)
        frames.append(frame)
    network = pd.concat(frames, ignore_index=True)

    for fault in INJECTED_FAULTS:
        rows = (
            (network["sensor_id"] == fault["sensor_id"])
            & (network["timestamp"] >= pd.Timestamp(str(fault["start"])))
            & (network["timestamp"] <= pd.Timestamp(str(fault["end"])))
        )
        current = network.loc[rows, "pm25_raw"]
        if fault["fault_type"] == "stuck":
            network.loc[rows, "pm25_raw"] = current.iloc[0]
        elif fault["fault_type"] == "spike":
            network.loc[rows, "pm25_raw"] = (current + SPIKE_HEIGHT).round(1)
        elif fault["fault_type"] == "out_of_range":
            network.loc[rows, "pm25_raw"] = float(fault["value"])  # type: ignore[arg-type]
        else:
            network.loc[rows, "pm25_raw"] = (OFFSET_GAIN * current + OFFSET_SHIFT).round(1)

    s01 = network[network["sensor_id"] == "S01"].reset_index(drop=True)
    collocation = pd.DataFrame(
        {
            "timestamp": index,
            "pm25_raw": s01["pm25_raw"],
            "pm25_ref": reference,
            "rh": s01["rh"],
            "temp_c": s01["temp_c"],
        }
    )

    pm25_daily = collocation.set_index("timestamp")["pm25_ref"].resample("D").mean().round(1)
    days = len(pm25_daily)
    daily = pd.DataFrame(
        {
            "date": pm25_daily.index.strftime("%Y-%m-%d"),
            "pm25": pm25_daily.to_numpy(),
            "pm10": np.clip(1.8 * pm25_daily.to_numpy() + rng.normal(0.0, 8.0, days), 5.0, None).round(0),
            "o3": np.clip(rng.normal(0.045, 0.015, days), 0.005, None).round(3),
            "co": np.clip(0.4 + 0.02 * pm25_daily.to_numpy() + rng.normal(0.0, 0.2, days), 0.1, None).round(1),
            "no2": np.clip(15.0 + 0.6 * pm25_daily.to_numpy() + rng.normal(0.0, 8.0, days), 2.0, None).round(0),
        }
    )

    faults = pd.DataFrame(INJECTED_FAULTS)[["sensor_id", "fault_type", "start", "end", "value"]]
    return {
        "sensor_network.csv": network,
        "injected_faults.csv": faults,
        "collocation.csv": collocation,
        "daily_pollutants.csv": daily,
    }


def main() -> None:
    """Write the synthetic tables next to this script."""
    folder = Path(__file__).resolve().parent
    for name, table in generate().items():
        table.to_csv(folder / name, index=False)
        print(f"wrote {name}: {len(table)} rows (synthetic)")


if __name__ == "__main__":
    main()
