"""Quality-assurance flags for a network of low-cost sensors.

Four independent checks are applied to each sensor's series ``x_t``:

Range
    ``x_t < valid_min`` or ``x_t > valid_max``.

Stuck (flat line)
    ``x_t`` belongs to a run of at least ``stuck_min_run`` consecutive
    records in which each record differs from the previous one by no more
    than ``stuck_tolerance``.

Spike
    Robust z-score against a centred rolling window of ``spike_window``
    records:

        m_t   = median(window)
        MAD_t = median(|window - m_t|)
        z_t   = 0.6745 * (x_t - m_t) / max(MAD_t, spike_min_mad)

    flagged when ``|z_t| > spike_threshold``. 0.6745 scales the MAD so that
    ``z`` is comparable to a standard score for normally distributed data.

Network outlier
    With ``n_t`` the median of the neighbouring sensors at the same time,
    a record exceeds the tolerance when

        |x_t - n_t| > max(network_abs_threshold, network_rel_threshold * n_t)

    and is flagged when it belongs to a run of at least
    ``network_min_duration`` consecutive exceeding records.

Thresholds carry the unit of the measurement (ug/m3 for PM2.5). Durations and
windows are counted in records, so for hourly data they are hours. Records
flagged by the range check are excluded from the spike statistics and from
the neighbour median. Missing values are never flagged.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

FLAG_COLUMNS: tuple[str, ...] = ("flag_range", "flag_stuck", "flag_spike", "flag_network")


@dataclass(frozen=True)
class QAConfig:
    """Thresholds of the QA checks (defaults intended for hourly PM2.5, ug/m3).

    Attributes:
        valid_min, valid_max: accepted measurement range.
        stuck_min_run: minimum number of consecutive unchanged records.
        stuck_tolerance: largest record-to-record change still "unchanged".
        spike_window: centred rolling window length in records (odd, >= 3).
        spike_threshold: robust z-score above which a record is a spike.
        spike_min_mad: lower bound of the MAD, which prevents division by a
            near-zero spread in very quiet periods.
        network_rel_threshold: tolerated deviation as a fraction of the
            neighbour median.
        network_abs_threshold: tolerated absolute deviation.
        network_min_duration: minimum number of consecutive exceeding records.
        network_min_neighbours: neighbours with valid data required to
            evaluate a record.
    """

    valid_min: float = 0.0
    valid_max: float = 1000.0
    stuck_min_run: int = 4
    stuck_tolerance: float = 0.0
    spike_window: int = 13
    spike_threshold: float = 6.0
    spike_min_mad: float = 1.0
    network_rel_threshold: float = 0.5
    network_abs_threshold: float = 15.0
    network_min_duration: int = 6
    network_min_neighbours: int = 2

    def __post_init__(self) -> None:
        if self.valid_min >= self.valid_max:
            raise ValueError("valid_min must be smaller than valid_max")
        if self.stuck_min_run < 2:
            raise ValueError("stuck_min_run must be at least 2")
        if self.stuck_tolerance < 0:
            raise ValueError("stuck_tolerance must be non-negative")
        if self.spike_window < 3 or self.spike_window % 2 == 0:
            raise ValueError("spike_window must be an odd number of at least 3")
        if self.spike_threshold <= 0 or self.spike_min_mad <= 0:
            raise ValueError("spike_threshold and spike_min_mad must be positive")
        if self.network_rel_threshold < 0 or self.network_abs_threshold < 0:
            raise ValueError("network thresholds must be non-negative")
        if self.network_min_duration < 1 or self.network_min_neighbours < 1:
            raise ValueError("network_min_duration and network_min_neighbours must be at least 1")


def _as_float(values: Sequence[float]) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError("values must be one-dimensional")
    return array


def _long_runs(condition: np.ndarray, min_length: int) -> np.ndarray:
    """Mark the True elements that belong to a run of at least ``min_length``."""
    condition = np.asarray(condition, dtype=bool)
    if condition.size == 0:
        return condition.copy()
    run_id = np.concatenate(([0], np.cumsum(condition[1:] != condition[:-1])))
    run_length = np.bincount(run_id)[run_id]
    return condition & (run_length >= min_length)


def flag_out_of_range(values: Sequence[float], valid_min: float = 0.0, valid_max: float = 1000.0) -> np.ndarray:
    """Flag values outside ``[valid_min, valid_max]``. NaN is not flagged."""
    x = _as_float(values)
    with np.errstate(invalid="ignore"):
        return (x < valid_min) | (x > valid_max)


def flag_stuck(values: Sequence[float], min_run: int = 4, tolerance: float = 0.0) -> np.ndarray:
    """Flag runs of at least ``min_run`` consecutive unchanged values.

    Two neighbouring records are "unchanged" when they differ by no more than
    ``tolerance``. Every record of a qualifying run is flagged, including the
    first. A missing value ends a run.
    """
    if min_run < 2:
        raise ValueError("min_run must be at least 2")
    x = _as_float(values)
    if x.size == 0:
        return np.zeros(0, dtype=bool)
    with np.errstate(invalid="ignore"):
        same_as_previous = np.abs(np.diff(x)) <= tolerance
    run_id = np.concatenate(([0], np.cumsum(~same_as_previous)))
    run_length = np.bincount(run_id)[run_id]
    return (run_length >= min_run) & np.isfinite(x)


def robust_zscore(values: Sequence[float], window: int = 13, min_mad: float = 1.0) -> np.ndarray:
    """Rolling robust z-score ``0.6745 * (x - median) / max(MAD, min_mad)``.

    The median and the MAD are taken over a centred window of ``window``
    records (shorter at the ends of the series). The score is NaN where the
    value is missing or fewer than ``window // 2 + 1`` values of the window
    are available.
    """
    if window < 3 or window % 2 == 0:
        raise ValueError("window must be an odd number of at least 3")
    if min_mad <= 0:
        raise ValueError("min_mad must be positive")
    x = _as_float(values)
    if x.size == 0:
        return np.zeros(0)
    half = window // 2
    padded = np.concatenate((np.full(half, np.nan), x, np.full(half, np.nan)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, window)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        median = np.nanmedian(windows, axis=1)
        mad = np.nanmedian(np.abs(windows - median[:, None]), axis=1)
    enough = np.isfinite(windows).sum(axis=1) >= half + 1
    z = 0.6745 * (x - median) / np.maximum(mad, min_mad)
    z[~enough] = np.nan
    return z


def flag_spikes(
    values: Sequence[float], window: int = 13, threshold: float = 6.0, min_mad: float = 1.0
) -> np.ndarray:
    """Flag records whose absolute robust z-score exceeds ``threshold``."""
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    z = robust_zscore(values, window, min_mad)
    with np.errstate(invalid="ignore"):
        return np.abs(z) > threshold


def flag_network_outliers(
    wide: pd.DataFrame,
    neighbours: Mapping[str, Sequence[str]] | None = None,
    rel_threshold: float = 0.5,
    abs_threshold: float = 15.0,
    min_duration: int = 6,
    min_neighbours: int = 2,
) -> pd.DataFrame:
    """Flag sensors that deviate from their neighbours for a sustained period.

    Args:
        wide: table with one row per time step (in time order) and one column
            per sensor.
        neighbours: sensor -> list of neighbouring sensors. Sensors without
            an entry, or all sensors if ``None``, use every other sensor.
        rel_threshold: tolerated deviation as a fraction of the neighbour
            median.
        abs_threshold: tolerated absolute deviation (measurement unit).
        min_duration: minimum number of consecutive exceeding records.
        min_neighbours: neighbours with valid data required at a time step.

    Returns:
        Boolean table with the shape, index and columns of ``wide``.

    Raises:
        ValueError: if the neighbour mapping names an unknown sensor or lists
            a sensor as its own neighbour.
    """
    sensors = list(wide.columns)
    mapping = dict(neighbours or {})
    unknown = sorted(
        {str(s) for s in mapping if s not in sensors}
        | {str(n) for group in mapping.values() for n in group if n not in sensors}
    )
    if unknown:
        raise ValueError(f"neighbour mapping names unknown sensor(s): {', '.join(unknown)}")

    flags = pd.DataFrame(False, index=wide.index, columns=wide.columns)
    for sensor in sensors:
        group = list(mapping.get(sensor, [s for s in sensors if s != sensor]))
        if sensor in group:
            raise ValueError(f"sensor {sensor!r} is listed as its own neighbour")
        if len(group) < min_neighbours:
            continue
        others = wide[group].to_numpy(dtype=float)
        available = np.isfinite(others).sum(axis=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            median = np.nanmedian(others, axis=1)
        own = wide[sensor].to_numpy(dtype=float)
        with np.errstate(invalid="ignore"):
            exceeds = np.abs(own - median) > np.maximum(abs_threshold, rel_threshold * median)
        exceeds &= available >= min_neighbours
        flags[sensor] = _long_runs(exceeds, min_duration)
    return flags


def run_qa(
    data: pd.DataFrame,
    *,
    time_col: str = "timestamp",
    sensor_col: str = "sensor_id",
    value_col: str = "pm25_raw",
    config: QAConfig | None = None,
    neighbours: Mapping[str, Sequence[str]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all QA checks on a long-format table of sensor readings.

    Args:
        data: one row per sensor and time step.
        time_col: timestamp column.
        sensor_col: sensor identifier column.
        value_col: measurement column.
        config: thresholds; defaults to :class:`QAConfig`.
        neighbours: optional neighbour mapping for the network check.

    Returns:
        ``(flags, summary)``. ``flags`` has the columns ``time_col``,
        ``sensor_col``, ``value_col``, ``flag_range``, ``flag_stuck``,
        ``flag_spike``, ``flag_network`` and ``flag_any``, sorted by sensor
        and time. ``summary`` has one row per sensor with record counts, the
        number of records raised by each check and the flagged percentage.

    Raises:
        ValueError: for missing columns, unparseable timestamps, non-numeric
            values or duplicate (sensor, timestamp) records.
    """
    cfg = config or QAConfig()
    missing = [col for col in (time_col, sensor_col, value_col) if col not in data.columns]
    if missing:
        raise ValueError(f"missing column(s): {', '.join(missing)}")
    if data.empty:
        raise ValueError("input table is empty")

    table = data[[time_col, sensor_col, value_col]].copy()
    try:
        table[time_col] = pd.to_datetime(table[time_col])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"cannot parse time column {time_col!r}: {exc}") from exc
    table[value_col] = pd.to_numeric(table[value_col], errors="coerce").astype(float)
    if table[time_col].isna().any() or table[sensor_col].isna().any():
        raise ValueError("time and sensor columns must not contain missing values")
    if table.duplicated([sensor_col, time_col]).any():
        raise ValueError("duplicate (sensor, timestamp) records found")
    table = table.sort_values([sensor_col, time_col], kind="stable").reset_index(drop=True)

    for name in FLAG_COLUMNS:
        table[name] = False
    for _, index in table.groupby(sensor_col, sort=False).groups.items():
        x = table.loc[index, value_col].to_numpy(dtype=float)
        out_of_range = flag_out_of_range(x, cfg.valid_min, cfg.valid_max)
        table.loc[index, "flag_range"] = out_of_range
        table.loc[index, "flag_stuck"] = flag_stuck(x, cfg.stuck_min_run, cfg.stuck_tolerance)
        table.loc[index, "flag_spike"] = flag_spikes(
            np.where(out_of_range, np.nan, x), cfg.spike_window, cfg.spike_threshold, cfg.spike_min_mad
        )

    in_range = table[value_col].where(~table["flag_range"])
    wide = in_range.to_frame("value").assign(t=table[time_col], s=table[sensor_col]).pivot(
        index="t", columns="s", values="value"
    ).sort_index()
    network = flag_network_outliers(
        wide,
        neighbours,
        cfg.network_rel_threshold,
        cfg.network_abs_threshold,
        cfg.network_min_duration,
        cfg.network_min_neighbours,
    )
    rows = network.index.get_indexer(table[time_col])
    cols = network.columns.get_indexer(table[sensor_col])
    table["flag_network"] = network.to_numpy(dtype=bool)[rows, cols]
    table["flag_any"] = table[list(FLAG_COLUMNS)].any(axis=1)

    grouped = table.groupby(sensor_col, sort=True)
    summary = pd.DataFrame(
        {
            "n_records": grouped.size(),
            "n_missing": grouped[value_col].apply(lambda s: int(s.isna().sum())),
            "n_range": grouped["flag_range"].sum(),
            "n_stuck": grouped["flag_stuck"].sum(),
            "n_spike": grouped["flag_spike"].sum(),
            "n_network": grouped["flag_network"].sum(),
            "n_flagged": grouped["flag_any"].sum(),
        }
    ).astype(int)
    summary["pct_flagged"] = (100.0 * summary["n_flagged"] / summary["n_records"]).round(2)
    return table, summary.reset_index()
