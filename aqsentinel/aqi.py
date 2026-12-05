"""US EPA Air Quality Index (AQI) by piecewise-linear interpolation.

For a pollutant concentration ``C`` that falls in the breakpoint interval
``[C_lo, C_hi]`` with index interval ``[I_lo, I_hi]`` the sub-index is

    I = (I_hi - I_lo) / (C_hi - C_lo) * (C - C_lo) + I_lo

``C`` is first *truncated* (not rounded) to the reporting resolution of the
pollutant, and ``I`` is rounded to the nearest integer (halves round up).
The overall AQI is the maximum sub-index; the pollutant that produces it is
the dominant pollutant.

The module does not compute averages. The caller must supply concentrations
that already have the averaging period and unit listed in ``BREAKPOINTS``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal
from typing import Any, Mapping

import pandas as pd

# Index bands shared by every pollutant, with the category name of each band.
INDEX_BANDS: tuple[tuple[int, int, str], ...] = (
    (0, 50, "Good"),
    (51, 100, "Moderate"),
    (101, 150, "Unhealthy for Sensitive Groups"),
    (151, 200, "Unhealthy"),
    (201, 300, "Very Unhealthy"),
    (301, 500, "Hazardous"),
)

# ---------------------------------------------------------------------------
# AQI breakpoint table.
#
# NOTE: verify every number below against the current US EPA "Technical
# Assistance Document for the Reporting of Daily Air Quality" before any
# official use. Breakpoints are revised from time to time (the PM2.5 row
# below is the 2024 revision) and this table is not updated automatically.
#
# For each pollutant:
#   label       display name
#   averaging   averaging period the concentration must already have
#   unit        concentration unit
#   resolution  truncation step (concentrations are truncated to this step)
#   bands       (C_lo, C_hi) per index band, in the order of INDEX_BANDS.
#               Stored as strings so that they convert exactly to Decimal.
#               8-hour O3 has only five bands: it is defined up to AQI 300.
# ---------------------------------------------------------------------------
BREAKPOINTS: dict[str, dict[str, Any]] = {
    "pm25": {
        "label": "PM2.5",
        "averaging": "24-hour",
        "unit": "ug/m3",
        "resolution": "0.1",
        "bands": (
            ("0.0", "9.0"),
            ("9.1", "35.4"),
            ("35.5", "55.4"),
            ("55.5", "125.4"),
            ("125.5", "225.4"),
            ("225.5", "325.4"),
        ),
    },
    "pm10": {
        "label": "PM10",
        "averaging": "24-hour",
        "unit": "ug/m3",
        "resolution": "1",
        "bands": (
            ("0", "54"),
            ("55", "154"),
            ("155", "254"),
            ("255", "354"),
            ("355", "424"),
            ("425", "604"),
        ),
    },
    "o3": {
        "label": "O3",
        "averaging": "8-hour",
        "unit": "ppm",
        "resolution": "0.001",
        "bands": (
            ("0.000", "0.054"),
            ("0.055", "0.070"),
            ("0.071", "0.085"),
            ("0.086", "0.105"),
            ("0.106", "0.200"),
        ),
    },
    "co": {
        "label": "CO",
        "averaging": "8-hour",
        "unit": "ppm",
        "resolution": "0.1",
        "bands": (
            ("0.0", "4.4"),
            ("4.5", "9.4"),
            ("9.5", "12.4"),
            ("12.5", "15.4"),
            ("15.5", "30.4"),
            ("30.5", "50.4"),
        ),
    },
    "no2": {
        "label": "NO2",
        "averaging": "1-hour",
        "unit": "ppb",
        "resolution": "1",
        "bands": (
            ("0", "53"),
            ("54", "100"),
            ("101", "360"),
            ("361", "649"),
            ("650", "1249"),
            ("1250", "2049"),
        ),
    },
}

POLLUTANTS: tuple[str, ...] = tuple(BREAKPOINTS)


@dataclass(frozen=True)
class SubIndex:
    """AQI sub-index of one pollutant.

    Attributes:
        pollutant: key of ``BREAKPOINTS`` (e.g. ``"pm25"``).
        concentration: concentration as supplied by the caller.
        truncated: concentration after EPA truncation, used in the equation.
        index: integer sub-index.
        category: AQI category name of ``index``.
        beyond_table: True if ``truncated`` exceeds the highest tabulated
            breakpoint. The index is then a linear extrapolation of the last
            tabulated segment and is not an officially defined AQI value.
    """

    pollutant: str
    concentration: float
    truncated: float
    index: int
    category: str
    beyond_table: bool


@dataclass(frozen=True)
class AQIResult:
    """Overall AQI of a set of pollutant concentrations.

    Attributes:
        aqi: overall AQI, the maximum of the sub-indices.
        category: AQI category name of ``aqi``.
        dominant_pollutant: pollutant with the highest sub-index. Ties are
            resolved in the order of ``POLLUTANTS``.
        sub_indices: sub-index per supplied pollutant.
        beyond_table: True if any sub-index is an extrapolation.
    """

    aqi: int
    category: str
    dominant_pollutant: str
    sub_indices: dict[str, SubIndex]
    beyond_table: bool

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dictionary."""
        return {
            "aqi": self.aqi,
            "category": self.category,
            "dominant_pollutant": self.dominant_pollutant,
            "beyond_table": self.beyond_table,
            "sub_indices": {
                name: {
                    "concentration": sub.concentration,
                    "truncated": sub.truncated,
                    "unit": BREAKPOINTS[name]["unit"],
                    "averaging": BREAKPOINTS[name]["averaging"],
                    "index": sub.index,
                    "category": sub.category,
                    "beyond_table": sub.beyond_table,
                }
                for name, sub in self.sub_indices.items()
            },
        }


def category(index: float) -> str:
    """Return the AQI category name of an index value.

    Values above 500 (possible only by extrapolation) are reported as
    "Hazardous".

    Raises:
        ValueError: if ``index`` is negative or not finite.
    """
    if not math.isfinite(index) or index < 0:
        raise ValueError(f"AQI index must be a finite, non-negative number, got {index!r}")
    for _, upper, name in INDEX_BANDS:
        if index <= upper:
            return name
    return INDEX_BANDS[-1][2]


def _check_pollutant(pollutant: str) -> str:
    key = str(pollutant).lower()
    if key not in BREAKPOINTS:
        raise ValueError(
            f"unknown pollutant {pollutant!r}; supported: {', '.join(POLLUTANTS)}"
        )
    return key


def truncate(pollutant: str, concentration: float) -> float:
    """Truncate a concentration to the EPA reporting resolution.

    PM2.5 and CO are truncated to 0.1, PM10 and NO2 to an integer and O3 to
    0.001. Truncation discards the extra digits; it never rounds up.
    """
    return float(_truncate_decimal(_check_pollutant(pollutant), concentration))


def _truncate_decimal(key: str, concentration: float) -> Decimal:
    value = float(concentration)
    if not math.isfinite(value):
        raise ValueError(f"{key} concentration must be finite, got {concentration!r}")
    if value < 0:
        raise ValueError(f"{key} concentration must be non-negative, got {concentration!r}")
    step = Decimal(BREAKPOINTS[key]["resolution"])
    # repr() of a float is its shortest exact round-trip decimal string, so
    # 35.4 becomes Decimal("35.4") and not 35.39999...
    return Decimal(repr(value)).quantize(step, rounding=ROUND_DOWN)


def sub_index(pollutant: str, concentration: float) -> SubIndex:
    """Compute the AQI sub-index of one pollutant.

    I = (I_hi - I_lo) / (C_hi - C_lo) * (C - C_lo) + I_lo, with C truncated
    to the pollutant resolution and I rounded to the nearest integer.

    Args:
        pollutant: one of ``POLLUTANTS``.
        concentration: concentration in the unit and averaging period given
            in ``BREAKPOINTS`` (PM in ug/m3, O3 and CO in ppm, NO2 in ppb).

    Raises:
        ValueError: for an unknown pollutant or a negative or non-finite
            concentration.
    """
    key = _check_pollutant(pollutant)
    conc = _truncate_decimal(key, concentration)
    bands = BREAKPOINTS[key]["bands"]

    beyond = True
    position = len(bands) - 1
    for i, (lo, hi) in enumerate(bands):
        if conc <= Decimal(hi):
            position, beyond = i, False
            break

    c_lo, c_hi = (Decimal(v) for v in bands[position])
    i_lo, i_hi, _ = INDEX_BANDS[position]
    raw = Decimal(i_hi - i_lo) / (c_hi - c_lo) * (conc - c_lo) + Decimal(i_lo)
    index = int(raw.quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    return SubIndex(
        pollutant=key,
        concentration=float(concentration),
        truncated=float(conc),
        index=index,
        category=category(index),
        beyond_table=beyond,
    )


def _is_missing(value: Any) -> bool:
    if value is None or value is pd.NA:
        return True
    try:
        return math.isnan(float(value))
    except (TypeError, ValueError):
        return False


def compute_aqi(concentrations: Mapping[str, float | None]) -> AQIResult:
    """Compute the overall AQI from several pollutant concentrations.

    Args:
        concentrations: mapping of pollutant key to concentration. Entries
            that are ``None`` or NaN are skipped.

    Raises:
        ValueError: if no pollutant has a value, or for an invalid entry.
    """
    subs: dict[str, SubIndex] = {}
    supplied = {_check_pollutant(name): value for name, value in concentrations.items()}
    for name in POLLUTANTS:
        if name in supplied and not _is_missing(supplied[name]):
            subs[name] = sub_index(name, float(supplied[name]))  # type: ignore[arg-type]
    if not subs:
        raise ValueError("at least one pollutant concentration is required")
    dominant = max(subs, key=lambda name: subs[name].index)
    overall = subs[dominant].index
    return AQIResult(
        aqi=overall,
        category=category(overall),
        dominant_pollutant=dominant,
        sub_indices=subs,
        beyond_table=any(sub.beyond_table for sub in subs.values()),
    )


def aqi_batch(data: pd.DataFrame) -> pd.DataFrame:
    """Compute the AQI for every row of a table.

    Columns named after pollutants (``pm25``, ``pm10``, ``o3``, ``co``,
    ``no2``; case-insensitive) are used as concentrations; all other columns
    are passed through unchanged. Added columns: ``aqi_<pollutant>`` for each
    pollutant column present, ``aqi``, ``category``, ``dominant_pollutant``
    and ``beyond_table``. Rows without any concentration get missing values.

    Raises:
        ValueError: if no pollutant column is present, or a value is invalid
            (the message names the row).
    """
    columns = {str(col).lower(): col for col in data.columns if str(col).lower() in BREAKPOINTS}
    present = [name for name in POLLUTANTS if name in columns]
    if not present:
        raise ValueError(
            f"no pollutant column found; expected at least one of: {', '.join(POLLUTANTS)}"
        )

    records: list[dict[str, Any]] = []
    for row_number, row in enumerate(data[[columns[name] for name in present]].itertuples(index=False)):
        values = dict(zip(present, row))
        record: dict[str, Any] = {f"aqi_{name}": pd.NA for name in present}
        record.update(aqi=pd.NA, category=pd.NA, dominant_pollutant=pd.NA, beyond_table=pd.NA)
        if not all(_is_missing(value) for value in values.values()):
            try:
                result = compute_aqi(values)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"row {row_number}: {exc}") from exc
            for name, sub in result.sub_indices.items():
                record[f"aqi_{name}"] = sub.index
            record.update(
                aqi=result.aqi,
                category=result.category,
                dominant_pollutant=result.dominant_pollutant,
                beyond_table=result.beyond_table,
            )
        records.append(record)

    out = data.copy()
    added = pd.DataFrame.from_records(records, index=data.index)
    for name in [f"aqi_{p}" for p in present] + ["aqi"]:
        out[name] = added[name].astype("Int64") if len(added) else pd.Series(dtype="Int64")
    for name in ("category", "dominant_pollutant"):
        out[name] = added[name] if len(added) else pd.Series(dtype="object")
    out["beyond_table"] = added["beyond_table"].astype("boolean") if len(added) else pd.Series(dtype="boolean")
    return out
