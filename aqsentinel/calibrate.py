"""Field calibration of low-cost PM2.5 sensors against a reference monitor.

A low-cost optical sensor is collocated with a reference monitor. A model is
fitted that maps the raw sensor reading (and optionally relative humidity and
temperature) to the reference concentration:

    linear   y = b0 + b1 * raw
    mlr      y = b0 + b1 * raw + b2 * RH + b3 * T
    rf       y = RandomForest(raw, RH, T)

with ``y`` and ``raw`` in ug/m3, ``RH`` in percent and ``T`` in degrees
Celsius. The collocation record is split in time order: the earliest part is
used for fitting and the latest part for evaluation, so that the evaluation
data lie strictly after the training data.

Evaluation metrics (``y`` reference, ``p`` prediction, ``n`` samples):

    R2   = 1 - sum((y - p)^2) / sum((y - mean(y))^2)     (dimensionless)
    RMSE = sqrt(mean((p - y)^2))                         (ug/m3)
    MAE  = mean(|p - y|)                                 (ug/m3)
    bias = mean(p - y)                                   (ug/m3)

R2 is the coefficient of determination, not a squared correlation, so it is
negative for a prediction that is worse than the mean of the reference.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

MODEL_KINDS: tuple[str, ...] = ("linear", "mlr", "rf")
_FILE_FORMAT = "aqsentinel-calibration"
_FILE_VERSION = 1
_MIN_ROWS = 20


@dataclass
class CalibrationModel:
    """A fitted calibration model.

    Attributes:
        kind: ``"linear"``, ``"mlr"`` or ``"rf"``.
        features: input column names, in the order used for fitting. The
            first is the raw sensor column; ``mlr`` and ``rf`` also use the
            relative-humidity and temperature columns.
        estimator: the fitted scikit-learn estimator.
    """

    kind: str
    features: list[str]
    estimator: Any

    def predict(self, data: pd.DataFrame) -> np.ndarray:
        """Return calibrated PM2.5 (ug/m3) for each row of ``data``.

        Rows with a missing input give NaN. Predictions are not clipped, so
        the linear models can return small negative values at low readings.

        Raises:
            ValueError: if a required column is missing.
        """
        matrix = _numeric_columns(data, self.features)
        valid = np.isfinite(matrix).all(axis=1)
        out = np.full(len(matrix), np.nan)
        if valid.any():
            out[valid] = self.estimator.predict(matrix[valid])
        return out

    def coefficients(self) -> dict[str, float] | None:
        """Return intercept and slopes of a linear model, ``None`` for ``rf``."""
        if self.kind == "rf":
            return None
        coefs = {"intercept": float(self.estimator.intercept_)}
        coefs.update({name: float(v) for name, v in zip(self.features, self.estimator.coef_)})
        return coefs


@dataclass
class CalibrationResult:
    """Outcome of :func:`fit_calibration`.

    Attributes:
        model: model fitted on the training part only.
        metrics_before: metrics of the raw reading against the reference on
            the test part.
        metrics_after: metrics of the calibrated value on the test part.
        n_train, n_test: number of rows in each part.
        n_dropped: rows removed because an input or the reference was missing.
        train_end, test_start: last training and first test timestamp.
    """

    model: CalibrationModel
    metrics_before: dict[str, float]
    metrics_after: dict[str, float]
    n_train: int
    n_test: int
    n_dropped: int
    train_end: pd.Timestamp
    test_start: pd.Timestamp

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable report."""
        return {
            "model": self.model.kind,
            "features": list(self.model.features),
            "coefficients": self.model.coefficients(),
            "n_train": self.n_train,
            "n_test": self.n_test,
            "n_dropped": self.n_dropped,
            "train_end": self.train_end.isoformat(),
            "test_start": self.test_start.isoformat(),
            "test_metrics_before": self.metrics_before,
            "test_metrics_after": self.metrics_after,
        }


def _numeric_columns(data: pd.DataFrame, columns: Sequence[str]) -> np.ndarray:
    missing = [col for col in columns if col not in data.columns]
    if missing:
        raise ValueError(f"missing column(s): {', '.join(missing)}")
    try:
        return data[list(columns)].to_numpy(dtype=float, na_value=np.nan)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"column(s) {', '.join(columns)} must be numeric: {exc}") from exc


def regression_metrics(reference: Sequence[float], predicted: Sequence[float]) -> dict[str, float]:
    """Return R2, RMSE, MAE, bias and the sample count.

    See the module docstring for the equations. RMSE, MAE and bias have the
    unit of the inputs (ug/m3 for PM2.5); R2 is dimensionless and is NaN when
    the reference is constant.

    Raises:
        ValueError: if the inputs differ in length, are empty or contain
            non-finite values.
    """
    y = np.asarray(reference, dtype=float)
    p = np.asarray(predicted, dtype=float)
    if y.shape != p.shape or y.ndim != 1:
        raise ValueError("reference and predicted must be 1-D arrays of equal length")
    if y.size == 0:
        raise ValueError("cannot compute metrics of an empty sample")
    if not (np.isfinite(y).all() and np.isfinite(p).all()):
        raise ValueError("reference and predicted must not contain NaN or infinite values")
    error = p - y
    ss_res = float(np.sum(error**2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {
        "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.mean(np.abs(error))),
        "bias": float(np.mean(error)),
        "n": int(y.size),
    }


def time_ordered_split(
    data: pd.DataFrame, time_col: str = "timestamp", test_fraction: float = 0.3
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a table into an early training part and a late test part.

    Rows are sorted by ``time_col``; the last ``test_fraction`` of the rows
    (rounded to a whole number of rows) form the test part. No shuffling.

    Raises:
        ValueError: for a missing or unparseable time column, a fraction
            outside (0, 1), or a split that would leave a part empty.
    """
    if not 0.0 < test_fraction < 1.0:
        raise ValueError(f"test_fraction must be between 0 and 1 (exclusive), got {test_fraction}")
    if time_col not in data.columns:
        raise ValueError(f"missing time column {time_col!r}")
    ordered = data.copy()
    try:
        ordered[time_col] = pd.to_datetime(ordered[time_col])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"cannot parse time column {time_col!r}: {exc}") from exc
    if ordered[time_col].isna().any():
        raise ValueError(f"time column {time_col!r} contains missing values")
    ordered = ordered.sort_values(time_col, kind="stable").reset_index(drop=True)
    n_test = int(round(len(ordered) * test_fraction))
    if n_test < 1 or n_test >= len(ordered):
        raise ValueError("not enough rows for the requested train/test split")
    cut = len(ordered) - n_test
    return ordered.iloc[:cut].copy(), ordered.iloc[cut:].copy()


def _new_estimator(kind: str, random_state: int) -> Any:
    if kind == "rf":
        return RandomForestRegressor(
            n_estimators=200, min_samples_leaf=5, random_state=random_state
        )
    return LinearRegression()


def fit_calibration(
    data: pd.DataFrame,
    kind: str = "mlr",
    *,
    raw_col: str = "pm25_raw",
    ref_col: str = "pm25_ref",
    rh_col: str = "rh",
    temp_col: str = "temp_c",
    time_col: str = "timestamp",
    test_fraction: float = 0.3,
    random_state: int = 0,
) -> CalibrationResult:
    """Fit a calibration model on collocation data and evaluate it.

    The model is fitted on the earliest ``1 - test_fraction`` of the record
    and evaluated on the remaining, later part. The returned model is the one
    fitted on the training part, so the reported metrics describe it exactly.

    Args:
        data: collocation table with one row per time step.
        kind: ``"linear"`` (raw only), ``"mlr"`` (raw, RH, T) or ``"rf"``
            (random forest on raw, RH, T; 200 trees, at least 5 samples per
            leaf).
        raw_col: raw sensor PM2.5 column (ug/m3).
        ref_col: reference monitor PM2.5 column (ug/m3).
        rh_col: relative humidity column (%); unused for ``"linear"``.
        temp_col: temperature column (deg C); unused for ``"linear"``.
        time_col: timestamp column used for ordering.
        test_fraction: fraction of rows, taken from the end, used for testing.
        random_state: seed of the random forest.

    Raises:
        ValueError: for an unknown model kind, missing columns, or fewer than
            20 complete rows.
    """
    if kind not in MODEL_KINDS:
        raise ValueError(f"unknown model {kind!r}; choose from: {', '.join(MODEL_KINDS)}")
    features = [raw_col] if kind == "linear" else [raw_col, rh_col, temp_col]
    needed = features + [ref_col]
    values = _numeric_columns(data, needed)
    if time_col not in data.columns:
        raise ValueError(f"missing time column {time_col!r}")
    complete = np.isfinite(values).all(axis=1)
    clean = data.loc[complete, [time_col] + needed]
    if len(clean) < _MIN_ROWS:
        raise ValueError(
            f"at least {_MIN_ROWS} complete rows are required, found {len(clean)}"
        )
    train, test = time_ordered_split(clean, time_col, test_fraction)

    estimator = _new_estimator(kind, random_state)
    estimator.fit(train[features].to_numpy(dtype=float), train[ref_col].to_numpy(dtype=float))
    model = CalibrationModel(kind=kind, features=features, estimator=estimator)

    reference = test[ref_col].to_numpy(dtype=float)
    return CalibrationResult(
        model=model,
        metrics_before=regression_metrics(reference, test[raw_col].to_numpy(dtype=float)),
        metrics_after=regression_metrics(reference, model.predict(test)),
        n_train=len(train),
        n_test=len(test),
        n_dropped=int(len(data) - len(clean)),
        train_end=pd.Timestamp(train[time_col].iloc[-1]),
        test_start=pd.Timestamp(test[time_col].iloc[0]),
    )


def compare_models(data: pd.DataFrame, **kwargs: Any) -> pd.DataFrame:
    """Fit every model kind and tabulate the test metrics.

    All models use the complete rows of the full feature set (raw, RH, T and
    reference), so they are trained and tested on identical rows. The first
    row, ``"uncalibrated"``, is the raw reading against the reference.

    Args:
        data: collocation table.
        **kwargs: column names and split options of :func:`fit_calibration`.

    Returns:
        Table with columns ``model, r2, rmse, mae, bias, n``.
    """
    columns = [kwargs.get(key, default) for key, default in (
        ("raw_col", "pm25_raw"), ("ref_col", "pm25_ref"), ("rh_col", "rh"), ("temp_col", "temp_c"),
    )]
    complete = np.isfinite(_numeric_columns(data, columns)).all(axis=1)
    subset = data.loc[complete]
    rows: list[dict[str, Any]] = []
    for kind in MODEL_KINDS:
        result = fit_calibration(subset, kind, **kwargs)
        if not rows:
            rows.append({"model": "uncalibrated", **result.metrics_before})
        rows.append({"model": kind, **result.metrics_after})
    return pd.DataFrame(rows)


def save_model(model: CalibrationModel, path: str | Path) -> None:
    """Save a calibration model with joblib."""
    payload = {
        "format": _FILE_FORMAT,
        "version": _FILE_VERSION,
        "kind": model.kind,
        "features": list(model.features),
        "estimator": model.estimator,
    }
    joblib.dump(payload, Path(path))


def load_model(path: str | Path) -> CalibrationModel:
    """Load a calibration model written by :func:`save_model`.

    joblib files are pickles: loading one executes code stored in the file.
    Only load model files that you created yourself or fully trust.

    Raises:
        FileNotFoundError: if the file does not exist.
        ValueError: if the file is not an aqsentinel calibration model.
    """
    file = Path(path)
    if not file.is_file():
        raise FileNotFoundError(f"model file not found: {file}")
    payload = joblib.load(file)
    if not isinstance(payload, dict) or payload.get("format") != _FILE_FORMAT:
        raise ValueError(f"{file} is not an aqsentinel calibration model")
    if payload.get("version") != _FILE_VERSION:
        raise ValueError(f"unsupported model file version: {payload.get('version')!r}")
    return CalibrationModel(
        kind=payload["kind"], features=list(payload["features"]), estimator=payload["estimator"]
    )


def apply_calibration(
    model: CalibrationModel, data: pd.DataFrame, output_col: str = "pm25_calibrated"
) -> pd.DataFrame:
    """Return a copy of ``data`` with a calibrated PM2.5 column (ug/m3).

    ``data`` must contain the columns listed in ``model.features``. Rows with
    a missing input get NaN.
    """
    out = data.copy()
    out[output_col] = model.predict(data)
    return out
