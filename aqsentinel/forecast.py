"""Short-term PM2.5 forecasting from an hourly series.

A separate gradient-boosting model (scikit-learn
``HistGradientBoostingRegressor``) is trained for each forecast horizon ``h``
(direct multi-horizon strategy). For a forecast issued at hour ``t`` for the
target hour ``t + h`` the inputs use only observations up to and including
``t``:

    lag_k            y[t - k]                 k in LAGS (hours)
    target_minus_24  y[t + h - 24]            same hour one day before target
    roll_mean_w      mean(y[t-w+1 .. t])      w in ROLL_WINDOWS (hours)
    roll_std_24      std(y[t-23 .. t])
    hour_sin/cos     sin, cos(2*pi*hour/24)   hour of day of the target
    dayofweek        0 (Monday) .. 6          day of week of the target
    is_weekend       1 for Saturday, Sunday

The reference forecast is persistence, ``p[t + h] = y[t]``.

Walk-forward validation uses an expanding training window: the last
``n_splits * test_size`` hours are cut into consecutive test blocks, and for
each block the models are trained only on samples whose target hour precedes
the block. Errors are pooled over all blocks (``e = forecast - observed``):

    MAE   = mean(|e|)                       (ug/m3)
    RMSE  = sqrt(mean(e^2))                 (ug/m3)
    skill_mae  = 1 - MAE_model  / MAE_persistence
    skill_rmse = 1 - RMSE_model / RMSE_persistence

A skill of 0 means no improvement over persistence; a negative skill means
the model is worse than persistence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

LAGS: tuple[int, ...] = (0, 1, 2, 3, 6, 12, 24)
ROLL_WINDOWS: tuple[int, ...] = (3, 6, 24)
MAX_HORIZON = 24
DEFAULT_HORIZONS: tuple[int, ...] = (1, 3, 6, 12, 24)
_MIN_TRAIN_SAMPLES = 100
_HOUR = pd.Timedelta(hours=1)


def prepare_hourly(series: pd.Series) -> pd.Series:
    """Validate an hourly series and put it on a gap-free hourly index.

    Hours that are absent from the input become NaN. The gradient-boosting
    model accepts NaN inputs; samples with a missing target are not used.

    Raises:
        ValueError: if the index is not a unique DatetimeIndex whose
            timestamps are whole hours apart, or the values are not numeric.
    """
    if not isinstance(series.index, pd.DatetimeIndex):
        raise ValueError("series must have a DatetimeIndex")
    if series.empty:
        raise ValueError("series is empty")
    if series.index.hasnans:
        raise ValueError("series index contains missing timestamps")
    if series.index.has_duplicates:
        raise ValueError("series index contains duplicate timestamps")
    try:
        values = series.astype(float).sort_index()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"series values must be numeric: {exc}") from exc
    offsets = values.index - values.index[0]
    if ((offsets % _HOUR) != pd.Timedelta(0)).any():
        raise ValueError(
            "timestamps must be whole hours apart; resample the data to hourly means first"
        )
    full = pd.date_range(values.index[0], values.index[-1], freq="h")
    return values.reindex(full)


def _check_horizons(horizons: Iterable[int]) -> list[int]:
    result = sorted({int(h) for h in horizons})
    if not result:
        raise ValueError("at least one forecast horizon is required")
    if result[0] < 1 or result[-1] > MAX_HORIZON:
        raise ValueError(f"horizons must be between 1 and {MAX_HORIZON} hours")
    return result


def build_features(series: pd.Series, horizon: int) -> pd.DataFrame:
    """Build the feature table for one horizon.

    Args:
        series: gap-free hourly series (see :func:`prepare_hourly`).
        horizon: forecast horizon in hours, 1 to 24.

    Returns:
        Table indexed by the issue time ``t``. Every feature of row ``t`` is
        computed from observations at or before ``t`` and from the calendar
        of the target hour ``t + horizon``.
    """
    (horizon,) = _check_horizons([horizon])
    features = pd.DataFrame(index=series.index)
    for lag in LAGS:
        features[f"lag_{lag}"] = series.shift(lag)
    features["target_minus_24"] = series.shift(24 - horizon)
    for window in ROLL_WINDOWS:
        features[f"roll_mean_{window}"] = series.rolling(window, min_periods=1).mean()
    features["roll_std_24"] = series.rolling(24, min_periods=2).std()
    target_time = series.index + horizon * _HOUR
    angle = 2.0 * np.pi * target_time.hour / 24.0
    features["hour_sin"] = np.sin(angle)
    features["hour_cos"] = np.cos(angle)
    features["dayofweek"] = target_time.day_of_week
    features["is_weekend"] = (target_time.day_of_week >= 5).astype(int)
    return features


def _new_model(random_state: int) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.05,
        max_iter=300,
        max_leaf_nodes=15,
        min_samples_leaf=20,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=random_state,
    )


def error_metrics(observed: Sequence[float], forecast: Sequence[float]) -> dict[str, float]:
    """Return MAE and RMSE (unit of the inputs) of a forecast."""
    y = np.asarray(observed, dtype=float)
    f = np.asarray(forecast, dtype=float)
    if y.shape != f.shape or y.size == 0:
        raise ValueError("observed and forecast must be non-empty arrays of equal length")
    error = f - y
    return {"mae": float(np.mean(np.abs(error))), "rmse": float(np.sqrt(np.mean(error**2)))}


def _skill(model_error: float, reference_error: float) -> float:
    return 1.0 - model_error / reference_error if reference_error > 0 else float("nan")


@dataclass
class ValidationResult:
    """Outcome of :func:`walk_forward_validate`.

    Attributes:
        summary: one row per horizon with errors pooled over all folds:
            ``horizon_h, n_folds, n_test, mae_model, rmse_model,
            mae_persistence, rmse_persistence, skill_mae, skill_rmse,
            beats_persistence`` (True when ``rmse_model < rmse_persistence``).
        by_fold: the same error columns per horizon and fold, with the first
            and last target time of each test block.
        predictions: every validation forecast: ``horizon_h, fold,
            issued_at, target_time, observed, forecast, persistence``.
    """

    summary: pd.DataFrame
    by_fold: pd.DataFrame
    predictions: pd.DataFrame


def walk_forward_validate(
    series: pd.Series,
    horizons: Iterable[int] = DEFAULT_HORIZONS,
    n_splits: int = 5,
    test_size: int | None = None,
    random_state: int = 0,
) -> ValidationResult:
    """Walk-forward validation of the forecaster against persistence.

    Args:
        series: hourly PM2.5 series (ug/m3) with a DatetimeIndex.
        horizons: forecast horizons in hours (1 to 24).
        n_splits: number of consecutive test blocks at the end of the series.
        test_size: length of each test block in hours. Defaults to
            ``len(series) // (2 * n_splits)``, so that the test blocks cover
            the second half of the record.
        random_state: seed of the gradient-boosting models.

    Both forecasts are scored on the same samples: those where the observed
    target and the value at the issue time are available.

    Raises:
        ValueError: for invalid arguments, or if the first training window
            has fewer than 100 usable samples or a test block has none.
    """
    y = prepare_hourly(series)
    horizon_list = _check_horizons(horizons)
    if n_splits < 1:
        raise ValueError("n_splits must be at least 1")
    n = len(y)
    block = n // (2 * n_splits) if test_size is None else int(test_size)
    if block < 1:
        raise ValueError("test_size must be at least 1 hour")
    first_test = n - n_splits * block
    if first_test <= 0:
        raise ValueError("series is too short for the requested n_splits and test_size")

    values = y.to_numpy()
    position = np.arange(n)
    fold_rows: list[dict[str, object]] = []
    prediction_frames: list[pd.DataFrame] = []
    for horizon in horizon_list:
        features = build_features(y, horizon)
        target_position = position + horizon
        target = np.full(n, np.nan)
        target[: n - horizon] = values[horizon:]
        has_target = np.isfinite(target)
        scorable = has_target & np.isfinite(values)
        for fold in range(n_splits):
            start = first_test + fold * block
            end = start + block
            train = has_target & (target_position < start)
            test = scorable & (target_position >= start) & (target_position < end)
            if train.sum() < _MIN_TRAIN_SAMPLES:
                raise ValueError(
                    f"only {int(train.sum())} training samples before the first test block "
                    f"(horizon {horizon} h); at least {_MIN_TRAIN_SAMPLES} are required"
                )
            if not test.any():
                raise ValueError(f"test block {fold + 1} has no usable samples (horizon {horizon} h)")
            model = _new_model(random_state).fit(features[train], target[train])
            forecast = model.predict(features[test])
            model_error = error_metrics(target[test], forecast)
            persistence_error = error_metrics(target[test], values[test])
            fold_rows.append(
                {
                    "horizon_h": horizon,
                    "fold": fold + 1,
                    "test_start": y.index[start],
                    "test_end": y.index[end - 1],
                    "n_train": int(train.sum()),
                    "n_test": int(test.sum()),
                    "mae_model": model_error["mae"],
                    "rmse_model": model_error["rmse"],
                    "mae_persistence": persistence_error["mae"],
                    "rmse_persistence": persistence_error["rmse"],
                }
            )
            prediction_frames.append(
                pd.DataFrame(
                    {
                        "horizon_h": horizon,
                        "fold": fold + 1,
                        "issued_at": y.index[test],
                        "target_time": y.index[test] + horizon * _HOUR,
                        "observed": target[test],
                        "forecast": forecast,
                        "persistence": values[test],
                    }
                )
            )

    predictions = pd.concat(prediction_frames, ignore_index=True)
    summary_rows: list[dict[str, object]] = []
    for horizon, group in predictions.groupby("horizon_h", sort=True):
        model_error = error_metrics(group["observed"], group["forecast"])
        persistence_error = error_metrics(group["observed"], group["persistence"])
        summary_rows.append(
            {
                "horizon_h": int(horizon),
                "n_folds": n_splits,
                "n_test": len(group),
                "mae_model": model_error["mae"],
                "rmse_model": model_error["rmse"],
                "mae_persistence": persistence_error["mae"],
                "rmse_persistence": persistence_error["rmse"],
                "skill_mae": _skill(model_error["mae"], persistence_error["mae"]),
                "skill_rmse": _skill(model_error["rmse"], persistence_error["rmse"]),
                "beats_persistence": bool(model_error["rmse"] < persistence_error["rmse"]),
            }
        )
    return ValidationResult(
        summary=pd.DataFrame(summary_rows),
        by_fold=pd.DataFrame(fold_rows),
        predictions=predictions,
    )


@dataclass
class Forecaster:
    """Gradient-boosting models fitted for a set of horizons.

    Attributes:
        models: horizon in hours -> fitted model.
    """

    models: dict[int, HistGradientBoostingRegressor]

    def predict(self, series: pd.Series) -> pd.DataFrame:
        """Forecast from the last timestamp of ``series``.

        Args:
            series: hourly PM2.5 series (ug/m3); at least the most recent 25
                hours are needed to fill every feature.

        Returns:
            Table with ``horizon_h, issued_at, target_time, forecast,
            persistence`` (ug/m3), one row per fitted horizon.
        """
        y = prepare_hourly(series)
        issued_at = y.index[-1]
        rows = []
        for horizon, model in sorted(self.models.items()):
            features = build_features(y, horizon).iloc[[-1]]
            rows.append(
                {
                    "horizon_h": horizon,
                    "issued_at": issued_at,
                    "target_time": issued_at + horizon * _HOUR,
                    "forecast": float(model.predict(features)[0]),
                    "persistence": float(y.iloc[-1]),
                }
            )
        return pd.DataFrame(rows)


def fit_forecaster(
    series: pd.Series, horizons: Iterable[int] = DEFAULT_HORIZONS, random_state: int = 0
) -> Forecaster:
    """Fit one model per horizon on the whole series.

    Raises:
        ValueError: if a horizon has fewer than 100 usable training samples.
    """
    y = prepare_hourly(series)
    values = y.to_numpy()
    models: dict[int, HistGradientBoostingRegressor] = {}
    for horizon in _check_horizons(horizons):
        target = np.full(len(y), np.nan)
        target[: len(y) - horizon] = values[horizon:]
        usable = np.isfinite(target)
        if usable.sum() < _MIN_TRAIN_SAMPLES:
            raise ValueError(
                f"only {int(usable.sum())} training samples for horizon {horizon} h; "
                f"at least {_MIN_TRAIN_SAMPLES} are required"
            )
        models[horizon] = _new_model(random_state).fit(build_features(y, horizon)[usable], target[usable])
    return Forecaster(models=models)
