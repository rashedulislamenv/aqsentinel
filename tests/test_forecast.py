"""Tests of aqsentinel.forecast: features, leakage, metrics and validation."""

import unittest

import numpy as np
import pandas as pd

from aqsentinel import forecast


def periodic_series(n_days: int = 30, noise: float = 1.0, seed: int = 0) -> pd.Series:
    """Hourly series with a strong 24-hour cycle plus white noise."""
    rng = np.random.default_rng(seed)
    index = pd.date_range("2025-01-01", periods=n_days * 24, freq="h")
    values = 40.0 + 15.0 * np.sin(2.0 * np.pi * index.hour / 24.0) + rng.normal(0.0, noise, len(index))
    return pd.Series(values, index=index)


class PrepareTests(unittest.TestCase):
    def test_gaps_become_nan(self):
        series = periodic_series(3).drop(pd.Timestamp("2025-01-02 05:00"))
        hourly = forecast.prepare_hourly(series)
        self.assertEqual(len(hourly), 72)
        self.assertTrue(np.isnan(hourly.loc["2025-01-02 05:00"]))

    def test_invalid_series(self):
        with self.assertRaises(ValueError):
            forecast.prepare_hourly(pd.Series([1.0, 2.0]))
        half_hourly = pd.Series([1.0, 2.0, 3.0], index=pd.date_range("2025-01-01", periods=3, freq="30min"))
        with self.assertRaises(ValueError):
            forecast.prepare_hourly(half_hourly)
        duplicated = pd.Series([1.0, 2.0], index=pd.DatetimeIndex(["2025-01-01", "2025-01-01"]))
        with self.assertRaises(ValueError):
            forecast.prepare_hourly(duplicated)
        with self.assertRaises(ValueError):
            forecast.prepare_hourly(pd.Series([], index=pd.DatetimeIndex([]), dtype=float))


class FeatureTests(unittest.TestCase):
    def setUp(self):
        index = pd.date_range("2025-01-06 00:00", periods=100, freq="h")  # a Monday
        self.series = pd.Series(np.arange(100, dtype=float), index=index)

    def test_feature_values(self):
        features = forecast.build_features(self.series, horizon=6)
        row = features.iloc[50]  # issued 2025-01-08 02:00, target 08:00
        self.assertEqual(row["lag_0"], 50.0)
        self.assertEqual(row["lag_3"], 47.0)
        self.assertEqual(row["lag_24"], 26.0)
        self.assertEqual(row["target_minus_24"], 50.0 + 6 - 24)
        self.assertAlmostEqual(row["roll_mean_3"], 49.0)
        self.assertAlmostEqual(row["roll_mean_24"], np.mean(np.arange(27, 51)))
        self.assertAlmostEqual(row["roll_std_24"], np.std(np.arange(27, 51), ddof=1))
        self.assertAlmostEqual(row["hour_sin"], np.sin(2 * np.pi * 8 / 24))
        self.assertAlmostEqual(row["hour_cos"], np.cos(2 * np.pi * 8 / 24))
        self.assertEqual(row["dayofweek"], 2)
        self.assertEqual(row["is_weekend"], 0)

    def test_weekend_uses_target_time(self):
        features = forecast.build_features(self.series, horizon=24)
        friday = features.loc[pd.Timestamp("2025-01-10 02:00")]  # target: Saturday 02:00
        self.assertEqual((friday["dayofweek"], friday["is_weekend"]), (5, 1))
        thursday = features.loc[pd.Timestamp("2025-01-09 02:00")]  # target: Friday 02:00
        self.assertEqual((thursday["dayofweek"], thursday["is_weekend"]), (4, 0))

    def test_no_future_information_in_features(self):
        for horizon in (1, 6, 24):
            original = forecast.build_features(self.series, horizon)
            changed = self.series.copy()
            changed.iloc[61:] = -999.0  # alter everything after position 60
            altered = forecast.build_features(changed, horizon)
            pd.testing.assert_frame_equal(original.iloc[:61], altered.iloc[:61])

    def test_horizon_limits(self):
        for horizon in (0, 25, -1):
            with self.assertRaises(ValueError):
                forecast.build_features(self.series, horizon)


class MetricTests(unittest.TestCase):
    def test_error_metrics(self):
        m = forecast.error_metrics([1.0, 2.0, 3.0], [2.0, 2.0, 5.0])
        self.assertAlmostEqual(m["mae"], 1.0)
        self.assertAlmostEqual(m["rmse"], np.sqrt(5.0 / 3.0))
        with self.assertRaises(ValueError):
            forecast.error_metrics([], [])


class ValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.series = periodic_series()
        cls.result = forecast.walk_forward_validate(cls.series, horizons=(1, 6), n_splits=2, test_size=72)

    def test_structure(self):
        summary = self.result.summary
        self.assertEqual(summary["horizon_h"].tolist(), [1, 6])
        self.assertEqual(summary["n_test"].tolist(), [144, 144])
        self.assertEqual(len(self.result.by_fold), 4)
        self.assertEqual(len(self.result.predictions), 288)

    def test_test_blocks_follow_training_data(self):
        folds = self.result.by_fold
        first = folds[(folds["horizon_h"] == 6) & (folds["fold"] == 1)].iloc[0]
        self.assertEqual(first["test_start"], self.series.index[-144])
        self.assertEqual(first["test_end"], self.series.index[-73])
        # targets before the block: positions 6 .. n-145  ->  n - 144 - 6 samples
        self.assertEqual(first["n_train"], len(self.series) - 144 - 6)
        predictions = self.result.predictions
        self.assertTrue((predictions["target_time"] - predictions["issued_at"]
                         == pd.to_timedelta(predictions["horizon_h"], unit="h")).all())
        self.assertGreaterEqual(predictions["target_time"].min(), self.series.index[-144])

    def test_persistence_matches_manual_calculation(self):
        y = self.series.to_numpy()
        row = self.result.summary.set_index("horizon_h").loc[6]
        error = y[-144 - 6:-6] - y[-144:]
        self.assertAlmostEqual(row["mae_persistence"], np.mean(np.abs(error)))
        self.assertAlmostEqual(row["rmse_persistence"], np.sqrt(np.mean(error**2)))

    def test_skill_definition_and_flag(self):
        for row in self.result.summary.itertuples():
            self.assertAlmostEqual(row.skill_rmse, 1 - row.rmse_model / row.rmse_persistence)
            self.assertAlmostEqual(row.skill_mae, 1 - row.mae_model / row.mae_persistence)
            self.assertEqual(row.beats_persistence, row.rmse_model < row.rmse_persistence)

    def test_model_beats_persistence_on_strongly_periodic_series(self):
        row = self.result.summary.set_index("horizon_h").loc[6]
        self.assertGreater(row["skill_rmse"], 0.5)

    def test_negative_skill_is_reported_not_hidden(self):
        # On a random walk persistence is the best forecast; the validation
        # must still return finite numbers and an honest flag.
        rng = np.random.default_rng(5)
        index = pd.date_range("2025-01-01", periods=600, freq="h")
        walk = pd.Series(50.0 + np.cumsum(rng.normal(0.0, 1.0, 600)), index=index)
        summary = forecast.walk_forward_validate(walk, horizons=(1,), n_splits=2, test_size=60).summary
        row = summary.iloc[0]
        self.assertTrue(np.isfinite(row["skill_rmse"]))
        self.assertEqual(bool(row["beats_persistence"]), bool(row["skill_rmse"] > 0))
        self.assertLess(row["skill_rmse"], 0.1)

    def test_missing_hours_are_tolerated(self):
        series = self.series.copy()
        series.iloc[[100, 101, 650]] = np.nan
        summary = forecast.walk_forward_validate(series, horizons=(1,), n_splits=2, test_size=72).summary
        # target 650 missing, and issue value 650 missing for target 651
        self.assertEqual(int(summary["n_test"].iloc[0]), 142)

    def test_argument_errors(self):
        with self.assertRaises(ValueError):
            forecast.walk_forward_validate(self.series, horizons=(), n_splits=2)
        with self.assertRaises(ValueError):
            forecast.walk_forward_validate(self.series, horizons=(1,), n_splits=0)
        with self.assertRaises(ValueError):
            forecast.walk_forward_validate(self.series, horizons=(1,), n_splits=5, test_size=200)
        with self.assertRaises(ValueError):
            forecast.walk_forward_validate(self.series.iloc[:150], horizons=(1,), n_splits=2, test_size=40)


class ForecasterTests(unittest.TestCase):
    def test_fit_and_predict(self):
        series = periodic_series()
        table = forecast.fit_forecaster(series, horizons=(24, 1, 6)).predict(series)
        self.assertEqual(table["horizon_h"].tolist(), [1, 6, 24])
        last = series.index[-1]
        self.assertTrue((table["issued_at"] == last).all())
        self.assertEqual(table["target_time"].tolist(), [last + pd.Timedelta(hours=h) for h in (1, 6, 24)])
        self.assertTrue((table["persistence"] == series.iloc[-1]).all())
        expected = 40.0 + 15.0 * np.sin(2.0 * np.pi * table["target_time"].dt.hour / 24.0)
        self.assertLess(np.abs(table["forecast"] - expected).max(), 4.0)

    def test_too_short_series(self):
        with self.assertRaises(ValueError):
            forecast.fit_forecaster(periodic_series(3), horizons=(1,))


if __name__ == "__main__":
    unittest.main()
