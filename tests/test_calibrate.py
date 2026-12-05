"""Tests of aqsentinel.calibrate on small synthetic collocation records."""

import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from aqsentinel import calibrate


def make_collocation(n: int = 400, seed: int = 1, humidity_effect: bool = True) -> pd.DataFrame:
    """Synthetic record: ref known, raw = 3 + 1.5*ref (+ 0.2*RH - 0.1*T) + noise."""
    rng = np.random.default_rng(seed)
    ref = rng.uniform(5.0, 80.0, n)
    rh = rng.uniform(30.0, 90.0, n)
    temp = rng.uniform(5.0, 30.0, n)
    raw = 3.0 + 1.5 * ref + rng.normal(0.0, 0.5, n)
    if humidity_effect:
        raw = raw + 0.2 * rh - 0.1 * temp
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-01-01", periods=n, freq="h"),
            "pm25_raw": raw,
            "pm25_ref": ref,
            "rh": rh,
            "temp_c": temp,
        }
    )


class MetricsTests(unittest.TestCase):
    def test_known_values(self):
        m = calibrate.regression_metrics([1.0, 2.0, 3.0, 4.0], [2.0, 2.0, 4.0, 4.0])
        self.assertAlmostEqual(m["bias"], 0.5)
        self.assertAlmostEqual(m["mae"], 0.5)
        self.assertAlmostEqual(m["rmse"], np.sqrt(0.5))
        self.assertAlmostEqual(m["r2"], 1.0 - 2.0 / 5.0)
        self.assertEqual(m["n"], 4)

    def test_perfect_and_constant(self):
        self.assertEqual(calibrate.regression_metrics([1, 2, 3], [1, 2, 3])["r2"], 1.0)
        self.assertTrue(np.isnan(calibrate.regression_metrics([2, 2, 2], [1, 2, 3])["r2"]))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            calibrate.regression_metrics([1, 2], [1])
        with self.assertRaises(ValueError):
            calibrate.regression_metrics([], [])
        with self.assertRaises(ValueError):
            calibrate.regression_metrics([1, np.nan], [1, 2])


class SplitTests(unittest.TestCase):
    def test_split_is_time_ordered_even_for_shuffled_input(self):
        data = make_collocation(100).sample(frac=1.0, random_state=3)
        train, test = calibrate.time_ordered_split(data, test_fraction=0.25)
        self.assertEqual((len(train), len(test)), (75, 25))
        self.assertLess(train["timestamp"].max(), test["timestamp"].min())
        self.assertTrue(train["timestamp"].is_monotonic_increasing)

    def test_split_errors(self):
        data = make_collocation(10)
        for fraction in (0.0, 1.0, -0.1, 0.01):
            with self.assertRaises(ValueError):
                calibrate.time_ordered_split(data, test_fraction=fraction)
        with self.assertRaises(ValueError):
            calibrate.time_ordered_split(data, time_col="when")


class FitTests(unittest.TestCase):
    def test_linear_recovers_coefficients(self):
        data = make_collocation(humidity_effect=False)
        result = calibrate.fit_calibration(data, "linear")
        coefs = result.model.coefficients()
        # raw = 3 + 1.5*ref  =>  ref = -2 + raw/1.5
        self.assertAlmostEqual(coefs["pm25_raw"], 1 / 1.5, delta=0.01)
        self.assertAlmostEqual(coefs["intercept"], -2.0, delta=0.3)
        self.assertEqual((result.n_train, result.n_test), (280, 120))
        self.assertLess(result.train_end, result.test_start)
        self.assertGreater(result.metrics_after["r2"], 0.99)
        self.assertLess(result.metrics_after["rmse"], result.metrics_before["rmse"])
        self.assertLess(abs(result.metrics_after["bias"]), 0.2)

    def test_mlr_recovers_humidity_and_temperature_terms(self):
        result = calibrate.fit_calibration(make_collocation(), "mlr")
        coefs = result.model.coefficients()
        # ref = (raw - 3 - 0.2*RH + 0.1*T) / 1.5
        self.assertAlmostEqual(coefs["pm25_raw"], 1 / 1.5, delta=0.01)
        self.assertAlmostEqual(coefs["rh"], -0.2 / 1.5, delta=0.01)
        self.assertAlmostEqual(coefs["temp_c"], 0.1 / 1.5, delta=0.01)
        self.assertGreater(result.metrics_after["r2"], 0.99)

    def test_mlr_beats_linear_when_humidity_matters(self):
        data = make_collocation()
        linear = calibrate.fit_calibration(data, "linear").metrics_after["rmse"]
        mlr = calibrate.fit_calibration(data, "mlr").metrics_after["rmse"]
        self.assertLess(mlr, linear)

    def test_random_forest_fits_and_is_reproducible(self):
        data = make_collocation()
        first = calibrate.fit_calibration(data, "rf")
        second = calibrate.fit_calibration(data, "rf")
        self.assertIsNone(first.model.coefficients())
        self.assertGreater(first.metrics_after["r2"], 0.95)
        self.assertEqual(first.metrics_after, second.metrics_after)

    def test_rows_with_missing_values_are_dropped(self):
        data = make_collocation()
        data.loc[[0, 5, 9], "pm25_ref"] = np.nan
        data.loc[7, "rh"] = np.nan
        self.assertEqual(calibrate.fit_calibration(data, "mlr").n_dropped, 4)
        self.assertEqual(calibrate.fit_calibration(data, "linear").n_dropped, 3)

    def test_custom_column_names(self):
        data = make_collocation().rename(columns={"pm25_raw": "sensor", "pm25_ref": "bam", "timestamp": "t"})
        result = calibrate.fit_calibration(data, "linear", raw_col="sensor", ref_col="bam", time_col="t")
        self.assertEqual(result.model.features, ["sensor"])

    def test_fit_errors(self):
        data = make_collocation()
        with self.assertRaises(ValueError):
            calibrate.fit_calibration(data, "svm")
        with self.assertRaises(ValueError):
            calibrate.fit_calibration(data.drop(columns="rh"), "mlr")
        with self.assertRaises(ValueError):
            calibrate.fit_calibration(data.head(10), "linear")
        with self.assertRaises(ValueError):
            calibrate.fit_calibration(data.drop(columns="timestamp"), "linear")

    def test_compare_models(self):
        table = calibrate.compare_models(make_collocation())
        self.assertEqual(table["model"].tolist(), ["uncalibrated", "linear", "mlr", "rf"])
        self.assertEqual(set(table.columns), {"model", "r2", "rmse", "mae", "bias", "n"})
        self.assertEqual(table["n"].nunique(), 1)
        rmse = table.set_index("model")["rmse"]
        self.assertLess(rmse["mlr"], rmse["uncalibrated"])


class PersistenceTests(unittest.TestCase):
    def test_save_load_apply_roundtrip(self):
        data = make_collocation()
        for kind in calibrate.MODEL_KINDS:
            model = calibrate.fit_calibration(data, kind).model
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "model.joblib"
                calibrate.save_model(model, path)
                loaded = calibrate.load_model(path)
            self.assertEqual((loaded.kind, loaded.features), (model.kind, model.features))
            np.testing.assert_allclose(loaded.predict(data), model.predict(data))

    def test_apply_adds_column_and_handles_missing_inputs(self):
        data = make_collocation()
        model = calibrate.fit_calibration(data, "mlr").model
        new = data[["timestamp", "pm25_raw", "rh", "temp_c"]].head(6).copy()
        new.loc[2, "rh"] = np.nan
        out = calibrate.apply_calibration(model, new, output_col="pm25_cal")
        self.assertNotIn("pm25_cal", new.columns)
        self.assertTrue(np.isnan(out["pm25_cal"].iloc[2]))
        self.assertEqual(int(out["pm25_cal"].notna().sum()), 5)
        with self.assertRaises(ValueError):
            calibrate.apply_calibration(model, new.drop(columns="temp_c"))

    def test_load_errors(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                calibrate.load_model(Path(folder) / "missing.joblib")
            other = Path(folder) / "other.joblib"
            joblib.dump({"something": "else"}, other)
            with self.assertRaises(ValueError):
                calibrate.load_model(other)


if __name__ == "__main__":
    unittest.main()
