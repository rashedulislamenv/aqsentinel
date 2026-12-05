"""Tests of the command-line interface (every subcommand)."""

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from aqsentinel import cli

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"


def run_cli(*args: str) -> tuple[int, str, str]:
    """Call cli.main in-process and capture its output."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main([str(a) for a in args])
    return code, out.getvalue(), err.getvalue()


class CLITests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def test_aqi_single(self):
        code, out, _ = run_cli("aqi", "--pm25", "35.5", "--pm10", "154")
        self.assertEqual(code, 0)
        report = json.loads(out)
        self.assertEqual(report["aqi"], 101)
        self.assertEqual(report["dominant_pollutant"], "pm25")
        self.assertEqual(report["sub_indices"]["pm10"]["index"], 100)

    def test_aqi_batch_csv_and_json(self):
        csv_out = self.tmp / "aqi.csv"
        code, _, _ = run_cli("aqi", "--input", EXAMPLES / "daily_pollutants.csv", "--output", csv_out)
        self.assertEqual(code, 0)
        table = pd.read_csv(csv_out)
        self.assertEqual(len(table), 60)
        self.assertTrue({"aqi", "category", "dominant_pollutant", "aqi_pm25"} <= set(table.columns))

        json_in = self.tmp / "in.json"
        json_in.write_text(json.dumps([{"site": "x", "pm25": 9.0}, {"site": "y", "pm25": 55.4}]), encoding="utf-8")
        json_out = self.tmp / "out.json"
        code, _, _ = run_cli("aqi", "--input", json_in, "--output", json_out)
        self.assertEqual(code, 0)
        records = json.loads(json_out.read_text(encoding="utf-8"))
        self.assertEqual([r["aqi"] for r in records], [50, 150])

    def test_aqi_errors_return_code_2(self):
        for args in (("aqi",), ("aqi", "--pm25", "-1"), ("aqi", "--input", self.tmp / "none.csv"),
                     ("aqi", "--input", EXAMPLES / "daily_pollutants.csv", "--pm25", "3")):
            code, _, err = run_cli(*args)
            self.assertEqual(code, 2)
            self.assertTrue(err.startswith("error:"))

    def test_calibrate_fit_compare_apply(self):
        model = self.tmp / "model.joblib"
        report_path = self.tmp / "report.json"
        code, out, _ = run_cli("calibrate", "fit", "--input", EXAMPLES / "collocation.csv", "--model", "mlr",
                               "--model-out", model, "--report", report_path)
        self.assertEqual(code, 0)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(report, json.loads(out))
        self.assertEqual((report["n_train"], report["n_test"]), (1008, 432))
        self.assertLess(report["test_metrics_after"]["rmse"], report["test_metrics_before"]["rmse"])

        compare_out = self.tmp / "compare.csv"
        code, _, _ = run_cli("calibrate", "compare", "--input", EXAMPLES / "collocation.csv",
                             "--output", compare_out)
        self.assertEqual(code, 0)
        self.assertEqual(pd.read_csv(compare_out)["model"].tolist(), ["uncalibrated", "linear", "mlr", "rf"])

        applied = self.tmp / "applied.csv"
        code, _, _ = run_cli("calibrate", "apply", "--input", EXAMPLES / "sensor_network.csv",
                             "--model", model, "--output", applied)
        self.assertEqual(code, 0)
        table = pd.read_csv(applied)
        self.assertEqual(len(table), 8640)
        self.assertEqual(int(table["pm25_calibrated"].isna().sum()), 0)

        code, _, err = run_cli("calibrate", "apply", "--input", EXAMPLES / "daily_pollutants.csv",
                               "--model", model, "--output", applied)
        self.assertEqual(code, 2)
        self.assertIn("missing column", err)

    def test_anomaly(self):
        flags_out, summary_out = self.tmp / "flags.csv", self.tmp / "summary.json"
        code, out, _ = run_cli("anomaly", "--input", EXAMPLES / "sensor_network.csv",
                               "--flags-out", flags_out, "--summary-out", summary_out)
        self.assertEqual(code, 0)
        self.assertIn("S05", out)
        self.assertEqual(len(pd.read_csv(flags_out)), 8640)
        summary = {row["sensor_id"]: row for row in json.loads(summary_out.read_text(encoding="utf-8"))}
        self.assertEqual(summary["S02"]["n_stuck"], 12)

        neighbours = self.tmp / "neighbours.json"
        neighbours.write_text(json.dumps({"S05": ["S01", "S06", "S04"]}), encoding="utf-8")
        code, out, _ = run_cli("anomaly", "--input", EXAMPLES / "sensor_network.csv",
                               "--neighbours", neighbours, "--stuck-min-run", "20", "--valid-max", "100")
        self.assertEqual(code, 0)
        table = pd.read_fwf(io.StringIO(out)).set_index("sensor_id")
        self.assertEqual(table.loc["S02", "n_stuck"], 0)
        self.assertGreater(table.loc["S04", "n_range"], 5)

    def test_forecast_validate_and_predict(self):
        series = self.tmp / "series.csv"
        pd.read_csv(EXAMPLES / "collocation.csv").head(480)[["timestamp", "pm25_ref"]].to_csv(series, index=False)
        summary_out, folds_out = self.tmp / "summary.csv", self.tmp / "folds.csv"
        code, _, _ = run_cli("forecast", "validate", "--input", series, "--value-col", "pm25_ref",
                             "--horizons", "1,6", "--n-splits", "2", "--test-size", "48",
                             "--output", summary_out, "--folds-out", folds_out)
        self.assertEqual(code, 0)
        summary = pd.read_csv(summary_out)
        self.assertEqual(summary["horizon_h"].tolist(), [1, 6])
        self.assertEqual(summary["n_test"].tolist(), [96, 96])
        self.assertEqual(len(pd.read_csv(folds_out)), 4)

        ahead_out = self.tmp / "ahead.json"
        code, _, _ = run_cli("forecast", "predict", "--input", series, "--value-col", "pm25_ref",
                             "--horizons", "1,24", "--output", ahead_out)
        self.assertEqual(code, 0)
        records = json.loads(ahead_out.read_text(encoding="utf-8"))
        self.assertEqual([r["horizon_h"] for r in records], [1, 24])

        code, _, err = run_cli("forecast", "validate", "--input", series, "--value-col", "pm25_ref",
                               "--horizons", "48")
        self.assertEqual(code, 2)
        self.assertIn("horizons", err)

    def test_module_entry_point(self):
        completed = subprocess.run(
            [sys.executable, "-m", "aqsentinel.cli", "aqi", "--pm10", "154"],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(json.loads(completed.stdout)["aqi"], 100)


if __name__ == "__main__":
    unittest.main()
