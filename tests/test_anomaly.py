"""Tests of aqsentinel.anomaly, including recovery of the injected faults."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from aqsentinel import anomaly

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
FLAG_OF_FAULT = {
    "stuck": "flag_stuck",
    "spike": "flag_spike",
    "out_of_range": "flag_range",
    "network_offset": "flag_network",
}


class RangeAndStuckTests(unittest.TestCase):
    def test_out_of_range(self):
        flags = anomaly.flag_out_of_range([-0.1, 0.0, 500.0, 1000.0, 1000.1, np.nan])
        self.assertEqual(flags.tolist(), [True, False, False, False, True, False])

    def test_stuck_flags_whole_run(self):
        values = [1.0, 2.0, 5.0, 5.0, 5.0, 5.0, 3.0, 7.0, 7.0, 7.0, 4.0]
        flags = anomaly.flag_stuck(values, min_run=4)
        self.assertEqual(flags.tolist(), [False, False, True, True, True, True, False, False, False, False, False])
        self.assertEqual(int(anomaly.flag_stuck(values, min_run=3).sum()), 7)

    def test_stuck_tolerance_and_missing(self):
        values = [10.0, 10.05, 10.1, 10.05, 20.0]
        self.assertEqual(int(anomaly.flag_stuck(values, min_run=4).sum()), 0)
        self.assertEqual(anomaly.flag_stuck(values, min_run=4, tolerance=0.06).tolist(),
                         [True, True, True, True, False])
        broken = [5.0, 5.0, np.nan, 5.0, 5.0]
        self.assertEqual(int(anomaly.flag_stuck(broken, min_run=3).sum()), 0)
        self.assertEqual(anomaly.flag_stuck([], min_run=3).size, 0)
        with self.assertRaises(ValueError):
            anomaly.flag_stuck(values, min_run=1)


class SpikeTests(unittest.TestCase):
    def test_robust_zscore_value(self):
        # window of 5 around index 2: [10, 12, 50, 14, 16] -> median 14, MAD 2
        z = anomaly.robust_zscore([10.0, 12.0, 50.0, 14.0, 16.0], window=5, min_mad=1.0)
        self.assertAlmostEqual(z[2], 0.6745 * (50.0 - 14.0) / 2.0)

    def test_min_mad_floor(self):
        z = anomaly.robust_zscore([5.0, 5.0, 8.0, 5.0, 5.0], window=5, min_mad=1.5)
        self.assertAlmostEqual(z[2], 0.6745 * 3.0 / 1.5)

    def test_single_spike_found_and_step_change_ignored(self):
        rng = np.random.default_rng(0)
        base = 30.0 + rng.normal(0.0, 2.0, 200)
        base[100:] += 40.0  # sustained level shift, not a spike
        base[50] += 80.0
        flags = anomaly.flag_spikes(base)
        self.assertEqual(np.flatnonzero(flags).tolist(), [50])

    def test_missing_values(self):
        values = np.full(30, np.nan)
        values[10] = 500.0
        self.assertFalse(anomaly.flag_spikes(values).any())
        with self.assertRaises(ValueError):
            anomaly.robust_zscore([1.0, 2.0, 3.0], window=4)


class NetworkTests(unittest.TestCase):
    def make_wide(self) -> pd.DataFrame:
        rng = np.random.default_rng(2)
        base = 40.0 + 10.0 * np.sin(np.arange(120) / 6.0)
        wide = pd.DataFrame(
            {name: base + rng.normal(0.0, 1.0, 120) for name in ("A", "B", "C", "D")},
            index=pd.date_range("2025-01-01", periods=120, freq="h"),
        )
        wide.loc[wide.index[30:50], "C"] += 60.0  # 20 h sustained offset
        wide.loc[wide.index[80:83], "D"] += 60.0  # 3 h only: shorter than min_duration
        return wide

    def test_sustained_offset_flagged_short_one_ignored(self):
        flags = anomaly.flag_network_outliers(self.make_wide(), min_duration=6)
        self.assertEqual(np.flatnonzero(flags["C"].to_numpy()).tolist(), list(range(30, 50)))
        self.assertFalse(flags[["A", "B", "D"]].to_numpy().any())

    def test_short_offset_flagged_when_duration_lowered(self):
        flags = anomaly.flag_network_outliers(self.make_wide(), min_duration=3)
        self.assertEqual(np.flatnonzero(flags["D"].to_numpy()).tolist(), [80, 81, 82])

    def test_neighbour_mapping(self):
        wide = self.make_wide()
        flags = anomaly.flag_network_outliers(wide, neighbours={"C": ["A"]}, min_neighbours=2)
        self.assertFalse(flags["C"].any())  # only one neighbour: not evaluated
        with self.assertRaises(ValueError):
            anomaly.flag_network_outliers(wide, neighbours={"C": ["Z"]})
        with self.assertRaises(ValueError):
            anomaly.flag_network_outliers(wide, neighbours={"C": ["A", "B", "C"]})


class RunQATests(unittest.TestCase):
    def test_config_validation(self):
        for kwargs in ({"valid_min": 5, "valid_max": 1}, {"stuck_min_run": 1}, {"spike_window": 4},
                       {"spike_threshold": 0}, {"network_min_duration": 0}):
            with self.assertRaises(ValueError):
                anomaly.QAConfig(**kwargs)

    def test_input_validation(self):
        good = pd.DataFrame({"timestamp": ["2025-01-01 00:00", "2025-01-01 01:00"],
                             "sensor_id": ["A", "A"], "pm25_raw": [1.0, 2.0]})
        with self.assertRaises(ValueError):
            anomaly.run_qa(good.drop(columns="sensor_id"))
        with self.assertRaises(ValueError):
            anomaly.run_qa(pd.concat([good, good]))
        with self.assertRaises(ValueError):
            anomaly.run_qa(good.head(0))

    def test_output_shape_and_missing_values(self):
        times = pd.date_range("2025-01-01", periods=48, freq="h")
        rng = np.random.default_rng(4)
        data = pd.concat(
            [pd.DataFrame({"timestamp": times, "sensor_id": s, "pm25_raw": 20 + rng.normal(0, 1, 48)})
             for s in ("B", "A", "C")], ignore_index=True)
        data.loc[3, "pm25_raw"] = np.nan
        flags, summary = anomaly.run_qa(data)
        self.assertEqual(list(flags.columns), ["timestamp", "sensor_id", "pm25_raw", "flag_range",
                                               "flag_stuck", "flag_spike", "flag_network", "flag_any"])
        self.assertEqual(len(flags), len(data))
        self.assertEqual(summary["sensor_id"].tolist(), ["A", "B", "C"])
        self.assertEqual(summary.set_index("sensor_id").loc["B", "n_missing"], 1)
        self.assertEqual(int(summary["n_flagged"].sum()), 0)


class InjectedFaultTests(unittest.TestCase):
    """The faults documented in examples/generate_sample_data.py must be found."""

    @classmethod
    def setUpClass(cls):
        cls.faults = pd.read_csv(EXAMPLES / "injected_faults.csv", parse_dates=["start", "end"])
        cls.flags, cls.summary = anomaly.run_qa(pd.read_csv(EXAMPLES / "sensor_network.csv"))

    def fault_rows(self, fault) -> pd.DataFrame:
        flags = self.flags
        return flags[(flags["sensor_id"] == fault.sensor_id)
                     & (flags["timestamp"] >= fault.start) & (flags["timestamp"] <= fault.end)]

    def test_every_injected_fault_hour_is_flagged_by_the_matching_check(self):
        self.assertEqual(len(self.faults), 9)
        for fault in self.faults.itertuples():
            rows = self.fault_rows(fault)
            self.assertGreater(len(rows), 0)
            column = FLAG_OF_FAULT[fault.fault_type]
            self.assertTrue(rows[column].all(), f"{fault.sensor_id} {fault.fault_type} {fault.start}")

    def test_range_stuck_and_network_flags_occur_only_at_injected_faults(self):
        injected = pd.Series(False, index=self.flags.index)
        for fault in self.faults.itertuples():
            injected.loc[self.fault_rows(fault).index] = True
        outside = self.flags[~injected]
        self.assertEqual(int(outside["flag_range"].sum()), 0)
        self.assertEqual(int(outside["flag_stuck"].sum()), 0)
        self.assertEqual(int(outside["flag_network"].sum()), 0)

    def test_fault_free_sensors_are_rarely_flagged(self):
        summary = self.summary.set_index("sensor_id")
        for sensor in ("S01", "S06"):
            self.assertLess(summary.loc[sensor, "pct_flagged"], 0.5)
        self.assertEqual(summary.loc["S02", "n_stuck"], 12)
        self.assertEqual(summary.loc["S04", "n_range"], 5)
        self.assertEqual(summary.loc["S05", "n_network"], 72)


if __name__ == "__main__":
    unittest.main()
