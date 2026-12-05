"""Tests of aqsentinel.aqi against hand-computed breakpoint values."""

import math
import unittest

import pandas as pd

from aqsentinel import aqi


class SubIndexTests(unittest.TestCase):
    def assert_index(self, pollutant: str, concentration: float, expected: int) -> None:
        self.assertEqual(
            aqi.sub_index(pollutant, concentration).index, expected, f"{pollutant}={concentration}"
        )

    def test_pm25_breakpoints(self):
        for concentration, expected in [
            (0.0, 0), (9.0, 50), (9.1, 51), (35.4, 100), (35.5, 101), (55.4, 150),
            (55.5, 151), (125.4, 200), (125.5, 201), (225.4, 300), (225.5, 301), (325.4, 500),
        ]:
            self.assert_index("pm25", concentration, expected)

    def test_pm25_interior_values(self):
        # (100-51)/(35.4-9.1)*(12.0-9.1)+51 = 56.40 -> 56
        self.assert_index("pm25", 12.0, 56)
        # (50-0)/(9.0-0.0)*4.5 = 25.0 -> 25
        self.assert_index("pm25", 4.5, 25)
        # (150-101)/(55.4-35.5)*(45.0-35.5)+101 = 124.39 -> 124
        self.assert_index("pm25", 45.0, 124)

    def test_pm10_breakpoints(self):
        for concentration, expected in [
            (0, 0), (54, 50), (55, 51), (154, 100), (155, 101), (254, 150),
            (255, 151), (354, 200), (355, 201), (424, 300), (425, 301), (604, 500),
        ]:
            self.assert_index("pm10", concentration, expected)

    def test_o3_co_no2_breakpoints(self):
        for pollutant, concentration, expected in [
            ("o3", 0.054, 50), ("o3", 0.055, 51), ("o3", 0.070, 100), ("o3", 0.071, 101),
            ("o3", 0.085, 150), ("o3", 0.105, 200), ("o3", 0.106, 201), ("o3", 0.200, 300),
            ("co", 4.4, 50), ("co", 4.5, 51), ("co", 9.4, 100), ("co", 12.4, 150),
            ("co", 15.4, 200), ("co", 30.4, 300), ("co", 50.4, 500),
            ("no2", 53, 50), ("no2", 54, 51), ("no2", 100, 100), ("no2", 360, 150),
            ("no2", 649, 200), ("no2", 1249, 300), ("no2", 2049, 500),
        ]:
            self.assert_index(pollutant, concentration, expected)

    def test_truncation_not_rounding(self):
        self.assertEqual(aqi.truncate("pm25", 35.49), 35.4)
        self.assert_index("pm25", 35.49, 100)
        self.assert_index("pm25", 9.09, 50)
        self.assertEqual(aqi.truncate("pm10", 54.9), 54.0)
        self.assert_index("pm10", 54.9, 50)
        self.assertEqual(aqi.truncate("o3", 0.0709), 0.070)
        self.assert_index("o3", 0.0709, 100)
        self.assert_index("co", 4.49, 50)
        self.assert_index("no2", 53.9, 50)

    def test_index_rounds_half_up(self):
        # CO 2.2 ppm: 50/4.4*2.2 = 25.0; PM10 27: 50/54*27 = 25.0
        self.assert_index("co", 2.2, 25)
        self.assert_index("pm10", 27, 25)
        # PM2.5 0.1: 50/9*0.1 = 0.56 -> 1 ; PM2.5 0.9: 5.0 -> 5 ; 0.99 truncates to 0.9
        self.assert_index("pm25", 0.1, 1)
        self.assert_index("pm25", 0.99, 5)
        # PM10 300: (200-151)/(354-255)*(300-255)+151 = 173.27 -> 173
        self.assert_index("pm10", 300, 173)
        # NO2 77 ppb: (100-51)/(100-54)*(77-54)+51 = 75.5 -> 76 (half rounds up)
        self.assert_index("no2", 77, 76)

    def test_beyond_table_is_extrapolated_and_marked(self):
        inside = aqi.sub_index("pm25", 325.4)
        self.assertFalse(inside.beyond_table)
        beyond = aqi.sub_index("pm25", 425.3)
        # (500-301)/(325.4-225.5)*(425.3-225.5)+301 = 699
        self.assertEqual(beyond.index, 699)
        self.assertTrue(beyond.beyond_table)
        self.assertEqual(beyond.category, "Hazardous")
        ozone = aqi.sub_index("o3", 0.250)
        self.assertTrue(ozone.beyond_table)
        self.assertGreater(ozone.index, 300)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            aqi.sub_index("so2", 10)
        with self.assertRaises(ValueError):
            aqi.sub_index("pm25", -0.1)
        with self.assertRaises(ValueError):
            aqi.sub_index("pm25", math.nan)
        with self.assertRaises(ValueError):
            aqi.sub_index("pm25", math.inf)

    def test_category_names(self):
        for index, name in [
            (0, "Good"), (50, "Good"), (51, "Moderate"), (100, "Moderate"),
            (101, "Unhealthy for Sensitive Groups"), (150, "Unhealthy for Sensitive Groups"),
            (151, "Unhealthy"), (200, "Unhealthy"), (201, "Very Unhealthy"),
            (300, "Very Unhealthy"), (301, "Hazardous"), (500, "Hazardous"), (650, "Hazardous"),
        ]:
            self.assertEqual(aqi.category(index), name)
        with self.assertRaises(ValueError):
            aqi.category(-1)


class OverallAQITests(unittest.TestCase):
    def test_overall_is_maximum_with_dominant_pollutant(self):
        result = aqi.compute_aqi({"pm25": 35.5, "pm10": 154, "o3": 0.054, "co": 4.4, "no2": 53})
        self.assertEqual(result.aqi, 101)
        self.assertEqual(result.dominant_pollutant, "pm25")
        self.assertEqual(result.category, "Unhealthy for Sensitive Groups")
        self.assertEqual({k: v.index for k, v in result.sub_indices.items()},
                         {"pm25": 101, "pm10": 100, "o3": 50, "co": 50, "no2": 50})

    def test_missing_values_are_skipped(self):
        result = aqi.compute_aqi({"pm25": None, "pm10": 154, "o3": math.nan})
        self.assertEqual(result.aqi, 100)
        self.assertEqual(result.dominant_pollutant, "pm10")
        self.assertEqual(list(result.sub_indices), ["pm10"])

    def test_tie_uses_table_order(self):
        result = aqi.compute_aqi({"pm10": 54, "pm25": 9.0})
        self.assertEqual(result.aqi, 50)
        self.assertEqual(result.dominant_pollutant, "pm25")

    def test_no_values_raises(self):
        with self.assertRaises(ValueError):
            aqi.compute_aqi({})
        with self.assertRaises(ValueError):
            aqi.compute_aqi({"pm25": None})
        with self.assertRaises(ValueError):
            aqi.compute_aqi({"benzene": 1.0})

    def test_to_dict_is_json_serialisable(self):
        import json

        text = json.dumps(aqi.compute_aqi({"pm25": 12.0}).to_dict())
        self.assertIn('"aqi": 56', text)


class BatchTests(unittest.TestCase):
    def test_batch_columns_and_values(self):
        table = pd.DataFrame(
            {
                "date": ["d1", "d2", "d3"],
                "PM25": [9.0, 55.4, None],
                "pm10": [154, 54, None],
            }
        )
        out = aqi.aqi_batch(table)
        self.assertEqual(out["aqi_pm25"].tolist()[:2], [50, 150])
        self.assertEqual(out["aqi_pm10"].tolist()[:2], [100, 50])
        self.assertEqual(out["aqi"].tolist()[:2], [100, 150])
        self.assertEqual(out["dominant_pollutant"].tolist()[:2], ["pm10", "pm25"])
        self.assertEqual(out["category"].tolist()[:2], ["Moderate", "Unhealthy for Sensitive Groups"])
        self.assertTrue(pd.isna(out["aqi"].iloc[2]))
        self.assertTrue(pd.isna(out["category"].iloc[2]))
        self.assertEqual(out["date"].tolist(), ["d1", "d2", "d3"])
        self.assertNotIn("aqi", table.columns)

    def test_batch_errors(self):
        with self.assertRaises(ValueError):
            aqi.aqi_batch(pd.DataFrame({"so2": [1.0]}))
        with self.assertRaisesRegex(ValueError, "row 1"):
            aqi.aqi_batch(pd.DataFrame({"pm25": [1.0, -3.0]}))

    def test_table_structure(self):
        for name, entry in aqi.BREAKPOINTS.items():
            bands = entry["bands"]
            self.assertEqual(len(bands), 5 if name == "o3" else 6)
            flat = [float(v) for band in bands for v in band]
            self.assertEqual(flat, sorted(flat))
            step = float(entry["resolution"])
            for (_, hi), (lo, _) in zip(bands[:-1], bands[1:]):
                self.assertAlmostEqual(float(lo) - float(hi), step, places=9)


if __name__ == "__main__":
    unittest.main()
