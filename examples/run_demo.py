"""Run every aqsentinel tool on the SYNTHETIC sample data in this directory.

    python examples/run_demo.py [--out-dir DIR]

The sample CSV files are synthetic (see generate_sample_data.py), so the
numbers printed here illustrate how the tools behave; they say nothing about
real sensors or real air quality. Output files are written to ``--out-dir``,
or to a temporary directory that is removed afterwards.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # allows running without installing the package

from aqsentinel import anomaly, aqi, calibrate, forecast  # noqa: E402


def _show(table: pd.DataFrame) -> None:
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def demo_aqi(out_dir: Path) -> None:
    print("\n=== 1. aqi: US EPA AQI ===")
    single = aqi.compute_aqi({"pm25": 40.2, "pm10": 80, "o3": 0.061, "co": 1.2, "no2": 45})
    print(f"single sample: AQI {single.aqi} ({single.category}), dominant {single.dominant_pollutant}")
    print("sub-indices:", {name: sub.index for name, sub in single.sub_indices.items()})
    daily = aqi.aqi_batch(pd.read_csv(HERE / "daily_pollutants.csv"))
    daily.to_csv(out_dir / "daily_aqi.csv", index=False)
    print("batch, first 5 of", len(daily), "synthetic days:")
    _show(daily.head())
    print("days per category:", daily["category"].value_counts().to_dict())


def demo_calibrate(out_dir: Path) -> None:
    print("\n=== 2. calibrate: low-cost PM2.5 sensor vs reference ===")
    collocation = pd.read_csv(HERE / "collocation.csv")
    print("test-period metrics (last 30 % of the synthetic collocation record):")
    _show(calibrate.compare_models(collocation))
    result = calibrate.fit_calibration(collocation, "mlr")
    print("mlr coefficients:", {k: round(v, 4) for k, v in result.model.coefficients().items()})
    model_path = out_dir / "mlr_model.joblib"
    calibrate.save_model(result.model, model_path)
    network = pd.read_csv(HERE / "sensor_network.csv")
    calibrated = calibrate.apply_calibration(calibrate.load_model(model_path), network)
    calibrated.to_csv(out_dir / "network_calibrated.csv", index=False)
    print(
        "model saved, reloaded and applied to", len(calibrated), "network rows;",
        f"mean raw {calibrated['pm25_raw'].mean():.2f} -> mean calibrated "
        f"{calibrated['pm25_calibrated'].mean():.2f} ug/m3",
    )


def demo_anomaly(out_dir: Path) -> None:
    print("\n=== 3. anomaly: QA flags for the sensor network ===")
    flags, summary = anomaly.run_qa(pd.read_csv(HERE / "sensor_network.csv"))
    flags.to_csv(out_dir / "qa_flags.csv", index=False)
    summary.to_csv(out_dir / "qa_summary.csv", index=False)
    _show(summary)
    print("injected faults (from injected_faults.csv) and hours flagged by the matching check:")
    column = {"stuck": "flag_stuck", "spike": "flag_spike", "out_of_range": "flag_range",
              "network_offset": "flag_network"}
    for fault in pd.read_csv(HERE / "injected_faults.csv").itertuples():
        rows = flags[
            (flags["sensor_id"] == fault.sensor_id)
            & (flags["timestamp"] >= pd.Timestamp(fault.start))
            & (flags["timestamp"] <= pd.Timestamp(fault.end))
        ]
        found = int(rows[column[fault.fault_type]].sum())
        print(f"  {fault.sensor_id} {fault.fault_type:<14} {fault.start} .. {fault.end}: {found}/{len(rows)} h")


def demo_forecast(out_dir: Path) -> None:
    print("\n=== 4. forecast: gradient boosting vs persistence ===")
    collocation = pd.read_csv(HERE / "collocation.csv", parse_dates=["timestamp"])
    series = collocation.set_index("timestamp")["pm25_ref"]
    result = forecast.walk_forward_validate(series, horizons=(1, 3, 6, 12, 24), n_splits=5)
    result.summary.to_csv(out_dir / "forecast_validation.csv", index=False)
    print("walk-forward validation, 5 folds, errors in ug/m3:")
    _show(result.summary)
    losing = result.summary.loc[~result.summary["beats_persistence"], "horizon_h"].tolist()
    if losing:
        print(f"the model does NOT beat persistence (RMSE) at horizon(s): {losing} h")
    else:
        print("the model beats persistence (RMSE) at every tested horizon on this synthetic series")
    ahead = forecast.fit_forecaster(series, horizons=(1, 6, 24)).predict(series)
    ahead.to_csv(out_dir / "forecast_ahead.csv", index=False)
    print("forecast issued at the end of the series:")
    _show(ahead)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", help="directory for output files (default: temporary)")
    args = parser.parse_args()
    print("aqsentinel demo on SYNTHETIC data")
    with tempfile.TemporaryDirectory() as temporary:
        out_dir = Path(args.out_dir) if args.out_dir else Path(temporary)
        out_dir.mkdir(parents=True, exist_ok=True)
        demo_aqi(out_dir)
        demo_calibrate(out_dir)
        demo_anomaly(out_dir)
        demo_forecast(out_dir)
        if args.out_dir:
            print(f"\noutput files written to {out_dir}")
    print("\ndemo finished")


if __name__ == "__main__":
    main()
