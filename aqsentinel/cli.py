"""Command-line interface: ``python -m aqsentinel.cli <tool> ...``.

Tools: ``aqi``, ``calibrate`` (``fit``, ``compare``, ``apply``), ``anomaly``
and ``forecast`` (``validate``, ``predict``). Tables are read and written as
CSV, or as JSON records when the file name ends in ``.json``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from aqsentinel import __version__, anomaly, aqi, calibrate, forecast


def read_table(path: str) -> pd.DataFrame:
    """Read a CSV file, or a JSON file holding a list of records."""
    file = Path(path)
    if not file.is_file():
        raise FileNotFoundError(f"input file not found: {file}")
    if file.suffix.lower() == ".json":
        with file.open(encoding="utf-8") as handle:
            content = json.load(handle)
        if isinstance(content, dict):
            content = [content]
        if not isinstance(content, list) or not all(isinstance(item, dict) for item in content):
            raise ValueError(f"{file}: expected a JSON object or a list of JSON objects")
        return pd.DataFrame.from_records(content)
    return pd.read_csv(file)


def write_table(table: pd.DataFrame, path: str) -> None:
    """Write a table as CSV, or as JSON records for a ``.json`` file name."""
    file = Path(path)
    if file.suffix.lower() == ".json":
        table.to_json(file, orient="records", date_format="iso", indent=2)
    else:
        table.to_csv(file, index=False)


def _print_json(content: Any) -> None:
    print(json.dumps(content, indent=2, default=str))


def _print_table(table: pd.DataFrame) -> None:
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def _load_series(args: argparse.Namespace) -> pd.Series:
    table = read_table(args.input)
    for column in (args.time_col, args.value_col):
        if column not in table.columns:
            raise ValueError(f"missing column {column!r} in {args.input}")
    index = pd.DatetimeIndex(pd.to_datetime(table[args.time_col]))
    return pd.Series(pd.to_numeric(table[args.value_col], errors="coerce").to_numpy(dtype=float), index=index)


def _parse_horizons(text: str) -> list[int]:
    try:
        return [int(part) for part in text.split(",") if part.strip()]
    except ValueError as exc:
        raise ValueError(f"horizons must be comma-separated integers, got {text!r}") from exc


# --------------------------------------------------------------------- aqi
def _run_aqi(args: argparse.Namespace) -> int:
    single = {name: getattr(args, name) for name in aqi.POLLUTANTS if getattr(args, name) is not None}
    if args.input and single:
        raise ValueError("use either --input or the pollutant options, not both")
    if args.input:
        result = aqi.aqi_batch(read_table(args.input))
        if args.output:
            write_table(result, args.output)
            print(f"wrote {len(result)} rows to {args.output}")
        else:
            _print_table(result)
        return 0
    if not single:
        raise ValueError("give --input or at least one of --pm25 --pm10 --o3 --co --no2")
    report = aqi.compute_aqi(single).to_dict()
    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    _print_json(report)
    return 0


# --------------------------------------------------------------- calibrate
def _column_options(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "raw_col": args.raw_col,
        "ref_col": args.ref_col,
        "rh_col": args.rh_col,
        "temp_col": args.temp_col,
        "time_col": args.time_col,
        "test_fraction": args.test_fraction,
    }


def _run_calibrate_fit(args: argparse.Namespace) -> int:
    result = calibrate.fit_calibration(read_table(args.input), args.model, **_column_options(args))
    calibrate.save_model(result.model, args.model_out)
    report = result.to_dict()
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    _print_json(report)
    return 0


def _run_calibrate_compare(args: argparse.Namespace) -> int:
    table = calibrate.compare_models(read_table(args.input), **_column_options(args))
    if args.output:
        write_table(table, args.output)
    _print_table(table)
    return 0


def _run_calibrate_apply(args: argparse.Namespace) -> int:
    model = calibrate.load_model(args.model)
    result = calibrate.apply_calibration(model, read_table(args.input), args.output_col)
    write_table(result, args.output)
    print(f"wrote {len(result)} rows to {args.output} ({model.kind} model, column {args.output_col})")
    return 0


# ----------------------------------------------------------------- anomaly
def _run_anomaly(args: argparse.Namespace) -> int:
    defaults = anomaly.QAConfig()
    overrides = {
        field.name: getattr(args, field.name)
        for field in dataclasses.fields(defaults)
        if getattr(args, field.name) is not None
    }
    config = dataclasses.replace(defaults, **overrides)
    neighbours = None
    if args.neighbours:
        with Path(args.neighbours).open(encoding="utf-8") as handle:
            neighbours = json.load(handle)
        if not isinstance(neighbours, dict):
            raise ValueError("--neighbours must be a JSON object: sensor -> list of sensors")
    flags, summary = anomaly.run_qa(
        read_table(args.input),
        time_col=args.time_col,
        sensor_col=args.sensor_col,
        value_col=args.value_col,
        config=config,
        neighbours=neighbours,
    )
    if args.flags_out:
        write_table(flags, args.flags_out)
    if args.summary_out:
        write_table(summary, args.summary_out)
    _print_table(summary)
    return 0


# ---------------------------------------------------------------- forecast
def _run_forecast_validate(args: argparse.Namespace) -> int:
    result = forecast.walk_forward_validate(
        _load_series(args), _parse_horizons(args.horizons), args.n_splits, args.test_size
    )
    if args.output:
        write_table(result.summary, args.output)
    if args.folds_out:
        write_table(result.by_fold, args.folds_out)
    if args.predictions_out:
        write_table(result.predictions, args.predictions_out)
    _print_table(result.summary)
    return 0


def _run_forecast_predict(args: argparse.Namespace) -> int:
    series = _load_series(args)
    table = forecast.fit_forecaster(series, _parse_horizons(args.horizons)).predict(series)
    if args.output:
        write_table(table, args.output)
    _print_table(table)
    return 0


# ------------------------------------------------------------------ parser
def _add_calibration_columns(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--raw-col", default="pm25_raw", help="raw sensor PM2.5 column, ug/m3")
    parser.add_argument("--ref-col", default="pm25_ref", help="reference PM2.5 column, ug/m3")
    parser.add_argument("--rh-col", default="rh", help="relative humidity column, %%")
    parser.add_argument("--temp-col", default="temp_c", help="temperature column, deg C")
    parser.add_argument("--time-col", default="timestamp", help="timestamp column")
    parser.add_argument("--test-fraction", type=float, default=0.3,
                        help="fraction of the record, taken from the end, used for testing")


def _add_series_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input", required=True, help="CSV or JSON file with an hourly series")
    parser.add_argument("--time-col", default="timestamp", help="timestamp column")
    parser.add_argument("--value-col", default="pm25", help="PM2.5 column, ug/m3")
    parser.add_argument("--horizons", default="1,3,6,12,24",
                        help="comma-separated forecast horizons in hours (1-24)")


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of the ``aqsentinel`` command."""
    parser = argparse.ArgumentParser(
        prog="aqsentinel",
        description="Air-quality tools for low-cost sensor networks (research/educational use).",
    )
    parser.add_argument("--version", action="version", version=f"aqsentinel {__version__}")
    tools = parser.add_subparsers(dest="tool", required=True)

    p_aqi = tools.add_parser("aqi", help="US EPA AQI from pollutant concentrations")
    p_aqi.add_argument("--pm25", type=float, help="24-hour PM2.5, ug/m3")
    p_aqi.add_argument("--pm10", type=float, help="24-hour PM10, ug/m3")
    p_aqi.add_argument("--o3", type=float, help="8-hour O3, ppm")
    p_aqi.add_argument("--co", type=float, help="8-hour CO, ppm")
    p_aqi.add_argument("--no2", type=float, help="1-hour NO2, ppb")
    p_aqi.add_argument("--input", help="batch mode: CSV or JSON with pollutant columns")
    p_aqi.add_argument("--output", help="output file (CSV/JSON table in batch mode, JSON otherwise)")
    p_aqi.set_defaults(func=_run_aqi)

    p_cal = tools.add_parser("calibrate", help="calibrate low-cost PM2.5 sensors")
    cal_actions = p_cal.add_subparsers(dest="action", required=True)
    p_fit = cal_actions.add_parser("fit", help="fit and save a calibration model")
    p_fit.add_argument("--input", required=True, help="collocation CSV or JSON")
    p_fit.add_argument("--model", choices=calibrate.MODEL_KINDS, default="mlr", help="model type")
    p_fit.add_argument("--model-out", required=True, help="joblib file to write the model to")
    p_fit.add_argument("--report", help="JSON file to write the evaluation report to")
    _add_calibration_columns(p_fit)
    p_fit.set_defaults(func=_run_calibrate_fit)
    p_compare = cal_actions.add_parser("compare", help="compare all model types on the test period")
    p_compare.add_argument("--input", required=True, help="collocation CSV or JSON")
    p_compare.add_argument("--output", help="CSV or JSON file for the metrics table")
    _add_calibration_columns(p_compare)
    p_compare.set_defaults(func=_run_calibrate_compare)
    p_apply = cal_actions.add_parser("apply", help="apply a saved model to raw data")
    p_apply.add_argument("--input", required=True, help="CSV or JSON with the model input columns")
    p_apply.add_argument("--model", required=True, help="joblib model file (only load trusted files)")
    p_apply.add_argument("--output", required=True, help="output CSV or JSON")
    p_apply.add_argument("--output-col", default="pm25_calibrated", help="name of the added column")
    p_apply.set_defaults(func=_run_calibrate_apply)

    p_anom = tools.add_parser("anomaly", help="QA flags for a sensor network")
    p_anom.add_argument("--input", required=True, help="long-format CSV or JSON of sensor readings")
    p_anom.add_argument("--time-col", default="timestamp", help="timestamp column")
    p_anom.add_argument("--sensor-col", default="sensor_id", help="sensor identifier column")
    p_anom.add_argument("--value-col", default="pm25_raw", help="measurement column")
    p_anom.add_argument("--flags-out", help="CSV or JSON file for the per-record flags")
    p_anom.add_argument("--summary-out", help="CSV or JSON file for the per-sensor summary")
    p_anom.add_argument("--neighbours", help="JSON file: sensor -> list of neighbouring sensors")
    for field in dataclasses.fields(anomaly.QAConfig):
        p_anom.add_argument(
            "--" + field.name.replace("_", "-"),
            dest=field.name,
            type=int if field.type == "int" else float,
            default=None,
            help=f"QA threshold (default {field.default})",
        )
    p_anom.set_defaults(func=_run_anomaly)

    p_fc = tools.add_parser("forecast", help="short-term PM2.5 forecast")
    fc_actions = p_fc.add_subparsers(dest="action", required=True)
    p_val = fc_actions.add_parser("validate", help="walk-forward validation against persistence")
    _add_series_options(p_val)
    p_val.add_argument("--n-splits", type=int, default=5, help="number of test blocks")
    p_val.add_argument("--test-size", type=int, default=None,
                       help="hours per test block (default: len // (2 * n_splits))")
    p_val.add_argument("--output", help="CSV or JSON file for the per-horizon summary")
    p_val.add_argument("--folds-out", help="CSV or JSON file for the per-fold metrics")
    p_val.add_argument("--predictions-out", help="CSV or JSON file for all validation forecasts")
    p_val.set_defaults(func=_run_forecast_validate)
    p_pred = fc_actions.add_parser("predict", help="fit on the whole series and forecast ahead")
    _add_series_options(p_pred)
    p_pred.add_argument("--output", help="CSV or JSON file for the forecast table")
    p_pred.set_defaults(func=_run_forecast_predict)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface and return the process exit code."""
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, FileNotFoundError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def main_aqi() -> int:
    """Entry point of ``aqsentinel-aqi``."""
    return main(["aqi", *sys.argv[1:]])


def main_calibrate() -> int:
    """Entry point of ``aqsentinel-calibrate``."""
    return main(["calibrate", *sys.argv[1:]])


def main_anomaly() -> int:
    """Entry point of ``aqsentinel-anomaly``."""
    return main(["anomaly", *sys.argv[1:]])


def main_forecast() -> int:
    """Entry point of ``aqsentinel-forecast``."""
    return main(["forecast", *sys.argv[1:]])


if __name__ == "__main__":
    sys.exit(main())
