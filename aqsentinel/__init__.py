"""aqsentinel: tools for urban air-quality monitoring with low-cost sensors.

Modules:
    aqi        US EPA Air Quality Index from pollutant concentrations.
    calibrate  Field calibration of low-cost PM2.5 sensors.
    anomaly    Quality-assurance flags for sensor networks.
    forecast   Short-term PM2.5 forecasting with a persistence baseline.
    cli        Command-line interface to the four tools.

This is a research and educational toolkit. It is not an official AQI
reporting system or a regulatory-grade monitoring method.
"""

from aqsentinel.anomaly import QAConfig, run_qa
from aqsentinel.aqi import aqi_batch, compute_aqi, sub_index
from aqsentinel.calibrate import (
    apply_calibration,
    compare_models,
    fit_calibration,
    load_model,
    save_model,
)
from aqsentinel.forecast import fit_forecaster, walk_forward_validate

__version__ = "0.1.0"

__all__ = [
    "QAConfig",
    "__version__",
    "apply_calibration",
    "aqi_batch",
    "compare_models",
    "compute_aqi",
    "fit_calibration",
    "fit_forecaster",
    "load_model",
    "run_qa",
    "save_model",
    "sub_index",
    "walk_forward_validate",
]
