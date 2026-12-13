"""Load and serve 7-day point forecasts, in-stock ablation, CQR bands, and price scenarios."""

import json

import lightgbm as lgb
import mlflow.pyfunc
import numpy as np
import pandas as pd

from src.contracts import (
    BASELINE,
    CONDITIONAL_FEATURES,
    FORECAST_FEATURES,
    HORIZON,
    HORIZON_DAYS,
    MODEL_INPUTS,
    PRICE,
)

FORECAST = "forecast"
INSTOCK = "forecast_instock"
P10 = "p10"
P90 = "p90"
RAW_P10 = "p10_raw"
RAW_P90 = "p90_raw"
CONDITIONAL = "forecast_at_scenario_price"
REGULAR = "forecast_at_full_price"
LIFT = "scenario_lift"
PREDICTIONS = [BASELINE, FORECAST, INSTOCK, CONDITIONAL]


def raw_quantile_bands(q10, q90, inputs):
    """Predict sorted, nonnegative uncalibrated P10/P90 bounds."""
    low = np.asarray(q10.predict(inputs[FORECAST_FEATURES]), dtype="float64")
    high = np.asarray(q90.predict(inputs[FORECAST_FEATURES]), dtype="float64")
    lower = np.maximum(np.minimum(low, high), 0.0)
    upper = np.maximum(np.maximum(low, high), lower)
    return lower, upper


def predict_frame(forecast, instock, conditional, q10, q90, cqr_q, model_input):
    inputs = model_input[MODEL_INPUTS].astype("float64")
    if inputs.empty:
        raise ValueError("Provide at least one store-SKU feature row")
    if not np.isfinite(inputs[BASELINE]).all() or (inputs[BASELINE] < 0).any():
        raise ValueError("seasonal_naive must be finite and nonnegative")
    if not (inputs[PRICE] >= 0).all() or not inputs["activity"].isin([0, 1]).all():
        raise ValueError("price_fraction must be nonnegative and activity must be 0 or 1")
    if not inputs[HORIZON].isin(range(1, HORIZON_DAYS + 1)).all():
        raise ValueError("horizon must be an integer from 1 to 7")
    if np.isinf(inputs.to_numpy()).any():
        raise ValueError("Features cannot contain infinity")

    regular = inputs.assign(**{PRICE: 1.0})
    point = np.maximum(forecast.predict(inputs[FORECAST_FEATURES]), 0).astype("float64")
    instock_point = np.maximum(instock.predict(inputs[FORECAST_FEATURES]), 0).astype("float64")
    with_price = np.maximum(conditional.predict(inputs[CONDITIONAL_FEATURES]), 0).astype("float64")
    at_full_price = np.maximum(conditional.predict(regular[CONDITIONAL_FEATURES]), 0).astype(
        "float64"
    )

    raw_lower, raw_upper = raw_quantile_bands(q10, q90, inputs)
    q_expand = inputs[HORIZON].astype(int).map(cqr_q).to_numpy(dtype="float64")
    cal_lower = np.maximum(raw_lower - q_expand, 0.0)
    cal_upper = np.maximum(raw_upper + q_expand, cal_lower)

    return pd.DataFrame(
        {
            BASELINE: inputs[BASELINE],
            FORECAST: point,
            INSTOCK: instock_point,
            P10: cal_lower,
            P90: cal_upper,
            CONDITIONAL: with_price,
            REGULAR: at_full_price,
            LIFT: with_price - at_full_price,
        },
        index=inputs.index,
    )


class ForecastModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        self.forecast = lgb.Booster(model_file=context.artifacts["forecast"])
        self.instock = lgb.Booster(model_file=context.artifacts["instock"])
        self.conditional = lgb.Booster(model_file=context.artifacts["conditional"])
        self.q10 = lgb.Booster(model_file=context.artifacts["q10"])
        self.q90 = lgb.Booster(model_file=context.artifacts["q90"])
        with open(context.artifacts["calibration"], encoding="utf-8") as source:
            raw_cal = json.load(source)
        self.cqr_q = {int(k): float(v) for k, v in raw_cal["cqr_q"].items()}

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        return predict_frame(
            self.forecast,
            self.instock,
            self.conditional,
            self.q10,
            self.q90,
            self.cqr_q,
            model_input,
        )
