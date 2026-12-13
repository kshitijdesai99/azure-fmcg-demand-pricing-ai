"""Fit and evaluate 7-day origin-cutoff LightGBM forecasts, in-stock ablation, and CQR bands."""

import argparse
import json
import math
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from mlflow.utils.proto_json_utils import dataframe_from_parsed_json

from src.contracts import (
    BASELINE,
    CONDITIONAL_FEATURES,
    DATE,
    FORECAST_FEATURES,
    HORIZON,
    HORIZON_DAYS,
    KEYS,
    MODEL_INPUTS,
    ORIGIN,
    PRICE,
    STOCK,
    TARGET,
)
from src.models.scoring import (
    LIFT,
    RAW_P10,
    RAW_P90,
    ForecastModel,
    predict_frame,
    raw_quantile_bands,
)
from src.monitoring.report import (
    SN_P10,
    SN_P90,
    band_comparison,
    comparison,
    drift_reference,
    evaluate,
    write_json,
)

SEED = 47
TEST_ORIGINS = 2
MODEL_REQUIREMENTS = [
    "lightgbm==4.7.0",
    "mlflow==3.9.0",
    "numpy==1.26.4",
    "pandas==2.2.3",
    "pyarrow==19.0.1",
]


def split_origins(features):
    """Split into disjoint 7-day origin blocks: train, validation, calibration, test."""
    frame = features.copy()
    frame[ORIGIN] = pd.to_datetime(frame[ORIGIN])
    frame[DATE] = pd.to_datetime(frame[DATE])
    frame = frame.sort_values([ORIGIN, DATE, *KEYS], kind="stable", ignore_index=True)
    if frame[ORIGIN].isna().any() or frame[DATE].isna().any():
        raise ValueError("Feature origin_date and date must be present")
    if frame.duplicated([ORIGIN, DATE, *KEYS]).any():
        raise ValueError("Feature rows must be unique per origin_date, date, and store-SKU")

    eligible = frame[frame[BASELINE].notna()]
    origins = np.sort(eligible[ORIGIN].unique())
    if len(origins) < TEST_ORIGINS + 3:
        raise ValueError("Need at least 5 distinct origins for train, val, calibration, and test")

    test_origins = origins[-TEST_ORIGINS:]
    cal_origin = origins[-(TEST_ORIGINS + 1)]
    val_origin = origins[-(TEST_ORIGINS + 2)]
    train_origins = origins[: -(TEST_ORIGINS + 2)]

    splits = (
        eligible[eligible[ORIGIN].isin(train_origins)],
        eligible[eligible[ORIGIN] == val_origin],
        eligible[eligible[ORIGIN] == cal_origin],
        eligible[eligible[ORIGIN].isin(test_origins)],
    )
    if any(split.empty for split in splits):
        raise ValueError("All splits require rows with a 7-day seasonal lag")
    return splits


def fit_lgbm(train, validation, columns, objective="regression", alpha=None):
    params = {
        "objective": objective,
        "metric": "mae" if objective == "regression" else "quantile",
        "n_estimators": 500,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 50,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "n_jobs": 4,
        "random_state": SEED,
        "verbose": -1,
    }
    if alpha is not None:
        params["alpha"] = alpha
    model = lgb.LGBMRegressor(**params)
    model.fit(
        train[columns],
        train[TARGET],
        eval_set=[(validation[columns], validation[TARGET])],
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )
    return model


def calibrate_cqr(calibration, q10, q90):
    """Estimate per-lead conformal expansion q_h on the completed calibration origin."""
    raw_lower, raw_upper = raw_quantile_bands(q10, q90, calibration[FORECAST_FEATURES])
    y = calibration[TARGET].to_numpy(dtype="float64")
    horizons = calibration[HORIZON].to_numpy(dtype=int)
    cqr_q = {}
    for h in range(1, HORIZON_DAYS + 1):
        mask = horizons == h
        scores = np.maximum(raw_lower[mask] - y[mask], np.maximum(y[mask] - raw_upper[mask], 0.0))
        n = len(scores)
        if n == 0:
            cqr_q[h] = 0.0
        else:
            rank = math.ceil(0.80 * (n + 1))
            cqr_q[h] = float(np.sort(scores)[min(rank, n) - 1])
    return cqr_q


def calibrate_seasonal_residuals(calibration):
    """Estimate per-lead empirical P10/P90 residuals for Seasonal Naive."""
    res = calibration[TARGET].to_numpy(dtype="float64") - calibration[BASELINE].to_numpy(
        dtype="float64"
    )
    horizons = calibration[HORIZON].to_numpy(dtype=int)
    low_q, high_q = {}, {}
    for h in range(1, HORIZON_DAYS + 1):
        mask = horizons == h
        low_q[h] = float(np.quantile(res[mask], 0.10)) if mask.any() else 0.0
        high_q[h] = float(np.quantile(res[mask], 0.90)) if mask.any() else 0.0
    return low_q, high_q


def score(frame, forecast, instock, conditional, q10, q90, cqr_q, sn_res_q):
    prediction = predict_frame(forecast, instock, conditional, q10, q90, cqr_q, frame)
    raw_lower, raw_upper = raw_quantile_bands(q10, q90, frame[FORECAST_FEATURES])
    sn_low_q, sn_high_q = sn_res_q
    horizons = frame[HORIZON].astype(int)
    sn = frame[BASELINE].to_numpy(dtype="float64")
    sn_lower = np.maximum(sn + horizons.map(sn_low_q).to_numpy(dtype="float64"), 0.0)
    sn_upper = np.maximum(sn + horizons.map(sn_high_q).to_numpy(dtype="float64"), sn_lower)

    scored = frame.join(prediction.drop(columns=BASELINE))
    scored[RAW_P10] = raw_lower
    scored[RAW_P90] = raw_upper
    scored[SN_P10] = sn_lower
    scored[SN_P90] = sn_upper
    return scored


def summarize_lift(train, test):
    prices = train.groupby(KEYS)[PRICE].agg(["min", "max"]).reset_index()
    discounted = test.loc[test[PRICE] < 1].merge(prices, on=KEYS, how="left")
    within_range = discounted[(discounted[PRICE] >= discounted["min"]) & (discounted["max"] >= 1)]
    return {
        "discounted_rows": int(len(discounted)),
        "discounted_rows_within_train_price_range": int(len(within_range)),
        "mean_scenario_lift_in_range": float(within_range[LIFT].mean())
        if len(within_range)
        else None,
    }


def describe(frame):
    return {
        "rows": int(len(frame)),
        "origins": int(frame[ORIGIN].nunique()),
        "origin_from": frame[ORIGIN].min().date().isoformat(),
        "origin_to": frame[ORIGIN].max().date().isoformat(),
        "date_from": frame[DATE].min().date().isoformat(),
        "date_to": frame[DATE].max().date().isoformat(),
    }


def save_model(output, example, forecast, instock, conditional, q10, q90, cqr_q):
    sample = example[MODEL_INPUTS].astype("float64").reset_index(drop=True)
    expected = predict_frame(forecast, instock, conditional, q10, q90, cqr_q, sample)
    signature = infer_signature(sample, expected)
    with TemporaryDirectory() as directory:
        temp_dir = Path(directory)
        artifacts = {}
        for name, model in (
            ("forecast", forecast),
            ("instock", instock),
            ("conditional", conditional),
            ("q10", q10),
            ("q90", q90),
        ):
            path = temp_dir / f"{name}.txt"
            model.booster_.save_model(str(path))
            artifacts[name] = str(path)
        cal_path = temp_dir / "calibration.json"
        write_json(cal_path, {"cqr_q": {str(k): v for k, v in cqr_q.items()}})
        artifacts["calibration"] = str(cal_path)

        mlflow.pyfunc.save_model(
            path=str(output / "model"),
            python_model=ForecastModel(),
            artifacts=artifacts,
            code_paths=[str(Path(__file__).resolve().parents[1])],
            signature=signature,
            input_example=sample,
            pip_requirements=MODEL_REQUIREMENTS,
        )
    request = {"input_data": json.loads(sample.to_json(orient="split", double_precision=15))}
    write_json(output / "smoke-request.json", request)
    reloaded = mlflow.pyfunc.load_model(str(output / "model"))
    request_rows = dataframe_from_parsed_json(
        request["input_data"], pandas_orient="split", schema=reloaded.metadata.get_input_schema()
    )
    actual = reloaded.predict(request_rows)
    np.testing.assert_allclose(actual, expected, atol=1e-6)


def run(features, output):
    if (output / "model").exists():
        raise FileExistsError(f"Use a new output directory. A model exists at {output / 'model'}")
    output.mkdir(parents=True, exist_ok=True)
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        mlflow.set_tracking_uri(f"sqlite:///{output.resolve() / 'mlflow.db'}")
        mlflow.set_experiment("fmcg-7day-origin-forecast")

    start_time = time.perf_counter()
    columns = [*KEYS, ORIGIN, DATE, TARGET, STOCK, *MODEL_INPUTS]
    frame = pd.read_parquet(features, columns=columns)
    train, validation, calibration, test = split_origins(frame)

    with mlflow.start_run() as tracked:
        forecast = fit_lgbm(train, validation, FORECAST_FEATURES)
        instock = fit_lgbm(
            train[train[STOCK] == 0], validation[validation[STOCK] == 0], FORECAST_FEATURES
        )
        conditional = fit_lgbm(train, validation, CONDITIONAL_FEATURES)
        q10 = fit_lgbm(train, validation, FORECAST_FEATURES, objective="quantile", alpha=0.10)
        q90 = fit_lgbm(train, validation, FORECAST_FEATURES, objective="quantile", alpha=0.90)

        cqr_q = calibrate_cqr(calibration, q10, q90)
        sn_res_q = calibrate_seasonal_residuals(calibration)

        val_score = score(validation, forecast, instock, conditional, q10, q90, cqr_q, sn_res_q)
        cal_score = score(calibration, forecast, instock, conditional, q10, q90, cqr_q, sn_res_q)
        test_score = score(test, forecast, instock, conditional, q10, q90, cqr_q, sn_res_q)

        reference = drift_reference(train)
        report = evaluate(reference, test_score)
        wall_seconds = round(time.perf_counter() - start_time, 2)

        summary = {
            "splits": {
                name: describe(split)
                for name, split in zip(
                    ("train", "validation", "calibration", "test"),
                    (train, validation, calibration, test),
                )
            },
            "excluded_without_seasonal_lag": int(
                len(frame) - len(train) - len(validation) - len(calibration) - len(test)
            ),
            "validation": comparison(val_score),
            "calibration": comparison(cal_score),
            "test": comparison(test_score),
            "test_bands": band_comparison(test_score),
            "test_slices": report["segments"],
            "cqr_q": {str(k): v for k, v in cqr_q.items()},
            "promo_scenario": summarize_lift(train, test_score),
            "trees": {
                "forecast": int(forecast.best_iteration_),
                "instock": int(instock.best_iteration_),
                "conditional": int(conditional.best_iteration_),
                "q10": int(q10.best_iteration_),
                "q90": int(q90.best_iteration_),
            },
            "wall_seconds": wall_seconds,
        }

        # One real discounted row exercises the scenario and matches the Azure smoke check.
        complete = test.dropna(subset=MODEL_INPUTS)
        discounted_example = complete[complete[PRICE] < 1].head(1)
        example = discounted_example if len(discounted_example) else test.head(1)
        save_model(output, example, forecast, instock, conditional, q10, q90, cqr_q)
        write_json(output / "metrics.json", summary)
        write_json(output / "drift-reference.json", reference)
        write_json(output / "monitoring.json", report)
        val_score.to_parquet(output / "validation-scored.parquet", index=False)
        test_score.to_parquet(output / "test-scored.parquet", index=False)

        mlflow.log_params(
            {
                "seed": SEED,
                "test_origins": TEST_ORIGINS,
                "horizon_days": HORIZON_DAYS,
                "seasonal_period_days": 7,
                **{f"{name}_trees": count for name, count in summary["trees"].items()},
            }
        )
        for partition in ("validation", "test"):
            mlflow.log_metrics(
                {
                    f"{partition}_{model}_{metric}": value
                    for model, metrics in summary[partition].items()
                    for metric, value in metrics.items()
                    if isinstance(value, (int, float))
                }
            )
        for name in ("metrics.json", "monitoring.json"):
            mlflow.log_artifact(str(output / name))
        mlflow.log_artifacts(str(output / "model"), artifact_path="model")
        print(f"MLflow run {tracked.info.run_id}")
        print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features", required=True, type=Path, help="Mounted features Parquet path"
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    run(args.features, args.output_dir)


if __name__ == "__main__":
    main()
