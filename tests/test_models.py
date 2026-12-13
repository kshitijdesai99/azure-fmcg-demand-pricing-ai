import numpy as np
import pandas as pd
import pytest

from src.contracts import (
    BASELINE,
    DATE,
    FORECAST_FEATURES,
    HORIZON,
    HORIZON_DAYS,
    MODEL_INPUTS,
    ORIGIN,
    PRICE,
    STOCK,
    TARGET,
)
from src.models.scoring import (
    CONDITIONAL,
    FORECAST,
    INSTOCK,
    LIFT,
    P10,
    P90,
    REGULAR,
    predict_frame,
)
from src.models.train import (
    calibrate_cqr,
    calibrate_seasonal_residuals,
    fit_lgbm,
    split_origins,
)
from src.monitoring.report import (
    accuracy,
    band_accuracy,
    comparison,
    drift_reference,
    evaluate,
)


def make_synthetic_origin_panel(n_origins=6, n_series=25):
    rng = np.random.default_rng(42)
    base_origin = pd.Timestamp("2024-01-02")  # Tuesday
    rows = []
    for o_idx in range(n_origins):
        origin = base_origin + pd.Timedelta(days=7 * o_idx)
        for s_idx in range(n_series):
            for h in range(1, HORIZON_DAYS + 1):
                target_date = origin + pd.Timedelta(days=h)
                sn = float(rng.uniform(0.5, 5.0))
                rows.append(
                    {
                        "city_id": 1,
                        "store_id": 1,
                        "product_id": s_idx + 1,
                        ORIGIN: origin,
                        DATE: target_date,
                        HORIZON: h,
                        "sales_at_origin": sn * 0.9,
                        "sales_origin_lag_7": sn * 0.85,
                        "sales_origin_lag_14": sn * 0.8,
                        "sales_mean_7": sn,
                        "sales_mean_28": sn,
                        "history_days_7": 7.0,
                        "stockout_mean_7": float(rng.uniform(0, 2)),
                        "price_at_origin": 1.0,
                        "price_mean_28": 0.95,
                        "discount_rate_7": 0.2,
                        "weekday": int(target_date.dayofweek),
                        "month": int(target_date.month),
                        "holiday": 0,
                        PRICE: float(rng.choice([0.8, 1.0])),
                        "activity": int(rng.choice([0, 1])),
                        BASELINE: sn,
                        STOCK: int(rng.choice([0, 0, 2])),
                        TARGET: max(0.0, sn + float(rng.normal(0.0, 0.5))),
                    }
                )
    return pd.DataFrame(rows)


def test_split_origins_never_crosses_calendar_boundaries_and_requires_baseline():
    frame = make_synthetic_origin_panel(n_origins=6, n_series=2)
    first_origin = frame[ORIGIN].min()
    frame.loc[frame[ORIGIN] == first_origin, BASELINE] = np.nan
    train, val, cal, test = split_origins(frame.sample(frac=1, random_state=17))
    assert (train[ORIGIN].nunique(), val[ORIGIN].nunique(), cal[ORIGIN].nunique(), test[ORIGIN].nunique()) == (1, 1, 1, 2)
    assert train[DATE].max() < val[DATE].min()
    assert val[DATE].max() < cal[DATE].min()
    assert cal[DATE].max() < test[DATE].min()
    with pytest.raises(ValueError, match="unique"):
        split_origins(pd.concat([frame, frame.head(1)]))


def test_accuracy_fva_bands_and_drift_with_zero_sales():
    m = accuracy([1, 3], [2, 2])
    assert m["mae"] == 1.0 and m["wape"] == 0.5 and m["rmse"] == 1.0 and m["bias"] == 0.0
    assert accuracy([0, 0], [1, 0])["wape"] is None
    assert accuracy([4], [1])["bias"] == -3.0

    band = band_accuracy([1.0, 2.0, 3.0, 4.0], [1.5, 1.5, 2.5, 2.5], [3.5, 3.5, 3.5, 3.5])
    assert band["coverage_80"] == 0.5
    assert band["lower_miss_rate"] == 0.25
    assert band["upper_miss_rate"] == 0.25

    reference_data = pd.DataFrame({column: [1.0] * 100 for column in MODEL_INPUTS})
    scored = reference_data.assign(
        price_fraction=0.5,
        date="2024-06-12",
        observed_sales=0.0,
        stockout_hours=1,
        forecast=0.0,
        forecast_instock=0.0,
        forecast_at_scenario_price=1.0,
        p10=0.0,
        p90=1.0,
        p10_raw=0.0,
        p90_raw=1.0,
        sn_p10=0.0,
        sn_p90=1.0,
    )
    comp = comparison(scored)
    assert comp[FORECAST]["wape"] is None
    assert comp[FORECAST]["fva_wape"] is None

    report = evaluate(drift_reference(reference_data), scored)
    assert report["drift"][PRICE]["alert"]
    assert report["drift"][BASELINE]["psi"] == 0.0
    assert report["segments"]["stockout_positive"]["rows"] == len(scored)
    assert report["segments"]["in_stock"]["rows"] == 0
    assert report["segments"]["stockout_missing"]["rows"] == 0
    assert "cqr_calibrated" in report["bands"]


def test_prediction_keeps_discount_out_of_primary_forecast_and_changes_only_price():
    class PriceModel:
        def predict(self, data):
            if PRICE in data:
                return 10 * (2 - data[PRICE])
            return np.repeat(5.0, len(data))

    class ConstantModel:
        def __init__(self, val):
            self.val = val

        def predict(self, data):
            return np.repeat(self.val, len(data))

    request = pd.DataFrame({column: [1.0, 1.0] for column in MODEL_INPUTS})
    request[PRICE] = [0.8, 1.0]
    cqr_q = {h: 0.5 for h in range(1, HORIZON_DAYS + 1)}
    result = predict_frame(
        PriceModel(),
        ConstantModel(4.5),
        PriceModel(),
        ConstantModel(2.0),
        ConstantModel(8.0),
        cqr_q,
        request,
    )
    assert result[FORECAST].tolist() == [5.0, 5.0]
    assert result[INSTOCK].tolist() == [4.5, 4.5]
    assert result[P10].tolist() == [1.5, 1.5]
    assert result[P90].tolist() == [8.5, 8.5]
    assert result[CONDITIONAL].tolist() == [12.0, 10.0]
    assert result[REGULAR].tolist() == [10.0, 10.0]
    assert result[LIFT].tolist() == [2.0, 0.0]
    with pytest.raises(ValueError, match="price_fraction"):
        predict_frame(
            PriceModel(),
            ConstantModel(4.5),
            PriceModel(),
            ConstantModel(2.0),
            ConstantModel(8.0),
            cqr_q,
            request.assign(price_fraction=-0.1),
        )


def test_cqr_calibration_and_prediction_leakage_invariance():
    frame = make_synthetic_origin_panel(n_origins=6, n_series=30)
    train, val, cal, test = split_origins(frame)

    forecast = fit_lgbm(train, val, FORECAST_FEATURES)
    instock = fit_lgbm(train[train[STOCK] == 0], val[val[STOCK] == 0], FORECAST_FEATURES)
    conditional = fit_lgbm(train, val, [*FORECAST_FEATURES, PRICE, "activity"])
    q10 = fit_lgbm(train, val, FORECAST_FEATURES, objective="quantile", alpha=0.10)
    q90 = fit_lgbm(train, val, FORECAST_FEATURES, objective="quantile", alpha=0.90)

    cqr_q = calibrate_cqr(cal, q10, q90)
    sn_low, sn_high = calibrate_seasonal_residuals(cal)
    assert set(cqr_q.keys()) == set(range(1, HORIZON_DAYS + 1))
    assert set(sn_low.keys()) == set(range(1, HORIZON_DAYS + 1))
    assert all(v >= 0.0 for v in cqr_q.values())

    # Mutate target-week realized promo/discount/stockout/sales on one test origin;
    # primary point forecasts, in-stock ablation, and CQR bands must stay identical across h=1..7.
    sample_test = test[test[ORIGIN] == test[ORIGIN].max()].head(7).copy()
    mutated = sample_test.copy()
    mutated[TARGET] = 999.0
    mutated[PRICE] = 0.2
    mutated["activity"] = 1 - mutated["activity"]
    mutated[STOCK] = 16

    orig_pred = predict_frame(forecast, instock, conditional, q10, q90, cqr_q, sample_test)
    mut_pred = predict_frame(forecast, instock, conditional, q10, q90, cqr_q, mutated)

    for col in (BASELINE, FORECAST, INSTOCK, P10, P90):
        np.testing.assert_allclose(orig_pred[col], mut_pred[col], atol=0.0)
    assert (orig_pred[P10] <= orig_pred[P90]).all()
