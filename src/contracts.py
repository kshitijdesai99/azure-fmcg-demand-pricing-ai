"""Column names shared across data, features, training, and scoring."""

KEYS = ["city_id", "store_id", "product_id"]
DATE = "date"
ORIGIN = "origin_date"
HORIZON = "horizon"
HORIZON_DAYS = 7
TARGET = "observed_sales"
PRICE = "price_fraction"
STOCK = "stockout_hours"
PREPARED = KEYS + [DATE, TARGET, PRICE, STOCK, "holiday", "activity"]
BASELINE = "seasonal_naive"
FORECAST_FEATURES = [
    HORIZON,
    "sales_at_origin",
    "sales_origin_lag_7",
    "sales_origin_lag_14",
    "sales_mean_7",
    "sales_mean_28",
    "history_days_7",
    "stockout_mean_7",
    "price_at_origin",
    "price_mean_28",
    "discount_rate_7",
    "weekday",
    "month",
    "holiday",
]
MODEL_INPUTS = FORECAST_FEATURES + [PRICE, "activity", BASELINE]
CONDITIONAL_FEATURES = FORECAST_FEATURES + [PRICE, "activity"]
