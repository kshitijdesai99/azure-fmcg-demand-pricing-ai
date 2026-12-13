# Choose a forecast for one operating use case

Run this after the local training steps in the README.

```bash
python -m src.models.inspect_errors \
  --scored artifacts/local-v2/validation-scored.parquet
```

The table compares Seasonal Naive (`y[T+h-7]`), Raw LightGBM, and In-Stock LightGBM (`stockout_hours = 0`) across four groups based on discount and observed stockout status. The stockout and discount labels characterize errors after the target week. They were unavailable to the primary forecasts at origin `T`. Bias is forecast minus actual. A negative value means the model underforecast that group.

Pick one operating objective, such as reducing typical order error, reducing censored underforecasting on in-stock items, or sizing safety stock with calibrated P10–P90 bands. Compare the errors and group sizes, then decide which forecasting approach you would pilot for that objective. Use the validation rows for this exercise so the published holdout stays fixed.

- **My decision**
- **Validation segment and numbers I used**
- **Operational trade-off I accept**
- **What result would change my mind**
