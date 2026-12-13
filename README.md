# Azure FMCG demand forecasting and promotion scenarios

Forecast 7-day daily observed sales (`h = 1..7`) from a frozen weekly Tuesday origin cutoff `T` for each store and SKU, compare against same-weekday Seasonal Naive (`y[T + h - 7]`), evaluate an in-stock LightGBM ablation (`stockout_hours = 0`), produce CQR-calibrated P10–P90 prediction bands, and estimate how a proposed discount changes the conditional model's forecast. The example uses anonymous fresh grocery FMCG SKUs from Dingdong-Inc's FreshRetailNet-50K.

## Held-out results

The benchmark evaluates 86,758 store-SKU-days across two disjoint 7-day Tuesday origins (`2024-06-11` and `2024-06-18`, target dates `2024-06-12` to `2024-06-25`). Every row has a seven-day sales lag, and all models are scored on those same rows.

### Point forecasts (overall holdout)

| Model | MAE | WAPE | RMSE | Mean bias | Bias (%) | FVA (WAPE pp) |
|---|---:|---:|---:|---:|---:|---:|
| Seasonal naive, `y[T+h-7]` | 0.4730 | 42.30% | 0.7878 | -0.0725 | -6.48% | 0.00 |
| Raw LightGBM, 7-day origin | 0.3918 | 35.04% | 0.6657 | -0.0544 | -4.87% | +7.26 |
| In-stock LightGBM (`stockout_hours = 0`) | 0.3924 | 35.10% | 0.6669 | -0.0215 | -1.92% | +7.21 |
| Conditional LightGBM (recorded price & activity) | 0.3847 | 34.41% | 0.6600 | -0.0501 | -4.48% | +7.89 |

### Stockout-aware and promo/regular slices (holdout)

| Slice | Rows | Naive WAPE | Raw LGBM WAPE | In-Stock LGBM WAPE | Raw LGBM Bias % | In-Stock LGBM Bias % |
|---|---:|---:|---:|---:|---:|---:|
| Promo (`price_fraction < 1`) | 49,393 | 38.74% | 32.84% | 32.58% | -9.73% | -6.73% |
| Regular (`price_fraction >= 1`) | 37,365 | 50.11% | 39.88% | 40.60% | +5.79% | +8.61% |
| In-stock (`stockout_hours = 0`) | 48,958 | 41.54% | 33.86% | 32.82% | -6.02% | -4.14% |
| Stockout positive (`stockout_hours > 0`) | 37,800 | 43.22% | 36.48% | 37.84% | -3.48% | +0.76% |
| Stockout missing | 0 | — | — | — | — | — |

On in-stock days, the in-stock LightGBM ablation improves WAPE by 1.04 percentage points over raw LightGBM (32.82% vs 33.86%, FVA +8.72 pp) and reduces underforecasting bias. On stockout-positive days, it predicts higher (less censored) demand (+0.76% vs -3.48% bias), which increases WAPE against censored observed sell-through.

### Calibrated P10–P90 bands (holdout)

| Band method | Mean pinball | Pinball P10 | Pinball P90 | 80% coverage | Lower miss | Upper miss | Mean width |
|---|---:|---:|---:|---:|---:|---:|---:|
| CQR calibrated LightGBM | 0.0919 | 0.0840 | 0.0997 | 79.22% | 8.21% | 12.57% | 1.1503 |
| Raw quantile LightGBM | 0.0920 | 0.0838 | 0.1002 | 76.16% | 9.98% | 13.86% | 1.0941 |
| Seasonal naive residual | 0.1346 | 0.1207 | 0.1486 | 77.06% | 9.75% | 13.19% | 1.1199 |

### Disjoint origin splits

| Split | Origins | Origin range | Target date range | Rows |
|---|---:|---|---|---:|
| Train | 8 | 2024-04-02 to 2024-05-21 | 2024-04-04 to 2024-05-28 | 340,835 |
| Validation (early stopping) | 1 | 2024-05-28 | 2024-05-29 to 2024-06-04 | 43,379 |
| Calibration (CQR & residual quantiles) | 1 | 2024-06-04 | 2024-06-05 to 2024-06-11 | 43,379 |
| Test (untouched holdout) | 2 | 2024-06-11 to 2024-06-18 | 2024-06-12 to 2024-06-25 | 86,758 |

At each Tuesday origin `T`, all seven horizons `T+1..T+7` are predicted from one frozen snapshot using only sales, discounts, and stockouts through `T` inclusive, plus target calendar fields (`weekday`, `month`, `holiday`). Target-week realized promo, discount, and stockout fields are excluded from `FORECAST_FEATURES` and used only for retrospective slicing and the separate conditional price-response scenario.

[Full metrics, per-horizon slices, and split details](reports/metrics.json) · [Holdout monitoring report](reports/monitoring.json)

## Dataset and promotion interpretation

The source is Dingdong-Inc's FreshRetailNet-50K under CC BY 4.0. The prepare command reads the publisher's 90-day `train.parquet` partition at revision `c374e85975c82816c495acfa904cc55ab14a47d3`, checks its SHA-256, projects eight columns and keeps series whose SHA-256 of `city_id:store_id:product_id` starts with `0` or `1`. This selects 6,197 store-SKU series and 557,730 observations without examining their sales. This project's train, validation, calibration, and test dates all come from that one publisher partition. The source's separate evaluation file is outside this benchmark. Products are anonymized and cannot be identified as beverages. The sales target counts normalized observed movement during both available and stockout periods. It measures neither physical units nor latent demand. [Publisher data card](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) · [Dataset paper](https://arxiv.org/abs/2505.16319) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The source price field is relative to full price. A value of 0.90 represents 10% off, and 1.00 represents full price. The pinned subset also contains five values above 1, which are retained as recorded and treated as undiscounted. The source contains no currency-denominated prices. The conditional model uses target-day price and activity as scenarios. Its benchmark feeds recorded target-day values to approximate access to a frozen promo plan. The source has no timestamped plan snapshots to verify what was known before the cutoff. Supply approved plan values for prospective scenario scoring.

The scenario reports the conditional prediction at a supplied price fraction minus the prediction at 1.00, holding the activity flag and historical features fixed. Among 49,393 discounted holdout rows, 29,355 had both prices inside that store-SKU's observed training price range. Their mean modeled difference was +0.2524 normalized sales per store-SKU-day. That range check is a coarse guard against extrapolation. Merchant targeting, seasonality, stock availability, and other confounders can still change the result. The difference is a model scenario, with no causal lift, profit or ROI interpretation.

## Architecture

```mermaid
flowchart LR
    A[Dingdong-Inc public Parquet] --> B[Validated store-SKU panel in ADLS Gen2]
    B --> C[Synapse Spark 3.5 feature job]
    C --> D[Feature Parquet in ADLS Gen2]
    D --> E[Synapse Serverless SQL inspection]
    D --> F[Azure ML CPU pipeline]
    F --> G[MLflow tracking and Azure ML model registry]
    G --> H[Managed Online Endpoint]
    F --> I[Accuracy and drift reports]
    J[Azure DevOps CI] --> F
```

## Run locally

Use Python 3.10 or 3.11 with Java 17. Set `JAVA_HOME` to Java 17. On macOS, LightGBM also needs `libomp`.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
export SPARK_LOCAL_IP=127.0.0.1

ruff check .
python -m pytest
python -m src.data.prepare --output data/movement.parquet
python scripts/synapse_features.py --master 'local[*]' \
  --input data/movement.parquet --output data/features-v2.parquet
python -m src.models.train --features data/features-v2.parquet --output-dir artifacts/local-v2
```

Choose a fresh feature output and training output for each rerun. Preparation caches the 102 MiB public file in `data/raw/`. Training writes an MLflow pyfunc model, named-column example request, metrics, drift reference, monitoring, and scored validation/test Parquet into the output directory. It logs metrics and model artifacts with MLflow and defaults to a SQLite tracking store for local runs.

```bash
python -m src.monitoring.report \
  --reference artifacts/local-v2/drift-reference.json \
  --scored artifacts/local-v2/test-scored.parquet \
  --output artifacts/local-v2/monitoring-replay.json

docker build -t fmcg-v1 .
docker run --rm fmcg-v1
```

For later monitoring runs, pass scored Parquet with the same input features, prediction columns and observed labels. The report tracks feature PSI relative to fixed training distributions, missing rates, accuracy, quantile band coverage/pinball, and discount/stockout/horizon segments. PSI ≥ 0.25 is a review threshold. [Hands-on model decision](docs/HANDS_ON_DECISION.md)

## Azure integration

Follow the approved cost window and teardown procedure in the [Azure infrastructure runbook](infra/README.md).

1. Run the local prepare command and upload the prepared Parquet folder to ADLS Gen2. Build the wheel with `python -m build --wheel`. The base wheel uses Synapse's bundled PySpark. Attach it as a workspace package to the Synapse Spark 3.5 pool and use `scripts/synapse_features.py` as the Spark job definition's Python file. Pass `--input abfss://<container>@<account>.dfs.core.windows.net/<movement-folder> --output abfss://<container>@<account>.dfs.core.windows.net/<new-features-folder>`. Omit `--master` on Synapse. The `scripts/submit-synapse.sh` wrapper uploads no data and takes the ADLS URI of the already uploaded entry point, then the prepared and output folder URIs. [Synapse Spark runtime](https://learn.microsoft.com/en-us/azure/synapse-analytics/spark/apache-spark-35-runtime) · [Workspace packages](https://learn.microsoft.com/en-us/azure/synapse-analytics/spark/apache-spark-manage-workspace-packages)
2. From Synapse Serverless SQL, with storage read access, check counts and dates in the feature folder using the query below.
3. Submit the CPU pipeline via `scripts/submit-aml.sh "$RESOURCE_GROUP" "$WORKSPACE" "$FEATURES_URI"`. The pipeline mounts the feature folder and invokes `python -m src.models.train --features <mounted-path> --output-dir <training-output>`. The AML job environment installs `.[azure]`. Follow the job's MLflow metrics and download the named training output with `az ml job download --name "$JOB" --output-name training --download-path artifacts/azure-run` in the target workspace.
4. Register `azureml://jobs/<job-name>/outputs/training/paths/model` as an `mlflow_model`. Deploy the version using the Managed Online Endpoint templates in `infra/`. Use `scripts/smoke-endpoint.sh` to register, deploy and invoke with the generated `smoke-request.json` from the same run. It contains `input_data` with `columns`, `index` and `data`. The result has the seven-day baseline, raw and in-stock point forecasts, CQR P10–P90 bands, predictions at the supplied and full prices, and their difference. Capture the response and use the infrastructure teardown workflow immediately after the smoke test. [Model registration](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-manage-models?view=azureml-api-2) · [MLflow managed endpoints](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-deploy-mlflow-models-online-endpoints)

```sql
SELECT COUNT_BIG(*) AS feature_rows, MIN([date]) AS first_day, MAX([date]) AS last_day
FROM OPENROWSET(
    BULK 'https://<account>.dfs.core.windows.net/<container>/<features-folder>/*.parquet',
    FORMAT = 'PARQUET'
) AS features;
```

## Verification status and live Azure evidence

- **Verified live in Azure (`eastasia`)**: Bicep IaC (`infra/main.bicep` in `rg-fmcg-smoke-20261214ea3`, `Succeeded`), Synapse Spark batch 0 (`small` pool), Azure ML `Standard_D4as_v4` training (`kind_basil_z49kcv9zfp`) + scale-to-zero, AML Model Registry (`fmcg-model` v1), and `scripts/teardown.sh` zero-resource teardown ([evidence directory](docs/evidence/)).
- **Verified locally (not live-deployed)**: `ruff check .`, 6/6 `pytest` (including 7-day origin cutoff and target-week leakage invariance across all 7 horizons), local v2 LightGBM + in-stock ablation + CQR holdout scorecard ([metrics](reports/metrics.json)), MLflow `pyfunc` `smoke-request.json` scoring, `scripts/smoke-endpoint.sh` (`bash -n` + mock `az` trace; live `az ml online-endpoint create` failed before `Standard_D2as_v4` deployment with `InferencingClientCallFailed` / `NotFound` and `RoleAssignmentExists`), and [azure-pipelines.yml](azure-pipelines.yml) (YAML-validated, ready to connect once an Azure DevOps org/project is configured).
