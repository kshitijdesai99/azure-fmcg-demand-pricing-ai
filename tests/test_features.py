import sys
from datetime import date, timedelta

import pytest
from pyspark.sql import SparkSession
from pyspark.sql.types import StructField, StructType

from src.contracts import BASELINE, FORECAST_FEATURES, HORIZON, HORIZON_DAYS, ORIGIN
from src.features.build import SCHEMA, make_features, validate_movement


@pytest.fixture(scope="module")
def spark(monkeypatch_module):
    monkeypatch_module.setenv("SPARK_LOCAL_IP", "127.0.0.1")
    monkeypatch_module.setenv("PYSPARK_PYTHON", sys.executable)
    session = (
        SparkSession.builder.master("local[2]")
        .appName("fmcg-tests")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "2")
        .getOrCreate()
    )
    yield session
    session.stop()


@pytest.fixture(scope="module")
def monkeypatch_module():
    with pytest.MonkeyPatch.context() as patch:
        yield patch


def movement(spark, rows):
    return spark.createDataFrame(
        rows, StructType([StructField(name, dtype) for name, dtype in SCHEMA.items()])
    )


def test_features_never_use_target_week_outcomes_across_all_horizons(spark):
    # 2024-01-01 is Monday; 2024-01-16 is Tuesday (origin T with 15 days prior history).
    first = date(2024, 1, 1)
    origin = date(2024, 1, 16)
    rows = [
        (1, 1, 1, first + timedelta(days=day), float(day + 1), 0.9, day % 3, 0, 1)
        for day in range(25)
    ]
    # Mutate all target-week (date > origin) realized sales, price, stockout, and activity.
    changed = [
        (*row[:4], 999.0, 0.4, 15, row[7], 0) if row[3] > origin else row for row in rows
    ]

    predicate = f"{ORIGIN} = DATE '{origin.isoformat()}'"
    original = (
        make_features(movement(spark, rows)).where(predicate).orderBy(HORIZON).collect()
    )
    altered = (
        make_features(movement(spark, changed)).where(predicate).orderBy(HORIZON).collect()
    )

    assert len(original) == HORIZON_DAYS
    assert len(altered) == HORIZON_DAYS
    for orig_row, alt_row in zip(original, altered):
        assert [orig_row[name] for name in FORECAST_FEATURES] == [
            alt_row[name] for name in FORECAST_FEATURES
        ]
        assert orig_row[BASELINE] == alt_row[BASELINE]
        assert alt_row.observed_sales == 999.0

    # Verify seasonal_naive for h=1..7 equals y[origin + h - 7].
    assert [row[BASELINE] for row in original] == [float(9 + h) for h in range(1, 8)]
    assert original[0].sales_at_origin == 16.0
    assert original[0].sales_origin_lag_7 == 9.0
    assert original[0].sales_origin_lag_14 == 2.0


def test_prepared_schema_and_key_validation(spark):
    row = (1, 2, 3, date(2024, 1, 1), 1.0, 0.9, 0, 0, 1)
    valid = movement(spark, [row])
    validate_movement(valid)
    with pytest.raises(ValueError, match="invalid movement columns: price_fraction"):
        validate_movement(valid.drop("price_fraction"))
    with pytest.raises(ValueError, match="duplicate"):
        validate_movement(movement(spark, [row, row]))
    with pytest.raises(ValueError, match="out-of-domain"):
        validate_movement(valid.withColumn("price_fraction", valid.price_fraction * -1))
