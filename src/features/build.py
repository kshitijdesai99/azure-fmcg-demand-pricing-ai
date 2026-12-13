"""Build calendar-aligned, point-in-time features from store-SKU daily Parquet."""

import argparse
import os
from functools import reduce
from operator import or_

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import DateType, DoubleType, IntegerType, LongType

from src.contracts import (
    BASELINE,
    DATE,
    HORIZON,
    HORIZON_DAYS,
    KEYS,
    ORIGIN,
    PREPARED,
    PRICE,
    STOCK,
    TARGET,
)

SCHEMA = dict.fromkeys(KEYS, LongType()) | {
    DATE: DateType(),
    TARGET: DoubleType(),
    PRICE: DoubleType(),
    STOCK: IntegerType(),
    "holiday": IntegerType(),
    "activity": IntegerType(),
}


def validate_movement(frame):
    actual = {field.name: field.dataType for field in frame.schema}
    invalid_columns = [name for name, dtype in SCHEMA.items() if actual.get(name) != dtype]
    if invalid_columns:
        raise ValueError(f"Missing or invalid movement columns: {', '.join(invalid_columns)}")

    invalid = reduce(or_, (F.col(name).isNull() for name in PREPARED))
    invalid |= (
        F.isnan(TARGET)
        | (F.col(TARGET) < 0)
        | (F.col(TARGET) == float("inf"))
        | F.isnan(PRICE)
        | (F.col(PRICE) < 0)
        | (F.col(PRICE) == float("inf"))
        | ~F.col(STOCK).between(0, 17)
        | ~F.col("holiday").isin(0, 1)
        | ~F.col("activity").isin(0, 1)
    )
    if frame.where(invalid).limit(1).count():
        raise ValueError("Movement contains missing or out-of-domain values")
    if frame.groupBy(*KEYS, DATE).count().where("count > 1").limit(1).count():
        raise ValueError("Movement contains duplicate store-SKU dates")
    if not frame.limit(1).count():
        raise ValueError("Movement is empty")


def make_features(frame):
    movement = frame.select(*PREPARED)
    history = movement.withColumn("_day", F.datediff(DATE, F.lit("1970-01-01")))
    ordered = Window.partitionBy(*KEYS).orderBy("_day")
    recent_week = ordered.rangeBetween(1 - HORIZON_DAYS, 0)
    recent_month = ordered.rangeBetween(-27, 0)

    def exact_lag(days):
        return F.max(TARGET).over(ordered.rangeBetween(-days, -days))

    # Each entry is the realized sale on target_date - 7. For h=7
    # this is the origin's sale. All entries are at or before the origin.
    seasonal = F.array(*(exact_lag(days) for days in range(HORIZON_DAYS - 1, -1, -1)))
    snapshots = history.select(
        *KEYS,
        F.col(DATE).alias(ORIGIN),
        F.col(TARGET).alias("sales_at_origin"),
        exact_lag(7).alias("sales_origin_lag_7"),
        exact_lag(14).alias("sales_origin_lag_14"),
        F.avg(TARGET).over(recent_week).alias("sales_mean_7"),
        F.avg(TARGET).over(recent_month).alias("sales_mean_28"),
        F.count(TARGET).over(recent_week).alias("history_days_7"),
        F.avg(STOCK).over(recent_week).alias("stockout_mean_7"),
        F.col(PRICE).alias("price_at_origin"),
        F.avg(PRICE).over(recent_month).alias("price_mean_28"),
        F.avg((F.col(PRICE) < 1).cast("double")).over(recent_week).alias("discount_rate_7"),
        seasonal.alias("_seasonal"),
    )

    # Close-of-Tuesday origins give non-overlapping Wednesday–Tuesday label windows.
    last_day = movement.agg(F.max(DATE).alias("_last_day"))
    forecasts = (
        snapshots.where(F.dayofweek(ORIGIN) == 3)
        .crossJoin(F.broadcast(last_day))
        .where(F.date_add(ORIGIN, HORIZON_DAYS) <= F.col("_last_day"))
        .withColumn(HORIZON, F.explode(F.sequence(F.lit(1), F.lit(HORIZON_DAYS))))
        .withColumn(DATE, F.date_add(ORIGIN, F.col(HORIZON)))
        .withColumn(BASELINE, F.element_at("_seasonal", F.col(HORIZON)))
        .drop("_seasonal", "_last_day")
    )
    # Label-side observations are for fitting and retrospective evaluation only.
    return (
        forecasts.join(movement, [*KEYS, DATE], "inner")
        .withColumn("weekday", F.dayofweek(DATE) - 1)
        .withColumn("month", F.month(DATE))
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Prepared Parquet path or URI")
    parser.add_argument("--output", required=True, help="New features Parquet path or URI")
    parser.add_argument("--master", help="Local master, such as local[*]. Omit in Synapse.")
    args = parser.parse_args()
    builder = SparkSession.builder.appName("fmcg-features")
    if args.master:
        builder = builder.master(args.master)
    if args.master and args.master.startswith("local"):
        builder = builder.config(
            "spark.sql.shuffle.partitions", os.getenv("SPARK_PARTITIONS", "12")
        )
    spark = builder.getOrCreate()
    try:
        movement = spark.read.parquet(args.input)
        validate_movement(movement)
        make_features(movement).write.mode("errorifexists").parquet(args.output)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
