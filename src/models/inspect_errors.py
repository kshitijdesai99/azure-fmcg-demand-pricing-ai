"""Compare validation errors by discount and observed stockout status."""

import argparse

import pandas as pd

from src.contracts import BASELINE, PRICE, STOCK, TARGET
from src.models.scoring import FORECAST, INSTOCK
from src.monitoring.report import accuracy


def inspect(frame):
    rows = []
    discounted = frame[PRICE] < 1
    stockout = frame[STOCK] > 0
    for label_discount in (False, True):
        for label_stockout in (False, True):
            segment = frame[(discounted == label_discount) & (stockout == label_stockout)]
            if len(segment):
                row = {
                    "discounted": label_discount,
                    "stockout": label_stockout,
                    "rows": len(segment),
                }
                for model, label in (
                    (BASELINE, "naive"),
                    (FORECAST, "lgbm"),
                    (INSTOCK, "instock"),
                ):
                    if model in segment:
                        metrics = accuracy(segment[TARGET], segment[model])
                        for metric in ("mae", "wape", "bias"):
                            row[f"{label}_{metric}"] = metrics[metric]
                rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scored", required=True, help="validation-scored.parquet from training")
    args = parser.parse_args()
    columns = [PRICE, STOCK, TARGET, BASELINE, FORECAST, INSTOCK]
    frame = pd.read_parquet(args.scored, columns=columns)
    print(inspect(frame).to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
