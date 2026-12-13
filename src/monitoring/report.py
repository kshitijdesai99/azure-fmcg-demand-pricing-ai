"""Report forecast accuracy, stockout-aware slices, quantile bands, and feature drift."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.contracts import BASELINE, DATE, HORIZON, HORIZON_DAYS, MODEL_INPUTS, PRICE, STOCK, TARGET
from src.models.scoring import P10, P90, PREDICTIONS, RAW_P10, RAW_P90

SN_P10 = "sn_p10"
SN_P90 = "sn_p90"


def accuracy(actual, prediction):
    actual = np.asarray(actual, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    if not len(actual) or actual.shape != prediction.shape:
        raise ValueError("Accuracy requires equal, nonempty actual and prediction arrays")
    if not np.isfinite(actual).all() or not np.isfinite(prediction).all():
        raise ValueError("Accuracy values must be finite")
    errors = prediction - actual
    absolute = np.abs(errors)
    denominator = float(np.abs(actual).sum())
    return {
        "rows": int(len(actual)),
        "sum_actual": float(actual.sum()),
        "mae": float(absolute.mean()),
        "wape": float(absolute.sum() / denominator) if denominator else None,
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "bias": float(errors.mean()),
        "bias_pct": float(errors.sum() / denominator) if denominator else None,
    }


def comparison(frame, models=None):
    models = models or PREDICTIONS
    results = {name: accuracy(frame[TARGET], frame[name]) for name in models if name in frame}
    baseline_wape = results.get(BASELINE, {}).get("wape")
    for name, metrics in results.items():
        if baseline_wape is not None and metrics["wape"] is not None:
            metrics["fva_wape"] = float(baseline_wape - metrics["wape"])
        else:
            metrics["fva_wape"] = None
    return results


def pinball_loss(actual, prediction, quantile):
    diff = actual - prediction
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1.0) * diff)))


def band_accuracy(actual, lower, upper):
    actual = np.asarray(actual, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    if not len(actual) or actual.shape != lower.shape or actual.shape != upper.shape:
        raise ValueError("Band accuracy requires equal, nonempty arrays")
    if not (np.isfinite(actual).all() and np.isfinite(lower).all() and np.isfinite(upper).all()):
        raise ValueError("Band accuracy values must be finite")
    p10_loss = pinball_loss(actual, lower, 0.10)
    p90_loss = pinball_loss(actual, upper, 0.90)
    return {
        "rows": int(len(actual)),
        "pinball_p10": p10_loss,
        "pinball_p90": p90_loss,
        "pinball_mean": float(0.5 * (p10_loss + p90_loss)),
        "coverage_80": float(np.mean((actual >= lower) & (actual <= upper))),
        "lower_miss_rate": float(np.mean(actual < lower)),
        "upper_miss_rate": float(np.mean(actual > upper)),
        "mean_width": float(np.mean(upper - lower)),
    }


def band_comparison(frame):
    pairs = {
        "cqr_calibrated": (P10, P90),
        "raw_quantile": (RAW_P10, RAW_P90),
        "seasonal_naive_residual": (SN_P10, SN_P90),
    }
    return {
        name: band_accuracy(frame[TARGET], frame[low], frame[high])
        for name, (low, high) in pairs.items()
        if low in frame and high in frame
    }


def slice_masks(frame):
    stock = frame[STOCK]
    discount = frame[PRICE] < 1
    masks = {
        "promo": discount,
        "regular": ~discount,
        "in_stock": stock == 0,
        "stockout_positive": stock > 0,
        "stockout_missing": stock.isna(),
    }
    if HORIZON in frame:
        for h in range(1, HORIZON_DAYS + 1):
            masks[f"horizon_{h}"] = frame[HORIZON] == h
    return masks


def distribution(values, edges):
    valid = values[np.isfinite(values)]
    # Give exact cut values their own buckets so discrete and constant
    # features flag changes on either side of their training support.
    indices = np.searchsorted(edges, valid, "left") + np.searchsorted(edges, valid, "right")
    counts = np.bincount(indices, minlength=2 * len(edges) + 1)
    counts = np.append(counts, len(values) - len(valid))  # A separate missing bucket.
    return ((counts + 0.5) / (counts.sum() + 0.5 * len(counts))).tolist()


def drift_reference(training):
    reference = {}
    for name in MODEL_INPUTS:
        values = training[name].to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        edges = (
            np.unique(np.quantile(finite, np.linspace(0, 1, 11))).tolist() if len(finite) else []
        )
        reference[name] = {"edges": edges, "proportions": distribution(values, edges)}
    return reference


def evaluate(reference, scored):
    if scored.empty:
        raise ValueError("Provide at least one scored row")
    drift = {}
    for name, bins in reference.items():
        values = scored[name].to_numpy(dtype=float)
        expected = np.asarray(bins["proportions"])
        observed = np.asarray(distribution(values, bins["edges"]))
        psi = float(np.sum((observed - expected) * np.log(observed / expected)))
        drift[name] = {
            "psi": psi,
            "alert": psi >= 0.25,
            "missing_rate": float((~np.isfinite(values)).mean()),
        }

    segments = {}
    for label, mask in slice_masks(scored).items():
        segment = scored[mask]
        entry = {"rows": int(len(segment))}
        if len(segment):
            entry["accuracy"] = comparison(segment)
            bands = band_comparison(segment)
            if bands:
                entry["bands"] = bands
        else:
            entry["sum_actual"] = 0.0
            entry["accuracy"] = None
        segments[label] = entry

    days = pd.to_datetime(scored[DATE])
    result = {
        "rows": int(len(scored)),
        "date_from": days.min().date().isoformat(),
        "date_to": days.max().date().isoformat(),
        "accuracy": comparison(scored),
        "segments": segments,
        "drift": drift,
    }
    overall_bands = band_comparison(scored)
    if overall_bands:
        result["bands"] = overall_bands
    return result


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument(
        "--scored", required=True, type=Path, help="Parquet with features and labels"
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = evaluate(json.loads(args.reference.read_text()), pd.read_parquet(args.scored))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)


if __name__ == "__main__":
    main()
