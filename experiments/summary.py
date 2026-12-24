"""Seed-level percentile intervals for equally weighted independent runs."""

import csv
import json
from pathlib import Path
import numpy as np

folder = Path("reports")
cal = json.loads((folder / "calibration.json").read_text())
hedges = json.loads((folder / "hedges.json").read_text())["rows"]
numerics = json.loads((folder / "numerics.json").read_text())
metrics = ["mean", "std", "CVaR95", "CVaR99", "fees", "turnover", "stay", "entropic"]
models = list(cal["runs"][0]["rmse"])
policies = list(dict.fromkeys(row["policy"] for row in hedges))
groups = {}
for row in hedges:
    groups.setdefault((row["claim"], row["bp"], row["policy"]), []).append(row)


def interval(samples):
    x = np.array(samples)
    if len(x) != 3:
        raise ValueError("expected three seeds")
    idx = np.random.default_rng(2026).integers(0, len(x), (10000, len(x)))
    lo, hi = np.percentile(x[idx].mean(1), [2.5, 97.5], axis=0)
    return np.stack([x.mean(0), lo, hi], axis=-1)


def summary(key):
    return interval([r["metrics"] for r in groups[key]])


def calibration(model):
    errors = np.array([r["rmse"][model] for r in cal["runs"]])
    return interval(np.column_stack([errors, np.sqrt((errors**2).mean(1))]))


if __name__ == "__main__":
    with (folder / "hedging.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["claim", "bp", "policy"]
            + [m + s for m in metrics for s in ("", "_lo", "_hi")]
        )
        for key in groups:
            writer.writerow([*key, *summary(key).ravel()])
    with (folder / "rmse.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["model", "days", "bp", "lo", "hi"])
        for name in models:
            for day, stats in zip(cal["days"] + ["all"], calibration(name)):
                writer.writerow([name, day, *stats])
