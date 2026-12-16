"""Fit on 2000-2014, then compare predicted joint crashes with 2015 onwards."""

import json
import os
import platform
from pathlib import Path

import numpy as np

from .data import load
from .engine import estimate
from .fit import fit_normal, fit_t

TRAIN, TEST = ("2000-01-01", "2014-12-31"), "2015-01-01"
EVENTS = [(9, 0.02), (9, 0.03), (9, 0.04), (9, 0.05), (15, 0.05)]


def block_interval(hits, block=21, rounds=10000):
    """95% interval that resamples whole months, because crash days cluster."""
    rng, n = np.random.default_rng(42), len(hits)
    starts = rng.integers(0, n - block + 1, (rounds, int(np.ceil(n / block))))
    sums = np.r_[0, np.cumsum(hits)]
    return np.percentile((sums[starts + block] - sums[starts]).sum(1) / (starts.shape[1] * block), [2.5, 97.5])


def speed(model, k, x):
    cores = [1, 2, 4, 8, 16]
    cores = [c for c in cores if c <= os.cpu_count()]
    runs = {c: min(estimate(*model, k, x, 10_000_000, c, method="plain")["seconds"] for _ in range(3))
            for c in cores}
    return [{"threads": c, "seconds": s, "speedup": runs[1] / s, "million_trials_per_second": 10 / s}
            for c, s in runs.items()]


def main():
    returns = load()
    train, test = returns.loc[TRAIN[0]:TRAIN[1]], returns.loc[TEST:]
    models = {"normal": fit_normal(train), "student_t": fit_t(train)}
    report = {"train_days": len(train), "test_days": len(test), "test_end": str(test.index[-1].date()),
              "industries": returns.shape[1], "degrees_of_freedom": models["student_t"][2], "events": []}
    for k, x in EVENTS:
        train_hits = ((train < -x).sum(axis=1) >= k).to_numpy()
        hits = ((test < -x).sum(axis=1) >= k).to_numpy()
        row = {"at_least": k, "fall": x, "train_days": int(train_hits.sum()), "test_days": int(hits.sum()),
               "test_rate": float(hits.mean()), "test_ci95": block_interval(hits).tolist()}
        for name, model in models.items():
            result = estimate(*model, k, x)
            row[name] = {**result, "expected_test_days": result["probability"] * len(test)}
        report["events"].append(row)
    rare, plain = (estimate(*models["student_t"], 15, 0.05, 10_000_000, method=m) for m in ("importance", "plain"))
    report["rare_event"] = {"at_least": 15, "fall": 0.05, "plain": plain, "importance": rare,
                            "same_trials_variance_ratio": (plain["std_error"] / rare["std_error"]) ** 2}
    report["speed"] = {"cpu": platform.processor(), "runs": speed(models["student_t"], 9, 0.03)}
    Path("results").mkdir(exist_ok=True)
    Path("results/study.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    print(json.dumps(main(), indent=1))
