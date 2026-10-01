"""Baseline for KCL: classify cell line from per-well activity features, leave-one-batch-out.

Two feature sets on the same wells and folds:
  ours    9 features computed from our spike trains (src/data/kcl.py)
  axion   the ~50 numeric well averages the KCL authors published (Axion Neural Metrics
          + MEA-NAP), as a reference for what well-engineered features can do
Each fold holds out one batch: those plates are never seen in training, but every cell
line in them is (batches 1 and 2 contain all six lines). This is the score the neural
network has to beat.

Usage:
    python scripts/kcl_baseline.py                    # untreated wells, days 6-29
    python scripts/kcl_baseline.py --days 6 15 22 29 37 --include-treated
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.pipeline import make_pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.kcl import select_wells, well_features  # noqa: E402

AXION_CSV = Path("data/raw/kcl/part1/Well_averages_developmenttimecourse_withNAP.csv")
LABEL_COLUMNS = {"recording_filename_well", "plate_number", "batch", "age_DPD", "well_id", "cell_line"}


def axion_features(sessions: list[str]) -> np.ndarray:
    with open(AXION_CSV) as fh:
        rows = {r["recording_filename_well"]: r for r in csv.DictReader(fh)}
    cols = [c for c in next(iter(rows.values())) if c not in LABEL_COLUMNS]

    def num(v):  # text, NA and Inf (the table has some) all become missing
        try:
            x = float(v)
        except (TypeError, ValueError):
            return np.nan
        return x if np.isfinite(x) else np.nan
    X = np.array([[num(rows.get(s, {}).get(c)) for c in cols] for s in sessions])
    keep = ~np.isnan(X).all(0)  # drop text / empty columns
    return X[:, keep]


def classifier():
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=0, n_jobs=-1))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--days", nargs="+", type=int, default=[6, 15, 22, 29])
    p.add_argument("--include-treated", action="store_true")
    args = p.parse_args()

    wells = select_wells(args.days, args.include_treated)
    if not wells:
        sys.exit("no KCL wells in the spike cache yet (run build_kcl_cache.py, then build_spike_cache.py)")
    y = np.array([w.cell_line for w in wells])
    batch = np.array([w.batch for w in wells])
    dpd = np.array([w.dpd for w in wells])
    feats = {"ours": np.stack([well_features(w.load()) for w in wells]),
             "axion": axion_features([w.session for w in wells])}
    has_axion = ~np.isnan(feats["axion"]).all(1)
    print(f"{len(wells)} wells, {len(set(y))} cell lines, batches {sorted(set(batch))}, days {sorted(set(dpd))}; "
          f"{has_axion.sum()} have published Axion features")
    if len(set(batch)) < 2:
        sys.exit("need at least two batches for leave-one-batch-out")

    for name, X in feats.items():
        sel = has_axion  # same wells for both feature sets
        pred = np.empty(len(y), dtype=object)
        print(f"\n{name} features ({X.shape[1]}):")
        for b in sorted(set(batch[sel])):
            test, train = sel & (batch == b), sel & (batch != b)
            pred[test] = classifier().fit(X[train], y[train]).predict(X[test])
            print(f"  hold out batch {b}: {test.sum():4d} wells, lines {sorted(map(str, set(y[test])))}, "
                  f"accuracy {accuracy_score(y[test], pred[test]):.2f}, "
                  f"balanced {balanced_accuracy_score(y[test], pred[test]):.2f}")
        print(f"  all folds: accuracy {accuracy_score(y[sel], pred[sel].astype(str)):.2f}, balanced "
              f"{balanced_accuracy_score(y[sel], pred[sel].astype(str)):.2f} (chance ~{1 / len(set(y)):.2f})")
        print("  by day: " + ", ".join(f"day {d} {accuracy_score(y[sel & (dpd == d)], pred[sel & (dpd == d)].astype(str)):.2f}"
                                       for d in sorted(set(dpd[sel]))))


if __name__ == "__main__":
    main()
