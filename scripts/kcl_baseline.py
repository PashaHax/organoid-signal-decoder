"""Baseline for KCL: predict a well label from per-well activity features, leave-one-batch-out.

Main task: developmental age (days post dissociation 6/15/22/29). Cell line is available
with --task cell_line but does not transfer across batches (see NOTES.md).

Two feature sets on the same wells and folds:
  ours    9 features computed from our spike trains (src/data/kcl.py)
  axion   the ~50 numeric well averages the KCL authors published (Axion Neural Metrics
          + MEA-NAP), as a reference for what well-engineered features can do
Each fold holds out one batch: those plates are never seen in training, but every
label in them is (batches 1 and 2 contain all six lines and all days). This is the
score the neural network has to beat.

Usage:
    python scripts/kcl_baseline.py                    # age, untreated wells, days 6-29
    python scripts/kcl_baseline.py --task cell_line --seed 1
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
from src.data.kcl import TASKS, batch_folds, select_wells, task_label, well_features, within_one_step  # noqa: E402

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


def classifier(seed: int = 0):
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=seed, n_jobs=-1))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=TASKS, default="age")
    p.add_argument("--days", nargs="+", type=int, default=[6, 15, 22, 29])
    p.add_argument("--include-treated", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--final-test", action="store_true",
                   help="Train on batches 1-2, test on reserved batch 3. Use once, for the final report.")
    args = p.parse_args()

    wells = select_wells(args.days, args.include_treated, final_test=args.final_test)
    if args.final_test:
        print("*** FINAL TEST: scoring the reserved batch. Don't tune anything on this result. ***")
    if not wells:
        sys.exit("no KCL wells in the spike cache yet (run build_kcl_cache.py, then build_spike_cache.py)")
    y = np.array([task_label(w, args.task) for w in wells])
    levels = sorted(set(y))
    batch = np.array([w.batch for w in wells])
    dpd = np.array([w.dpd for w in wells])
    feats = {"ours": np.stack([well_features(w.load()) for w in wells]),
             "axion": axion_features([w.session for w in wells])}
    print(f"task {args.task}: {len(wells)} wells, {len(levels)} classes {[str(v) for v in levels]}, "
          f"batches {sorted(map(str, set(batch)))}, seed {args.seed}")
    if len(set(batch)) < 2:
        sys.exit("need at least two batches for leave-one-batch-out")

    for name, X in feats.items():
        pred = np.empty_like(y)
        print(f"\n{name} features ({X.shape[1]}):")
        for fold, test in batch_folds(batch, args.final_test):
            pred[test] = classifier(args.seed).fit(X[~test], y[~test]).predict(X[test])
            print(f"  test {fold}: {test.sum():4d} wells, accuracy {accuracy_score(y[test], pred[test]):.2f}, "
                  f"balanced {balanced_accuracy_score(y[test], pred[test]):.2f}")
        extra = (f", within one time point {within_one_step(y, pred, levels):.2f}" if args.task == "age" else "")
        print(f"  all folds: accuracy {accuracy_score(y, pred):.2f}, balanced {balanced_accuracy_score(y, pred):.2f} "
              f"(chance ~{1 / len(levels):.2f}){extra}")
        print("  by day: " + ", ".join(f"day {d} {accuracy_score(y[dpd == d], pred[dpd == d]):.2f}"
                                       for d in sorted(set(dpd))))


if __name__ == "__main__":
    main()
