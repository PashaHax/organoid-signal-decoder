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
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.kcl import TASKS, age_metrics, batch_folds, select_wells, task_label, well_features  # noqa: E402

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


MODELS = ("rf", "gb", "logreg")
RESULTS = Path("data/processed/kcl/results/full")


def classifier(kind: str = "rf", seed: int = 0):
    """Standard models on per-well features: random forest, gradient boosting, logistic regression."""
    if kind == "rf":
        clf = RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=seed, n_jobs=-1)
    elif kind == "gb":
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=seed)
    elif kind == "logreg":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000))
    else:
        raise ValueError(f"unknown model {kind!r}, use one of {MODELS}")
    return make_pipeline(SimpleImputer(strategy="median"), clf)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=TASKS, default="age")
    p.add_argument("--days", nargs="+", type=int, default=[6, 15, 22, 29])
    p.add_argument("--include-treated", action="store_true")
    p.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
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
    subjects = [w.subject for w in wells]
    feats = {"ours": np.stack([well_features(w.load()) for w in wells]),
             "axion": axion_features([w.session for w in wells])}
    print(f"task {args.task}: {len(wells)} wells, {len(levels)} classes {[str(v) for v in levels]}, "
          f"batches {sorted(map(str, set(batch)))}, seed {args.seed}")
    if len(set(batch)) < 2 and not args.final_test:
        sys.exit("need at least two batches for leave-one-batch-out")

    RESULTS.mkdir(parents=True, exist_ok=True)
    print(f"\n{'model':8} {'features':9} {'exact day':>9} {'within 1':>8} {'young/old':>9} {'ordering':>8} {'error d':>7}"
          if args.task == "age" else f"\n{'model':8} {'features':9} {'balanced accuracy':>17}")
    for model in args.models:
        for name, X in feats.items():
            proba = np.zeros((len(y), len(levels)))
            for _, test in batch_folds(batch, args.final_test):
                clf = classifier(model, args.seed).fit(X[~test], y[~test])
                cols = [levels.index(c) for c in clf.classes_]
                proba[np.ix_(test, cols)] = clf.predict_proba(X[test])
            if args.task == "age":
                m = age_metrics(y, proba, levels, subjects)
                print(f"{model:8} {name:9} {m['balanced_accuracy']:9.3f} {m['within_one_step']:8.3f} "
                      f"{m['early_late']:9.3f} {m['ordering']:8.3f} {m['mae_days']:7.1f}")
            else:
                pred = np.array(levels)[proba.argmax(1)]
                m = {"balanced_accuracy": float(balanced_accuracy_score(y, pred))}
                print(f"{model:8} {name:9} {m['balanced_accuracy']:17.3f}")
            tag = "final" if args.final_test else "dev"
            out = RESULTS / f"baseline_{args.task}_{model}_{name}_{tag}_seed{args.seed}.json"
            out.write_text(json.dumps({"method": f"baseline {model} ({name} features)", "task": args.task,
                                       "split": tag, "seed": args.seed, **m}, indent=1))
    print(f"\nchance: exact day {1 / len(levels):.2f}" + (", young/old 0.50, ordering 0.50" if args.task == "age" else ""))
    print(f"results saved in {RESULTS}/")


if __name__ == "__main__":
    main()
