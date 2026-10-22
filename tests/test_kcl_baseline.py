"""kcl_baseline scoring: the final test scores the reserved batch only; development is unchanged (bug fixed 2026-10-22)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from kcl_baseline import fold_metrics, fold_predictions  # noqa: E402

from src.data.kcl import age_metrics  # noqa: E402

DAYS = [6, 15, 22, 29]


def synthetic(batches=("1", "2", "3"), wells_per_batch=12, seed=0):
    """Wells recorded on every day; feature 0 rises with age, the rest is noise."""
    rng = np.random.default_rng(seed)
    X, y, batch, subjects = [], [], [], []
    for b in batches:
        for w in range(wells_per_batch):
            for k, d in enumerate(DAYS):
                X.append([k + rng.normal(0, 0.4), rng.normal(), rng.normal()])
                y.append(d)
                batch.append(b)
                subjects.append(f"P{b}_{w}")
    return np.array(X), np.array(y), np.array(batch), subjects


def test_final_test_scores_only_the_reserved_batch():
    X, y, batch, subjects = synthetic()
    proba, scored = fold_predictions(X, y, batch, DAYS, "logreg", 0, final_test=True)
    assert (scored == (batch == "3")).all()
    assert not proba[~scored].any()  # training rows are never predicted...
    m = fold_metrics("age", y, proba, scored, DAYS, subjects)
    assert m["n_wells"] == (batch == "3").sum() == 48  # ...and never scored
    direct = age_metrics(y[scored], proba[scored], DAYS, [s for s, k in zip(subjects, scored) if k])
    assert m == direct
    # the old behaviour scored every row: empty rows read as "day 6, expected day 0" and wreck the error in days
    old = age_metrics(y, proba, DAYS, subjects)
    assert old["n_wells"] == len(y) and old["mae_days"] > 3 * m["mae_days"]


def test_development_results_are_unchanged():
    X, y, batch, subjects = synthetic(batches=("1", "2"))
    proba, scored = fold_predictions(X, y, batch, DAYS, "logreg", 0)
    assert scored.all()  # leave-one-batch-out: every row is a test row of some fold
    assert fold_metrics("age", y, proba, scored, DAYS, subjects) == age_metrics(y, proba, DAYS, subjects)


def test_cell_line_task_also_scores_the_reserved_batch_only():
    X, y, batch, subjects = synthetic()
    lines = np.array(["A" if s.endswith(("0", "2", "4", "6", "8")) else "B" for s in subjects])
    X = X + (lines == "A")[:, None] * 2.0  # make the line learnable
    proba, scored = fold_predictions(X, lines, batch, ["A", "B"], "logreg", 0, final_test=True)
    m = fold_metrics("cell_line", lines, proba, scored, ["A", "B"], subjects)
    assert m["n_wells"] == 48 and m["balanced_accuracy"] > 0.9
