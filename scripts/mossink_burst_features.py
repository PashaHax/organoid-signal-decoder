"""Exploratory: do the literature's burst measures help tell Kleefstra from MELAS? Development lines only.

Plan, written before running: docs/experiments.md (2026-11-23, "Mossink: burst measures from the literature").
Logistic regression (the bar's settings) on the 9 features vs 9 + 5 burst measures, leave-one-line-out over the
14 development lines (and, secondary, leave-one-donor-out). The reserved lines are never loaded.

    python scripts/mossink_burst_features.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analysis.bursts import BURST_FEATURES, burst_features, shifted
from src.data.kcl import FEATURES, well_features
from src.training.mossink_disease import (CLASSES, RESERVED_LINES, baseline_model, line_bootstrap_diff, metrics,
                                          select_wells)

OUT = Path("data/processed/mossink/results_bursts/burst_features_dev.json")
DONORS = {"KS3": "donor KS3/Control9", "Control9": "donor KS3/Control9", "MELAS1": "donor MELAS1/Control2",
          "Control2": "donor MELAS1/Control2", "MELAS2": "donor MELAS2/Control4", "Control4": "donor MELAS2/Control4"}


def predict(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Out-of-fold class probabilities, holding out one group (line or donor) at a time."""
    proba = np.zeros((len(y), len(CLASSES)))
    for g in sorted(set(groups)):
        test = groups == g
        clf = baseline_model("logreg").fit(X[~test], y[~test])
        proba[np.ix_(np.flatnonzero(test), clf.classes_)] = clf.predict_proba(X[test])
    return proba


def ks_vs_melas(y: np.ndarray, proba: np.ndarray) -> float:
    """Among disease wells: share where the right disease beats the other one (control ignored)."""
    d = y > 0
    return float(((proba[d, 1:].argmax(1) + 1) == y[d]).mean())


def main() -> None:
    wells = select_wells()  # development lines only; duplicates and near-duplicates dropped
    lines = np.array([w.line for w in wells])
    assert not set(lines) & RESERVED_LINES, "reserved lines must not appear"
    y = np.array([CLASSES.index(w.condition) for w in wells])
    recs = [w.load() for w in wells]
    X9 = np.stack([well_features(r) for r in recs]).astype(np.float64)
    B = np.stack([burst_features(r) for r in recs])
    sets = {"9 features (bar)": X9, "9 + 5 burst measures": np.hstack([X9, B]), "5 burst measures alone": B}
    print(f"{len(wells)} development wells, {len(set(lines))} lines")

    # detector check: real vs circularly shifted trains (synchrony destroyed), network bursts per minute
    rng = np.random.default_rng(0)
    nbr_shift = np.array([burst_features(shifted(r, rng))[BURST_FEATURES.index("network_bursts_per_min")] for r in recs])
    nbr_real = B[:, BURST_FEATURES.index("network_bursts_per_min")]
    check = {c: {"real_median": float(np.median(nbr_real[y == k])), "shifted_median": float(np.median(nbr_shift[y == k]))}
             for k, c in enumerate(CLASSES)}
    print("network bursts per minute, median (real vs shifted):",
          {c: f"{v['real_median']:.2f} vs {v['shifted_median']:.2f}" for c, v in check.items()})
    medians = {c: {f: float(np.nanmedian(B[y == k, i])) for i, f in enumerate(BURST_FEATURES)} for k, c in enumerate(CLASSES)}
    print("burst measures, median by class:", json.dumps(medians, indent=None))

    out = {"plan": "docs/experiments.md (2026-11-23, Mossink: burst measures)", "n_wells": len(wells),
           "detector_check": check, "medians_by_class": medians, "splits": {}}
    donors = np.array([DONORS.get(l, l) for l in lines])
    for split, groups in (("leave-one-line-out", lines), ("leave-one-donor-out", donors)):
        res, preds = {}, {}
        for name, X in sets.items():
            proba = predict(X, y, groups)
            m = metrics(y, proba, lines)
            preds[name] = proba.argmax(1)
            res[name] = {"balanced_accuracy": m["balanced_accuracy"], "lines_right": m["lines_right"],
                         "n_lines": m["n_lines"], "control_vs_disease_auc": m["control_vs_disease_auc"],
                         "ks_vs_melas_accuracy": ks_vs_melas(y, proba),
                         "by_line": {k: v["voted"] for k, v in m["by_line"].items()}}
        for name in ("9 + 5 burst measures", "5 burst measures alone"):
            d, ci = line_bootstrap_diff(y, preds[name], preds["9 features (bar)"], lines)
            res[name]["minus_bar"], res[name]["minus_bar_ci95"] = d, ci
        out["splits"][split] = res
        print(f"\n{split}:")
        for name, r in res.items():
            vs = (f"  minus bar {r['minus_bar']:+.3f} [{r['minus_bar_ci95'][0]:+.3f}, {r['minus_bar_ci95'][1]:+.3f}]"
                  if "minus_bar" in r else "")
            print(f"  {name:24} balanced acc {r['balanced_accuracy']:.3f}  lines {r['lines_right']}/{r['n_lines']}  "
                  f"AUC {r['control_vs_disease_auc']:.3f}  KS-vs-MELAS {r['ks_vs_melas_accuracy']:.3f}{vs}")
        wrong = {name: sorted(k for k, v in r["by_line"].items() if CLASSES[0] != v and k.startswith("Control")
                              or (not k.startswith("Control") and v != ("kleefstra" if k.startswith("KS") else "melas")))
                 for name, r in res.items()}
        print("  lines wrong:", wrong)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
