"""Combine a network with the logistic regression baseline by averaging their class probabilities, per test well.

A fixed rule (weight 0.5 by default, chosen before any ensemble result): nothing is fitted on top
of the two models, so it can't overfit the development folds. The network's per-well
probabilities come from its saved results (finetune_kcl saves them under "per_well"); the
baseline's are recomputed exactly as in scripts/kcl_baseline.py (same wells, same folds). One
result per network seed goes to data/processed/kcl/results/full/, so summarize_kcl_results.py
lists the ensemble next to everything else.

Usage:
    python scripts/kcl_ensemble.py --network well_pretrained_frozen_enc_multi_exclfold
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kcl_baseline import RESULTS, classifier  # noqa: E402
from src.data.kcl import age_metrics, batch_folds, select_wells, well_features  # noqa: E402
from src.training.finetune_kcl import result_name  # noqa: E402


def baseline_proba(wells, levels) -> np.ndarray:
    """Logistic regression on our 9 features, leave-one-batch-out: (n_wells, n_levels)."""
    X = np.stack([well_features(w.load()) for w in wells])
    y = np.array([w.dpd for w in wells])
    batch = np.array([w.batch for w in wells])
    proba = np.zeros((len(y), len(levels)))
    for _, test in batch_folds(batch):
        clf = classifier("logreg").fit(X[~test], y[~test])
        proba[np.ix_(test, [levels.index(c) for c in clf.classes_])] = clf.predict_proba(X[test])
    return proba


def combine(net: np.ndarray, base: np.ndarray, weight: float) -> np.ndarray:
    """weight x network + (1 - weight) x baseline, rows renormalized."""
    p = weight * net + (1 - weight) * base
    return p / p.sum(1, keepdims=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--network", required=True, help="Result tag of the network, e.g. well_pretrained_frozen_enc_multi_exclfold")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--weight", type=float, default=0.5, help="Network share of the average (fixed in advance)")
    args = p.parse_args()

    wells = select_wells()  # development batches only; batch 3 stays reserved
    y = np.array([w.dpd for w in wells])
    levels = sorted(set(y))
    subjects = [w.subject for w in wells]
    base = baseline_proba(wells, levels)
    m = age_metrics(y, base, levels, subjects)
    print(f"baseline logreg: exact day {m['balanced_accuracy']:.3f}")
    for seed in args.seeds:
        net_result = json.loads((RESULTS / result_name("age", args.network, "dev", seed)).read_text())
        if net_result.get("split") != "dev" or "per_well" not in net_result:
            sys.exit(f"seed {seed}: no per-well development probabilities saved; re-run the network with the current code")
        by_session = {r["session"]: r["proba"] for r in net_result["per_well"]}
        missing = [w.session for w in wells if w.session not in by_session]
        if missing:
            sys.exit(f"seed {seed}: network has no prediction for {len(missing)} wells, e.g. {missing[:3]}")
        net = np.array([by_session[w.session] for w in wells])
        m = age_metrics(y, combine(net, base, args.weight), levels, subjects)
        out = {"method": f"ensemble {args.weight:g}/{1 - args.weight:g}: {net_result['method']} + baseline logreg (ours)",
               "task": "age", "split": "dev", "seed": seed, "network": args.network, "weight": args.weight, **m}
        name = f"ensemble_age_{args.network}_logreg_w{args.weight:g}_dev_seed{seed}.json"
        (RESULTS / name).write_text(json.dumps(out, indent=1))
        print(f"seed {seed}: exact day {m['balanced_accuracy']:.3f}, within one {m['within_one_step']:.3f}, "
              f"young/old {m['early_late']:.3f}, ordering {m['ordering']:.3f}, error {m['mae_days']:.1f} days -> {name}")


if __name__ == "__main__":
    main()
