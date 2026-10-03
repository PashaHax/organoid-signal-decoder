"""Why do the networks lose to the baseline on KCL age? Two checks with the logistic regression baseline (no training).

1. Window length: the baseline's 9 features computed per window (5 s like the networks, 30 s,
   whole recording), with log-probabilities averaged over each well's windows the way
   finetune_kcl averages logits. Also how many spikes a 5 s window holds on each day.
2. Feature groups on whole recordings: rate features only (roughly what the networks get from
   their per-unit average-rate input) vs timing features only (ISI regularity, bursts,
   population Fano factor, network bursts, synchrony).

Same wells (development batches only), folds and age measures as scripts/kcl_baseline.py.
Takes a few minutes on a CPU.

Usage:
    python scripts/kcl_window_diagnostic.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kcl_baseline import classifier  # noqa: E402
from src.data.kcl import FEATURES, age_metrics, batch_folds, select_wells, well_features  # noqa: E402
from src.data.spike_format import SpikeRecording  # noqa: E402

RATE_FEATURES = ["n_active", "log_well_rate", "log_mean_active_rate", "log_max_rate"]


def windows(rec: SpikeRecording, length: float | None) -> list[SpikeRecording]:
    """Non-overlapping windows of `length` seconds as recordings of their own (None = whole recording)."""
    if length is None:
        return [rec]
    out = []
    for t0 in np.arange(0, rec.duration_s - length + 1e-9, length):
        st = [s[(s >= t0) & (s < t0 + length)] - t0 for s in rec.spike_times]
        out.append(SpikeRecording(st, float(length), rec.meta, rec.positions_um))
    return out


def score(feats: list[np.ndarray], y, batch, subjects, levels) -> str:
    """feats[i]: (n_windows, n_features) for well i. Leave-one-batch-out, log-probs averaged per well."""
    proba = np.zeros((len(y), len(levels)))
    for _, test in batch_folds(batch):
        tr = np.flatnonzero(~test)
        clf = classifier("logreg").fit(np.concatenate([feats[i] for i in tr]),
                                       np.concatenate([[y[i]] * len(feats[i]) for i in tr]))
        cols = [levels.index(c) for c in clf.classes_]
        for i in np.flatnonzero(test):
            lp = np.log(np.clip(clf.predict_proba(feats[i]), 1e-12, 1)).mean(0)
            proba[i, cols] = np.exp(lp - lp.max()) / np.exp(lp - lp.max()).sum()
    m = age_metrics(y, proba, levels, subjects)
    pred = np.array(levels)[proba.argmax(1)]
    by_day = "/".join(f"{(pred[y == d] == d).mean():.2f}" for d in levels)
    return (f"{m['balanced_accuracy']:9.3f} {m['within_one_step']:8.3f} {m['early_late']:9.3f} "
            f"{m['ordering']:8.3f} {m['mae_days']:7.1f}  {by_day}")


def main() -> None:
    wells = select_wells()  # development batches only; batch 3 stays reserved
    recs = [w.load() for w in wells]
    y = np.array([w.dpd for w in wells])
    batch = np.array([w.batch for w in wells])
    subjects = [w.subject for w in wells]
    levels = sorted(set(y))
    print(f"{len(wells)} wells, batches {sorted(map(str, set(batch)))}")

    print("\nSpikes per 5 s window (all electrodes of a well):")
    print(f"{'day':>4} {'median':>7} {'mean':>7} {'empty':>7} {'< 10':>7}")
    for d in levels:
        n = np.concatenate([[sum(len(s) for s in w.spike_times) for w in windows(r, 5.0)]
                            for r, yy in zip(recs, y) if yy == d])
        print(f"{d:>4} {np.median(n):7.0f} {n.mean():7.1f} {100 * (n == 0).mean():6.1f}% {100 * (n < 10).mean():6.1f}%")

    header = f"{'exact day':>9} {'within 1':>8} {'young/old':>9} {'ordering':>8} {'error d':>7}  day {'/'.join(map(str, levels))}"
    print(f"\n1. Window length (all 9 features)\n{'window':>12} {header}")
    for length in (5.0, 30.0, None):
        feats = [np.stack([well_features(w) for w in windows(r, length)]) for r in recs]
        print(f"{'whole' if length is None else f'{length:.0f} s':>12} {score(feats, y, batch, subjects, levels)}")

    X = np.stack([well_features(r) for r in recs])
    print(f"\n2. Feature groups (whole recording)\n{'features':>12} {header}")
    for name, cols in (("rates only", RATE_FEATURES), ("timing only", [f for f in FEATURES if f not in RATE_FEATURES]),
                       ("all 9", list(FEATURES))):
        idx = [FEATURES.index(c) for c in cols]
        print(f"{name:>12} {score([X[i : i + 1, idx] for i in range(len(y))], y, batch, subjects, levels)}")


if __name__ == "__main__":
    main()
