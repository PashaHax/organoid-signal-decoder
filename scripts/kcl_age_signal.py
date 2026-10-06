"""Where is the age signal in KCL? Between wells or within a well over time? No training.

Development batches 1-2 only (batch 3 is the final test and is never read). Uses the 9
whole-recording activity features of the baseline (src/data/kcl.py).

1. Silent recordings by day (no active electrode, no network bursts).
2. Across wells: how well each feature separates day-15 from day-22 recordings (AUC), and
   logistic regression on all 9, trained on one batch and tested on the other.
3. Within the same well, day 15 -> 22: share of wells where each feature rises / falls /
   stays the same, and the mean change measured in between-well standard deviations.
4. Pairs from the same well: which recording is older? Logistic regression on feature
   differences (both orders, trained on one batch, tested on the other) and one-feature
   rules ("the burstier recording is older"), ties counted as 0.5.

Usage:
    python scripts/kcl_age_signal.py
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.kcl import FEATURES, select_wells, well_features  # noqa: E402

DAYS = (6, 15, 22, 29)
ADJACENT = ((6, 15), (15, 22), (22, 29), (6, 29))


def logreg():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))


def main() -> None:
    wells = select_wells()
    if {w.batch for w in wells} - {"1", "2"}:
        sys.exit("refusing to run: only development batches 1-2 may be used")
    X = np.stack([well_features(w.load()) for w in wells])
    day = np.array([w.dpd for w in wells])
    batch = np.array([w.batch for w in wells])
    subj = np.array([w.subject for w in wells])
    F = {f: j for j, f in enumerate(FEATURES)}
    by = defaultdict(dict)
    for i, s in enumerate(subj):
        by[s][day[i]] = i
    print(f"{len(wells)} recordings, {len(by)} wells, batches {sorted(set(batch))}\n")

    print("1. Silent recordings by day")
    for d in DAYS:
        m = day == d
        print(f"   day {d:2d}: no active electrode {np.mean(X[m, F['n_active']] == 0) * 100:3.0f}%, "
              f"no network bursts {np.mean(X[m, F['log_network_bursts']] == 0) * 100:3.0f}%, "
              f"median active electrodes {np.median(X[m, F['n_active']]):.1f} of 16")

    sel = np.isin(day, [15, 22])
    print("\n2. Across wells, day 15 vs 22 (AUC: 0.5 = no difference)")
    for f in FEATURES:
        a, b = X[sel & (day == 15), F[f]], X[sel & (day == 22), F[f]]
        print(f"   {f:22} AUC {roc_auc_score(np.r_[np.zeros(len(a)), np.ones(len(b))], np.r_[a, b]):.3f}")
    prob = np.zeros(len(day))
    for b_ in ("1", "2"):
        tr, te = sel & (batch != b_), sel & (batch == b_)
        prob[te] = logreg().fit(X[tr], day[tr] == 22).predict_proba(X[te])[:, 1]
    print(f"   logistic regression on all 9, unseen batch: AUC {roc_auc_score(day[sel] == 22, prob[sel]):.3f}")

    P = [(v[15], v[22]) for v in by.values() if 15 in v and 22 in v]
    a, b = np.array([p[0] for p in P]), np.array([p[1] for p in P])
    active = (X[a, F["n_active"]] >= 3) | (X[b, F["n_active"]] >= 3)
    print(f"\n3. Within the same well, day 15 -> 22 ({len(P)} wells; {active.sum()} with >= 3 active electrodes on either day)")
    for f in FEATURES:
        d = X[b, F[f]] - X[a, F[f]]
        nz = d[d != 0]
        p = wilcoxon(nz).pvalue if len(nz) > 5 else float("nan")
        sd = np.std(np.r_[X[a, F[f]], X[b, F[f]]])
        da = d[active]
        print(f"   {f:22} rises {np.mean(d > 0) * 100:3.0f}% falls {np.mean(d < 0) * 100:3.0f}% same {np.mean(d == 0) * 100:3.0f}%"
              f"  mean {d.mean() / sd:+.2f} SD  p={p:.4f}  | active wells: rises {np.mean(da > 0) * 100:3.0f}%")

    print("\n4. Pairs from the same well: which recording is older? (unseen batch; ties 0.5; chance 0.5)")
    for d1, d2 in ADJACENT:
        Q = [(v[d1], v[d2]) for v in by.values() if d1 in v and d2 in v]
        qa, qb = np.array([q[0] for q in Q]), np.array([q[1] for q in Q])
        D = X[qb] - X[qa]
        Xp, yp, bp = np.r_[D, -D], np.r_[np.ones(len(D)), np.zeros(len(D))], np.r_[batch[qa], batch[qa]]
        acc = [np.mean(logreg().fit(Xp[bp != b_], yp[bp != b_]).predict(Xp[bp == b_]) == yp[bp == b_]) for b_ in ("1", "2")]
        rules = ", ".join(f"{f} {np.mean(D[:, F[f]] > 0) + 0.5 * np.mean(D[:, F[f]] == 0):.2f}"
                          for f in ("log_well_rate", "pop_fano", "log_network_bursts", "synchrony"))
        print(f"   day {d1:2d} vs {d2:2d} ({len(Q)} wells): logistic regression {np.mean(acc):.3f} "
              f"(test batch 1 {acc[0]:.3f}, batch 2 {acc[1]:.3f}) | rules: {rules}")


if __name__ == "__main__":
    main()
