"""Variant 20 ensemble on synthetic saved scores."""

import numpy as np

from src.training.pairs_ensemble import accuracy, pair_outcomes, variant20, well_bootstrap_diff, zscore_by_batch

DAYS = (6, 15, 22, 29)


def per_rec(score_fn, n_wells=10):
    return [{"session": f"w{w}_d{d}", "subject": f"w{w}", "batch": "1" if w < n_wells // 2 else "2", "dpd": d,
             "score": float(score_fn(w, d))} for w in range(n_wells) for d in DAYS]


def test_zscore_is_per_batch():
    recs = per_rec(lambda w, d: d + (100 if w >= 5 else 0))  # batch 2 on a different scale
    z = zscore_by_batch({r["session"]: r["score"] for r in recs}, {r["session"]: r["batch"] for r in recs})
    for b in ("1", "2"):
        v = np.array([z[r["session"]] for r in recs if r["batch"] == b])
        assert abs(v.mean()) < 1e-9 and abs(v.std() - 1) < 1e-9


def test_variant20_weights_methods_equally_whatever_their_scale():
    lr = per_rec(lambda w, d: d)  # perfect order
    noise = np.random.default_rng(0)
    nets = [per_rec(lambda w, d: 1000 * noise.normal()) for _ in range(3)]  # huge scale, no information
    s = variant20(lr, nets)
    assert set(s) == {r["session"] for r in lr}
    # with equal weights the informative half still orders most pairs; a scale-blind average would be pure noise
    assert accuracy(pair_outcomes(lr, s)) > 0.6
    assert accuracy(pair_outcomes(lr, variant20(lr, [lr, lr, lr]))) == 1.0


def test_pair_outcomes_and_bootstrap():
    recs = per_rec(lambda w, d: d)
    good = pair_outcomes(recs, {r["session"]: r["score"] for r in recs})
    tie = pair_outcomes(recs, {r["session"]: 0.0 for r in recs})
    assert len(good) == 10 * 6 and accuracy(good) == 1.0 and accuracy(tie) == 0.5
    d, ci = well_bootstrap_diff(good, tie)
    assert d == 0.5 and ci == [0.5, 0.5]
