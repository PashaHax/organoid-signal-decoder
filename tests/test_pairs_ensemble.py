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


def test_coverage_accuracy_ranks_by_confidence_without_labels():
    from src.training.pairs_ensemble import coverage_accuracy
    # confident pairs are right, unsure ones wrong: accuracy rises as coverage shrinks
    margins = [("w", 6, 15, 5.0), ("w", 6, 22, 4.0), ("w", 15, 22, -0.1), ("w", 15, 29, -0.2)]
    acc = coverage_accuracy(margins, (1.0, 0.5))
    assert acc[1.0] == 0.5 and acc[0.5] == 1.0


def test_calibration_of_a_well_calibrated_model_is_close():
    from src.training.pairs_ensemble import calibration
    rng = np.random.default_rng(0)
    margins = []
    for _ in range(20000):
        m = rng.normal(0, 2)  # true logit
        p_right = 1 / (1 + np.exp(-abs(m)))
        margins.append(("w", 6, 15, abs(m) if rng.random() < p_right else -abs(m)))
    cal = calibration(margins)
    assert cal["ece"] < 0.02 and all(abs(b["stated"] - b["observed"]) < 0.05 for b in cal["bins"])
    over = calibration([("w", 6, 15, 10.0 * (1 if rng.random() < 0.6 else -1)) for _ in range(2000)])
    assert over["ece"] > 0.3  # says ~100% sure, right 60% of the time
