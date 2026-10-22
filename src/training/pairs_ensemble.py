"""Variant 20 (declared 2026-10-07, docs/experiments.md): ensemble of the paired models from saved scores.

Seeds of variant 18 averaged, then 50/50 with the logistic-regression bar. Scores of different
methods are on different scales, so each is standardized within each test batch first (test
scores only, no labels). Works on the "per_recording" lists that pairs_kcl saves; no training.
"""

from __future__ import annotations

import itertools
from collections import defaultdict

import numpy as np


def zscore_by_batch(scores: dict[str, float], batch_of: dict[str, str]) -> dict[str, float]:
    """session -> score standardized within its test batch."""
    out = {}
    for b in set(batch_of[s] for s in scores):
        ss = [s for s in scores if batch_of[s] == b]
        v = np.array([scores[s] for s in ss])
        sd = v.std() or 1.0
        out.update({s: float((scores[s] - v.mean()) / sd) for s in ss})
    return out


def as_scores(per_rec: list[dict]) -> dict[str, float]:
    return {r["session"]: r["score"] for r in per_rec}


def variant20(logreg: list[dict], net_seeds: list[list[dict]]) -> dict[str, float]:
    """0.5 x standardized seed-average of variant 18 + 0.5 x standardized logistic regression."""
    batch_of = {r["session"]: r["batch"] for r in logreg}
    zs = [zscore_by_batch(as_scores(p), batch_of) for p in net_seeds]
    net = zscore_by_batch({s: float(np.mean([z[s] for z in zs])) for s in zs[0]}, batch_of)
    lr = zscore_by_batch(as_scores(logreg), batch_of)
    return {s: 0.5 * net[s] + 0.5 * lr[s] for s in lr}


def pair_outcomes(per_rec: list[dict], scores: dict[str, float]) -> list[tuple[str, int, int, float]]:
    """(well, younger day, older day, 1 / 0.5 / 0) for every pair of a well's recordings from different days."""
    by = defaultdict(list)
    for r in per_rec:
        by[r["subject"]].append(r)
    out = []
    for well, recs in by.items():
        for a, b in itertools.combinations(sorted(recs, key=lambda r: r["dpd"]), 2):
            if a["dpd"] == b["dpd"]:
                continue
            sa, sb = scores[a["session"]], scores[b["session"]]
            out.append((well, a["dpd"], b["dpd"], 1.0 if sb > sa else 0.5 if sb == sa else 0.0))
    return out


def accuracy(outcomes) -> float:
    return float(np.mean([o[3] for o in outcomes]))


def well_bootstrap_diff(a, b, n_boot: int = 10_000, seed: int = 0) -> tuple[float, list[float]]:
    """Pair accuracy of a minus b (same pairs) and its 95% interval from resampling wells."""
    wells = sorted({o[0] for o in a})
    def per_well(outs):
        s, c = defaultdict(float), defaultdict(int)
        for o in outs:
            s[o[0]] += o[3]
            c[o[0]] += 1
        return np.array([s[w] for w in wells]), np.array([c[w] for w in wells])
    (sa, ca), (sb, cb) = per_well(a), per_well(b)
    idx = np.random.default_rng(seed).integers(0, len(wells), (n_boot, len(wells)))
    diff = sa[idx].sum(1) / ca[idx].sum(1) - sb[idx].sum(1) / cb[idx].sum(1)
    return accuracy(a) - accuracy(b), [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]


# ---- confidence (declared 2026-10-22, before computing it): accuracy vs coverage, calibration --------------

COVERAGES = (1.0, 0.9, 0.7, 0.5, 0.3)
CAL_BINS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)


def pair_margins(per_rec: list[dict], scores: dict[str, float]) -> list[tuple[str, int, int, float]]:
    """(well, younger day, older day, older score - younger score) for every pair of a well's recordings."""
    by = defaultdict(list)
    for r in per_rec:
        by[r["subject"]].append(r)
    return [(w, a["dpd"], b["dpd"], scores[b["session"]] - scores[a["session"]])
            for w, recs in by.items() for a, b in itertools.combinations(sorted(recs, key=lambda r: r["dpd"]), 2)
            if a["dpd"] != b["dpd"]]


def _correct(m: float) -> float:
    return 1.0 if m > 0 else 0.5 if m == 0 else 0.0


def coverage_accuracy(margins, coverages=COVERAGES) -> dict[float, float]:
    """Accuracy on the most confident share of pairs, confidence = |score difference| (no labels used to rank)."""
    order = sorted(margins, key=lambda m: -abs(m[3]))
    return {c: float(np.mean([_correct(m[3]) for m in order[: max(1, int(round(c * len(order))))]])) for c in coverages}


def calibration(margins, bins=CAL_BINS) -> dict:
    """Stated confidence sigmoid(|difference|) vs how often that call is right, per bin, plus the weighted gap (ECE)."""
    conf = 1 / (1 + np.exp(-np.abs(np.array([m[3] for m in margins]))))
    right = np.array([_correct(m[3]) for m in margins])
    rows, ece = [], 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (conf >= lo) & ((conf < hi) | (hi == bins[-1]))
        if sel.any():
            rows.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(sel.sum()), "stated": float(conf[sel].mean()),
                         "observed": float(right[sel].mean())})
            ece += sel.mean() * abs(conf[sel].mean() - right[sel].mean())
    return {"bins": rows, "ece": float(ece)}
