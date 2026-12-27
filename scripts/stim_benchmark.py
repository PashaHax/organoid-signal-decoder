"""Benchmark: detecting stimulation-evoked activity on DANDI:001336 (plan: docs/experiments.md, 2026-11-18).

Evoked windows (50-500 ms after each pulse) vs matched spontaneous windows. ROC AUC for
  count     total spikes in the window (standard; no training)
  poisson   -log10 P(X >= count) given the pulse's matched spontaneous mean (the response rule; no training)
  network   frozen pretrained encoder embedding + logistic regression (regularization picked inside the training
            organoid by leave-one-session-out)
Development: leave-organoid-out (train BO2 -> test BO14, and train BO14 -> test BO2). Also the response rule's hit
and false-alarm rates, and the response summary per session (by stimulation current).
Final (--final-test, once): network trained on BO2 + BO14, everything scored on SO1 sessions with pulses, read
from the separate held-out cache.

Usage:
    python scripts/stim_benchmark.py
    python scripts/stim_benchmark.py --compare-rules   # response rules only, development organoids (2026-12-27)
    python scripts/stim_benchmark.py --final-test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analysis.stim_response import (ALPHA, EVOKED_START_MS, EVOKED_STOP_MS, matched_means,  # noqa: E402
                                        p_at_least, p_at_least_predictive, poisson_score, pulse_responses,
                                        summarize_responses)
from src.data.pretrain import recording_rates  # noqa: E402
from src.data.spike_format import SpikeRecording  # noqa: E402
from src.data.windows import EVOKED, SPONTANEOUS, event_locked_windows  # noqa: E402
from src.training.pretrain import load_encoder  # noqa: E402

DEV = Path("data/processed/spikes/001336")
HELDOUT = Path("data/processed/spikes_heldout/001336")
OUT = Path("data/processed/stim")
DEV_SUBJECTS = ("sub-BO2", "sub-BO14")
C_GRID = (1.0, 0.1, 0.01, 0.001)


def load_windows(paths, encoder) -> dict:
    """Every evoked / matched spontaneous window of the recordings, with all three scores' inputs."""
    rows = {k: [] for k in ("label", "count", "poisson", "emb", "subject", "session")}
    summaries = []
    for path in paths:
        rec = SpikeRecording.load(path)
        if len(rec.stim_times_s) == 0:
            continue
        win = event_locked_windows(rec, EVOKED_START_MS, EVOKED_STOP_MS)
        if win.n_windows == 0:
            continue
        summaries.append(summarize_responses(rec, pulse_responses(rec, win=win, rule="poisson")))
        means = matched_means(win)
        totals = win.counts.sum(axis=(1, 2))
        for k in range(win.n_windows):
            ev = int(win.event_index[k])
            if win.label[k] == SPONTANEOUS:  # its own pulse's other matched windows
                others = (win.event_index == ev) & (win.label == SPONTANEOUS) & (np.arange(win.n_windows) != k)
                mean = totals[others].mean() if others.any() else means[ev].sum()
            else:
                mean = means[ev].sum()
            rows["poisson"].append(poisson_score(totals[k], mean))
        rows["label"].extend(win.label.tolist())
        rows["count"].extend(totals.tolist())
        rows["subject"].extend([rec.meta.subject] * win.n_windows)
        rows["session"].extend([rec.meta.session] * win.n_windows)
        with torch.no_grad():
            counts = torch.from_numpy(win.counts.astype(np.float32))
            rate = torch.from_numpy(recording_rates(rec, win.bin_ms)).expand(len(counts), -1).contiguous()
            pos = (torch.from_numpy(rec.positions_um).expand(len(counts), -1, -1).contiguous()
                   if rec.positions_um is not None else None)
            has_pos = torch.full((len(counts),), rec.positions_um is not None)
            rows["emb"].append(encoder.embed(counts, rate, torch.ones(counts.shape[:2], dtype=torch.bool), pos, has_pos).numpy())
    out = {k: np.asarray(v) for k, v in rows.items() if k != "emb"}
    out["emb"] = np.concatenate(rows["emb"]) if rows["emb"] else np.zeros((0, 1))
    out["summaries"] = summaries
    return out


def classifier(C: float):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))


def fit_network(X, y, session):
    """Logistic regression on embeddings; C picked by leave-one-session-out AUC inside the training data only."""
    def inner_auc(C):
        s = np.zeros(len(y))
        for sess in np.unique(session):
            test = session == sess
            if len(set(y[~test])) < 2:
                return -1.0
            s[test] = classifier(C).fit(X[~test], y[~test]).predict_proba(X[test])[:, 1]
        return roc_auc_score(y, s)
    best = max(C_GRID, key=inner_auc)
    return classifier(best).fit(X, y), best


def score(train: dict, test: dict) -> dict:
    y = test["label"]
    net, C = fit_network(train["emb"], train["label"], train["session"])
    flagged = 10 ** -test["poisson"] < ALPHA
    return {"n_windows": int(len(y)), "n_evoked": int((y == EVOKED).sum()),
            "auc_count": float(roc_auc_score(y, test["count"])),
            "auc_poisson": float(roc_auc_score(y, test["poisson"])),
            "auc_network": float(roc_auc_score(y, net.predict_proba(test["emb"])[:, 1])), "network_C": C,
            "rule_hit_rate": float(flagged[y == EVOKED].mean()), "rule_false_alarm_rate": float(flagged[y == SPONTANEOUS].mean())}


def subset(d: dict, mask) -> dict:
    return {k: (v[mask] if isinstance(v, np.ndarray) else v) for k, v in d.items()}


def compare_rules() -> dict:
    """Hit and false-alarm rate of both response rules per organoid (plan: docs/experiments.md, 2026-12-27).

    Same windows as the 2026-11-18 benchmark. A spontaneous window is tested against its pulse's other matched ones."""
    out = {}
    for subject in DEV_SUBJECTS:
        flags = {r: {EVOKED: [], SPONTANEOUS: []} for r in ("poisson", "predictive")}
        for path in sorted((DEV / subject).glob("*.npz")):
            rec = SpikeRecording.load(path)
            if len(rec.stim_times_s) == 0:
                continue
            win = event_locked_windows(rec, EVOKED_START_MS, EVOKED_STOP_MS)
            totals = win.counts.sum(axis=(1, 2))
            for k in range(win.n_windows):
                others = (win.event_index == win.event_index[k]) & (win.label == SPONTANEOUS) & (np.arange(win.n_windows) != k)
                if not others.any():
                    continue
                base, n, lab = totals[others], int(others.sum()), int(win.label[k])
                flags["poisson"][lab].append(p_at_least(totals[k], base.mean()) < ALPHA)
                flags["predictive"][lab].append(p_at_least_predictive(totals[k], base.sum(), n) < ALPHA)
        out[subject] = {r: {"hit_rate": float(np.mean(f[EVOKED])), "false_alarm_rate": float(np.mean(f[SPONTANEOUS])),
                            "n_evoked": len(f[EVOKED]), "n_spontaneous": len(f[SPONTANEOUS])} for r, f in flags.items()}
        for r, v in out[subject].items():
            print(f"{subject:9} {r:11} hits {v['hit_rate']:.3f} of {v['n_evoked']}   false alarms {v['false_alarm_rate']:.3f} "
                  f"of {v['n_spontaneous']}")
    return out


def print_scores(name: str, s: dict) -> None:
    print(f"{name:30} {s['n_evoked']:4d}/{s['n_windows']:4d}   count {s['auc_count']:.3f}   poisson {s['auc_poisson']:.3f}   "
          f"network {s['auc_network']:.3f} (C={s['network_C']})   rule: hits {s['rule_hit_rate']:.2f}, "
          f"false alarms {s['rule_false_alarm_rate']:.2f}")


def print_summaries(summaries: list[dict]) -> None:
    print(f"\n{'session':58} {'uA':>4} {'pulses':>6} {'responded':>9} {'evoked':>7} {'spont':>6} {'latency ms':>10}")
    for s in sorted(summaries, key=lambda s: (s["subject"], s["current_ua"] or 0, s["session"])):
        lat = f"{s['latency_ms_median']:.0f}" if s["latency_ms_median"] is not None else "-"
        print(f"{s['session'][:58]:58} {s['current_ua'] or 0:4.0f} {s['n_pulses_scored']:6d} {s['n_responded']:9d} "
              f"{s['evoked_spikes_mean']:7.1f} {s['spontaneous_mean']:6.1f} {lat:>10}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, default=Path("checkpoints/enc_multi_exclfinal.pt"))
    p.add_argument("--final-test", action="store_true", help="Score the held-out organoid SO1 once")
    p.add_argument("--compare-rules", action="store_true", help="Only compare the two response rules on BO2 and BO14")
    args = p.parse_args()
    if args.compare_rules:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "response_rules_dev.json").write_text(json.dumps(compare_rules(), indent=1))
        return
    encoder, _ = load_encoder(args.ckpt)  # CPU; the windows are small
    dev = load_windows(sorted(p for s in DEV_SUBJECTS for p in (DEV / s).glob("*.npz")), encoder)
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"development: {len(dev['label'])} windows ({int((dev['label'] == EVOKED).sum())} evoked) from "
          f"{len(dev['summaries'])} sessions: " + ", ".join(f"{s} {int((dev['subject'] == s).sum())}" for s in DEV_SUBJECTS))
    if not args.final_test:
        result = {}
        print(f"\n{'leave-organoid-out':30} {'evoked/windows':>9}")
        for a, b in (("sub-BO2", "sub-BO14"), ("sub-BO14", "sub-BO2")):
            s = score(subset(dev, dev["subject"] == a), subset(dev, dev["subject"] == b))
            result[f"train_{a}_test_{b}"] = s
            print_scores(f"train {a}, test {b}", s)
        print_summaries(dev["summaries"])
        (OUT / "benchmark_dev.json").write_text(json.dumps({"scores": result, "summaries": dev["summaries"]}, indent=1))
        print(f"\nwrote {OUT / 'benchmark_dev.json'}")
        return
    print("*** FINAL TEST: scoring the held-out organoid SO1. Don't tune anything on this result. ***")
    paths = sorted((HELDOUT / "sub-SO1").glob("*.npz"))
    if not paths:
        sys.exit(f"no SO1 recordings in {HELDOUT / 'sub-SO1'}")
    with_pulses = [p for p in paths if len(SpikeRecording.load(p).stim_times_s)]
    print(f"SO1: {len(paths)} sessions, {len(with_pulses)} with stimulation pulses: {[p.stem for p in with_pulses]}")
    final = load_windows(with_pulses, encoder)
    if len(final["label"]) == 0 or len(set(final["label"])) < 2:
        print("no usable evoked + spontaneous windows on SO1; the final check can't be scored")
        (OUT / "benchmark_final.json").write_text(json.dumps({"scores": None, "sessions": [p.stem for p in paths],
                                                              "summaries": final["summaries"]}, indent=1))
        return
    s = score(dev, final)
    print_scores("train BO2 + BO14, test SO1", s)
    print_summaries(final["summaries"])
    (OUT / "benchmark_final.json").write_text(json.dumps({"scores": s, "summaries": final["summaries"]}, indent=1))
    print(f"\nwrote {OUT / 'benchmark_final.json'}")


if __name__ == "__main__":
    main()
