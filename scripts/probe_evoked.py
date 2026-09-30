"""Do pretrained embeddings separate evoked from spontaneous 001336 windows?

Embeds every window in data/processed/windows/ with the pretrained encoder (each unit
scaled by its recording-average rate, as in pretraining) and fits a logistic regression,
evaluated two ways:
  leave-one-session-out within BO2 (7 sessions, 5-60 uA)
  leave-organoid-out: train on BO2, test on BO14
Reported as ROC AUC for three feature sets: total spike count in the window, the
pretrained embedding, and the same encoder with random weights (does pretraining add
anything beyond random features?).

The task is easy (evoked windows carry ~20-100x more spikes), so read this as a check
that the embeddings keep activity information, not as a benchmark.

Usage:
    python scripts/probe_evoked.py --ckpt checkpoints/spike_encoder.pt
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.pretrain import recording_rates  # noqa: E402
from src.data.spike_format import SpikeRecording  # noqa: E402
from src.data.windows import EVOKED, EventWindows  # noqa: E402
from src.models.spike_encoder import SpikeEncoder  # noqa: E402
from src.training.pretrain import load_encoder  # noqa: E402

WINDOWS = Path("data/processed/windows/manifest.csv")
SPIKES = Path("data/processed/spikes")


@torch.no_grad()
def embed(model: SpikeEncoder, win: EventWindows) -> np.ndarray:
    rec = SpikeRecording.load(SPIKES / win.dataset / win.subject / f"{win.session}.npz")
    counts = torch.from_numpy(win.counts)
    rate = torch.from_numpy(recording_rates(rec, win.bin_ms)).expand(len(counts), -1).contiguous()
    unit_mask = torch.ones(counts.shape[:2], dtype=torch.bool)
    return model.embed(counts, rate, unit_mask).numpy()


C_GRID = (1.0, 0.1, 0.01, 0.001)


def classifier(C: float = 1.0):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))


def fit(X, y, session):
    """Logistic regression with its regularization picked by leave-one-session-out AUC on the training data only.

    With ~20 positive windows and 64 embedding dims, a fixed C decides the result: at C=1 the
    first encoder scored 0.30 on BO14, at C=0.01 it hit the 0.70 ceiling.
    """
    def inner_auc(C):
        scores = np.zeros(len(y))
        for s in np.unique(session):
            test = session == s
            scores[test] = classifier(C).fit(X[~test], y[~test]).predict_proba(X[test])[:, 1]
        return roc_auc_score(y, scores)
    return classifier(max(C_GRID, key=inner_auc)).fit(X, y)


def auc_leave_one_session_out(X, y, session) -> float:
    scores = np.zeros(len(y))
    for s in np.unique(session):
        test = session == s
        scores[test] = fit(X[~test], y[~test], session[~test]).predict_proba(X[test])[:, 1]
    return roc_auc_score(y, scores)


def auc_transfer(X, y, session, train, test) -> float:
    return roc_auc_score(y[test], fit(X[train], y[train], session[train]).predict_proba(X[test])[:, 1])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, default=Path("checkpoints/spike_encoder.pt"))
    args = p.parse_args()

    pretrained, ckpt = load_encoder(args.ckpt)
    torch.manual_seed(0)
    random_init = SpikeEncoder(**ckpt["config"]).eval()
    feats = {"spike count": [], "random encoder": [], "pretrained": []}
    y, subject, session = [], [], []
    with open(WINDOWS) as fh:
        for r in csv.DictReader(fh):
            win = EventWindows.load(r["path"])
            feats["spike count"].append(np.log1p(win.counts.sum(axis=(1, 2)))[:, None])
            feats["random encoder"].append(embed(random_init, win))
            feats["pretrained"].append(embed(pretrained, win))
            y.append(win.label == EVOKED)
            subject += [win.subject] * win.n_windows
            session += [win.session] * win.n_windows
    y, subject, session = np.concatenate(y).astype(int), np.array(subject), np.array(session)
    feats = {k: np.concatenate(v) for k, v in feats.items()}
    feats["pretrained + count"] = np.hstack([feats["pretrained"], feats["spike count"]])

    bo2, bo14 = subject == "sub-BO2", subject == "sub-BO14"
    print(f"windows: BO2 {bo2.sum()} ({y[bo2].sum()} evoked, {len(np.unique(session[bo2]))} sessions), "
          f"BO14 {bo14.sum()} ({y[bo14].sum()} evoked)")
    # Windows with no spikes at all are identical inputs, so no model can rank an empty evoked
    # window above an empty spontaneous one. Best possible AUC treats those as ties.
    empty = feats["spike count"][:, 0] == 0
    ceiling = lambda sel: roc_auc_score(y[sel], np.where(empty[sel], 0.5, y[sel]))
    print(f"checkpoint: {args.ckpt} (step {ckpt['metrics']['step']}, trained on 001603 only)")
    print(f"best possible AUC (empty windows tie): BO2 {ceiling(bo2):.3f}, BO14 {ceiling(bo14):.3f} "
          f"({(empty & bo14 & (y == 1)).sum()} of BO14's {y[bo14].sum()} evoked windows are empty)\n")
    print(f"{'features':20} {'BO2 leave-session-out AUC':>26} {'train BO2 -> test BO14 AUC':>27}")
    for name, X in feats.items():
        print(f"{name:20} {auc_leave_one_session_out(X[bo2], y[bo2], session[bo2]):26.3f} "
              f"{auc_transfer(X, y, session, bo2, bo14):27.3f}")


if __name__ == "__main__":
    main()
