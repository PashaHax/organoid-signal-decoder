"""Paired KCL model: which of two recordings of the same culture is older? (docs/TASKS.md, task 15)

The age signal in KCL is a change within a well over time, not a level comparable between
wells (scripts/kcl_age_signal.py). So every method here gives each recording a scalar
maturity score and judges a pair by the difference of the two scores; swapping the two
recordings flips the answer exactly, and training only ever compares recordings of the same
well. The score works on any single recording afterwards (e.g. ordering a 001872 organoid's
recordings for the cross-lab test, task 14).

Methods, on the same pairs and leave-one-batch-out folds (development batches 1-2):
  logreg       the bar: linear score on the 9 activity features, fitted as logistic
               regression on the feature differences of training pairs (both orders, no intercept)
  net          whole-well encoder (frozen, per-fold multi-dataset encoder) -> linear score,
               trained with a pairwise logistic loss on training pairs          (variant 18)
  net_features the same plus a linear term on the 9 features                    (variant 19)
  age_model    no training: expected day from a saved finetune_kcl result (--age-results)

Headline (fixed 2026-10-06 before running): pair accuracy over all test pairs of a well's
recordings from different days, ties 0.5. Also: accuracy per adjacent pair (6/15, 15/22,
22/29), and the same on pairs where at least one recording has >= 3 active electrodes.

Usage:
    python -m src.training.pairs_kcl --methods logreg net net_features --seeds 0 1 2 \\
        --ckpt "checkpoints/enc_multi_excl{batch}.pt"
    python -m src.training.pairs_kcl --methods age_model \\
        --age-results "data/processed/kcl/results/full/finetune_age_well_pretrained_frozen_enc_multi_exclfold_dev_seed{seed}.json"
    python -m src.training.pairs_kcl --summarize
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from torch import nn

from src.data.kcl import FEATURES, batch_folds, select_wells
from src.training.embed_cache import build_cache, cached_windows, grid_picks
from src.training.finetune_kcl import FEATURE_LR_SCALE, WellData, WholeWellClassifier, load_well_data, stack
from src.training.pretrain import load_encoder
from src.training.train import get_device

RESULTS = Path("data/processed/kcl/results/full")
ACTIVE = FEATURES.index("n_active")
ADJACENT = ((6, 15), (15, 22), (22, 29))
METHOD_NAMES = {
    "logreg": "pairs: logistic regression on 9 feature differences",
    "net": "pairs: whole-well encoder, frozen pretrained ({enc})",
    "net_features": "pairs: whole-well encoder, frozen pretrained ({enc}) + 9 feature differences",
    "age_model": "pairs: expected day from the age model ({src})",
}


def well_pairs(data: list[WellData], idx) -> list[tuple[int, int]]:
    """(younger, older) index pairs among recordings of the same well, from different days."""
    by: dict = defaultdict(list)
    for i in idx:
        by[data[i].well.subject].append(i)
    out = []
    for rec in by.values():
        for a in rec:
            for b in rec:
                if data[a].well.dpd < data[b].well.dpd:
                    out.append((a, b))
    return out


def pair_metrics(data: list[WellData], pairs: list[tuple[int, int]], score: dict[int, float]) -> dict:
    """Share of pairs where the older recording scores higher (ties 0.5); overall, per adjacent pair, active pairs."""
    def acc(ps):
        if not ps:
            return float("nan")
        return float(np.mean([1.0 if score[b] > score[a] else 0.5 if score[b] == score[a] else 0.0 for a, b in ps]))
    days = {i: data[i].well.dpd for p in pairs for i in p}
    active = [(a, b) for a, b in pairs if max(data[a].feats[ACTIVE], data[b].feats[ACTIVE]) >= 3]
    m = {"pair_accuracy": acc(pairs), "n_pairs": len(pairs),
         "pair_accuracy_active": acc(active), "n_pairs_active": len(active)}
    for d1, d2 in ADJACENT:
        m[f"acc_{d1}_{d2}"] = acc([(a, b) for a, b in pairs if days[a] == d1 and days[b] == d2])
    return m


class PairScorer(nn.Module):
    """Whole-well encoder -> one maturity score per recording (+ optional linear feature term)."""

    def __init__(self, encoder, n_features: int = 0) -> None:
        super().__init__()
        self.well = WholeWellClassifier(encoder, n_classes=1)  # reuse its window embedding, cross-window layer, pooling
        self.well.head = nn.Identity()  # replaced by the score below
        d = encoder.config["d"]
        self.norm = nn.LayerNorm(d)
        self.score = nn.Linear(d, 1, bias=False)  # a bias would cancel in every difference anyway
        self.feat = nn.Linear(n_features, 1, bias=False) if n_features else None
        self.register_buffer("feat_std", torch.ones(max(n_features, 1)))

    def train(self, mode: bool = True) -> "PairScorer":
        """The frozen encoder stays in eval mode (no dropout), as in finetune_kcl, where load_encoder leaves it so."""
        super().train(mode)
        self.well.encoder.eval()
        return self

    def recording_embedding(self, z: torch.Tensor) -> torch.Tensor:
        """Window embeddings (n_rec, n_windows, d) -> one vector per recording (n_rec, d)."""
        h = self.well.mix(z)
        a = self.well.pool(h).softmax(1)
        return (a * h).sum(1)

    def forward(self, z: torch.Tensor, feats: torch.Tensor | None = None) -> torch.Tensor:
        s = self.score(self.norm(self.recording_embedding(z)))[:, 0]
        if self.feat is not None:
            s = s + self.feat(feats / self.feat_std)[:, 0]
        return s


def make_scorer(ckpt: Path, n_features: int, device) -> PairScorer:
    encoder, _ = load_encoder(ckpt, device)
    for name, p in encoder.named_parameters():  # frozen, as the best age model: only the encoder's pooling learns
        p.requires_grad = name.startswith("pool.")
    return PairScorer(encoder, n_features).to(device)


def train_scorer(data, train_pairs, ckpt: Path, use_features: bool, args, device, cache=None) -> PairScorer:
    """cache (embed_cache.build_cache, same encoder as ckpt): sample cached windows instead of running the frozen encoder."""
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = make_scorer(ckpt, len(FEATURES) if use_features else 0, device)
    if use_features:
        idx = sorted({i for p in train_pairs for i in p})
        model.feat_std.copy_(torch.as_tensor(np.stack([data[i].feats for i in idx]).std(0), dtype=torch.float32).clamp(min=1e-6))
    params = [p for p in model.parameters() if p.requires_grad]
    feat_params = list(model.feat.parameters()) if model.feat is not None else []
    rest = [p for p in params if all(p is not q for q in feat_params)]
    opt = torch.optim.AdamW([{"params": rest, "lr": args.lr},  # feature weights need logistic-regression-sized values
                             {"params": feat_params, "lr": args.lr * FEATURE_LR_SCALE}], weight_decay=0.01)
    warmup = max(1, args.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(s / args.steps, 1.0))))
    loss_fn, K, running = nn.BCEWithLogitsLoss(), args.windows_per_well, 0.0
    model.train()
    for step in range(1, args.steps + 1):
        chosen = [train_pairs[k] for k in rng.integers(0, len(train_pairs), args.pairs_per_batch)]
        order = [(a, b) if rng.random() < 0.5 else (b, a) for a, b in chosen]  # random order; label = second is older
        recs = [i for p in order for i in p]
        if cache is None:
            items = [(data[i], int(rng.integers(0, data[i].counts.shape[1] - args.n_bins + 1))) for i in recs for _ in range(K)]
            z = model.well.embed_windows(stack(items, args.n_bins, device)).reshape(len(recs), K, -1)
        else:
            picks = [(i, int(rng.integers(0, len(cache[i])))) for i in recs for _ in range(K)]
            z = cached_windows(model.well.encoder, cache, picks, device).reshape(len(recs), K, -1)
        feats = torch.as_tensor(np.stack([data[i].feats for i in recs]), dtype=torch.float32, device=device) if use_features else None
        s = model(z, feats).reshape(-1, 2)
        y = torch.tensor([float(data[b].well.dpd > data[a].well.dpd) for a, b in order], device=device)
        loss = loss_fn(s[:, 1] - s[:, 0], y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        running += loss.item()
        if step % args.log_every == 0:
            print(f"    step {step:5d} | pair loss {running / args.log_every:.3f}", flush=True)
            running = 0.0
    return model


@torch.no_grad()
def score_recordings(model: PairScorer, data, idx, n_bins: int, device, batch_size: int = 64,
                     max_windows: int | None = None, cache=None) -> dict[int, float]:
    """Maturity score per recording from all of its non-overlapping windows (from the cache if given)."""
    model.eval()
    out = {}
    for i in idx:
        d = data[i]
        if cache is not None:
            z = cached_windows(model.well.encoder, cache, grid_picks(cache, i, max_windows), device)
        else:
            starts = list(range(0, d.counts.shape[1] - n_bins + 1, n_bins))
            if max_windows and len(starts) > max_windows:
                starts = [starts[j] for j in np.linspace(0, len(starts) - 1, max_windows).round().astype(int)]
            z = torch.cat([model.well.embed_windows(stack([(d, s) for s in starts[j : j + batch_size]], n_bins, device))
                           for j in range(0, len(starts), batch_size)])
        feats = torch.as_tensor(d.feats, dtype=torch.float32, device=device)[None] if model.feat is not None else None
        out[i] = float(model(z[None], feats)[0])
    model.train()
    return out


def fit_logreg_weights(X: np.ndarray, pairs: list[tuple[int, int]]) -> np.ndarray:
    """w for the linear score X @ w: logistic regression on (later - earlier) feature differences, both orders, no intercept."""
    sd = X[sorted({i for p in pairs for i in p})].std(0).clip(min=1e-6)
    D = np.stack([(X[b] - X[a]) / sd for a, b in pairs])
    clf = LogisticRegression(C=0.1, fit_intercept=False, max_iter=5000).fit(np.r_[D, -D], np.r_[np.ones(len(D)), np.zeros(len(D))])
    return clf.coef_[0] / sd


def logreg_scores(data, train_pairs, test_idx) -> dict[int, float]:
    """Linear score w . features, w fitted on the training pairs (fit_logreg_weights)."""
    X = np.stack([d.feats for d in data])
    w = fit_logreg_weights(X, train_pairs)
    return {i: float(X[i] @ w) for i in test_idx}


def age_model_scores(data, path_pattern: str, seed: int) -> dict[int, float]:
    """Expected day per recording from a saved finetune_kcl result's per-well probabilities."""
    r = json.loads(Path(path_pattern.format(seed=seed)).read_text())
    days = np.array(r["classes"], dtype=float)
    by_session = {w["session"]: float(np.asarray(w["proba"]) @ days) for w in r["per_well"]}
    return {i: by_session[d.well.session] for i, d in enumerate(data) if d.well.session in by_session}


def summarize(results_dir: Path) -> None:
    rows: dict = defaultdict(list)
    for f in sorted(results_dir.glob("pairs_*.json")):
        r = json.loads(f.read_text())
        rows[(r["split"], r["method"])].append(r)
    keys = ["pair_accuracy", "acc_6_15", "acc_15_22", "acc_22_29", "pair_accuracy_active"]
    print(f"{'split':5} {'seeds':5} " + " ".join(f"{k:>20}" for k in keys) + "  method")
    for (split, method), runs in sorted(rows.items(), key=lambda kv: -np.mean([r["pair_accuracy"] for r in kv[1]])):
        cells = [f"{np.mean([r[k] for r in runs]):.3f} +/- {np.std([r[k] for r in runs]):.3f}" for k in keys]
        print(f"{split:5} {len(runs):5d} " + " ".join(f"{c:>20}" for c in cells) + f"  {method}")


def subsample_wells(data: list[WellData], idx, fraction: float, rep: int) -> np.ndarray:
    """Keep a random `fraction` of the wells among idx (all recordings of a kept well), for learning curves."""
    idx = np.asarray(idx)
    if fraction >= 1:
        return idx
    subjects = sorted({data[i].well.subject for i in idx})
    n = max(2, int(round(fraction * len(subjects))))
    keep = set(np.random.default_rng(1000 + rep).choice(subjects, n, replace=False))
    return np.array([i for i in idx if data[i].well.subject in keep])


def per_recording(data: list[WellData], scores: dict[int, float]) -> list[dict]:
    """Test scores with what's needed to break results down (batch, cell line, day, activity)."""
    return [{"session": data[i].well.session, "subject": data[i].well.subject, "batch": data[i].well.batch,
             "cell_line": data[i].well.cell_line, "dpd": int(data[i].well.dpd), "plate": data[i].well.plate,
             "n_active": int(data[i].feats[ACTIVE]), "score": float(s)} for i, s in sorted(scores.items())]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="+", choices=list(METHOD_NAMES), default=["logreg", "net", "net_features"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--ckpt", default="checkpoints/enc_multi_excl{batch}.pt",
                   help="Encoder per fold; '{batch}' becomes the held-out batch (or 'final')")
    p.add_argument("--age-results", default=None, help="age_model: path pattern with '{seed}' to finetune_kcl results")
    p.add_argument("--n-bins", type=int, default=500)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--pairs-per-batch", type=int, default=8)
    p.add_argument("--windows-per-well", type=int, default=8, help="Windows sampled per recording per step")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--log-every", type=int, default=250)
    p.add_argument("--max-eval-windows", type=int, default=None, help="Quick checks only; default all windows")
    p.add_argument("--train-fraction", type=float, default=1.0,
                   help="Learning curves: train on this fraction of the training batch's wells (analysis, not selection)")
    p.add_argument("--subset-reps", type=int, default=1, help="With --train-fraction < 1: how many random subsets")
    p.add_argument("--report-train", action="store_true",
                   help="Also score the training recordings and report training pair accuracy (over/underfitting)")
    p.add_argument("--save-models", type=Path, default=None, help="Save each trained network here (per method, seed, fold)")
    p.add_argument("--cache", action="store_true",
                   help="Compute the frozen encoder's output once per window (1 s grid) and train from that: minutes -> seconds")
    p.add_argument("--results-dir", type=Path, default=RESULTS)
    p.add_argument("--final-test", action="store_true",
                   help="Train on batches 1-2, test on reserved batch 3. Use once, for the final report.")
    p.add_argument("--summarize", action="store_true", help="Only print the summary of saved pair results")
    args = p.parse_args()
    if args.summarize:
        summarize(args.results_dir)
        return

    device = get_device()
    wells = select_wells(final_test=args.final_test)
    if args.final_test:
        print("*** FINAL TEST: scoring the reserved batch. Don't tune anything on this result. ***")
    days = sorted({w.dpd for w in wells})
    data = load_well_data(wells, days, "age", features=True)
    batch = np.array([d.well.batch for d in data])
    if not args.final_test:
        assert set(batch) <= {"1", "2"}, "development runs must only see batches 1-2"
    split = "final" if args.final_test else "dev"
    enc = Path(args.ckpt.replace("{batch}", "fold")).stem
    frac = args.train_fraction
    print(f"{len(data)} recordings, {len({d.well.subject for d in data})} wells, batches {sorted(set(batch))}, device {device}"
          + (f", training on {frac:.0%} of the training wells" if frac < 1 else ""))
    args.results_dir.mkdir(parents=True, exist_ok=True)
    caches: dict = {}

    def cache_for(path: str):
        if args.cache and path not in caches:
            t0 = time.time()
            encoder, _ = load_encoder(Path(path), device)
            caches[path] = build_cache(encoder, data, range(len(data)), args.n_bins, device)
            print(f"  cached {sum(len(c) for c in caches[path].values())} windows for {Path(path).name} "
                  f"({time.time() - t0:.0f} s)", flush=True)
        return caches.get(path)

    for method in args.methods:
        for seed in (args.seeds if method in ("net", "net_features", "age_model") else [0]):  # logreg is deterministic
            for rep in range(args.subset_reps if frac < 1 else 1):
                args.seed = seed
                t0, scores, test_all, train_acc = time.time(), {}, [], []
                ext = age_model_scores(data, args.age_results, seed) if method == "age_model" else None
                for fold, mask in batch_folds(batch, args.final_test):
                    test_idx = np.flatnonzero(mask)
                    train_idx = subsample_wells(data, np.flatnonzero(~mask), frac, rep)
                    train_pairs = well_pairs(data, train_idx)
                    train_scores = None
                    if method == "logreg":
                        scores.update(logreg_scores(data, train_pairs, test_idx))
                        if args.report_train:
                            train_scores = logreg_scores(data, train_pairs, train_idx)
                    elif method == "age_model":
                        scores.update({i: ext[i] for i in test_idx if i in ext})
                    else:
                        key = "final" if args.final_test else fold.split()[-1]
                        print(f"  {method} seed {seed}, test {fold}: {len(train_pairs)} training pairs", flush=True)
                        cache = cache_for(args.ckpt.format(batch=key))
                        model = train_scorer(data, train_pairs, Path(args.ckpt.format(batch=key)), method == "net_features",
                                             args, device, cache=cache)
                        scores.update(score_recordings(model, data, test_idx, args.n_bins, device,
                                                       max_windows=args.max_eval_windows, cache=cache))
                        if args.report_train:
                            train_scores = score_recordings(model, data, train_idx, args.n_bins, device,
                                                            max_windows=args.max_eval_windows, cache=cache)
                        if args.save_models:
                            args.save_models.mkdir(parents=True, exist_ok=True)
                            torch.save({"state_dict": model.state_dict(), "method": method, "seed": seed, "fold": fold,
                                        "ckpt": args.ckpt.format(batch=key), "n_features": len(FEATURES) if model.feat is not None else 0},
                                       args.save_models / f"pairs_{method}_{enc}_{split}_seed{seed}_test{key}.pt")
                    if train_scores is not None:
                        train_acc.append(pair_metrics(data, train_pairs, train_scores)["pair_accuracy"])
                    test_all.extend(test_idx)
                test_pairs = [pr for pr in well_pairs(data, test_all) if pr[0] in scores and pr[1] in scores]
                m = pair_metrics(data, test_pairs, scores)
                src = Path(args.age_results).stem.replace("_seed{seed}", "") if args.age_results else ""
                name = (METHOD_NAMES[method].format(enc=enc, src=src) + (f" [{frac:.0%} of training wells]" if frac < 1 else "")
                        + (" [cached windows]" if args.cache and method.startswith("net") else ""))
                res = {"task": "age_pairs", "method": name, "split": split, "seed": seed, **m,
                       "train_fraction": frac, "subset_rep": rep,
                       "train_pair_accuracy": float(np.mean(train_acc)) if train_acc else None,
                       "per_recording": per_recording(data, scores), "args": {k: str(v) for k, v in vars(args).items()}}
                tag = (f"_frac{frac:g}_rep{rep}" if frac < 1 else "") + ("_cached" if args.cache and method.startswith("net") else "")
                out = args.results_dir / f"pairs_{method}{'_' + enc if method.startswith('net') else ''}{tag}_{split}_seed{seed}.json"
                out.write_text(json.dumps(res, indent=1))
                tr = f" | training pairs {res['train_pair_accuracy']:.3f}" if train_acc else ""
                print(f"{method} seed {seed}{f' rep {rep}' if frac < 1 else ''}: pair accuracy {m['pair_accuracy']:.3f} | "
                      f"6/15 {m['acc_6_15']:.3f}, 15/22 {m['acc_15_22']:.3f}, 22/29 {m['acc_22_29']:.3f} | "
                      f"active pairs {m['pair_accuracy_active']:.3f}{tr} ({time.time() - t0:.0f} s) -> {out.name}", flush=True)
    summarize(args.results_dir)


if __name__ == "__main__":
    main()
