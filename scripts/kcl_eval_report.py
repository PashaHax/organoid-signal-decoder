"""Evaluation report for the KCL models (docs/experiments.md, evaluation plan of 2026-10-06).

Development batches 1-2 only. Sections, each can run on its own:
  age         age task, logistic-regression baseline: confusion between days, accuracy by batch, cell line, activity
  curve       data efficiency 1: pair accuracy vs share of training wells (logistic regression here; the network's
              points come from `pairs_kcl --train-fraction` runs in data/processed/kcl/results/analysis)
  breakdown   where the paired models fail: by day pair, test batch, cell line, activity; training vs test accuracy
  length      data efficiency 2: models trained on full recordings, test recordings cut to their first 30 s - 5 min
  throughput  parameters, training and inference speed, data preparation time on this machine
  ensemble    variant 20 (declared 2026-10-07): variant 18's 3 seeds averaged, 50/50 with logistic regression
  confidence  (declared 2026-10-22) accuracy vs coverage by |score difference|, calibration of stated confidence

    python scripts/kcl_eval_report.py --sections age curve                # minutes, CPU only
    python scripts/kcl_eval_report.py --sections breakdown length throughput   # after the pairs_kcl runs
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from kcl_baseline import classifier  # noqa: E402
from src.data.kcl import FEATURES, age_metrics, batch_folds, select_wells, well_features  # noqa: E402
from src.data.spike_format import SpikeRecording  # noqa: E402
from src.training.finetune_kcl import load_well_data, stack  # noqa: E402
from src.training.pairs_kcl import (RESULTS, fit_logreg_weights, make_scorer, pair_metrics, score_recordings,  # noqa: E402
                                    subsample_wells, train_scorer, well_pairs)
from src.training.train import get_device  # noqa: E402

ANALYSIS = Path("data/processed/kcl/results/analysis")
OUT = Path("data/processed/kcl/results/eval_report.json")
DAYS = [6, 15, 22, 29]
LENGTHS_S = (30, 60, 150, 300)
FRACTIONS = (0.125, 0.25, 0.5, 1.0)
N_REPS = 10
WINDOW_S = 5.0
SPLIT = "dev"  # --split final: the breakdown, ensemble and confidence sections on the final-test results


def truncate(rec: SpikeRecording, t: float) -> SpikeRecording:
    """The first t seconds of a recording."""
    t = min(t, rec.duration_s)
    return SpikeRecording([s[s < t] for s in rec.spike_times], t, rec.meta, rec.positions_um)


def load_light():
    """Development wells, their recordings and features (no binning): enough for the feature-based sections."""
    wells = select_wells()
    assert {w.batch for w in wells} <= {"1", "2"}, "development batches only"
    recs = [w.load() for w in wells]
    data = [SimpleNamespace(well=w, feats=well_features(r)) for w, r in zip(wells, recs)]
    return wells, recs, data


def logreg_pair_scores(data, X_train, X_test, train_idx, test_idx):
    """Fit the linear score on the training wells' pairs (training features), score test recordings (test features)."""
    pairs = well_pairs(data, train_idx)
    w = fit_logreg_weights(X_train, pairs)
    return {i: float(X_test[i] @ w) for i in test_idx}, pairs, w


def fmt(m, sd=None):
    return f"{m:.3f}" + (f" +/- {sd:.3f}" if sd is not None else "")


# ---- age task (logistic-regression baseline) -----------------------------------------------

def section_age(data) -> dict:
    X = np.stack([d.feats for d in data])
    y = np.array([d.well.dpd for d in data])
    batch = np.array([d.well.batch for d in data])
    line = np.array([d.well.cell_line for d in data])
    silent = X[:, FEATURES.index("n_active")] == 0
    proba = np.zeros((len(y), len(DAYS)))
    for _, test in batch_folds(batch):
        clf = classifier("logreg", 0).fit(X[~test], y[~test])
        proba[np.ix_(test, [DAYS.index(c) for c in clf.classes_])] = clf.predict_proba(X[test])
    pred = np.array(DAYS)[proba.argmax(1)]
    m = age_metrics(y, proba, DAYS, [d.well.subject for d in data])
    conf = np.array([[int(((y == t) & (pred == p)).sum()) for p in DAYS] for t in DAYS])
    print("\n## Age task, logistic-regression baseline (exact day, leave-one-batch-out)")
    print(f"exact day balanced accuracy {m['balanced_accuracy']:.3f} (logged: 0.429), within one {m['within_one_step']:.3f}")
    print("\nConfusion (rows = true day, columns = predicted):\n")
    print("| true \\ predicted | " + " | ".join(f"day {d}" for d in DAYS) + " | recall |")
    print("|---|" + "---|" * (len(DAYS) + 1))
    for k, t in enumerate(DAYS):
        print(f"| day {t} | " + " | ".join(str(v) for v in conf[k]) + f" | {conf[k, k] / conf[k].sum():.2f} |")
    groups = {"test batch": {f"batch {b}": batch == b for b in sorted(set(batch))},
              "cell line": {str(c): line == c for c in sorted(set(line))},
              "activity": {"silent (no active electrode)": silent, "active": ~silent}}
    out = {"metrics": m, "confusion": conf.tolist(), "groups": {}}
    for gname, g in groups.items():
        print(f"\nBy {gname}:\n\n| {gname} | recordings | exact day (balanced) |\n|---|---|---|")
        for name, mask in g.items():
            acc = balanced_accuracy_score(y[mask], pred[mask]) if len(set(y[mask])) > 1 else float("nan")
            print(f"| {name} | {mask.sum()} | {acc:.3f} |")
            out["groups"].setdefault(gname, {})[name] = {"n": int(mask.sum()), "balanced_accuracy": float(acc)}
    return out


# ---- data efficiency 1: share of training wells ---------------------------------------------

def section_curve(data) -> dict:
    X = np.stack([d.feats for d in data])
    batch = np.array([d.well.batch for d in data])
    out = {"logreg": {}, "net": {}}
    for frac in FRACTIONS:
        test_acc, train_acc, n_wells = [], [], []
        for rep in range(N_REPS if frac < 1 else 1):
            scores, tr, test_all = {}, [], []
            for _, mask in batch_folds(batch):
                test_idx = np.flatnonzero(mask)
                train_idx = subsample_wells(data, np.flatnonzero(~mask), frac, rep)
                s, pairs, w = logreg_pair_scores(data, X, X, train_idx, test_idx)
                scores.update(s)
                tr.append(pair_metrics(data, pairs, {i: float(X[i] @ w) for i in train_idx})["pair_accuracy"])
                n_wells.append(len({data[i].well.subject for i in train_idx}))
                test_all.extend(test_idx)
            test_acc.append(pair_metrics(data, well_pairs(data, test_all), scores)["pair_accuracy"])
            train_acc.append(np.mean(tr))
        out["logreg"][frac] = {"test": float(np.mean(test_acc)), "test_sd": float(np.std(test_acc)),
                               "train": float(np.mean(train_acc)), "wells_per_fold": float(np.mean(n_wells)), "reps": len(test_acc)}
    for f in sorted(ANALYSIS.glob("pairs_net_*_frac*_dev_seed*.json")) + sorted(RESULTS.glob(f"pairs_net_enc*_{SPLIT}_seed*.json")):
        r = json.loads(f.read_text())
        out["net"].setdefault(r.get("train_fraction", 1.0), []).append((r["pair_accuracy"], r.get("train_pair_accuracy")))
    print("\n## Data efficiency: pair accuracy vs share of training wells (unseen batch)\n")
    print("| training wells | wells per fold | logistic regression (test) | logistic regression (training) | network, variant 18 (test) |")
    print("|---|---|---|---|---|")
    for frac in FRACTIONS:
        lr_ = out["logreg"][frac]
        net = out["net"].get(frac, [])
        net_s = (fmt(np.mean([a for a, _ in net]), np.std([a for a, _ in net]) if len(net) > 1 else None) + f" ({len(net)} run{'s' * (len(net) > 1)})") if net else "-"
        print(f"| {frac:.1%} | {lr_['wells_per_fold']:.0f} | {fmt(lr_['test'], lr_['test_sd'] if lr_['reps'] > 1 else None)} "
              f"| {lr_['train']:.3f} | {net_s} |")
    out["net"] = {str(k): v for k, v in out["net"].items()}
    out["logreg"] = {str(k): v for k, v in out["logreg"].items()}
    return out


# ---- where the paired models fail --------------------------------------------------------------

def pair_rows(per_rec: list[dict]) -> list[dict]:
    by = defaultdict(list)
    for r in per_rec:
        by[r["subject"]].append(r)
    rows = []
    for recs in by.values():
        for a, b in itertools.combinations(sorted(recs, key=lambda r: r["dpd"]), 2):
            if a["dpd"] == b["dpd"]:
                continue
            n_act = (a["n_active"] > 0) + (b["n_active"] > 0)
            rows.append({"day pair": f"{a['dpd']}/{b['dpd']}", "test batch": a["batch"], "cell line": a["cell_line"],
                         "activity": ["both silent", "one silent", "both active"][n_act],
                         "outcome": 1.0 if b["score"] > a["score"] else 0.5 if b["score"] == a["score"] else 0.0})
    return rows


def section_breakdown() -> dict:
    runs = defaultdict(list)
    for f in sorted(RESULTS.glob(f"pairs_*_{SPLIT}_seed*.json")):
        r = json.loads(f.read_text())
        if "per_recording" in r and r.get("train_fraction", 1.0) == 1.0:
            key = f.name.split(f"_{SPLIT}_")[0].replace("pairs_", "")
            runs[key].append(r)
    out = {}
    print("\n## Where the paired models fail (unseen batch; mean over seeds)")
    print("\nTraining vs test pair accuracy (a large gap = overfitting; similar = the model can't fit more):\n")
    print("| method | seeds | training pairs | test pairs | gap |\n|---|---|---|---|---|")
    for key, rs in runs.items():
        tr = [r["train_pair_accuracy"] for r in rs if r.get("train_pair_accuracy") is not None]
        te = [r["pair_accuracy"] for r in rs]
        out[key] = {"train": float(np.mean(tr)) if tr else None, "test": float(np.mean(te)), "test_sd": float(np.std(te)), "groups": {}}
        print(f"| {key} | {len(rs)} | {fmt(np.mean(tr)) if tr else '-'} | {fmt(np.mean(te), np.std(te) if len(te) > 1 else None)} "
              f"| {np.mean(tr) - np.mean(te):+.3f} |" if tr else f"| {key} | {len(rs)} | - | {fmt(np.mean(te))} | - |")
    for gname in ("day pair", "test batch", "activity", "cell line"):
        names = sorted({row[gname] for rs in runs.values() for row in pair_rows(rs[0]["per_recording"])}, key=str)
        print(f"\nBy {gname}:\n\n| {gname} | pairs | " + " | ".join(runs) + " |\n|---|---|" + "---|" * len(runs))
        for name in names:
            cells, n = [], 0
            for key, rs in runs.items():
                accs = []
                for r in rs:
                    sel = [row["outcome"] for row in pair_rows(r["per_recording"]) if row[gname] == name]
                    n = len(sel)
                    if sel:
                        accs.append(np.mean(sel))
                cells.append(fmt(np.mean(accs)) if accs else "-")
                out[key]["groups"].setdefault(gname, {})[str(name)] = {"n": n, "accuracy": float(np.mean(accs)) if accs else None}
            print(f"| {name} | {n} | " + " | ".join(cells) + " |")
    return out


# ---- data efficiency 2: recording length -----------------------------------------------------

@torch.no_grad()
def section_length(wells, recs, data, models_dir: Path) -> dict:
    X = np.stack([d.feats for d in data])
    batch = np.array([d.well.batch for d in data])
    Xt = {t: np.stack([well_features(truncate(r, t)) for r in recs]) for t in LENGTHS_S}
    out = {"logreg": {}, "net": defaultdict(dict), "net_features": defaultdict(dict)}
    for t in LENGTHS_S:  # weights from full-length training recordings, test features from the first t seconds
        scores, test_all = {}, []
        for _, mask in batch_folds(batch):
            s, _, _ = logreg_pair_scores(data, X, Xt[t], np.flatnonzero(~mask), np.flatnonzero(mask))
            scores.update(s)
            test_all.extend(np.flatnonzero(mask))
        out["logreg"][t] = pair_metrics(data, well_pairs(data, test_all), scores)["pair_accuracy"]
    files = sorted(models_dir.glob("pairs_*_dev_seed*_test*.pt"))
    if files:
        device = get_device()
        wd = load_well_data(wells, DAYS, "age", features=True)
        n_bins = 500
        scores = defaultdict(lambda: defaultdict(dict))  # (method, seed) -> t -> {i: score}
        for f in files:
            meta = torch.load(f, map_location=device, weights_only=False)
            model = make_scorer(Path(meta["ckpt"]), meta["n_features"], device)
            model.load_state_dict(meta["state_dict"])
            model.eval()
            test_b = meta["fold"].split()[-1]
            for i in np.flatnonzero(batch == test_b):
                d = wd[i]
                starts = list(range(0, d.counts.shape[1] - n_bins + 1, n_bins))
                z = torch.cat([model.well.embed_windows(stack([(d, s) for s in starts[j: j + 64]], n_bins, device))
                               for j in range(0, len(starts), 64)])
                for t in LENGTHS_S:
                    k = max(1, min(len(starts), int(t / WINDOW_S)))
                    feats = torch.as_tensor(Xt[t][i], dtype=torch.float32, device=device)[None] if model.feat is not None else None
                    scores[(meta["method"], meta["seed"])][t][i] = float(model(z[None, :k], feats)[0])
            print(f"  scored {f.name}", flush=True)
        for (method, seed), by_t in scores.items():
            for t, s in by_t.items():
                out[method][t][seed] = pair_metrics(data, well_pairs(data, list(s)), s)["pair_accuracy"]
    print("\n## Data efficiency: recording length at test time (models trained on full 5-minute recordings)\n")
    print("| test recording | logistic regression | network, variant 18 | network, variant 19 |\n|---|---|---|---|")
    for t in LENGTHS_S:
        cell = lambda m: fmt(np.mean(list(out[m][t].values())), np.std(list(out[m][t].values()))) if out[m].get(t) else "-"
        print(f"| first {t if t < 60 else t / 60:g} {'s' if t < 60 else 'min'} | {out['logreg'][t]:.3f} | {cell('net')} | {cell('net_features')} |")
    return {k: {str(t): v for t, v in d.items()} for k, d in out.items()}


# ---- variant 20: ensemble from saved scores --------------------------------------------------

def section_ensemble() -> dict:
    from src.training.pairs_ensemble import accuracy, pair_outcomes, variant20, well_bootstrap_diff
    lr = json.loads((RESULTS / f"pairs_logreg_{SPLIT}_seed0.json").read_text())["per_recording"]
    nets = {json.loads(f.read_text())["seed"]: json.loads(f.read_text())["per_recording"]
            for f in RESULTS.glob(f"pairs_net_enc*_{SPLIT}_seed*.json")}
    if sorted(nets) != [0, 1, 2]:
        print(f"\n## Variant 20: needs variant 18 seeds 0, 1, 2 (have {sorted(nets)})")
        return {}
    ens = pair_outcomes(lr, variant20(lr, [nets[k] for k in (0, 1, 2)]))
    bar = pair_outcomes(lr, {r["session"]: r["score"] for r in lr})
    diff, ci = well_bootstrap_diff(ens, bar)
    by_day = {f"{a}/{b}": accuracy([o for o in ens if (o[1], o[2]) == (a, b)]) for a, b in ((6, 15), (15, 22), (22, 29))}
    out = {"pair_accuracy": accuracy(ens), "minus_bar": diff, "minus_bar_ci95": ci, "beats_bar": ci[0] > 0, "by_day_pair": by_day}
    print("\n## Variant 20: ensemble (variant 18 seeds averaged, 50/50 with logistic regression)\n")
    print(f"pair accuracy {out['pair_accuracy']:.3f} | " + ", ".join(f"{k} {v:.3f}" for k, v in by_day.items()))
    print(f"vs logistic regression: {diff:+.3f}, 95% interval [{ci[0]:+.3f}, {ci[1]:+.3f}] (resampling wells) -> "
          f"{'beats the bar' if out['beats_bar'] else 'does not beat the bar'}")
    return out


# ---- confidence: accuracy vs coverage, calibration --------------------------------------------------

def section_confidence() -> dict:
    from src.training.pairs_ensemble import (COVERAGES, as_scores, calibration, coverage_accuracy, pair_margins,
                                             variant20)
    runs = defaultdict(list)
    for f in sorted(RESULTS.glob(f"pairs_*_{SPLIT}_seed*.json")):
        r = json.loads(f.read_text())
        if "per_recording" in r and r.get("train_fraction", 1.0) == 1.0:
            runs[f.name.split(f"_{SPLIT}_")[0].replace("pairs_", "")].append(r)
    names = {"logreg": "logistic regression", "net_enc_multi_exclfold": "variant 18",
             "net_features_enc_multi_exclfold": "variant 19"}
    out = {}
    for key, rs in runs.items():
        cov = [coverage_accuracy(pair_margins(r["per_recording"], as_scores(r["per_recording"]))) for r in rs]
        cal = [calibration(pair_margins(r["per_recording"], as_scores(r["per_recording"]))) for r in rs]
        out[names.get(key, key)] = {"coverage": {c: float(np.mean([x[c] for x in cov])) for c in COVERAGES},
                                    "ece": float(np.mean([x["ece"] for x in cal])), "calibration_seed0": cal[0]["bins"]}
    if "logreg" in runs and "net_enc_multi_exclfold" in runs and len(runs["net_enc_multi_exclfold"]) == 3:
        lr = runs["logreg"][0]["per_recording"]
        nets = sorted(runs["net_enc_multi_exclfold"], key=lambda r: r["seed"])
        v20 = variant20(lr, [r["per_recording"] for r in nets])
        out["variant 20"] = {"coverage": coverage_accuracy(pair_margins(lr, v20)), "ece": None}
    print("\n## Confidence: accuracy on the most confident share of pairs (pairs ranked by |score difference|)\n")
    print("| method | " + " | ".join(f"{c:.0%} answered" for c in COVERAGES) + " | calibration gap (ECE) |")
    print("|---|" + "---|" * (len(COVERAGES) + 1))
    for m, v in out.items():
        print(f"| {m} | " + " | ".join(f"{v['coverage'][c]:.3f}" for c in COVERAGES)
              + f" | {v['ece']:.3f} |" if v["ece"] is not None else f"| {m} | "
              + " | ".join(f"{v['coverage'][c]:.3f}" for c in COVERAGES) + " | - |")
    for m in ("logistic regression", "variant 19"):
        if m in out:
            print(f"\nCalibration, {m} (seed 0): stated confidence vs how often it was right\n")
            print("| stated | pairs | mean stated | observed |\n|---|---|---|---|")
            for b in out[m]["calibration_seed0"]:
                print(f"| {b['bin']} | {b['n']} | {b['stated']:.2f} | {b['observed']:.2f} |")
    return {m: {**v, "coverage": {str(c): a for c, a in v["coverage"].items()}} for m, v in out.items()}


# ---- throughput ----------------------------------------------------------------------------------

def sync(device):
    if str(device) == "mps":
        torch.mps.synchronize()
    elif str(device).startswith("cuda"):
        torch.cuda.synchronize()


def section_throughput(ckpt: Path) -> dict:
    device = get_device()
    wells = select_wells()[:48]
    t0 = time.time()
    wd = load_well_data(wells, DAYS, "age", features=True)
    prep = (time.time() - t0) / len(wells)
    out = {"device": str(device), "data_prep_s_per_recording": prep}
    for name, nf in (("variant 18", 0), ("variant 19", len(FEATURES))):
        m = make_scorer(ckpt, nf, device)
        out[name] = {"parameters": sum(p.numel() for p in m.parameters()),
                     "trainable": sum(p.numel() for p in m.parameters() if p.requires_grad)}
    pairs = well_pairs(wd, range(len(wd)))
    a = lambda steps: argparse.Namespace(seed=0, lr=3e-4, steps=steps, pairs_per_batch=8, windows_per_well=8, n_bins=500,
                                         log_every=10 ** 9)
    times = []
    for steps in (3, 33):
        sync(device)
        t0 = time.time()
        model = train_scorer(wd, pairs, ckpt, False, a(steps), device)
        sync(device)
        times.append(time.time() - t0)
    step_s = (times[1] - times[0]) / 30
    out["train_s_per_step"] = step_s
    out["train_windows_per_s"] = 8 * 2 * 8 / step_s
    out["train_2000_steps_min"] = 2000 * step_s / 60
    idx = list(range(24))
    sync(device)
    t0 = time.time()
    score_recordings(model, wd, idx, 500, device)
    sync(device)
    inf = (time.time() - t0) / len(idx)
    n_win = np.mean([wd[i].counts.shape[1] // 500 for i in idx])
    out["inference_s_per_recording"] = inf
    out["inference_windows_per_s"] = n_win / inf
    X = np.stack([d.feats for d in wd])
    t0 = time.time()
    fit_logreg_weights(X, pairs)
    out["logreg_fit_s"] = time.time() - t0
    t0 = time.time()
    for w in wells[:24]:
        well_features(w.load())
    out["features_s_per_recording"] = (time.time() - t0) / 24
    print(f"\n## Throughput on this machine ({device})\n")
    print("| measure | value |\n|---|---|")
    for name in ("variant 18", "variant 19"):
        print(f"| parameters, {name} | {out[name]['parameters']:,} total, {out[name]['trainable']:,} trained |")
    print(f"| data preparation (load, bin, features) | {prep * 1000:.1f} ms per recording |")
    print(f"| feature extraction only (logistic regression input) | {out['features_s_per_recording'] * 1000:.1f} ms per recording |")
    print(f"| training | {step_s:.3f} s per step, {out['train_windows_per_s']:.0f} windows/s; 2000 steps = {out['train_2000_steps_min']:.1f} min |")
    print(f"| inference, network | {inf:.2f} s per 5-minute recording ({out['inference_windows_per_s']:.0f} windows/s) |")
    print(f"| logistic regression fit (all training pairs) | {out['logreg_fit_s'] * 1000:.1f} ms |")
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sections", nargs="+", choices=["age", "curve", "breakdown", "length", "throughput", "ensemble",
                                                     "confidence"],
                   default=["age", "curve", "breakdown", "ensemble", "length", "throughput"])
    p.add_argument("--models", type=Path, default=Path("checkpoints/pairs"), help="Saved networks (pairs_kcl --save-models)")
    p.add_argument("--ckpt", type=Path, default=Path("checkpoints/enc_multi_excl1.pt"), help="Encoder for the throughput test")
    p.add_argument("--split", choices=["dev", "final"], default="dev",
                   help="final: breakdown, ensemble and confidence from the final-test results (needs pairs_kcl --final-test)")
    args = p.parse_args()
    global SPLIT, OUT
    SPLIT = args.split
    if SPLIT == "final":
        if set(args.sections) - {"breakdown", "ensemble", "confidence"}:
            p.error("--split final works with the breakdown, ensemble and confidence sections only")
        OUT = OUT.with_name("eval_report_final.json")
    report = json.loads(OUT.read_text()) if OUT.exists() else {}
    light = load_light() if {"age", "curve", "length"} & set(args.sections) else None
    for s in args.sections:
        if s == "age":
            report["age"] = section_age(light[2])
        elif s == "curve":
            report["curve"] = section_curve(light[2])
        elif s == "breakdown":
            report["breakdown"] = section_breakdown()
        elif s == "length":
            report["length"] = section_length(*light, args.models)
        elif s == "throughput":
            report["throughput"] = section_throughput(args.ckpt)
        elif s == "ensemble":
            report["ensemble"] = section_ensemble()
        elif s == "confidence":
            report["confidence"] = section_confidence()
    OUT.write_text(json.dumps(report, indent=1, default=str))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
