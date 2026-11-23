"""Disease classification on Mossink et al. 2021: control vs Kleefstra syndrome vs MELAS, for unseen donor lines.

Plan, written before running: docs/experiments.md (2026-11-18, "Mossink et al. 2021: disease classification").
Development is leave-one-line-out over 14 lines; lines Control10, KS4 and MELAS3 are reserved for one final
test. The network uses checkpoints/spike_encoder.pt (pretrained on DANDI:001603 only, never on Mossink), frozen,
trained from the encoder cache (src/training/embed_cache.py).

Usage:
    python -m src.training.mossink_disease                         # development, every method, 3 seeds
    python -m src.training.mossink_disease --summarize             # table + comparisons with the bar
    python -m src.training.mossink_disease --final-test --methods logreg net_features   # once, at the end
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from src.data.kcl import FEATURES, well_features
from src.data.pretrain import recording_rates
from src.data.spike_format import SpikeRecording
from src.training.embed_cache import build_cache, cached_windows, grid_picks
from src.training.finetune_kcl import BIN_MS, WellData, WholeWellClassifier, optimizer_groups
from src.training.pretrain import load_encoder
from src.training.train import get_device

MANIFEST = Path("data/processed/spikes/manifest.csv")
RESULTS = Path("data/processed/mossink/results")
CLASSES = ("control", "kleefstra", "melas")
CONDITION = {"Control": "control", "KS": "kleefstra", "MELAS": "melas"}
RESERVED_LINES = frozenset({"Control10", "KS4", "MELAS3"})  # final test, chosen 2026-11-18 before any result
METHODS = ("logreg", "rf", "net", "net_features")
N_BOOT = 10_000
NEAR_DUPLICATE_SHARE = 0.75  # same plate position under two lines and >= 75% of electrodes identical: one recording


@dataclass
class MossinkWell:
    path: str
    subject: str  # line[_coating]_MEA<n>_<well>[_noBDNF], e.g. Control6_hLAM_MEA1_A1
    session: str
    line: str  # donor line, e.g. Control6, KS2, MELAS1
    condition: str  # control / kleefstra / melas
    mea: str
    culture: str = "standard"  # "noBDNF": grown without BDNF (6 KS4 wells on MEA31), found 2026-11-23

    def load(self) -> SpikeRecording:
        return SpikeRecording.load(self.path)


def line_of(subject: str) -> str:
    return subject.split("_")[0]


def culture_of(subject: str) -> str:
    return "noBDNF" if subject.endswith("_noBDNF") else "standard"


def well_position(subject: str) -> tuple[str, str] | None:
    """(plate, well), e.g. ("MEA3", "B6"): two lines can't share one physical well."""
    parts = subject.split("_")
    return next(((p, parts[i + 1]) for i, p in enumerate(parts[:-1]) if p.startswith("MEA")), None)


def same_recording(a: SpikeRecording, b: SpikeRecording, share: float = NEAR_DUPLICATE_SHARE) -> bool:
    """Most electrodes carry identical spike trains: one recording stored twice (2026-11-23: Control2/MELAS1
    MEA3_B6 and MEA5_D2 match on 11 of 12 electrodes, so the byte-identical check missed them)."""
    if a.n_units != b.n_units or a.n_units == 0:
        return False
    same = sum(len(x) == len(y) and np.array_equal(x, y) for x, y in zip(a.spike_times, b.spike_times))
    return same >= share * a.n_units


def reserved_lines_seen(meta: dict) -> set[str]:
    """Reserved lines an encoder was pretrained on, or validated on (validation picks the saved checkpoint)."""
    if "train_subjects" not in meta:
        raise ValueError("the checkpoint doesn't record its pretraining subjects, so it can't be checked")
    seen = {line_of(s) for s in meta["train_subjects"]} & RESERVED_LINES
    if "mossink2021" in meta.get("datasets", []):
        from src.training.pretrain import MOSSINK_VAL_LINES
        seen |= set(MOSSINK_VAL_LINES) & RESERVED_LINES
    return seen


def load_clean_encoder(ckpt: Path, device):
    """load_encoder, refusing any encoder that saw a reserved line (the multi-dataset encoders all did)."""
    encoder, meta = load_encoder(ckpt, device)
    seen = reserved_lines_seen(meta)
    if seen:
        raise ValueError(f"{ckpt} was pretrained or validated on reserved lines {sorted(seen)}: using it here would "
                         "leak the final test. Use checkpoints/spike_encoder.pt (DANDI:001603 only).")
    return encoder, meta


def condition_of(line: str) -> str:
    prefix = line.rstrip("0123456789")
    if prefix not in CONDITION:
        raise ValueError(f"unexpected Mossink line {line!r}")
    return CONDITION[prefix]


def near_duplicate_subjects(rows: list[dict], loader=SpikeRecording.load) -> set[str]:
    """Subjects stored at the same plate position under two lines whose spike trains are mostly identical."""
    by_position = defaultdict(list)
    for r in rows:
        if (pos := well_position(r["subject"])) is not None:
            by_position[pos].append(r)
    out = set()
    for group in by_position.values():
        if len({line_of(r["subject"]) for r in group}) < 2:
            continue
        recs = {r["subject"]: loader(r["path"]) for r in group}
        for i, a in enumerate(group):
            for b in group[i + 1:]:
                if line_of(a["subject"]) != line_of(b["subject"]) and same_recording(recs[a["subject"]], recs[b["subject"]]):
                    out |= {a["subject"], b["subject"]}
    return out


def load_wells(manifest: Path = MANIFEST, near_duplicates: bool = True, loader=SpikeRecording.load) -> list[MossinkWell]:
    """Mossink wells from the manifest; every copy of a recording stored under more than one well is dropped.

    Byte-identical copies (9 Control2/MELAS1 wells) are found by content hash. With near_duplicates (default since
    2026-11-23) wells sharing a plate position under two lines whose electrodes are mostly identical are dropped
    too (2 more Control2/MELAS1 pairs). The reported 2026-11-18 results used the hash check only."""
    with open(manifest) as fh:
        rows = [r for r in csv.DictReader(fh) if r["dataset"] == "mossink2021"]
    copies = Counter(r["content_hash"] for r in rows)
    rows = [r for r in rows if copies[r["content_hash"]] == 1]  # e.g. the 9 Control2/MELAS1 wells: labels contradict
    if near_duplicates:
        near = near_duplicate_subjects(rows, loader)
        rows = [r for r in rows if r["subject"] not in near]
    out = []
    for r in rows:
        line = line_of(r["subject"])
        mea = next((p for p in r["subject"].split("_") if p.startswith("MEA")), "")
        out.append(MossinkWell(r["path"], r["subject"], r["session"], line, condition_of(line), mea,
                               culture_of(r["subject"])))
    return out


def select_wells(final_test: bool = False, manifest: Path = MANIFEST) -> list[MossinkWell]:
    """Development: the reserved lines are left out entirely. Final test: everything (train on the rest)."""
    return [w for w in load_wells(manifest) if final_test or w.line not in RESERVED_LINES]


def line_folds(lines: np.ndarray, final_test: bool = False) -> list[tuple[str, np.ndarray]]:
    """(name, test mask): leave one line out (development), or the reserved lines as one test set (final)."""
    lines = np.asarray(lines)
    if final_test:
        return [("final test (" + ", ".join(sorted(RESERVED_LINES)) + ")", np.isin(lines, list(RESERVED_LINES)))]
    return [(line, lines == line) for line in sorted(set(lines))]


def load_data(wells: list[MossinkWell], features: bool = True) -> list[WellData]:
    out = []
    for w in wells:
        rec = w.load()
        out.append(WellData(
            counts=np.minimum(rec.bin(BIN_MS), 255).astype(np.uint8),
            rate=recording_rates(rec, BIN_MS),
            pos=rec.positions_um if rec.positions_um is not None else np.zeros((rec.n_units, 2), np.float32),
            has_pos=rec.positions_um is not None,
            label=CLASSES.index(w.condition),
            well=w,
            feats=well_features(rec) if features else None,
        ))
    return out


# ---- feature baselines (same settings as scripts/kcl_baseline.py's classifier) -------------------------------

def baseline_model(kind: str, seed: int = 0):
    if kind == "logreg":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000))
    if kind == "rf":
        return make_pipeline(SimpleImputer(strategy="median"),
                             RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=seed, n_jobs=-1))
    raise ValueError(kind)


# ---- network: whole-well model on the frozen encoder, trained from the cache -----------------------------------

def make_network(ckpt: Path, use_features: bool, device) -> WholeWellClassifier:
    encoder, _ = load_clean_encoder(ckpt, device)
    for name, p in encoder.named_parameters():  # frozen: only the encoder's pooling (never pretrained) learns
        p.requires_grad = name.startswith("pool.")
    return WholeWellClassifier(encoder, len(CLASSES), n_features=len(FEATURES) if use_features else 0).to(device)


def set_train_mode(model: WholeWellClassifier) -> None:
    model.train()
    model.encoder.eval()  # the frozen encoder stays in eval mode, as in finetune_kcl and pairs_kcl


def train_network(data: list[WellData], train_idx, cache, use_features: bool, args, device) -> WholeWellClassifier:
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = make_network(args.ckpt, use_features, device)
    if use_features:
        model.set_feature_scaling(np.stack([data[i].feats for i in train_idx]))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(optimizer_groups(model, args.lr), lr=args.lr, weight_decay=0.01)
    warmup = max(1, args.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(s / args.steps, 1.0))))
    labels = np.array([data[i].label for i in train_idx])
    by_class = [np.asarray(train_idx)[labels == c] for c in range(len(CLASSES)) if (labels == c).any()]
    loss_fn, K, running = nn.CrossEntropyLoss(), args.windows_per_well, 0.0
    set_train_mode(model)
    for step in range(1, args.steps + 1):
        chosen = [int(rng.choice(by_class[rng.integers(len(by_class))])) for _ in range(args.wells_per_batch)]
        picks = [(i, int(rng.integers(0, len(cache[i])))) for i in chosen for _ in range(K)]
        z = cached_windows(model.encoder, cache, picks, device).reshape(len(chosen), K, -1)
        feats = (torch.as_tensor(np.stack([data[i].feats for i in chosen]), dtype=torch.float32, device=device)
                 if use_features else None)
        loss = loss_fn(model.classify(z, feats), torch.tensor([data[i].label for i in chosen], device=device))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        running += loss.item()
        if step % args.log_every == 0:
            print(f"      step {step:5d} | loss {running / args.log_every:.3f}", flush=True)
            running = 0.0
    return model


@torch.no_grad()
def predict_network(model: WholeWellClassifier, data: list[WellData], idx, cache, device) -> np.ndarray:
    """Class probabilities (len(idx), n_classes), each well from all of its non-overlapping windows."""
    model.eval()
    out = []
    for i in idx:
        z = cached_windows(model.encoder, cache, grid_picks(cache, i), device)
        feats = (torch.as_tensor(data[i].feats, dtype=torch.float32, device=device)[None]
                 if model.feat_head is not None else None)
        out.append(model.classify(z[None], feats).softmax(-1)[0].cpu().numpy())
    set_train_mode(model)
    return np.stack(out)


# ---- measures ---------------------------------------------------------------------------------------------------

def metrics(y: np.ndarray, proba: np.ndarray, lines: np.ndarray) -> dict:
    pred = proba.argmax(1)
    votes = {}
    for line in sorted(set(lines)):
        m = lines == line
        counts = np.bincount(pred[m], minlength=len(CLASSES))
        votes[line] = {"true": CLASSES[int(y[m][0])], "voted": CLASSES[int(counts.argmax())],
                       "share_right": float((pred[m] == y[m]).mean()), "n": int(m.sum())}
    disease = y != CLASSES.index("control")
    auc = float(roc_auc_score(disease, 1 - proba[:, 0])) if 0 < disease.sum() < len(y) else float("nan")
    return {"balanced_accuracy": float(balanced_accuracy_score(y, pred)), "accuracy": float((pred == y).mean()),
            "lines_right": int(sum(v["true"] == v["voted"] for v in votes.values())), "n_lines": len(votes),
            "control_vs_disease_auc": auc, "n_wells": int(len(y)), "by_line": votes,
            "confusion": [[int(((y == a) & (pred == b)).sum()) for b in range(len(CLASSES))] for a in range(len(CLASSES))]}


def line_bootstrap_diff(y, pred_a, pred_b, lines, n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, list[float] | None]:
    """Balanced accuracy of a minus b on the same wells, 95% interval from resampling lines within each class.

    The interval is None when a class has a single line (e.g. the final test: one line per class): resampling
    can't vary it, so the interval would collapse to the point estimate and say nothing about uncertainty."""
    y, pred_a, pred_b, lines = map(np.asarray, (y, pred_a, pred_b, lines))
    by_class = defaultdict(list)
    for line in sorted(set(lines)):
        by_class[int(y[lines == line][0])].append(np.flatnonzero(lines == line))
    point = balanced_accuracy_score(y, pred_a) - balanced_accuracy_score(y, pred_b)
    if min(len(group) for group in by_class.values()) < 2:
        return float(point), None
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([group[k] for group in by_class.values() for k in rng.integers(0, len(group), len(group))])
        diffs.append(balanced_accuracy_score(y[idx], pred_a[idx]) - balanced_accuracy_score(y[idx], pred_b[idx]))
    return float(point), [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]


def result_path(results_dir: Path, method: str, split: str, seed: int) -> Path:
    return results_dir / f"mossink_{method}_{split}_seed{seed}.json"


def summarize(results_dir: Path, split: str) -> None:
    files = sorted(results_dir.glob(f"mossink_*_{split}_seed*.json"))
    if not files:
        print(f"no {split} results in {results_dir}")
        return
    runs = defaultdict(list)
    for f in files:
        runs[json.loads(f.read_text())["method"]].append(json.loads(f.read_text()))
    print(f"{'method':14} {'seeds':>5} {'balanced acc':>16} {'lines right':>11} {'ctrl/disease AUC':>16}")
    for m in METHODS:
        if m not in runs:
            continue
        r = runs[m]
        ba = [x["balanced_accuracy"] for x in r]
        print(f"{m:14} {len(r):5d} {np.mean(ba):8.3f} +/- {np.std(ba):.3f} "
              f"{np.mean([x['lines_right'] for x in r]):6.1f} / {r[0]['n_lines']} {np.mean([x['control_vs_disease_auc'] for x in r]):16.3f}")
    if "logreg" not in runs:
        return
    bar = runs["logreg"][0]
    lines = np.array([w["line"] for w in bar["per_well"]])
    y = np.array([CLASSES.index(w["true"]) for w in bar["per_well"]])
    pred_bar = np.array([int(np.argmax(w["proba"])) for w in bar["per_well"]])
    print("\nminus logistic regression (balanced accuracy, 95% interval from resampling lines within class):")
    for m in ("rf", "net", "net_features"):
        for r in runs.get(m, []):
            by = {w["session"]: int(np.argmax(w["proba"])) for w in r["per_well"]}
            pred = np.array([by[w["session"]] for w in bar["per_well"]])
            d, ci = line_bootstrap_diff(y, pred, pred_bar, lines)
            if ci is None:
                print(f"  {m:14} seed {r['seed']}: {d:+.3f} (no interval: only one line per class, so this can't "
                      f"show the network beats the bar)")
                continue
            print(f"  {m:14} seed {r['seed']}: {d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] -> "
                  f"{'beats the bar' if ci[0] > 0 else 'does not beat the bar'}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--ckpt", type=Path, default=Path("checkpoints/spike_encoder.pt"))
    p.add_argument("--n-bins", type=int, default=500)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--wells-per-batch", type=int, default=8)
    p.add_argument("--windows-per-well", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--log-every", type=int, default=1000)
    p.add_argument("--results-dir", type=Path, default=RESULTS)
    p.add_argument("--final-test", action="store_true",
                   help="Train on the 14 development lines, test once on the reserved lines (Control10, KS4, MELAS3)")
    p.add_argument("--summarize", action="store_true", help="Only print the table of saved results")
    args = p.parse_args()
    split = "final" if args.final_test else "dev"
    if args.summarize:
        summarize(args.results_dir, split)
        return
    if args.final_test:
        print("*** FINAL TEST: scoring the reserved lines. Don't tune anything on this result. ***")

    device = get_device()
    wells = select_wells(args.final_test)
    t0 = time.time()
    data = load_data(wells)
    y = np.array([d.label for d in data])
    lines = np.array([w.line for w in wells])
    print(f"{len(wells)} wells, {len(set(lines))} lines ({dict(Counter(w.condition for w in wells))}), device {device}, "
          f"loaded in {time.time() - t0:.0f} s")
    assert args.final_test or not set(lines) & RESERVED_LINES, "reserved lines must not appear in development"
    folds = line_folds(lines, args.final_test)
    X = np.stack([d.feats for d in data])
    cache = None
    args.results_dir.mkdir(parents=True, exist_ok=True)
    for method in args.methods:
        if method.startswith("net") and cache is None:
            t0 = time.time()
            encoder, _ = load_clean_encoder(args.ckpt, device)
            cache = build_cache(encoder, data, range(len(data)), args.n_bins, device)
            print(f"cached {sum(len(c) for c in cache.values())} windows for {args.ckpt.name} ({time.time() - t0:.0f} s)", flush=True)
        for seed in ([0] if method == "logreg" else args.seeds):  # logistic regression is deterministic
            t0 = time.time()
            proba = np.zeros((len(y), len(CLASSES)))
            scored = np.zeros(len(y), bool)
            for name, test in folds:
                train_idx, test_idx = np.flatnonzero(~test), np.flatnonzero(test)
                if method in ("logreg", "rf"):
                    clf = baseline_model(method, seed).fit(X[train_idx], y[train_idx])
                    proba[np.ix_(test_idx, clf.classes_)] = clf.predict_proba(X[test_idx])
                else:
                    run_args = argparse.Namespace(**{**vars(args), "seed": seed})
                    model = train_network(data, train_idx, cache, method == "net_features", run_args, device)
                    proba[test_idx] = predict_network(model, data, test_idx, cache, device)
                scored[test_idx] = True
            idx = np.flatnonzero(scored)
            if args.final_test:
                assert set(lines[idx]) == set(RESERVED_LINES), "final scores must come from the reserved lines only"
            m = metrics(y[idx], proba[idx], lines[idx])
            out = {"task": "mossink_disease", "method": method, "split": split, "seed": seed, "ckpt": str(args.ckpt),
                   "classes": list(CLASSES), **m,
                   "per_well": [{"session": wells[i].session, "line": wells[i].line, "true": wells[i].condition,
                                 "culture": wells[i].culture,
                                 "proba": [round(float(v), 6) for v in proba[i]]} for i in idx],
                   "args": {k: str(v) for k, v in vars(args).items()}}
            path = result_path(args.results_dir, method, split, seed)
            path.write_text(json.dumps(out, indent=1))
            print(f"{method} seed {seed}: balanced accuracy {m['balanced_accuracy']:.3f}, lines right "
                  f"{m['lines_right']}/{m['n_lines']}, control vs disease AUC {m['control_vs_disease_auc']:.3f} "
                  f"({time.time() - t0:.0f} s) -> {path.name}", flush=True)
    summarize(args.results_dir, split)


if __name__ == "__main__":
    main()
