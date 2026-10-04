"""Train the spike encoder on a KCL well-level task (developmental age by default), leave-one-batch-out.

For each held-out batch: start from the pretrained encoder (or random weights), put a
linear head on its pooled embedding, and train on random windows from the other batches'
wells, with every class sampled equally often. A test well is predicted by averaging
logits over all its non-overlapping windows. With --model well, the encoder's window
embeddings are combined across a whole well by attention instead (WholeWellClassifier),
so the model judges minutes of recording, not 5 s. Same wells and folds as
scripts/kcl_baseline.py, so the two are directly comparable.

Usage:
    python -m src.training.finetune_kcl                     # pretrained init, full fine-tune
    python -m src.training.finetune_kcl --init scratch      # same model, random weights
    python -m src.training.finetune_kcl --freeze            # only pooling + head train
    python -m src.training.finetune_kcl --model well        # one prediction from all of a well's windows
    python -m src.training.finetune_kcl --model well --encoder-lr-scale 0.1   # gentler fine-tuning of the encoder
    python -m src.training.finetune_kcl --model well --freeze --features     # network + the baseline's 9 features
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from torch import nn

from src.data.kcl import FEATURES, TASKS, KCLWell, age_metrics, batch_folds, select_wells, task_label, well_features
from src.data.pretrain import RATE_FLOOR, recording_rates
from src.models.cnn import SpikeCNN
from src.models.spike_encoder import SpikeEncoder
from src.training.pretrain import load_encoder
from src.training.train import get_device

BIN_MS = 10.0
RESULTS = Path("data/processed/kcl/results")
FEATURE_LR_SCALE = 10.0  # --features: the linear feature weights need logistic-regression-sized values within 2000 steps


@dataclass
class WellData:
    counts: np.ndarray  # (n_units, n_bins) uint8, 10 ms bins
    rate: np.ndarray  # (n_units,) mean count per bin over the whole recording
    pos: np.ndarray  # (n_units, 2) um; zeros if unknown
    has_pos: bool
    label: int
    well: KCLWell
    feats: np.ndarray | None = None  # (len(FEATURES),) whole-recording activity features, only with --features


def load_well_data(wells: list[KCLWell], classes: list, task: str, features: bool = False) -> list[WellData]:
    out = []
    for w in wells:
        rec = w.load()
        out.append(WellData(
            counts=np.minimum(rec.bin(BIN_MS), 255).astype(np.uint8),
            rate=recording_rates(rec, BIN_MS),
            pos=rec.positions_um if rec.positions_um is not None else np.zeros((rec.n_units, 2), np.float32),
            has_pos=rec.positions_um is not None,
            label=classes.index(task_label(w, task)),
            well=w,
            feats=well_features(rec) if features else None,
        ))
    return out


def stack(items: list[tuple[WellData, int]], n_bins: int, device) -> dict[str, torch.Tensor]:
    """Windows (well, start bin) -> padded batch tensors."""
    U = max(d.counts.shape[0] for d, _ in items)
    B = len(items)
    t = {"counts": np.zeros((B, U, n_bins), np.float32), "rate": np.ones((B, U), np.float32),
         "pos": np.zeros((B, U, 2), np.float32), "unit_mask": np.zeros((B, U), bool),
         "has_pos": np.zeros(B, bool)}
    for b, (d, t0) in enumerate(items):
        n = d.counts.shape[0]
        t["counts"][b, :n] = d.counts[:, t0 : t0 + n_bins]
        t["rate"][b, :n], t["pos"][b, :n] = d.rate, d.pos
        t["unit_mask"][b, :n], t["has_pos"][b] = True, d.has_pos
    return {k: torch.from_numpy(v).to(device) for k, v in t.items()}


def augment_batch(t: dict[str, torch.Tensor], n_wells: int, p_drop: float = 0.2,
                  keep_range: tuple[float, float] = (0.7, 1.0)) -> dict[str, torch.Tensor]:
    """Training-only changes to a batch of n_wells equal groups of windows (one group per well).

    Electrode dropout: each electrode is hidden with probability p_drop, the same ones in all of a
    well's windows, never all of a well's electrodes. Spike thinning: every spike is kept with a
    probability q drawn per well from keep_range, and the unit rates the model sees are scaled by q
    to match, as if the detector had been less sensitive (sensitivity varies between plates and labs).
    """
    B, U, _ = t["counts"].shape
    K, dev = B // n_wells, t["counts"].device
    q = torch.empty(n_wells, device=dev).uniform_(*keep_range).repeat_interleave(K)
    counts = torch.binomial(t["counts"], q[:, None, None].expand_as(t["counts"]))
    real = t["unit_mask"].view(n_wells, K, U)[:, 0]  # the same electrodes in every window of a well
    keep = (torch.rand(n_wells, U, device=dev) >= p_drop) & real
    keep = torch.where(keep.any(1, keepdim=True), keep, real).repeat_interleave(K, 0)  # never drop them all
    return {**t, "counts": counts * keep[..., None], "unit_mask": keep,
            "rate": torch.where(keep, (t["rate"] * q[:, None]).clamp(min=RATE_FLOOR), t["rate"])}


class WellClassifier(nn.Module):
    def __init__(self, encoder: SpikeEncoder, n_classes: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(encoder.config["d"], n_classes))

    def forward(self, t: dict) -> torch.Tensor:
        return self.head(self.encoder.embed(t["counts"], t["rate"], t["unit_mask"], t["pos"], t["has_pos"]))


class WholeWellClassifier(nn.Module):
    """Whole-well model: the encoder embeds each window, then attention across all of a well's windows.

    Most 5 s windows of a KCL well are empty (45-77% have no spikes, depending on the day), and
    the timing features that carry the baseline (bursts, synchrony) need minutes of recording,
    so the decision is made per well, not per window. Windows get no time position, so any
    number of windows in any order works (other labs record for other lengths). Training sees a
    random sample of windows per well; prediction uses all of them.
    """

    def __init__(self, encoder: SpikeEncoder, n_classes: int, dropout: float = 0.2, n_features: int = 0,
                 ordinal: bool = False) -> None:
        super().__init__()
        d = encoder.config["d"]
        self.encoder = encoder
        self.mix = nn.TransformerEncoderLayer(d, encoder.config["heads"], 4 * d, 0.1, activation="gelu",
                                              batch_first=True, norm_first=True)
        self.pool = nn.Linear(d, 1)
        # ordinal: one age score per well and n_classes - 1 ordered thresholds (proportional odds), see ordinal_log_probs
        self.ordinal = ordinal
        n_out = 1 if ordinal else n_classes
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(dropout), nn.Linear(d, n_out))
        if ordinal:
            self.first_threshold = nn.Parameter(torch.tensor(-1.0))
            self.threshold_gaps = nn.Parameter(torch.zeros(n_classes - 2))  # softplus keeps the thresholds in order
        self.feat_head = None
        if n_features:  # whole-recording features as an extra linear term: the head is linear in [embedding, features]
            self.feat_head = nn.Linear(n_features, n_out, bias=False)
            self.register_buffer("feat_mean", torch.zeros(n_features))  # set from the training wells (set_feature_scaling)
            self.register_buffer("feat_std", torch.ones(n_features))

    def set_feature_scaling(self, feats: np.ndarray) -> None:
        """Standardize features with the training wells' mean and SD, so test wells never influence the scaling."""
        self.feat_mean.copy_(torch.as_tensor(feats.mean(0), dtype=torch.float32))
        self.feat_std.copy_(torch.as_tensor(feats.std(0), dtype=torch.float32).clamp(min=1e-6))

    def embed_windows(self, t: dict) -> torch.Tensor:
        """One vector per window: (n_windows, d)."""
        return self.encoder.embed(t["counts"], t["rate"], t["unit_mask"], t["pos"], t["has_pos"])

    def classify(self, z: torch.Tensor, feats: torch.Tensor | None = None) -> torch.Tensor:
        """Window embeddings (n_wells, n_windows, d) [+ features (n_wells, n_features)] -> logits (n_wells, n_classes).

        With the ordinal head the logits are log class probabilities, so softmax and cross-entropy work unchanged
        (cross-entropy then is the proportional-odds likelihood)."""
        h = self.mix(z)
        a = self.pool(h).softmax(1)
        out = self.head((a * h).sum(1))
        if self.feat_head is not None:
            out = out + self.feat_head((feats - self.feat_mean) / self.feat_std)
        return self.ordinal_log_probs(out) if self.ordinal else out

    def thresholds(self) -> torch.Tensor:
        """The n_classes - 1 ordered cut points on the age score."""
        rest = self.first_threshold + torch.cumsum(nn.functional.softplus(self.threshold_gaps), 0)
        return torch.cat([self.first_threshold.view(1), rest])

    def ordinal_log_probs(self, score: torch.Tensor) -> torch.Tensor:
        """Age score (n_wells, 1) -> log class probabilities: P(older than class k) = sigmoid(score - threshold_k)."""
        older = torch.sigmoid(score - self.thresholds())  # (n_wells, n_classes - 1), decreasing in k
        ones, zeros = older.new_ones(len(older), 1), older.new_zeros(len(older), 1)
        return (torch.cat([ones, older], 1) - torch.cat([older, zeros], 1)).clamp(min=1e-7).log()

    def forward(self, t: dict, n_wells: int, feats: torch.Tensor | None = None) -> torch.Tensor:
        """t holds n_wells equal groups of windows, one well after another."""
        z = self.embed_windows(t)
        return self.classify(z.reshape(n_wells, -1, z.shape[-1]), feats)


@torch.no_grad()
def predict_wells(model: nn.Module, data: list[WellData], n_bins: int, device, batch_size: int = 64,
                  max_windows: int | None = None) -> np.ndarray:
    """Logits per well from its non-overlapping windows: (n_wells, n_classes).

    Window-level models: mean logits over the windows. WholeWellClassifier: one prediction from
    all the window embeddings together. All windows by default; max_windows keeps that many,
    evenly spaced (for quick checks only).
    """
    model.eval()
    out = []
    for d in data:
        starts = list(range(0, d.counts.shape[1] - n_bins + 1, n_bins))
        if max_windows and len(starts) > max_windows:
            starts = [starts[i] for i in np.linspace(0, len(starts) - 1, max_windows).round().astype(int)]
        chunks = (stack([(d, s) for s in starts[i : i + batch_size]], n_bins, device)
                  for i in range(0, len(starts), batch_size))
        if isinstance(model, WholeWellClassifier):
            z = torch.cat([model.embed_windows(t) for t in chunks])
            feats = torch.as_tensor(d.feats, device=device)[None] if model.feat_head is not None else None
            out.append(model.classify(z[None], feats)[0].cpu().numpy())
        else:
            out.append(torch.cat([model(t).cpu() for t in chunks]).mean(0).numpy())
    model.train()
    return np.stack(out)


class CNNClassifier(nn.Module):
    """Standard fixed-channel 1D CNN (src/models/cnn.py) on log counts: a competitor, not our model.

    Works only when every well has the same electrodes in the same order (KCL: 16, sorted by
    row and column), which is exactly the limitation the spike encoder removes.
    """

    def __init__(self, n_channels: int, n_classes: int) -> None:
        super().__init__()
        self.cnn = SpikeCNN(n_channels=n_channels, n_classes=n_classes)

    def forward(self, t: dict) -> torch.Tensor:
        return self.cnn(torch.log1p(t["counts"]))


def run_label(model: str, init: str, freeze: bool, ckpt: str, encoder_lr_scale: float = 1.0,
              features: bool = False, ordinal: bool = False, augment: bool = False) -> tuple[str, str]:
    """(file tag, readable method name) for a run; pretrained runs name their checkpoint so they never collide."""
    if model == "cnn":
        return "cnn", "CNN (fixed channels)"
    enc = Path(str(ckpt).replace("{batch}", "fold")).stem
    prefix, kind = ("well_", "whole-well encoder") if model == "well" else ("", "spike encoder")
    tag = f"{prefix}{init}{'_frozen' if freeze else ''}" + (f"_{enc}" if init == "pretrained" else "")
    name = f"{kind}, {'frozen ' if freeze else ''}{init}" + (f" ({enc})" if init == "pretrained" else "")
    if encoder_lr_scale != 1.0:
        tag, name = tag + f"_elr{encoder_lr_scale:g}", name + f", encoder lr x{encoder_lr_scale:g}"
    if features:
        tag, name = tag + "_feat", name + f" + {len(FEATURES)} activity features"
    if ordinal:
        tag, name = tag + "_ord", name + ", ordinal head"
    if augment:
        tag, name = tag + "_aug", name + ", augmented"
    return tag, name


def result_name(task: str, tag: str, split: str, seed: int) -> str:
    return f"finetune_{task}_{tag}_{split}_seed{seed}.json"


def make_model(init: str, ckpt: Path, n_classes: int, freeze: bool, device, arch: str = "encoder",
               n_channels: int = 16, n_features: int = 0, ordinal: bool = False) -> nn.Module:
    if arch == "cnn":
        return CNNClassifier(n_channels, n_classes).to(device)
    if init == "pretrained":
        encoder, _ = load_encoder(ckpt, device)
    else:
        config = torch.load(ckpt, map_location="cpu", weights_only=False)["config"] if ckpt.exists() else {}
        encoder = SpikeEncoder(**config).to(device)
    if freeze:  # linear probe: only the (untrained-by-pretraining) pooling and the head learn
        for name, p in encoder.named_parameters():
            p.requires_grad = name.startswith("pool.")
    if arch == "well":
        return WholeWellClassifier(encoder, n_classes, n_features=n_features, ordinal=ordinal).to(device)
    return WellClassifier(encoder, n_classes).to(device)


def optimizer_groups(model: nn.Module, lr: float, encoder_lr_scale: float = 1.0) -> list[dict]:
    """AdamW parameter groups: encoder weights at lr x encoder_lr_scale, feature weights at lr x FEATURE_LR_SCALE,
    everything else (the encoder's attention pooling, which pretraining never trains, the cross-window layer,
    the head) at lr. Frozen parameters are left out."""
    groups = {"encoder": [], "features": [], "rest": []}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        key = ("features" if name.startswith("feat_head.") else
               "encoder" if name.startswith("encoder.") and not name.startswith("encoder.pool.") else "rest")
        groups[key].append(p)
    scale = {"encoder": encoder_lr_scale, "features": FEATURE_LR_SCALE, "rest": 1.0}
    return [{"params": ps, "lr": lr * scale[k], "name": k} for k, ps in groups.items() if ps]


def train_fold(train: list[WellData], n_classes: int, args, device) -> WellClassifier:
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    use_features = getattr(args, "features", False)
    model = make_model(args.init, args.ckpt, n_classes, args.freeze, device, args.model,
                       n_channels=max(d.counts.shape[0] for d in train),
                       n_features=len(FEATURES) if use_features else 0, ordinal=getattr(args, "loss", "ce") == "ordinal")
    if use_features:
        model.set_feature_scaling(np.stack([d.feats for d in train]))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(optimizer_groups(model, args.lr, getattr(args, "encoder_lr_scale", 1.0)),
                            lr=args.lr, weight_decay=0.01)
    warmup = max(1, args.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(s / args.steps, 1.0))))
    labels = np.array([d.label for d in train])
    by_class = [np.flatnonzero(labels == c) for c in range(n_classes) if (labels == c).any()]
    loss_fn = nn.CrossEntropyLoss()
    running = 0.0
    well_level = args.model == "well"
    for step in range(1, args.steps + 1):
        items, labels, chosen = [], [], []
        for _ in range(args.wells_per_batch if well_level else args.batch_size):
            d = train[rng.choice(by_class[rng.integers(len(by_class))])]  # equal weight per class, then a random well
            labels.append(d.label)
            chosen.append(d)
            for _ in range(args.windows_per_well if well_level else 1):  # random windows from that well
                items.append((d, int(rng.integers(0, d.counts.shape[1] - args.n_bins + 1))))
        t = stack(items, args.n_bins, device)
        if getattr(args, "augment", False):
            t = augment_batch(t, len(labels))
        y = torch.tensor(labels, device=device)
        if well_level:
            feats = torch.as_tensor(np.stack([d.feats for d in chosen]), device=device) if use_features else None
            out = model(t, len(labels), feats)
        else:
            out = model(t)
        loss = loss_fn(out, y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        running += loss.item()
        if step % args.log_every == 0:
            print(f"    step {step:5d} | loss {running / args.log_every:.3f}", flush=True)
            running = 0.0
    return model


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=TASKS, default="age", help="age = days post dissociation (main task)")
    p.add_argument("--model", choices=["encoder", "well", "cnn"], default="encoder",
                   help="encoder = our channel-count-independent model, one prediction per window, averaged per well;\n"
                        "well = same encoder + attention across all of a well's windows (WholeWellClassifier);\n"
                        "cnn = standard fixed-channel CNN competitor")
    p.add_argument("--init", choices=["pretrained", "scratch"], default="pretrained")
    p.add_argument("--ckpt", default="checkpoints/spike_encoder.pt",
                   help="Pretrained encoder. '{batch}' is replaced per fold by the held-out batch (or 'final'),\n"
                        "for encoders pretrained without that batch, e.g. checkpoints/enc_multi_excl{batch}.pt")
    p.add_argument("--freeze", action="store_true", help="Train only pooling + head (linear probe)")
    p.add_argument("--encoder-lr-scale", type=float, default=1.0,
                   help="Encoder weights learn at lr x this (e.g. 0.1 = gentler fine-tuning); its pooling keeps lr")
    p.add_argument("--features", action="store_true",
                   help="--model well: add the baseline's 9 whole-recording activity features as a linear term in the head")
    p.add_argument("--augment", action="store_true",
                   help="Training only: electrode dropout (0.2, same electrodes per well) and spike thinning (keep 70-100%%)")
    p.add_argument("--loss", choices=["ce", "ordinal"], default="ce",
                   help="ce = one logit per class; ordinal = --model well with a proportional-odds head (age score +\n"
                        "ordered thresholds), for ordered labels like days")
    p.add_argument("--days", nargs="+", type=int, default=[6, 15, 22, 29])
    p.add_argument("--include-treated", action="store_true")
    p.add_argument("--n-bins", type=int, default=500, help="Window length in 10 ms bins (500 = 5 s)")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=32, help="Windows per step (window-level models)")
    p.add_argument("--wells-per-batch", type=int, default=8, help="--model well: wells per step")
    p.add_argument("--windows-per-well", type=int, default=8,
                   help="--model well: random windows per well per step (8 x 5 s = 40 s of each well)")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--log-every", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--results-dir", type=Path, default=RESULTS)
    p.add_argument("--final-test", action="store_true",
                   help="Train on batches 1-2, test on reserved batch 3. Use once, for the final report.")
    p.add_argument("--max-eval-windows", type=int, default=None,
                   help="Score only this many windows per test well (quick checks; default all)")
    args = p.parse_args()
    if (args.features or args.loss == "ordinal") and args.model != "well":
        p.error("--features and --loss ordinal need --model well")

    device = get_device()
    wells = select_wells(args.days, args.include_treated, final_test=args.final_test)
    if args.final_test:
        print("*** FINAL TEST: scoring the reserved batch. Don't tune anything on this result. ***")
    classes = sorted({task_label(w, args.task) for w in wells})
    data = load_well_data(wells, classes, args.task, features=args.features)
    y = np.array([d.label for d in data])
    batch = np.array([d.well.batch for d in data])
    dpd = np.array([d.well.dpd for d in data])
    print(f"task {args.task}: {len(data)} wells, classes {classes}, batches {sorted(set(batch))}, device {device}, "
          f"model {args.model}, init {args.init}{' (frozen)' if args.freeze else ''}")

    pred = np.full(len(data), -1)
    proba = np.zeros((len(data), len(classes)))
    t0 = time.time()
    for fold, mask in batch_folds(batch, args.final_test):
        test, train = np.flatnonzero(mask), np.flatnonzero(~mask)
        if len({y[i] for i in train}) < 2:
            print(f"  {fold}: skipped, training data has fewer than 2 classes")
            continue
        print(f"  test {fold}: train {len(train)} wells, test {len(test)}", flush=True)
        key = "final" if args.final_test else fold.split()[-1]
        fold_args = argparse.Namespace(**{**vars(args), "ckpt": Path(args.ckpt.format(batch=key))})
        model = train_fold([data[i] for i in train], len(classes), fold_args, device)
        logits = predict_wells(model, [data[i] for i in test], args.n_bins, device,
                               max_windows=args.max_eval_windows)
        allowed = sorted({y[i] for i in train})  # can only predict classes it was trained on
        pred[test] = np.array(allowed)[logits[:, allowed].argmax(1)]
        z = logits[:, allowed] - logits[:, allowed].max(1, keepdims=True)
        proba[np.ix_(test, allowed)] = np.exp(z) / np.exp(z).sum(1, keepdims=True)
        print(f"  {fold}: accuracy {accuracy_score(y[test], pred[test]):.2f}, "
              f"balanced {balanced_accuracy_score(y[test], pred[test]):.2f} ({time.time() - t0:.0f} s)", flush=True)

    done = pred >= 0
    result = {"args": {k: str(v) for k, v in vars(args).items()}, "classes": classes,
              "accuracy": float(accuracy_score(y[done], pred[done])),
              "balanced_accuracy": float(balanced_accuracy_score(y[done], pred[done])),
              "by_day": {int(d): float(accuracy_score(y[done & (dpd == d)], pred[done & (dpd == d)]))
                         for d in sorted(set(dpd[done]))}}
    tag, result["method"] = run_label(args.model, args.init, args.freeze, args.ckpt, args.encoder_lr_scale, args.features,
                                      args.loss == "ordinal", args.augment)
    # Per-well class probabilities (test wells of every fold), so predictions can be combined later (scripts/kcl_ensemble.py)
    result["per_well"] = [{"session": data[i].well.session, "subject": data[i].well.subject, "dpd": int(dpd[i]),
                           "proba": [round(float(v), 6) for v in proba[i]]} for i in np.flatnonzero(done)]
    result["task"] = args.task
    result["split"] = "final" if args.final_test else "dev"
    result["seed"] = args.seed
    if args.task == "age":
        subjects = [d.well.subject for d in data]
        days = np.array(classes)
        result.update(age_metrics(days[y[done]], proba[done], classes, [s for s, k in zip(subjects, done) if k]))
        print(f"all folds: exact day {result['balanced_accuracy']:.3f}, within one {result['within_one_step']:.3f}, "
              f"young/old {result['early_late']:.3f}, ordering {result['ordering']:.3f}, "
              f"error {result['mae_days']:.1f} days (chance 0.25 / - / 0.50 / 0.50)")
    else:
        print(f"all folds: balanced accuracy {result['balanced_accuracy']:.3f} (chance ~{1 / len(classes):.2f})")
    args.results_dir.mkdir(parents=True, exist_ok=True)
    name = result_name(args.task, tag, result["split"], args.seed)
    (args.results_dir / name).write_text(json.dumps(result, indent=1))
    print(f"saved {args.results_dir / name}")


if __name__ == "__main__":
    main()
