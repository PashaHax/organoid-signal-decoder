"""Self-supervised pretraining of SpikeEncoder on the spike cache (masked spike prediction).

Hides whole units and whole 50 ms patches and trains the encoder to predict the hidden
spike counts (Poisson loss) from what is left. No labels needed. Validation uses
organoids never seen in training (leave-organoid-out) and reports bits per hidden spike
gained over two baselines:
  mean rate    every hidden unit fires at its own recording-average rate
  population   mean rate scaled by how active the visible units are at that moment
               (unit hiding only; its mixing weight is tuned on the validation data,
               which flatters the baseline, not the model)
Positive = the model predicts the hidden spikes better than the baseline.

Usage:
    python -m src.training.pretrain --steps 3000
    python -m src.training.pretrain --val-subjects sub-HO4 sub-MO14 --out checkpoints/enc.pt
"""

from __future__ import annotations

import argparse
import math
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.data.pretrain import load_pretrain_recordings, mask_batch, sample_batch
from src.models.spike_encoder import SpikeEncoder, masked_poisson_nll
from src.training.train import get_device

DEFAULT_VAL_SUBJECTS = ("sub-HO4", "sub-HO8", "sub-MO14")  # 2 human + 1 mouse organoid, never trained on
MOSSINK_VAL_LINES = ("Control10", "KS4")  # whole cell lines held out for validation
KCL_VAL_EVERY = 10  # ~1 in 10 KCL wells (by stable hash of the well id) held out for validation


def is_val(r, val_subjects) -> bool:
    """Validation recordings: whole organoids / lines / wells, never windows of a training recording."""
    if r.dataset == "mossink2021":
        return r.subject.split("_")[0] in MOSSINK_VAL_LINES
    if r.dataset == "kcl":
        return zlib.crc32(r.subject.encode()) % KCL_VAL_EVERY == 0
    return r.subject in val_subjects
POP_WEIGHTS = (0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0)
VAL_BINS = 200  # validation windows (2 s), same as the first run so numbers stay comparable
TOKEN_BINS = 200  # longer windows get proportionally fewer per batch, so memory per step stays flat


def to_torch(batch: dict, mask: np.ndarray, device) -> dict:
    t = {k: torch.from_numpy(v).to(device) for k, v in batch.items()}
    t["mask"] = torch.from_numpy(mask).to(device)
    return t


def run(model, t: dict) -> torch.Tensor:
    return model(t["counts"], t["rate"], t["mask"], t["unit_mask"], t["pos"], t["has_pos"])


def population_modulation(t: dict, patch: int) -> torch.Tensor:
    """Visible units' summed counts / summed mean rates, smoothed over one patch: (B, 1, T)."""
    visible = (t["unit_mask"][..., None] & ~t["mask"]).float()
    s = (t["counts"] * visible).sum(1, keepdim=True)
    s = F.avg_pool1d(s, patch, stride=1, padding=patch // 2, count_include_pad=False)[..., : s.shape[-1]]
    r = (t["rate"][..., None] * visible).sum(1, keepdim=True)
    return s / r.clamp(min=1e-6)


@torch.no_grad()
def evaluate(model, val_batches: list[tuple[dict, dict]], patch: int) -> dict:
    """val_batches: (unit-hiding batch, time-hiding batch) pairs, already on the device."""
    model.eval()
    tot = {"unit_model": 0.0, "unit_rate": 0.0, "time_model": 0.0, "time_rate": 0.0,
           "unit_spikes": 0.0, "time_spikes": 0.0, **{f"unit_pop{w}": 0.0 for w in POP_WEIGHTS}}
    for tu, tt in val_batches:
        for name, t in (("unit", tu), ("time", tt)):
            zero = torch.zeros_like(t["counts"])
            tot[f"{name}_model"] += masked_poisson_nll(run(model, t), t["counts"], t["rate"], t["mask"], False).item()
            tot[f"{name}_rate"] += masked_poisson_nll(zero, t["counts"], t["rate"], t["mask"], False).item()
            tot[f"{name}_spikes"] += (t["counts"] * t["mask"]).sum().item()
        pop = population_modulation(tu, patch)
        for w in POP_WEIGHTS:
            out = torch.log(w * pop + (1 - w)).clamp(min=-10).expand_as(tu["counts"])
            tot[f"unit_pop{w}"] += masked_poisson_nll(out, tu["counts"], tu["rate"], tu["mask"], False).item()
    model.train()
    bits = lambda base, name: (tot[base] - tot[f"{name}_model"]) / max(tot[f"{name}_spikes"], 1) / math.log(2)
    best_pop = min(POP_WEIGHTS, key=lambda w: tot[f"unit_pop{w}"])
    return {
        "unit_vs_rate": bits("unit_rate", "unit"),
        "unit_vs_population": bits(f"unit_pop{best_pop}", "unit"),
        "population_weight": best_pop,
        "time_vs_rate": bits("time_rate", "time"),
    }


def pretrain(
    val_subjects: tuple[str, ...] = DEFAULT_VAL_SUBJECTS,
    steps: int = 3000,
    batch_size: int = 32,
    n_bins: tuple[int, ...] = (50, 100, 200, 500),  # up to the 5 s windows fine-tuning uses
    max_units: int = 64,
    lr: float = 1e-3,
    eval_every: int = 250,
    seed: int = 0,
    out_path: Path | None = None,
    model_kwargs: dict | None = None,
    datasets: tuple[str, ...] = ("001603",),
    exclude_kcl_batches: tuple[str, ...] = (),
    balance_datasets: bool = True,
    n_val_batches: int = 32,
) -> tuple[SpikeEncoder, dict]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = get_device()
    recs = load_pretrain_recordings(datasets, exclude_kcl_batches=set(exclude_kcl_batches))
    val_recs = [r for r in recs if is_val(r, val_subjects)]
    train_recs = [r for r in recs if not is_val(r, val_subjects)]
    balance = balance_datasets and len({r.dataset for r in train_recs}) > 1
    print(f"device {device} | KCL batches left out: {sorted(set(exclude_kcl_batches) | {'3'})} | balanced: {balance}")
    for name in sorted({r.dataset for r in recs}):
        tr = [r for r in train_recs if r.dataset == name]
        va = [r for r in val_recs if r.dataset == name]
        print(f"  {name:12} train {len(tr):4d} recordings ({sum(r.n_bins for r in tr) / 360000:.1f} h), "
              f"val {len(va):3d} ({sum(r.n_bins for r in va) / 360000:.1f} h)")

    model = SpikeEncoder(**(model_kwargs or {})).to(device)
    patch = model.patch
    vrng = np.random.default_rng(seed + 1)
    val_batches = []
    for _ in range(n_val_batches):
        b = sample_batch(val_recs, vrng, batch_size, VAL_BINS, max_units, balance_datasets=balance)
        val_batches.append((to_torch(b, mask_batch(b, vrng, patch, 0.25, 0.0), device),
                            to_torch(b, mask_batch(b, vrng, patch, 0.0, 0.25), device)))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    warmup = min(200, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(s / steps, 1.0))))

    best, history, t0, running = -math.inf, [], time.time(), 0.0
    for step in range(1, steps + 1):
        nb = int(rng.choice(n_bins))
        # A batch of 32 five-second windows ran a 16 GB Mac out of memory; keep windows x length constant.
        bs = batch_size if nb <= TOKEN_BINS else max(4, batch_size * TOKEN_BINS // nb)
        batch = sample_batch(train_recs, rng, bs, nb, max_units, balance_datasets=balance)
        t = to_torch(batch, mask_batch(batch, rng, patch), device)
        loss = masked_poisson_nll(run(model, t), t["counts"], t["rate"], t["mask"])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        running += loss.item()
        if step % eval_every == 0 or step == steps:
            m = evaluate(model, val_batches, patch)
            m.update(step=step, train_loss=running / (step - (history[-1]["step"] if history else 0)))
            running = 0.0
            history.append(m)
            print(f"step {step:5d} | train {m['train_loss']:.4f} | val bits/spike: hidden units vs rate "
                  f"{m['unit_vs_rate']:+.3f}, vs population {m['unit_vs_population']:+.3f} "
                  f"(w={m['population_weight']}) | hidden time vs rate {m['time_vs_rate']:+.3f} | "
                  f"{time.time() - t0:.0f}s")
            score = m["unit_vs_rate"] + m["time_vs_rate"]
            if out_path and score > best:
                best = score
                out_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"state_dict": model.state_dict(), "config": model.config, "bin_ms": 10.0,
                            "val_subjects": list(val_subjects), "datasets": list(datasets),
                            "kcl_batches_excluded": sorted(set(exclude_kcl_batches) | {"3"}),
                            "train_subjects": sorted({r.subject for r in train_recs}),
                            "metrics": m}, out_path)
    return model, {"history": history}


def load_encoder(path: Path, device="cpu") -> tuple[SpikeEncoder, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = SpikeEncoder(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--val-subjects", nargs="+", default=list(DEFAULT_VAL_SUBJECTS))
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("checkpoints/spike_encoder.pt"))
    p.add_argument("--datasets", nargs="+", default=["001603"],
                   help="e.g. 001603 mossink2021 kcl. Keep 001872 out: it is the cross-lab age test.")
    p.add_argument("--exclude-kcl-batch", action="append", default=[],
                   help="KCL batch to leave out (the held-out batch of a fold); batch 3 is always left out")
    p.add_argument("--no-balance", action="store_true", help="Sample recordings by duration, not datasets equally")
    args = p.parse_args()
    pretrain(tuple(args.val_subjects), steps=args.steps, batch_size=args.batch_size, lr=args.lr,
             eval_every=args.eval_every, seed=args.seed, out_path=args.out, datasets=tuple(args.datasets),
             exclude_kcl_batches=tuple(args.exclude_kcl_batch), balance_datasets=not args.no_balance)


if __name__ == "__main__":
    main()
