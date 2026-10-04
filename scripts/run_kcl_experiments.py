"""Run every KCL training variant with several seeds, then summarize mean +/- SD across seeds.

Variants: pretrained encoder (full fine-tune), same model from random weights (does
pretraining help?), pretrained but frozen (only pooling + head learn), a standard
fixed-channel CNN as a competitor, and the same three encoder variants as whole-well
models (well_*: one prediction from all of a well's windows), plus whole-well with gentler
fine-tuning (well_gentle) and with the baseline's 9 features added (well_frozen_features). Each run is the full
leave-one-batch-out evaluation of src.training.finetune_kcl. Stops at the first run that
fails. Works the same on macOS, Linux and Windows. Pass --ckpt 'checkpoints/enc_multi_excl{batch}.pt'
to use per-fold encoders.

Usage:
    python scripts/run_kcl_experiments.py                 # full runs, seeds 0 1 2 (for the GPU laptop)
    python scripts/run_kcl_experiments.py --quick         # 100 steps, 6 windows per well: checks only
    python scripts/run_kcl_experiments.py --seeds 0 --variants pretrained scratch
    python scripts/run_kcl_experiments.py --variants well_scratch well_pretrained well_frozen
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.training.finetune_kcl import result_name, run_label  # noqa: E402

VARIANTS = {
    "pretrained": ["--init", "pretrained"],
    "scratch": ["--init", "scratch"],
    "frozen": ["--init", "pretrained", "--freeze"],
    "cnn": ["--model", "cnn"],  # standard fixed-channel CNN, a competitor
    "well_pretrained": ["--model", "well", "--init", "pretrained"],  # whole-well model, same three inits
    "well_scratch": ["--model", "well", "--init", "scratch"],
    "well_frozen": ["--model", "well", "--init", "pretrained", "--freeze"],
    "well_gentle": ["--model", "well", "--init", "pretrained", "--encoder-lr-scale", "0.1"],  # gentler fine-tuning
    "well_frozen_features": ["--model", "well", "--init", "pretrained", "--freeze", "--features"],  # + 9 features
    "well_frozen_ordinal": ["--model", "well", "--init", "pretrained", "--freeze", "--loss", "ordinal"],
    "well_frozen_aug": ["--model", "well", "--init", "pretrained", "--freeze", "--augment"],
    "well_gentle_aug": ["--model", "well", "--init", "pretrained", "--encoder-lr-scale", "0.1", "--augment"],
}
ARGS = {"pretrained": ("encoder", "pretrained", False), "scratch": ("encoder", "scratch", False),
        "frozen": ("encoder", "pretrained", True), "cnn": ("cnn", "pretrained", False),
        "well_pretrained": ("well", "pretrained", False), "well_scratch": ("well", "scratch", False),
        "well_frozen": ("well", "pretrained", True), "well_gentle": ("well", "pretrained", False),
        "well_frozen_features": ("well", "pretrained", True), "well_frozen_ordinal": ("well", "pretrained", True),
        "well_frozen_aug": ("well", "pretrained", True), "well_gentle_aug": ("well", "pretrained", False)}
EXTRA = {"well_gentle": {"encoder_lr_scale": 0.1}, "well_frozen_features": {"features": True},
         "well_frozen_ordinal": {"ordinal": True}, "well_frozen_aug": {"augment": True},
         "well_gentle_aug": {"encoder_lr_scale": 0.1, "augment": True}}  # more run_label args
RESULTS = Path("data/processed/kcl/results")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="age")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    p.add_argument("--quick", action="store_true", help="Short runs to check the pipeline, not real results")
    args, passthrough = p.parse_known_args()  # anything else goes to finetune_kcl (e.g. --steps 4000)

    out = RESULTS / ("quick" if args.quick else "full")
    extra = ["--steps", "100", "--log-every", "100", "--max-eval-windows", "6"] if args.quick else []
    t0 = time.time()
    for seed in args.seeds:
        for v in args.variants:
            cmd = [sys.executable, "-W", "ignore", "-u", "-m", "src.training.finetune_kcl", "--task", args.task,
                   *VARIANTS[v], "--seed", str(seed), "--results-dir", str(out), *extra, *passthrough]
            print(f"=== {v}, seed {seed} ({time.time() - t0:.0f} s elapsed)", flush=True)
            if subprocess.run(cmd).returncode:
                sys.exit(f"FAILED: {' '.join(cmd)}")

    print(f"\nSummary ({args.task}, {'quick checks' if args.quick else 'full runs'}, seeds {args.seeds}):")
    keys = ["balanced_accuracy"] + (["within_one_step", "early_late", "ordering", "mae_days"] if args.task == "age" else [])
    split = "final" if "--final-test" in passthrough else "dev"
    ckpt = next((passthrough[i + 1] for i, a in enumerate(passthrough[:-1]) if a == "--ckpt"),
                "checkpoints/spike_encoder.pt")
    for v in args.variants:
        tag, _ = run_label(*ARGS[v], ckpt, **EXTRA.get(v, {}))
        runs = [json.loads((out / result_name(args.task, tag, split, s)).read_text()) for s in args.seeds]
        cols = ", ".join(f"{k} {np.mean([r[k] for r in runs]):.3f} +/- {np.std([r[k] for r in runs]):.3f}" for k in keys)
        print(f"  {v:15} {cols}   (per seed: {[round(r['balanced_accuracy'], 3) for r in runs]})")


if __name__ == "__main__":
    main()
