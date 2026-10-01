"""Run every KCL training variant with several seeds, then summarize mean +/- SD across seeds.

Variants: pretrained encoder (full fine-tune), same model from random weights (does
pretraining help?), and pretrained but frozen (only pooling + head learn). Each run is
the full leave-one-batch-out evaluation of src.training.finetune_kcl. Stops at the first
run that fails. Works the same on macOS, Linux and Windows.

Usage:
    python scripts/run_kcl_experiments.py                 # full runs, seeds 0 1 2 (for the GPU laptop)
    python scripts/run_kcl_experiments.py --quick         # 100 steps, 6 windows per well: checks only
    python scripts/run_kcl_experiments.py --seeds 0 --variants pretrained scratch
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

VARIANTS = {
    "pretrained": ["--init", "pretrained"],
    "scratch": ["--init", "scratch"],
    "frozen": ["--init", "pretrained", "--freeze"],
}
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
    keys = ["balanced_accuracy"] + (["within_one_step"] if args.task == "age" else [])
    for v in args.variants:
        tag = {"pretrained": "pretrained", "scratch": "scratch", "frozen": "pretrained_frozen"}[v]
        runs = [json.loads((out / f"finetune_{args.task}_{tag}_seed{s}.json").read_text()) for s in args.seeds]
        cols = ", ".join(f"{k} {np.mean([r[k] for r in runs]):.3f} +/- {np.std([r[k] for r in runs]):.3f}" for k in keys)
        print(f"  {v:10} {cols}   (per seed: {[round(r['balanced_accuracy'], 3) for r in runs]})")


if __name__ == "__main__":
    main()
