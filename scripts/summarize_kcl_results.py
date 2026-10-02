"""Collect every saved KCL result (baselines and networks) into a ranked table in docs/experiments.md.

Reads data/processed/kcl/results/full/*.json (written by kcl_baseline.py and finetune_kcl.py),
averages each method over its seeds (mean +/- SD), sorts by exact-day balanced accuracy, and
rewrites the results section of docs/experiments.md. Development (batches 1-2) and final-test
results are kept in separate tables. Quick checks (results/quick/) are never included.

Usage:
    python scripts/summarize_kcl_results.py            # age task
    python scripts/summarize_kcl_results.py --task cell_line
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np

RESULTS = Path("data/processed/kcl/results/full")
LOG = Path("docs/experiments.md")
AGE_KEYS = [("balanced_accuracy", "exact day"), ("within_one_step", "within 1"), ("early_late", "younger/older"),
            ("ordering", "ordering"), ("mae_days", "error (days)")]
BEGIN, END = "<!-- results:begin -->", "<!-- results:end -->"
HEADER = """# KCL experiment log

Developmental age (days 6/15/22/29 after dissociation) on KCL, predicted for wells from a batch
never seen in training. **Development** = leave-one-batch-out over batches 1 and 2 (576 wells).
**Final test** = train on batches 1-2, test once on reserved batch 3; only run for the final report.
Measures were fixed on 2026-10-01 before any network results: exact-day balanced accuracy (headline,
chance 0.25), within one time point, younger (6, 15) vs older (22, 29) balanced accuracy (chance 0.50),
ordering of same-well recordings from different days (chance 0.50), mean error in days.
Each row is the mean +/- SD over seeds. Regenerate with `python scripts/summarize_kcl_results.py`.

"""


def table(rows: dict, keys) -> str:
    lines = ["| method | seeds | " + " | ".join(name for _, name in keys) + " |",
             "|---|---|" + "---|" * len(keys)]
    order = sorted(rows, key=lambda m: -np.mean([r["balanced_accuracy"] for r in rows[m]]))
    for m in order:
        runs = rows[m]
        cells = []
        for k, _ in keys:
            v = [r[k] for r in runs if k in r]
            fmt = "{:.1f}" if k == "mae_days" else "{:.3f}"
            cells.append(fmt.format(np.mean(v)) + (f" +/- {fmt.format(np.std(v))}" if len(v) > 1 else "") if v else "-")
        lines.append(f"| {m} | {len(runs)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="age")
    args = p.parse_args()
    keys = AGE_KEYS if args.task == "age" else AGE_KEYS[:1]
    by_split: dict = defaultdict(lambda: defaultdict(list))
    for f in sorted(RESULTS.glob("*.json")):
        r = json.loads(f.read_text())
        if r.get("task") != args.task:
            continue
        by_split[r.get("split", "dev")][r.get("method", f.stem)].append(r)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    body = [f"_Updated {date.today()} at commit {commit}, task: {args.task}._", ""]
    for split, title in (("dev", "Development (batches 1-2, leave-one-batch-out)"), ("final", "Final test (batch 3)")):
        body += [f"## {title}", "", table(by_split[split], keys) if by_split[split] else "_No results yet._", ""]
    block = f"{BEGIN}\n" + "\n".join(body) + f"\n{END}"
    text = LOG.read_text() if LOG.exists() else HEADER + f"{BEGIN}\n{END}\n\n## Notes\n\n"
    start, end = text.index(BEGIN), text.index(END) + len(END)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    LOG.write_text(text[:start] + block + text[end:])
    print("\n".join(body))
    print(f"wrote {LOG}")


if __name__ == "__main__":
    main()
