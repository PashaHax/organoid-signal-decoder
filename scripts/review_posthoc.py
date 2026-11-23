"""Checks from the 2026-11-23 review (docs/review/), computed from SAVED predictions and scores only.

No model is trained or run and no held-out data is re-scored: every number here is a re-tabulation of files
written by the original runs. They are post-hoc checks, labelled as such in docs/experiments.md; the headline
results stay as reported.

    python scripts/review_posthoc.py        # prints everything, writes docs/review/posthoc.json

1. Mossink final test without the 6 KS4 wells grown without BDNF (`_noBDNF`, undocumented in the plan).
2. Mossink development without the 2 Control2/MELAS1 near-duplicate pairs (4 wells) the hash check missed.
   Evaluation only: the models were trained with them, so this bounds their effect, it doesn't remove it.
3. DANDI:001872: the confidence measures declared on 2026-10-22 for both final tests but never computed for
   this one (accuracy on the most confident pairs, calibration gap), from docs/cross_lab_scores.json.
4. KCL batch 3: "which is older" by plate and cell line, variant 19 vs the logistic-regression bar.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.cross_lab import ages_from_manifest
from src.training.mossink_disease import CLASSES, RESULTS as MOSSINK_RESULTS
from src.training.pairs_ensemble import as_scores, calibration, coverage_accuracy, pair_margins, pair_outcomes

KCL_FULL = Path("data/processed/kcl/results/full")
CROSS_LAB_SCORES = Path("docs/cross_lab_scores.json")
OUT = Path("docs/review/posthoc.json")
NEAR_DUPLICATES = {"Control2_MEA3_B6", "Control2_MEA5_D2", "MELAS1_MEA3_B6", "MELAS1_MEA5_D2"}
SEEDS = (0, 1, 2)


def mossink_scores(per_well: list[dict], keep) -> dict:
    rows = [w for w in per_well if keep(w)]
    y = np.array([CLASSES.index(w["true"]) for w in rows])
    proba = np.array([w["proba"] for w in rows])
    disease = y != 0
    return {"n_wells": len(rows), "balanced_accuracy": round(float(balanced_accuracy_score(y, proba.argmax(1))), 3),
            "control_vs_disease_auc": round(float(roc_auc_score(disease, 1 - proba[:, 0])), 3)}


def mossink(split: str, drop, label: str) -> dict:
    out = {}
    for f in sorted(MOSSINK_RESULTS.glob(f"mossink_*_{split}_seed*.json")):
        r = json.loads(f.read_text())
        key = f"{r['method']} seed {r['seed']}"
        out[key] = {"reported": mossink_scores(r["per_well"], lambda w: True),
                    label: mossink_scores(r["per_well"], lambda w: not drop(w))}
    return out


def cross_lab_confidence() -> dict:
    scored = json.loads(CROSS_LAB_SCORES.read_text())["recordings"]
    ages = ages_from_manifest()
    per_rec = [{"session": s, "subject": r["subject"], "dpd": ages[s]} for s, r in scored.items()]
    out = {}
    for method in ["logreg"] + [f"{m}_seed{s}" for m in ("net", "net_features") for s in SEEDS]:
        margins = pair_margins(per_rec, {s: r["scores"][method] for s, r in scored.items()})
        out[method] = {"n_pairs": len(margins),
                       "accuracy_by_coverage": {str(c): round(a, 3) for c, a in coverage_accuracy(margins).items()},
                       "ece": round(calibration(margins)["ece"], 3)}
    for m in ("net", "net_features"):  # networks: per seed, then the mean (as declared)
        runs = [out[f"{m}_seed{s}"] for s in SEEDS]
        out[f"{m}_mean"] = {"accuracy_by_coverage": {c: round(float(np.mean([r["accuracy_by_coverage"][c] for r in runs])), 3)
                                                     for c in runs[0]["accuracy_by_coverage"]},
                            "ece": round(float(np.mean([r["ece"] for r in runs])), 3)}
    return out


def kcl_by_group() -> dict:
    def load(name):
        return json.loads((KCL_FULL / name).read_text())["per_recording"]

    bar = load("pairs_logreg_final_seed0.json")
    group = {r["subject"]: (r["plate"], r["cell_line"]) for r in bar}
    runs = {"logistic regression": [bar]} | {
        f"variant 19 seed {s}": [load(f"pairs_net_features_enc_multi_exclfold_final_seed{s}.json")] for s in SEEDS}
    out = defaultdict(dict)
    for name, (per_rec,) in runs.items():
        outcomes = pair_outcomes(per_rec, as_scores(per_rec))
        for kind, k in (("plate", 0), ("cell line", 1)):
            by = defaultdict(list)
            for well, *_, o in outcomes:
                by[group[well][k]].append(o)
            for g, v in sorted(by.items()):
                out[f"{kind} {g} ({len(v)} pairs)"][name] = round(float(np.mean(v)), 3)
    return dict(out)


def main() -> None:
    results = {
        "mossink_final_without_noBDNF": mossink("final", lambda w: w["session"].endswith("_noBDNF"), "without noBDNF"),
        "mossink_dev_without_near_duplicates": mossink("dev", lambda w: w["session"] in NEAR_DUPLICATES,
                                                       "without near-duplicates"),
        "cross_lab_001872_confidence": cross_lab_confidence(),
        "kcl_batch3_pairs_by_plate_and_line": kcl_by_group(),
    }
    OUT.write_text(json.dumps(results, indent=1))
    print(json.dumps(results, indent=1))
    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
