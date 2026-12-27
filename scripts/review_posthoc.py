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
5. (2026-12-27) Trujillo: pair accuracy by whether the two recordings' activity lies inside KCL's training range, and
   the one-feature rule "more spikes = older" on KCL itself, which the 2026-10-22 write-up didn't report.
"""

from __future__ import annotations

import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.kcl import select_wells
from src.training.cross_lab import ages_from_manifest
from src.training.mossink_disease import CLASSES, RESULTS as MOSSINK_RESULTS
from src.training.new_lab import pair_table, read_ages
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


def activity_range() -> dict:
    wells = select_wells(final_test=True)  # labels and spike counts of the already-scored batch 3; no model
    rate = {w.session: r.n_spikes / r.duration_s for w in wells for r in [w.load()]}
    train = np.array([rate[w.session] for w in wells if w.batch != "3"])
    rule = {}
    for name, final in (("development", False), ("batch 3", True)):
        by = defaultdict(list)
        for w in wells:
            if (w.batch == "3") == final:
                by[w.subject].append((w.dpd, rate[w.session]))
        o = [1.0 if b[1] > a[1] else 0.5 if b[1] == a[1] else 0.0
             for v in by.values() for a, b in itertools.combinations(sorted(v), 2) if a[0] != b[0]]
        rule[name] = {"pair_accuracy": round(float(np.mean(o)), 3), "n_pairs": len(o)}
    scored, ages = json.loads(Path("docs/new_lab_trujillo_scores.json").read_text())["recordings"], read_ages()
    act = {s: float(np.expm1(r["scores"]["rule_more_spikes"])) for s, r in scored.items()}
    top = float(train.max())
    sub = defaultdict(list)
    for s, r in scored.items():
        sub[r["subject"]].append(s)
    groups = {"both inside": {}, "one above": {}, "both above": {}}
    for m in ("net", "age_model", "net_features", "logreg", "rule_more_spikes"):
        got = defaultdict(list)
        for v in sub.values():
            for a, b in itertools.combinations(sorted(v, key=ages.get), 2):
                if ages[b] - ages[a] >= 7:
                    d = scored[b]["scores"][m] - scored[a]["scores"][m]
                    got[list(groups)[(act[a] > top) + (act[b] > top)]].append(1.0 if d > 0 else 0.5 if d == 0 else 0.0)
        assert sum(map(len, got.values())) == len(pair_table(scored, ages, m))
        for g, o in got.items():
            groups[g]["n_pairs"] = len(o)
            groups[g][m] = round(float(np.mean(o)), 3)
    return {"kcl_training_spikes_per_s": {"median": round(float(np.median(train)), 2), "max": round(top, 1)},
            "trujillo_spikes_per_s_per_piece": {"median": round(float(np.median(list(act.values()))), 1),
                                                "share_above_kcl_max": round(float(np.mean(np.array(list(act.values())) > top)), 3)},
            "trujillo_pairs_by_range": groups, "rule_more_spikes_on_kcl": rule}


def main() -> None:
    results = {
        "mossink_final_without_noBDNF": mossink("final", lambda w: w["session"].endswith("_noBDNF"), "without noBDNF"),
        "mossink_dev_without_near_duplicates": mossink("dev", lambda w: w["session"] in NEAR_DUPLICATES,
                                                       "without near-duplicates"),
        "cross_lab_001872_confidence": cross_lab_confidence(),
        "kcl_batch3_pairs_by_plate_and_line": kcl_by_group(),
        "activity_range": activity_range(),
    }
    OUT.write_text(json.dumps(results, indent=1))
    print(json.dumps(results, indent=1))
    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
