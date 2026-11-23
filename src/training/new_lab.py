"""New-lab age test on Trujillo et al. 2019 cortical organoids (plan: docs/experiments.md, 2026-11-23). Run once.

The same question, methods, training and two-step procedure as the DANDI:001872 test (src/training/cross_lab.py,
docs/cross_lab_test.md): given two recordings of the same well, which is older? Every method is trained on KCL
development batches 1-2 only; Trujillo is never trained on.

Step 1 (--score) trains the methods (cross_lab.train_scorers, unchanged), cuts each recording into the 4 interleaved
4 x 4 sub-grids of its 8 x 8 array x 300 s pieces, and saves one score per recording per method. Recordings carry
neutral ids and no dates; the ages file is not read. Commit the scores file before step 2.
Step 2 (--evaluate) refuses to run until the scores file is committed unchanged; then it reads the ages and computes
the measures fixed in the plan, with 95% intervals from resampling wells.

    python scripts/convert_trujillo.py --raw D:/organoid-data/trujillo2019 --delete-raw
    python -m src.training.new_lab --score
    git add docs/new_lab_trujillo_scores.json && git commit -m "Trujillo scores (before reading ages)"
    python -m src.training.new_lab --evaluate
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.data.spike_format import SpikeRecording
from src.training.cross_lab import (PIECE_S, add_seed_means, cut, git_commit, is_committed, load_blind, score_all,
                                    train_scorers)
from src.training.pairs_ensemble import calibration, coverage_accuracy
from src.training.train import get_device

SPIKES = Path("data/processed/spikes_trujillo")
AGES = Path("data/processed/trujillo_ages.csv")
SCORES = Path("docs/new_lab_trujillo_scores.json")
RESULTS = Path("docs/new_lab_trujillo_results.json")
GRID = 8
MIN_GAP_DAYS = 7  # headline: pairs at least a week apart
GAP_BINS = {"7-27 days (KCL's range)": (7, 27), "28-90 days": (28, 90), "over 90 days": (91, 10_000)}
ACTIVE_MIN = 12  # secondary: at least one recording with >= 12 active electrodes of 64 (KCL: >= 3 of 16)
CALIBRATED = ("logreg", "net", "net_features")  # methods whose sigmoid(score difference) is a probability
N_BOOT = 10_000


def recordings(root: Path = SPIKES) -> list[tuple[str, str, str]]:
    """(session, subject, path) for every converted recording. Sessions are neutral ids: no date."""
    return sorted((p.stem, p.parent.name, str(p)) for p in root.glob("*/*.npz"))


def subgrids(n: int = GRID * GRID) -> list[np.ndarray]:
    """The 4 interleaved 4 x 4 sub-grids of an 8 x 8 array (every other row and column); all 64 channels once."""
    k = np.arange(n)
    return [k[((k // GRID) % 2 == r) & ((k % GRID) % 2 == c)] for r in (0, 1) for c in (0, 1)]


def subgrid_pieces(rec: SpikeRecording, piece_s: float = PIECE_S) -> list[SpikeRecording]:
    """KCL-shaped pieces: each sub-grid (400 um pitch) x consecutive 300 s pieces; a shorter recording is one piece
    of its own length (cut would otherwise label it 300 s and understate every rate)."""
    if rec.n_units != GRID * GRID:
        raise ValueError(f"expected {GRID * GRID} channels, got {rec.n_units}")
    piece_s = min(piece_s, rec.duration_s)  # the Trujillo recordings are 240 s: one piece with its true length
    return [p for idx in subgrids() for p in cut(rec, idx, piece_s)]


def read_ages(path: Path = AGES) -> dict[str, int]:
    """Step 2 only: session -> days since the first recording."""
    with open(path) as fh:
        return {r["session"]: int(r["day"]) for r in csv.DictReader(fh)}


# ---- step 2: measures ----------------------------------------------------------------------

def pair_table(scored: dict, ages: dict[str, int], method: str, min_gap: int = MIN_GAP_DAYS) -> list[dict]:
    """All pairs of a well's recordings at least min_gap days apart: gap, outcome (1 / 0.5 tie / 0), margin, activity."""
    by: dict[str, list[str]] = {}
    for session, r in scored.items():
        by.setdefault(r["subject"], []).append(session)
    out = []
    for subject in sorted(by):
        recs = sorted(by[subject], key=lambda s: ages[s])
        for i, a in enumerate(recs):
            for b in recs[i + 1:]:
                gap = ages[b] - ages[a]
                if gap < min_gap:
                    continue
                margin = scored[b]["scores"][method] - scored[a]["scores"][method]
                out.append({"subject": subject, "gap": gap, "margin": margin,
                            "outcome": 1.0 if margin > 0 else 0.5 if margin == 0 else 0.0,
                            "active": max(scored[a]["n_active"], scored[b]["n_active"]) >= ACTIVE_MIN})
    return out


def evaluate(scored: dict, ages: dict[str, int], methods: list[str], bar: str = "logreg") -> dict:
    subjects = sorted({r["subject"] for r in scored.values()})
    idx = np.random.default_rng(0).integers(0, len(subjects), (N_BOOT, len(subjects)))  # same draws for all: paired

    def acc(pairs):
        if not pairs:
            return float("nan"), np.full(N_BOOT, np.nan)
        S = np.array([sum(p["outcome"] for p in pairs if p["subject"] == s) for s in subjects])
        C = np.array([sum(1 for p in pairs if p["subject"] == s) for s in subjects])
        return float(S.sum() / C.sum()), S[idx].sum(1) / np.maximum(C[idx].sum(1), 1)

    ci = lambda d: [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))]
    out, draws = {}, {}
    for m in methods:
        pairs = pair_table(scored, ages, m)
        head, d = acc(pairs)
        draws[m] = d
        act, dact = acc([p for p in pairs if p["active"]])
        out[m] = {"pair_accuracy": head, "ci95": ci(d), "n_pairs": len(pairs), "transfers": ci(d)[0] > 0.5,
                  "by_gap": {name: acc([p for p in pairs if lo <= p["gap"] <= hi])[0] for name, (lo, hi) in GAP_BINS.items()},
                  "by_well": {s: acc([p for p in pairs if p["subject"] == s])[0] for s in subjects},
                  "active_pairs": act, "active_ci95": ci(dact), "n_active_pairs": sum(p["active"] for p in pairs)}
        if m.split("_seed")[0] in CALIBRATED or m in CALIBRATED:
            margins = [(p["subject"], 0, 1, p["margin"]) for p in pairs]
            out[m]["accuracy_by_coverage"] = {str(c): a for c, a in coverage_accuracy(margins).items()}
            out[m]["ece"] = calibration(margins)["ece"]
    if bar in draws:
        for m in methods:
            if m != bar:
                diff = draws[m] - draws[bar]
                out[m]["minus_bar"] = out[m]["pair_accuracy"] - out[bar]["pair_accuracy"]
                out[m]["minus_bar_ci95"] = ci(diff)
                out[m]["beats_bar"] = ci(diff)[0] > 0
    return out


# ---- steps -------------------------------------------------------------------------------------

def step_score(args) -> None:
    if args.out.exists():
        raise SystemExit(f"{args.out} exists: Trujillo is scored once. Record any reason for a re-run in "
                         "docs/experiments.md and move the old file aside first.")
    recs = recordings(args.spikes_root)
    if not recs:
        raise SystemExit(f"no recordings in {args.spikes_root}: run scripts/convert_trujillo.py first")
    thresholds = {SpikeRecording.load(p).meta.extra.get("threshold_k") for _, _, p in recs}
    device = get_device()
    scorers, whole = train_scorers(args, device)
    print(f"Trujillo: {len(recs)} recordings of {len({r[1] for r in recs})} wells (dates and ages not read)")
    scored = score_all(recs, scorers, whole, loader=load_blind, make_pieces=subgrid_pieces)
    add_seed_means(scored, args.seeds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"plan": "docs/experiments.md (2026-11-23, New-lab age test)", "code_commit": git_commit(),
                                    "ckpt": str(args.ckpt), "pieces": "4 interleaved 4 x 4 sub-grids x 300 s",
                                    "threshold_k": sorted(map(str, thresholds)), "seeds": args.seeds,
                                    "recordings": scored}, indent=1))
    print(f"wrote {args.out}. Commit it, then run --evaluate.")


def step_evaluate(args) -> None:
    if not is_committed(args.out):
        raise SystemExit(f"{args.out} must be committed (unchanged) before the ages are read.")
    s = json.loads(args.out.read_text())
    scored = s["recordings"]
    methods = list(next(iter(scored.values()))["scores"])
    res = evaluate(scored, read_ages(args.ages), methods)
    args.results.write_text(json.dumps({"scores_file": str(args.out), "scores_commit": git_commit(), "results": res}, indent=1))
    gaps = list(GAP_BINS)
    print(f"{'method':28} {'pairs':>5} {'accuracy (95% CI)':>22} " + " ".join(f"{g[:11]:>11}" for g in gaps)
          + f" {'active':>7} {'vs logreg (95% CI)':>24}")
    for m in sorted(res, key=lambda m: ("_seed" in m, -res[m]["pair_accuracy"])):
        r = res[m]
        vs = f"{r['minus_bar']:+.3f} [{r['minus_bar_ci95'][0]:+.3f}, {r['minus_bar_ci95'][1]:+.3f}]" if "minus_bar" in r else "-"
        print(f"{m:28} {r['n_pairs']:5d} {r['pair_accuracy']:.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}] "
              + " ".join(f"{r['by_gap'][g]:11.3f}" for g in gaps) + f" {r['active_pairs']:7.3f} {vs:>24}")
    print(f"wrote {args.results}")


def main() -> None:
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--score", action="store_true", help="Step 1: train on KCL batches 1-2, score Trujillo without ages")
    g.add_argument("--evaluate", action="store_true", help="Step 2: read ages, compute the measures (scores must be committed)")
    p.add_argument("--ckpt", default="checkpoints/enc_multi_exclfinal.pt")
    p.add_argument("--spikes-root", type=Path, default=SPIKES)
    p.add_argument("--ages", type=Path, default=AGES)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    # training settings: exactly cross_lab's defaults (the 001872 run)
    p.add_argument("--n-bins", type=int, default=500)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--pairs-per-batch", type=int, default=8)
    p.add_argument("--wells-per-batch", type=int, default=8)
    p.add_argument("--windows-per-well", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--log-every", type=int, default=250)
    p.add_argument("--out", type=Path, default=SCORES)
    p.add_argument("--results", type=Path, default=RESULTS)
    args = p.parse_args()
    step_score(args) if args.score else step_evaluate(args)


if __name__ == "__main__":
    main()
