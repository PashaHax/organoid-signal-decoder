"""Cross-lab ordering test on DANDI:001872 (rules: docs/cross_lab_test.md, task 14). Run once.

Given two recordings of the same organoid, which is older? Every method is trained on KCL
development batches 1-2 only and gives each recording one score; the older recording should
score higher. 001872 is never trained on.

Step 1 (--score) trains the methods, cuts each recording of the 24 longitudinal organoids
(days 52/57/71/75) into KCL-shaped pieces (16 electrodes on KCL's 4 x 4, 350 um grid x 300 s halves) and saves
one score per recording per method. It never reads the ages: they are stripped from the
recordings as they are loaded. Commit the scores file before step 2.
Step 2 (--evaluate) refuses to run until the scores file is committed unchanged; then it reads
the ages and computes the measures fixed in the rules (pair accuracy, per day pair, post-peak,
secondary), with 95% intervals from resampling organoids.

Usage (after task 15 has picked its model on batches 1-2):
    python -m src.training.cross_lab --score --ckpt checkpoints/enc_multi_exclfinal.pt
    git add docs/cross_lab_scores.json && git commit -m "001872 scores (before reading ages)"
    python -m src.training.cross_lab --evaluate
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import subprocess
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from src.data.kcl import ACTIVE_HZ, FEATURES, select_wells, well_features
from src.data.pretrain import recording_rates
from src.data.spike_format import RecordingMeta, SpikeRecording
from src.training.finetune_kcl import BIN_MS, WellData, load_well_data, predict_wells, train_fold
from src.training.pairs_kcl import fit_logreg_weights, score_recordings, train_scorer, well_pairs
from src.training.train import get_device

MANIFEST = Path("data/processed/spikes/manifest.csv")
SPIKES_6SD = Path("data/processed/spikes_k6")  # 001872 re-detected at KCL's 6 SD threshold (rules D1)
SCORES = Path("docs/cross_lab_scores.json")
RESULTS = Path("docs/cross_lab_results.json")
LONGITUDINAL = "sub-sample-well"  # the 24 organoids recorded at days 52-75; sub-sample2-* (day 41) are other organoids
KCL_DAYS = [6, 15, 22, 29]
DAYS = (52, 57, 71, 75)
POST_PEAK = ((57, 71), (57, 75), (71, 75))
N_ELECTRODES, N_DRAWS, PIECE_S, ALL_MAX_UNITS = 16, 20, 300.0, 256
GRID_SIDE, GRID_PITCH_UM = 4, 350.0  # KCL's CytoView MEA 24: 4 x 4 electrodes, 350 um apart
ACTIVE_MIN = 20  # secondary: at least one recording of the pair has >= 20 active electrodes
N_BOOT = 10_000
WELL_RATE = FEATURES.index("log_well_rate")


# ---- 001872 recordings, loaded without their ages ------------------------------------------

def longitudinal_paths(manifest: Path = MANIFEST, spikes_root: Path | None = None) -> list[tuple[str, str, str]]:
    """(session, subject, path) of the longitudinal organoids' recordings. The age column is not read.

    spikes_root: read the same recordings from another spike cache (e.g. the 6 SD re-detection)."""
    with open(manifest) as f:
        rows = [{k: r[k] for k in ("dataset", "subject", "session", "path")} for r in csv.DictReader(f)]
    return [(r["session"], r["subject"],
             str(spikes_root / r["dataset"] / r["subject"] / f"{r['session']}.npz") if spikes_root else r["path"])
            for r in rows if r["dataset"] == "001872" and r["subject"].startswith(LONGITUDINAL)]


def detection_thresholds(recordings: list[tuple[str, str, str]]) -> set:
    """Spike thresholds (noise SDs) the files were detected with; refuses if any file is missing."""
    missing = [p for _, _, p in recordings if not Path(p).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(recordings)} 001872 files are missing, e.g. {missing[0]}")
    return {SpikeRecording.load(p).meta.extra.get("threshold_k") for _, _, p in recordings}


def load_blind(path: str | Path) -> SpikeRecording:
    """A recording with its metadata reduced to dataset, subject and session (no age)."""
    rec = SpikeRecording.load(path)
    rec.meta = RecordingMeta(rec.meta.dataset, rec.meta.subject, rec.meta.session)
    return rec


def ages_from_manifest(manifest: Path = MANIFEST) -> dict[str, int]:
    """Step 2 only: session -> age in days (e.g. 'P52D' -> 52)."""
    with open(manifest) as f:
        return {r["session"]: int(r["age"][1:-1]) for r in csv.DictReader(f)
                if r["dataset"] == "001872" and r["subject"].startswith(LONGITUDINAL)}


# ---- making 001872 look like a KCL well (rules, section 2) ---------------------------------

def farthest_point_subset(pos: np.ndarray, k: int, start: int) -> np.ndarray:
    """k electrode indices spread out like a grid: greedy farthest-point sampling from `start`."""
    chosen = [start]
    d = np.linalg.norm(pos - pos[start], axis=1)
    d[start] = -1
    for _ in range(min(k, len(pos)) - 1):
        nxt = int(d.argmax())
        chosen.append(nxt)
        d = np.minimum(d, np.linalg.norm(pos - pos[nxt], axis=1))
        d[chosen] = -1
    return np.array(chosen)


def cut(rec: SpikeRecording, idx: np.ndarray, piece_s: float) -> list[SpikeRecording]:
    """The chosen electrodes in consecutive piece_s halves, positions shifted to start at 0 (as KCL's)."""
    pos = rec.positions_um[idx] - rec.positions_um[idx].min(0)
    out = []
    for h in range(max(1, int(rec.duration_s // piece_s))):
        t0 = h * piece_s
        spikes = [rec.spike_times[i][(rec.spike_times[i] >= t0) & (rec.spike_times[i] < t0 + piece_s)] - t0 for i in idx]
        out.append(SpikeRecording(spikes, piece_s, rec.meta, pos))
    return out


def grid_subset(pos: np.ndarray, rng: np.random.Generator, side: int = GRID_SIDE, pitch: float = GRID_PITCH_UM) -> np.ndarray:
    """KCL's layout: a side x side grid with this pitch, placed at random within the recorded area;
    for each grid point the nearest recorded electrode not already taken."""
    lo, hi = pos.min(0), pos.max(0)
    origin = rng.uniform(lo, np.maximum(hi - (side - 1) * pitch, lo))
    grid = origin + np.stack(np.meshgrid(np.arange(side), np.arange(side)), -1).reshape(-1, 2) * pitch
    idx: list[int] = []
    for g in grid[: len(pos)]:
        d = np.linalg.norm(pos - g, axis=1)
        d[idx] = np.inf
        idx.append(int(d.argmin()))
    return np.array(idx)


def kcl_like_pieces(rec: SpikeRecording, layout: str = "grid", n_draws: int = N_DRAWS,
                    piece_s: float = PIECE_S) -> list[SpikeRecording]:
    """n_draws 16-electrode subsets (seeds 0..n_draws-1) x time halves.

    layout "grid": KCL's 4 x 4, 350 um grid at a random place (grid_subset);
    layout "spread": farthest-point sampling over all recorded electrodes from a random start."""
    out = []
    for draw in range(n_draws):
        rng = np.random.default_rng(draw)
        if layout == "grid":
            idx = grid_subset(rec.positions_um, rng)
        elif layout == "spread":
            idx = farthest_point_subset(rec.positions_um, N_ELECTRODES, int(rng.integers(rec.n_units)))
        else:
            raise ValueError(layout)
        out += cut(rec, idx, piece_s)
    return out


def all_electrode_pieces(rec: SpikeRecording, max_units: int = ALL_MAX_UNITS, piece_s: float = PIECE_S) -> list[SpikeRecording]:
    """Secondary input: all recorded electrodes (at most max_units, picked at random with seed 0) x time halves."""
    idx = np.arange(rec.n_units)
    if len(idx) > max_units:
        idx = np.sort(np.random.default_rng(0).choice(idx, max_units, replace=False))
    return cut(rec, idx, piece_s)


def as_well_data(rec: SpikeRecording) -> WellData:
    """The model input for one piece, built exactly like finetune_kcl.load_well_data builds a KCL well."""
    return WellData(counts=np.minimum(rec.bin(BIN_MS), 255).astype(np.uint8), rate=recording_rates(rec, BIN_MS),
                    pos=rec.positions_um, has_pos=True, label=0, well=None, feats=well_features(rec))


# ---- step 1: scores without ages -----------------------------------------------------------

Scorer = Callable[[list[WellData]], np.ndarray]  # pieces -> one score per piece


def score_all(recordings: list[tuple[str, str, str]], scorers: dict[str, Scorer],
              all_electrode_scorers: dict[str, Scorer] | None = None, loader=load_blind, layout: str = "grid",
              make_pieces: Callable[[SpikeRecording], list[SpikeRecording]] | None = None) -> dict:
    """Score per recording and method = mean over its pieces. Also stores n_active (activity only, for the secondary).

    make_pieces: how a recording becomes KCL-shaped pieces (default: 001872's grid placements, kcl_like_pieces)."""
    out = {}
    for k, (session, subject, path) in enumerate(recordings):
        t0 = time.time()
        rec = loader(path)
        pieces = [as_well_data(p) for p in (make_pieces(rec) if make_pieces else kcl_like_pieces(rec, layout))]
        scores = {name: float(np.mean(f(pieces))) for name, f in scorers.items()}
        if all_electrode_scorers:
            whole = [as_well_data(p) for p in all_electrode_pieces(rec)]
            scores.update({name: float(np.mean(f(whole))) for name, f in all_electrode_scorers.items()})
        out[session] = {"subject": subject, "n_active": int((rec.firing_rates() >= ACTIVE_HZ).sum()), "scores": scores}
        print(f"  {k + 1:3d}/{len(recordings)} {session}: {len(pieces)} pieces ({time.time() - t0:.0f} s)", flush=True)
    return out


def train_scorers(args, device) -> tuple[dict[str, Scorer], dict[str, Scorer]]:
    """Every method of the rules (section 6), trained on KCL batches 1-2 only."""
    wells = select_wells()
    assert {w.batch for w in wells} <= {"1", "2"}, "only development batches 1-2 may be used for training"
    data = load_well_data(wells, KCL_DAYS, "age", features=True)
    pairs = well_pairs(data, range(len(data)))
    print(f"KCL training data: {len(data)} recordings, {len(pairs)} within-well pairs, device {device}")
    w = fit_logreg_weights(np.stack([d.feats for d in data]), pairs)
    scorers: dict[str, Scorer] = {
        "rule_more_spikes": lambda ps: np.array([p.feats[WELL_RATE] for p in ps]),
        "logreg": lambda ps: np.stack([p.feats for p in ps]) @ w,
    }
    whole: dict[str, Scorer] = {}
    days = np.array(KCL_DAYS, dtype=float)

    def net_scorer(model, batch_size=64):
        return lambda ps: np.array(list(score_recordings(model, ps, range(len(ps)), args.n_bins, device, batch_size).values()))

    def age_scorer(model):
        def f(ps):
            z = predict_wells(model, ps, args.n_bins, device)
            p = np.exp(z - z.max(1, keepdims=True))
            return (p / p.sum(1, keepdims=True)) @ days
        return f

    for seed in args.seeds:
        a = argparse.Namespace(**{**vars(args), "seed": seed})
        print(f"seed {seed}: age model (whole-well, frozen)", flush=True)
        age_args = argparse.Namespace(seed=seed, model="well", init="pretrained", ckpt=Path(args.ckpt), freeze=True,
                                      lr=args.lr, steps=args.steps, batch_size=32, wells_per_batch=args.wells_per_batch,
                                      windows_per_well=args.windows_per_well, n_bins=args.n_bins, log_every=args.log_every,
                                      features=False, encoder_lr_scale=1.0, loss="ce", augment=False)
        scorers[f"age_model_seed{seed}"] = age_scorer(train_fold(data, len(KCL_DAYS), age_args, device))
        for name, use_features in (("net", False), ("net_features", True)):
            print(f"seed {seed}: paired {name}", flush=True)
            model = train_scorer(data, pairs, Path(args.ckpt), use_features, a, device)
            scorers[f"{name}_seed{seed}"] = net_scorer(model)
            if name == "net":  # secondary, variant 18 only: the feature term assumes 16 electrodes
                whole[f"net_all_electrodes_seed{seed}"] = net_scorer(model, batch_size=8)
    return scorers, whole


def add_seed_means(scored: dict, seeds) -> None:
    """Headline score of a seeded method = mean of its seeds' scores (rules, section 6)."""
    for r in scored.values():
        s = r["scores"]
        for base in sorted({k.rsplit("_seed", 1)[0] for k in s if "_seed" in k}):
            s[base] = float(np.mean([s[f"{base}_seed{x}"] for x in seeds]))


def git_commit() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()


def step_score(args) -> None:
    if args.out.exists():
        raise SystemExit(f"{args.out} exists: 001872 is scored once. If the rules allow a re-run, record why in "
                         "docs/cross_lab_test.md (Changes) and move the old file aside first.")
    device = get_device()
    scorers, whole = train_scorers(args, device)
    recordings = longitudinal_paths(args.manifest, spikes_root=args.spikes_root)
    thresholds = detection_thresholds(recordings)
    print(f"001872 files from {args.spikes_root}, detected at {sorted(map(str, thresholds))} noise SDs")
    print(f"001872: {len(recordings)} recordings of {len({r[1] for r in recordings})} organoids (ages not read)")
    scored = score_all(recordings, scorers, whole, layout=args.layout)
    add_seed_means(scored, args.seeds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"rules": "docs/cross_lab_test.md", "code_commit": git_commit(), "ckpt": str(args.ckpt),
                                    "layout": args.layout, "spikes_root": str(args.spikes_root),
                                    "threshold_k": sorted(map(str, thresholds)), "seeds": args.seeds, "recordings": scored}, indent=1))
    print(f"wrote {args.out}. Commit it, then run --evaluate.")


# ---- step 2: measures ----------------------------------------------------------------------

def pair_table(scored: dict, ages: dict[str, int], method: str) -> list[dict]:
    """All pairs of the same organoid's recordings: days, outcome (1 older scores higher, 0.5 tie, 0), activity."""
    by: dict = {}
    for session, r in scored.items():
        by.setdefault(r["subject"], []).append(session)
    out = []
    for subject in sorted(by):
        for a, b in itertools.combinations(sorted(by[subject], key=lambda s: ages[s]), 2):
            if ages[a] == ages[b]:
                continue
            sa, sb = scored[a]["scores"][method], scored[b]["scores"][method]
            out.append({"subject": subject, "days": (ages[a], ages[b]),
                        "outcome": 1.0 if sb > sa else 0.5 if sb == sa else 0.0,
                        "active": max(scored[a]["n_active"], scored[b]["n_active"]) >= ACTIVE_MIN})
    return out


def evaluate(scored: dict, ages: dict[str, int], methods: list[str], bar: str = "logreg") -> dict:
    """Every measure of the rules for every method; intervals from resampling organoids."""
    subjects = sorted({r["subject"] for r in scored.values()})
    # one set of organoid draws for everything, so method differences are paired
    idx = np.random.default_rng(0).integers(0, len(subjects), (N_BOOT, len(subjects)))

    def acc(pairs):
        if not pairs:
            return float("nan"), np.full(N_BOOT, np.nan)
        S = np.array([sum(p["outcome"] for p in pairs if p["subject"] == s) for s in subjects])
        C = np.array([sum(1 for p in pairs if p["subject"] == s) for s in subjects])
        return float(S.sum() / C.sum()), S[idx].sum(1) / np.maximum(C[idx].sum(1), 1)

    ci = lambda draws: [float(np.nanpercentile(draws, 2.5)), float(np.nanpercentile(draws, 97.5))]
    out, draws = {}, {}
    for m in methods:
        pairs = pair_table(scored, ages, m)
        head, d = acc(pairs)
        draws[m] = d
        post, dpost = acc([p for p in pairs if p["days"] in POST_PEAK])
        act, dact = acc([p for p in pairs if p["active"]])
        out[m] = {"pair_accuracy": head, "ci95": ci(d), "n_pairs": len(pairs), "transfers": ci(d)[0] > 0.5,
                  "post_peak": post, "post_peak_ci95": ci(dpost),
                  "active_pairs": act, "active_ci95": ci(dact), "n_active_pairs": sum(p["active"] for p in pairs),
                  "by_day_pair": {f"{a}/{b}": acc([p for p in pairs if p["days"] == (a, b)])[0]
                                  for a, b in itertools.combinations(DAYS, 2)}}
    if bar in draws:
        for m in methods:
            if m != bar:
                diff = draws[m] - draws[bar]
                out[m]["minus_bar"] = out[m]["pair_accuracy"] - out[bar]["pair_accuracy"]
                out[m]["minus_bar_ci95"] = ci(diff)
                out[m]["beats_bar"] = ci(diff)[0] > 0
    return out


def is_committed(path: Path) -> bool:
    """True if path is tracked by git and identical to the committed version."""
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(path)], capture_output=True).returncode == 0
    clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(path)]).returncode == 0
    return tracked and clean


def step_evaluate(args) -> None:
    if not is_committed(args.out):
        raise SystemExit(f"{args.out} must be committed (unchanged) before the ages are read.")
    s = json.loads(args.out.read_text())
    scored = s["recordings"]
    methods = [m for m in next(iter(scored.values()))["scores"]]
    res = evaluate(scored, ages_from_manifest(args.manifest), methods)
    RESULTS.write_text(json.dumps({"scores_file": str(args.out), "scores_commit": git_commit(), "results": res}, indent=1))
    print(f"{'method':32} {'pairs':>5} {'accuracy (95% CI)':>22} {'post-peak':>10} {'active':>8} {'vs logreg (95% CI)':>24}")
    for m in sorted(res, key=lambda m: ("_seed" in m, -res[m]["pair_accuracy"])):
        r = res[m]
        vs = f"{r['minus_bar']:+.3f} [{r['minus_bar_ci95'][0]:+.3f}, {r['minus_bar_ci95'][1]:+.3f}]" if "minus_bar" in r else "-"
        print(f"{m:32} {r['n_pairs']:5d} {r['pair_accuracy']:.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}] "
              f"{r['post_peak']:10.3f} {r['active_pairs']:8.3f} {vs:>24}")
    print(f"wrote {RESULTS}")


def main() -> None:
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--score", action="store_true", help="Step 1: train on KCL batches 1-2, score 001872 without ages")
    g.add_argument("--evaluate", action="store_true", help="Step 2: read ages, compute the measures (scores must be committed)")
    p.add_argument("--ckpt", default="checkpoints/enc_multi_exclfinal.pt",
                   help="Encoder pretrained without KCL batch 3 only (the final-test encoder)")
    p.add_argument("--manifest", type=Path, default=MANIFEST,
                   help="Spike-cache manifest listing the 001872 recordings (e.g. the bundle's manifest_001872.csv)")
    p.add_argument("--spikes-root", type=Path, default=SPIKES_6SD,
                   help="001872 spike cache: 6 SD re-detection (default, rules D1a) or data/processed/spikes (5 SD, D1b)")
    p.add_argument("--layout", choices=["grid", "spread"], default="grid",
                   help="How 16 electrodes are picked from ~1,000 (docs/cross_lab_test.md, rule 2 / D2)")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--n-bins", type=int, default=500)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--pairs-per-batch", type=int, default=8)
    p.add_argument("--wells-per-batch", type=int, default=8)
    p.add_argument("--windows-per-well", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--log-every", type=int, default=250)
    p.add_argument("--out", type=Path, default=SCORES)
    args = p.parse_args()
    step_score(args) if args.score else step_evaluate(args)


if __name__ == "__main__":
    main()
