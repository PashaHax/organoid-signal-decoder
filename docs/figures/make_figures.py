"""Report figures for the final tests (KCL batch 3, DANDI:001872, Trujillo et al. 2019). Static PNGs, light background.

Reads the saved results: data/processed/kcl/results/ (local, gitignored; also in final_results.zip)
and docs/cross_lab_results.json (committed). Development numbers for the paired task were run on
the Mac, so they are taken from docs/experiments.md (2026-10-08 to 10-17, task 15 results).
Nothing is recomputed or refitted here.

Usage (from the repo root):
    python docs/figures/make_figures.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RESULTS = Path("data/processed/kcl/results")
FULL = RESULTS / "full"
OUT = Path("docs/figures")

# Reference palette (dataviz skill, light mode). Color follows the method in every figure.
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
V19, V18, ENSEMBLE, WHOLE_WELL = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"  # categorical slots 1-4
LOGREG, BASELINE2, RULE = "#3d3c39", "#6e6d68", MUTED  # references in neutral ink

# Task 15 development results (unseen batch, leave-one-batch-out), docs/experiments.md and docs/eval_report.md
DEV_PAIRS = {"logreg": 0.775, "net": 0.774, "net_features": 0.779}


def style() -> None:
    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK,
        "axes.facecolor": SURFACE, "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.linewidth": 0.8,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    })


def title(fig, ax, main: str, sub: str) -> None:
    """Title and subtitle on the figure, left-aligned, so long row labels can't push them off the edge."""
    fig.text(0.015, 0.975, main, fontsize=13, fontweight="bold", color=INK, va="top")
    fig.text(0.015, 0.915, sub, fontsize=9.5, color=INK2, va="top")


def finish(fig, name: str, bottom: float = 0.0) -> None:
    fig.tight_layout(rect=(0, bottom, 1, 0.88))
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)


def bottom_legend(fig, ax) -> None:
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.015, 0.01), ncol=2, fontsize=8.5, frameon=False)


def load(name: str) -> dict:
    return json.loads((FULL / name).read_text())


def mean_over_seeds(pattern: str, key: str) -> float:
    vals = [json.loads(p.read_text())[key] for p in sorted(FULL.glob(pattern))]
    assert len(vals) == 3, f"expected 3 seeds for {pattern}, found {len(vals)}"
    return float(np.mean(vals))


def chance_line(ax, x: float, label: str, vertical: bool) -> None:
    kw = dict(color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)), zorder=1)
    if vertical:
        ax.axvline(x, **kw)
        ax.text(x, 0.015, f" {label}", transform=ax.get_xaxis_transform(), color=MUTED, fontsize=8.5, va="bottom")
    else:
        ax.axhline(x, **kw)
        ax.text(1.0, x, f" {label}", transform=ax.get_yaxis_transform(), color=MUTED, fontsize=8.5, va="center")


def fig_pairs_overview(cross: dict, tru: dict) -> None:
    """Pair accuracy of the three paired methods in the four test settings."""
    methods = [("logreg", "Logistic regression (9 feature differences)", LOGREG),
               ("net", "Variant 18: network", V18),
               ("net_features", "Variant 19: network + features (main model)", V19)]
    final = {"logreg": load("pairs_logreg_final_seed0.json")["pair_accuracy"],
             "net": mean_over_seeds("pairs_net_enc_multi_exclfold_final_seed*.json", "pair_accuracy"),
             "net_features": mean_over_seeds("pairs_net_features_enc_multi_exclfold_final_seed*.json", "pair_accuracy")}
    fig, ax = plt.subplots(figsize=(9.6, 5.0))
    xs = np.arange(4)
    for i, (key, label, color) in enumerate(methods):
        off = (i - 1) * 0.2
        ys = [DEV_PAIRS[key], final[key], cross[key]["pair_accuracy"], tru[key]["pair_accuracy"]]
        ax.plot(xs[:2] + off, ys[:2], color=color, linewidth=1.2, alpha=0.35, zorder=2)  # same lab only
        ax.scatter(xs + off, ys, s=64, color=color, edgecolor=SURFACE, linewidth=1.5, zorder=4, label=label)
        for x, res in ((2, cross), (3, tru)):  # the other labs: 95% intervals
            lo, hi = res[key]["ci95"]
            ax.plot([x + off] * 2, [lo, hi], color=color, linewidth=2, solid_capstyle="round", zorder=3)
    v19 = [DEV_PAIRS["net_features"], final["net_features"], cross["net_features"]["pair_accuracy"],
           tru["net_features"]["pair_accuracy"]]
    ax.axvline(1.5, color=GRID, linewidth=1, zorder=1)  # KCL | other labs
    for x, y in zip(xs + 0.2, v19):
        ax.annotate(f"{y:.3f}", (x, y), xytext=(7, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.annotate(f"{tru['net']['pair_accuracy']:.3f}", (3, tru["net"]["pair_accuracy"]), xytext=(9, 0),
                textcoords="offset points", va="center", fontsize=9, color=INK)
    chance_line(ax, 0.5, "chance", vertical=False)
    ax.set_xticks(xs, ["Development\nKCL batches 1-2", "Final test\nKCL batch 3", "Another lab\nDANDI:001872",
                       "Another lab\nTrujillo et al. 2019"])
    ax.set_ylim(0.15, 1.0)
    ax.set_ylabel("Pair accuracy (which recording is older)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", fontsize=9)
    title(fig, ax, "Which of two recordings is older?",
          "Each test is on data the models never trained on. Bars on the other labs: 95% interval from resampling "
          "organoids (001872) or wells (Trujillo).")
    finish(fig, "pairs_overview.png")


def fig_batch3_vs_bar() -> None:
    """Per-seed gain over logistic regression on KCL batch 3, with 95% well-resampling intervals."""
    vb = json.loads((RESULTS / "final_vs_bar.json").read_text())
    ens = json.loads((RESULTS / "eval_report_final.json").read_text())["ensemble"]
    rows = [(f"Variant 19, seed {s}", vb[f"net_features_enc_multi_exclfold_seed{s}"], V19) for s in (0, 1, 2)]
    rows += [(f"Variant 18, seed {s}", vb[f"net_enc_multi_exclfold_seed{s}"], V18) for s in (0, 1, 2)]
    rows += [("Variant 20 (ensemble)", {"minus_bar": ens["minus_bar"], "ci95": ens["minus_bar_ci95"]}, ENSEMBLE)]
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ys = np.arange(len(rows))[::-1]
    for y, (label, r, color) in zip(ys, rows):
        lo, hi = r["ci95"]
        beats = lo > 0
        ax.plot([lo, hi], [y, y], color=color, linewidth=2.2, solid_capstyle="round", zorder=2)
        ax.scatter([r["minus_bar"]], [y], s=64, color=color if beats else SURFACE, edgecolor=color, linewidth=2, zorder=3)
        ax.text(0.155, y, "beats the bar" if beats else "doesn't beat the bar", va="center", fontsize=9,
                color=INK if beats else MUTED, fontweight="semibold" if beats else "normal")
    ax.axvline(0, color=AXIS, linewidth=1.2, zorder=1)
    ax.text(0, len(rows) - 0.35, "  same as logistic regression", fontsize=8.5, color=MUTED, va="bottom")
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.set_xlim(-0.06, 0.15)
    ax.set_ylim(-0.7, len(rows) - 0.1)
    ax.set_xlabel("Pair accuracy minus logistic regression (0.636), KCL batch 3, 360 pairs")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    title(fig, ax, "Final test, KCL batch 3: gain over the bar",
          "Dot: difference; line: 95% interval from resampling wells (10,000 draws). Filled = whole interval above 0.")
    finish(fig, "batch3_vs_bar.png")


def fig_cross_lab(cross: dict) -> None:
    """DANDI:001872: pair accuracy (all 144 pairs, 95% CI) and post-peak accuracy for every method."""
    rows = [("Logistic regression (bar)", "logreg", LOGREG),
            ("Age model (whole-well, single recording)", "age_model", WHOLE_WELL),
            ("Variant 19: network + features", "net_features", V19),
            ("Variant 18: network", "net", V18),
            ('Rule: "more spikes per second = older"', "rule_more_spikes", RULE),
            ("Variant 18, all recorded electrodes (secondary)", "net_all_electrodes", V18)]
    fig, ax = plt.subplots(figsize=(8.6, 4.9))
    ys = np.array([6, 5, 4, 3, 2, 0.4])
    for y, (label, key, color) in zip(ys, rows):
        r = cross[key]
        lo, hi = r["ci95"]
        ax.plot([lo, hi], [y, y], color=color, linewidth=2.2, solid_capstyle="round", zorder=2)
        ax.scatter([r["pair_accuracy"]], [y], s=64, color=color, edgecolor=SURFACE, linewidth=1.5, zorder=4)
        ax.scatter([r["post_peak"]], [y - 0.28], s=46, marker="D", facecolor=SURFACE, edgecolor=color, linewidth=1.6, zorder=4)
        ax.text(0.78, y, f"{r['pair_accuracy']:.3f}", va="center", fontsize=9, color=INK)
        ax.text(0.86, y - 0.28, f"{r['post_peak']:.3f}", va="center", fontsize=9, color=INK2)
    ax.text(0.78, 6.55, "all pairs", fontsize=8.5, color=INK2, va="bottom")
    ax.text(0.86, 6.55, "post-peak", fontsize=8.5, color=INK2, va="bottom")
    ax.axhline(1.2, color=GRID, linewidth=1)
    chance_line(ax, 0.5, "chance", vertical=True)
    ax.scatter([], [], s=64, color=INK2, label="All 144 pairs (dot) with 95% interval (line)")
    ax.scatter([], [], s=46, marker="D", facecolor=SURFACE, edgecolor=INK2, linewidth=1.6,
               label="Post-peak pairs only (days 57-75, activity falls)")
    ax.set_yticks(ys - 0.14, [r[0] for r in rows])
    ax.set_xlim(0.2, 0.92)
    ax.set_ylim(-0.3, 6.9)
    ax.set_xlabel("Pair accuracy: which recording of the same organoid is older (24 organoids, days 52-75)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    bottom_legend(fig, ax)
    title(fig, ax, "Final test, another lab (DANDI:001872): nothing transfers",
          "Trained only on KCL batches 1-2; rules fixed before any model was run. Every 95% interval reaches 0.5 or below.")
    finish(fig, "cross_lab_001872.png", bottom=0.07)


def fig_age_dev_vs_final() -> None:
    """Single-recording age: exact-day balanced accuracy, development vs KCL batch 3."""
    rows = [("Logistic regression (our 9 features)", "baseline_age_logreg_ours", LOGREG),
            ("Random forest (our 9 features)", "baseline_age_rf_ours", BASELINE2),
            ("Random forest (Axion's 83 features)", "baseline_age_rf_axion", BASELINE2),
            ("Whole-well network (frozen encoder)", "finetune_age_well_pretrained_frozen_enc_multi_exclfold", WHOLE_WELL),
            ("Ensemble: network + logistic regression", "ensemble_age_well_pretrained_frozen_enc_multi_exclfold_logreg_w0.5", ENSEMBLE)]
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ys = np.arange(len(rows))[::-1]
    for y, (label, stem, color) in zip(ys, rows):
        dev = mean_over_seeds(f"{stem}_dev_seed*.json", "balanced_accuracy")
        fin = mean_over_seeds(f"{stem}_final_seed*.json", "balanced_accuracy")
        ax.plot([dev, fin], [y, y], color=color, linewidth=1.6, alpha=0.5, zorder=2)
        ax.scatter([dev], [y], s=60, facecolor=SURFACE, edgecolor=color, linewidth=2, zorder=3)
        ax.scatter([fin], [y], s=64, color=color, edgecolor=SURFACE, linewidth=1.5, zorder=4)
        ax.text(0.505, y, f"{dev:.3f}  ->  {fin:.3f}", va="center", fontsize=9, color=INK)
    ax.text(0.505, len(rows) - 0.45, "development -> batch 3", fontsize=8.5, color=INK2, va="bottom")
    chance_line(ax, 0.25, "chance", vertical=True)
    ax.scatter([], [], s=60, facecolor=SURFACE, edgecolor=INK2, linewidth=2, label="Development (KCL batches 1-2)")
    ax.scatter([], [], s=64, color=INK2, label="Final test (KCL batch 3)")
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.set_xlim(0.2, 0.5)
    ax.set_ylim(-0.6, len(rows) - 0.1)
    ax.set_xlabel("Exact-day balanced accuracy (days 6 / 15 / 22 / 29), mean of 3 seeds")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    bottom_legend(fig, ax)
    title(fig, ax, "Single recording: which day is it?",
          "On the final test the networks don't beat the best baselines; exact day stays near 0.4 for every method.")
    finish(fig, "age_dev_vs_final.png", bottom=0.07)


def fig_confidence() -> None:
    """KCL batch 3: accuracy on the most confident share of pairs."""
    conf = json.loads((RESULTS / "eval_report_final.json").read_text())["confidence"]
    lines = [("logistic regression", "Logistic regression", LOGREG), ("variant 18", "Variant 18", V18),
             ("variant 19", "Variant 19 (main)", V19)]
    shares = ["1.0", "0.9", "0.7", "0.5", "0.3"]
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    xs = [100 * float(s) for s in shares]
    for key, label, color in lines:
        ys = [conf[key]["coverage"][s] for s in shares]
        ax.plot(xs, ys, color=color, linewidth=2, zorder=2)
        ax.scatter(xs, ys, s=40, color=color, edgecolor=SURFACE, linewidth=1.2, zorder=3, label=f"{label} (ECE {conf[key]['ece']:.3f})")
        ax.text(102, ys[0], f"{label}  {ys[0]:.3f}", ha="right", va="center", fontsize=9, color=INK)  # direct label
    ax.set_xlim(132, 25)  # reversed: 100% answered on the left, with room for the direct labels
    ax.set_xticks(xs, [f"{x:.0f}%" for x in xs])
    chance_line(ax, 0.5, "chance", vertical=False)
    ax.set_ylim(0.45, 1.0)
    ax.set_xlabel("Share of pairs answered (the model answers only its most confident pairs)")
    ax.set_ylabel("Pair accuracy")
    ax.legend(loc="upper right", fontsize=9, bbox_to_anchor=(0.62, 1.0))
    title(fig, ax, "Final test, KCL batch 3: confident answers are more reliable",
          "Pairs ranked by how far apart the two scores are (no labels used). ECE = calibration gap, lower is better.")
    finish(fig, "confidence_batch3.png")


def fig_new_lab(tru: dict) -> None:
    """Trujillo et al. 2019: pair accuracy (all 5,784 pairs, 95% CI) and pairs 7-27 days apart, every method."""
    rows = [("Logistic regression (bar)", "logreg", LOGREG),
            ('Rule: "more spikes per second = older"', "rule_more_spikes", RULE),
            ("Variant 19: network + features", "net_features", V19),
            ("Age model (whole-well, single recording)", "age_model", WHOLE_WELL),
            ("Variant 18: network", "net", V18),
            ("Variant 18, all 64 electrodes (secondary)", "net_all_electrodes", V18)]
    near = "7-27 days (KCL's range)"
    fig, ax = plt.subplots(figsize=(8.6, 4.9))
    ys = np.array([6, 5, 4, 3, 2, 0.4])
    for y, (label, key, color) in zip(ys, rows):
        r = tru[key]
        lo, hi = r["ci95"]
        ax.plot([lo, hi], [y, y], color=color, linewidth=2.2, solid_capstyle="round", zorder=2)
        ax.scatter([r["pair_accuracy"]], [y], s=64, color=color, edgecolor=SURFACE, linewidth=1.5, zorder=4)
        ax.scatter([r["by_gap"][near]], [y - 0.28], s=46, marker="D", facecolor=SURFACE, edgecolor=color,
                   linewidth=1.6, zorder=4)
        ax.text(1.02, y, f"{r['pair_accuracy']:.3f}", va="center", fontsize=9, color=INK)
        ax.text(1.13, y - 0.28, f"{r['by_gap'][near]:.3f}", va="center", fontsize=9, color=INK2)
    ax.text(1.02, 6.55, "all pairs", fontsize=8.5, color=INK2, va="bottom")
    ax.text(1.13, 6.55, "7-27 days", fontsize=8.5, color=INK2, va="bottom")
    ax.axhline(1.2, color=GRID, linewidth=1)
    chance_line(ax, 0.5, "chance", vertical=True)
    ax.scatter([], [], s=64, color=INK2, label="All 5,784 pairs at least a week apart (dot) with 95% interval (line)")
    ax.scatter([], [], s=46, marker="D", facecolor=SURFACE, edgecolor=INK2, linewidth=1.6,
               label="Pairs 7-27 days apart (the age gaps KCL has)")
    ax.set_yticks(ys - 0.14, [r[0] for r in rows])
    ax.set_xlim(0.1, 1.21)
    ax.set_ylim(-0.3, 6.9)
    ax.set_xlabel("Pair accuracy: which recording of the same well is older (8 wells, 39 dates over 228 days)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    bottom_legend(fig, ax)
    title(fig, ax, "New lab (Trujillo et al. 2019): the features transfer, the network alone doesn't",
          "Trained only on KCL batches 1-2; plan fixed before the data was opened. Here activity rises with age, as in KCL.")
    finish(fig, "new_lab_trujillo.png", bottom=0.07)


def fig_confidence_across_labs(tru: dict) -> None:
    """Accuracy on the most confident share of pairs: KCL batch 3, Trujillo, DANDI:001872 (networks: mean of seeds)."""
    shares = ["1.0", "0.9", "0.7", "0.5", "0.3"]
    xs = [100 * float(c) for c in shares]
    kcl = json.loads((RESULTS / "eval_report_final.json").read_text())["confidence"]
    cl = json.loads(Path("docs/review/posthoc.json").read_text())["cross_lab_001872_confidence"]

    def seed_mean(res: dict, base: str) -> tuple[list[float], float]:
        runs = [res[f"{base}_seed{s}"] for s in (0, 1, 2)]
        return ([float(np.mean([r["accuracy_by_coverage"][c] for r in runs])) for c in shares],
                float(np.mean([r["ece"] for r in runs])))

    def kcl_line(key: str) -> tuple[list[float], float]:
        return [kcl[key]["coverage"][c] for c in shares], kcl[key]["ece"]

    def cl_line(key: str) -> tuple[list[float], float]:
        return [cl[key]["accuracy_by_coverage"][c] for c in shares], cl[key]["ece"]

    panels = [
        ("KCL batch 3 (same lab)", {"logreg": kcl_line("logistic regression"), "net": kcl_line("variant 18"),
                                    "net_features": kcl_line("variant 19")}),
        ("Trujillo et al. 2019", {"logreg": ([tru["logreg"]["accuracy_by_coverage"][c] for c in shares], tru["logreg"]["ece"]),
                                  "net": seed_mean(tru, "net"), "net_features": seed_mean(tru, "net_features")}),
        ("DANDI:001872", {"logreg": cl_line("logreg"), "net": cl_line("net_mean"), "net_features": cl_line("net_features_mean")}),
    ]
    methods = [("logreg", "Logistic regression", "LR", LOGREG, "s", 70), ("net", "Variant 18: network", "V18", V18, "o", 40),
               ("net_features", "Variant 19: network + features", "V19", V19, "^", 40)]
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 4.6), sharey=True)
    for ax, (name, data) in zip(axes, panels):
        for z, (key, label, _, color, marker, size) in enumerate(methods):
            ys, _ = data[key]
            ax.plot(xs, ys, color=color, linewidth=3.2 if key == "logreg" else 2, zorder=2 + z)
            ax.scatter(xs, ys, s=size, marker=marker, color=color, edgecolor=SURFACE, linewidth=1.2, zorder=5 + z,
                       label=label)
        ax.axhline(0.5, color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)), zorder=1)
        ax.set_xlim(108, 22)  # reversed: everything answered on the left
        ax.set_xticks(xs, [f"{x:.0f}%" for x in xs], fontsize=8.5)
        ax.set_ylim(0.0, 1.03)
        ax.set_title(name, fontsize=10.5, color=INK, loc="left")
        ece = "   ".join(f"{short} {data[key][1]:.2f}" for key, _, short, *_ in methods)
        ax.text(0.03, 0.03, f"ECE: {ece}", transform=ax.transAxes, fontsize=8, color=INK2)
    axes[0].set_ylabel("Pair accuracy")
    axes[1].set_xlabel("Share of pairs answered (each model answers only its most confident pairs; dashed: chance)")
    bottom_legend(fig, axes[0])
    axes[1].text(60, 0.80, "logistic regression and variant 19 overlap", ha="center", fontsize=8, color=INK2)
    title(fig, axes[0], "Can the models' confidence be trusted in another lab?",
          "KCL and Trujillo: the most confident answers are the most reliable. DANDI:001872: they are the most wrong. "
          "The network alone (variant 18) is confidently wrong in both other labs.")
    finish(fig, "confidence_across_labs.png", bottom=0.08)


def fig_network_range() -> None:
    """Variant 18's score against how active a recording is: KCL batch 3 (familiar levels) and Trujillo (far busier)."""
    with open("data/processed/spikes/manifest.csv") as fh:
        rate = {r["session"]: float(r["n_spikes"]) / float(r["duration_s"]) for r in csv.DictReader(fh) if r["dataset"] == "kcl"}
    runs = [load(f"pairs_net_enc_multi_exclfold_final_seed{k}.json")["per_recording"] for k in (0, 1, 2)]
    kcl = [(rate[r[0]["session"]], np.mean([q["score"] for q in r])) for r in zip(*runs)]
    tru = json.loads(Path("docs/new_lab_trujillo_scores.json").read_text())["recordings"].values()
    tru = [(np.expm1(r["scores"]["rule_more_spikes"]), r["scores"]["net"]) for r in tru]
    rng = json.loads(Path("docs/review/posthoc.json").read_text())["activity_range"]
    top, acc = rng["kcl_training_spikes_per_s"]["max"], rng["trujillo_pairs_by_range"]
    fig, ax = plt.subplots(figsize=(8.6, 4.9))
    lo = 0.02  # silent recordings are drawn at the left edge
    ax.axvspan(lo * 0.7, top, color=GRID, alpha=0.45, linewidth=0, zorder=0)
    ax.text(top * 0.93, 0.03, "activity levels in the training data", transform=ax.get_xaxis_transform(), ha="right",
            fontsize=8.5, color=INK2)
    for pts, face, label in ((kcl, SURFACE, "KCL batch 3 (same lab, 264 recordings)"),
                             (tru, V18, "Trujillo et al. 2019 (new lab, 312 recordings)")):
        x, y = np.array(pts).T
        ax.scatter(np.maximum(x, lo), y, s=22, facecolor=face, edgecolor=V18, linewidth=1.0, alpha=0.75, zorder=3, label=label)
    x, y = np.array(tru).T
    edges = np.geomspace(3, 800, 9)
    mids = [(np.sqrt(a * b), np.median(y[(x >= a) & (x < b)])) for a, b in zip(edges, edges[1:]) if ((x >= a) & (x < b)).sum() >= 5]
    ax.plot(*np.array(mids).T, color=INK, linewidth=2, zorder=4, label="Trujillo, median")
    ax.set_xscale("log")
    ax.set_xlim(lo * 0.7, 1000)
    ax.set_xticks([0.02, 0.1, 1, 10, 100, 1000], ["silent", "0.1", "1", "10", "100", "1,000"])
    ax.minorticks_off()
    ax.set_xlabel("Spikes per second on 16 electrodes (log scale)")
    ax.set_ylabel("Network's score (higher = older)")
    bottom_legend(fig, ax)
    title(fig, ax, "Why the network fails in the new lab: activity it never saw in training",
          f"Its score rises with activity, then falls beyond the training range. Pairs inside the range: "
          f"{acc['both inside']['net']:.2f} right; both above it: {acc['both above']['net']:.2f}.")
    finish(fig, "network_activity_range.png", bottom=0.09)


MOSSINK = Path("data/processed/mossink/results")


def fig_mossink() -> None:
    """Disease classification (Mossink et al. 2021): 3-class balanced accuracy and control-vs-disease AUC, dev vs final."""
    def runs(method: str, split: str, key: str) -> list[float]:
        return [json.loads(p.read_text())[key] for p in sorted(MOSSINK.glob(f"mossink_{method}_{split}_seed*.json"))]
    rows = [("Logistic regression (9 features)", "logreg", LOGREG), ("Network (frozen encoder)", "net", V18),
            ("Network + 9 features", "net_features", V19), ("Random forest (9 features)", "rf", BASELINE2)]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.4), sharey=True)
    panels = (("balanced_accuracy", "Control / Kleefstra / MELAS:\nbalanced accuracy", 1 / 3),
              ("control_vs_disease_auc", "Control vs disease:\nROC AUC", 0.5))
    ys = np.arange(len(rows))[::-1]
    for ax, (key, label, chance) in zip(axes, panels):
        for y, (_, method, color) in zip(ys, rows):
            dev, fin = runs(method, "dev", key), runs(method, "final", key)
            ax.scatter([np.mean(dev)], [y + 0.12], s=60, facecolor=SURFACE, edgecolor=color, linewidth=2, zorder=3)
            ax.text(np.mean(dev), y + 0.34, f"{np.mean(dev):.2f}", ha="center", fontsize=8.5, color=INK2)
            if fin:
                ax.scatter([np.mean(fin)], [y - 0.12], s=64, color=color, edgecolor=SURFACE, linewidth=1.5, zorder=4)
                ax.text(np.mean(fin), y - 0.5, f"{np.mean(fin):.2f}", ha="center", fontsize=8.5, color=INK)
        chance_line(ax, chance, "chance", vertical=True)
        ax.set_xlim(0.2, 1.0)
        ax.set_xlabel(label)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(ys, [r[0] for r in rows])
    axes[0].set_ylim(-0.8, len(rows) - 0.3)
    axes[0].scatter([], [], s=60, facecolor=SURFACE, edgecolor=INK2, linewidth=2, label="Development (14 lines, leave one out)")
    axes[0].scatter([], [], s=64, color=INK2, label="Final test (Control10, KS4, MELAS3, once)")
    bottom_legend(fig, axes[0])
    title(fig, axes[0], "Disease classification on unseen donor lines (Mossink et al. 2021)",
          "Patient lines are told apart from controls; Kleefstra syndrome and MELAS are not (the final test swaps them).")
    finish(fig, "mossink_disease.png", bottom=0.07)


STIM = Path("data/processed/stim")


def fig_stimulation() -> None:
    """DANDI:001336: detecting evoked activity (AUC by method) and evoked spikes per pulse by current."""
    dev = json.loads((STIM / "benchmark_dev.json").read_text())
    final_path = STIM / "benchmark_final.json"
    final = json.loads(final_path.read_text()) if final_path.exists() else None
    tests = [("Train BO2, test BO14", dev["scores"]["train_sub-BO2_test_sub-BO14"]),
             ("Train BO14, test BO2", dev["scores"]["train_sub-BO14_test_sub-BO2"])]
    if final and final.get("scores"):
        tests.append(("Train BO2+BO14, test SO1\n(held out, once)", final["scores"]))
    methods = [("auc_count", "Spike count", LOGREG), ("auc_poisson", "Poisson score", BASELINE2),
               ("auc_network", "Network", V18)]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 4.4), gridspec_kw={"width_ratios": [1.15, 1]})
    ys = np.arange(len(tests))[::-1]
    for y, (_, s) in zip(ys, tests):
        for k, (key, label, color) in enumerate(methods):
            ax1.scatter([s[key]], [y + (1 - k) * 0.18], s=56, color=color, edgecolor=SURFACE, linewidth=1.2, zorder=3,
                        label=label if y == ys[0] else None)
    ax1.set_yticks(ys, [t[0] for t in tests])
    ax1.set_xlim(0.5, 1.0)
    ax1.set_ylim(-0.6, len(tests) - 0.4)
    ax1.set_xlabel("ROC AUC: evoked vs spontaneous windows")
    ax1.grid(axis="y", visible=False)
    ax1.tick_params(axis="y", length=0)
    ax1.legend(loc="lower left", fontsize=8.5)
    summaries = dev["summaries"] + (final["summaries"] if final else [])
    for subject, color, label in (("sub-BO2", LOGREG, "BO2 (3 electrodes)"), ("sub-BO14", V19, "BO14 (16 electrodes)")):
        rows = sorted((s["current_ua"], s["evoked_spikes_mean"]) for s in summaries
                      if s["subject"] == subject and s["current_ua"] is not None)
        if rows:
            x, y = zip(*rows)
            ax2.plot(x, y, color=color, linewidth=2, marker="o", markersize=6, markeredgecolor=SURFACE, label=label)
    ax2.set_xlabel("Stimulation current (uA)")
    ax2.set_ylabel("Evoked spikes per pulse (50-500 ms)")
    ax2.legend(loc="upper right", fontsize=8.5)
    title(fig, ax1, "Detecting responses to stimulation (DANDI:001336)",
          "Counting spikes after each pulse already separates evoked from spontaneous activity; the network adds nothing.")
    finish(fig, "stimulation.png")


def main() -> None:
    style()
    OUT.mkdir(parents=True, exist_ok=True)
    cross_all = json.loads(Path("docs/cross_lab_results.json").read_text())["results"]
    needed = ["logreg", "rule_more_spikes", "age_model", "net", "net_features", "net_all_electrodes"]
    missing = [k for k in needed if k not in cross_all]
    assert not missing, f"cross_lab_results.json lacks {missing}"
    tru = json.loads(Path("docs/new_lab_trujillo_results.json").read_text())["results"]
    fig_pairs_overview(cross_all, tru)
    fig_batch3_vs_bar()
    fig_cross_lab(cross_all)
    fig_age_dev_vs_final()
    fig_confidence()
    fig_mossink()
    fig_stimulation()
    fig_new_lab(tru)
    fig_confidence_across_labs(tru)
    fig_network_range()
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("*.png"))))


if __name__ == "__main__":
    main()
