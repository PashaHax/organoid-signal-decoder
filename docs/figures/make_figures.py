"""Report figures for the final tests (KCL batch 3 and DANDI:001872). Static PNGs, light background.

Reads the saved results: data/processed/kcl/results/ (local, gitignored; also in final_results.zip)
and docs/cross_lab_results.json (committed). Development numbers for the paired task were run on
the Mac, so they are taken from docs/experiments.md (2026-10-08 to 10-17, task 15 results).
Nothing is recomputed or refitted here.

Usage (from the repo root):
    python docs/figures/make_figures.py
"""

from __future__ import annotations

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


def fig_pairs_overview(cross: dict) -> None:
    """Pair accuracy of the three paired methods in the three test settings."""
    methods = [("logreg", "Logistic regression (9 feature differences)", LOGREG),
               ("net", "Variant 18: network", V18),
               ("net_features", "Variant 19: network + features (main model)", V19)]
    final = {"logreg": load("pairs_logreg_final_seed0.json")["pair_accuracy"],
             "net": mean_over_seeds("pairs_net_enc_multi_exclfold_final_seed*.json", "pair_accuracy"),
             "net_features": mean_over_seeds("pairs_net_features_enc_multi_exclfold_final_seed*.json", "pair_accuracy")}
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    xs = np.arange(3)
    for i, (key, label, color) in enumerate(methods):
        off = (i - 1) * 0.2
        ys = [DEV_PAIRS[key], final[key], cross[key]["pair_accuracy"]]
        ax.plot(xs + off, ys, color=color, linewidth=1.2, alpha=0.35, zorder=2)
        ax.scatter(xs + off, ys, s=64, color=color, edgecolor=SURFACE, linewidth=1.5, zorder=4, label=label)
        lo, hi = cross[key]["ci95"]
        ax.plot([2 + off] * 2, [lo, hi], color=color, linewidth=2, solid_capstyle="round", zorder=3)
    for x, y in zip(xs[:2] + 0.2, [DEV_PAIRS["net_features"], final["net_features"]]):
        ax.annotate(f"{y:.3f}", (x, y), xytext=(7, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.annotate(f"{cross['net_features']['pair_accuracy']:.3f}", (2.2, cross["net_features"]["pair_accuracy"]),
                xytext=(7, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
    chance_line(ax, 0.5, "chance", vertical=False)
    ax.set_xticks(xs, ["Development\nKCL batches 1-2", "Final test\nKCL batch 3", "Another lab\nDANDI:001872"])
    ax.set_ylim(0.25, 0.85)
    ax.set_ylabel("Pair accuracy (which recording is older)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", fontsize=9)
    title(fig, ax, "Which of two recordings is older?",
          "Each test is on data the models never trained on. Bars on DANDI:001872: 95% interval from resampling organoids.")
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
    fig_pairs_overview(cross_all)
    fig_batch3_vs_bar()
    fig_cross_lab(cross_all)
    fig_age_dev_vs_final()
    fig_confidence()
    fig_mossink()
    fig_stimulation()
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("*.png"))))


if __name__ == "__main__":
    main()
