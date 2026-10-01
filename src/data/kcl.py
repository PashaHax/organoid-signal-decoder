"""KCL wells with their labels, and hand-made per-well activity features (the baseline to beat).

Each KCL well recording in the spike cache (built by scripts/build_kcl_cache.py) carries
its labels in meta.extra: cell_line, batch, dpd (days post dissociation), plate, condition.

Splits: hold out a whole batch. Each (cell line, batch) sits on exactly one plate, and
batches 1 and 2 contain all six lines, so every held-out line was seen in training but
never its plate. Treatments (E2, ER agonists, vehicle, chLTP) start at day 29.

Usage:
    wells = load_kcl_wells()
    X = np.stack([well_features(w.load()) for w in wells])
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.data.spike_format import SpikeRecording

MANIFEST = Path("data/processed/spikes/manifest.csv")
PUBLISHED = Path("data/raw/kcl/part1/Well_averages_developmenttimecourse_withNAP.csv")
ACTIVE_HZ = 5 / 60  # Axion's definition of an active electrode: >= 5 spikes per minute

FEATURES = (
    "n_active",              # active electrodes (of 16)
    "log_well_rate",         # log1p(total spikes per second, all electrodes)
    "log_mean_active_rate",  # log1p(mean rate over active electrodes, Hz)
    "log_max_rate",          # log1p(busiest electrode, Hz)
    "isi_cv",                # mean ISI coefficient of variation over active electrodes (1 = Poisson)
    "burst_fraction",        # fraction of spikes in electrode bursts (>= 5 spikes, ISIs < 100 ms)
    "pop_fano",              # Fano factor of population counts in 100 ms bins (network burstiness)
    "log_network_bursts",    # log1p(network bursts per minute)
    "synchrony",             # mean pairwise correlation of 100 ms counts between active electrodes
)


@dataclass
class KCLWell:
    path: str
    subject: str  # plate + well, e.g. AP2_A1
    session: str  # file + well, e.g. AP2_47plusDIV22_A1
    cell_line: str | None
    batch: str | None
    dpd: int
    plate: str | None
    condition: str | None

    def load(self) -> SpikeRecording:
        return SpikeRecording.load(self.path)

    @property
    def treated(self) -> bool:
        return self.condition not in (None, "", "NA")


def load_kcl_wells(manifest: Path = MANIFEST) -> list[KCLWell]:
    out = []
    with open(manifest) as fh:
        for r in csv.DictReader(fh):
            if r["dataset"] != "kcl":
                continue
            e = SpikeRecording.load(r["path"]).meta.extra
            out.append(KCLWell(r["path"], r["subject"], r["session"], e.get("cell_line"), e.get("batch"),
                               int(e["dpd"]), e.get("plate"), e.get("condition")))
    return out


TASKS = ("age", "cell_line")  # age = days post dissociation (main task); cell line doesn't transfer across batches


def task_label(w: KCLWell, task: str):
    if task == "age":
        return w.dpd
    if task == "cell_line":
        return w.cell_line
    raise ValueError(f"unknown task {task!r}, use one of {TASKS}")


def within_one_step(y_true, y_pred, levels) -> float:
    """For ordered labels (days): fraction predicted at the right time point or a neighbouring one.

    `levels` is every possible label in order, so a day missing from the results still counts as a step.
    """
    rank = {v: i for i, v in enumerate(sorted(levels))}
    return float(np.mean([abs(rank[a] - rank[b]) <= 1 for a, b in zip(y_true, y_pred)]))


def published_sessions(path: Path = PUBLISHED) -> set[str]:
    """Wells that appear in the authors' published well averages (some recorded wells don't)."""
    with open(path) as fh:
        return {r["recording_filename_well"] for r in csv.DictReader(fh)}


# Reserved for the final evaluation (decided 2026-10-01, before any network results on KCL).
# Batch 3's plates (AP8, AP41, AP42) hold nothing else, so it is a clean unseen-batch test.
# Don't use it for model selection, tuning, or pretraining; evaluate on it once, at the end.
FINAL_TEST_BATCHES = frozenset({"3"})


def select_wells(days=(6, 15, 22, 29), include_treated: bool = False, published_only: bool = True,
                 final_test: bool = False, manifest: Path = MANIFEST) -> list[KCLWell]:
    """Development-plate wells with a cell line, on the given days; untreated only unless asked.

    Without final_test, the reserved batches are left out entirely. With it, they are
    included so the caller can train on the rest and test on them (see batch_folds).
    By default only wells the authors kept in their published well averages, so our numbers
    compare with theirs. The baseline and the neural network both use this, so they score
    exactly the same wells.
    """
    keep = published_sessions() if published_only else None
    return [w for w in load_kcl_wells(manifest) if w.plate and w.cell_line and w.dpd in days
            and (include_treated or not w.treated) and (keep is None or w.session in keep)
            and (final_test or w.batch not in FINAL_TEST_BATCHES)]


def batch_folds(batch: np.ndarray, final_test: bool = False) -> list[tuple[str, np.ndarray]]:
    """(name, test mask) pairs; everything not in the test mask is training data.

    Development: leave one development batch out. Final: train on all development
    batches and test on the reserved ones, once. Note that plates AP2 and AP4 hold wells
    from both batch 1 and batch 2, so development folds share some plates; batch 3 doesn't.
    """
    batch = np.asarray(batch)
    if final_test:
        return [(f"final test (batch {', '.join(sorted(FINAL_TEST_BATCHES))})",
                 np.isin(batch, list(FINAL_TEST_BATCHES)))]
    return [(f"batch {b}", batch == b) for b in sorted(set(batch))]


def burst_fraction(st: np.ndarray, max_isi: float = 0.1, min_spikes: int = 5) -> float:
    """Fraction of spikes inside bursts: runs of >= min_spikes spikes with every ISI < max_isi."""
    if len(st) < min_spikes:
        return 0.0
    short = np.r_[0, (np.diff(st) < max_isi).astype(int), 0]
    edges = np.flatnonzero(np.diff(short))  # alternating: first short ISI, then one past the last
    in_bursts = sum(end - start + 1 for start, end in zip(edges[::2], edges[1::2]) if end - start + 1 >= min_spikes)
    return in_bursts / len(st)


def well_features(rec: SpikeRecording) -> np.ndarray:
    """Activity features for one well, in FEATURES order. Silent wells get zeros, not NaN."""
    rates = rec.firing_rates()
    active = rates >= ACTIVE_HZ
    f = dict.fromkeys(FEATURES, 0.0)
    f["n_active"] = float(active.sum())
    f["log_well_rate"] = float(np.log1p(rec.n_spikes / rec.duration_s))
    f["log_max_rate"] = float(np.log1p(rates.max())) if len(rates) else 0.0
    if active.any():
        f["log_mean_active_rate"] = float(np.log1p(rates[active].mean()))
        cvs = [np.std(d) / np.mean(d) for d in (np.diff(s) for s, a in zip(rec.spike_times, active) if a)
               if len(d) > 1]
        f["isi_cv"] = float(np.mean(cvs)) if cvs else 0.0
        spikes_in = sum(len(s) for s, a in zip(rec.spike_times, active) if a)
        f["burst_fraction"] = float(sum(burst_fraction(s) * len(s) for s, a in zip(rec.spike_times, active) if a)
                                    / max(spikes_in, 1))
    counts = rec.bin(bin_ms=100.0)
    pop = counts.sum(0)
    if pop.mean() > 0:
        f["pop_fano"] = float(pop.var() / pop.mean())
        # network burst: a 100 ms bin with spikes on >= 25% of active electrodes (and >= 3 of them)
        n_needed = max(3, int(np.ceil(0.25 * active.sum())))
        on = (counts[active] > 0).sum(0) >= n_needed if active.sum() >= 3 else np.zeros(len(pop), bool)
        onsets = np.flatnonzero(on[1:] & ~on[:-1]) + 1
        f["log_network_bursts"] = float(np.log1p((len(onsets) + int(on[0])) / (rec.duration_s / 60)))
    if active.sum() >= 2:
        c = counts[active]
        c = c[c.std(1) > 0]
        if len(c) >= 2:
            r = np.corrcoef(c)
            f["synchrony"] = float(r[np.triu_indices(len(c), 1)].mean())
    return np.array([f[k] for k in FEATURES], dtype=np.float32)
