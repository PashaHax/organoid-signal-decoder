"""Convert every downloaded NWB file into the shared spike-train format.

Walks data/raw/dandi/<dataset>/**/*.nwb, writes one .npz per recording to
data/processed/spikes/<dataset>/<subject>/<session>.npz, and a manifest.csv
listing every recording (dataset, subject, species, units, duration, rate, ...).

Held-out subjects are skipped unless you pass --include-heldout.

Usage:
    python scripts/build_spike_cache.py                  # everything downloaded
    python scripts/build_spike_cache.py --dataset 001603
    python scripts/build_spike_cache.py --force          # rebuild existing files
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.spike_format import SpikeRecording, _ids_from_path, spike_recording_from_nwb  # noqa: E402

RAW = Path("data/raw/dandi")
OUT = Path("data/processed/spikes")

# Final-report-only data. See data/datasets.md.
HELD_OUT = {("001336", "sub-SO1")}
# Raw files we don't convert by default (001603 ships curated spikes for these sessions).
SKIP_SUBSTRINGS = ("_ecephys.nwb",)
SKIP_EXCEPT_DATASETS = {"001336"}  # 001336 only has raw files, so convert them
NPZ_DATASETS = ("kcl", "mossink2021", "001872")  # converted elsewhere (001872: stream_dandi.py); listed from data/processed/spikes/<ds>/


def manifest_row(rec: SpikeRecording, out: Path) -> dict:
    rates = rec.firing_rates()
    return {
        "dataset": rec.meta.dataset,
        "subject": rec.meta.subject,
        "session": rec.meta.session,
        "species": rec.meta.species,
        "age": rec.meta.age,
        "source_kind": rec.meta.source_kind,
        "n_units": rec.n_units,
        "n_spikes": rec.n_spikes,
        "duration_s": round(rec.duration_s, 2),
        "median_rate_hz": round(float(np.median(rates)), 3) if len(rates) else 0.0,
        "has_positions": rec.positions_um is not None,
        "n_stim_events": len(rec.stim_times_s),
        "content_hash": rec.content_hash(),
        "path": str(out),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", action="append", help="Only these dataset IDs (repeatable)")
    p.add_argument("--force", action="store_true", help="Rebuild files that already exist")
    p.add_argument("--include-heldout", action="store_true", help="Also convert held-out subjects")
    args = p.parse_args()

    files = sorted(RAW.rglob("*.nwb"))
    rows, n_new, n_skip, n_err = [], 0, 0, 0
    for f in files:
        dataset, subject = _ids_from_path(f)
        if args.dataset and dataset not in args.dataset:
            continue
        if (dataset, subject) in HELD_OUT and not args.include_heldout:
            print(f"  HELD OUT, skipped: {f}")
            continue
        if dataset not in SKIP_EXCEPT_DATASETS and any(s in f.name for s in SKIP_SUBSTRINGS):
            continue

        out = OUT / dataset / subject / f"{f.stem}.npz"
        try:
            if out.exists() and not args.force:
                rec = SpikeRecording.load(out)
                n_skip += 1
            else:
                t0 = time.time()
                rec = spike_recording_from_nwb(f)
                rec.save(out)
                n_new += 1
                print(f"  {time.time() - t0:5.1f}s  {dataset}/{subject}/{f.name}  "
                      f"({rec.meta.source_kind}, {rec.n_units} units, {rec.duration_s:.0f} s)")
        except Exception as e:
            n_err += 1
            print(f"  ERROR {f}: {type(e).__name__}: {e}")
            continue

        rows.append(manifest_row(rec, out))

    # These are converted by their own scripts (build_kcl_cache.py needs MATLAB and deletes the
    # 2.9 GB raw files; build_mossink_cache.py reads .mat spike trains), so list their .npz files.
    for ds in NPZ_DATASETS:
        if not args.dataset or ds in args.dataset:
            for out in sorted((OUT / ds).rglob("*.npz")):
                rows.append(manifest_row(SpikeRecording.load(out), out))

    OUT.mkdir(parents=True, exist_ok=True)
    manifest = OUT / "manifest.csv"
    if rows:
        with open(manifest, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    print(f"\nconverted {n_new}, already had {n_skip}, errors {n_err}. Manifest: {manifest}")
    if not rows:
        return
    # Duplicate uploads (same spikes, different session name) are listed in the manifest but counted once here.
    print(f"\n{'dataset':8} {'species':16} {'subjects':>8} {'recordings':>10} {'unique':>6} {'units':>7} {'hours':>6} "
          f"{'median Hz':>9}")
    groups: dict = {}
    for r in rows:
        g = groups.setdefault((r["dataset"], str(r["species"])),
                              {"subj": set(), "n": 0, "seen": set(), "units": 0, "sec": 0.0, "rates": []})
        g["subj"].add(r["subject"]); g["n"] += 1
        if r["content_hash"] in g["seen"]:
            continue
        g["seen"].add(r["content_hash"]); g["units"] += r["n_units"]
        g["sec"] += r["duration_s"]; g["rates"].append(r["median_rate_hz"])
    for (ds, sp), g in sorted(groups.items()):
        print(f"{ds:8} {sp[:16]:16} {len(g['subj']):8} {g['n']:10} {len(g['seen']):6} {g['units']:7} "
              f"{g['sec'] / 3600:6.2f} {np.median(g['rates']):9.2f}")


if __name__ == "__main__":
    main()
