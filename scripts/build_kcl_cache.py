"""Convert KCL Axion .raw recordings into the shared spike format, one recording per well.

Every well of every .raw file in data/raw/kcl/raw/ (or the files given) becomes
data/processed/spikes/kcl/<subject>/<file>_<well>.npz, labelled from metadata.csv.
Subject = plate + well, e.g. AP2_A1: the same culture is recorded at every time point.
The chLTP files (baseline_/6hrs_) carry no plate number, so their subject is
chLTP<day>_<well>; baseline and 6 h files of the same day share wells.

Afterwards it compares spikes per well with Axion's own counts in the published well
averages (a sanity check on detection, not an exact match: different detectors).
Run build_spike_cache.py afterwards to add the wells to the manifest.

Needs MATLAB + Axion's loader for the file header (see src/data/axion.py).

Usage:
    python scripts/build_kcl_cache.py                       # every .raw in data/raw/kcl/raw/
    python scripts/build_kcl_cache.py data/raw/kcl/raw/AP2_47plusDIV22.raw --force
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.axion import AxionRawFile, well_spike_recording  # noqa: E402
from src.data.spike_format import SpikeRecording  # noqa: E402

RAW = Path("data/raw/kcl/raw")
PART1 = Path("data/raw/kcl/part1")
OUT = Path("data/processed/spikes/kcl")
CELL_LINE_ALIASES = {"KOLF2.1J": "KOLF"}  # README: KOLF2.1J is abbreviated KOLF, but not everywhere


def parse_name(stem: str) -> dict:
    """AP2_47plusDIV22 -> plate AP2, organoid age 47 days at dissociation, 22 days post dissociation."""
    m = re.fullmatch(r"(\w+?)_(\d+)plusDIV(\d+)", stem)
    if not m:
        raise ValueError(f"unexpected KCL file name {stem!r}")
    group, org_days, dpd = m.group(1), int(m.group(2)), int(m.group(3))
    plate = group if group.startswith("AP") else None
    return {"plate": plate, "phase": None if plate else group, "organoid_age_days": org_days, "dpd": dpd}


def load_metadata() -> dict[str, dict]:
    with open(PART1 / "metadata.csv") as fh:
        rows = {r["recording_filename_well"]: r for r in csv.DictReader(fh)}
    for r in rows.values():
        r["cell_line"] = CELL_LINE_ALIASES.get(r["cell_line"], r["cell_line"])
    return rows


def axion_spike_counts() -> dict[str, float]:
    with open(PART1 / "Well_averages_developmenttimecourse_withNAP.csv") as fh:
        return {r["recording_filename_well"]: float(r["Number of Spikes"]) for r in csv.DictReader(fh)
                if r["Number of Spikes"] not in ("", "NA")}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="*", type=Path)
    p.add_argument("--k", type=float, default=6.0, help="Threshold in noise SDs (Axion default 6)")
    p.add_argument("--force", action="store_true", help="Rebuild wells that already exist")
    args = p.parse_args()
    files = args.files or sorted(RAW.glob("*.raw"))
    meta, axion = load_metadata(), axion_spike_counts()

    for path in files:
        info = parse_name(path.stem)
        t0 = time.time()
        f = AxionRawFile(path)
        print(f"{path.name}: {len(f.wells)} wells, {f.fs:.0f} Hz, {f.duration_s:.1f} s, "
              f"plate type 0x{f.layout.plate_type:X} (header {time.time() - t0:.0f} s)")
        ours, theirs = [], []
        for well in f.wells:
            key = f"{path.stem}_{well}"
            subject = f"{info['plate']}_{well}" if info["plate"] else f"chLTP{info['dpd']}_{well}"
            out = OUT / subject / f"{key}.npz"
            if out.exists() and not args.force:
                rec = SpikeRecording.load(out)
            else:
                m = meta.get(key, {})
                labels = {**info, **{k: m.get(k) for k in ("cell_line", "batch", "condition", "treatment_timepoint")}}
                rec = well_spike_recording(f, well, subject, labels, k=args.k)
                rec.save(out)
            if key in axion:
                ours.append(rec.n_spikes)
                theirs.append(axion[key])
        print(f"  {len(f.wells)} wells converted in {time.time() - t0:.0f} s -> {OUT}/")
        if len(ours) > 2:
            ours, theirs = np.array(ours, float), np.array(theirs)
            r = np.corrcoef(np.log1p(ours), np.log1p(theirs))[0, 1]
            print(f"  vs Axion's published spike counts ({len(ours)} wells): correlation of log counts {r:.3f}, "
                  f"median ratio ours/Axion {np.median((ours + 1) / (theirs + 1)):.2f}")


if __name__ == "__main__":
    main()
