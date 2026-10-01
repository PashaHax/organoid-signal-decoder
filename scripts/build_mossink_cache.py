"""Convert the Mossink et al. 2021 spike trains into the shared format, one recording per well.

Download "Peak trains.zip" from https://data.mendeley.com/datasets/bvt5swtc5h/1 and unzip it into
data/raw/mossink/. Writes data/processed/spikes/mossink2021/<subject>/<subject>.npz; run
build_spike_cache.py afterwards to add them to the manifest.

Usage:
    python scripts/build_mossink_cache.py
"""

from __future__ import annotations

import collections
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.mossink import RAW, well_recording  # noqa: E402

OUT = Path("data/processed/spikes/mossink2021")


def main() -> None:
    wells = sorted(d for d in RAW.glob("*/*_Well*") if d.is_dir())
    if not wells:
        sys.exit(f"no wells under {RAW} (download and unzip 'Peak trains.zip' first)")
    rates = collections.defaultdict(list)
    for w in wells:
        rec = well_recording(w)
        rec.save(OUT / rec.meta.subject / f"{rec.meta.session}.npz")
        rates[rec.meta.extra["condition"]].append(np.median(rec.firing_rates()))
    print(f"{len(wells)} wells -> {OUT}/")
    for cond, r in sorted(rates.items()):
        print(f"  {cond:10} {len(r):4d} wells, median electrode rate {np.median(r):.2f} Hz")


if __name__ == "__main__":
    main()
