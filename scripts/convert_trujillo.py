"""Convert Trujillo et al. 2019 (Zenodo 10.5281/zenodo.4751759) spike times to the project's spike format.

Plan: docs/experiments.md, "New-lab age test: Trujillo et al. 2019" (2026-11-23). Each `LFP_Sp_YYMMDD.mat`
holds one recording date of a 12-well Axion plate: `spikes[well, channel]` = multi-unit spike times as sample
numbers at 12.5 kHz (authors' detection, 5.5 SD), `t_s` = the sample timestamps. The Zenodo files are MATLAB v7.3
(HDF5, read with h5py; cells stored as [channel, well]) although the authors' notes load them with scipy; both
formats are read. Recordings are 240-301 s. Wells 1-4 are empty (authors), so
wells 5-12 are converted. The LFP is not read.

Recordings are written under neutral ids (`rec<hash>_wellNN`, no date) and the dates and ages go to a separate file
(`data/processed/trujillo_ages.csv`) that only step 2 of `src/training/new_lab.py` reads. Positions assume the 64
channels are stored in grid order on an 8 x 8 array at 200 um pitch (Axion 12-well plates).

    python scripts/convert_trujillo.py --raw D:/organoid-data/trujillo2019 [--delete-raw]

--delete-raw removes each .mat once all its wells are written (the spikes are ~1% of the file; the .mat files can be
downloaded again from Zenodo).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import re
import sys
import time
from pathlib import Path

import h5py
import numpy as np
from scipy import io

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.spike_format import RecordingMeta, SpikeRecording

FS = 12_500.0
WELLS = range(4, 12)  # 0-indexed wells 5-12; wells 1-4 are empty
GRID, PITCH_UM = 8, 200.0
THRESHOLD_K = 5.5
FIRST_DATE = dt.date(2016, 7, 31)
OUT = Path("data/processed/spikes_trujillo")
AGES = Path("data/processed/trujillo_ages.csv")


def recording_id(date: dt.date) -> str:
    return "rec" + hashlib.sha1(date.isoformat().encode()).hexdigest()[:8]


def grid_positions(n: int = GRID * GRID) -> np.ndarray:
    """Channel k at row k // 8, column k % 8 (the same sub-grids if the order is column-major instead)."""
    k = np.arange(n)
    return np.stack([(k % GRID) * PITCH_UM, (k // GRID) * PITCH_UM], 1).astype(np.float32)


def spike_seconds(samples, t_s: np.ndarray) -> np.ndarray:
    """Sample numbers (MATLAB, 1-based) -> seconds via the file's own timestamps."""
    s = np.atleast_1d(np.asarray(samples, dtype=np.int64))
    if s.size == 0:
        return np.empty(0)
    return t_s[np.clip(s - 1, 0, len(t_s) - 1)] - t_s[0]


def read_mat(path: Path) -> tuple[list[list[np.ndarray]], np.ndarray]:
    """(spikes[well][channel] as sample numbers, t_s) from a v7.3 (HDF5) or older .mat file. The LFP isn't read."""
    if h5py.is_hdf5(path):
        with h5py.File(path, "r") as f:
            cells, t_s = f["spikes"], np.asarray(f["t_s"], dtype=np.float64).ravel()  # cells: (channel, well)
            def cell(ch, w):
                d = f[cells[ch, w]]
                return np.empty(0) if d.attrs.get("MATLAB_empty", 0) else np.asarray(d, dtype=np.float64).ravel()
            return [[cell(ch, w) for ch in range(cells.shape[0])] for w in range(cells.shape[1])], t_s
    m = io.loadmat(path, variable_names=["spikes", "t_s"], squeeze_me=True)
    sp = m["spikes"]  # (well, channel)
    return [[np.atleast_1d(np.asarray(sp[w, ch], dtype=np.float64)) for ch in range(sp.shape[1])]
            for w in range(sp.shape[0])], np.asarray(m["t_s"], dtype=np.float64).ravel()


def convert_file(path: Path, out_dir: Path) -> list[dict]:
    date = dt.datetime.strptime(re.search(r"LFP_Sp_(\d{6})", path.name).group(1), "%y%m%d").date()
    spikes_by_well, t_s = read_mat(path)
    duration = len(t_s) / FS
    rid, rows = recording_id(date), []
    for w in WELLS:
        subject, session = f"trujillo_well{w + 1:02d}", f"{rid}_well{w + 1:02d}"
        spikes = [spike_seconds(spikes_by_well[w][ch], t_s) for ch in range(GRID * GRID)]
        rec = SpikeRecording(spikes, duration, RecordingMeta(
            "trujillo2019", subject, session, species="Homo sapiens", source_kind="threshold_detected",
            source_file=None, fs_original=FS, extra={"threshold_k": THRESHOLD_K}), grid_positions())
        rec.save(out_dir / subject / f"{session}.npz")
        rows.append({"session": session, "subject": subject, "date": date.isoformat(),
                     "day": (date - FIRST_DATE).days, "duration_s": round(duration, 3)})
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, required=True, help="Folder with the verified LFP_Sp_YYMMDD.mat files")
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--ages", type=Path, default=AGES)
    p.add_argument("--delete-raw", action="store_true")
    args = p.parse_args()
    files = sorted(f for f in args.raw.glob("LFP_Sp_*.mat") if "Drugs" not in f.name and Path(f"{f}.ok").exists())
    done = {}
    if args.ages.exists():
        with open(args.ages) as fh:
            done = {r["session"]: r for r in csv.DictReader(fh)}
    for k, f in enumerate(files, 1):
        t0 = time.time()
        date = dt.datetime.strptime(f.name[7:13], "%y%m%d").date()
        if all(f"{recording_id(date)}_well{w + 1:02d}" in done for w in WELLS):
            print(f"[{k}/{len(files)}] {f.name}: already converted")
        else:
            for r in convert_file(f, args.out):
                done[r["session"]] = r
            with open(args.ages, "w", newline="") as fh:  # written after every file, so a stop loses nothing
                wr = csv.DictWriter(fh, fieldnames=["session", "subject", "date", "day", "duration_s"])
                wr.writeheader()
                wr.writerows(sorted(done.values(), key=lambda r: (r["subject"], int(r["day"]))))
            print(f"[{k}/{len(files)}] {f.name}: 8 wells ({time.time() - t0:.0f} s)", flush=True)
        if args.delete_raw:
            f.unlink()
            Path(f"{f}.ok").unlink(missing_ok=True)
    print(f"{len(done)} recordings in {args.out}; dates and ages in {args.ages} (read only by step 2)")


if __name__ == "__main__":
    main()
