"""Convert KCL Axion .raw recordings into the shared spike format, one recording per well.

Every well of every .raw file becomes data/processed/spikes/kcl/<subject>/<file>_<well>.npz,
labelled from metadata.csv. Subject = plate + well, e.g. AP2_A1: the same culture is
recorded at every time point. The chLTP files (baseline_/6hrs_) carry no plate number, so
their subject is chLTP<day>_<well>; baseline and 6 h files of the same day share wells.

Each converted file gets a summary in data/processed/kcl/converted/<file>.json, including
how spikes per well compare with Axion's own counts in the published well averages (a
sanity check on detection, not an exact match: different detectors). Files with a
summary are skipped next time, so an interrupted --figshare run picks up where it stopped.

--figshare streams the whole dataset (~138 GB) without keeping it: download a file,
check its MD5, convert, delete, while the next file downloads in the background. Peak
disk use is two raw files (~6 GB).

Needs MATLAB + Axion's loader for the file header (see src/data/axion.py).
Run build_spike_cache.py afterwards to add the wells to the manifest.

Usage:
    python scripts/build_kcl_cache.py                       # every .raw in data/raw/kcl/raw/
    python scripts/build_kcl_cache.py data/raw/kcl/raw/AP2_47plusDIV22.raw --force
    python scripts/build_kcl_cache.py --figshare            # all 48 files, download -> convert -> delete
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import ssl
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import certifi
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.axion import AxionRawFile, well_spike_recording  # noqa: E402
from src.data.spike_format import SpikeRecording  # noqa: E402

RAW = Path("data/raw/kcl/raw")
PART1 = Path("data/raw/kcl/part1")
OUT = Path("data/processed/spikes/kcl")
DONE = Path("data/processed/kcl/converted")
FIGSHARE_RAW_PARTS = (28669838, 30383891, 30393461)  # parts 2-4; part 1 is metadata
CELL_LINE_ALIASES = {"KOLF2.1J": "KOLF"}  # README: KOLF2.1J is abbreviated KOLF, but not everywhere
# python.org's macOS Python ships without root certificates; use certifi's bundle.
SSL = ssl.create_default_context(cafile=certifi.where())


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


def convert(path: Path, meta: dict, axion: dict, k: float, force: bool) -> dict:
    info = parse_name(path.stem)
    t0 = time.time()
    f = AxionRawFile(path)
    ours, theirs, n_spikes = [], [], 0
    for well in f.wells:
        key = f"{path.stem}_{well}"
        subject = f"{info['plate']}_{well}" if info["plate"] else f"chLTP{info['dpd']}_{well}"
        out = OUT / subject / f"{key}.npz"
        if out.exists() and not force:
            rec = SpikeRecording.load(out)
        else:
            m = meta.get(key, {})
            labels = {**info, **{c: m.get(c) for c in ("cell_line", "batch", "condition", "treatment_timepoint")}}
            rec = well_spike_recording(f, well, subject, labels, k=k)
            rec.save(out)
        n_spikes += rec.n_spikes
        if key in axion:
            ours.append(rec.n_spikes)
            theirs.append(axion[key])
    summary = {"file": path.name, "wells": len(f.wells), "duration_s": round(f.duration_s, 2),
               "fs": f.fs, "plate_type": f.layout.plate_type, "spikes": n_spikes, "k": k,
               "seconds": round(time.time() - t0, 1), "axion_wells": len(ours)}
    if len(ours) > 2:
        o, t = np.array(ours, float), np.array(theirs)
        summary["axion_log_count_r"] = round(float(np.corrcoef(np.log1p(o), np.log1p(t))[0, 1]), 3)
        summary["axion_median_ratio"] = round(float(np.median((o + 1) / (t + 1))), 2)
    DONE.mkdir(parents=True, exist_ok=True)
    (DONE / f"{path.stem}.json").write_text(json.dumps(summary, indent=1))
    return summary


def report(s: dict, i: int, n: int) -> None:
    vs = (f", vs Axion r={s['axion_log_count_r']} ratio {s['axion_median_ratio']}"
          if "axion_log_count_r" in s else "")
    print(f"[{i}/{n}] {s['file']}: {s['wells']} wells, {s['spikes']} spikes, {s['seconds']:.0f} s{vs}", flush=True)


def figshare_files() -> list[dict]:
    files = []
    for article in FIGSHARE_RAW_PARTS:
        with urllib.request.urlopen(f"https://api.figshare.com/v2/articles/{article}", timeout=60, context=SSL) as r:
            files += [f for f in json.load(r)["files"] if f["name"].endswith(".raw")]
    return sorted(files, key=lambda f: f["name"])


def download(f: dict, attempts: int = 3) -> Path:
    """Download one figshare file into RAW, checking size and MD5.

    A cut connection (e.g. the laptop sleeping) leaves a .part file; the next attempt
    resumes it with an HTTP Range request instead of starting over. Gives up after
    `attempts` tries in a row that add no bytes, or when the finished file fails its MD5.
    """
    dest = RAW / f["name"]
    if dest.exists() and dest.stat().st_size == f["size"]:
        return dest
    RAW.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    stalled = 0
    while stalled < attempts:
        have = tmp.stat().st_size if tmp.exists() else 0
        if have > f["size"]:
            tmp.unlink()
            have = 0
        try:
            if have < f["size"]:
                req = urllib.request.Request(f["download_url"], headers={"Range": f"bytes={have}-"} if have else {})
                with urllib.request.urlopen(req, timeout=120, context=SSL) as r:
                    if have and r.status != 206:  # server ignored the range: start over
                        have = 0
                    with open(tmp, "ab" if have else "wb") as out:
                        while chunk := r.read(1 << 22):
                            out.write(chunk)
        except OSError as e:
            print(f"  {f['name']}: connection lost at {tmp.stat().st_size if tmp.exists() else 0:,} "
                  f"of {f['size']:,} bytes: {e}", flush=True)
        size = tmp.stat().st_size if tmp.exists() else 0
        if size == f["size"]:
            h = hashlib.md5()
            with open(tmp, "rb") as fh:
                while chunk := fh.read(1 << 24):
                    h.update(chunk)
            if h.hexdigest() == f["computed_md5"]:
                return tmp.rename(dest)
            print(f"  {f['name']}: complete but MD5 mismatch, starting over", flush=True)
            tmp.unlink()
            size = 0
        stalled = 0 if size > have else stalled + 1
        if size < f["size"]:
            print(f"  {f['name']}: have {size:,} of {f['size']:,} bytes, resuming "
                  f"(no-progress tries {stalled}/{attempts})", flush=True)
        time.sleep(10 * (stalled + 1))
    raise RuntimeError(f"could not download {f['name']}")


def run_figshare(meta: dict, axion: dict, k: float, keep_raw: bool) -> None:
    files = figshare_files()
    todo = [f for f in files if not (DONE / f"{Path(f['name']).stem}.json").exists()]
    print(f"{len(files)} raw files on figshare ({sum(f['size'] for f in files) / 1e9:.0f} GB), "
          f"{len(files) - len(todo)} already converted, {len(todo)} to go "
          f"({sum(f['size'] for f in todo) / 1e9:.0f} GB)", flush=True)
    failed = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        nxt = pool.submit(download, todo[0]) if todo else None
        for i, f in enumerate(todo, 1):
            try:
                path = nxt.result()
            except RuntimeError as e:
                failed.append(f["name"])
                print(f"[{i}/{len(todo)}] SKIPPED {e}", flush=True)
                path = None
            nxt = pool.submit(download, todo[i]) if i < len(todo) else None  # fetch next while converting
            if path is None:
                continue
            try:
                report(convert(path, meta, axion, k, force=False), i, len(todo))
            except Exception as e:  # keep going; the file stays unconverted and is retried next run
                failed.append(f["name"])
                print(f"[{i}/{len(todo)}] ERROR converting {f['name']}: {type(e).__name__}: {e}", flush=True)
            if not keep_raw:
                path.unlink()
    print(f"done: {len(todo) - len(failed)} converted, {len(failed)} failed {failed}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="*", type=Path)
    p.add_argument("--k", type=float, default=6.0, help="Threshold in noise SDs (Axion default 6)")
    p.add_argument("--force", action="store_true", help="Rebuild wells that already exist")
    p.add_argument("--figshare", action="store_true", help="Stream every raw file from figshare")
    p.add_argument("--keep-raw", action="store_true", help="With --figshare: don't delete raw files")
    args = p.parse_args()
    meta, axion = load_metadata(), axion_spike_counts()
    if args.figshare:
        run_figshare(meta, axion, args.k, args.keep_raw)
        return
    files = args.files or sorted(RAW.glob("*.raw"))
    for i, path in enumerate(files, 1):
        report(convert(path, meta, axion, args.k, args.force), i, len(files))


if __name__ == "__main__":
    main()
