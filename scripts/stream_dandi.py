"""Stream a DANDI dandiset into the spike cache: download each NWB file, convert it, delete it.

For datasets too large to keep (DANDI:001872 is 261 GB of raw voltage). Each file becomes
data/processed/spikes/<id>/<subject>/<file>.npz; files already converted are skipped, so an
interrupted run continues where it stopped. The next file downloads while the current one
converts, so at most two raw files are on disk at a time. Pure Python (no MATLAB), so it
runs on any machine with the venv.

Usage:
    python scripts/stream_dandi.py 001872
    python scripts/stream_dandi.py 001872 --match sub-sample-well00 --limit 4
    python scripts/stream_dandi.py 001872 --keep-raw
    python scripts/stream_dandi.py 001872 --threshold-k 6 --out data/processed/spikes_k6   # KCL's 6 SD threshold
Run build_spike_cache.py afterwards to list the new recordings in the manifest.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dandi.dandiapi import DandiAPIClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.spike_format import _ids_from_path, spike_recording_from_nwb  # noqa: E402

RAW = Path("data/raw/dandi")
OUT = Path("data/processed/spikes")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("dandiset_id")
    p.add_argument("--version", default=None, help="Default: latest published, else draft")
    p.add_argument("--match", default=None, help="Only files whose path contains this")
    p.add_argument("--limit", type=int, default=None, help="Stop after this many files")
    p.add_argument("--keep-raw", action="store_true")
    p.add_argument("--threshold-k", type=float, default=None,
                   help="Spike threshold in noise SDs for raw voltage (converter default 5; KCL/Axion use 6)")
    p.add_argument("--out", type=Path, default=OUT, help="Spike cache root; use a separate one for a different threshold")
    args = p.parse_args()
    convert_kw = {} if args.threshold_k is None else {"k": args.threshold_k}

    with DandiAPIClient() as client:
        ds = client.get_dandiset(args.dandiset_id, args.version)
        assets = sorted((a for a in ds.get_assets() if a.path.endswith(".nwb")
                         and (args.match is None or args.match in a.path)), key=lambda a: a.path)
        todo = []
        for a in assets:
            dest = RAW / args.dandiset_id / a.path
            dataset, subject = _ids_from_path(dest)
            out = args.out / dataset / subject / f"{dest.stem}.npz"
            if not out.exists():
                todo.append((a, dest, out))
        todo = todo[: args.limit]
        print(f"DANDI:{args.dandiset_id} v{ds.version_id}: {len(assets)} files, {len(assets) - len(todo)} "
              f"already converted, {len(todo)} to do ({sum(a.size for a, _, _ in todo) / 1e9:.0f} GB)", flush=True)

        def fetch(item, attempts: int = 4):
            """Download with retries (30 s, 60 s, 120 s waits) to ride out short network drops."""
            a, dest, _ = item
            for attempt in range(1, attempts + 1):
                try:
                    if not (dest.exists() and dest.stat().st_size == a.size):
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        a.download(dest)
                    if dest.stat().st_size != a.size:
                        raise OSError(f"size {dest.stat().st_size} != {a.size}")
                    return time.time()
                except Exception as e:
                    if attempt == attempts:
                        raise
                    print(f"  {a.path}: download failed ({type(e).__name__}), retry {attempt}/{attempts - 1} "
                          f"in {30 * 2 ** (attempt - 1)} s", flush=True)
                    dest.unlink(missing_ok=True)
                    time.sleep(30 * 2 ** (attempt - 1))

        failed, streak, converted = [], 0, 0
        with ThreadPoolExecutor(max_workers=1) as pool:  # download the next file while converting this one
            nxt = pool.submit(fetch, todo[0]) if todo else None
            for i, (a, dest, out) in enumerate(todo, 1):
                t0 = time.time()
                try:
                    nxt.result()
                    t1 = time.time()
                    nxt = pool.submit(fetch, todo[i]) if i < len(todo) else None
                    rec = spike_recording_from_nwb(dest, **convert_kw)
                    rec.save(out)
                    print(f"[{i}/{len(todo)}] {a.path}: {rec.n_units} units, {rec.n_spikes} spikes, age {rec.meta.age}, "
                          f"waited {t1 - t0:.0f} s for download, convert {time.time() - t1:.0f} s", flush=True)
                    streak, converted = 0, converted + 1
                except Exception as e:  # keep going; unconverted files are retried next run
                    failed.append(a.path)
                    streak += 1
                    print(f"[{i}/{len(todo)}] ERROR {a.path}: {type(e).__name__}: {e}", flush=True)
                    if streak >= 3:  # e.g. the laptop left the network: stop rather than fail every file
                        print("3 files in a row failed even after retries; stopping. Rerun later to continue.", flush=True)
                        if nxt is not None:
                            nxt.cancel()
                        break
                    if nxt is None and i < len(todo) or (nxt is not None and nxt.done() and nxt.exception()):
                        nxt = pool.submit(fetch, todo[i]) if i < len(todo) else None
                finally:
                    if not args.keep_raw and dest.exists():
                        dest.unlink()
        print(f"done: {converted} converted, {len(failed)} failed {failed}, {len(todo) - converted - len(failed)} not tried", flush=True)


if __name__ == "__main__":
    main()
