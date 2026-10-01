"""Stream a DANDI dandiset into the spike cache: download each NWB file, convert it, delete it.

For datasets too large to keep (DANDI:001872 is 261 GB of raw voltage). Each file becomes
data/processed/spikes/<id>/<subject>/<file>.npz; files already converted are skipped, so an
interrupted run continues where it stopped. Only one raw file is on disk at a time. Pure
Python (no MATLAB), so it runs on any machine with the venv.

Usage:
    python scripts/stream_dandi.py 001872
    python scripts/stream_dandi.py 001872 --match sub-sample-well00 --limit 4
    python scripts/stream_dandi.py 001872 --keep-raw
Run build_spike_cache.py afterwards to list the new recordings in the manifest.
"""

from __future__ import annotations

import argparse
import sys
import time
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
    args = p.parse_args()

    with DandiAPIClient() as client:
        ds = client.get_dandiset(args.dandiset_id, args.version)
        assets = sorted((a for a in ds.get_assets() if a.path.endswith(".nwb")
                         and (args.match is None or args.match in a.path)), key=lambda a: a.path)
        todo = []
        for a in assets:
            dest = RAW / args.dandiset_id / a.path
            dataset, subject = _ids_from_path(dest)
            out = OUT / dataset / subject / f"{dest.stem}.npz"
            if not out.exists():
                todo.append((a, dest, out))
        todo = todo[: args.limit]
        print(f"DANDI:{args.dandiset_id} v{ds.version_id}: {len(assets)} files, {len(assets) - len(todo)} "
              f"already converted, {len(todo)} to do ({sum(a.size for a, _, _ in todo) / 1e9:.0f} GB)", flush=True)

        failed = []
        for i, (a, dest, out) in enumerate(todo, 1):
            t0 = time.time()
            try:
                if not (dest.exists() and dest.stat().st_size == a.size):
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    a.download(dest)
                if dest.stat().st_size != a.size:
                    raise OSError(f"size {dest.stat().st_size} != {a.size}")
                t1 = time.time()
                rec = spike_recording_from_nwb(dest)
                rec.save(out)
                print(f"[{i}/{len(todo)}] {a.path}: {rec.n_units} units, {rec.n_spikes} spikes, age {rec.meta.age}, "
                      f"download {t1 - t0:.0f} s, convert {time.time() - t1:.0f} s", flush=True)
            except Exception as e:  # keep going; unconverted files are retried next run
                failed.append(a.path)
                print(f"[{i}/{len(todo)}] ERROR {a.path}: {type(e).__name__}: {e}", flush=True)
            finally:
                if not args.keep_raw and dest.exists():
                    dest.unlink()
        print(f"done: {len(todo) - len(failed)} converted, {len(failed)} failed {failed}", flush=True)


if __name__ == "__main__":
    main()
