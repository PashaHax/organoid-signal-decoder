"""Cut event-locked windows (evoked vs matched spontaneous) from the spike cache.

Reads data/processed/spikes/manifest.csv (run build_spike_cache.py first), takes every
recording with stimulation events, and writes one .npz per recording to
data/processed/windows/<dataset>/<subject>/<session>.npz plus a manifest.csv.

Held-out subjects are refused even if they are in the spike cache.

Usage:
    python scripts/build_event_windows.py                  # 001336, defaults
    python scripts/build_event_windows.py --n-matched 10 --bin-ms 5
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.build_spike_cache import HELD_OUT  # noqa: E402
from src.data.spike_format import SpikeRecording  # noqa: E402
from src.data.windows import EVOKED, SPONTANEOUS, event_locked_windows  # noqa: E402

SPIKES = Path("data/processed/spikes")
OUT = Path("data/processed/windows")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", action="append", help="Only these dataset IDs (repeatable; default 001336)")
    p.add_argument("--start-ms", type=float, default=50.0)
    p.add_argument("--stop-ms", type=float, default=500.0)
    p.add_argument("--bin-ms", type=float, default=10.0)
    p.add_argument("--n-matched", type=int, default=5, help="Spontaneous windows per pulse")
    p.add_argument("--exclude-pre-s", type=float, default=1.0)
    p.add_argument("--exclude-post-s", type=float, default=3.0)
    args = p.parse_args()
    datasets = args.dataset or ["001336"]

    with open(SPIKES / "manifest.csv") as fh:
        todo = [r for r in csv.DictReader(fh) if r["dataset"] in datasets and int(r["n_stim_events"]) > 0]

    rows = []
    for r in todo:
        if (r["dataset"], r["subject"]) in HELD_OUT:
            sys.exit(f"refusing held-out recording {r['path']}")
        win = event_locked_windows(
            SpikeRecording.load(r["path"]), start_ms=args.start_ms, stop_ms=args.stop_ms, bin_ms=args.bin_ms,
            n_matched=args.n_matched, exclude_pre_s=args.exclude_pre_s, exclude_post_s=args.exclude_post_s,
        )
        out = win.save(OUT / win.dataset / win.subject / f"{win.session}.npz")
        pop = win.counts.sum(axis=(1, 2))  # spikes per window, all units
        ev, sp = win.label == EVOKED, win.label == SPONTANEOUS
        rows.append({
            "dataset": win.dataset,
            "subject": win.subject,
            "session": win.session,
            "n_units": win.n_units,
            "n_events": int(r["n_stim_events"]),
            "n_skipped": len(win.params["skipped_events"]),
            "n_evoked": int(ev.sum()),
            "n_evoked_silent": int((pop[ev] == 0).sum()),  # pulses with no response on any unit
            "n_spontaneous": int(sp.sum()),
            "n_bins": win.counts.shape[2],
            "mean_spikes_evoked": round(float(pop[ev].mean()), 2) if ev.any() else float("nan"),
            "mean_spikes_spontaneous": round(float(pop[sp].mean()), 2) if sp.any() else float("nan"),
            "path": str(out),
        })

    if not rows:
        print(f"no recordings with stimulation events in {datasets}")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    width = max(len(r["session"]) for r in rows)
    print(f"{'session':{width}} {'units':>5} {'pulses':>6} {'skipped':>7} {'evoked':>6} {'silent':>6} {'spont':>6} "
          f"{'spikes/win evoked':>17} {'spont':>6}")
    for r in rows:
        print(f"{r['session']:{width}} {r['n_units']:5} {r['n_events']:6} {r['n_skipped']:7} {r['n_evoked']:6} "
              f"{r['n_evoked_silent']:6} {r['n_spontaneous']:6} {r['mean_spikes_evoked']:17} "
              f"{r['mean_spikes_spontaneous']:6}")
    print(f"\nManifest: {OUT / 'manifest.csv'}")


if __name__ == "__main__":
    main()
