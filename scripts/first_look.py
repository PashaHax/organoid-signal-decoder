"""Quick-look report for one NWB recording: units, stim events, spike rates, and a plot.

Usage:
    python scripts/first_look.py                      # first .nwb under data/raw/dandi/
    python scripts/first_look.py path/to/file.nwb
    python scripts/first_look.py path/to/file.nwb --post-ms 100

Saves data/processed/<file>_first_look.png and opens nothing by itself
(on macOS run `open <png>` to view it).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.nwb_loader import inspect_nwb, load_nwb_recording  # noqa: E402
from src.data.preprocessing import artifact_mask, bandpass, detect_spikes, detect_stim_events  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("path", nargs="?", type=Path)
    p.add_argument("--series", default=None, help="Voltage series name (default: first one)")
    p.add_argument("--stim-series", default="ES_STIM", help="Stimulus waveform series, if present")
    p.add_argument("--pre-ms", type=float, default=10.0, help="Blank this long before each stim event (filtfilt smears artifacts backwards)")
    p.add_argument("--post-ms", type=float, default=50.0, help="Blank this long after each stim event")
    p.add_argument("--zoom-s", type=float, default=2.0, help="Width of the zoomed view after the first event")
    args = p.parse_args()

    path = args.path or next(Path("data/raw/dandi").rglob("*.nwb"))
    info = inspect_nwb(path)
    series_names = [s["name"] for s in info["electrical_series"]]
    print(f"file: {info['file']}")
    for s in info["electrical_series"]:
        print(f"  series {s['name']:10} ch={s['n_channels']:<5} {s['rate_hz']:.0f} Hz  {s['duration_s']:.1f} s  "
              f"unit={s['unit']!r} conversion={s['conversion']} offset={s['offset']} dtype={s['dtype']}")

    voltage_name = args.series or next(n for n in series_names if n != args.stim_series)
    rec = load_nwb_recording(path, series=voltage_name, duration_s=None)
    filt = bandpass(rec.traces, rec.fs)

    events = np.empty(0)
    if args.stim_series in series_names:
        stim = load_nwb_recording(path, series=args.stim_series, duration_s=None)
        events = detect_stim_events(stim.traces, stim.fs)
    print(f"\nstim events: {len(events)} at {[round(float(e), 3) for e in events]} s")

    mask = artifact_mask(filt.shape[1], rec.fs, events, args.pre_ms, args.post_ms)
    raw_spikes = detect_spikes(filt, rec.fs)
    clean_spikes = detect_spikes(filt, rec.fs, exclude=mask)

    dur = rec.duration_s
    print(f"voltage unit after loading: {rec.unit}")
    print(f"typical noise (median |filtered|/0.6745) per ch: "
          f"{[round(float(x), 2) for x in np.median(np.abs(filt[:, ~mask]), axis=1) / 0.6745]} {rec.unit}")
    print(f"spikes/s without blanking: {[round(len(s) / dur, 2) for s in raw_spikes]}")
    print(f"spikes/s with blanking:    {[round(len(s) / dur, 2) for s in clean_spikes]}")
    if len(events):
        t0 = events[0]
        pre = [round(float(np.sum(s / rec.fs < t0) / t0), 2) for s in clean_spikes]
        post = [round(float(np.sum(s / rec.fs >= t0) / (dur - t0)), 2) for s in clean_spikes]
        print(f"rate before first stim:    {pre}")
        print(f"rate after first stim:     {post}")

    t = np.arange(filt.shape[1]) / rec.fs
    fig, ax = plt.subplots(3, 1, figsize=(14, 9))
    for i in range(rec.n_channels):
        ax[0].plot(t, rec.traces[i], lw=0.3, label=f"ch{i}")
        ax[1].plot(t, filt[i], lw=0.3)
        sp = clean_spikes[i]
        ax[1].plot(sp / rec.fs, filt[i][sp], "k.", ms=3)
    for e in events:
        for a in ax[:2]:
            a.axvspan(e - args.pre_ms / 1000, e + args.post_ms / 1000, color="red", alpha=0.2)
    ax[0].set_title(f"Raw {voltage_name} ({rec.unit})")
    ax[0].legend(loc="upper right")
    ax[1].set_title("Bandpass 300-3000 Hz, spikes after artifact blanking (red = blanked)")
    # Clip the y-axis to the non-artifact range so real activity is visible.
    lim = np.percentile(np.abs(filt[:, ~mask]), 99.9) * 3
    ax[1].set_ylim(-lim, lim)

    if len(events):
        z0, z1 = events[0] - 0.2, events[0] + args.zoom_s
        sel = (t >= z0) & (t <= z1)
        for i in range(rec.n_channels):
            ax[2].plot(t[sel], filt[i][sel], lw=0.5)
            sp = clean_spikes[i][(clean_spikes[i] / rec.fs >= z0) & (clean_spikes[i] / rec.fs <= z1)]
            ax[2].plot(sp / rec.fs, filt[i][sp], "k.", ms=4)
        ax[2].axvspan(events[0] - args.pre_ms / 1000, events[0] + args.post_ms / 1000, color="red", alpha=0.2)
        ax[2].set_ylim(-lim, lim)
        ax[2].set_title(f"Zoom: first stim event at {events[0]:.3f} s")
    else:
        ax[2].set_visible(False)
    ax[-1].set_xlabel("Time (s)")
    plt.tight_layout()

    out = Path("data/processed") / f"{Path(info['file']).stem}_first_look.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=120)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
