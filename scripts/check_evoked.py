"""Are post-stim spikes real? Compare waveforms and cross-channel coincidence vs spontaneous spikes.

Works for any electrode count; plots up to --max-plot channels (most active first).

Usage:
    python scripts/check_evoked.py path/to/file.nwb
"""
import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.nwb_loader import inspect_nwb, load_nwb_recording  # noqa: E402
from src.data.preprocessing import artifact_mask, bandpass, detect_spikes, detect_stim_events  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("path", nargs="?", type=Path)
p.add_argument("--series", default="ES")
p.add_argument("--stim-series", default="ES_STIM")
p.add_argument("--max-plot", type=int, default=6)
args = p.parse_args()

f = args.path or next(Path("data/raw/dandi/001336").rglob("*.nwb"))
info = inspect_nwb(f)
for s in info["electrical_series"]:
    print(f"series {s['name']:10} ch={s['n_channels']:<4} {s['rate_hz']:.0f} Hz  {s['duration_s']:.1f} s")

rec = load_nwb_recording(f, series=args.series, duration_s=None)
stim = load_nwb_recording(f, series=args.stim_series, duration_s=None)
fs = rec.fs
filt = bandpass(rec.traces, fs)
ev = detect_stim_events(stim.traces, fs)
print(f"stim events: {len(ev)} at {[round(float(e), 3) for e in ev]} s")
if not len(ev):
    sys.exit("No stim events found; nothing to compare.")
spikes = detect_spikes(filt, fs, exclude=artifact_mask(filt.shape[1], fs, ev, 10, 50))


def in_post(idx):  # 50-500 ms after any stim
    t = idx / fs
    return np.any([(t >= e + 0.05) & (t < e + 0.5) for e in ev], axis=0)


def spont(idx):  # before first stim, or more than 3 s after any stim
    t = idx / fs
    return (t < ev[0]) | np.all([(t < e) | (t > e + 3) for e in ev], axis=0)


half = int(1.5e-3 * fs)
lag = np.arange(-half, half) / fs * 1e3
spikes = [sp[(sp > half) & (sp < filt.shape[1] - half)] for sp in spikes]


def snip(ch, ix):
    return np.stack([filt[ch, i - half : i + half] for i in ix]) if len(ix) else np.zeros((0, 2 * half))


print("\nper channel: n_post, n_spont, waveform corr(post, spont)")
rows = []
for ch, sp in enumerate(spikes):
    post, spo = sp[in_post(sp)], sp[spont(sp)]
    wp, ws = snip(ch, post), snip(ch, spo)
    r = np.corrcoef(wp.mean(0), ws.mean(0))[0, 1] if len(wp) > 2 and len(ws) > 2 else float("nan")
    rows.append((ch, wp, ws, r))
    print(f"  ch{ch}: {len(post):4d} {len(spo):4d}  r={r:.2f}")


def coincident(a, b, tol=int(0.3e-3 * fs)):
    if not len(a) or not len(b):
        return float("nan")
    j = np.searchsorted(b, a)
    d = np.minimum(np.abs(a - b[np.clip(j, 0, len(b) - 1)]), np.abs(a - b[np.clip(j - 1, 0, len(b) - 1)]))
    return float(np.mean(d <= tol))


# Mean over all channel pairs: artifacts hit every electrode at once (-> near 1), neurons rarely do.
for name, sel in (("post-stim", in_post), ("spontaneous", spont)):
    s = [sp[sel(sp)] for sp in spikes]
    vals = [coincident(s[i], s[j]) for i in range(len(s)) for j in range(len(s)) if i != j]
    vals = [v for v in vals if not np.isnan(v)]
    mean = f"{np.mean(vals):.2f}" if vals else "nan"
    print(f"{name:12} mean cross-channel coincidence (<0.3 ms): {mean}  ({len(vals)} channel pairs)")

# Plot the most active channels.
rows.sort(key=lambda r: -(len(r[1]) + len(r[2])))
rows = rows[: args.max_plot]
fig, ax = plt.subplots(2, len(rows), figsize=(4.5 * len(rows), 7), squeeze=False)
for col, (ch, wp, ws, r) in enumerate(rows):
    for w, a, name in ((wp, ax[0, col], "post-stim 50-500 ms"), (ws, ax[1, col], "spontaneous")):
        for row in w[:200]:
            a.plot(lag, row, color="gray", lw=0.3, alpha=0.4)
        if len(w):
            a.plot(lag, w.mean(0), color="k", lw=2)
        a.set_title(f"ch{ch} {name} (n={len(w)})")
    ax[1, col].set_xlabel("ms")
plt.tight_layout()
out = Path("data/processed") / f"{Path(f).stem}_waveforms.png"
out.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(out, dpi=110)
print("saved", out)
