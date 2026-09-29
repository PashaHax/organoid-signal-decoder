"""Are post-stim spikes real? Compare waveforms and cross-channel coincidence vs spontaneous spikes."""
import sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.nwb_loader import load_nwb_recording
from src.data.preprocessing import artifact_mask, bandpass, detect_spikes, detect_stim_events

f = Path(sys.argv[1]) if len(sys.argv) > 1 else next(Path("data/raw/dandi/001336").rglob("*.nwb"))
rec = load_nwb_recording(f, series="ES", duration_s=None)
stim = load_nwb_recording(f, series="ES_STIM", duration_s=None)
fs = rec.fs
filt = bandpass(rec.traces, fs)
ev = detect_stim_events(stim.traces, fs)
spikes = detect_spikes(filt, fs, exclude=artifact_mask(filt.shape[1], fs, ev, 10, 50))

def in_post(idx):  # 50-500 ms after any stim
    t = idx / fs
    return np.any([(t >= e + 0.05) & (t < e + 0.5) for e in ev], axis=0)

def spont(idx):    # before first stim, or more than 3 s after any stim
    t = idx / fs
    return (t < ev[0]) | np.all([(t < e) | (t > e + 3) for e in ev], axis=0)

half = int(1.5e-3 * fs); lag = np.arange(-half, half) / fs * 1e3
fig, ax = plt.subplots(2, 3, figsize=(14, 7))
print("per channel: n_post, n_spont, waveform corr(post, spont)")
for ch, sp in enumerate(spikes):
    sp = sp[(sp > half) & (sp < filt.shape[1] - half)]
    post, spo = sp[in_post(sp)], sp[spont(sp)]
    snip = lambda ix: np.stack([filt[ch, i - half:i + half] for i in ix]) if len(ix) else np.zeros((0, 2 * half))
    wp, ws = snip(post), snip(spo)
    for w, a, name in ((wp, ax[0, ch], "post-stim 50-500 ms"), (ws, ax[1, ch], "spontaneous")):
        for row in w[:200]:
            a.plot(lag, row, color="gray", lw=0.3, alpha=0.4)
        if len(w):
            a.plot(lag, w.mean(0), color="k", lw=2)
        a.set_title(f"ch{ch} {name} (n={len(w)})")
    r = np.corrcoef(wp.mean(0), ws.mean(0))[0, 1] if len(wp) > 2 and len(ws) > 2 else float("nan")
    print(f"  ch{ch}: {len(post):4d} {len(spo):4d}  r={r:.2f}")

def coincident(a, b, tol=int(0.3e-3 * fs)):
    if not len(a) or not len(b): return float("nan")
    j = np.searchsorted(b, a)
    d = np.minimum(np.abs(a - b[np.clip(j, 0, len(b) - 1)]), np.abs(a - b[np.clip(j - 1, 0, len(b) - 1)]))
    return float(np.mean(d <= tol))
for name, sel in (("post-stim", in_post), ("spontaneous", spont)):
    s = [sp[sel(sp)] for sp in spikes]
    print(f"{name:12} fraction of ch0 spikes coincident (<0.3 ms) with ch1/ch2: "
          f"{coincident(s[0], s[1]):.2f} / {coincident(s[0], s[2]):.2f}")
for a in ax[1]: a.set_xlabel("ms")
plt.tight_layout(); out = Path("data/processed/001336_waveforms.png"); plt.savefig(out, dpi=110); print("saved", out)
