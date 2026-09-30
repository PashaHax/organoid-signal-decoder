"""Event-locked windows: evoked 50-500 ms after each pulse vs matched spontaneous baseline."""

import numpy as np
import pytest

from src.data.spike_format import RecordingMeta, SpikeRecording
from src.data.windows import EVOKED, SPONTANEOUS, EventWindows, event_locked_windows

STIM = np.array([30.0, 60.0])


def stim_rec(duration=100.0, stim=STIM, n_units=4):
    """Sparse 1 Hz background; unit 0 fires 10 extra spikes 100-200 ms after every pulse."""
    rng = np.random.default_rng(0)
    spikes = [np.sort(rng.uniform(0, duration, int(duration))) for _ in range(n_units)]
    spikes[0] = np.concatenate([spikes[0], *[t + np.linspace(0.1, 0.2, 10) for t in stim]])
    return SpikeRecording(spike_times=spikes, duration_s=duration, stim_times_s=stim,
                          meta=RecordingMeta("001336", "sub-BO9", "s1"))


def test_shapes_labels_and_evoked_timing():
    win = event_locked_windows(stim_rec(), n_matched=5)
    assert win.counts.shape == (12, 4, 45)  # 2 pulses x (1 evoked + 5 matched), 450 ms / 10 ms
    assert (win.label == EVOKED).sum() == 2 and (win.label == SPONTANEOUS).sum() == 10
    assert np.allclose(win.t_start_s[win.label == EVOKED], STIM + 0.05)
    assert win.subject == "sub-BO9" and win.dataset == "001336"
    for i in (0, 1):  # the injected response shows up in unit 0's evoked window
        assert win.counts[(win.label == EVOKED) & (win.event_index == i)][0, 0].sum() >= 10


def test_spontaneous_windows_avoid_stim_and_each_other():
    win = event_locked_windows(stim_rec(), n_matched=5, exclude_pre_s=1.0, exclude_post_s=3.0)
    spont = np.sort(win.t_start_s[win.label == SPONTANEOUS])
    assert np.all(np.diff(spont) >= 0.45 - 1e-9)  # no overlaps
    for t in STIM:  # nothing from 1 s before to 3 s after any pulse
        assert not np.any((spont + 0.45 > t - 1.0) & (spont < t + 3.0))


def test_matched_windows_are_the_nearest_baseline_before_each_pulse():
    win = event_locked_windows(stim_rec(), n_matched=5)
    for i, t in enumerate(STIM):
        s = win.t_start_s[(win.label == SPONTANEOUS) & (win.event_index == i)]
        assert np.all(s + 0.45 <= t - 1.0)  # all from before the pulse
        assert s.max() + 0.45 > t - 1.0 - 0.45  # and the closest one is right up against the exclusion zone


def test_falls_back_to_after_the_pulse_when_baseline_runs_out():
    rec = stim_rec(duration=40.0, stim=np.array([1.5]))  # only 0.5 s of baseline
    win = event_locked_windows(rec, n_matched=3)
    s = win.t_start_s[win.label == SPONTANEOUS]
    assert len(s) == 3
    assert (s < 1.5).sum() == 1 and np.all(s[s > 1.5] >= 1.5 + 3.0)


def test_bin_edges():
    rec = SpikeRecording(spike_times=[np.array([10.05, 10.0599, 10.4999, 10.5])], duration_s=20.0,
                         stim_times_s=np.array([10.0]), meta=RecordingMeta("001336", "sub-BO9", "s1"))
    ev = event_locked_windows(rec, n_matched=0).counts[0, 0]
    assert ev[0] == 2 and ev[44] == 1 and ev.sum() == 3  # 10.5 is past the window end


def test_skips_pulses_whose_window_is_cut_off_or_hit_by_another_pulse():
    rec = stim_rec(duration=100.0, stim=np.array([30.0, 30.3, 99.8]))
    win = event_locked_windows(rec)
    assert win.params["skipped_events"] == [0, 2]  # 30.3 lands in 30.0's window; 99.8 runs past the end
    assert list(win.event_index[win.label == EVOKED]) == [1]


def test_no_stim_gives_no_windows():
    win = event_locked_windows(stim_rec(stim=np.empty(0)))
    assert win.n_windows == 0 and win.counts.shape == (0, 4, 45)


def test_bins_must_divide_the_window():
    with pytest.raises(ValueError):
        event_locked_windows(stim_rec(), bin_ms=7.0)


def test_roundtrip(tmp_path):
    win = event_locked_windows(stim_rec())
    back = EventWindows.load(win.save(tmp_path / "w.npz"))
    assert np.array_equal(back.counts, win.counts) and np.array_equal(back.label, win.label)
    assert np.array_equal(back.event_index, win.event_index) and np.allclose(back.t_start_s, win.t_start_s)
    assert (back.subject, back.bin_ms, back.params) == (win.subject, win.bin_ms, win.params)
