"""Burst measures (MaxInterval, Frega's network-burst rule) on synthetic spike trains."""

import numpy as np

from src.analysis.bursts import BURST_FEATURES, burst_features, maxinterval_bursts, network_bursts, shifted
from src.data.spike_format import RecordingMeta, SpikeRecording


def train(burst_starts, n_in_burst=6, step=0.02, background=()):
    spikes = [b + step * np.arange(n_in_burst) for b in burst_starts] + [np.asarray(background, float)]
    return np.sort(np.concatenate(spikes))


def test_maxinterval_finds_bursts_merges_close_ones_and_drops_small_ones():
    t = train([1.0, 5.0], background=[3.0, 3.9, 7.0])
    assert [(round(s, 2), round(e, 2), n) for s, e, n in maxinterval_bursts(t)] == [(1.0, 1.1, 6), (5.0, 5.1, 6)]
    close = train([1.0, 1.25])  # 0.15 s gap: under the 200 ms minimum interval, so one burst
    assert len(maxinterval_bursts(close)) == 1
    assert maxinterval_bursts(np.array([1.0, 1.1])) == []  # 2 spikes: below the 3-spike minimum
    assert maxinterval_bursts(np.arange(0, 10, 0.5)) == []  # regular 2 Hz firing: no ISI <= 170 ms


def test_network_bursts_need_more_than_80_percent_of_active_electrodes():
    everyone = [[(1.0, 1.1, 6)] for _ in range(5)]
    assert network_bursts(everyone, 5) == [(1.0, 1.1)]
    four_of_five = [[(1.0, 1.1, 6)]] * 4 + [[]]
    assert network_bursts(four_of_five, 5) == []  # 4 of 5 = 80%, not more
    staggered = [[(1.0 + 0.05 * k, 1.1 + 0.05 * k, 6)] for k in range(5)]  # overlapping chain: one event
    assert network_bursts(staggered, 5) == [(1.0, 1.3)]
    assert network_bursts(everyone[:2], 2) == []  # fewer than 3 active electrodes


def rec(trains, duration=60.0):
    return SpikeRecording(trains, duration, RecordingMeta("mossink2021", "Control1_MEA1_A1", "s"))


def test_features_follow_their_definitions_and_shifting_destroys_network_bursts():
    starts = [5.0, 15.0, 25.0, 35.0, 45.0, 55.0]
    bg = np.arange(0.5, 60, 2.0)  # 30 background spikes per electrode, outside the bursts
    r = rec([train(starts, background=bg) for _ in range(6)])
    f = dict(zip(BURST_FEATURES, burst_features(r)))
    assert f["network_bursts_per_min"] == 6 and abs(f["network_burst_duration_s"] - 0.1) < 1e-9
    assert abs(f["burst_duration_s"] - 0.1) < 1e-9 and f["nibi_cv"] == 0.0
    assert abs(f["prs"] - 100 * 30 / 66) < 1e-6  # 36 of each electrode's 66 spikes are in network bursts
    s = dict(zip(BURST_FEATURES, burst_features(shifted(r, np.random.default_rng(0)))))
    assert s["network_bursts_per_min"] < f["network_bursts_per_min"] and s["prs"] > f["prs"]
    silent = dict(zip(BURST_FEATURES, burst_features(rec([np.array([1.0])] * 6))))
    assert np.isnan(silent["prs"]) and silent["network_bursts_per_min"] == 0
