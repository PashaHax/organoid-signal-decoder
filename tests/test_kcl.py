"""KCL per-well features on synthetic spike trains."""

import numpy as np

from src.data.kcl import FEATURES, burst_fraction, well_features
from src.data.spike_format import RecordingMeta, SpikeRecording


def test_burst_fraction():
    st = np.array([0.0, 0.01, 0.02, 0.03, 0.04, 1.0])  # 5-spike burst, then one lone spike
    assert np.isclose(burst_fraction(st), 5 / 6)
    assert burst_fraction(np.array([0.0, 0.01, 0.02, 0.03, 1.0])) == 0.0  # only 4 in the run
    assert burst_fraction(np.arange(0, 10, 0.5)) == 0.0  # regular, slow
    two = np.r_[np.arange(5) * 0.01, 5 + np.arange(6) * 0.01]
    assert np.isclose(burst_fraction(two), 1.0)


def rec(spikes, duration=60.0):
    return SpikeRecording(spike_times=spikes, duration_s=duration, meta=RecordingMeta("kcl", "AP9_A1", "s"))


def test_silent_well_is_all_zeros():
    f = well_features(rec([np.empty(0)] * 16))
    assert f.shape == (len(FEATURES),) and not f.any()


def test_synchronous_network_bursts_are_detected():
    rng = np.random.default_rng(0)
    events = np.arange(1, 60, 5.0)  # a network burst every 5 s
    sync = [np.sort(np.concatenate([e + rng.uniform(0, 0.05, 5) for e in events])) for _ in range(16)]
    indep = [np.sort(rng.uniform(0, 60, len(events) * 5)) for _ in range(16)]
    fs, fi = dict(zip(FEATURES, well_features(rec(sync)))), dict(zip(FEATURES, well_features(rec(indep))))
    assert fs["n_active"] == fi["n_active"] == 16
    assert np.isclose(fs["log_well_rate"], fi["log_well_rate"])  # same number of spikes
    assert fs["synchrony"] > 0.8 > 0.2 > fi["synchrony"]
    assert np.isclose(fs["log_network_bursts"], np.log1p(12))  # 12 bursts per minute
    assert fs["pop_fano"] > 10 * fi["pop_fano"] and fs["burst_fraction"] > 0.9


def test_within_one_step_uses_every_level():
    from src.data.kcl import within_one_step
    days = [6, 15, 22, 29]
    assert within_one_step([6, 15, 22, 29], [15, 22, 29, 22], days) == 1.0
    assert within_one_step([6, 29], [22, 6], days) == 0.0
    # 22 never appears in the results, but 15 -> 29 is still two steps, not one
    assert within_one_step([15], [29], days) == 0.0


def test_batch_folds_keep_the_final_test_out():
    from src.data.kcl import FINAL_TEST_BATCHES, batch_folds
    assert FINAL_TEST_BATCHES == {"3"}
    dev = np.array(["1", "1", "2", "2"])
    folds = batch_folds(dev)
    assert [name for name, _ in folds] == ["batch 1", "batch 2"]
    assert [m.tolist() for _, m in folds] == [[True, True, False, False], [False, False, True, True]]
    allb = np.array(["1", "2", "3", "3"])
    (name, test), = batch_folds(allb, final_test=True)
    assert "final" in name and test.tolist() == [False, False, True, True]  # train on 1-2, test on 3 once


def test_age_metrics():
    from src.data.kcl import age_metrics
    days = [6, 15, 22, 29]
    eye = np.eye(4)
    # perfect predictions for one well tracked over all four days
    m = age_metrics([6, 15, 22, 29], eye, days, ["w1"] * 4)
    assert m["balanced_accuracy"] == m["within_one_step"] == m["early_late"] == m["ordering"] == 1.0
    assert m["mae_days"] == 0 and m["n_pairs"] == 6
    # every prediction one day late: exact 0, within one 1, ordering still perfect
    shifted = np.roll(eye, 1, axis=1)
    shifted[3] = eye[3]  # day 29 can't go later
    m = age_metrics([6, 15, 22, 29], shifted, days, ["w1"] * 4)
    assert m["within_one_step"] == 1.0 and m["balanced_accuracy"] == 0.25 and m["ordering"] == 5.5 / 6
    # reversed order is all wrong; pairs only count within a well
    m = age_metrics([6, 29, 6, 29], eye[[3, 0, 3, 0]], days, ["a", "a", "b", "b"])
    assert m["ordering"] == 0.0 and m["n_pairs"] == 2 and m["early_late"] == 0.0
