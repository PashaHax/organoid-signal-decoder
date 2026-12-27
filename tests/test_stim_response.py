"""Stimulation-response analysis on synthetic recordings with known responses."""

import numpy as np

from src.analysis.stim_response import (current_ua, p_at_least, p_at_least_predictive, poisson_score,
                                        pulse_responses, summarize_responses)
from src.data.spike_format import RecordingMeta, SpikeRecording


def recording(respond_to=(0, 2), electrodes=(1, 3), n_units=4, duration=200.0, seed=0):
    """Background ~1 Hz per electrode; pulses at 40, 80, 120, 160 s; chosen pulses evoke a burst 100-200 ms later."""
    rng = np.random.default_rng(seed)
    stim = np.array([40.0, 80.0, 120.0, 160.0])
    spikes = [np.sort(rng.uniform(0, duration, rng.poisson(duration))) for _ in range(n_units)]
    for i in respond_to:
        for u in electrodes:
            spikes[u] = np.sort(np.concatenate([spikes[u], stim[i] + rng.uniform(0.1, 0.2, 12)]))
    meta = RecordingMeta("001336", "sub-TEST", "sub-TEST_ses-W1Stim-20uA233uS_ecephys")
    return SpikeRecording(spikes, duration, meta, stim_times_s=stim)


def test_current_from_session_name():
    assert current_ua("sub-BO2_ses-BO2-W1Stim-111723-10uA233uS_ecephys") == 10.0
    assert current_ua("sub-BO14_ses-BO14-W5D1-062524-5uA_ecephys") == 5.0
    assert current_ua("sub-SO1_ses-SO1-230613-PostStim_ecephys") is None


def test_poisson_rule():
    assert p_at_least(0, 2.0) == 1.0
    assert p_at_least(10, 1.0) < 1e-6 < p_at_least(2, 1.0)
    assert poisson_score(10, 1.0) > poisson_score(3, 1.0) > poisson_score(0, 1.0) == 0.0
    assert p_at_least(1, 0.0) < 0.01  # the flaw of the 2026-11-18 rule: one spike after a silent baseline "responds"


def test_predictive_rule_allows_for_a_short_baseline():
    assert p_at_least_predictive(0, 0, 5) == 1.0
    assert p_at_least_predictive(1, 0, 5) > 0.05  # 5 silent windows don't rule out an occasional spike
    assert p_at_least_predictive(10, 0, 5) < 1e-6  # a real response still stands out
    assert p_at_least_predictive(4, 5, 5) > p_at_least(4, 1.0)  # more cautious than taking the mean as exact
    assert abs(p_at_least_predictive(4, 10_000, 10_000) - p_at_least(4, 1.0)) < 1e-3  # same with a long baseline


def test_fast_pulse_trains_have_no_baseline_and_are_not_called_responses():
    rng = np.random.default_rng(0)
    spikes = [np.sort(rng.uniform(0, 60, 12)) for _ in range(4)]  # background only, 0.8 spikes/s
    rec = SpikeRecording(spikes, 60.0, RecordingMeta("upload", "u", "u"), stim_times_s=np.arange(5, 55, 2.0))
    pulses = pulse_responses(rec)
    assert len(pulses) < len(rec.stim_times_s)  # the pulses without a baseline are left out
    assert not any(p.responded for p in pulses)


def test_detects_responding_pulses_electrodes_and_latency():
    rec = recording()
    pulses = pulse_responses(rec)
    assert [p.index for p in pulses] == [0, 1, 2, 3]
    assert [p.responded for p in pulses] == [True, False, True, False]
    for p in pulses:
        if p.responded:
            assert set(p.electrodes_responding) == {1, 3}
            assert 50 <= p.latency_ms <= 200
            assert p.evoked_spikes >= 24
    s = summarize_responses(rec, pulses)
    assert s["n_responded"] == 2 and s["response_probability"] == 0.5 and s["current_ua"] == 20.0
    assert s["electrode_response_counts"][1] == 2 and s["electrode_response_counts"][0] == 0


def test_no_response_without_evoked_spikes():
    rec = recording(respond_to=())
    pulses = pulse_responses(rec)
    assert not any(p.responded for p in pulses)
    assert summarize_responses(rec, pulses)["latency_ms_median"] is None
