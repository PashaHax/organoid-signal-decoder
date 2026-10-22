import numpy as np
import pytest

from src.data.preprocessing import artifact_mask, bin_spike_trains, extract_features, make_windows

FS = 1000.0  # 1 sample per ms, so a 10 ms bin is 10 samples


# bin_spike_trains


def test_bin_spike_trains_puts_spikes_in_the_right_bins():
    spikes = [np.array([0, 9, 10, 25])]
    out = bin_spike_trains(spikes, n_samples=30, fs=FS, bin_ms=10.0)
    assert out.tolist() == [[2, 1, 1]]


def test_bin_spike_trains_counts_add_up_within_a_bin():
    spikes = [np.array([3, 3, 4, 7])]
    out = bin_spike_trains(spikes, n_samples=20, fs=FS, bin_ms=10.0)
    assert out[0, 0] == 4
    assert out[0, 1] == 0


def test_bin_spike_trains_drops_spikes_past_the_end():
    spikes = [np.array([5, 100, 500])]
    out = bin_spike_trains(spikes, n_samples=100, fs=FS, bin_ms=10.0)
    assert out.sum() == 1
    assert out[0, 0] == 1


def test_bin_spike_trains_drops_spikes_in_the_partial_last_bin():
    # 105 samples gives 10 full bins, so a spike at sample 102 has no bin
    out = bin_spike_trains([np.array([95, 102])], n_samples=105, fs=FS, bin_ms=10.0)
    assert out.shape == (1, 10)
    assert out.sum() == 1
    assert out[0, 9] == 1


def test_bin_spike_trains_shape_and_empty_channel():
    spikes = [np.array([1, 2]), np.array([], dtype=int), np.array([50])]
    out = bin_spike_trains(spikes, n_samples=100, fs=FS, bin_ms=10.0)
    assert out.shape == (3, 10)
    assert out[1].sum() == 0


# make_windows


def test_make_windows_shape_and_content_without_overlap():
    binned = np.arange(3 * 40, dtype=np.float32).reshape(3, 40)
    win = make_windows(binned, window_bins=10)
    assert win.shape == (4, 3, 10)
    np.testing.assert_array_equal(win[1], binned[:, 10:20])


def test_make_windows_with_stride_overlaps():
    binned = np.arange(3 * 40, dtype=np.float32).reshape(3, 40)
    win = make_windows(binned, window_bins=10, stride_bins=5)
    assert win.shape == (7, 3, 10)  # (40 - 10) // 5 + 1
    np.testing.assert_array_equal(win[2], binned[:, 10:20])


def test_make_windows_shorter_than_one_window_is_empty():
    binned = np.ones((3, 5), dtype=np.float32)
    win = make_windows(binned, window_bins=10)
    assert win.shape == (0, 3, 10)
    assert win.dtype == binned.dtype


# extract_features


def test_extract_features_shape_and_dtype():
    windows = np.random.default_rng(0).poisson(1.0, size=(6, 4, 20)).astype(np.float32)
    feats = extract_features(windows)
    assert feats.shape == (6, 5)
    assert feats.dtype == np.float32


def test_extract_features_all_zero_window_has_no_nan():
    feats = extract_features(np.zeros((2, 3, 10), dtype=np.float32))
    assert np.isfinite(feats).all()
    assert (feats == 0).all()


def test_extract_features_matches_hand_computed_values():
    # channel counts [2, 0, 2], population rate per bin [3, 0, 1, 0]
    window = np.array(
        [
            [1, 0, 1, 0],
            [0, 0, 0, 0],
            [2, 0, 0, 0],
        ],
        dtype=np.float32,
    )[None]
    mean_count, std_count, active, fano, peak = extract_features(window)[0]
    assert mean_count == pytest.approx(4 / 3)
    assert std_count == pytest.approx(np.std([2, 0, 2]))
    assert active == pytest.approx(2 / 3)
    assert fano == pytest.approx(1.5)  # variance 1.5 / mean 1.0
    assert peak == pytest.approx(3.0)


# artifact_mask


def test_artifact_mask_covers_exactly_the_pre_and_post_range():
    mask = artifact_mask(1000, FS, [0.5], pre_ms=10, post_ms=50)
    assert mask.shape == (1000,)
    assert mask.sum() == 60
    assert not mask[489] and mask[490]
    assert mask[549] and not mask[550]


def test_artifact_mask_events_at_the_edges_are_clipped():
    mask = artifact_mask(1000, FS, [0.0, 1.0], pre_ms=10, post_ms=50)
    assert mask.shape == (1000,)
    assert mask[:50].all() and not mask[50]
    assert mask[990:].all() and not mask[989]


def test_artifact_mask_without_events_is_all_false():
    assert not artifact_mask(500, FS, []).any()
