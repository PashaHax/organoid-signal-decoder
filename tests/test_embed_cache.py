"""Encoder cache: same numbers as running the encoder, and cached training still learns."""

import argparse

import numpy as np
import torch

from src.training.embed_cache import build_cache, cached_windows, grid_picks, pool_windows, unit_vectors
from src.training.finetune_kcl import stack
from src.training.pairs_kcl import make_scorer, pair_metrics, score_recordings, train_scorer, well_pairs
from tests.test_pairs_kcl import DAYS, rec, tiny_encoder


def test_cache_reproduces_the_encoder_exactly(tmp_path):
    enc, _ = tiny_encoder(tmp_path)
    enc.eval()
    d = rec("A", 6, rate=0.1, n_units=7)
    t = stack([(d, 0), (d, 300)], 200, "cpu")
    with torch.no_grad():
        direct = enc.embed(t["counts"], t["rate"], t["unit_mask"], t["pos"], t["has_pos"])
        via = pool_windows(enc, unit_vectors(enc, t), t["unit_mask"])
    assert torch.allclose(direct, via, atol=1e-6)


def test_cache_holds_a_1s_grid_and_scoring_matches(tmp_path):
    _, ckpt = tiny_encoder(tmp_path)
    model = make_scorer(ckpt, 9, "cpu")
    data = [rec("A", d, rate=0.05 * (k + 1), seed=k, feats=np.arange(9) * k) for k, d in enumerate(DAYS)]
    cache = build_cache(model.well.encoder, data, range(4), 200, "cpu")
    # 2000 bins, 2 s (200-bin) windows: offset 0 s -> 10 windows, offset 1 s -> 9; every start appears once
    assert len(cache[0]) == 10 + 9 and cache[0].n_grid == 10 and cache[0].z.shape[1:] == (16, 16)
    plain = score_recordings(model, data, range(4), 200, "cpu")
    cached = score_recordings(model, data, range(4), 200, "cpu", cache=cache)
    assert all(abs(plain[i] - cached[i]) < 1e-5 for i in range(4))
    assert [k for _, k in grid_picks(cache, 0, max_windows=2)] == [0, 9]  # same evenly spaced windows as uncached


def test_cached_training_learns_and_trains_the_pooling(tmp_path):
    _, ckpt = tiny_encoder(tmp_path)
    rng = np.random.default_rng(0)
    data = []
    for w in range(9):
        level = rng.uniform(0.01, 0.08)
        data += [rec(f"W{w}", d, rate=level * 2.0 ** k, seed=10 * w + k) for k, d in enumerate(DAYS)]
    cache = build_cache(make_scorer(ckpt, 0, "cpu").well.encoder, data, range(len(data)), 200, "cpu")
    args = argparse.Namespace(seed=0, lr=3e-3, steps=80, pairs_per_batch=4, windows_per_well=2, n_bins=200, log_every=1000)
    before = make_scorer(ckpt, 0, "cpu").well.encoder.pool.weight.clone()
    model = train_scorer(data, well_pairs(data, range(24)), ckpt, False, args, "cpu", cache=cache)
    assert not torch.allclose(model.well.encoder.pool.weight, before)  # gradients reach the encoder's pooling
    scores = score_recordings(model, data, range(24, 36), 200, "cpu", cache=cache)
    assert pair_metrics(data, well_pairs(data, range(24, 36)), scores)["pair_accuracy"] > 0.9


def test_cached_windows_pads_recordings_with_fewer_units(tmp_path):
    enc, _ = tiny_encoder(tmp_path)
    data = [rec("A", 6, n_units=16), rec("B", 6, n_units=5)]
    cache = build_cache(enc, data, range(2), 200, "cpu")
    with torch.no_grad():
        z = cached_windows(enc, cache, [(0, 0), (1, 0)], "cpu")
        alone = cached_windows(enc, cache, [(1, 0)], "cpu")
    assert z.shape == (2, 16) and torch.allclose(z[1], alone[0], atol=1e-6)  # padding doesn't change the result
