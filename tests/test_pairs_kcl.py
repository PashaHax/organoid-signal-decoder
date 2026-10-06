"""Paired KCL model on synthetic wells: pair enumeration, scoring rules, and learning a within-well ordering."""

import argparse
import json

import numpy as np
import torch

from src.data.kcl import KCLWell
from src.models.spike_encoder import SpikeEncoder
from src.training.finetune_kcl import WellData
from src.training.pairs_kcl import (PairScorer, age_model_scores, logreg_scores, pair_metrics, score_recordings,
                                    train_scorer, well_pairs)

DAYS = (6, 15, 22, 29)


def rec(subject, dpd, rate=0.05, feats=None, n_units=16, n_bins=2000, seed=0):
    rng = np.random.default_rng(seed)
    counts = rng.poisson(rate, (n_units, n_bins)).astype(np.uint8)
    pos = np.stack(np.meshgrid(np.arange(4), np.arange(4)), -1).reshape(-1, 2)[:n_units] * 350.0
    w = KCLWell("x", subject, f"{subject}_DIV{dpd}", "line", "1", dpd, "AP9", None)
    f = np.zeros(9, np.float32) if feats is None else np.asarray(feats, np.float32)
    return WellData(counts, np.full(n_units, rate, np.float32), pos.astype(np.float32), True, DAYS.index(dpd), w, f)


def test_well_pairs_only_pairs_days_within_a_well():
    data = [rec("A", d) for d in DAYS] + [rec("B", 6), rec("B", 6), rec("B", 22)] + [rec("C", 15)]
    pairs = well_pairs(data, range(len(data)))
    assert len(pairs) == 6 + 2  # all day pairs of A; B's two day-6 recordings each with its day 22; C alone
    assert all(data[a].well.subject == data[b].well.subject and data[a].well.dpd < data[b].well.dpd for a, b in pairs)
    assert well_pairs(data, [0, 4]) == []  # different wells never pair
    assert len(well_pairs(data, [0, 1, 2])) == 3  # only the given recordings


def test_pair_metrics_ties_adjacent_and_active():
    feats = lambda n: [n] + [0] * 8  # n_active is feature 0
    data = [rec("A", 6, feats=feats(0)), rec("A", 15, feats=feats(0)), rec("A", 22, feats=feats(5)), rec("A", 29, feats=feats(5))]
    score = {0: 1.0, 1: 1.0, 2: 3.0, 3: 2.0}  # 6/15 tie, 15/22 right, 22/29 wrong
    m = pair_metrics(data, well_pairs(data, range(4)), score)
    assert (m["acc_6_15"], m["acc_15_22"], m["acc_22_29"]) == (0.5, 1.0, 0.0)
    assert m["n_pairs"] == 6 and m["pair_accuracy"] == (0.5 + 1 + 1 + 1 + 1 + 0) / 6
    assert m["n_pairs_active"] == 5  # every pair except 6/15 has a recording with >= 3 active electrodes


def test_logreg_score_ignores_level_differences_between_wells():
    """Feature 1 rises within every well, but wells differ by far more than that; feature 2 is noise."""
    rng = np.random.default_rng(0)
    data = []
    for w in range(40):
        level = rng.normal(0, 5)
        for k, d in enumerate(DAYS):
            data.append(rec(f"W{w}", d, feats=[0, level + 0.5 * k + rng.normal(0, 0.1), rng.normal(0, 3)] + [0] * 6))
    train, test = range(0, 80), range(80, 160)  # wells 0-19 vs 20-39
    scores = logreg_scores(data, well_pairs(data, train), test)
    assert pair_metrics(data, well_pairs(data, test), scores)["pair_accuracy"] > 0.95
    # across wells the same feature says little: day-6 vs day-29 recordings of different wells overlap heavily
    early = [data[i].feats[1] for i in test if data[i].well.dpd == 6]
    late = [data[i].feats[1] for i in test if data[i].well.dpd == 29]
    assert np.mean(np.array(late)[:, None] > np.array(early)[None]) < 0.8


def tiny_encoder(tmp_path):
    torch.manual_seed(0)
    enc = SpikeEncoder(d=16, depth=1, heads=2, dropout=0.0)
    ckpt = tmp_path / "enc.pt"
    torch.save({"config": enc.config, "state_dict": enc.state_dict()}, ckpt)
    return enc, ckpt


def test_score_is_per_recording_and_window_order_free(tmp_path):
    enc, _ = tiny_encoder(tmp_path)
    model = PairScorer(enc, n_features=9)
    data = [rec("A", 6, seed=1, feats=np.arange(9)), rec("A", 29, rate=0.2, seed=2, feats=np.arange(9) * 2)]
    both = score_recordings(model, data, [0, 1], 500, "cpu")
    alone = score_recordings(model, data, [1], 500, "cpu")
    assert np.isclose(both[1], alone[1], atol=1e-5)  # a recording's score doesn't depend on what it's compared with
    z = torch.randn(1, 4, 16)
    f = torch.zeros(1, 9)
    model.eval()
    with torch.no_grad():
        assert torch.allclose(model(z, f), model(z[:, [2, 0, 3, 1]], f), atol=1e-5)
        # the feature term is linear and has no bias: zero features add nothing
        model.feat.weight.fill_(1.0)
        assert torch.allclose(model(z, f + 1) - model(z, f), torch.tensor([9.0]))


def args(**kw):
    a = dict(seed=0, lr=3e-3, steps=80, pairs_per_batch=4, windows_per_well=2, n_bins=200, log_every=1000)
    return argparse.Namespace(**{**a, **kw})


def test_net_learns_within_well_ordering_from_spikes(tmp_path):
    """Firing rises with age within every well; well levels overlap the whole age range."""
    _, ckpt = tiny_encoder(tmp_path)
    rng = np.random.default_rng(0)

    def wells(first, n):
        out = []
        for w in range(first, first + n):
            level = rng.uniform(0.01, 0.08)
            out += [rec(f"W{w}", d, rate=level * 2.0 ** k, seed=10 * w + k) for k, d in enumerate(DAYS)]
        return out

    data = wells(0, 6) + wells(100, 3)
    train, test = range(24), range(24, 36)
    model = train_scorer(data, well_pairs(data, train), ckpt, False, args(), "cpu")
    scores = score_recordings(model, data, test, 200, "cpu")
    assert pair_metrics(data, well_pairs(data, test), scores)["pair_accuracy"] > 0.9


def test_net_features_learns_from_features_when_spikes_carry_no_order(tmp_path):
    _, ckpt = tiny_encoder(tmp_path)
    rng = np.random.default_rng(1)
    data = []
    for w in range(9):
        level = rng.normal(0, 3)
        data += [rec(f"W{w}", d, seed=10 * w + k, feats=[0, level + k, 0] + [0] * 6) for k, d in enumerate(DAYS)]
    train, test = range(24), range(24, 36)
    model = train_scorer(data, well_pairs(data, train), ckpt, True, args(), "cpu")
    scores = score_recordings(model, data, test, 200, "cpu")
    assert pair_metrics(data, well_pairs(data, test), scores)["pair_accuracy"] > 0.9


def test_age_model_scores_are_expected_days(tmp_path):
    data = [rec("A", 6), rec("A", 29), rec("B", 15)]
    result = {"classes": list(DAYS), "per_well": [
        {"session": "A_DIV6", "proba": [1, 0, 0, 0]}, {"session": "A_DIV29", "proba": [0, 0, 0.5, 0.5]}]}
    (tmp_path / "r_seed3.json").write_text(json.dumps(result))
    s = age_model_scores(data, str(tmp_path / "r_seed{seed}.json"), 3)
    assert s == {0: 6.0, 1: 25.5}  # B wasn't in the result, so it gets no score


def test_frozen_encoder_stays_in_eval_mode(tmp_path):
    enc, _ = tiny_encoder(tmp_path)
    model = PairScorer(enc).train()
    assert model.training and model.well.mix.training and not model.well.encoder.training


def test_subsample_wells_keeps_whole_wells():
    from src.training.pairs_kcl import subsample_wells
    data = [rec(f"W{w}", d) for w in range(10) for d in DAYS]
    idx = subsample_wells(data, range(40), 0.3, rep=0)
    kept = {data[i].well.subject for i in idx}
    assert len(kept) == 3 and len(idx) == 12  # every recording of a kept well
    assert set(subsample_wells(data, range(40), 0.3, rep=1)) != set(idx)  # another subset per rep
    assert list(subsample_wells(data, range(40), 1.0, rep=0)) == list(range(40))
