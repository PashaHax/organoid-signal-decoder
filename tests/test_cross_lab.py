"""Cross-lab test pieces on synthetic recordings: KCL-shaped pieces, blind loading, measures, and the two-step guard."""

import argparse
import itertools

import numpy as np
import pytest

from src.data.spike_format import RecordingMeta, SpikeRecording
from src.training import cross_lab
from src.training.cross_lab import (add_seed_means, all_electrode_pieces, ages_from_manifest, as_well_data, evaluate,
                                    farthest_point_subset, grid_subset, kcl_like_pieces, load_blind, longitudinal_paths,
                                    score_all)

DAYS = (52, 57, 71, 75)


def hd_recording(n_units=100, duration=600.0, rate=0.5, seed=0, age="P52D"):
    rng = np.random.default_rng(seed)
    grid = np.stack(np.meshgrid(np.arange(40), np.arange(40)), -1).reshape(-1, 2) * 17.5
    pos = grid[rng.choice(len(grid), n_units, replace=False)]
    spikes = [np.sort(rng.uniform(0, duration, rng.poisson(rate * duration))) for _ in range(n_units)]
    return SpikeRecording(spikes, duration, RecordingMeta("001872", "sub-sample-well000", "s", age=age), pos)


def test_farthest_point_subset_spreads_electrodes():
    pos = hd_recording().positions_um
    idx = farthest_point_subset(pos, 16, start=0)
    assert len(set(idx)) == 16
    min_dist = lambda i: min(np.linalg.norm(pos[a] - pos[b]) for a, b in itertools.combinations(i, 2))
    rand = [min_dist(np.random.default_rng(s).choice(len(pos), 16, replace=False)) for s in range(20)]
    assert min_dist(idx) > 2 * np.median(rand)
    assert len(farthest_point_subset(pos[:5], 16, start=0)) == 5  # fewer electrodes than asked: all of them


def test_grid_subset_matches_kcl_layout():
    rng = np.random.default_rng(0)
    grid = np.stack(np.meshgrid(np.arange(220), np.arange(120)), -1).reshape(-1, 2) * 17.5  # a full MaxTwo-sized array
    pos = grid[rng.choice(len(grid), 1000, replace=False)]
    idx = grid_subset(pos, np.random.default_rng(1))
    assert len(set(idx)) == 16
    p = pos[idx] - pos[idx].min(0)
    assert np.all(p.max(0) < 1050 + 200) and np.all(p.max(0) > 1050 - 200)  # spans ~3 x 350 um like a KCL well
    assert len(grid_subset(pos[:5], np.random.default_rng(1))) == 5


@pytest.mark.parametrize("layout", ["grid", "spread"])
def test_kcl_like_pieces_are_16_electrodes_by_300_s(layout):
    rec = hd_recording()
    pieces = kcl_like_pieces(rec, layout)
    assert len(pieces) == 20 * 2
    for p in pieces:
        assert p.n_units == 16 and p.duration_s == 300.0 and np.allclose(p.positions_um.min(0), 0)
        assert all(((s >= 0) & (s < 300)).all() for s in p.spike_times)
    # the two halves of a draw hold all of those electrodes' spikes
    rng = np.random.default_rng(0)
    idx = grid_subset(rec.positions_um, rng) if layout == "grid" else farthest_point_subset(rec.positions_um, 16, int(rng.integers(100)))
    assert pieces[0].n_spikes + pieces[1].n_spikes == sum(len(rec.spike_times[i]) for i in idx)
    assert kcl_like_pieces(rec, layout)[5].n_spikes == pieces[5].n_spikes  # fixed seeds


def test_all_electrode_pieces_cap_units():
    pieces = all_electrode_pieces(hd_recording(n_units=300))
    assert len(pieces) == 2 and all(p.n_units == 256 for p in pieces)
    assert all_electrode_pieces(hd_recording(n_units=50))[0].n_units == 50


def test_pieces_become_model_input():
    d = as_well_data(kcl_like_pieces(hd_recording())[0])
    assert d.counts.shape == (16, 30000) and d.feats.shape == (9,) and d.has_pos


def test_ages_never_reach_step_1(tmp_path):
    path = hd_recording(age="P71D").save(tmp_path / "r.npz")
    assert SpikeRecording.load(path).meta.age == "P71D"
    assert load_blind(path).meta.age is None
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("dataset,subject,session,age,path\n"
                        "001872,sub-sample-well000,a,P52D,x.npz\n"
                        "001872,sub-sample2-well000,b,P41D,y.npz\n"
                        "kcl,sub-sample-well000,c,,z.npz\n")
    assert longitudinal_paths(manifest) == [("a", "sub-sample-well000", "x.npz")]  # day-41 organoids and other datasets left out
    assert ages_from_manifest(manifest) == {"a": 52}


def scored_set(score_of_day, n_organoids=6, active=30):
    """Synthetic step-1 output: every organoid at every day, score given as a function of the day."""
    return {f"o{o}_d{d}": {"subject": f"o{o}", "n_active": active, "scores": {m: f(d, o) for m, f in score_of_day.items()}}
            for o in range(n_organoids) for d in DAYS}


def ages_of(scored):
    return {s: int(s.split("_d")[1]) for s in scored}


def test_evaluate_measures():
    peak = {52: 1.0, 57: 3.0, 71: 2.0, 75: 1.5}  # activity rises to day 57, then falls (as in 001872)
    scored = scored_set({"perfect": lambda d, o: d, "reversed": lambda d, o: -d, "constant": lambda d, o: 0.0,
                         "logreg": lambda d, o: peak[d]})
    res = evaluate(scored, ages_of(scored), ["perfect", "reversed", "constant", "logreg"])
    assert res["perfect"]["pair_accuracy"] == 1.0 and res["perfect"]["ci95"] == [1.0, 1.0] and res["perfect"]["transfers"]
    assert res["reversed"]["pair_accuracy"] == 0.0 and not res["reversed"]["transfers"]
    assert res["constant"]["pair_accuracy"] == 0.5  # ties count 0.5
    assert res["perfect"]["n_pairs"] == 6 * 6
    a = res["logreg"]
    assert a["by_day_pair"]["52/57"] == 1.0 and a["post_peak"] == 0.0  # "more activity = older" fails after the peak
    assert a["pair_accuracy"] == 3 / 6  # right on 52/57, 52/71, 52/75; wrong on the three post-peak pairs
    assert res["perfect"]["beats_bar"] and res["perfect"]["minus_bar"] == 0.5 and not res["reversed"]["beats_bar"]


def test_evaluate_secondary_uses_activity_and_ci_reflects_organoids():
    scored = scored_set({"m": lambda d, o: d if o < 3 else -d})  # right on half the organoids, wrong on the rest
    for s, r in scored.items():
        r["n_active"] = 30 if r["subject"] in ("o0", "o1") else 0
    res = evaluate(scored, ages_of(scored), ["m"])["m"]
    assert res["pair_accuracy"] == 0.5 and res["ci95"][0] < 0.3 and res["ci95"][1] > 0.7
    assert res["n_active_pairs"] == 12 and res["active_pairs"] == 1.0


def test_score_all_and_seed_means(tmp_path):
    recs = {"a": hd_recording(seed=1, rate=0.2), "b": hd_recording(seed=2, rate=1.0)}
    scorers = {"rate": lambda ps: np.array([p.feats[cross_lab.WELL_RATE] for p in ps]),
               "m_seed0": lambda ps: np.zeros(len(ps)), "m_seed1": lambda ps: np.ones(len(ps))}
    out = score_all([("a", "o0", "a"), ("b", "o0", "b")], scorers, loader=lambda k: recs[k])
    assert out["b"]["scores"]["rate"] > out["a"]["scores"]["rate"] and out["a"]["n_active"] == 100
    add_seed_means(out, [0, 1])
    assert out["a"]["scores"]["m"] == 0.5


def test_two_step_guard(tmp_path, monkeypatch):
    out = tmp_path / "scores.json"
    out.write_text("{}")
    with pytest.raises(SystemExit, match="scored once"):
        cross_lab.step_score(argparse.Namespace(out=out))
    monkeypatch.setattr(cross_lab, "is_committed", lambda p: False)
    with pytest.raises(SystemExit, match="must be committed"):
        cross_lab.step_evaluate(argparse.Namespace(out=out))


def test_train_scorers_end_to_end_on_tiny_models(tmp_path, monkeypatch):
    """Every method trains on (synthetic) KCL wells and scores KCL-shaped 001872 pieces."""
    import types

    import torch

    from src.models.spike_encoder import SpikeEncoder
    from tests.test_pairs_kcl import rec as kcl_rec

    torch.manual_seed(0)
    enc = SpikeEncoder(d=16, depth=1, heads=2, dropout=0.0)
    ckpt = tmp_path / "enc.pt"
    torch.save({"config": enc.config, "state_dict": enc.state_dict()}, ckpt)
    rng = np.random.default_rng(0)
    kcl = [kcl_rec(f"W{w}", d, rate=0.02 * 2 ** k, seed=10 * w + k, feats=rng.normal(size=9))
           for w in range(4) for k, d in enumerate((6, 15, 22, 29))]
    monkeypatch.setattr(cross_lab, "select_wells", lambda: [types.SimpleNamespace(batch="1")])
    monkeypatch.setattr(cross_lab, "load_well_data", lambda *a, **k: kcl)
    args = argparse.Namespace(ckpt=str(ckpt), seeds=[0], n_bins=200, steps=3, pairs_per_batch=2, wells_per_batch=2,
                              windows_per_well=2, lr=1e-3, log_every=1000)
    scorers, whole = cross_lab.train_scorers(args, "cpu")
    assert set(scorers) == {"rule_more_spikes", "logreg", "age_model_seed0", "net_seed0", "net_features_seed0"}
    assert set(whole) == {"net_all_electrodes_seed0"}
    rec = hd_recording(n_units=40, duration=60.0)
    pieces = [as_well_data(p) for p in kcl_like_pieces(rec, n_draws=2, piece_s=30.0)]  # grid layout
    for name, f in scorers.items():
        s = f(pieces)
        assert s.shape == (4,) and np.isfinite(s).all(), name
    assert ((scorers["age_model_seed0"](pieces) >= 6) & (scorers["age_model_seed0"](pieces) <= 29)).all()
    s = whole["net_all_electrodes_seed0"]([as_well_data(p) for p in all_electrode_pieces(rec, piece_s=30.0)])
    assert s.shape == (2,) and np.isfinite(s).all()


def test_spikes_root_reads_the_same_recordings_from_another_cache(tmp_path):
    from src.training.cross_lab import detection_thresholds
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("dataset,subject,session,age,path\n001872,sub-sample-well000,a,P52D,old/a.npz\n")
    root = tmp_path / "k6"
    assert longitudinal_paths(manifest, root) == [("a", "sub-sample-well000", str(root / "001872" / "sub-sample-well000" / "a.npz"))]
    with pytest.raises(SystemExit, match="missing"):
        detection_thresholds(longitudinal_paths(manifest, root))
    rec = hd_recording()
    rec.meta.extra["threshold_k"] = 6.0
    rec.save(root / "001872" / "sub-sample-well000" / "a.npz")
    assert detection_thresholds(longitudinal_paths(manifest, root)) == {6.0}
