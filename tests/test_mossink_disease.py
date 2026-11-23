"""Mossink disease classification pieces: wells, splits, measures, and a network learning a synthetic task."""

import argparse
import csv

import numpy as np
import torch

import pytest

from src.data.spike_format import RecordingMeta, SpikeRecording
from src.models.spike_encoder import SpikeEncoder
from src.training.embed_cache import build_cache
from src.training.finetune_kcl import WellData
from src.training.mossink_disease import (CLASSES, RESERVED_LINES, MossinkWell, line_bootstrap_diff, line_folds,
                                          load_wells, metrics, predict_network, reserved_lines_seen, select_wells,
                                          train_network)

COLS = ["dataset", "subject", "session", "content_hash", "path"]


def manifest(tmp_path, rows):
    path = tmp_path / "manifest.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        for r in rows:
            w.writerow(dict(zip(COLS, r)))
    return path


def test_wells_drop_every_copy_of_a_duplicate_and_reserve_final_lines(tmp_path):
    m = manifest(tmp_path, [
        ("mossink2021", "Control2_MEA3_A6", "Control2_MEA3_A6", "h1", "a.npz"),
        ("mossink2021", "MELAS1_MEA3_A6", "MELAS1_MEA3_A6", "h1", "b.npz"),  # same recording, contradicting label
        ("mossink2021", "KS3_MEA48_B2", "KS3_MEA48_B2", "h2", "c.npz"),
        ("mossink2021", "Control6_hLAM_MEA1_A1", "Control6_hLAM_MEA1_A1", "h3", "d.npz"),
        ("mossink2021", "MELAS3_MEA18_A1", "MELAS3_MEA18_A1", "h4", "e.npz"),
        ("kcl", "AP2_A1", "AP2_47plusDIV6_A1", "h5", "f.npz"),
    ])
    wells = load_wells(m)
    assert [(w.line, w.condition, w.mea) for w in wells] == [
        ("KS3", "kleefstra", "MEA48"), ("Control6", "control", "MEA1"), ("MELAS3", "melas", "MEA18")]
    assert "MELAS3" in RESERVED_LINES
    assert [w.line for w in select_wells(manifest=m)] == ["KS3", "Control6"]
    assert len(select_wells(final_test=True, manifest=m)) == 3


def test_near_duplicates_under_two_lines_are_dropped_and_culture_is_kept(tmp_path):
    rng = np.random.default_rng(0)
    trains = [np.sort(rng.uniform(0, 60, 50)) for _ in range(12)]

    def rec(spikes):
        return SpikeRecording(spikes, 60.0, RecordingMeta("mossink2021", "s", "s"))

    one_electrode_redetected = trains[:11] + [np.sort(rng.uniform(0, 60, 90))]
    recs = {"a.npz": rec(trains), "b.npz": rec(one_electrode_redetected),  # MEA3_B6 under Control2 and MELAS1
            "c.npz": rec([np.sort(rng.uniform(0, 60, 50)) for _ in range(12)]),  # MEA38_A5: same position,
            "d.npz": rec([np.sort(rng.uniform(0, 60, 50)) for _ in range(12)]),  # different content: kept
            "e.npz": rec(trains)}
    m = manifest(tmp_path, [
        ("mossink2021", "Control2_MEA3_B6", "Control2_MEA3_B6", "h1", "a.npz"),
        ("mossink2021", "MELAS1_MEA3_B6", "MELAS1_MEA3_B6", "h2", "b.npz"),
        ("mossink2021", "Control1_MEA38_A5", "Control1_MEA38_A5", "h3", "c.npz"),
        ("mossink2021", "Control7_MEA38_A5", "Control7_MEA38_A5", "h4", "d.npz"),
        ("mossink2021", "KS4_MEA31_C4_noBDNF", "KS4_MEA31_C4_noBDNF", "h5", "e.npz"),
    ])
    wells = load_wells(m, loader=recs.__getitem__)
    assert [(w.line, w.culture) for w in wells] == [("Control1", "standard"), ("Control7", "standard"),
                                                     ("KS4", "noBDNF")]
    assert len(load_wells(m, near_duplicates=False, loader=recs.__getitem__)) == 5


def test_encoders_that_saw_reserved_lines_are_refused():
    assert reserved_lines_seen({"train_subjects": ["sub-HO1", "sub-MO2"]}) == set()  # spike_encoder.pt
    multi = {"train_subjects": ["AP2_A3", "Control1_MEA38_A5", "MELAS3_MEA18_B6"],
             "datasets": ["001603", "mossink2021", "kcl"]}
    assert reserved_lines_seen(multi) == {"MELAS3", "Control10", "KS4"}  # Control10/KS4 picked its checkpoint
    with pytest.raises(ValueError):
        reserved_lines_seen({"config": {}})  # nothing recorded: can't be checked


def test_line_folds_hold_out_whole_lines():
    lines = np.array(["Control1", "Control1", "KS1", "MELAS1", "KS4", "Control10"])
    dev = line_folds(lines[:4])
    assert [name for name, _ in dev] == ["Control1", "KS1", "MELAS1"]
    assert all(set(lines[:4][mask]) == {name} for name, mask in dev)
    (_, final), = line_folds(lines, final_test=True)
    assert set(lines[final]) == {"KS4", "Control10"} and not final[:4].any()


def test_metrics_majority_vote_and_auc():
    y = np.array([0, 0, 0, 1, 1, 2])
    lines = np.array(["C1", "C1", "C1", "K1", "K1", "M1"])
    proba = np.array([[.8, .1, .1], [.7, .2, .1], [.2, .7, .1], [.1, .8, .1], [.5, .4, .1], [.2, .1, .7]])
    m = metrics(y, proba, lines)
    assert m["lines_right"] == 2 and m["by_line"]["K1"]["voted"] in CLASSES and m["by_line"]["M1"]["share_right"] == 1.0
    assert m["confusion"][0] == [2, 1, 0] and abs(m["balanced_accuracy"] - (2 / 3 + 1 / 2 + 1) / 3) < 1e-9
    assert 0.5 < m["control_vs_disease_auc"] <= 1.0


def test_bootstrap_difference_resamples_lines():
    y = np.array([0] * 6 + [1] * 6 + [2] * 6)
    lines = np.array(sum([[f"L{k}"] * 3 for k in range(6)], []))
    d, ci = line_bootstrap_diff(y, y, y, lines, n_boot=200)
    assert d == 0 and ci == [0.0, 0.0]
    worse = y.copy()
    worse[:3] = 1  # one control line always wrong
    d, ci = line_bootstrap_diff(y, y, worse, lines, n_boot=200)
    assert d > 0 and ci[1] >= d >= ci[0] >= 0
    one_line_each = np.array(["C"] * 6 + ["K"] * 6 + ["M"] * 6)  # as in the final test: no interval possible
    d, ci = line_bootstrap_diff(y, y, worse, one_line_each, n_boot=200)
    assert d > 0 and ci is None


def test_network_learns_classes_that_differ_in_rate(tmp_path):
    rng = np.random.default_rng(0)

    def well(label, line, seed):
        r = [0.01, 0.08, 0.3][label]
        counts = np.random.default_rng(seed).poisson(r, (12, 3000)).astype(np.uint8)
        pos = np.stack(np.meshgrid(np.arange(4), np.arange(3)), -1).reshape(-1, 2).astype(np.float32) * 300
        w = MossinkWell("x", f"{line}_MEA1_A{seed}", f"{line}_{seed}", line, CLASSES[label], "MEA1")
        return WellData(counts, np.full(12, max(r, 1e-3), np.float32), pos, True, label, w,
                        rng.normal(0, 1, 9).astype(np.float32))

    data = [well(c, f"L{c}{k}", 10 * c + k) for c in range(3) for k in range(4)]
    torch.manual_seed(0)
    enc = SpikeEncoder(d=16, depth=1, heads=2, dropout=0.0)
    ckpt = tmp_path / "enc.pt"
    torch.save({"config": enc.config, "state_dict": enc.state_dict(), "train_subjects": []}, ckpt)
    cache = build_cache(enc, data, range(len(data)), 200, "cpu")
    args = argparse.Namespace(ckpt=ckpt, lr=3e-3, steps=80, windows_per_well=4, wells_per_batch=6, log_every=1000,
                              seed=0, n_bins=200)
    train_idx, test_idx = [i for i in range(12) if i % 4], [i for i in range(12) if i % 4 == 0]
    model = train_network(data, train_idx, cache, False, args, "cpu")
    proba = predict_network(model, data, test_idx, cache, "cpu")
    assert proba.shape == (3, 3) and np.allclose(proba.sum(1), 1, atol=1e-5)
    assert proba.argmax(1).tolist() == [0, 1, 2]
