"""New-lab (Trujillo 2019) test pieces on synthetic data: conversion, KCL-shaped sub-grids, blind ids, measures."""

import csv
import importlib.util
from pathlib import Path

import h5py
import numpy as np
from scipy import io

from src.data.spike_format import RecordingMeta, SpikeRecording
from src.training.new_lab import GAP_BINS, evaluate, pair_table, recordings, subgrid_pieces, subgrids

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("convert_trujillo", ROOT / "scripts" / "convert_trujillo.py")
convert_trujillo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(convert_trujillo)


def test_subgrids_use_every_channel_once_at_twice_the_pitch():
    groups = subgrids()
    assert len(groups) == 4 and all(len(g) == 16 for g in groups)
    assert sorted(np.concatenate(groups).tolist()) == list(range(64))
    pos = convert_trujillo.grid_positions()
    for g in groups:
        xs, ys = np.unique(pos[g, 0]), np.unique(pos[g, 1])
        assert len(xs) == len(ys) == 4 and np.allclose(np.diff(xs), 400) and np.allclose(np.diff(ys), 400)


def test_pieces_are_kcl_shaped():
    rng = np.random.default_rng(0)
    rec = SpikeRecording([np.sort(rng.uniform(0, 650, 100)) for _ in range(64)], 650.0,
                         RecordingMeta("trujillo2019", "trujillo_well05", "recx_well05"), convert_trujillo.grid_positions())
    pieces = subgrid_pieces(rec)
    assert len(pieces) == 4 * 2  # 4 sub-grids x two whole 300 s pieces (the last 50 s are dropped, as in 001872)
    assert all(p.n_units == 16 and p.duration_s == 300.0 and p.positions_um.min() == 0 for p in pieces)
    short = SpikeRecording([t[t < 240] for t in rec.spike_times], 240.0, rec.meta, rec.positions_um)
    pieces = subgrid_pieces(short)  # most real recordings are about 240 s: one piece each, with its true length
    assert len(pieces) == 4 and all(p.duration_s == 240.0 for p in pieces)
    assert sum(p.n_spikes for p in pieces) == short.n_spikes


def test_converter_writes_blind_ids_and_keeps_ages_apart(tmp_path):
    fs = convert_trujillo.FS
    t_s = np.arange(int(10 * fs)) / fs
    spikes = np.empty((12, 64), dtype=object)
    for w in range(12):
        for ch in range(64):
            spikes[w, ch] = np.array([1, 12_501, 25_001], dtype=float) if (w, ch) == (4, 9) else np.array([], dtype=float)
    mat = tmp_path / "LFP_Sp_160803.mat"
    io.savemat(mat, {"spikes": spikes, "t_s": t_s, "LFP": np.zeros(3)})
    rows = convert_trujillo.convert_file(mat, tmp_path / "out")
    assert len(rows) == 8 and rows[0]["day"] == 3 and rows[0]["date"] == "2016-08-03"
    assert all("160803" not in r["session"] and "2016" not in r["session"] for r in rows)
    rec = SpikeRecording.load(tmp_path / "out" / rows[0]["subject"] / f"{rows[0]['session']}.npz")
    assert rec.meta.age is None and rec.meta.extra["threshold_k"] == 5.5 and rec.n_units == 64
    assert np.allclose(rec.spike_times[9], [0.0, 1.0, 2.0]) and abs(rec.duration_s - 10.0) < 1e-9
    assert [s for s, *_ in recordings(tmp_path / "out")] == sorted(r["session"] for r in rows)


def test_converter_reads_matlab_v73_cells(tmp_path):
    # the Zenodo files are HDF5: spikes is a (channel, well) array of references, empty cells flagged
    path = tmp_path / "LFP_Sp_160810.mat"
    with h5py.File(path, "w") as f:
        refs = f.create_group("#refs#")
        empty = refs.create_dataset("e", data=np.zeros(2, np.uint64))
        empty.attrs["MATLAB_empty"] = np.uint8(1)
        full = refs.create_dataset("s", data=np.array([[1.0, 12_501.0]]))
        cells = np.full((64, 12), empty.ref, dtype=h5py.ref_dtype)
        cells[9, 4] = full.ref
        f.create_dataset("spikes", data=cells)
        f.create_dataset("t_s", data=(np.arange(int(5 * convert_trujillo.FS)) / convert_trujillo.FS)[None])
    by_well, t_s = convert_trujillo.read_mat(path)
    assert len(by_well) == 12 and len(by_well[0]) == 64 and by_well[0][0].size == 0
    assert np.allclose(convert_trujillo.spike_seconds(by_well[4][9], t_s), [0.0, 1.0])


def scored_wells(days, rate_by_day, n_wells=3):
    out = {}
    for w in range(n_wells):
        for d in days:
            out[f"r{d}_w{w}"] = {"subject": f"well{w}", "n_active": 20,
                                 "scores": {"logreg": rate_by_day(d), "net_seed0": -rate_by_day(d)}}
    return out


def test_pairs_skip_gaps_under_a_week_and_measures_follow_the_rules():
    days = [0, 3, 10, 40, 140]
    scored = scored_wells(days, lambda d: float(d))
    ages = {s: int(s[1:].split("_")[0]) for s in scored}
    pairs = pair_table(scored, ages, "logreg")
    assert len(pairs) == 3 * 9 and all(p["gap"] >= 7 for p in pairs)  # 10 pairs per well minus the 0/3 pair
    res = evaluate(scored, ages, ["logreg", "net_seed0"])
    assert res["logreg"]["pair_accuracy"] == 1.0 and res["logreg"]["transfers"]
    assert res["net_seed0"]["pair_accuracy"] == 0.0 and not res["net_seed0"]["beats_bar"]
    assert set(res["logreg"]["by_gap"]) == set(GAP_BINS) and res["logreg"]["accuracy_by_coverage"]["1.0"] == 1.0
    assert 0 <= res["net_seed0"]["ece"] <= 1
