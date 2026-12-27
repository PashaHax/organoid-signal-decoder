"""Stim event detection, artifact blanking, and unit handling."""

from datetime import datetime, timezone

import h5py
import numpy as np
from pynwb import NWBHDF5IO, NWBFile
from pynwb.ecephys import ElectricalSeries

from src.data.nwb_loader import load_nwb_recording
from src.data.preprocessing import artifact_mask, bandpass, detect_spikes, detect_stim_events

FS = 30_000.0


def stim_trace(seconds=10.0, times=(3.0, 6.0)):
    x = np.zeros((3, int(FS * seconds)), dtype=np.float32)
    for t in times:
        i = int(t * FS)
        x[:, i : i + 7] = 60.0  # biphasic pulse, ~233 us per phase
        x[:, i + 7 : i + 14] = -60.0
    return x


def test_detect_stim_events():
    ev = detect_stim_events(stim_trace(), FS)
    assert np.allclose(ev, [3.0, 6.0], atol=1e-3)


def test_blanking_removes_artifact_spikes():
    rng = np.random.default_rng(0)
    v = rng.normal(0, 10, size=(3, int(FS * 10))).astype(np.float32)
    for t in (3.0, 6.0):  # huge artifact with slow recovery
        i = int(t * FS)
        v[:, i : i + 3000] -= 5000 * np.exp(-np.arange(3000) / 300)
    filt = bandpass(v, FS)
    ev = detect_stim_events(stim_trace(), FS)
    mask = artifact_mask(filt.shape[1], FS, ev, pre_ms=2, post_ms=100)
    raw = detect_spikes(filt, FS)
    clean = detect_spikes(filt, FS, exclude=mask)
    for r, c in zip(raw, clean):
        assert len(c) < len(r)
        assert not mask[c].any()


def _write(path, unit, conversion, data):
    nwb = NWBFile(session_description="t", identifier="t",
                  session_start_time=datetime(2026, 1, 1, tzinfo=timezone.utc))
    dev = nwb.create_device(name="d")
    grp = nwb.create_electrode_group(name="g", description="g", location="x", device=dev)
    for _ in range(data.shape[1]):
        nwb.add_electrode(group=grp, location="x")
    region = nwb.create_electrode_table_region(list(range(data.shape[1])), "all")
    nwb.add_acquisition(ElectricalSeries(name="ES", data=data, electrodes=region, rate=FS,
                                         conversion=conversion))
    with NWBHDF5IO(str(path), "w") as io:
        io.write(nwb)
    # pynwb always writes unit="volts"; real files sometimes declare other units, so patch it.
    with h5py.File(path, "r+") as f:
        f["acquisition/ES/data"].attrs["unit"] = unit
    return path


def test_artifact_tail_at_the_end_of_the_blank_is_not_a_spike():
    fs = 10_000.0
    x = np.random.default_rng(0).normal(0, 1, (1, 20_000)).clip(-3, 3).astype(np.float32)
    x[0, 5_000:5_620] = -50.0  # artifact outlasting the blank by 20 samples
    x[0, 9_000:9_003] = -20.0  # a real spike
    mask = artifact_mask(20_000, fs, [0.5], pre_ms=10, post_ms=60)
    assert detect_spikes(x, fs, exclude=mask)[0].tolist() == [9_000]


def test_units_volts_become_microvolts(tmp_path):
    data = np.full((300, 2), 50e-6, dtype=np.float32)  # 50 uV stored in volts
    rec = load_nwb_recording(_write(tmp_path / "v.nwb", "volts", 1.0, data), duration_s=None)
    assert rec.unit == "uV" and np.allclose(rec.traces, 50, atol=1e-3)


def test_units_microvolts_not_rescaled(tmp_path):
    data = np.full((300, 2), 50.0, dtype=np.float32)  # already microvolts
    rec = load_nwb_recording(_write(tmp_path / "u.nwb", "microvolts", 1.0, data), duration_s=None)
    assert rec.unit == "uV" and np.allclose(rec.traces, 50, atol=1e-3)
