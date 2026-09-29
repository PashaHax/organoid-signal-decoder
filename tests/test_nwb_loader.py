"""NWB loader tests on a tiny synthetic file (no network needed)."""

from datetime import datetime, timezone

import numpy as np
from pynwb import NWBHDF5IO, NWBFile
from pynwb.ecephys import ElectricalSeries
from pynwb.file import Subject

from src.data.nwb_loader import inspect_nwb, load_nwb_recording, load_nwb_spikes

FS = 20_000.0


def make_nwb(path, n_ch=16, seconds=2.0):
    nwb = NWBFile(
        session_description="synthetic organoid",
        identifier="test",
        session_start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        subject=Subject(subject_id="org1", species="Homo sapiens", age="P60D"),
    )
    dev = nwb.create_device(name="MaxOne")
    grp = nwb.create_electrode_group(name="array", description="HD-MEA", location="organoid", device=dev)
    for i in range(n_ch):
        nwb.add_electrode(group=grp, location="organoid", x=float(i * 17.5), y=0.0, z=0.0)
    region = nwb.create_electrode_table_region(list(range(n_ch)), "all")
    rng = np.random.default_rng(0)
    volts = (rng.normal(0, 5e-6, size=(int(FS * seconds), n_ch))).astype(np.float32)
    nwb.add_acquisition(ElectricalSeries(name="raw", data=volts, electrodes=region, rate=FS))
    nwb.add_unit_column(name="x", description="x position (um)")
    nwb.add_unit_column(name="y", description="y position (um)")
    for u in range(3):
        nwb.add_unit(spike_times=np.sort(rng.uniform(0, seconds, 20)), x=float(u), y=0.0)
    with NWBHDF5IO(str(path), "w") as io:
        io.write(nwb)
    return path


def test_inspect(tmp_path):
    info = inspect_nwb(make_nwb(tmp_path / "a.nwb"))
    assert info["species"] == "Homo sapiens"
    assert info["n_units"] == 3
    assert info["electrical_series"][0]["n_channels"] == 16
    assert info["electrical_series"][0]["rate_hz"] == FS


def test_load_recording_window(tmp_path):
    rec = load_nwb_recording(make_nwb(tmp_path / "a.nwb"), duration_s=1.0, channels=[0, 3, 5])
    assert rec.traces.shape == (3, int(FS))
    assert rec.fs == FS
    assert 1 < rec.traces.std() < 20  # converted to microvolts


def test_load_spikes(tmp_path):
    st = load_nwb_spikes(make_nwb(tmp_path / "a.nwb"))
    assert st.n_units == 3
    assert st.positions_um.shape == (3, 2)
