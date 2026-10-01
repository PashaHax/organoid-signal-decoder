"""Shared spike-train format: round-trip, binning, and conversion from both NWB flavors."""

from datetime import datetime, timezone

import numpy as np
from pynwb import NWBHDF5IO, NWBFile, TimeSeries
from pynwb.ecephys import ElectricalSeries
from pynwb.file import Subject

from src.data.spike_format import RecordingMeta, SpikeRecording, spike_recording_from_nwb

FS = 30_000.0


def _nwb(species="Homo sapiens"):
    return NWBFile(
        session_description="t", identifier="t",
        session_start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        subject=Subject(subject_id="x", species=species, age="P6M"),
    )


def curated_file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    nwb = _nwb()
    nwb.add_unit_column(name="x_pos", description="x")
    nwb.add_unit_column(name="y_pos", description="y")
    rng = np.random.default_rng(0)
    for u in range(5):
        nwb.add_unit(spike_times=np.sort(rng.uniform(0, 60, 30)), x_pos=17.5 * u, y_pos=35.0)
    with NWBHDF5IO(str(path), "w") as io:
        io.write(nwb)
    return path


def binned_raster_file(path, n_bins=5000, n_units=6):
    """001603 sub-MO1..MO9 style: no units table, a binned spike raster instead."""
    path.parent.mkdir(parents=True, exist_ok=True)
    nwb = _nwb(species="Mus musculus")
    rng = np.random.default_rng(2)
    data = (rng.random((n_bins, n_units)) < 0.02).astype(np.uint8)
    ts = TimeSeries(
        name="t_spk_mat",
        data=data,
        unit="1",
        rate=1000.0,
        starting_time=0.0,
        description="Binned spike raster derived from `t_spk_mat`.",
    )
    mod = nwb.create_processing_module(name="curated_binning", description="binned spikes")
    mod.add(ts)
    with NWBHDF5IO(str(path), "w") as io:
        io.write(nwb)
    return path, data


def raw_file(path, seconds=12.0, n_ch=4):
    path.parent.mkdir(parents=True, exist_ok=True)
    nwb = _nwb()
    dev = nwb.create_device(name="d")
    grp = nwb.create_electrode_group(name="g", description="g", location="x", device=dev)
    for c in range(n_ch):
        nwb.add_electrode(group=grp, location="x", x=float(c * 100), y=0.0, z=0.0)
    region = nwb.create_electrode_table_region(list(range(n_ch)), "all")
    n = int(FS * seconds)
    rng = np.random.default_rng(1)
    v = rng.normal(0, 10e-6, (n, n_ch)).astype(np.float32)
    s = np.zeros((n, n_ch), np.float32)
    for t in (4.0, 8.0):  # stim pulse + big artifact
        i = int(t * FS)
        v[i : i + 3000] += (5e-3 * np.exp(-np.arange(3000) / 300))[:, None]
        s[i : i + 7], s[i + 7 : i + 14] = 0.06, -0.06
    for c in range(n_ch):
        for i in rng.integers(0, n - 30, 40):
            v[i : i + 30, c] -= 100e-6
    nwb.add_acquisition(ElectricalSeries(name="ES", data=v, electrodes=region, rate=FS))
    nwb.add_acquisition(ElectricalSeries(name="ES_STIM", data=s, electrodes=region, rate=FS))
    with NWBHDF5IO(str(path), "w") as io:
        io.write(nwb)
    return path


def test_roundtrip_and_bin(tmp_path):
    rec = SpikeRecording(
        spike_times=[np.array([0.001, 0.015, 0.5]), np.array([]), np.array([0.999])],
        duration_s=1.0,
        meta=RecordingMeta("000000", "sub-A", "s1"),
        positions_um=np.zeros((3, 2)),
        stim_times_s=np.array([0.25]),
    )
    back = SpikeRecording.load(rec.save(tmp_path / "r.npz"))
    assert back.n_units == 3 and back.n_spikes == 4
    assert np.allclose(back.spike_times[0], [0.001, 0.015, 0.5])
    assert back.spike_times[1].size == 0
    assert back.meta.subject == "sub-A"
    b = back.bin(bin_ms=10)
    assert b.shape == (3, 100)
    assert b[0, 0] == 1 and b[0, 1] == 1 and b[0, 50] == 1 and b[2, 99] == 1


def test_from_curated_units(tmp_path):
    f = curated_file(tmp_path / "001603" / "sub-HO9" / "sub-HO9_ses-1.nwb")
    rec = spike_recording_from_nwb(f)
    assert rec.meta.source_kind == "curated_units"
    assert (rec.meta.dataset, rec.meta.subject) == ("001603", "sub-HO9")
    assert rec.n_units == 5 and rec.positions_um.shape == (5, 2)
    assert rec.meta.species == "Homo sapiens"


def test_from_binned_raster(tmp_path):
    f, data = binned_raster_file(tmp_path / "001603" / "sub-MO1" / "sub-MO1_ses-1.nwb")
    rec = spike_recording_from_nwb(f)
    assert rec.meta.source_kind == "curated_units_binned"
    assert (rec.meta.dataset, rec.meta.subject) == ("001603", "sub-MO1")
    assert rec.meta.species == "Mus musculus"
    assert rec.n_units == data.shape[1]
    assert rec.positions_um is None
    assert np.isclose(rec.duration_s, data.shape[0] / 1000.0)
    for c, st in enumerate(rec.spike_times):
        assert st.size == data[:, c].sum()
        assert np.allclose(st, np.flatnonzero(data[:, c]) / 1000.0)


def test_from_raw_with_stim(tmp_path):
    f = raw_file(tmp_path / "001336" / "sub-BO9" / "sub-BO9_ses-x.nwb")
    rec = spike_recording_from_nwb(f)
    assert rec.meta.source_kind == "threshold_detected"
    assert rec.n_units == 4
    assert np.allclose(rec.stim_times_s, [4.0, 8.0], atol=1e-3)
    assert rec.positions_um.shape == (4, 2)
    for st in rec.spike_times:  # nothing detected inside the blanked artifact windows
        for t in rec.stim_times_s:
            assert not np.any((st >= t - 0.010) & (st < t + 0.050))
    rates = rec.firing_rates()
    assert np.all((rates > 1) & (rates < 6))  # ~3.3 Hz injected


def test_nan_padded_spike_times_are_dropped():
    rec = SpikeRecording(
        spike_times=[np.array([0.1, np.nan, 0.5]), np.array([np.nan])],
        duration_s=1.0,
        meta=RecordingMeta("000000", "sub-A", "s1"),
    )
    assert rec.n_spikes == 2 and rec.spike_times[1].size == 0


def test_channel_blocks_cover_every_channel_once(tmp_path):
    import h5py
    from src.data.spike_format import _channel_blocks
    x = np.arange(1000 * 150, dtype=np.uint16).reshape(1000, 150)
    with h5py.File(tmp_path / "d.h5", "w") as f:
        f.create_dataset("chunked", data=x, chunks=(100, 64), compression="gzip")
        f.create_dataset("plain", data=x)
        for name, widths in (("chunked", [64, 64, 22]), ("plain", [64, 64, 22])):
            blocks = list(_channel_blocks(f[name]))
            assert [b.shape[1] for b in blocks] == widths
            assert np.array_equal(np.hstack(blocks), x)
        small = list(_channel_blocks(f["plain"], max_bytes=1000 * 2 * 10))  # memory cap: 10 channels per block
        assert all(b.shape[1] <= 10 for b in small) and np.array_equal(np.hstack(small), x)
