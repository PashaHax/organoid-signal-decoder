"""Axion .raw reader on a synthetic file (no MATLAB needed): layout checks, channel-to-well mapping, scaling."""

import numpy as np
import pytest

from src.data.axion import AxionRawFile, well_name, well_spike_recording

FS, N, OFFSET, SCALE = 12_500.0, 25_000, 1000, 1e-7


def fake_raw(tmp_path, wells=((1, 1), (1, 2)), shuffle_seed=0):
    """Tiny file: header bytes, then int16 samples interleaved over 16 electrodes per well, channels shuffled."""
    chans = [(wr, wc, ec, er) for wr, wc in wells for ec in range(1, 5) for er in range(1, 5)]
    order = np.random.default_rng(shuffle_seed).permutation(len(chans))
    chans = [chans[i] for i in order]
    # Channel value encodes its identity so the mapping can be checked: well*1000 + col*10 + row.
    ident = np.array([(wr * 10 + wc) * 100 + ec * 10 + er for wr, wc, ec, er in chans], dtype=np.int16)
    data = np.tile(ident, (N, 1))
    data[:, 0] += np.arange(N, dtype=np.int16) % 7  # something time-varying on channel 0
    path = tmp_path / "AP9_46plusDIV15.raw"
    path.write_bytes(b"\0" * OFFSET + data.astype("<i2").tobytes())
    header = {
        "sampling_frequency": FS, "voltage_scale": SCALE, "sample_type": "Short", "sample_size_bytes": 2,
        "num_channels_per_block": len(chans), "num_samples_per_block": 1, "num_datasets_per_block": 1,
        "block_header_size": 0, "data_region_start": OFFSET, "data_region_length": data.nbytes,
        "plate_type": 0x1800001,
        "well_row": [c[0] for c in chans], "well_column": [c[1] for c in chans],
        "electrode_column": [c[2] for c in chans], "electrode_row": [c[3] for c in chans],
    }
    return path, header, data, chans


def test_channels_are_mapped_to_their_well_and_electrode(tmp_path):
    path, header, _, _ = fake_raw(tmp_path)
    f = AxionRawFile(path, header)
    assert f.wells == ["A1", "A2"] and f.fs == FS and f.duration_s == N / FS
    for w, (wr, wc) in (("A1", (1, 1)), ("A2", (1, 2))):
        v = f.well_voltage(w, 0.0, 0.01)
        el = f.electrodes(w)
        assert v.shape == (16, 125) and el.shape == (16, 2)
        expected = np.array([(wr * 10 + wc) * 100 + c * 10 + r for c, r in el])
        assert np.allclose(v.min(axis=1) / SCALE, expected)  # min: the ramp on channel 0 only adds
        assert sorted(map(tuple, el)) == [(c, r) for c in range(1, 5) for r in range(1, 5)]


def test_time_window_and_scaling(tmp_path):
    path, header, data, chans = fake_raw(tmp_path)
    f = AxionRawFile(path, header)
    j = 0  # channel 0 carries the ramp
    well = well_name(chans[j][0], chans[j][1])
    row = [tuple(e) for e in f.electrodes(well)].index((chans[j][2], chans[j][3]))
    v = f.well_voltage(well, 1.0, 1.001)[row]
    a = int(FS)
    assert np.allclose(v, data[a : a + len(v), j] * SCALE, atol=SCALE / 10)


@pytest.mark.parametrize("change", [{"sample_type": "Float", "sample_size_bytes": 4}, {"block_header_size": 8},
                                    {"num_channels_per_block": 99}, {"data_region_length": 10**12}])
def test_unsupported_layouts_are_refused(tmp_path, change):
    path, header, _, _ = fake_raw(tmp_path)
    with pytest.raises(ValueError):
        AxionRawFile(path, {**header, **change})


def test_well_spike_recording(tmp_path):
    path, header, _, _ = fake_raw(tmp_path)
    f = AxionRawFile(path, header)
    rec = well_spike_recording(f, "A2", "AP9_A2", {"cell_line": "H9"})
    assert rec.n_units == 16 and rec.meta.subject == "AP9_A2" and rec.meta.session == "AP9_46plusDIV15_A2"
    assert rec.meta.extra["cell_line"] == "H9" and rec.meta.dataset == "kcl"
    assert rec.positions_um.max() == 3 * 350.0 and rec.positions_um.min() == 0.0
    assert np.isclose(rec.duration_s, N / FS)
