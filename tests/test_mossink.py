"""Mossink et al. 2021 spike-train reader on a synthetic well folder."""

import numpy as np
import pytest
from scipy.io import savemat
from scipy.sparse import csc_matrix

from src.data.mossink import electrode_position, parse_line, well_recording


def test_parse_line():
    assert parse_line("Control 6_hLAM") == {"line": "Control6", "condition": "control", "coating": "hLAM"}
    assert parse_line("KS3") == {"line": "KS3", "condition": "kleefstra", "coating": None}
    assert parse_line("MELAS2")["condition"] == parse_line("MELAS 1")["condition"] == "melas"
    with pytest.raises(ValueError):
        parse_line("Patient X")


def test_electrode_grid():
    assert electrode_position("12") == (0.0, 300.0)
    assert electrode_position("43") == (900.0, 600.0)


def test_well_recording(tmp_path):
    well = tmp_path / "KS2" / "15_WellD4"
    d = well / "WellD4_PeakDetectionMAT_PLP2ms_RP1ms" / "WellD4_ptrain_"
    d.mkdir(parents=True)
    n = 60_000  # 6 s at 10 kHz
    for el, idx in (("21", [100, 5000, 59_999]), ("34", [])):
        pt = np.zeros((n, 2))
        pt[idx, 0] = 1.5e7  # amplitudes in column 0, like the real files
        savemat(d / f"ptrain_{el}.mat", {"peak_train": csc_matrix(pt), "artifact": np.zeros((0, 0), np.uint8)})
    rec = well_recording(well)
    assert rec.meta.subject == "KS2_MEA15_D4" and rec.meta.extra["condition"] == "kleefstra"
    assert rec.n_units == 2 and np.isclose(rec.duration_s, 6.0)
    assert np.allclose(rec.spike_times[0], [0.01, 0.5, 5.9999]) and rec.spike_times[1].size == 0
    assert np.allclose(rec.positions_um, [[300, 0], [600, 900]])
