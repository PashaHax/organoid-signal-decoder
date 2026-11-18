"""API tests: NWB-only uploads, validation errors, and metrics on a synthetic recording."""

from datetime import datetime, timezone

import numpy as np
from fastapi.testclient import TestClient
from pynwb import NWBHDF5IO, NWBFile
from pynwb.ecephys import ElectricalSeries
from pynwb.file import Subject

from src.api.main import app

client = TestClient(app)
FS = 30_000.0


def make_nwb(path, seconds=12.0, n_ch=4, rate=FS, with_stim=True, with_voltage=True):
    nwb = NWBFile(
        session_description="synthetic organoid",
        identifier="t",
        session_start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        subject=Subject(subject_id="o1", species="Homo sapiens"),
    )
    dev = nwb.create_device(name="mea")
    grp = nwb.create_electrode_group(name="g", description="g", location="organoid", device=dev)
    for _ in range(n_ch):
        nwb.add_electrode(group=grp, location="organoid")
    region = nwb.create_electrode_table_region(list(range(n_ch)), "all")
    n = int(rate * seconds)
    rng = np.random.default_rng(0)
    if with_voltage:
        v = rng.normal(0, 10e-6, size=(n, n_ch)).astype(np.float32)
        for ch in range(n_ch):  # ~5 spikes/s per channel
            for i in rng.integers(0, n - 30, int(5 * seconds)):
                v[i : i + 30, ch] -= 100e-6
        nwb.add_acquisition(ElectricalSeries(name="ES", data=v, electrodes=region, rate=rate))
    if with_stim:
        s = np.zeros((n, n_ch), dtype=np.float32)
        for t in (4.0, 8.0):
            i = int(t * rate)
            s[i : i + 7], s[i + 7 : i + 14] = 0.06, -0.06
        nwb.add_acquisition(ElectricalSeries(name="ES_STIM", data=s, electrodes=region, rate=rate))
    with NWBHDF5IO(str(path), "w") as io:
        io.write(nwb)
    return path


def post(path, name=None):
    with open(path, "rb") as f:
        return client.post("/analyze", files={"file": (name or path.name, f)})


def test_health_lists_nwb_only():
    assert client.get("/health").json()["accepted_formats"] == [".nwb"]


def test_valid_nwb_returns_metrics(tmp_path):
    r = post(make_nwb(tmp_path / "rec.nwb"))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["n_channels"] == 4
    assert body["n_stim_events"] == 2
    assert np.allclose(body["stim_times_s"], [4.0, 8.0], atol=1e-3)
    assert body["active_channels"] == 4
    assert 2 < body["mean_firing_rate_hz"] < 8
    assert "Research use only" in body["notice"]


def test_rejects_non_nwb_extension(tmp_path):
    p = tmp_path / "rec.mat"
    p.write_bytes(b"not really a mat file")
    r = post(p)
    assert r.status_code == 415
    assert r.json()["error"]["code"] == "unsupported_format"
    assert "neuroconv" in r.json()["error"]["hint"].lower()


def test_rejects_fake_nwb(tmp_path):
    p = tmp_path / "fake.nwb"
    p.write_bytes(b"hello")
    r = post(p)
    assert r.status_code == 422 and r.json()["error"]["code"] == "not_nwb"


def test_rejects_nwb_without_voltage(tmp_path):
    r = post(make_nwb(tmp_path / "nov.nwb", with_voltage=False, with_stim=False))
    assert r.status_code == 422 and r.json()["error"]["code"] == "no_voltage_data"


def test_rejects_low_sampling_rate(tmp_path):
    r = post(make_nwb(tmp_path / "lfp.nwb", rate=1000.0, with_stim=False))
    assert r.status_code == 422 and r.json()["error"]["code"] == "sampling_rate_too_low"


def test_rejects_short_recording(tmp_path):
    r = post(make_nwb(tmp_path / "short.nwb", seconds=2.0, with_stim=False))
    assert r.status_code == 422 and r.json()["error"]["code"] == "recording_too_short"


def test_stimulation_summary_for_recordings_with_pulses(tmp_path):
    body = post(make_nwb(tmp_path / "stim.nwb")).json()
    s = body["stimulation"]
    assert s["n_pulses_scored"] == 2 and len(s["pulses"]) == 2
    assert np.allclose([p["time_s"] for p in s["pulses"]], [4.0, 8.0], atol=1e-3)
    assert 0 <= s["n_responded"] <= 2 and len(s["channels"]) == 4
    assert "Poisson" in s["method"]
    assert post(make_nwb(tmp_path / "nostim.nwb", with_stim=False)).json()["stimulation"] is None


def test_warns_when_no_stim_series(tmp_path):
    r = post(make_nwb(tmp_path / "nostim.nwb", with_stim=False))
    assert r.status_code == 200
    assert any("No stimulus series" in w for w in r.json()["warnings"])
