"""Read NWB files (the DANDI standard) into the project's common formats.

DANDI MEA datasets come in two flavors, and this project has to handle both:
  * raw voltage     -> an ElectricalSeries in `acquisition`  -> Recording (traces)
  * spike-sorted    -> a `units` table with spike times        -> SpikeTrains

Spike times are the common denominator across datasets, so cross-dataset
harmonization happens at the SpikeTrains level (see preprocessing).

Start with `inspect_nwb(path)` on any new file to see what is actually inside.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from pynwb import NWBHDF5IO
from pynwb.ecephys import ElectricalSeries

from src.data.loader import Recording


@dataclass
class SpikeTrains:
    """Spike times per unit (or electrode), in seconds."""

    spike_times: list[np.ndarray]
    duration_s: float
    unit_ids: list = field(default_factory=list)
    positions_um: np.ndarray | None = None  # (n_units, 2) x/y on the array, if known
    source: str | None = None
    meta: dict = field(default_factory=dict)

    @property
    def n_units(self) -> int:
        return len(self.spike_times)


def _electrical_series(nwb) -> list[tuple[str, ElectricalSeries]]:
    found = [(k, v) for k, v in nwb.acquisition.items() if isinstance(v, ElectricalSeries)]
    for mod in nwb.processing.values():
        for k, v in mod.data_interfaces.items():
            if isinstance(v, ElectricalSeries):
                found.append((f"processing/{mod.name}/{k}", v))
    return found


# Scale factors to microvolts for the voltage units NWB files commonly declare.
_TO_UV = {"volts": 1e6, "volt": 1e6, "v": 1e6, "millivolts": 1e3, "mv": 1e3,
          "microvolts": 1.0, "uv": 1.0, "\u00b5v": 1.0}


def _to_microvolts(es: ElectricalSeries) -> tuple[float, str]:
    """Return (scale, unit) that turns stored values * conversion + offset into microvolts.

    NWB says `unit` should be volts, but files in the wild disagree, and some series
    (e.g. stimulation current) are not voltage at all. Unknown units are left unscaled.
    """
    raw = _declared_unit(es)
    unit = raw.strip().lower()
    if unit in _TO_UV:
        return _TO_UV[unit], "uV"
    return 1.0, raw or "unknown"


def _declared_unit(es: ElectricalSeries) -> str:
    """The unit string actually stored in the file.

    pynwb reports ElectricalSeries.unit as "volts" no matter what the file says,
    so read the attribute straight off the HDF5 dataset when we can.
    """
    attrs = getattr(es.data, "attrs", None)
    if attrs is not None and "unit" in attrs:
        u = attrs["unit"]
        return u.decode() if isinstance(u, bytes) else str(u)
    return es.unit or ""


def _rate(es: ElectricalSeries) -> float:
    if es.rate is not None:
        return float(es.rate)
    ts = es.timestamps[:2]
    return float(1.0 / (ts[1] - ts[0]))


def inspect_nwb(path: str | Path) -> dict:
    """Summarize an NWB file without loading the heavy data."""
    with NWBHDF5IO(str(path), "r", load_namespaces=True) as io:
        nwb = io.read()
        info = {
            "file": Path(path).name,
            "session_description": nwb.session_description,
            "species": getattr(nwb.subject, "species", None) if nwb.subject else None,
            "age": getattr(nwb.subject, "age", None) if nwb.subject else None,
            "subject_description": getattr(nwb.subject, "description", None) if nwb.subject else None,
            "n_electrodes": len(nwb.electrodes) if nwb.electrodes is not None else 0,
            "electrical_series": [],
            "n_units": len(nwb.units) if nwb.units is not None else 0,
            "stimulus": list(nwb.stimulus.keys()),
            "intervals": list(nwb.intervals.keys()) if nwb.intervals else [],
        }
        for name, es in _electrical_series(nwb):
            n_samples, n_ch = es.data.shape[0], (es.data.shape[1] if es.data.ndim > 1 else 1)
            rate = _rate(es)
            info["electrical_series"].append(
                {
                    "name": name,
                    "n_channels": n_ch,
                    "rate_hz": rate,
                    "duration_s": n_samples / rate,
                    "unit": _declared_unit(es),
                    "conversion": es.conversion,
                    "offset": getattr(es, "offset", 0.0),
                    "dtype": str(es.data.dtype),
                    "description": es.description,
                }
            )
    return info


def load_nwb_recording(
    path: str | Path,
    series: str | None = None,
    start_s: float = 0.0,
    duration_s: float | None = 60.0,
    channels: list[int] | None = None,
) -> Recording:
    """Load a slice of raw voltage. Defaults to the first 60 s because HD-MEA files are huge."""
    with NWBHDF5IO(str(path), "r", load_namespaces=True) as io:
        nwb = io.read()
        all_series = dict(_electrical_series(nwb))
        if not all_series:
            raise ValueError(f"{path} has no raw ElectricalSeries. Try load_nwb_spikes() instead.")
        es = all_series[series] if series else next(iter(all_series.values()))
        fs = _rate(es)
        i0 = int(start_s * fs)
        i1 = es.data.shape[0] if duration_s is None else min(es.data.shape[0], i0 + int(duration_s * fs))
        # NWB stores (time, channels); lazy h5py slicing only reads the window we ask for.
        data = es.data[i0:i1] if channels is None else es.data[i0:i1, sorted(channels)]
        conversion = es.conversion or 1.0
        offset = getattr(es, "offset", 0.0) or 0.0
        scale, unit = _to_microvolts(es)
        traces = ((np.asarray(data, dtype=np.float64) * conversion + offset) * scale).T.astype(np.float32)
        ch_ids = sorted(channels) if channels is not None else list(range(traces.shape[0]))
    return Recording(traces=traces, fs=fs, channel_ids=ch_ids, source=str(path), unit=unit)


def load_nwb_spikes(path: str | Path) -> SpikeTrains:
    """Load spike-sorted units (spike times in seconds) plus array positions when available."""
    with NWBHDF5IO(str(path), "r", load_namespaces=True) as io:
        nwb = io.read()
        if nwb.units is None or len(nwb.units) == 0:
            raise ValueError(f"{path} has no units table. Try load_nwb_recording() and detect spikes.")
        units = nwb.units
        spike_times = [np.asarray(units.get_unit_spike_times(i), dtype=np.float64) for i in range(len(units))]
        cols = set(units.colnames)
        positions = None
        for xcol, ycol in (("x", "y"), ("x_pos", "y_pos"), ("rel_x", "rel_y"), ("location_x", "location_y")):
            if xcol in cols and ycol in cols:
                positions = np.column_stack([units[xcol][:], units[ycol][:]]).astype(np.float32)
                break
        last = max((st[-1] for st in spike_times if st.size), default=0.0)
        return SpikeTrains(
            spike_times=spike_times,
            duration_s=float(last),
            unit_ids=list(units.id[:]),
            positions_um=positions,
            source=str(path),
            meta={"species": getattr(nwb.subject, "species", None) if nwb.subject else None},
        )
