"""The shared spike-train format every dataset is converted into.

Why spike trains: they are the one representation every dataset can produce.
DANDI:001603 ships curated spike-sorted units; DANDI:001336 ships raw voltage that
we threshold ourselves. Both end up as a SpikeRecording, saved as one .npz file.

A SpikeRecording holds:
  * spike times (seconds) for each unit or electrode (ragged: counts differ)
  * optional x/y positions in micrometers
  * where it came from: dataset, subject (= organoid), session, species, age
  * how spikes were obtained: "curated_units", "curated_units_binned", or "threshold_detected"
  * stimulation pulse times, if any

Usage:
    rec = spike_recording_from_nwb("data/raw/dandi/001603/sub-HO3/....nwb")
    rec.save("data/processed/spikes/001603/sub-HO3/....npz")
    rec = SpikeRecording.load(".../....npz")
    counts = rec.bin(bin_ms=10)          # (n_units, n_bins) spike counts
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from pynwb import NWBHDF5IO

from src.data.nwb_loader import _electrical_series, _rate, _to_microvolts
from src.data.preprocessing import bandpass, detect_spikes, detect_stim_events, artifact_mask

FORMAT_VERSION = 1
STIM_SERIES_NAMES = ("ES_STIM", "stim", "stimulus")
BINNED_RASTER_SERIES_NAME = "t_spk_mat"


@dataclass
class RecordingMeta:
    dataset: str  # e.g. "001603"
    subject: str  # organoid ID, e.g. "sub-HO3". Leave-one-organoid-out splits on this.
    session: str  # file stem
    species: str | None = None
    age: str | None = None
    source_kind: str = "curated_units"  # or "curated_units_binned", "threshold_detected"
    source_file: str | None = None
    fs_original: float | None = None  # sampling rate of the raw data, if known
    extra: dict = field(default_factory=dict)


@dataclass
class SpikeRecording:
    spike_times: list[np.ndarray]  # seconds, one array per unit/electrode, sorted
    duration_s: float
    meta: RecordingMeta
    positions_um: np.ndarray | None = None  # (n_units, 2)
    stim_times_s: np.ndarray = field(default_factory=lambda: np.empty(0))

    def __post_init__(self) -> None:
        # Some files pad spike-time arrays with NaN; drop anything non-finite.
        self.spike_times = [np.sort(a[np.isfinite(a)]) for a in (np.asarray(s, dtype=np.float64) for s in self.spike_times)]
        self.stim_times_s = np.asarray(self.stim_times_s, dtype=np.float64)
        if self.positions_um is not None:
            self.positions_um = np.asarray(self.positions_um, dtype=np.float32)
            if self.positions_um.shape != (self.n_units, 2):
                raise ValueError(f"positions shape {self.positions_um.shape} != ({self.n_units}, 2)")

    # ---- summary -----------------------------------------------------------------
    @property
    def n_units(self) -> int:
        return len(self.spike_times)

    @property
    def n_spikes(self) -> int:
        return int(sum(len(s) for s in self.spike_times))

    def firing_rates(self) -> np.ndarray:
        return np.array([len(s) / self.duration_s for s in self.spike_times]) if self.duration_s else np.zeros(0)

    def content_hash(self) -> str:
        """Fingerprint of the spike trains only. 001603 uploads some recordings several times under different session names."""
        counts = np.array([len(s) for s in self.spike_times], dtype=np.int64)
        flat = np.concatenate(self.spike_times) if self.n_spikes else np.empty(0)
        return hashlib.sha1(counts.tobytes() + flat.astype(np.float64).tobytes()).hexdigest()[:16]

    # ---- conversion ----------------------------------------------------------------
    def bin(self, bin_ms: float = 10.0, t_start: float = 0.0, t_stop: float | None = None) -> np.ndarray:
        """Spike counts per unit in fixed bins: shape (n_units, n_bins). This is the harmonized grid."""
        t_stop = self.duration_s if t_stop is None else t_stop
        width = bin_ms / 1000.0
        n_bins = int(np.floor((t_stop - t_start) / width))
        out = np.zeros((self.n_units, max(n_bins, 0)), dtype=np.float32)
        for i, st in enumerate(self.spike_times):
            idx = np.floor((st[(st >= t_start) & (st < t_start + n_bins * width)] - t_start) / width).astype(int)
            np.add.at(out[i], idx, 1)
        return out

    # ---- storage (ragged spike times stored as one flat array + offsets) ------------
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        counts = np.array([len(s) for s in self.spike_times], dtype=np.int64)
        np.savez_compressed(
            path,
            format_version=FORMAT_VERSION,
            spikes_flat=np.concatenate(self.spike_times) if self.n_spikes else np.empty(0),
            offsets=np.concatenate(([0], np.cumsum(counts))),
            duration_s=self.duration_s,
            positions_um=self.positions_um if self.positions_um is not None else np.empty((0, 2)),
            stim_times_s=self.stim_times_s,
            meta_json=json.dumps(asdict(self.meta)),
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "SpikeRecording":
        z = np.load(path, allow_pickle=False)
        if int(z["format_version"]) != FORMAT_VERSION:
            raise ValueError(f"{path}: format version {int(z['format_version'])}, expected {FORMAT_VERSION}")
        flat, off = z["spikes_flat"], z["offsets"]
        spikes = [flat[off[i] : off[i + 1]] for i in range(len(off) - 1)]
        pos = z["positions_um"]
        return cls(
            spike_times=spikes,
            duration_s=float(z["duration_s"]),
            meta=RecordingMeta(**json.loads(str(z["meta_json"]))),
            positions_um=pos if len(pos) else None,
            stim_times_s=z["stim_times_s"],
        )


# ---- building from NWB ---------------------------------------------------------------

def _ids_from_path(path: Path) -> tuple[str, str]:
    """(dataset, subject) from .../dandi/<dataset>/sub-XXX/<file>.nwb, with fallbacks."""
    parts = path.parts
    dataset = next((p for p in parts if re.fullmatch(r"\d{6}", p)), "unknown")
    subject = next((p for p in reversed(parts[:-1]) if p.startswith("sub-")), None)
    if subject is None:
        m = re.match(r"(sub-[^_]+)", path.name)
        subject = m.group(1) if m else path.stem
    return dataset, subject


def _binned_raster_from_nwb(nwb):
    """Find a binned spike-raster TimeSeries stashed in a processing module.

    Some 001603 mouse subjects (sub-MO1..MO9) ship no `units` table and no raw
    voltage; instead they have a processing module with a `t_spk_mat` TimeSeries:
    a (n_bins, n_units) binary array, 1 = at least one spike fell in that bin.
    """
    for mod in nwb.processing.values():
        ts = mod.data_interfaces.get(BINNED_RASTER_SERIES_NAME)
        if ts is not None:
            return ts
    return None


def _channel_blocks(data, max_bytes: float = 1e9):
    """Yield (n_samples, k) blocks of channels, k matching the file's chunk width when it has one.

    Compressed NWB files (e.g. DANDI:001872, chunks of 64 channels) would otherwise be
    decompressed once per channel; contiguous files just get a block size that fits in memory.
    """
    if data.ndim == 1:
        yield np.asarray(data[:])[:, None]
        return
    n, n_ch = data.shape
    chunks = getattr(data, "chunks", None)
    fits = max(1, int(max_bytes // (n * data.dtype.itemsize)))
    width = min(chunks[1], fits) if chunks else min(64, fits)
    for c0 in range(0, n_ch, width):
        yield np.asarray(data[:, c0 : c0 + width])


def _positions_from_electrodes(es, n_ch: int) -> np.ndarray | None:
    try:
        df = es.electrodes.to_dataframe()
        for xcol, ycol in (("x", "y"), ("rel_x", "rel_y"), ("x_pos", "y_pos")):
            if xcol in df and ycol in df:
                pos = df[[xcol, ycol]].to_numpy(dtype=np.float32)
                if pos.shape[0] == n_ch and np.isfinite(pos).all():
                    return pos
    except Exception:
        pass
    return None


def spike_recording_from_nwb(
    path: str | Path,
    dataset: str | None = None,
    subject: str | None = None,
    k: float = 5.0,
    pre_ms: float = 10.0,
    post_ms: float = 50.0,
) -> SpikeRecording:
    """Convert one NWB file. Uses curated units when present; otherwise detects spikes from raw voltage.

    Raw data is processed one electrode at a time so multi-GB files fit in memory.
    """
    path = Path(path)
    ds_id, sub_id = _ids_from_path(path)
    dataset, subject = dataset or ds_id, subject or sub_id

    with NWBHDF5IO(str(path), "r", load_namespaces=True) as io:
        nwb = io.read()
        species = getattr(nwb.subject, "species", None) if nwb.subject else None
        age = getattr(nwb.subject, "age", None) if nwb.subject else None
        extra = {"session_description": nwb.session_description}

        # Case 1: curated / sorted units.
        if nwb.units is not None and len(nwb.units) > 0:
            units = nwb.units
            spikes = [np.asarray(units.get_unit_spike_times(i), dtype=np.float64) for i in range(len(units))]
            spikes = [a[np.isfinite(a)] for a in spikes]
            cols = set(units.colnames)
            pos = None
            for xcol, ycol in (("x", "y"), ("x_pos", "y_pos"), ("rel_x", "rel_y"), ("location_x", "location_y")):
                if xcol in cols and ycol in cols:
                    pos = np.column_stack([units[xcol][:], units[ycol][:]]).astype(np.float32)
                    break
            # Duration: the file does not store it for units-only data, so use the last spike.
            duration = float(max((s[-1] for s in spikes if s.size), default=0.0))
            extra["duration_estimated_from_last_spike"] = True
            return SpikeRecording(
                spike_times=spikes,
                duration_s=duration,
                positions_um=pos,
                meta=RecordingMeta(dataset, subject, path.stem, species, age, "curated_units", str(path), None, extra),
            )

        # Case 2: no units table, but a binned spike raster (e.g. 001603 sub-MO1..MO9).
        raster = _binned_raster_from_nwb(nwb)
        if raster is not None:
            data = np.asarray(raster.data[:])
            rate = float(raster.rate) if raster.rate else _rate(raster)
            start = float(raster.starting_time or 0.0)
            spikes = [np.flatnonzero(data[:, c]) / rate + start for c in range(data.shape[1])]
            duration = data.shape[0] / rate + start
            extra["binned_raster_series"] = raster.name
            extra["binned_raster_bin_width_s"] = 1.0 / rate
            extra["duration_estimated_from_last_spike"] = False
            return SpikeRecording(
                spike_times=spikes,
                duration_s=duration,
                positions_um=None,
                meta=RecordingMeta(dataset, subject, path.stem, species, age, "curated_units_binned", str(path), rate, extra),
            )

        # Case 3: raw voltage -> threshold detection with stim artifact blanking.
        series = dict(_electrical_series(nwb))
        stim_name = next((n for n in series if n in STIM_SERIES_NAMES), None)
        volt_names = [n for n in series if n != stim_name]
        if not volt_names:
            raise ValueError(f"{path}: no units table, no binned raster, and no raw voltage series")
        es = max((series[n] for n in volt_names), key=lambda s: s.data.shape[1] if s.data.ndim > 1 else 1)
        fs = _rate(es)
        n_samples = es.data.shape[0]
        n_ch = es.data.shape[1] if es.data.ndim > 1 else 1

        stim_times = np.empty(0)
        if stim_name:
            st = series[stim_name]
            mag = np.zeros(st.data.shape[0], dtype=np.float32)
            for c in range(st.data.shape[1] if st.data.ndim > 1 else 1):
                col = st.data[:, c] if st.data.ndim > 1 else st.data[:]
                np.maximum(mag, np.abs(np.asarray(col, dtype=np.float32)), out=mag)
            stim_times = detect_stim_events(mag[None, :], _rate(st))
        mask = artifact_mask(n_samples, fs, stim_times, pre_ms, post_ms)

        conversion = es.conversion or 1.0
        offset = getattr(es, "offset", 0.0) or 0.0
        scale, _ = _to_microvolts(es)
        spikes = []
        for block in _channel_blocks(es.data):
            for col in block.T:
                trace = ((col.astype(np.float64) * conversion + offset) * scale).astype(np.float32)[None, :]
                idx = detect_spikes(bandpass(trace, fs), fs, k=k, exclude=mask)[0]
                spikes.append(idx / fs)

        extra.update({"voltage_series": es.name, "stim_series": stim_name, "threshold_k": k,
                      "blank_pre_ms": pre_ms, "blank_post_ms": post_ms})
        return SpikeRecording(
            spike_times=spikes,
            duration_s=n_samples / fs,
            positions_um=_positions_from_electrodes(es, n_ch),
            stim_times_s=stim_times,
            meta=RecordingMeta(dataset, subject, path.stem, species, age, "threshold_detected", str(path), fs, extra),
        )
