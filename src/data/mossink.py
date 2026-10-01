"""Mossink et al. 2021 (Stem Cell Reports): spike trains from human iPSC-derived neuronal networks.

Data: Mendeley Data doi:10.17632/bvt5swtc5h.1 ("Peak trains.zip", CC-BY 4.0), unpacked into
data/raw/mossink/Peak trains/. Layout:
    <line>/<mea>_Well<XY>/Well<XY>_PeakDetectionMAT_PLP2ms_RP1ms/Well<XY>_ptrain_/ptrain_<el>.mat
One .mat per electrode: a sparse `peak_train` over samples (10 kHz), nonzero where a spike was
detected (the authors' detector, +/-4.5 SD). Electrode <el> is "<column><row>" on a 4x4 grid
without its corners (12 per well), 300 um apart, Multi Channel Systems 24-well plates.

Cells are Ngn2-induced excitatory neurons (2D), recorded at 27-35 days in vitro, so there is no
age label. Lines: 10 controls (Control 6 on two laminin coatings), Kleefstra syndrome (KS1-4,
EHMT1) and MELAS (1-3, mitochondrial m.3243A>G).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from src.data.spike_format import RecordingMeta, SpikeRecording

RAW = Path("data/raw/mossink/Peak trains")
FS = 10_000.0
PITCH_UM = 300.0


def parse_line(name: str) -> dict:
    """Folder name -> line id and labels, e.g. 'Control 6_hLAM', 'KS3', 'MELAS 1', 'MELAS2'."""
    m = re.fullmatch(r"(Control|KS|MELAS)\s*(\d+)(?:_(\w+))?", name.strip())
    if not m:
        raise ValueError(f"unexpected Mossink line folder {name!r}")
    group, num, coating = m.groups()
    condition = {"Control": "control", "KS": "kleefstra", "MELAS": "melas"}[group]
    return {"line": f"{group}{num}", "condition": condition, "coating": coating}


def electrode_position(el: str) -> tuple[float, float]:
    """'23' -> column 2, row 3 -> (300, 600) um from the grid corner."""
    col, row = int(el[0]), int(el[1])
    return ((col - 1) * PITCH_UM, (row - 1) * PITCH_UM)


def well_recording(well_dir: Path) -> SpikeRecording:
    line_info = parse_line(well_dir.parent.name)
    mea, well = well_dir.name.split("_", 1)  # e.g. "15", "WellD4"
    files = sorted(well_dir.glob("*/*/ptrain_*.mat"), key=lambda p: p.stem)
    if not files:
        raise ValueError(f"{well_dir}: no ptrain files")
    spikes, pos, n_samples = [], [], 0
    for f in files:
        pt = loadmat(f)["peak_train"]
        n_samples = max(n_samples, pt.shape[0])
        spikes.append(np.unique(pt.nonzero()[0]) / FS)
        pos.append(electrode_position(f.stem.split("_")[1]))
    subject = f"{line_info['line']}{'_' + line_info['coating'] if line_info['coating'] else ''}_MEA{mea}_{well[4:]}"
    return SpikeRecording(
        spike_times=spikes,
        duration_s=n_samples / FS,
        positions_um=np.array(pos, dtype=np.float32),
        meta=RecordingMeta("mossink2021", subject, subject, "Homo sapiens", "DIV27-35", "threshold_detected",
                           str(well_dir), FS, {**line_info, "mea": mea, "well": well[4:],
                                               "detector": "authors' peak detection, 4.5 SD (PTSD)",
                                               "cells": "Ngn2-induced neurons (2D)"}),
    )
