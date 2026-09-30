"""Check src/data/axion.py against Axion's official MATLAB loader on a real .raw file.

Loads every electrode of a few wells over a time window with Axion's LoadData
(through `matlab -batch`) and compares with AxionRawFile.well_voltage. Passes only if
every sample matches to within half an int16 step, i.e. the stored values are identical
and each electrode is mapped to the right well and position.

Usage:
    python scripts/check_axion_reader.py data/raw/kcl/raw/AP2_47plusDIV22.raw
    python scripts/check_axion_reader.py FILE --wells A1 D6 --start 100 --stop 101
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.axion import LOADER, MATLAB, AxionRawFile  # noqa: E402

MATLAB_REFERENCE = """
addpath('{loader}');
ds = AxisFile('{raw}').RawVoltageData;
wells = {{{wells}}};
V = zeros(numel(wells), 4, 4, {n});
for w = 1:numel(wells)
    for c = 1:4
        for r = 1:4
            d = ds.LoadData(wells{{w}}, sprintf('%d%d', c, r), [{start} {stop}]);
            d = d(~cellfun(@isempty, d));
            [~, v] = d{{1}}.GetTimeVoltageVector;
            V(w, c, r, :) = v(1:{n});
        end
    end
end
save('{out}', 'V', '-v7');
"""


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("--wells", nargs="+", default=["A1", "B3", "C4", "D6"])
    p.add_argument("--start", type=float, default=10.0)
    p.add_argument("--stop", type=float, default=11.0)
    args = p.parse_args()

    f = AxionRawFile(args.raw)
    n = int(round((args.stop - args.start) * f.fs))
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "ref.mat"
        script = MATLAB_REFERENCE.format(loader=LOADER, raw=args.raw.resolve(), n=n, start=args.start,
                                         stop=args.stop, out=out, wells=", ".join(f"'{w}'" for w in args.wells))
        log_path, script_path = Path(tmp) / "matlab.log", Path(tmp) / "axion_reference.m"
        script_path.write_text(script)  # -batch takes one statement; run a script file instead
        with open(log_path, "w") as log:
            done = subprocess.run([MATLAB, "-batch", f"run('{script_path}')"], stdin=subprocess.DEVNULL,
                                  stdout=log, stderr=log)
        if done.returncode:
            sys.exit(f"MATLAB failed:\n{log_path.read_text()}")
        ref = loadmat(out)["V"]

    step = abs(f.layout.voltage_scale)  # Axion's scale can be negative (inverted polarity)
    print(f"{args.raw.name}: {f.layout.n_channels} channels, {len(f.wells)} wells, {f.fs:.0f} Hz, "
          f"{f.duration_s:.1f} s, {f.layout.voltage_scale * 1e6:.4f} uV per int16 step")
    worst = -1.0
    for i, w in enumerate(args.wells):
        mine = f.well_voltage(w, args.start, args.stop)[:, :n]
        diff = max(np.abs(trace - ref[i, c - 1, r - 1]).max() for (c, r), trace in zip(f.electrodes(w), mine)) / step
        worst = max(worst, diff)
        print(f"  {w}: {len(mine)} electrodes x {n} samples, max |python - matlab| = {diff:.3f} steps, "
              f"signal std {mine.std() * 1e6:.1f} uV")
    print("PASS" if worst < 0.5 else "FAIL", f"(worst {worst:.3f} int16 steps)")
    sys.exit(0 if worst < 0.5 else 1)


if __name__ == "__main__":
    main()
