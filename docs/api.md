# API guide

Upload a raw-voltage NWB recording to get per-channel spike counts and firing rates. The API
detects stimulation events and blanks the artifacts when a supported stimulus series
(`ES_STIM`, `stim`, or `stimulus`) is found.
It does not run the age model or return burst and synchrony metrics.

> **Research use only.** Outputs are not validated for clinical or diagnostic use.

## Start the server

Use Python 3.10-3.12 (3.12 recommended). Run these commands from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn src.api.main:app --reload
```

On Windows PowerShell, replace the activation command with `.venv\Scripts\Activate.ps1`.
Keep the server running and open a second terminal for the commands below, with the same
environment activated.

The server runs at http://127.0.0.1:8000. Open http://127.0.0.1:8000/docs for the interactive
API page. There is no page at `/`, so a 404 there does not mean the server failed.

## Get a real recording

List the files first, then download the smallest one:

```bash
python scripts/download_dandi.py 001336 --list
python scripts/download_dandi.py 001336 --smallest 1
```

The manual test used published version `0.250911.2228` of DANDI:001336, *Neuromodulation in
neural organoids with shell MEAs*. To get that same version, add `--version 0.250911.2228`
to both commands. Its smallest file is 112,908,632 bytes (about 108 MiB):

```text
data/raw/dandi/001336/sub-BO2/sub-BO2_ses-BO2-W1Stim-111723-60uA233uS_ecephys.nwb
```

Recordings stay in `data/raw/`, which is gitignored. Do not commit them.

## Check health and upload

In `/docs`, expand `GET /health`, click **Try it out**, then **Execute**. It should return
HTTP 200 with:

```json
{
  "status": "ok",
  "accepted_formats": [".nwb"],
  "conversion_guide": "https://neuroconv.readthedocs.io"
}
```

Then expand `POST /analyze`, click **Try it out**, choose the downloaded file, and click
**Execute**. Wait for the response. The entire file is uploaded, even when only its first
300 seconds are analyzed.

The same requests from a terminal:

```bash
curl http://127.0.0.1:8000/health
curl -F "file=@data/raw/dandi/001336/sub-BO2/sub-BO2_ses-BO2-W1Stim-111723-60uA233uS_ecephys.nwb" http://127.0.0.1:8000/analyze
```

On Windows PowerShell, use `curl.exe` in place of `curl` in both commands. The form field
must be called `file`. Send the file as multipart form data (`-F`), not JSON.

The real upload returned HTTP 200 with this body (2026-10-12, default analysis limits). Since 2026-11-18 the
response also has a `stimulation` field (see below); for this file, which has 3 pulses, it is not `null`:

```json
{
  "filename": "sub-BO2_ses-BO2-W1Stim-111723-60uA233uS_ecephys.nwb",
  "species": "Homo sapiens",
  "n_channels": 3,
  "sampling_rate_hz": 30000.0,
  "duration_s": 78.259,
  "analyzed_s": 78.259,
  "n_stim_events": 3,
  "stim_times_s": [30.4231, 45.1274, 60.4039],
  "mean_firing_rate_hz": 1.231,
  "active_channels": 3,
  "channels": [
    {"channel": 0, "firing_rate_hz": 0.396, "n_spikes": 31},
    {"channel": 1, "firing_rate_hz": 0.179, "n_spikes": 14},
    {"channel": 2, "firing_rate_hz": 3.118, "n_spikes": 244}
  ],
  "warnings": [],
  "notice": "Research use only. Not validated for clinical or diagnostic use."
}
```

## What the result means

- `duration_s` is the full recording length. `analyzed_s` is how much was processed, at most
  300 seconds by default.
- `channels` has one entry per channel, with its zero-based index, detected spike count and
  firing rate in Hz (spikes per second of analyzed recording).
- `mean_firing_rate_hz` averages the channel rates, including silent channels.
- `active_channels` counts channels with a firing rate of at least 0.1 Hz.
- `n_stim_events` and `stim_times_s` describe detected pulses within the analyzed portion,
  with times in seconds from the recording's start.
- `warnings` explains limits such as a truncated analysis or a missing stimulus series.
  A warning can accompany a successful response.
- `stimulation` (added 2026-11-18) is `null` when no pulses were found. Otherwise it says how
  the organoid responded: spikes 50-500 ms after each pulse are compared with matched
  spontaneous windows from the same recording, and a pulse counts as `responded` when that
  many spikes would be very unlikely by chance (p < 0.01, allowing for how few baseline windows
  there are; rule changed 2026-12-27). Pulses with no stimulus-free baseline are left out and
  mentioned in `warnings`. It gives the share
  of pulses with a response, mean evoked and spontaneous spike counts, the median latency to
  the first spike (never below 50 ms, because the first 50 ms after a pulse are blanked for
  the artifact), how many pulses each channel responded to, and one entry per pulse. The
  `method` field states the rule in words. Details and the benchmark: `docs/experiments.md`
  (2026-11-18, "detecting responses to stimulation", and 2026-12-27).

The default upload limit is 2048 MiB. Both limits can be changed with `MAX_UPLOAD_MB` and
`MAX_ANALYZE_S`, set before starting the server. Increasing the analysis duration uses more
memory. The example uses the defaults.

## Rejected uploads

Create a small text file and upload it through `/docs`, or use the terminal:

```bash
python -c "from pathlib import Path; Path('data/raw/api-invalid.txt').write_text('not a recording')"
curl -i -F "file=@data/raw/api-invalid.txt" http://127.0.0.1:8000/analyze
```

Again, use `curl.exe` on Windows PowerShell. The expected status is HTTP 415. Errors have
the same `error.code`, `error.message`, and `error.hint` fields, so a client can show the
message and hint to the user.

The text upload returned:

```json
{
  "error": {
    "code": "unsupported_format",
    "message": "Only NWB files (.nwb) are accepted; got '.txt'.",
    "hint": "Convert your recording to NWB first. NeuroConv supports most MEA systems: https://neuroconv.readthedocs.io"
  }
}
```

The checks are in [`src/api/validation.py`](../src/api/validation.py), with the upload-size
check in [`src/api/main.py`](../src/api/main.py).

| Code | HTTP status | What it means | What to do |
|---|---|---|---|
| `unsupported_format` | 415 | The filename does not end in `.nwb` (case-insensitive). | Convert the recording to NWB, for example with [NeuroConv](https://neuroconv.readthedocs.io). Renaming a file does not convert it. |
| `not_nwb` | 422 | The filename ends in `.nwb`, but its contents are not HDF5. | Re-export or download the complete file again. Use HDF5-backed NWB, since Zarr-backed NWB is not supported by this API. |
| `unreadable_nwb` | 422 | The file is HDF5, but the NWB reader cannot read it. | Run `nwbinspector` on the file and fix the reported errors, or re-export it as NWB. |
| `no_voltage_data` | 422 | No raw-voltage `ElectricalSeries` was found. A spike-sorted units table alone is not enough. | Upload an NWB file with raw extracellular voltage in an `ElectricalSeries` under `acquisition`. |
| `sampling_rate_too_low` | 422 | The voltage series has no usable sampling rate, or it is below 10,000 Hz. | Upload the original full-bandwidth recording, rather than a downsampled or LFP-only export. |
| `recording_too_short` | 422 | The voltage recording is shorter than 10 seconds. | Upload a longer recording. |
| `file_too_large` | 413 | The upload exceeds `MAX_UPLOAD_MB` (2048 MiB by default). | Export a shorter recording or fewer channels. Changing `MAX_ANALYZE_S` does not reduce the upload size. |

If the `file` form field is missing, FastAPI returns HTTP 422 with a `detail` list instead
of this error object. Check that the request uses `-F "file=@..."`.

## Manual test (2026-10-12)

Tested on Windows with Python 3.12.4, against commit `28ec94f`. Both curl and the interactive
`/docs` page returned the bodies above.

| Check | Result |
|---|---|
| `GET /health` | HTTP 200, `.nwb` listed as the accepted format |
| Upload the real DANDI recording | HTTP 200, 3 channels, 3 stimulus events, no warnings |
| Upload `api-invalid.txt` | HTTP 415, `unsupported_format`, conversion hint included |

The test workspace blocked Windows named pipes used by `--reload`, so the test server ran
without reload. PyNWB's cache was redirected into `.venv` because its default cache directory
was outside the writable workspace. Neither workaround changes the API's processing or
analysis limits. The recording was downloaded through DANDI's asset endpoint, then the
repository's `--list` and `--smallest 1` commands confirmed the version, selection and file size
(`--smallest 1` skipped the already-downloaded file).

Full test suite: **106 passed**, with two SciPy deprecation warnings in the Mossink loader.
The first run had 105 passes and one failure when the random-forest test tried to create a
Windows pipe. Rerunning with `LOKY_MAX_CPU_COUNT=1` passed. Temporary files and caches were
kept inside `.venv` for this sandbox. No source or test files were changed.
