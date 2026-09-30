# Open tasks

Self-contained tasks anyone on the team can pick up. Each one produces something concrete for the repo.

## How to work on a task

1. Put your name next to the task in the group chat so two people don't take the same one.
2. Make a branch: `git checkout -b yourname/task-name`
3. Only touch the files listed under **Files** for your task. Don't edit `src/data/` or `src/models/`; that code is changing a lot right now.
4. Run `pytest` before pushing. It should still pass.
5. Push your branch and open a pull request on GitHub. Don't push straight to `main`.

---

## 1. Literature notes

**Time:** 3-5 hours · **Coding:** none

Read the papers behind our datasets and write a one-page summary of each, so the team (and the final report) has the background in one place.

Papers:
- Sharf et al. 2022, *Functional neuronal circuitry and oscillatory dynamics in human brain organoids*, Nature Communications
- The paper behind DANDI:001336 (*Neuromodulation in neural organoids with shell MEAs*; the dataset page on dandiarchive.org links it)
- The paper behind DANDI:001603 (*Preconfigured neuronal firing sequences in human brain organoids*, Nature Neuroscience)

For each paper, answer:
- What question were they trying to answer?
- What organoids and recording hardware did they use (electrode count, sampling rate)?
- What did they find, in 2-3 sentences?
- One thing that matters for our project (a preprocessing step, a metric, a known problem)

**Files:** `docs/literature.md`
**Done when:** all three papers summarized, each with a citation and link.

---

## 2. Glossary

**Time:** 2-3 hours · **Coding:** none

Write a plain-English glossary for someone who has never seen neuroscience data. Aim for 20-25 terms, 1-3 sentences each.

Start with: organoid, MEA, HD-MEA, electrode, channel, sampling rate, spike, action potential, firing rate, burst, network burst, synchrony, bandpass filter, threshold detection, stimulation artifact, evoked response, spontaneous activity, NWB, DANDI, spike sorting, held-out test set, leave-one-out cross-validation, self-supervised pretraining, out-of-distribution.

**Files:** `docs/glossary.md`
**Done when:** every term above is defined, in alphabetical order.

---

## 3. API guide and manual test

**Time:** 2-4 hours · **Coding:** minimal

Run the API on your machine, test it with a real recording, and write a guide for using it.

1. Download a real file: `python scripts/download_dandi.py 001336 --smallest 1`
2. Start the server: `uvicorn src.api.main:app --reload`
3. Open http://127.0.0.1:8000/docs, try `/health`, then upload the file to `/analyze`
4. Also try uploading something that should be rejected (a `.txt` or `.csv` file) and note the error

Write the guide with:
- How to start the server
- A `curl` example for `/analyze` and the real response you got
- A table of the error codes (`unsupported_format`, `not_nwb`, `no_voltage_data`, `sampling_rate_too_low`, `recording_too_short`, `file_too_large`), with what each one means and how a user fixes it (see `src/api/validation.py`)

**Files:** `docs/api.md` (screenshots can go in `docs/img/`)
**Done when:** someone new could follow the guide and get a response.

---

## 4. Automatic tests on GitHub (CI)

**Time:** 1-3 hours · **Coding:** a little YAML

Set up GitHub Actions so `pytest` runs automatically on every push and pull request. Then we see a green check or a red X on every PR.

- Use Python 3.12 on `ubuntu-latest`
- Install with `pip install -r requirements.txt`
- Run `pytest`
- Tip: install the CPU-only PyTorch first to save a few GB of download:
  `pip install torch --index-url https://download.pytorch.org/whl/cpu`
- Add the status badge to the top of `README.md`

**Files:** `.github/workflows/tests.yml`, `README.md` (badge line only)
**Done when:** a PR shows a green check from the workflow.

---

## 5. Frontend starter

**Time:** 4-8 hours · **Coding:** React

Create the first version of the web app in `frontend/`. It doesn't need to look good yet; it just needs to talk to the API.

1. Create a Vite + React app inside `frontend/` (`npm create vite@latest`)
2. A header with the project name and the "Research use only" notice
3. A status indicator that calls `GET http://127.0.0.1:8000/health` and shows whether the API is up
4. A file picker that uploads a `.nwb` file to `POST /analyze` and shows the response
5. Show errors nicely: the API returns `{"error": {"code", "message", "hint"}}`, so display the message and hint

The API already allows requests from `http://localhost:5173` (the Vite dev server).

**Files:** everything inside `frontend/` (make sure `node_modules/` stays out of git)
**Done when:** you can upload a real NWB file in the browser and see the channel count and firing rates.

---

## 6. Extra unit tests for preprocessing helpers

**Time:** 2-3 hours · **Coding:** Python

Add tests for helper functions that don't have their own tests yet. Tests only; don't change the functions. If you think you found a bug, write it up in your PR description.

Functions in `src/data/preprocessing.py`:
- `bin_spike_trains`: spikes land in the right bins; spikes past the end are dropped
- `make_windows`: correct output shape; a recording shorter than one window returns an empty array
- `extract_features`: output shape is `(n_windows, 5)`; an all-zero window doesn't produce NaN
- `artifact_mask`: masks the right sample range; events near the start or end don't crash

**Files:** `tests/test_preprocessing.py`
**Done when:** at least 8 new tests, all passing.

---

## 7. Dataset scouting

**Time:** 2-3 hours · **Coding:** run one command

Look into DANDI datasets we haven't checked yet and record what's in them. This helps decide what to use for pretraining later.

Datasets: **001872**, **001374**, **001850**

For each one, fill in:
- Title and link
- Published or draft version
- Species, and whether it's organoids, slices, or cultures
- Recording hardware and electrode count (check the dataset page or paper)
- Number of subjects and files, total size (`python scripts/download_dandi.py <id> --list`, which downloads nothing)
- Any labels or conditions visible in file names (drugs, stimulation, ages)
- Your verdict: useful for pretraining, testing, or not useful, and why

**Files:** `docs/dataset_scouting.md` (not `data/datasets.md`)
**Done when:** all three datasets have a completed entry.
