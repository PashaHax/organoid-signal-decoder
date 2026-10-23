# Open tasks

Self-contained tasks anyone on the team can pick up. Each one produces something concrete for the repo.

## How to work on a task

1. Put your name next to the task in the group chat so two people don't take the same one.
2. Make a branch: `git checkout -b yourname/task-name`
3. Only touch the files listed under **Files** for your task. Don't edit `src/`, `scripts/` or `tests/`: Guri's two machines (the Mac and the GPU laptop) are changing that code. The team tasks only touch `docs/` and `frontend/`.
4. Run `pytest` before pushing. It should still pass.
5. Push your branch and open a pull request on GitHub. Don't push straight to `main`.

---

## 1. Literature notes

**Time:** 4-7 hours (two people can split the list) · **Coding:** none

**Status (2026-10-23):** claimed by Lyabou; nothing pushed yet. The report's introduction (task 19) builds on it, so it's now the most urgent open task.

Read the papers behind our datasets and write a one-page summary of each, so the team (and the final report) has the background in one place.

Papers (updated 2026-10-03; most important first):
- Pavlinek et al. 2026, Cell Reports Methods (preprint: bioRxiv 10.1101/2025.03.24.644896): the **KCL** dataset, our main labeled data. Pay attention to what they say about batch and donor effects and how activity changes with age.
- The paper behind DANDI:001872 (the dataset page on dandiarchive.org links it): our **cross-lab age test**
- The paper behind DANDI:001603 (*Preconfigured neuronal firing sequences in human brain organoids*, Nature Neuroscience): pretraining data
- Mossink et al. 2021 (the Mendeley Data page, doi:10.17632/bvt5swtc5h.1, links it): pretraining data
- The paper behind DANDI:001336 (*Neuromodulation in neural organoids with shell MEAs*; the dataset page links it)
- Optional: Sharf et al. 2022, *Functional neuronal circuitry and oscillatory dynamics in human brain organoids*, Nature Communications

For each paper, answer:
- What question were they trying to answer?
- What organoids and recording hardware did they use (electrode count, sampling rate)?
- What did they find, in 2-3 sentences?
- One thing that matters for our project (a preprocessing step, a metric, a known problem)

**Files:** `docs/literature.md`
**Done when:** the first five papers are summarized, each with a citation and link.

---

## 2. Glossary

**Status:** done by Sheikh (2026-10-13, merged 2026-10-22): `docs/glossary.md`, 35 terms, checked against the code. Next: add pair accuracy, silent recording, confidence/calibration, coverage.

**Time:** 2-3 hours · **Coding:** none

Write a plain-English glossary for someone who has never seen neuroscience data. Aim for 20-25 terms, 1-3 sentences each.

Start with: organoid, MEA, HD-MEA, electrode, channel, sampling rate, spike, action potential, firing rate, burst, network burst, synchrony, bandpass filter, threshold detection, stimulation artifact, evoked response, spontaneous activity, NWB, DANDI, spike sorting, held-out test set, leave-one-out cross-validation, self-supervised pretraining, out-of-distribution.

Added 2026-10-03 (these now come up in our results): days post dissociation, batch / batch effect, leave-one-batch-out, balanced accuracy, baseline model, logistic regression, fine-tuning, attention (in a neural network).

**Files:** `docs/glossary.md`
**Done when:** every term above is defined, in alphabetical order.

---

## 3. API guide and manual test

**Status:** done by Sheikh (2026-10-13, merged 2026-10-22): `docs/api.md`, with a real manual test on Windows.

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

**Status:** done by Sheikh (2026-10-19, merged 2026-10-22): `.github/workflows/tests.yml` runs pytest on every push; badge in the README.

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

**Status (2026-10-23):** open. The API it talks to is documented in `docs/api.md` (task 3). Later screens (comparing two recordings, the "doesn't look like our training data" warning) are designed in task 22; Guri adds the matching API endpoints, so this task stays inside `frontend/`.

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

**Status:** done by Sheikh (2026-10-19, merged 2026-10-22): `tests/test_preprocessing.py`, 14 tests.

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

**Status (2026-10-23):** open, and more useful than before: DANDI:001872 has now been used as the final cross-lab test, so any follow-up (e.g. "does a model fine-tuned on a few of another lab's labelled recordings work there?") needs a fresh dataset from this list.

Look into public datasets we haven't checked yet and record what's in them. This helps decide what to use for pretraining and, most of all, for a **second cross-lab age test**.

Datasets (updated 2026-10-03: 001872 is now fully converted, and 001374 / 001850 were already checked, see `data/datasets.md`):
- **Tampere comparative MEA dataset** (Kapucu et al., Scientific Data 2022, hosted on GIN): human stem-cell-derived neurons recorded across maturation on Axion MEAs, the same hardware as KCL
- **Sharf et al. organoid data on Dryad** (doi:10.25349/D9031Z): human organoids at 5-8 months, MaxOne HD-MEA, same group as DANDI:001603
- **DANDI:001611**: rat cultures, spike data

For each one, fill in:
- Title and link
- Published or draft version
- Species, and whether it's organoids, slices, or cultures
- Recording hardware and electrode count (check the dataset page or paper)
- Number of subjects and files, total size (for DANDI: `python scripts/download_dandi.py <id> --list`, which downloads nothing; for GIN and Dryad, read the dataset page; don't download anything)
- Any labels or conditions visible in file names or metadata (drugs, stimulation, **age / days in culture**)
- Is the data raw voltage, spike times, or only summary metrics?
- Your verdict: useful for pretraining, testing, or not useful, and why

**Files:** `docs/dataset_scouting.md` (not `data/datasets.md`)
**Done when:** all three datasets have a completed entry.

---

# New team tasks (added 2026-10-23)

The final tests are done: KCL batch 3 and DANDI:001872, each run once. The results are in `docs/experiments.md` (notes from 2026-10-22) and five figures are in `docs/figures/`. What's left for the team is turning the results into the report, the presentation and the web app.

These tasks only touch `docs/` and `frontend/`. **Every number you write must come from `docs/experiments.md` or `docs/figures/`**, not from memory or a chat message.

---

## 16. Glossary update

**Time:** 1-2 hours · **Coding:** none

Add the terms our results now use: pair accuracy, within-well pair, silent recording, final test / reserved batch, cross-lab test, bootstrap and 95% interval, "beats the bar", encoder (pretrained, frozen, fine-tuned), ensemble, confidence, coverage, calibration and ECE, out-of-distribution warning. Keep the alphabetical order and 1-3 sentences per term.

**Files:** `docs/glossary.md`
**Done when:** every term above is in, and each one matches how `docs/experiments.md` uses it.

---

## 17. Model card

**Time:** 3-5 hours · **Coding:** none

A model card is the standard one-page summary of what a model is for, what it was trained on, how well it works and where it fails. Ours covers the main model: variant 19, which takes two recordings of the same culture and says which is older (whole-well encoder plus the 9 activity features).

Sections:
- **Intended use:** research only; given two recordings of the same culture, which one is older
- **Not intended for:** clinical use; single recordings; other labs' recordings without checking first
- **Training data:** KCL batches 1-2; pretraining on DANDI:001603, Mossink et al. 2021 and KCL
- **Evaluation:** development, KCL batch 3 and DANDI:001872, with the numbers and 95% intervals
- **Limitations:** doesn't transfer to another lab; silent recordings; the KOLF line is near chance on batch 3; its confidence is less reliable on new data
- **How to cite the datasets** (from task 18)

**Read first:** `docs/experiments.md` (2026-10-22 notes), `docs/cross_lab_test.md`, `docs/figures/README.md`
**Files:** `docs/model_card.md`
**Done when:** every section is filled in, every number names its source (file and the date of the note), and Guri has reviewed it.

---

## 18. Dataset licenses and citations

**Time:** 2-3 hours · **Coding:** none

The report has to cite every dataset correctly, and the CC-BY ones require attribution. For KCL (all 4 figshare parts), DANDI:001603, DANDI:001336, DANDI:001872 and Mossink et al. 2021, record:
- the full citation with DOI, plus the paper if there is one
- the license (CC0, CC-BY 4.0, ...) and what it asks of us
- the version we used (`data/datasets.md` lists them)
- what we used the dataset for

**Files:** `docs/data_sources.md`
**Done when:** all five datasets have an entry and every citation link works.

---

## 19. Report draft: introduction and background

**Time:** 4-6 hours · **Coding:** none

Two to three pages: what brain organoids and multi-electrode arrays are, why researchers want to measure how mature an organoid is, why a model that only works in one lab isn't enough, and what our project set out to do. Cite the papers from task 1. If task 1 isn't finished yet, start from `README.md` and `data/datasets.md` and leave placeholders for the citations.

**Files:** `docs/report/1_introduction.md`
**Done when:** a complete draft that someone outside the team could follow, with references.

---

## 20. Report draft: data and methods

**Time:** 6-8 hours · **Coding:** none (reading the code is fine; don't change it)

Describe in plain words:
- the datasets (a table)
- how a raw recording becomes spike trains (`README.md` "Approach", and the docstrings at the top of the files in `src/data/`)
- the 9 activity features
- the models: the logistic regression baseline, the window encoder, the whole-well model, the paired model, and pretraining
- the evaluation design: leave-one-batch-out, KCL batch 3 kept back and used once, the cross-lab rules fixed before running, every experiment written down before it ran

Include one diagram of the pipeline (a mermaid block renders on GitHub).

**Read first:** `README.md`, `docs/experiments.md` (the first notes and 2026-10-06), `docs/cross_lab_test.md`
**Files:** `docs/report/2_data_methods.md`
**Done when:** a complete draft, and Guri has checked the model descriptions.

---

## 21. Final presentation draft

**Time:** 4-6 hours · **Coding:** none

Ten to twelve slides that tell the story: the problem; the data; the first models and why they failed (5-second windows were mostly silence); the whole-well and paired models; the results (development, then KCL batch 3, then the other lab); what it means; the web app. Use the five figures in `docs/figures/` as they are. Google Slides or PowerPoint is fine; the outline goes in the repo.

**Files:** `docs/presentation_outline.md` (slide-by-slide outline, plus a link to the slides)
**Done when:** the outline and the slides exist, and the team has done one run-through.

---

## 22. Web app screens (design only)

**Time:** 3-5 hours · **Coding:** none

Sketch each screen (a photo of paper sketches, Figma, or a text wireframe) and write its exact on-screen wording:
1. Upload one recording and see its activity metrics
2. Upload two recordings of the same culture and see which one is older, and how sure the model is
3. A warning when a recording doesn't look like the data the model was trained on. We know the model fails on another lab's organoids, so the app has to say so.
4. The "research use only" notice

The wording matters as much as the layout: plain language about what the model can and can't do.

**Files:** `docs/design/web_app.md` (images in `docs/design/`)
**Done when:** all four screens have a sketch and final wording. This feeds the frontend (task 5) and Guri's API work.

---

## 23. Independent reproduction check

**Time:** 3-4 hours · **Coding:** run existing commands only

Reproduce two development results on your own computer, so the report can say someone other than the author reproduced them:
1. `python scripts/kcl_baseline.py` should give **0.429** exact day for logistic regression on our features
2. `python -m src.training.pairs_kcl --methods logreg` should give pair accuracy **0.775**

Ask Guri for the processed-data bundle (about 100 MB) and follow "Training on another machine" in `NOTES.md`. **Never use `--final-test`, and don't run anything on DANDI:001872.**

**Files:** `docs/reproduction.md` (your computer, Python version, the exact commands, the numbers you got)
**Done when:** both numbers are reproduced, or any difference is explained.

---

# Model plan: beat the 0.43 developmental-age baseline

Written 2026-10-03, after the first full GPU runs. These tasks change the model, so they need a GPU (or patience) and the processed data; coordinate with Guri before starting one. Results go in `docs/experiments.md`.

## Where we are

Task: predict a KCL well's age (day 6, 15, 22 or 29 after dissociation) from a batch the model never trained on. Score: exact-day balanced accuracy, chance 0.25.

| Method | Exact day |
|---|---|
| Baseline: logistic regression on our 9 activity features | **0.429** |
| Spike encoder, from scratch | 0.363 |
| Spike encoder, pretrained on 001603 (fine-tuned or frozen) | 0.336 |
| Standard CNN | 0.317 |

Every network gets day 6 right (~80%) and is at chance on days 15-29. **Why** (`python scripts/kcl_window_diagnostic.py`, no training needed):
- The networks see 5 s windows, and 45-77% of 5 s KCL windows contain no spikes at all. The same baseline limited to 5 s windows drops to 0.347, the networks' level; with 30 s windows it is back to 0.422.
- Rates alone (which the networks already get) give the baseline 0.347. The timing features (bursts, network bursts, synchrony, ISI regularity) give 0.434. They need minutes of recording.

So the model has to judge minutes of recording, not 5 s. Making the network bigger won't fix that.

## Rules for every experiment

These keep a win real. With only two development folds, trying many variants will eventually "beat" 0.43 by luck, and reviewers know it.
1. **Write the experiment down before running it**: one line in the Notes of `docs/experiments.md` saying what you'll change and what you expect.
2. **Log every run, including failures.** Full runs go to `data/processed/kcl/results/full/`, then `python scripts/summarize_kcl_results.py`. Never delete a bad result.
3. **Three seeds** (`scripts/run_kcl_experiments.py` does this) and compare against the baseline on the same wells.
4. **Never touch KCL batch 3** (no `--final-test`) and never train or pretrain on DANDI:001872. Batch 3 is scored once, at the end, with the model we pick on batches 1-2.
5. Keep a count of how many variants we tried; the final report states it.

## 8. Score the whole-well model

**Owner:** Guri (RTX laptop) · **Status:** done 2026-10-04: frozen with per-fold encoders 0.409 exact day, level with the baseline on the other measures (see `docs/experiments.md`)

The encoder embeds each 5 s window, then attention across all of a well's windows makes one prediction per well (`WholeWellClassifier` in `src/training/finetune_kcl.py`).

```bash
python scripts/run_kcl_experiments.py --variants well_scratch well_pretrained well_frozen
```

**Done when:** three rows in `docs/experiments.md`, and a note on whether days 15-29 improved.

## 9. Pretrain on all data, one encoder per fold

**Owner:** Guri (Mac) · **Status:** done 2026-10-04: no memorisation in pretraining; small gain for the whole-well model (0.400 -> 0.409), larger for the window model (0.336 -> 0.370)

Pretrain on 001603 + Mossink + KCL, leaving out each fold's test batch (batch 3 is always left out), then score both window-level and whole-well models with them:

```bash
python -m src.training.pretrain --datasets 001603 mossink2021 kcl --exclude-kcl-batch 1 --out checkpoints/enc_multi_excl1.pt
python -m src.training.pretrain --datasets 001603 mossink2021 kcl --exclude-kcl-batch 2 --out checkpoints/enc_multi_excl2.pt
python scripts/run_kcl_experiments.py --variants pretrained frozen well_pretrained well_frozen --ckpt "checkpoints/enc_multi_excl{batch}.pt"
```

**Done when:** pretraining validation is reported (does memorisation stop?) and the four variants are in `docs/experiments.md`.

## 10. Augmentation against overfitting

**Status (2026-10-04):** done. Gentler fine-tuning (`well_gentle`, encoder lr x0.1): 0.411, as good as frozen and stable, not better. Augmentation (`--augment`: electrode dropout + spike thinning): 0.414 frozen, 0.411 gentle, no meaningful change.

Only 288 training wells per fold; pretrained weights fit them fast (training loss ~0.8 vs ~1.0 from scratch) yet score worse on the held-out batch. Add optional augmentation during fine-tuning: randomly drop electrodes, jitter each unit's average rate, randomly subsample windows. Behind a new flag (`--augment`) so existing results stay reproducible.

**Files:** `src/training/finetune_kcl.py`, `tests/test_finetune_kcl.py`
**Done when:** tests pass, and 3-seed results with and without `--augment` are logged.

## 11. Ordinal age loss

**Status (2026-10-04):** done (`well_frozen_ordinal`): 0.368, worse than the plain head; it never predicts days 15 or 22. Not worth pursuing in this form.

Age is ordered, but the current loss treats "day 15 called day 29" the same as "day 15 called day 22". Try an ordinal loss (predict "older than day 6 / 15 / 22" as three yes/no outputs, converted back to class probabilities so all age measures still work). Should help within-one, ordering and error in days most.

**Files:** `src/training/finetune_kcl.py` (new `--loss ordinal` flag), tests
**Done when:** 3-seed results logged next to the plain loss.

## 12. Pretraining for long timescales

**Status (2026-10-23):** not started; not planned before the final report (the final tests are done).

Pretraining only predicts hidden spikes inside one window, but age shows up over minutes. Design a pretraining task for the whole-well model (e.g. two random sets of windows from the same recording should get similar embeddings). **Risk:** it may learn to recognise the plate or batch instead of age. Check that before trusting any gain: test whether the embeddings predict the plate.

**Files:** `src/training/pretrain.py` (new option), tests. Discuss the design with Guri first.
**Done when:** a written design, then results with the plate check.

## 13. Network + features

**Status (2026-10-04):** first version (`well_frozen_features`, features as a linear head term): 0.417, below the features alone (0.429). Second version, a fixed 50/50 average of the network's and the baseline's probabilities (`scripts/kcl_ensemble.py`): **0.429, a tie with the baseline**, slightly better on within one, younger/older, ordering and error in days.

Give the head the baseline's 9 whole-recording features next to the network's embedding. If that beats the features alone (0.429), the network demonstrably adds information. That's a fair, reportable result even if the network alone doesn't win.

**Files:** `src/training/finetune_kcl.py` (new flag), tests
**Done when:** 3-seed results logged, compared with logistic regression on the 9 features alone.

## 14. Rules for the cross-lab age test (DANDI:001872)

**Status: done 2026-10-22: rules frozen, D1-D5 decided by Guri (all as recommended), `docs/cross_lab_test.md`. Earlier: draft written 2026-10-06. Same-organoid check done (yes, see the doc). Test script ready and tested on synthetic data only: `src/training/cross_lab.py` (step 1 scores without ages, step 2 only after the scores are committed).**

Before anything is run on 001872, write down exactly how the test works, so it can't be adjusted after seeing results. KCL ages are 6-29 days after dissociation; 001872 ages are 41-75 days, and its activity *falls* after day 57 while KCL's rises, so "more activity = older" fails there. Exact-day classes don't transfer; ordering of the same organoid's recordings across days probably does (days 52-75, `sample-well000..023`). Decide: which recordings count, which measure is the headline, what counts as success, and which models get tested (all of them, once).

**Files:** `docs/cross_lab_test.md`
**Done when:** the team agrees on the rules, before any model is run on 001872.

## 15. Paired model: which of two recordings of the same culture is older?

**Status: done.** Development (2026-10-17): variant 19 (network + features) 0.779, variant 18 0.774, bar 0.775, a tie. **Final test, KCL batch 3 (2026-10-22): variant 19 0.690 vs 0.636, beats the bar in all 3 seeds**; DANDI:001872: nothing transfers. Write-up: `docs/experiments.md` (2026-10-22), figures: `docs/figures/`. (Plan written 2026-10-06 before any run, approved by Guri the same day.) Why: `scripts/kcl_age_signal.py` shows the age signal is a change *within* a well over time, not a level that's comparable *between* wells (day 15 vs 22: AUC 0.58 between wells, 0.67 for pairs from the same well; see `docs/experiments.md`, 2026-10-06). KCL records every culture on every day, so we can train on that directly.

**Task.** For each well, every pair of its recordings from different days (up to 6 pairs per well) is labelled "which one is older". Train on one development batch, test on the other (batches 1-2 only, both folds). Each pair is scored in both orders, so "always say the second one" scores 0.5.

**Headline measure (fixed now):** pair accuracy over all test pairs, ties 0.5. Also reported: accuracy per adjacent pair (6/15, 15/22, 22/29) and for 15/22 on its own, mean over 3 seeds +/- SD.

**Competitors, same pairs and folds:**
- **Bar to beat:** logistic regression on the differences of the 9 activity features (as in `kcl_age_signal.py`, but one model fitted on all of the training batch's pairs, every day combination, no intercept), so each recording gets one linear score.
- No new training: the existing whole-well frozen model's predicted age (expected day) compared between the two recordings.

**Network (variants 18 and 19):** the whole-well encoder with the per-fold multi-dataset encoders (frozen, the best setting so far) embeds each recording; a linear head scores the pair from the *difference* of the two embeddings, so swapping the recordings flips the answer exactly. 2000 steps, 3 seeds.
- Variant 18: embedding difference only.
- Variant 19: embedding difference + the 9 feature differences (does the network add information beyond the features?).
- Variant 20 (declared 2026-10-07, after seeing variant 18 seed 0; see `docs/experiments.md`): variant 18's 3 seeds averaged, 50/50 with the logistic-regression score, from saved scores.

**Success (fixed now):** variant 18 beats the logistic regression bar on the headline by more than its own spread across seeds. Variant 19 above the bar counts only as "network + features", not as the network alone.

**Then, once, with the model picked on batches 1-2:** KCL batch 3 (final test) and DANDI:001872 ordering under task 14's rules. 001872's activity falls after day 57, so a comparator that only learned "more activity = older" will fail there; that is the point of the test.

**Secondary analysis (defined now, not the headline):** the same measures on pairs where at least one recording has >= 3 active electrodes.

**Files:** new `src/training/pairs_kcl.py` and tests (a new file, so it doesn't collide with `finetune_kcl.py`); runs on the GPU laptop.
**Done when:** 3-seed results for both variants and both competitors are logged in `docs/experiments.md`.
