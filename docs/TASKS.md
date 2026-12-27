# Tasks

Self-contained tasks anyone on the team can pick up. Each one produces something concrete for the repo. Updated 2026-11-18.

## How to work on a task

1. Put your name next to the task in the group chat so two people don't take the same one.
2. Pull the latest `main`, then make a branch: `git checkout -b yourname/task-name`
3. Only touch the files listed under **Files** for your task. Team tasks only touch `docs/`, `frontend/` and `site/`. Don't edit `src/`, `scripts/` or `tests/`: Guri's machines are changing that code.
4. Run `pytest` before pushing. It should still pass.
5. Push your branch and open a pull request on GitHub. Don't push straight to `main`.
6. In your first pull request, add your name and what you worked on to the "Contributors" list at the end of `README.md`.

**Every number you write must come from `docs/experiments.md`, `docs/eval_report.md` or `docs/figures/`**, not from memory or a chat message.

## Where the project is

- **Main result (final test, KCL batch 3, run once):** given two recordings of the same culture, our main model says which is older correctly **0.690** of the time, against **0.636** for logistic regression on 9 activity features. It beats that baseline in all three training runs. Figures: `docs/figures/`.
- **Another lab (DANDI:001872, run once):** no method, network or features, works better than chance. That is a finding, and the report says so.
- **Single recording, "which day is it?":** about 0.4 accuracy for every method (chance 0.25). The networks don't beat the best baselines there.
- **Disease classification (Mossink et al. 2021, 2026-11-18):** on donor lines never seen in training, patient lines are told apart from controls (AUC 0.69-0.73 over 14 development lines; 0.92-0.96 on the 3 reserved lines, only one of them a control), but Kleefstra syndrome and MELAS are not (the final test swaps them). Figure: `docs/figures/mossink_disease.png`.
- **Responses to stimulation (DANDI:001336, 2026-11-18):** the app's `/analyze` now reports how an organoid responded to each pulse. Counting spikes is enough to detect the response; the network adds nothing. Figure: `docs/figures/stimulation.png`.
- **Review (2026-11-23, `docs/review/`):** no data leakage changes a result; 20 small document errors fixed; two Mossink data quirks found (half of KS4 grown without BDNF; 2 more duplicated wells). Summary: `docs/experiments.md`, "Review, 2026-11-23". Worth reading before writing tasks 25 and 26.
- **New-lab test (Trujillo et al. 2019, run once 2026-11-24):** the feature models transfer to this lab (which is older: 0.89), the network alone fails (0.25) because these recordings are far busier than its training data; thinned to familiar levels it gets 0.73. Details: `docs/experiments.md`, 2026-11-24 and "Second review, 2026-12-27".
- **Next:** the web app (task 5, and Guri's API work), the report and the presentation.

---

# Open team tasks

## 1. Literature notes

**Time:** 4-7 hours (two people can split the list) · **Coding:** none

**Status (2026-11-18):** claimed by Lyabou in October; nothing pushed yet. The report introduction (task 19) and the disease task depend on it, so it's the most urgent open task. If you're no longer working on it, say so in the group chat so someone else can take it.

Read the papers behind our datasets and write a one-page summary of each, so the team (and the final report) has the background in one place.

Papers, most important first:
- Pavlinek et al. 2026, Cell Reports Methods (preprint: bioRxiv 10.1101/2025.03.24.644896): the **KCL** dataset, our main labeled data. Note what they say about batch and donor effects and how activity changes with age.
- **Mossink et al. 2021**, Stem Cell Reports (linked from the Mendeley Data page, doi:10.17632/bvt5swtc5h.1): now also our **disease classification** data (control, Kleefstra syndrome, MELAS)
- The paper behind DANDI:001872 (linked from its page on dandiarchive.org): our **cross-lab age test**
- The paper behind DANDI:001603, *Preconfigured neuronal firing sequences in human brain organoids* (Nature Neuroscience): pretraining data
- The paper behind DANDI:001336, *Neuromodulation in neural organoids with shell MEAs* (linked from the dataset page): our stimulation data
- Optional: Sharf et al. 2022, *Functional neuronal circuitry and oscillatory dynamics in human brain organoids* (Nature Communications)

For each paper, answer:
- What question were they trying to answer?
- What organoids or cells and recording hardware did they use (electrode count, sampling rate)?
- What did they find, in 2-3 sentences?
- One thing that matters for our project (a preprocessing step, a metric, a known problem)

**Files:** `docs/literature.md`
**Done when:** the first five papers are summarized, each with a citation and link.

---

## 5. Web app: first version

**Time:** 4-8 hours · **Coding:** React

**Status (2026-11-18):** open. The project landing page already exists (`site/index.html`, by Ayloxity); this task is the separate upload tool. The API it talks to is documented in `docs/api.md`. Later screens (comparing two recordings, the "doesn't look like our training data" warning) are designed in task 22; Guri adds the matching API endpoints, so this task stays inside `frontend/`.

1. Create a Vite + React app inside `frontend/` (`npm create vite@latest`)
2. A header with the project name and the "Research use only" notice
3. A status indicator that calls `GET http://127.0.0.1:8000/health` and shows whether the API is up
4. A file picker that uploads a `.nwb` file to `POST /analyze` and shows the response
5. Show errors clearly: the API returns `{"error": {"code", "message", "hint"}}`, so display the message and the hint

The API already accepts requests from `http://localhost:5173` (the Vite dev server).

**Files:** everything inside `frontend/` (make sure `node_modules/` stays out of git)
**Done when:** you can upload a real NWB file in the browser and see the channel count and firing rates.

---

## 7. Dataset scouting

**Time:** 2-3 hours · **Coding:** run one command

**Status (2026-11-24):** partly done. A dataset search (`docs/review/dataset_search.md`, 18 candidates checked) found Trujillo et al. 2019, now used as the second cross-lab test. What's left: confirm the details of the next best candidates in that file (MEA-NAP NGN2 neurons on Harvard Dataverse, DeePhys on Zenodo, the Milan organoid stimulation set) and record them below. DANDI:001872 has been used as the final cross-lab test. Already checked, don't repeat: DANDI:001374, 001850 (see `data/datasets.md`), and a commercial lab's whole-life recordings (they cover cultures declining, not maturing).

Look into public datasets we haven't checked yet and record what's in them, most of all for a **second cross-lab age test**: the same cultures recorded at several ages.

- **Tampere comparative MEA dataset** (Kapucu et al., Scientific Data 2022, hosted on GIN): human stem-cell-derived neurons recorded as they mature, on Axion MEAs, the same hardware as KCL
- **Sharf et al. organoid data on Dryad** (doi:10.25349/D9031Z): human organoids at 5-8 months, MaxOne HD-MEA, same group as DANDI:001603
- **DANDI:001611**: rat cultures, spike data
- Anything else you find with repeated recordings of the same cultures at known ages

For each one, record:
- Title and link; published or draft version
- Species, and whether it's organoids, slices or cultures
- Recording hardware and electrode count
- Number of subjects and files, total size. Don't download anything: for DANDI run `python scripts/download_dandi.py <id> --list` (it only lists), for GIN and Dryad read the dataset page.
- Labels or conditions (drugs, stimulation, and especially **age or days in culture**), and **how many times each culture was recorded**
- Raw voltage, spike times, or only summary metrics?
- Your verdict: useful for a second cross-lab test, for pretraining, or not useful, and why

**Files:** `docs/dataset_scouting.md` (not `data/datasets.md`)
**Done when:** at least three datasets have a completed entry.

---

## 16. Glossary update

**Time:** 1-2 hours · **Coding:** none

Add the terms our results now use: pair accuracy, within-well pair, silent recording, final test / reserved batch, cross-lab test, bootstrap and 95% interval, "beats the bar", encoder (pretrained, frozen, fine-tuned), ensemble, confidence, coverage, calibration and ECE, out-of-distribution warning. For the disease task: iPSC, Ngn2-induced neurons, donor line, Kleefstra syndrome, MELAS, leave-one-line-out. Keep the alphabetical order and 1-3 sentences per term.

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
- **Evaluation:** development, KCL batch 3, DANDI:001872 and Trujillo et al. 2019, with the numbers and 95% intervals (`docs/figures/pairs_overview.png`)
- **Limitations:** works in another lab only while activity rises with age (Trujillo 0.888; DANDI:001872, where activity falls, below chance); the network part fails on recordings busier than its training data (above about 1 spike/s per electrode), so the model leans on its 9 features; silent recordings; the KOLF line is near chance on batch 3; confidence is trustworthy in KCL and Trujillo but confidently wrong in DANDI:001872 (`docs/figures/confidence_across_labs.png`)
- **How to cite the datasets** (from task 18)

**Read first:** `docs/experiments.md` (2026-10-22 notes, "Review, 2026-11-23" and the Trujillo results, 2026-11-24), `docs/cross_lab_test.md`, `docs/figures/README.md`
**Files:** `docs/model_card.md`
**Done when:** every section is filled in, every number names its source (file and date of the note), and Guri has reviewed it.

---

## 18. Dataset licenses and citations

**Time:** 2-3 hours · **Coding:** none

The report has to cite every dataset correctly, and the CC-BY ones require attribution. For KCL (all 4 figshare parts), DANDI:001603, DANDI:001336, DANDI:001872 and Mossink et al. 2021, record:
- the full citation with DOI, plus the paper if there is one
- the license (CC0, CC-BY 4.0, ...) and what it asks of us
- the version we used (`data/datasets.md` lists them)
- what we used the dataset for (Mossink: pretraining and now disease classification)

**Files:** `docs/data_sources.md`
**Done when:** all five datasets have an entry and every citation link works.

---

## 19. Report draft: introduction and background

**Time:** 4-6 hours · **Coding:** none

Two to three pages: what brain organoids and neuronal cultures on multi-electrode arrays are, why researchers want to measure how mature a culture is or whether a disease changes it, why a model that only works in one lab isn't enough, and what our project set out to do. Cite the papers from task 1. If task 1 isn't finished yet, start from `README.md` and `data/datasets.md` and leave placeholders for the citations.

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
- the disease task: leave-one-line-out, three lines kept back for one final test (`docs/experiments.md`, 2026-11-18); say that 5 of the 7 patient lines have a same-person control clone (`docs/review/kleefstra_melas_notes.md`) and that 6 of KS4's wells were grown without BDNF
- the second cross-lab test on Trujillo et al. 2019 (plan 2026-11-23: sub-grids, 240-301 s recordings, scores committed before ages were read)
- the checks after the final tests: leakage audit and numbers check (`docs/review/`)

Include one diagram of the pipeline (a mermaid block renders on GitHub).

**Read first:** `README.md`, `docs/experiments.md` (the first notes, 2026-10-06 and 2026-11-18), `docs/cross_lab_test.md`
**Files:** `docs/report/2_data_methods.md`
**Done when:** a complete draft, and Guri has checked the model descriptions.

---

## 21. Final presentation draft

**Time:** 4-6 hours · **Coding:** none

Ten to twelve slides that tell the story: the problem; the data; the first models and why they failed (5-second windows were mostly silence); the whole-well and paired models; the results (development, then KCL batch 3, then the other lab); the disease classification and the responses to stimulation (`docs/figures/mossink_disease.png`, `stimulation.png`); what it means; the web app. Use the figures in `docs/figures/` as they are. Google Slides or PowerPoint is fine; the outline goes in the repo.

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

The wording matters as much as the layout: plain language about what the model can and can't do. Disease classification only works as "patient line vs control", not for naming the disease, so ask Guri before designing a screen for it. Responses to stimulation are already in the `/analyze` result (`docs/api.md`): add them to screen 1.

**Files:** `docs/design/web_app.md` (images in `docs/design/`)
**Done when:** all four screens have a sketch and final wording. This feeds the web app (task 5) and Guri's API work.

---

## 23. Independent reproduction check

**Time:** 3-4 hours · **Coding:** run existing commands only

Reproduce three development results on your own computer, so the report can say someone other than the author reproduced them:
1. `python scripts/kcl_baseline.py` should give **0.429** exact day for logistic regression on our features
2. `python -m src.training.pairs_kcl --methods logreg` should give pair accuracy **0.775**
3. `python -m src.training.mossink_disease --methods logreg` should give balanced accuracy **0.646** (since 2026-11-23 the code also drops 4 near-duplicate wells; the 0.644 in the log was computed with them)

Ask Guri for the processed-data bundle and follow "Training on another machine" in `NOTES.md`. **Never use `--final-test`, and don't run anything on DANDI:001872.**

**Files:** `docs/reproduction.md` (your computer, Python version, the exact commands, the numbers you got)
**Done when:** all three numbers are reproduced, or any difference is explained.

---

## 24. Find labs and request data

**Time:** 3-5 hours · **Coding:** none

A second cross-lab test needs the same cultures recorded at several known ages, from a lab we haven't used. Find researchers who publish that kind of recording and prepare requests.

1. Search for papers with repeated MEA recordings of brain organoids or stem-cell-derived neurons at several ages (Google Scholar or PubMed: "organoid MEA longitudinal", "neuronal maturation multi-electrode array", "days in vitro MEA development").
2. For each lab, note the paper, the corresponding author, what they recorded (cultures, ages, number of recordings, hardware) and whether the data is already public.
3. Adapt the template in `docs/data_request.md` for each lab.
   Leads already found (`docs/review/dataset_search.md`, `docs/review/kleefstra_melas_notes.md`): Frega et al. 2019 (Kleefstra lines, data on request), the schizophrenia/bipolar organoid study in APL Bioengineering 2025, van Hugte et al. 2023 (SCN1A lines), Deneault et al. 2019 (Ngn2 neurons from 53 autism-cohort lines).
4. **Send nothing yourself:** Guri sends the requests, so no lab gets several emails from us. If a lab offers data that is confidential or costs money, tell Guri before accepting.

**Files:** `docs/data_outreach.md` (one row per lab: paper, contact, what they have, status)
**Done when:** at least five labs are listed with a prepared request each.

---

## 25. Report draft: results

**Time:** 5-7 hours · **Coding:** none

Write the results section in plain words, using the figures in `docs/figures/` and their captions (`docs/figures/README.md`):
- **Development:** why the first networks failed (5-second windows were mostly silence), the whole-well model, and why we moved to "which recording is older"
- **Final test on KCL batch 3:** the main model against the baseline, with intervals
- **Single-recording age** on batch 3
- **Another lab (DANDI:001872):** nothing transfers, and why ("more spikes = older" reverses after day 57)
- **A second lab (Trujillo et al. 2019, 2026-11-24):** the features transfer (0.89), the network alone fails (0.25) and why (activity levels it never saw; 0.73 after thinning, `network_activity_range.png`); and confidence across labs (`new_lab_trujillo.png`, `confidence_across_labs.png`)
- **Disease classification:** development vs final test, and why the two diseases get swapped (`docs/experiments.md`, 2026-11-18); the post-hoc check without the noBDNF wells and the burst-measure experiment (exploratory, "Mossink: burst measures")
- **Responses to stimulation:** what the app reports, and the benchmark (spike count vs network)

**Read first:** `docs/experiments.md` (2026-10-22 notes, "Review, 2026-11-23", the Trujillo results), `docs/eval_report.md`
**Files:** `docs/report/3_results.md`
**Done when:** a complete draft, every number with its source, and Guri has checked it.

---

## 26. Report draft: discussion and limitations

**Time:** 3-5 hours · **Coding:** none

What the results mean and what they don't:
- why a model can work on a new batch from the same lab but not on another lab (protocol, hardware, culture age, activity rising vs falling): two different failures (`docs/experiments.md`, "Second review, 2026-12-27"): in DANDI:001872 activity falls with age, in Trujillo it rises but at levels the network never saw. Careful with "culture age": KCL counts days from dissociation, when its organoids were already 45-47 days old, so both labs cover about days 51-76
- silent recordings, which limit every method
- batch and cell-line effects (the KOLF line was near chance on batch 3)
- for the disease task: the KS lines were recorded on their own plates, so plate effects may mix with disease effects; same-person control clones and the undocumented noBDNF wells; in development the failing lines look like controls rather than the other disease (`docs/review/kleefstra_melas_notes.md`, burst-measure results)
- what the review found and how it was handled (`docs/experiments.md`, "Review, 2026-11-23"): no leak changes a result; the reported success rule was the conservative one
- what a lab would need to provide for the model to be useful to them (task 24)
- how we kept results honest: plans written before running, every result logged, final tests run once, every configuration counted

**Files:** `docs/report/4_discussion.md`
**Done when:** a complete draft, and Guri has checked it.

---

## 27. Background: how labs measure responses to stimulation

**Time:** 2-4 hours · **Coding:** none

Guri is building an app feature that detects and measures how organoids respond to electrical stimulation. Find 3-5 papers that stimulate organoids or cultures on MEAs (the DANDI:001336 paper is a good start) and summarize how they measure a response:
- the time window after a pulse they count spikes in, and what they compare it with
- the measures they report (response probability, latency, number of evoked spikes, how the response grows with current)
- how they handle the stimulation artifact
- any standard terms (peri-stimulus time histogram, evoked response, dose-response curve)

**Files:** `docs/stimulation_methods.md`
**Done when:** at least three papers summarized, with a short list of the measures most of them use.

---

## 28. Background: how Kleefstra syndrome and MELAS change network activity

**Time:** 2-3 hours · **Coding:** none

For the disease task, read Mossink et al. 2021 (and any follow-up papers) and list every difference they report between patient lines and control lines: which measure (firing rate, network burst rate, burst duration, synchrony, ...), which direction, and for which disease. Also note anything they say about which wells or lines they left out, and about the Control 2 / MELAS 1 lines (9 of their wells appear under both).

**Start from:** `docs/review/kleefstra_melas_notes.md` (a first pass with sources, 2026-11-23): check each claim against its source and fill the gaps; don't copy it unchecked.
**Files:** `docs/disease_background.md`
**Done when:** a table of the reported differences, each with the figure or table it comes from.

---

# Guri's current work (not team tasks)

Listed so everyone knows what's happening in `src/`, `scripts/` and `tests/`:
- **Web app API:** endpoints for comparing two recordings and for the "doesn't look like our training data" warning (feeds tasks 5 and 22).

## Rules for every experiment

These keep a result real. With few test folds, trying many variants will eventually "win" by luck, and reviewers know it.
1. **Write the experiment down before running it**: a note in `docs/experiments.md` saying what changes and what you expect.
2. **Log every run, including failures.** Never delete a bad result.
3. **Three seeds**, compared against the baseline on the same data.
4. **Held-out data is scored once, at the end, and all of it has now been used:** KCL batch 3, DANDI:001872, and Mossink lines Control10, KS4 and MELAS3. DANDI:001336 organoid SO1 stays held out (it has no stimulus channel, so its stimulation check couldn't run). Never train, tune or pretrain on any of them. Exception to know about: the multi-dataset encoders (`enc_multi_*.pt`) were pretrained on Mossink wells including MELAS3, and validated on Control10 and KS4, so they must never be used for the Mossink disease task (`mossink_disease.py` refuses them; it uses `spike_encoder.pt`).
5. Keep a count of how many variants were tried; the final report states it.

---

# Done

| # | Task | Who | Where |
|---|---|---|---|
| 2 | Glossary (32 terms) | Sheikh | `docs/glossary.md` |
| 3 | API guide and manual test | Sheikh | `docs/api.md` |
| 4 | Automatic tests on GitHub | Sheikh | `.github/workflows/tests.yml` |
| 6 | Preprocessing tests (14) | Sheikh | `tests/test_preprocessing.py` |
| - | Project landing page | Ayloxity | `site/index.html` |
| 8 | Whole-well model | Guri | `docs/experiments.md`, 2026-10-04 |
| 9 | Pretraining on all data, one encoder per fold | Guri | `docs/experiments.md`, 2026-10-03/04 |
| 10 | Augmentation and gentler fine-tuning (no gain) | Guri | `docs/experiments.md`, 2026-10-04 |
| 11 | Ordinal age loss (worse) | Guri | `docs/experiments.md`, 2026-10-04 |
| 13 | Network + features (ensemble ties the baseline) | Guri | `docs/experiments.md`, 2026-10-04 |
| 14 | Rules for the cross-lab test | Guri | `docs/cross_lab_test.md` |
| 15 | Paired model and final tests | Guri | `docs/experiments.md`, 2026-10-17 and 10-22; `docs/eval_report.md` |
| - | Disease classification (Mossink et al. 2021) and its final test | Guri | `docs/experiments.md`, 2026-11-18; `src/training/mossink_disease.py` |
| - | Responses to stimulation: analysis, benchmark, API | Guri | `docs/experiments.md`, 2026-11-18; `src/analysis/stim_response.py`; `docs/api.md` |

Dropped: task 12 (pretraining for long timescales), not planned before the final report.
