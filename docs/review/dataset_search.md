# Public MEA datasets for a fresh test set (search of 2026-11-23)

Research only. No data files were downloaded. Each candidate below was checked on its landing page, API metadata, or README, and the paper's methods were read where needed. "Open" means anyone can download without an account.

Searched: the DANDI API (organoid, MEA, multi-electrode, microelectrode, culture, cortical cultures, dissociated, iPSC, stem cell, in vitro, HD-MEA, MaxWell, spheroid, stimulation), the Zenodo API (organoid/iPSC/culture + MEA/microelectrode/multielectrode, Axion, MaxOne/MaxTwo, stimulation), the figshare API, GIN, Mendeley Data, Dryad, OSF, Harvard Dataverse, GitHub, and the data-availability statements of about 20 papers.

**Bottom line**
- **Age:** there are two good new-lab human sets (UCSD organoids and Harvard/Brigham NGN2 neurons) and one human HD-MEA set (ETH). There are several rodent fallbacks.
- **Disease vs control:** this is the weak spot. No open human dataset with several patient lines per class was found. The best options are DeePhys (2 Parkinson's lines vs 2 control lines) and mouse knockout lines.
- **Stimulation:** there is one human organoid set (Milan, 3Brain) and several clean rodent sets with stimulus times.

---

## 1. Top picks

1. **Trujillo et al. 2019 cortical organoids, Zenodo [10.5281/zenodo.4751759](https://doi.org/10.5281/zenodo.4751759)**
   - **Age.** A new lab (UCSD) and true organoids. The same 8 wells (2–3 organoids each) were recorded weekly at about 37 time points, spanning about 8–40 weeks of differentiation. Multi-unit spike times are included.
   - The original paper even trained an age-regression model on these data.
2. **MEA-NAP NGN2 neurons, Harvard Dataverse [doi:10.7910/DVN/Z14LWA](https://doi.org/10.7910/DVN/Z14LWA)**
   - **Age.** Human iPSC NGN2 cortical neurons from a new lab (Cambridge / Brigham Neuro iHub).
   - The same 15 Axion wells were recorded at DIV 14, 21, 28 and 35 (60 recordings), 10 min each. Both raw voltage and spike-detected files are included. License CC0.
3. **DeePhys, Zenodo [10.5281/zenodo.7876371](https://doi.org/10.5281/zenodo.7876371)**
   - **Age, with a weak disease option.** Human iPSC dopaminergic neurons (18 WT + 19 A53T cultures) were tracked weekly on MaxWell HD-MEAs from DIV 7 to about week 5. The data are spike-sorted.
   - Disease side: there are 2 Parkinson's lines (A53T, SNCA triplication) vs 2 controls (isogenic WT, healthy).
   - Format: MATLAB objects, readable only with the DeePhys code.
4. **Human cortical organoid stimulation, figshare [10.6084/m9.figshare.33006353](https://doi.org/10.6084/m9.figshare.33006353)**
   - **Stimulation.** A new lab (Milan). 7 organoids (417 sorted units) on a 3Brain 4096-electrode array, with systematic changes to pulse amplitude, width, frequency and channel count (30 stimuli per condition).
5. **Charlesworth et al. G2C mouse hippocampal cultures, Zenodo [10.5281/zenodo.31085](https://doi.org/10.5281/zenodo.31085)**
   - **Best rodent fallback for age, plus a genotype test.** About 90 cultures (2 WT strains + 7 knockout lines) recorded twice weekly from about DIV 7 to 24, 15 min each.
   - Spike times are in text files, with a metadata CSV giving DIV, genotype and drug. License CC0.

Runner-up for stimulation: **DANDI:001611** (rat HD-MEA). Each NWB file holds detected spikes plus stimulation times and electrodes. 27 experiments × 100 sessions.

---

## 2. All candidates, best first

| # | Name + link | Prep | MEA type | n wells / organoids | Ages / time points | Recording length | Data level | Size | License | Access | Fits task | Caveats |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Trujillo 2019 cortical organoids, [Zenodo 4751759](https://doi.org/10.5281/zenodo.4751759) | Organoid (human cortical, 1 control iPSC line) | Axion Maestro, 12-well, 64 el/well | 8 wells × 2–3 organoids (~16–24 organoids); wells 1–4 empty | ~37 weekly sessions, 2016-07-31 → 2017-03-16 (≈ wk 7–40), plus 3 drug sessions | ~4 min/session (paper) | Multi-unit spike times (5.5 SD threshold), spike waveforms, and 1 kHz LFP, per well × channel (.mat, loads with `scipy.io.loadmat`) | 66.9 GB (42 files, 1.3–2.5 GB each; one file = whole plate on one date) | CC-BY-4.0 | Open | **Age** (strong) | One line on one plate, so all wells share a batch. Age must be computed from the recording date. Spikes come bundled with LFP, so each date means a 1.5 GB download. |
| 2 | MEA-NAP NGN2 neurons, [Harvard Dataverse Z14LWA](https://doi.org/10.7910/DVN/Z14LWA) | Human iPSC NGN2 cortical neurons (1 line) | Axion Maestro Edge, 6-well CytoView, 64 el/well | 15 wells on 5 plates | DIV 14, 21, 28, 35; the same well IDs appear at every DIV | 10 min @ 12.5 kHz | Raw voltage .mat (~0.94 GB each) plus spike-detected .mat (0.3–0.8 GB each) plus MEA-NAP outputs | ~103 GB total (raw ≈ 56 GB) | CC0 | Open | **Age** | One line and one differentiation (single plating 2023-02-08). Only 4 ages. 2D, not organoids. The .mat version is unverified and may need h5py. |
| 3 | DeePhys (Hornauer et al. 2024, Stem Cell Rep), [Zenodo 7876371](https://doi.org/10.5281/zenodo.7876371) | Human iPSC dopaminergic neurons + astrocytes: A53T vs isogenic WT; plus a heterogeneous healthy vs SNCA-triplication pair | MaxWell MaxOne / MaxTwo HD-MEA | 18 WT + 19 A53T cultures; 5 heterogeneous; 20 LNA-experiment; a quinpirole set | Weekly from DIV 7 to ~week 5, same cultures tracked | 15 min network recordings | Spike-sorted units (Kilosort) and features, stored as DeePhys `MEArecording` objects | 1.5 GB (6 .mat) | CC-BY-4.0 | Open (raw >5 TB on request) | **Age**; **disease** (weak: 2 PD vs 2 control lines, too few for leave-one-line-out) | The record says the files "can only be read" with the MATLAB DeePhys code. Dopaminergic neurons, not cortical. |
| 4 | Human cortical organoid stimulation (bioRxiv 10.1101/2025.09.01.673532), [figshare 33006353](https://doi.org/10.6084/m9.figshare.33006353) | Organoid (human cortical; 2 iPSC lines) | 3Brain BioCAM DupleX, 4096 el | 7 organoids, 417 units | Single age: 310 ± 67 days | ~40 min/experiment; bipolar biphasic pulses (default 90 µA, 200 µs, 1 Hz), 30 stimuli/condition, default repeated 4× | Spike-sorted single units (Kilosort 2.5 + Phy) | 1.1 GB (one .pkl) | GPL-3.0+ | Open | **Stim** | The landing page does not say whether the pickle holds stimulus timestamps or a spontaneous baseline. Pickle is untrusted code, so open it only in an isolated environment. |
| 5 | Charlesworth et al. 2016 Neuropharmacology (G2C), [Zenodo 31085](https://doi.org/10.5281/zenodo.31085) | Rodent: mouse hippocampal. WT C57 and 129 strains plus KO Gria1, Arhgap32, Dlg2, Gnb1, Dlg4, Dlg3, Sipa1l1 | MCS 60-electrode (59 TiN) | ~90 cultures (e.g. WT-C57: 22 cultures / 76 platings) | Twice weekly, ~DIV 7–24; DIV column in metadata CSV | ~15 min (just over 900 s) | Unsorted multi-unit spike times, tab-separated text | 1.34 GB zip (2,819 files) | CC0 | Open | **Age** (rodent); genotype (rodent KO vs WT) | Rodent. Some files are drug-treated (APV, TTX), so filter on the Drug column. A shared CARMEN login is in the description PDF; it is not needed because Zenodo has the data. |
| 6 | DANDI:001611 (Tokyo, arXiv 2510.04084), [DANDI](https://dandiarchive.org/dandiset/001611) | Rodent: rat cortical (E18) | MaxWell MaxOne HD-MEA | 12 cultures, 27 experiments | DIV 18.4 ± 7 | 100 sessions × 256 stimuli at 1 s, with 244 s rest between sessions | Detected spikes + stim times + stim electrodes (NWB) | 39.9 GB (2,700 files) | CC-BY-4.0 | Open | **Stim** (rodent) | Rodent. Stimulation is a probabilistic inference task on 32 electrodes rather than simple probe pulses. Rest periods give spontaneous segments. |
| 7 | DANDI:002020 developing rat cortical cultures (bioRxiv 10.1101/2025.01.14.630383), [DANDI](https://dandiarchive.org/dandiset/002020) | Rodent: rat cortical (E18) | MaxWell MaxOne (1,024 of 26,400 el) | 7 cultures | Daily, 11–30 sessions per culture (activity from ~DIV 2–3; analyses to ~DIV 19+) | 30 min/day | Unsorted channel-level spike detections (NWB) | 1.18 GB (129 files) | CC-BY-4.0 | Open | **Age** (rodent) | Only 7 cultures. DIV is not in file names, and the age field is the same value for every session (looks like a placeholder). Session dates must be converted to DIV. |
| 8 | Charlesworth et al. 2015 Neural Development (cortex vs hippocampus), [GitHub sje30/g2chvcdata](https://github.com/sje30/g2chvcdata) | Rodent: mouse cortical (32 arrays) + hippocampal (61 arrays) | MCS 60-electrode | 93 arrays, 543 recordings | Every 2–3 days, DIV 7–28; DIV in file names | Not stated on the pages read | Spike timestamps, HDF5 | Small (R package repo) | GPL-2.0 | Open | **Age** (rodent) | Same lab as #5, so the data may overlap. Some files are tagged "KN62", which is not explained on the page. |
| 9 | Schröter/Akarca eLife 2025 "Homophilic wiring", [Zenodo 14544729](https://doi.org/10.5281/zenodo.14544729) | Rodent primary cortical; human iPSC neurons; organoid slices | MaxTwo 6-well / MaxOne | Rodent: sparse n=6, dense n=12; organoid slices n=6 | Sparse DIV 7/10/12/14; dense DIV 14/21/28; human sets single time point | 30-min recordings (concatenated) | Spike-sorted (Kilosort 2.5 + bombcell) | 44.2 GB (one zip) | CC-BY-4.0 | Open | **Age** (rodent, small) | Everything is in one 44 GB zip. The human parts have one time point only. |
| 10 | Lamberti / le Feber memory & stimulation (Twente), Dryad [f1vhhmh4m](https://doi.org/10.5061/dryad.f1vhhmh4m) + [qz612jmpv](https://doi.org/10.5061/dryad.qz612jmpv) (controls: dryad.18931zd2t) | Rodent: rat cortical dissociated | MEA (60-channel; model not stated) | 12 control + 15 ChR2 + 8 ChR2-background cultures (f1vh…); more in qz61… | DIV not stated | 1 h baseline, then 5 × 10 min stimulation at 0.2 Hz separated by 1 h spontaneous | Spike times + waveforms; stimuli marked as channel 60 (`StimTime` variable in the prediction set) | 21.65 GB + 14.07 GB | CC0 (Dryad) | Open | **Stim** (rodent) | Stimulus markers do not say which electrode (A or B) fired. Some cultures have optogenetic background input. |
| 11 | ETH iNeuron subtypes (Science 2025), [Zenodo 15082868](https://doi.org/10.5281/zenodo.15082868) | Human iPSC-derived iNeurons, many patterning conditions | MaxWell HD-MEA | Not verified | Not verified | Not verified | Spike-sorted (Kilosort 2.5 + bombcell), DeePhys format | 9.75 GB | CC-BY-4.0 | Open | Possibly age | Time points could not be checked (methods are in the SI; bioRxiv was rate-limited). MATLAB-only format. |
| 12 | Goal-directed learning in cortical organoids, [Zenodo 17684862](https://doi.org/10.5281/zenodo.17684862) | Organoid (cortical) | MaxWell HD-MEA | 19 organoids, 432 training cycles | Ages not given | — | Processed summaries; stimulus logs (time, electrode, amplitude); no spike timestamps | 83 MB (.pkl) | CC-BY-4.0 | Open | Stim (weak) | No spike times. Closed-loop task. |
| 13 | Human forebrain organoids (TUM, FinalSpark Neuroplatform), [Zenodo 22755004](https://doi.org/10.5281/zenodo.22755004) (v1: 18298694) | Organoid (human forebrain, FinalSpark-made) | 8-electrode planar MEA | Number not stated | 75–367 days (median 136); repeat recordings not stated (likely one per organoid) | 600 s (1800 s for 58%) | Spike times (6× RMS, manually checked) | 217 MB | CC-BY-4.0 | Open | Age (weak, probably cross-sectional) | FinalSpark-origin organoids, the same source as the fs369/fs437 data rejected earlier. Only 8 electrodes. |
| 14 | Sharf et al. 2022 organoid slices, [Dryad D9031Z](https://doi.org/10.25349/D9031Z) | Organoid slices (human) | MaxOne + Neuropixels | Few organoids | ~6–7 months | — | Raw .h5 + Kilosort output | 70.9 GB | CC0 | Open | None of the 3 tasks well | Single age. Useful only as extra organoid pretraining data. |
| 15 | Lassers/Brewer hippocampal subregions, [Dryad 7h44j1013](https://doi.org/10.5061/dryad.7h44j1013) | Rodent: rat hippocampal subregion co-cultures (PDMS, 4 wells) | MCS MEA120 | 9 arrays (6 stimulated) | DIV 21–26 | — | Spike times (sorted axons, well spikes), .mat | 3.13 GB | CC0 | Open | Stim (weak) | No stimulus-timestamp files. Unusual compartmental prep. |
| 16 | Isomura et al. 2023 Nat Commun, [GitHub reverse_engineering/invitro](https://github.com/takuyaisomura/reverse_engineering) | Rodent: rat cortical | NF Corp 64-el MEA | 21 control cultures (30 experiments) + drug groups | DIV 18–83 | 100 sessions × 256 stimuli | Stimulus-locked response counts only | ~34 MB | GPL-3.0 (repo) | Open | Stim (weak) | Processed responses only; no spontaneous spike trains. |
| 17 | Closed-loop RL control (Porto), [Zenodo 21891175](https://doi.org/10.5281/zenodo.21891175) | Cultured neurons (species not stated on record) | MEA (type not stated) | Not stated | Not stated | — | "Raw data" zip | 3.15 GB | CC-BY-4.0 | Open | Stim (unverified) | Details are only in preprint 10.64898/2026.07.13.738298, which was not read. |
| 18 | autoMEA (Erasmus MC), [Zenodo 12685150](https://doi.org/10.5281/zenodo.12685150) | Rodent: mouse hippocampal/cortical; RHEB-p.P37L and CAMK2G variant overexpression vs control | MCS 24-well, 12 el/well | 11–13 wells/group | DIV 7, 14, 18 | — | Raw .h5 | 37.3 GB (one 36.7 GB zip) | MIT | Open | Disease (rodent variant models, weak) | Rodent, few DIVs, one big zip. |

---

## 3. Checked and rejected

**Disease (human)**
- **NDD-Ephys-dB** (Rett MECP2 isogenic lines; Mok 2022 Transl Psychiatry, Pradeepan 2024): cited as the data source, but no public URL or access route could be found.
- **van Hugte et al. 2023 Brain** (SCN1A: 5 patient + 2 control lines, MCS 24-well): data "can be requested from the corresponding author".
- **"Breaking the burst"** (Stem Cell Reports 2024; GEFS+/Dravet/Kleefstra): only code plus figure values on GitLab.
- **APL Bioengineering 2025, schizophrenia/bipolar organoids** (4 lines per class, MED64, includes post-stimulation recordings): the stated GitHub repo `ckhdd/RateCoded_MEA_Analysis` holds MATLAB code only, no data. Worth emailing the authors, since the design fits the leave-one-line-out test.
- **Ronchi et al. 2021 Adv Biol** (healthy vs A53T dopaminergic neurons, healthy vs TDP-43 motor neurons, HD-MEA): no data deposit.
- **CAMEO carbon-nanotube organoid MEA** (npj Biosensing 2026, 74 organoids, neurotypical vs Angelman): the data-availability statement could not be read (publisher page blocked). **Worth a manual check.**
- **Rett organoids (MIT), Zenodo 18487289:** restricted until 2027-12-31, and it is three-photon calcium imaging, not MEA.
- **NTNU "Criticality … proteinopathy"** (Mendeley x9w8x7xxr4, 44d8wbxgr8, m47bzbn425, zv3rktym53, z96xpvvvyy): disease is induced with α-synuclein fibrils, not patient lines. Few MEAs; time points not stated.
- **Mossink MEA bench 2021:** already known.

**Age / development**
- **Wagenaar, Pine & Potter 2006** (rat, 58 cultures, near-daily DIV 3–35, spontaneous + stimulation, ~45 GB): would be an ideal rodent age and stimulation set, but potterlab.bme.gatech.edu/development-data returns 404 as of today. Only a Feb-2026 Wayback snapshot of the landing page exists.
- **Fair et al. 2020 Stem Cell Reports** (organoids on MED64, days 34–161): only scRNA-seq was deposited.
- **Habibey et al. 2022 Frontiers** (NGN2 on MaxOne, 22–90 dpi): only 3 chips, and data are on request.
- **Tampere neuron–astrocyte co-cultures, Zenodo 7741379** (rat, DIV 14/19/28): access is restricted.
- **EPA network-formation assay** (data.gov 10.23719/1503191, 10.23719/1412682): well-level parameters and summary Excel files only. The raw .raw files are on lab storage.
- **PLOS ONE 2024 NGN2 + human astrocytes** (figshare S1–S5): well-level summary CSVs only.
- **Smirnova lab organoid learning** (Commun Biol 2025): only code on Zenodo; source data are in supplementary files.
- **Liquid-metal 3D MEA organoids, figshare 24764508:** figure source data only.
- **Zenodo 12569216** ("2D cortical human neuron from ipsc – HD-MEA", 48 MB): no description or metadata, so it is unusable.
- **Zenodo 22645245** (organoid MEA interface, 0.1 MB, no description).
- **Zenodo 14363732** (Trento, MCS-60 raw, 36 GB): culture type and time points are not stated in the record.
- **Tohoku modular cultures, Zenodo 18654317:** spike-raster CSVs with DIV in the file names, but the culture species and number of chips were not verified. A minor lead.
- **DANDI:001747 SpikeCanvas:** mouse organoids, 1 subject, 1.6 TB, no ages.
- **DANDI 000893, 001263, 001355, 001557:** empty drafts with no assets.

**Stimulation**
- **DishBrain** (OSF 5u6qv): game-performance dataframes, not spike trains.
- **Parodi et al. 2024 Frontiers Mol Neurosci** (hiPSC on 3Brain with electrical stimulation): data "will be made available by the authors", so by request.
- **Cortical Labs CL1:** no public dataset found; Zenodo 22639757 is only a conference poster.
- **DANDI:000774:** in vivo mouse V1 Neuropixels stimulation, not a culture.
- **logLIRA** (Zenodo 16642111) and **PseudoSorter** (Zenodo 14294632): semisynthetic or simulated data.
- **FORTH closed-loop iPSC, Zenodo 11493744:** a single 107 MB recording with minimal documentation.
- **Abby / MEA-data-under-multi-modal-neuromodulation (GIN):** an empty repository.
- **GIN `stimulating_modular_cultures`:** calcium imaging with optogenetics, not MEA.

**Other**
- **BIN1 rat hippocampal overexpression, Dryad rbnzs7h8z** (raw Axion .spk, 2.1 GB): a rodent overexpression model; recording days not given.
- **OrganoidMap (Zenodo 18188640):** a literature table.
- **"Axon" pipeline preprint (Zenodo 20492812):** no data. It uses DANDI 001603, 001132, 000774 and 001611.

**Already known (skipped):** KCL figshare 30394168 / 28669838 / 30383891 / 30393461; DANDI 001872, 001603, 001336; Mossink Mendeley bvt5swtc5h; Tampere GIN Comparative_MEA_dataset (and its forks); FinalSpark (paid); DANDI 000732, 001268, 001132, 000626, 001850, 001374.

---

## 4. Where the age is counted from (top picks)

- **Trujillo organoids (Zenodo 4751759):**
  - Age is counted in weeks of differentiation, i.e. from the start of organoid generation.
  - Organoids were plated on the MEA at 6 weeks, and weekly recording began 2 weeks after plating, at about week 8.
  - Files are named by recording date (`LFP_Sp_YYMMDD.mat`). The authors' code (`voytekresearch/OscillatoryOrganoids`, `scripts/corticoid_script.m`) converts dates to age as `weeks = (days since first recording + 1)/7 + 7`. The first file, 2016-07-31, is about week 7.1; the last, 2017-03-16, is about week 39.7.
- **MEA-NAP NGN2 neurons:** DIV 14/21/28/35 appear in the file names. The pages read do not say whether day 0 is doxycycline induction or plating onto the MEA; check the Cell Reports Methods 2024 STAR Methods.
- **DeePhys:** days since plating on the HD-MEA ("weekly recordings began 7 days after plating").
- **Milan organoid stimulation:** organoid age 310 ± 67 days, counted from organoid generation. Single time point, so it is not usable for age.
- **Charlesworth G2C mouse cultures:** DIV from plating of E17–18 hippocampal neurons, given per file in `00g2cdata.csv` (Age column).
- **Runners-up:**
  - DANDI:001611: DIV from plating (18.4 ± 7).
  - DANDI:002020: DIV from plating of E18 cortex. Not stored per file, so infer it from session dates; activity first appears at about DIV 2–3.
  - Schröter eLife: DIV from plating.
