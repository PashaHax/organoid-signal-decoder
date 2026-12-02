# Literature Notes
---
Notes on each paper
---

## 1. Electrophysiological development and functional plasticity in dissociated human cerebral organoids across multiple cell lines

* **Citation:** Pavlinek, A., Dutan Polit, L., Nagy, R., APEX consortium, Lancaster, M. A., Vernon, A. C., & Srivastava, D. P. (2025). Electrophysiological development and functional plasticity in dissociated human cerebral organoids across multiple cell lines. *bioRxiv*. https://doi.org/10.1101/2025.03.24.644896
* **Research Question:** How consistently do electrophysiological network properties and functional synaptic plasticity develop over time across different donor cell lines, chromosomal sexes, and differentiation batches in dissociated human cerebral organoids?
* **Organoids & Hardware:** Unguided human cerebral organoids derived from 6 donor lines (2 ESC, 4 iPSC) cultured to 45 DIV, pooled (minimum 6 organoids per batch), enzymatically dissociated, and plated onto **Axion Maestro** multi-well planar MEAs (**16 electrodes/well**), sampled at **12.5 kHz**.
* **Key Findings:** Dissociated organoid networks consistently increase in mean firing rate, network burst frequency, and functional connectivity over developmental time across all lines, and exhibit functional plasticity after chemical long-term potentiation (chLTP) and $17\beta$-estradiol exposure. However, wells cluster strongly by differentiation batch and donor cell line rather than biological sex, showing that batch-to-batch and line-to-line variability dominates baseline electrophysiological profiles even as temporal maturation trajectories remain conserved.
* **What Matters for Our Project:** Batch and donor effects produce strong plate-level domain shifts in feature space—explaining why donor/cell-line classifiers fail to generalise to unseen plates—whereas developmental age follows a monotonic, cross-batch trajectory (firing rate and synchrony increase reliably over DIV) that remains learnable across plate splits.

---

## 2. Human neuronal networks on micro-electrode arrays are a highly robust tool to study disease-specific genotype-phenotype correlations in vitro

* **Citation:** Mossink, B., Verboven, A. H. A., van Hugte, E. J. H., Klein Gunnewiek, T. M., Parodi, G., Linda, K., Schoenmaker, C., Kleefstra, T., Kozicz, T., van Bokhoven, H., Schubert, D., Nadif Kasri, N., & Frega, M. (2021). Human neuronal networks on micro-electrode arrays are a highly robust tool to study disease-specific genotype-phenotype correlations in vitro. *Stem Cell Reports*, *16*(9), 2182–2196. https://doi.org/10.1016/j.stemcr.2021.07.001
* **Research Question:** How reproducible are MEA-derived network phenotypes across independent differentiation batches and healthy donors, and what sample sizes and quality controls are needed to reliably detect disease-specific phenotypes (Mossink et al., 2021)?
* **Organoids & Hardware:** 2D human iPSC-derived excitatory neuronal networks (NGN2-induced; 10 healthy control lines plus neurodevelopmental disorder lines) plated on **Multi Channel Systems** 24-well planar MEAs (**12 electrodes/well**), recorded for 10 minutes per session at **10 kHz** (Mossink et al., 2021).
* **Key Findings:** Healthy human neuronal networks converge onto a reproducible baseline phenotype in which network burst duration, percentage of spikes outside network bursts, and coefficient of variation of inter-burst intervals show the lowest intra- and inter-line variability. In contrast, mean firing rate and single-channel burst rate vary substantially across batches, requiring multiple independent batches per line and strict exclusion of low-activity wells (Mossink et al., 2021).
* **What Matters for Our Project:** Their well-level quality-control filtering (excluding inactive electrodes and low-firing wells before computing network statistics) and their demonstration that burst-structure metrics (network burst duration and inter-burst CV) are far more batch-invariant than raw firing rate directly guide both pretraining filtering and feature selection (Mossink et al., 2021).

---

## 3. The Statistical Analysis of Brain Organoid MEA Data

* **Citation:** Pignatelli, A., & Alam El Din, D.-M. (2026, June 30). *The statistical analysis of brain organoid MEA data* (Dandiset 001872). DANDI Archive. https://dandiarchive.org/dandiset/001872
* **Research Question:** How do longitudinal electrophysiological firing patterns and statistical spike-train properties evolve across developmental age in human brain organoids?
* **Organoids & Hardware:** Human brain organoids recorded across multiple developmental timepoints on planar/high-density MEAs and stored in Neurodata Without Borders (NWB) format (120 assets; per-file channel counts and sampling rates are stored in each NWB asset's `electrode` and `ElectricalSeries` metadata).
* **Key Findings:** Over developmental maturation, organoid neural networks transition from sparse, uncorrelated single-unit spiking to coordinated, population-wide bursting and structured higher-order temporal correlations. Quantifying spike-train statistics across ages establishes reproducible developmental benchmarks for functional network maturation in vitro.
* **What Matters for Our Project:** Because this independent lab dataset differs in electrode layout, channel count, and sampling rate from the Axion 16-channel recordings, evaluating it as a cross-lab age test requires channel-count-invariant features (such as distribution quantiles, normalised inter-spike interval statistics, or permutation-invariant channel pooling) rather than fixed channel ordering.

---

## 4. Preconfigured neuronal firing sequences in human brain organoids

* **Citation:** van der Molen, T., Spaeth, A., Chini, M., Hernandez, S., Kaurala, G., Schweiger, H., Duncan, C., McKenna, S., Geng, J., Lim, M., Bartram, J., Dendukuri, A., Zhang, Z., Gonzalez-Ferrer, J., Bhaskaran-Nair, K., Morson, A., Harder, C., Petzold, L., ... Hierlemann, A. (2026, September 23). *Preconfigured neuronal firing sequences in human brain organoids* (Dandiset 001603, Version 0.260923.0623). DANDI Archive. https://doi.org/10.48324/dandi.001603/0.260923.0623
* **Research Question:** Do human brain organoids generate structured, sequential neuronal firing patterns ("protosequences") intrinsically during early development in the absence of external sensory input?
* **Organoids & Hardware:** Intact and sliced human iPSC-derived brain organoids recorded on **MaxWell Biosystems MaxOne / MaxTwo** high-density CMOS MEAs (**26,400 electrodes** per chip at $17.5\ \mu\text{m}$ pitch; up to **1,024 channels** routed simultaneously), sampled at **20 kHz**.
* **Key Findings:** Brain organoids spontaneously generate non-random, temporally ordered multi-neuron firing sequences composed of a rigid, repeatable backbone alongside flexible recruited neurons. These "protosequences" closely resemble early postnatal mammalian cortex dynamics and depend on inhibitory interneuron signalling, proving that human neural circuits self-organise preconfigured temporal scaffolds prior to sensory experience.
* **What Matters for Our Project:** Because MaxOne/MaxTwo recordings sample up to 1,024 channels at 20 kHz (versus 16 channels at 12.5 kHz in the KCL dataset), pretraining requires resampling or converting raw traces into spike-time/ISI representations and accounting for high spatial redundancy across adjacent $17.5\ \mu\text{m}$ electrodes picking up the same neuron.

---

## 5. Neuromodulation in neural organoids with shell MEAs

* **Citation:** Johnson, E., & Acha, C. (2025, September 11). *Neuromodulation in neural organoids with shell MEAs* (Dandiset 001336, Version 0.250911.2228). DANDI Archive. https://doi.org/10.48324/dandi.001336/0.250911.2228
* **Research Question:** Can self-folding 3D shell microelectrode arrays wrap intact neural organoids to record spontaneous 3D spatiotemporal activity longitudinally and induce functional neuromodulation via targeted electrical stimulation?
* **Organoids & Hardware:** Intact human iPSC-derived neural organoids (6–8+ weeks old, tracked up to 33 DIV inside the device) encapsulated in custom self-folding **3-leaflet / 4-leaflet 3D shell MEAs** (**3 to 16 PEDOT-coated gold electrodes**), recorded via Intan RHX at **30 kHz**.
* **Key Findings:** Shell MEAs conformally envelop spherical organoids without flattening them, capturing spontaneous single-unit spikes, bursts, and local field potentials across 3D surfaces over multiple weeks. Delivering biphasic stimulation currents of $20\text{--}30\ \mu\text{A}$ through the shell electrodes produced a significant increase in post-stimulus neuronal firing rates, demonstrating acute neuromodulation and functional plasticity in 3D organoids.
* **What Matters for Our Project:** Recordings contain $20\text{--}30\ \mu\text{A}$ electrical stimulation epochs alongside $60\ \text{Hz}$ power-line harmonics in the LFP band; for unsupervised pretraining, stimulation artefact windows must be masked out and traces notch/bandpass filtered so the model does not encode stimulation pulses or line noise as biological signal.
