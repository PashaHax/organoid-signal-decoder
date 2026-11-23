# Kleefstra vs MELAS on MEA: what the papers say (literature notes, 2026-11-23)

Research only. No data were downloaded and no project code was run. All claims below come from the papers and supplements listed in section 5. Anything that is my own reasoning is marked **Inference**.

How the sources were read:
- Mossink et al. 2021: full text from Europe PMC, plus all three supplement files (Document S1, Table S4 statistics, Document S2). PMC's own file links sit behind a bot check, so the supplements came through the Europe PMC API instead.
- Frega et al. 2019 (Kleefstra): full text and Supplementary Information PDF.
- Klein Gunnewiek et al. 2020 (MELAS, Cell Reports): the publisher pages (cell.com, sciencedirect.com) returned HTTP 403. I used the abstract (Europe PMC) and the 2019 bioRxiv preprint (v1). The published version may differ in details.
- Klein Gunnewiek et al. 2021 (MELAS + sonlicromanol, Stem Cell Reports): full text.

---

## 0. Line key (from the Mossink 2021 supplement)

This matters for the test set. Five of the seven patient lines have their own "isogenic control" (a clone from the same person) among the ten controls. Only five controls are independent healthy donors (C1, C6, C7, C8, C10).

| Line | What it is | Partner |
|---|---|---|
| KS1 | KS patient, 13-year-old female (EHMT1 frameshift p.Tyr1061fs, per Frega 2019) | none |
| KS2 | KS patient, 12-year-old female (EHMT1 missense p.Cys1042Tyr, per Frega 2019) | none |
| KS3 / C9 | Donor with a **mosaic** 233 kb 9q34 deletion (EHMT1 + CACNA1B). KS3 carries the deletion; C9 is a clone without it. Called KSMOS / CMOS in Frega 2019. | each other |
| KS4 / C10 | C10 = healthy 51-year-old male. KS4 = C10 with a **CRISPR-made** heterozygous EHMT1 mutation. Called KSCRISPR / CCRISPR in Frega 2019. | each other |
| M1 / C2 | MELAS donor, 17-year-old female. M1 = 66% m.3243A>G; C2 = 0% clone. | each other |
| M2 / C4 | MELAS donor, 45-year-old female. M2 = 80%; C4 = 0%. | each other |
| M3 / C5 | MELAS donor, 42-year-old male. M3 = 70%; C5 = 0%. | each other |
| C3 | 0% clone from a third MELAS donor (30-year-old male); no patient partner in this paper | none |

Note: Frega 2019 numbers its own controls C1 and C2 differently. "C1/C2" in Frega are not the same lines as Mossink's C1/C2.

Source: Mossink 2021, Document S1, "hiPSC line origin and generation" ([10.1016/j.stemcr.2021.07.001](https://doi.org/10.1016/j.stemcr.2021.07.001)).

**Consequence for the project's test set (stated fact + inference):** Control10 and KS4 come from the same person. So the test set holds one clean isogenic pair (Control10 vs KS4). MELAS3's isogenic control (C5) is in the training set.

---

## 1. Short answers

### Q1. Which MEA parameters differ, and in which direction?

**KS vs control.** KS networks fire network bursts less often, and each burst lasts longer. The gaps between network bursts are longer and more irregular (higher CV of the inter-burst interval). A smaller share of spikes falls outside network bursts. The overall firing rate of the patient lines was similar to controls ([Frega 2019](https://doi.org/10.1038/s41467-019-12947-3), Fig. 2i–p). Mossink 2021 adds a changed network-burst shape with a longer decay time, and lower synchrony and weaker functional links ([Mossink 2021](https://doi.org/10.1016/j.stemcr.2021.07.001), Fig. 3G–K, S4D–E). KS network bursts often contain several "fragments", which an NMDA-receptor blocker removes ([Doorn 2024](https://doi.org/10.1016/j.stemcr.2024.09.001); [Frega 2019](https://doi.org/10.1038/s41467-019-12947-3)).

**MELAS vs control.** MELAS networks have a much lower firing rate and far fewer network bursts. Many wells have no network bursts at all, so Mossink could only use 7 parameters for MELAS. The percentage of random spikes (spikes outside any burst) rises from about 41% to about 88%. Single-channel bursts are shorter. Synchrony and link strength are lower. Mossink saw no difference in network-burst shape, rise time or decay time against the control pool ([Mossink 2021](https://doi.org/10.1016/j.stemcr.2021.07.001), Fig. 3C–F, S4A–C; [Klein Gunnewiek 2021](https://doi.org/10.1016/j.stemcr.2021.07.002), Fig. 1).

**Opposite directions: yes, two.**
- **Burst duration:** KS longer (1.36 s), MELAS shorter (0.24 s), control 0.51 s.
- **Share of spikes outside bursts (PRS):** KS lower (Frega 2019), MELAS much higher (88% vs 41%).

Mossink separated all three groups in a 3D plot of exactly **PRS, burst duration and network burst rate** (Fig. 3N). They say the two diseases "cluster away from each other". Network burst rate and synchrony both go down in both diseases, so they cannot tell KS from MELAS on their own.

### Q2. Does MELAS severity depend on heteroplasmy? What were the levels?

The Mossink supplement gives **M1 = 66%, M2 = 80%, M3 = 70%** m.3243A>G, with 0% for the matched controls C2, C4, C5. The main text rounds this to "0% or ±60%" ([Mossink 2021](https://doi.org/10.1016/j.stemcr.2021.07.001), Experimental procedures and Document S1). So all three MELAS lines are high-heteroplasmy lines. The MEA studies compared only 0% clones with high (about 60–84%) clones. None of them tested intermediate levels, so a dose–response on MEA is not shown ([Klein Gunnewiek 2019 preprint](https://doi.org/10.1101/720227); [Klein Gunnewiek 2021](https://doi.org/10.1016/j.stemcr.2021.07.002)). Lines do differ at similar levels: in the 2021 paper one high line (HH2) was clearly less affected, and in the preprint two lines (HH1, HH3) had "virtually no network bursts" while two others still had them. Papers do not say which HH number matches which M number. Outside MEA, a 2025 organoid preprint reports heteroplasmy-dependent changes in cortical neurons ([Hathazi 2025](https://doi.org/10.1101/2025.03.21.644499), abstract only), so heteroplasmy level does matter biologically. In Mossink's per-line table, **M3 is as hypoactive as M1 and M2** (see table in section 2). Nothing in the paper describes M3 as KS-like.

### Q3. What does culturing without BDNF do? Is "noBDNF" mentioned anywhere?

**Not mentioned anywhere I could read.** The Mossink methods say every culture got 10 ng/mL BDNF and 10 ng/mL NT3. I searched the main text, Document S1, Table S4 and Document S2: none mention a no-BDNF condition. The only documented exception is that C1, C6 and C7 were partly grown without doxycycline from DIV 13, with "no significant effect" ([Mossink 2021](https://doi.org/10.1016/j.stemcr.2021.07.001)). The Mendeley page does not mention BDNF either ([10.17632/bvt5swtc5h.1](https://doi.org/10.17632/bvt5swtc5h.1)). Mossink reports KS4 with **n = 12 wells**, and Frega 2019 reports KSCRISPR with **n = 12** (Supp. Fig. 6). **Inference:** the published KS4 numbers probably include the 6 noBDNF wells, because the total matches the 12 KS4 wells in the public data.

I found **no published MEA experiment** that removes BDNF from Ngn2 + astrocyte networks. The indirect evidence points one way. Added BDNF raises the rate and size of excitatory synaptic currents in rat hippocampal cultures ([Rauti 2020](https://doi.org/10.1186/s13041-020-00582-9)). Blocking the BDNF receptor TrkB for two weeks in mouse hippocampal cultures halved the number of large network bursts and the spikes per burst, and almost removed network "hubs" ([Mishchenko 2019](https://doi.org/10.3389/fphys.2018.01925)). **Inference:** noBDNF wells would likely show lower rate, less bursting and less synchrony. On our 9 activity features that moves them toward the MELAS profile. The effect is probably milder than a TrkB block, because neurons and rat astrocytes still make their own BDNF and NT3 is still added.

A possible reason for the noBDNF arm (**speculation**): EHMT1 helps switch off the BDNF gene during homeostatic plasticity ([Benevento 2016](https://doi.org/10.1016/j.neuron.2016.06.003)), and KS neurons show less of EHMT1's repressive mark at the BDNF promoter ([Frega 2019](https://doi.org/10.1038/s41467-019-12947-3), Fig. 5b). So the lab may have tested whether extra BDNF drives the KS phenotype.

### Q4. Is the Control2 / MELAS1 link explained?

**Yes, partly.** C2 and M1 are an isogenic set from the same 17-year-old female MELAS donor. C2 is a clone with 0% m.3243A>G and M1 a clone with 66% ([Mossink 2021](https://doi.org/10.1016/j.stemcr.2021.07.001), Document S1). This does **not** explain byte-identical files. Two different clones in two different wells cannot produce the same spike file. **Inference:** the nine identical wells are most likely an export or filing duplicate. Mossink also flags C2 as an unusual control: it had about 1.4 network bursts/min against 3.2 for the pool. They note that the C2–M1 pair showed smaller differences "mainly driven by" C2 rather than by a milder M1. The paper lists C2 with 17 wells and M1 with 24 wells (Table S4, Fig. 4).

### Q5. Any other public MEA dataset with several KS or MELAS lines?

**None found.** The closest options all need an email to the authors:
- MELAS: [Klein Gunnewiek 2021](https://doi.org/10.1016/j.stemcr.2021.07.002) has 3 isogenic MELAS sets recorded at DIV 30, 37 and 44. Only the RNA-seq is public (GEO GSE154825).
- KS: [Frega 2019](https://doi.org/10.1038/s41467-019-12947-3) has KS1, KS2, KSMOS, KSCRISPR and 4 controls. Data are "available from the corresponding author on reasonable request". A Source Data file gives per-figure values only.
- Autism: [Deneault 2019](https://doi.org/10.7554/eLife.40092) recorded Ngn2 neurons from 53 lines of 25 people with autism plus family members, including EHMT2 lines (EHMT2 is EHMT1's partner enzyme). MEA data are "available upon request". Only summary files come with the paper.
- Dravet / GEFS+: [van Hugte 2023](https://doi.org/10.1093/brain/awad245) used the same Radboud protocol with 5 SCN1A patients. Data on request.
- Angelman: the Alari et al. Zenodo record ([10.5281/zenodo.17224410](https://doi.org/10.5281/zenodo.17224410)) covers 11 patient lines, but the files are **restricted** and the page does not say they are MEA spike files.
- Open, healthy lines only: [Kapucu 2022](https://doi.org/10.1038/s41597-022-01242-4) (G-Node, CC BY 4.0).
- A 2026 JCI paper on Kleefstra astrocytes ([10.1172/JCI195803](https://doi.org/10.1172/JCI195803)) uses iPSC neurons on MEA. The JCI site refused the connection, so its data statement is unchecked.

A 2022 review still called for a public MEA repository for these models ([McCready 2022](https://doi.org/10.3390/biology11020316)). The broader search is in `docs/review/dataset_search.md`.

---

## 2. Parameter table

Numbers are means from Mossink 2021 Table S4 (wells recorded at DIV 27–35). The control pool is 278 wells from 10 lines; "KS all" is 58 wells; "MELAS all" is 115 wells. Table S4 has a few obvious copy-paste errors (for example, some NIBI rows repeat NBR values), so treat single numbers with care.

| MEA parameter | KS vs control | MELAS vs control | Source |
|---|---|---|---|
| Mean firing rate (MFR) | About the same in patient lines (Frega). KS4 alone: 1.10 vs 2.33 Hz for its own control C10 (lower). | **Much lower**: 0.85 vs 3.48 Hz | Frega 2019 Fig. 2i; Mossink Table S4 |
| Network burst rate (NBR) | Lower: 1.54 vs 3.18 /min | **Much lower**: 0.29 vs 3.18 /min; many wells have none | Mossink Table S4 |
| Single-channel burst rate (BR) | Lower (e.g. KS4 1.60 vs 4.95 /min) | Not affected in the 2021 study | Mossink Table S4 (Fig. S4F); Klein Gunnewiek 2021 |
| **Burst duration (BD)** | **Longer**: 1.36 vs 0.51 s | **Shorter**: 0.24 vs 0.51 s | Mossink Table S4 — **opposite** |
| **% spikes outside bursts (PRS)** | **Lower** (smaller share outside network bursts) | **Higher**: 88% vs 41% | Frega 2019 Fig. 2o; Mossink Table S4 — **opposite** |
| Network burst duration (NBD) | Longer: 3.00 vs 1.28 s | Mostly not computable (too few network bursts). Unchanged in the lines where it could be measured (preprint). | Mossink Table S4; Klein Gunnewiek 2019 preprint |
| Interval between network bursts | Longer | Not reported (too few network bursts) | Frega 2019 Fig. 2l, 2n |
| Irregularity (CV of network-burst interval) | Higher (more irregular) | Not reported | Frega 2019 Fig. 2p |
| Network-burst shape / decay time (DT) | Changed shape; DT longer: 1.39 vs 0.71 s | No difference from control pool (text) | Mossink Fig. 3J–K, S4A |
| Fragmented network bursts | Present; removed by NMDA-receptor block | Not reported | Doorn 2024; Frega 2019 |
| Synchrony (C0, Cpeak) | Lower (C0 0.005 vs 0.009) | Lower, more so (C0 0.003 vs 0.009) | Mossink Table S4 (Fig. S4) |
| Link weight | Lower | Lower | Mossink Table S4 (Fig. S4) |
| Number of functional links | No change | No change | Mossink Table S4 (Fig. S4) |
| ISI CV, population Fano factor | Not reported | Not reported | — |

Per-line values for the test lines and their partners (Mossink Table S4, Fig. 4):

| Pair | MFR (Hz) | NBR (/min) | PRS (%) | BD (s) | Other |
|---|---|---|---|---|---|
| C10 → **KS4** | 2.33 → 1.10 | 2.31 → 0.50 | — | 0.44 → 0.74 | DT 0.53 → 1.22 s; NBD only "a trend" |
| C5 → **M3** | 3.47 → 0.88 | 2.90 → 0.30 | 45 → 88 | 0.56 → 0.26 | |
| C2 → M1 | 1.76 → 0.79 | 1.47 → 0.15 | 59 → 92 | 0.46 → 0.24 | |
| C4 → M2 | 2.03 → 0.82 | 3.47 → 0.41 | 50 → 86 | 0.34 → 0.17 | |

**Parameters that could separate KS from MELAS:** burst duration and PRS (opposite directions). Network-burst duration, burst shape and decay time also help (up in KS, not changed in MELAS). Firing rate helps partly (strongly down in MELAS, about normal in most KS lines). Network burst rate, synchrony and link weight drop in both diseases, so they mainly separate patient from control.

---

## 3. What this means for the KS4 / MELAS3 swap (all **Inference**)

1. **The 9 features mostly measure "how much activity" and "how synchronous".** Both diseases push these down, so the model can tell patient from control. But the two measures that go in opposite directions, burst duration and PRS, are not clearly in the feature set. The model has probably learned a severity scale: control > KS > MELAS. Check whether the "burst measures" include mean burst duration and the fraction of spikes outside bursts.
2. **KS4 is the most hypoactive KS line in the paper.** Its firing rate is half that of its own control. Its network burst rate (0.50/min) is close to the MELAS lines (0.15–0.41/min). Mossink says KS4's differences were "more pronounced" than in the other KS lines, but its network-burst lengthening was only "a trend". On a severity scale KS4 lands next to MELAS, so a "KS4 → MELAS" call is what such a model would predict.
3. **The noBDNF wells probably make this worse.** Less trophic support most likely means less activity and bursting. All six noBDNF wells are also on one plate (MEA31), and Mossink found that MEA batch explained 69% of the variance in one control line. So the BDNF effect and the plate effect cannot be separated. The project's finding that most noBDNF wells are called MELAS fits this.
4. **KS4's burst duration still points the right way.** 0.74 s is above its control (0.44 s) and well above any MELAS line (0.17–0.26 s). A model that used burst duration directly might call KS4 correctly.
5. **MELAS3 → KS is not predicted by the papers.** M3's published means are as hypoactive as M1 and M2. Possible reasons, none tested:
   - M3 has many wells (68) over many plates, so some wells or plates may be more active than the mean.
   - Its own control C5 is one of the more active controls (3.47 Hz), so M3 may start from a higher baseline.
   - The MELAS training class rests on only two donors (M1, M2). Part of M1 may be mislabelled because of the nine wells duplicated with C2.
6. **With three test lines, the swap is only two line-level calls.** Both papers document real line-to-line differences inside each disease. The swap shows that KS vs MELAS is the weak part of the model; the development balanced accuracy (~0.63) says the same. It does not show that MEA data cannot separate the two diseases. Mossink did separate them, using PRS, burst duration and network burst rate.

**Checks that would test these ideas (suggestions only, not run):**
- Add burst duration, PRS, network-burst duration and decay time as features and re-run.
- Score KS4 twice, with and without the noBDNF wells.
- Compare KS4 directly with Control10 (same person): KS4 should show lower NBR and longer bursts and decay.
- Look at PRS and burst duration in the MELAS3 wells.
- Drop the nine duplicated C2/M1 wells from both classes.

---

## 4. Wording for the report (fact vs inference)

- Stated in sources: KS = fewer, longer, more irregular network bursts with normal firing rate. MELAS = low firing, few network bursts, mostly random spikes, short bursts. Burst duration and PRS go in opposite directions.
- Stated in sources: Control10 and KS4 are an isogenic CRISPR pair. C2 and M1 come from the same MELAS donor. M1, M2 and M3 carry 66%, 80% and 70% m.3243A>G.
- Not found in any source: a noBDNF condition. Raw data from other KS or MELAS lines.
- Our inference: the model ranks severity rather than disease type, and KS4 (most hypoactive KS line, half its wells without BDNF) falls on the MELAS side.

---

## 5. Sources

1. Mossink B, et al. Human neuronal networks on micro-electrode arrays are a highly robust tool to study disease-specific genotype-phenotype correlations in vitro. *Stem Cell Reports* 2021;16(9):2182–2196. [10.1016/j.stemcr.2021.07.001](https://doi.org/10.1016/j.stemcr.2021.07.001). Full text: [PMC8452490](https://pmc.ncbi.nlm.nih.gov/articles/PMC8452490/). Supplements (Document S1, Table S4, Document S2) obtained through the Europe PMC API: `https://www.ebi.ac.uk/europepmc/webservices/rest/PMC8452490/supplementaryFiles`.
2. Mossink B, et al. MEA dataset, Mendeley Data, v1 (2021). [10.17632/bvt5swtc5h.1](https://doi.org/10.17632/bvt5swtc5h.1). The landing page was read; no files were downloaded.
3. Frega M, et al. Neuronal network dysfunction in a model for Kleefstra syndrome mediated by enhanced NMDAR signaling. *Nat Commun* 2019;10:4928. [10.1038/s41467-019-12947-3](https://doi.org/10.1038/s41467-019-12947-3) ([PMC6821803](https://pmc.ncbi.nlm.nih.gov/articles/PMC6821803/)); Supplementary Information (MOESM1).
4. Klein Gunnewiek TM, et al. m.3243A>G-induced mitochondrial dysfunction impairs human neuronal development and reduces neuronal network activity and synchronicity. *Cell Rep* 2020;31(3):107538. [10.1016/j.celrep.2020.107538](https://doi.org/10.1016/j.celrep.2020.107538). The publisher page was blocked (403). Abstract via Europe PMC (PMID 32320658). Details from the preprint: [bioRxiv 10.1101/720227](https://doi.org/10.1101/720227) (v1, 2019).
5. Klein Gunnewiek TM, et al. Sonlicromanol improves neuronal network dysfunction and transcriptome changes linked to m.3243A>G heteroplasmy in iPSC-derived neurons. *Stem Cell Reports* 2021;16(9):2197–2212. [10.1016/j.stemcr.2021.07.002](https://doi.org/10.1016/j.stemcr.2021.07.002) ([PMC8452519](https://pmc.ncbi.nlm.nih.gov/articles/PMC8452519/)).
6. Doorn N, et al. Breaking the burst: Unveiling mechanisms behind fragmented network bursts in patient-derived neurons. *Stem Cell Reports* 2024;19. [10.1016/j.stemcr.2024.09.001](https://doi.org/10.1016/j.stemcr.2024.09.001) ([PMC11589196](https://pmc.ncbi.nlm.nih.gov/articles/PMC11589196/)).
7. Benevento M, et al. Histone methylation by the Kleefstra syndrome protein EHMT1 mediates homeostatic synaptic scaling. *Neuron* 2016;91(2):341–355. [10.1016/j.neuron.2016.06.003](https://doi.org/10.1016/j.neuron.2016.06.003). Only the abstract was read, via Europe PMC; the publisher page was blocked.
8. Mishchenko TA, et al. Features of neural network formation and their functions in primary hippocampal cultures in the context of chronic TrkB receptor system influence. *Front Physiol* 2018 (online Jan 2019);9:1925. [10.3389/fphys.2018.01925](https://doi.org/10.3389/fphys.2018.01925) ([PMC6335358](https://pmc.ncbi.nlm.nih.gov/articles/PMC6335358/)).
9. Rauti R, et al. BDNF impact on synaptic dynamics: extra or intracellular long-term release differently regulates cultured hippocampal synapses. *Mol Brain* 2020;13:43. [10.1186/s13041-020-00582-9](https://doi.org/10.1186/s13041-020-00582-9).
10. Deneault E, et al. CNTN5−/+ or EHMT2−/+ human iPSC-derived neurons from individuals with autism develop hyperactive neuronal networks. *eLife* 2019;8:e40092. [10.7554/eLife.40092](https://doi.org/10.7554/eLife.40092) ([PMC6372285](https://pmc.ncbi.nlm.nih.gov/articles/PMC6372285/)).
11. van Hugte EJH, et al. SCN1A-deficient excitatory neuronal networks display mutation-specific phenotypes. *Brain* 2023;146. [10.1093/brain/awad245](https://doi.org/10.1093/brain/awad245) ([PMC10689919](https://pmc.ncbi.nlm.nih.gov/articles/PMC10689919/)).
12. Alari V, Russo S. Phenotyping iPSC-derived neurons from Angelman patients… Zenodo (restricted), 2025. [10.5281/zenodo.17224410](https://doi.org/10.5281/zenodo.17224410).
13. Kapucu FE, et al. Comparative microelectrode array data of the functional development of hPSC-derived and rat neuronal networks. *Sci Data* 2022;9:120. [10.1038/s41597-022-01242-4](https://doi.org/10.1038/s41597-022-01242-4).
14. McCready FP, et al. Multielectrode arrays for functional phenotyping of neurons from iPSC models of neurodevelopmental disorders. *Biology* 2022;11(2):316. [10.3390/biology11020316](https://doi.org/10.3390/biology11020316). Only the search abstract was seen.
15. Kleefstra syndrome astrocytes and olanzapine, *J Clin Invest* 2026. [10.1172/JCI195803](https://doi.org/10.1172/JCI195803). Only search snippets were seen; the site refused the connection, so the data statement is unchecked.
16. Hathazi D, et al. Mitochondrial DNA heteroplasmy drives cortical neuronal disturbances in human organoids harbouring the common m.3243A>G mutation. bioRxiv 2025. [10.1101/2025.03.21.644499](https://doi.org/10.1101/2025.03.21.644499). Only the abstract was read. It reports heteroplasmy-dependent changes in organoids (transcriptomics, no MEA).
