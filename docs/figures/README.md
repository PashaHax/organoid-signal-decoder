# Report figures (final tests)

Made by `python docs/figures/make_figures.py` (from the repo root) from the saved results in
`data/processed/kcl/results/` (local; also in `final_results.zip`) and `docs/cross_lab_results.json`.
Nothing is refitted. Numbers and rules: `docs/experiments.md` (2026-10-22 notes) and `docs/cross_lab_test.md`.

| File | What it shows | Suggested caption |
|---|---|---|
| `pairs_overview.png` | Pair accuracy ("which of two recordings is older?") for logistic regression and variants 18 and 19, on development data, KCL batch 3, DANDI:001872 and Trujillo et al. 2019 | The network + features model is best within KCL, including on a batch it never saw (0.690 vs 0.636). In other labs it works only where activity rises with age (Trujillo, 0.888, carried by its features); the network alone fails there (0.253), at activity levels it never saw in training. |
| `batch3_vs_bar.png` | KCL batch 3: each seed's gain over logistic regression, 95% interval from resampling wells | Variant 19 beats the logistic-regression bar in all three seeds (+0.044 to +0.069); variant 18 in one of three; the ensemble ties. |
| `cross_lab_001872.png` | DANDI:001872: pair accuracy with 95% interval, plus post-peak pairs (days 57-75) | Nothing learned on KCL transfers to another lab. Where activity falls with age (post-peak), the "more spikes = older" rule reverses (0.306), and the learned models mostly reverse with it. |
| `age_dev_vs_final.png` | Single-recording age, exact-day balanced accuracy: development vs KCL batch 3 | Exact day stays near 0.4 for every method; on batch 3 the networks don't beat the best baselines (random forest, 0.428-0.442). |
| `confidence_batch3.png` | KCL batch 3: accuracy on the most confident share of pairs, and calibration gap (ECE) | Confident answers are more reliable for every method; variant 19 is best calibrated (ECE 0.070 vs 0.116 for logistic regression), though less than on development data. |
| `new_lab_trujillo.png` | Trujillo et al. 2019 (UCSD organoids, 8 wells, 39 dates): pair accuracy with 95% interval for every method, plus pairs 7-27 days apart | In a second lab where activity rises with age, the activity features transfer (0.89, and 0.70 on gaps like KCL's), but the network alone doesn't (0.25), because these recordings are far busier than its training data. |
| `network_activity_range.png` | The network's (variant 18) score against each recording's activity, KCL batch 3 and Trujillo; shaded: activity levels in the training data | The network's score rises with activity but falls again beyond the levels it was trained on, where 89% of the new lab's recordings lie. Pairs inside the range are 0.87 right, pairs above it 0.17; thinning every recording to familiar levels raises the network from 0.27 to 0.73. |
| `confidence_across_labs.png` | Accuracy on the most confident share of pairs, KCL batch 3, Trujillo and DANDI:001872, with the calibration gap (ECE) | Confidence is trustworthy in KCL and Trujillo (the most confident answers are right most often), but in DANDI:001872 the most confident answers are the most wrong; the network alone is confidently wrong in both other labs. |
| `mossink_disease.png` | Disease classification on Mossink et al. 2021: three-class balanced accuracy and control-vs-disease AUC, development (leave one line out) and final test (3 reserved lines) | On donor lines never seen in training, patient lines are told apart from controls (AUC 0.69-0.73 over 14 development lines; 0.92-0.96 on the 3 reserved lines, only one of them a control), but Kleefstra syndrome and MELAS are not: the final test swaps them, leaving the three-class score near chance. |
| `stimulation.png` | DANDI:001336: evoked vs spontaneous windows, ROC AUC by method (leave-organoid-out), and evoked spikes per pulse by stimulation current | Counting spikes after each pulse already separates evoked from spontaneous activity (AUC 0.94-0.98, development data); the network adds nothing. The response size depends on the organoid more than on the current. |

The disease figure reads `data/processed/mossink/results/`; the stimulation figure reads `data/processed/stim/`; the Trujillo and
confidence figures read `docs/new_lab_trujillo_results.json` and `docs/review/posthoc.json` (001872 confidence, computed 2026-11-23
from saved scores).

Colors follow the method in every figure: variant 19 blue, variant 18 orange, the ensemble aqua, the whole-well
age model yellow, logistic regression and other references in neutral gray.
