# Commit IDs quoted in the documents

The history on GitHub was rewritten after 2026-11-24: lines at the end of commit messages and one old notes file were
removed. Every commit kept its files, author and dates, but got a new ID, so the IDs quoted in `docs/experiments.md`,
`docs/review/` and the result files (`scores_commit`, `code_commit`) no longer open. This table translates them. The log
itself is left as it was written.

The order matters for two tests: the scores were committed before the ages were read.
- DANDI:001872: scores `fa1317c`, results `f162046`
- Trujillo et al. 2019: scores `15c6685`, results `8c0589d`

| Date | ID in the documents | ID on GitHub | Same files | Commit |
|---|---|---|---|---|
| 2026-09-30 23:33 | `161ce2c` | `3b39749` | yes | Stream KCL from figshare (download, verify MD5, convert, delete) and add baseline |
| 2026-10-01 13:36 | `d624f7e` | `b8a08d7` | yes | Record full KCL conversion and baseline: age transfers across batches, cell line doesn't |
| 2026-10-01 14:37 | `8a72217` | `ca6abeb` | yes | Encoder v2: rate input and 5 s pretraining windows; switch KCL task to age |
| 2026-10-01 14:58 | `28eeb81` | `0119732` | yes | Reserve KCL batch 3 as the final test set |
| 2026-10-02 16:36 | `b32ebf5` | `5c906ab` | yes | Stronger competitors, all age measures, and an experiment log |
| 2026-10-07 12:53 | `28ec94f` | `ce390e5` | yes | pairs_kcl: save per-recording scores at full precision (rounding turned two near-ties into ties in day-pair breakdowns) |
| 2026-10-22 10:23 | `026cd3b` | `262992a` | yes | Encoder cache for paired training (pairs_kcl --cache): frozen encoder runs once per window |
| 2026-10-22 12:59 | `4d44716` | `485a36f` | yes | Fix kcl_baseline --final-test: score only the predicted (batch 3) rows |
| 2026-10-22 13:00 | `544ffbc` | `56bf8eb` | yes | Log invalid final-test step 6 (baseline scoring bug), fix and single re-run |
| 2026-10-22 13:02 | `2705190` | `dd65d41` | yes | Final test (KCL batch 3): age results table |
| 2026-10-22 18:56 | `fa1317c` | `57ca226` | yes | 001872 scores (before reading ages) |
| 2026-10-22 18:57 | `f162046` | `6f3b909` | yes | 001872 cross-lab results |
| 2026-10-23 11:58 | `fe7c5db` | `167db17` | yes | TASKS: new team tasks 16-23 and status updates |
| 2026-11-23 11:55 | `3255f38` | `6ca47c5` | yes | Review: Kleefstra vs MELAS literature notes (same-person lines, opposite burst measures) |
| 2026-11-23 17:31 | `fb1bdb0` | `d06260d` | yes | Mossink burst measures: detector measures real network bursts; no gain over the 9 features |
| 2026-11-24 10:02 | `15c6685` | `b3a1693` | yes | Trujillo new-lab test: scores (step 1, before reading ages) |
