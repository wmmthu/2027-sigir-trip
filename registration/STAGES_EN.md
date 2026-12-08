# Guide to the registrations (English)

`PREREG.md` is the original registration record (Chinese, unedited except anonymization). Each `### 阶段 <X>` ("stage X") header gives the stage,
the user decision that triggered it and when it was written relative to its runs ("运行前登记" = registered before running). Stages before R are the
development history of the method (story-line and design choices on the original seven categories) and are disclosed as non-blind in the paper.
Tables are named by their LaTeX labels because table numbers depend on float placement.

| Stage | Date (UTC) | What was registered | Tables (labels) |
|---|---|---|---|
| R | 2026-11-20 | seeds 2/3 and cuts 0.6/0.8, text-only and UniSRec-style encoders, ID dropout, calibration variants, window sensitivity | tab:robust (original grid), tab:dropout, tab:calib |
| V | 2026-11-20 | all serving-time hyperparameters selected on the selection half | tab:mainorig, tab:ablorig |
| V2 | 2026-11-20 | two popularity weights (gaps <30 / >=30 days); main family 14 tests, ablations 42 tests | tab:mainorig, tab:ablorig, tab:weights, tab:perbucket, tab:all |
| W | 2026-11-21 | first blind confirmation (Office Products, Pet Supplies; 4 primary tests, 8 secondary ablations), other metrics, calibration variants, GRU4Rec, dropout | tab:blind (first block), tab:newabl, tab:metrics, tab:calib, tab:gru, tab:dropout |
| X | 2026-11-21 | further baselines (TextKNN, DropoutNet, decayed popularity, calibrated content encoders, score forms); second blind confirmation chosen by rule (Cell Phones) | tab:form, tab:cand, tab:blind (second block), tab:newabl |
| Y | 2026-11-22 | third blind confirmation (Electronics), pushed to a public repository before its metadata were downloaded | tab:blind (third block), tab:newabl, tab:subgroup |
| Z | 2026-11-22 | extended window grid (7-180 days) as the main comparison: TRIP vs WindowPop primary (Holm 7 / 4), TRIP vs ID backbone secondary; 30-day block bootstrap secondary | tab:main, tab:blind (fourth block), tab:grid, tab:hyp |
| Y-D | 2026-11-22 | post-hoc descriptive diagnosis of the Electronics text pathway | tab:diag |
| AA | 2026-11-22 | extended-grid baselines, ablations (35 tests), content encoders, Movies/Toys robustness, pool-size-controlled diagnosis, borderline p-values, split hashes | tab:ablation, tab:base, tab:content, tab:xall, tab:robust (extended rows), tab:pvals, tab:diag |
| AB | 2026-11-23 | text-only vs hybrid with seeds 2/3, gap buckets, 7-day-refresh decayed popularity, exact tests of three borderline contrasts | tab:seeds, tab:bucket, tab:decay, tab:pvals |
| AC | 2026-11-23 | alternative p-values within full families, gap buckets over seeds, 7-day decay inside TRIP/TRIP-text, TRIP-text on the four blind categories (post hoc), tie rule and full event stream | tab:flip, tab:bseeds, tab:decay7, tab:blindtext, tab:ties |
| AD | 2026-11-24 | fix of the full-event-stream window range and re-run, fixed-window tie comparison, block sensitivity of the new contrasts | tab:ties, tab:blocks2 |
| AE-0 | 2026-12-05 | count ties of WindowPop resolved in expectation and optimistically (windows re-selected), TRIP vs WindowPop, Holm 7 / 4; CPU only, registered after review 21 | tab:tiesym |

Correction families and their provenance are listed in tab:mult. Where a stage registered an analysis but not the exact Holm construction later
applied to it, tab:mult labels the correction as added.
