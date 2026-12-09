# TRIP: Text-Grounded Items and Return-Time Popularity for Zero-Observation User Reactivation

**Paper: [main.pdf](main.pdf)**

Paper, code and key results for TRIP, a recipe for recommending to users who come back after a long gap
(next-item ranking after a long *observed* review gap; here: ≥365 days). TRIP adds three things to a
sequential backbone (SASRec, also tested on GRU4Rec):

1. **Text-grounded items**: each item is `ID embedding + W · frozen text embedding` (all-MiniLM-L6-v2);
   items never seen in training are represented by text alone.
2. **Cold-item norm calibration**: unseen items' vectors are rescaled to `s ×` the mean norm of trained items
   (`s` selected on held-out users).
3. **Return-time popularity**: the score is `z(personal score) + w(Δt) · z(log(1 + count))`, where the count is the
   item's popularity in the window before the user's return and `w` takes one value for gaps < 30 days and one
   for ≥ 30 days.

**TRIP-text** is the same recipe with a text-only backbone; for users absent ≥ 365 days it is a simpler candidate
to validate first. It was not part of the blind confirmations.

## Key results

Hit@10 of users absent ≥ 365 days, reporting half, extended window grid (7–180 days), seed 1 (paper Table 2 and
the bottom block of Table 7). All hyperparameters are selected on a separate half of the post-cut users.

| Category | ID-only SASRec | WindowPop | ID+pop | **TRIP** | TRIP-text |
|---|---:|---:|---:|---:|---:|
| Video Games | 0.0093 | 0.0690 | 0.0676 | **0.0869** | 0.0869 |
| CDs & Vinyl | 0.0078 | 0.0302 | 0.0312 | **0.0467** | 0.0545 |
| Movies & TV | 0.0114 | 0.0495 | 0.0492 | **0.0516** | 0.0534 |
| Kindle Store | 0.0155 | 0.0115 | 0.0232 | **0.0249** | 0.0275 |
| Grocery | 0.0162 | 0.0056 | 0.0162 | **0.0207** | 0.0223 |
| Toys & Games | 0.0041 | 0.0030 | 0.0067 | **0.0060** | 0.0077 |
| Sports & Outdoors | 0.0085 | 0.0024 | 0.0112 | **0.0109** | 0.0105 |
| *Blind confirmations (pre-registered, opened after the method was frozen)* | | | | | |
| Office Products | 0.0169 | 0.0071 | 0.0191 | **0.0222** | 0.0213 |
| Pet Supplies | 0.0172 | 0.0094 | 0.0218 | **0.0243** | 0.0206 |
| Cell Phones & Accessories | 0.0136 | 0.0177 | 0.0258 | **0.0308** | 0.0361 |
| Electronics | 0.0065 | 0.0111 | 0.0117 | **0.0127** | 0.0129 |

- TRIP beats the ID-only backbone and WindowPop on all seven development categories after Holm correction, and
  the three pre-registered blind confirmations confirm both gains on four further categories.
- Return-time popularity is the most consistent component; text and calibration help on some categories only.
  Against ID+pop (the ID-only backbone with the same popularity term), TRIP's gain survives correction on Video
  Games and CDs, is not detected on Kindle, Toys and Sports, and TRIP is nominally below ID+pop on Toys and Sports.
- TRIP-text (evaluated afterwards, not blind on the four further categories) is never detectably worse than the
  hybrid on the seven development categories, better on CDs, and worse on Pet Supplies.

**Caveats stated in the paper** (Discussion and Appendix A):
- TRIP vs WindowPop on Movies is small and not robust (block bootstrap, and not significant when WindowPop's
  count ties are broken at random; paper Table 37).
- The text-only backbone hit the 25-epoch cap in 7 of 17 runs, so TRIP-text numbers are lower bounds in training
  length.
- Several selected hyperparameters lie on a grid boundary (e.g. WindowPop's 7-day window).

## Repository layout

```
main.pdf               the paper
paper/                 LaTeX source (main.tex, references.bib, tab_*.tex table bodies, figs/)
code/
  deltagate_patched/   training/evaluation code: the released DeltaGate code (MIT, see its LICENSE) with our
                       patches, each marked PATCH<stage> in train.py; src/hybrid_emb.py is the hybrid item table
  preprocess_amazon2018.py   Amazon-2018 5-core file -> pickle used by train.py
  paper/               scripts that produced every number in the paper:
                         run_*.sh            GPU training / evaluation jobs (exact train.py command lines)
                         build_*.py          text embeddings, pre-cut item sets, full event streams
                         pop_*.py, decaypop_*.py   WindowPop / GlobalPop / DecayPop baselines (CPU)
                         make_tables_*.py, *_cpu.py, aa5_pvals.py, ad3_blocks.py, cluster_boot.py, pop_ties_ae0.py
                                             selection rule, bootstrap tests and the paper's tables
                         select_blind_x.py   pre-registered rule that chose the blind categories
                         diag_*.py, aa7_repro.py   Electronics diagnosis, split hashes
                         prose_checks.py     re-derives statements in the text that no table carries
registration/          pre-registrations of every stage (PREREG.md, original Chinese), blind-confirmation
                       manifest, and STAGES_EN.md (English guide mapping stages to tables)
per_user/              per-user 0/1 Hit@10 (and ranks) of every system at its selected configuration, reporting half
grids/                 complete selection grids (selection and reporting half) to re-apply the selection rule
results/               per-stage summaries (*SUMMARY*.md) and machine-readable numbers (*.json)
tables/                the table bodies as printed, captions and headers (input of verify_archive.py)
logs/                  training and evaluation logs (execution endpoints and local paths replaced)
verify_archive.py      recomputes every table of the paper from per_user/ and grids/ alone
TABLES.md              column-by-column map from each table to the arrays it is computed from
```

## Verify the paper's tables

Needs Python 3 with NumPy only.

```bash
python3 verify_archive.py            # ~1 min: every Hit@10, count, difference and selected hyperparameter
python3 verify_archive.py --ci       # ~15 min: also every interval, bold mark, star, Holm dagger and p-value
python3 code/paper/prose_checks.py   # statements in the running text (training lengths, grid boundaries, ...)
```

Expected: `mismatches: 0`, `missing arrays / tables: 0` (outputs of the last run: `VERIFY_OUTPUT*.txt`,
`PROSE_CHECKS.txt`).

## Reproduce from scratch

1. **Data** (public, not included): Amazon Reviews 2018 5-core files and metadata (Ni, Li, McAuley, EMNLP 2019),
   e.g.
   ```bash
   curl -sLO https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFilesSmall/Video_Games_5.json.gz
   curl -sLO https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/metaFiles2/meta_Video_Games.json.gz
   ```
   for Video_Games, CDs_and_Vinyl, Movies_and_TV, Kindle_Store, Grocery_and_Gourmet_Food, Toys_and_Games,
   Sports_and_Outdoors (development) and Office_Products, Pet_Supplies, Cell_Phones_and_Accessories, Electronics
   (blind confirmations).
2. **Preprocess**: `python3 code/preprocess_amazon2018.py Video_Games_5.json.gz amazon_video_games_processed.pkl`;
   text embeddings with `code/paper/build_text_emb.py <tag> <Category>`.
3. **Train and evaluate**: `code/paper/run_*.sh` hold the exact `train.py` command lines (e.g. `run_z.sh` for the
   extended-grid evaluation of TRIP). Protocol: global temporal cut at the 70th percentile (`--time_cut_q 0.7`),
   post-cut users split into a selection and a reporting half (`--val_split`), seed 1.
4. **Tables**: `code/paper/make_tables_*.py` and the other analysis scripts read the evaluation outputs.

The scripts keep the paths of the original workspace (`/workspace/...`, `/root/data`, `/root/DeltaGate`); adjust
them to your layout. Raw evaluation outputs (~1.7 GB) and checkpoints are not included; the per-user outcomes in
`per_user/` and `grids/` are what every table is computed from.

## Build the paper

```bash
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```
(ACM `acmart` class; the PDF uses the Libertine fonts from TeX Live `fonts-extra`.)

## Licence and credits

- `code/deltagate_patched/` is derived from the DeltaGate release (Ding et al., *Zero-Observation User
  Reactivation with Gap-Driven Dimensional Gating*, RecSys 2026) under the MIT licence included there.
- Amazon Reviews 2018 data: Ni, Li and McAuley, EMNLP-IJCNLP 2019.
- No licence has been chosen yet for the rest of this repository.

---

## 中文说明

本仓库是 TRIP 论文的精简版：论文（根目录 `main.pdf`，源码在 `paper/`）、产出论文全部数字的代码、关键结果。

- **TRIP** = 文本化物品表示 + 冷物品范数校准 + 回流时刻热门项。研究对象是在观测到的长间隔（≥365 天）之后再次评论的用户。
- **主要结果：**
  - 在 7 个开发类目上，TRIP 经 Holm 校正后同时优于纯 ID 骨干和 WindowPop；
  - 3 次预注册的盲验证（4 个新类目）确认了这两项提升；
  - 回流时刻热门项是最稳定的成分；
  - 纯文本版本 TRIP-text 在 7 个开发类目上不比混合表示差，在 CDs 上更好，在 Pet Supplies 上更差。
- **局限：**
  - Movies 上对 WindowPop 的优势很小，也不稳健（块 bootstrap，以及随机打破并列时不显著）；
  - 纯文本骨干在 17 次运行中有 7 次触及 25 轮上限；
  - 多个超参数选在网格边界。

  详见论文“讨论”一节和附录 A。
- **核对：** `python3 verify_archive.py` 只用 `per_user/` 和 `grids/` 复算论文全部表格；加 `--ci` 还会核对区间、加粗和 Holm 标记。
- **预注册：** 各阶段的预注册原文（中文）在 `registration/PREREG.md`，英文对照见 `STAGES_EN.md`。
- **不包含：** 原始数据（公开，下载命令见上）、模型 checkpoint、原始评估输出（约 1.7 GB）、评审往来与运维脚本。
