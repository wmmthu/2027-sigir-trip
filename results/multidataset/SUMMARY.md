# 7 数据集泛化汇总 — ≥365d Hit@10 (2026-11-17)

backbone 一律 epochs 60(确保收敛);插件 epochs30 patience8;seed 42(VG/CDs为2-seed均值);Amazon-2018 5-core。

| Dataset | backbone | DG-zero | Static-Pop | TRIP | strict-TRIP | TRIP−bb | TRIP/Static-Pop |
|---|---|---|---|---|---|---|---|
| Video Games | 0.0289 | 0.0311 | 0.0434 | **0.0663** | 0.0568 | +130% | +53% |
| CDs & Vinyl | 0.0319 | 0.0319 | 0.0336 | **0.0563** | 0.0487 | +76% | +68% |
| Movies & TV | 0.0233 | 0.0352 | 0.0234 | **0.0359** | 0.0352 | +54% | +53% |
| Kindle Store | 0.0307 | 0.0329 | 0.0318 | **0.0392** | 0.0361 | +28% | +23% |
| Sports & Outdoors | 0.0102 | 0.0109 | 0.0118 | **0.0120** | 0.0123 | +18% | +2% |
| Grocery | 0.0244 | 0.0244 | 0.0249 | **0.0264** | 0.0249 | +8% | +6% |
| Toys & Games | 0.0068 | 0.0073 | 0.0080 | **0.0082** | 0.0079 | +21% | +2% |

## 统计判定(诚实)
1. **TRIP ≥ backbone: 7/7 全部**(+8%~+130%)。方法处处正向,但稀疏类目(Toys/Sports/Grocery)绝对增益微小(0.0002-0.002)。
2. **TRIP > Static-Pop(时变trending vs 静态全局流行度=TRIP核心新意):4/7显著**(VG+53%/CDs+68%/Movies+53%/Kindle+23%);**3/7微弱**(Toys+2%/Sports+2%/Grocery+6%)→这些类目时变几乎不加分。
3. **DG-zero ≈ backbone(原版复现失败):6/7大致成立**(差≤+0.0022);**Movies为明显反例**(DG-zero 0.0352,+51%,原版插件在Movies真有效)→复现失败非普适,原版插件行为随数据集而变。
4. **strict-TRIP(可部署past-only):≈TRIP或略低**(各数据集past-only不大损),与VG/CDs一致。

## 对论文的诚实 reframe
- **主张收窄**:不能claim universal。TRIP稳健提升backbone(7/7),但其相对静态流行度的优势仅在约半数类目(VG/CDs/Movies/Kindle)显著;更稀疏类目time-varying优势收窄。
- **复现失败非普适**:Movies上原版DG-zero有效,说明复现结论本身dataset-dependent。
- **framing建议**:VG/CDs(+Movies/Kindle)深度分析为主证据;7数据集泛化作诚实检验;摘要/intro从"recovers large gains"→"improves the backbone across seven categories; its advantage over a time-agnostic popularity prior is substantial on four (VG, CDs, Movies, Kindle) and modest on three sparser categories";§6新增泛化小节+多数据集Table。
- 低绝对值类目(≥365d<0.013:Toys/Sports)差异需配对CI判显著性(可选补)。
