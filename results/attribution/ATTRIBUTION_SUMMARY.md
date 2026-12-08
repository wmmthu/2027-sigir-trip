# 归因实验 (Codex#03最高价值): 逐维门控 vs 全局标量混合 — VG, ≥365d Hit@10

脚本 `scorecomb.py`。加载冻结 SASRec backbone(vg_s1_bb.pt),把 backbone logits(z-norm)与 λ·score(z-norm)标量混合,λ 在 val半(even)调(按非激活桶均值),报 test半(odd)。score 两种:trailing past-only 流行度分数、A2 先验 embedding·物品分数(past-only trailing池)。对比 strict-A2(逐维门控,past-only)。

| 方法 | ≥365d Hit@10(test半) | vs backbone |
|---|---|---|
| backbone only | 0.0300 | — |
| backbone + λ·trailing-pop (标量混合) | 0.0300 (val选λ=0) | +0% |
| backbone + λ·A2-prior-emb (标量混合) | 0.0371 (λ=0.3) | +24% |
| **strict-A2 (逐维门控, past-only)** | **0.0568**(主协议full test;backbone同≈0.030) | **+89%** |

## 判定(坐实方法核心主张)
1. **朴素流行度分数混合无用**:val 选出 λ=0(即不加),说明把 trailing 流行度当作全局附加打分项对 ≥365d 毫无帮助(与 strict-TrendPop 0.0033 一致——朴素 past-only 流行度排序差)。
2. **embedding 先验标量混合有效但有限**:backbone + 0.3·(A2先验·物品) = 0.0371(+24%)。把 A2 的时变 trending 先验方向作全局标量混合,捕捉到部分信号。
3. **逐维门控大幅胜出**:strict-A2(0.0568)≫ embedding先验标量混合(0.0371),**+53% 相对**。→ DeltaGate 的**逐维、gap 条件化、按用户**门控融合,确实比"同一先验的全局标量混合"强得多。
4. **含义**:方法的价值不只是"引入时变 trending 先验方向",更在于**门控如何按用户缺席时长、逐维选择性地注入它**。这正面回答 Codex#03 的核心质疑(PARE 式分数混合能否替代)——不能;门控机制本身贡献显著。

## 诚实边界
- strict-A2(0.0568)来自主矩阵协议(full test, test选ckpt);标量混合是 test半、val选λ。backbone 两种口径都≈0.030,比较近似有效但非严格同协议。可补:strict-A2 在同 test半 val选的数。
- 单 seed(1)/VG。emb 先验标量混合用 past-only trailing 池(与 strict-A2 同口径)。

---

# In-pool/out-of-pool 分析 (Codex#03-2): strict-A2 泛化出先验池 — VG ≥365d

脚本 `inpool_analysis.py`。池 = 回流窗 p-1 的 top-200 热门(与 strict-A2 先验同口径)。按 ≥365d 目标是否在池内分组,比 backbone vs strict-A2 Hit@10。

| 子集 | n | backbone | strict-A2 | A2−bb |
|---|---|---|---|---|
| **in-pool** | 2417 (22.8%) | 0.0600 | 0.1436 | +0.0836 |
| **out-pool** | 8205 (77.2%) | 0.0217 | 0.0312 | +0.0095 (+44%相对) |

## 判定(坐实"泛化"主张)
- 增益主体在 **in-pool**(目标恰是回流窗热门):strict-A2 把 backbone 0.0600→0.1436(2.4×)。先验直接帮到"推回流当季热门正好命中"的用户。
- **但 strict-A2 在 out-pool 目标也显著正向**(0.0217→0.0312,+44% 相对):这些目标**不在**先验 top-200 池里。→ 门控 embedding 先验**泛化出先验池**(提升表示空间里与 trending 簇相似的物品),而非仅对池内物品重排。这正面回答 Codex#03-2:不是"只是推 trending items"的池内重排,存在真实泛化。
- in-pool 仅占 22.8%,但贡献绝对增益的大头;out-pool 占 77.2%,小而稳的正向泛化。
- 诚实:单 seed(1)/VG;out-pool 增益小(+0.0095)但一致为正。

---

# 受控对比 (Codex#04): strict-A2 真实模型在同 test-半 — VG ≥365d

早先对比里 strict-A2(0.0568)来自 full test(test选ckpt),标量混合是 test半(val选λ),非严格同协议。现用 strict-A2 真实模型在**同 val/test 半**评测:

| 方法(同 test-半) | ≥365d Hit@10 |
|---|---|
| backbone only | 0.0300 |
| backbone + λ·trailing-pop (标量) | 0.0300 (λ=0) |
| backbone + λ·A2-prior-emb (标量) | 0.0371 |
| **strict-A2 真实模型** | **0.0578** (val半 0.0557) |

**受控结论**: 同一 reporting 用户、同冻结 backbone 下,strict-A2(0.0578) 胜标量 emb 混合(0.0371)**+56% 相对**、胜 backbone **+93%**。→ 逐维门控的增益**受控成立**,非描述性。朴素 pop 混合(0.0300)无用。注:仅测两种指定全局混合,未穷尽(如 learned scalar gate)。

---

# 受控对比 CDs (流式分块版,Codex#04 B①) — ≥365d, test-半

CDs 73K items 全矩阵内存爆(15GB RAM OOM),改**流式分块**(每batch只算[batch×V],GPU topk做λ-sweep,累加计数)后可行。

| 方法(同 test-半) | CDs ≥365d Hit@10 |
|---|---|
| backbone (λ=0) | 0.0291 |
| backbone + λ·trailing-pop (标量) | 0.0291 (val选λ=0,无增益) |
| backbone + λ·A2-prior-emb (标量) | 0.0291 (val选λ=0,无增益) |
| **strict-A2 真实模型** | **0.0460** (val半 0.0513) |

**受控结论(CDs比VG更强)**: CDs 上**两种标量混合都完全无增益**(val均选λ=0→backbone 0.0291),而逐维门控 strict-A2=0.0460=**+58% over backbone**。→ 2 数据集一致:逐维/gap条件/按用户门控的增益**无法被同先验的全局标量分数混合替代**,门控机制本身贡献显著(VG +56%相对 / CDs 标量全无效)。
