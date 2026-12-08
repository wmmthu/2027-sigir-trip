# 非个性化基线 GlobalPop / TrendPop — 重要框架发现

脚本 `recentpop_baseline.py`。无训练。GlobalPop=全局训练流行度 top-10;TrendPop=按 test 样本回流时刻 target_time 所在 90d 周期的训练流行度 top-10(与 A2 先验同口径,仅 train target 统计)。原始 json。

## 结果 (Hit@10 / NDCG@10)

**Video Games**
| bucket | GlobalPop | TrendPop | (对比)A2-trending | (对比)backbone |
|---|---|---|---|---|
| short | 0.0122/0.0070 | 0.0516/0.0283 | ~0.209 | ~0.209 |
| 30-90d | 0.0079 | 0.0952 | 0.1253 | 0.111 |
| 90-180d | 0.0088 | 0.1024 | 0.1149 | 0.097 |
| 180-365d | 0.0082 | 0.0916 | 0.1020 | 0.077 |
| **>365d** | 0.0066 | **0.0856** | 0.0651 | 0.0289 |

**CDs & Vinyl**
| bucket | GlobalPop | TrendPop | (对比)A2 | (对比)backbone |
|---|---|---|---|---|
| short | 0.0079 | 0.0318 | ~0.209? | — |
| 30-90d | 0.0068 | 0.0441 | 0.0845 | 0.078 |
| 90-180d | 0.0046 | 0.0480 | 0.0791 | 0.070 |
| 180-365d | 0.0054 | 0.0492 | 0.0774 | 0.063 |
| **>365d** | 0.0047 | **0.0493** | 0.0563 | 0.0319 |

## 关键发现(改变论文框架,更诚实更强)
1. **GlobalPop 极弱**(>365d VG 0.0066 / CDs 0.0047):全局热门对再激活几乎无用。
2. **TrendPop 很强**:回流时刻周期热门,VG >365d **0.0856 > A2 0.0651**(!),CDs >365d 0.0493 < A2 0.0563。→ **长缺席再激活的信号很大程度就是"回流时刻当季热门"**;纯 trending 排序在 VG 长 gap 上甚至超过门控个性化 A2。
3. **但 TrendPop 短 gap 灾难**:VG short 0.0516 vs backbone/A2 ~0.209(差 4×);CDs 同理。非个性化 trending 完全服务不了近期活跃用户。
4. **A2 的正确定位**:不是"处处胜过 trending",而是**跨 gap 谱系的单一最优模型**——门控对长缺席用户打开路由到 trending(拿到大部分 trending 收益),对近期用户保持个性化(short 不塌)。这正是门控架构的价值,也与门控实测(g 随 gap 下降)自洽。
5. **公平性/泄露**:此 TrendPop 用**非 strict** 90d 窗口(含 test 周期内信息,与 A2 非 strict 同样乐观)。可部署对比需 strict TrendPop(仅回流前周期)对 strict A2(0.0568)。待补 strict TrendPop。

## 对 Claims 的修订(落实到 PAPER_PLAN)
- C3 收窄:A2 在 CDs >365d 胜过 TrendPop,但 VG >365d 不及纯 TrendPop;**头条改为"A2 是跨 gap 谱系的单一最优:长 gap 近 trending 上界、短 gap 保个性化,二者 TrendPop/backbone 各只占一端"**。
- 新增基线行:GlobalPop、TrendPop 入主表。
- reviewer-2("不就是推 trending")被**正面回答**:是,长 gap 大部分是 trending;贡献在于用一个模型同时服务两端,且门控实测证实选择性。

---

# 追加: strict-TrendPop (可部署,仅回流周期之前累计流行度) — 彻底厘清方法价值

`recentpop_baseline.py --strict`:周期 p 只用严格 < p 的累计 train 流行度 top-10(无窗口内未来)。

| bucket | VG strict-TrendPop | CDs strict-TrendPop |
|---|---|---|
| short | 0.0081 | 0.0058 |
| 30-90d | 0.0050 | 0.0056 |
| 90-180d | 0.0039 | 0.0027 |
| 180-365d | 0.0036 | 0.0028 |
| **>365d** | **0.0033** | **0.0023** |

## 关键厘清(反转先前"TrendPop胜过A2"的假象,方法价值大增)
- 非-strict TrendPop 的强(VG >365d 0.0856)**全来自窥视 test 所在 90d 周期内的流行度**(含 test 事件前后同窗训练交互)→ 不可部署的近-oracle。
- **移除窗口内未来后 strict-TrendPop 崩到 0.0033**(VG)/0.0023(CDs),甚至低于 GlobalPop(0.0066/0.0047)→ **纯"回流前 trending 排序"完全不可部署**。
- **公平可部署对比**:strict-A2(门控模型)0.0568 vs strict-TrendPop 0.0033 = **17×**;且 +87% over backbone(0.0304)。
- **机制解读**:A2 不是照搬 top-10 热门(那样 strict 下失败),而是用**周期热门物品的冻结 backbone embedding 均值**作表示空间先验方向,经门控与个性化融合后对全库相似度打分 → 捕捉"与当季热门簇相似 + 个性化"的物品,**把 trending 信号变成可部署且可泛化的表示先验**。这正是门控+embedding先验相对朴素 trending 排序的增量,干净地证明方法必要性。

## 对 PAPER 框架的最终定性(覆盖前一节的初步定位)
- 主张:**在可部署(无未来泄露)设定下,gated embedding-space 时变先验(strict-A2 0.0568)远超朴素可部署 trending 排序(strict-TrendPop 0.0033)与 backbone(0.0304)**;非-strict 数对照说明"看似简单的 trending 很强但不可部署",凸显方法把该信号做成可部署的贡献。
- reviewer-2("不就是 trending")**被彻底堵死**:可部署 trending 排序失败,需要本文的 gated embedding 先验。
- 诚实:主表给 strict 与非-strict 两栏 TrendPop,A2 同给 default(非strict)与 strict 两值,透明呈现泄露效应。

---

# 追加2: trailing-window 基线 — 修正 Codex#02-#4 的混淆(cumulative-strict不公平)

非-strict(当前窗含未来)与 cumulative-strict(全前序窗累计)之差同时改变了**信息可得性**与**recency**。加 **trailing**(仅回流前单个窗 p-1,匹配非-strict单窗recency,仅过去信息)厘清:

| >365d Hit@10 | 非-strict(泄露) | **trailing(past-only公平)** | cumulative-strict(陈旧) | A2 | strict-A2 |
|---|---|---|---|---|---|
| VG | 0.0856 | **0.0432** | 0.0033 | 0.0663 | 0.0568 |
| CDs | 0.0493 | **0.0151** | 0.0023 | 0.0563 | 0.0487 |

## 修正后的诚实结论(取代前面"17×/21×"的过度表述)
- cumulative-strict 崩溃(0.0033)主因是**陈旧**(全历史累计稀释当季热门),非单纯泄露 → 用它做对比不公平(Codex#4正确)。
- **公平的 past-only trending 基线是 trailing**(近期单窗、仅过去): VG 0.0432 / CDs 0.0151。
- **strict-A2 仍胜过公平 trailing 基线**: VG 0.0568 vs 0.0432(**+31%**)、CDs 0.0487 vs 0.0151(**+222%**)。方法价值成立,CDs 尤强;VG 上门控embedding先验相对朴素近期trending的增量较小但为正。
- 非-strict(0.0856)>trailing(0.0432)之差=窗口内未来信息贡献(约2×);trailing>cumulative(0.0033)之差=recency(近窗vs全历史)。两者分离,归因清晰。
- **论文表述**: 主表并列 非-strict/trailing/cumulative-strict 三栏TrendPop + strict-A2,透明呈现; 头条用"past-only trending 排序(trailing)远弱于门控embedding先验,CDs +222%/VG +31%",不用17×。strict的"deployable"措辞改"past-only popularity statistics"(Codex#3)。
