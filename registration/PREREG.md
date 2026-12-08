# 预注册：DeltaGate（2607.19802）阶段0复现 + 增益来源拆解

写于 2026-11-15。GPU 前先过本文件；单次租用先实测 1 数据集再估全量，>$10 问用户。

## 背景与假设
DeltaGate 宣称冻结 backbone + gap 条件维度门控在长 gap（>365d）桶大幅提升 Hit@10。作者自陈结果为"历史协议下描述性数字、非无偏最终测试估计"（checkpoint 按 held-out 非激活桶选）。本研究检验该增益是否稳健、来自何处。

## 数据与设置
- 数据集：先 **Video Games**（最小，VG 17,408 items/55,220 test users；首次实测算力与预处理）；若复现成立再加 CDs & Vinyl。Movies 最大，视预算定。
- Amazon 2018 三类目 5-core，自建 processed .pkl（仓库无，按 data/README.md）。gap-synthesize 划分 + 按 gap 分桶（Sec 3.3/5.1）。
- backbone：SASRec、BERT4Rec（d=128,maxlen50,batch128,Adam lr1e-3,dropout0.2,200ep）。插件 deltagate-*（仅 gate_mlp+global_prior，backbone 冻结）。全目录排名，Hit@10/NDCG@10，5 种子（先 seed 42 单跑实测，成立再补 1、2）。

## 阶段 0a：复现（主判定）
- **门槛**：>365d 桶 seed-42 的 DG−backbone Hit@10 增益方向与量级与论文 Table 一致（VG SASRec 0.031→0.047、BERT4Rec 0.025→0.046）。容差：绝对 Hit@10 落在论文 ±0.005 内（该桶样本量较小、波动大，故比 SID 线的 ±0.0015 宽），且 DG−backbone 符号为正。
- 子组：按 gap 桶（active / ≤30d / 30–180d / 180–365d / >365d）分别报 Hit@10、NDCG@10。预测增益随桶增大而增大、在 >365d 最大。

## 阶段 0b：增益来源拆解（机制，核心贡献）
预注册三问，看结果前固定：
1. **干净 checkpoint 协议**：作者按"非激活桶"选 ckpt（有偏向长 gap 之嫌）。重跑：改用 (i) 全验证集平均 Hit@10、(ii) 仅 active 桶 选 ckpt，两种协议下 >365d 桶 DG−backbone 是否仍 ≥ 论文的一半增益。**若增益在干净协议下大幅缩水 → 增益部分来自 checkpoint 选择偏置**（预注册此为可能的批判结论）。
2. **ablation 拆解**：--ablation_mode prior_only（只加零初始化全局先验、不要 gap 门控）vs fixed_gate（门控固定不随 gap）vs 完整 DeltaGate。判 DG−prior_only 与 DG−fixed_gate 的增量：**增益主要来自"全局先验"还是"gap 条件门控"**。预测若门控无用则 prior_only≈DG。
3. **门控单调性**：测学到的门控 g 的均值随 Δt（gap）的变化——是否如论文叙事随 gap 增大而更偏向全局先验（1−g 增大）。直接度量，不需额外训练。

## 数值停止规则
- 阶段 0a seed-42 VG：若 DG−backbone 在 >365d 桶符号为负或 |增益| < 论文的 1/4 → 复现不成立，记录并停（不扩数据集/种子），定位"增益不稳健"。
- 若 0a 成立：补 seed 1、2（共 3 种子）+ CDs；0b 三问全测。
- 每次租用 ≤ $10；先 VG 单数据集实测 backbone+插件时长与显存，再决定是否加 CDs/Movies（Movies 全目录 eval 重，先算成本）。

## 伦理/安全
纯离线推荐精度复现，无攻击向；SOURCE 的成员推断角度（基于 code tables）本锚点不做。

---
## 修正 1（2026-11-15，读仓库后）
- **超参以公开 config 为准**（`experiments/recsys2026/config_sas_public.json`）：embed 128、heads 2、SASRec 2 层、max_len 50、dropout 0.2、lr 1e-3、**epochs 30 + patience 3**（非 README 示例的 200）、train_batch 128、eval_batch 512、grad_clip 5.0。校验计数：VG vocab 17408 / train 387125 / test 55220。
- **数据自建**：源 `mcauleylab.ucsd.edu/.../categoryFilesSmall/Video_Games_5.json.gz`（153MB，5-core，本机可达）→ 本机 CPU 预处理（省 GPU）→ 上传 processed.pkl 到 GPU 卡。pkl schema（见 DeltaGate data/README.md + data_adapter.py）：dict{train_samples,test_samples,item_to_idx,idx_to_item,item_vocab_size,max_len}；sample{pre_items/seq_idx, target_item/target, gap_days, bucket, intra_intervals/intervals, user_id}。Gap-Synthesize：用户级按时间 leave-one-out，target=最后一项，gap_days=最后一项与前一项的间隔天数，pre-gap 历史≥5，桶 <30/30-90/90-180/180-365/>365d。若 train 计数与论文不完全一致记为 caveat（论文未完整公开 train-pair 构造），但不影响 DG−backbone 的桶内对比（内部一致）。
- **精确复现受限**：experiments/recsys2026 的 code_snapshots 依赖未发布 protocol 模块、provenance SHA 未分发，走主仓 train.py/evaluate_offline.py。

## 阶段 1（改进干预，stage-0 复现+干净协议检验成立后做）
动机：DeltaGate 只路由到**单个静态零初始化全局先验 h_global**——对"长期缺席再激活"，最优猜测是"**回流此刻**相关/流行"的东西，本质随时间变化、分人群，单一静态向量装不下。
- **主干预 A：时变 trending 先验**。把静态 h_global 换成回流时刻的流行度/趋势先验 h_global(t_return)（时间窗 top-item 池化 或 时间索引流行度嵌入），门控不变。判据：干净 checkpoint 协议下，A 相对原版 DeltaGate 在 >365d 桶 Hit@10 是否 ≥ +一个有意义增量且跨种子稳健；尤其检验"若原版增益在干净协议下缩水，A 能否找回"。
- **对照 B：多先验/人群条件先验**（{h_pers, 流行, 类目条件} 的 soft attention）。
- **机制**：测门控 g 均值随 gap 的单调性（原版 vs A）、各先验被路由的权重随 gap 的变化。
- 参数仍极小（插件级）；先 VG 单数据集，成立再加 CDs。每次租用 ≤ $10，先实测。

---
## 阶段 T：ID + 文本混合 item 表示（用户 2026-11-19 提议，运行前登记）

**动机**：修正版全局时间切分（q=0.7，`--tc_counts_full`）下，≥365d 回流用户的目标有 56.0%（VG）/ 32.9%（CDs）是 T 后新物品，它们的 ID embedding 从未训练，任何纯 ID 模型几乎无法命中；时变先验也只能池化 T 前物品。

**干预**：item 向量 = keep·ID + W·text（all-MiniLM-L6-v2 384 维，冻结；W 随 backbone 训练）；训练集中从未出现的物品 ID 部分恒为 0；backbone 训练时 ID 逐物品 dropout p=0.3（预设，不调）；时变先验池化允许新物品入池。插件阶段不变（只训门控 66K 参数）。

**设定**：VG、CDs；修正版时间切分 + 标准协议对照；seed 1；schedule ep25/15（与 Table 3 一致）。臂（时间切分）：bb+text、DG-zero+text、Static+text、TRIP-TV(fix)+text、TRIP(fix)+text；标准协议：bb+text、TRIP-TV+text。对照为已完成的纯 ID 对应臂（`results/tcfix/`）。

**主统计量**：≥365d Hit@10，逐用户配对 bootstrap 95% CI（B=5000）。
- H1（主）：bb+text − bb（时间切分）> 0。
- H2：TRIP-TV(fix)+text − TRIP-TV(fix)（时间切分）> 0。
- H3：在 +text 条件下，TRIP-TV(fix) 相对 Static / DG-zero 的排序是否与纯 ID 时相同（描述性）。
**子组**：目标为 T 后新物品 vs T 前已见物品（预期增益集中在新物品子组）；全体用户。
**数值停止规则**：若两个数据集上 H1 的 CI 都包含 0 或为负，且新物品子组 Hit@10 提升 < 0.002，则判定"简单文本融合无效"，不再扩展到其他类目、不改论文主线；若标准协议下 bb+text 的 ≥365d 比 bb 低超过 10%（相对），记为"文本伤害已见物品"，需报告。
**成本上限**：GPU < $1（2 张 3060，约 2–3 h）。

### 阶段 T 扩展（用户 2026-11-19 "补跑"，运行前登记）
- 数据集扩展到 Sports、Grocery、Toys；设计与 VG/CDs 完全相同（修正版时间切分 only；5 臂纯 ID 对照来自 `results/tcfix/`；+文本 5 臂；+文本+冷物品范数对齐 5 个 eval_only）。
- 冷物品范数对齐（`--cold_norm_align`）作为预先确定的第三种条件纳入：冷物品向量缩放到暖物品平均范数，方向不变；事后校准不重训。
- 统计量、子组（新物品/已见物品/全体）、B=5000 配对 bootstrap 不变；不新增超参、不调 id_dropout/对齐目标。
- 预期（基于 TREND_DIAG 新物品比例 Sports 9.2% / Grocery 8.8% / Toys 17.7%，低于 VG 56% / CDs 32.9%）：文本与对齐的绝对增益小于 VG/CDs，Toys 相对最大。
- 成本上限 $1。

### 阶段 F：故事线 A 定稿实验（用户 2026-11-19 决定：故事线 A、删除融合先验、补 Movies/Kindle；运行前登记）
- **臂**（删除融合）：Backbone、DG-zero、Static-Pop、TRIP-TV × {纯 ID、+文本、+文本+冷物品范数对齐}（对齐为 eval_only 事后校准）。
- **协议**：修正版全局时间切分（q=0.7，`--tc_counts_full`）**+ val-split**：T 后测试用户按顺序奇偶一分为二，偶数位半边（val）用于 checkpoint 选择与早停（backbone 与插件都如此），奇数位半边只用于报告。消除"按测试集选 checkpoint"的选择泄漏。
- **数据集**：Movies & TV、Kindle Store（新增）；VG/CDs/Sports/Grocery/Toys 是否按同协议重跑由用户决定（未决定前，它们的数字标注为"测试集选 checkpoint"）。
- **统计量**：报告半边 ≥365d Hit@10，逐用户配对 bootstrap 95% CI（B=5000）；子组：新物品 / 已见物品 / 全体。
- **超参**：全部沿用（K=200、W=90d、id_dropout=0.3、对齐目标=暖物品平均范数），不调。schedule 25/15 epoch，seed 1。
- **预期**（运行前写下）：Movies/Kindle 的完整组合 vs 纯 ID backbone 显著为正；"+文本+对齐"下 TRIP-TV − backbone 为正。
- **成本上限**：$2（2 张 3060）。

### 阶段 F 追加：训练时对齐（用户 2026-11-19 "加上"，运行前登记）
- 动机：事后对齐只在评估时缩放冷物品向量，门控训练时看到的是未对齐的物品表与先验（训练/测试不一致）。
- 干预：插件训练时即开启 `--cold_norm_align`（冷物品向量缩放到暖物品平均范数，先验池化同样用对齐后向量）；backbone 不重训（沿用 +文本 backbone）。臂：DG-zero / Static / TRIP-TV（Backbone 无门控，其"训练时对齐"= 事后对齐）。
- 协议：与阶段 F 相同（时间切分 + val-split，报告半边）。先在 Movies、Kindle 上跑；前 5 个数据集的 +文本 backbone ckpt 已销毁，需重训，留待"是否 val-split 重跑"一并决定。
- 主统计量：≥365d Hit@10，训练时对齐 − 事后对齐（同臂）配对 CI；以及 TRIP-TV（训练时对齐）− Backbone（对齐）。超参不变。

### 阶段 F2：故事线调整 + 前 5 个数据集按无泄漏协议重跑（用户 2026-11-19 决定，运行前登记）
- **故事线**：方法核心 = ID/文本混合 item 表示 + 训练时冷物品范数对齐 + 门控的信息性先验；先验类型（零 / 静态 / 时变）作为消融如实报告，不预设时变优于静态。
- **重跑**：VG、CDs、Sports、Grocery、Toys，协议与阶段 F 完全相同（时间切分 q=0.7 + `--tc_counts_full` + val-split；报告半边逐用户导出）。臂：纯 ID 4 臂（bb/DG-zero/Static/TRIP-TV）、+文本 4 臂、+文本+事后对齐 4 个 eval、+文本+训练时对齐 3 臂（DG-zero/Static/TRIP-TV）。所有 backbone 与插件 ckpt 保存（插件只存门控）。
- 旧的"测试集选 checkpoint"结果（results/tcfix、results/text）保留为历史记录，论文只用阶段 F/F2 结果。
- 统计量、子组、超参、seed 不变。成本上限 $4（约 8 张 3060，各 1.5–3.5 h）。

### 阶段 P：回流间隔加权的近期热门分数项（用户 2026-11-20 选方案 B，运行前登记）
- 动机：非个性化 WindowPop（回流前 90 天窗口 top-10）在 ≥365d 用户上 VG/Movies 显著胜过 TRIP（新物品目标上尤甚）。
- 打分：s(j) = z_u(logit_j) + w_b · z_p(log(1 + c_{p−1}(j)))，z_u 为每用户在全部物品上的标准化，z_p 为窗口内在全部物品上的标准化；c_{p−1} 为回流窗口前一窗口计数（口径同 `--tc_counts_full` 与 WindowPop，可含新物品）；p 越界回退 T 前全局计数。w_b 每个 gap 桶一个，网格 {0, 0.25, 0.5, 1, 2, 4, 8, 16}。
- **选择**：w_b 只在 val 半边（checkpoint 选择用的那一半）按该桶 Hit@10 选（并列取较小 w），报告半边只做一次最终评估。w=0 即原模型。
- 应用对象：TRIP（门控回流时刻先验 + 文本 + 事后校准）、无门控先验的 Backbone+文本+校准、纯 ID Backbone（后两者为消融）。全部 eval_only，用已存 ckpt；Kindle 纯 ID backbone ckpt 已丢失，按同协议重训（GPU 非确定性，单独注明）。
- 同时在 val 半边比较事后校准 vs 训练时校准（TRIP，w=0），检验此前在报告半边上做出的选择。
- 主统计量：报告半边 ≥365d Hit@10，TRIP+pop vs TRIP、vs WindowPop、vs 纯 ID Backbone 的配对 bootstrap CI；子组 新物品/已见；全体用户。成本上限 $1。

### 阶段 P2：方法定稿（用户 2026-11-20 选 1）+ 补充消融（运行前登记）
- **方法（TRIP 定稿）**：ID/文本混合表示 + 事后冷物品范数校准 + 按 gap 桶加权的回流时刻热门分数项（w_b 只在 val 半边选）。门控先验（零/静态/时变）降为消融。
- 补充消融（同 w 网格、同 val 选择规则）：(a) 去掉校准：+文本 backbone 不校准 + 热门项；(b) 静态热门：+文本+校准 + T 前全局热门项（代替回流窗口热门）；(c) 单一权重：所有 gap 桶共用一个 w（val 半边选，离线计算，无需 GPU）。
- 已有对照：纯 ID bb+pop（去掉文本）、+文本+校准 w=0（去掉热门项）、TRIP 加门控时变先验+pop（加回门控先验）。
- 统计量不变（报告半边 ≥365d Hit@10，配对 bootstrap）。成本上限 $0.5。

### 阶段 R：评审要求的补充实验（用户 2026-11-20 "都做一下"，运行前登记）
协议不变（时间切分 + val-split；热门权重 w_b 只在 val 半边选；报告半边 ≥365d Hit@10，配对 bootstrap）。主比较对象：TRIP（+文本+事后校准+热门项）vs 纯 ID backbone、vs WindowPop。
- **R1 多种子**：seed 2、3（q=0.7），重训纯 ID 与文本 backbone，各自加热门项评估；报告每个种子的 Δ 与跨种子均值/标准差。
- **R2 多切分点**：q=0.6、0.8（seed 1），同上；WindowPop 与新物品集合按各自切分重算。
- **R3 纯文本 SASRec**：所有物品 m_j=0（只用 W·t_j），+/− 热门项。
- **R4 UniSRec 风格基线**：我方重实现（参数化白化 + 8 专家 MoE 适配器 + ID；只在 T 前数据从头训练，不用官方预训练权重——其预训练语料覆盖全时间线且含本文类目，会泄漏），+/− 热门项。
- **R5 校准变体**：目标=暖物品范数中位数；以及目标=均值×s，s∈{0.5,0.75,1,1.25,1.5,2} 在 val 半边与 w_b 联合选择（先对每个 s 按桶选 w，再选 val 非 short 桶均值最大的 s）。
- **R6 敏感性**：热门窗口 30/60/180 天（eval-only）；ID dropout 0.1/0.5（重训文本 backbone）。
- 预期（运行前写下）：R1/R2 中 TRIP − 纯 ID bb 的方向在多数种子/切分保持为正；R3/R4 加热门项后与 TRIP 接近或略低。成本上限 $6。

### 阶段 V：超参一致地在选择半边上选择（用户 2026-11-20 "改成一致"，运行前登记）
- **TRIP**：超参网格 = 热门窗口 W∈{30,60,90,180} 天 × 校准倍数 s∈{0.5,0.75,1,1.25,1.5,2} × 每个 gap 桶的热门权重 w_b∈{0,…,16}。对每个 (W,s)，先按桶在 val 半边选 w_b（并列取小）；再以"val 半边非 short 桶 Hit@10 均值"选 (W,s)（并列优先默认 W=90、s=1）。报告半边只评估一次。
- **WindowPop 基线**：同样在 val 半边从 W∈{30,60,90,180} 选窗口（同一准则），保证公平。
- **消融**（seed 1, q=0.7），每个变体在自己拥有的超参上用同一规则选择：去文本（纯 ID+pop：选 W、w_b）；去校准（+文本不校准+pop：选 W、w_b）；去热门项（选 s）；静态热门（选 s、w_b）；单一权重（选 W、s、单个 w）；加门控回流时刻先验（在 TRIP 选出的 (W,s) 上加门控先验，选 w_b）。内容基线（纯文本+pop、UniSRec 风格+pop）选 W、w_b。
- **稳健性**：seed 2/3、q=0.6/0.8 全部按同一规则重新选择（使用阶段 R 已训练的 backbone，仅评估）。
- 主统计量与 Holm 校正不变。成本上限 $3。

### 阶段 V2：热门权重改为"短间隔/长间隔"两档（用户 2026-11-20 选选项一，计算前登记）
- **背景与披露**：阶段 V 在两个半边上都显示，选出的每桶权重在 ≥30 天的四个桶上基本相同（5/7 完全相同），单一权重与每桶权重在 ≥365d 上 0/7 有差异。简化决定是在看过这些结果（含报告半边）后做出的，论文中如实披露。
- **新权重形式**：w(Δt) = w_short（Δt<30 天）或 w_long（Δt≥30 天），两者网格不变 {0,0.25,0.5,1,2,4,8,16}。
- **选择规则**（只用 val 半边）：对每个 (W,s)，w_long 取使"val 非 short 四桶 Hit@10 均值"最大者（并列取小）；以该均值选 (W,s)（并列优先 s=1、W=90）；w_short 在选定的 (W,s) 下取使 val short 桶 Hit@10 最大者（并列取小）。WindowPop 选窗规则不变。
- **所有变体与稳健性**（ID+pop、去校准、静态热门、纯文本、UniSRec 风格、加门控、种子 2/3、切分 0.6/0.8）一律改用同一两档规则重新选择；纯离线计算（已保存 4D 网格），不租 GPU。
- **消融列调整**："单一权重"列改为"每桶权重（阶段 V 的 5 档形式）"，即 TRIP(两档) − 5 档版本；另在全体用户上报告"短间隔也用长间隔权重"（单一权重）与两档的差，检验短间隔开关。
- **门控变体**：阶段 V 门控运行固定在旧 (W,s) 上；若某数据集新选出的 (W,s) 改变，则该数据集门控结果在新 (W,s) 下需补跑（GPU，eval-only，预计 < $0.3），补跑前先报告。
- 主统计量与 Holm 校正不变（主比较 14 项，消融 42 项）。

### 阶段 W：评审 08 要求的补充实验（用户 2026-11-21 "所有都 run 一下"，运行前登记）
方法冻结为阶段 V2 的 TRIP：ID/文本混合表示（ID dropout 0.3）+ 事后冷物品校准（目标 = 暖物品范数均值 × s）+ 回流时刻热门项（两档权重 w_short<30d / w_long≥30d）；L∈{30,60,90,180}、s∈{0.5,0.75,1,1.25,1.5,2}、w∈{0,0.25,0.5,1,2,4,8,16}，全部按 V2 规则只在选择半边选。协议不变（q=0.7 时间切分 + 选择/报告对半，seed 1）。主统计量：报告半边 ≥365d Hit@10，配对 bootstrap B=5000。

- **W-A 盲验证（新类目）**：类目在打开任何数据之前选定，为 2026-11-21 向用户提议的 **Office_Products** 与 **Pet_Supplies**（Amazon 2018 5-core + 元数据，同一预处理与文本编码流程）。流程与代码完全冻结，只跑一次，不做任何调参或方法改动，结果无论好坏都报告。
  - 主假设（2 个类目 × 2 个对照 = 4 项检验，Holm 校正）：TRIP > 纯 ID backbone；TRIP > WindowPop（WindowPop 同规则选窗口）。
  - 判定（数值规则）：某类目两项都 Holm 显著为正 →"该类目确认"；任一项显著为负 →"该类目反驳"；其余 →"不确定"。
  - 次要（每类目 4 项消融，8 项内部 Holm 校正，不影响主判定）：去文本（ID+pop）、去校准、去热门项、静态热门。不训练门控先验。
- **W-B 指标敏感性**：在已选定的超参下（不按新指标重选），报告 ≥365d 报告半边 Hit@5、Hit@10、Hit@20、NDCG@10、NDCG@20：TRIP、纯 ID backbone、ID+pop、文本+校准无热门项、WindowPop；TRIP vs backbone、vs WindowPop 的配对 bootstrap 区间。eval-only 重跑并导出目标物品名次（并列不计入，名次 = 1 + 得分严格更高的物品数）；WindowPop 名次按窗口计数，并列按物品编号打破。
- **W-C 校准变体**：(i) 不校准（已有）；(ii) 固定 s=1（均值目标）；(iii) 中位数目标 × s（s 同网格在选择半边选）；(iv) 选出的 s（=TRIP，"在选择半边学到的标量"）；(v) oracle：在报告半边上选 s（L、w 仍在选择半边选），作为上界。前四个与 TRIP 做配对对比；oracle 只报告数值。
- **W-D 第二个 backbone：GRU4Rec**（同超参：D=128、dropout 0.2、lr 1e-3、batch 128、最多 25 轮、patience 5、val 半边选 checkpoint）。训练纯 ID 与混合表示两个 GRU4Rec backbone/类目（7 类目），按同一规则选 L、s、w；报告 TRIP(GRU) vs ID GRU、vs WindowPop、去文本、去热门项。
- **W-E ID dropout 敏感性**：已有 dropout 0.1/0.5 的混合 backbone（阶段 R），在 V2 规则下重新选择 L、s、w；报告三个 dropout 的 TRIP ≥365d Hit@10 与相对 0.3 的配对区间，并报告"若 dropout 也在选择半边选会选哪个"。
- 成本上限：W 全部合计 $10（W-A ≤ $4，W-B/C/E ≤ $2，W-D ≤ $4）；超出先停下问用户。

### 阶段 X：评审 09 要求的补充基线 + 新物品占比高的盲验证类目（用户 2026-11-21 "都执行"，运行前登记，16:20 UTC 后写入）
方法冻结为阶段 V2/W 的 TRIP（ID/文本混合 + 冷物品校准 + 回流时刻热门项两档权重；L∈{30,60,90,180}、s∈{0.5,0.75,1,1.25,1.5,2}、w∈{0,0.25,0.5,1,2,4,8,16}，V2 规则只在选择半边选）。协议不变：q=0.7 时间切分、选择/报告对半、seed 1。主统计量：报告半边 ≥365d Hit@10，配对用户 bootstrap B=5000；另报告 30 天回流时间块 bootstrap 区间作为次要。每个基线在自己拥有的超参上用同一 V2 规则选择。

**X-1 非参数文本检索基线（TextKNN+pop）**：用户向量 = 输入序列（最近 50 个历史物品）文本 embedding（MiniLM 384 维，已 L2 归一化；无元数据物品为零向量）之和再归一化；物品得分 = 与 t_j 的余弦。之后与 TRIP 同样：逐用户 z 标准化 + w·热门 z 分，选 L、两档 w（无校准，余弦与范数无关）。也报告不加热门项的 TextKNN。
**X-2 DropoutNet 风格内容编码器（从头训练）**：物品表示 f(j) = W2·tanh(W1·[m_j ⊙ keep_j ⊙ drop_j ; t_j] + b1) + b2（隐藏 256，输出 D=128），训练时对 ID 输入逐物品 dropout p=0.5（DropoutNet 默认）；冷物品 m_j 恒为 0。backbone 为 SASRec，其余训练设置与混合 backbone 相同（25 轮、patience 5、选择半边选 checkpoint），7 类目各训练 1 个。主比较：DropoutNet+pop（选 L、w，不校准）；次要：DropoutNet+校准+pop（再选 s）。
**X-3 时间衰减热门**：在 30 天块边界上计算衰减计数 c_j(p) = Σ_{t_i < 块 p 起点} 0.5^{(起点 − t_i)/h}，h∈{7,14,30,60,90,180,365} 天；同样 log(1+c) 后逐块 z 标准化。(a) DecayPop 基线（非个性化，h 在选择半边按与 WindowPop 相同的准则选）；(b) TRIP-decay：TRIP 的热门项换成衰减计数，选 (h, s, w)。不做"计数特征 MLP"。
**X-4 内容基线也加校准**：纯文本 SASRec 与 UniSRec 风格模型（阶段 R 已训练）上，对训练中未出现的物品做同样的范数校准（目标 = 已见物品范数均值 × s），选 L、s、w；与不校准（L、w 选择）对比。
**X-5 热门分形式消融**（TRIP backbone，eval-only）：(i) TRIP = z(log(1+c))；(ii) z(c)（不取 log）；(iii) log(1+c)（不做逐块 z 标准化）。各自选 L、s、w。

检验族与 Holm（各族内校正）：
- F1（14 项）：TRIP − TextKNN+pop、TRIP − DropoutNet+pop。
- F2（21 项）：TRIP − TRIP-decay、DecayPop − WindowPop、TRIP − DecayPop。
- F3（14 项）：纯文本+校准+pop − 纯文本+pop、UniSRec+校准+pop − UniSRec+pop。
- F4（14 项）：TRIP − 形式 (ii)、TRIP − 形式 (iii)。
预期（运行前写下）：TextKNN+pop 在多数类目显著低于 TRIP；DropoutNet+pop 与 TRIP 接近或略低；衰减与固定窗口差别小（多数不显著）；校准对纯文本模型有小幅帮助、对 UniSRec 风格不确定；不取 log 更差，不做 z 标准化差别不确定。
解读规则（数值）：若 TextKNN+pop 或 DropoutNet+pop 在 ≥2 个类目上 Holm 显著优于 TRIP，论文把它列入主表并改写"TRIP 是强基线"的表述；若 TRIP-decay 在 ≥2 个类目上 Holm 显著优于 TRIP，在论文中报告但不改方法（方法已冻结）。

**X-B 新物品占比高的盲验证类目（1 个）**
- 候选（运行前固定）：Amazon 2018 5-core 中未用过、评论数在 20 万到 700 万之间的类目：Cell_Phones_and_Accessories、Tools_and_Home_Improvement、Automotive、Arts_Crafts_and_Sewing、Musical_Instruments、Patio_Lawn_and_Garden、Electronics、Home_and_Kitchen。
- 选择规则（只看数据描述量，不训练、不评估任何模型）：用同一预处理脚本与 q=0.7 切分，计算**选择半边** ≥365d 用户中"目标物品在 T 前从未出现"的比例；要求选择半边 ≥365d 用户 ≥1,500；取比例最高者。选定后写入 `BLIND_MANIFEST.md`（含各候选的比例与人数），再下载元数据、构建文本 embedding。
- 方法、网格、选择规则、代码全部冻结（与 W-A 相同的 `run_w.sh` 作业：bbtrain texttrain trip1 bb1 nocalib1 static1 + idpop 由 bb1 网格得到 + WindowPop），只跑一次，结果无论好坏都报告。
- 4 项检验，Holm 校正：(1) TRIP > 纯 ID backbone；(2) TRIP > WindowPop；(3) TRIP > ID+pop（去文本）；(4) TRIP > 去校准。
- 判定：(1)(2) 均 Holm 显著为正 →"主结论确认"；任一显著为负 →"反驳"；其余"不确定"。(3) Holm 显著为正 →"文本通路确认"，显著为负 →"文本通路反驳"；(4) 同理判"校准"。另报告 ≥365d 中新物品目标子组上的 Hit@10（不做检验）。

成本上限：阶段 X 合计 $6（X-1..X-5 ≤ $3，X-B ≤ $3）；超出先停下问用户。

### 阶段 Y：第三次盲验证（Electronics）+ 公开预注册（用户 2026-11-22 "全部执行"，运行前登记，07:45 UTC 后写入）
**为什么是 Electronics、何时决定**：阶段 X-B 的 8 个候选中，Electronics 的选择半边 ≥365d 新物品目标占比第二高（21.2%，61,552 人；只算过数据描述量，见 `results/x/blind_select.json`）。本次决定是在看过 Cell Phones 盲验证结果之后做的（第 10 轮评审建议"再加一个新物品占比高的类目"），但**在 Electronics 上没有训练或评估过任何模型**；除选择半边的上述两个描述量外，没有读过任何结果。元数据尚未下载，文本向量尚未构建。
**公开时间戳**：本条连同 `BLIND_MANIFEST.md`、冻结代码包与哈希，在任何 Electronics 运行之前推送到**公开** HF 数据集仓库 `[anonymized public repository]`（commit 时间即外部时间戳）；同时推私有仓库。
**冻结**：与阶段 W-A、X-B 完全相同的代码包 `frozen/dg_src_w.tgz`（SHA-256 d5ddb89a…）、`paper/run_w.sh`（ce3e5b47…）、预处理 / 文本向量 / WindowPop 名次脚本、`paper/make_tables_v4.py` 的选择规则；作业 texttrain trip1 nocalib1 static1 + bbtrain bb1；每个作业只跑一次（若因内存或主机故障在产出结果前中断，可在同一配置下重跑，记录原因；不得在看过任何结果后重跑）。
**检验**（与 X-B 相同，4 项同族 Holm）：报告半边 ≥365d Hit@10，配对用户 bootstrap B=5000：(1) TRIP − ID bb；(2) TRIP − WindowPop；(3) TRIP − ID+pop（去文本）；(4) TRIP − 去校准。
**判定**：(1)(2) 均 Holm 显著为正 → 主结论确认；任一 Holm 显著为负 → 反驳；否则不确定。(3) → 文本通路 确认/反驳/不确定；(4) → 校准 同理。次要（描述）：新物品/已见目标子组、去热门项、静态热门、30/90 天块 bootstrap、Hit@5/20、NDCG@10/20。
**预期（运行前写下）**：主结论确认；文本通路确认；校准不确定（新物品比例低于 Cell Phones）。
**成本上限**：$5（GPU）；超出先停下问用户。若单卡内存不足，两条作业流改为串行。

### 阶段 Z：扩大窗口网格后的公平比较（TRIP-short vs WindowPop-short）（2026-11-22 08:40 UTC 后写入，运行前登记并公开推送）
**来由（如实）**：为解释"衰减热门在 Movies 更好"，事后探索性地给 WindowPop 加了 7、14 天窗口（`paper/pop_rank_short_x.py`、`explore_short_x.py`）。**已看过**：7 个原类目报告半边上 WindowPop 各窗口的 ≥365d Hit@10，以及 WindowPop-short（选择半边选窗）与 TRIP（原网格）的差：Movies 上 WindowPop-short 显著优于 TRIP（−7.1×10⁻³），VG 持平（+0.3），其余 5 类目 TRIP 显著更好。TRIP 在 7/14 天窗口下的结果**尚未计算**。原网格最短 30 天是阶段 V 事先固定的，现在看来对热门基线不公平。
**方法**：TRIP-short = 冻结的 TRIP（同一 checkpoint、同一校准与两档权重网格、V2 选择规则），只把窗口网格改为 L∈{7,14,30,60,90,180}；WindowPop-short 同网格、原准则选窗。代码：当前 train.py（阶段 X 回归已证与冻结版逐用户一致），作业 = trip1 的参数加 `--pop_windows 7,14,30,60,90,180`。
**类目**：7 个原类目；盲验证类目 Office、Pet、Cell Phones；Electronics 在其阶段 Y 冻结作业全部完成后，在同卡上追加同一作业（不影响阶段 Y 的结果文件与判定）。
**主检验**：报告半边 ≥365d Hit@10，配对用户 bootstrap B=5000：TRIP-short − WindowPop-short。族 1：7 个原类目（Holm 7）；族 2：4 个盲验证类目（Holm 4）。次要：TRIP-short − TRIP（描述）、TRIP-short − 纯 ID backbone（Holm 7 / 4）、30 天块 bootstrap。
**解读规则（数值）**：论文的主比较改为扩大网格版本（TRIP-short vs WindowPop-short），摘要与结论中"优于热门基线的类目数"一律按族 1 的 Holm 显著为正的个数报告；若某类目 WindowPop-short Holm 显著优于 TRIP-short，摘要中点名。原网格结果保留在附录并说明网格下限是事后才发现不公平的。
**预期（运行前写下）**：TRIP-short 在 Movies 上大幅提高但仍不显著优于 WindowPop-short；VG 显著优于；其余 5 类目显著优于。
**成本上限**：$2。
**阶段 Z 补充（08:58 UTC，任何 TRIP-short 结果返回前）**：为使主表中所有带热门项的系统用同一窗口网格，追加描述性作业 ID+pop-short（纯 ID backbone checkpoint、两档权重网格、窗口 {7,14,30,60,90,180}，V2 规则选择），10 个类目；不做检验，只进主表"ID+pop"列。消融表仍用原网格并注明。

### 阶段 Y-D：Electronics 上文本通路为何无效（事后描述性诊断，用户 2026-11-22 “执行”；约 19:28 UTC 写入，运行前推送）
**来由（如实）**：阶段 Y 已经开盲：Electronics 文本通路“不确定”，新物品目标上所有系统 Hit@10 ≈ 0（TRIP 0.0020），而 Cell Phones 上 TRIP 是 0.0253。本诊断是**看过结果之后**的解释性分析，只做描述，不改方法、不重跑判定；论文中只能作为事后描述出现。
**数据**：报告半边、≥365d、目标为新物品（不在 T 前已见集合 `results/text/<tag>_preT_seen.npy` 中）的用户。主比较 Electronics vs Cell Phones；参照 Video Games、CDs & Vinyl（原 7 类目中新物品多、文本有用的两个）。只用已有的结果文件、文本向量（`data/deltagate/text_<tag>.npy`，384 维、已归一化）和预处理数据；纯 CPU，$0。
**统计量**（每个类目、上述用户；区间 = 用户 bootstrap B=2000）：
- D1 TRIP（阶段 W/X/Y 冻结配置的选中超参）下新目标的名次：中位数、进入前 10/100/1000 的比例。
- D2 文本可区分性：用户历史物品文本向量的均值作查询，在冷物品池（词表中不在 T 前已见集合的物品）里按余弦排序，目标在池内的名次：Hit@10、Hit@100、名次百分位中位数；并报告冷物品池大小与随机基线 10/池大小。
- D3 近重复密度：与目标余弦 ≥0.9 的其他冷物品个数（中位数、≥1 的比例）。
- D4 新目标在回流时刻是否热门：选中窗口下 WindowPop 名次，进入前 100 的比例。
- D5 历史与目标的相关性：cos(历史均值, 目标)，新目标与已见目标分别报告中位数。
**解读规则（数值，写在运行前）**：分别判断下列解释在 Electronics 上是否成立（相对 Cell Phones）——
- “文本区分不出新目标”：D2 Hit@10 的 Electronics/Cell 比值 ≤0.5，且两者之差的 bootstrap 区间不含 0；
- “冷物品池更大”：池大小比值 ≥2（描述，无区间）；
- “近重复更密”：D3 中位数之比 ≥2，或 ≥1 比例之差 ≥0.1；
- “新目标在回流时不热门”：D4 前 100 比例之比 ≤0.5；
- “回流购买与历史更不相关”：D5（新目标）中位数之差 ≤ −0.05 且区间不含 0。
满足的都报告，不满足的也报告；不做多重比较校正，不作确认性结论。
**停止规则**：CPU 运行超过 2 小时或内存不足则只报告已完成的类目。
**预期（运行前写下）**：“文本区分不出新目标”成立；“近重复更密”成立；其余不确定。

### 阶段 AA：第 11 轮评审（Codex）要求的补充实验（用户 2026-11-22 “全部都做”；约 20:56 UTC 写入，运行前推送私有 HF）
**来由**：扩大窗口网格（阶段 Z）成为主比较后，消融、内容基线、稳健性仍停留在原网格；Electronics 诊断没控制池大小；边界 p 值与块 bootstrap 需检查。以下均在 7 个原类目（除注明外）、报告半边 ≥365d Hit@10 上，配对用户 bootstrap B=5000，选择规则 = V2（make_tables_v4.select/select_wp），窗口网格 {7,14,30,60,90,180}。代码 = 当前 train.py（阶段 X 回归已证与冻结版逐用户一致），作业参数与阶段 X/W 同名作业相同，只把 `--pop_windows` 换成扩大网格。**已看过**：所有原网格结果、阶段 Z 的 TRIP-short / WindowPop-short / ID+pop-short。**未看过**：下列 AA-1、AA-2（去校准）、AA-3 的任何扩大网格结果。
- **AA-1 内容基线（GPU）**：TextKNN+pop、DropoutNet+pop、纯文本 SASRec+校准+pop、UniSRec 风格+校准+pop，扩大网格。检验 TRIP-short − 基线，每个基线一族 Holm 7。DecayPop/TRIP-decay 的衰减网格已含 7、14 天，不重跑。
- **AA-2 成分对照（GPU + CPU）**：去校准（GPU，扩大网格）；去文本 = ID+pop-short、去热门项、静态热门（与窗口无关，沿用）、5 档每桶权重（在 TRIP-short 网格上 CPU 选择）。5 列 × 7 类目 = 35 项，Holm 35（原表 42 项含门控列；门控先验不在扩大网格重跑，论文明确其为固定 TRIP 窗口与倍数的附加对照，保留原网格）。
- **AA-3 稳健性（GPU + CPU）**：Movies、Toys 的种子 2/3、切分 q=0.6/0.8，TRIP-short（已有 rev checkpoint）与 WindowPop-short（q=0.6/0.8 在 CPU 重算名次）；对 ID backbone 用已有 rev 结果。报告 TRIP-short − WindowPop-short、− backbone 的未校正 95% 区间（与原稳健性表同口径）。
- **AA-4 控制池大小的诊断（CPU）**：Electronics vs Cell Phones（另报 VG、CDs）：(a) 把冷物品池随机下采样到 Cell Phones 的池大小 5,658（必含目标），20 次平均的文本检索 Hit@10；(b) 固定池比例召回：目标名次 ≤ 池大小 × 0.2%；(c) 超额相似度：cos(历史, 目标) − 同池 100 个随机冷物品的平均 cos(历史, ·)。
- **AA-5 边界 p 值与依赖（CPU）**：对 Movies vs WindowPop（扩大与原网格）、Toys vs backbone（扩大）、Electronics TRIP vs ID+pop：精确 McNemar 检验（双侧）；bootstrap B=50,000；块 bootstrap 改用 14 天、60 天块，以及原点平移 15 天的 30 天块。
- **AA-6 全体报告用户（CPU）**：扩大网格下 TRIP-short vs ID bb、WindowPop-short、ID+pop-short 的全体用户 Hit@10 与区间（描述）。
- **AA-7 可复现性与“无泄漏”边界（CPU + 写作）**：各类目选择/报告两半用户 ID 有序列表的 SHA-256；从代码核实时间戳并列处理、窗口原点、候选集是否包含回流时尚未出现的物品，并统计每类目在回流时刻中位数上“尚未出现过任何交互”的物品比例（描述）。
**解读规则（数值，运行前写下）**：
1. AA-1：若任一基线在 ≥2 个类目 Holm 显著优于 TRIP-short，摘要点名并改定位（同阶段 X 规则）；否则论文的内容基线表与描述改用扩大网格数字（TextKNN 无显著差异的类目数、纯文本+校准点估计 ≥ TRIP 的类目数照实更新）。
2. AA-2：消融表改为扩大网格；正文中各成分“显著类目数”按 Holm 35 照实更新。
3. AA-3：Movies 的 TRIP-short − WindowPop-short 在 5 个配置（含种子 1）中区间不含 0 的个数 ≤2 → 正文写“对 WindowPop 的优势在种子/切分间不稳健”；Toys 同理报告。
4. AA-4：(a) 中 Electronics 的匹配池 Hit@10 ≥ Cell Phones 的 0.7 倍 → 论文写“控制池大小后文本区分力不更差”；< 0.7 倍 → 写“控制池大小后文本区分力仍更差”。
5. AA-5：若某边界对比的精确 McNemar p ≥ 0.05，正文对该对比改用“在精确配对检验下不显著”的表述（主检验仍按预注册 bootstrap 报告）。
**预期（运行前写下）**：AA-1 无基线 ≥2 类目显著优于 TRIP-short；TextKNN+pop 与 TRIP-short 无显著差异的类目数 2–4 个。AA-2 热门项仍是最一致的成分。AA-3 Movies 对 WindowPop-short 的优势不稳健（≤2/5）。AA-4 匹配池后 Electronics ≥0.7 倍。AA-5 Movies 的 McNemar p 在 0.02–0.10。
**成本上限**：GPU $3（两张 RTX 3060 并行，估约 $0.5）；DeepSeek 不用。
### 阶段 AB：第 12 轮评审补充检查 + 定位改写前的复现（用户 2026-11-23 选定；约 01:14 UTC 写入，运行前推送私有 HF）
**来由**：用户决定把校准后的纯文本 SASRec+pop 提进主比较并作为 ≥365 天用户的推荐起点；改写前先检验其 CDs 优势能否在其他种子上复现，并做评审 12 建议的检查。**已看过**：阶段 AA 全部结果（含纯文本+校准在种子 1 上 CDs −7.8†、6/7 点估计 ≥ TRIP）。**未看过**：下列任何新运行。
- **AB-1 边界检验（CPU）**：扩大网格、种子 1：VG TRIP − TextKNN+pop（Holm 0.053）、Sports TRIP − TextKNN+pop（0.046）、Grocery TRIP − ID+pop（去文本，0.050）：精确 McNemar、B=50,000、5 种块 bootstrap（同 AA-5）。只报告，不改预注册的主检验。
- **AB-2 分间隔比较（CPU）**：扩大网格、种子 1、报告半边，按 5 个间隔桶（<30、30–90、90–180、180–365、≥365 天）比较 TRIP − 纯文本+校准+pop（两者各自已选的配置），配对 bootstrap 区间，描述性。
- **AB-3 纯文本 vs 混合复现（GPU）**：CDs、VG、Movies，种子 2、3：用与种子 1 相同的命令训练纯文本 SASRec（`--text_only`，25 轮、耐心 5），扩大网格评估“纯文本+校准+pop”；混合表示用已有种子 2/3 的 checkpoint 评估 TRIP-short（Movies 已有）。主统计：≥365d Hit@10 的 TRIP-short − 纯文本+校准+pop（同种子配对 bootstrap，未校正）。
- **AB-4 7 天刷新的衰减热门（CPU + GPU）**：DecayPop 与 TRIP-decay 的衰减计数改为每 7 天刷新（半衰期网格不变 7–365 天）；DecayPop 在 7 个原类目上 CPU 重算；TRIP-decay 在 Movies、Toys 上 GPU 评估。`train.py` 新增 `--pop_decay_block_days`（默认 30）；先在 Toys 上用默认值重跑 TRIP-decay，须与原结果逐用户一致。报告 DecayPop7 − WindowPop-short、TRIP-short − TRIP-decay7（未校正区间）。
**解读规则（运行前写下）**：
1. AB-3：若 CDs 上 TRIP-short − 纯文本+校准 在种子 2、3 中至少一个区间不含 0 且为负（即与种子 1 同向显著）→ 论文写“CDs 优势在 2/3 或 3/3 个种子上复现”，按用户决定把纯文本+校准作为 ≥365 天用户的推荐起点；若两个种子都不显著 → 定位仍按用户决定改写，但正文写明“CDs 上的优势只在 1/3 个种子上显著”，推荐措辞降为“同样可行的更简单选择”。VG、Movies 报告 3 个种子的方向与显著性。
2. AB-2：若在 VG、Movies 上，TRIP − 纯文本 在 <30 天桶显著为正、在 ≥365 天桶不显著 → 正文写“混合表示的全体用户优势来自最近活跃用户”；否则如实描述。
3. AB-4：若 DecayPop7 在 ≥2 个类目显著优于 WindowPop-short → 正文写明衰减热门在同等刷新下有优势；否则写“同等刷新下仍无优势”。
4. AB-1：若任一对比的精确 McNemar p ≥ 0.05 → 正文对该对比的类目计数加“在精确配对检验下不显著”的说明。
**预期**：AB-3 CDs 至少 1 个其他种子同向显著；AB-2 VG/Movies 的混合表示优势集中在 <30 天桶；AB-4 DecayPop7 在 0–1 个类目显著优于 WindowPop-short；AB-1 三个对比的 McNemar p 在 0.02–0.10。
**成本上限**：GPU $3（估约 $0.6–1）。

### 阶段 AC：第 13 轮评审补充检查（用户 2026-11-23 四项全选；约 17:09 UTC 写入，运行前推送私有 HF）
**已看过**：阶段 AA、AB 全部结果。**未看过**：下列任何新运行。所有比较都在报告半边 ≥365d Hit@10、扩大网格、V2 选择规则下，配对用户 bootstrap B=5000。
- **AC-1（CPU）**：(a) 对阶段 Z、AA、Y 中出现边界判定的预注册族（Z 每列 7 项、AA-1 TextKNN 7 项、AA-2 消融 35 项、Y 4 项、原网格主表 14 项），用精确 McNemar 与 B=50,000 bootstrap 两种 p 值分别在**完整族内**重做 Holm，报告每项判定是否改变；(b) VG、Movies、CDs 种子 2/3 的分间隔比较（TRIP-short − TRIP-text，5 个间隔桶）。
- **AC-2（GPU，评估）**：VG、CDs 上 7 天刷新衰减计数的 TRIP（TRIP-decay7）与 TRIP-text（TRIP-text-decay7，用种子 1 纯文本 checkpoint）。报告 TRIP-decay7 − TRIP-short、TRIP-text-decay7 − TRIP-text、二者 − DecayPop7（未校正）。
- **AC-3（GPU，训练 + 评估）**：在 4 个盲验证类目（Office、Pet、Cell Phones、Electronics）上用与种子 1 相同的命令训练纯文本 SASRec，扩大网格评估 TRIP-text。检验 TRIP-text − WindowPop-short、TRIP-text − ID bb（各 Holm 4）；TRIP-short − TRIP-text（未校正，描述）。**这是事后评估，不是盲验证。**
- **AC-4（GPU + CPU）**：VG、Movies 上 (i) 并列：TRIP-short 加 `--dump_rank`（PATCHAC2 新增悲观名次），WindowPop-short 另算悲观名次（计数 ≥ 目标的物品数）；在选中配置上比较乐观 / 悲观 / top-k 三种 Hit@10，并用悲观规则重做 TRIP-short − WindowPop-short；(ii) 完整事件流：由原始 5-core 文件构建全部交互（含每个用户的首次与末次交互），TRIP-short 加 `--pop_events`（PATCHAC1）、WindowPop-short 同口径 CPU 重算，重做 TRIP − WindowPop。先用默认参数重跑一次 TRIP-short（VG），须与阶段 Z 逐用户一致。
**解读规则（运行前写下）**：
1. AC-1：若某预注册判定在两种替代 p 值下都翻转（Holm 跨过 0.05），正文写明该判定对 p 值构造敏感。
2. AC-1(b)：VG 或 Movies 上，若 <30 天桶 TRIP-short − TRIP-text 在 ≥2 个种子显著为正 → 写“混合表示对最近活跃用户的优势跨种子复现”；否则写“不复现”。
3. AC-3：若 TRIP-text 对 WindowPop-short 和 ID bb 在 4 个盲验证类目上都 Holm 显著为正 → 正文写“TRIP-text 在 4 个盲验证类目上也优于两个参照（事后评估，非盲）”；若 TRIP-short − TRIP-text 在 ≥2 个盲验证类目显著为正 → 推荐的适用范围收窄为“7 个开发类目”。
4. AC-4：若 VG 或 Movies 上 TRIP 对 WindowPop 的显著性判定在悲观并列或完整事件流下改变 → 正文写明。
5. AC-2：只描述，不改方法。
**预期**：AC-1 无判定在两种替代 p 值下都翻转；AC-1(b) VG 复现、Movies 不复现；AC-2 TRIP-decay7 在 VG 上更好、CDs 无差异；AC-3 TRIP-text 对两个参照 4/4 显著，TRIP-short − TRIP-text 在 Electronics 显著为正、其余不显著；AC-4 两种变化都不改变判定。
**成本上限**：GPU $3（估约 $1–1.5；Electronics 纯文本训练约 5 小时）。

### 阶段 AD：第 14 轮评审——完整事件流的实现修复与补充敏感性（约 06:24 UTC 写入，运行前推送私有 HF）
**来由**：评审 14 发现阶段 AC-4(ii) 的实现错误：计数窗口数按训练样本最晚时间确定，更晚的完整事件流事件被压进最后一行，回流晚于该范围的用户读到的行可能含其回流之后的交互（已核实：VG 影响选择/报告 7/8 人，其中 ≥365d 3/3；Movies 2/2，≥365d 0/0）。主分析（训练样本流）不受影响。**已看过**：阶段 AC 的全部结果（含有错误的完整事件流结果）。
- **AD-1（GPU + CPU）**：PATCHAD1 让完整事件流的窗口覆盖到事件最晚时间（`train.py` 与 `paper/pop_rank_ac.py`）；重跑 VG、Movies 的 TRIP-short（`--pop_events`）与 WindowPop-full，两者都按 V2 规则重新选择；替换 AC-4(ii) 的结果。规则同 AC 规则 4。回归：不传 `--pop_events` 时结果不变。
- **AD-2（CPU，重新分析）**：并列规则比较改为 WindowPop 固定在原选中窗口（只改并列规则，不重新选窗）。
- **AD-3（CPU）**：对新成为论点的对比做 5 种块 bootstrap（14、30、30+15 天平移、60、90 天）：CDs 与 Pet 的 TRIP − TRIP-text（种子 1）、Movies 的 TRIP-text − WindowPop-short、VG 与 Movies 的 TRIP − DecayPop7。**规则**：用户级名义显著的对比，若在 ≥3 种块方案下区间含 0，正文写明它对时间聚类不稳健。
**预期**：AD-1 修复后判定不变；AD-3 CDs 稳健，Pet 与 VG 的 TRIP − DecayPop7 不稳健。
**成本上限**：GPU $0.5。

### 阶段 AE-0：第 21 轮评审（本人）——WindowPop 并列规则的对称性检查（2026-12-05 01:54 UTC 写入，运行前推送私有 HF；CPU，事后敏感性分析）
**来由**：第 21 轮评审读代码时发现两点。(1) 物品编号按 ASIN 字典序分配（`preprocess_amazon2018.py`），而 WindowPop 的并列按编号升序打破（`pop_rank_short_x.py`），所以并列时 ASIN 靠前的老物品占先，新物品吃亏。(2) 阶段 AC-4/AD-2 只测了“并列全部判给对手”的悲观规则，这个方向对 TRIP 有利；对基线有利或中性的方向没有测过。模型名次的规则本身是乐观的（只数得分严格更高的物品）。**已看过**：全部既有结果（含 VG、Movies 的编号规则与悲观规则）。**未看过**：任何类目在期望规则或乐观规则下的 WindowPop 结果。
- **计数口径不变**：训练样本目标流、回流所在块的前一块、扩大网格 {7,14,30,60,90,180} 天，11 个类目。先核对：按编号规则重算的逐用户命中必须与既有 `*_windowpop_short_rank.npz` 完全一致，否则停止。
- **期望规则（主）**：均匀随机打破并列时的期望命中。对每个用户，g = 计数严格高于目标的物品数，e = 与目标计数相同的物品数（含目标），得分 = clip((10 − g) / e, 0, 1)。窗口在选择半边用同一规则、同一准则（≥30 天四桶均值，并列取靠近 90 天）重新选择。
- **乐观规则（描述）**：命中当且仅当 g < 10（与模型名次规则相同），同样重新选窗；作为基线的上界。
- **检验**：报告半边 ≥365d，TRIP（既有选中配置的逐用户 0/1）− WindowPop（期望规则，逐用户得分），配对用户 bootstrap B=5000（与主分析同一函数）；7 个开发类目一族 Holm，4 个盲验证类目一族 Holm。乐观规则只报差值与区间，不校正。
**解读规则（运行前写下）**：
1. 期望规则下某类目 Holm 不再显著 → 正文写明该类目对 WindowPop 的优势依赖并列打破方式。
2. 期望规则下 ≥2 个开发类目失去显著性 → 摘要和主结论中“7 个类目全部优于热门基线”相应收窄。
3. 全部保持显著 → 正文加一句，附录加一张表。
4. 乐观规则只作为上界披露，不改变结论的措辞，除非期望规则已触发规则 1 或 2。
**预期**：期望规则下 VG、CDs、Kindle、Grocery、Sports、Office、Pet、Cell Phones 保持显著；Movies 失去显著性；Toys、Electronics 不确定。
**成本**：CPU，$0。
