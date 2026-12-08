# 阶段 AC-2 / AC-3 / AC-4（扩大网格；≥365d 报告用户 Hit@10；Δ×1e-3；* = 未校正 95% 区间不含 0；† = Holm）

## AC-3 盲验证类目上的 TRIP-text（事后评估，非盲）
- Office Products（n=6759）：bb 0.0169 WP 0.0071 TRIP 0.0222 TRIP-text 0.0213；TRIP-text − WP +14.2*† [+10.5,+18.1]；TRIP-text − bb +4.4*† [+0.7,+8.3]；TRIP − TRIP-text +0.9 [-2.8,+4.6]
- Pet Supplies（n=13760）：bb 0.0172 WP 0.0094 TRIP 0.0243 TRIP-text 0.0206；TRIP-text − WP +11.1*† [+8.6,+13.7]；TRIP-text − bb +3.4*† [+0.7,+6.2]；TRIP − TRIP-text +3.8* [+1.1,+6.4]
- Cell Phones（n=12563）：bb 0.0136 WP 0.0177 TRIP 0.0308 TRIP-text 0.0361；TRIP-text − WP +18.5*† [+15.1,+21.8]；TRIP-text − bb +22.5*† [+19.2,+25.8]；TRIP − TRIP-text -5.3* [-8.4,-2.1]
- Electronics（n=61338）：bb 0.0065 WP 0.0111 TRIP 0.0127 TRIP-text 0.0129；TRIP-text − WP +1.8*† [+0.7,+2.8]；TRIP-text − bb +6.4*† [+5.4,+7.4]；TRIP − TRIP-text -0.1 [-1.2,+0.9]

## AC-2 7 天刷新衰减计数
- Video Games: TRIP 0.0869 → TRIP-decay7 0.0931（+6.2* [+0.6,+12.1]）；TRIP-text 0.0869 → TRIP-text-decay7 0.0906（+3.6 [-1.7,+9.0]）；DecayPop7 0.0791；TRIP-decay7 − DecayPop7 +14.0* [+7.6,+20.5]；TRIP-text-decay7 − DecayPop7 +11.5* [+5.3,+17.9]
- CDs \& Vinyl: TRIP 0.0467 → TRIP-decay7 0.0538（+7.1* [+4.3,+9.9]）；TRIP-text 0.0545 → TRIP-text-decay7 0.0569（+2.4 [-0.8,+5.6]）；DecayPop7 0.0345；TRIP-decay7 − DecayPop7 +19.3* [+15.2,+23.1]；TRIP-text-decay7 − DecayPop7 +22.4* [+17.9,+27.0]

## AC-4 并列规则与完整事件流
- 回归：VG 默认参数 TRIP-short vs 阶段 Z 逐用户差异：阶段 AC 0.0；阶段 AD（PATCHAD1 之后）0.0
- VG：TRIP Hit@10 top-k 0.0869 / 乐观 0.0869 / 悲观 0.0867（top-k 与乐观不一致的用户 0.0000%）；WindowPop 乐观 0.0690 / 悲观 0.0611（选窗 [7, 7, 7]）；悲观规则 TRIP − WP +25.5*† [+18.8,+32.5] Holm=0.0014；完整事件流 TRIP 0.1038 vs WP 0.0827，Δ +21.0*† [+13.7,+28.3] Holm=0.0014
- Movies：TRIP Hit@10 top-k 0.0516 / 乐观 0.0516 / 悲观 0.0516（top-k 与乐观不一致的用户 0.0000%）；WindowPop 乐观 0.0495 / 悲观 0.0479（选窗 [7, 7, 7]）；悲观规则 TRIP − WP +3.7*† [+1.8,+5.6] Holm=0.0014；完整事件流 TRIP 0.0588 vs WP 0.0554，Δ +3.4*† [+2.1,+4.7] Holm=0.0014

## 预注册解读规则
- 规则 3：TRIP-text 对 WP 与 bb 在 4 个盲验证类目都 Holm 显著为正：True；TRIP − TRIP-text 显著为正的盲验证类目：['Pet Supplies'] → 推荐范围不收窄
- 规则 4：VG、Movies 对 WindowPop 的判定（原本都 Holm 显著）在悲观并列 / 完整事件流下是否仍显著：{'VG': (True, True), 'Movies': (True, True)}
