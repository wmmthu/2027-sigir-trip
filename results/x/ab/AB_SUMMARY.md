# 阶段 AB-3 / AB-4（扩大网格；Δ×1e-3；* = 未校正 95% 区间不含 0）

## AB-3 TRIP − 纯文本+校准+pop
- CDs \& Vinyl 种子 1（回归 0.0）：≥365d TRIP 0.0467 纯文本 0.0545 Δ -7.8* [-11.7,-3.9]；全体 Δ -5.3* [-7.5,-3.0]
- CDs \& Vinyl 种子 2（回归 0.0）：≥365d TRIP 0.0475 纯文本 0.0554 Δ -7.8* [-11.9,-3.8]；全体 Δ -3.2* [-5.3,-1.0]
- CDs \& Vinyl 种子 3（回归 0.0）：≥365d TRIP 0.0456 纯文本 0.0540 Δ -8.4* [-12.3,-4.6]；全体 Δ -9.5* [-11.7,-7.3]
- Video Games 种子 1（回归 0.0）：≥365d TRIP 0.0869 纯文本 0.0869 Δ +0.0 [-5.0,+5.0]；全体 Δ +9.0* [+6.2,+12.0]
- Video Games 种子 2（回归 0.0）：≥365d TRIP 0.0895 纯文本 0.0895 Δ +0.0 [-5.3,+5.1]；全体 Δ -4.5* [-7.3,-1.7]
- Video Games 种子 3（回归 0.0）：≥365d TRIP 0.0836 纯文本 0.0861 Δ -2.5 [-7.6,+2.2]；全体 Δ +4.1* [+1.2,+7.0]
- Movies \& TV 种子 1（回归 0.0）：≥365d TRIP 0.0516 纯文本 0.0534 Δ -1.8 [-4.4,+0.8]；全体 Δ +2.9* [+1.5,+4.3]
- Movies \& TV 种子 2（回归 0.0）：≥365d TRIP 0.0508 纯文本 0.0535 Δ -2.7* [-4.6,-0.8]；全体 Δ -1.2 [-2.5,+0.0]
- Movies \& TV 种子 3（回归 0.0）：≥365d TRIP 0.0499 纯文本 0.0536 Δ -3.7* [-5.9,-1.5]；全体 Δ +0.6 [-0.7,+1.9]

## AB-4 7 天刷新的衰减热门
- VG: DecayPop7 0.0791（h=7）vs WindowPop-short 0.0690（L=7）；DecayPop30 0.0592；Δ +10.1* [+4.8,+15.7] Holm=0.0014；（描述）TRIP-short − DecayPop7 +7.9* [+0.6,+15.4]
- CDs: DecayPop7 0.0345（h=7）vs WindowPop-short 0.0302（L=7）；DecayPop30 0.0256；Δ +4.3* [+1.8,+6.9] Holm=0.0014；（描述）TRIP-short − DecayPop7 +12.2* [+8.0,+16.2]
- Movies: DecayPop7 0.0493（h=7）vs WindowPop-short 0.0495（L=7）；DecayPop30 0.0417；Δ -0.1 [-1.9,+1.6] Holm=1.0000；（描述）TRIP-short − DecayPop7 +2.2* [+0.1,+4.4]
- Kindle: DecayPop7 0.0122（h=7）vs WindowPop-short 0.0115（L=7）；DecayPop30 0.0107；Δ +0.7 [-1.2,+2.6] Holm=1.0000；（描述）TRIP-short − DecayPop7 +12.8* [+9.5,+16.3]
- Grocery: DecayPop7 0.0056（h=7）vs WindowPop-short 0.0056（L=7）；DecayPop30 0.0038；Δ +0.0 [-1.1,+1.1] Holm=1.0000；（描述）TRIP-short − DecayPop7 +15.0* [+11.5,+18.7]
- Toys: DecayPop7 0.0036（h=7）vs WindowPop-short 0.0030（L=7）；DecayPop30 0.0041；Δ +0.6 [-0.3,+1.4] Holm=0.9800；（描述）TRIP-short − DecayPop7 +2.5* [+0.8,+4.1]
- Sports: DecayPop7 0.0023（h=14）vs WindowPop-short 0.0024（L=14）；DecayPop30 0.0026；Δ -0.0 [-0.5,+0.4] Holm=1.0000；（描述）TRIP-short − DecayPop7 +8.6* [+7.1,+10.1]
- Movies \& TV: TRIP-short 0.0516 vs TRIP-decay7 0.0508（选 [2.0, 7]）；Δ +0.8 [-1.0,+2.7]
- Toys \& Games: TRIP-short 0.0060 vs TRIP-decay7 0.0075（选 [1.25, 14]）；Δ -1.4* [-2.5,-0.4]
- 回归：Toys TRIP-decay 默认块长 vs 阶段 X tripdec1 逐用户差异 0.0

## 预注册解读规则
- 规则 1（AB-3）：CDs 上种子 2、3 中同向显著（TRIP − 纯文本 < 0）的种子：[2, 3] → CDs 优势在其他种子上复现
- 规则 3（AB-4）：DecayPop7 显著优于 WindowPop-short 的类目（未校正）：['VG', 'CDs'] → 同等刷新下衰减热门有优势
