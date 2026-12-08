# 阶段 AC-1

## (a) 完整族内的替代 p 值
- Z: TRIP − WindowPop (7)：判定改变的项 无
- Z: TRIP − ID bb (7)：判定改变的项 无
- 原网格主表 (14)：判定改变的项 无
- AA-1: TRIP − TextKNN (7)：判定改变的项 VG（登记 0.0528 ns / McNemar 0.0548 ns / B50k 0.0480 sig+）
- AA-2: 消融 (35)：判定改变的项 Grocery no text（登记 0.0504 ns / McNemar 0.0425 sig+ / B50k 0.0370 sig+）
- Y: Electronics (4)：判定改变的项 无
- 预注册规则 1：两种替代 p 值下都翻转的判定：[('AA-2: 消融 (35)', 'Grocery no text')]

## (b) 分间隔 TRIP-short − TRIP-text（Δ×1e-3；* = 未校正 95% 区间不含 0）
- Video Games 种子 1: short +19.3* | 30-90d +4.2 | 90-180d -2.1 | 180-365d +1.0 | >365d +0.0
- Video Games 种子 2: short -8.4* | 30-90d -11.8* | 90-180d +5.5 | 180-365d -1.0 | >365d +0.0
- Video Games 种子 3: short +7.9* | 30-90d +2.8 | 90-180d +2.1 | 180-365d +4.8 | >365d -2.5
- Movies \& TV 种子 1: short +8.1* | 30-90d -4.8* | 90-180d +1.3 | 180-365d +1.2 | >365d -1.8
- Movies \& TV 种子 2: short +0.0 | 30-90d -3.8* | 90-180d -0.8 | 180-365d -1.2 | >365d -2.7*
- Movies \& TV 种子 3: short +6.5* | 30-90d -3.1* | 90-180d -5.3* | 180-365d -4.0* | >365d -3.7*
- CDs \& Vinyl 种子 1: short -7.3* | 30-90d -7.5* | 90-180d +1.4 | 180-365d +3.6 | >365d -7.8*
- CDs \& Vinyl 种子 2: short -3.6* | 30-90d -3.9 | 90-180d +3.5 | 180-365d +2.3 | >365d -7.8*
- CDs \& Vinyl 种子 3: short -15.6* | 30-90d -4.3 | 90-180d +1.8 | 180-365d +0.8 | >365d -8.4*
- 预注册规则 2：<30 天桶 TRIP-short − TRIP-text 显著为正的种子数 {'video_games': 2, 'movies_tv': 2} → video_games 复现；movies_tv 复现
