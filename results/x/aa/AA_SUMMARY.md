# 阶段 AA 汇总（扩大网格 {7,14,30,60,90,180}；报告半边 ≥365d Hit@10；Δ×1e-3；* = 未校正区间不含 0；† = 族内 Holm 显著）

## VG（n=3566；回归差异 {'knn1s': 0.0, 'dn1s': 0.0, 'textcal1s': 0.0, 'unical1s': 0.0, 'nocalib1s': 0.0}）
  Hit@10: trip 0.0869 | knn 0.0782 | dn 0.0735 | textcal 0.0869 | unical 0.0704 | nocalib 0.0738 | idpop 0.0676 | nopop 0.0241 | perbucket 0.0869 | static 0.0216 | windowpop 0.0690 | decaypop 0.0592 | tripdec 0.0718 | bb 0.0093
  选择: trip [2.0, 7, {'short': 0.25, '30-90d': 0.5, '90-180d': 0.5, '180-365d': 0.5, '>365d': 0.5}] | knn [1.0, 7, {'short': 0.25, '30-90d': 0.5, '90-180d': 0.5, '180-365d': 0.5, '>365d': 0.5}] | dn [1.0, 7, {'short': 0.0, '30-90d': 0.5, '90-180d': 0.5, '180-365d': 0.5, '>365d': 0.5}] | textcal [2.0, 7, {'short': 0.25, '30-90d': 0.5, '90-180d': 0.5, '180-365d': 0.5, '>365d': 0.5}] | unical [2.0, 7, {'short': 0.0, '30-90d': 16.0, '90-180d': 16.0, '180-365d': 16.0, '>365d': 16.0}] | nocalib [1.0, 7, {'short': 0.25, '30-90d': 1.0, '90-180d': 1.0, '180-365d': 1.0, '>365d': 1.0}] | idpop [1.0, 7, {'short': 0.0, '30-90d': 16.0, '90-180d': 16.0, '180-365d': 16.0, '>365d': 16.0}] | windowpop 7 | decaypop 7
  AA1-knn trip-knn: +8.7* [+2.0,+15.4] p=0.0132 Holm=0.0528 Holm14=0.1188
  AA1-dn trip-dn: +13.5*† [+7.3,+19.9] p=0.0002 Holm=0.0014 Holm14=0.0028
  AA1-textcal trip-textcal: +0.0 [-5.0,+5.0] p=1.0000 Holm=1.0000
  AA1-unical trip-unical: +16.5*† [+9.5,+23.8] p=0.0002 Holm=0.0014
  AA2 trip-idpop: +19.3*† [+12.3,+26.6] p=0.0002 Holm=0.0070
  AA2 trip-nocalib: +13.2*† [+7.0,+19.6] p=0.0002 Holm=0.0070
  AA2 trip-nopop: +62.8*† [+53.0,+72.6] p=0.0002 Holm=0.0070
  AA2 trip-static: +65.3*† [+55.2,+75.4] p=0.0002 Holm=0.0070
  AA2 trip-perbucket: +0.0 [+0.0,+0.0] p=1.0000 Holm=1.0000
  F2 trip-tripdec: +15.1*† [+6.4,+23.6] p=0.0008 Holm=0.0096
  F2 decaypop-windowpop: -9.8* [-17.7,-2.0] p=0.0164 Holm=0.1476
  F2 trip-decaypop: +27.8*† [+19.1,+36.7] p=0.0002 Holm=0.0042
  全体用户: trip 0.0957 | bb 0.0320 | windowpop 0.0586 | idpop 0.0687 | knn 0.0826 | textcal 0.0867 ; TRIP−: bb +63.7* [+58.7,+68.6] | windowpop +37.1* [+33.6,+40.9] | idpop +27.0* [+22.8,+31.0] | knn +13.1* [+9.4,+16.8] | textcal +9.0* [+6.2,+12.0]

## CDs（n=7151；回归差异 {'knn1s': 0.0, 'dn1s': 0.0, 'textcal1s': 0.0, 'unical1s': 0.0, 'nocalib1s': 0.0}）
  Hit@10: trip 0.0467 | knn 0.0359 | dn 0.0319 | textcal 0.0545 | unical 0.0322 | nocalib 0.0327 | idpop 0.0312 | nopop 0.0210 | perbucket 0.0467 | static 0.0210 | windowpop 0.0302 | decaypop 0.0256 | tripdec 0.0410 | bb 0.0078
  选择: trip [2.0, 7, {'short': 0.25, '30-90d': 0.5, '90-180d': 0.5, '180-365d': 0.5, '>365d': 0.5}] | knn [1.0, 7, {'short': 0.0, '30-90d': 0.25, '90-180d': 0.25, '180-365d': 0.25, '>365d': 0.25}] | dn [1.0, 7, {'short': 0.0, '30-90d': 0.25, '90-180d': 0.25, '180-365d': 0.25, '>365d': 0.25}] | textcal [2.0, 7, {'short': 0.25, '30-90d': 0.25, '90-180d': 0.25, '180-365d': 0.25, '>365d': 0.25}] | unical [1.0, 7, {'short': 0.0, '30-90d': 4.0, '90-180d': 4.0, '180-365d': 4.0, '>365d': 4.0}] | nocalib [1.0, 7, {'short': 0.0, '30-90d': 0.25, '90-180d': 0.25, '180-365d': 0.25, '>365d': 0.25}] | idpop [1.0, 7, {'short': 0.0, '30-90d': 8.0, '90-180d': 8.0, '180-365d': 8.0, '>365d': 8.0}] | windowpop 7 | decaypop 14
  AA1-knn trip-knn: +10.8*† [+6.9,+14.7] p=0.0002 Holm=0.0014 Holm14=0.0028
  AA1-dn trip-dn: +14.8*† [+11.3,+18.3] p=0.0002 Holm=0.0014 Holm14=0.0028
  AA1-textcal trip-textcal: -7.8*† [-11.7,-3.9] p=0.0008 Holm=0.0056
  AA1-unical trip-unical: +14.5*† [+10.8,+18.2] p=0.0002 Holm=0.0014
  AA2 trip-idpop: +15.5*† [+11.7,+19.2] p=0.0002 Holm=0.0070
  AA2 trip-nocalib: +14.0*† [+10.5,+17.5] p=0.0002 Holm=0.0070
  AA2 trip-nopop: +25.7*† [+20.7,+30.9] p=0.0002 Holm=0.0070
  AA2 trip-static: +25.7*† [+20.7,+30.9] p=0.0002 Holm=0.0070
  AA2 trip-perbucket: +0.0 [+0.0,+0.0] p=1.0000 Holm=1.0000
  F2 trip-tripdec: +5.7* [+1.3,+10.2] p=0.0120 Holm=0.1320
  F2 decaypop-windowpop: -4.6* [-8.5,-0.8] p=0.0192 Holm=0.1536
  F2 trip-decaypop: +21.1*† [+16.2,+26.0] p=0.0002 Holm=0.0042
  全体用户: trip 0.0557 | bb 0.0488 | windowpop 0.0237 | idpop 0.0584 | knn 0.0420 | textcal 0.0611 ; TRIP−: bb +6.9* [+4.2,+9.8] | windowpop +32.1* [+29.7,+34.4] | idpop -2.7* [-5.1,-0.1] | knn +13.8* [+11.2,+16.4] | textcal -5.3* [-7.5,-3.0]

## Movies（n=16945；回归差异 {'knn1s': 0.0, 'dn1s': 0.0, 'textcal1s': 0.0, 'unical1s': 0.0, 'nocalib1s': 0.0}）
  Hit@10: trip 0.0516 | knn 0.0509 | dn 0.0497 | textcal 0.0534 | unical 0.0496 | nocalib 0.0502 | idpop 0.0492 | nopop 0.0142 | perbucket 0.0516 | static 0.0142 | windowpop 0.0495 | decaypop 0.0417 | tripdec 0.0447 | bb 0.0114
  选择: trip [2.0, 7, {'short': 0.25, '30-90d': 1.0, '90-180d': 1.0, '180-365d': 1.0, '>365d': 1.0}] | knn [1.0, 7, {'short': 0.25, '30-90d': 1.0, '90-180d': 1.0, '180-365d': 1.0, '>365d': 1.0}] | dn [1.0, 7, {'short': 0.0, '30-90d': 16.0, '90-180d': 16.0, '180-365d': 16.0, '>365d': 16.0}] | textcal [2.0, 7, {'short': 0.25, '30-90d': 0.5, '90-180d': 0.5, '180-365d': 0.5, '>365d': 0.5}] | unical [0.75, 7, {'short': 0.0, '30-90d': 16.0, '90-180d': 16.0, '180-365d': 16.0, '>365d': 16.0}] | nocalib [1.0, 7, {'short': 0.0, '30-90d': 16.0, '90-180d': 16.0, '180-365d': 16.0, '>365d': 16.0}] | idpop [1.0, 7, {'short': 0.0, '30-90d': 16.0, '90-180d': 16.0, '180-365d': 16.0, '>365d': 16.0}] | windowpop 7 | decaypop 7
  AA1-knn trip-knn: +0.7 [-1.4,+2.8] p=0.5128 Holm=1.0000 Holm14=1.0000
  AA1-dn trip-dn: +1.9 [+0.0,+3.8] p=0.0576 Holm=0.2304 Holm14=0.4032
  AA1-textcal trip-textcal: -1.8 [-4.4,+0.8] p=0.1628 Holm=0.7780
  AA1-unical trip-unical: +2.0* [+0.1,+3.9] p=0.0380 Holm=0.1900
  AA2 trip-idpop: +2.4* [+0.5,+4.4] p=0.0152 Holm=0.2888
  AA2 trip-nocalib: +1.4 [-0.5,+3.4] p=0.1504 Holm=1.0000
  AA2 trip-nopop: +37.4*† [+33.6,+41.1] p=0.0002 Holm=0.0070
  AA2 trip-static: +37.4*† [+33.6,+41.1] p=0.0002 Holm=0.0070
  AA2 trip-perbucket: +0.0 [+0.0,+0.0] p=1.0000 Holm=1.0000
  F2 trip-tripdec: +6.8*† [+4.1,+9.7] p=0.0002 Holm=0.0042
  F2 decaypop-windowpop: -7.7*† [-10.4,-5.1] p=0.0002 Holm=0.0042
  F2 trip-decaypop: +9.9*† [+7.1,+12.7] p=0.0002 Holm=0.0042
  全体用户: trip 0.1277 | bb 0.1084 | windowpop 0.0601 | idpop 0.1313 | knn 0.0967 | textcal 0.1248 ; TRIP−: bb +19.3* [+17.3,+21.3] | windowpop +67.6* [+65.7,+69.6] | idpop -3.6* [-5.1,-2.0] | knn +31.0* [+29.2,+32.8] | textcal +2.9* [+1.5,+4.3]

## Kindle（n=8861；回归差异 {'knn1s': 0.0, 'dn1s': 0.0, 'textcal1s': 0.0, 'unical1s': 0.0, 'nocalib1s': 0.0}）
  Hit@10: trip 0.0249 | knn 0.0153 | dn 0.0238 | textcal 0.0275 | unical 0.0248 | nocalib 0.0248 | idpop 0.0232 | nopop 0.0169 | perbucket 0.0249 | static 0.0183 | windowpop 0.0115 | decaypop 0.0107 | tripdec 0.0281 | bb 0.0155
  选择: trip [1.5, 7, {'short': 0.0, '30-90d': 0.25, '90-180d': 0.25, '180-365d': 0.25, '>365d': 0.25}] | knn [1.0, 7, {'short': 0.0, '30-90d': 0.25, '90-180d': 0.25, '180-365d': 0.25, '>365d': 0.25}] | dn [1.0, 7, {'short': 0.0, '30-90d': 0.25, '90-180d': 0.25, '180-365d': 0.25, '>365d': 0.25}] | textcal [1.5, 7, {'short': 0.0, '30-90d': 0.25, '90-180d': 0.25, '180-365d': 0.25, '>365d': 0.25}] | unical [0.5, 7, {'short': 0.0, '30-90d': 0.25, '90-180d': 0.25, '180-365d': 0.25, '>365d': 0.25}] | nocalib [1.0, 7, {'short': 0.0, '30-90d': 0.25, '90-180d': 0.25, '180-365d': 0.25, '>365d': 0.25}] | idpop [1.0, 7, {'short': 0.0, '30-90d': 0.25, '90-180d': 0.25, '180-365d': 0.25, '>365d': 0.25}] | windowpop 7 | decaypop 60
  AA1-knn trip-knn: +9.6*† [+6.4,+12.9] p=0.0002 Holm=0.0014 Holm14=0.0028
  AA1-dn trip-dn: +1.1 [-1.6,+3.9] p=0.4508 Holm=0.9016 Holm14=1.0000
  AA1-textcal trip-textcal: -2.6 [-6.0,+0.9] p=0.1556 Holm=0.7780
  AA1-unical trip-unical: +0.1 [-3.0,+3.3] p=0.9656 Holm=1.0000
  AA2 trip-idpop: +1.7 [-1.5,+4.9] p=0.3212 Holm=1.0000
  AA2 trip-nocalib: +0.1 [-1.6,+1.8] p=0.9616 Holm=1.0000
  AA2 trip-nopop: +8.0*† [+4.3,+11.7] p=0.0002 Holm=0.0070
  AA2 trip-static: +6.7*† [+2.9,+10.4] p=0.0008 Holm=0.0176
  AA2 trip-perbucket: +0.0 [+0.0,+0.0] p=1.0000 Holm=1.0000
  F2 trip-tripdec: -3.2 [-6.9,+0.5] p=0.1012 Holm=0.6072
  F2 decaypop-windowpop: -0.8 [-3.7,+2.1] p=0.6372 Holm=1.0000
  F2 trip-decaypop: +14.2*† [+10.4,+18.1] p=0.0002 Holm=0.0042
  全体用户: trip 0.0518 | bb 0.0387 | windowpop 0.0139 | idpop 0.0459 | knn 0.0348 | textcal 0.0664 ; TRIP−: bb +13.1* [+11.1,+15.2] | windowpop +37.9* [+35.9,+40.0] | idpop +5.9* [+4.1,+7.7] | knn +17.1* [+15.0,+19.2] | textcal -14.6* [-17.0,-12.1]

## Grocery（n=7977；回归差异 {'knn1s': 0.0, 'dn1s': 0.0, 'textcal1s': 0.0, 'unical1s': 0.0, 'nocalib1s': 0.0}）
  Hit@10: trip 0.0207 | knn 0.0191 | dn 0.0174 | textcal 0.0223 | unical 0.0182 | nocalib 0.0198 | idpop 0.0162 | nopop 0.0192 | perbucket 0.0201 | static 0.0192 | windowpop 0.0056 | decaypop 0.0038 | tripdec 0.0203 | bb 0.0162
  选择: trip [1.25, 90, {'short': 0.0, '30-90d': 0.25, '90-180d': 0.25, '180-365d': 0.25, '>365d': 0.25}] | knn [1.0, 90, {'short': 0.25, '30-90d': 0.25, '90-180d': 0.25, '180-365d': 0.25, '>365d': 0.25}] | dn [1.0, 90, {'short': 0.0, '30-90d': 0.0, '90-180d': 0.0, '180-365d': 0.0, '>365d': 0.0}] | textcal [1.0, 90, {'short': 0.25, '30-90d': 0.25, '90-180d': 0.25, '180-365d': 0.25, '>365d': 0.25}] | unical [1.0, 180, {'short': 0.0, '30-90d': 0.25, '90-180d': 0.25, '180-365d': 0.25, '>365d': 0.25}] | nocalib [1.0, 90, {'short': 0.0, '30-90d': 0.25, '90-180d': 0.25, '180-365d': 0.25, '>365d': 0.25}] | idpop [1.0, 90, {'short': 0.0, '30-90d': 0.0, '90-180d': 0.0, '180-365d': 0.0, '>365d': 0.0}] | windowpop 7 | decaypop 7
  AA1-knn trip-knn: +1.6 [-2.0,+5.3] p=0.4024 Holm=1.0000 Holm14=1.0000
  AA1-dn trip-dn: +3.3* [+0.5,+6.0] p=0.0236 Holm=0.1180 Holm14=0.1888
  AA1-textcal trip-textcal: -1.6 [-4.9,+1.6] p=0.3544 Holm=1.0000
  AA1-unical trip-unical: +2.5 [-0.1,+5.0] p=0.0612 Holm=0.2448
  AA2 trip-idpop: +4.5* [+1.6,+7.3] p=0.0024 Holm=0.0504
  AA2 trip-nocalib: +0.9 [-0.3,+2.0] p=0.1464 Holm=1.0000
  AA2 trip-nopop: +1.5 [-0.8,+3.8] p=0.2204 Holm=1.0000
  AA2 trip-static: +1.5 [-0.8,+3.8] p=0.2204 Holm=1.0000
  AA2 trip-perbucket: +0.6 [-0.4,+1.8] p=0.2960 Holm=1.0000
  F2 trip-tripdec: +0.4 [-0.8,+1.5] p=0.5876 Holm=1.0000
  F2 decaypop-windowpop: -1.9* [-3.4,-0.5] p=0.0140 Holm=0.1400
  F2 trip-decaypop: +16.9*† [+13.7,+20.4] p=0.0002 Holm=0.0042
  全体用户: trip 0.0948 | bb 0.0835 | windowpop 0.0137 | idpop 0.0835 | knn 0.0658 | textcal 0.1043 ; TRIP−: bb +11.3* [+9.6,+13.1] | windowpop +81.1* [+78.3,+84.0] | idpop +11.3* [+9.6,+13.1] | knn +29.1* [+26.5,+31.7] | textcal -9.5* [-11.5,-7.5]

## Toys（n=11770；回归差异 {'knn1s': 0.0, 'dn1s': 0.0, 'textcal1s': 0.0, 'unical1s': 0.0, 'nocalib1s': 0.0}）
  Hit@10: trip 0.0060 | knn 0.0055 | dn 0.0066 | textcal 0.0077 | unical 0.0071 | nocalib 0.0068 | idpop 0.0067 | nopop 0.0062 | perbucket 0.0060 | static 0.0066 | windowpop 0.0030 | decaypop 0.0041 | tripdec 0.0087 | bb 0.0041
  选择: trip [1.25, 14, {'short': 0.0, '30-90d': 0.25, '90-180d': 0.25, '180-365d': 0.25, '>365d': 0.25}] | knn [1.0, 60, {'short': 0.25, '30-90d': 0.25, '90-180d': 0.25, '180-365d': 0.25, '>365d': 0.25}] | dn [1.0, 60, {'short': 0.0, '30-90d': 0.25, '90-180d': 0.25, '180-365d': 0.25, '>365d': 0.25}] | textcal [1.5, 60, {'short': 0.25, '30-90d': 0.5, '90-180d': 0.5, '180-365d': 0.5, '>365d': 0.5}] | unical [1.0, 60, {'short': 0.0, '30-90d': 0.25, '90-180d': 0.25, '180-365d': 0.25, '>365d': 0.25}] | nocalib [1.0, 60, {'short': 0.0, '30-90d': 0.5, '90-180d': 0.5, '180-365d': 0.5, '>365d': 0.5}] | idpop [1.0, 30, {'short': 0.0, '30-90d': 0.25, '90-180d': 0.25, '180-365d': 0.25, '>365d': 0.25}] | windowpop 7 | decaypop 14
  AA1-knn trip-knn: +0.5 [-1.3,+2.3] p=0.6140 Holm=1.0000 Holm14=1.0000
  AA1-dn trip-dn: -0.6 [-2.1,+0.9] p=0.4716 Holm=0.9016 Holm14=1.0000
  AA1-textcal trip-textcal: -1.7 [-3.5,+0.1] p=0.0716 Holm=0.4296
  AA1-unical trip-unical: -1.0 [-2.6,+0.6] p=0.2456 Holm=0.7368
  AA2 trip-idpop: -0.7 [-2.5,+1.1] p=0.4656 Holm=1.0000
  AA2 trip-nocalib: -0.8 [-2.3,+0.7] p=0.3352 Holm=1.0000
  AA2 trip-nopop: -0.2 [-1.7,+1.3] p=0.8776 Holm=1.0000
  AA2 trip-static: -0.6 [-2.1,+0.8] p=0.4624 Holm=1.0000
  AA2 trip-perbucket: +0.0 [+0.0,+0.0] p=1.0000 Holm=1.0000
  F2 trip-tripdec: -2.6*† [-4.2,-1.2] p=0.0004 Holm=0.0052
  F2 decaypop-windowpop: +1.1 [-0.3,+2.5] p=0.1104 Holm=0.6072
  F2 trip-decaypop: +2.0* [+0.3,+3.7] p=0.0252 Holm=0.1764
  全体用户: trip 0.0486 | bb 0.0362 | windowpop 0.0052 | idpop 0.0375 | knn 0.0289 | textcal 0.0500 ; TRIP−: bb +12.4* [+11.2,+13.7] | windowpop +43.4* [+41.7,+45.1] | idpop +11.1* [+9.8,+12.4] | knn +19.8* [+18.0,+21.5] | textcal -1.3 [-2.8,+0.2]

## Sports（n=21300；回归差异 {'knn1s': 0.0, 'dn1s': 0.0, 'textcal1s': 0.0, 'unical1s': 0.0, 'nocalib1s': 0.0}）
  Hit@10: trip 0.0109 | knn 0.0087 | dn 0.0103 | textcal 0.0105 | unical 0.0111 | nocalib 0.0107 | idpop 0.0112 | nopop 0.0076 | perbucket 0.0109 | static 0.0073 | windowpop 0.0024 | decaypop 0.0026 | tripdec 0.0107 | bb 0.0085
  选择: trip [0.5, 30, {'short': 0.0, '30-90d': 0.25, '90-180d': 0.25, '180-365d': 0.25, '>365d': 0.25}] | knn [1.0, 30, {'short': 0.25, '30-90d': 0.25, '90-180d': 0.25, '180-365d': 0.25, '>365d': 0.25}] | dn [1.0, 30, {'short': 0.0, '30-90d': 0.25, '90-180d': 0.25, '180-365d': 0.25, '>365d': 0.25}] | textcal [1.0, 30, {'short': 0.25, '30-90d': 0.25, '90-180d': 0.25, '180-365d': 0.25, '>365d': 0.25}] | unical [2.0, 60, {'short': 0.0, '30-90d': 0.25, '90-180d': 0.25, '180-365d': 0.25, '>365d': 0.25}] | nocalib [1.0, 30, {'short': 0.0, '30-90d': 0.25, '90-180d': 0.25, '180-365d': 0.25, '>365d': 0.25}] | idpop [1.0, 30, {'short': 0.0, '30-90d': 0.25, '90-180d': 0.25, '180-365d': 0.25, '>365d': 0.25}] | windowpop 14 | decaypop 14
  AA1-knn trip-knn: +2.2*† [+0.6,+3.9] p=0.0092 Holm=0.0460 Holm14=0.0920
  AA1-dn trip-dn: +0.7 [-0.6,+1.9] p=0.2908 Holm=0.8724 Holm14=1.0000
  AA1-textcal trip-textcal: +0.5 [-1.0,+2.0] p=0.5552 Holm=1.0000
  AA1-unical trip-unical: -0.1 [-1.3,+1.1] p=0.8476 Holm=1.0000
  AA2 trip-idpop: -0.2 [-1.5,+1.1] p=0.7468 Holm=1.0000
  AA2 trip-nocalib: +0.2* [+0.0,+0.5] p=0.0140 Holm=0.2800
  AA2 trip-nopop: +3.4*† [+2.3,+4.6] p=0.0002 Holm=0.0070
  AA2 trip-static: +3.6*† [+2.5,+4.8] p=0.0002 Holm=0.0070
  AA2 trip-perbucket: +0.0 [+0.0,+0.0] p=1.0000 Holm=1.0000
  F2 trip-tripdec: +0.3 [-0.4,+0.9] p=0.4288 Holm=1.0000
  F2 decaypop-windowpop: +0.2 [-0.3,+0.8] p=0.4668 Holm=1.0000
  F2 trip-decaypop: +8.3*† [+6.9,+9.9] p=0.0002 Holm=0.0042
  全体用户: trip 0.0681 | bb 0.0647 | windowpop 0.0062 | idpop 0.0663 | knn 0.0444 | textcal 0.0673 ; TRIP−: bb +3.4* [+2.6,+4.2] | windowpop +61.9* [+60.4,+63.4] | idpop +1.8* [+1.0,+2.6] | knn +23.7* [+22.4,+25.0] | textcal +0.8 [-0.2,+1.8]

## AA-3 稳健性（扩大网格）
- Movies seed1（n=16945，L=7，WP L=7，回归 0.0）：TRIP 0.0516 bb 0.0114 WP 0.0495；Δbb +40.2* [+36.6,+43.8]；ΔWP +2.1* [+0.2,+4.1]
- Movies seed2（n=16945，L=7，WP L=7，回归 0.0）：TRIP 0.0508 bb 0.0127 WP 0.0495；Δbb +38.1* [+34.4,+41.8]；ΔWP +1.4 [-0.2,+2.9]
- Movies seed3（n=16945，L=7，WP L=7，回归 0.0）：TRIP 0.0499 bb 0.0113 WP 0.0495；Δbb +38.6* [+35.1,+42.3]；ΔWP +0.5 [-0.2,+1.2]
- Movies cut0.6（n=18416，L=7，WP L=7，回归 0.0）：TRIP 0.0552 bb 0.0099 WP 0.0515；Δbb +45.2* [+41.6,+49.0]；ΔWP +3.6* [+1.6,+5.8]
- Movies cut0.8（n=14596，L=7，WP L=7，回归 0.0）：TRIP 0.0480 bb 0.0127 WP 0.0464；Δbb +35.2* [+31.2,+39.1]；ΔWP +1.6* [+0.6,+2.5]
- Toys seed1（n=11770，L=14，WP L=7，回归 0.0）：TRIP 0.0060 bb 0.0041 WP 0.0030；Δbb +2.0* [+0.3,+3.6]；ΔWP +3.1* [+1.4,+4.7]
- Toys seed2（n=11770，L=60，WP L=7，回归 0.0）：TRIP 0.0075 bb 0.0051 WP 0.0030；Δbb +2.4* [+0.8,+4.0]；ΔWP +4.5* [+2.7,+6.4]
- Toys seed3（n=11770，L=7，WP L=7，回归 0.0）：TRIP 0.0075 bb 0.0043 WP 0.0030；Δbb +3.1* [+1.4,+4.9]；ΔWP +4.5* [+2.9,+6.1]
- Toys cut0.6（n=12941，L=14，WP L=7，回归 0.0）：TRIP 0.0071 bb 0.0043 WP 0.0031；Δbb +2.9* [+1.3,+4.5]；ΔWP +4.0* [+2.5,+5.6]
- Toys cut0.8（n=10325，L=60，WP L=7，回归 0.0）：TRIP 0.0089 bb 0.0051 WP 0.0035；Δbb +3.8* [+2.0,+5.5]；ΔWP +5.4* [+3.3,+7.6]

## 预注册解读规则
- 规则 1：任一基线 ≥2 类目 Holm 显著优于 TRIP-short → 摘要点名并改定位：未触发；Holm 显著优于 TRIP-short 的类目：{'knn': [], 'dn': [], 'textcal': ['CDs'], 'unical': []}
- 无显著差异（未校正区间含 0）的类目：{'knn': ['Movies', 'Grocery', 'Toys'], 'dn': ['Movies', 'Kindle', 'Toys', 'Sports'], 'textcal': ['VG', 'Movies', 'Kindle', 'Grocery', 'Toys', 'Sports'], 'unical': ['Kindle', 'Grocery', 'Toys', 'Sports']}；纯文本+校准点估计 ≥ TRIP-short：['VG', 'CDs', 'Movies', 'Kindle', 'Grocery', 'Toys']
- 规则 2（消融，Holm 35）：{'idpop': {'nominal': ['VG', 'CDs', 'Movies', 'Grocery'], 'holm': ['VG', 'CDs'], 'neg': []}, 'nocalib': {'nominal': ['VG', 'CDs', 'Sports'], 'holm': ['VG', 'CDs'], 'neg': []}, 'nopop': {'nominal': ['VG', 'CDs', 'Movies', 'Kindle', 'Sports'], 'holm': ['VG', 'CDs', 'Movies', 'Kindle', 'Sports'], 'neg': []}, 'static': {'nominal': ['VG', 'CDs', 'Movies', 'Kindle', 'Sports'], 'holm': ['VG', 'CDs', 'Movies', 'Kindle', 'Sports'], 'neg': []}, 'perbucket': {'nominal': [], 'holm': [], 'neg': []}}
- 规则 3：Movies/Toys 对 WindowPop-short 显著的配置数 {'Movies': 3, 'Toys': 5} → {'Movies': '3/5 显著', 'Toys': '5/5 显著'}
