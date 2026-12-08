# 阶段 V 汇总（超参全部在 val 半边选；报告半边 ≥365d Hit@10；Δ ×1e-3）

## VG: TRIP 0.0693（选 W=30, s=2）| ID bb 0.0093 | WindowPop 0.0578（W=30） | Δbb +60.0 [+50.8,+69.0] Holm p 0.003 | ΔWP +11.5 [+5.9,+17.4] Holm p 0.003
  消融(TRIP−变体): no text +12.1*, no calibration +3.9, no popularity +45.1*, static popularity +45.7*, one weight +0.0, + gated prior -6.2*
  稳健性 Δbb/ΔWP: seed1 +60.0*/+11.5*, seed2 +61.4*/+13.5*, seed3 +60.0*/+12.1*, cut0.6 +59.3*/+11.0*, cut0.8 +59.5*/+10.3*
## CDs: TRIP 0.0408（选 W=30, s=1.5）| ID bb 0.0078 | WindowPop 0.0268（W=30） | Δbb +33.0 [+28.0,+38.2] Holm p 0.003 | ΔWP +14.0 [+9.9,+18.2] Holm p 0.003
  消融(TRIP−变体): no text +14.1*, no calibration +11.2*, no popularity +19.9*, static popularity +18.5*, one weight +0.0, + gated prior -1.4
  稳健性 Δbb/ΔWP: seed1 +33.0*/+14.0*, seed2 +32.9*/+12.3*, seed3 +32.7*/+13.6*, cut0.6 +32.6*/+10.0*, cut0.8 +29.6*/+17.1*
## Movies: TRIP 0.0412（选 W=30, s=2）| ID bb 0.0114 | WindowPop 0.0389（W=30） | Δbb +29.8 [+26.4,+33.2] Holm p 0.003 | ΔWP +2.2 [+0.5,+4.0] Holm p 0.022
  消融(TRIP−变体): no text +4.1*, no calibration +2.5*, no popularity +27.0*, static popularity +27.0*, one weight -1.1, + gated prior -1.4
  稳健性 Δbb/ΔWP: seed1 +29.8*/+2.2*, seed2 +26.9*/+0.6, seed3 +29.2*/+1.6, cut0.6 +33.6*/+6.4*, cut0.8 +21.2*/-1.3*
## Kindle: TRIP 0.0260（选 W=30, s=1.25）| ID bb 0.0155 | WindowPop 0.0085（W=30） | Δbb +10.5 [+7.1,+14.1] Holm p 0.003 | ΔWP +17.5 [+14.0,+21.1] Holm p 0.003
  消融(TRIP−变体): no text +0.1, no calibration -0.5, no popularity +9.0*, static popularity +7.0*, one weight +0.0, + gated prior +0.0
  稳健性 Δbb/ΔWP: seed1 +10.5*/+17.5*, seed2 +11.1*/+18.3*, seed3 +11.8*/+18.8*, cut0.6 +9.3*/+14.7*, cut0.8 +12.5*/+23.9*
## Grocery: TRIP 0.0201（选 W=90, s=1）| ID bb 0.0162 | WindowPop 0.0038（W=30） | Δbb +3.9 [+1.1,+6.6] Holm p 0.022 | ΔWP +16.3 [+13.0,+19.8] Holm p 0.003
  消融(TRIP−变体): no text +4.4*, no calibration +0.3, no popularity +0.9, static popularity +2.9*, one weight -0.6, + gated prior +1.5*
  稳健性 Δbb/ΔWP: seed1 +3.9*/+16.3*, seed2 +2.9/+15.9*, seed3 +1.6/+15.2*, cut0.6 +5.1*/+15.9*, cut0.8 +2.5/+16.5*
## Toys: TRIP 0.0082（选 W=60, s=1.25）| ID bb 0.0041 | WindowPop 0.0041（W=30） | Δbb +4.1 [+2.5,+5.7] Holm p 0.003 | ΔWP +4.1 [+2.1,+5.9] Holm p 0.003
  消融(TRIP−变体): no text +1.4, no calibration +1.4*, no popularity +2.0*, static popularity +1.5*, one weight +0.0, + gated prior +0.2
  稳健性 Δbb/ΔWP: seed1 +4.1*/+4.1*, seed2 +2.4*/+3.4*, seed3 +3.8*/+4.1*, cut0.6 +4.3*/+5.2*, cut0.8 +2.3*/+3.0*
## Sports: TRIP 0.0109（选 W=30, s=0.5）| ID bb 0.0085 | WindowPop 0.0023（W=30） | Δbb +2.4 [+1.0,+3.9] Holm p 0.003 | ΔWP +8.6 [+7.1,+10.1] Holm p 0.003
  消融(TRIP−变体): no text -0.2, no calibration +0.2*, no popularity +3.4*, static popularity +3.6*, one weight +0.0, + gated prior -0.4
  稳健性 Δbb/ΔWP: seed1 +2.4*/+8.6*, seed2 +4.8*/+9.4*, seed3 +4.0*/+8.5*, cut0.6 +4.4*/+8.2*, cut0.8 +3.3*/+10.2*
