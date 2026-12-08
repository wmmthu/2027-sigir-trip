#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 Y-D 汇总：读 results/x/y/diag/yd_numbers.json、yd_boot.npz（diag_yd.py 输出），按 PREREG 阶段 Y-D 的解读规则判定；
输出 YD_SUMMARY.md 与 paper/tab_yd.tex（宏 \\ZtabYD）。"""
import os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(os.path.dirname(HERE), 'results', 'x', 'y', 'diag')
R = json.load(open(os.path.join(D, 'yd_numbers.json'))); Bz = np.load(os.path.join(D, 'yd_boot.npz'))
cats = ['electronics', 'cell_phones', 'video_games', 'cds_vinyl']
f = lambda v, d=4: f"{v[0]:.{d}f} [{v[1]:.{d}f},{v[2]:.{d}f}]"
rows = [('新目标用户数 n', 'n_new', None), ('冷物品池大小', 'pool', None), ('随机基线 Hit@10（10/池）', 'rand_hit10', None), ('目标无文本比例', 'target_no_text', None),
        ('历史长度中位数', 'hist_len_med', None), ('D1 TRIP Hit@10', 'D1_trip_hit10', 4), ('D1 TRIP 前100', 'D1_trip_top100', 3), ('D1 TRIP 前1000', 'D1_trip_top1000', 3),
        ('D1 TRIP 名次中位数', 'D1_trip_rank_med', 0), ('D2 文本池内 Hit@10', 'D2_text_hit10', 4), ('D2 文本池内 Hit@100', 'D2_text_hit100', 3),
        ('D2 池内名次百分位中位数', 'D2_text_pct_med', 3), ('D3 cos≥0.9 冷物品数中位数', 'D3_dup_med', 1), ('D3 ≥1 个近重复比例', 'D3_dup_ge1', 3),
        ('D4 WindowPop 前100', 'D4_wp_top100', 3), ('D4 WindowPop 前1000', 'D4_wp_top1000', 3), ('D4 WindowPop 名次中位数', 'D4_wp_rank_med', 0),
        ('D5 cos(历史,新目标) 中位数', 'D5_cos_new_med', 3), ('D5 cos(历史,已见目标) 中位数', 'D5_cos_seen_med', 3)]
L = ['# 阶段 Y-D：Electronics 文本通路诊断（事后描述；报告半边 ≥365d、新物品目标用户）', '', '| 统计量 | Electronics | Cell Phones | Video Games | CDs & Vinyl |', '|---|---|---|---|---|']
for name, k, d in rows:
    L.append(f"| {name} | " + ' | '.join(f(R[c][k], d) if isinstance(R[c][k], list) else (f"{R[c][k]:,}" if isinstance(R[c][k], int) else f"{R[c][k]:.4f}") for c in cats) + ' |')
L.append('| D2 相对随机的倍数（Hit@10 / 10/池） | ' + ' | '.join(f"{R[c]['D2_text_hit10'][0] / R[c]['rand_hit10']:.1f}" for c in cats) + ' |')
def diff(k):
    d = Bz[f'electronics__{k}'] - Bz[f'cell_phones__{k}']
    return R['electronics'][k][0] - R['cell_phones'][k][0], np.percentile(d, 2.5), np.percentile(d, 97.5)
E_, C = R['electronics'], R['cell_phones']; rule = {}
r1 = E_['D2_text_hit10'][0] / C['D2_text_hit10'][0]; d1 = diff('D2_text_hit10')
rule['文本区分不出新目标'] = (r1 <= 0.5 and (d1[2] < 0 or d1[1] > 0), f"比值 {r1:.2f}，差 {d1[0]:+.4f} [{d1[1]:+.4f},{d1[2]:+.4f}]")
r2 = E_['pool'] / C['pool']; rule['冷物品池更大'] = (r2 >= 2, f"比值 {r2:.2f}")
m3 = (E_['D3_dup_med'][0] / C['D3_dup_med'][0] >= 2) if C['D3_dup_med'][0] > 0 else E_['D3_dup_med'][0] > 0; d3 = E_['D3_dup_ge1'][0] - C['D3_dup_ge1'][0]
rule['近重复更密'] = (m3 or d3 >= 0.1, f"中位数 {E_['D3_dup_med'][0]:.0f} vs {C['D3_dup_med'][0]:.0f}；≥1 比例差 {d3:+.3f}")
r4 = E_['D4_wp_top100'][0] / C['D4_wp_top100'][0]; rule['新目标在回流时不热门'] = (r4 <= 0.5, f"前100比例之比 {r4:.2f}")
d5 = diff('D5_cos_new_med'); rule['回流购买与历史更不相关'] = (d5[0] <= -0.05 and d5[2] < 0, f"差 {d5[0]:+.3f} [{d5[1]:+.3f},{d5[2]:+.3f}]")
L += ['', '## 预注册解读规则（Electronics 相对 Cell Phones）'] + [f"- {k}：**{'成立' if ok else '不成立'}**（{t}）" for k, (ok, t) in rule.items()]
open(os.path.join(D, 'YD_SUMMARY.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
# LaTeX（附录表 tab:diag）
NM = dict(electronics='Electronics', cell_phones='Cell Phones', video_games='Video Games', cds_vinyl='CDs \\& Vinyl')
A4 = json.load(open(os.path.join(D, 'aa4_numbers.json'))) if os.path.exists(os.path.join(D, 'aa4_numbers.json')) else None   # 阶段 AA-4（控制池大小）
tex = []
for c in cats:
    r = R[c]; a4 = (f" & {A4[c]['m2092_20draws'][0]:.4f} & {A4[c]['excess_cos'][0]:.3f}" if A4 else '')
    row = (f"{NM[c]} & {r['n_new']:,} & {r['pool']:,} & {r['D1_trip_hit10'][0]:.4f} & {r['D2_text_hit10'][0]:.4f} & {r['D2_text_hit10'][0] / r['rand_hit10']:.0f}$\\times$ & "
           f"{r['D3_dup_ge1'][0]:.0%} & {r['D4_wp_top100'][0]:.1%} & {r['D5_cos_new_med'][0]:.2f} & {r['D5_cos_seen_med'][0]:.2f}" + a4 + " \\\\")
    tex.append(row.replace('%', '\\%'))
open(os.path.join(HERE, 'tab_yd.tex'), 'w').write('\\newcommand{\\ZtabYD}{%\n' + '\n'.join(tex) + '}\n')
print(open(os.path.join(HERE, 'tab_yd.tex')).read())
