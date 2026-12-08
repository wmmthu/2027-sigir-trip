#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""探索性（事后）：衰减热门在 Movies 更好，是否只因固定窗口网格最短 30 天？
WindowPop-short：窗口网格 {7,14,30,60,90,180}，按 WindowPop 原准则在选择半边选窗口；与 WindowPop（{30..180}）、DecayPop 比较（报告半边 ≥365d Hit@10，配对 bootstrap，无校正）。
输出 results/x/explore/SHORT_SUMMARY.md、paper/tab_x_short.tex（宏 \\ZtabShort）"""
import os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
src = open(os.path.join(HERE, 'make_tables_v4.py')).read(); ns = {'__file__': os.path.join(HERE, 'make_tables_v4.py')}
exec(compile(src[:src.index('NUM, R = {}, {}')], 'v4', 'exec'), ns)
select, select_wp, boot, DS, NS = (ns[k] for k in ('select', 'select_wp', 'boot', 'DS', 'NS'))
xsrc = open(os.path.join(HERE, 'make_tables_x.py')).read(); xs = {}
exec(compile(xsrc[xsrc.index('def select_decay'):xsrc.index('FAM = ')], 'xd', 'exec'), {'np': np, 'NS': NS}, xs)
select_decay = xs['select_decay']
E = os.path.join(ROOT, 'results', 'x', 'explore'); L = ['# 探索性：WindowPop 加 7/14 天窗口（≥365d 报告半边 Hit@10；Δ×1e-3；无多重校正）', '']; rows = []; OUT = {}
def c(t):
    mu, lo, hi = (1000 * x for x in t[:3]); s = f'{mu:+.1f}'
    return (f'\\textbf{{{s}}}' if lo > 0 or hi < 0 else s) + f'\\,{{\\scriptsize[{lo:+.1f},{hi:+.1f}]}}'
for tag, name, short in DS:
    zt = np.load(os.path.join(ROOT, 'results', 'v', f'{tag}_trip1.npz')); tgt = zt['rep_target']; m = zt['rep_bucket'] == '>365d'
    wp, Lw = select_wp(np.load(os.path.join(ROOT, 'results', 'v', f'{tag}_windowpop_q0.7.npz')), tgt)
    zs = np.load(os.path.join(E, f'{tag}_windowpop_short_rank.npz')); ws, Ls = select_wp(zs, tgt)
    dp, h = select_decay(np.load(os.path.join(ROOT, 'results', 'x', f'{tag}_decaypop_rank.npz')), tgt)
    trip = select(zt)[0]
    per = {int(W): float(zs['rep_hit'][m, i].mean()) for i, W in enumerate(zs['windows'])}
    d1, d2, d3 = boot((ws[m] - wp[m]).astype(float)), boot((dp[m] - ws[m]).astype(float)), boot((trip[m] - ws[m]).astype(float))
    OUT[short] = dict(L_wp=Lw, L_short=Ls, h=h, wp=float(wp[m].mean()), wps=float(ws[m].mean()), dp=float(dp[m].mean()), per_window=per, short_minus_wp=d1, decay_minus_short=d2, trip_minus_short=d3)
    L.append(f"{short}: WP(L={Lw}) {wp[m].mean():.4f} | WP-short(L={Ls}) {ws[m].mean():.4f} | DecayPop(h={h}) {dp[m].mean():.4f} | short−WP {1000*d1[0]:+.1f} [{1000*d1[1]:+.1f},{1000*d1[2]:+.1f}] | decay−short {1000*d2[0]:+.1f} [{1000*d2[1]:+.1f},{1000*d2[2]:+.1f}] | TRIP−short {1000*d3[0]:+.1f} [{1000*d3[1]:+.1f},{1000*d3[2]:+.1f}] | 各窗口 " + ', '.join(f'{k}d {v:.4f}' for k, v in per.items()))
    rows.append(f"{name} & {Lw} & {wp[m].mean():.4f} & {Ls} & {ws[m].mean():.4f} & {h} & {dp[m].mean():.4f} & {c(d1)} & {c(d2)} & {c(d3)} \\\\")
open(os.path.join(HERE, 'tab_x_short.tex'), 'w').write('\\newcommand{\\ZtabShort}{%\n' + '\n'.join(rows) + '}\n')
json.dump(OUT, open(os.path.join(E, 'short.json'), 'w'), indent=1); open(os.path.join(E, 'SHORT_SUMMARY.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
