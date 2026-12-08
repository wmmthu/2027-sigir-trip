#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 AA-5：边界对比的 p 值稳定性与时间依赖（PREREG 阶段 AA，运行前推送）。
对比（≥365d 报告用户 Hit@10）：Movies TRIP-short − WindowPop-short；Movies TRIP − WindowPop（原网格）；Toys TRIP-short − ID bb；
Electronics TRIP − ID+pop（阶段 Y 文本通路）。
统计：精确 McNemar（双侧，binomtest）；用户 bootstrap B=5000（原口径）与 B=50,000；块 bootstrap（30 天、原点平移 15 天的 30 天、14 天、60 天、90 天）。
输出：results/x/aa/AA5_SUMMARY.md、aa5_numbers.json
"""
import os, json
import numpy as np
from scipy.stats import binomtest
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); RES = os.path.join(ROOT, 'results')
src = open(os.path.join(HERE, 'make_tables_v4.py')).read(); ns = {'__file__': os.path.join(HERE, 'make_tables_v4.py')}
exec(compile(src[:src.index('NUM, R = {}, {}')], 'v4head', 'exec'), ns)
select, select_wp, as4 = ns['select'], ns['select_wp'], ns['as4']
csrc = open(os.path.join(HERE, 'cluster_boot.py')).read(); cns = {'__file__': os.path.join(HERE, 'cluster_boot.py')}
exec(compile(csrc[:csrc.index('OUT, rows, L =')], 'cbhead', 'exec'), cns)
OUT_D = os.path.join(RES, 'x', 'aa'); os.makedirs(OUT_D, exist_ok=True)


def bootp(d, B, seed=42):
    rng = np.random.default_rng(seed); n = len(d)
    bs = np.concatenate([d[rng.integers(0, n, (500, n))].mean(axis=1) for _ in range(B // 500)])
    lo, hi = np.percentile(bs, [2.5, 97.5]); p = max(1.0 / B, min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))
    return [float(d.mean()), float(lo), float(hi), float(p)]


def load_pair(name):
    if name == 'movies_ext':
        tag = 'movies_tv'; zt = np.load(os.path.join(RES, 'x', 'z', f'{tag}_tripshort.npz')); a, *_ = select(zt)
        b, _ = select_wp(np.load(os.path.join(RES, 'x', 'explore', f'{tag}_windowpop_short_rank.npz')), zt['rep_target'])
    elif name == 'movies_orig':
        tag = 'movies_tv'; zt = np.load(os.path.join(RES, 'v', f'{tag}_trip1.npz')); a, *_ = select(zt)
        b, _ = select_wp(np.load(os.path.join(RES, 'v', f'{tag}_windowpop_q0.7.npz')), zt['rep_target'])
    elif name == 'toys_ext_bb':
        tag = 'toys_games'; zt = np.load(os.path.join(RES, 'x', 'z', f'{tag}_tripshort.npz')); a, *_ = select(zt)
        b = np.load(os.path.join(RES, 'final', f'{tag}_vs_bb.npz'))['hit']
    elif name == 'electronics_text':
        tag = 'electronics'; D = os.path.join(RES, 'x', 'y'); zt = np.load(os.path.join(D, f'{tag}_trip1.npz')); a, *_ = select(zt)
        zb = np.load(os.path.join(D, f'{tag}_bb1.npz')); assert (zb['rep_target'] == zt['rep_target']).all(); b, *_ = select(zb)
    m = zt['rep_bucket'] == '>365d'; assert len(a) == len(b) == len(m)
    return tag, zt['rep_target'], m, a[m].astype(int), b[m].astype(int)


OUT, L = {}, ['# 阶段 AA-5：边界对比的 p 值与时间依赖（≥365d 报告用户 Hit@10；Δ×1e-3）', '']
for name in ('movies_ext', 'movies_orig', 'toys_ext_bb', 'electronics_text'):
    tag, tgt, m, a, b = load_pair(name)
    n10, n01 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    mc = binomtest(min(n10, n01), n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    d = (a - b).astype(float); r = dict(n=int(m.sum()), only_a=n10, only_b=n01, mcnemar_p=float(mc), boot5k=bootp(d, 5000), boot50k=bootp(d, 50000))
    t, tg2, t0 = cns['rep_times'](tag); assert (tg2 == tgt).all(); tm = t[m]
    for lab, Ld, off in (('b30', 30, 0), ('b30_shift15', 30, 15), ('b14', 14, 0), ('b60', 60, 0), ('b90', 90, 0)):
        cl = ((tm - t0 + off * 86400) // (Ld * 86400)).astype(int); r[lab] = list(cns['cboot'](d, cl))
    OUT[name] = r
    f = lambda x: f"{1000 * x[0]:+.1f} [{1000 * x[1]:+.1f},{1000 * x[2]:+.1f}] p={x[3]:.4f}"
    L.append(f"## {name}（n={r['n']}；只 A 命中 {n10}，只 B 命中 {n01}）")
    L.append(f"- 精确 McNemar p = {mc:.4f}；用户 bootstrap B=5000 {f(r['boot5k'])}；B=50,000 {f(r['boot50k'])}")
    L.append('- 块 bootstrap：' + '；'.join(f"{lab}（k={r[lab][4]}）{f(r[lab])}" for lab in ('b30', 'b30_shift15', 'b14', 'b60', 'b90')))
    L.append('')
json.dump(OUT, open(os.path.join(OUT_D, 'aa5_numbers.json'), 'w'), indent=1)
open(os.path.join(OUT_D, 'AA5_SUMMARY.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))

# LaTeX（宏 \AAtabP；附录表 tab:pvals）
NMP = dict(movies_ext='Movies vs WindowPop (ext.)', movies_orig='Movies vs WindowPop (orig.)', toys_ext_bb='Toys vs ID bb.\\ (ext.)', electronics_text='Electronics: no text (orig.)')
pf = lambda p: f'{p:.3f}' if p >= 0.001 else '$<$0.001'
HOLM = dict(movies_ext=0.0376, movies_orig=0.0056, toys_ext_bb=0.0240, electronics_text=0.0776)   # 预注册主检验的 Holm 值（z_numbers / v2_numbers / y_numbers）
rows = [f"{NMP[k]} & {1000 * r['boot5k'][0]:+.1f} & {HOLM[k]:.4f} & {pf(r['mcnemar_p'])} & {pf(r['boot5k'][3])} & {pf(r['boot50k'][3])} & " + ' & '.join(f"{pf(r[b][3])}\\,{{\\scriptsize({r[b][4]})}}" for b in ('b14', 'b30', 'b30_shift15', 'b60', 'b90')) + ' \\\\' for k, r in OUT.items()]
open(os.path.join(HERE, 'tab_aa5.tex'), 'w').write('\\newcommand{\\AAtabP}{%\n' + '\n'.join(rows) + '}\n')
