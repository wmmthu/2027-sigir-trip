#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 AB-1 / AB-2（PREREG 阶段 AB，01:15 UTC 推送后运行；纯 CPU）。
AB-1：扩大网格、种子 1 的三个边界对比（VG、Sports：TRIP − TextKNN+pop；Grocery：TRIP − ID+pop）：精确 McNemar、B=5,000/50,000、5 种块 bootstrap。
AB-2：扩大网格、种子 1、报告半边，按间隔桶比较 TRIP − 纯文本+校准+pop（各自已选配置），配对 bootstrap（描述）。
输出：results/x/ab/AB_CPU_SUMMARY.md、ab_cpu.json、paper/tab_ab.tex（宏 \\ABtabBucket；AB-1 行追加到 \\AAtabP 之后的 \\ABtabP）
"""
import os, json
import numpy as np
from scipy.stats import binomtest
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); RES = os.path.join(ROOT, 'results')
src = open(os.path.join(HERE, 'make_tables_v4.py')).read(); ns = {'__file__': os.path.join(HERE, 'make_tables_v4.py')}
exec(compile(src[:src.index('NUM, R = {}, {}')], 'v4head', 'exec'), ns)
select, boot, BUCKETS, DS = ns['select'], ns['boot'], ns['BUCKETS'], ns['DS']
csrc = open(os.path.join(HERE, 'cluster_boot.py')).read(); cns = {'__file__': os.path.join(HERE, 'cluster_boot.py')}
exec(compile(csrc[:csrc.index('OUT, rows, L =')], 'cbhead', 'exec'), cns)
asrc = open(os.path.join(HERE, 'aa5_pvals.py')).read(); ans = {'__file__': os.path.join(HERE, 'aa5_pvals.py')}
exec(compile(asrc[:asrc.index('def load_pair')], 'aa5head', 'exec'), ans)
bootp = ans['bootp']
Z, AA = os.path.join(RES, 'x', 'z'), os.path.join(RES, 'x', 'aa'); OUT_D = os.path.join(RES, 'x', 'ab'); os.makedirs(OUT_D, exist_ok=True)
ld = lambda *p: np.load(os.path.join(*p))
OUT, L = {'AB1': {}, 'AB2': {}}, ['# 阶段 AB-1 / AB-2（扩大网格、种子 1、报告半边）', '', '## AB-1 边界对比']
for tag, short, other, f in (('video_games', 'VG', 'knn', 'knn1s'), ('sports_outdoors', 'Sports', 'knn', 'knn1s'), ('grocery', 'Grocery', 'idpop', None)):
    zs = ld(Z, f'{tag}_tripshort.npz'); a, *_ = select(zs)
    zb = ld(AA, f'{tag}_{f}.npz') if f else ld(Z, f'{tag}_idpopshort.npz'); assert (zb['rep_target'] == zs['rep_target']).all(); b, *_ = select(zb)
    m = zs['rep_bucket'] == '>365d'; a, b = a[m].astype(int), b[m].astype(int); d = (a - b).astype(float)
    n10, n01 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    r = dict(n=int(m.sum()), only_a=n10, only_b=n01, mcnemar_p=float(binomtest(min(n10, n01), n10 + n01, 0.5).pvalue), boot5k=bootp(d, 5000), boot50k=bootp(d, 50000))
    t, tg2, t0 = cns['rep_times'](tag); assert (tg2 == zs['rep_target']).all(); tm = t[m]
    for lab, Ld, off in (('b30', 30, 0), ('b30_shift15', 30, 15), ('b14', 14, 0), ('b60', 60, 0), ('b90', 90, 0)):
        r[lab] = list(cns['cboot'](d, ((tm - t0 + off * 86400) // (Ld * 86400)).astype(int)))
    OUT['AB1'][f'{short}_{other}'] = r
    L.append(f"- {short} TRIP − {other}：Δ {1000 * r['boot5k'][0]:+.1f}；只 A {n10} / 只 B {n01}；McNemar p={r['mcnemar_p']:.4f}；B=5k p={r['boot5k'][3]:.4f}；B=50k p={r['boot50k'][3]:.4f}；块 "
             + '；'.join(f"{lab}(k={r[lab][4]}) p={r[lab][3]:.4f}" for lab in ('b14', 'b30', 'b30_shift15', 'b60', 'b90')))
L += ['', '## AB-2 分间隔：TRIP − 纯文本+校准+pop（Δ×1e-3，95% 区间；* = 不含 0）']
rows = []
for tag, name, short in DS:
    zs = ld(Z, f'{tag}_tripshort.npz'); zt = ld(AA, f'{tag}_textcal1s.npz'); assert (zt['rep_target'] == zs['rep_target']).all()
    a, *_ = select(zs); b, *_ = select(zt); rb = zs['rep_bucket']
    res = {}
    for bk in BUCKETS:
        mm = rb == bk; res[bk] = dict(n=int(mm.sum()), trip=float(a[mm].mean()), text=float(b[mm].mean()), d=list(boot((a[mm] - b[mm]).astype(float))))
    OUT['AB2'][short] = res
    f = lambda x: f"{1000 * x[0]:+.1f}{'*' if x[1] > 0 or x[2] < 0 else ''} [{1000 * x[1]:+.1f},{1000 * x[2]:+.1f}]"
    L.append(f"- {short}: " + '；'.join(f"{bk}(n={v['n']}) {f(v['d'])}" for bk, v in res.items()))
    cell = lambda x: (f"\\textbf{{{1000 * x[0]:+.1f}}}" if x[1] > 0 or x[2] < 0 else f"{1000 * x[0]:+.1f}") + f"\\,{{\\scriptsize[{1000 * x[1]:+.1f},{1000 * x[2]:+.1f}]}}"
    rows.append(f"{name} & " + ' & '.join(cell(res[bk]['d']) for bk in BUCKETS) + ' \\\\')
json.dump(OUT, open(os.path.join(OUT_D, 'ab_cpu.json'), 'w'), indent=1)
open(os.path.join(OUT_D, 'AB_CPU_SUMMARY.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
pf = lambda p: f'{p:.3f}' if p >= 0.001 else '$<$0.001'
NMP = dict(VG_knn='Video Games vs TextKNN (ext.)', Sports_knn='Sports vs TextKNN (ext.)', Grocery_idpop='Grocery: no text (ext.)')
HOLM = dict(VG_knn=0.0528, Sports_knn=0.0460, Grocery_idpop=0.0504)   # 阶段 AA 预注册主检验的 Holm 值（aa_numbers）
prow = [f"{NMP[k]} & {1000 * r['boot5k'][0]:+.1f} & {HOLM[k]:.4f} & {pf(r['mcnemar_p'])} & {pf(r['boot5k'][3])} & {pf(r['boot50k'][3])} & "
        + ' & '.join(f"{pf(r[b][3])}\\,{{\\scriptsize({r[b][4]})}}" for b in ('b14', 'b30', 'b30_shift15', 'b60', 'b90')) + ' \\\\' for k, r in OUT['AB1'].items()]
open(os.path.join(HERE, 'tab_ab.tex'), 'w').write('\\newcommand{\\ABtabBucket}{%\n' + '\n'.join(rows) + '}\n\\newcommand{\\ABtabP}{%\n' + '\n'.join(prow) + '}\n')
print('BUCKETS', BUCKETS)
