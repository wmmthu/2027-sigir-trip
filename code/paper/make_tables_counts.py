#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""评审 10：原始命中数。主表各系统与盲验证类目在报告半边 ≥365d 用户上的 Hit@10 命中数 / 用户数（逐用户结果直接计数）。
输出 paper/tab_counts.tex（宏 \\ZtabCounts、\\ZtabCountsBlind）、results/x/counts.json"""
import os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
src = open(os.path.join(HERE, 'make_tables_v4.py')).read(); ns = {'__file__': os.path.join(HERE, 'make_tables_v4.py')}
exec(compile(src[:src.index('# ---------- 统计与表')], 'v4', 'exec'), ns)
R, select, select_wp, as4 = ns['R'], ns['select'], ns['select_wp'], ns['as4']
K = ('bb', 'dgzero', 'globalpop', 'windowpop', 'idpop', 'nopop', 'trip'); OUT, rows, rb = {}, [], []
for tag, name, short in ns['DS']:
    r = R[tag]; m = r['m']; c = {k: int(r['S'][k][m].sum()) for k in K}; n = int(m.sum())
    OUT[short] = dict(n=n, hits=c); rows.append(f"{name} & {n:,} & " + ' & '.join(f'{c[k]:,}' for k in K) + ' \\\\')
W = os.path.join(ROOT, 'results', 'w'); XB = os.path.join(ROOT, 'results', 'x', 'xb')
for tag, name, D in (('office_products', 'Office Products', W), ('pet_supplies', 'Pet Supplies', W), ('cell_phones', 'Cell Phones', XB), ('electronics', 'Electronics', os.path.join(ROOT, 'results', 'x', 'y'))):
    z = {k: np.load(os.path.join(D, f'{tag}_{k}.npz')) for k in ('trip1', 'bb1', 'windowpop_rank')}
    tgt = z['trip1']['rep_target']; m = z['trip1']['rep_bucket'] == '>365d'
    S = {'trip': select(z['trip1'])[0], 'nopop': select(z['trip1'], 'g0')[0], 'idpop': select(z['bb1'])[0],
         'bb': as4(z['bb1']['rep_hit'])[:, 0, 0, 0], 'windowpop': select_wp(z['windowpop_rank'], tgt)[0]}
    c = {k: int(v[m].sum()) for k, v in S.items()}; n = int(m.sum()); OUT[name] = dict(n=n, hits=c)
    rb.append(f"{name} & {n:,} & {c['bb']:,} & --- & --- & {c['windowpop']:,} & {c['idpop']:,} & {c['nopop']:,} & {c['trip']:,} \\\\")
open(os.path.join(HERE, 'tab_counts.tex'), 'w').write('\\newcommand{\\ZtabCounts}{%\n' + '\n'.join(rows) + '}\n\\newcommand{\\ZtabCountsBlind}{%\n' + '\n'.join(rb) + '}\n')
json.dump(OUT, open(os.path.join(ROOT, 'results', 'x', 'counts.json'), 'w'), indent=1)
print(open(os.path.join(HERE, 'tab_counts.tex')).read())
