#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""评审 18：阶段 X 登记的次要对比（PREREG 阶段 X：X-1“也报告不加热门项的 TextKNN”，X-2“次要：DropoutNet+校准+pop”）此前未写进论文。
数字取自 make_tables_x.py 已算好的 results/x/x_numbers.json（原网格，报告半边 ≥365d Hit@10，配对用户 bootstrap B=5000，不做校正）。
输出：paper/tab_secx.tex（宏 \\XtabSec）"""
import os, json
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
X = json.load(open(os.path.join(ROOT, 'results', 'x', 'x_numbers.json')))
NAME = {'VG': 'Video Games', 'CDs': 'CDs \\& Vinyl', 'Movies': 'Movies \\& TV', 'Kindle': 'Kindle Store', 'Grocery': 'Grocery', 'Toys': 'Toys \\& Games', 'Sports': 'Sports'}


def cell(t):
    mu, lo, hi = (1000 * x for x in t[:3]); b = lo > 0 or hi < 0
    fb = lambda x: f'{x:+.2f}' if b and x != 0 and abs(x) < 0.05 else f'{x:+.1f}'
    return (f'\\textbf{{{mu:+.1f}}}' if b else f'{mu:+.1f}') + f'\\,{{\\scriptsize[{fb(lo)},{fb(hi)}]}}'


rows = []
for s, o in X.items():
    if s not in NAME:
        continue
    T, h = o['tests'], o['hit']
    rows.append(f"{NAME[s]} & {cell(T['knn-knn0']['user'])} & {cell(T['dn-dn0']['user'])} & {h['dncal']:.4f} & {cell(T['dncal-dn']['user'])} & "
                f"{cell(T['trip-dncal']['user'])} & {cell(T['trip-unical']['user'])} \\\\")
open(os.path.join(HERE, 'tab_secx.tex'), 'w').write('\\newcommand{\\XtabSec}{%\n' + '\n'.join(rows) + '}\n')
print('\n'.join(rows))
