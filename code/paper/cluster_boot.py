#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""评审 09 第 4 条：同一窗口回流的用户共享热门计数，用户级 bootstrap 可能偏窄。
这里对主比较（7 类目 × 2 = 14 项）与盲验证（2 × 2 = 4 项）做按回流时间块聚类的 bootstrap：
每次有放回地重抽"回流时间块"（从 t0 起的 B 天块，B∈{30, 90, 180}），统计量 = 抽中块内所有 ≥365d 报告用户的配对差均值。
180 天块同时嵌套 30/60/90/180 天的热门窗口（窗口从同一 t0 起算），因此共享同一份热门计数的用户总在同一块内。
输出 results/w/cluster_boot.json、results/w/CLUSTER_BOOT.md、paper/tab_w_cluster.tex（宏 \\YtabCluster）
"""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
src = open(os.path.join(HERE, 'make_tables_v4.py')).read()
ns = {'__file__': os.path.join(HERE, 'make_tables_v4.py')}
exec(compile(src[:src.index('NUM, R = {}, {}')], 'v4head', 'exec'), ns)
select, select_wp, holm, as4, DS = ns['select'], ns['select_wp'], ns['holm'], ns['as4'], ns['DS']
sys.path.insert(0, '/root/ext/deltagate_src')
from data_adapter import load_data
V, W, FIN = (os.path.join(ROOT, 'results', x) for x in ('v', 'w', 'final'))
NEW = [('office_products', 'Office Products', 'Office'), ('pet_supplies', 'Pet Supplies', 'Pet')]
BLOCKS = [30, 90, 180]; NB = 5000


def rep_times(tag):
    d = load_data(f'/workspace/data/deltagate/amazon_{tag}_processed.pkl', seed=42)
    full = d['train_samples']; test = d['test_samples']
    tt = np.array([s.get('target_time', 0) for s in full if s.get('target_time', 0)]); T = float(np.quantile(tt, 0.7))
    t0 = min(s['target_time'] for s in full if s.get('target_time'))
    rep = [s for s in test if s.get('target_time', 0) and s['target_time'] >= T][1::2]
    return np.array([s['target_time'] for s in rep], dtype=float), np.array([int(s['target_idx']) for s in rep]), t0


def cboot(d, cl, seed=42):
    """按块的 bootstrap：重抽块，统计量 = 抽中块内用户差的均值（比率估计）。"""
    u, inv = np.unique(cl, return_inverse=True); k = len(u)
    s_ = np.bincount(inv, weights=d, minlength=k); n_ = np.bincount(inv, minlength=k).astype(float)
    rng = np.random.default_rng(seed); idx = rng.integers(0, k, (NB, k))
    bs = s_[idx].sum(1) / n_[idx].sum(1)
    lo, hi = np.percentile(bs, [2.5, 97.5]); p = max(1.0 / NB, min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))
    return float(d.mean()), float(lo), float(hi), float(p), int(k)


OUT, rows, L = {}, [], ['# 按回流时间块聚类的 bootstrap（≥365d 报告用户；Δ ×1e-3）', '']
for tag, name, short in DS + NEW:
    blind = (tag, name, short) in NEW
    if blind:
        zt = np.load(os.path.join(W, f'{tag}_trip1.npz')); zb = np.load(os.path.join(W, f'{tag}_bb1.npz')); zw = np.load(os.path.join(W, f'{tag}_windowpop_rank.npz'))
        bb = as4(zb['rep_hit'])[:, 0, 0, 0]
    else:
        zt = np.load(os.path.join(V, f'{tag}_trip1.npz')); zw = np.load(os.path.join(V, f'{tag}_windowpop_q0.7.npz'))
        bb = np.load(os.path.join(FIN, f'{tag}_vs_bb.npz'))['hit']
    trip, *_ = select(zt); wp, _ = select_wp(zw, zt['rep_target'])
    t, tgt, t0 = rep_times(tag)
    assert (tgt == zt['rep_target']).all(), tag
    m = zt['rep_bucket'] == '>365d'
    res = {}
    for ref, h in (('bb', bb), ('wp', wp)):
        dd = (trip[m] - h[m]).astype(float)
        res[ref] = {str(B): cboot(dd, ((t[m] - t0) // (B * 86400)).astype(int)) for B in BLOCKS}
    OUT[short] = dict(blind=blind, res=res)
    L.append(f"## {short}: " + ' | '.join(f"{ref} " + ', '.join(f"{B}d k={res[ref][str(B)][4]} [{1000 * res[ref][str(B)][1]:+.1f},{1000 * res[ref][str(B)][2]:+.1f}] p={res[ref][str(B)][3]:.4f}" for B in BLOCKS) for ref in ('bb', 'wp')))
# Holm（与主表/盲验证同一族：主比较 14 项、盲验证 4 项），每种块长各自校正；表中用 30/90 天块（180 天块只有 4–9 块，percentile bootstrap 不可靠，只进 md/json）
for fam, keys in (('main', [s for s in OUT if not OUT[s]['blind']]), ('blind', [s for s in OUT if OUT[s]['blind']])):
    for B in BLOCKS:
        ps = [OUT[s]['res'][r][str(B)][3] for s in keys for r in ('bb', 'wp')]; hp = holm(ps); i = 0
        for s in keys:
            for r in ('bb', 'wp'):
                OUT[s]['res'][r][str(B)] = list(OUT[s]['res'][r][str(B)]) + [hp[i]]; i += 1
for tag, name, short in DS + NEW:
    r = OUT[short]['res']
    def cell(ref, B):
        mu, lo, hi, p, k, h = r[ref][str(B)]
        s = f'{1000 * mu:+.1f}'
        if lo > 0 or hi < 0:
            s = f'\\textbf{{{s}}}'
        if h < 0.05:
            s += '$^\\dagger$'
        return s + f'\\,{{\\scriptsize[{1000 * lo:+.1f},{1000 * hi:+.1f}]}}'
    rows.append(f'{name} & {r["bb"]["30"][4]} & {r["bb"]["90"][4]} & {cell("bb", 30)} & {cell("bb", 90)} & {cell("wp", 30)} & {cell("wp", 90)} \\\\')
    L.append(f"   {short} Holm: " + ', '.join(f"{B}d bb {r['bb'][str(B)][5]:.4f} wp {r['wp'][str(B)][5]:.4f}" for B in BLOCKS))
open(os.path.join(HERE, 'tab_w_cluster.tex'), 'w').write('\\newcommand{\\YtabCluster}{%\n' + '\n'.join(rows) + '}\n')
json.dump(OUT, open(os.path.join(W, 'cluster_boot.json'), 'w'), indent=1)
open(os.path.join(W, 'CLUSTER_BOOT.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
