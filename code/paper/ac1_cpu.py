#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 AC-1（PREREG 阶段 AC，17:09 UTC 推送后运行；纯 CPU）。
(a) 在完整的预注册族内，用两种替代 p 值重做 Holm：精确 McNemar（双侧）与 B=50,000 用户 bootstrap。
    配对差 d∈{−1,0,1}，用户 bootstrap 的均值分布等价于从 (n10, n01, n00) 的三项分布重抽计数，故按三项分布抽样（与逐用户重抽在分布上相同）。
    族：Z 列 WindowPop（7）、Z 列 ID bb（7）、原网格主表（14）、AA-1 TextKNN（7）、AA-2 消融（35）、Y Electronics（4）。
    登记口径（B=5000 用户 bootstrap，原脚本的 Holm）与两种替代口径下的判定（Holm < 0.05 且方向为正）逐项对比。
(b) VG、Movies、CDs 种子 1/2/3：按间隔桶比较 TRIP-short − TRIP-text（未校正）。
输出：results/x/ac/AC1_SUMMARY.md、ac1.json、paper/tab_ac1.tex（宏 \\ACtabFlip \\ACtabBucketSeeds）
"""
import os, json
import numpy as np
from scipy.stats import binomtest
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); RES = os.path.join(ROOT, 'results')
src = open(os.path.join(HERE, 'make_tables_v4.py')).read(); ns = {'__file__': os.path.join(HERE, 'make_tables_v4.py')}
exec(compile(src[:src.index('NUM, R = {}, {}')], 'v4head', 'exec'), ns)
select, select_wp, boot, holm, as4, DS, BUCKETS = (ns[k] for k in ('select', 'select_wp', 'boot', 'holm', 'as4', 'DS', 'BUCKETS'))
V, X, Z, E, AA, AB, Y, FIN = (os.path.join(RES, *p) for p in (('v',), ('x',), ('x', 'z'), ('x', 'explore'), ('x', 'aa'), ('x', 'ab'), ('x', 'y'), ('final',)))
OUT_D = os.path.join(RES, 'x', 'ac'); os.makedirs(OUT_D, exist_ok=True)
ld = lambda *p: np.load(os.path.join(*p))
rng = np.random.default_rng(7)


def alt_p(a, b):
    a, b = a.astype(int), b.astype(int); n = len(a)
    n10, n01 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    mc = binomtest(min(n10, n01), n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    c = rng.multinomial(n, [n10 / n, n01 / n, 1 - (n10 + n01) / n], size=50000)
    mu = (c[:, 0] - c[:, 1]) / n
    pb = max(1 / 50000, min(1.0, 2 * min((mu <= 0).mean(), (mu >= 0).mean())))
    return float(mc), float(pb), float((n10 - n01) / n), n10, n01


FAM = {}   # 族名 -> list of (标签, a, b)
zf_wp, zf_bb, v14, knn, abl = [], [], [], [], []
for tag, name, short in DS:
    zs = ld(Z, f'{tag}_tripshort.npz'); tgt = zs['rep_target']; m = zs['rep_bucket'] == '>365d'
    ts, *_ = select(zs); wp, _ = select_wp(ld(E, f'{tag}_windowpop_short_rank.npz'), tgt); bb = ld(FIN, f'{tag}_vs_bb.npz')['hit']
    zf_wp.append((short, ts[m], wp[m])); zf_bb.append((short, ts[m], bb[m]))
    zo = ld(V, f'{tag}_trip1.npz'); to, *_ = select(zo); wo, _ = select_wp(ld(V, f'{tag}_windowpop_q0.7.npz'), zo['rep_target']); mo = zo['rep_bucket'] == '>365d'
    v14 += [(f'{short} bb', to[mo], bb[mo]), (f'{short} WP', to[mo], wo[mo])]
    kn, *_ = select(ld(AA, f'{tag}_knn1s.npz')); knn.append((short, ts[m], kn[m]))
    var = {'no text': select(ld(Z, f'{tag}_idpopshort.npz'))[0], 'no calibration': select(ld(AA, f'{tag}_nocalib1s.npz'))[0],
           'no popularity': select(zs, mode='g0')[0], 'static popularity': select(ld(V, f'{tag}_static1.npz'))[0], 'per-bucket': select(zs, mode='perbucket')[0]}
    abl += [(f'{short} {k}', ts[m], v[m]) for k, v in var.items()]
FAM['Z: TRIP − WindowPop (7)'] = zf_wp; FAM['Z: TRIP − ID bb (7)'] = zf_bb; FAM['原网格主表 (14)'] = v14; FAM['AA-1: TRIP − TextKNN (7)'] = knn; FAM['AA-2: 消融 (35)'] = abl
zt, zb = ld(Y, 'electronics_trip1.npz'), ld(Y, 'electronics_bb1.npz'); my = zt['rep_bucket'] == '>365d'
t_, *_ = select(zt); bby = as4(zb['rep_hit'])[:, 0, 0, 0]; ip, *_ = select(zb); nc, *_ = select(ld(Y, 'electronics_nocalib1.npz'))
wy, _ = select_wp(ld(Y, 'electronics_windowpop_rank.npz'), zt['rep_target'])
FAM['Y: Electronics (4)'] = [('bb', t_[my], bby[my]), ('WindowPop', t_[my], wy[my]), ('no text', t_[my], ip[my]), ('no calibration', t_[my], nc[my])]
OUT, L, flips = {'AC1a': {}, 'AC1b': {}}, ['# 阶段 AC-1', '', '## (a) 完整族内的替代 p 值'], []
for fam, tests in FAM.items():
    reg = [boot((a - b).astype(float)) for _, a, b in tests]                 # 登记口径：B=5000 用户 bootstrap（与原脚本同一函数）
    alts = [alt_p(a, b) for _, a, b in tests]
    h_reg, h_mc, h_bb = holm([r[3] for r in reg]), holm([x[0] for x in alts]), holm([x[1] for x in alts])
    rows = []
    for (lab, a, b), r, x, hr, hm, hb in zip(tests, reg, alts, h_reg, h_mc, h_bb):
        v = lambda h: 'sig+' if (h < 0.05 and r[0] > 0) else ('sig−' if (h < 0.05 and r[0] < 0) else 'ns')
        row = dict(label=lab, delta=r[0], holm_reg=hr, holm_mcnemar=hm, holm_b50k=hb, v_reg=v(hr), v_mc=v(hm), v_b50k=v(hb), n10=x[3], n01=x[4])
        rows.append(row)
        if not (row['v_reg'] == row['v_mc'] == row['v_b50k']):
            flips.append((fam, row))
    OUT['AC1a'][fam] = rows
    L.append(f"- {fam}：判定改变的项 " + (', '.join(f"{r['label']}（登记 {r['holm_reg']:.4f} {r['v_reg']} / McNemar {r['holm_mcnemar']:.4f} {r['v_mc']} / B50k {r['holm_b50k']:.4f} {r['v_b50k']}）"
                                          for r in rows if not (r['v_reg'] == r['v_mc'] == r['v_b50k'])) or '无'))
both = [(f, r) for f, r in flips if r['v_reg'] != r['v_mc'] and r['v_reg'] != r['v_b50k']]
L.append(f"- 预注册规则 1：两种替代 p 值下都翻转的判定：{[(f, r['label']) for f, r in both] or '无'}")
OUT['rule1_both_flip'] = [(f, r['label']) for f, r in both]
L += ['', '## (b) 分间隔 TRIP-short − TRIP-text（Δ×1e-3；* = 未校正 95% 区间不含 0）']
rows_b = []
for tag, nm in (('video_games', 'Video Games'), ('movies_tv', 'Movies \\& TV'), ('cds_vinyl', 'CDs \\& Vinyl')):
    OUT['AC1b'][tag] = {}
    for s in (1, 2, 3):
        if s == 1:
            zt_, zx_ = ld(Z, f'{tag}_tripshort.npz'), ld(AA, f'{tag}_textcal1s.npz')
        else:
            zt_ = ld(AA if tag == 'movies_tv' else AB, f'{tag}_seed{s}_trips.npz'); zx_ = ld(AB, f'{tag}_textcal_seed{s}s.npz')
        assert (zt_['rep_target'] == zx_['rep_target']).all()
        a, *_ = select(zt_); b, *_ = select(zx_); rb = zt_['rep_bucket']
        res = {bk: list(boot((a[rb == bk] - b[rb == bk]).astype(float))) for bk in BUCKETS}
        OUT['AC1b'][tag][s] = res
        f = lambda x: f"{1000 * x[0]:+.1f}{'*' if x[1] > 0 or x[2] < 0 else ''}"
        L.append(f"- {nm} 种子 {s}: " + ' | '.join(f"{bk} {f(v)}" for bk, v in res.items()))
        cell = lambda x: (f"\\textbf{{{1000 * x[0]:+.1f}}}" if x[1] > 0 or x[2] < 0 else f"{1000 * x[0]:+.1f}")
        rows_b.append(f"{nm if s == 1 else ''} & {s} & " + ' & '.join(cell(res[bk]) for bk in BUCKETS) + ' \\\\')
rep = {t: sum(1 for s in (1, 2, 3) if OUT['AC1b'][t][s]['short'][1] > 0) for t in ('video_games', 'movies_tv')}
L.append(f"- 预注册规则 2：<30 天桶 TRIP-short − TRIP-text 显著为正的种子数 {rep} → " + '；'.join(f"{t} {'复现' if c >= 2 else '不复现'}" for t, c in rep.items()))
OUT['rule2'] = rep
json.dump(OUT, open(os.path.join(OUT_D, 'ac1.json'), 'w'), indent=1, ensure_ascii=False)
open(os.path.join(OUT_D, 'AC1_SUMMARY.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
FN = {'AA-1: TRIP − TextKNN (7)': 'TextKNN (7 tests)', 'AA-2: 消融 (35)': 'ablations (35 tests)', 'Z: TRIP − WindowPop (7)': 'WindowPop (7 tests)',
      'Z: TRIP − ID bb (7)': 'ID bb.\\ (7 tests)', '原网格主表 (14)': 'original grid (14 tests)', 'Y: Electronics (4)': 'Electronics (4 tests)'}
LN = {'VG': 'Video Games', 'Sports': 'Sports', 'Grocery no text': 'Grocery, no text'}
fr = [f"{FN.get(f, f)} & {LN.get(r['label'], r['label'])} & {1000 * r['delta']:+.1f} & {r['holm_reg']:.4f} & {r['holm_mcnemar']:.4f} & {r['holm_b50k']:.4f} \\\\" for f, r in flips]
open(os.path.join(HERE, 'tab_ac1.tex'), 'w').write('\\newcommand{\\ACtabFlip}{%\n' + ('\n'.join(fr) if fr else '\\multicolumn{6}{c}{none} \\\\') + '}\n\\newcommand{\\ACtabBucketSeeds}{%\n' + '\n'.join(rows_b) + '}\n')
