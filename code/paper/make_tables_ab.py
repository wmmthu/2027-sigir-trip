#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 AB-3 / AB-4 汇总（PREREG 阶段 AB，01:15 UTC 推送后运行）。
AB-3：CDs、VG、Movies 种子 1/2/3：TRIP-short − 纯文本+校准+pop（同种子配对 bootstrap，未校正；≥365d 与全体报告用户）。
AB-4：DecayPop7（7 天刷新）− WindowPop-short（7 类目）；TRIP-short − TRIP-decay7（Movies、Toys）；回归：Toys TRIP-decay 默认块长 = 阶段 X tripdec1。
输出：results/x/ab/AB_SUMMARY.md、ab_numbers.json、paper/tab_ab2.tex（宏 \\ABtabSeeds \\ABtabDecay）
"""
import os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); RES = os.path.join(ROOT, 'results')
src = open(os.path.join(HERE, 'make_tables_v4.py')).read(); ns = {'__file__': os.path.join(HERE, 'make_tables_v4.py')}
exec(compile(src[:src.index('NUM, R = {}, {}')], 'v4head', 'exec'), ns)
select, select_wp, boot, holm, as4, DS = (ns[k] for k in ('select', 'select_wp', 'boot', 'holm', 'as4', 'DS'))
xsrc = open(os.path.join(HERE, 'make_tables_x.py')).read(); xns = {'__file__': os.path.join(HERE, 'make_tables_x.py')}
exec(compile(xsrc[:xsrc.index('FAM = {')], 'xhead', 'exec'), xns)
select_decay, absw = xns['select_decay'], xns['absw']
V, X, Z, E, AA, AB = (os.path.join(RES, *p) for p in (('v',), ('x',), ('x', 'z'), ('x', 'explore'), ('x', 'aa'), ('x', 'ab')))
ld = lambda *p: np.load(os.path.join(*p))
NAME = {t: n for t, n, _ in DS}


def regress(znew, zold):
    a, b = as4(znew['rep_hit']), as4(zold['rep_hit'])
    ws = list(znew['windows']); idx = [ws.index(w) for w in zold['windows']]
    return float((a[:, :, idx, :] != b).mean())


OUT, L = {'AB3': {}, 'AB4': {}}, ['# 阶段 AB-3 / AB-4（扩大网格；Δ×1e-3；* = 未校正 95% 区间不含 0）', '']
f = lambda x: f"{1000 * x[0]:+.1f}{'*' if x[1] > 0 or x[2] < 0 else ''} [{1000 * x[1]:+.1f},{1000 * x[2]:+.1f}]"
L.append('## AB-3 TRIP − 纯文本+校准+pop')
for tag in ('cds_vinyl', 'video_games', 'movies_tv'):
    OUT['AB3'][tag] = {}
    for s in (1, 2, 3):
        if s == 1:
            zt, zx, reg = ld(Z, f'{tag}_tripshort.npz'), ld(AA, f'{tag}_textcal1s.npz'), 0.0
        else:
            pt = os.path.join(AA if tag == 'movies_tv' else AB, f'{tag}_seed{s}_trips.npz'); px = os.path.join(AB, f'{tag}_textcal_seed{s}s.npz')
            if not (os.path.exists(pt) and os.path.exists(px)):
                print('缺', tag, s); continue
            zt, zx = np.load(pt), np.load(px); reg = regress(zt, ld(V, f'{tag}_trip_seed{s}.npz'))
        assert (zt['rep_target'] == zx['rep_target']).all()
        a, *ia = select(zt); b, *ib = select(zx); m = zt['rep_bucket'] == '>365d'
        r = dict(trip=float(a[m].mean()), text=float(b[m].mean()), d365=list(boot((a[m] - b[m]).astype(float))),
                 trip_all=float(a.mean()), text_all=float(b.mean()), dall=list(boot((a - b).astype(float))), regress=reg, sel_trip=ia[:2], sel_text=ib[:2])
        OUT['AB3'][tag][s] = r
        L.append(f"- {NAME[tag]} 种子 {s}（回归 {reg}）：≥365d TRIP {r['trip']:.4f} 纯文本 {r['text']:.4f} Δ {f(r['d365'])}；全体 Δ {f(r['dall'])}")
L += ['', '## AB-4 7 天刷新的衰减热门']
dp = {}
for tag, name, short in DS:
    zw = ld(E, f'{tag}_windowpop_short_rank.npz'); tgt = zw['rep_target']; m = zw['rep_bucket'] == '>365d'
    w, wl = select_wp(zw, tgt); d7, h7 = select_decay(ld(X, f'{tag}_decaypop7_rank.npz'), tgt); d30, h30 = select_decay(ld(X, f'{tag}_decaypop_rank.npz'), tgt)
    tr, *_ = select(ld(Z, f'{tag}_tripshort.npz'))   # 描述（未预注册）：TRIP-short − DecayPop7
    dp[short] = dict(wp=float(w[m].mean()), dec7=float(d7[m].mean()), dec30=float(d30[m].mean()), h7=h7, wpL=wl, d=list(boot((d7[m] - w[m]).astype(float))),
                     trip=float(tr[m].mean()), d_trip=list(boot((tr[m] - d7[m]).astype(float))))
for k, h in zip(dp, holm([v['d'][3] for v in dp.values()])):
    dp[k]['holm'] = h
    L.append(f"- {k}: DecayPop7 {dp[k]['dec7']:.4f}（h={dp[k]['h7']}）vs WindowPop-short {dp[k]['wp']:.4f}（L={dp[k]['wpL']}）；DecayPop30 {dp[k]['dec30']:.4f}；Δ {f(dp[k]['d'])} Holm={h:.4f}；（描述）TRIP-short − DecayPop7 {f(dp[k]['d_trip'])}")
OUT['AB4']['decaypop7'] = dp
td = {}
reg = None
if os.path.exists(os.path.join(AB, 'toys_games_tripdec30reg.npz')):
    reg = float((ld(AB, 'toys_games_tripdec30reg.npz')['rep_hit'] != ld(X, 'toys_games_tripdec1.npz')['rep_hit']).mean())
for tag in ('movies_tv', 'toys_games'):
    p = os.path.join(AB, f'{tag}_tripdec7.npz')
    if not os.path.exists(p):
        print('缺', tag, 'tripdec7'); continue
    zs = ld(Z, f'{tag}_tripshort.npz'); z7 = np.load(p); assert (z7['rep_target'] == zs['rep_target']).all()
    a, *_ = select(zs); b, *ib = select(absw(z7)); m = zs['rep_bucket'] == '>365d'
    td[tag] = dict(trip=float(a[m].mean()), dec7=float(b[m].mean()), sel=ib[:2], d=list(boot((a[m] - b[m]).astype(float))))
    L.append(f"- {NAME[tag]}: TRIP-short {td[tag]['trip']:.4f} vs TRIP-decay7 {td[tag]['dec7']:.4f}（选 {ib[:2]}）；Δ {f(td[tag]['d'])}")
OUT['AB4']['tripdec7'] = td; OUT['AB4']['regress_toys_tripdec30'] = reg
L.append(f"- 回归：Toys TRIP-decay 默认块长 vs 阶段 X tripdec1 逐用户差异 {reg}")
# 预注册规则
cds = OUT['AB3'].get('cds_vinyl', {})
rep = [s for s in (2, 3) if s in cds and cds[s]['d365'][2] < 0]
better7 = [k for k, v in dp.items() if v['d'][1] > 0]
L += ['', '## 预注册解读规则',
      f"- 规则 1（AB-3）：CDs 上种子 2、3 中同向显著（TRIP − 纯文本 < 0）的种子：{rep} → " + ('CDs 优势在其他种子上复现' if rep else 'CDs 优势只在种子 1 上显著'),
      f"- 规则 3（AB-4）：DecayPop7 显著优于 WindowPop-short 的类目（未校正）：{better7} → " + ('同等刷新下衰减热门有优势' if len(better7) >= 2 else '同等刷新下仍无优势')]
OUT['rule'] = dict(cds_replicated_seeds=rep, decay7_better=better7)
json.dump(OUT, open(os.path.join(AB, 'ab_numbers.json'), 'w'), indent=1, ensure_ascii=False)
open(os.path.join(AB, 'AB_SUMMARY.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))


def cell(t):
    mu, lo, hi = (1000 * x for x in t[:3]); s = f'{mu:+.1f}'
    return (f'\\textbf{{{s}}}' if lo > 0 or hi < 0 else s) + f'\\,{{\\scriptsize[{lo:+.1f},{hi:+.1f}]}}'


rs = []
for tag, d in OUT['AB3'].items():
    for s, r in d.items():
        rs.append(f"{NAME[tag] if s == 1 else ''} & {s} & {r['trip']:.4f} & {r['text']:.4f} & {cell(r['d365'])} & {cell(r['dall'])} \\\\")
rd = [f"{NAME[t]} & {v['wp']:.4f} & {v['dec30']:.4f} & {v['dec7']:.4f} & {cell(v['d'])} & {cell(v['d_trip'])}" + (f" & {cell(td[t]['d'])}" if t in td else ' & ---') + ' \\\\'
      for t, v in ((tg, dp[sh]) for tg, _, sh in DS)]
open(os.path.join(HERE, 'tab_ab2.tex'), 'w').write('\\newcommand{\\ABtabSeeds}{%\n' + '\n'.join(rs) + '}\n\\newcommand{\\ABtabDecay}{%\n' + '\n'.join(rd) + '}\n')
