#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 AD-3（PREREG 阶段 AD，06:25 UTC 推送后运行）：新成为论点的对比的块 bootstrap 敏感性（扩大网格、种子 1、≥365d 报告用户）。
对比：CDs、Pet 的 TRIP − TRIP-text；Movies 的 TRIP-text − WindowPop-short；VG、Movies 的 TRIP − DecayPop7。
块方案：14、30、30（原点平移 15 天）、60、90 天，块从训练数据最早目标时间起算（与 AA-5 相同）。
规则：用户级名义显著的对比，若 ≥3 种块方案下区间含 0 → 正文写明对时间聚类不稳健。
输出：results/x/ac/AD3_SUMMARY.md、ad3.json、paper/tab_ad3.tex（宏 \\ADtabBlocks）
"""
import os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); RES = os.path.join(ROOT, 'results')
src = open(os.path.join(HERE, 'make_tables_v4.py')).read(); ns = {'__file__': os.path.join(HERE, 'make_tables_v4.py')}
exec(compile(src[:src.index('NUM, R = {}, {}')], 'v4head', 'exec'), ns)
select, select_wp, boot = ns['select'], ns['select_wp'], ns['boot']
xsrc = open(os.path.join(HERE, 'make_tables_x.py')).read(); xns = {'__file__': os.path.join(HERE, 'make_tables_x.py')}
exec(compile(xsrc[:xsrc.index('FAM = {')], 'xhead', 'exec'), xns)
select_decay = xns['select_decay']
csrc = open(os.path.join(HERE, 'cluster_boot.py')).read(); cns = {'__file__': os.path.join(HERE, 'cluster_boot.py')}
exec(compile(csrc[:csrc.index('OUT, rows, L =')], 'cb', 'exec'), cns)
X, Z, E, AA, AC = (os.path.join(RES, *p) for p in (('x',), ('x', 'z'), ('x', 'explore'), ('x', 'aa'), ('x', 'ac')))
ld = lambda *p: np.load(os.path.join(*p))


def pair(name):
    if name in ('cds_text', 'pet_text'):
        tag = 'cds_vinyl' if name == 'cds_text' else 'pet_supplies'
        zs = ld(Z, f'{tag}_tripshort.npz'); zt = ld(AA if tag == 'cds_vinyl' else AC, f'{tag}_textcal1s.npz')
        a, *_ = select(zs); b, *_ = select(zt)
    elif name == 'movies_text_wp':
        tag = 'movies_tv'; zs = ld(AA, f'{tag}_textcal1s.npz'); a, *_ = select(zs); b, _ = select_wp(ld(E, f'{tag}_windowpop_short_rank.npz'), zs['rep_target'])
    else:
        tag = 'video_games' if name == 'vg_trip_dec7' else 'movies_tv'
        zs = ld(Z, f'{tag}_tripshort.npz'); a, *_ = select(zs); b, _ = select_decay(ld(X, f'{tag}_decaypop7_rank.npz'), zs['rep_target'])
    m = zs['rep_bucket'] == '>365d'
    return tag, zs['rep_target'], m, a[m].astype(float), b[m].astype(float)


NM = dict(cds_text=('CDs \\& Vinyl', 'TRIP $-$ TRIP-text'), pet_text=('Pet Supplies', 'TRIP $-$ TRIP-text'), movies_text_wp=('Movies \\& TV', 'TRIP-text $-$ WindowPop'),
          vg_trip_dec7=('Video Games', 'TRIP $-$ DecayPop7'), movies_trip_dec7=('Movies \\& TV', 'TRIP $-$ DecayPop7'))
OUT, L, rows = {}, ['# 阶段 AD-3：块 bootstrap 敏感性（Δ×1e-3）', ''], []
for name in NM:
    tag, tgt, m, a, b = pair(name); d = a - b
    t, tg2, t0 = cns['rep_times'](tag); assert (tg2 == tgt).all(); tm = t[m]
    r = dict(user=list(boot(d)))
    for lab, Ld, off in (('b14', 14, 0), ('b30', 30, 0), ('b30s', 30, 15), ('b60', 60, 0), ('b90', 90, 0)):
        r[lab] = list(cns['cboot'](d, ((tm - t0 + off * 86400) // (Ld * 86400)).astype(int)))
    nonrob = sum(1 for lab in ('b14', 'b30', 'b30s', 'b60', 'b90') if r[lab][1] <= 0 <= r[lab][2])
    r['user_sig'] = r['user'][1] > 0 or r['user'][2] < 0; r['n_blocks_with_zero'] = nonrob
    r['verdict'] = ('对时间聚类不稳健' if nonrob >= 3 else '稳健') if r['user_sig'] else '用户级本就不显著'
    OUT[name] = r
    f = lambda x: f"{1000 * x[0]:+.1f} [{1000 * x[1]:+.1f},{1000 * x[2]:+.1f}]"
    L.append(f"- {NM[name][0]} {NM[name][1]}：用户 {f(r['user'])}；" + '；'.join(f"{lab}(k={r[lab][4]}) {f(r[lab])}" for lab in ('b14', 'b30', 'b30s', 'b60', 'b90'))
             + f" → 区间含 0 的块方案 {nonrob}/5：{r['verdict']}")
    cell = lambda x: (f"\\textbf{{{1000 * x[0]:+.1f}}}" if x[1] > 0 or x[2] < 0 else f"{1000 * x[0]:+.1f}") + f"\\,{{\\scriptsize[{1000 * x[1]:+.1f},{1000 * x[2]:+.1f}]}}"
    rows.append(f"{NM[name][0]} & {NM[name][1]} & {cell(r['user'])} & " + ' & '.join(cell(r[lab]) + f"\\,{{\\scriptsize({r[lab][4]})}}" for lab in ('b14', 'b30', 'b30s', 'b60', 'b90')) + ' \\\\')
json.dump(OUT, open(os.path.join(AC, 'ad3.json'), 'w'), indent=1)
open(os.path.join(AC, 'AD3_SUMMARY.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
open(os.path.join(HERE, 'tab_ad3.tex'), 'w').write('\\newcommand{\\ADtabBlocks}{%\n' + '\n'.join(rows) + '}\n')
