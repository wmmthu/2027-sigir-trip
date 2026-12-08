#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 AC-2 / AC-3 / AC-4 汇总（PREREG 阶段 AC，17:09 UTC 推送后运行）。
AC-2：VG、CDs 上 TRIP-decay7 − TRIP-short、TRIP-text-decay7 − TRIP-text、二者 − DecayPop7（未校正）。
AC-3：4 个盲验证类目上 TRIP-text − WindowPop-short、TRIP-text − ID bb（各 Holm 4）；TRIP-short − TRIP-text（未校正）。事后评估，非盲。
AC-4：VG、Movies：(i) 乐观 / 悲观 / top-k 三种 Hit@10，悲观规则下 TRIP-short − WindowPop-short；(ii) 完整事件流下 TRIP − WindowPop；
      两者都把 VG、Movies 的新 p 值代回阶段 Z 的 WindowPop 族（7 项）重做 Holm。回归：VG 默认参数 TRIP-short = 阶段 Z。
输出：results/x/ac/AC_SUMMARY.md、ac_numbers.json、paper/tab_ac.tex（宏 \\ACtabBlind \\ACtabDecay \\ACtabTies）
"""
import os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); RES = os.path.join(ROOT, 'results')
src = open(os.path.join(HERE, 'make_tables_v4.py')).read(); ns = {'__file__': os.path.join(HERE, 'make_tables_v4.py')}
exec(compile(src[:src.index('NUM, R = {}, {}')], 'v4head', 'exec'), ns)
select, select_wp, boot, holm, as4, DS, BUCKETS = (ns[k] for k in ('select', 'select_wp', 'boot', 'holm', 'as4', 'DS', 'BUCKETS'))
xsrc = open(os.path.join(HERE, 'make_tables_x.py')).read(); xns = {'__file__': os.path.join(HERE, 'make_tables_x.py')}
exec(compile(xsrc[:xsrc.index('FAM = {')], 'xhead', 'exec'), xns)
select_decay, absw = xns['select_decay'], xns['absw']
X, Z, E, AA, AC = (os.path.join(RES, *p) for p in (('x',), ('x', 'z'), ('x', 'explore'), ('x', 'aa'), ('x', 'ac')))
W, XB, Y, FIN = os.path.join(RES, 'w'), os.path.join(RES, 'x', 'xb'), os.path.join(RES, 'x', 'y'), os.path.join(RES, 'final')
ld = lambda *p: np.load(os.path.join(*p)); ex = lambda *p: os.path.exists(os.path.join(*p))
OUT, L = {}, ['# 阶段 AC-2 / AC-3 / AC-4（扩大网格；≥365d 报告用户 Hit@10；Δ×1e-3；* = 未校正 95% 区间不含 0；† = Holm）', '']
f = lambda x, h=None: f"{1000 * x[0]:+.1f}{'*' if x[1] > 0 or x[2] < 0 else ''}{'†' if h is not None and h < 0.05 else ''} [{1000 * x[1]:+.1f},{1000 * x[2]:+.1f}]"


def cell(t, h=None):
    mu, lo, hi = (1000 * x for x in t[:3]); s = f'{mu:+.1f}'
    s = f'\\textbf{{{s}}}' if lo > 0 or hi < 0 else s
    return s + ('$^\\dagger$' if h is not None and h < 0.05 else '') + f'\\,{{\\scriptsize[{lo:+.1f},{hi:+.1f}]}}'


# ---------------- AC-3 盲验证类目上的 TRIP-text ----------------
BL = [('office_products', 'Office Products', W), ('pet_supplies', 'Pet Supplies', W), ('cell_phones', 'Cell Phones', XB), ('electronics', 'Electronics', Y)]
B3, rows_b = {}, []
for tag, nm, D in BL:
    if not ex(AC, f'{tag}_textcal1s.npz'):
        print('缺', tag); continue
    zs = ld(Z, f'{tag}_tripshort.npz'); zt = ld(AC, f'{tag}_textcal1s.npz'); tgt = zs['rep_target']; assert (zt['rep_target'] == tgt).all()
    m = zs['rep_bucket'] == '>365d'
    ts, *_ = select(zs); tt, *it = select(zt); wp, wl = select_wp(ld(E, f'{tag}_windowpop_short_rank.npz'), tgt)
    zb = ld(D, f'{tag}_bb1.npz'); assert (zb['rep_target'] == tgt).all(); bb = as4(zb['rep_hit'])[:, 0, 0, 0]
    B3[nm] = dict(n=int(m.sum()), bb=float(bb[m].mean()), wp=float(wp[m].mean()), trip=float(ts[m].mean()), text=float(tt[m].mean()), sel_text=it[:2],
                  d_wp=list(boot((tt[m] - wp[m]).astype(float))), d_bb=list(boot((tt[m] - bb[m]).astype(float))), d_trip=list(boot((ts[m] - tt[m]).astype(float))))
for key in ('d_wp', 'd_bb'):
    for k, h in zip(B3, holm([v[key][3] for v in B3.values()])):
        B3[k]['h_' + key] = h
L.append('## AC-3 盲验证类目上的 TRIP-text（事后评估，非盲）')
for k, v in B3.items():
    L.append(f"- {k}（n={v['n']}）：bb {v['bb']:.4f} WP {v['wp']:.4f} TRIP {v['trip']:.4f} TRIP-text {v['text']:.4f}；TRIP-text − WP {f(v['d_wp'], v['h_d_wp'])}；TRIP-text − bb {f(v['d_bb'], v['h_d_bb'])}；TRIP − TRIP-text {f(v['d_trip'])}")
    rows_b.append(f"{k} & {v['n']:,} & {v['bb']:.4f} & {v['wp']:.4f} & {v['trip']:.4f} & {v['text']:.4f} & {cell(v['d_bb'], v['h_d_bb'])} & {cell(v['d_wp'], v['h_d_wp'])} & {cell(v['d_trip'])} \\\\")
OUT['AC3'] = B3
# ---------------- AC-2 7 天刷新衰减（VG、CDs）----------------
B2, rows_d = {}, []
L += ['', '## AC-2 7 天刷新衰减计数']
for tag, nm in (('video_games', 'Video Games'), ('cds_vinyl', 'CDs \\& Vinyl')):
    if not (ex(AC, f'{tag}_tripdec7.npz') and ex(AC, f'{tag}_textdec7.npz')):
        print('缺', tag, 'decay7'); continue
    zs = ld(Z, f'{tag}_tripshort.npz'); tgt = zs['rep_target']; m = zs['rep_bucket'] == '>365d'
    ts, *_ = select(zs); tt, *_ = select(ld(AA, f'{tag}_textcal1s.npz'))
    td, *itd = select(absw(ld(AC, f'{tag}_tripdec7.npz'))); xd, *ixd = select(absw(ld(AC, f'{tag}_textdec7.npz')))
    dp, h7 = select_decay(ld(X, f'{tag}_decaypop7_rank.npz'), tgt)
    B2[nm] = dict(trip=float(ts[m].mean()), tripdec7=float(td[m].mean()), text=float(tt[m].mean()), textdec7=float(xd[m].mean()), dec7=float(dp[m].mean()),
                  d_trip=list(boot((td[m] - ts[m]).astype(float))), d_text=list(boot((xd[m] - tt[m]).astype(float))),
                  d_td_dp=list(boot((td[m] - dp[m]).astype(float))), d_xd_dp=list(boot((xd[m] - dp[m]).astype(float))), sel=[itd[:2], ixd[:2]])
    v = B2[nm]
    L.append(f"- {nm}: TRIP {v['trip']:.4f} → TRIP-decay7 {v['tripdec7']:.4f}（{f(v['d_trip'])}）；TRIP-text {v['text']:.4f} → TRIP-text-decay7 {v['textdec7']:.4f}（{f(v['d_text'])}）；"
             f"DecayPop7 {v['dec7']:.4f}；TRIP-decay7 − DecayPop7 {f(v['d_td_dp'])}；TRIP-text-decay7 − DecayPop7 {f(v['d_xd_dp'])}")
    rows_d.append(f"{nm} & {v['dec7']:.4f} & {v['trip']:.4f} & {v['tripdec7']:.4f} & {cell(v['d_trip'])} & {v['text']:.4f} & {v['textdec7']:.4f} & {cell(v['d_text'])} \\\\")
OUT['AC2'] = B2
# ---------------- AC-4 并列与完整事件流（VG、Movies）----------------
L += ['', '## AC-4 并列规则与完整事件流']
reg = float((ld(AC, 'video_games_tripshort_reg.npz')['rep_hit'] != ld(Z, 'video_games_tripshort.npz')['rep_hit']).mean()) if ex(AC, 'video_games_tripshort_reg.npz') else None
reg2 = float((ld(AC, 'video_games_tripshort_reg2.npz')['rep_hit'] != ld(Z, 'video_games_tripshort.npz')['rep_hit']).mean()) if ex(AC, 'video_games_tripshort_reg2.npz') else None   # 阶段 AD 修复后
L.append(f"- 回归：VG 默认参数 TRIP-short vs 阶段 Z 逐用户差异：阶段 AC {reg}；阶段 AD（PATCHAD1 之后）{reg2}")


def rank_at(z, key, s, Wd, ws):
    rk = as4(z[key]); bk = z['rep_bucket']; scs = list(z['scales']); wins = list(z['windows']); grid = list(z['grid'])
    si, wi = scs.index(s), wins.index(Wd); out = np.zeros(len(bk), dtype=np.int64)
    for b in BUCKETS:
        out[bk == b] = rk[bk == b, si, wi, grid.index(ws[b])]
    return out


def wp_variant(z, key):
    d = {k: z[k] for k in ('windows', 'val_bucket', 'rep_bucket', 'val_target', 'rep_target')}
    d['val_hit'] = (z[f'val_{key}'] <= 10).astype(np.int8); d['rep_hit'] = (z[f'rep_{key}'] <= 10).astype(np.int8); return d


B4, rows_t, newp = {}, [], {}
zz = json.load(open(os.path.join(Z, 'z_numbers.json')))
for tag, nm, short in (('video_games', 'Video Games', 'VG'), ('movies_tv', 'Movies \\& TV', 'Movies')):
    if not (ex(AC, f'{tag}_tripshort_rank.npz') and ex(AC, f'{tag}_tripshort_fullfix.npz') and ex(E, f'{tag}_windowpop_ac.npz')):
        print('缺', tag, 'AC-4'); continue
    zr = ld(AC, f'{tag}_tripshort_rank.npz'); tgt = zr['rep_target']; m = zr['rep_bucket'] == '>365d'
    hit, s, Wd, ws = select(zr); rk = rank_at(zr, 'rep_rank', s, Wd, ws); rkp = rank_at(zr, 'rep_rankp', s, Wd, ws)
    zw = ld(E, f'{tag}_windowpop_ac.npz'); assert (zw['rep_target'] == tgt).all()
    assert (zw['rep_rank'] == ld(E, f'{tag}_windowpop_short_rank.npz')['rep_rank']).all()      # 回归：乐观名次 = 原 WindowPop-short
    wpo, wl = select_wp(wp_variant(zw, 'rank'), tgt)
    wpp = (zw['rep_rankp'][:, list(zw['windows']).index(wl)] <= 10).astype(np.int8); wlp = wl   # 阶段 AD：固定原选中窗口，只改并列规则（不重新选窗）
    zf = ld(AC, f'{tag}_tripshort_fullfix.npz'); tf, *itf = select(zf); wpf, wlf = select_wp(wp_variant(zw, 'rankF'), tgt)
    t_opt, t_pes = (rk[m] <= 10).astype(float), (rkp[m] <= 10).astype(float)
    B4[short] = dict(trip_topk=float(hit[m].mean()), trip_opt=float(t_opt.mean()), trip_pes=float(t_pes.mean()), disagree_topk_opt=float((hit[m] != (rk[m] <= 10)).mean()),
                     wp_opt=float(wpo[m].mean()), wp_pes=float(wpp[m].mean()), wpL=[wl, wlp, wlf],
                     d_pes=list(boot(t_pes - wpp[m].astype(float))), trip_full=float(tf[m].mean()), wp_full=float(wpf[m].mean()),
                     d_full=list(boot((tf[m] - wpf[m]).astype(float))), sel_full=itf[:2])
    newp[short] = (B4[short]['d_pes'][3], B4[short]['d_full'][3])
# 代回阶段 Z 的 WindowPop 族（7 项）重做 Holm
if newp:
    main = [s_ for s_ in zz if not zz[s_]['blind']]
    for idx, lab in ((0, 'pes'), (1, 'full')):
        ps = [newp[s_][idx] if s_ in newp else zz[s_]['tests']['wp_s'][3] for s_ in main]
        for s_, h in zip(main, holm(ps)):
            if s_ in B4:
                B4[s_]['holm_' + lab] = h
for k, v in B4.items():
    L.append(f"- {k}：TRIP Hit@10 top-k {v['trip_topk']:.4f} / 乐观 {v['trip_opt']:.4f} / 悲观 {v['trip_pes']:.4f}（top-k 与乐观不一致的用户 {v['disagree_topk_opt']:.4%}）；"
             f"WindowPop 乐观 {v['wp_opt']:.4f} / 悲观 {v['wp_pes']:.4f}（选窗 {v['wpL']}）；悲观规则 TRIP − WP {f(v['d_pes'], v.get('holm_pes'))} Holm={v.get('holm_pes', float('nan')):.4f}；"
             f"完整事件流 TRIP {v['trip_full']:.4f} vs WP {v['wp_full']:.4f}，Δ {f(v['d_full'], v.get('holm_full'))} Holm={v.get('holm_full', float('nan')):.4f}")
    NM = {'VG': 'Video Games', 'Movies': 'Movies \\& TV'}
    rows_t.append(f"{NM[k]} & {v['trip_topk']:.4f} & {v['trip_opt']:.4f} & {v['trip_pes']:.4f} & {v['wp_opt']:.4f} & {v['wp_pes']:.4f} & {cell(v['d_pes'], v.get('holm_pes'))} & "
                  f"{v['trip_full']:.4f} & {v['wp_full']:.4f} & {cell(v['d_full'], v.get('holm_full'))} \\\\")
OUT['AC4'] = B4; OUT['regress_vg'] = reg; OUT['regress_vg_after_AD'] = reg2
# 预注册规则
r3a = all(v['h_d_wp'] < 0.05 and v['d_wp'][0] > 0 and v['h_d_bb'] < 0.05 and v['d_bb'][0] > 0 for v in B3.values()) and len(B3) == 4
r3b = [k for k, v in B3.items() if v['d_trip'][1] > 0]
r4 = {k: (v.get('holm_pes', 1) < 0.05, v.get('holm_full', 1) < 0.05) for k, v in B4.items()}
L += ['', '## 预注册解读规则',
      f"- 规则 3：TRIP-text 对 WP 与 bb 在 4 个盲验证类目都 Holm 显著为正：{r3a}；TRIP − TRIP-text 显著为正的盲验证类目：{r3b} → " + ('推荐范围收窄为 7 个开发类目' if len(r3b) >= 2 else '推荐范围不收窄'),
      f"- 规则 4：VG、Movies 对 WindowPop 的判定（原本都 Holm 显著）在悲观并列 / 完整事件流下是否仍显著：{r4}"]
OUT['rules'] = dict(r3a=r3a, r3b=r3b, r4={k: list(v) for k, v in r4.items()})
json.dump(OUT, open(os.path.join(AC, 'ac_numbers.json'), 'w'), indent=1, ensure_ascii=False)
open(os.path.join(AC, 'AC_SUMMARY.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
open(os.path.join(HERE, 'tab_ac.tex'), 'w').write('\\newcommand{\\ACtabBlind}{%\n' + '\n'.join(rows_b) + '}\n\\newcommand{\\ACtabDecay}{%\n' + '\n'.join(rows_d) + '}\n\\newcommand{\\ACtabTies}{%\n' + '\n'.join(rows_t) + '}\n')
