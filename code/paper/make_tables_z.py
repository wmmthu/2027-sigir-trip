#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 Z 汇总（PREREG 阶段 Z，公开仓库 [anonymized public repository] commit 6fe1847b / 47c074c6 后运行）。
TRIP-short、WindowPop-short、ID+pop-short：窗口网格 {7,14,30,60,90,180}，V2 规则（make_tables_v4.select / select_wp）在选择半边选。
主检验：TRIP-short − WindowPop-short；族 1 = 7 个原类目（Holm 7），族 2 = 盲验证类目（Holm，按已有类目数）。
次要：TRIP-short − ID bb（同族划分 Holm）、TRIP-short − TRIP（描述）、30 天块 bootstrap。
回归：扩大网格中 L∈{30,60,90,180} 的切片必须与原 trip1 / bb1 网格逐用户一致。
输出：results/x/z/Z_SUMMARY.md、z_numbers.json、paper/tab_z.tex（宏 \\ZtabZmain、\\ZtabZblind、\\ZtabZcmp）"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
src = open(os.path.join(HERE, 'make_tables_v4.py')).read(); ns = {'__file__': os.path.join(HERE, 'make_tables_v4.py')}
exec(compile(src[:src.index('# ---------- 统计与表')], 'v4', 'exec'), ns)
R, select, select_wp, boot, holm, as4, tex_ci = (ns[k] for k in ('R', 'select', 'select_wp', 'boot', 'holm', 'as4', 'tex_ci'))
csrc = open(os.path.join(HERE, 'cluster_boot.py')).read(); cns = {'__file__': os.path.join(HERE, 'cluster_boot.py')}
exec(compile(csrc[:csrc.index('OUT, rows, L =')], 'cb', 'exec'), cns)
Z = os.path.join(ROOT, 'results', 'x', 'z'); E = os.path.join(ROOT, 'results', 'x', 'explore')
W = os.path.join(ROOT, 'results', 'w'); XB = os.path.join(ROOT, 'results', 'x', 'xb'); XY = os.path.join(ROOT, 'results', 'x', 'y')
MAIN = [(t, n, s) for t, n, s in ns['DS']]
BLIND = [('office_products', 'Office Products', 'Office', W), ('pet_supplies', 'Pet Supplies', 'Pet', W), ('cell_phones', 'Cell Phones', 'Cell', XB),
         ('electronics', 'Electronics', 'Electronics', XY)]


def regress(zs, zo):
    a, b = as4(zs['rep_hit']), as4(zo['rep_hit'])
    ws = list(zs['windows']); idx = [ws.index(w) for w in zo['windows']]
    return float((a[:, :, idx, :] != b).mean())


FIG = {}
OUT, L = {}, ['# 阶段 Z：扩大窗口网格 {7,14,30,60,90,180}（报告半边 ≥365d Hit@10；Δ×1e-3）', '']
for tag, name, short, *rest in MAIN + BLIND:
    blind = bool(rest); D = rest[0] if rest else None
    p = os.path.join(Z, f'{tag}_tripshort.npz')
    if not os.path.exists(p):
        continue
    zs = np.load(p); tgt = zs['rep_target']; m = zs['rep_bucket'] == '>365d'
    zo = np.load(os.path.join(D, f'{tag}_trip1.npz') if blind else os.path.join(ROOT, 'results', 'v', f'{tag}_trip1.npz'))
    zbo = np.load(os.path.join(D, f'{tag}_bb1.npz') if blind else os.path.join(ROOT, 'results', 'v', f'{tag}_bb1.npz'))
    S, info = {}, {}
    S['trip_s'], *info['trip_s'] = select(zs); S['trip'], *info['trip'] = select(zo)
    S['wp_s'], info['wp_s'] = select_wp(np.load(os.path.join(E, f'{tag}_windowpop_short_rank.npz')), tgt)
    wpo = np.load(os.path.join(D, f'{tag}_windowpop_rank.npz') if blind else os.path.join(ROOT, 'results', 'v', f'{tag}_windowpop_q0.7.npz'))
    S['wp'], info['wp'] = select_wp(wpo, tgt)
    S['bb'] = as4(zbo['rep_hit'])[:, 0, 0, 0] if blind else R[tag]['S']['bb']
    S['nopop'], *info['nopop'] = select(zo, 'g0')
    reg = {'trip': regress(zs, zo)}
    pb = os.path.join(Z, f'{tag}_idpopshort.npz')
    if os.path.exists(pb):
        zb = np.load(pb); S['idpop_s'], *info['idpop_s'] = select(zb); reg['idpop'] = regress(zb, zbo)
    if not blind:
        for k in ('dgzero', 'globalpop'):
            S[k] = R[tag]['S'][k]
    assert (zo['rep_target'] == tgt).all()
    H = {k: v[m].astype(float) for k, v in S.items()}
    t, tg2, t0 = cns['rep_times'](tag); assert (tg2 == tgt).all(); cl = ((t[m] - t0) // (30 * 86400)).astype(int)
    T = {'wp_s': boot(H['trip_s'] - H['wp_s']), 'bb': boot(H['trip_s'] - H['bb']), 'trip': boot(H['trip_s'] - H['trip'])}
    C = {k: cns['cboot'](H['trip_s'] - H[k2], cl) for k, k2 in (('wp_s', 'wp_s'), ('bb', 'bb'))}
    FIG[short] = {k: boot(H[k]) for k in ('trip_s', 'wp_s', 'bb')}
    OUT[short] = dict(name=name, blind=blind, n=int(m.sum()), hit={k: float(v.mean()) for k, v in H.items()}, info=info, tests=T, c30=C, regress=reg)
for fam in (False, True):
    ks = [s for s in OUT if OUT[s]['blind'] == fam]
    for key in ('wp_s', 'bb'):
        hp = holm([OUT[s]['tests'][key][3] for s in ks])
        for s, h in zip(ks, hp):
            OUT[s].setdefault('holm', {})[key] = h
rows_m, rows_b, rows_c = [], [], []
for s, o in OUT.items():
    h, T, hm = o['hit'], o['tests'], o['holm']
    L.append(f"## {s}（n={o['n']}，回归差异 {o['regress']}）：TRIP-short {h['trip_s']:.4f}（{o['info']['trip_s'][:2]}）| WP-short {h['wp_s']:.4f}（L={o['info']['wp_s']}）| ID+pop-short {h.get('idpop_s', float('nan')):.4f} | TRIP(原网格) {h['trip']:.4f} | WP(原) {h['wp']:.4f} | bb {h['bb']:.4f}")
    for k in T:
        L.append(f"   TRIP-short − {k}: {1000*T[k][0]:+.1f} [{1000*T[k][1]:+.1f},{1000*T[k][2]:+.1f}] p={T[k][3]:.4f}" + (f" Holm={hm[k]:.4f}" if k in hm else '')
                 + (f" | c30 [{1000*o['c30'][k][1]:+.1f},{1000*o['c30'][k][2]:+.1f}]" if k in o['c30'] else ''))
    rel = round(h['trip_s'], 4) / round(h['bb'], 4) - 1
    dbb = tex_ci(T['bb'], rel=rel, hs=hm['bb'] < 0.05); dwp = tex_ci(T['wp_s'], hs=hm['wp_s'] < 0.05)
    ip = f"{h['idpop_s']:.4f}" if 'idpop_s' in h else '---'
    if o['blind']:
        rows_b.append(f"{o['name']} & {o['n']:,} & {h['bb']:.4f} & {h['wp_s']:.4f} & {ip} & {h['nopop']:.4f} & {h['trip_s']:.4f} & {dbb} & {dwp} \\\\")
    else:
        tcp = os.path.join(ROOT, 'results', 'x', 'aa', f"{[t for t, n, sh in MAIN if sh == s][0]}_textcal1s.npz")   # 评审 12 / 用户：主表加校准纯文本 SASRec+pop（阶段 AA，种子 1）
        if os.path.exists(tcp):
            ztc = np.load(tcp); tc = f"{select(ztc)[0][ztc['rep_bucket'] == '>365d'].mean():.4f}"
        else:
            tc = '---'
        rows_m.append(f"{o['name']} & {h['bb']:.4f} & {h['dgzero']:.4f} & {h['wp_s']:.4f} & {ip} & {h['nopop']:.4f} & {h['trip_s']:.4f} & {tc} & {dbb} & {dwp} \\\\")
    d = T['trip']
    rows_c.append(f"{o['name']} & {o['info']['wp']} & {h['wp']:.4f} & {o['info']['wp_s']} & {h['wp_s']:.4f} & {o['info']['trip'][1]} & {h['trip']:.4f} & {o['info']['trip_s'][1]} & {h['trip_s']:.4f} & "
                  + tex_ci(d) + ' \\\\')
open(os.path.join(HERE, 'tab_z.tex'), 'w').write(''.join(f'\\newcommand{{\\ZtabZ{k}}}{{%\n' + '\n'.join(v) + '}\n' for k, v in (('main', rows_m), ('blind', rows_b), ('cmp', rows_c))))
cnt = sum(1 for s, o in OUT.items() if not o['blind'] and o['holm']['wp_s'] < 0.05 and o['tests']['wp_s'][0] > 0)
neg = [s for s, o in OUT.items() if o['holm']['wp_s'] < 0.05 and o['tests']['wp_s'][0] < 0]
L.append(f"\n解读规则：族 1 中 TRIP-short Holm 显著优于 WindowPop-short 的类目数 = {cnt}；WindowPop-short Holm 显著更好的类目：{neg or '无'}")
json.dump(OUT, open(os.path.join(Z, 'z_numbers.json'), 'w'), indent=1, ensure_ascii=False)
open(os.path.join(Z, 'Z_SUMMARY.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))

# 评审 11：扩大网格的选中超参、原始命中数、30 天块区间（† = 块 bootstrap p 在各族各列内 Holm < 0.05；宏 \\ZtabZhyp）
NMZ = dict(VG='Video Games', CDs='CDs \\& Vinyl', Movies='Movies \\& TV', Kindle='Kindle Store', Grocery='Grocery', Toys='Toys \\& Games',
           Sports='Sports \\& Outdoors', Office='Office Products', Pet='Pet Supplies', Cell='Cell Phones', Electronics='Electronics')
for fam in (False, True):
    ks = [s_ for s_ in OUT if OUT[s_]['blind'] == fam]
    for key in ('wp_s', 'bb'):
        for s_, h_ in zip(ks, holm([OUT[s_]['c30'][key][3] for s_ in ks])):
            OUT[s_].setdefault('holm_c30', {})[key] = h_
def ccz(x, h_):
    mu, lo, hi = (1000 * v for v in x[:3]); t_ = f'{mu:+.1f}'
    if lo > 0 or hi < 0: t_ = f'\\textbf{{{t_}}}'
    if h_ < 0.05: t_ += '$^\\dagger$'
    return t_ + f'\\,{{\\scriptsize[{lo:+.1f},{hi:+.1f}]}}'
rows_h = []
for s_, o in OUT.items():
    sc, Lw, ws_ = o['info']['trip_s'][:3]; n_ = o['n']; h = o['hit']
    rows_h.append(f"{NMZ[s_]} & {sc:g} & {Lw} & {ws_['short']:g} & {ws_['>365d']:g} & {o['info']['wp_s']} & {n_:,} & {round(h['trip_s'] * n_):,} & {round(h['wp_s'] * n_):,} & {round(h['bb'] * n_):,} & "
                  f"{o['c30']['bb'][4]} & {ccz(o['c30']['bb'], o['holm_c30']['bb'])} & {ccz(o['c30']['wp_s'], o['holm_c30']['wp_s'])} \\\\")
    if s_ == 'Sports': rows_h.append('\\midrule')
open(os.path.join(HERE, 'tab_z.tex'), 'a').write('\\newcommand{\\ZtabZhyp}{%\n' + '\n'.join(rows_h) + '}\n')
json.dump(OUT, open(os.path.join(Z, 'z_numbers.json'), 'w'), indent=1, ensure_ascii=False)

# 图：主表同口径（扩大网格）的 ≥365d Hit@10（95% 区间）；与 make_tables_v4.py 的 fig_v4_main 同样式，只换数据
plt = ns['plt']; tags_ = [s_ for s_ in FIG if not OUT[s_]['blind']]
series = [('trip_s', 'TRIP', '#2a78d6'), ('wp_s', 'WindowPop (non-personalized)', '#eb6834'), ('bb', 'ID-only backbone', '#1baf7a')]
fig, ax = plt.subplots(figsize=(7.2, 2.5)); xs = np.arange(len(tags_)); wd = 0.26
for j, (k, lab, col) in enumerate(series):
    st = [FIG[t][k] for t in tags_]
    ax.bar(xs + (j - 1) * wd, [x[0] for x in st], 0.24, color=col, edgecolor='none', label=lab,
           yerr=[[x[0] - x[1] for x in st], [x[2] - x[0] for x in st]], error_kw=dict(lw=0.6, capsize=1.5, ecolor='#444444'))
ax.set_xticks(xs); ax.set_xticklabels(tags_, fontsize=8)
ax.set_ylabel('$\\geq$365d Hit@10', fontsize=8); ax.tick_params(axis='y', labelsize=7.5)
ax.grid(axis='y', ls=':', alpha=0.35, color='#999999'); ax.set_axisbelow(True)
for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
ax.legend(fontsize=7, ncol=3, frameon=False, loc='upper right'); fig.tight_layout()
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(HERE, 'figs', f'fig_z_main.{ext}'), bbox_inches='tight', dpi=200)
