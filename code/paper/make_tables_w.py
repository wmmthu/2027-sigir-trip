#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 W 汇总（PREREG 阶段 W，评审 08 的补充实验）。选择规则与 V2 完全相同（复用 make_tables_v4.py 的 select / select_wp / boot / holm）。
W-A 新类目盲验证；W-B 指标敏感性（名次）；W-C 校准变体；W-D GRU4Rec；W-E ID dropout。
输入: results/w/*（新运行）、results/v/*（V2 网格）、results/v/v2_numbers.json（V2 已选超参）
输出: paper/tab_w_*.tex（宏 \\Ytab*）、results/w/W_SUMMARY.md、results/w/w_numbers.json
"""
import os, re, json, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
src = open(os.path.join(HERE, 'make_tables_v4.py')).read()
ns = {'__file__': os.path.join(HERE, 'make_tables_v4.py')}
exec(compile(src[:src.index('NUM, R = {}, {}')], 'make_tables_v4_head', 'exec'), ns)
select, select_wp, boot, holm, tex_ci, as4, BUCKETS, NS, DS = (ns[k] for k in ('select', 'select_wp', 'boot', 'holm', 'tex_ci', 'as4', 'BUCKETS', 'NS', 'DS'))
V = os.path.join(ROOT, 'results', 'v'); W = os.path.join(ROOT, 'results', 'w'); FIN = os.path.join(ROOT, 'results', 'final')
NEW = [('office_products', 'Office Products', 'Office'), ('pet_supplies', 'Pet Supplies', 'Pet')]
V2 = json.load(open(os.path.join(V, 'v2_numbers.json')))
L = ['# 阶段 W 汇总（报告半边 ≥365d；Δ ×1e-3；* = 95% 区间不含 0；† = Holm 显著）', '']
OUT, rows = {}, {}


def load(p):
    return np.load(p) if os.path.exists(p) else None


def val_score(z, mode='two'):
    """与 select 同规则，返回选中配置在 val 非 short 桶上的均值（用于在 dropout 之间选择）。"""
    rep, s, Wd, ws = select(z, mode)
    vh, vb = as4(z['val_hit']), z['val_bucket']
    scs = list(z['scales']) if 'scales' in z else [1.0]; wins = list(z['windows']) if 'windows' in z else [90]; grid = list(z['grid'])
    si, wi = scs.index(s), wins.index(Wd)
    return float(np.mean([vh[vb == b, si, wi, grid.index(ws[b])].mean() for b in NS]))


def restrict_s(z, s):
    """只保留校准倍数 s 的切片（用于固定 s=1 与 oracle）。"""
    si = list(z['scales']).index(s)
    d = {k: z[k] for k in z.files}
    d['val_hit'] = as4(z['val_hit'])[:, [si]]; d['rep_hit'] = as4(z['rep_hit'])[:, [si]]; d['scales'] = np.array([s])
    return d


def star(t, h=None):
    m = f'{1000 * t[0]:+.1f}'
    if t[1] > 0 or t[2] < 0:
        m = f'\\textbf{{{m}}}'
    if h is not None and h < 0.05:
        m += '$^\\dagger$'
    return m


def wmac(f, key, rr):
    open(os.path.join(HERE, f), 'w').write('\\newcommand{\\%s}{%%\n' % key + '\n'.join(rr) + '}\n')


# ---------------- W-A 新类目盲验证 ----------------
A = {}
for tag, name, short in NEW:
    Z = {k: load(os.path.join(W, f'{tag}_{k}.npz')) for k in ('trip1', 'bb1', 'nocalib1', 'static1')}
    wpz = load(os.path.join(W, f'{tag}_windowpop_rank.npz'))
    if Z['trip1'] is None or Z['bb1'] is None or wpz is None:
        L.append(f'## W-A {short}: 未完成'); continue
    tgt = Z['trip1']['rep_target']; bk = Z['trip1']['rep_bucket']; m = bk == '>365d'
    for k, z in Z.items():
        if z is not None:
            assert (z['rep_target'] == tgt).all(), (tag, k)
    S, info = {}, {}
    S['trip'], *info['trip'] = select(Z['trip1'])
    S['bb'] = as4(Z['bb1']['rep_hit'])[:, 0, 0, 0]
    S['idpop'], *info['idpop'] = select(Z['bb1'])
    S['nopop'], *info['nopop'] = select(Z['trip1'], 'g0')
    if Z['nocalib1'] is not None:
        S['nocalib'], *info['nocalib'] = select(Z['nocalib1'])
    if Z['static1'] is not None:
        S['static'], *info['static'] = select(Z['static1'])
    S['windowpop'], info['windowpop'] = select_wp(wpz, tgt)
    H = {k: v[m].astype(float) for k, v in S.items()}
    new = ~np.isin(tgt.astype(np.int64), np.load(os.path.join(ROOT, 'results', 'text', f'{tag}_preT_seen.npy')))
    A[tag] = dict(name=name, short=short, S=S, H=H, info=info, m=m, bk=bk, new=new[m])
    # 表 1 同口径的数据统计
    g = lambda f, pat: re.search(pat, open(f, errors='ignore').read())
    tc = g(os.path.join(W, f'{tag}_vs_bb_train.log'), r'train (\d+)->(\d+) \(<T\), test (\d+)->(\d+)')
    cold = g(os.path.join(W, f'{tag}_trip1.log'), r'cold items (\d+)')
    nr = g(os.path.join(W, f'{tag}_trip1.log'), r'warm ([\d.]+) / cold\(text-only\) ([\d.]+)')
    cov = g(f'/workspace/data/deltagate/text_{tag}_coverage.txt', r'coverage ([\d.]+)')
    ratio = float(nr.group(2)) / float(nr.group(1))
    rows.setdefault('newdata', []).append(f'{name} & {int(tc.group(2)):,} & {int(tc.group(4)):,} & {int(m.sum()):,} & {new[m].mean():.0%} & '
                                          f'{int(cold.group(1)):,} & {ratio:.2f} & {float(cov.group(1)):.1%} \\\\'.replace('%', '\\%'))
    A[tag]['data'] = dict(train=int(tc.group(2)), test=int(tc.group(4)), n365=int(m.sum()), new_share=float(new[m].mean()), cold=int(cold.group(1)), norm_ratio=ratio, cov=float(cov.group(1)))
mt, at = [], []
for tag in A:
    r = A[tag]; H = r['H']
    r['d_bb'] = boot(H['trip'] - H['bb']); r['d_wp'] = boot(H['trip'] - H['windowpop']); mt += [r['d_bb'][3], r['d_wp'][3]]
    r['abl'] = {k: boot(H['trip'] - H[k]) for k in ('idpop', 'nocalib', 'nopop', 'static') if k in H}; at += [r['abl'][k][3] for k in r['abl']]
hm, ha = holm(mt), holm(at); ai = 0; rows['newcat'] = []
for i, tag in enumerate(A):
    r = A[tag]; H = r['H']; s_, W_, ws_ = r['info']['trip']
    ok_bb = hm[2 * i] < 0.05 and r['d_bb'][0] > 0; ok_wp = hm[2 * i + 1] < 0.05 and r['d_wp'][0] > 0
    neg = (hm[2 * i] < 0.05 and r['d_bb'][0] < 0) or (hm[2 * i + 1] < 0.05 and r['d_wp'][0] < 0)
    r['verdict'] = 'confirmed' if (ok_bb and ok_wp) else ('refuted' if neg else 'inconclusive')
    abl = []
    for k in ('idpop', 'nocalib', 'nopop', 'static'):
        if k in r['abl']:
            abl.append(tex_ci(r['abl'][k], hs=ha[ai] < 0.05)); ai += 1
        else:
            abl.append('—')
    r['abl_tex'] = abl
    rel = round(H['trip'].mean(), 4) / max(1e-9, round(H['bb'].mean(), 4)) - 1
    rows['newcat'].append(f'{r["name"]} & {int(r["m"].sum()):,} & {H["bb"].mean():.4f} & {H["windowpop"].mean():.4f} & {H["idpop"].mean():.4f} & {H["nopop"].mean():.4f} & {H["trip"].mean():.4f} & '
                          f'{tex_ci(r["d_bb"], rel=rel, hs=hm[2 * i] < 0.05)} & {tex_ci(r["d_wp"], hs=hm[2 * i + 1] < 0.05)} \\\\')
    rows.setdefault('newabl', []).append(f'{r["name"]} & {W_} & {s_:g} & {ws_["short"]:g} & {ws_[">365d"]:g} & {r["info"]["windowpop"]} & ' + ' & '.join(abl) + ' \\\\')
    OUT.setdefault('A', {})[r['short']] = dict(hit={k: float(v.mean()) for k, v in H.items()}, all_users={k: float(v.mean()) for k, v in r['S'].items()},
                                              d_bb=r['d_bb'], d_wp=r['d_wp'], holm=(hm[2 * i], hm[2 * i + 1]), verdict=r['verdict'], n=int(r['m'].sum()),
                                              info={k: v for k, v in r['info'].items()}, abl=r['abl'], rel=rel, data=r['data'],
                                              sub={sg: {k: float(H[k][mk].mean()) for k in ('bb', 'idpop', 'windowpop', 'nopop', 'trip')} for sg, mk in (('new', r['new']), ('seen', ~r['new']))})
    L.append(f"## W-A {r['short']}: 判定 {r['verdict']} | TRIP {H['trip'].mean():.4f}（L={W_}, s={s_:g}, w={ws_['short']:g}/{ws_['>365d']:g}）| ID bb {H['bb'].mean():.4f} | WindowPop {H['windowpop'].mean():.4f}（L={r['info']['windowpop']}）"
             f" | Δbb {1000 * r['d_bb'][0]:+.1f} [{1000 * r['d_bb'][1]:+.1f},{1000 * r['d_bb'][2]:+.1f}] Holm {hm[2 * i]:.3f} | ΔWP {1000 * r['d_wp'][0]:+.1f} [{1000 * r['d_wp'][1]:+.1f},{1000 * r['d_wp'][2]:+.1f}] Holm {hm[2 * i + 1]:.3f}")
    L.append('  消融: ' + ', '.join(f"{k} {1000 * v[0]:+.1f}{'*' if (v[1] > 0 or v[2] < 0) else ''}" for k, v in r['abl'].items())
             + f" | 全体用户 TRIP {r['S']['trip'].mean():.4f} bb {r['S']['bb'].mean():.4f} WP {r['S']['windowpop'].mean():.4f}"
             + f" | 新物品占比 {r['data']['new_share']:.0%}；新物品 TRIP {H['trip'][r['new']].mean():.4f} WP {H['windowpop'][r['new']].mean():.4f}；已见 TRIP {H['trip'][~r['new']].mean():.4f} bb {H['bb'][~r['new']].mean():.4f}")

# ---------------- W-B 指标敏感性 ----------------
def metrics(rank):
    rank = rank.astype(float)
    return {'Hit@5': (rank <= 5).astype(float), 'Hit@10': (rank <= 10).astype(float), 'Hit@20': (rank <= 20).astype(float),
            'NDCG@10': np.where(rank <= 10, 1 / np.log2(rank + 1), 0.0), 'NDCG@20': np.where(rank <= 20, 1 / np.log2(rank + 1), 0.0)}


def rank_at(z, half, s, Wd, ws):
    rk = as4(z[f'{half}_rank']); bk = z[f'{half}_bucket']
    scs = list(z['scales']) if 'scales' in z else [1.0]; wins = list(z['windows']); grid = list(z['grid'])
    si, wi = scs.index(s), wins.index(Wd); out = np.zeros(len(bk), dtype=np.int64)
    for b in BUCKETS:
        out[bk == b] = rk[bk == b, si, wi, grid.index(ws[b])]
    return out


MET = ['Hit@5', 'Hit@20', 'NDCG@10', 'NDCG@20']; rows['metrics'] = []; bsum = {}
for tag, name, short in DS + NEW:
    zt, zb, zw = (load(os.path.join(W, f'{tag}_{k}.npz')) for k in ('trip1', 'bb1', 'windowpop_rank'))
    if zt is None or zb is None or zw is None or 'rep_rank' not in zt:
        continue
    if short in V2:
        it, ip, iw = V2[short]['info']['trip'], V2[short]['info']['idpop'], V2[short]['info']['windowpop']
    elif short in OUT.get('A', {}):
        it, ip, iw = OUT['A'][short]['info']['trip'], OUT['A'][short]['info']['idpop'], OUT['A'][short]['info']['windowpop']
    else:
        continue
    m = zt['rep_bucket'] == '>365d'
    R_ = {'trip': rank_at(zt, 'rep', *it), 'bb': rank_at(zb, 'rep', 1.0, int(zb['windows'][0]), {b: 0.0 for b in BUCKETS}),
          'idpop': rank_at(zb, 'rep', *ip), 'windowpop': zw['rep_rank'][:, list(zw['windows']).index(iw)]}
    assert (zw['rep_target'] == zt['rep_target']).all()
    M = {k: metrics(v[m]) for k, v in R_.items()}
    h10 = M['trip']['Hit@10'].mean(); ref = V2[short]['hit']['trip'] if short in V2 else OUT['A'][short]['hit']['trip']
    cells = []; bsum[short] = {}
    for met in MET:
        dbb = boot(M['trip'][met] - M['bb'][met]); dwp = boot(M['trip'][met] - M['windowpop'][met])
        bsum[short][met] = dict(trip=float(M['trip'][met].mean()), bb=float(M['bb'][met].mean()), wp=float(M['windowpop'][met].mean()),
                               idpop=float(M['idpop'][met].mean()), d_bb=dbb, d_wp=dwp)
        cells.append(f'{M["trip"][met].mean():.4f}\\,{{\\scriptsize {star(dbb)}/{star(dwp)}}}')
    rows['metrics'].append(f'{name} & ' + ' & '.join(cells) + ' \\\\')
    L.append(f'## W-B {short}: Hit@10(名次) {h10:.4f} vs 主表 {ref:.4f} | ' + ' | '.join(
        f"{met} TRIP {v['trip']:.4f} bb {v['bb']:.4f} WP {v['wp']:.4f} Δbb {1000 * v['d_bb'][0]:+.1f}{'*' if v['d_bb'][1] > 0 or v['d_bb'][2] < 0 else ''} ΔWP {1000 * v['d_wp'][0]:+.1f}{'*' if v['d_wp'][1] > 0 or v['d_wp'][2] < 0 else ''}"
        for met, v in bsum[short].items()))
OUT['B'] = bsum

# ---------------- W-C 校准变体 ----------------
rows['calib'] = []; csum = {}
for tag, name, short in DS:
    zt, zn, zm = (load(os.path.join(V, f'{tag}_trip1.npz')), load(os.path.join(V, f'{tag}_nocalib1.npz')), load(os.path.join(W, f'{tag}_median1.npz')))
    if zt is None or zm is None:
        continue
    m = zt['rep_bucket'] == '>365d'
    trip, s_sel, *_ = select(zt); s1, *_ = select(restrict_s(zt, 1.0)); med, s_med, *_ = select(zm); noc, *_ = select(zn)
    orc = []
    for s in zt['scales']:
        r_, *_ = select(restrict_s(zt, float(s))); orc.append((float(r_[m].mean()), float(s)))
    o_val, o_s = max(orc)
    H = {'trip': trip[m].astype(float), 's1': s1[m].astype(float), 'median': med[m].astype(float), 'nocalib': noc[m].astype(float)}
    d = {k: boot(H['trip'] - H[k]) for k in ('nocalib', 's1', 'median')}
    csum[short] = dict(hit={k: float(v.mean()) for k, v in H.items()}, s_sel=s_sel, s_med=s_med, oracle=o_val, oracle_s=o_s, d=d)
    rows['calib'].append(f'{name} & {H["nocalib"].mean():.4f} & {H["s1"].mean():.4f} & {H["median"].mean():.4f} ({s_med:g}) & {H["trip"].mean():.4f} ({s_sel:g}) & {o_val:.4f} ({o_s:g}) & '
                         + ' & '.join(tex_ci(d[k]) for k in ('nocalib', 's1', 'median')) + ' \\\\')
    L.append(f"## W-C {short}: 不校准 {H['nocalib'].mean():.4f} | s=1 {H['s1'].mean():.4f} | 中位数×s {H['median'].mean():.4f}(s={s_med:g}) | TRIP {H['trip'].mean():.4f}(s={s_sel:g}) | oracle {o_val:.4f}(s={o_s:g}) | "
             + ', '.join(f"TRIP−{k} {1000 * v[0]:+.1f}{'*' if v[1] > 0 or v[2] < 0 else ''}" for k, v in d.items()))
OUT['C'] = csum

# ---------------- W-D GRU4Rec ----------------
G = {}
for tag, name, short in DS:
    zt, zb = load(os.path.join(W, f'{tag}_grutrip1.npz')), load(os.path.join(W, f'{tag}_grubb1.npz'))
    wpz = load(os.path.join(V, f'{tag}_windowpop_q0.7.npz'))
    if zt is None or zb is None:
        continue
    tgt = zt['rep_target']; m = zt['rep_bucket'] == '>365d'; assert (zb['rep_target'] == tgt).all()
    S, info = {}, {}
    S['trip'], *info['trip'] = select(zt); S['bb'] = as4(zb['rep_hit'])[:, 0, 0, 0]; S['idpop'], *info['idpop'] = select(zb)
    S['nopop'], *info['nopop'] = select(zt, 'g0'); S['windowpop'], info['windowpop'] = select_wp(wpz, tgt)
    G[tag] = dict(name=name, short=short, S=S, info=info, H={k: v[m].astype(float) for k, v in S.items()})
mt, at = [], []
for tag in G:
    r = G[tag]; H = r['H']
    r['d_bb'] = boot(H['trip'] - H['bb']); r['d_wp'] = boot(H['trip'] - H['windowpop']); mt += [r['d_bb'][3], r['d_wp'][3]]
    r['abl'] = {k: boot(H['trip'] - H[k]) for k in ('idpop', 'nopop')}; at += [r['abl'][k][3] for k in ('idpop', 'nopop')]
hg, hga = holm(mt), holm(at); rows['gru'] = []; gsum = {}
for i, tag in enumerate(G):
    r = G[tag]; H = r['H']; s_, W_, ws_ = r['info']['trip']
    rel = round(H['trip'].mean(), 4) / max(1e-9, round(H['bb'].mean(), 4)) - 1
    sas = V2[r['short']]['hit']['trip']
    rows['gru'].append(f'{r["name"]} & {H["bb"].mean():.4f} & {H["idpop"].mean():.4f} & {H["nopop"].mean():.4f} & {H["trip"].mean():.4f} & {sas:.4f} & '
                       f'{star(r["d_bb"], hg[2 * i])} ({rel:+.0%}) & {star(r["d_wp"], hg[2 * i + 1])} & '.replace('%', '\\%') +
                       f'{star(r["abl"]["idpop"], hga[2 * i])} & {star(r["abl"]["nopop"], hga[2 * i + 1])} \\\\')
    gsum[r['short']] = dict(hit={k: float(v.mean()) for k, v in H.items()}, all_users={k: float(v.mean()) for k, v in r['S'].items()},
                            d_bb=r['d_bb'], d_wp=r['d_wp'], holm=(hg[2 * i], hg[2 * i + 1]), abl=r['abl'], holm_abl=(hga[2 * i], hga[2 * i + 1]),
                            info=r['info'], rel=rel, sasrec_trip=sas)
    L.append(f"## W-D {r['short']} (GRU4Rec): TRIP {H['trip'].mean():.4f}（L={W_}, s={s_:g}）| ID GRU {H['bb'].mean():.4f} | ID+pop {H['idpop'].mean():.4f} | text+cal {H['nopop'].mean():.4f} | WP {H['windowpop'].mean():.4f} | SASRec-TRIP {sas:.4f}"
             f" | Δbb {1000 * r['d_bb'][0]:+.1f} Holm {hg[2 * i]:.3f} | ΔWP {1000 * r['d_wp'][0]:+.1f} Holm {hg[2 * i + 1]:.3f} | 去文本 {1000 * r['abl']['idpop'][0]:+.1f} 去热门 {1000 * r['abl']['nopop'][0]:+.1f}"
             f" | 全体 TRIP {r['S']['trip'].mean():.4f} ID {r['S']['bb'].mean():.4f}")
OUT['D'] = gsum

# ---------------- W-E ID dropout ----------------
rows['dropout'] = []; esum = {}
for tag, name, short in DS:
    zz = {p: load(os.path.join(V, f'{tag}_trip1.npz')) if p == 0.3 else load(os.path.join(W, f'{tag}_drop{p}_trip.npz')) for p in (0.1, 0.3, 0.5)}
    if any(z is None for z in zz.values()):
        continue
    m = zz[0.3]['rep_bucket'] == '>365d'
    sel = {p: select(z) for p, z in zz.items()}; vs = {p: val_score(z) for p, z in zz.items()}
    H = {p: sel[p][0][m].astype(float) for p in zz}
    d = {p: boot(H[0.3] - H[p]) for p in (0.1, 0.5)}
    pick = max(vs, key=lambda p: (round(vs[p], 12), -abs(p - 0.3)))
    esum[short] = dict(hit={str(p): float(v.mean()) for p, v in H.items()}, val=vs, pick=pick, d={str(p): v for p, v in d.items()})
    rows['dropout'].append(f'{name} & {H[0.1].mean():.4f} & {H[0.3].mean():.4f} & {H[0.5].mean():.4f} & {tex_ci(d[0.1])} & {tex_ci(d[0.5])} & {pick:g} \\\\')
    L.append(f"## W-E {short}: dropout 0.1 {H[0.1].mean():.4f} | 0.3 {H[0.3].mean():.4f} | 0.5 {H[0.5].mean():.4f} | 0.3−0.1 {1000 * d[0.1][0]:+.1f}{'*' if d[0.1][1] > 0 or d[0.1][2] < 0 else ''}"
             f" | 0.3−0.5 {1000 * d[0.5][0]:+.1f}{'*' if d[0.5][1] > 0 or d[0.5][2] < 0 else ''} | val 半边会选 {pick}")
OUT['E'] = esum

for f, k, rr in (('tab_w_newdata.tex', 'YtabNewdata', rows.get('newdata', [])), ('tab_w_newcat.tex', 'YtabNewcat', rows.get('newcat', [])), ('tab_w_newabl.tex', 'YtabNewabl', rows.get('newabl', [])),
                 ('tab_w_metrics.tex', 'YtabMetrics', rows['metrics']), ('tab_w_calib.tex', 'YtabCalib', rows['calib']),
                 ('tab_w_gru.tex', 'YtabGru', rows['gru']), ('tab_w_dropout.tex', 'YtabDropout', rows['dropout'])):
    wmac(f, k, rr)
os.makedirs(W, exist_ok=True)
json.dump(OUT, open(os.path.join(W, 'w_numbers.json'), 'w'), indent=1, default=str)
open(os.path.join(W, 'W_SUMMARY.md'), 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
