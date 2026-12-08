#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 Y 盲验证判定（PREREG 阶段 Y，公开仓库 [anonymized public repository] 07:51 UTC 推送）。代码 = make_tables_xb.py 只改类目/目录/输出名；选择规则与检验、判定完全相同。
4 项检验同族 Holm：(1) TRIP − ID bb；(2) TRIP − WindowPop；(3) TRIP − ID+pop（去文本）；(4) TRIP − 去校准。
判定：(1)(2) 均 Holm 显著为正 → 主结论确认；任一显著为负 → 反驳；其余不确定。(3) → 文本通路确认/反驳/不确定；(4) → 校准同理。
另报告 ≥365d 新物品目标子组 Hit@10（不检验）、静态热门与去热门项（描述）、30 天回流块聚类区间（次要）。
输出：results/x/y/Y_SUMMARY.md、results/x/y/y_numbers.json
"""
import os, json, re
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
src = open(os.path.join(HERE, 'make_tables_v4.py')).read(); ns = {'__file__': os.path.join(HERE, 'make_tables_v4.py')}
exec(compile(src[:src.index('NUM, R = {}, {}')], 'v4head', 'exec'), ns)
select, select_wp, boot, holm, as4 = (ns[k] for k in ('select', 'select_wp', 'boot', 'holm', 'as4'))
csrc = open(os.path.join(HERE, 'cluster_boot.py')).read(); cns = {'__file__': os.path.join(HERE, 'cluster_boot.py')}
exec(compile(csrc[:csrc.index('OUT, rows, L =')], 'cbhead', 'exec'), cns)
XB = os.path.join(ROOT, 'results', 'x', 'y'); tag = 'electronics'
Z = {k: np.load(os.path.join(XB, f'{tag}_{k}.npz')) for k in ('trip1', 'bb1', 'nocalib1', 'static1')}
tgt = Z['trip1']['rep_target']; m = Z['trip1']['rep_bucket'] == '>365d'
for k, z in Z.items():
    assert (z['rep_target'] == tgt).all(), k
S, info = {}, {}
S['trip'], *info['trip'] = select(Z['trip1']); S['bb'] = as4(Z['bb1']['rep_hit'])[:, 0, 0, 0]
S['idpop'], *info['idpop'] = select(Z['bb1']); S['nopop'], *info['nopop'] = select(Z['trip1'], 'g0')
S['nocalib'], *info['nocalib'] = select(Z['nocalib1']); S['static'], *info['static'] = select(Z['static1'])
S['windowpop'], info['windowpop'] = select_wp(np.load(os.path.join(XB, f'{tag}_windowpop_rank.npz')), tgt)
H = {k: v[m].astype(float) for k, v in S.items()}
new = ~np.isin(tgt.astype(np.int64), np.load(os.path.join(ROOT, 'results', 'text', f'{tag}_preT_seen.npy')))[m]
t, tg2, t0 = cns['rep_times'](tag); assert (tg2 == tgt).all(); cl = ((t[m] - t0) // (30 * 86400)).astype(int)
T = {k: boot(H['trip'] - H[k]) for k in ('bb', 'windowpop', 'idpop', 'nocalib')}
hp = dict(zip(T, holm([T[k][3] for k in T])))
C = {k: cns['cboot'](H['trip'] - H[k], cl) for k in T}
def verdict(*ks):
    if any(hp[k] < 0.05 and T[k][0] < 0 for k in ks): return 'refuted'
    return 'confirmed' if all(hp[k] < 0.05 and T[k][0] > 0 for k in ks) else 'inconclusive'
V = dict(main=verdict('bb', 'windowpop'), text=verdict('idpop'), calib=verdict('nocalib'))
OUT = dict(verdict=V, hit={k: float(v.mean()) for k, v in H.items()}, all_users={k: float(v.mean()) for k, v in S.items()},
           tests={k: dict(user=T[k], holm=hp[k], c30=C[k]) for k in T}, info=info, n365=int(m.sum()), new_share=float(new.mean()),
           sub={sg: {k: float(H[k][mk].mean()) for k in H} for sg, mk in (('new', new), ('seen', ~new))},
           desc={k: boot(H['trip'] - H[k]) for k in ('nopop', 'static')})
f = lambda x: f"{1000 * x[0]:+.1f} [{1000 * x[1]:+.1f},{1000 * x[2]:+.1f}]"
L = [f"# 阶段 Y 盲验证：Electronics（≥365d 报告用户 n={OUT['n365']}，新物品目标 {OUT['new_share']:.1%}）", '',
     f"判定：主结论 **{V['main']}**；文本通路 **{V['text']}**；校准 **{V['calib']}**", '',
     '≥365d Hit@10：' + ' | '.join(f"{k} {v:.4f}" for k, v in OUT['hit'].items()),
     '全体报告用户 Hit@10：' + ' | '.join(f"{k} {v:.4f}" for k, v in OUT['all_users'].items()),
     '选择：' + ' | '.join(f"{k} {v}" for k, v in info.items()), '']
for k in T:
    L.append(f"- TRIP − {k}: {f(T[k])} p={T[k][3]:.4f} Holm={hp[k]:.4f} | 30 天块（k={C[k][4]}）{f(C[k])} p={C[k][3]:.4f}")
for k, v in OUT['desc'].items():
    L.append(f"- （描述）TRIP − {k}: {f(v)}")
L.append(''); L.append('新物品目标子组：' + ' | '.join(f"{k} {v:.4f}" for k, v in OUT['sub']['new'].items()))
L.append('已见目标子组：' + ' | '.join(f"{k} {v:.4f}" for k, v in OUT['sub']['seen'].items()))
json.dump(OUT, open(os.path.join(XB, 'y_numbers.json'), 'w'), indent=1, ensure_ascii=False)
open(os.path.join(XB, 'Y_SUMMARY.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))

# ---------------- LaTeX 行（宏 \ZtabYcat、\ZtabYdata、\ZtabYabl；† = 本类目 4 项检验族内 Holm）----------------
def tci(t, h=None, rel=None):
    mu, lo, hi = (1000 * x for x in t[:3]); s = f'{mu:+.1f}'
    if lo > 0 or hi < 0: s = f'\\textbf{{{s}}}'
    if h is not None and h < 0.05: s += '$^\\dagger$'
    _fb = (lambda x, b: f'{x:+.2f}' if b and x != 0 and abs(x) < 0.05 else f'{x:+.1f}'); _b = lo > 0 or hi < 0  # 评审 17：加粗时近 0 端点印两位小数
    s += f'\\,{{\\scriptsize[{_fb(lo, _b)},{_fb(hi, _b)}]}}'
    if rel is not None: s += f' ({rel:+.0%})'.replace('%', '\\%')
    return s
g = lambda f, pat: re.search(pat, open(os.path.join(XB, f), errors='ignore').read())
tc = g(f'{tag}_vs_bb_train.log', r'train (\d+)->(\d+) \(<T\), test (\d+)->(\d+)')
cold = g(f'{tag}_trip1.log', r'cold items (\d+)'); nr = g(f'{tag}_trip1.log', r'warm ([\d.]+) / cold\(text-only\) ([\d.]+)')
cov = re.search(r'coverage ([\d.]+)', open(f'/workspace/data/deltagate/text_{tag}_coverage.txt').read())
h = OUT['hit']; rel = round(h['trip'], 4) / round(h['bb'], 4) - 1; s_, W_, ws_ = info['trip']
desc = {k: boot(H['trip'] - H[k]) for k in ('nopop', 'static')}
rows = dict(
 cat=f"Electronics & {OUT['n365']:,} & {h['bb']:.4f} & {h['windowpop']:.4f} & {h['idpop']:.4f} & {h['nopop']:.4f} & {h['trip']:.4f} & {tci(T['bb'], hp['bb'], rel)} & {tci(T['windowpop'], hp['windowpop'])} \\\\",
 data=f"Electronics & {int(tc.group(2)):,} & {int(tc.group(4)):,} & {OUT['n365']:,} & {OUT['new_share']:.0%} & {int(cold.group(1)):,} & {float(nr.group(2)) / float(nr.group(1)):.2f} & {float(cov.group(1)):.1%} \\\\".replace('%', '\\%'),
 abl=f"Electronics & {W_} & {s_:g} & {ws_['short']:g} & {ws_['>365d']:g} & {info['windowpop']} & {tci(T['idpop'], hp['idpop'])} & {tci(T['nocalib'], hp['nocalib'])} & {tci(desc['nopop'])} & {tci(desc['static'])} \\\\")
open(os.path.join(HERE, 'tab_y.tex'), 'w').write(''.join(f'\\newcommand{{\\ZtabY{k}}}{{%\n{v}}}\n' for k, v in rows.items()))
print(open(os.path.join(HERE, 'tab_y.tex')).read())

# ---------------- 其他指标（与 make_tables_w.py W-B 同口径；宏 \ZtabYmet）----------------
BUCKETS = ns['BUCKETS']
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
def star(t):
    s_ = f'{1000 * t[0]:+.1f}'
    return f'\\textbf{{{s_}}}' if (t[1] > 0 or t[2] < 0) else s_
zt, zb = Z['trip1'], Z['bb1']; zw = np.load(os.path.join(XB, f'{tag}_windowpop_rank.npz'))
R_ = {'trip': rank_at(zt, 'rep', *info['trip']), 'bb': rank_at(zb, 'rep', 1.0, int(zb['windows'][0]), {b: 0.0 for b in BUCKETS}),
      'windowpop': zw['rep_rank'][:, list(zw['windows']).index(info['windowpop'])]}
M = {k: metrics(v[m]) for k, v in R_.items()}
assert abs(M['trip']['Hit@10'].mean() - OUT['hit']['trip']) < 1e-12 and abs(M['bb']['Hit@10'].mean() - OUT['hit']['bb']) < 1e-12
cells, MS = [], {}
for met in ['Hit@5', 'Hit@20', 'NDCG@10', 'NDCG@20']:
    dbb = boot(M['trip'][met] - M['bb'][met]); dwp = boot(M['trip'][met] - M['windowpop'][met]); MS[met] = dict(trip=float(M['trip'][met].mean()), d_bb=dbb, d_wp=dwp)
    cells.append(f'{M["trip"][met].mean():.4f}\\,{{\\scriptsize {star(dbb)}/{star(dwp)}}}')
open(os.path.join(HERE, 'tab_y.tex'), 'a').write('\\newcommand{\\ZtabYmet}{%\nElectronics & ' + ' & '.join(cells) + ' \\\\}\n')
OUT['metrics'] = MS; json.dump(OUT, open(os.path.join(XB, 'y_numbers.json'), 'w'), indent=1, ensure_ascii=False)
print('metrics', {k: (round(v['trip'], 4), round(1000 * v['d_bb'][0], 1), round(1000 * v['d_wp'][0], 1), v['d_bb'][1] > 0, v['d_wp'][1] > 0) for k, v in MS.items()})

# ---------------- 评审 10 补表：子组行、块 bootstrap 行（30/90 天，Holm 在本类目 4 项主检验族内按块长各自校正）----------------
sub = OUT['sub']
nn, ns_ = int(new.sum()), int((~new).sum())
srow = (f"Electronics & new item & {nn:,} & {sub['new']['bb']:.4f} & --- & {sub['new']['idpop']:.4f} & {sub['new']['windowpop']:.4f} & {sub['new']['nopop']:.4f} & {sub['new']['trip']:.4f} \\\\\n"
        f" & seen item & {ns_:,} & {sub['seen']['bb']:.4f} & --- & {sub['seen']['idpop']:.4f} & {sub['seen']['windowpop']:.4f} & {sub['seen']['nopop']:.4f} & {sub['seen']['trip']:.4f} \\\\")
CB = {}
for B in (30, 90):
    clB = ((t[m] - t0) // (B * 86400)).astype(int)
    r = {k: cns['cboot'](H['trip'] - H[k], clB) for k in T}
    hpB = dict(zip(r, holm([r[k][3] for k in r])))
    CB[B] = {k: list(r[k]) + [hpB[k]] for k in r}
def cc(x):
    mu, lo, hi, p, k, h = x; s_ = f'{1000 * mu:+.1f}'
    if lo > 0 or hi < 0: s_ = f'\\textbf{{{s_}}}'
    if h < 0.05: s_ += '$^\\dagger$'
    return s_ + f'\\,{{\\scriptsize[{1000 * lo:+.1f},{1000 * hi:+.1f}]}}'
crow = f"Electronics & {CB[30]['bb'][4]} & {CB[90]['bb'][4]} & {cc(CB[30]['bb'])} & {cc(CB[90]['bb'])} & {cc(CB[30]['windowpop'])} & {cc(CB[90]['windowpop'])} \\\\"
open(os.path.join(HERE, 'tab_y.tex'), 'a').write('\\newcommand{\\ZtabYsub}{%\n' + srow + '}\n\\newcommand{\\ZtabYclu}{%\n' + crow + '}\n')
OUT['cluster'] = {str(B): v for B, v in CB.items()}; json.dump(OUT, open(os.path.join(XB, 'y_numbers.json'), 'w'), indent=1, ensure_ascii=False)
print(srow); print(crow); print({B: {k: round(v[5], 4) for k, v in CB[B].items()} for B in CB})

