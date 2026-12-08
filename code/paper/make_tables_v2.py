#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""论文定稿表格 v2（用户 2026-11-20 选 1）：TRIP = ID/文本混合表示 + 事后冷物品范数校准 + 按 gap 桶加权的回流时刻热门分数项。
权重 w_b 只在 val 半边选（每桶 Hit@10 最大、并列取较小 w），报告半边一次评估。全部 ≥365d Hit@10（报告半边），配对 bootstrap B=5000。
输入: results/pop/<tag>_pop_<model>.npz（val/rep 网格）, results/final/<tag>_vs_*.npz（阶段 F 逐用户导出）
输出: paper/tab_v2_*.tex（宏）, figs/fig_v2_main.pdf, results/pop/paper_v2_numbers.json
"""
import os, json
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
POP = os.path.join(ROOT, 'results', 'pop'); FIN = os.path.join(ROOT, 'results', 'final')
DS = [('video_games', 'Video Games', 'VG'), ('cds_vinyl', 'CDs \\& Vinyl', 'CDs'), ('movies_tv', 'Movies \\& TV', 'Movies'),
      ('kindle_store', 'Kindle Store', 'Kindle'), ('grocery', 'Grocery', 'Grocery'), ('toys_games', 'Toys \\& Games', 'Toys'),
      ('sports_outdoors', 'Sports', 'Sports')]
BUCKETS = ['short', '30-90d', '90-180d', '180-365d', '>365d']
B = 5000


def boot(d):
    rng = np.random.default_rng(42); n = len(d)
    bs = np.concatenate([d[rng.integers(0, n, (500, n))].mean(axis=1) for _ in range(B // 500)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = max(1.0 / B, min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))  # 双侧 bootstrap p
    return float(d.mean()), float(lo), float(hi), float(p)


def holm(ps):
    k = len(ps); order = sorted(range(k), key=lambda i: ps[i]); adj = [0.0] * k; run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (k - r) * ps[i])); adj[i] = run
    return adj


def tex_ci(t, scale=1000, digits=1, rel=None, holm_sig=None):
    m, lo, hi = (x * scale for x in t[:3])
    s = f'{m:+.{digits}f}'
    if t[1] > 0 or t[2] < 0:
        s = f'\\textbf{{{s}}}'
    if holm_sig:
        s += '$^\\dagger$'
    s += f'\\,{{\\scriptsize[{lo:+.{digits}f},{hi:+.{digits}f}]}}'
    if rel is not None:
        s += f' ({rel:+.0%})'.replace('%', '\\%')
    return s


def select(z, single=False):
    """每桶在 val 上选 w（并列取较小）；single=True 时所有桶共用一个 w（按 val 全体 Hit@10 选）。返回 (ws, rep_hits)。"""
    grid = z['grid']; rep = np.zeros(len(z['rep_hit']), dtype=np.int8); ws = {}
    if single:
        acc = z['val_hit'].mean(0); gi = int(np.flatnonzero(acc >= acc.max() - 1e-12)[0])
        return {b: float(grid[gi]) for b in BUCKETS}, z['rep_hit'][:, gi].copy()
    for b in BUCKETS:
        vm = z['val_bucket'] == b; rm = z['rep_bucket'] == b
        gi = 0 if vm.sum() == 0 else int(np.flatnonzero(z['val_hit'][vm].mean(0) >= z['val_hit'][vm].mean(0).max() - 1e-12)[0])
        ws[b] = float(grid[gi]); rep[rm] = z['rep_hit'][rm, gi]
    return ws, rep


NUM = {}; rows = {k: [] for k in ('main', 'abl', 'sub', 'all', 'w', 'gate')}; figd = []
ABL = ('notext', 'nocalib', 'nopop', 'static', 'single', 'gated')
GATE = [('dgzero', 'bb'), ('id_static', 'bb'), ('id_tv', 'bb'), ('hyb_tv', 'nopop')]  # 门控先验(无热门项) vs 对应无先验模型
REC = []
for tag, name, short in DS:
    G = {m: np.load(os.path.join(POP, f'{tag}_pop_{m}.npz')) for m in ('bbtextalign', 'bbtext', 'bbtextalignstatic', 'bb', 'trip')}
    tgt = G['bbtextalign']['rep_target']; bucket = G['bbtextalign']['rep_bucket']
    assert all((g['rep_target'] == tgt).all() for g in G.values()), tag
    F = {k: np.load(os.path.join(FIN, f'{tag}_vs_{k}.npz'))['hit'] for k in ('bb', 'dgzero', 'globalpop', 'windowpop')}
    F.update({'id_static': np.load(os.path.join(FIN, f'{tag}_vs_static.npz'))['hit'],
              'id_tv': np.load(os.path.join(FIN, f'{tag}_vs_tvfix.npz'))['hit'],
              'hyb_tv': np.load(os.path.join(FIN, f'{tag}_vs_tvfixtextalign.npz'))['hit']})
    wsT, trip = select(G['bbtextalign'])                       # TRIP（方法）
    S = {'trip': trip,
         'nopop': G['bbtextalign']['rep_hit'][:, 0],             # 去掉热门项
         'notext': select(G['bb'])[1],                          # 去掉文本（纯 ID + 热门项）
         'nocalib': select(G['bbtext'])[1],                     # 去掉校准
         'static': select(G['bbtextalignstatic'])[1],           # 静态热门
         'single': select(G['bbtextalign'], single=True)[1],    # 单一权重
         'gated': select(G['trip'])[1],                         # 加回门控回流时刻先验
         **F}
    m = bucket == '>365d'
    new = ~np.isin(tgt.astype(np.int64), np.load(os.path.join(ROOT, 'results', 'text', f'{tag}_preT_seen.npy')))
    H = {k: v[m].astype(float) for k, v in S.items()}
    t = H['trip']
    REC.append(dict(tag=tag, name=name, short=short, S=S, H=H, new=new, m=m, ws=wsT,
                    d_bb=boot(t - H['bb']), d_wp=boot(t - H['windowpop']),
                    abl={k: boot(t - H[k]) for k in ABL},
                    gate={a: boot(H[a] - H[b]) for a, b in GATE}))

h_main = holm([x for r in REC for x in (r['d_bb'][3], r['d_wp'][3])])
h_abl = holm([r['abl'][k][3] for r in REC for k in ABL])
h_gate = holm([r['gate'][a][3] for r in REC for a, _ in GATE])
for ri, r in enumerate(REC):
    H, S, new, m, name = r['H'], r['S'], r['new'], r['m'], r['name']
    base = H['bb'].mean(); t = H['trip']
    rel = (S['trip'][m].sum() - S['bb'][m].sum()) / S['bb'][m].sum()  # 用未取整计数算相对提升
    rows['main'].append(f'{name} & ' + ' & '.join(f'{H[k].mean():.4f}' for k in ('bb', 'dgzero', 'globalpop', 'windowpop', 'notext', 'nopop'))
                        + f' & {t.mean():.4f} & {tex_ci(r["d_bb"], rel=rel, holm_sig=h_main[2 * ri] < 0.05)}'
                        + f' & {tex_ci(r["d_wp"], holm_sig=h_main[2 * ri + 1] < 0.05)} \\\\')
    rows['abl'].append(f'{name} & ' + ' & '.join(tex_ci(r['abl'][k], holm_sig=h_abl[ri * len(ABL) + ki] < 0.05) for ki, k in enumerate(ABL)) + ' \\\\')
    rows['gate'].append(f'{name} & ' + ' & '.join(tex_ci(r['gate'][a], holm_sig=h_gate[ri * len(GATE) + gi] < 0.05) for gi, (a, _) in enumerate(GATE))
                        + f' & {H["hyb_tv"].mean():.4f} \\\\')
    idplug = max(H[k][new[m]].mean() for k in ('dgzero', 'id_static', 'id_tv'))
    for sg, mk in (('new item', new[m]), ('seen item', ~new[m])):
        ip = f'{idplug:.4f}' if sg == 'new item' else f"{max(H[k][mk].mean() for k in ('dgzero', 'id_static', 'id_tv')):.4f}"
        rows['sub'].append(f'{name if sg == "new item" else ""} & {sg} & {mk.sum():,} & {H["bb"][mk].mean():.4f} & {ip} & '
                           + ' & '.join(f'{H[k][mk].mean():.4f}' for k in ('notext', 'windowpop', 'nopop', 'trip')) + ' \\\\')
    rows['all'].append(f'{name} & ' + ' & '.join(f'{S[k].mean():.4f}' for k in ('bb', 'windowpop', 'nopop', 'trip')) + ' \\\\')
    rows['w'].append(f'{name} & ' + ' & '.join(f'{r["ws"][b]:g}' for b in BUCKETS) + ' \\\\')
    figd.append((r['short'], {k: boot(H[k]) for k in ('trip', 'windowpop', 'bb')}))
    NUM[r['short']] = dict(hit={k: float(v.mean()) for k, v in H.items()}, trip_vs_bb=r['d_bb'], trip_vs_windowpop=r['d_wp'],
                           rel_vs_bb=float(rel), holm_main=(h_main[2 * ri], h_main[2 * ri + 1]),
                           ablation=r['abl'], holm_abl=h_abl[ri * len(ABL):(ri + 1) * len(ABL)],
                           gate=r['gate'], holm_gate=h_gate[ri * len(GATE):(ri + 1) * len(GATE)],
                           weights=r['ws'], all_users={k: float(v.mean()) for k, v in S.items()},
                           new_share=float(new[m].mean()), n365=int(m.sum()),
                           new_item_hit={k: float(H[k][new[m]].mean()) for k in H})


def wmac(f, key, rows_):
    open(os.path.join(HERE, f), 'w').write('\\newcommand{\\%s}{%%\n' % key + '\n'.join(rows_) + '}\n')


wmac('tab_v2_main.tex', 'VtabMain', rows['main']); wmac('tab_v2_ablation.tex', 'VtabAblation', rows['abl'])
wmac('tab_v2_subgroup.tex', 'VtabSubgroup', rows['sub']); wmac('tab_v2_all.tex', 'VtabAll', rows['all'])
wmac('tab_v2_weights.tex', 'VtabWeights', rows['w']); wmac('tab_v2_gate.tex', 'VtabGate', rows['gate'])
json.dump(NUM, open(os.path.join(POP, 'paper_v2_numbers.json'), 'w'), indent=1)

# 图：≥365d Hit@10 绝对值（95% bootstrap 区间），3 个系统；dataviz 分类色前三槽（all-pairs 可区分）
series = [('trip', 'TRIP', '#2a78d6'), ('windowpop', 'WindowPop (non-personalized)', '#eb6834'), ('bb', 'ID-only backbone', '#1baf7a')]
fig, ax = plt.subplots(figsize=(7.2, 2.5)); xs = np.arange(len(figd)); wd = 0.26
for j, (k, lab, col) in enumerate(series):
    ys = [d[1][k][0] for d in figd]
    err = [[d[1][k][0] - d[1][k][1] for d in figd], [d[1][k][2] - d[1][k][0] for d in figd]]
    ax.bar(xs + (j - 1) * wd, ys, 0.24, color=col, edgecolor='none', label=lab, yerr=err, error_kw=dict(lw=0.6, capsize=1.5, ecolor='#444444'))
ax.set_xticks(xs); ax.set_xticklabels([d[0] for d in figd], fontsize=8)
ax.set_ylabel('$\\geq$365d Hit@10', fontsize=8); ax.tick_params(axis='y', labelsize=7.5)
ax.grid(axis='y', ls=':', alpha=0.35, color='#999999'); ax.set_axisbelow(True)
for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
ax.legend(fontsize=7, ncol=3, frameon=False, loc='upper right')
fig.tight_layout()
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(HERE, 'figs', f'fig_v2_main.{ext}'), bbox_inches='tight', dpi=200)
print(json.dumps({k: {'trip': v['hit']['trip'], 'vs_bb': v['trip_vs_bb'], 'vs_wp': v['trip_vs_windowpop']} for k, v in NUM.items()}, indent=0))
