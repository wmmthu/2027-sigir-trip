#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""论文定稿表格（用户 2026-11-20：事后对齐、方法 = 文本混合表示 + 对齐 + 门控信息性先验，时变 vs 静态为消融）。
全部来自 results/final/*_vs_*.npz（修正版时间切分 + val-split，报告半边，seed 1），≥365d Hit@10，配对 bootstrap 95% CI（B=5000）。
输出 paper/tab_f_data.tex, tab_f_main.tex, tab_f_ablation.tex, tab_f_subgroup.tex, tab_f_all.tex, figs/fig_f_gain.pdf, 以及 results/final/paper_numbers.json
"""
import os, re, json
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIN = os.path.join(ROOT, 'results', 'final')
DS = [('video_games', 'Video Games'), ('cds_vinyl', 'CDs \\& Vinyl'), ('movies_tv', 'Movies \\& TV'),
      ('kindle_store', 'Kindle Store'), ('grocery', 'Grocery'), ('toys_games', 'Toys \\& Games'), ('sports_outdoors', 'Sports')]
SHORT = {'video_games': 'VG', 'cds_vinyl': 'CDs', 'movies_tv': 'Movies', 'kindle_store': 'Kindle',
         'grocery': 'Grocery', 'toys_games': 'Toys', 'sports_outdoors': 'Sports'}
B = 5000
MAIN = 'tvfixtextalign'  # TRIP = 门控时变先验 + 文本混合表示 + 事后对齐


def boot(d):
    rng = np.random.default_rng(42); n = len(d)
    bs = np.concatenate([d[rng.integers(0, n, (500, n))].mean(axis=1) for _ in range(B // 500)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def tex_ci(t, rel=None, digits=4, scale=1.0):
    m, lo, hi = (x * scale for x in t)
    sig = t[1] > 0 or t[2] < 0
    s = f'{m:+.{digits}f}'
    s = f'\\textbf{{{s}}}' if sig else s
    s += f'\\,{{\\scriptsize[{lo:+.{digits}f},{hi:+.{digits}f}]}}'
    if rel is not None:
        s += f' ({rel:+.0%})'.replace('%', '\\%')
    return s


def grep(path, pat):
    if not os.path.exists(path):
        return None
    m = re.search(pat, open(path, errors='ignore').read())
    return m


NUM = {}
data_rows, main_rows, abl_rows, sub_rows, all_rows, fig = [], [], [], [], [], []
for tag, name in DS:
    Z = {k: np.load(os.path.join(FIN, f'{tag}_vs_{k}.npz')) for k in
         ['bb', 'dgzero', 'static', 'tvfix', 'bbtext', 'bbtextalign', 'dgzerotextalign', 'statictextalign',
          'tvfixtext', 'tvfixtextalign', 'tvfixtextalignT']}
    tgt = Z['bb']['target']; assert all((z['target'] == tgt).all() for z in Z.values()), tag
    m = Z['bb']['bucket'] == '>365d'
    new = ~np.isin(tgt.astype(np.int64), np.load(os.path.join(ROOT, 'results', 'text', f'{tag}_preT_seen.npy')))
    H = {k: z['hit'][m].astype(float) for k, z in Z.items()}
    # 数据统计
    tc = grep(os.path.join(FIN, f'{tag}_vs_bb.log'), r'train (\d+)->(\d+) \(<T\), test (\d+)->(\d+)')
    cold = grep(os.path.join(FIN, f'{tag}_vs_bbtext.log'), r'cold items (\d+)')
    nr = grep(os.path.join(FIN, f'{tag}_vs_bbtextalign.log'), r'warm ([\d.]+) / cold\(text-only\) ([\d.]+)')
    cov = grep(f'/workspace/data/deltagate/text_{tag}_coverage.txt', r'coverage ([\d.]+)')
    ratio = float(nr.group(2)) / float(nr.group(1))
    data_rows.append(f'{name} & {int(tc.group(2)):,} & {int(tc.group(4)):,} & {m.sum():,} & {new[m].mean():.0%} & '
                     f'{int(cold.group(1)):,} & {ratio:.2f} & {float(cov.group(1)):.1%} \\\\'.replace('%', '\\%'))
    base = H['bb'].mean(); trip = H[MAIN]
    d_main = boot(trip - H['bb'])
    main_rows.append(f'{name} & ' + ' & '.join(f'{H[k].mean():.4f}' for k in ['bb', 'dgzero', 'static', 'tvfix', 'bbtextalign'])
                     + f' & \\textbf{{{trip.mean():.4f}}} & {tex_ci(d_main, trip.mean() / base - 1)} \\\\')
    abl = {'static': H['statictextalign'], 'zero': H['dgzerotextalign'], 'nogate': H['bbtextalign'],
           'noalign': H['tvfixtext'], 'trainalign': H['tvfixtextalignT'], 'notext': H['tvfix']}
    abl_ci = {k: boot(trip - v) for k, v in abl.items()}
    abl_rows.append(f'{name} & ' + ' & '.join(tex_ci(abl_ci[k], digits=1, scale=1000) for k in ['static', 'zero', 'nogate', 'noalign', 'trainalign', 'notext']) + ' \\\\')
    for sg, mk in (('new', new[m]), ('seen', ~new[m])):
        sub_rows.append(f'{name if sg == "new" else ""} & {"new item" if sg == "new" else "seen item"} & {mk.sum():,} & '
                        + ' & '.join(f'{H[k][mk].mean():.4f}' for k in ['bb', 'bbtext', 'bbtextalign', MAIN]) + ' \\\\')
    all_rows.append(f'{name} & ' + ' & '.join(f"{Z[k]['hit'].mean():.4f}" for k in ['bb', 'bbtext', 'bbtextalign', MAIN]) + ' \\\\')
    fig.append((SHORT[tag], {k: boot(H[k] - H['bb']) for k in ['bbtext', 'bbtextalign', MAIN]}, base))
    NUM[SHORT[tag]] = dict(n365=int(m.sum()), new_share=float(new[m].mean()), norm_ratio=ratio,
                          hit={k: float(v.mean()) for k, v in H.items()}, trip_vs_bb=d_main,
                          ablation=abl_ci, all_users={k: float(z['hit'].mean()) for k, z in Z.items()})

def w(f, rows):  # 写成宏定义(在导言区 \input)，避免 tabular 内 \input 的 \noalign 问题
    name = 'tab' + ''.join(x.capitalize() for x in f.replace('.tex', '').split('_')[2:])
    open(os.path.join(HERE, f), 'w').write('\\newcommand{\\%s}{%%\n' % ('F' + name) + '\n'.join(rows) + '}\n')
w('tab_f_data.tex', data_rows); w('tab_f_main.tex', main_rows); w('tab_f_ablation.tex', abl_rows)
w('tab_f_subgroup.tex', sub_rows); w('tab_f_all.tex', all_rows)
json.dump(NUM, open(os.path.join(FIN, 'paper_numbers.json'), 'w'), indent=1)

# 图：相对纯 ID backbone 的 ≥365d Hit@10 提升（%），带 95% CI
# 有序色阶(dataviz 参考蓝 250/450/650，--ordinal 校验通过)
labels = [('bbtext', 'Backbone + text', '#86b6ef'), ('bbtextalign', 'Backbone + text + calibration', '#2a78d6'),
          (MAIN, 'TRIP (full)', '#104281')]
fig_, ax = plt.subplots(figsize=(7.2, 2.6))
xs = np.arange(len(fig)); wd = 0.26; bw = 0.24  # 柱间留缝
for j, (k, lab, col) in enumerate(labels):
    ys = [100 * f[1][k][0] / f[2] for f in fig]
    lo = [100 * (f[1][k][0] - f[1][k][1]) / f[2] for f in fig]
    hi = [100 * (f[1][k][2] - f[1][k][0]) / f[2] for f in fig]
    ax.bar(xs + (j - 1) * wd, ys, bw, color=col, edgecolor='none', label=lab,
           yerr=[lo, hi], error_kw=dict(lw=0.6, capsize=1.5))
ax.axhline(0, color='#555555', lw=0.6)
for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
ax.set_xticks(xs); ax.set_xticklabels([f[0] for f in fig], fontsize=8)
ax.set_ylabel('$\\geq$365d Hit@10 gain over\nID-only backbone (%)', fontsize=8)
ax.tick_params(axis='y', labelsize=7.5); ax.grid(axis='y', ls=':', alpha=0.35, color='#999999'); ax.set_axisbelow(True)
ax.legend(fontsize=7, ncol=3, frameon=False, loc='upper right')
fig_.tight_layout()
for ext in ('pdf', 'png'):
    fig_.savefig(os.path.join(HERE, 'figs', f'fig_f_gain.{ext}'), bbox_inches='tight', dpi=200)
print('ok'); print(json.dumps({k: {'trip_vs_bb': v['trip_vs_bb'], 'norm_ratio': round(v['norm_ratio'], 2)} for k, v in NUM.items()}, indent=0))
