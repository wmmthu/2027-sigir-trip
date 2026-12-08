#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 V2 定稿表格（用户 2026-11-20 选选项一）：热门权重改为两档 w_short（<30d）/ w_long（≥30d）；W、s、两档权重都只在 val 半边选。
选择规则：对每个 (s, W)，w_long 取使 val 非 short 四桶 Hit@10 均值最大者（并列取小），以该均值选 (s, W)（并列优先 s=1、W=90）；
w_short 在选定 (s, W) 下取使 val short 桶 Hit@10 最大者。WindowPop 选 W 规则不变。报告半边只评估一次。≥365d Hit@10，配对 bootstrap B=5000，Holm。
消融"per-bucket"= 阶段 V 的 5 档每桶权重形式；全体用户上另报"single"（短间隔也用 w_long）检验短间隔开关。
输入: results/v/<tag>_<job>.npz（4D 网格 [n, S, W, G]）、results/v/<tag>_windowpop_q<q>.npz、results/final、results/rev。
输出: paper/tab_v4_*.tex（宏 \\Xtab*）, figs/fig_v4_main.pdf, results/v/V2_SUMMARY.md, results/v/v2_numbers.json
"""
import os, json
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
V = os.path.join(ROOT, 'results', 'v'); FIN = os.path.join(ROOT, 'results', 'final'); REV = os.path.join(ROOT, 'results', 'rev')
DS = [('video_games', 'Video Games', 'VG'), ('cds_vinyl', 'CDs \\& Vinyl', 'CDs'), ('movies_tv', 'Movies \\& TV', 'Movies'),
      ('kindle_store', 'Kindle Store', 'Kindle'), ('grocery', 'Grocery', 'Grocery'), ('toys_games', 'Toys \\& Games', 'Toys'),
      ('sports_outdoors', 'Sports', 'Sports')]
BUCKETS = ['short', '30-90d', '90-180d', '180-365d', '>365d']; NS = [b for b in BUCKETS if b != 'short']
B = 5000


def load(p):
    return np.load(p) if os.path.exists(p) else None


def boot(d):
    rng = np.random.default_rng(42); n = len(d)
    bs = np.concatenate([d[rng.integers(0, n, (500, n))].mean(axis=1) for _ in range(B // 500)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = max(1.0 / B, min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))
    return float(d.mean()), float(lo), float(hi), float(p)


def holm(ps):
    k = len(ps); order = sorted(range(k), key=lambda i: ps[i]); adj = [0.0] * k; run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (k - r) * ps[i])); adj[i] = run
    return adj


def tex_ci(t, rel=None, hs=None):
    m, lo, hi = (x * 1000 for x in t[:3])
    s = f'{m:+.1f}'
    if t[1] > 0 or t[2] < 0:
        s = f'\\textbf{{{s}}}'
    if hs:
        s += '$^\\dagger$'
    _fb = (lambda x, b: f'{x:+.2f}' if b and x != 0 and abs(x) < 0.05 else f'{x:+.1f}')  # 评审 17：加粗时近 0 端点印两位小数
    _b = t[1] > 0 or t[2] < 0
    s += f'\\,{{\\scriptsize[{_fb(lo, _b)},{_fb(hi, _b)}]}}'
    if rel is not None:
        s += f' ({rel:+.0%})'.replace('%', '\\%')
    return s


def as4(h):
    return h if h.ndim == 4 else h[:, None, None, :]


def select(z, mode='two'):
    """mode: two（TRIP 默认：w_short/w_long 两档）、perbucket（5 档每桶）、single（所有用户同一 w）、g0（w=0）。
    返回 (报告半边 hit, s, W, 每桶 w)。z: npz with val/rep hit [n,S,W,G], grid, windows, scales。"""
    vh, rh = as4(z['val_hit']), as4(z['rep_hit']); vb, rb = z['val_bucket'], z['rep_bucket']
    grid = z['grid']; wins = z['windows'] if 'windows' in z else np.array([90]); scs = z['scales'] if 'scales' in z else np.array([1.0])
    first = lambda acc: int(np.flatnonzero(np.asarray(acc) >= np.max(acc) - 1e-12)[0])
    best = None
    for si in range(vh.shape[1]):
        for wi in range(vh.shape[2]):
            if mode == 'g0':
                ws = {b: 0 for b in BUCKETS}
            elif mode in ('two', 'single'):
                g = first([np.mean([vh[vb == b, si, wi, g].mean() for b in NS]) for g in range(len(grid))])
                ws = {b: g for b in BUCKETS}
                if mode == 'two':
                    ws['short'] = first(vh[vb == 'short', si, wi, :].mean(0))
            else:
                ws = {b: first(vh[vb == b, si, wi, :].mean(0)) for b in BUCKETS}
            score = np.mean([vh[vb == b, si, wi, ws[b]].mean() for b in NS])
            key = (round(score, 12), -abs(float(scs[si]) - 1.0) * 1e-6 - abs(int(wins[wi]) - 90) * 1e-9)
            if best is None or key > best[0]:
                best = (key, si, wi, ws)
    _, si, wi, ws = best
    rep = np.zeros(len(rb), dtype=np.int8)
    for b in BUCKETS:
        rep[rb == b] = rh[rb == b, si, wi, ws[b]]
    return rep, float(scs[si]), int(wins[wi]), {b: float(grid[ws[b]]) for b in BUCKETS}


def select_wp(z, half_target):
    """WindowPop: val 半边按非 short 桶均值选 W。"""
    vh, rh, vb = z['val_hit'], z['rep_hit'], z['val_bucket']
    scores = [np.mean([vh[vb == b, wi].mean() for b in NS]) for wi in range(len(z['windows']))]
    wi = max(range(len(scores)), key=lambda i: (round(scores[i], 12), -abs(int(z['windows'][i]) - 90) * 1e-9))
    assert (z['rep_target'] == half_target).all()
    return rh[:, wi], int(z['windows'][wi])


NUM, R = {}, {}
for tag, name, short in DS:
    Z = {k: load(os.path.join(V, f'{tag}_{k}.npz')) for k in ('trip1', 'bb1', 'nocalib1', 'static1', 'textonly1', 'unisrec1', 'gated1',
                                                              'trip_seed2', 'trip_seed3', 'trip_cut0.6', 'trip_cut0.8')}
    if Z['trip1'] is None:
        continue
    tgt = Z['trip1']['rep_target']; bucket = Z['trip1']['rep_bucket']; m = bucket == '>365d'
    for k, z in Z.items():
        if z is not None and k in ('bb1', 'nocalib1', 'static1', 'textonly1', 'unisrec1', 'gated1'):
            assert (z['rep_target'] == tgt).all(), (tag, k)
    S, info = {}, {}
    S['trip'], *info['trip'] = select(Z['trip1'])
    S['nopop'], *info['nopop'] = select(Z['trip1'], mode='g0')
    S['perbucket'], *info['perbucket'] = select(Z['trip1'], mode='perbucket')
    S['single'], *info['single'] = select(Z['trip1'], mode='single')
    for k, nm in (('bb1', 'idpop'), ('nocalib1', 'nocalib'), ('static1', 'static'), ('textonly1', 'textonly'), ('unisrec1', 'unisrec'), ('gated1', 'gated')):
        if Z[k] is not None:
            S[nm], *info[nm] = select(Z[k])
    for k in ('bb', 'dgzero', 'globalpop'):
        S[k] = np.load(os.path.join(FIN, f'{tag}_vs_{k}.npz'))['hit']
    for k, f in (('id_static', 'static'), ('id_tv', 'tvfix')):
        zz = np.load(os.path.join(FIN, f'{tag}_vs_{f}.npz')); S[k] = zz['hit']
    # 5 档每桶版本的门控对照：用与 5 档 TRIP 选出的 (W, s) 相同的门控运行
    pb_s, pb_W = info['perbucket'][0], info['perbucket'][1]
    for cand in ('gated1', 'gated1_s1.0_gpu'):
        zg = load(os.path.join(V, f'{tag}_{cand}.npz'))
        if zg is not None and float(zg['scales'][0]) == pb_s and int(zg['windows'][0]) == pb_W:
            S['gated_pb'], *info['gated_pb'] = select(zg, mode='perbucket'); break
    wpz = load(os.path.join(V, f'{tag}_windowpop_q0.7.npz'))
    if wpz is not None:
        S['windowpop'], info['windowpop'] = select_wp(wpz, tgt)
    new = ~np.isin(tgt.astype(np.int64), np.load(os.path.join(ROOT, 'results', 'text', f'{tag}_preT_seen.npy')))
    rob = {}
    for cfg, zk, bbp, q in (('seed1', None, None, 0.7), ('seed2', 'trip_seed2', f'{tag}_seed2_bb_pop.npz', 0.7), ('seed3', 'trip_seed3', f'{tag}_seed3_bb_pop.npz', 0.7),
                            ('cut0.6', 'trip_cut0.6', f'{tag}_cut0.6_bb_pop.npz', 0.6), ('cut0.8', 'trip_cut0.8', f'{tag}_cut0.8_bb_pop.npz', 0.8)):
        if cfg == 'seed1':
            t_, b_, rb_ = S['trip'], S['bb'], bucket
        else:
            if Z[zk] is None or load(os.path.join(REV, bbp)) is None:
                continue
            t_, *_ = select(Z[zk]); zb = np.load(os.path.join(REV, bbp)); b_ = zb['rep_hit'][:, 0]; rb_ = Z[zk]['rep_bucket']
            assert (zb['rep_target'] == Z[zk]['rep_target']).all()
        wz = load(os.path.join(V, f'{tag}_windowpop_q{q}.npz'))
        if wz is None:
            continue
        w_, _ = select_wp(wz, Z['trip1']['rep_target'] if cfg == 'seed1' or cfg.startswith('seed') else Z[zk]['rep_target'])
        mm = rb_ == '>365d'
        rob[cfg] = dict(trip=float(t_[mm].mean()), bb=float(b_[mm].mean()), wp=float(w_[mm].mean()),
                        d_bb=boot((t_[mm] - b_[mm]).astype(float)), d_wp=boot((t_[mm] - w_[mm]).astype(float)), n=int(mm.sum()))
    R[tag] = dict(name=name, short=short, S=S, info=info, m=m, new=new, rob=rob)

# ---------- 统计与表 ----------
ABL = [('idpop', 'no text'), ('nocalib', 'no calibration'), ('nopop', 'no popularity'), ('static', 'static popularity'),
       ('perbucket', 'per-bucket weights'), ('gated', '+ gated prior')]
tags = [t for t, *_ in DS if t in R]
main_t, abl_t = [], []
for t in tags:
    r = R[t]; H = {k: v[r['m']].astype(float) for k, v in r['S'].items()}; r['H'] = H
    r['d_bb'] = boot(H['trip'] - H['bb']); r['d_wp'] = boot(H['trip'] - H['windowpop']) if 'windowpop' in H else None
    main_t += [r['d_bb'][3], r['d_wp'][3] if r['d_wp'] else 1.0]
    r['abl'] = {k: boot(H['trip'] - H[k]) for k, _ in ABL if k in H}
    abl_t += [r['abl'][k][3] for k, _ in ABL if k in r['abl']]
hm, ha = holm(main_t), holm(abl_t)
rows = {k: [] for k in ('main', 'abl', 'sub', 'all', 'hyp', 'rob', 'content')}
ai = 0
for i, t in enumerate(tags):
    r = R[t]; H, S, name = r['H'], r['S'], r['name']
    rel = round(H['trip'].mean(), 4) / round(H['bb'].mean(), 4) - 1  # 按表中显示的四位小数计算，便于读者复核
    rows['main'].append(f'{name} & ' + ' & '.join(f'{H[k].mean():.4f}' if k in H else '—' for k in ('bb', 'dgzero', 'globalpop', 'windowpop', 'idpop', 'nopop'))
                        + f' & {H["trip"].mean():.4f} & {tex_ci(r["d_bb"], rel=rel, hs=hm[2 * i] < 0.05)} & '
                        + (tex_ci(r['d_wp'], hs=hm[2 * i + 1] < 0.05) if r['d_wp'] else '—') + ' \\\\')
    cells = []
    for k, _ in ABL:
        if k in r['abl']:
            cells.append(tex_ci(r['abl'][k], hs=ha[ai] < 0.05)); ai += 1
        else:
            cells.append('—')
    rows['abl'].append(f'{name} & ' + ' & '.join(cells) + ' \\\\')
    nm = r['new'][r['m']]
    for sg, mk in (('new item', nm), ('seen item', ~nm)):
        ip = max(H[k][mk].mean() for k in ('dgzero', 'id_static', 'id_tv'))
        rows['sub'].append(f'{name if sg == "new item" else ""} & {sg} & {mk.sum():,} & {H["bb"][mk].mean():.4f} & {ip:.4f} & ' + ' & '.join(f'{H[k][mk].mean():.4f}' if k in H else '—' for k in ('idpop', 'windowpop', 'nopop', 'trip')) + ' \\\\')
    r['d_single_all'] = boot((S['trip'] - S['single']).astype(float))
    if 'gated_pb' in S:
        wpb = r['info']['perbucket'][2]; dpb = boot(H['perbucket'] - H['gated_pb'])
        rows.setdefault('pb', []).append(f'{name} & {r["info"]["perbucket"][1]} & {r["info"]["perbucket"][0]:g} & ' + ' & '.join(f'{wpb[b]:g}' for b in BUCKETS)
                                         + f' & {H["perbucket"].mean():.4f} & {H["gated_pb"].mean():.4f} & {tex_ci(dpb)} \\\\')
        r['d_pb_gated'] = dpb
    rows['all'].append(f'{name} & ' + ' & '.join(f'{S[k].mean():.4f}' if k in S else '—' for k in ('bb', 'windowpop', 'nopop', 'single', 'trip')) + f' & {tex_ci(r["d_single_all"])} \\\\')
    s_, W_, ws_ = r['info']['trip']
    rows['hyp'].append(f'{name} & {W_} & {s_:g} & {ws_["short"]:g} & {ws_[">365d"]:g} & {r["info"].get("windowpop", "—")} \\\\')
    rc = []
    for cfg in ('seed1', 'seed2', 'seed3', 'cut0.6', 'cut0.8'):
        x = r['rob'].get(cfg)
        rc.append('—' if x is None else f'{1000 * x["d_bb"][0]:+.1f}{"*" if x["d_bb"][1] > 0 else ""} / {1000 * x["d_wp"][0]:+.1f}{"*" if (x["d_wp"][1] > 0 or x["d_wp"][2] < 0) else ""}')
    rows['rob'].append(f'{name} & ' + ' & '.join(rc) + ' \\\\')
    cc = []
    for k in ('textonly', 'unisrec'):
        if k in H:
            cc += [f'{H[k].mean():.4f}', tex_ci(boot(H['trip'] - H[k])), f'{S[k].mean():.4f}']
        else:
            cc += ['—', '—', '—']
    rows['content'].append(f'{name} & {H["trip"].mean():.4f} & {S["trip"].mean():.4f} & ' + ' & '.join(cc) + ' \\\\')
    NUM[r['short']] = dict(hit={k: float(v.mean()) for k, v in H.items()}, all_users={k: float(v.mean()) for k, v in S.items()},
                           d_bb=r['d_bb'], d_wp=r['d_wp'], rel=float(rel), holm_main=(hm[2 * i], hm[2 * i + 1]),
                           abl=r['abl'], info={k: v for k, v in r['info'].items()}, rob=r['rob'], d_single_all=r['d_single_all'], d_pb_gated=r.get('d_pb_gated'))

def wmac(f, key, rows_):
    open(os.path.join(HERE, f), 'w').write('\\newcommand{\\%s}{%%\n' % key + '\n'.join(rows_) + '}\n')
for f, k, rr in (('tab_v4_main.tex', 'XtabMain', rows['main']), ('tab_v4_ablation.tex', 'XtabAblation', rows['abl']),
                 ('tab_v4_subgroup.tex', 'XtabSubgroup', rows['sub']), ('tab_v4_all.tex', 'XtabAll', rows['all']),
                 ('tab_v4_hyper.tex', 'XtabHyper', rows['hyp']), ('tab_v4_robust.tex', 'XtabRobust', rows['rob']),
                 ('tab_v4_content.tex', 'XtabContent', rows['content']), ('tab_v4_perbucket.tex', 'XtabPerbucket', rows.get('pb', []))):
    wmac(f, k, rr)
json.dump(NUM, open(os.path.join(V, 'v2_numbers.json'), 'w'), indent=1, default=str)

# 图：≥365d Hit@10 绝对值（95% 区间），TRIP / WindowPop / ID backbone（dataviz 分类色前三槽，已校验）
series = [('trip', 'TRIP', '#2a78d6'), ('windowpop', 'WindowPop (non-personalized)', '#eb6834'), ('bb', 'ID-only backbone', '#1baf7a')]
fig, ax = plt.subplots(figsize=(7.2, 2.5)); xs = np.arange(len(tags)); wd = 0.26
for j, (k, lab, col) in enumerate(series):
    st = [boot(R[t]['H'][k]) if k in R[t]['H'] else (0, 0, 0, 1) for t in tags]
    ax.bar(xs + (j - 1) * wd, [x[0] for x in st], 0.24, color=col, edgecolor='none', label=lab,
           yerr=[[x[0] - x[1] for x in st], [x[2] - x[0] for x in st]], error_kw=dict(lw=0.6, capsize=1.5, ecolor='#444444'))
ax.set_xticks(xs); ax.set_xticklabels([R[t]['short'] for t in tags], fontsize=8)
ax.set_ylabel('$\\geq$365d Hit@10', fontsize=8); ax.tick_params(axis='y', labelsize=7.5)
ax.grid(axis='y', ls=':', alpha=0.35, color='#999999'); ax.set_axisbelow(True)
for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
ax.legend(fontsize=7, ncol=3, frameon=False, loc='upper right'); fig.tight_layout()
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(HERE, 'figs', f'fig_v4_main.{ext}'), bbox_inches='tight', dpi=200)

# 文本汇总
L = ['# 阶段 V2 汇总（两档热门权重；超参全部在 val 半边选；报告半边 ≥365d Hit@10；Δ ×1e-3）', '']
for t in tags:
    r = R[t]; n = NUM[r['short']]
    L.append(f"## {r['short']}: TRIP {n['hit']['trip']:.4f}（选 W={r['info']['trip'][1]}, s={r['info']['trip'][0]:g}）| ID bb {n['hit']['bb']:.4f} | WindowPop {n['hit'].get('windowpop', float('nan')):.4f}（W={r['info'].get('windowpop')}）"
             f" | Δbb {1000 * n['d_bb'][0]:+.1f} [{1000 * n['d_bb'][1]:+.1f},{1000 * n['d_bb'][2]:+.1f}] Holm p {n['holm_main'][0]:.3f}"
             + (f" | ΔWP {1000 * n['d_wp'][0]:+.1f} [{1000 * n['d_wp'][1]:+.1f},{1000 * n['d_wp'][2]:+.1f}] Holm p {n['holm_main'][1]:.3f}" if n['d_wp'] else ''))
    L.append('  消融(TRIP−变体): ' + ', '.join(f"{lab} {1000 * n['abl'][k][0]:+.1f}{'*' if (n['abl'][k][1] > 0 or n['abl'][k][2] < 0) else ''}" for k, lab in ABL if k in n['abl']))
    L.append(f"  全体用户 两档−单一权重 {1000 * n['d_single_all'][0]:+.1f} [{1000 * n['d_single_all'][1]:+.1f},{1000 * n['d_single_all'][2]:+.1f}]；选出 w_short={r['info']['trip'][2]['short']:g}, w_long={r['info']['trip'][2]['>365d']:g}")
    L.append('  稳健性 Δbb/ΔWP: ' + ', '.join(f"{c} {1000 * x['d_bb'][0]:+.1f}{'*' if x['d_bb'][1] > 0 else ''}/{1000 * x['d_wp'][0]:+.1f}{'*' if (x['d_wp'][1] > 0 or x['d_wp'][2] < 0) else ''}" for c, x in r['rob'].items()))
open(os.path.join(V, 'V2_SUMMARY.md'), 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
