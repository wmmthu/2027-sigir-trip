#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 AE-0（PREREG 阶段 AE-0，2026-12-05 推送后运行）：WindowPop 并列规则的对称性检查（CPU）。
计数口径与 pop_rank_short_x.py 完全相同（训练样本目标流、回流所在块的前一块、q=0.7、窗口 7–180 天、p=0 回退 T 前全局计数）。
对每个用户、每个窗口输出：编号规则名次 rank（并列按编号升序，既有口径）、g = 计数严格高于目标的物品数、e = 与目标计数相同的物品数（含目标）。
  期望规则得分 = clip((10 − g) / e, 0, 1)（均匀随机打破并列的期望命中）；乐观规则命中 = g < 10；悲观规则命中 = g + e ≤ 10。
用法: python pop_ties_ae0.py <tag>          → results/x/ae0/<tag>_windowpop_ties.npz（先核对编号规则命中与既有文件完全一致）
      python pop_ties_ae0.py --summary       → results/x/ae0/AE0_SUMMARY.md、ae0_numbers.json、paper/tab_ae0.tex（宏 \\AEtabTies）
"""
import sys, os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); RES = os.path.join(ROOT, 'results')
OUT = os.path.join(RES, 'x', 'ae0'); os.makedirs(OUT, exist_ok=True)
E = os.path.join(RES, 'x', 'explore'); Z = os.path.join(RES, 'x', 'z')
WINS = [7, 14, 30, 60, 90, 180]; q = 0.7
DS = ['video_games', 'cds_vinyl', 'movies_tv', 'kindle_store', 'grocery', 'toys_games', 'sports_outdoors']
BL = ['office_products', 'pet_supplies', 'cell_phones', 'electronics']
NAME = {'video_games': 'Video Games', 'cds_vinyl': 'CDs \\& Vinyl', 'movies_tv': 'Movies \\& TV', 'kindle_store': 'Kindle Store', 'grocery': 'Grocery',
        'toys_games': 'Toys \\& Games', 'sports_outdoors': 'Sports', 'office_products': 'Office Products', 'pet_supplies': 'Pet Supplies',
        'cell_phones': 'Cell Phones', 'electronics': 'Electronics'}


def compute(tag):
    sys.path.insert(0, '/root/ext/deltagate_src')
    from data_adapter import load_data
    d = load_data(f'/workspace/data/deltagate/amazon_{tag}_processed.pkl', seed=42)
    full = d['train_samples']; test = d['test_samples']; V = int(d['item_vocab_size'])
    et = np.array([s.get('target_time', 0) or 0 for s in full], dtype=np.float64); ei = np.array([int(s['target_item']) for s in full], dtype=np.int64)
    ok = et > 0; et, ei = et[ok], ei[ok]
    T = float(np.quantile(et, q)); t0, t1 = float(et.min()), float(et.max())
    glob = np.bincount(ei[et < T], minlength=V + 1).astype(np.int64)
    test = [s for s in test if s.get('target_time', 0) and s['target_time'] >= T]
    halves = {'val': test[0::2], 'rep': test[1::2]}; idx = np.arange(V + 1)
    res = {'windows': np.array(WINS)}
    for nm, ss in halves.items():
        res[f'{nm}_target'] = np.array([int(s['target_idx']) for s in ss]); res[f'{nm}_bucket'] = np.array([s['bucket'] for s in ss])
        for k in ('rank', 'g', 'e'):
            res[f'{nm}_{k}'] = np.zeros((len(ss), len(WINS)), dtype=np.int32)
    for wi, wd in enumerate(WINS):
        L = wd * 86400; N = int((t1 - t0) // L) + 1
        blk = np.minimum(N - 1, ((et - t0) // L).astype(np.int64)); order = np.argsort(blk, kind='stable'); bs, items = blk[order], ei[order]
        starts = np.searchsorted(bs, np.arange(N + 1))
        cache = {}
        for nm, ss in halves.items():
            tt = np.array([s['target_time'] for s in ss], dtype=np.float64); P = np.minimum(N, ((tt - t0) // L).astype(np.int64)); tg = res[f'{nm}_target']
            for p in np.unique(P):
                if p not in cache:
                    c = (np.bincount(items[starts[p - 1]:starts[p]], minlength=V + 1) if 1 <= p <= N else glob).astype(np.int64).copy(); c[0] = -1
                    o = np.lexsort((idx, -c)); rk = np.empty(V + 1, dtype=np.int64); rk[o] = np.arange(1, V + 2)
                    cache[p] = (c, rk, np.sort(c[1:]))
                c, rk, sc = cache[p]; m = np.flatnonzero(P == p); ct = c[tg[m]]
                hi = np.searchsorted(sc, ct, 'right'); lo = np.searchsorted(sc, ct, 'left')
                res[f'{nm}_rank'][m, wi] = rk[tg[m]]; res[f'{nm}_g'][m, wi] = V - hi; res[f'{nm}_e'][m, wi] = hi - lo
    old = np.load(os.path.join(E, f'{tag}_windowpop_short_rank.npz'))                # 核对：编号规则与既有文件逐用户一致
    for nm in halves:
        assert (old[f'{nm}_target'] == res[f'{nm}_target']).all() and (old[f'{nm}_rank'] == res[f'{nm}_rank']).all(), f'{tag} {nm}: 与既有编号规则名次不一致'
        assert (res[f'{nm}_g'] + 1 <= res[f'{nm}_rank']).all() and (res[f'{nm}_rank'] <= res[f'{nm}_g'] + res[f'{nm}_e']).all()
    np.savez_compressed(os.path.join(OUT, f'{tag}_windowpop_ties.npz'), **res)
    m = res['rep_bucket'] == '>365d'
    print(f'{tag}: 与既有编号规则名次逐用户一致；≥365d 报告半边 7 天窗口：乐观 {(res["rep_g"][m, 0] < 10).mean():.4f} / 编号 {(res["rep_rank"][m, 0] <= 10).mean():.4f} / '
          f'悲观 {(res["rep_g"][m, 0] + res["rep_e"][m, 0] <= 10).mean():.4f}', flush=True)


def credit(z, half, rule):
    g, e, r = z[f'{half}_g'].astype(float), z[f'{half}_e'].astype(float), z[f'{half}_rank']
    if rule == 'index':
        return (r <= 10).astype(float)
    if rule == 'optimistic':
        return (g < 10).astype(float)
    if rule == 'pessimistic':
        return (g + e <= 10).astype(float)
    return np.clip((10 - g) / e, 0, 1)                                              # expected


def summary():
    src = open(os.path.join(HERE, 'make_tables_v4.py')).read(); ns = {'__file__': os.path.join(HERE, 'make_tables_v4.py')}
    exec(compile(src[:src.index('NUM, R = {}, {}')], 'v4head', 'exec'), ns)
    select, boot, holm, NS = ns['select'], ns['boot'], ns['holm'], ns['NS']
    R = {}; L = ['# 阶段 AE-0：WindowPop 并列规则的对称性检查（报告半边 ≥365d Hit@10；Δ = TRIP − WindowPop，×1e-3，配对用户 bootstrap B=5000）', '']
    for tag in DS + BL:
        z = np.load(os.path.join(OUT, f'{tag}_windowpop_ties.npz')); zs = np.load(os.path.join(Z, f'{tag}_tripshort.npz'))
        assert (zs['rep_target'] == z['rep_target']).all(); trip = select(zs)[0].astype(float); m = z['rep_bucket'] == '>365d'; vb = z['val_bucket']; r = {'n': int(m.sum()), 'trip': float(trip[m].mean())}
        for rule in ('index', 'expected', 'optimistic', 'pessimistic'):
            cv, cr = credit(z, 'val', rule), credit(z, 'rep', rule)
            sc = [np.mean([cv[vb == b, wi].mean() for b in NS]) for wi in range(len(WINS))]
            wi = max(range(len(WINS)), key=lambda i: (round(sc[i], 12), -abs(WINS[i] - 90) * 1e-9))
            t = boot(trip[m] - cr[m, wi])
            r[rule] = dict(L=WINS[wi], hit=float(cr[m, wi].mean()), d=list(t))
        g0, e0 = z['rep_g'][m, WINS.index(r['index']['L'])], z['rep_e'][m, WINS.index(r['index']['L'])]
        r['tied_at_cutoff'] = float(((g0 < 10) & (g0 + e0 > 10)).mean())             # 目标与第 10 名并列（规则会影响是否命中）的用户占比
        R[tag] = r
    for fam in (DS, BL):
        for rule in ('index', 'expected', 'optimistic', 'pessimistic'):
            adj = holm([R[t][rule]['d'][3] for t in fam])
            for t, a in zip(fam, adj):
                R[t][rule]['holm'] = a
    rows = []
    f = lambda x: f"{1000 * x['d'][0]:+.1f} [{1000 * x['d'][1]:+.1f},{1000 * x['d'][2]:+.1f}] Holm {x['holm']:.4f}"
    for tag in DS + BL:
        r = R[tag]
        L.append(f"- **{tag}**（n={r['n']}，TRIP {r['trip']:.4f}，并列影响命中的用户 {r['tied_at_cutoff']:.1%}）：编号 {r['index']['hit']:.4f}（L={r['index']['L']}）Δ {f(r['index'])}；"
                 f"**期望 {r['expected']['hit']:.4f}（L={r['expected']['L']}）Δ {f(r['expected'])}**；乐观 {r['optimistic']['hit']:.4f}（L={r['optimistic']['L']}）Δ {f(r['optimistic'])}；"
                 f"悲观 {r['pessimistic']['hit']:.4f}（L={r['pessimistic']['L']}）Δ {f(r['pessimistic'])}")

        def cell(x, dag=True):
            lo, hi = 1000 * x['d'][1], 1000 * x['d'][2]; b = lo > 0 or hi < 0
            fb = lambda v: f'{v:+.2f}' if b and v != 0 and abs(v) < 0.05 else f'{v:+.1f}'
            s = f"{1000 * x['d'][0]:+.1f}"; s = f'\\textbf{{{s}}}' if b else s
            return s + ('$^\\dagger$' if dag and x['holm'] < 0.05 else '') + f'\\,{{\\scriptsize[{fb(lo)},{fb(hi)}]}}'
        rows.append(f"{NAME[tag]} & {100 * r['tied_at_cutoff']:.1f}\\% & {r['index']['hit']:.4f} & {r['expected']['hit']:.4f} & {r['optimistic']['hit']:.4f} & {r['trip']:.4f} & "
                    f"{cell(r['expected'])} & {cell(r['optimistic'], dag=False)} \\\\" + ('\n\\midrule' if tag == DS[-1] else ''))
    lost = [t for t in DS + BL if not (R[t]['expected']['holm'] < 0.05 and R[t]['expected']['d'][0] > 0)]
    L += ['', f"期望规则下 Holm 不再显著（或方向不为正）的类目：{lost or '无'}；其中开发类目 {len([t for t in lost if t in DS])} 个。",
          f"乐观规则下区间不再排除 0 或方向反转的类目：{[t for t in DS + BL if not R[t]['optimistic']['d'][1] > 0]}"]
    json.dump(R, open(os.path.join(OUT, 'ae0_numbers.json'), 'w'), indent=1)
    open(os.path.join(OUT, 'AE0_SUMMARY.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
    open(os.path.join(HERE, 'tab_ae0.tex'), 'w').write('\\newcommand{\\AEtabTies}{%\n' + '\n'.join(rows) + '}\n')


if __name__ == '__main__':
    summary() if sys.argv[1] == '--summary' else compute(sys.argv[1])
