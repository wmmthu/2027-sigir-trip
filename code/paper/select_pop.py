#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 P 分析（PREREG）：每个 gap 桶的热门权重 w_b 只在 val 半边选（该桶 Hit@10 最大，并列取较小 w），
报告半边一次性评估；与 TRIP(w=0)、WindowPop、纯 ID Backbone 做配对 bootstrap（B=5000）。
另：val 半边上 事后校准 vs 训练时校准（TRIP, w=0）。输出 results/pop/POP_SUMMARY.md 与 results/final/<tag>_vs_<model>pop.npz
"""
import os, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(HERE), 'results')
POP = os.path.join(RES, 'pop'); FIN = os.path.join(RES, 'final')
DS = [('video_games', 'VG'), ('cds_vinyl', 'CDs'), ('movies_tv', 'Movies'), ('kindle_store', 'Kindle'),
      ('grocery', 'Grocery'), ('toys_games', 'Toys'), ('sports_outdoors', 'Sports')]
BUCKETS = ['short', '30-90d', '90-180d', '180-365d', '>365d']
B = 5000


def boot(d):
    rng = np.random.default_rng(42); n = len(d)
    bs = np.concatenate([d[rng.integers(0, n, (500, n))].mean(axis=1) for _ in range(B // 500)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def f(t):
    m, lo, hi = t
    return f'{m:+.4f} [{lo:+.4f},{hi:+.4f}]' + ('*' if lo > 0 or hi < 0 else '')


def select(z):
    grid = z['grid']; ws = {}; rep = np.zeros(len(z['rep_hit']), dtype=np.int8)
    for b in BUCKETS:
        vm = z['val_bucket'] == b; rm = z['rep_bucket'] == b
        if vm.sum() == 0:
            gi = 0
        else:
            acc = z['val_hit'][vm].mean(0)
            gi = int(np.flatnonzero(acc >= acc.max() - 1e-12)[0])  # 并列取较小 w
        ws[b] = float(grid[gi]); rep[rm] = z['rep_hit'][rm, gi]
    return ws, rep


out = ['# 阶段 P：回流间隔加权的近期热门分数项（w_b 只在 val 半边选；报告半边，≥365d Hit@10，配对 bootstrap 95% CI）', '']
rows, wrows, crows, NUM = [], [], [], {}
for tag, s in DS:
    need = [os.path.join(POP, f'{tag}_pop_{m}.npz') for m in ('trip', 'bbtextalign', 'bb', 'tripT')]
    if not all(os.path.exists(x) for x in need):
        rows.append(f'| {s} | （未完成） |'); continue
    Z = {m: np.load(os.path.join(POP, f'{tag}_pop_{m}.npz')) for m in ('trip', 'bbtextalign', 'bb', 'tripT')}
    tgt = Z['trip']['rep_target']; m365 = Z['trip']['rep_bucket'] == '>365d'
    assert all((z['rep_target'] == tgt).all() for z in Z.values()), tag
    # 一致性：w=0 应与阶段 F 导出逐条一致（Kindle 纯 ID bb 为重训，单独标注）
    ok = {m: bool((Z[m]['rep_hit'][:, 0] == np.load(os.path.join(FIN, f'{tag}_vs_{k}.npz'))['hit']).all())
          for m, k in (('trip', 'tvfixtextalign'), ('bbtextalign', 'bbtextalign'), ('bb', 'bb'))}
    sel = {m: select(Z[m]) for m in ('trip', 'bbtextalign', 'bb')}
    for m, (ws, rep) in sel.items():
        np.savez_compressed(os.path.join(FIN, f'{tag}_vs_{m}pop.npz'), hit=rep, bucket=Z['trip']['rep_bucket'], target=tgt)
    wp = np.load(os.path.join(FIN, f'{tag}_vs_windowpop.npz'))['hit']
    new = ~np.isin(tgt.astype(np.int64), np.load(os.path.join(RES, 'text', f'{tag}_preT_seen.npy')))
    H = lambda x: x[m365].astype(float)
    trip0 = Z['trip']['rep_hit'][:, 0]; bb0 = Z['bb']['rep_hit'][:, 0]
    tp = sel['trip'][1]; bp = sel['bb'][1]; xp = sel['bbtextalign'][1]
    rows.append(f'| {s} | {H(bb0).mean():.4f} | {H(wp).mean():.4f} | {H(trip0).mean():.4f} | **{H(tp).mean():.4f}** | {H(bp).mean():.4f} | {H(xp).mean():.4f} | '
                f'{f(boot(H(tp) - H(trip0)))} | {f(boot(H(tp) - H(wp)))} | {f(boot(H(tp) - H(bb0)))} | {f(boot(H(tp) - H(bp)))} | {f(boot(H(tp) - H(xp)))} |')
    wrows.append(f"| {s} | " + ' | '.join(f"{sel[m][0]['>365d']:g}" for m in ('trip', 'bbtextalign', 'bb')) + ' | '
                 + ' / '.join(f"{sel['trip'][0][b]:g}" for b in BUCKETS) + f" | {'✓' if all(ok.values()) else ok} |")
    # 全体用户 & 新物品子组
    rows_all = f"{trip0.mean():.4f} → {tp.mean():.4f}（WindowPop {wp.mean():.4f}，纯ID bb {bb0.mean():.4f}）"
    nm = new[m365]
    crows.append(f"| {s} | {H(trip0)[nm].mean():.4f} → {H(tp)[nm].mean():.4f}（WindowPop {H(wp)[nm].mean():.4f}） | "
                 f"{H(trip0)[~nm].mean():.4f} → {H(tp)[~nm].mean():.4f}（WindowPop {H(wp)[~nm].mean():.4f}） | {rows_all} |")
    # val 半边：事后 vs 训练时校准（TRIP, w=0）
    vb = Z['trip']['val_bucket']; v365 = vb == '>365d'
    sel_metric = lambda z: np.mean([z['val_hit'][vb == b, 0].mean() for b in BUCKETS if b != 'short' and (vb == b).any()])
    NUM[s] = dict(val_posthoc_365=float(Z['trip']['val_hit'][v365, 0].mean()), val_trainT_365=float(Z['tripT']['val_hit'][v365, 0].mean()),
                  val_posthoc_sel=float(sel_metric(Z['trip'])), val_trainT_sel=float(sel_metric(Z['tripT'])),
                  w=sel['trip'][0], consistent=ok)

out += ['## 表 P1：≥365d Hit@10（报告半边）', '',
        '| 数据集 | 纯ID bb | WindowPop | TRIP | **TRIP+pop** | 纯ID bb+pop | bb+文本+校准+pop | TRIP+pop − TRIP | TRIP+pop − WindowPop | TRIP+pop − 纯ID bb | TRIP+pop − 纯ID bb+pop | TRIP+pop − (bb+文本+校准+pop) |',
        '|---|---|---|---|---|---|---|---|---|---|---|---|'] + rows
out += ['', '## 表 P2：val 半边选出的 ≥365d 权重 w（TRIP / bb+文本+校准 / 纯ID bb）与 TRIP 各桶 w（short/30-90/90-180/180-365/≥365）；w=0 一致性检查', '',
        '| 数据集 | w≥365d: TRIP / bb+文本+校准 / 纯ID bb | TRIP 各桶 w | w=0 与阶段 F 逐条一致 |', '|---|---|---|---|'] + wrows
out += ['', '## 表 P3：子组与全体用户', '', '| 数据集 | 新物品目标：TRIP → TRIP+pop | 已见物品目标：TRIP → TRIP+pop | 全体用户 Hit@10：TRIP → TRIP+pop |', '|---|---|---|---|'] + crows
out += ['', '## 表 P4：val 半边（选择用）上 事后校准 vs 训练时校准（TRIP，w=0）', '',
        '| 数据集 | ≥365d 事后 | ≥365d 训练时 | 选择指标(非short桶均值) 事后 | 训练时 | val 半边支持事后？ |', '|---|---|---|---|---|---|']
for s, v in NUM.items():
    out.append(f"| {s} | {v['val_posthoc_365']:.4f} | {v['val_trainT_365']:.4f} | {v['val_posthoc_sel']:.4f} | {v['val_trainT_sel']:.4f} | {'是' if v['val_posthoc_sel'] >= v['val_trainT_sel'] else '否'} |")
open(os.path.join(POP, 'POP_SUMMARY.md'), 'w').write('\n'.join(out) + '\n')
json.dump(NUM, open(os.path.join(POP, 'pop_numbers.json'), 'w'), indent=1, default=str)
print('\n'.join(out))
