#!/usr/bin/env python3
# 阶段 AB-4：同 decaypop_x.py，只把衰减计数的刷新块长从 30 天改为 7 天，输出 <tag>_decaypop7_rank.npz。
# -*- coding: utf-8 -*-
"""阶段 X-3(a)：DecayPop 基线（非个性化，时间衰减热门）的逐用户目标名次与 hit。
口径与 train.py PATCHX3 相同：30 天块（从全部数据最早一条交互 t0 起算）；用户所在块 b 的计数 =
块 b 起点之前所有交互（所有样本的目标，含 T 后、回流前的交互，与 --tc_counts_full / WindowPop 同口径）的
指数衰减和 Σ 0.5^{(起点 − t_i)/h}；b=0 回退 T 前全局计数。h ∈ {7,14,30,60,90,180,365}。
名次 = 1 + 计数严格更高的物品数 + 计数相同且编号更小的物品数（与 pop_rank_w.py 的 WindowPop 相同）。
输出 results/x/<tag>_decaypop7_rank.npz: windows(= −h), {val,rep}_{rank[n,H],hit[n,H],bucket,target}
用法: python decaypop_x.py <tag>
"""
import sys, os
import numpy as np
sys.path.insert(0, '/root/ext/deltagate_src')
from data_adapter import load_data

tag = sys.argv[1]; q = 0.7; HS = [7, 14, 30, 60, 90, 180, 365]
OUT = '/workspace/studies/anchors/2607.19802_deltagate/results/x'; os.makedirs(OUT, exist_ok=True)
d = load_data(f'/workspace/data/deltagate/amazon_{tag}_processed.pkl', seed=42)
full = d['train_samples']; test = d['test_samples']; V = int(d['item_vocab_size'])
tt = np.array([s.get('target_time', 0) for s in full if s.get('target_time', 0)])
T = float(np.quantile(tt, q))
pre = [s for s in full if s.get('target_time', 0) and s['target_time'] < T]
test = [s for s in test if s.get('target_time', 0) and s['target_time'] >= T]
halves = {'val': test[0::2], 'rep': test[1::2]}
glob = np.zeros(V + 1, dtype=np.float64)
for s in pre:
    glob[int(s['target_item'])] += 1
ft = np.array([s['target_time'] for s in full if s.get('target_time')], dtype=np.float64)
fi = np.array([int(s['target_item']) for s in full if s.get('target_time')], dtype=np.int64)
t0, t1 = ft.min(), ft.max(); L = 7 * 86400; N = int((t1 - t0) // L) + 1
fq = np.minimum(N - 1, ((ft - t0) // L).astype(np.int64))
res = {'windows': -np.array(HS)}
for nm, ss in halves.items():
    res[f'{nm}_target'] = np.array([int(s['target_idx']) for s in ss]); res[f'{nm}_bucket'] = np.array([s['bucket'] for s in ss])
    res[f'{nm}_rank'] = np.zeros((len(ss), len(HS)), dtype=np.int32)
    res[f'{nm}_blk'] = np.minimum(N, ((np.array([s['target_time'] for s in ss], dtype=np.float64) - t0) // L).astype(np.int64))
idx = np.arange(V + 1)


def rank_table(cnt):
    c = cnt.astype(np.float64).copy(); c[0] = -1
    order = np.lexsort((idx, -c)); rk = np.empty(V + 1, dtype=np.int64); rk[order] = np.arange(1, V + 2)
    return rk


for hi, h in enumerate(HS):
    E = np.zeros((N, V + 1)); np.add.at(E, (fq, fi), 0.5 ** ((t0 + (fq + 1) * L - ft) / (h * 86400)))
    r = 0.5 ** (L / (h * 86400))
    need = sorted(set(np.concatenate([res['val_blk'], res['rep_blk']]).tolist()))
    Dq = np.zeros(V + 1); tabs = {}; q_ = 0
    for b in range(0, N + 1):  # Dq = 块 b 起点之前的衰减计数
        if b in need:
            tabs[b] = rank_table(glob if b == 0 else Dq)
        if b < N:
            Dq = Dq * r + E[b]
    for nm in halves:
        res[f'{nm}_rank'][:, hi] = [tabs[b][t] for b, t in zip(res[f'{nm}_blk'], res[f'{nm}_target'])]
    del E
for nm in halves:
    res[f'{nm}_hit'] = (res[f'{nm}_rank'] <= 10).astype(np.int8)
np.savez_compressed(os.path.join(OUT, f'{tag}_decaypop7_rank.npz'), **res)
m = res['val_bucket'] == '>365d'
print(tag, 'val >365d hit by h:', dict(zip(HS, res['val_hit'][m].mean(0).round(4))))
