#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 阶段 AC-4：同 pop_rank_short_x.py（q=0.7，窗口 7–180 天），另输出悲观并列名次（计数 ≥ 目标的物品数），以及用完整事件流（data/deltagate/events_<tag>.npz）计数的两种名次。输出 results/x/explore/<tag>_windowpop_ac.npz：{val,rep}_{rank,rankp,rankF,rankFp}。
"""阶段 W-B/W-A：WindowPop 的逐用户目标名次（q=0.7，W∈{30,60,90,180}，选择/报告两半）。
计数口径同 pop_baselines_v.py：回流所在窗口的前一个窗口里、所有样本目标的计数；p=0 回退 T 前全局计数。
名次 = 1 + 计数严格更高的物品数 + 计数相同且编号更小的物品数（并列按物品编号打破；与 Hit@10 的 most_common 打破方式可能略有不同）。
同时输出 hit（名次 ≤ 10），供新类目（W-A）的 WindowPop 选窗使用。
输出 results/w/<tag>_windowpop_short_rank.npz: windows, {val,rep}_{rank[n,W],hit[n,W],bucket,target}
用法: python pop_rank_w.py <tag>
"""
import sys, os
import numpy as np
sys.path.insert(0, '/root/ext/deltagate_src')
from data_adapter import load_data

tag = sys.argv[1]; q = 0.7; WINS = [7, 14, 30, 60, 90, 180]
OUT = '/workspace/studies/anchors/2607.19802_deltagate/results/x/explore'; os.makedirs(OUT, exist_ok=True)
d = load_data(f'/workspace/data/deltagate/amazon_{tag}_processed.pkl', seed=42)
full = d['train_samples']; test = d['test_samples']; V = int(d['item_vocab_size'])
tt = np.array([s.get('target_time', 0) for s in full if s.get('target_time', 0)])
T = float(np.quantile(tt, q))
pre = [s for s in full if s.get('target_time', 0) and s['target_time'] < T]
test = [s for s in test if s.get('target_time', 0) and s['target_time'] >= T]
halves = {'val': test[0::2], 'rep': test[1::2]}
glob = np.zeros(V + 1, dtype=np.int64)
for s in pre:
    glob[int(s['target_item'])] += 1
t0 = min(s['target_time'] for s in full if s.get('target_time')); t1 = max(s['target_time'] for s in full if s.get('target_time'))
res = {'windows': np.array(WINS)}
for nm, ss in halves.items():
    res[f'{nm}_target'] = np.array([int(s['target_idx']) for s in ss]); res[f'{nm}_bucket'] = np.array([s['bucket'] for s in ss])
    res[f'{nm}_rank'] = np.zeros((len(ss), len(WINS)), dtype=np.int32)
idx = np.arange(V + 1)


def rank_table(cnt):
    """每个物品的名次（计数降序，并列按编号升序）；第 0 号 padding 排在最后。"""
    c = cnt.astype(np.int64).copy(); c[0] = -1
    order = np.lexsort((idx, -c)); rk = np.empty(V + 1, dtype=np.int64); rk[order] = np.arange(1, V + 2)
    return rk


ev = np.load(f'/workspace/data/deltagate/events_{tag}.npz'); et, ei = ev['time'].astype(np.float64), ev['item'].astype(np.int64)
for nm in halves:
    for k in ('rankp', 'rankF', 'rankFp'):
        res[f'{nm}_{k}'] = np.zeros_like(res[f'{nm}_rank'])
for wi, wd in enumerate(WINS):
    L = wd * 86400; N = int((t1 - t0) // L) + 1
    cnt = np.zeros((N, V + 1), dtype=np.int64)
    for s in full:
        t = s.get('target_time')
        if t:
            cnt[min(N - 1, int((t - t0) // L)), int(s['target_item'])] += 1
    NF = int((max(t1, et.max()) - t0) // L) + 1                             # PATCHAD1：完整事件流的窗口覆盖到事件最晚时间
    cF = np.zeros((NF, V + 1), dtype=np.int64); ok = et >= t0                 # 完整事件流；早于 t0 的丢弃（与 PATCHAC1 一致）
    np.add.at(cF, (((et[ok] - t0) // L).astype(np.int64), ei[ok]), 1)
    for key, C, NN in (('', cnt, N), ('F', cF, NF)):
        cache = {}
        for nm, ss in halves.items():
            r, rp = res[f'{nm}_rank{key}'], res[f'{nm}_rank{key}p']
            for i, s in enumerate(ss):
                p = min(NN, int((s['target_time'] - t0) // L))
                if p not in cache:
                    c = (C[p - 1] if 1 <= p <= NN else glob).astype(np.int64).copy(); c[0] = -1
                    cache[p] = (rank_table(c), c)
                rk, c = cache[p]; ti = int(s['target_idx'])
                r[i, wi] = rk[ti]; rp[i, wi] = int((c >= c[ti]).sum())          # 悲观：计数 ≥ 目标的物品数（含目标）
for nm in halves:
    res[f'{nm}_hit'] = (res[f'{nm}_rank'] <= 10).astype(np.int8)
np.savez_compressed(os.path.join(OUT, f'{tag}_windowpop_ac.npz'), **res)
m = res['rep_bucket'] == '>365d'
print(f'{tag}: 报告半边 ≥365d WindowPop Hit@10（按名次）' + ' / '.join(f'{w}d {res["rep_hit"][m, i].mean():.4f}' for i, w in enumerate(WINS)))
