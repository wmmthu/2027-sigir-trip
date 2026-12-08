#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 V：WindowPop 基线在 val 半边选窗口（与 TRIP 同一准则）。给定 q，对 W∈{30,60,90,180} 计算 val 与报告半边的逐用户 hit。
复现切分：load_data(seed=42) → time_cut_q=q → val = test[0::2]、报告 = test[1::2]；计数口径同 pop_baselines.py（回流窗口前一窗口，排除测试目标）。
输出 results/v/<tag>_windowpop_q<q>.npz: windows, val_hit[n,W], val_bucket, val_target, rep_hit[n,W], rep_bucket, rep_target。
用法: python pop_baselines_v.py <tag> <q>
"""
import sys, os
import numpy as np
from collections import Counter
sys.path.insert(0, '/root/ext/deltagate_src')
from data_adapter import load_data

tag, q = sys.argv[1], float(sys.argv[2]); WINS = [30, 60, 90, 180]
OUT = '/workspace/studies/anchors/2607.19802_deltagate/results/v'; os.makedirs(OUT, exist_ok=True)
d = load_data(f'/workspace/data/deltagate/amazon_{tag}_processed.pkl', seed=42)
full = d['train_samples']; test = d['test_samples']
tt = np.array([s.get('target_time', 0) for s in full if s.get('target_time', 0)])
T = float(np.quantile(tt, q))
pre = [s for s in full if s.get('target_time', 0) and s['target_time'] < T]
test = [s for s in test if s.get('target_time', 0) and s['target_time'] >= T]
halves = {'val': test[0::2], 'rep': test[1::2]}
glob = Counter(int(s['target_item']) for s in pre); g10 = set(i for i, _ in glob.most_common(10))
t0 = min(s['target_time'] for s in full if s.get('target_time')); t1 = max(s['target_time'] for s in full if s.get('target_time'))
res = {'windows': np.array(WINS)}
for nm, ss in halves.items():
    res[f'{nm}_target'] = np.array([int(s['target_idx']) for s in ss]); res[f'{nm}_bucket'] = np.array([s['bucket'] for s in ss])
    res[f'{nm}_hit'] = np.zeros((len(ss), len(WINS)), dtype=np.int8)
for wi, wd in enumerate(WINS):
    L = wd * 86400; N = int((t1 - t0) // L) + 1
    byp = [Counter() for _ in range(N)]
    for s in full:
        t = s.get('target_time')
        if t:
            byp[min(N - 1, int((t - t0) // L))][int(s['target_item'])] += 1
    top = {}
    def wtop(p):
        if p not in top:
            top[p] = set(i for i, _ in byp[p - 1].most_common(10)) if 1 <= p <= N else g10
        return top[p]
    for nm, ss in halves.items():
        res[f'{nm}_hit'][:, wi] = [int(int(s['target_idx']) in wtop(min(N, int((s['target_time'] - t0) // L)))) for s in ss]
np.savez_compressed(os.path.join(OUT, f'{tag}_windowpop_q{q}.npz'), **res)
m = res['rep_bucket'] == '>365d'
print(f'{tag} q={q}: 报告半边 ≥365d WindowPop 各窗口 ' + ' / '.join(f'{w}d {res["rep_hit"][m, i].mean():.4f}' for i, w in enumerate(WINS)))
