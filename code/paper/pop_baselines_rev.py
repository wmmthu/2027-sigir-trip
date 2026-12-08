#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 R2（多切分点）：给定 q 复现切分（load_data(seed=42) → time_cut_q=q → val_split 报告半边 = test[1::2]），
输出 results/rev/<tag>_cut<q>_windowpop.npz（hit/bucket/target，与该切分的训练导出逐条对齐）与 <tag>_cut<q>_preT_seen.npy。
口径与 pop_baselines.py 相同。用法: python pop_baselines_rev.py <tag> <q>
"""
import sys, os
import numpy as np
from collections import Counter
sys.path.insert(0, '/root/ext/deltagate_src')
from data_adapter import load_data

tag, q = sys.argv[1], float(sys.argv[2])
OUT = '/workspace/studies/anchors/2607.19802_deltagate/results/rev'
d = load_data(f'/workspace/data/deltagate/amazon_{tag}_processed.pkl', seed=42)
full = d['train_samples']; test = d['test_samples']
tt = np.array([s.get('target_time', 0) for s in full if s.get('target_time', 0)])
T = float(np.quantile(tt, q))
pre = [s for s in full if s.get('target_time', 0) and s['target_time'] < T]
test = [s for s in test if s.get('target_time', 0) and s['target_time'] >= T]
rep = test[1::2]
seen = set()
for s in pre:
    seen.add(int(s['target_idx'])); seen.update(s['seq_idx'])
np.save(os.path.join(OUT, f'{tag}_cut{q}_preT_seen.npy'), np.array(sorted(seen)))
glob = Counter(int(s['target_item']) for s in pre); g10 = set(i for i, _ in glob.most_common(10))
L = 90 * 86400
t0 = min(s['target_time'] for s in full if s.get('target_time'))
N = int((max(s['target_time'] for s in full if s.get('target_time')) - t0) // L) + 1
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
tgt = np.array([int(s['target_idx']) for s in rep]); bucket = np.array([s['bucket'] for s in rep])
hw = np.array([int(t in wtop(min(N, int((s['target_time'] - t0) // L)))) for t, s in zip(tgt, rep)], dtype=np.int8)
np.savez_compressed(os.path.join(OUT, f'{tag}_cut{q}_windowpop.npz'), hit=hw, bucket=bucket, target=tgt)
m = bucket == '>365d'
print(f'{tag} q={q}: 报告半边 {len(rep)}, ≥365d n={m.sum()}, WindowPop ≥365d {hw[m].mean():.4f}, 新物品占比 {np.mean([t not in seen for t in tgt[m]]):.1%}')
