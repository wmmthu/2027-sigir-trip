#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""非个性化流行度基线（评审要求，CPU，无训练），与 results/final 报告半边逐用户配对：
  GlobalPop  : T 前训练目标计数的 top-10（静态）
  WindowPop  : 回流窗口前一个 90 天窗口(p-1)的计数 top-10，计数含 T 后、回流窗口之前的训练交互（与 --tc_counts_full 相同口径；可含新物品）
复现 train.py 的切分：load_data(seed=42) → time_cut_q=0.7 → val_split（报告半边 = test[1::2]）；周期定义同 train.py（PERIOD_T0 = 全训练集最早目标时间）。
输出 results/final/<tag>_vs_globalpop.npz / _windowpop.npz（hit/bucket/target，与其他臂对齐）。用法: python pop_baselines.py <tag>
"""
import sys, os
import numpy as np
from collections import Counter
sys.path.insert(0, '/root/ext/deltagate_src')
from data_adapter import load_data

tag = sys.argv[1]
OUT = '/workspace/studies/anchors/2607.19802_deltagate/results/final'
d = load_data(f'/workspace/data/deltagate/amazon_{tag}_processed.pkl', seed=42)
full = d['train_samples']; test = d['test_samples']
tt = np.array([s.get('target_time', 0) for s in full if s.get('target_time', 0)])
T = float(np.quantile(tt, 0.7))
pre = [s for s in full if s.get('target_time', 0) and s['target_time'] < T]
test = [s for s in test if s.get('target_time', 0) and s['target_time'] >= T]
rep = test[1::2]  # 报告半边

glob = Counter(int(s['target_item']) for s in pre)
g10 = set(i for i, _ in glob.most_common(10))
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
ref = np.load(os.path.join(OUT, f'{tag}_vs_bb.npz'))
assert len(ref['target']) == len(tgt) and (ref['target'] == tgt).all(), '报告半边样本与训练导出不一致'
hg = np.array([int(t in g10) for t in tgt], dtype=np.int8)
hw = np.array([int(t in wtop(min(N, int((s['target_time'] - t0) // L)))) for t, s in zip(tgt, rep)], dtype=np.int8)
for name, h in (('globalpop', hg), ('windowpop', hw)):
    np.savez_compressed(os.path.join(OUT, f'{tag}_vs_{name}.npz'), hit=h, bucket=bucket, target=tgt)
m = bucket == '>365d'
print(f'{tag}: 报告半边 {len(rep)}（与训练导出逐条一致），≥365d GlobalPop {hg[m].mean():.4f} WindowPop {hw[m].mean():.4f} | 全体 {hg.mean():.4f} / {hw.mean():.4f}')
