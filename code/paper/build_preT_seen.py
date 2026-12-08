#!/usr/bin/env python3
# 计算全局时间切分(q=0.7)下 T 前已见物品集合(target_idx + seq_idx)，供 ci_text.py 新物品/已见子组。
import sys, numpy as np
sys.path.insert(0, '/root/ext/deltagate_src')
from data_adapter import load_data
n = sys.argv[1]
d = load_data(f'/workspace/data/deltagate/amazon_{n}_processed.pkl', seed=42)
tr = d['train_samples']
tt = np.array([s['target_time'] for s in tr if s.get('target_time')]); T = float(np.quantile(tt, 0.7))
seen = set()
for s in tr:
    if s.get('target_time', 0) and s['target_time'] < T:
        seen.add(int(s['target_idx'])); seen.update(s['seq_idx'])
np.save(f'/workspace/studies/anchors/2607.19802_deltagate/results/text/{n}_preT_seen.npy', np.array(sorted(seen)))
print(n, 'preT seen items', len(seen))
