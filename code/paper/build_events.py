#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 AC-4(ii)：由原始 5-core 文件构建完整交互事件流（每条交互：物品编号、时间），物品编号用处理后数据的 item_to_idx。
包含每个用户的首次与末次交互（训练样本目标流不含这两类）。输出 data/deltagate/events_<tag>.npz（item, time），并打印与训练样本目标流的条数对比。
用法：python build_events.py <tag> <Raw_File_Stem>"""
import sys, gzip, json
import numpy as np
sys.path.insert(0, '/root/ext/deltagate_src')
from data_adapter import load_data
tag, stem = sys.argv[1], sys.argv[2]
d = load_data(f'/workspace/data/deltagate/amazon_{tag}_processed.pkl', seed=42)
m = d['item_to_idx']; ntr = sum(1 for s in d['train_samples'] if s.get('target_time')); del d
it, tm, miss = [], [], 0
with gzip.open(f'/workspace/data/deltagate/{stem}_5.json.gz', 'rt') as f:
    for line in f:
        try:
            r = json.loads(line)
        except Exception:
            continue
        a, t = r.get('asin'), r.get('unixReviewTime')
        if a is None or t is None or a not in m:
            miss += 1; continue
        it.append(m[a]); tm.append(int(t))
np.savez_compressed(f'/workspace/data/deltagate/events_{tag}.npz', item=np.array(it, dtype=np.int64), time=np.array(tm, dtype=np.int64))
print(f'{tag}: 事件 {len(it):,}（未映射 {miss}）；训练样本目标 {ntr:,}；比值 {len(it) / ntr:.3f}')
