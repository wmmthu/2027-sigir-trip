#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 AA-7：可复现性与“无泄漏”边界（PREREG 阶段 AA；描述性）。
每个类目：q=0.7 切分点 T；T 之后的测试样本按存储顺序交替分为选择半边（偶数位）与报告半边（奇数位）；
输出两半用户 ID 有序列表的 SHA-256、样本数；以及“未来物品”比例：候选集（全词表）中首个交互时间晚于
≥365d 报告用户回流时刻的物品占比（逐用户计算后取中位数与均值；首个交互时间取训练与测试样本中该物品作为目标或历史出现的最早时间，
历史物品无时间戳时以所在样本的目标时间为上界，因此该比例是下界）。
输出：results/x/aa/AA7_SUMMARY.md、aa7_numbers.json
"""
import os, sys, json, hashlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); OUT_D = os.path.join(ROOT, 'results', 'x', 'aa'); os.makedirs(OUT_D, exist_ok=True)
sys.path.insert(0, '/root/ext/deltagate_src')
from data_adapter import load_data
TAGS = ['video_games', 'cds_vinyl', 'movies_tv', 'kindle_store', 'grocery', 'toys_games', 'sports_outdoors', 'office_products', 'pet_supplies', 'cell_phones', 'electronics']
OUT = json.load(open(os.path.join(OUT_D, 'aa7_numbers.json'))) if os.path.exists(os.path.join(OUT_D, 'aa7_numbers.json')) else {}
for tag in (sys.argv[1:] or TAGS):
    d = load_data(f'/workspace/data/deltagate/amazon_{tag}_processed.pkl', seed=42)
    full, test, V = d['train_samples'], d['test_samples'], int(d['item_vocab_size'])
    tt = np.array([x.get('target_time', 0) for x in full if x.get('target_time', 0)]); T = float(np.quantile(tt, 0.7))
    after = [x for x in test if x.get('target_time', 0) and x['target_time'] >= T]
    val, rep = after[0::2], after[1::2]
    h = lambda ss: hashlib.sha256('\n'.join(str(x['user_id']) for x in ss).encode()).hexdigest()
    first = np.full(V + 1, np.inf)
    for x in full + test:
        t = x.get('target_time', 0)
        if not t:
            continue
        i = int(x['target_item']); first[i] = min(first[i], t)
        for j in x.get('seq_idx', []):
            if j > 0:
                first[j] = min(first[j], t)                                   # 历史物品：以样本目标时间为上界
    fs = np.sort(first[1:])
    ret = np.array([x['target_time'] for x in rep if x['bucket'] == '>365d'], float)
    fut = 1.0 - np.searchsorted(fs, ret, side='right') / V                      # 回流时刻尚未出现的物品占全词表比例
    OUT[tag] = dict(T=T, n_after=len(after), n_val=len(val), n_rep=len(rep), sha_val=h(val), sha_rep=h(rep),
                    future_items_median=float(np.median(fut)), future_items_mean=float(fut.mean()), vocab=V)
    print(tag, json.dumps(OUT[tag]), flush=True); del d, full, test
    json.dump(OUT, open(os.path.join(OUT_D, 'aa7_numbers.json'), 'w'), indent=1)
L = ['# 阶段 AA-7：两半划分哈希与“未来物品”比例', '', '| 类目 | T | 选择半边 n | 报告半边 n | SHA-256（选择/报告，前 12 位） | 回流时尚未出现的物品（中位数/均值） |', '|---|---|---|---|---|---|']
for t, o in OUT.items():
    L.append(f"| {t} | {int(o['T'])} | {o['n_val']:,} | {o['n_rep']:,} | {o['sha_val'][:12]} / {o['sha_rep'][:12]} | {o['future_items_median']:.1%} / {o['future_items_mean']:.1%} |")
open(os.path.join(OUT_D, 'AA7_SUMMARY.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
