#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 X-B：按预注册规则选盲验证类目——只算数据描述量，不训练、不评估任何模型。
对每个候选 pkl：q=0.7 时间切分；选择半边（T 后返回者按存储顺序的偶数位，与 --val_split 相同）中 ≥365d 用户数，
以及其中"目标物品在 T 前从未出现"（不在 T 前任何训练样本的 target/seq 中，与 build_preT_seen.py 同口径）的比例。
规则：选择半边 ≥365d 用户 ≥ 1,500 的候选中取比例最高者。
用法: python select_blind_x.py <tag> ...   输出追加到 results/x/blind_select.json
"""
import sys, os, json
import numpy as np
sys.path.insert(0, '/root/ext/deltagate_src')
from data_adapter import load_data

OUT = '/workspace/studies/anchors/2607.19802_deltagate/results/x'; os.makedirs(OUT, exist_ok=True)
P = os.path.join(OUT, 'blind_select.json')
R = json.load(open(P)) if os.path.exists(P) else {}
for tag in sys.argv[1:]:
    d = load_data(f'/workspace/data/deltagate/amazon_{tag}_processed.pkl', seed=42)
    tr = d['train_samples']; te = d['test_samples']
    tt = np.array([s['target_time'] for s in tr if s.get('target_time')]); T = float(np.quantile(tt, 0.7))
    seen = set()
    for s in tr:
        if s.get('target_time', 0) and s['target_time'] < T:
            seen.add(int(s['target_idx'])); seen.update(s['seq_idx'])
    post = [s for s in te if s.get('target_time', 0) and s['target_time'] >= T]
    sel = [s for s in post[0::2] if s['bucket'] == '>365d']
    new = float(np.mean([int(s['target_idx']) not in seen for s in sel])) if sel else float('nan')
    R[tag] = dict(vocab=int(d['item_vocab_size']), n_train=len(tr), n_post=len(post), n_sel_365=len(sel), new_share_sel_365=new)
    print(tag, R[tag], flush=True)
    json.dump(R, open(P, 'w'), indent=1)
ok = {k: v for k, v in R.items() if v['n_sel_365'] >= 1500}
if ok:
    print('按规则选中:', max(ok, key=lambda k: ok[k]['new_share_sel_365']))
