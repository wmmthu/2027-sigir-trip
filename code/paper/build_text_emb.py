#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""为每个 item 构建文本 embedding（all-MiniLM-L6-v2, 384 维, L2 归一化），按模型 item 索引对齐。
文本 = title | brand | category(末 3 级) | description 前 300 字符。
输出 data/deltagate/text_<tag>.npy  形状 [item_vocab_size+1, 384]（第 0 行 padding 为 0）
      data/deltagate/text_<tag>_coverage.txt （有元数据文本的 item 比例）
用法: python build_text_emb.py video_games Video_Games
"""
import sys, gzip, json, ast, re, pickle, html
import numpy as np

tag, cat = sys.argv[1], sys.argv[2]
D = '/workspace/data/deltagate'
d = pickle.load(open(f'{D}/amazon_{tag}_processed.pkl', 'rb'))
i2idx = d['item_to_idx']; V = d['item_vocab_size']
del d
print(f'{tag}: vocab {V}, item_to_idx {len(i2idx)}', flush=True)


def clean(x):
    if isinstance(x, list):
        x = ' '.join(str(t) for t in x)
    x = html.unescape(str(x or ''))
    x = re.sub(r'<[^>]+>', ' ', x)
    return re.sub(r'\s+', ' ', x).strip()


texts = [''] * (V + 1)
n = 0
with gzip.open(f'{D}/meta_{cat}.json.gz', 'rt') as f:
    for line in f:
        try:
            m = json.loads(line)
        except json.JSONDecodeError:
            m = ast.literal_eval(line)
        idx = i2idx.get(m.get('asin'))
        if idx is None or not (1 <= idx <= V):
            continue
        cats = m.get('category') or []
        parts = [clean(m.get('title')), clean(m.get('brand')),
                 ' > '.join(clean(c) for c in cats[-3:]), clean(m.get('description'))[:300]]
        texts[idx] = ' | '.join(p for p in parts if p)[:512]
        n += 1
cov = sum(1 for t in texts[1:] if t) / V
print(f'meta matched {n}, text coverage {cov:.1%}', flush=True)

from sentence_transformers import SentenceTransformer
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu')
idxs = [i for i in range(1, V + 1) if texts[i]]
emb = np.zeros((V + 1, 384), dtype=np.float32)
E = model.encode([texts[i] for i in idxs], batch_size=256, show_progress_bar=False,
                 normalize_embeddings=True, convert_to_numpy=True)
emb[idxs] = E
np.save(f'{D}/text_{tag}.npy', emb)
open(f'{D}/text_{tag}_coverage.txt', 'w').write(f'{tag}: vocab {V}, text coverage {cov:.4f}\nexample: {texts[idxs[0]][:200]}\n')
print('saved', emb.shape, 'example:', texts[idxs[0]][:150])
