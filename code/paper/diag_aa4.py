#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 AA-4：控制池大小的文本可区分性诊断（PREREG 阶段 AA，约 20:56 UTC 推送后运行；事后描述）。
对象同阶段 Y-D：报告半边、>365d、目标为新物品的用户；查询 = 历史物品文本向量均值（归一化），候选 = 冷物品池。
(a) 匹配池：把池随机下采样到 M 个（必含目标），文本检索 Hit@10。预注册为 20 次随机下采样的平均；另报超几何分布给出的精确期望
    （池中比目标得分高的 a 个物品里被抽中 X~Hypergeom(N=pool-1, K=a, n=M-1)，命中 ⇔ X ≤ 9）。M = 5,658（Cell Phones 池大小，主）；
    另报 M = 2,092（VG 池大小，四类目可比，描述）。
(b) 固定池比例召回：目标名次 ≤ ceil(池大小 × 0.2%)。
(c) 超额相似度：cos(历史, 目标) − 同池 100 个随机冷物品的平均 cos(历史, ·)（每个用户各抽一次，种子 0）。
输出：results/x/y/diag/AA4_SUMMARY.md、aa4_numbers.json
"""
import os, sys, json, math
import numpy as np
from scipy.stats import hypergeom
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); RES = os.path.join(ROOT, 'results')
sys.path.insert(0, '/root/ext/deltagate_src')
from data_adapter import load_data
OUT_D = os.path.join(RES, 'x', 'y', 'diag'); rng = np.random.default_rng(0); B = 2000
CATS = ['electronics', 'cell_phones', 'video_games', 'cds_vinyl']; NM = [5658, 2092]


def bmean(x):
    x = np.asarray(x, float); bs = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return [float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], bs


def run(tag):
    d = load_data(f'/workspace/data/deltagate/amazon_{tag}_processed.pkl', seed=42)
    full, test = d['train_samples'], d['test_samples']
    tt = np.array([x.get('target_time', 0) for x in full if x.get('target_time', 0)]); T = float(np.quantile(tt, 0.7))
    rep = [x for x in test if x.get('target_time', 0) and x['target_time'] >= T][1::2]; del d, full, test
    seen = np.load(os.path.join(RES, 'text', f'{tag}_preT_seen.npy')).astype(np.int64)
    E = np.load(f'/workspace/data/deltagate/text_{tag}.npy').astype(np.float32)
    is_seen = np.zeros(E.shape[0], bool); is_seen[seen[seen < E.shape[0]]] = True
    pool = np.where(~is_seen)[0]; pool = pool[pool > 0]; P = E[pool]; N = len(pool)
    seen_set = set(seen.tolist())
    sel = [x for x in rep if x['bucket'] == '>365d' and int(x['target_idx']) not in seen_set]
    Q = np.zeros((len(sel), E.shape[1]), np.float32)
    for r, x in enumerate(sel):
        h = [i for i in x['seq_idx'] if i > 0]
        if h:
            q = E[h].mean(0); n = np.linalg.norm(q); Q[r] = q / n if n > 0 else q
    tg = np.array([int(x['target_idx']) for x in sel]); ts = (Q * E[tg]).sum(1)
    above = np.zeros(len(sel), np.int64); rnd = np.zeros(len(sel), np.float32)
    for a in range(0, len(sel), 1024):
        S_ = Q[a:a + 1024] @ P.T
        above[a:a + 1024] = (S_ > ts[a:a + 1024, None] + 1e-7).sum(1)
        ix = rng.integers(0, N, (S_.shape[0], 100)); rnd[a:a + 1024] = np.take_along_axis(S_, ix, 1).mean(1)
    np.savez_compressed(os.path.join(OUT_D, f'{tag}_aa4_peruser.npz'), target=tg, n_above_in_pool=above, pool_size=N, cos_target=ts, cos_random100=rnd)   # 评审 16
    R = dict(n=len(sel), pool=N); bs = {}; EXTRA = {}
    R['raw_hit10'], bs['raw_hit10'] = bmean(above + 1 <= 10)
    for M in NM:
        if M > N:
            R[f'm{M}'] = None; continue
        pexp = hypergeom.cdf(9, N - 1, above, M - 1)                        # 精确期望（每用户命中概率）
        draws = np.stack([hypergeom.rvs(N - 1, above, M - 1, random_state=rng) <= 9 for _ in range(20)]).mean(0) if M < N else (above <= 9).astype(float)
        R[f'm{M}_exp'], bs[f'm{M}_exp'] = bmean(pexp if M < N else (above <= 9).astype(float))
        R[f'm{M}_20draws'], bs[f'm{M}_20draws'] = bmean(draws)
        EXTRA[f'matched_pool_m{M}_20draws'] = np.asarray(draws, dtype=np.float32)              # 评审 18：逐用户 20 次抽样均值
    k = math.ceil(N * 0.002); R['frac_k'] = k
    R['frac02'], bs['frac02'] = bmean(above + 1 <= k)
    R['excess_cos'], bs['excess_cos'] = bmean(ts - rnd)
    R['cos_target'], _ = bmean(ts); R['cos_random'], _ = bmean(rnd)
    np.savez_compressed(os.path.join(OUT_D, f'{tag}_aa4_peruser.npz'), target=tg, n_above_in_pool=above, pool_size=N, cos_target=ts, cos_random100=rnd, **EXTRA)   # 评审 18
    print(tag, json.dumps(R, ensure_ascii=False), flush=True)
    return R, bs


if __name__ == '__main__':
    allR, allB = {}, {}
    for t in CATS:
        allR[t], allB[t] = run(t)
    def diff(k):
        a, b = allB['electronics'][k], allB['cell_phones'][k]; d = a - b
        return [allR['electronics'][k][0] - allR['cell_phones'][k][0], float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    e, c = allR['electronics'], allR['cell_phones']
    ratio = e['m5658_20draws'][0] / c['raw_hit10'][0]
    allR['rule'] = dict(ratio_matched_vs_cell=ratio, verdict='控制池大小后文本区分力不更差' if ratio >= 0.7 else '控制池大小后文本区分力仍更差',
                        diff_frac02=diff('frac02'), diff_excess=diff('excess_cos'))
    json.dump(allR, open(os.path.join(OUT_D, 'aa4_numbers.json'), 'w'), indent=1, ensure_ascii=False)
    f = lambda v, d=4: '—' if v is None else f"{v[0]:.{d}f} [{v[1]:.{d}f},{v[2]:.{d}f}]"
    L = ['# 阶段 AA-4：控制池大小的文本可区分性（事后描述；≥365d 报告用户、新物品目标）', '', '| 统计量 | ' + ' | '.join(CATS) + ' |', '|---|---|---|---|---|']
    for nm, k, d in (('n', 'n', None), ('冷物品池', 'pool', None), ('原始池 Hit@10', 'raw_hit10', 4), ('匹配池 5,658：20 次下采样', 'm5658_20draws', 4),
                     ('匹配池 5,658：精确期望', 'm5658_exp', 4), ('匹配池 2,092：20 次下采样', 'm2092_20draws', 4), ('匹配池 2,092：精确期望', 'm2092_exp', 4),
                     ('池前 0.2% 召回', 'frac02', 4), ('k = ceil(0.2%×池)', 'frac_k', None), ('cos(历史,目标)', 'cos_target', 3),
                     ('cos(历史,随机冷物品)', 'cos_random', 3), ('超额相似度', 'excess_cos', 3)):
        L.append(f'| {nm} | ' + ' | '.join((f(allR[t].get(k), d) if d is not None else f"{allR[t].get(k)}") if allR[t].get(k) is not None else '—' for t in CATS) + ' |')
    rr = allR['rule']
    L += ['', f"预注册规则：Electronics 匹配池（5,658，20 次下采样）Hit@10 / Cell Phones 原始 Hit@10 = {rr['ratio_matched_vs_cell']:.2f} → **{rr['verdict']}**",
          f"Electronics − Cell：池前 0.2% 召回 {rr['diff_frac02'][0]:+.4f} [{rr['diff_frac02'][1]:+.4f},{rr['diff_frac02'][2]:+.4f}]；超额相似度 {rr['diff_excess'][0]:+.3f} [{rr['diff_excess'][1]:+.3f},{rr['diff_excess'][2]:+.3f}]"]
    open(os.path.join(OUT_D, 'AA4_SUMMARY.md'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
