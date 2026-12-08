#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段 Y-D：Electronics 上文本通路为何无效（PREREG 阶段 Y-D，事后描述性诊断，19:30 UTC 推送后运行）。
对象：报告半边、>365d、目标为新物品（不在 T 前已见集合）的用户。类目：electronics、cell_phones（主比较），video_games、cds_vinyl（参照）。
D1 TRIP 选中配置下新目标名次；D2 历史文本均值在冷物品池内检索目标的名次；D3 与目标 cos>=0.9 的其他冷物品数；
D4 选中窗口下 WindowPop 名次；D5 cos(历史均值, 目标)（新/已见目标）。区间 = 用户 bootstrap B=2000。
输出：results/x/y/diag/YD_SUMMARY.md、yd_numbers.json
用法：python diag_yd.py [tag ...]
"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
src = open(os.path.join(HERE, 'make_tables_v4.py')).read(); ns = {'__file__': os.path.join(HERE, 'make_tables_v4.py')}
exec(compile(src[:src.index('NUM, R = {}, {}')], 'v4head', 'exec'), ns)
select, select_wp, as4, BUCKETS = (ns[k] for k in ('select', 'select_wp', 'as4', 'BUCKETS'))
sys.path.insert(0, '/root/ext/deltagate_src')
from data_adapter import load_data

RES = os.path.join(ROOT, 'results')
CATS = {'electronics': os.path.join(RES, 'x', 'y'), 'cell_phones': os.path.join(RES, 'x', 'xb'),
        'video_games': None, 'cds_vinyl': None}
OUT_D = os.path.join(RES, 'x', 'y', 'diag'); os.makedirs(OUT_D, exist_ok=True)
rng = np.random.default_rng(0); B = 2000


def rank_at(z, half, s, Wd, ws):
    rk = as4(z[f'{half}_rank']); bk = z[f'{half}_bucket']
    scs = list(z['scales']) if 'scales' in z else [1.0]; wins = list(z['windows']); grid = list(z['grid'])
    si, wi = scs.index(s), wins.index(Wd); out = np.zeros(len(bk), dtype=np.int64)
    for b in BUCKETS:
        out[bk == b] = rk[bk == b, si, wi, grid.index(ws[b])]
    return out


def bmean(x):
    x = np.asarray(x, float); idx = rng.integers(0, len(x), (B, len(x)))
    bs = x[idx].mean(1); return [float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], bs


def bmed(x):
    x = np.asarray(x, float); idx = rng.integers(0, len(x), (B, len(x)))
    bs = np.median(x[idx], 1); return [float(np.median(x)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], bs


def run(tag):
    t0 = time.time(); D = CATS[tag]
    if D is None:
        zt = np.load(os.path.join(RES, 'w', f'{tag}_trip1.npz')); zw = np.load(os.path.join(RES, 'w', f'{tag}_windowpop_rank.npz'))
        assert (zt['rep_hit'] == np.load(os.path.join(RES, 'v', f'{tag}_trip1.npz'))['rep_hit']).all()   # 阶段 W 重跑 = 阶段 V
    else:
        zt = np.load(os.path.join(D, f'{tag}_trip1.npz')); zw = np.load(os.path.join(D, f'{tag}_windowpop_rank.npz'))
    tgt = zt['rep_target'].astype(np.int64); m = zt['rep_bucket'] == '>365d'
    _, s, Wd, ws = select(zt); rk_trip = rank_at(zt, 'rep', s, Wd, ws)
    hwp, L = select_wp(zw, tgt); rk_wp = zw['rep_rank'][:, list(zw['windows']).index(L)]
    # 报告半边样本（与 cluster_boot.rep_times 同构造）
    d = load_data(f'/workspace/data/deltagate/amazon_{tag}_processed.pkl', seed=42)
    full, test = d['train_samples'], d['test_samples']; V = int(d['item_vocab_size'])
    tt = np.array([x.get('target_time', 0) for x in full if x.get('target_time', 0)]); T = float(np.quantile(tt, 0.7))
    rep = [x for x in test if x.get('target_time', 0) and x['target_time'] >= T][1::2]
    assert len(rep) == len(tgt) and all(int(x['target_idx']) == t for x, t in zip(rep, tgt))
    hist = [[i for i in x['seq_idx'] if i > 0] for x in rep]; del d, full, test
    seen = np.load(os.path.join(RES, 'text', f'{tag}_preT_seen.npy')).astype(np.int64)
    E = np.load(f'/workspace/data/deltagate/text_{tag}.npy').astype(np.float32)
    is_seen = np.zeros(E.shape[0], bool); is_seen[seen[seen < E.shape[0]]] = True
    pool = np.where(~is_seen)[0]; pool = pool[pool > 0]          # 冷物品池（不含 padding 0）
    pos = -np.ones(E.shape[0], np.int64); pos[pool] = np.arange(len(pool))
    new = ~np.isin(tgt, seen)
    sel = np.where(m & new)[0]; sel_seen = np.where(m & ~new)[0]
    # 历史均值查询
    def query(ix):
        Q = np.zeros((len(ix), E.shape[1]), np.float32)
        for r, i in enumerate(ix):
            h = hist[i]
            if h:
                q = E[h].mean(0); n = np.linalg.norm(q); Q[r] = q / n if n > 0 else q
        return Q
    Q = query(sel); Et = E[tgt[sel]]; P = E[pool]
    cos_ht_new = (Q * Et).sum(1)
    tgt_score = cos_ht_new
    rk_text = np.zeros(len(sel), np.int64)
    for a in range(0, len(sel), 1024):
        S_ = Q[a:a + 1024] @ P.T
        rk_text[a:a + 1024] = 1 + (S_ > tgt_score[a:a + 1024, None] + 1e-7).sum(1)
    # 近重复：与目标 cos>=0.9 的其他冷物品数（按唯一目标算，再映射回用户）
    ut, inv = np.unique(tgt[sel], return_inverse=True); nd = np.zeros(len(ut), np.int64)
    for a in range(0, len(ut), 1024):
        S_ = E[ut[a:a + 1024]] @ P.T
        nd[a:a + 1024] = (S_ >= 0.9).sum(1) - (pos[ut[a:a + 1024]] >= 0)   # 去掉自身
    ndup = nd[inv]
    Qs = query(sel_seen); cos_ht_seen = (Qs * E[tgt[sel_seen]]).sum(1)
    no_text = float((np.linalg.norm(Et, axis=1) == 0).mean())
    R = dict(n_new=int(len(sel)), n_seen=int(len(sel_seen)), pool=int(len(pool)), rand_hit10=10 / len(pool), sel=dict(s=s, W=Wd, ws=ws, wp_L=int(L)),
             target_no_text=no_text, hist_empty=float(np.mean([len(hist[i]) == 0 for i in sel])),
             hist_len_med=float(np.median([len(hist[i]) for i in sel])))
    bs = {}
    for k, x in (('D1_trip_hit10', rk_trip[sel] <= 10), ('D1_trip_top100', rk_trip[sel] <= 100), ('D1_trip_top1000', rk_trip[sel] <= 1000),
                 ('D2_text_hit10', rk_text <= 10), ('D2_text_hit100', rk_text <= 100), ('D3_dup_ge1', ndup >= 1),
                 ('D4_wp_top100', rk_wp[sel] <= 100), ('D4_wp_top1000', rk_wp[sel] <= 1000)):
        R[k], bs[k] = bmean(x)
    for k, x in (('D1_trip_rank_med', rk_trip[sel]), ('D2_text_pct_med', rk_text / len(pool)), ('D3_dup_med', ndup),
                 ('D4_wp_rank_med', rk_wp[sel]), ('D5_cos_new_med', cos_ht_new), ('D5_cos_seen_med', cos_ht_seen)):
        R[k], bs[k] = bmed(x)
    np.savez_compressed(os.path.join(OUT_D, f'{tag}_yd_peruser.npz'), user_index=sel, target=tgt[sel], trip_rank=rk_trip[sel], windowpop_rank=rk_wp[sel],
                        text_pool_rank=rk_text, pool_size=len(pool), near_dup_count=ndup, cos_history_target=cos_ht_new,
                        seen_user_index=sel_seen, cos_history_target_seen=cos_ht_seen)   # 评审 16：逐用户数组进补充材料
    R['secs'] = round(time.time() - t0)
    print(tag, json.dumps({k: v for k, v in R.items()}, ensure_ascii=False)[:1500], flush=True)
    return R, bs


if __name__ == '__main__':
    tags = sys.argv[1:] or list(CATS)
    allR, allB = {}, {}
    for t in tags:
        allR[t], allB[t] = run(t)
        json.dump(allR, open(os.path.join(OUT_D, 'yd_numbers.json'), 'w'), indent=1, ensure_ascii=False)
    np.savez_compressed(os.path.join(OUT_D, 'yd_boot.npz'), **{f'{t}__{k}': v for t in allB for k, v in allB[t].items()})
