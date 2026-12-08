r"""DeltaGate(2607.19802) Amazon-2018 预处理 → monolithic pkl（schema 见仓库 data/README.md + data_adapter.py）。
用法: python3 preprocess_amazon2018.py <Video_Games_5.json.gz> <out.pkl> [max_len=50]
Gap-Synthesize: 用户级按时间 leave-one-out; target=最后一项; gap_days=最后两项间隔; pre-gap 历史≥5; 桶 <30/30-90/90-180/180-365/>365d.
校验锚: VG vocab 17408 / test 55220 (train 构造论文未完整公开, 本脚本用标准 next-item 滑窗, 计数作 caveat).
纯 stdlib, 本机 CPU 免费。"""
import sys, gzip, json, pickle, collections

inp, outp = sys.argv[1], sys.argv[2]
max_len = int(sys.argv[3]) if len(sys.argv) > 3 else 50

# 1) 读交互 (user, item, time); _5 文件已 5-core, 不去重, 保留全部交互(含重复购买)
print("reading", inp, flush=True)
u_list = collections.defaultdict(list)  # user -> [(item,time)]
allitems = set()
n = 0
with gzip.open(inp, 'rt') as f:
    for line in f:
        n += 1
        try:
            r = json.loads(line)
        except Exception:
            continue
        u, it, t = r.get('reviewerID'), r.get('asin'), r.get('unixReviewTime')
        if u is None or it is None or t is None:
            continue
        u_list[u].append((it, t)); allitems.add(it)
print(f"raw lines {n}, users(raw) {len(u_list)}, items(raw) {len(allitems)}", flush=True)

# 2) _5 已 5-core, 直接用; cur: user -> [(item,time)] 排序后在下方按需过滤
cur = u_list

# 3) item 映射 (1..N, 0=pad)
items_sorted = sorted(allitems)
item_to_idx = {it: i + 1 for i, it in enumerate(items_sorted)}
idx_to_item = {i + 1: it for it, i in item_to_idx.items()}
vocab = len(items_sorted)
print("item_vocab_size", vocab, flush=True)

DAY = 86400.0
def bucket(gap_days):
    if gap_days < 30: return 'short'   # DeltaGate train.py 用 'short' 标 <30 天桶(BUCKET_NAMES+['short'])
    if gap_days < 90: return '30-90d'
    if gap_days < 180: return '90-180d'
    if gap_days < 365: return '180-365d'
    return '>365d'

test_samples, train_samples = [], []
bc = collections.Counter()
for u, items in cur.items():
    seq = sorted(items, key=lambda kv: kv[1])  # [(item,time)] asc
    if len(seq) < 5:   # _5 的 5-core(序列长>=5): target=最后一项, pre-gap 历史>=4; 对齐论文 test≈全用户(55220)
        continue
    idxs = [item_to_idx[it] for it, _ in seq]
    times = [t for _, t in seq]
    # --- test: leave-one-out, target=最后一项 ---
    tgt = idxs[-1]
    gap_days = (times[-1] - times[-2]) / DAY
    pre = idxs[:-1][-max_len:]
    # intra intervals (天) for TiSASRec, 与 pre 对齐
    pt = times[:-1][-max_len:]
    intervals = [0] + [round((pt[i] - pt[i-1]) / DAY, 3) for i in range(1, len(pt))]
    b = bucket(gap_days); bc[b] += 1
    test_samples.append(dict(user_id=u, pre_items=pre, target_item=tgt,
                             gap_days=round(gap_days, 3), bucket=b, intra_intervals=intervals,
                             target_time=int(times[-1])))
    # --- train: 标准 next-item 滑窗 (pre-gap 历史内, 排除 held-out target) ---
    hist = idxs[:-1]; ht = times[:-1]
    for k in range(1, len(hist)):          # 预测 hist[k], 用 hist[:k]
        s = hist[:k][-max_len:]; st = ht[:k][-max_len:]
        iv = [0] + [round((st[i] - st[i-1]) / DAY, 3) for i in range(1, len(st))]
        g = (ht[k] - ht[k-1]) / DAY
        train_samples.append(dict(user_id=u, pre_items=s, target_item=hist[k],
                                  gap_days=round(g, 3), bucket=bucket(g), intra_intervals=iv,
                                  target_time=int(ht[k])))

print(f"test_samples {len(test_samples)}  train_samples {len(train_samples)}", flush=True)
print("test bucket dist:", dict(bc), flush=True)
out = dict(train_samples=train_samples, test_samples=test_samples,
           item_to_idx=item_to_idx, idx_to_item=idx_to_item,
           item_vocab_size=vocab, max_len=max_len)
with open(outp, 'wb') as f:
    pickle.dump(out, f, protocol=4)
print("WROTE", outp, flush=True)
