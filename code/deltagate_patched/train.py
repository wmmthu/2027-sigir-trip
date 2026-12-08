#!/usr/bin/env python3
"""
Training Script for Gap-Aware Sequential Recommendation
========================================================

Supports multiple model architectures:
- sasrec: Standard SASRec
- gru4rec: GRU4Rec
- bert4rec: BERT4Rec
- tisasrec: Time Interval-aware SASRec
- deltagate-sasrec: SASRec + Delta-Gate
- deltagate-gru4rec: GRU4Rec + Delta-Gate
- deltagate-bert4rec: BERT4Rec + Delta-Gate
"""

import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from functools import partial
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import (
    SASRec,
    GRU4Rec,
    BERT4Rec,
    TiSASRec,
    DeltaGateSASRec,
    DeltaGateGRU4Rec,
    DeltaGateBERT4Rec,
)

BUCKET_NAMES = ['30-90d', '90-180d', '180-365d', '>365d']


def make_batch_standard(samples, max_len=50):
    """Batch for standard models (SASRec, GRU4Rec)."""
    seqs, targets, buckets = [], [], []
    for s in samples:
        seq = s['seq_idx'][-max_len:]
        seq = [0] * (max_len - len(seq)) + seq
        seqs.append(seq)
        targets.append(s['target_idx'])
        buckets.append(s.get('bucket', 'short'))
    return torch.LongTensor(seqs), torch.LongTensor(targets), buckets


def make_batch_tisasrec(samples, max_len=50):
    """Build a TiSASRec batch from intra-sequence intervals."""
    seqs, intra_intervals, targets, buckets = [], [], [], []
    for s in samples:
        seq = s['seq_idx'][-max_len:]
        seq = [0] * (max_len - len(seq)) + seq
        seqs.append(seq)

        intervals = s.get('intervals', [])[-(max_len-1):]
        intervals = [0] * (max_len - len(intervals) - 1) + [0] + intervals
        intervals = intervals[-max_len:]
        intra_intervals.append(intervals)

        targets.append(s['target_idx'])
        buckets.append(s.get('bucket', 'short'))

    return (
        torch.LongTensor(seqs),
        torch.FloatTensor(intra_intervals),
        torch.LongTensor(targets),
        buckets
    )


PERIOD_T0 = None
PERIOD_LEN = None
N_PERIODS = None
def _period_of(tt):  # PATCHA2_helper
    t0, plen, nper = PERIOD_T0, PERIOD_LEN, N_PERIODS
    if t0 is None or not tt or tt < t0:
        return 0
    return min(nper, int((tt - t0) // plen))


def make_batch_deltagate(samples, max_len=50):  # PATCHA2_mbd
    """Batch for DeltaGate models - uses gap_days. 5th: ret_period (A2)."""
    seqs, deltas, targets, buckets, rets = [], [], [], [], []
    for s in samples:
        seq = s['seq_idx'][-max_len:]
        seq = [0] * (max_len - len(seq)) + seq
        seqs.append(seq)
        deltas.append(s.get('gap_days', 0.0))
        targets.append(s['target_idx'])
        buckets.append(s.get('bucket', 'short'))
        rets.append(_period_of(s.get('target_time', 0)))

    return (
        torch.LongTensor(seqs),
        torch.FloatTensor(deltas),
        torch.LongTensor(targets),
        buckets,
        torch.LongTensor(rets)
    )


def make_batch_deltagate_bert4rec(samples, max_len=50, mask_token=None):
    """Build histories ending in the BERT4Rec extraction mask."""
    seqs, deltas, targets, buckets = [], [], [], []
    for sample in samples:
        history = sample['seq_idx'][-(max_len - 1):]
        seq = [0] * (max_len - len(history) - 1) + history + [mask_token]
        seqs.append(seq)
        deltas.append(sample.get('gap_days', 0.0))
        targets.append(sample['target_idx'])
        buckets.append(sample.get('bucket', 'short'))

    return (  # PATCHA2_mbd_bert
        torch.LongTensor(seqs),
        torch.FloatTensor(deltas),
        torch.LongTensor(targets),
        buckets,
        torch.LongTensor([_period_of(x.get('target_time', 0)) for x in samples])
    )


def make_batch_bert4rec(samples, max_len=50, mask_prob=0.2, mask_token=None, vocab_size=None, training=True):
    """Batch for BERT4Rec with masking."""
    if training:
        seqs, labels = [], []
        for s in samples:
            seq = s['seq_idx'][-(max_len-1):] + [s['target_idx']]
            seq = [0] * (max_len - len(seq)) + seq
            valid = [i for i, x in enumerate(seq) if x != 0]
            n_mask = max(1, int(len(valid) * mask_prob))
            n_mask = min(n_mask, len(valid))
            mask_pos = np.random.choice(valid, n_mask, replace=False)
            masked = seq.copy()
            lbl = [-1] * max_len
            for p in mask_pos:
                orig = seq[p]
                r = np.random.random()
                if r < 0.8:
                    masked[p] = mask_token
                elif r < 0.9:
                    masked[p] = np.random.randint(1, vocab_size + 1)
                lbl[p] = orig - 1
            seqs.append(masked)
            labels.append(lbl)
        return torch.LongTensor(seqs), torch.LongTensor(labels)
    else:
        seqs, targets, buckets = [], [], []
        for s in samples:
            hist = s['seq_idx'][-(max_len-1):]
            seq = [0] * (max_len - len(hist) - 1) + hist + [mask_token]
            seqs.append(seq)
            targets.append(s['target_idx'])
            buckets.append(s.get('bucket', 'short'))
        return torch.LongTensor(seqs), torch.LongTensor(targets), buckets


def evaluate(model, test_samples, model_type, max_len, device, mask_token=None, collect=None):  # PATCHDUMP: collect=list 收集逐样本(hit,bucket,target)
    """Evaluate model on test samples using Full-Ranking."""
    model.eval()
    hits = {b: 0 for b in BUCKET_NAMES + ['short']}
    ndcgs = {b: 0 for b in BUCKET_NAMES + ['short']}
    counts = {b: 0 for b in BUCKET_NAMES + ['short']}

    with torch.no_grad():
        batch_size = 256
        for i in range(0, len(test_samples), batch_size):
            batch = test_samples[i:i+batch_size]

            if model_type == 'bert4rec':
                seq, target, buckets = make_batch_bert4rec(batch, max_len, mask_token=mask_token, training=False)
                seq, target = seq.to(device), target.to(device)
                logits = model(seq)
                
                _, top10 = torch.topk(logits, 10, dim=-1)
                top10_items = top10 + 1
            else:
                if model_type == 'tisasrec':
                    seq, intra, target, buckets = make_batch_tisasrec(batch, max_len)
                    seq, intra, target = seq.to(device), intra.to(device), target.to(device)
                    logits = model(seq, intra)
                elif model_type == 'deltagate-bert4rec':  # PATCHA2_eval_bert
                    seq, delta, target, buckets, ret_period = make_batch_deltagate_bert4rec(
                        batch,
                        max_len,
                        mask_token,
                    )
                    seq, delta, target, ret_period = seq.to(device), delta.to(device), target.to(device), ret_period.to(device)
                    logits, _ = model(seq, delta, ret_period)
                elif model_type in ['deltagate-sasrec', 'deltagate-gru4rec']:  # PATCHA2_eval_sas
                    seq, delta, target, buckets, ret_period = make_batch_deltagate(batch, max_len)
                    seq, delta, target, ret_period = seq.to(device), delta.to(device), target.to(device), ret_period.to(device)
                    logits, _ = model(seq, delta, ret_period)
                else:
                    seq, target, buckets = make_batch_standard(batch, max_len)
                    seq, target = seq.to(device), target.to(device)
                    logits = model(seq)

                _, top10 = torch.topk(logits, 10, dim=-1)
                top10_items = top10 + 1

            for j in range(len(target)):
                b = buckets[j]
                tgt = target[j].item()
                top = top10_items[j].cpu().tolist()

                if collect is not None:
                    collect.append((1 if tgt in top else 0, b, tgt))
                if tgt in top:
                    hits[b] += 1
                    rank = top.index(tgt) + 1
                    ndcgs[b] += 1.0 / np.log2(rank + 1)
                counts[b] += 1

    metrics = {}
    for b in BUCKET_NAMES + ['short']:
        if counts[b] > 0:
            metrics[f'Hit@10_{b}'] = hits[b] / counts[b]
            metrics[f'NDCG@10_{b}'] = ndcgs[b] / counts[b]
        else:
            metrics[f'Hit@10_{b}'] = 0.0
            metrics[f'NDCG@10_{b}'] = 0.0

    return metrics


def get_linear_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps):
    """Linear Warmup Scheduler to prevent early attention collapse in Transformers."""
    def lr_lambda(current_step: int):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        return max(
            0.0, float(num_training_steps - current_step) / float(max(1, num_training_steps - num_warmup_steps))
        )
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def load_and_freeze_deltagate_backbone(model, checkpoint_path):
    """Load a pretrained backbone and leave only the gate and prior trainable."""
    if not checkpoint_path:
        raise ValueError("--backbone is required for DeltaGate plugin training")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Backbone checkpoint not found: {checkpoint_path}")

    state = torch.load(checkpoint_path, map_location='cpu')
    if isinstance(state, dict) and 'model_state_dict' in state:
        state = state['model_state_dict']

    expected_state = model.state_dict()
    if (
        'output_bias' in state
        and 'output_bias' in expected_state
        and state['output_bias'].numel() + 1 == expected_state['output_bias'].numel()
    ):
        padded_bias = expected_state['output_bias'].clone()
        padded_bias[:state['output_bias'].numel()] = state['output_bias']
        state = dict(state)
        state['output_bias'] = padded_bias

    missing, unexpected = model.load_state_dict(state, strict=False)
    critical_missing = [
        key for key in missing
        if not (key.startswith('gate_mlp.') or key == 'global_prior')
    ]
    if critical_missing or unexpected:
        raise RuntimeError(
            "Backbone checkpoint is incompatible: "
            f"missing={critical_missing}, unexpected={unexpected}"
        )

    for name, parameter in model.named_parameters():
        parameter.requires_grad_(
            name.startswith('gate_mlp.') or name == 'global_prior'
        )

    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def train(args):
    """Main training function."""
    print("=" * 70)
    print(f"Training: {args.model}")
    print("=" * 70)

    if args.device == 'auto':
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(args.device)
    print(f"Device: {device}")

    print(f"\n[1] Loading data from {args.data}...")
    from data_adapter import load_data
    data = load_data(args.data, seed=args.seed)

    is_streaming = hasattr(data, '__iter__') and not isinstance(data, dict)
    
    if is_streaming:
        train_dataset = data
        test_samples = data.test_samples
        item_vocab_size = data.item_vocab_size
        train_samples_count = len(data)
    else:
        train_dataset = data['train_samples']
        test_samples = data['test_samples']
        item_vocab_size = data['item_vocab_size']
        train_samples_count = len(train_dataset)
    
    # PATCHTCUT: 全局时间切分(评审#3) — backbone 只见 T 之前, 评测 T 之后返回的用户
    if getattr(args, 'time_cut_q', 0.0) and args.time_cut_q > 0:
        import numpy as _np
        _tt = _np.array([s.get('target_time', 0) for s in train_dataset if s.get('target_time', 0)])
        _T = float(_np.quantile(_tt, args.time_cut_q))
        _tr0, _te0 = len(train_dataset), len(test_samples)
        _FULL_TRAIN = list(train_dataset)  # PATCHTCFIX: 供 --tc_counts_full 计数用(含 T 后、回流前的真实历史)
        train_dataset = [s for s in train_dataset if s.get('target_time', 0) and s['target_time'] < _T]
        test_samples = [s for s in test_samples if s.get('target_time', 0) and s['target_time'] >= _T]
        train_samples_count = len(train_dataset)
        print(f"  [time_cut] T=q{args.time_cut_q}={_T:.0f}; train {_tr0}->{len(train_dataset)} (<T), test {_te0}->{len(test_samples)} (>=T post-cut returners)", flush=True)

    val_samples = None  # PATCHVAL_split
    if getattr(args, 'val_split', False):
        _ts = list(test_samples)
        val_samples = _ts[0::2]
        test_samples = _ts[1::2]
        print(f'  [val_split] select on val={len(val_samples):,}, report on test={len(test_samples):,}')

    steps_per_epoch = train_samples_count // args.batch_size

    print(f"  Train: {train_samples_count:,}")
    print(f"  Test: {len(test_samples):,}")
    print(f"  Vocab: {item_vocab_size:,}")
    print(f"  Steps/Epoch: {steps_per_epoch:,}")

    print(f"\n[2] Creating model...")
    if args.model == 'sasrec':
        model = SASRec(
            item_num=item_vocab_size, embedding_dim=args.embed_dim,
            num_heads=args.num_heads, num_layers=args.num_layers,
            max_seq_len=args.max_len, dropout=args.dropout,
        )
        model_type = 'sasrec'
    elif args.model == 'gru4rec':
        model = GRU4Rec(
            item_num=item_vocab_size, embedding_dim=args.embed_dim,
            hidden_size=args.embed_dim, dropout=args.dropout,
        )
        model_type = 'gru4rec'
    elif args.model == 'bert4rec':
        model = BERT4Rec(
            item_num=item_vocab_size, embedding_dim=args.embed_dim,
            num_heads=args.num_heads, num_layers=args.num_layers,
            max_seq_len=args.max_len, dropout=args.dropout,
        )
        model_type = 'bert4rec'
    elif args.model == 'tisasrec':
        model = TiSASRec(
            item_num=item_vocab_size, embedding_dim=args.embed_dim,
            num_heads=args.num_heads, num_layers=args.num_layers,
            max_seq_len=args.max_len, dropout=args.dropout,
            time_buckets=args.time_buckets, max_time_interval=args.max_time_interval,
        )
        model_type = 'tisasrec'
    elif args.model == 'deltagate-sasrec':
        model = DeltaGateSASRec(
            item_num=item_vocab_size, embedding_dim=args.embed_dim,
            num_heads=args.num_heads, num_layers=args.num_layers,
            max_seq_len=args.max_len, dropout=args.dropout,
            ablation_mode=args.ablation_mode,
        )
        model_type = 'deltagate-sasrec'
    elif args.model == 'deltagate-gru4rec':
        model = DeltaGateGRU4Rec(
            item_num=item_vocab_size, embedding_dim=args.embed_dim,
            hidden_size=args.embed_dim, dropout=args.dropout,
        )
        model_type = 'deltagate-gru4rec'
    elif args.model == 'deltagate-bert4rec':
        model = DeltaGateBERT4Rec(
            item_num=item_vocab_size, embedding_dim=args.embed_dim,
            num_heads=args.num_heads, num_layers=args.num_layers,
            max_seq_len=args.max_len, dropout=args.dropout,
            ablation_mode=args.ablation_mode,
        )
        model_type = 'deltagate-bert4rec'
    else:
        raise ValueError(f"Unknown model: {args.model}")

    if getattr(args, 'text_emb', ''):  # PATCHTEXT: ID+文本 混合 item 表示
        assert model_type in ('sasrec', 'deltagate-sasrec', 'gru4rec'), 'text_emb 仅支持 sasrec / deltagate-sasrec / gru4rec（PATCHGRU 阶段 W-D）'
        from src.hybrid_emb import HybridItemEmbedding
        _txt = torch.from_numpy(np.load(args.text_emb))
        assert _txt.shape[0] == item_vocab_size + 1, f'text_emb 行数 {_txt.shape[0]} != vocab+1'
        _ss = {0}
        for _s in train_dataset:
            _ss.add(int(_s['target_idx'])); _ss.update(_s['seq_idx'])
        _seen_t = torch.zeros(item_vocab_size + 1, dtype=torch.bool)
        _seen_t[torch.tensor(sorted(_ss), dtype=torch.long)] = True
        _seen_real = _seen_t.clone()  # PATCHX4: 校准按训练中是否出现划分冷/暖（纯文本模型也适用）
        if getattr(args, 'text_only', False):  # PATCHREV: 纯文本 SASRec（所有物品 m_j=0）
            _seen_t[:] = False
        if getattr(args, 'item_encoder', 'hybrid') == 'unisrec':  # PATCHREV: UniSRec 风格编码器基线
            from src.unisrec_emb import UniSRecItemEmbedding
            model.item_embedding = UniSRecItemEmbedding(model.item_embedding, _txt, args.moe_experts)
            model.item_embedding.register_buffer('calib_cold', ~_seen_real, persistent=False)  # PATCHX4
            model.item_embedding.cold_align = bool(getattr(args, 'cold_norm_align', False))
            model.item_embedding.cold_target = getattr(args, 'cold_norm_target', 'mean')
            model.item_embedding.cold_scale = float(getattr(args, 'cold_norm_scale', 1.0))
            print(f"[TEXT] UniSRec-style item encoder: PW+MoE({args.moe_experts}) + ID, text {tuple(_txt.shape)}", flush=True)
        else:
            if getattr(args, 'item_encoder', 'hybrid') == 'dropoutnet':  # PATCHX2
                from src.hybrid_emb import DropoutNetItemEmbedding
                model.item_embedding = DropoutNetItemEmbedding(model.item_embedding, _txt, ~_seen_t, args.id_dropout)
                print(f"[TEXT] DropoutNet-style item encoder: MLP([ID*drop; text]) id_dropout={args.id_dropout}", flush=True)
            else:
                model.item_embedding = HybridItemEmbedding(model.item_embedding, _txt, ~_seen_t, args.id_dropout)
            if getattr(args, 'text_only', False):  # PATCHX4
                model.item_embedding.register_buffer('calib_cold', ~_seen_real, persistent=False)
            model.item_embedding.cold_align = bool(getattr(args, 'cold_norm_align', False))  # PATCHALIGN
            model.item_embedding.cold_target = getattr(args, 'cold_norm_target', 'mean')
            model.item_embedding.cold_scale = float(getattr(args, 'cold_norm_scale', 1.0))
        if getattr(args, 'item_encoder', 'hybrid') != 'unisrec':
            print(f"[TEXT] hybrid ID+text item emb: text {tuple(_txt.shape)}, cold items {(~_seen_t).sum().item()} (ID=0, text only), id_dropout={args.id_dropout}, text_only={getattr(args, 'text_only', False)}", flush=True)
    if model_type in ['deltagate-sasrec', 'deltagate-gru4rec', 'deltagate-bert4rec']:
        trainable_parameters = load_and_freeze_deltagate_backbone(model, args.backbone)
        if model_type == 'deltagate-sasrec' and getattr(args, 'prior_mode', 'zero') in ('popularity', 'trending'):  # PATCHA2_block
            import collections as _c
            _cnt = _c.Counter()
            for _s in train_dataset:
                _ti = _s.get('target_item', _s.get('target'))
                if _ti:
                    _cnt[int(_ti)] += 1
            _D = model.embedding_dim
            with torch.no_grad():
                _E = model.item_embedding.weight
                _topk = getattr(args, 'trend_topk', 200)
                def _pool(counter, topn=_topk):
                    top = [it for it, _ in counter.most_common(topn) if 1 <= it <= item_vocab_size]
                    if not top:
                        return model.global_prior.data.clone()
                    v = _E[top].mean(0)
                    return v / (v.norm() + 1e-8) * (_D ** 0.5)
                if args.prior_mode == 'popularity':
                    model.global_prior.data.copy_(_pool(_cnt))
                    model.global_prior.requires_grad_(False)
                    print(f"[PRIOR] popularity prior top-{_topk} frozen, ||={model.global_prior.norm().item():.3f}", flush=True)
                else:
                    global PERIOD_T0, PERIOD_LEN, N_PERIODS
                    _wdays = getattr(args, 'trend_window_days', 90)
                    _strict = getattr(args, 'trend_strict', False)
                    _cnt_src = train_dataset
                    if getattr(args, 'tc_counts_full', False) and getattr(args, 'time_cut_q', 0.0) > 0:
                        _cnt_src = _FULL_TRAIN  # PATCHTCFIX
                        _seen = set()
                        for _s in train_dataset:
                            _seen.add(int(_s.get('target_item', 0) or 0))
                            for _x in (_s.get('seq_idx') or _s.get('history') or []):
                                _seen.add(int(_x))
                        _seen.discard(0)
                        if getattr(args, 'text_emb', ''):
                            _seen = set(range(1, item_vocab_size + 1))  # PATCHTEXT: 新物品有文本向量, 可入池
                        _pool_base = _pool
                        def _pool(counter, topn=_topk):  # 只池化 T 前训练过 embedding 的 item(无文本时)
                            return _pool_base(_c.Counter({k: v for k, v in counter.items() if k in _seen}), topn)
                        _glob = None
                    _tts = [s.get('target_time', 0) for s in _cnt_src if s.get('target_time')]
                    PERIOD_T0 = min(_tts); PERIOD_LEN = _wdays * 86400
                    N_PERIODS = max(1, int((max(_tts) - PERIOD_T0) // PERIOD_LEN) + 1)
                    _byp = [_c.Counter() for _ in range(N_PERIODS)]
                    for _s in _cnt_src:
                        _tt = _s.get('target_time'); _ti = _s.get('target_item')
                        if _tt and _ti:
                            _p = min(N_PERIODS - 1, int((_tt - PERIOD_T0) // PERIOD_LEN))
                            _byp[_p][int(_ti)] += 1
                    _glob = _pool(_cnt)
                    _blend = getattr(args, 'prior_blend_static', 0.0)  # 融合Static-Pop: 每期先验混入全局池化
                    def _mix(_pv):
                        if _blend <= 0: return _pv
                        _comb = _blend * _glob + (1.0 - _blend) * _pv
                        return _comb / (_comb.norm() + 1e-8) * (_D ** 0.5)
                    _tab = torch.zeros(N_PERIODS + 1, _D)
                    for _p in range(N_PERIODS):
                        # strict: 用前一窗口(lag1)流行度,消除同期未来泄露,p=0回退全局
                        _src = _byp[_p - 1] if (_strict and _p >= 1) else (_byp[_p] if not _strict else _byp[0])
                        if _strict and _p == 0:
                            _tab[_p] = _glob
                        else:
                            _pv = _pool(_src) if sum(_src.values()) >= 50 else _glob
                            _tab[_p] = _mix(_pv)
                    _tab[N_PERIODS] = _glob
                    model.trending_table = _tab
                    model.use_trending = True
                    model.global_prior.requires_grad_(False)
                    _cov = sum(1 for _s in test_samples if _s.get('target_time') and int((_s['target_time'] - PERIOD_T0) // PERIOD_LEN) < N_PERIODS) / max(1, len(test_samples))
                    print(f"[PRIOR] test samples covered by time-varying table: {_cov:.1%}", flush=True)  # PATCHTCFIX
                    print(f"[PRIOR] trending prior: {N_PERIODS} periods({_wdays}d) strict={_strict} topk={_topk}, table {tuple(_tab.shape)}, frozen", flush=True)
            trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    else:
        trainable_parameters = list(model.parameters())

    model = model.to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable parameters: {total_params:,}")

    optimizer = torch.optim.Adam(trainable_parameters, lr=args.lr)
    criterion = nn.CrossEntropyLoss(ignore_index=-1) if model_type == 'bert4rec' else nn.CrossEntropyLoss()

    if model_type == 'tisasrec':
        collate_fn = partial(make_batch_tisasrec, max_len=args.max_len)
    elif model_type == 'deltagate-bert4rec':
        collate_fn = partial(
            make_batch_deltagate_bert4rec,
            max_len=args.max_len,
            mask_token=model.mask_token,
        )
    elif model_type in ['deltagate-sasrec', 'deltagate-gru4rec']:
        collate_fn = partial(make_batch_deltagate, max_len=args.max_len)
    elif model_type == 'bert4rec':
        collate_fn = partial(make_batch_bert4rec, max_len=args.max_len, mask_prob=args.mask_prob, mask_token=model.mask_token, vocab_size=item_vocab_size, training=True)
    else:
        collate_fn = partial(make_batch_standard, max_len=args.max_len)

    if is_streaming:
        # Avoid simultaneous shard deserialization in multiple workers.
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            persistent_workers=(args.num_workers > 0),
            prefetch_factor=(4 if args.num_workers > 0 else None),
            collate_fn=collate_fn,
            pin_memory=True
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            persistent_workers=(args.num_workers > 0),
            prefetch_factor=(4 if args.num_workers > 0 else None),
            collate_fn=collate_fn,
            pin_memory=True
        )

    total_steps = steps_per_epoch * args.epochs
    warmup_steps = min(5000, int(0.05 * total_steps))
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    print(f"\n[3] Training for {args.epochs} epochs (Warmup steps: {warmup_steps})...")
    best_avg_hit = -1  # PATCHVALDUMP: 保证首个 epoch 必被保存(避免全零时 best_metrics=None)
    patience_counter = 0
    best_metrics = None
    if getattr(args, 'text_emb', '') and hasattr(model.item_embedding, 'norm_stats'):  # PATCHALIGN
        if getattr(args, 'eval_only', False):
            model.load_state_dict(torch.load(args.output, map_location='cpu'), strict=False)
        _wn, _cn = model.item_embedding.norm_stats()
        print(f"[NORM] mean item-vector norm: warm {_wn:.3f} / cold(text-only) {_cn:.3f}", flush=True)
        if model.item_embedding.cold_align:
            print("[NORM] cold_norm_align ON: cold vectors rescaled to warm mean norm (prior pooling included)", flush=True)
    _dump = getattr(args, 'dump_hits', '')  # PATCHDUMP
    if getattr(args, 'eval_only', False) and getattr(args, 'textknn_emb', ''):  # PATCHX1
        class _TextKNN(nn.Module):
            def __init__(self, T):
                super().__init__(); self.register_buffer('T', torch.from_numpy(np.asarray(T, dtype=np.float32)))
            def forward(self, seq):
                u = self.T[seq].sum(1); u = u / u.norm(dim=1, keepdim=True).clamp_min(1e-8)
                return u @ self.T[1:].t()
        model = _TextKNN(np.load(args.textknn_emb)).to(device)
        print(f"[X1] TextKNN baseline: text {tuple(model.T.shape)}", flush=True)
    elif getattr(args, 'eval_only', False):  # PATCHDUMP: 加载已训 ckpt, 只评估(先验按与训练相同代码重建)
        model.load_state_dict(torch.load(args.output, map_location='cpu'), strict=False)
        model = model.to(device)
    if getattr(args, 'eval_only', False):
        _col = []
        best_metrics = evaluate(model, test_samples, model_type, args.max_len, device, None, collect=_col)
        if _dump:
            np.savez_compressed(_dump, hit=np.array([c[0] for c in _col], dtype=np.int8),
                                bucket=np.array([c[1] for c in _col]), target=np.array([c[2] for c in _col]))
            print(f"[DUMP] {len(_col)} per-user hits -> {_dump}", flush=True)
        if getattr(args, 'pop_grid', ''):  # PATCHPOP(+PATCHPOP2): 热门分数项网格；窗口 W 与校准倍数 s 也可为列表（用户 2026-11-20: 都在 val 半边选）
            _grid = [float(x) for x in args.pop_grid.split(',')]
            _wins = [int(x) for x in args.pop_windows.split(',')] if getattr(args, 'pop_windows', '') else [int(getattr(args, 'pop_window_days', 90))]
            _ie = getattr(model, 'item_embedding', None)  # PATCHX1: TextKNN 没有 item_embedding
            _hyb = hasattr(_ie, 'cold_scale') and getattr(_ie, 'cold_align', False)
            _scales = ([float(x) for x in args.cold_scales.split(',')] if getattr(args, 'cold_scales', '') else [float(getattr(args, 'cold_norm_scale', 1.0))]) if _hyb else [1.0]
            _src = _FULL_TRAIN if (getattr(args, 'time_cut_q', 0.0) > 0) else train_dataset
            _V = item_vocab_size
            _glob = np.zeros(_V + 1, dtype=np.float32)
            for s_ in train_dataset:  # 静态回退: T 前计数
                _glob[int(s_['target_item'])] += 1
            _tts = [s_['target_time'] for s_ in _src if s_.get('target_time')]
            _T0 = min(_tts); _T1 = max(_tts)
            _PZ = []  # 每个窗口: (L, N, pz[N+1, V])
            def _form(_c):  # PATCHX5: 热门分形式；行 0 为 T 前全局计数
                _x = np.log1p(_c) if args.pop_form in ('logz', 'log') else _c.astype(np.float32)
                return _x if args.pop_form == 'log' else (_x - _x.mean(1, keepdims=True)) / (_x.std(1, keepdims=True) + 1e-8)
            _decs = [float(x) for x in args.pop_decays.split(',')] if getattr(args, 'pop_decays', '') else []
            if _decs:  # PATCHX3: 30 天块；行 p = 块 p 起点之前全部交互的指数衰减计数（半衰期 h 天）
                _wins = [-int(h) for h in _decs]
                _L = int(getattr(args, 'pop_decay_block_days', 30)) * 86400; _N = int((_T1 - _T0) // _L) + 1  # PATCHAB1: 衰减计数的刷新块长（默认 30 天，与阶段 X 一致）
                for _h in _decs:
                    _D = np.zeros((_N, _V + 1), dtype=np.float64); _E = np.zeros((_N, _V + 1), dtype=np.float64)
                    if '_tt_x' not in dir():
                        _tt_x = np.array([s_['target_time'] for s_ in _src if s_.get('target_time')], dtype=np.float64)
                        _it_x = np.array([int(s_['target_item']) for s_ in _src if s_.get('target_time')], dtype=np.int64)
                        _q_x = np.minimum(_N - 1, ((_tt_x - _T0) // _L).astype(np.int64))
                    np.add.at(_E, (_q_x, _it_x), 0.5 ** ((_T0 + (_q_x + 1) * _L - _tt_x) / (_h * 86400)))
                    _r = 0.5 ** (_L / (_h * 86400))
                    for q_ in range(1, _N):  # _D[q] = 块 q 起点（= 块 q-1 终点）之前的衰减计数
                        _D[q_] = _D[q_ - 1] * _r + _E[q_ - 1]
                    # 与窗口同口径的行索引：用户块 b → 行 b；行 0 = T 前全局计数；行 b≥1 = _D[b]
                    _pz = _form(np.vstack([_glob[None, :].astype(np.float64), _D[1:_N], _D[_N - 1:_N] * _r + _E[_N - 1:_N]])[:, 1:])
                    _PZ.append((_L, _N, torch.tensor(_pz, dtype=torch.float32, device=device)))
                    del _D, _E, _pz
            for _wd in ([] if _decs else _wins):
                if getattr(args, 'pop_events', ''):  # PATCHAC1: 用外部事件流（物品, 时间）计数；早于 _T0 的事件丢弃
                    _ev = np.load(args.pop_events); _et = _ev['time'].astype(np.float64); _ei = _ev['item'].astype(np.int64)
                    _ok = (_et >= _T0) & (_ei > 0) & (_ei <= _V)
                    _L = _wd * 86400; _N = int((max(_T1, _et.max()) - _T0) // _L) + 1  # PATCHAD1: 窗口覆盖到事件最晚时间，晚于训练目标的事件不再被压进最后一行
                else:
                    _L = _wd * 86400; _N = int((_T1 - _T0) // _L) + 1
                _cnt = np.zeros((_N, _V + 1), dtype=np.float32)
                if getattr(args, 'pop_events', ''):
                    np.add.at(_cnt, (np.minimum(_N - 1, ((_et[_ok] - _T0) // _L).astype(np.int64)), _ei[_ok]), 1)
                else:
                    for s_ in _src:
                        if s_.get('target_time'):
                            _cnt[min(_N - 1, int((s_['target_time'] - _T0) // _L)), int(s_['target_item'])] += 1
                # 行 p 用窗口 p-1 的计数(与 WindowPop/--tc_counts_full 同口径)；p=0 回退 T 前全局计数
                _pz = _form(np.vstack([_glob[None, :], _cnt[:_N]])[:, 1:])  # PATCHX5（logz 与原式相同）
                _PZ.append((_L, _N, torch.tensor(_pz, dtype=torch.float32, device=device)))
                del _cnt, _pz
            def _grid_eval(samples):
                H = np.zeros((len(samples), len(_scales), len(_wins), len(_grid)), dtype=np.int8); bk = []; tg = []
                _dr = bool(getattr(args, 'dump_rank', False))  # PATCHRANK（阶段 W-B）: 目标名次 = 1 + 得分严格更高的物品数
                RK = np.zeros(H.shape, dtype=np.int32) if _dr else None
                RKP = np.zeros(H.shape, dtype=np.int32) if _dr else None  # PATCHAC2: 悲观名次 = 得分 ≥ 目标的物品数（含目标）
                model.eval()
                with torch.no_grad():
                    for si, sc_ in enumerate(_scales):
                        if _hyb:
                            _ie.cold_scale = sc_
                        for i0 in range(0, len(samples), 256):
                            b_ = samples[i0:i0 + 256]
                            if model_type == 'deltagate-sasrec':
                                sq, dl, tgt_, bks, rp = make_batch_deltagate(b_, args.max_len)
                                lg, _ = model(sq.to(device), dl.to(device), rp.to(device))
                            else:
                                sq, tgt_, bks = make_batch_standard(b_, args.max_len)
                                lg = model(sq.to(device))
                            lz = (lg - lg.mean(1, keepdim=True)) / (lg.std(1, keepdim=True) + 1e-8)
                            tgt_d = tgt_.to(device).unsqueeze(1)
                            for wi, (_L, _N, _pz) in enumerate(_PZ):
                                if getattr(args, 'pop_static', False):  # 消融: 静态热门(T 前全局计数, 行 0)
                                    pr = _pz[0].unsqueeze(0).expand(len(b_), -1)
                                else:
                                    pr = _pz[torch.tensor([0 if not x.get('target_time') else max(0, min(_N, int((x['target_time'] - _T0) // _L))) for x in b_], device=device)]
                                for gi, w_ in enumerate(_grid):
                                    sc_ = lz + w_ * pr
                                    top = torch.topk(sc_, 10, dim=1).indices + 1
                                    H[i0:i0 + len(b_), si, wi, gi] = (top == tgt_d).any(1).cpu().numpy()
                                    if _dr:
                                        st_ = sc_.gather(1, tgt_d - 1)
                                        RK[i0:i0 + len(b_), si, wi, gi] = ((sc_ > st_).sum(1) + 1).cpu().numpy()
                                        RKP[i0:i0 + len(b_), si, wi, gi] = (sc_ >= st_).sum(1).cpu().numpy()
                            if si == 0:
                                bk += list(bks); tg += tgt_.tolist()
                return (H, RK, RKP), np.array(bk), np.array(tg)
            _out = {}
            for nm_, ss_ in (('val', val_samples), ('rep', test_samples)):
                if ss_ is None:
                    continue
                (h_, rk_, rkp_), b_, t_ = _grid_eval(ss_)
                if len(_scales) == 1 and len(_wins) == 1:
                    h_ = h_[:, 0, 0, :]  # 兼容旧格式 [n, G]
                    rk_ = rk_[:, 0, 0, :] if rk_ is not None else None
                    rkp_ = rkp_[:, 0, 0, :] if rkp_ is not None else None
                _out[f'{nm_}_hit'] = h_; _out[f'{nm_}_bucket'] = b_; _out[f'{nm_}_target'] = t_
                if rk_ is not None:
                    _out[f'{nm_}_rank'] = rk_; _out[f'{nm_}_rankp'] = rkp_
            np.savez_compressed(args.pop_out, grid=np.array(_grid), windows=np.array(_wins), scales=np.array(_scales), **_out)
            _r = _out['rep_hit']; _m = _out['rep_bucket'] == '>365d'
            print(f"[POP] grid {_grid} windows {_wins} scales {_scales} -> {args.pop_out}; rep w=0 >365d hit "
                  f"{(_r[_m, 0] if _r.ndim == 2 else _r[_m, 0, 0, 0]).mean():.4f}", flush=True)
        args.epochs = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0
        
        for step, batch_data in enumerate(train_loader):
            optimizer.zero_grad()
            
            if model_type == 'tisasrec':
                seq, intra, target, _ = batch_data
                seq, intra, target = seq.to(device), intra.to(device), target.to(device)
                logits = model(seq, intra)
                loss = criterion(logits, target - 1)
            elif model_type in ['deltagate-sasrec', 'deltagate-gru4rec', 'deltagate-bert4rec']:  # PATCHA2_train
                seq, delta, target, _, ret_period = batch_data
                seq, delta, target, ret_period = seq.to(device), delta.to(device), target.to(device), ret_period.to(device)
                logits, _ = model(seq, delta, ret_period)
                loss = criterion(logits, target - 1)
            elif model_type == 'bert4rec':
                seq, labels = batch_data
                seq, labels = seq.to(device), labels.to(device)
                logits = model(seq, return_all=True)
                B, L, V = logits.shape
                loss = criterion(logits.view(-1, V), labels.view(-1))
            else:
                seq, target, _ = batch_data
                seq, target = seq.to(device), target.to(device)
                logits = model(seq)
                loss = criterion(logits, target - 1)

            loss.backward()
            optimizer.step()
            scheduler.step()
            
            total_loss += loss.item()
            
            if (step + 1) % 1000 == 0:
                current_lr = scheduler.get_last_lr()[0]
                print(f"    Step {step+1}/{steps_per_epoch} | Loss: {total_loss/(step+1):.4f} | LR: {current_lr:.2e}")

        avg_loss = total_loss / steps_per_epoch

        mask_token = model.mask_token if model_type in ['bert4rec', 'deltagate-bert4rec'] else None
        # PATCHVAL: selection on val half (if --val_split) else on test; metrics used for selection
        sel_set = val_samples if val_samples is not None else test_samples
        metrics = evaluate(model, sel_set, model_type, args.max_len, device, mask_token)
        
        valid_buckets = [b for b in BUCKET_NAMES if f'Hit@10_{b}' in metrics and metrics[f'Hit@10_{b}'] > 0]
        if valid_buckets:
            avg_hit = np.mean([metrics[f'Hit@10_{b}'] for b in valid_buckets])
        else:
            avg_hit = 0.0

        print(f"  Epoch {epoch:2d}/{args.epochs} | Loss: {avg_loss:.4f} | Avg Hit@10: {avg_hit:.4f}")
        print("    PERBUCKET ep%d >365d=%.4f 180-365d=%.4f 90-180d=%.4f 30-90d=%.4f short=%.4f" % (epoch, metrics.get("Hit@10_>365d",0), metrics.get("Hit@10_180-365d",0), metrics.get("Hit@10_90-180d",0), metrics.get("Hit@10_30-90d",0), metrics.get("Hit@10_short",0)), flush=True)  # PATCHA2_print

        if avg_hit > best_avg_hit:
            best_avg_hit = avg_hit
            # PATCHVAL: report best_metrics on test half (val_split) else selection metrics
            if val_samples is not None:
                _colv = [] if _dump else None  # PATCHVALDUMP: val 选中 epoch 时导出报告半边逐用户 hit
                best_metrics = evaluate(model, test_samples, model_type, args.max_len, device, mask_token, collect=_colv)
                if _dump:
                    np.savez_compressed(_dump, hit=np.array([c[0] for c in _colv], dtype=np.int8),
                                        bucket=np.array([c[1] for c in _colv]), target=np.array([c[2] for c in _colv]))
                print("    VALSEL ep%d val_avg=%.4f test>365d=%.4f" % (epoch, avg_hit, best_metrics.get("Hit@10_>365d",0)), flush=True)
            else:
                best_metrics = metrics.copy()
            if _dump and val_samples is None:  # PATCHDUMP: 记录 best epoch 的逐样本 hit
                _col = []
                evaluate(model, test_samples, model_type, args.max_len, device, mask_token, collect=_col)
                np.savez_compressed(_dump, hit=np.array([c[0] for c in _col], dtype=np.int8),
                                    bucket=np.array([c[1] for c in _col]), target=np.array([c[2] for c in _col]))
            patience_counter = 0

            os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else '.', exist_ok=True)
            torch.save(model.state_dict(), args.output)
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"  Early stopping at epoch {epoch}")
                break

    print("\n" + "=" * 70)
    print("FINAL RESULTS")
    print("=" * 70)
    print(f"\n{'Bucket':<12} {'Hit@10':<12} {'NDCG@10':<12}")
    print("-" * 36)
    for b in BUCKET_NAMES + ['short']:
        hit_val = best_metrics.get(f'Hit@10_{b}', 0.0)
        ndcg_val = best_metrics.get(f'NDCG@10_{b}', 0.0)
        print(f"{b:<12} {hit_val:.4f}       {ndcg_val:.4f}")

    print(f"\nModel saved to: {args.output}")
    return best_metrics


def main():
    parser = argparse.ArgumentParser(description='Train gap-aware recommendation models')

    # Data
    parser.add_argument('--data', type=str, required=True, help='Path to processed data pickle')
    parser.add_argument('--output', type=str, default='best_model.pt', help='Path to save model')
    parser.add_argument('--prior_mode', type=str, default='zero', choices=['zero','popularity','trending'], help='A1/A2 prior')  # PATCHA2_arg
    parser.add_argument('--trend_window_days', type=int, default=90, help='A2 trending window size (days)')
    parser.add_argument('--trend_topk', type=int, default=200, help='A1/A2 prior top-K items to pool')
    parser.add_argument('--trend_strict', action='store_true', help='A2 strict: use previous-window popularity (no same-period future)')
    parser.add_argument('--prior_blend_static', type=float, default=0.0, help='融合Static-Pop: 0=纯时变TRIP,1=纯静态,0.5=等权混合')
    parser.add_argument('--val_split', action='store_true', help='Split test into val(even)/test(odd); select ckpt on val, report on test (removes test-selection leakage)')  # PATCHVAL_arg
    parser.add_argument('--backbone', type=str, default='',
                        help='Pretrained backbone checkpoint required by DeltaGate plugin models')

    # Model
    parser.add_argument('--model', type=str, required=True,
                        choices=['sasrec', 'gru4rec', 'bert4rec', 'tisasrec',
                                 'deltagate-sasrec', 'deltagate-gru4rec',
                                 'deltagate-bert4rec'],
                        help='Model architecture')

    # Hyperparameters
    parser.add_argument('--embed-dim', type=int, default=64, help='Embedding dimension')
    parser.add_argument('--num-heads', type=int, default=2, help='Number of attention heads')
    parser.add_argument('--num-layers', type=int, default=2, help='Number of transformer layers')
    parser.add_argument('--max-len', type=int, default=50, help='Maximum sequence length')
    parser.add_argument('--dropout', type=float, default=0.2, help='Dropout rate')
    parser.add_argument('--time-buckets', type=int, default=256, help='Number of time buckets (TiSASRec)')
    parser.add_argument('--max-time-interval', type=int, default=730, help='Max time interval in days (TiSASRec)')
    parser.add_argument('--mask-prob', type=float, default=0.2, help='Mask probability (BERT4Rec)')

    # Training
    parser.add_argument('--batch-size', type=int, default=128, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs')
    parser.add_argument('--patience', type=int, default=3, help='Early stopping patience')
    parser.add_argument('--num-workers', dest='num_workers', type=int, default=0, help='DataLoader workers')
    parser.add_argument('--dump_hits', type=str, default='', help='PATCHDUMP: 保存逐测试样本 hit@10 到 .npz')
    parser.add_argument('--text_emb', type=str, default='', help='PATCHTEXT: item 文本 embedding .npy [V+1,d]')
    parser.add_argument('--pop_grid', type=str, default='', help='PATCHPOP: eval_only 时评估 logit_z + w*popz 的 w 网格(逗号分隔)')
    parser.add_argument('--text_only', action='store_true', help='PATCHREV: 纯文本 SASRec')
    parser.add_argument('--item_encoder', type=str, default='hybrid', choices=['hybrid', 'unisrec', 'dropoutnet'], help='PATCHREV / PATCHX2')
    parser.add_argument('--textknn_emb', type=str, default='', help='PATCHX1: 非参数文本检索基线（eval_only），用户=历史文本和的方向，得分=余弦')
    parser.add_argument('--pop_decay_block_days', type=int, default=30, help='PATCHAB1: 衰减热门的刷新块长（天）；默认 30 与阶段 X 一致')
    parser.add_argument('--pop_decays', type=str, default='', help='PATCHX3: 衰减热门半衰期(天,逗号)；给出时替代 --pop_windows，30 天块')
    parser.add_argument('--pop_form', type=str, default='logz', choices=['logz', 'rawz', 'log'], help='PATCHX5: 热门分形式')
    parser.add_argument('--moe_experts', type=int, default=8, help='PATCHREV: UniSRec 风格 MoE 专家数')
    parser.add_argument('--cold_norm_target', type=str, default='mean', choices=['mean', 'median'], help='PATCHREV')
    parser.add_argument('--cold_norm_scale', type=float, default=1.0, help='PATCHREV')
    parser.add_argument('--pop_windows', type=str, default='', help='PATCHPOP2: 窗口天数列表(逗号)')
    parser.add_argument('--cold_scales', type=str, default='', help='PATCHPOP2: 校准倍数列表(逗号)')
    parser.add_argument('--pop_window_days', type=int, default=90, help='PATCHREV')
    parser.add_argument('--pop_static', action='store_true', help='PATCHPOP 消融: 用 T 前全局热门代替回流窗口热门')
    parser.add_argument('--pop_out', type=str, default='', help='PATCHPOP: 网格结果 npz')
    parser.add_argument('--pop_events', type=str, default='', help='PATCHAC1: 热门计数改用该 npz 中的事件流（item, time），早于窗口原点的丢弃')
    parser.add_argument('--dump_rank', action='store_true', help='PATCHRANK: 网格评估时同时导出目标名次（val_rank/rep_rank）')
    parser.add_argument('--cold_norm_align', action='store_true', help='PATCHALIGN: 冷物品向量范数对齐到暖物品平均范数(推理/插件阶段)')
    parser.add_argument('--id_dropout', type=float, default=0.3, help='PATCHTEXT: backbone 训练时 ID 部分逐物品 dropout')
    parser.add_argument('--tc_counts_full', action='store_true', help='PATCHTCFIX: 时间切分下时变计数用回流前全部交互(embedding/门控仍只<T)')
    parser.add_argument('--eval_only', action='store_true', help='PATCHDUMP: 加载 --output ckpt 只评估')
    parser.add_argument('--time_cut_q', type=float, default=0.0, help='全局时间切分分位数(评审#3): backbone只训<T, 评测>=T返回者')
    parser.add_argument('--device', type=str, default='cpu', help='Device (auto/cpu/cuda/mps)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--ablation_mode', type=str, default='none',
                        choices=['none', 'fixed_gate', 'prior_only'],
                        help='Ablation mode for DeltaGate models')

    args = parser.parse_args()

    # Set random seed
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    # Auto-detect device
    if args.device == 'auto':
        if torch.backends.mps.is_available():
            args.device = 'mps'
        elif torch.cuda.is_available():
            args.device = 'cuda'
        else:
            args.device = 'cpu'

    train(args)


if __name__ == '__main__':
    main()
